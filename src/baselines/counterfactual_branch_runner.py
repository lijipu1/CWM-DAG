from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

from src.baselines.rule_controller import RuleController
from src.baselines.rule_episode_runner import (
    _leader_info,
    _libsumo_command,
    _safe_collision_ids,
    _due,
    load_rule_config,
)
from src.env.libsumo_diagnostic import import_libsumo_for_runtime
from src.env.state_reader import read_libsumo_vehicle_states
from src.env.vehicle_registry import VehicleRegistry
from src.phase.rule_phase_selector import PhaseSelection
from src.rules.rule_config import load_hdv_rule_config
from src.traffic.config import load_traffic_config


class ForcedFeasiblePhaseSelector:
    def __init__(self, phase_id: str):
        self.phase_id = phase_id

    def select(self, *, candidates: list[Any], requests: list[Any], current_phase_id: str | None, current_phase_age: float) -> PhaseSelection:
        candidate = next((item for item in candidates if item.phase_id == self.phase_id), None)
        if candidate is None or not candidate.feasible:
            raise RuntimeError(f"Forced candidate is not feasible: {self.phase_id}")
        return PhaseSelection(
            selected_phase_id=self.phase_id,
            candidate_scores={item.phase_id: float(item.phase_id == self.phase_id) for item in candidates},
            selection_reason="offline_counterfactual_branch",
            current_phase_age=current_phase_age,
            phase_changed=current_phase_id != self.phase_id,
        )


def run_counterfactual_branches(
    *, project_root: Path, config_path: Path, output_dir: Path,
    horizon_steps: int = 25, maximum_branch_points: int = 8,
    minimum_branch_spacing_seconds: float = 10.0,
) -> dict[str, Any]:
    if horizon_steps <= 0 or maximum_branch_points <= 0:
        raise ValueError("Branch horizon and point count must be positive.")
    root = Path(project_root).resolve()
    config = load_traffic_config(Path(config_path), root)
    if config.seed == 100:
        raise RuntimeError("seed100 is forbidden in counterfactual branch generation.")
    if config.seed not in {7, 13, 21, 42}:
        raise RuntimeError(f"Unexpected branch seed: {config.seed}")
    if not config.path("route_file").exists():
        raise FileNotFoundError("Formal M7.5 route file is required; branch generation never regenerates traffic.")
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    movement_map = json.loads(config.path("movement_map").read_text(encoding="utf-8"))
    conflict = json.loads((root / "data/metadata/junction_82_conflict_matrix.json").read_text(encoding="utf-8"))
    phases = json.loads((root / "data/metadata/junction_82_phase_library.json").read_text(encoding="utf-8"))
    rule_config = load_rule_config(root / "configs/rule_baseline_formal.yaml", config)
    registry = VehicleRegistry(movement_map, config.path("route_file"))
    controller = RuleController(
        movement_map=movement_map, conflict_matrix=conflict, phase_library=phases,
        hdv_rule_config=load_hdv_rule_config(root / "configs/hdv_rules.yaml"), rule_config=rule_config,
    )
    result = import_libsumo_for_runtime()
    if not result.ok:
        raise RuntimeError(f"libsumo unavailable: {result.error_message}")
    libsumo = result.module
    rows: list[dict[str, Any]] = []
    branch_points = 0
    maximum_restore_error = 0.0
    maximum_restore_error_by_field = {field: 0.0 for field in ("x", "y", "speed", "acceleration")}
    last_branch_time = -1.0e9
    state_path = out / "branch_state.xml.gz"
    try:
        libsumo.start(_libsumo_command(config, out))
        last_arrived: list[str] = []
        last_teleported: list[str] = []
        last_collided: list[str] = []
        while libsumo.simulation.getTime() < config.end_seconds and branch_points < maximum_branch_points:
            now = float(libsumo.simulation.getTime())
            states = read_libsumo_vehicle_states(libsumo, registry, config.junction_id)
            controller.observe(simulation_time=now, vehicle_states=states, arrived=last_arrived, teleported=last_teleported, collided=last_collided, leader_info=_leader_info(libsumo, states))
            due = now - controller.roadside.last_decision_time + 1e-9 >= controller.timing.roadside_decision_interval
            candidates = _candidates(controller, now) if due else []
            feasible = [item for item in candidates if item.feasible]
            if len(feasible) > 1 and now - last_branch_time >= minimum_branch_spacing_seconds:
                libsumo.simulation.saveState(str(state_path))
                snapshot = copy.deepcopy(controller)
                initial_ids = tuple(sorted(state.vehicle_id for state in states))
                state_hash = _state_hash(states)
                for candidate in feasible:
                    libsumo.simulation.loadState(str(state_path))
                    branch = copy.deepcopy(snapshot)
                    normal_selector = branch.phase_selector
                    branch.phase_selector = ForcedFeasiblePhaseSelector(candidate.phase_id)
                    trajectory, collisions, teleports, executed_phase_id = _rollout(
                        libsumo, registry, branch, normal_selector, config, now, initial_ids, horizon_steps
                    )
                    rows.append({
                        "seed": config.seed, "traffic_level": config.traffic_level,
                        "icv_penetration": config.icv_penetration, "simulation_time": now,
                        "candidate_phase_id": candidate.phase_id, "candidate_feasible": True,
                        "initial_executed_phase_id": executed_phase_id,
                        "initial_state_sha256": state_hash, "horizon_steps": horizon_steps,
                        "trajectory": trajectory, "collision_ids": collisions,
                        "teleport_ids": teleports, "label_source": "sumo_state_branch_rollout",
                    })
                libsumo.simulation.loadState(str(state_path))
                restore_errors = _state_restore_errors(
                    states, read_libsumo_vehicle_states(libsumo, registry, config.junction_id)
                )
                restore_error = max(restore_errors.values())
                maximum_restore_error = max(maximum_restore_error, restore_error)
                for field, error in restore_errors.items():
                    maximum_restore_error_by_field[field] = max(maximum_restore_error_by_field[field], error)
                if any(restore_errors[field] > 1.0e-2 for field in ("x", "y", "speed")) or restore_errors["acceleration"] > 0.05:
                    raise RuntimeError(f"SUMO state restore mismatch after counterfactual branches: {restore_errors}")
                controller = snapshot
                branch_points += 1
                last_branch_time = now
            controller.decide_roadside(now, libsumo=libsumo)
            if _due(now, controller.timing.vehicle_decision_interval, config.simulation_step):
                controller.decide_vehicles(now, libsumo=libsumo)
                controller.execute(libsumo, now)
            controller.tick_phase_time(config.simulation_step)
            libsumo.simulationStep()
            last_arrived = list(libsumo.simulation.getArrivedIDList())
            last_teleported = list(libsumo.simulation.getStartingTeleportIDList()) + list(libsumo.simulation.getEndingTeleportIDList())
            last_collided = _safe_collision_ids(libsumo.simulation)
    finally:
        try:
            libsumo.close()
        except Exception:
            pass
        controller.close()
    data_path = out / "counterfactual_branches.jsonl"
    with data_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    manifest = {
        "schema_version": "sumo_candidate_phase_branch_v1", "scenario": Path(config_path).stem,
        "seed": config.seed, "branch_point_count": branch_points, "sample_count": len(rows),
        "horizon_steps": horizon_steps, "seed100_access_count": 0, "sumo_backend": "libsumo",
        "formal_route_sha256": _sha256(config.path("route_file")),
        "maximum_state_restore_absolute_error": maximum_restore_error,
        "maximum_state_restore_error_by_field": maximum_restore_error_by_field,
        "state_restore_tolerance": {"x": 1.0e-2, "y": 1.0e-2, "speed": 1.0e-2, "acceleration": 0.05},
        "eligible_for_counterfactual_dataset_aggregation": bool(rows and branch_points),
        "approved_for_candidate_phase_risk_training": False,
        "data_sha256": _sha256(data_path),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return manifest


def _candidates(controller: RuleController, now: float) -> list[Any]:
    return controller.candidate_generator.generate(
        requests=controller.request_manager.active_requests(), phase_library=controller.phase_library,
        hdv_states=controller._hdv_states(now),
        occupied_movements={state.movement_id for state in controller.state_by_vehicle.values() if state.inside_target_junction},
        current_phase_id=controller.roadside.current_phase_id,
        current_phase_age=now - controller.roadside.phase_started_at,
        minimum_hold_time=controller.timing.minimum_phase_hold,
        clearance_required=now < controller.roadside.clearance_until,
    )


def _rollout(libsumo: Any, registry: VehicleRegistry, controller: RuleController, normal_selector: Any, config: Any, start: float, initial_ids: tuple[str, ...], horizon: int) -> tuple[list[dict[str, Any]], list[str], list[str], str]:
    trajectory: list[dict[str, Any]] = []
    collisions: set[str] = set()
    teleports: set[str] = set()
    arrived: list[str] = []
    executed_phase_id = ""
    for step in range(horizon):
        now = float(libsumo.simulation.getTime())
        states = read_libsumo_vehicle_states(libsumo, registry, config.junction_id)
        if step:
            controller.observe(simulation_time=now, vehicle_states=states, arrived=arrived, teleported=[], collided=[], leader_info=_leader_info(libsumo, states))
        controller.decide_roadside(now, libsumo=libsumo)
        if step == 0:
            executed_phase_id = controller.roadside.current_phase_id
            controller.phase_selector = normal_selector
        if _due(now, controller.timing.vehicle_decision_interval, config.simulation_step):
            controller.decide_vehicles(now, libsumo=libsumo)
            controller.execute(libsumo, now)
        controller.tick_phase_time(config.simulation_step)
        libsumo.simulationStep()
        post = {state.vehicle_id: state for state in read_libsumo_vehicle_states(libsumo, registry, config.junction_id)}
        trajectory.append({"step": step + 1, "simulation_time": float(libsumo.simulation.getTime()), "vehicles": [{"vehicle_id": vehicle_id, "x": post[vehicle_id].x, "y": post[vehicle_id].y, "speed": post[vehicle_id].speed, "acceleration": post[vehicle_id].acceleration} for vehicle_id in initial_ids if vehicle_id in post]})
        arrived = list(libsumo.simulation.getArrivedIDList())
        teleports.update(libsumo.simulation.getStartingTeleportIDList())
        teleports.update(libsumo.simulation.getEndingTeleportIDList())
        collisions.update(_safe_collision_ids(libsumo.simulation))
    return trajectory, sorted(collisions), sorted(teleports), executed_phase_id


def _state_hash(states: list[Any]) -> str:
    payload = [(s.vehicle_id, s.x, s.y, s.speed, s.acceleration) for s in sorted(states, key=lambda item: item.vehicle_id)]
    return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()


def _state_restore_errors(before: list[Any], after: list[Any]) -> dict[str, float]:
    left = {item.vehicle_id: item for item in before}
    right = {item.vehicle_id: item for item in after}
    if set(left) != set(right):
        return {field: float("inf") for field in ("x", "y", "speed", "acceleration")}
    return {
        field: max(
            (
            abs(getattr(left[vehicle_id], field) - getattr(right[vehicle_id], field))
            for vehicle_id in left
            ),
            default=0.0,
        )
        for field in ("x", "y", "speed", "acceleration")
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
