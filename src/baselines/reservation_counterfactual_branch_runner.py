from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from src.baselines.rule_controller import RuleController
from src.baselines.rule_episode_runner import (
    _due,
    _leader_info,
    _libsumo_command,
    _safe_collision_ids,
    load_rule_config,
)
from src.control.hierarchical_runtime import (
    RuntimeReservationDecision,
    RuntimeRoadsideDecision,
)
from src.env.libsumo_diagnostic import import_libsumo_for_runtime
from src.env.state_reader import VehicleState, read_libsumo_vehicle_states
from src.env.vehicle_registry import VehicleRegistry
from src.rules.rule_config import load_hdv_rule_config
from src.traffic.config import load_traffic_config


class ForcedReservationRuntime:
    """Force one hard-feasible reservation candidate for the first branch step."""

    def __init__(self, candidate_id: str) -> None:
        self.candidate_id = str(candidate_id)

    def reset(self) -> None:
        return None

    def select_roadside(self, context: Any) -> RuntimeRoadsideDecision:
        return RuntimeRoadsideDecision(
            selected_phase_id=context.rule_selected_phase_id,
            scores={},
            source="offline_counterfactual_phase_prior",
            model_error=None,
        )

    def select_reservation(self, context: Any) -> RuntimeReservationDecision:
        feasible = {
            item.candidate_id for item in context.candidates if item.feasible
        }
        if self.candidate_id not in feasible:
            raise RuntimeError(
                f"Forced reservation candidate is not feasible: {self.candidate_id}"
            )
        return RuntimeReservationDecision(
            selected_candidate_id=self.candidate_id,
            shadow_candidate_id=self.candidate_id,
            scores={item.candidate_id: float(item.candidate_id == self.candidate_id) for item in context.candidates},
            collision_probabilities={},
            source="offline_counterfactual_reservation_branch",
            model_error=None,
        )

    def select_vehicle(self, _context: Any) -> Any:
        raise RuntimeError("Forced branch runtime must be removed before vehicle control.")


class UnstableReservationBranchPoint(RuntimeError):
    pass


def run_reservation_counterfactual_branches(
    *,
    project_root: Path,
    config_path: Path,
    output_dir: Path,
    source_scenario_id: str | None = None,
    horizon_steps: int = 25,
    maximum_branch_points: int = 20,
    minimum_branch_spacing_seconds: float = 4.0,
) -> dict[str, Any]:
    if min(horizon_steps, maximum_branch_points) <= 0:
        raise ValueError("Branch horizon and point count must be positive.")
    if minimum_branch_spacing_seconds < 0.0:
        raise ValueError("Branch spacing must be non-negative.")
    root = Path(project_root).resolve()
    config_path = Path(config_path).resolve()
    config = load_traffic_config(config_path, root)
    if config.seed == 100 or config.seed not in {7, 13, 21, 42}:
        raise RuntimeError(f"Forbidden or unexpected branch seed: {config.seed}")
    if not config.path("route_file").is_file():
        raise FileNotFoundError(
            "Audited reservation route file is required; branch generation never regenerates traffic."
        )
    scenario_id = source_scenario_id or (
        f"{config_path.parent.parent.name}/{config_path.parent.name}"
    )
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    movement_map = _read_json(config.path("movement_map"))
    conflict = _read_json(root / "data/metadata/junction_82_conflict_matrix.json")
    phases = _read_json(root / "data/metadata/junction_82_phase_library.json")
    rule_config_path = root / str(
        config.raw.get("rule_baseline", {}).get(
            "config_file", "configs/rule_baseline_reservation.yaml"
        )
    )
    rule_config = load_rule_config(rule_config_path, config)
    if rule_config.get("coordination", {}).get("mode") != "spatiotemporal_reservation":
        raise RuntimeError("Reservation counterfactual branches require reservation mode.")
    registry = VehicleRegistry(movement_map, config.path("route_file"))
    controller = RuleController(
        movement_map=movement_map,
        conflict_matrix=conflict,
        phase_library=phases,
        hdv_rule_config=load_hdv_rule_config(root / "configs/hdv_rules.yaml"),
        rule_config=rule_config,
    )
    result = import_libsumo_for_runtime()
    if not result.ok:
        raise RuntimeError(f"libsumo unavailable: {result.error_message}")
    libsumo = result.module
    rows: list[dict[str, Any]] = []
    branch_points = 0
    unstable_branch_points = 0
    last_branch_time = -1.0e9
    last_probe_time = -1.0e9
    maximum_restore_error_by_field = {
        field: 0.0 for field in ("x", "y", "speed", "acceleration")
    }
    state_path = out / "branch_state.xml.gz"
    try:
        libsumo.start(_libsumo_command(config, out))
        last_arrived: list[str] = []
        last_teleported: list[str] = []
        last_collided: list[str] = []
        while (
            libsumo.simulation.getTime() < config.end_seconds
            and branch_points < maximum_branch_points
        ):
            now = float(libsumo.simulation.getTime())
            states = read_libsumo_vehicle_states(
                libsumo, registry, config.junction_id
            )
            controller.observe(
                simulation_time=now,
                vehicle_states=states,
                arrived=last_arrived,
                teleported=last_teleported,
                collided=last_collided,
                leader_info=_leader_info(libsumo, states),
            )
            due = (
                now - controller.roadside.last_decision_time + 1.0e-9
                >= controller.timing.roadside_decision_interval
            )
            should_probe = (
                due
                and len(controller.request_manager.active_requests()) >= 2
                and now - last_probe_time
                >= controller.timing.roadside_decision_interval - 1.0e-9
                and now - last_branch_time >= minimum_branch_spacing_seconds
            )
            snapshot = _lightweight_snapshot(controller) if should_probe else None
            decision = (
                _probe_decision(copy.deepcopy(snapshot), now, libsumo)
                if snapshot is not None
                else None
            )
            if should_probe:
                last_probe_time = now
            feasible_ids = _feasible_candidate_ids(decision)
            visible = tuple(
                state
                for state in states
                if state.inside_target_junction
                or (
                    state.distance_to_stop_line is not None
                    and 0.0 <= state.distance_to_stop_line <= 50.0
                )
            )
            if (
                len(feasible_ids) > 1
                and visible
                and now - last_branch_time >= minimum_branch_spacing_seconds
            ):
                libsumo.simulation.saveState(str(state_path))
                initial_ids = tuple(sorted(state.vehicle_id for state in visible))
                state_hash = _state_hash(visible)
                point_rows: list[dict[str, Any]] = []
                point_stable = True
                for candidate_id in feasible_ids:
                    libsumo.simulation.loadState(str(state_path))
                    branch = copy.deepcopy(snapshot)
                    branch.hierarchical_runtime = ForcedReservationRuntime(candidate_id)
                    try:
                        outcome = _rollout(
                            libsumo=libsumo,
                            registry=registry,
                            controller=branch,
                            config=config,
                            initial_ids=initial_ids,
                            horizon=horizon_steps,
                            forced_candidate_id=candidate_id,
                        )
                    except UnstableReservationBranchPoint:
                        point_stable = False
                        break
                    point_rows.append(
                        {
                            "source_scenario_id": scenario_id,
                            "seed": config.seed,
                            "traffic_level": config.traffic_level,
                            "icv_penetration": config.icv_penetration,
                            "simulation_time": now,
                            "initial_state_sha256": state_hash,
                            "initial_vehicles": [state.to_row() for state in visible],
                            "candidate_id": candidate_id,
                            "candidate_features": decision["reservation_candidate_features"],
                            "candidate_mask": decision["reservation_candidate_mask"],
                            "candidate_plans": decision["reservation_candidate_plans"],
                            "rule_selected_candidate_id": decision[
                                "selected_reservation_candidate_id"
                            ],
                            "horizon_steps": horizon_steps,
                            "label_source": "sumo_saved_state_reservation_branch_rollout",
                            **outcome,
                        }
                    )
                libsumo.simulation.loadState(str(state_path))
                restore_errors = _state_restore_errors(
                    states,
                    read_libsumo_vehicle_states(
                        libsumo, registry, config.junction_id
                    ),
                )
                for field, error in restore_errors.items():
                    maximum_restore_error_by_field[field] = max(
                        maximum_restore_error_by_field[field], error
                    )
                if any(
                    restore_errors[field] > 1.0e-2
                    for field in ("x", "y", "speed")
                ) or restore_errors["acceleration"] > 0.05:
                    raise RuntimeError(
                        "SUMO state restore mismatch after reservation branches: "
                        f"{restore_errors}"
                    )
                if point_stable and len(point_rows) == len(feasible_ids):
                    rows.extend(point_rows)
                    branch_points += 1
                    last_branch_time = now
                else:
                    unstable_branch_points += 1
            controller.decide_roadside(now, libsumo=libsumo)
            if _due(
                now,
                controller.timing.vehicle_decision_interval,
                config.simulation_step,
            ):
                controller.decide_vehicles(now, libsumo=libsumo)
                controller.execute(libsumo, now)
            controller.tick_phase_time(config.simulation_step)
            libsumo.simulationStep()
            last_arrived = list(libsumo.simulation.getArrivedIDList())
            last_teleported = list(
                libsumo.simulation.getStartingTeleportIDList()
            ) + list(libsumo.simulation.getEndingTeleportIDList())
            last_collided = _safe_collision_ids(libsumo.simulation)
    finally:
        try:
            libsumo.close()
        except Exception:
            pass
        controller.close()
    data_path = out / "reservation_counterfactual_branches.jsonl"
    with data_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    manifest = {
        "schema_version": "sumo_reservation_counterfactual_branch_v1",
        "source_scenario_id": scenario_id,
        "seed": config.seed,
        "branch_point_count": branch_points,
        "unstable_branch_point_count": unstable_branch_points,
        "sample_count": len(rows),
        "horizon_steps": horizon_steps,
        "seed100_access_count": 0,
        "sumo_backend": "libsumo",
        "formal_route_sha256": _sha256(config.path("route_file")),
        "maximum_state_restore_error_by_field": maximum_restore_error_by_field,
        "state_restore_tolerance": {
            "x": 1.0e-2,
            "y": 1.0e-2,
            "speed": 1.0e-2,
            "acceleration": 0.05,
        },
        "eligible_for_reservation_counterfactual_aggregation": bool(
            rows and branch_points and len(rows) >= branch_points * 2
        ),
        "data_sha256": _sha256(data_path),
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    return manifest


def _probe_decision(controller: RuleController, now: float, libsumo: Any) -> dict[str, Any] | None:
    before = len(controller.rows["phase_decisions"])
    controller.decide_roadside(now, libsumo=libsumo)
    if len(controller.rows["phase_decisions"]) == before:
        return None
    return dict(controller.rows["phase_decisions"][-1])


def _lightweight_snapshot(controller: RuleController) -> RuleController:
    """Copy dynamic control state without quadratic growth from historical logs."""

    rows = controller.rows
    current_hdv = controller._current_hdv_decision_rows
    current_control = controller._current_control_rows
    try:
        controller.rows = {key: [] for key in rows}
        controller._current_hdv_decision_rows = []
        controller._current_control_rows = []
        return copy.deepcopy(controller)
    finally:
        controller.rows = rows
        controller._current_hdv_decision_rows = current_hdv
        controller._current_control_rows = current_control


def _feasible_candidate_ids(decision: dict[str, Any] | None) -> tuple[str, ...]:
    if decision is None:
        return ()
    mask = json.loads(str(decision.get("reservation_candidate_mask", "{}")))
    plans = json.loads(str(decision.get("reservation_candidate_plans", "{}")))
    return tuple(
        candidate_id
        for candidate_id, feasible in mask.items()
        if bool(feasible) and candidate_id in plans and plans[candidate_id]
    )


def _rollout(
    *,
    libsumo: Any,
    registry: VehicleRegistry,
    controller: RuleController,
    config: Any,
    initial_ids: tuple[str, ...],
    horizon: int,
    forced_candidate_id: str,
) -> dict[str, Any]:
    trajectory: list[dict[str, Any]] = []
    collisions: set[str] = set()
    teleports: set[str] = set()
    arrived_all: set[str] = set()
    crossed_initial: set[str] = set()
    waiting_integral = 0.0
    progress_meters = 0.0
    previous_distance = {
        vehicle_id: state.distance_to_stop_line
        for vehicle_id, state in controller.state_by_vehicle.items()
        if vehicle_id in initial_ids
    }
    last_arrived: list[str] = []
    last_teleported: list[str] = []
    last_collided: list[str] = []
    executed_candidate_id = ""
    for step in range(horizon):
        now = float(libsumo.simulation.getTime())
        states = read_libsumo_vehicle_states(
            libsumo, registry, config.junction_id
        )
        if step:
            controller.observe(
                simulation_time=now,
                vehicle_states=states,
                arrived=last_arrived,
                teleported=last_teleported,
                collided=last_collided,
                leader_info=_leader_info(libsumo, states),
            )
        controller.decide_roadside(now, libsumo=libsumo)
        if step == 0:
            executed_candidate_id = str(
                controller.rows["phase_decisions"][-1].get(
                    "selected_reservation_candidate_id", ""
                )
            )
            if executed_candidate_id != forced_candidate_id:
                raise UnstableReservationBranchPoint(
                    "Reservation branch did not execute the forced candidate: "
                    f"{forced_candidate_id} != {executed_candidate_id}"
                )
            controller.hierarchical_runtime = None
        if _due(
            now,
            controller.timing.vehicle_decision_interval,
            config.simulation_step,
        ):
            controller.decide_vehicles(now, libsumo=libsumo)
            controller.execute(libsumo, now)
        controller.tick_phase_time(config.simulation_step)
        libsumo.simulationStep()
        post_states = read_libsumo_vehicle_states(
            libsumo, registry, config.junction_id
        )
        post = {state.vehicle_id: state for state in post_states}
        for vehicle_id in initial_ids:
            state = post.get(vehicle_id)
            previous = previous_distance.get(vehicle_id)
            if state is None:
                continue
            current = state.distance_to_stop_line
            if previous is not None and current is not None:
                progress_meters += max(0.0, previous - current)
            if previous is not None and (
                state.inside_target_junction or current is None
            ):
                crossed_initial.add(vehicle_id)
            previous_distance[vehicle_id] = current
        waiting_integral += config.simulation_step * sum(
            math.log1p(max(0.0, state.waiting_time))
            for state in post_states
            if state.inside_target_junction
            or (
                state.distance_to_stop_line is not None
                and 0.0 <= state.distance_to_stop_line <= 50.0
            )
        )
        trajectory.append(
            {
                "step": step + 1,
                "simulation_time": float(libsumo.simulation.getTime()),
                "vehicles": [
                    post[vehicle_id].to_row()
                    for vehicle_id in initial_ids
                    if vehicle_id in post
                ],
            }
        )
        last_arrived = list(libsumo.simulation.getArrivedIDList())
        last_teleported = list(
            libsumo.simulation.getStartingTeleportIDList()
        ) + list(libsumo.simulation.getEndingTeleportIDList())
        last_collided = _safe_collision_ids(libsumo.simulation)
        arrived_all.update(last_arrived)
        teleports.update(last_teleported)
        collisions.update(last_collided)
    initial_arrived = arrived_all.intersection(initial_ids)
    return {
        "executed_candidate_id": executed_candidate_id,
        "trajectory": trajectory,
        "collision_ids": sorted(collisions),
        "teleport_ids": sorted(teleports),
        "arrived_initial_ids": sorted(initial_arrived),
        "crossed_initial_ids": sorted(crossed_initial),
        "progress_meters": float(progress_meters),
        "waiting_log_integral": float(waiting_integral),
    }


def _state_hash(states: tuple[VehicleState, ...]) -> str:
    payload = [
        (
            state.vehicle_id,
            state.vehicle_type,
            state.movement_id,
            state.x,
            state.y,
            state.speed,
            state.acceleration,
            state.distance_to_stop_line,
        )
        for state in sorted(states, key=lambda item: item.vehicle_id)
    ]
    return hashlib.sha256(
        json.dumps(payload, separators=(",", ":")).encode()
    ).hexdigest()


def _state_restore_errors(
    before: list[VehicleState], after: list[VehicleState]
) -> dict[str, float]:
    left = {item.vehicle_id: item for item in before}
    right = {item.vehicle_id: item for item in after}
    if set(left) != set(right):
        return {
            field: float("inf")
            for field in ("x", "y", "speed", "acceleration")
        }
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


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
