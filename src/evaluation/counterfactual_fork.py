"""Counterfactual forking of a running controlled SUMO episode (offline tool).

At chosen decision times the live simulation is saved with ``saveState``.
Each branch starts a fresh SUMO instance in a separate process, runs a
*copy* of the controller (optionally
with an intervention applied every decision step) for a fixed horizon and
records outcomes; the main simulation is never reloaded or advanced by a
branch. Repeated in-process loadState is not a reliable reset in the
installed libsumo version.

This is a research instrument only: branch steps write to separate outputs.
SSM device history is not checkpointed, so branch safety logs cannot replace
full-episode acceptance. It answers
"what would have happened if, at this moment, the controller had acted
differently", including the reactions of human-driven vehicles, which an
analytical planner cannot know.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from src.baselines.rule_episode_runner import _due, _leader_info, _safe_collision_ids
from src.env.state_reader import read_libsumo_vehicle_states
from src.env.vehicle_registry import VehicleRegistry
from src.network.runtime_geometry import load_runtime_movement_map

# Large append-only logs that branches must not copy or extend.
_HEAVY_ATTRIBUTES = (
    "rows",
    "plan_log_rows",
    "hdv_track_rows",
    "hdv_interval_rows",
    "parameter_trace",
    "rl_log",
)
# Shared read-only objects (identity is kept in the copy).
_SHARED_ATTRIBUTES = (
    "geometry",
    "movement_map",
    "conflict_matrix",
    "phase_library",
    "hdv_rule_config",
    "rule_config",
    "project_root",
    "audit_dir",
)

Intervention = Callable[[Any, Any, float], None]


@dataclass
class Branch:
    name: str
    intervention: Intervention | None = None
    # Applied once right after the state is loaded (e.g. controller flags).
    prepare: Callable[[Any, Any, float], None] | None = None
    meta: dict[str, Any] = field(default_factory=dict)
    # Runs before observe/plan, so expiring an override cannot leak into the
    # next action. The older intervention callback intentionally runs later.
    before_decision: Intervention | None = None


def clone_controller(controller: Any) -> Any:
    """Copy the controller's decision state without its logs or LLM hooks."""

    saved = {name: getattr(controller, name) for name in _HEAVY_ATTRIBUTES if hasattr(controller, name)}
    hooks = {
        name: getattr(controller, name)
        for name in ("supervisor_hook", "arbiter_hook", "hierarchical_runtime")
        if hasattr(controller, name)
    }
    try:
        for name, value in saved.items():
            if isinstance(value, dict):
                setattr(controller, name, {key: [] for key in value} if name == "rows" else {})
            else:
                setattr(controller, name, [])
        for name in hooks:
            setattr(controller, name, None)
        memo = {
            id(getattr(controller, name)): getattr(controller, name)
            for name in _SHARED_ATTRIBUTES
            if getattr(controller, name, None) is not None
        }
        twin = copy.deepcopy(controller, memo)
    finally:
        for name, value in {**saved, **hooks}.items():
            setattr(controller, name, value)
    return twin


def reapply_traci_state(controller: Any, libsumo: Any) -> None:
    """Re-send cached per-vehicle TraCI modes after ``loadState``."""

    for vehicle_id, mode in dict(getattr(controller, "speed_modes", {})).items():
        try:
            libsumo.vehicle.setSpeedMode(vehicle_id, int(mode))
        except Exception:
            pass


class CounterfactualForkHook:
    """Scenario hook for :meth:`RuleEpisodeRunner.run`.

    ``planner(controller, simulation_time, libsumo)`` returns the branches to
    run at this time (an empty sequence means no fork).  ``on_result`` gets
    one record per fork with every branch's outcome.
    """

    def __init__(
        self,
        *,
        state_dir: Path,
        horizon_s: float,
        planner: Callable[[Any, float, Any], Sequence[Branch]],
        on_result: Callable[[dict[str, Any]], None],
        track: Callable[[Any, Any, float], Mapping[str, Any]] | None = None,
    ) -> None:
        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.horizon_s = float(horizon_s)
        self.planner = planner
        self.on_result = on_result
        self.track = track
        self.registry: VehicleRegistry | None = None
        self.config: Any = None
        self.decision_interval = 0.2
        self.forks = 0
        self.branch_steps = 0

    # -------------------------------------------------------------- hook API
    def on_start(self, *, libsumo: Any, controller: Any, config: Any) -> None:
        self.config = config
        movement_map = load_runtime_movement_map(
            config.path("movement_map"), config.path("net_file"), config.junction_id
        )
        self.registry = VehicleRegistry(movement_map, config.path("route_file"))
        self.decision_interval = float(controller.timing.vehicle_decision_interval)

    def before_observe(self, *, libsumo: Any, simulation_time: float, states: Any, controller: Any) -> None:
        if not _due(simulation_time, self.decision_interval, self.config.simulation_step):
            return
        # The main controller has not observed this step yet; the planner
        # sees its state as of the previous decision.
        branches = list(self.planner(controller, simulation_time, libsumo))
        if not branches:
            return
        path = self.state_dir / "fork.state.xml.gz"
        libsumo.simulation.saveState(str(path))
        # Serialize only this offline research workload. A spawned Python
        # process has no inherited SUMO output handles or native state.
        import cloudpickle

        initial_events = {
            "arrived": list(libsumo.simulation.getArrivedIDList()),
            "teleported": list(libsumo.simulation.getStartingTeleportIDList())
            + list(libsumo.simulation.getEndingTeleportIDList()),
            "collided": _safe_collision_ids(libsumo.simulation),
        }
        payload_path = self.state_dir / "branch_input.pkl"
        result_path = self.state_dir / "branch_result.json"
        payload = dict(config=self.config, controller=clone_controller(controller),
                       branches=branches, track=self.track, start=simulation_time,
                       horizon_s=self.horizon_s, state_path=path.resolve(),
                       initial_events=initial_events,
                       policy_context=list(getattr(controller,'rl_log',[])[-16:]))
        with payload_path.open("wb") as fh:
            cloudpickle.dump(payload, fh)
        result_path.unlink(missing_ok=True)
        try:
            with (self.state_dir / "worker.log").open("a") as log:
                subprocess.run(
                    [sys.executable, "-m", "src.evaluation.counterfactual_worker",
                     str(payload_path.resolve()), str(result_path.resolve())],
                    cwd=controller.project_root, stdout=log, stderr=subprocess.STDOUT,
                    check=True, timeout=max(600, len(branches) * 300),
                )
            record = json.loads(result_path.read_text(encoding="utf-8"))
        finally:
            payload_path.unlink(missing_ok=True)
        self.branch_steps += record.pop("branch_steps")
        self.forks += 1
        self.on_result(record)

    def audit(self) -> dict[str, Any]:
        return {"forks": self.forks, "branch_steps": self.branch_steps,
                "horizon_s": self.horizon_s, "backend": "isolated_restart_v1"}

    # --------------------------------------------------------------- branch
    def _run_branch(self, libsumo: Any, controller: Any, branch: Branch, start: float,
                    initial_events: dict[str, Any] | None = None) -> dict[str, Any]:
        assert self.registry is not None
        step = float(self.config.simulation_step)
        junction = self.config.junction_id
        time_loss: dict[str, float] = {}
        initial_loss = {vid: float(libsumo.vehicle.getTimeLoss(vid))
                        for vid in libsumo.vehicle.getIDList()}
        first_inside: dict[str, float] = {}
        arrived_ids: list[str] = []
        collided: set[str] = set()
        last = initial_events or {"arrived": [], "teleported": [], "collided": []}
        traces: list[dict[str, Any]] = []
        end = start + self.horizon_s
        while True:
            now = float(libsumo.simulation.getTime())
            if now >= end - 1.0e-9:
                break
            states = read_libsumo_vehicle_states(libsumo, self.registry, junction)
            for state in states:
                vid = state.vehicle_id
                try:
                    loss = float(libsumo.vehicle.getTimeLoss(vid))
                except Exception:
                    continue
                initial_loss.setdefault(vid, 0.0)
                time_loss[vid] = loss
                if state.inside_target_junction:
                    first_inside.setdefault(vid, now)
            if branch.before_decision is not None:
                branch.before_decision(controller, libsumo, now)
            controller.observe(
                simulation_time=now,
                vehicle_states=states,
                arrived=last["arrived"],
                teleported=last["teleported"],
                collided=last["collided"],
                leader_info=_leader_info(libsumo, states),
            )
            controller.decide_roadside(now, libsumo=libsumo)
            if _due(now, self.decision_interval, step):
                controller.decide_vehicles(now, libsumo=libsumo)
                if branch.intervention is not None:
                    branch.intervention(controller, libsumo, now)
                controller.execute(libsumo, now)
            if self.track is not None:
                traces.append({"t": round(now, 2), **self.track(controller, libsumo, now)})
            controller.tick_phase_time(step)
            libsumo.simulationStep()
            self.branch_steps += 1
            arrived = list(libsumo.simulation.getArrivedIDList())
            arrived_ids.extend(arrived)
            hit = _safe_collision_ids(libsumo.simulation)
            collided.update(hit)
            last = {
                "arrived": arrived,
                "teleported": list(libsumo.simulation.getStartingTeleportIDList())
                + list(libsumo.simulation.getEndingTeleportIDList()),
                "collided": hit,
            }
        if self.track is not None:
            now = float(libsumo.simulation.getTime())
            traces.append({"t": round(now, 2), **self.track(controller, libsumo, now)})
        added = {vid: time_loss[vid] - initial_loss[vid] for vid in time_loss}
        return {
            "added_time_loss": added,
            "initial_time_loss": initial_loss,
            "end_time": float(libsumo.simulation.getTime()),
            "remaining_ids": list(libsumo.vehicle.getIDList()),
            "outcome_scope": "finite_horizon_not_final_return",
            "first_inside_time": first_inside,
            "arrived": arrived_ids,
            "collisions": sorted(collided),
            "trace": traces,
        }


def write_jsonl(path: Path) -> Callable[[dict[str, Any]], None]:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("", encoding="utf-8")

    def sink(record: dict[str, Any]) -> None:
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, default=str) + "\n")

    return sink


__all__ = [
    "Branch",
    "CounterfactualForkHook",
    "clone_controller",
    "reapply_traci_state",
    "write_jsonl",
]
