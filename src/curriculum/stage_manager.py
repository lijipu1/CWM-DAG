from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Mapping


CURRICULUM_STATE_SCHEMA = "hierarchical_curriculum_state_v1"


@dataclass(frozen=True)
class StageMetrics:
    episodes: int
    completion_rate: float
    collision_rate: float
    deadlock_rate: float
    abrupt_control_rate: float
    mean_delay_improvement: float
    long_tail_success_rate: float
    hard_error_count: int
    grant_consumption_rate: float = 1.0
    spawn_boundary_violation_rate: float = 0.0
    hdv_control_command_count: int = 0
    maximum_grants_per_decision: float = 0.0
    mean_grants_per_granting_decision: float = 0.0
    clearance_decision_fraction: float = 0.0
    parallel_grant_episode_rate: float = 0.0
    multi_movement_grant_episode_rate: float = 0.0
    roadside_model_episode_rate: float = 0.0
    vehicle_model_episode_rate: float = 0.0
    diffusion_episode_rate: float = 0.0
    vlm_episode_rate: float = 0.0
    paired_contract_episode_rate: float = 0.0
    paired_no_regression_episode_rate: float = 0.0
    safety_noninferiority_episode_rate: float = 0.0
    mean_icv_wait_improvement_seconds: float = 0.0
    mean_icv_time_loss_improvement_seconds: float = 0.0
    mean_critical_conflict_reduction: float = 0.0


@dataclass(frozen=True)
class StageSpec:
    stage_id: int
    name: str
    scenario_constraints: Mapping[str, object]
    minimum_episodes: int
    gates: Mapping[str, tuple[str, float]]


@dataclass(frozen=True)
class StageDecision:
    stage_id: int
    passed: bool
    failed_gates: tuple[str, ...]
    next_stage_id: int | None


class StageManager:
    def __init__(self, stages: tuple[StageSpec, ...] | None = None) -> None:
        self.stages = stages or default_stage_specs()
        if tuple(stage.stage_id for stage in self.stages) != tuple(range(1, len(self.stages) + 1)):
            raise ValueError("Curriculum stages must be contiguous and start at 1.")
        self.current_stage_id = 1
        self.history: list[dict[str, Any]] = []

    @property
    def current(self) -> StageSpec:
        return self.stages[self.current_stage_id - 1]

    def evaluate(self, metrics: StageMetrics) -> StageDecision:
        failures: list[str] = []
        if metrics.episodes < self.current.minimum_episodes:
            failures.append("minimum_episodes")
        if metrics.hard_error_count != 0:
            failures.append("hard_error_count")
        for field_name, (operator, threshold) in self.current.gates.items():
            value = float(getattr(metrics, field_name))
            if operator == "min" and value < threshold:
                failures.append(field_name)
            elif operator == "max" and value > threshold:
                failures.append(field_name)
            elif operator not in {"min", "max"}:
                raise ValueError(f"Unsupported gate operator: {operator}")
        passed = not failures
        next_stage = self.current_stage_id + 1 if passed and self.current_stage_id < len(self.stages) else None
        return StageDecision(self.current_stage_id, passed, tuple(sorted(set(failures))), next_stage)

    def advance(self, decision: StageDecision) -> StageSpec:
        if decision.stage_id != self.current_stage_id or not decision.passed:
            raise ValueError("Only a passing decision for the current stage can advance the curriculum.")
        history_item = asdict(decision)
        history_item["failed_gates"] = list(decision.failed_gates)
        self.history.append(history_item)
        if decision.next_stage_id is not None:
            self.current_stage_id = decision.next_stage_id
        return self.current

    def state_dict(self) -> dict[str, Any]:
        return {
            "schema_version": CURRICULUM_STATE_SCHEMA,
            "current_stage_id": self.current_stage_id,
            "stage_ids": [stage.stage_id for stage in self.stages],
            "history": list(self.history),
        }

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(json.dumps(self.state_dict(), indent=2, sort_keys=True), encoding="utf-8")
        temporary.replace(path)

    @classmethod
    def restore(cls, path: Path, stages: tuple[StageSpec, ...] | None = None) -> "StageManager":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("schema_version") != CURRICULUM_STATE_SCHEMA:
            raise ValueError("Unsupported curriculum state schema.")
        manager = cls(stages)
        if payload.get("stage_ids") != [stage.stage_id for stage in manager.stages]:
            raise ValueError("Curriculum stage definitions changed since checkpoint creation.")
        current = int(payload.get("current_stage_id", 0))
        if not 1 <= current <= len(manager.stages):
            raise ValueError("Invalid restored curriculum stage.")
        manager.current_stage_id = current
        manager.history = list(payload.get("history", []))
        return manager


def default_stage_specs() -> tuple[StageSpec, ...]:
    return (
        StageSpec(
            1,
            "single_icv_motion_and_grant",
            {
                "icv_count": 1,
                "hdv_count": 0,
                "fixed_icv_penetration": 1.0,
                "movement_set": ["E_S"],
                "control_zone_distance_m": 50.0,
                "spawn_distance_to_stop_line_m": 65.0,
            },
            100,
            {
                "completion_rate": ("min", 1.0),
                "collision_rate": ("max", 0.0),
                "abrupt_control_rate": ("max", 0.0),
                "grant_consumption_rate": ("min", 1.0),
                "spawn_boundary_violation_rate": ("max", 0.0),
                "vehicle_model_episode_rate": ("min", 1.0),
            },
        ),
        StageSpec(
            2,
            "nonconflicting_icv_platoon_service",
            {
                "fixed_icv_penetration": 1.0,
                "movement_set": ["E_S", "W_S"],
                "conflicting_flow": False,
                "batch_grants_per_movement": 6,
            },
            200,
            {
                "completion_rate": ("min", 0.98),
                "collision_rate": ("max", 0.0),
                "deadlock_rate": ("max", 0.01),
                "grant_consumption_rate": ("min", 0.95),
                "maximum_grants_per_decision": ("min", 2.0),
                "mean_grants_per_granting_decision": ("min", 1.10),
                "clearance_decision_fraction": ("max", 0.15),
                "parallel_grant_episode_rate": ("min", 0.90),
                "multi_movement_grant_episode_rate": ("min", 0.90),
                "roadside_model_episode_rate": ("min", 1.0),
                "vehicle_model_episode_rate": ("min", 1.0),
            },
        ),
        StageSpec(
            3,
            "native_hdv_sparse_mixed_traffic",
            {
                "target_vehicles_per_hour": 1400,
                "arrival_process": "weibull_dynamic",
                "fixed_icv_penetration": 0.10,
                "hdv_policy": "sumo_native",
            },
            300,
            {
                "collision_rate": ("max", 0.0),
                "deadlock_rate": ("max", 0.01),
                "hdv_control_command_count": ("max", 0.0),
                "grant_consumption_rate": ("min", 0.90),
                "completion_rate": ("min", 0.98),
                "spawn_boundary_violation_rate": ("max", 0.0),
                "roadside_model_episode_rate": ("min", 1.0),
                "vehicle_model_episode_rate": ("min", 1.0),
                "paired_contract_episode_rate": ("min", 1.0),
                "paired_no_regression_episode_rate": ("min", 1.0),
                "safety_noninferiority_episode_rate": ("min", 1.0),
                "mean_icv_wait_improvement_seconds": ("min", 0.0),
            },
        ),
        StageSpec(
            4,
            "roadside_coordination_fixed_20_percent",
            {
                "target_vehicles_per_hour": 1400,
                "arrival_process": "weibull_dynamic",
                "fixed_icv_penetration": 0.20,
                "hdv_policy": "sumo_native",
                "diffusion_required": True,
            },
            500,
            {
                "collision_rate": ("max", 0.0),
                "deadlock_rate": ("max", 0.01),
                "grant_consumption_rate": ("min", 0.90),
                "mean_delay_improvement": ("min", 0.02),
                "completion_rate": ("min", 0.98),
                "roadside_model_episode_rate": ("min", 1.0),
                "vehicle_model_episode_rate": ("min", 1.0),
                "diffusion_episode_rate": ("min", 1.0),
                "paired_contract_episode_rate": ("min", 1.0),
                "paired_no_regression_episode_rate": ("min", 1.0),
                "safety_noninferiority_episode_rate": ("min", 1.0),
                "mean_icv_wait_improvement_seconds": ("min", 0.02),
                "mean_critical_conflict_reduction": ("min", 0.0),
            },
        ),
        StageSpec(
            5,
            "roadside_coordination_fixed_40_percent",
            {
                "target_vehicles_per_hour": 1400,
                "arrival_process": "weibull_dynamic",
                "fixed_icv_penetration": 0.40,
                "hdv_policy": "sumo_native",
                "diffusion_required": True,
            },
            500,
            {
                "collision_rate": ("max", 0.0),
                "deadlock_rate": ("max", 0.01),
                "grant_consumption_rate": ("min", 0.90),
                "mean_delay_improvement": ("min", 0.05),
                "completion_rate": ("min", 0.98),
                "roadside_model_episode_rate": ("min", 1.0),
                "vehicle_model_episode_rate": ("min", 1.0),
                "diffusion_episode_rate": ("min", 1.0),
                "paired_contract_episode_rate": ("min", 1.0),
                "paired_no_regression_episode_rate": ("min", 1.0),
                "safety_noninferiority_episode_rate": ("min", 1.0),
                "mean_icv_wait_improvement_seconds": ("min", 0.05),
                "mean_critical_conflict_reduction": ("min", 0.0),
            },
        ),
        StageSpec(
            6,
            "roadside_coordination_fixed_60_percent",
            {
                "target_vehicles_per_hour": 1400,
                "arrival_process": "weibull_dynamic",
                "fixed_icv_penetration": 0.60,
                "hdv_policy": "sumo_native",
                "diffusion_required": True,
            },
            500,
            {
                "collision_rate": ("max", 0.0),
                "deadlock_rate": ("max", 0.01),
                "grant_consumption_rate": ("min", 0.90),
                "mean_delay_improvement": ("min", 0.08),
                "completion_rate": ("min", 0.98),
                "roadside_model_episode_rate": ("min", 1.0),
                "vehicle_model_episode_rate": ("min", 1.0),
                "diffusion_episode_rate": ("min", 1.0),
                "paired_contract_episode_rate": ("min", 1.0),
                "paired_no_regression_episode_rate": ("min", 1.0),
                "safety_noninferiority_episode_rate": ("min", 1.0),
                "mean_icv_wait_improvement_seconds": ("min", 0.10),
                "mean_critical_conflict_reduction": ("min", 0.0),
            },
        ),
        StageSpec(
            7,
            "roadside_coordination_fixed_80_percent",
            {
                "target_vehicles_per_hour": 1400,
                "arrival_process": "weibull_dynamic",
                "fixed_icv_penetration": 0.80,
                "hdv_policy": "sumo_native",
                "diffusion_required": True,
            },
            500,
            {
                "collision_rate": ("max", 0.0),
                "deadlock_rate": ("max", 0.01),
                "grant_consumption_rate": ("min", 0.90),
                "mean_delay_improvement": ("min", 0.10),
                "completion_rate": ("min", 0.98),
                "roadside_model_episode_rate": ("min", 1.0),
                "vehicle_model_episode_rate": ("min", 1.0),
                "diffusion_episode_rate": ("min", 1.0),
                "paired_contract_episode_rate": ("min", 1.0),
                "paired_no_regression_episode_rate": ("min", 1.0),
                "safety_noninferiority_episode_rate": ("min", 1.0),
                "mean_icv_wait_improvement_seconds": ("min", 0.15),
                "mean_critical_conflict_reduction": ("min", 0.0),
            },
        ),
        StageSpec(
            8,
            "roadside_coordination_fixed_100_percent_long_tail",
            {
                "target_vehicles_per_hour": 1400,
                "arrival_process": "weibull_dynamic",
                "fixed_icv_penetration": 1.00,
                "hdv_policy": "sumo_native",
                "diffusion_required": True,
                "vlm_required": True,
                "long_tail_scenarios": True,
            },
            500,
            {
                "collision_rate": ("max", 0.0),
                "deadlock_rate": ("max", 0.01),
                "grant_consumption_rate": ("min", 0.90),
                "long_tail_success_rate": ("min", 0.95),
                "mean_delay_improvement": ("min", 0.12),
                "completion_rate": ("min", 0.98),
                "roadside_model_episode_rate": ("min", 1.0),
                "vehicle_model_episode_rate": ("min", 1.0),
                "diffusion_episode_rate": ("min", 1.0),
                "vlm_episode_rate": ("min", 1.0),
                "paired_contract_episode_rate": ("min", 1.0),
                "paired_no_regression_episode_rate": ("min", 1.0),
                "safety_noninferiority_episode_rate": ("min", 1.0),
                "mean_icv_wait_improvement_seconds": ("min", 0.20),
                "mean_critical_conflict_reduction": ("min", 0.0),
            },
        ),
    )
