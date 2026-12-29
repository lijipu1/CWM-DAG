from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import shutil
from typing import Any, Mapping, Sequence

import numpy as np
import yaml

from src.baselines.rule_episode_runner import RuleEpisodeRunner
from src.control.joint_coordination import TeacherJointIntentProvider
from src.control.joint_coordination_controller import (
    JointCoordinationController,
    _joint_config_from_rule_config,
)
from src.control.joint_counterfactual_planner_runtime import (
    JointCounterfactualPlannerConfig,
    JointCounterfactualPlannerIntentProvider,
)
from src.control.joint_runtime import (
    DreamerJointIntentProvider,
    ProtectedJointCanaryConfig,
    ProtectedJointCanaryIntentProvider,
)
from src.training.joint_shadow_gate import (
    JOINT_COUNTERFACTUAL_PLANNER_SHADOW_GATE_SCHEMA,
    JOINT_SELF_RECURRENT_SHADOW_GATE_SCHEMA,
)
from src.training.supervisor import SupervisorConfig, TrainingSupervisor
from src.traffic.joint_seed_contract import (
    JOINT_RISK_V2_DESIGN_SEED,
    JOINT_RISK_V2_FORMAL_GATE_SEED,
    JOINT_RISK_V2_GRADIENT_SEEDS,
    validate_joint_seed_access,
)


JOINT_PROTECTED_CANARY_SCHEMA = "joint_dreamerv3_protected_timing_canary_v1"
JOINT_COUNTERFACTUAL_PROTECTED_CANARY_SCHEMA = (
    "joint_dreamerv3_actor_twin_q_protected_timing_canary_v1"
)

# Parallel conflict-free reservations are the purpose of Joint control, so the
# corresponding informational counter is deliberately absent from this list.
ZERO_HARD_COUNTERS = (
    "clearance_violation_count",
    "collision_count",
    "deadlock_count",
    "duplicate_active_grant_count",
    "emergency_priority_violation_count",
    "expired_grant_enter_count",
    "hdv_received_icv_grant_count",
    "hierarchical_invalid_phase_count",
    "inside_vehicle_returned_to_wait_count",
    "invalid_grant_count",
    "phase_hold_violation_count",
    "safety_gate_bypass_count",
    "teleport_count",
    "unauthorized_stopline_crossing_count",
    "unsafe_icv_speed_mode_count",
    "wait_motion_action_leakage_count",
    "wait_vehicle_motion_proxy_call_count",
    "wrong_control_mode_count",
)


@dataclass(frozen=True)
class JointProtectedCanaryGateConfig:
    minimum_completion_rate: float = 0.95
    minimum_model_timing_execution_rate: float = 0.05
    minimum_material_timing_execution_count: int = 1
    maximum_target_time_difference_seconds: float = 2.0
    maximum_target_delay_vs_teacher_seconds: float = 0.0
    maximum_average_wait_ratio: float = 1.10
    maximum_average_delay_ratio: float = 1.10
    maximum_travel_time_ratio: float = 1.10
    minimum_throughput_ratio: float = 0.95
    minimum_no_stop_rate_ratio: float = 0.75
    maximum_avoidable_icv_wait_seconds: float = 1.0
    additive_time_tolerance_seconds: float = 0.25

    def __post_init__(self) -> None:
        probabilities = (
            self.minimum_completion_rate,
            self.minimum_model_timing_execution_rate,
            self.minimum_throughput_ratio,
            self.minimum_no_stop_rate_ratio,
        )
        if any(not 0.0 <= value <= 1.0 for value in probabilities):
            raise ValueError("Joint canary probability/rate gates must be in [0, 1].")
        if (
            min(
                self.minimum_material_timing_execution_count,
                self.maximum_target_time_difference_seconds,
                self.maximum_target_delay_vs_teacher_seconds,
                self.maximum_average_wait_ratio,
                self.maximum_average_delay_ratio,
                self.maximum_travel_time_ratio,
                self.maximum_avoidable_icv_wait_seconds,
                self.additive_time_tolerance_seconds,
            )
            < 0.0
        ):
            raise ValueError("Joint canary bounds must be non-negative.")


def evaluate_joint_protected_canary_episode(
    summary: Mapping[str, Any],
    teacher_summary: Mapping[str, Any],
    route_contract: Mapping[str, Any],
    gate: JointProtectedCanaryGateConfig,
) -> dict[str, Any]:
    audit = summary.get("joint_policy_audit") or {}
    runtime = audit.get("model_runtime_audit") or {}
    surrogate = summary.get("surrogate_safety") or {}
    hard_counters = summary.get("hard_counters") or {}
    active = int(audit.get("active_selection_count", 0))
    executions = int(audit.get("model_timing_execution_count", 0))
    material_executions = int(audit.get("model_material_timing_execution_count", 0))
    execution_rate = executions / max(active, 1)
    teacher_no_stop = float(teacher_summary.get("joint_no_stop_plan_rate", 0.0))
    canary_no_stop = float(summary.get("joint_no_stop_plan_rate", 0.0))

    wait_ratio = _ratio(
        summary.get("average_waiting_time"),
        teacher_summary.get("average_waiting_time"),
    )
    delay_ratio = _ratio(
        summary.get("average_delay"), teacher_summary.get("average_delay")
    )
    travel_ratio = _ratio(
        summary.get("travel_time"), teacher_summary.get("travel_time")
    )
    throughput_ratio = _ratio(
        summary.get("throughput_vph"), teacher_summary.get("throughput_vph")
    )
    time_tolerance = gate.additive_time_tolerance_seconds
    wait_bound = (
        gate.maximum_average_wait_ratio
        * float(teacher_summary.get("average_waiting_time", 0.0))
        + time_tolerance
    )
    delay_bound = (
        gate.maximum_average_delay_ratio
        * float(teacher_summary.get("average_delay", 0.0))
        + time_tolerance
    )
    travel_bound = (
        gate.maximum_travel_time_ratio * float(teacher_summary.get("travel_time", 0.0))
        + time_tolerance
    )
    checks = {
        "exact_paired_route": bool(route_contract.get("passed", False)),
        "episode_completed": not bool(summary.get("training_terminated_early", True)),
        "no_supervision_failure": summary.get("supervision_failure") is None,
        "completion_rate": float(summary.get("completion_rate", 0.0))
        >= max(
            gate.minimum_completion_rate,
            float(teacher_summary.get("completion_rate", 0.0)),
        ),
        "collision_free": int(summary.get("collision_count", 1)) == 0,
        "teleport_free": int(summary.get("teleport_count", 1)) == 0,
        "deadlock_free": int(summary.get("deadlock_count", 1)) == 0,
        "all_hard_control_counters_zero": all(
            int(hard_counters.get(key, 1)) == 0 for key in ZERO_HARD_COUNTERS
        ),
        "no_control_attributed_emergency_braking": int(
            summary.get("control_attributed_emergency_braking_count", 1)
        )
        == 0,
        "geometry_safety_available": bool(
            surrogate.get("geometry_validation_available", False)
        ),
        "no_control_relevant_critical_icv_encounter": int(
            surrogate.get(
                "icv_involved_teacher_gate_critical_encounter_count",
                surrogate.get(
                    "icv_involved_control_relevant_critical_encounter_count", 1
                ),
            )
        )
        == 0,
        "no_unnecessary_icv_wait": int(summary.get("unnecessary_wait_count", 1)) == 0,
        "no_icv_starvation": int(summary.get("icv_starvation_vehicle_count", 1)) == 0,
        "bounded_avoidable_icv_wait": float(
            summary.get("maximum_avoidable_icv_request_wait_seconds", float("inf"))
        )
        <= gate.maximum_avoidable_icv_wait_seconds,
        "no_spawn_boundary_violation": int(
            summary.get("spawn_boundary_violation_count", 1)
        )
        == 0,
        "no_joint_model_error": int(summary.get("joint_model_error_count", 1)) == 0,
        "no_joint_diffusion_error": int(summary.get("joint_diffusion_error_count", 1))
        == 0,
        "no_joint_vlm_error": int(summary.get("joint_vlm_error_count", 1)) == 0,
        "no_service_order_inversion": int(
            summary.get("joint_service_order_inversion_count", 1)
        )
        == 0,
        "protected_canary_policy_active": (
            audit.get("policy") == "joint_dreamerv3_protected_timing_canary_v1"
            and not bool(audit.get("read_only_shadow", True))
            and audit.get("executed_policy")
            == "protected_dreamerv3_timing_or_teacher_fallback"
        ),
        "teacher_speed_anchor_active": (
            audit.get("speed_control_source") == "teacher_projected_feasible_speed"
        ),
        "actor_checkpoint_remains_unapproved": (
            bool(audit.get("model_checkpoint_remains_unapproved", False))
            and not bool(runtime.get("actor_approved", True))
            and not bool(runtime.get("online_control_allowed", True))
            and bool(runtime.get("shadow_checkpoint_allowed", False))
        ),
        "no_canary_runtime_error": int(audit.get("hard_error_count", 1)) == 0,
        "model_evaluated_on_every_selection": int(audit.get("model_proposal_count", -1))
        == int(audit.get("selection_count", -2)),
        "every_model_proposal_committed": int(audit.get("model_commit_count", -1))
        == int(audit.get("model_proposal_count", -2)),
        "active_selection_accounting": (
            executions + int(audit.get("teacher_fallback_count", -1)) == active
        ),
        "model_timing_executed": executions > 0,
        "model_material_timing_executed": material_executions
        >= gate.minimum_material_timing_execution_count,
        "minimum_model_timing_execution_rate": execution_rate
        >= gate.minimum_model_timing_execution_rate,
        "executed_target_time_bounded": float(
            audit.get("maximum_executed_target_time_difference_seconds", float("inf"))
        )
        <= gate.maximum_target_time_difference_seconds + 1.0e-9,
        "no_executed_target_delay_regression": float(
            audit.get(
                "maximum_executed_target_delay_vs_teacher_seconds",
                float("inf"),
            )
        )
        <= gate.maximum_target_delay_vs_teacher_seconds + 1.0e-9,
        "no_direct_policy_sumo_commands": int(audit.get("sumo_command_count", -1)) == 0,
        "actual_action_feedback_contract": bool(
            audit.get("actual_action_feedback_to_rssm", False)
        )
        and bool(audit.get("actual_action_feedback_to_actor_continuity", False)),
        "average_wait_noninferior": float(
            summary.get("average_waiting_time", float("inf"))
        )
        <= wait_bound,
        "average_delay_noninferior": float(summary.get("average_delay", float("inf")))
        <= delay_bound,
        "travel_time_noninferior": float(summary.get("travel_time", float("inf")))
        <= travel_bound,
        "throughput_noninferior": throughput_ratio >= gate.minimum_throughput_ratio,
        "no_stop_coordination_noninferior": (
            teacher_no_stop <= 1.0e-9
            or canary_no_stop >= gate.minimum_no_stop_rate_ratio * teacher_no_stop
        ),
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "failed_checks": sorted(key for key, passed in checks.items() if not passed),
        "metrics": {
            "completion_rate": float(summary.get("completion_rate", 0.0)),
            "model_timing_execution_count": executions,
            "model_material_timing_execution_count": material_executions,
            "model_timing_execution_rate": execution_rate,
            "model_executed_target_advance_seconds": float(
                audit.get("model_executed_target_advance_seconds", 0.0)
            ),
            "model_executed_target_absolute_change_seconds": float(
                audit.get("model_executed_target_absolute_change_seconds", 0.0)
            ),
            "model_material_target_advance_count": int(
                audit.get("model_material_target_advance_count", 0)
            ),
            "model_material_target_delay_count": int(
                audit.get("model_material_target_delay_count", 0)
            ),
            "teacher_fallback_count": int(audit.get("teacher_fallback_count", 0)),
            "maximum_executed_target_time_difference_seconds": float(
                audit.get("maximum_executed_target_time_difference_seconds", 0.0)
            ),
            "average_waiting_time": float(summary.get("average_waiting_time", 0.0)),
            "teacher_average_waiting_time": float(
                teacher_summary.get("average_waiting_time", 0.0)
            ),
            "average_wait_ratio": wait_ratio,
            "average_delay_ratio": delay_ratio,
            "travel_time_ratio": travel_ratio,
            "throughput_ratio": throughput_ratio,
            "joint_no_stop_plan_rate": canary_no_stop,
            "teacher_joint_no_stop_plan_rate": teacher_no_stop,
            "maximum_avoidable_icv_request_wait_seconds": float(
                summary.get("maximum_avoidable_icv_request_wait_seconds", 0.0)
            ),
        },
    }


def run_joint_protected_canary(
    *,
    project_root: Path,
    base_config_path: Path,
    teacher_root: Path,
    paired_baseline_root: Path | None = None,
    world_model_checkpoint: Path,
    actor_checkpoint: Path,
    shadow_gate_path: Path,
    output_dir: Path,
    seeds: Sequence[int],
    gate: JointProtectedCanaryGateConfig | None = None,
    counterfactual_planner: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    project_root = Path(project_root).resolve()
    base_config_path = Path(base_config_path).resolve()
    teacher_root = Path(teacher_root).resolve()
    paired_baseline_root = (
        teacher_root
        if paired_baseline_root is None
        else Path(paired_baseline_root).resolve()
    )
    world_model_checkpoint = Path(world_model_checkpoint).resolve()
    actor_checkpoint = Path(actor_checkpoint).resolve()
    shadow_gate_path = Path(shadow_gate_path).resolve()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    gate = gate or JointProtectedCanaryGateConfig()
    seed_values = tuple(int(seed) for seed in seeds)
    if not seed_values or len(set(seed_values)) != len(seed_values):
        raise ValueError("Joint protected canary seeds must be nonempty and unique.")
    for seed in seed_values:
        validate_joint_seed_access(seed, allowed_seeds=JOINT_RISK_V2_GRADIENT_SEEDS)
    if JOINT_RISK_V2_DESIGN_SEED in seed_values:
        raise RuntimeError("Design seed 67 is sealed during protected canary.")
    if JOINT_RISK_V2_FORMAL_GATE_SEED in seed_values:
        raise RuntimeError("Formal seed 73 is sealed during protected canary.")
    counterfactual_planner = dict(counterfactual_planner or {})
    counterfactual_planner_enabled = bool(counterfactual_planner)
    if counterfactual_planner_enabled and "critic_checkpoint" not in (
        counterfactual_planner
    ):
        raise ValueError(
            "Counterfactual protected canary requires a Critic checkpoint."
        )

    base = yaml.safe_load(base_config_path.read_text(encoding="utf-8"))
    if not isinstance(base, dict):
        raise ValueError("Joint canary base config must be a mapping.")
    activation = _activation_review(
        teacher_root=teacher_root,
        world_model_checkpoint=world_model_checkpoint,
        actor_checkpoint=actor_checkpoint,
        shadow_gate_path=shadow_gate_path,
        required_shadow_seeds=seed_values,
        counterfactual_critic_checkpoint=(
            Path(counterfactual_planner["critic_checkpoint"])
            if counterfactual_planner_enabled
            else None
        ),
    )
    if not activation["ready_for_protected_canary"]:
        raise RuntimeError(
            f"Joint protected canary activation failed: {activation['checks']}"
        )
    (output_dir / "activation_review.json").write_text(
        json.dumps(activation, indent=2, sort_keys=True), encoding="utf-8"
    )

    episodes: list[dict[str, Any]] = []
    runner = RuleEpisodeRunner(project_root)
    for seed in seed_values:
        seed_dir = output_dir / f"seed_{seed}"
        sumo_dir = seed_dir / "sumo"
        teacher_seed_dir = paired_baseline_root / f"seed_{seed}"
        source_route = teacher_seed_dir / "traffic.rou.xml"
        source_generation = teacher_seed_dir / "traffic_generation_summary.json"
        teacher_summary_path = teacher_seed_dir / "sumo" / "episode_summary.json"
        _require_files((source_route, source_generation, teacher_summary_path))
        seed_dir.mkdir(parents=True, exist_ok=True)
        route_path = seed_dir / "traffic.rou.xml"
        generation_path = seed_dir / "traffic_generation_summary.json"
        shutil.copy2(source_route, route_path)
        shutil.copy2(source_generation, generation_path)
        route_contract = _paired_route_contract(
            source_route=source_route,
            source_generation=source_generation,
            canary_route=route_path,
            canary_generation=generation_path,
            expected_seed=seed,
        )
        raw = _canary_seed_config(
            base,
            seed=seed,
            route_path=route_path,
            generation_path=generation_path,
            sumo_dir=sumo_dir,
        )
        config_path = seed_dir / "joint_protected_canary_config.yaml"
        config_path.write_text(
            yaml.safe_dump(raw, allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )

        def controller_factory(**kwargs: Any) -> JointCoordinationController:
            config = _joint_config_from_rule_config(kwargs["rule_config"])
            model = DreamerJointIntentProvider.from_checkpoints(
                world_model_checkpoint=world_model_checkpoint,
                actor_checkpoint=actor_checkpoint,
                config=config,
                allow_shadow_checkpoint=True,
            )
            if counterfactual_planner_enabled:
                model = JointCounterfactualPlannerIntentProvider(
                    model_provider=model,
                    critic_checkpoint=Path(counterfactual_planner["critic_checkpoint"]),
                    trajectory_mean_checkpoint=(
                        Path(counterfactual_planner["trajectory_mean_checkpoint"])
                        if counterfactual_planner.get("trajectory_mean_checkpoint")
                        else None
                    ),
                    config=JointCounterfactualPlannerConfig(
                        maximum_conflict_pairs=int(
                            counterfactual_planner.get("maximum_conflict_pairs", 3)
                        ),
                        minimum_normalized_q_improvement=float(
                            counterfactual_planner.get(
                                "minimum_normalized_q_improvement", 0.0
                            )
                        ),
                        maximum_normalized_twin_disagreement=float(
                            counterfactual_planner.get(
                                "maximum_normalized_twin_disagreement", 0.5
                            )
                        ),
                        maximum_feature_rms_z=float(
                            counterfactual_planner.get("maximum_feature_rms_z", 6.0)
                        ),
                        maximum_feature_absolute_z=float(
                            counterfactual_planner.get(
                                "maximum_feature_absolute_z", 25.0
                            )
                        ),
                        commitment_horizon_seconds=float(
                            counterfactual_planner.get(
                                "commitment_horizon_seconds", 10.0
                            )
                        ),
                        graph_commitment_horizon_seconds=float(
                            counterfactual_planner.get(
                                "graph_commitment_horizon_seconds", 2.0
                            )
                        ),
                        enable_graph_schedule_candidates=bool(
                            counterfactual_planner.get(
                                "enable_graph_schedule_candidates", False
                            )
                        ),
                        maximum_graph_schedule_vehicles=int(
                            counterfactual_planner.get(
                                "maximum_graph_schedule_vehicles", 12
                            )
                        ),
                    ),
                    decision_log_path=(
                        sumo_dir / "joint_counterfactual_planner_decisions.jsonl"
                    ),
                )
            canary = ProtectedJointCanaryIntentProvider(
                model_provider=model,
                config=config,
                teacher_provider=TeacherJointIntentProvider(),
                canary_config=ProtectedJointCanaryConfig(
                    maximum_target_time_difference_seconds=(
                        gate.maximum_target_time_difference_seconds
                    ),
                    maximum_target_delay_vs_teacher_seconds=(
                        gate.maximum_target_delay_vs_teacher_seconds
                    ),
                    require_no_stop_noninferiority=True,
                    anchor_target_speed_to_teacher=True,
                ),
                decision_log_path=(sumo_dir / "joint_protected_canary_decisions.jsonl"),
            )
            return JointCoordinationController(
                **kwargs,
                joint_intent_provider=canary,
                joint_config=config,
            )

        supervisor = TrainingSupervisor(
            seed_dir / "supervision",
            SupervisorConfig(
                deadlock_speed_threshold=0.1,
                deadlock_consecutive_steps=120,
                maximum_icv_wait_seconds=30.0,
                unnecessary_wait_consecutive_steps=25,
                authorized_stop_consecutive_steps=25,
            ),
        )
        teacher_summary = _read_json(teacher_summary_path)
        try:
            summary = runner.run(
                config_path,
                controller_factory=controller_factory,
                supervisor=supervisor,
                reuse_existing_route=True,
            )
            # Prove the paired-demand artifact was not altered by SUMO setup.
            route_contract = _paired_route_contract(
                source_route=source_route,
                source_generation=source_generation,
                canary_route=route_path,
                canary_generation=generation_path,
                expected_seed=seed,
            )
            decision = evaluate_joint_protected_canary_episode(
                summary, teacher_summary, route_contract, gate
            )
            compact = _compact_summary(summary)
        except Exception as error:
            summary = {}
            compact = {}
            decision = {
                "passed": False,
                "checks": {"episode_runtime_completed": False},
                "failed_checks": ["episode_runtime_completed"],
                "metrics": {},
                "error_type": type(error).__name__,
                "error_message": str(error),
            }
        episode = {
            "seed": seed,
            "split": "gradient_protected_canary",
            "config_path": str(config_path),
            "output_dir": str(sumo_dir),
            "teacher_summary_path": str(teacher_summary_path),
            "route_contract": route_contract,
            "decision": decision,
            "summary": compact,
        }
        episodes.append(episode)
        (seed_dir / "protected_canary_gate.json").write_text(
            json.dumps(episode, indent=2, sort_keys=True), encoding="utf-8"
        )

    passed_count = sum(int(row["decision"]["passed"]) for row in episodes)
    complete_gradient_set = seed_values == JOINT_RISK_V2_GRADIENT_SEEDS
    all_passed = passed_count == len(episodes)
    report = {
        "schema_version": (
            JOINT_COUNTERFACTUAL_PROTECTED_CANARY_SCHEMA
            if counterfactual_planner_enabled
            else JOINT_PROTECTED_CANARY_SCHEMA
        ),
        "base_config_path": str(base_config_path),
        "teacher_root": str(teacher_root),
        "paired_baseline_root": str(paired_baseline_root),
        "activation_evidence_separated_from_paired_baseline": (
            paired_baseline_root != teacher_root
        ),
        "world_model_checkpoint": str(world_model_checkpoint),
        "world_model_checkpoint_sha256": _sha256(
            world_model_checkpoint / "checkpoint.pkl"
        ),
        "actor_checkpoint": str(actor_checkpoint),
        "actor_checkpoint_sha256": _sha256(actor_checkpoint / "checkpoint.pkl"),
        "shadow_gate_path": str(shadow_gate_path),
        "shadow_gate_sha256": _sha256(shadow_gate_path),
        "counterfactual_planner_enabled": counterfactual_planner_enabled,
        "counterfactual_planner_configuration": (
            {key: str(value) for key, value in counterfactual_planner.items()}
            if counterfactual_planner_enabled
            else {}
        ),
        "activation_review": activation,
        "gate": asdict(gate),
        "seeds": list(seed_values),
        "seed_contract": "joint_risk_v2_gradient_protected_canary",
        "design_seed_access_count": 0,
        "formal_gate_seed_access_count": 0,
        "seed100_access_count": 0,
        "episode_count": len(episodes),
        "passed_episode_count": passed_count,
        "all_requested_canary_gates_passed": all_passed,
        "complete_gradient_seed_set_evaluated": complete_gradient_set,
        "all_gradient_canary_gates_passed": complete_gradient_set and all_passed,
        "approved_for_timing_canary_expansion": complete_gradient_set and all_passed,
        "approved_for_full_actor_control": False,
        "speed_head_online_control_enabled": False,
        "diffusion_risk_online_enforcement_enabled": False,
        "episodes": episodes,
    }
    (output_dir / "protected_canary_gate.json").write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
    )
    return report


def _activation_review(
    *,
    teacher_root: Path,
    world_model_checkpoint: Path,
    actor_checkpoint: Path,
    shadow_gate_path: Path,
    required_shadow_seeds: Sequence[int] = JOINT_RISK_V2_GRADIENT_SEEDS,
    counterfactual_critic_checkpoint: Path | None = None,
) -> dict[str, Any]:
    shadow = _read_json(shadow_gate_path)
    teacher = _read_json(teacher_root / "acceptance.json")
    world = _read_json(world_model_checkpoint / "manifest.json")
    actor = _read_json(actor_checkpoint / "manifest.json")
    actor_run = _actor_run_manifest(actor_checkpoint)
    critic_checkpoint = (
        Path(counterfactual_critic_checkpoint).resolve()
        if counterfactual_critic_checkpoint is not None
        else None
    )
    critic = (
        _read_json(critic_checkpoint / "manifest.json")
        if critic_checkpoint is not None
        else {}
    )
    actor_dataset_seeds = _audited_dataset_seeds(
        Path(str(actor_run.get("counterfactual_dataset", ""))),
        expected_sha256=str(actor_run.get("counterfactual_dataset_sha256", "")),
    )
    critic_dataset_seeds: tuple[int, ...] = ()
    if critic_checkpoint is not None:
        critic_training = _read_json(Path(str(critic["training_manifest_path"])))
        critic_dataset_manifest = Path(str(critic_training["dataset_manifest"]))
        critic_dataset_seeds = _audited_dataset_seeds(
            critic_dataset_manifest.parent,
            expected_sha256=str(critic_training["dataset_sha256"]),
        )
    actor_config = actor.get("config") or {}
    world_hash = _sha256(world_model_checkpoint / "checkpoint.pkl")
    actor_hash = _sha256(actor_checkpoint / "checkpoint.pkl")
    hard_errors = actor_run.get("hard_error_counts") or {}
    checks = {
        "teacher_all_gradient_seeds_passed": (
            bool(teacher.get("all_teacher_gates_passed", False))
            and int(teacher.get("accepted_episode_count", 0))
            == len(JOINT_RISK_V2_GRADIENT_SEEDS)
            and tuple(row.get("seed") for row in teacher.get("episodes", ()))
            == JOINT_RISK_V2_GRADIENT_SEEDS
        ),
        "compatible_shadow_schema": shadow.get("schema_version")
        == (
            JOINT_COUNTERFACTUAL_PLANNER_SHADOW_GATE_SCHEMA
            if critic_checkpoint is not None
            else JOINT_SELF_RECURRENT_SHADOW_GATE_SCHEMA
        ),
        "all_gradient_shadow_gates_passed": (
            bool(shadow.get("all_shadow_gates_passed", False))
            and tuple(shadow.get("seeds", ()))
            == tuple(int(seed) for seed in required_shadow_seeds)
            and int(shadow.get("passed_episode_count", 0)) == len(required_shadow_seeds)
        ),
        "world_model_checkpoint_match": (
            shadow.get("world_model_checkpoint_sha256") == world_hash
            and world.get("checkpoint_sha256") == world_hash
        ),
        "actor_checkpoint_match": (
            shadow.get("actor_checkpoint_sha256") == actor_hash
            and actor.get("checkpoint_sha256") == actor_hash
        ),
        "world_model_downstream_approved": bool(
            world.get("approved_for_downstream", False)
        ),
        "actor_eligible_but_unapproved": (
            bool(actor_run.get("eligible_for_shadow_review", False))
            and not bool(actor_run.get("approved_for_control", True))
            and not bool(actor.get("approved_for_control", True))
        ),
        "actor_causal_dual_head_contract": (
            bool(actor_config.get("causal_continuity_input", False))
            and bool(actor_config.get("separate_continuity_residual_head", False))
            and bool(actor_config.get("bounded_continuity_residual", False))
        ),
        "actor_training_hard_errors_zero": (
            bool(actor_run.get("all_hard_errors_zero", False))
            and all(int(value) == 0 for value in hard_errors.values())
        ),
        "counterfactual_critic_contract": (
            critic_checkpoint is None
            or (
                bool(critic.get("approved_for_actor_improvement", False))
                and not bool(critic.get("approved_for_risk_screening", True))
                and not bool(critic.get("approved_for_control", True))
                and critic.get("checkpoint_sha256")
                == _sha256(critic_checkpoint / "checkpoint.pkl")
                and all(
                    episode.get("summary", {})
                    .get("joint_policy_audit", {})
                    .get("model_runtime_audit", {})
                    .get("counterfactual_critic_checkpoint_id")
                    == critic.get("checkpoint_sha256")
                    for episode in shadow.get("episodes", ())
                )
            )
        ),
        "sealed_seeds_untouched": all(
            int(source.get(key, -1)) == 0
            for source in (teacher, shadow)
            for key in (
                "design_seed_access_count",
                "formal_gate_seed_access_count",
                "seed100_access_count",
            )
        )
        and int(actor_run.get("seed100_access_count", -1)) == 0
        and int(hard_errors.get("formal_gate_seed_access_count", 0)) == 0
        and JOINT_RISK_V2_FORMAL_GATE_SEED not in actor_dataset_seeds
        and 100 not in actor_dataset_seeds
        and (
            critic_checkpoint is None
            or (
                JOINT_RISK_V2_FORMAL_GATE_SEED not in critic_dataset_seeds
                and 100 not in critic_dataset_seeds
            )
        ),
    }
    return {
        "schema_version": "joint_protected_canary_activation_review_v1",
        "ready_for_protected_canary": all(checks.values()),
        "checks": checks,
        "world_model_checkpoint_sha256": world_hash,
        "actor_checkpoint_sha256": actor_hash,
        "shadow_gate_sha256": _sha256(shadow_gate_path),
        "counterfactual_critic_checkpoint_sha256": (
            _sha256(critic_checkpoint / "checkpoint.pkl")
            if critic_checkpoint is not None
            else None
        ),
        "actor_counterfactual_dataset_seeds": list(actor_dataset_seeds),
        "critic_counterfactual_dataset_seeds": list(critic_dataset_seeds),
    }


def _audited_dataset_seeds(
    dataset_dir: Path,
    *,
    expected_sha256: str,
) -> tuple[int, ...]:
    directory = Path(dataset_dir).resolve()
    manifest = _read_json(directory / "manifest.json")
    data_path = Path(
        str(manifest.get("data_path", directory / "joint_counterfactual_policy_v1.npz"))
    ).resolve()
    if not data_path.is_file() or _sha256(data_path) != expected_sha256:
        raise ValueError("Counterfactual activation dataset hash does not match.")
    with np.load(data_path, allow_pickle=False) as source:
        if "seed" not in source.files:
            raise ValueError("Counterfactual activation dataset has no seed field.")
        seeds = tuple(sorted(int(value) for value in np.unique(source["seed"])))
    if not seeds:
        raise ValueError("Counterfactual activation dataset has no seed rows.")
    return seeds


def _canary_seed_config(
    base: Mapping[str, Any],
    *,
    seed: int,
    route_path: Path,
    generation_path: Path,
    sumo_dir: Path,
) -> dict[str, Any]:
    raw = deepcopy(dict(base))
    raw["seed"] = int(seed)
    raw["run_type"] = "joint_dreamerv3_protected_timing_canary_v1"
    raw["paths"] = dict(raw["paths"])
    raw["paths"].update(
        {
            "route_file": str(route_path),
            "generation_summary": str(generation_path),
            "output_dir": str(sumo_dir),
        }
    )
    rule = deepcopy(raw.get("rule_baseline", {}))
    overrides = deepcopy(rule.get("overrides", {}))
    coordination = deepcopy(overrides.get("coordination", {}))
    coordination.update(
        {
            "joint_diffusion_mode": "disabled",
            "joint_replay_enabled": False,
            "joint_replay_scenario_id": f"joint_protected_canary_p080_seed{seed}",
        }
    )
    overrides["coordination"] = coordination
    rule["overrides"] = overrides
    raw["rule_baseline"] = rule
    return raw


def _paired_route_contract(
    *,
    source_route: Path,
    source_generation: Path,
    canary_route: Path,
    canary_generation: Path,
    expected_seed: int,
) -> dict[str, Any]:
    source = _read_json(source_generation)
    canary = _read_json(canary_generation)
    source_signature = _generation_signature(source)
    canary_signature = _generation_signature(canary)
    checks = {
        "route_sha256_match": _sha256(source_route) == _sha256(canary_route),
        "generation_signature_match": source_signature == canary_signature,
        "seed_match": int(canary.get("seed", -1)) == int(expected_seed),
        "vehicle_records_present": (
            len(canary.get("vehicles", ())) == int(canary.get("vehicle_count", -1))
            and int(canary.get("vehicle_count", 0)) > 0
        ),
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "source_route": str(source_route),
        "canary_route": str(canary_route),
        "source_route_sha256": _sha256(source_route),
        "canary_route_sha256": _sha256(canary_route),
        "generation_signature_sha256": _json_sha256(source_signature),
        "vehicle_count": int(canary.get("vehicle_count", 0)),
        "icv_count": int(canary.get("icv_count", 0)),
        "hdv_count": int(canary.get("hdv_count", 0)),
        "actual_icv_penetration": float(canary.get("actual_icv_penetration", 0.0)),
    }


def _generation_signature(value: Mapping[str, Any]) -> dict[str, Any]:
    return {
        key: value.get(key)
        for key in (
            "seed",
            "vehicle_count",
            "icv_count",
            "hdv_count",
            "actual_icv_penetration",
            "target_vehicles_per_hour",
            "movement_counts",
            "movement_probabilities",
            "vehicles",
        )
    }


def _compact_summary(summary: Mapping[str, Any]) -> dict[str, Any]:
    keys = (
        "generated_vehicle_count",
        "arrived_vehicle_count",
        "actual_icv_penetration",
        "completion_rate",
        "average_waiting_time",
        "average_delay",
        "travel_time",
        "throughput_vph",
        "joint_no_stop_plan_rate",
        "joint_continuous_coordination_rate",
        "maximum_avoidable_icv_request_wait_seconds",
        "unnecessary_wait_count",
        "icv_starvation_vehicle_count",
        "collision_count",
        "teleport_count",
        "deadlock_count",
        "control_attributed_emergency_braking_count",
        "training_terminated_early",
        "supervision_failure",
    )
    result = {key: summary.get(key) for key in keys}
    result["joint_policy_audit"] = summary.get("joint_policy_audit") or {}
    result["surrogate_safety"] = summary.get("surrogate_safety") or {}
    result["hard_counters"] = summary.get("hard_counters") or {}
    return result


def _actor_run_manifest(actor_checkpoint: Path) -> dict[str, Any]:
    candidates = (
        actor_checkpoint.parent / "run_manifest.json",
        actor_checkpoint / "run_manifest.json",
    )
    path = next((candidate for candidate in candidates if candidate.is_file()), None)
    if path is None:
        raise FileNotFoundError("Joint Actor run_manifest.json is unavailable.")
    return _read_json(path)


def _ratio(numerator: Any, denominator: Any) -> float:
    return float(numerator) / max(float(denominator), 1.0e-9)


def _require_files(paths: Sequence[Path]) -> None:
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"Required Joint canary artifacts are missing: {missing}"
        )


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _json_sha256(value: Any) -> str:
    payload = json.dumps(
        value, ensure_ascii=True, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
