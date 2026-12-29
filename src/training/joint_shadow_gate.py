from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

from src.baselines.rule_episode_runner import RuleEpisodeRunner
from src.control.joint_coordination import TeacherJointIntentProvider
from src.control.joint_coordination_controller import (
    JointCoordinationController,
    _joint_config_from_rule_config,
    _joint_junction_center,
)
from src.control.joint_diffusion_runtime import (
    build_joint_fusion_shadow_backend,
)
from src.control.joint_counterfactual_planner_runtime import (
    JointCounterfactualPlannerConfig,
    JointCounterfactualPlannerIntentProvider,
)
from src.control.joint_runtime import (
    DreamerJointIntentProvider,
    ReadOnlyJointShadowIntentProvider,
)
from src.training.joint_teacher_acceptance import (
    DEVELOPMENT_SEEDS,
    MINIMUM_ACCEPTANCE_COOLDOWN_SECONDS,
    VALIDATION_SEED,
)
from src.traffic.joint_seed_contract import (
    JOINT_RISK_V2_DESIGN_SEED,
    JOINT_RISK_V2_FORMAL_GATE_SEED,
    JOINT_RISK_V2_GRADIENT_SEEDS,
    validate_audited_joint_seed,
)
from src.training.supervisor import SupervisorConfig, TrainingSupervisor


JOINT_SHADOW_GATE_SCHEMA = "joint_dreamerv3_read_only_shadow_gate_v1"
JOINT_SELF_RECURRENT_SHADOW_GATE_SCHEMA = (
    "joint_dreamerv3_self_recurrent_read_only_shadow_gate_v1"
)
JOINT_FUSION_SHADOW_GATE_SCHEMA = "joint_dreamerv3_plus_fusion_read_only_shadow_gate_v1"
JOINT_COUNTERFACTUAL_PLANNER_SHADOW_GATE_SCHEMA = (
    "joint_dreamerv3_actor_twin_q_planner_read_only_shadow_gate_v1"
)


@dataclass(frozen=True)
class JointShadowGateConfig:
    maximum_active_unit_action_mae: float = 0.20
    maximum_additional_rejection_rate: float = 0.01
    maximum_projected_target_time_mae_seconds: float = 2.0
    minimum_teacher_passage_coverage: float = 0.98
    minimum_model_no_stop_rate_ratio: float = 0.75
    require_self_recurrent_actor_continuity: bool = False

    def __post_init__(self) -> None:
        if (
            min(
                self.maximum_active_unit_action_mae,
                self.maximum_additional_rejection_rate,
                self.maximum_projected_target_time_mae_seconds,
            )
            < 0.0
        ):
            raise ValueError("Joint shadow maximum gates must be non-negative.")
        if not 0.0 <= self.minimum_teacher_passage_coverage <= 1.0:
            raise ValueError("Joint shadow passage coverage must be in [0, 1].")
        if not 0.0 <= self.minimum_model_no_stop_rate_ratio <= 1.0:
            raise ValueError("Joint shadow no-stop ratio must be in [0, 1].")


def evaluate_joint_shadow_episode(
    summary: Mapping[str, Any],
    gate: JointShadowGateConfig,
) -> dict[str, Any]:
    audit = summary.get("joint_policy_audit") or {}
    model_audit = audit.get("model_runtime_audit") or {}
    teacher_no_stop = float(audit.get("teacher_no_stop_plan_rate", 0.0))
    model_no_stop = float(audit.get("model_no_stop_plan_rate", 0.0))
    checks = {
        "episode_completed": not bool(summary.get("training_terminated_early", True)),
        "no_supervision_failure": summary.get("supervision_failure") is None,
        "read_only_shadow": bool(audit.get("read_only_shadow", False)),
        "teacher_remained_executed": (
            audit.get("executed_policy") == "eta_fairness_joint_teacher"
            and int(audit.get("model_control_action_count", -1)) == 0
            and int(audit.get("sumo_command_count", -1)) == 0
        ),
        "actual_action_feedback_to_rssm": bool(
            audit.get(
                "actual_action_feedback_to_rssm",
                audit.get("actual_action_feedback_to_model", False),
            )
        ),
        "actor_continuity_feedback_contract": (
            not gate.require_self_recurrent_actor_continuity
            or (
                audit.get("actor_continuity_feedback_source")
                == "self_recurrent_model_hard_projection"
                and int(audit.get("model_continuity_commit_count", -1))
                == int(audit.get("executed_teacher_action_count", -2))
                and int(audit.get("model_continuity_fallback_count", -1)) == 0
            )
        ),
        "no_shadow_runtime_error": int(audit.get("hard_error_count", 1)) == 0,
        "model_evaluated_on_every_selection": (
            int(audit.get("model_proposal_count", -1))
            == int(audit.get("selection_count", -2))
            and int(audit.get("model_projection_count", -1))
            == int(audit.get("selection_count", -2))
        ),
        "every_selection_aligned_to_executed_action": (
            int(audit.get("executed_teacher_action_count", -1))
            == int(audit.get("selection_count", -2))
            and int(audit.get("active_slot_steps", 0)) > 0
        ),
        "model_checkpoint_still_unapproved": (
            not bool(model_audit.get("actor_approved", True))
            and not bool(model_audit.get("online_control_allowed", True))
            and bool(model_audit.get("shadow_checkpoint_allowed", False))
        ),
        "model_action_error_bounded": float(
            audit.get("active_unit_action_mae", float("inf"))
        )
        <= gate.maximum_active_unit_action_mae,
        "model_additional_rejection_rate_bounded": float(
            audit.get("model_additional_rejection_rate", float("inf"))
        )
        <= gate.maximum_additional_rejection_rate,
        "model_target_time_error_bounded": float(
            audit.get(
                "mean_projected_target_time_absolute_error_seconds",
                float("inf"),
            )
        )
        <= gate.maximum_projected_target_time_mae_seconds,
        "model_passage_coverage_bounded": float(
            audit.get("model_teacher_passage_coverage", 0.0)
        )
        >= gate.minimum_teacher_passage_coverage,
        "model_no_stop_rate_noninferior": (
            teacher_no_stop <= 1.0e-9
            or model_no_stop >= gate.minimum_model_no_stop_rate_ratio * teacher_no_stop
        ),
        # These are process-safety checks only. The teacher, not the learned
        # policy, owns the executed trajectory in this gate.
        "executed_episode_collision_free": int(summary.get("collision_count", 1)) == 0,
        "executed_episode_deadlock_free": int(summary.get("deadlock_count", 1)) == 0,
        "executed_episode_teleport_free": int(summary.get("teleport_count", 1)) == 0,
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "failed_checks": sorted(key for key, value in checks.items() if not value),
        "metrics": {
            "active_unit_action_mae": audit.get("active_unit_action_mae"),
            "priority_unit_mae": audit.get("priority_unit_mae"),
            "arrival_offset_unit_mae": audit.get("arrival_offset_unit_mae"),
            "target_speed_unit_mae": audit.get("target_speed_unit_mae"),
            "flexibility_unit_mae": audit.get("flexibility_unit_mae"),
            "model_rejection_rate": audit.get("model_rejection_rate"),
            "teacher_rejection_rate": audit.get("teacher_rejection_rate"),
            "model_additional_rejection_rate": audit.get(
                "model_additional_rejection_rate"
            ),
            "model_teacher_passage_coverage": audit.get(
                "model_teacher_passage_coverage"
            ),
            "model_no_stop_plan_rate": model_no_stop,
            "teacher_no_stop_plan_rate": teacher_no_stop,
            "mean_projected_target_time_absolute_error_seconds": audit.get(
                "mean_projected_target_time_absolute_error_seconds"
            ),
            "model_mean_projection_delay_seconds": audit.get(
                "model_mean_projection_delay_seconds"
            ),
            "teacher_mean_projection_delay_seconds": audit.get(
                "teacher_mean_projection_delay_seconds"
            ),
        },
    }


def run_joint_shadow_gate(
    *,
    project_root: Path,
    base_config_path: Path,
    world_model_checkpoint: Path,
    actor_checkpoint: Path,
    output_dir: Path,
    seeds: Sequence[int] = DEVELOPMENT_SEEDS,
    gate: JointShadowGateConfig | None = None,
    fusion_shadow: Mapping[str, Any] | None = None,
    counterfactual_planner: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    project_root = Path(project_root).resolve()
    base_config_path = Path(base_config_path).resolve()
    world_model_checkpoint = Path(world_model_checkpoint).resolve()
    actor_checkpoint = Path(actor_checkpoint).resolve()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    seed_values = tuple(int(seed) for seed in seeds)
    if not seed_values or len(set(seed_values)) != len(seed_values):
        raise ValueError("Joint shadow gate seeds must be nonempty and unique.")
    for seed in seed_values:
        validate_audited_joint_seed(seed)
    risk_v2_shadow = all(seed in JOINT_RISK_V2_GRADIENT_SEEDS for seed in seed_values)
    legacy_shadow = seed_values == DEVELOPMENT_SEEDS
    if not (risk_v2_shadow or legacy_shadow):
        raise ValueError(
            "Joint development shadow requires either the legacy ordered seed set "
            "or a nonempty subset of the risk-v2 gradient seeds."
        )
    if JOINT_RISK_V2_DESIGN_SEED in seed_values:
        raise RuntimeError("Design seed 67 is sealed during gradient shadow.")
    if JOINT_RISK_V2_FORMAL_GATE_SEED in seed_values:
        raise RuntimeError("Formal gate seed 73 is sealed during development shadow.")
    gate = gate or JointShadowGateConfig()
    fusion_shadow = dict(fusion_shadow or {})
    fusion_enabled = bool(fusion_shadow)
    counterfactual_planner = dict(counterfactual_planner or {})
    counterfactual_planner_enabled = bool(counterfactual_planner)
    if counterfactual_planner_enabled and "critic_checkpoint" not in (
        counterfactual_planner
    ):
        raise ValueError("Counterfactual planner shadow requires a Critic checkpoint.")
    required_fusion_keys = {
        "mean_checkpoint_dir",
        "residual_checkpoint_dir",
        "residual_dataset_dir",
        "mean_gate_path",
        "sampling_gate_path",
        "condition_guard_manifest_path",
    }
    missing_fusion_keys = required_fusion_keys - set(fusion_shadow)
    if fusion_enabled and missing_fusion_keys:
        raise ValueError(
            "Joint fusion shadow configuration is incomplete: "
            f"{sorted(missing_fusion_keys)}"
        )
    base = yaml.safe_load(base_config_path.read_text(encoding="utf-8"))
    if not isinstance(base, dict):
        raise ValueError("Joint shadow base config must be a mapping.")
    actor_run_manifest = _actor_run_manifest(actor_checkpoint)
    if not bool(actor_run_manifest.get("eligible_for_shadow_review", False)):
        raise ValueError("Joint Actor is not eligible for shadow review.")
    if bool(actor_run_manifest.get("approved_for_control", False)):
        raise ValueError("Joint shadow must use a still-unapproved Actor checkpoint.")

    episodes: list[dict[str, Any]] = []
    runner = RuleEpisodeRunner(project_root)
    for seed in seed_values:
        seed_dir = output_dir / f"seed_{seed}"
        sumo_dir = seed_dir / "sumo"
        raw = _shadow_seed_config(
            base,
            seed=seed,
            seed_dir=seed_dir,
            sumo_dir=sumo_dir,
            joint_diffusion_mode=("shadow" if fusion_enabled else "disabled"),
        )
        config_path = seed_dir / "joint_shadow_config.yaml"
        config_path.parent.mkdir(parents=True, exist_ok=True)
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
            shadow = ReadOnlyJointShadowIntentProvider(
                model_provider=model,
                config=config,
                teacher_provider=TeacherJointIntentProvider(),
                decision_log_path=sumo_dir / "joint_model_shadow_decisions.jsonl",
                self_recurrent_actor_continuity=(
                    gate.require_self_recurrent_actor_continuity
                ),
            )
            risk_backend = None
            if fusion_enabled:
                risk_backend = build_joint_fusion_shadow_backend(
                    mean_checkpoint_dir=Path(fusion_shadow["mean_checkpoint_dir"]),
                    residual_checkpoint_dir=Path(
                        fusion_shadow["residual_checkpoint_dir"]
                    ),
                    residual_dataset_dir=Path(fusion_shadow["residual_dataset_dir"]),
                    mean_gate_path=Path(fusion_shadow["mean_gate_path"]),
                    sampling_gate_path=Path(fusion_shadow["sampling_gate_path"]),
                    condition_guard_manifest_path=Path(
                        fusion_shadow["condition_guard_manifest_path"]
                    ),
                    conflict_matrix=kwargs["conflict_matrix"],
                    maximum_agents=(
                        config.maximum_controlled_icvs
                        + int(
                            kwargs["rule_config"]
                            .get("coordination", {})
                            .get("joint_maximum_observed_hdvs", 32)
                        )
                    ),
                    junction_center=_joint_junction_center(kwargs["movement_map"]),
                    planning_horizon_seconds=config.planning_horizon_seconds,
                    trajectory_samples=int(fusion_shadow.get("trajectory_samples", 8)),
                )
            return JointCoordinationController(
                **kwargs,
                joint_intent_provider=shadow,
                joint_config=config,
                joint_risk_backend=risk_backend,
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
        try:
            summary = runner.run(
                config_path,
                controller_factory=controller_factory,
                supervisor=supervisor,
            )
            decision = evaluate_joint_shadow_episode(summary, gate)
            if fusion_enabled:
                decision = _evaluate_fusion_shadow_episode(summary, decision)
            if counterfactual_planner_enabled:
                decision = _evaluate_counterfactual_planner_shadow_episode(
                    summary,
                    decision,
                    planner_config=counterfactual_planner,
                )
            compact = _compact_shadow_summary(summary)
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
            "split": (
                "gradient_shadow"
                if risk_v2_shadow
                else ("validation" if seed == VALIDATION_SEED else "train")
            ),
            "config_path": str(config_path),
            "output_dir": str(sumo_dir),
            "decision": decision,
            "summary": compact,
        }
        episodes.append(episode)
        (seed_dir / "shadow_gate.json").write_text(
            json.dumps(episode, indent=2, sort_keys=True), encoding="utf-8"
        )

    passed_count = sum(int(row["decision"]["passed"]) for row in episodes)
    report = {
        "schema_version": (
            JOINT_COUNTERFACTUAL_PLANNER_SHADOW_GATE_SCHEMA
            if counterfactual_planner_enabled
            else (
                JOINT_FUSION_SHADOW_GATE_SCHEMA
                if fusion_enabled
                else (
                    JOINT_SELF_RECURRENT_SHADOW_GATE_SCHEMA
                    if gate.require_self_recurrent_actor_continuity
                    else JOINT_SHADOW_GATE_SCHEMA
                )
            )
        ),
        "base_config_path": str(base_config_path),
        "world_model_checkpoint": str(world_model_checkpoint),
        "world_model_checkpoint_sha256": _sha256(
            world_model_checkpoint / "checkpoint.pkl"
        ),
        "actor_checkpoint": str(actor_checkpoint),
        "actor_checkpoint_sha256": _sha256(actor_checkpoint / "checkpoint.pkl"),
        "gate": asdict(gate),
        "seeds": list(seed_values),
        "seed_contract": (
            "joint_risk_v2_gradient_shadow" if risk_v2_shadow else "legacy_joint_shadow"
        ),
        "design_seed_access_count": 0,
        "formal_gate_seed_access_count": 0,
        "seed100_access_count": 0,
        "episode_count": len(episodes),
        "passed_episode_count": passed_count,
        "all_shadow_gates_passed": passed_count == len(episodes),
        "read_only_shadow": True,
        "joint_fusion_shadow_enabled": fusion_enabled,
        "counterfactual_planner_shadow_enabled": (counterfactual_planner_enabled),
        "counterfactual_planner_shadow_configuration": (
            {key: str(value) for key, value in counterfactual_planner.items()}
            if counterfactual_planner_enabled
            else {}
        ),
        "joint_fusion_shadow_configuration": (
            {key: str(value) for key, value in fusion_shadow.items()}
            if fusion_enabled
            else {}
        ),
        "approved_for_collision_risk_decision": False,
        "approved_for_control": False,
        "episodes": episodes,
    }
    (output_dir / "shadow_gate.json").write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
    )
    return report


def _shadow_seed_config(
    base: Mapping[str, Any],
    *,
    seed: int,
    seed_dir: Path,
    sumo_dir: Path,
    joint_diffusion_mode: str = "disabled",
) -> dict[str, Any]:
    raw = deepcopy(dict(base))
    raw["seed"] = int(seed)
    raw["run_type"] = "joint_dreamerv3_read_only_shadow_v1"
    raw["cooldown_seconds"] = max(
        float(raw.get("cooldown_seconds", 0.0)),
        MINIMUM_ACCEPTANCE_COOLDOWN_SECONDS,
    )
    raw["paths"] = dict(raw["paths"])
    raw["paths"].update(
        {
            "route_file": str(seed_dir / "traffic.rou.xml"),
            "generation_summary": str(seed_dir / "traffic_generation_summary.json"),
            "output_dir": str(sumo_dir),
        }
    )
    rule = deepcopy(raw.get("rule_baseline", {}))
    overrides = deepcopy(rule.get("overrides", {}))
    coordination = deepcopy(overrides.get("coordination", {}))
    coordination.update(
        {
            "joint_diffusion_mode": joint_diffusion_mode,
            "joint_replay_enabled": False,
        }
    )
    overrides["coordination"] = coordination
    rule["overrides"] = overrides
    raw["rule_baseline"] = rule
    return raw


def _evaluate_fusion_shadow_episode(
    summary: Mapping[str, Any], decision: Mapping[str, Any]
) -> dict[str, Any]:
    value = dict(decision)
    checks = dict(value.get("checks") or {})
    backend = summary.get("joint_diffusion_backend_audit") or {}
    assessment_count = int(summary.get("joint_diffusion_assessment_count", 0))
    prediction_count = int(backend.get("joint_diffusion_prediction_count", 0))
    checks.update(
        {
            "fusion_shadow_mode": summary.get("joint_diffusion_mode") == "shadow",
            "fusion_never_enforced": (
                int(summary.get("joint_diffusion_fallback_count", -1)) == 0
                and int(summary.get("joint_diffusion_shadow_high_risk_count", -1))
                == int(summary.get("joint_diffusion_high_risk_count", -2))
            ),
            "fusion_trajectory_sampling_approved": backend.get(
                "joint_diffusion_trajectory_sampling_approved"
            )
            is True,
            "fusion_risk_remains_uncalibrated": backend.get(
                "joint_diffusion_risk_probability_calibrated"
            )
            is False,
            "fusion_control_disabled": backend.get("joint_diffusion_control_approved")
            is False,
            "fusion_evaluated": assessment_count > 0,
            "fusion_all_assessments_accounted": (
                assessment_count
                == prediction_count
                + int(backend.get("joint_diffusion_ood_count", 0))
                + int(backend.get("joint_diffusion_inference_error_count", 0))
            ),
            "fusion_no_inference_errors": int(
                backend.get("joint_diffusion_inference_error_count", -1)
            )
            == 0,
            "fusion_no_ood_conditions": int(
                backend.get("joint_diffusion_ood_count", -1)
            )
            == 0,
        }
    )
    value["checks"] = checks
    value["failed_checks"] = [key for key, passed in checks.items() if not passed]
    value["passed"] = all(checks.values())
    metrics = dict(value.get("metrics") or {})
    metrics.update(
        {
            "fusion_assessment_count": assessment_count,
            "fusion_prediction_count": prediction_count,
            "fusion_shadow_high_risk_count": int(
                summary.get("joint_diffusion_shadow_high_risk_count", 0)
            ),
            "fusion_ood_count": int(backend.get("joint_diffusion_ood_count", 0)),
            "fusion_inference_error_count": int(
                backend.get("joint_diffusion_inference_error_count", 0)
            ),
            "fusion_maximum_condition_rms_z": backend.get(
                "joint_diffusion_maximum_condition_rms_z"
            ),
            "fusion_condition_rms_z_limit": backend.get(
                "joint_diffusion_condition_rms_z_limit"
            ),
        }
    )
    value["metrics"] = metrics
    return value


def _evaluate_counterfactual_planner_shadow_episode(
    summary: Mapping[str, Any],
    decision: Mapping[str, Any],
    *,
    planner_config: Mapping[str, Any],
) -> dict[str, Any]:
    """Gate a deliberate candidate ranker without requiring teacher imitation."""

    value = dict(decision)
    checks = dict(value.get("checks") or {})
    # Candidate ranking is intended to differ from both the Actor base and the
    # teacher. Target-time, coverage, rejection, and hard constraints still gate it.
    checks.pop("model_action_error_bounded", None)
    audit = summary.get("joint_policy_audit") or {}
    runtime = audit.get("model_runtime_audit") or {}
    selection_count = int(runtime.get("counterfactual_planner_selection_count", 0))
    active_count = int(runtime.get("counterfactual_planner_active_selection_count", 0))
    candidate_count = int(runtime.get("counterfactual_candidate_count", 0))
    feasible_count = int(runtime.get("counterfactual_feasible_candidate_count", -1))
    q_selected_count = int(runtime.get("counterfactual_q_selected_count", 0))
    maximum_rms = float(
        runtime.get("counterfactual_maximum_feature_rms_z", float("inf"))
    )
    maximum_absolute = float(
        runtime.get("counterfactual_maximum_feature_absolute_z", float("inf"))
    )
    checks.update(
        {
            "counterfactual_planner_evaluated_every_selection": (
                selection_count == int(audit.get("selection_count", -1))
                and active_count > 0
            ),
            "counterfactual_candidates_hard_projected": (
                candidate_count > 0 and feasible_count == candidate_count
            ),
            "counterfactual_ranking_materially_active": q_selected_count > 0,
            "counterfactual_no_inference_error": int(
                runtime.get("counterfactual_inference_error_count", -1)
            )
            == 0,
            "counterfactual_no_ood_candidate": int(
                runtime.get("counterfactual_ood_fallback_count", -1)
            )
            == 0,
            "counterfactual_feature_rms_supported": maximum_rms
            <= float(planner_config.get("maximum_feature_rms_z", 6.0)),
            "counterfactual_feature_absolute_supported": maximum_absolute
            <= float(planner_config.get("maximum_feature_absolute_z", 25.0)),
            "counterfactual_risk_head_not_used": runtime.get(
                "counterfactual_critic_risk_head_used"
            )
            is False,
        }
    )
    value["checks"] = checks
    value["failed_checks"] = sorted(key for key, passed in checks.items() if not passed)
    value["passed"] = all(checks.values())
    metrics = dict(value.get("metrics") or {})
    metrics.update(
        {
            "counterfactual_selection_count": selection_count,
            "counterfactual_active_selection_count": active_count,
            "counterfactual_candidate_count": candidate_count,
            "counterfactual_q_selected_count": q_selected_count,
            "counterfactual_disagreement_fallback_count": int(
                runtime.get("counterfactual_disagreement_fallback_count", 0)
            ),
            "counterfactual_maximum_feature_rms_z": maximum_rms,
            "counterfactual_maximum_feature_absolute_z": maximum_absolute,
            "counterfactual_maximum_twin_disagreement": float(
                runtime.get("counterfactual_maximum_twin_disagreement", 0.0)
            ),
        }
    )
    value["metrics"] = metrics
    return value


def _actor_run_manifest(actor_checkpoint: Path) -> dict[str, Any]:
    candidates = (
        actor_checkpoint.parent / "run_manifest.json",
        actor_checkpoint / "run_manifest.json",
    )
    path = next((candidate for candidate in candidates if candidate.is_file()), None)
    if path is None:
        raise FileNotFoundError("Joint Actor run_manifest.json is unavailable.")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("Joint Actor run manifest must be a JSON object.")
    return value


def _compact_shadow_summary(summary: Mapping[str, Any]) -> dict[str, Any]:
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
        "maximum_avoidable_icv_request_wait_seconds",
        "unnecessary_wait_count",
        "icv_starvation_vehicle_count",
        "collision_count",
        "teleport_count",
        "deadlock_count",
        "training_terminated_early",
        "supervision_failure",
        "joint_diffusion_mode",
        "joint_diffusion_assessment_count",
        "joint_diffusion_high_risk_count",
        "joint_diffusion_shadow_high_risk_count",
        "joint_diffusion_fallback_count",
        "joint_diffusion_error_count",
    )
    result = {key: summary.get(key) for key in keys}
    result["joint_policy_audit"] = summary.get("joint_policy_audit") or {}
    result["joint_diffusion_backend_audit"] = (
        summary.get("joint_diffusion_backend_audit") or {}
    )
    return result


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
