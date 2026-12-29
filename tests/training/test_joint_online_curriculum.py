from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.agents.roadside.joint_replay import JOINT_REWARD_SEMANTICS
from src.control.joint_coordination import JOINT_CONTROL_SEMANTICS
from src.training.joint_online_curriculum import (
    JointCandidateDecision,
    JointOnlineCurriculumState,
    build_joint_online_episode_config,
    evaluate_joint_candidate,
    evaluate_joint_stage_promotion,
    joint_online_collection_contract_id,
    joint_online_exploration_seed,
    joint_online_paired_validation_suite_seeds,
    joint_online_route_generation_seed,
    load_joint_online_curriculum,
    validate_joint_development_seed_selection,
)


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/curriculum/joint_online_safe_dreamer.yaml"


def test_curriculum_uses_gradual_flow_ramp_before_fixed_penetration_ladder() -> None:
    curriculum = load_joint_online_curriculum(CONFIG, project_root=ROOT)
    assert [stage.target_vehicles_per_hour for stage in curriculum.stages[:5]] == [
        400,
        800,
        1000,
        1200,
        1400,
    ]
    assert [stage.fixed_icv_penetration for stage in curriculum.stages] == [
        0.1,
        0.1,
        0.1,
        0.1,
        0.1,
        0.2,
        0.4,
        0.6,
        0.8,
        1.0,
    ]
    assert curriculum.sealed_formal_gate_seed == 73
    assert curriculum.forbidden_seed == 100
    assert curriculum.paired_validation_seeds == (42, 17, 29, 37, 53, 61, 67)
    assert curriculum.paired_anchor_seeds == (42, 17, 29)
    assert (
        curriculum.optimization.maximum_paired_efficiency_regressions_for_development
        == 1
    )
    assert curriculum.collection.control_zone_distance_m == 100.0
    assert curriculum.collection.spawn_distance_to_stop_line_m == 150.0
    assert curriculum.collection.episodes_per_seed_per_iteration == 2


def test_collection_contract_versions_reward_and_repeat_exploration() -> None:
    curriculum = load_joint_online_curriculum(CONFIG, project_root=ROOT)
    contract = joint_online_collection_contract_id(curriculum.collection)
    first = joint_online_exploration_seed(
        stage_id=2, iteration=29, repeat=0, traffic_seed=7
    )
    second = joint_online_exploration_seed(
        stage_id=2, iteration=29, repeat=1, traffic_seed=7
    )

    assert f"reward={JOINT_REWARD_SEMANTICS}" in contract
    assert f"control_semantics={JOINT_CONTROL_SEMANTICS}" in contract
    assert first != second
    assert joint_online_route_generation_seed(
        stage_id=2, iteration=29, repeat=0, traffic_seed=7
    ) != joint_online_route_generation_seed(
        stage_id=2, iteration=29, repeat=1, traffic_seed=7
    )


def test_development_seed_selection_rejects_formal_evaluation_leakage() -> None:
    curriculum = load_joint_online_curriculum(CONFIG, project_root=ROOT)
    audit = validate_joint_development_seed_selection(
        curriculum,
        seeds=(7, 13, 21, 42),
        validation_seed=42,
    )
    assert audit["protected_training_seed_access_count"] == 0

    with pytest.raises(ValueError, match="seed isolation failed"):
        validate_joint_development_seed_selection(
            curriculum,
            seeds=(7, 17, 42),
            validation_seed=42,
        )
    with pytest.raises(ValueError, match="seed isolation failed"):
        validate_joint_development_seed_selection(
            curriculum,
            seeds=(7, 73, 42),
            validation_seed=42,
        )


def test_collection_registration_is_iteration_idempotent() -> None:
    curriculum = load_joint_online_curriculum(CONFIG, project_root=ROOT)
    state = JointOnlineCurriculumState.initial(curriculum)
    report = {
        "stage_id": 1,
        "iteration": 3,
        "episode_count": 4,
        "replay_eligible_episode_count": 4,
    }

    assert state.register_collection(report)
    assert not state.register_collection(report)
    assert state.stage_environment_episode_count == 4
    assert state.registered_collection_iterations == [3]


def test_paired_validation_seed_rotates_after_attempts_not_only_passes() -> None:
    curriculum = load_joint_online_curriculum(CONFIG, project_root=ROOT)
    state = JointOnlineCurriculumState.initial(curriculum)

    assert state.next_paired_validation_seed(curriculum) == 42
    state.registered_collection_iterations = [29]
    assert state.next_paired_validation_seed(curriculum) == 42
    state.registered_collection_iterations.append(30)
    assert state.next_paired_validation_seed(curriculum) == 17
    state.registered_collection_iterations.extend([31, 32, 33, 34, 35])
    assert state.next_paired_validation_seed(curriculum) == 67
    state.registered_collection_iterations.append(36)
    assert state.next_paired_validation_seed(curriculum) == 42


def test_paired_validation_suite_adds_fixed_cross_seed_anchors() -> None:
    curriculum = load_joint_online_curriculum(CONFIG, project_root=ROOT)

    assert joint_online_paired_validation_suite_seeds(
        curriculum, primary_seed=42
    ) == (42, 17, 29)
    assert joint_online_paired_validation_suite_seeds(
        curriculum, primary_seed=37
    ) == (37, 42, 17, 29)
    assert joint_online_paired_validation_suite_seeds(
        curriculum, primary_seed=37, smoke=True
    ) == (37,)


def test_collection_reconciliation_repairs_missed_resume_counts() -> None:
    curriculum = load_joint_online_curriculum(CONFIG, project_root=ROOT)
    state = JointOnlineCurriculumState.initial(curriculum)
    state.stage_environment_episode_count = 4

    state.reconcile_collections(
        (
            {"stage_id": 1, "iteration": 0, "replay_eligible_episode_count": 4},
            {"stage_id": 1, "iteration": 1, "replay_eligible_episode_count": 3},
        )
    )

    assert state.stage_environment_episode_count == 7
    assert state.registered_collection_iterations == [0, 1]


def test_collection_contract_migration_resets_evidence_but_keeps_initializers(
    tmp_path: Path,
) -> None:
    curriculum = load_joint_online_curriculum(CONFIG, project_root=ROOT)
    state = JointOnlineCurriculumState.initial(curriculum)
    state.current_stage_id = 2
    state.stage_environment_episode_count = 28
    state.stage_validation_pair_count = 3
    state.registered_collection_iterations = [15, 16]
    state.replay_corpus_path = str(tmp_path / "old_replay.npz")
    state.replay_corpus_manifest_path = str(tmp_path / "old_manifest.json")
    state.best_world_model_checkpoint = str(tmp_path / "world")
    state.best_actor_checkpoint = str(tmp_path / "actor")
    state.development_world_model_checkpoint = str(tmp_path / "development_world")
    state.development_actor_checkpoint = str(tmp_path / "development_actor")
    state.best_score = 9.0

    event = state.bind_collection_contract(
        curriculum=curriculum,
        contract_id=joint_online_collection_contract_id(curriculum.collection),
        reset_existing_evidence=True,
    )

    assert event is not None and event["evidence_reset"] is True
    assert state.stage_environment_episode_count == 0
    assert state.stage_validation_pair_count == 0
    assert state.registered_collection_iterations == []
    assert state.replay_corpus_path is None
    assert state.best_score is None
    assert state.best_world_model_checkpoint == str(tmp_path / "world")
    assert state.best_actor_checkpoint == str(tmp_path / "actor")
    assert state.development_world_model_checkpoint is None
    assert state.development_actor_checkpoint is None
    assert state.exploration_probability == 0.7


def test_legacy_state_without_development_checkpoints_restores(
    tmp_path: Path,
) -> None:
    curriculum = load_joint_online_curriculum(CONFIG, project_root=ROOT)
    state_path = tmp_path / "curriculum_state.json"
    state = JointOnlineCurriculumState.initial(curriculum)
    state.iteration = 74
    state.save(state_path)
    payload = json.loads(state_path.read_text(encoding="utf-8"))
    payload.pop("development_world_model_checkpoint")
    payload.pop("development_actor_checkpoint")
    state_path.write_text(json.dumps(payload), encoding="utf-8")

    restored = JointOnlineCurriculumState.restore(state_path)

    assert restored.iteration == 74
    assert restored.development_world_model_checkpoint is None
    assert restored.development_actor_checkpoint is None


def test_episode_config_enforces_native_hdv_and_causal_replay() -> None:
    curriculum = load_joint_online_curriculum(CONFIG, project_root=ROOT)
    import yaml

    base = yaml.safe_load(curriculum.base_traffic_config.read_text(encoding="utf-8"))
    raw = build_joint_online_episode_config(
        base=base,
        stage=curriculum.stage(1),
        collection=curriculum.collection,
        seed=7,
        episode_dir=ROOT / "outputs/test_joint_online_config",
        iteration=0,
        safety_reward_multiplier=1.25,
        delay_reward_multiplier=1.1,
    )
    overrides = raw["rule_baseline"]["overrides"]
    assert raw["target_vehicles_per_hour"] == 400
    assert raw["icv_penetration"] == 0.1
    assert raw["traffic"]["penetration_assignment"] == "exact"
    assert raw["route_generation"]["spawn_distance_to_stop_line"] == 150.0
    assert raw["route_generation"]["random_seed"] == 1_000_000_007
    assert raw["surrogate_safety"]["range_m"] == 100.0
    assert overrides["request"]["control_zone_distance"] == 100.0
    assert overrides["integration"]["hdv_execution_mode"] == "sumo_native"
    assert overrides["integration"]["hdv_priority_detection_distance"] == 100.0
    assert (
        overrides["integration"]["hdv_hard_safety_preview_distance_m"] == 100.0
    )
    assert overrides["coordination"]["joint_replay_enabled"] is True
    assert overrides["coordination"]["joint_reward_safety_multiplier"] == 1.25


def test_candidate_requires_actual_dreamer_execution_and_no_teacher() -> None:
    summary = {
        "completion_rate": 1.0,
        "average_waiting_time": 0.5,
        "collision_count": 0,
        "deadlock_count": 0,
        "training_terminated_early": False,
        "joint_model_error_count": 0,
        "joint_planned_vehicle_steps": 12,
        "paired_counterfactual_safety_regression_count": 0,
        "joint_policy_audit": {
            "teacher_action_count": 0,
            "model_provider": {"actor_call_count": 12},
        },
    }
    decision = evaluate_joint_candidate(
        [summary],
        paired_comparisons=(
            {
                "no_regression_passed": True,
                "paired_delta": {
                    "icv": {
                        "mean_waiting_time_delta_seconds": -0.2,
                        "mean_time_loss_delta_seconds": -0.3,
                    }
                },
            },
        ),
    )
    assert decision.accepted is True
    assert decision.metrics["mean_icv_wait_improvement_seconds"] == 0.2
    assert decision.metrics["mean_icv_time_loss_improvement_seconds"] == 0.3


def test_candidate_rejects_online_counterfactual_safety_regression() -> None:
    summary = {
        "completion_rate": 1.0,
        "average_waiting_time": 0.0,
        "collision_count": 0,
        "deadlock_count": 0,
        "training_terminated_early": False,
        "paired_counterfactual_safety_regression_count": 1,
        "joint_model_error_count": 0,
        "joint_planned_vehicle_steps": 12,
        "joint_policy_audit": {
            "teacher_action_count": 0,
            "model_provider": {"actor_call_count": 12},
        },
    }

    decision = evaluate_joint_candidate(
        [summary], paired_comparisons=({"no_regression_passed": True},)
    )

    assert decision.accepted is False
    assert decision.safe_for_further_training is False
    assert "counterfactual_safety_noninferior" in decision.failed_checks


def test_candidate_rejects_paired_time_loss_regression() -> None:
    summary = {
        "completion_rate": 1.0,
        "average_waiting_time": 0.0,
        "collision_count": 0,
        "deadlock_count": 0,
        "training_terminated_early": False,
        "joint_model_error_count": 0,
        "joint_planned_vehicle_steps": 12,
        "joint_policy_audit": {
            "teacher_action_count": 0,
            "model_provider": {"actor_call_count": 12},
        },
    }

    decision = evaluate_joint_candidate(
        [summary],
        paired_comparisons=(
            {
                "no_regression_passed": False,
                "paired_delta": {
                    "icv": {
                        "mean_waiting_time_delta_seconds": 0.0,
                        "mean_time_loss_delta_seconds": 2.9,
                    }
                },
            },
        ),
    )

    assert decision.accepted is False
    assert "paired_no_regression" in decision.failed_checks


def test_candidate_treats_ineligible_paired_evidence_as_unsafe() -> None:
    summary = {
        "completion_rate": 1.0,
        "average_waiting_time": 0.0,
        "collision_count": 0,
        "deadlock_count": 0,
        "training_terminated_early": False,
        "joint_model_error_count": 0,
        "joint_planned_vehicle_steps": 12,
        "joint_policy_audit": {
            "teacher_action_count": 0,
            "model_provider": {"actor_call_count": 12},
        },
    }

    decision = evaluate_joint_candidate(
        [summary],
        paired_comparisons=(
            {
                "eligible_for_aggregate": False,
                "no_regression_passed": False,
                "supervision_gates": {},
            },
        ),
    )

    assert decision.accepted is False
    assert decision.safe_for_further_training is False
    assert "paired_evidence_eligible" in decision.failed_checks
    assert decision.metrics["paired_ineligible_evidence_count"] == 1.0


def test_candidate_requires_every_expected_validation_episode() -> None:
    summary = {
        "completion_rate": 1.0,
        "average_waiting_time": 0.0,
        "collision_count": 0,
        "deadlock_count": 0,
        "training_terminated_early": False,
        "joint_model_error_count": 0,
        "joint_planned_vehicle_steps": 12,
        "joint_policy_audit": {
            "teacher_action_count": 0,
            "model_provider": {"actor_call_count": 12},
        },
    }

    decision = evaluate_joint_candidate(
        [summary],
        paired_comparisons=({"no_regression_passed": True},),
        expected_episode_count=2,
    )

    assert decision.accepted is False
    assert decision.safe_for_further_training is False
    assert "validation_episode_count_complete" in decision.failed_checks
    assert decision.metrics["missing_episode_count"] == 1.0


def test_candidate_marks_absolute_safety_termination_unsafe() -> None:
    summary = {
        "completion_rate": 1.0,
        "average_waiting_time": 0.0,
        "collision_count": 0,
        "deadlock_count": 0,
        "training_terminated_early": True,
        "supervision_failure": {
            "code": "surrogate_safety_critical_icv_conflict"
        },
        "joint_model_error_count": 0,
        "joint_planned_vehicle_steps": 12,
        "joint_policy_audit": {
            "teacher_action_count": 0,
            "model_provider": {"actor_call_count": 12},
        },
    }

    decision = evaluate_joint_candidate(
        [summary], paired_comparisons=({"no_regression_passed": True},)
    )

    assert decision.accepted is False
    assert decision.safe_for_further_training is False
    assert decision.metrics["safety_early_termination_count"] == 1.0


def test_candidate_marks_mixed_paired_regression_unsafe_and_inefficient() -> None:
    summary = {
        "completion_rate": 1.0,
        "average_waiting_time": 0.0,
        "collision_count": 0,
        "deadlock_count": 0,
        "training_terminated_early": False,
        "joint_model_error_count": 0,
        "joint_planned_vehicle_steps": 12,
        "joint_policy_audit": {
            "teacher_action_count": 0,
            "model_provider": {"actor_call_count": 12},
        },
    }
    comparison = {
        "no_regression_passed": False,
        "paired_supervision_failure_code": "paired_safety_regression",
        "supervision_gates": {
            "critical_conflict_noninferiority": False,
            "icv_mean_time_loss_noninferiority": False,
        },
    }

    decision = evaluate_joint_candidate(
        [summary], paired_comparisons=(comparison,)
    )

    assert decision.safe_for_further_training is False
    assert decision.metrics["paired_safety_regression_count"] == 1.0
    assert decision.metrics["paired_efficiency_regression_count"] == 1.0


def test_mixed_safety_and_efficiency_rejection_retunes_both_rewards(
    tmp_path: Path,
) -> None:
    curriculum = load_joint_online_curriculum(CONFIG, project_root=ROOT)
    state = JointOnlineCurriculumState.initial(curriculum)
    state.best_world_model_checkpoint = str(tmp_path / "old_world")
    state.best_actor_checkpoint = str(tmp_path / "old_actor")

    state.register_candidate(
        curriculum=curriculum,
        decision=JointCandidateDecision(
            accepted=False,
            safe_for_further_training=False,
            score=-1.0,
            failed_checks=("paired_no_regression",),
            metrics={"paired_efficiency_regression_count": 1.0},
        ),
        world_model_checkpoint=tmp_path / "new_world",
        actor_checkpoint=tmp_path / "new_actor",
    )

    assert state.safety_reward_multiplier == 1.25
    assert state.delay_reward_multiplier == 1.1


def test_rejected_unsafe_candidate_triggers_rollback_and_reward_retune(
    tmp_path: Path,
) -> None:
    curriculum = load_joint_online_curriculum(CONFIG, project_root=ROOT)
    state = JointOnlineCurriculumState.initial(curriculum)
    state.best_score = 1.0
    state.best_world_model_checkpoint = str(tmp_path / "old_world")
    state.best_actor_checkpoint = str(tmp_path / "old_actor")
    state.development_world_model_checkpoint = str(tmp_path / "unsafe_world")
    state.development_actor_checkpoint = str(tmp_path / "unsafe_actor")
    event = state.register_candidate(
        curriculum=curriculum,
        decision=JointCandidateDecision(
            accepted=False,
            safe_for_further_training=False,
            score=-100.0,
            failed_checks=("collision_free",),
            metrics={},
        ),
        world_model_checkpoint=tmp_path / "new_world",
        actor_checkpoint=tmp_path / "new_actor",
    )
    assert event["rollback_to_best"] is True
    assert event["rollback_world_model_checkpoint"].endswith("old_world")
    assert state.safety_reward_multiplier == 1.25
    assert state.exploration_probability == 0.8
    assert state.development_world_model_checkpoint is None
    assert state.development_actor_checkpoint is None

    promotion = evaluate_joint_stage_promotion(
        state=state,
        stage=curriculum.stage(1),
        candidate=JointCandidateDecision(False, False, -1.0, (), {}),
        validation_pair_count=0,
    )
    assert promotion["passed"] is False
    assert "minimum_environment_episodes" in promotion["failed_checks"]


def test_repeated_rejections_apply_real_exploration_retune() -> None:
    curriculum = load_joint_online_curriculum(CONFIG, project_root=ROOT)
    state = JointOnlineCurriculumState.initial(curriculum)
    state.current_stage_id = 2
    state.exploration_probability = 0.7
    state.consecutive_candidate_rejections = 3

    event = state.apply_pending_retune(curriculum)

    assert event is not None
    assert event["trigger_rejection_count"] == 3
    assert state.exploration_probability == 0.8
    assert state.consecutive_candidate_rejections == 0
    assert state.apply_pending_retune(curriculum) is None


def test_repeated_unsafe_rejections_contract_exploration() -> None:
    curriculum = load_joint_online_curriculum(CONFIG, project_root=ROOT)
    state = JointOnlineCurriculumState.initial(curriculum)
    state.current_stage_id = 3
    state.exploration_probability = 0.7
    state.consecutive_candidate_rejections = 3
    state.history = [
        {
            "candidate_accepted": False,
            "candidate_safe": False,
            "iteration": iteration,
        }
        for iteration in range(3)
    ]

    event = state.apply_pending_retune(curriculum)

    assert event is not None
    assert event["event_type"] == "automatic_safety_exploration_contraction"
    assert event["exploration_adjustment"] == (
        "contract_after_repeated_unsafe_candidates"
    )
    assert state.exploration_probability == 0.56


def test_safe_noninferior_candidate_can_continue_early_online_learning(
    tmp_path: Path,
) -> None:
    curriculum = load_joint_online_curriculum(CONFIG, project_root=ROOT)
    state = JointOnlineCurriculumState.initial(curriculum)
    state.best_score = 10.0
    state.best_world_model_checkpoint = str(tmp_path / "old_world")
    state.best_actor_checkpoint = str(tmp_path / "old_actor")
    event = state.register_candidate(
        curriculum=curriculum,
        decision=JointCandidateDecision(
            accepted=True,
            safe_for_further_training=True,
            score=10.0,
            failed_checks=(),
            metrics={"completion_rate": 1.0},
        ),
        world_model_checkpoint=tmp_path / "new_world",
        actor_checkpoint=tmp_path / "new_actor",
    )

    assert event["candidate_accepted"] is True
    assert event["rollback_to_best"] is False
    assert state.best_actor_checkpoint.endswith("new_actor")
    assert state.development_actor_checkpoint == state.best_actor_checkpoint


def test_safe_rejected_candidate_remains_development_initializer(
    tmp_path: Path,
) -> None:
    curriculum = load_joint_online_curriculum(CONFIG, project_root=ROOT)
    state = JointOnlineCurriculumState.initial(curriculum)
    state.best_score = 10.0
    state.best_world_model_checkpoint = str(tmp_path / "old_world")
    state.best_actor_checkpoint = str(tmp_path / "old_actor")

    event = state.register_candidate(
        curriculum=curriculum,
        decision=JointCandidateDecision(
            accepted=False,
            safe_for_further_training=True,
            score=9.0,
            failed_checks=("paired_no_regression",),
            metrics={"paired_efficiency_regression_count": 1.0},
        ),
        world_model_checkpoint=tmp_path / "new_world",
        actor_checkpoint=tmp_path / "new_actor",
    )

    assert event["candidate_accepted"] is False
    assert event["development_continuation"] is True
    assert state.best_actor_checkpoint.endswith("old_actor")
    assert state.development_world_model_checkpoint.endswith("new_world")
    assert state.development_actor_checkpoint.endswith("new_actor")
    assert state.delay_reward_multiplier == 1.1


def test_multiple_efficiency_regressions_clear_development_initializer(
    tmp_path: Path,
) -> None:
    curriculum = load_joint_online_curriculum(CONFIG, project_root=ROOT)
    state = JointOnlineCurriculumState.initial(curriculum)
    state.best_score = 10.0
    state.best_world_model_checkpoint = str(tmp_path / "old_world")
    state.best_actor_checkpoint = str(tmp_path / "old_actor")
    state.development_world_model_checkpoint = str(tmp_path / "prior_dev_world")
    state.development_actor_checkpoint = str(tmp_path / "prior_dev_actor")

    event = state.register_candidate(
        curriculum=curriculum,
        decision=JointCandidateDecision(
            accepted=False,
            safe_for_further_training=True,
            score=8.0,
            failed_checks=("paired_no_regression",),
            metrics={"paired_efficiency_regression_count": 2.0},
        ),
        world_model_checkpoint=tmp_path / "new_world",
        actor_checkpoint=tmp_path / "new_actor",
    )

    assert event["development_continuation"] is False
    assert event["development_rejection_reason"] == (
        "multiple_paired_efficiency_regressions"
    )
    assert state.development_world_model_checkpoint is None
    assert state.development_actor_checkpoint is None
    assert state.exploration_probability == 1.0
    assert state.safety_reward_multiplier == 1.0
    assert state.delay_reward_multiplier == 1.1


def test_safe_lower_score_on_another_demand_seed_becomes_incumbent(
    tmp_path: Path,
) -> None:
    curriculum = load_joint_online_curriculum(CONFIG, project_root=ROOT)
    state = JointOnlineCurriculumState.initial(curriculum)
    state.best_score = 12.0
    state.best_world_model_checkpoint = str(tmp_path / "old_world")
    state.best_actor_checkpoint = str(tmp_path / "old_actor")

    event = state.register_candidate(
        curriculum=curriculum,
        decision=JointCandidateDecision(
            accepted=True,
            safe_for_further_training=True,
            score=9.0,
            failed_checks=(),
            metrics={"completion_rate": 1.0},
        ),
        world_model_checkpoint=tmp_path / "new_world",
        actor_checkpoint=tmp_path / "new_actor",
    )

    assert event["candidate_accepted"] is True
    assert event["score_noninferior_to_previous_seed"] is False
    assert state.best_score == 9.0
    assert state.best_actor_checkpoint.endswith("new_actor")
