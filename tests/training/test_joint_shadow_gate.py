from __future__ import annotations

from src.training.joint_shadow_gate import (
    JointShadowGateConfig,
    _evaluate_counterfactual_planner_shadow_episode,
    evaluate_joint_shadow_episode,
)


def test_joint_shadow_gate_separates_read_only_safety_from_model_quality() -> None:
    summary = _summary()

    decision = evaluate_joint_shadow_episode(summary, JointShadowGateConfig())

    assert decision["passed"]
    assert decision["checks"]["executed_episode_collision_free"]
    assert decision["checks"]["model_action_error_bounded"]
    assert decision["checks"]["model_checkpoint_still_unapproved"]


def test_safe_teacher_execution_does_not_hide_bad_model_plan() -> None:
    summary = _summary()
    summary["joint_policy_audit"]["active_unit_action_mae"] = 0.5
    summary["joint_policy_audit"]["model_no_stop_plan_rate"] = 0.01

    decision = evaluate_joint_shadow_episode(summary, JointShadowGateConfig())

    assert not decision["passed"]
    assert decision["checks"]["executed_episode_collision_free"]
    assert "model_action_error_bounded" in decision["failed_checks"]
    assert "model_no_stop_rate_noninferior" in decision["failed_checks"]


def test_shadow_gate_rejects_any_learned_policy_actuation() -> None:
    summary = _summary()
    summary["joint_policy_audit"]["model_control_action_count"] = 1

    decision = evaluate_joint_shadow_episode(summary, JointShadowGateConfig())

    assert not decision["passed"]
    assert "teacher_remained_executed" in decision["failed_checks"]


def test_common_environment_rejections_do_not_fail_actor_gate() -> None:
    summary = _summary()
    audit = summary["joint_policy_audit"]
    audit["model_rejection_rate"] = 0.25
    audit["teacher_rejection_rate"] = 0.25
    audit["model_additional_rejection_rate"] = 0.0

    decision = evaluate_joint_shadow_episode(summary, JointShadowGateConfig())

    assert decision["passed"]


def test_model_only_rejections_fail_actor_gate() -> None:
    summary = _summary()
    summary["joint_policy_audit"]["model_additional_rejection_rate"] = 0.02

    decision = evaluate_joint_shadow_episode(summary, JointShadowGateConfig())

    assert not decision["passed"]
    assert "model_additional_rejection_rate_bounded" in decision["failed_checks"]


def test_self_recurrent_gate_rejects_teacher_forced_actor_continuity() -> None:
    summary = _summary()
    gate = JointShadowGateConfig(require_self_recurrent_actor_continuity=True)

    decision = evaluate_joint_shadow_episode(summary, gate)

    assert not decision["passed"]
    assert "actor_continuity_feedback_contract" in decision["failed_checks"]


def test_self_recurrent_gate_accepts_complete_model_feedback() -> None:
    summary = _summary()
    audit = summary["joint_policy_audit"]
    audit["actor_continuity_feedback_source"] = "self_recurrent_model_hard_projection"
    audit["model_continuity_commit_count"] = 100
    audit["model_continuity_fallback_count"] = 0
    gate = JointShadowGateConfig(require_self_recurrent_actor_continuity=True)

    decision = evaluate_joint_shadow_episode(summary, gate)

    assert decision["passed"]


def test_counterfactual_planner_gate_allows_bounded_deliberate_divergence() -> None:
    summary = _summary()
    audit = summary["joint_policy_audit"]
    audit["active_unit_action_mae"] = 0.5
    audit["model_runtime_audit"].update(
        {
            "counterfactual_planner_selection_count": 100,
            "counterfactual_planner_active_selection_count": 80,
            "counterfactual_candidate_count": 600,
            "counterfactual_feasible_candidate_count": 600,
            "counterfactual_q_selected_count": 20,
            "counterfactual_inference_error_count": 0,
            "counterfactual_ood_fallback_count": 0,
            "counterfactual_maximum_feature_rms_z": 4.0,
            "counterfactual_maximum_feature_absolute_z": 20.0,
            "counterfactual_maximum_twin_disagreement": 0.8,
            "counterfactual_disagreement_fallback_count": 10,
            "counterfactual_critic_risk_head_used": False,
        }
    )

    actor_decision = evaluate_joint_shadow_episode(summary, JointShadowGateConfig())
    planner_decision = _evaluate_counterfactual_planner_shadow_episode(
        summary,
        actor_decision,
        planner_config={
            "maximum_feature_rms_z": 6.0,
            "maximum_feature_absolute_z": 25.0,
        },
    )

    assert not actor_decision["passed"]
    assert planner_decision["passed"]
    assert "model_action_error_bounded" not in planner_decision["checks"]
    assert planner_decision["checks"]["counterfactual_ranking_materially_active"]


def _summary() -> dict[str, object]:
    return {
        "training_terminated_early": False,
        "supervision_failure": None,
        "collision_count": 0,
        "deadlock_count": 0,
        "teleport_count": 0,
        "joint_policy_audit": {
            "read_only_shadow": True,
            "executed_policy": "eta_fairness_joint_teacher",
            "model_control_action_count": 0,
            "sumo_command_count": 0,
            "actual_action_feedback_to_model": True,
            "hard_error_count": 0,
            "selection_count": 100,
            "executed_teacher_action_count": 100,
            "active_slot_steps": 250,
            "model_proposal_count": 100,
            "model_projection_count": 100,
            "active_unit_action_mae": 0.12,
            "model_rejection_rate": 0.01,
            "teacher_rejection_rate": 0.01,
            "model_additional_rejection_rate": 0.0,
            "mean_projected_target_time_absolute_error_seconds": 1.0,
            "model_teacher_passage_coverage": 0.99,
            "model_no_stop_plan_rate": 0.30,
            "teacher_no_stop_plan_rate": 0.35,
            "model_runtime_audit": {
                "actor_approved": False,
                "online_control_allowed": False,
                "shadow_checkpoint_allowed": True,
            },
        },
    }
