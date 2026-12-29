from __future__ import annotations

from src.training.joint_protected_canary import (
    ZERO_HARD_COUNTERS,
    JointProtectedCanaryGateConfig,
    evaluate_joint_protected_canary_episode,
)


def test_protected_canary_accepts_safe_executed_model_timing() -> None:
    decision = evaluate_joint_protected_canary_episode(
        _summary(),
        _teacher_summary(),
        {"passed": True},
        JointProtectedCanaryGateConfig(),
    )

    assert decision["passed"]
    assert decision["checks"]["model_timing_executed"]
    assert decision["checks"]["teacher_speed_anchor_active"]
    assert decision["metrics"]["model_timing_execution_rate"] == 0.8
    assert decision["metrics"]["model_material_target_advance_count"] == 0
    assert decision["metrics"]["model_material_target_delay_count"] == 0


def test_protected_canary_rejects_all_teacher_fallback() -> None:
    summary = _summary()
    audit = summary["joint_policy_audit"]
    audit["model_timing_execution_count"] = 0
    audit["model_control_action_count"] = 0
    audit["teacher_fallback_count"] = 100

    decision = evaluate_joint_protected_canary_episode(
        summary,
        _teacher_summary(),
        {"passed": True},
        JointProtectedCanaryGateConfig(),
    )

    assert not decision["passed"]
    assert "model_timing_executed" in decision["failed_checks"]
    assert "minimum_model_timing_execution_rate" in decision["failed_checks"]


def test_efficiency_cannot_hide_canary_safety_failure() -> None:
    summary = _summary()
    summary["average_waiting_time"] = 0.1
    summary["average_delay"] = 0.1
    summary["throughput_vph"] = 2000.0
    summary["collision_count"] = 1
    summary["hard_counters"]["collision_count"] = 1

    decision = evaluate_joint_protected_canary_episode(
        summary,
        _teacher_summary(),
        {"passed": True},
        JointProtectedCanaryGateConfig(),
    )

    assert not decision["passed"]
    assert "collision_free" in decision["failed_checks"]
    assert "all_hard_control_counters_zero" in decision["failed_checks"]
    assert decision["checks"]["average_wait_noninferior"]


def test_protected_canary_rejects_unpaired_route() -> None:
    decision = evaluate_joint_protected_canary_episode(
        _summary(),
        _teacher_summary(),
        {"passed": False},
        JointProtectedCanaryGateConfig(),
    )

    assert not decision["passed"]
    assert decision["failed_checks"] == ["exact_paired_route"]


def _teacher_summary() -> dict[str, object]:
    return {
        "completion_rate": 1.0,
        "average_waiting_time": 5.0,
        "average_delay": 10.0,
        "travel_time": 30.0,
        "throughput_vph": 1400.0,
        "joint_no_stop_plan_rate": 0.30,
    }


def _summary() -> dict[str, object]:
    hard_counters = {key: 0 for key in ZERO_HARD_COUNTERS}
    return {
        "training_terminated_early": False,
        "supervision_failure": None,
        "completion_rate": 1.0,
        "collision_count": 0,
        "teleport_count": 0,
        "deadlock_count": 0,
        "hard_counters": hard_counters,
        "control_attributed_emergency_braking_count": 0,
        "surrogate_safety": {
            "geometry_validation_available": True,
            "icv_involved_teacher_gate_critical_encounter_count": 0,
        },
        "unnecessary_wait_count": 0,
        "icv_starvation_vehicle_count": 0,
        "maximum_avoidable_icv_request_wait_seconds": 0.0,
        "spawn_boundary_violation_count": 0,
        "joint_model_error_count": 0,
        "joint_diffusion_error_count": 0,
        "joint_vlm_error_count": 0,
        "joint_service_order_inversion_count": 0,
        "average_waiting_time": 5.1,
        "average_delay": 10.1,
        "travel_time": 30.1,
        "throughput_vph": 1400.0,
        "joint_no_stop_plan_rate": 0.29,
        "joint_policy_audit": {
            "policy": "joint_dreamerv3_protected_timing_canary_v1",
            "read_only_shadow": False,
            "executed_policy": "protected_dreamerv3_timing_or_teacher_fallback",
            "speed_control_source": "teacher_projected_feasible_speed",
            "model_checkpoint_remains_unapproved": True,
            "selection_count": 120,
            "active_selection_count": 100,
            "model_proposal_count": 120,
            "model_commit_count": 120,
            "model_timing_execution_count": 80,
            "model_material_timing_execution_count": 40,
            "model_executed_target_advance_seconds": 20.0,
            "model_executed_target_absolute_change_seconds": 25.0,
            "model_control_action_count": 80,
            "teacher_fallback_count": 20,
            "hard_error_count": 0,
            "maximum_executed_target_time_difference_seconds": 1.5,
            "maximum_executed_target_delay_vs_teacher_seconds": 0.0,
            "sumo_command_count": 0,
            "actual_action_feedback_to_rssm": True,
            "actual_action_feedback_to_actor_continuity": True,
            "model_runtime_audit": {
                "actor_approved": False,
                "online_control_allowed": False,
                "shadow_checkpoint_allowed": True,
            },
        },
    }
