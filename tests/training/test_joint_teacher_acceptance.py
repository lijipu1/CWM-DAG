from __future__ import annotations

from src.training.joint_teacher_acceptance import (
    JointTeacherGateConfig,
    _seed_config,
    evaluate_joint_teacher_episode,
)
from src.agents.roadside.joint_observation import JOINT_OBSERVATION_SCHEMA


def _passing_summary() -> dict:
    return {
        "training_terminated_early": False,
        "supervision_failure": None,
        "completion_rate": 0.98,
        "collision_count": 0,
        "teleport_count": 0,
        "deadlock_count": 0,
        "hard_counters": {"unauthorized_stopline_crossing_count": 0},
        "control_attributed_emergency_braking_count": 0,
        "surrogate_safety": {
            "geometry_validation_available": True,
            "icv_involved_critical_encounter_count": 0,
            "icv_involved_teacher_gate_critical_encounter_count": 0,
        },
        "unnecessary_wait_count": 0,
        "icv_starvation_vehicle_count": 0,
        "maximum_avoidable_icv_request_wait_seconds": 0.0,
        "average_waiting_time": 2.0,
        "joint_no_stop_plan_rate": 0.4,
        "joint_model_error_count": 0,
        "joint_diffusion_error_count": 0,
        "joint_vlm_error_count": 0,
        "spawn_boundary_violation_count": 0,
        "joint_replay_manifest": {
            "schema_version": "roadside_joint_replay_v1_causal",
            "observation_schema": JOINT_OBSERVATION_SCHEMA,
            "action_semantics": (
                "stable_icv_slot_x_priority_arrival_speed_flexibility_unit_interval"
            ),
            "posterior_action_semantics": "previous_joint_action_t_minus_1",
            "current_action_in_source_latent_count": 0,
            "seed100_access_count": 0,
        },
    }


def test_joint_teacher_gate_accepts_safe_causal_no_stop_episode() -> None:
    decision = evaluate_joint_teacher_episode(
        _passing_summary(), JointTeacherGateConfig()
    )
    assert decision["passed"]
    assert decision["failed_checks"] == []


def test_joint_teacher_gate_uses_effective_continuous_coordination() -> None:
    summary = _passing_summary()
    summary["joint_no_stop_plan_rate"] = 0.1
    summary["joint_continuous_coordination_rate"] = 0.3

    decision = evaluate_joint_teacher_episode(summary, JointTeacherGateConfig())

    assert decision["passed"]
    assert decision["metrics"]["joint_no_stop_plan_rate"] == 0.1
    assert decision["metrics"]["joint_continuous_coordination_rate"] == 0.3


def test_joint_teacher_gate_rejects_wait_and_critical_conflict() -> None:
    summary = _passing_summary()
    summary["unnecessary_wait_count"] = 1
    summary["surrogate_safety"]["icv_involved_critical_encounter_count"] = 1
    summary["surrogate_safety"][
        "icv_involved_teacher_gate_critical_encounter_count"
    ] = 1
    decision = evaluate_joint_teacher_episode(summary, JointTeacherGateConfig())
    assert not decision["passed"]
    assert decision["failed_checks"] == [
        "no_critical_icv_encounter",
        "no_unnecessary_icv_wait",
    ]


def test_joint_teacher_gate_rejects_unauthorized_stopline_crossing() -> None:
    summary = _passing_summary()
    summary["hard_counters"]["unauthorized_stopline_crossing_count"] = 1

    decision = evaluate_joint_teacher_episode(summary, JointTeacherGateConfig())

    assert not decision["passed"]
    assert decision["failed_checks"] == ["no_unauthorized_stopline_crossing"]


def test_joint_teacher_gate_keeps_absolute_precontrol_risk_auditable() -> None:
    summary = _passing_summary()
    summary["surrogate_safety"]["icv_involved_critical_encounter_count"] = 1
    summary["surrogate_safety"]["icv_involved_precontrol_critical_encounter_count"] = 1

    decision = evaluate_joint_teacher_episode(summary, JointTeacherGateConfig())

    assert decision["passed"]
    assert decision["metrics"]["critical_icv_encounter_count"] == 1
    assert decision["metrics"]["teacher_gate_critical_icv_encounter_count"] == 0


def test_joint_teacher_gate_rejects_legacy_waiting_observation_semantics() -> None:
    summary = _passing_summary()
    summary["joint_replay_manifest"]["observation_schema"] = "roadside_joint_scene_v1"

    decision = evaluate_joint_teacher_episode(summary, JointTeacherGateConfig())

    assert not decision["passed"]
    assert decision["failed_checks"] == ["causal_joint_replay_present"]


def test_joint_teacher_seed_config_allows_last_upstream_vehicles_to_finish(
    tmp_path,
) -> None:
    raw = _seed_config(
        {
            "cooldown_seconds": 30,
            "paths": {},
            "rule_baseline": {"overrides": {}},
        },
        seed=7,
        seed_dir=tmp_path / "seed_7",
        sumo_dir=tmp_path / "seed_7/sumo",
    )

    assert raw["cooldown_seconds"] == 60.0


def test_joint_teacher_seed_config_tracks_fixed_penetration_stage(tmp_path) -> None:
    raw = _seed_config(
        {
            "icv_penetration": 0.1,
            "cooldown_seconds": 180,
            "paths": {},
            "rule_baseline": {"overrides": {}},
        },
        seed=13,
        seed_dir=tmp_path / "seed_13",
        sumo_dir=tmp_path / "seed_13/sumo",
    )

    coordination = raw["rule_baseline"]["overrides"]["coordination"]
    assert coordination["joint_replay_scenario_id"] == "joint_teacher_p010_seed13"
    assert coordination["joint_curriculum_stage_id"] == 3
