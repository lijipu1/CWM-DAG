from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.curriculum.stage_manager import StageManager, StageMetrics
from src.training.supervisor import AtomicCheckpointStore, EpisodeBoundaryConfigCatalog, SupervisorConfig, TrainingSupervisor


def test_curriculum_gate_rejects_hard_errors() -> None:
    manager = StageManager()
    decision = manager.evaluate(
        StageMetrics(
            episodes=100,
            completion_rate=1.0,
            collision_rate=0.0,
            deadlock_rate=0.0,
            abrupt_control_rate=0.0,
            mean_delay_improvement=0.0,
            long_tail_success_rate=0.0,
            hard_error_count=1,
        )
    )
    assert not decision.passed
    assert "hard_error_count" in decision.failed_gates


def test_deadlock_monitor_requires_configured_consecutive_steps(tmp_path: Path) -> None:
    supervisor = TrainingSupervisor(
        tmp_path,
        SupervisorConfig(deadlock_consecutive_steps=3, plateau_evaluation_windows=3),
    )
    assert supervisor.observe_intersection(step=0, vehicle_speeds=(0.0,), snapshot={}) is None
    assert supervisor.observe_intersection(step=1, vehicle_speeds=(0.0,), snapshot={}) is None
    event = supervisor.observe_intersection(step=2, vehicle_speeds=(0.0,), snapshot={})
    assert event is not None and event.code == "deadlock"
    assert (tmp_path / "diagnosis_step_00000002.json").exists()
    diagnosis = json.loads((tmp_path / "diagnosis.json").read_text(encoding="utf-8"))
    assert "abnormal_frame_trajectory" in diagnosis
    assert "failed_action" in diagnosis
    assert "reward_component_absolute_shares" in diagnosis


def test_supervisor_records_sumo_emergency_braking(tmp_path: Path) -> None:
    supervisor = TrainingSupervisor(tmp_path)

    event = supervisor.observe_post_episode_safety(
        step=900,
        emergency_braking_count=1,
        snapshot={"output_dir": "episode", "reward_components": {}},
    )

    assert event is not None
    assert event.code == "sumo_emergency_braking"
    diagnosis = json.loads((tmp_path / "diagnosis.json").read_text())
    assert diagnosis["failure"]["snapshot"]["emergency_braking_count"] == 1


def test_supervisor_can_defer_emergency_braking_to_paired_safety_gate(
    tmp_path: Path,
) -> None:
    supervisor = TrainingSupervisor(
        tmp_path,
        SupervisorConfig(
            enforce_absolute_sumo_emergency_braking_gate=False,
            enforce_absolute_icv_surrogate_gate=False,
        ),
    )

    event = supervisor.observe_post_episode_safety(
        step=100,
        emergency_braking_count=1,
        critical_icv_encounter_count=2,
        geometry_validation_available=True,
        snapshot={"paired_evaluation": True},
    )

    assert event is None
    assert not supervisor.failure_events


def test_supervisor_rejects_geometry_validated_icv_conflict(tmp_path: Path) -> None:
    supervisor = TrainingSupervisor(tmp_path)

    event = supervisor.observe_post_episode_safety(
        step=900,
        emergency_braking_count=0,
        critical_icv_encounter_count=1,
        geometry_validation_available=True,
        snapshot={"surrogate_safety": {"encounters": []}},
    )

    assert event is not None
    assert event.code == "surrogate_safety_critical_icv_conflict"


def test_paired_supervisor_defers_icv_conflict_to_exact_baseline(
    tmp_path: Path,
) -> None:
    supervisor = TrainingSupervisor(
        tmp_path,
        SupervisorConfig(enforce_absolute_icv_surrogate_gate=False),
    )

    event = supervisor.observe_post_episode_safety(
        step=900,
        emergency_braking_count=0,
        critical_icv_encounter_count=1,
        geometry_validation_available=True,
        snapshot={"surrogate_safety": {"encounters": []}},
    )

    assert event is None


def test_supervisor_rejects_missing_surrogate_safety_evidence(tmp_path: Path) -> None:
    supervisor = TrainingSupervisor(tmp_path)

    event = supervisor.observe_post_episode_safety(
        step=900,
        emergency_braking_count=0,
        geometry_validation_available=False,
        snapshot={},
    )

    assert event is not None
    assert event.code == "surrogate_safety_evidence_missing"


def test_supervisor_records_paired_efficiency_regression(tmp_path: Path) -> None:
    supervisor = TrainingSupervisor(tmp_path)
    event = supervisor.observe_paired_evaluation(
        step=100,
        comparison={
            "route_identity": {"passed": True},
            "vehicle_manifest_identity": {"passed": True},
            "pair_contract": {"only_control_condition_differs": True},
            "supervision_gates": {
                "collision_noninferiority": True,
                "icv_mean_wait_noninferiority": False,
            },
            "paired_delta": {"icv": {"mean_waiting_time_delta_seconds": 1.0}},
        },
        snapshot={"episode": 1},
    )

    assert event is not None
    assert event.code == "paired_efficiency_regression"
    diagnosis = json.loads((tmp_path / "diagnosis.json").read_text())
    assert "icv_mean_wait_noninferiority" in diagnosis["failure"]["snapshot"][
        "failed_paired_gates"
    ]


def test_supervisor_classifies_trajectory_emergency_deceleration_as_safety(
    tmp_path: Path,
) -> None:
    supervisor = TrainingSupervisor(tmp_path)
    event = supervisor.observe_paired_evaluation(
        step=100,
        comparison={
            "route_identity": {"passed": True},
            "vehicle_manifest_identity": {"passed": True},
            "pair_contract": {"only_control_condition_differs": True},
            "supervision_gates": {
                "trajectory_emergency_deceleration_noninferiority": False,
            },
        },
        snapshot={},
    )

    assert event is not None
    assert event.code == "paired_safety_regression"


def test_supervisor_stops_starved_icv(tmp_path: Path) -> None:
    supervisor = TrainingSupervisor(
        tmp_path,
        SupervisorConfig(
            maximum_icv_wait_seconds=3.0,
            starvation_clear_gap_consecutive_steps=1,
        ),
    )
    assert supervisor.observe_intersection(
        step=4,
        vehicle_speeds=(),
        icv_waiting_times=(2.9,),
        snapshot={"simulation_time": 4.0},
    ) is None
    event = supervisor.observe_icv_efficiency(
        step=4,
        control_rows=(
            {
                "vehicle_id": "icv",
                "request_waiting_time": 3.0,
                "inside_conflict_zone": False,
                "immediate_entry_safe": True,
                "immediate_entry_conflicting_vehicle_ids": "[]",
                "immediate_entry_hdv_conflict_vehicle_ids": "[]",
                "immediate_entry_failed_checks": "[]",
            },
        ),
        safety_rows=(),
        snapshot={"simulation_time": 4.0},
    )
    assert event is not None
    assert event.code == "icv_starvation"


def test_supervisor_stops_episode_at_absolute_icv_wait_limit(
    tmp_path: Path,
) -> None:
    supervisor = TrainingSupervisor(
        tmp_path,
        SupervisorConfig(maximum_icv_wait_seconds=3.0),
    )

    event = supervisor.observe_intersection(
        step=15,
        vehicle_speeds=(8.0,),
        icv_waiting_times=(1.0, 3.0),
        snapshot={"simulation_time": 3.0},
    )

    assert event is not None
    assert event.code == "icv_wait_limit"
    assert event.snapshot["maximum_icv_wait_seconds"] == 3.0


def test_supervisor_can_defer_absolute_wait_to_vehicle_specific_starvation(
    tmp_path: Path,
) -> None:
    supervisor = TrainingSupervisor(
        tmp_path,
        SupervisorConfig(
            maximum_icv_wait_seconds=3.0,
            enforce_absolute_icv_wait_gate=False,
        ),
    )

    assert supervisor.observe_intersection(
        step=15,
        vehicle_speeds=(0.0,),
        icv_waiting_times=(8.0,),
        snapshot={"simulation_time": 8.0},
    ) is None

    # A legal HDV blocker remains a diagnostic long wait, not starvation.
    assert supervisor.observe_icv_efficiency(
        step=15,
        control_rows=(
            {
                "vehicle_id": "icv",
                "request_waiting_time": 8.0,
                "inside_conflict_zone": False,
                "crossing_authorized": False,
                "immediate_entry_safe": False,
                "immediate_entry_conflicting_vehicle_ids": '["hdv"]',
                "immediate_entry_hdv_conflict_vehicle_ids": '["hdv"]',
                "immediate_entry_physical_hdv_conflict_vehicle_ids": '["hdv"]',
                "immediate_entry_failed_checks": '["hdv_rule_conflict"]',
            },
        ),
        safety_rows=(),
        snapshot={"simulation_time": 8.0},
    ) is None


def test_supervisor_allows_one_control_tick_when_a_blocked_gap_first_clears(
    tmp_path: Path,
) -> None:
    supervisor = TrainingSupervisor(
        tmp_path,
        SupervisorConfig(
            maximum_icv_wait_seconds=3.0,
            starvation_clear_gap_consecutive_steps=2,
        ),
    )
    blocked = {
        "vehicle_id": "icv",
        "request_waiting_time": 5.0,
        "inside_conflict_zone": False,
        "crossing_authorized": False,
        "immediate_entry_safe": False,
        "immediate_entry_conflicting_vehicle_ids": '["hdv"]',
        "immediate_entry_hdv_conflict_vehicle_ids": '["hdv"]',
        "immediate_entry_physical_hdv_conflict_vehicle_ids": '["hdv"]',
        "immediate_entry_failed_checks": '["physical_hdv_conflict"]',
    }
    clear = {
        **blocked,
        "immediate_entry_safe": True,
        "immediate_entry_conflicting_vehicle_ids": "[]",
        "immediate_entry_hdv_conflict_vehicle_ids": "[]",
        "immediate_entry_physical_hdv_conflict_vehicle_ids": "[]",
        "immediate_entry_failed_checks": "[]",
    }

    assert supervisor.observe_icv_efficiency(
        step=1,
        control_rows=(blocked,),
        safety_rows=(),
        snapshot={"simulation_time": 1.0},
    ) is None
    assert supervisor.observe_icv_efficiency(
        step=2,
        control_rows=(clear,),
        safety_rows=(),
        snapshot={"simulation_time": 1.2},
    ) is None
    event = supervisor.observe_icv_efficiency(
        step=3,
        control_rows=(clear,),
        safety_rows=(),
        snapshot={"simulation_time": 1.4},
    )

    assert event is not None
    assert event.code == "icv_starvation"
    assert event.snapshot["starvation_clear_gap_steps"] == 2


def test_supervisor_records_legal_hdv_wait_without_false_starvation(
    tmp_path: Path,
) -> None:
    supervisor = TrainingSupervisor(
        tmp_path,
        SupervisorConfig(maximum_icv_wait_seconds=3.0),
    )

    event = supervisor.observe_icv_efficiency(
        step=4,
        control_rows=(
            {
                "vehicle_id": "icv",
                "request_waiting_time": 3.0,
                "inside_conflict_zone": False,
                "immediate_entry_hdv_conflict_vehicle_ids": '["hdv"]',
                "immediate_entry_failed_checks": '["hdv_rule_conflict", "pet"]',
            },
        ),
        safety_rows=(),
        snapshot={"simulation_time": 4.0},
    )

    assert event is None


def test_supervisor_does_not_treat_future_st_graph_occupancy_as_clear_gap(
    tmp_path: Path,
) -> None:
    supervisor = TrainingSupervisor(
        tmp_path,
        SupervisorConfig(
            maximum_icv_wait_seconds=3.0,
            starvation_clear_gap_consecutive_steps=2,
        ),
    )
    clear_now_but_occupied_during_traversal = {
        "vehicle_id": "icv",
        "request_waiting_time": 21.0,
        "inside_conflict_zone": False,
        "crossing_authorized": False,
        "immediate_entry_safe": True,
        "immediate_entry_exact_junction_foes_available": True,
        "immediate_entry_native_priority_open": True,
        "immediate_entry_conflicting_vehicle_ids": "[]",
        "immediate_entry_hdv_conflict_vehicle_ids": "[]",
        "immediate_entry_physical_hdv_conflict_vehicle_ids": "[]",
        "immediate_entry_hdv_precedence_vehicle_ids": "[]",
        "immediate_entry_failed_checks": "[]",
        "immediate_entry_future_schedule_blockers": (
            '["hard_occupancy_pet:sumo_native_hdv:hdv"]'
        ),
    }

    for step in range(1, 4):
        assert supervisor.observe_icv_efficiency(
            step=step,
            control_rows=(clear_now_but_occupied_during_traversal,),
            safety_rows=(),
            snapshot={"simulation_time": float(step)},
        ) is None

    executable_gap = {
        **clear_now_but_occupied_during_traversal,
        "immediate_entry_future_schedule_blockers": "[]",
    }
    assert supervisor.observe_icv_efficiency(
        step=4,
        control_rows=(executable_gap,),
        safety_rows=(),
        snapshot={"simulation_time": 4.0},
    ) is None
    event = supervisor.observe_icv_efficiency(
        step=5,
        control_rows=(executable_gap,),
        safety_rows=(),
        snapshot={"simulation_time": 5.0},
    )

    assert event is not None
    assert event.code == "icv_starvation"


def test_supervisor_respects_exact_native_priority_when_geometry_is_clear(
    tmp_path: Path,
) -> None:
    supervisor = TrainingSupervisor(
        tmp_path,
        SupervisorConfig(
            maximum_icv_wait_seconds=3.0,
            starvation_clear_gap_consecutive_steps=1,
        ),
    )

    event = supervisor.observe_icv_efficiency(
        step=4,
        control_rows=(
            {
                "vehicle_id": "yielding_icv",
                "request_waiting_time": 21.0,
                "inside_conflict_zone": False,
                "crossing_authorized": False,
                "immediate_entry_safe": True,
                "immediate_entry_exact_junction_foes_available": True,
                "immediate_entry_native_priority_open": False,
                "immediate_entry_conflicting_vehicle_ids": "[]",
                "immediate_entry_hdv_conflict_vehicle_ids": "[]",
                "immediate_entry_physical_hdv_conflict_vehicle_ids": "[]",
                "immediate_entry_hdv_precedence_vehicle_ids": "[]",
                "immediate_entry_failed_checks": "[]",
            },
        ),
        safety_rows=(),
        snapshot={"simulation_time": 379.6},
    )

    assert event is None


def test_supervisor_records_committed_icv_wait_without_false_starvation(
    tmp_path: Path,
) -> None:
    supervisor = TrainingSupervisor(
        tmp_path,
        SupervisorConfig(maximum_icv_wait_seconds=3.0),
    )

    event = supervisor.observe_icv_efficiency(
        step=4,
        control_rows=(
            {
                "vehicle_id": "icv_waiting",
                "request_waiting_time": 3.0,
                "inside_conflict_zone": False,
                "immediate_entry_hdv_conflict_vehicle_ids": "[]",
                "immediate_entry_unavoidable_icv_conflict_vehicle_ids": (
                    '["icv_inside"]'
                ),
                "immediate_entry_failed_checks": '["pet"]',
            },
        ),
        safety_rows=(),
        snapshot={"simulation_time": 4.0},
    )

    assert event is None


def test_supervisor_records_physical_hdv_wait_without_false_starvation(
    tmp_path: Path,
) -> None:
    supervisor = TrainingSupervisor(
        tmp_path,
        SupervisorConfig(maximum_icv_wait_seconds=3.0),
    )

    event = supervisor.observe_icv_efficiency(
        step=4,
        control_rows=(
            {
                "vehicle_id": "icv_waiting",
                "request_waiting_time": 3.0,
                "inside_conflict_zone": False,
                "immediate_entry_hdv_conflict_vehicle_ids": "[]",
                "immediate_entry_unavoidable_icv_conflict_vehicle_ids": "[]",
                "immediate_entry_physical_hdv_conflict_vehicle_ids": (
                    '["hdv_close"]'
                ),
                "immediate_entry_failed_checks": '["pet"]',
            },
        ),
        safety_rows=(),
        snapshot={"simulation_time": 4.0},
    )

    assert event is None


def test_supervisor_records_native_hdv_service_wait_without_false_starvation(
    tmp_path: Path,
) -> None:
    supervisor = TrainingSupervisor(
        tmp_path,
        SupervisorConfig(maximum_icv_wait_seconds=3.0),
    )

    event = supervisor.observe_icv_efficiency(
        step=4,
        control_rows=(
            {
                "vehicle_id": "icv_waiting",
                "request_waiting_time": 3.0,
                "inside_conflict_zone": False,
                "immediate_entry_hdv_conflict_vehicle_ids": "[]",
                "immediate_entry_unavoidable_icv_conflict_vehicle_ids": "[]",
                "immediate_entry_physical_hdv_conflict_vehicle_ids": "[]",
                "native_hdv_service_conflict_vehicle_ids": '["hdv_waiting"]',
                "immediate_entry_failed_checks": "[]",
            },
        ),
        safety_rows=(),
        snapshot={"simulation_time": 4.0},
    )

    assert event is None


def test_supervisor_records_non_displaceable_icv_wait_without_false_starvation(
    tmp_path: Path,
) -> None:
    supervisor = TrainingSupervisor(
        tmp_path,
        SupervisorConfig(maximum_icv_wait_seconds=3.0),
    )

    event = supervisor.observe_icv_efficiency(
        step=4,
        control_rows=(
            {
                "vehicle_id": "icv_waiting",
                "request_waiting_time": 3.0,
                "inside_conflict_zone": False,
                "immediate_entry_hdv_conflict_vehicle_ids": "[]",
                "immediate_entry_unavoidable_icv_conflict_vehicle_ids": "[]",
                "immediate_entry_physical_hdv_conflict_vehicle_ids": "[]",
                "safe_gap_non_displaceable_icv_conflict_vehicle_ids": (
                    '["icv_near_line"]'
                ),
                "immediate_entry_failed_checks": "[]",
            },
        ),
        safety_rows=(),
        snapshot={"simulation_time": 4.0},
    )

    assert event is None


def test_supervisor_does_not_report_starvation_on_release_frame(
    tmp_path: Path,
) -> None:
    supervisor = TrainingSupervisor(
        tmp_path,
        SupervisorConfig(maximum_icv_wait_seconds=3.0),
    )

    event = supervisor.observe_icv_efficiency(
        step=4,
        control_rows=(
            {
                "vehicle_id": "icv_released",
                "request_waiting_time": 4.0,
                "inside_conflict_zone": False,
                "crossing_authorized": True,
                "immediate_entry_hdv_conflict_vehicle_ids": "[]",
                "immediate_entry_unavoidable_icv_conflict_vehicle_ids": "[]",
                "immediate_entry_physical_hdv_conflict_vehicle_ids": "[]",
                "immediate_entry_failed_checks": "[]",
            },
        ),
        safety_rows=(),
        snapshot={"simulation_time": 4.0},
    )

    assert event is None


def test_supervisor_attributes_queue_wait_to_the_lane_leader(
    tmp_path: Path,
) -> None:
    supervisor = TrainingSupervisor(
        tmp_path,
        SupervisorConfig(maximum_icv_wait_seconds=3.0),
    )

    event = supervisor.observe_icv_efficiency(
        step=4,
        control_rows=(
            {
                "vehicle_id": "icv_follower",
                "leader_id": "icv_leader",
                "request_waiting_time": 4.0,
                "inside_conflict_zone": False,
                "crossing_authorized": False,
                "immediate_entry_hdv_conflict_vehicle_ids": "[]",
                "immediate_entry_unavoidable_icv_conflict_vehicle_ids": "[]",
                "immediate_entry_physical_hdv_conflict_vehicle_ids": "[]",
                "immediate_entry_failed_checks": '["leader_gap"]',
            },
        ),
        safety_rows=(),
        snapshot={"simulation_time": 4.0},
    )

    assert event is None


def test_supervisor_attributes_sumo_delegated_queue_wait_to_close_leader(
    tmp_path: Path,
) -> None:
    supervisor = TrainingSupervisor(
        tmp_path,
        SupervisorConfig(maximum_icv_wait_seconds=3.0),
    )

    event = supervisor.observe_icv_efficiency(
        step=4,
        control_rows=(
            {
                "vehicle_id": "icv_follower",
                "leader_id": "icv_lane_head",
                "leader_gap": 0.01,
                "request_waiting_time": 4.0,
                "inside_conflict_zone": False,
                "crossing_authorized": False,
                "immediate_entry_hdv_conflict_vehicle_ids": "[]",
                "immediate_entry_unavoidable_icv_conflict_vehicle_ids": "[]",
                "immediate_entry_physical_hdv_conflict_vehicle_ids": "[]",
                "immediate_entry_failed_checks": "[]",
            },
        ),
        safety_rows=(),
        snapshot={"simulation_time": 4.0},
    )

    assert event is None


def test_supervisor_stops_unnecessary_stopped_icv(tmp_path: Path) -> None:
    supervisor = TrainingSupervisor(
        tmp_path,
        SupervisorConfig(unnecessary_wait_consecutive_steps=2),
    )
    control = {
        "vehicle_id": "icv",
        "control_mode": "SUMO_WAIT",
        "transition_reason": "g_i_zero",
        "grant_valid": False,
        "inside_conflict_zone": False,
        "request_waiting_time": 1.0,
        "distance_to_stop_line": 2.0,
        "leader_id": "",
        "leader_gap": None,
        "immediate_entry_safe": True,
        "immediate_entry_failed_checks": "[]",
    }
    safety = {"vehicle_id": "icv", "failed_checks": '["grant_invalid"]'}
    assert supervisor.observe_icv_efficiency(
        step=0, control_rows=(control,), safety_rows=(safety,), snapshot={}
    ) is None
    event = supervisor.observe_icv_efficiency(
        step=1, control_rows=(control,), safety_rows=(safety,), snapshot={}
    )
    assert event is not None
    assert event.code == "unnecessary_icv_wait"


def test_supervisor_accepts_wait_when_immediate_entry_is_unsafe(
    tmp_path: Path,
) -> None:
    supervisor = TrainingSupervisor(
        tmp_path,
        SupervisorConfig(unnecessary_wait_consecutive_steps=1),
    )
    control = {
        "vehicle_id": "icv",
        "control_mode": "SUMO_WAIT",
        "transition_reason": "g_i_zero",
        "grant_valid": False,
        "inside_conflict_zone": False,
        "request_waiting_time": 1.0,
        "distance_to_stop_line": 2.0,
        "leader_id": "",
        "leader_gap": None,
        "immediate_entry_safe": False,
        "immediate_entry_failed_checks": '["conflict_zone_occupied", "pet"]',
    }
    safety = {"vehicle_id": "icv", "failed_checks": '["grant_invalid"]'}

    event = supervisor.observe_icv_efficiency(
        step=0, control_rows=(control,), safety_rows=(safety,), snapshot={}
    )

    assert event is None


def test_supervisor_accepts_wait_for_future_reservation_slot(tmp_path: Path) -> None:
    supervisor = TrainingSupervisor(
        tmp_path,
        SupervisorConfig(unnecessary_wait_consecutive_steps=1),
    )
    control = {
        "vehicle_id": "icv",
        "control_mode": "SUMO_WAIT",
        "transition_reason": "reservation_slot_not_open",
        "grant_valid": True,
        "inside_conflict_zone": False,
        "request_waiting_time": 5.0,
        "distance_to_stop_line": 1.0,
        "leader_id": "",
        "leader_gap": None,
    }
    event = supervisor.observe_icv_efficiency(
        step=0,
        control_rows=(control,),
        safety_rows=({"vehicle_id": "icv", "failed_checks": "[]"},),
        snapshot={},
    )
    assert event is None


def test_supervisor_stops_repeated_denial_after_slot_opens(tmp_path: Path) -> None:
    supervisor = TrainingSupervisor(
        tmp_path,
        SupervisorConfig(reservation_slot_denial_consecutive_steps=2),
    )
    control = {
        "vehicle_id": "icv",
        "control_mode": "SUMO_WAIT",
        "grant_valid": True,
        "reservation_slot_open": True,
        "inside_conflict_zone": False,
        "safety_allowed": False,
        "request_waiting_time": 5.0,
    }
    safety = {"vehicle_id": "icv", "failed_checks": '["pet"]'}
    assert supervisor.observe_icv_efficiency(
        step=0, control_rows=(control,), safety_rows=(safety,), snapshot={}
    ) is None

    event = supervisor.observe_icv_efficiency(
        step=1, control_rows=(control,), safety_rows=(safety,), snapshot={}
    )

    assert event is not None
    assert event.code == "reservation_slot_safety_denial"
    assert event.snapshot["failed_checks"] == ["pet"]


def test_supervisor_does_not_count_open_slot_denial_behind_close_leader(
    tmp_path: Path,
) -> None:
    supervisor = TrainingSupervisor(
        tmp_path,
        SupervisorConfig(reservation_slot_denial_consecutive_steps=2),
    )
    control = {
        "vehicle_id": "icv_follower",
        "control_mode": "SUMO_WAIT",
        "grant_valid": True,
        "reservation_slot_open": True,
        "inside_conflict_zone": False,
        "safety_allowed": False,
        "request_waiting_time": 5.0,
        "leader_id": "icv_predecessor",
        "leader_gap": 0.3,
    }
    safety = {"vehicle_id": "icv_follower", "failed_checks": '["pet"]'}

    for step in range(4):
        assert supervisor.observe_icv_efficiency(
            step=step,
            control_rows=(control,),
            safety_rows=(safety,),
            snapshot={},
        ) is None

    assert not supervisor.reservation_slot_denial_steps


def test_supervisor_stops_unstable_reservation_retiming(tmp_path: Path) -> None:
    supervisor = TrainingSupervisor(
        tmp_path,
        SupervisorConfig(
            maximum_reservation_retime_count=2,
            maximum_reservation_schedule_shift_seconds=3.0,
        ),
    )
    event = supervisor.observe_icv_efficiency(
        step=8,
        control_rows=(
            {
                "vehicle_id": "icv_retimed",
                "grant_valid": True,
                "inside_conflict_zone": False,
                "grant_retime_count": 3,
                "grant_schedule_shift_seconds": 3.5,
                "grant_original_reserved_entry_time": 5.0,
                "grant_reserved_entry_time": 8.5,
            },
        ),
        safety_rows=(),
        snapshot={"simulation_time": 8.0},
    )

    assert event is not None
    assert event.code == "reservation_schedule_instability"
    assert event.snapshot["vehicle_id"] == "icv_retimed"


def test_supervisor_does_not_treat_safe_advances_as_schedule_instability(
    tmp_path: Path,
) -> None:
    supervisor = TrainingSupervisor(
        tmp_path,
        SupervisorConfig(
            maximum_reservation_retime_count=2,
            maximum_reservation_schedule_shift_seconds=3.0,
        ),
    )

    event = supervisor.observe_icv_efficiency(
        step=8,
        control_rows=(
            {
                "vehicle_id": "icv_advanced",
                "grant_valid": True,
                "inside_conflict_zone": False,
                "grant_retime_count": 9,
                "grant_delay_retime_count": 0,
                "grant_advance_retime_count": 9,
                "grant_schedule_shift_seconds": 3.5,
                "grant_original_reserved_entry_time": 12.0,
                "grant_reserved_entry_time": 8.5,
            },
        ),
        safety_rows=(),
        snapshot={"simulation_time": 8.0},
    )

    assert event is None


def test_supervisor_does_not_apply_legacy_grant_drift_to_joint_rolling_plan(
    tmp_path: Path,
) -> None:
    supervisor = TrainingSupervisor(
        tmp_path,
        SupervisorConfig(
            maximum_reservation_retime_count=2,
            maximum_reservation_schedule_shift_seconds=3.0,
        ),
    )

    event = supervisor.observe_icv_efficiency(
        step=8,
        control_rows=(
            {
                "vehicle_id": "icv_joint",
                "selected_phase_id": "joint_spatiotemporal_plan",
                "grant_valid": True,
                "inside_conflict_zone": False,
                "grant_retime_count": 20,
                "grant_delay_retime_count": 20,
                "grant_schedule_shift_seconds": 15.0,
                "grant_original_reserved_entry_time": 5.0,
                "grant_reserved_entry_time": 20.0,
            },
        ),
        safety_rows=(),
        snapshot={"simulation_time": 8.0},
    )

    assert event is None


def test_supervisor_stops_authorized_icv_prolonged_stop(tmp_path: Path) -> None:
    supervisor = TrainingSupervisor(
        tmp_path,
        SupervisorConfig(authorized_stop_consecutive_steps=2),
    )
    control = {
        "vehicle_id": "icv_stopped",
        "grant_valid": True,
        "crossing_authorized": True,
        "inside_conflict_zone": False,
        "speed": 0.0,
        "distance_to_stop_line": 2.0,
        "immediate_entry_safe": True,
        "immediate_entry_failed_checks": "[]",
        "immediate_entry_physical_hdv_conflict_vehicle_ids": "[]",
    }
    assert supervisor.observe_icv_efficiency(
        step=0, control_rows=(control,), safety_rows=(), snapshot={}
    ) is None
    event = supervisor.observe_icv_efficiency(
        step=1, control_rows=(control,), safety_rows=(), snapshot={}
    )

    assert event is not None
    assert event.code == "authorized_icv_prolonged_stop"
    assert event.snapshot["authorized_stop_steps"] == 2


def test_supervisor_does_not_treat_future_reservation_as_entry_authority(
    tmp_path: Path,
) -> None:
    supervisor = TrainingSupervisor(
        tmp_path,
        SupervisorConfig(authorized_stop_consecutive_steps=1),
    )
    event = supervisor.observe_icv_efficiency(
        step=0,
        control_rows=(
            {
                "vehicle_id": "icv_future_slot",
                "grant_valid": True,
                "crossing_authorized": False,
                "reservation_slot_open": False,
                "control_mode": "SUMO_WAIT",
                "inside_conflict_zone": False,
                "speed": 0.0,
                "distance_to_stop_line": 0.101,
                "immediate_entry_failed_checks": "[]",
                "safe_gap_non_displaceable_icv_conflict_vehicle_ids": (
                    '["icv_blocker"]'
                ),
            },
        ),
        safety_rows=(),
        snapshot={},
    )

    assert event is None


def test_supervisor_accepts_authorized_stop_with_hard_hdv_blocker(
    tmp_path: Path,
) -> None:
    supervisor = TrainingSupervisor(
        tmp_path,
        SupervisorConfig(authorized_stop_consecutive_steps=1),
    )
    event = supervisor.observe_icv_efficiency(
        step=0,
        control_rows=(
            {
                "vehicle_id": "icv_yielding",
                "grant_valid": True,
                "inside_conflict_zone": False,
                "speed": 0.0,
                "distance_to_stop_line": 1.0,
                "immediate_entry_safe": False,
                "immediate_entry_failed_checks": (
                    '["hdv_rule_conflict", "pet"]'
                ),
                "grant_retime_count": 20,
                "grant_schedule_shift_seconds": 30.0,
            },
        ),
        safety_rows=(),
        snapshot={},
    )

    assert event is None


def test_supervisor_allows_current_safe_enter_to_recover_old_retiming(
    tmp_path: Path,
) -> None:
    supervisor = TrainingSupervisor(
        tmp_path,
        SupervisorConfig(
            maximum_reservation_retime_count=2,
            maximum_reservation_schedule_shift_seconds=3.0,
        ),
    )
    event = supervisor.observe_icv_efficiency(
        step=10,
        control_rows=(
            {
                "vehicle_id": "icv_recovering",
                "grant_valid": True,
                "inside_conflict_zone": False,
                "crossing_authorized": True,
                "control_mode": "DREAMER_ENTER",
                "speed": 0.0,
                "distance_to_stop_line": 1.0,
                "grant_retime_count": 10,
                "grant_schedule_shift_seconds": 20.0,
                "immediate_entry_safe": True,
                "immediate_entry_failed_checks": "[]",
            },
        ),
        safety_rows=(),
        snapshot={},
    )

    assert event is None


def test_supervisor_separates_bounded_starvation_guard_wait(tmp_path: Path) -> None:
    supervisor = TrainingSupervisor(
        tmp_path,
        SupervisorConfig(
            unnecessary_wait_consecutive_steps=1,
            starvation_guard_maximum_consecutive_steps=2,
        ),
    )
    control = {
        "vehicle_id": "blocked_icv",
        "control_mode": "SUMO_WAIT",
        "transition_reason": "g_i_zero",
        "grant_valid": False,
        "inside_conflict_zone": False,
        "request_waiting_time": 1.0,
        "distance_to_stop_line": 1.0,
        "leader_id": "",
        "leader_gap": None,
        "starvation_guard_blocked": True,
        "starvation_guard_vehicle_id": "protected_icv",
    }
    safety = {"vehicle_id": "blocked_icv", "failed_checks": '["grant_invalid"]'}
    assert supervisor.observe_icv_efficiency(
        step=0, control_rows=(control,), safety_rows=(safety,), snapshot={}
    ) is None
    event = supervisor.observe_icv_efficiency(
        step=1, control_rows=(control,), safety_rows=(safety,), snapshot={}
    )
    assert event is not None
    assert event.code == "starvation_guard_timeout"
    assert event.snapshot["protected_vehicle_id"] == "protected_icv"


def test_starvation_guard_timer_resets_when_protected_vehicle_changes(
    tmp_path: Path,
) -> None:
    supervisor = TrainingSupervisor(
        tmp_path,
        SupervisorConfig(starvation_guard_maximum_consecutive_steps=2),
    )
    control = {
        "vehicle_id": "blocked_icv",
        "control_mode": "SUMO_WAIT",
        "transition_reason": "g_i_zero",
        "grant_valid": False,
        "inside_conflict_zone": False,
        "request_waiting_time": 1.0,
        "starvation_guard_blocked": True,
        "starvation_guard_vehicle_id": "first",
    }
    safety = {"vehicle_id": "blocked_icv", "failed_checks": '["grant_invalid"]'}
    assert supervisor.observe_icv_efficiency(
        step=0, control_rows=(control,), safety_rows=(safety,), snapshot={}
    ) is None
    control["starvation_guard_vehicle_id"] = "second"

    assert supervisor.observe_icv_efficiency(
        step=1, control_rows=(control,), safety_rows=(safety,), snapshot={}
    ) is None


def test_runtime_config_mutation_is_rejected() -> None:
    catalog = EpisodeBoundaryConfigCatalog({"collision_safe": {"config_id": "collision_safe"}})
    with pytest.raises(RuntimeError):
        catalog.select("collision_safe", at_episode_boundary=False)
    assert catalog.select("collision_safe", at_episode_boundary=True)["config_id"] == "collision_safe"


def test_curriculum_state_roundtrip(tmp_path: Path) -> None:
    manager = StageManager()
    decision = manager.evaluate(
        StageMetrics(
            episodes=100,
            completion_rate=1.0,
            collision_rate=0.0,
            deadlock_rate=0.0,
            abrupt_control_rate=0.0,
            mean_delay_improvement=0.0,
            long_tail_success_rate=0.0,
            hard_error_count=0,
            vehicle_model_episode_rate=1.0,
        )
    )
    manager.advance(decision)
    path = tmp_path / "curriculum.json"
    manager.save(path)
    restored = StageManager.restore(path)
    assert restored.current_stage_id == 2
    assert restored.history == manager.history


def test_atomic_checkpoint_store_verifies_roundtrip(tmp_path: Path) -> None:
    store = AtomicCheckpointStore(tmp_path / "checkpoints")
    ref = store.save("step_10", {"global_step": 10, "optimizer": {"count": 10}})
    assert store.restore(ref) == {"global_step": 10, "optimizer": {"count": 10}}
