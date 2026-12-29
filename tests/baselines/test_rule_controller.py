# ruff: noqa: E402

import csv
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.baselines.rule_controller import (
    RuleController,
    _accelerating_travel_time,
    _comfortable_stop_before_line_possible,
    _crossing_commitment_required,
    _exact_conflict_occupancy_is_plausible,
    _hard_hdv_safety_preview_distance,
    _hdv_requires_immediate_physical_protection,
    _icv_requires_physical_conflict_protection,
    _physical_hdv_conflict_vehicle_ids,
    _predicted_conflict_occupancy,
    _junction_foe_conflict_occupancy,
    _movement_target_exit_lanes,
    _native_approach_preserves_next_tick_stop_envelope,
    _reservation_tracking_target_speed,
    _sumo_junction_foe_records,
    _sumo_priority_foe_ids,
    _unavoidable_icv_conflict_vehicle_ids,
)
from src.baselines.rule_episode_runner import _icv_efficiency_audit, load_rule_config
from src.conflict.movement_conflict_matrix import load_conflict_matrix
from src.control.control_mode import ControlMode
from src.control.icv_gate import ControlDecision, ICVGate
from src.control.rule_motion_proxy import RuleMotionProxy
from src.control.rule_tactical_policy import RuleTacticalPolicy
from src.control.safety_gate import SafetyContext, SafetyDecision, SafetyGate
from src.control.sumo_wait_controller import SUMOWaitController
from src.control.hierarchical_runtime import (
    RuntimeReservationDecision,
    RuntimeRoadsideDecision,
)
from src.control.spatiotemporal_reservation import (
    ReservationPlan,
    ReservationPlanCandidate,
    ReservationWindow,
)
from src.env.safety_checker import ConflictOccupancy
from src.env.state_reader import VehicleState
from src.phase.candidate_generator import CandidateGenerator
from src.phase.grant_manager import GRANT_REVOKED, Grant, GrantManager
from src.phase.request_manager import RequestManager
from src.phase.rule_phase_selector import RulePhaseSelector
from src.rules.hdv_law_policy import HDVLawPolicy
from src.rules.rule_config import load_hdv_rule_config
from src.traffic.config import load_traffic_config


OUTPUT_DIR = PROJECT_ROOT / "outputs" / "rule_baseline"
DEBUG_DIR = OUTPUT_DIR / "scenarios" / "rule_low_50_seed7"


def test_rule_controller_uses_existing_m5_m6_modules() -> None:
    controller = _controller()

    assert isinstance(controller.hdv_policy, HDVLawPolicy)
    assert isinstance(controller.request_manager, RequestManager)
    assert isinstance(controller.candidate_generator, CandidateGenerator)
    assert isinstance(controller.phase_selector, RulePhaseSelector)
    assert isinstance(controller.grant_manager, GrantManager)
    assert isinstance(controller.tactical_policy, RuleTacticalPolicy)
    assert isinstance(controller.safety_gate, SafetyGate)
    assert isinstance(controller.icv_gate, ICVGate)
    assert isinstance(controller.wait_controller, SUMOWaitController)
    assert isinstance(controller.motion_proxy, RuleMotionProxy)


def test_conflicting_icv_keeps_sumo_priority_authority_before_entry() -> None:
    controller = _controller(rule_config_name="rule_baseline_reservation.yaml")
    approaching = VehicleState(
        simulation_time=10.0,
        vehicle_id="follower",
        vehicle_type="ICV",
        movement_id="E_S",
        approach="E",
        turn="S",
        edge_id="incoming",
        lane_id="incoming_2",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=0.5,
        acceleration=0.0,
        waiting_time=0.0,
        time_loss=0.0,
        inside_target_junction=False,
        distance_to_stop_line=0.4,
    )

    assert not controller._controlled_priority_override_allowed(
        approaching,
        crossing_authorized=True,
        physical_icv_conflict_vehicle_ids=("leader",),
        physical_hdv_conflict_vehicle_ids=(),
    )
    assert controller.junction_priority_override_suppressed_step_count == 1
    assert controller.junction_priority_override_suppressed_vehicle_ids == {
        approaching.vehicle_id
    }
    assert controller._controlled_priority_override_allowed(
        replace(approaching, inside_target_junction=True),
        crossing_authorized=True,
        physical_icv_conflict_vehicle_ids=("leader",),
        physical_hdv_conflict_vehicle_ids=("hdv",),
    )
    assert controller._controlled_priority_override_allowed(
        approaching,
        crossing_authorized=True,
        physical_icv_conflict_vehicle_ids=(),
        physical_hdv_conflict_vehicle_ids=(),
    )
    assert not controller._controlled_priority_override_allowed(
        approaching,
        crossing_authorized=True,
        physical_icv_conflict_vehicle_ids=(),
        physical_hdv_conflict_vehicle_ids=("hdv",),
    )


def test_efficiency_audit_keeps_raw_wait_but_accepts_release_frame() -> None:
    audit = _icv_efficiency_audit(
        {
            "icv_requests": [
                {
                    "simulation_time": 70.0,
                    "vehicle_id": "icv",
                    "waiting_time": 61.0,
                    "request_time": 1.0,
                }
            ],
            "grant_log": [],
            "safety_decisions": [],
            "control_modes": [
                {
                    "simulation_time": 70.0,
                    "vehicle_id": "icv",
                    "request_waiting_time": 61.0,
                    "crossing_authorized": True,
                    "immediate_entry_hdv_conflict_vehicle_ids": "[]",
                    "immediate_entry_unavoidable_icv_conflict_vehicle_ids": "[]",
                    "immediate_entry_physical_hdv_conflict_vehicle_ids": "[]",
                }
            ],
        },
        simulation_step=0.2,
        starvation_threshold_seconds=60.0,
    )

    assert audit["raw_icv_starvation_vehicle_count"] == 1
    assert audit["icv_starvation_vehicle_count"] == 0
    assert audit["maximum_avoidable_icv_request_wait_seconds"] == 0.0


def test_efficiency_audit_attributes_close_same_lane_leader_without_check_tag() -> None:
    audit = _icv_efficiency_audit(
        {
            "icv_requests": [
                {
                    "simulation_time": 70.0,
                    "vehicle_id": "icv",
                    "waiting_time": 61.0,
                    "request_time": 1.0,
                }
            ],
            "grant_log": [],
            "safety_decisions": [],
            "control_modes": [
                {
                    "simulation_time": 70.0,
                    "vehicle_id": "icv",
                    "request_waiting_time": 61.0,
                    "crossing_authorized": False,
                    "inside_conflict_zone": False,
                    "distance_to_stop_line": 2.0,
                    "speed": 0.0,
                    "leader_id": "queue_head",
                    "leader_gap": 0.001,
                    "immediate_entry_safe": True,
                    "immediate_entry_failed_checks": "[]",
                    "immediate_entry_hdv_conflict_vehicle_ids": "[]",
                    "immediate_entry_unavoidable_icv_conflict_vehicle_ids": "[]",
                    "immediate_entry_physical_hdv_conflict_vehicle_ids": "[]",
                    "native_hdv_service_conflict_vehicle_ids": "[]",
                    "safe_gap_non_displaceable_icv_conflict_vehicle_ids": "[]",
                }
            ],
        },
        simulation_step=0.2,
        starvation_threshold_seconds=60.0,
    )

    assert audit["raw_icv_starvation_vehicle_count"] == 1
    assert audit["icv_starvation_vehicle_count"] == 0
    assert audit["leader_blocked_icv_wait_vehicle_ids"] == ["icv"]
    assert audit["maximum_avoidable_icv_request_wait_seconds"] == 0.0


@pytest.mark.parametrize(
    ("blocker_field", "blocker_value", "category_key"),
    (
        (
            "immediate_entry_future_schedule_blockers",
            '["hard_occupancy_pet:sumo_native_hdv:hdv"]',
            "future_schedule_blocked_icv_wait_vehicle_ids",
        ),
        (
            "service_debt_predecessor_vehicle_ids",
            '["older_icv"]',
            "service_debt_blocked_icv_wait_vehicle_ids",
        ),
    ),
)
def test_efficiency_audit_attributes_transactional_wait_blockers(
    blocker_field: str,
    blocker_value: str,
    category_key: str,
) -> None:
    common = {
        "vehicle_id": "icv",
        "request_waiting_time": 61.0,
        "crossing_authorized": False,
        "inside_conflict_zone": False,
        "distance_to_stop_line": 0.1,
        "speed": 0.0,
        "leader_id": "",
        "immediate_entry_safe": True,
        "immediate_entry_hdv_conflict_vehicle_ids": "[]",
        "immediate_entry_unavoidable_icv_conflict_vehicle_ids": "[]",
        "immediate_entry_physical_hdv_conflict_vehicle_ids": "[]",
        "native_hdv_service_conflict_vehicle_ids": "[]",
        "safe_gap_non_displaceable_icv_conflict_vehicle_ids": "[]",
        "immediate_entry_future_schedule_blockers": "[]",
        "service_debt_predecessor_vehicle_ids": "[]",
    }
    audit = _icv_efficiency_audit(
        {
            "icv_requests": [
                {
                    "simulation_time": 70.0,
                    "vehicle_id": "icv",
                    "waiting_time": 61.0,
                    "request_time": 1.0,
                }
            ],
            "grant_log": [],
            "safety_decisions": [],
            "control_modes": [
                {**common, "simulation_time": 70.0, blocker_field: blocker_value}
            ],
        },
        simulation_step=0.2,
        starvation_threshold_seconds=60.0,
    )

    assert audit["raw_icv_starvation_vehicle_count"] == 1
    assert audit["icv_starvation_vehicle_count"] == 0
    assert audit[category_key] == ["icv"]
    assert audit["maximum_avoidable_icv_request_wait_seconds"] == 0.0


def test_efficiency_audit_keeps_clear_threshold_frame_as_avoidable() -> None:
    common = {
        "vehicle_id": "icv",
        "request_waiting_time": 61.0,
        "crossing_authorized": False,
        "inside_conflict_zone": False,
        "distance_to_stop_line": 0.1,
        "speed": 0.0,
        "leader_id": "",
        "immediate_entry_safe": True,
        "immediate_entry_hdv_conflict_vehicle_ids": "[]",
        "immediate_entry_unavoidable_icv_conflict_vehicle_ids": "[]",
        "immediate_entry_physical_hdv_conflict_vehicle_ids": "[]",
        "native_hdv_service_conflict_vehicle_ids": "[]",
        "safe_gap_non_displaceable_icv_conflict_vehicle_ids": "[]",
        "service_debt_predecessor_vehicle_ids": "[]",
    }
    audit = _icv_efficiency_audit(
        {
            "icv_requests": [
                {
                    "simulation_time": 70.0,
                    "vehicle_id": "icv",
                    "waiting_time": 61.2,
                    "request_time": 1.0,
                }
            ],
            "grant_log": [],
            "safety_decisions": [],
            "control_modes": [
                {
                    **common,
                    "simulation_time": 70.0,
                    "immediate_entry_future_schedule_blockers": '["hdv"]',
                },
                {
                    **common,
                    "simulation_time": 70.2,
                    "request_waiting_time": 61.2,
                    "immediate_entry_future_schedule_blockers": "[]",
                },
            ],
        },
        simulation_step=0.2,
        starvation_threshold_seconds=60.0,
    )

    assert audit["raw_icv_starvation_vehicle_count"] == 1
    assert audit["icv_starvation_vehicle_ids"] == ["icv"]
    assert audit["future_schedule_blocked_icv_wait_vehicle_count"] == 0


def test_reservation_command_opens_one_tick_early_only_without_early_crossing() -> None:
    controller = _controller(rule_config_name="rule_baseline_reservation.yaml")
    state = VehicleState(
        simulation_time=10.0,
        vehicle_id="icv",
        vehicle_type="ICV",
        movement_id="E_L",
        approach="E",
        turn="L",
        edge_id="incoming_e",
        lane_id="incoming_e_3",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=0.0,
        acceleration=0.0,
        waiting_time=0.0,
        time_loss=0.0,
        inside_target_junction=False,
        distance_to_stop_line=0.075,
    )
    grant = Grant(
        "grant",
        state.vehicle_id,
        state.movement_id,
        "reservation_timeline",
        9.0,
        9.0,
        20.0,
        reserved_entry_time=10.1,
        reserved_exit_time=16.6,
        reserved_lane_id=state.lane_id,
    )

    assert not controller._reservation_slot_open(grant, 10.0)
    assert controller._reservation_slot_command_open(grant, state, 10.0)

    fast_at_line = replace(state, speed=2.0, distance_to_stop_line=0.05)
    assert not controller._reservation_slot_command_open(grant, fast_at_line, 10.0)

    grant.reserved_entry_time = 10.4
    assert not controller._reservation_slot_command_open(grant, state, 10.0)


def test_wait_delegates_same_lane_queue_only_while_staging_stop_is_reachable() -> None:
    controller = _controller(rule_config_name="rule_baseline_reservation.yaml")
    state = VehicleState(
        simulation_time=10.0,
        vehicle_id="icv",
        vehicle_type="ICV",
        movement_id="S_S",
        approach="S",
        turn="S",
        edge_id="incoming_s",
        lane_id="incoming_s_2",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=13.0,
        acceleration=0.0,
        waiting_time=0.0,
        time_loss=0.0,
        inside_target_junction=False,
        distance_to_stop_line=50.0,
    )
    leader = replace(
        state,
        vehicle_id="leader",
        speed=0.0,
        distance_to_stop_line=12.0,
    )
    controller.state_by_vehicle = {
        state.vehicle_id: state,
        leader.vehicle_id: leader,
    }
    controller.leader_info_by_vehicle = {state.vehicle_id: (leader.vehicle_id, 30.0)}

    assert controller._native_longitudinal_wait_following_allowed(
        state=state,
        stop_line_buffer=12.0,
    )
    assert not controller._native_longitudinal_wait_following_allowed(
        state=replace(state, distance_to_stop_line=35.0),
        stop_line_buffer=12.0,
    )
    assert not controller._native_longitudinal_wait_following_allowed(
        state=state,
        stop_line_buffer=40.0,
    )


def test_efficiency_audit_measures_continuous_safe_stop_not_cumulative_wait() -> None:
    common = {
        "vehicle_id": "icv",
        "request_waiting_time": 13.4,
        "crossing_authorized": False,
        "inside_conflict_zone": False,
        "distance_to_stop_line": 0.1,
        "speed": 0.0,
        "immediate_entry_safe": True,
        "immediate_entry_hdv_conflict_vehicle_ids": "[]",
        "immediate_entry_unavoidable_icv_conflict_vehicle_ids": "[]",
        "immediate_entry_physical_hdv_conflict_vehicle_ids": "[]",
        "safe_gap_non_displaceable_icv_conflict_vehicle_ids": "[]",
        "immediate_entry_exact_junction_foes_available": True,
    }
    rows = [
        {
            **common,
            "simulation_time": 1.0,
            "immediate_entry_native_priority_open": False,
        },
        {
            **common,
            "simulation_time": 1.2,
            "immediate_entry_native_priority_open": True,
        },
        {
            **common,
            "simulation_time": 1.4,
            "immediate_entry_native_priority_open": True,
        },
    ]

    audit = _icv_efficiency_audit(
        {
            "icv_requests": [],
            "grant_log": [],
            "safety_decisions": [],
            "control_modes": rows,
        },
        simulation_step=0.2,
        starvation_threshold_seconds=60.0,
    )

    assert audit["maximum_avoidable_icv_request_wait_seconds"] == 0.4


def test_efficiency_audit_attributes_native_hdv_service_wait() -> None:
    audit = _icv_efficiency_audit(
        {
            "icv_requests": [],
            "grant_log": [],
            "safety_decisions": [],
            "control_modes": [
                {
                    "simulation_time": 10.0,
                    "vehicle_id": "icv",
                    "request_waiting_time": 8.0,
                    "crossing_authorized": False,
                    "inside_conflict_zone": False,
                    "distance_to_stop_line": 0.1,
                    "speed": 0.0,
                    "immediate_entry_safe": True,
                    "immediate_entry_hdv_conflict_vehicle_ids": "[]",
                    "immediate_entry_unavoidable_icv_conflict_vehicle_ids": "[]",
                    "immediate_entry_physical_hdv_conflict_vehicle_ids": "[]",
                    "native_hdv_service_conflict_vehicle_ids": '["hdv"]',
                    "safe_gap_non_displaceable_icv_conflict_vehicle_ids": "[]",
                }
            ],
        },
        simulation_step=0.2,
        starvation_threshold_seconds=60.0,
    )

    assert audit["maximum_avoidable_icv_request_wait_seconds"] == 0.0


def test_efficiency_audit_separates_perception_and_service_ready_latency() -> None:
    audit = _icv_efficiency_audit(
        {
            "icv_requests": [
                {
                    "simulation_time": 0.0,
                    "vehicle_id": "icv",
                    "request_time": 0.0,
                    "waiting_time": 0.0,
                }
            ],
            "grant_log": [
                {
                    "simulation_time": 25.0,
                    "vehicle_id": "icv",
                    "issued_time": 25.0,
                }
            ],
            "safety_decisions": [],
            "control_modes": [
                {
                    "simulation_time": 10.0,
                    "vehicle_id": "icv",
                    "distance_to_stop_line": 10.0,
                    "leader_id": "queue_head",
                    "leader_gap": 3.0,
                    "inside_conflict_zone": False,
                    "immediate_entry_safe": True,
                    "immediate_entry_hdv_conflict_vehicle_ids": "[]",
                    "immediate_entry_unavoidable_icv_conflict_vehicle_ids": "[]",
                    "immediate_entry_physical_hdv_conflict_vehicle_ids": "[]",
                    "native_hdv_service_conflict_vehicle_ids": "[]",
                    "safe_gap_non_displaceable_icv_conflict_vehicle_ids": "[]",
                },
                {
                    "simulation_time": 20.0,
                    "vehicle_id": "icv",
                    "distance_to_stop_line": 2.0,
                    "leader_id": "",
                    "leader_gap": "",
                    "inside_conflict_zone": False,
                    "immediate_entry_safe": True,
                    "immediate_entry_hdv_conflict_vehicle_ids": "[]",
                    "immediate_entry_unavoidable_icv_conflict_vehicle_ids": "[]",
                    "immediate_entry_physical_hdv_conflict_vehicle_ids": "[]",
                    "native_hdv_service_conflict_vehicle_ids": "[]",
                    "safe_gap_non_displaceable_icv_conflict_vehicle_ids": "[]",
                },
            ],
        },
        simulation_step=0.2,
        starvation_threshold_seconds=60.0,
    )

    assert audit["maximum_first_request_to_grant_seconds"] == 25.0
    assert audit["maximum_service_ready_to_grant_seconds"] == 5.0
    assert audit["service_ready_vehicle_count"] == 1
    assert audit["service_ready_without_grant_vehicle_count"] == 0


def test_fast_close_hdv_requires_physical_protection_but_distant_one_can_yield() -> (
    None
):
    controller = _controller()
    close = VehicleState(
        simulation_time=0.0,
        vehicle_id="hdv_close",
        vehicle_type="HDV",
        movement_id="E_S",
        approach="E",
        turn="S",
        edge_id="incoming",
        lane_id="incoming_0",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=13.8,
        acceleration=0.0,
        waiting_time=0.0,
        time_loss=0.0,
        inside_target_junction=False,
        distance_to_stop_line=34.0,
    )
    distant = replace(close, vehicle_id="hdv_distant", distance_to_stop_line=50.0)

    assert _hdv_requires_immediate_physical_protection(close, controller.rule_config)
    assert not _hdv_requires_immediate_physical_protection(
        distant, controller.rule_config
    )


def test_reservation_prediction_includes_distant_uncontrolled_hdv() -> None:
    controller = _controller()
    request_state = VehicleState(
        simulation_time=0.0,
        vehicle_id="icv",
        vehicle_type="ICV",
        movement_id="N_L",
        approach="N",
        turn="L",
        edge_id="incoming_n",
        lane_id="incoming_n_0",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=10.0,
        acceleration=0.0,
        waiting_time=0.0,
        time_loss=0.0,
        inside_target_junction=False,
        distance_to_stop_line=40.0,
    )
    hdv = replace(
        request_state,
        vehicle_id="hdv",
        vehicle_type="HDV",
        movement_id="E_S",
        approach="E",
        turn="S",
        edge_id="incoming_e",
        lane_id="incoming_e_0",
        distance_to_stop_line=50.0,
    )
    controller.state_by_vehicle = {
        request_state.vehicle_id: request_state,
        hdv.vehicle_id: hdv,
    }
    request = controller._request_from_state(request_state, 0.0)

    ordinary = controller._fixed_reservation_occupancies(
        0.0, requests=[request], include_all_approaching_hdv=False
    )
    predictive = controller._fixed_reservation_occupancies(
        0.0, requests=[request], include_all_approaching_hdv=True
    )

    assert all(window.vehicle_id != hdv.vehicle_id for window in ordinary)
    assert any(window.vehicle_id == hdv.vehicle_id for window in predictive)


def test_extended_prediction_includes_hdv_on_upstream_approach_edge() -> None:
    controller = _controller(rule_config_name="rule_baseline_reservation.yaml")
    request_state = VehicleState(
        simulation_time=0.0,
        vehicle_id="icv",
        vehicle_type="ICV",
        movement_id="N_L",
        approach="N",
        turn="L",
        edge_id="-30",
        lane_id="-30_3",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=13.0,
        acceleration=0.0,
        waiting_time=0.0,
        time_loss=0.0,
        inside_target_junction=False,
        distance_to_stop_line=36.0,
    )
    upstream_hdv = replace(
        request_state,
        vehicle_id="hdv_upstream",
        vehicle_type="HDV",
        movement_id="E_S",
        approach="E",
        turn="S",
        edge_id="upstream_e",
        lane_id="upstream_e_0",
        distance_to_stop_line=72.0,
    )
    controller.state_by_vehicle = {
        request_state.vehicle_id: request_state,
        upstream_hdv.vehicle_id: upstream_hdv,
    }
    request = controller._request_from_state(request_state, 0.0)

    ordinary = controller._fixed_reservation_occupancies(
        0.0,
        requests=[request],
        include_all_approaching_hdv=True,
    )
    extended = controller._fixed_reservation_occupancies(
        0.0,
        requests=[request],
        include_all_approaching_hdv=True,
        approaching_hdv_preview_distance_m=80.0,
    )

    assert all(window.vehicle_id != upstream_hdv.vehicle_id for window in ordinary)
    assert any(window.vehicle_id == upstream_hdv.vehicle_id for window in extended)


def test_reservation_prediction_drops_hdv_after_target_junction_exit() -> None:
    controller = _controller(rule_config_name="rule_baseline_reservation.yaml")
    request_state = VehicleState(
        simulation_time=10.0,
        vehicle_id="icv",
        vehicle_type="ICV",
        movement_id="N_L",
        approach="N",
        turn="L",
        edge_id="-30",
        lane_id="-30_3",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=0.0,
        acceleration=0.0,
        waiting_time=0.0,
        time_loss=0.0,
        inside_target_junction=False,
        distance_to_stop_line=12.0,
    )
    exited_hdv = replace(
        request_state,
        vehicle_id="hdv_exited",
        vehicle_type="HDV",
        movement_id="S_S",
        approach="S",
        turn="S",
        edge_id="30",
        lane_id="30_0",
        lane_position=0.7,
        speed=13.0,
        distance_to_stop_line=None,
    )
    controller.state_by_vehicle = {
        request_state.vehicle_id: request_state,
        exited_hdv.vehicle_id: exited_hdv,
    }

    fixed = controller._fixed_reservation_occupancies(
        10.0,
        requests=[controller._request_from_state(request_state, 10.0)],
        include_all_approaching_hdv=True,
    )

    assert all(window.vehicle_id != exited_hdv.vehicle_id for window in fixed)


def test_rolling_revalidation_retimes_uncommitted_grant_behind_new_hdv() -> None:
    controller = _controller(rule_config_name="rule_baseline_reservation.yaml")
    icv = VehicleState(
        simulation_time=559.8,
        vehicle_id="icv_w_l",
        vehicle_type="ICV",
        movement_id="W_L",
        approach="W",
        turn="L",
        edge_id="incoming_w",
        lane_id="-37_3",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=13.89,
        acceleration=0.0,
        waiting_time=0.0,
        time_loss=0.0,
        inside_target_junction=False,
        distance_to_stop_line=26.832,
    )
    hdv = replace(
        icv,
        vehicle_id="hdv_e_s",
        vehicle_type="HDV",
        movement_id="E_S",
        approach="E",
        turn="S",
        lane_id="incoming_e_1",
        speed=13.628,
        distance_to_stop_line=48.207,
    )
    grant = Grant(
        grant_id="grant_rolling",
        vehicle_id=icv.vehicle_id,
        movement_id=icv.movement_id,
        phase_id="reservation_timeline",
        issued_time=559.0,
        valid_from=559.0,
        valid_until=570.0,
        reserved_entry_time=561.7317494600431,
        reserved_exit_time=568.2317494600431,
        reserved_lane_id="-23_3",
    )
    controller.state_by_vehicle = {icv.vehicle_id: icv, hdv.vehicle_id: hdv}
    controller.grant_manager.grants = {grant.grant_id: grant}
    # The HDV was already visible when the grant was issued, but its predicted
    # conflict interval has since moved onto the committed ICV window.
    controller.control_zone_first_seen_at[hdv.vehicle_id] = 558.0
    previous_entry = float(grant.reserved_entry_time)

    controller._revalidate_active_reservations_against_fixed_occupancies(559.8)

    assert grant.grant_status != GRANT_REVOKED
    assert grant.reserved_entry_time is not None
    assert grant.reserved_entry_time > previous_entry
    assert grant.delay_retime_count == 1
    assert controller.reservation_fixed_occupancy_retime_count == 1
    request = controller._request_from_state(icv, 559.8)
    fixed = controller._fixed_reservation_occupancies(
        559.8,
        requests=[request],
        include_all_approaching_hdv=True,
    )
    assert all(
        controller.reservation_manager.windows_have_safe_pet(
            _window,
            blocker,
        )
        for blocker in fixed
        for _window in [
            ReservationWindow(
                vehicle_id=grant.vehicle_id,
                movement_id=grant.movement_id,
                entry_time=float(grant.reserved_entry_time),
                exit_time=float(grant.reserved_exit_time),
                natural_entry_time=float(grant.reserved_entry_time),
                lane_id=grant.reserved_lane_id or "",
            )
        ]
    )
    assert controller.reservation_fixed_occupancy_revalidation_events[0][
        "fixed_blocker_vehicle_ids"
    ] == [hdv.vehicle_id]

    retimed_entry = grant.reserved_entry_time
    controller._revalidate_active_reservations_against_fixed_occupancies(560.0)
    assert grant.reserved_entry_time == pytest.approx(retimed_entry + 0.2)
    assert grant.delay_retime_count == 1
    assert controller.reservation_fixed_occupancy_retime_count == 2


def test_fixed_revalidation_preserves_older_grant_ahead_of_displaceable_younger() -> (
    None
):
    controller = _controller(rule_config_name="rule_baseline_reservation.yaml")
    older_state = VehicleState(
        simulation_time=10.0,
        vehicle_id="older",
        vehicle_type="ICV",
        movement_id="S_S",
        approach="S",
        turn="S",
        edge_id="-26",
        lane_id="-54_1",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=4.0,
        acceleration=0.0,
        waiting_time=0.0,
        time_loss=0.0,
        inside_target_junction=False,
        distance_to_stop_line=20.0,
    )
    younger_state = replace(
        older_state,
        vehicle_id="younger",
        movement_id="W_L",
        approach="W",
        turn="L",
        lane_id="-23_3",
        distance_to_stop_line=40.0,
        speed=10.0,
    )
    older = Grant(
        grant_id="grant_older",
        vehicle_id=older_state.vehicle_id,
        movement_id=older_state.movement_id,
        phase_id="reservation_timeline",
        issued_time=8.0,
        valid_from=8.0,
        valid_until=30.0,
        reserved_entry_time=12.0,
        reserved_exit_time=18.5,
        reserved_lane_id=older_state.lane_id,
        original_reserved_entry_time=12.0,
        original_reserved_exit_time=18.5,
    )
    younger = Grant(
        grant_id="grant_younger",
        vehicle_id=younger_state.vehicle_id,
        movement_id=younger_state.movement_id,
        phase_id="reservation_timeline",
        issued_time=9.0,
        valid_from=9.0,
        valid_until=30.0,
        reserved_entry_time=15.0,
        reserved_exit_time=21.5,
        reserved_lane_id=younger_state.lane_id,
        original_reserved_entry_time=15.0,
        original_reserved_exit_time=21.5,
    )
    controller.state_by_vehicle = {
        older_state.vehicle_id: older_state,
        younger_state.vehicle_id: younger_state,
    }
    controller.grant_manager.grants = {
        older.grant_id: older,
        younger.grant_id: younger,
    }

    blockers = controller._fixed_revalidation_active_reservation_windows(older, 10.0)

    assert {window.vehicle_id for window in blockers} == set()

    controller.crossing_commitment_vehicle_ids.add(younger.vehicle_id)
    blockers = controller._fixed_revalidation_active_reservation_windows(older, 10.0)

    assert {window.vehicle_id for window in blockers} == {younger.vehicle_id}

    controller.crossing_commitment_vehicle_ids.clear()
    blockers = controller._fixed_revalidation_active_reservation_windows(younger, 10.0)

    assert {window.vehicle_id for window in blockers} == {older.vehicle_id}


def test_rolling_revalidation_revokes_instead_of_exceeding_retime_budget(
    monkeypatch,
) -> None:
    controller = _controller(rule_config_name="rule_baseline_reservation.yaml")
    icv = VehicleState(
        simulation_time=10.0,
        vehicle_id="icv_budgeted",
        vehicle_type="ICV",
        movement_id="W_L",
        approach="W",
        turn="L",
        edge_id="incoming_w",
        lane_id="-37_3",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=0.0,
        acceleration=0.0,
        waiting_time=1.0,
        time_loss=1.0,
        inside_target_junction=False,
        distance_to_stop_line=10.0,
    )
    grant = Grant(
        grant_id="grant_budgeted",
        vehicle_id=icv.vehicle_id,
        movement_id=icv.movement_id,
        phase_id="reservation_timeline",
        issued_time=8.0,
        valid_from=8.0,
        valid_until=30.0,
        reserved_entry_time=11.0,
        reserved_exit_time=17.5,
        reserved_lane_id=icv.lane_id,
        original_reserved_entry_time=9.0,
        original_reserved_exit_time=15.5,
        retime_count=1,
        delay_retime_count=1,
    )
    blocker = ReservationWindow(
        vehicle_id="new_hdv",
        movement_id=icv.movement_id,
        entry_time=10.5,
        exit_time=20.0,
        natural_entry_time=10.5,
        source="sumo_native_hdv",
        lane_id=icv.lane_id,
        occupancy_is_conflict_interval=True,
    )
    controller.state_by_vehicle = {icv.vehicle_id: icv}
    controller.grant_manager.grants = {grant.grant_id: grant}
    controller.control_zone_first_seen_at[blocker.vehicle_id] = 10.0
    monkeypatch.setattr(
        controller,
        "_fixed_reservation_occupancies",
        lambda *_args, **_kwargs: [blocker],
    )

    controller._revalidate_active_reservations_against_fixed_occupancies(10.0)

    assert grant.grant_status == GRANT_REVOKED
    assert grant.retime_count == 1
    assert grant.delay_retime_count == 1
    assert grant.revoke_reason == ("reservation_retime_budget_fixed_occupancy_conflict")
    assert controller.reservation_fixed_occupancy_revoke_count == 1
    assert (
        controller.reservation_fixed_occupancy_revalidation_events[0]["action"]
        == "revoke_after_fixed_occupancy_retime_budget"
    )


def test_rolling_revalidation_refreshes_same_blocker_without_spending_budget(
    monkeypatch,
) -> None:
    controller = _controller(rule_config_name="rule_baseline_reservation.yaml")
    icv = VehicleState(
        simulation_time=10.0,
        vehicle_id="icv_budgeted",
        vehicle_type="ICV",
        movement_id="W_L",
        approach="W",
        turn="L",
        edge_id="incoming_w",
        lane_id="-37_3",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=0.0,
        acceleration=0.0,
        waiting_time=1.0,
        time_loss=1.0,
        inside_target_junction=False,
        distance_to_stop_line=10.0,
    )
    grant = Grant(
        grant_id="grant_budgeted",
        vehicle_id=icv.vehicle_id,
        movement_id=icv.movement_id,
        phase_id="reservation_timeline",
        issued_time=8.0,
        valid_from=8.0,
        valid_until=30.0,
        reserved_entry_time=11.0,
        reserved_exit_time=17.5,
        reserved_lane_id=icv.lane_id,
        original_reserved_entry_time=9.0,
        original_reserved_exit_time=15.5,
        retime_count=1,
        delay_retime_count=1,
    )
    blocker = ReservationWindow(
        vehicle_id="same_hdv",
        movement_id=icv.movement_id,
        entry_time=10.5,
        exit_time=20.0,
        natural_entry_time=10.5,
        source="sumo_native_hdv",
        lane_id=icv.lane_id,
        occupancy_is_conflict_interval=True,
    )
    controller.state_by_vehicle = {icv.vehicle_id: icv}
    controller.grant_manager.grants = {grant.grant_id: grant}
    controller.reservation_fixed_occupancy_revalidated_pairs.add(
        (grant.grant_id, blocker.vehicle_id)
    )
    monkeypatch.setattr(
        controller,
        "_fixed_reservation_occupancies",
        lambda *_args, **_kwargs: [blocker],
    )

    controller._revalidate_active_reservations_against_fixed_occupancies(10.0)

    assert grant.grant_status != GRANT_REVOKED
    assert grant.reserved_entry_time is not None
    assert grant.reserved_entry_time > 11.0
    assert grant.retime_count == 1
    assert grant.delay_retime_count == 1
    assert controller.reservation_fixed_occupancy_retime_count == 1
    assert controller.reservation_fixed_occupancy_revoke_count == 0


@pytest.mark.parametrize(
    ("blocker_vehicle_type", "blocker_source", "expected_reason"),
    (
        (
            "ICV",
            "icv_inside_intersection",
            "reservation_fixed_icv_conflict_atomic_replan",
        ),
        (
            "HDV",
            "sumo_native_hdv",
            "reservation_retime_budget_fixed_occupancy_conflict",
        ),
    ),
)
def test_rolling_revalidation_replans_same_tick_for_physical_blocker(
    blocker_vehicle_type: str,
    blocker_source: str,
    expected_reason: str,
) -> None:
    controller = _controller(rule_config_name="rule_baseline_reservation.yaml")
    approaching = VehicleState(
        simulation_time=434.4,
        vehicle_id="veh_00100_N_L",
        vehicle_type="ICV",
        movement_id="N_L",
        approach="N",
        turn="L",
        edge_id="-19",
        lane_id="-19_3",
        lane_position=26.677124477762355,
        x=607.1544648054108,
        y=349.67409148388475,
        speed=6.71952846381788,
        acceleration=-2.8765863113934653,
        waiting_time=0.0,
        time_loss=1.4691775034009553,
        inside_target_junction=False,
        distance_to_stop_line=9.592875522237645,
    )
    inside = replace(
        approaching,
        vehicle_id="veh_00110_E_S",
        vehicle_type=blocker_vehicle_type,
        movement_id="E_S",
        approach="E",
        turn="S",
        edge_id=":82_1",
        lane_id=":82_1_0",
        lane_position=27.467999998392806,
        speed=13.89,
        acceleration=0.0,
        inside_target_junction=True,
        distance_to_stop_line=None,
    )
    grant = Grant(
        grant_id="grant_000010",
        vehicle_id=approaching.vehicle_id,
        movement_id=approaching.movement_id,
        phase_id="reservation_timeline",
        issued_time=428.0,
        valid_from=428.0,
        valid_until=447.5490476190476,
        reserved_entry_time=436.0490476190476,
        reserved_exit_time=442.5490476190476,
        reserved_lane_id="-30_3",
        original_reserved_entry_time=435.621454284,
        original_reserved_exit_time=442.121454284,
        retime_count=1,
        delay_retime_count=1,
    )
    blocker = ReservationWindow(
        vehicle_id=inside.vehicle_id,
        movement_id=inside.movement_id,
        lane_id=inside.lane_id,
        entry_time=434.4,
        exit_time=435.4,
        natural_entry_time=434.4,
        source=blocker_source,
        occupancy_is_conflict_interval=True,
    )
    controller.state_by_vehicle = {
        approaching.vehicle_id: approaching,
        inside.vehicle_id: inside,
    }
    controller.grant_manager.grants = {grant.grant_id: grant}

    assert not controller._grant_is_physically_displaceable(
        grant, 434.4, enforce_retime_limit=False
    )
    assert controller._grant_is_physically_displaceable(
        grant,
        434.4,
        enforce_retime_limit=False,
        allow_same_tick_wait=True,
    )

    controller._revalidate_active_reservations_against_fixed_occupancies(
        434.4,
        fixed_occupancies=[blocker],
    )

    assert grant.grant_status == GRANT_REVOKED
    assert grant.revoke_reason == expected_reason
    assert approaching.vehicle_id in controller.reservation_replan_wait_vehicle_ids
    assert approaching.vehicle_id not in controller.sumo_native_ungranted_vehicle_ids
    event = controller.reservation_fixed_occupancy_revalidation_events[-1]
    assert event["physical_icv_blocker"] is (blocker_vehicle_type == "ICV")
    assert event["same_tick_wait_replan"] is True
    assert event["action"] == "revoke_after_fixed_occupancy_retime_budget"


def test_same_tick_icv_replan_does_not_revoke_irreversible_approach() -> None:
    controller = _controller(rule_config_name="rule_baseline_reservation.yaml")
    approaching = VehicleState(
        simulation_time=10.0,
        vehicle_id="approaching",
        vehicle_type="ICV",
        movement_id="N_L",
        approach="N",
        turn="L",
        edge_id="north",
        lane_id="north_3",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=10.0,
        acceleration=0.0,
        waiting_time=0.0,
        time_loss=0.0,
        inside_target_junction=False,
        distance_to_stop_line=2.0,
    )
    inside = replace(
        approaching,
        vehicle_id="inside",
        vehicle_type="ICV",
        movement_id="E_S",
        approach="E",
        turn="S",
        edge_id=":82_1",
        lane_id=":82_1_0",
        inside_target_junction=True,
        distance_to_stop_line=None,
    )
    grant = Grant(
        "grant_irreversible",
        approaching.vehicle_id,
        approaching.movement_id,
        "reservation_timeline",
        9.0,
        9.0,
        30.0,
        reserved_entry_time=11.0,
        reserved_exit_time=17.5,
        reserved_lane_id=approaching.lane_id,
        retime_count=1,
        delay_retime_count=1,
    )
    blocker = ReservationWindow(
        vehicle_id=inside.vehicle_id,
        movement_id=inside.movement_id,
        lane_id=approaching.lane_id,
        entry_time=10.5,
        exit_time=12.0,
        natural_entry_time=10.5,
        source="icv_inside_intersection",
        occupancy_is_conflict_interval=True,
    )
    controller.state_by_vehicle = {
        approaching.vehicle_id: approaching,
        inside.vehicle_id: inside,
    }
    controller.grant_manager.grants = {grant.grant_id: grant}

    controller._revalidate_active_reservations_against_fixed_occupancies(
        10.0,
        fixed_occupancies=[blocker],
    )

    assert grant.grant_status != GRANT_REVOKED
    assert (
        controller.reservation_fixed_occupancy_revalidation_events[-1]["action"]
        == "retain_physically_committed_reservation"
    )


def test_same_tick_wait_can_revoke_an_open_slot_inside_staging_buffer() -> None:
    controller = _controller(rule_config_name="rule_baseline_reservation.yaml")
    state = VehicleState(
        simulation_time=10.0,
        vehicle_id="open_slot",
        vehicle_type="ICV",
        movement_id="W_S",
        approach="W",
        turn="S",
        edge_id="incoming_w",
        lane_id="incoming_w_1",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=2.2,
        acceleration=-3.0,
        waiting_time=0.0,
        time_loss=0.0,
        inside_target_junction=False,
        distance_to_stop_line=2.37,
    )
    grant = Grant(
        "grant_open_slot",
        state.vehicle_id,
        state.movement_id,
        "reservation_timeline",
        8.0,
        8.0,
        20.0,
        reserved_entry_time=9.8,
        reserved_exit_time=16.3,
        reserved_lane_id=state.lane_id,
    )
    controller.state_by_vehicle = {state.vehicle_id: state}

    assert not controller._grant_is_physically_displaceable(
        grant, 10.0, enforce_retime_limit=False
    )
    assert controller._grant_is_physically_displaceable(
        grant,
        10.0,
        enforce_retime_limit=False,
        allow_same_tick_wait=True,
    )


def test_rolling_revalidation_does_not_retime_physically_committed_icv() -> None:
    controller = _controller(rule_config_name="rule_baseline_reservation.yaml")
    icv = VehicleState(
        simulation_time=10.0,
        vehicle_id="icv_committed",
        vehicle_type="ICV",
        movement_id="W_L",
        approach="W",
        turn="L",
        edge_id="incoming_w",
        lane_id="-23_3",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=10.0,
        acceleration=0.0,
        waiting_time=0.0,
        time_loss=0.0,
        inside_target_junction=False,
        distance_to_stop_line=2.0,
    )
    hdv = replace(
        icv,
        vehicle_id="hdv_conflict",
        vehicle_type="HDV",
        movement_id="E_S",
        approach="E",
        turn="S",
        lane_id="incoming_e_1",
        distance_to_stop_line=12.0,
    )
    grant = Grant(
        "grant_committed",
        icv.vehicle_id,
        icv.movement_id,
        "reservation_timeline",
        9.0,
        9.0,
        20.0,
        reserved_entry_time=10.0,
        reserved_exit_time=16.5,
        reserved_lane_id=icv.lane_id,
    )
    controller.state_by_vehicle = {icv.vehicle_id: icv, hdv.vehicle_id: hdv}
    controller.grant_manager.grants = {grant.grant_id: grant}
    controller.crossing_authorized_vehicle_ids.add(icv.vehicle_id)

    controller._revalidate_active_reservations_against_fixed_occupancies(10.0)

    assert grant.reserved_entry_time == 10.0
    assert grant.grant_status != GRANT_REVOKED
    assert controller.reservation_fixed_occupancy_unavoidable_count == 1
    assert (
        controller.reservation_fixed_occupancy_revalidation_events[0]["action"]
        == "retain_physically_committed_reservation"
    )


def test_rolling_revalidation_revokes_out_of_horizon_slot_for_atomic_replan(
    monkeypatch,
) -> None:
    controller = _controller(rule_config_name="rule_baseline_reservation.yaml")
    icv = VehicleState(
        simulation_time=10.0,
        vehicle_id="icv_replan",
        vehicle_type="ICV",
        movement_id="W_L",
        approach="W",
        turn="L",
        edge_id="incoming_w",
        lane_id="-37_3",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=2.0,
        acceleration=0.0,
        waiting_time=0.0,
        time_loss=0.0,
        inside_target_junction=False,
        distance_to_stop_line=10.0,
    )
    grant = Grant(
        "grant_replan",
        icv.vehicle_id,
        icv.movement_id,
        "reservation_timeline",
        8.0,
        8.0,
        30.0,
        reserved_entry_time=11.0,
        reserved_exit_time=17.5,
        reserved_lane_id=icv.lane_id,
        original_reserved_entry_time=11.0,
    )
    blocker = ReservationWindow(
        vehicle_id="new_hdv",
        movement_id="E_S",
        entry_time=10.0,
        exit_time=20.0,
        natural_entry_time=10.0,
        source="sumo_native_hdv",
        lane_id="incoming_e_1",
        occupancy_is_conflict_interval=True,
    )
    controller.state_by_vehicle = {icv.vehicle_id: icv}
    controller.grant_manager.grants = {grant.grant_id: grant}
    controller.control_zone_first_seen_at[blocker.vehicle_id] = 10.0
    monkeypatch.setattr(
        controller,
        "_fixed_reservation_occupancies",
        lambda *_args, **_kwargs: [blocker],
    )
    monkeypatch.setattr(
        controller.reservation_manager,
        "next_safe_entry",
        lambda **_kwargs: 100.0,
    )

    controller._revalidate_active_reservations_against_fixed_occupancies(10.0)

    assert grant.grant_status == GRANT_REVOKED
    assert grant.revoke_reason == "rolling_fixed_occupancy_conflict"
    assert controller.reservation_fixed_occupancy_revoke_count == 1
    event = controller.reservation_fixed_occupancy_revalidation_events[0]
    assert event["within_planning_horizon"] is False
    assert event["within_maximum_delay"] is False
    assert event["action"] == "revoke_for_atomic_replan"


def test_atomic_replan_cascades_to_stoppable_same_lane_followers() -> None:
    controller = _controller(rule_config_name="rule_baseline_reservation.yaml")
    predecessor = VehicleState(
        simulation_time=10.0,
        vehicle_id="icv_predecessor",
        vehicle_type="ICV",
        movement_id="S_L",
        approach="S",
        turn="L",
        edge_id="incoming_s",
        lane_id="incoming_s_3",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=0.0,
        acceleration=0.0,
        waiting_time=1.0,
        time_loss=1.0,
        inside_target_junction=False,
        distance_to_stop_line=8.0,
    )
    follower = replace(
        predecessor,
        vehicle_id="icv_follower",
        distance_to_stop_line=16.0,
    )
    other_lane = replace(
        follower,
        vehicle_id="icv_other_lane",
        movement_id="S_S",
        lane_id="incoming_s_1",
    )
    predecessor_grant = Grant(
        "grant_predecessor",
        predecessor.vehicle_id,
        predecessor.movement_id,
        "reservation_timeline",
        8.0,
        8.0,
        30.0,
        reserved_entry_time=12.0,
        reserved_exit_time=18.5,
        reserved_lane_id=predecessor.lane_id,
    )
    follower_grant = replace(
        predecessor_grant,
        grant_id="grant_follower",
        vehicle_id=follower.vehicle_id,
        reserved_entry_time=13.0,
        reserved_exit_time=19.5,
    )
    other_lane_grant = replace(
        predecessor_grant,
        grant_id="grant_other_lane",
        vehicle_id=other_lane.vehicle_id,
        movement_id=other_lane.movement_id,
        reserved_lane_id=other_lane.lane_id,
    )
    controller.state_by_vehicle = {
        item.vehicle_id: item for item in (predecessor, follower, other_lane)
    }
    controller.grant_manager.grants = {
        item.grant_id: item
        for item in (predecessor_grant, follower_grant, other_lane_grant)
    }

    controller._revoke_grant_for_atomic_replan(
        predecessor_grant,
        reason="reservation_retime_budget_exhausted",
        simulation_time=10.0,
    )

    assert predecessor_grant.grant_status == GRANT_REVOKED
    assert follower_grant.grant_status == GRANT_REVOKED
    assert follower_grant.revoke_reason == "same_lane_predecessor_atomic_replan"
    assert other_lane_grant.grant_status != GRANT_REVOKED
    assert controller.reservation_same_lane_cascade_revoke_count == 1
    assert follower.vehicle_id in controller.reservation_replan_wait_vehicle_ids


def test_deferred_reservation_rejects_entry_outside_planning_horizon() -> None:
    controller = _controller(rule_config_name="rule_baseline_reservation.yaml")
    state = VehicleState(
        simulation_time=10.0,
        vehicle_id="icv_bounded",
        vehicle_type="ICV",
        movement_id="S_S",
        approach="S",
        turn="S",
        edge_id="incoming_s",
        lane_id="incoming_s_1",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=0.0,
        acceleration=0.0,
        waiting_time=1.0,
        time_loss=1.0,
        inside_target_junction=False,
        distance_to_stop_line=7.0,
    )
    request = controller._request_from_state(state, 10.0)
    blocker = ReservationWindow(
        vehicle_id="stopped_hdv",
        movement_id="N_L",
        entry_time=10.0,
        exit_time=300.0,
        natural_entry_time=10.0,
        source="sumo_native_hdv",
    )

    assert (
        controller._deferred_reservation_entry(
            request=request,
            simulation_time=10.0,
            blockers=[blocker],
        )
        is None
    )


def test_atomic_replan_wait_expires_after_one_roadside_cycle() -> None:
    controller = _controller(rule_config_name="rule_baseline_reservation.yaml")
    controller.reservation_replan_wait_vehicle_ids.add("icv")
    controller.reservation_replan_not_before["icv"] = 10.2

    controller._release_expired_reservation_replan_waits(10.0)
    assert "icv" in controller.reservation_replan_wait_vehicle_ids

    controller._release_expired_reservation_replan_waits(10.2)
    assert "icv" not in controller.reservation_replan_wait_vehicle_ids
    assert "icv" not in controller.reservation_replan_not_before


def test_native_hdv_service_latches_conflicting_atomic_replan_wait() -> None:
    controller = _controller(rule_config_name="rule_baseline_reservation.yaml")
    hdv = VehicleState(
        simulation_time=10.2,
        vehicle_id="hdv_waiting",
        vehicle_type="HDV",
        movement_id="S_S",
        approach="S",
        turn="S",
        edge_id="incoming_s",
        lane_id="incoming_s_1",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=0.0,
        acceleration=0.0,
        waiting_time=5.0,
        time_loss=5.0,
        inside_target_junction=False,
        distance_to_stop_line=0.1,
    )
    icv = replace(
        hdv,
        vehicle_id="icv_held",
        vehicle_type="ICV",
        movement_id="E_S",
        approach="E",
        edge_id="incoming_e",
        lane_id="incoming_e_1",
        speed=10.0,
        waiting_time=0.0,
        distance_to_stop_line=25.0,
    )
    controller.state_by_vehicle = {hdv.vehicle_id: hdv, icv.vehicle_id: icv}
    controller.native_hdv_service_vehicle_ids.add(hdv.vehicle_id)
    controller.reservation_replan_wait_vehicle_ids.add(icv.vehicle_id)
    controller.reservation_replan_not_before[icv.vehicle_id] = 10.2

    controller._release_expired_reservation_replan_waits(10.2)

    assert icv.vehicle_id in controller.reservation_replan_wait_vehicle_ids
    assert controller.reservation_replan_not_before[icv.vehicle_id] == 10.2

    controller.native_hdv_service_vehicle_ids.clear()
    controller._release_expired_reservation_replan_waits(10.4)

    assert icv.vehicle_id not in controller.reservation_replan_wait_vehicle_ids
    assert icv.vehicle_id not in controller.reservation_replan_not_before


def test_native_hdv_service_hold_remains_latched_during_braking() -> None:
    controller = _controller(rule_config_name="rule_baseline_reservation.yaml")
    hdv = VehicleState(
        simulation_time=10.0,
        vehicle_id="hdv_waiting",
        vehicle_type="HDV",
        movement_id="N_S",
        approach="N",
        turn="S",
        edge_id="incoming_n",
        lane_id="incoming_n_1",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=0.0,
        acceleration=0.0,
        waiting_time=5.0,
        time_loss=5.0,
        inside_target_junction=False,
        distance_to_stop_line=0.1,
    )
    initial = replace(
        hdv,
        vehicle_id="icv_braking",
        vehicle_type="ICV",
        movement_id="S_L",
        approach="S",
        turn="L",
        edge_id="incoming_s",
        lane_id="incoming_s_3",
        speed=13.89,
        waiting_time=0.0,
        distance_to_stop_line=47.67,
    )
    controller.state_by_vehicle = {hdv.vehicle_id: hdv, initial.vehicle_id: initial}
    controller.native_hdv_service_vehicle_ids.add(hdv.vehicle_id)
    controller.reservation_replan_wait_vehicle_ids.add(initial.vehicle_id)

    assert controller._native_hdv_service_holds_icv(initial)
    assert initial.vehicle_id in controller.native_hdv_service_wait_vehicle_ids

    no_longer_comfortable = replace(
        initial,
        distance_to_stop_line=28.2,
        speed=13.89,
    )
    controller.state_by_vehicle[initial.vehicle_id] = no_longer_comfortable

    assert controller._native_hdv_service_holds_icv(no_longer_comfortable)

    controller.native_hdv_service_vehicle_ids.clear()
    assert not controller._native_hdv_service_holds_icv(no_longer_comfortable)
    assert initial.vehicle_id not in controller.native_hdv_service_wait_vehicle_ids


def test_native_hdv_service_holds_never_granted_conflicting_icv_only() -> None:
    controller = _controller(rule_config_name="rule_baseline_reservation.yaml")
    hdv = VehicleState(
        simulation_time=10.0,
        vehicle_id="hdv_waiting",
        vehicle_type="HDV",
        movement_id="N_S",
        approach="N",
        turn="S",
        edge_id="incoming_n",
        lane_id="incoming_n_1",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=0.0,
        acceleration=0.0,
        waiting_time=5.0,
        time_loss=5.0,
        inside_target_junction=False,
        distance_to_stop_line=0.1,
    )
    native_icv = replace(
        hdv,
        vehicle_id="icv_native",
        vehicle_type="ICV",
        movement_id="S_L",
        approach="S",
        turn="L",
        edge_id="incoming_s",
        lane_id="incoming_s_3",
        speed=13.89,
        waiting_time=0.0,
        distance_to_stop_line=47.67,
    )
    controller.state_by_vehicle = {
        hdv.vehicle_id: hdv,
        native_icv.vehicle_id: native_icv,
    }
    controller.native_hdv_service_vehicle_ids.add(hdv.vehicle_id)

    assert controller._native_hdv_service_holds_icv(native_icv)
    assert native_icv.vehicle_id in controller.native_hdv_service_wait_vehicle_ids

    compatible_icv = replace(
        native_icv,
        vehicle_id="icv_compatible",
        movement_id="S_S",
        lane_id="incoming_s_1",
    )
    controller.state_by_vehicle[compatible_icv.vehicle_id] = compatible_icv

    assert not controller._native_hdv_service_holds_icv(compatible_icv)
    assert (
        compatible_icv.vehicle_id not in controller.native_hdv_service_wait_vehicle_ids
    )


def test_native_hdv_service_does_not_globally_close_future_safe_slot() -> None:
    controller = _controller(rule_config_name="rule_baseline_reservation.yaml")
    hdv = VehicleState(
        simulation_time=10.0,
        vehicle_id="hdv_service",
        vehicle_type="HDV",
        movement_id="N_S",
        approach="N",
        turn="S",
        edge_id="incoming_n",
        lane_id="incoming_n_1",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=0.0,
        acceleration=0.0,
        waiting_time=5.0,
        time_loss=5.0,
        inside_target_junction=False,
        distance_to_stop_line=0.1,
    )
    grant = Grant(
        "grant_after_hdv",
        "icv_after_hdv",
        "S_L",
        "reservation_timeline",
        10.2,
        10.2,
        30.0,
        reserved_entry_time=12.0,
        reserved_exit_time=18.5,
        reserved_lane_id="incoming_s_3",
    )
    controller.state_by_vehicle = {hdv.vehicle_id: hdv}
    controller.native_hdv_service_vehicle_ids.add(hdv.vehicle_id)
    controller.native_hdv_service_activated_at[hdv.vehicle_id] = 10.0

    # The new grant was issued after service activation and is planned around
    # the HDV fixed occupancy. Entry still passes the rolling exact safety gate.
    assert controller._reservation_slot_open(grant, 12.0)

    controller.state_by_vehicle[hdv.vehicle_id] = replace(
        hdv, inside_target_junction=True, distance_to_stop_line=None
    )
    controller._update_native_hdv_stop_tracking(12.2)

    assert controller._reservation_slot_open(grant, 12.2)
    assert hdv.vehicle_id not in controller.native_hdv_service_vehicle_ids


def test_native_hdv_service_revokes_only_stoppable_conflicting_icv_grants() -> None:
    controller = _controller(rule_config_name="rule_baseline_reservation.yaml")
    hdv = VehicleState(
        simulation_time=10.0,
        vehicle_id="hdv_waiting",
        vehicle_type="HDV",
        movement_id="S_S",
        approach="S",
        turn="S",
        edge_id="incoming_s",
        lane_id="incoming_s_1",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=0.0,
        acceleration=0.0,
        waiting_time=5.0,
        time_loss=5.0,
        inside_target_junction=False,
        distance_to_stop_line=0.1,
    )
    conflicting = replace(
        hdv,
        vehicle_id="icv_conflicting",
        vehicle_type="ICV",
        movement_id="E_S",
        approach="E",
        edge_id="incoming_e",
        lane_id="incoming_e_1",
        speed=1.0,
        waiting_time=0.0,
        distance_to_stop_line=10.0,
    )
    compatible = replace(
        conflicting,
        vehicle_id="icv_compatible",
        movement_id="N_S",
        approach="N",
        edge_id="incoming_n",
        lane_id="incoming_n_1",
    )
    conflict_grant = Grant(
        "grant_conflict",
        conflicting.vehicle_id,
        conflicting.movement_id,
        "reservation_timeline",
        9.0,
        9.0,
        30.0,
        reserved_entry_time=15.0,
        reserved_exit_time=21.5,
        reserved_lane_id=conflicting.lane_id,
    )
    compatible_grant = replace(
        conflict_grant,
        grant_id="grant_compatible",
        vehicle_id=compatible.vehicle_id,
        movement_id=compatible.movement_id,
        reserved_lane_id=compatible.lane_id,
    )
    controller.state_by_vehicle = {
        item.vehicle_id: item for item in (hdv, conflicting, compatible)
    }
    controller.grant_manager.grants = {
        item.grant_id: item for item in (conflict_grant, compatible_grant)
    }
    controller.native_hdv_stop_since[hdv.vehicle_id] = 5.0

    controller._update_native_hdv_service_protection(10.0)

    assert hdv.vehicle_id in controller.native_hdv_service_vehicle_ids
    assert conflict_grant.grant_status == GRANT_REVOKED
    assert conflict_grant.revoke_reason == "native_hdv_service_protection"
    assert compatible_grant.grant_status != GRANT_REVOKED
    assert controller._movement_conflicts_protected_native_hdv("E_S")
    assert not controller._movement_conflicts_protected_native_hdv("N_S")
    assert controller.native_hdv_service_conflicting_grant_revoke_count == 1
    assert controller.hdv_control_command_count == 0

    post_activation_grant = replace(
        conflict_grant,
        grant_id="grant_post_activation",
        vehicle_id="icv_post_activation",
        issued_time=10.2,
        grant_status="ACTIVE",
        revoke_reason=None,
    )
    post_activation_state = replace(
        conflicting,
        vehicle_id=post_activation_grant.vehicle_id,
        distance_to_stop_line=40.0,
        speed=10.0,
    )
    controller.state_by_vehicle[post_activation_state.vehicle_id] = (
        post_activation_state
    )
    controller.grant_manager.grants[post_activation_grant.grant_id] = (
        post_activation_grant
    )

    controller._update_native_hdv_service_protection(10.2)

    assert post_activation_grant.grant_status != GRANT_REVOKED


def test_native_hdv_service_detects_head_on_short_upstream_connector() -> None:
    controller = _controller(rule_config_name="rule_baseline_reservation.yaml")
    hdv = VehicleState(
        simulation_time=10.0,
        vehicle_id="hdv_short_connector_head",
        vehicle_type="HDV",
        movement_id="W_L",
        approach="W",
        turn="L",
        edge_id="upstream_w",
        lane_id="upstream_w_3",
        lane_position=31.6,
        x=0.0,
        y=0.0,
        speed=0.0,
        acceleration=0.0,
        waiting_time=5.0,
        time_loss=5.0,
        inside_target_junction=False,
        distance_to_stop_line=9.5,
    )
    controller.state_by_vehicle = {hdv.vehicle_id: hdv}
    controller.leader_info_by_vehicle = {hdv.vehicle_id: (None, None)}

    controller._update_native_hdv_stop_tracking(10.0)
    controller._update_native_hdv_service_protection(10.0)

    assert hdv.vehicle_id in controller.native_hdv_stop_since
    assert hdv.vehicle_id in controller.native_hdv_service_vehicle_ids
    assert controller.hdv_control_command_count == 0


def test_native_hdv_service_yields_one_recovery_window_before_next_service() -> None:
    controller = _controller(rule_config_name="rule_baseline_reservation.yaml")
    first_hdv = VehicleState(
        simulation_time=10.0,
        vehicle_id="hdv_first",
        vehicle_type="HDV",
        movement_id="S_S",
        approach="S",
        turn="S",
        edge_id="incoming_s",
        lane_id="incoming_s_1",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=0.0,
        acceleration=0.0,
        waiting_time=5.0,
        time_loss=5.0,
        inside_target_junction=False,
        distance_to_stop_line=0.1,
    )
    second_hdv = replace(first_hdv, vehicle_id="hdv_second")
    recovering_icv = replace(
        first_hdv,
        vehicle_id="icv_recovering",
        vehicle_type="ICV",
        movement_id="E_S",
        approach="E",
        edge_id="incoming_e",
        lane_id="incoming_e_1",
        speed=1.0,
        waiting_time=0.0,
        distance_to_stop_line=10.0,
    )
    first_grant = Grant(
        "grant_first",
        recovering_icv.vehicle_id,
        recovering_icv.movement_id,
        "reservation_timeline",
        9.0,
        9.0,
        30.0,
        reserved_entry_time=15.0,
        reserved_exit_time=21.5,
        reserved_lane_id=recovering_icv.lane_id,
    )
    controller.state_by_vehicle = {
        item.vehicle_id: item for item in (first_hdv, recovering_icv)
    }
    controller.grant_manager.grants = {first_grant.grant_id: first_grant}
    controller.native_hdv_stop_since[first_hdv.vehicle_id] = 5.0

    controller._update_native_hdv_service_protection(10.0)

    assert first_grant.grant_status == GRANT_REVOKED
    assert (
        recovering_icv.vehicle_id in controller.native_hdv_service_recovery_vehicle_ids
    )

    second_grant = replace(
        first_grant,
        grant_id="grant_second",
        grant_status="ACTIVE",
        revoke_reason=None,
    )
    controller.grant_manager.grants[second_grant.grant_id] = second_grant
    controller.native_hdv_service_vehicle_ids.clear()
    controller.native_hdv_stop_since = {second_hdv.vehicle_id: 5.0}
    controller.state_by_vehicle = {
        item.vehicle_id: item for item in (second_hdv, recovering_icv)
    }

    controller._update_native_hdv_service_protection(11.0)

    assert second_hdv.vehicle_id not in controller.native_hdv_service_vehicle_ids
    assert second_grant.grant_status != GRANT_REVOKED
    assert controller.native_hdv_service_recovery_deferral_count == 1
    assert controller.hdv_control_command_count == 0

    controller.state_by_vehicle[recovering_icv.vehicle_id] = replace(
        recovering_icv,
        inside_target_junction=True,
    )
    controller._update_native_hdv_service_protection(12.0)

    assert second_hdv.vehicle_id in controller.native_hdv_service_vehicle_ids
    assert controller.hdv_control_command_count == 0


def test_stale_recovery_marker_does_not_defer_waiting_hdv_service() -> None:
    controller = _controller(rule_config_name="rule_baseline_reservation.yaml")
    waiting_hdv = VehicleState(
        simulation_time=10.0,
        vehicle_id="hdv_waiting",
        vehicle_type="HDV",
        movement_id="N_L",
        approach="N",
        turn="L",
        edge_id="incoming_n",
        lane_id="incoming_n_3",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=0.0,
        acceleration=0.0,
        waiting_time=5.0,
        time_loss=5.0,
        inside_target_junction=False,
        distance_to_stop_line=0.1,
    )
    stale_recovery = replace(
        waiting_hdv,
        vehicle_id="icv_stale_recovery",
        vehicle_type="ICV",
        movement_id="W_L",
        approach="W",
        edge_id="incoming_w",
        lane_id="incoming_w_3",
        distance_to_stop_line=1.0,
    )
    controller.state_by_vehicle = {
        waiting_hdv.vehicle_id: waiting_hdv,
        stale_recovery.vehicle_id: stale_recovery,
    }
    controller.native_hdv_stop_since[waiting_hdv.vehicle_id] = 5.0
    controller.native_hdv_service_recovery_vehicle_ids.add(stale_recovery.vehicle_id)

    controller._update_native_hdv_service_protection(10.0)

    assert waiting_hdv.vehicle_id in controller.native_hdv_service_vehicle_ids
    assert controller.native_hdv_service_recovery_deferral_count == 0


def test_hdv_gap_uses_larger_prediction_uncertainty_margin() -> None:
    controller = _controller(rule_config_name="rule_baseline_reservation.yaml")
    icv = VehicleState(
        simulation_time=10.0,
        vehicle_id="icv",
        vehicle_type="ICV",
        movement_id="N_S",
        approach="N",
        turn="S",
        edge_id="incoming_n",
        lane_id="incoming_n_1",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=0.0,
        acceleration=0.0,
        waiting_time=1.0,
        time_loss=1.0,
        inside_target_junction=False,
        distance_to_stop_line=1.0,
    )
    hdv = replace(
        icv,
        vehicle_id="hdv",
        vehicle_type="HDV",
        movement_id="S_L",
        approach="S",
        turn="L",
    )
    controller.state_by_vehicle = {icv.vehicle_id: icv, hdv.vehicle_id: hdv}
    context = SafetyContext(
        conflicting_vehicle_ids=(hdv.vehicle_id,),
        exact_junction_foes_available=True,
        native_priority_open=True,
        pet=2.6,
    )

    assert not controller._robust_icv_gap_margin_satisfied(context)
    assert controller._robust_icv_gap_margin_satisfied(replace(context, pet=2.7))


def test_native_hdv_service_recovery_advances_to_compact_icv_follower() -> None:
    controller = _controller(rule_config_name="rule_baseline_reservation.yaml")
    entering = VehicleState(
        simulation_time=12.0,
        vehicle_id="icv_entering",
        vehicle_type="ICV",
        movement_id="E_L",
        approach="E",
        turn="L",
        edge_id=":82_3",
        lane_id=":82_3_0",
        lane_position=0.4,
        x=0.0,
        y=0.0,
        speed=2.0,
        acceleration=0.0,
        waiting_time=0.0,
        time_loss=0.0,
        inside_target_junction=True,
        distance_to_stop_line=0.0,
    )
    follower = replace(
        entering,
        vehicle_id="icv_follower",
        edge_id="incoming_e",
        lane_id="incoming_e_3",
        speed=1.0,
        inside_target_junction=False,
        distance_to_stop_line=8.0,
    )
    controller.state_by_vehicle = {
        item.vehicle_id: item for item in (entering, follower)
    }
    controller.leader_info_by_vehicle = {
        follower.vehicle_id: (entering.vehicle_id, 2.0)
    }
    controller.native_hdv_service_recovery_vehicle_ids.add(entering.vehicle_id)
    controller.native_hdv_service_recovery_remaining_by_vehicle[entering.vehicle_id] = 2

    controller._advance_native_hdv_service_recovery_batch(
        state=entering,
        simulation_time=12.0,
    )

    assert entering.vehicle_id not in controller.native_hdv_service_recovery_vehicle_ids
    assert follower.vehicle_id in controller.native_hdv_service_recovery_vehicle_ids
    assert (
        controller.native_hdv_service_recovery_remaining_by_vehicle[follower.vehicle_id]
        == 1
    )
    assert controller.native_hdv_service_recovery_promotion_count == 1


def test_native_hdv_service_recovery_does_not_cross_an_hdv_or_large_gap() -> None:
    controller = _controller(rule_config_name="rule_baseline_reservation.yaml")
    entering = VehicleState(
        simulation_time=12.0,
        vehicle_id="icv_entering",
        vehicle_type="ICV",
        movement_id="E_L",
        approach="E",
        turn="L",
        edge_id=":82_3",
        lane_id=":82_3_0",
        lane_position=0.4,
        x=0.0,
        y=0.0,
        speed=2.0,
        acceleration=0.0,
        waiting_time=0.0,
        time_loss=0.0,
        inside_target_junction=True,
        distance_to_stop_line=0.0,
    )
    follower = replace(
        entering,
        vehicle_id="icv_follower",
        edge_id="incoming_e",
        lane_id="incoming_e_3",
        inside_target_junction=False,
        distance_to_stop_line=20.0,
    )
    controller.state_by_vehicle = {
        item.vehicle_id: item for item in (entering, follower)
    }
    controller.leader_info_by_vehicle = {follower.vehicle_id: ("intervening_hdv", 13.0)}
    controller.native_hdv_service_recovery_vehicle_ids.add(entering.vehicle_id)
    controller.native_hdv_service_recovery_remaining_by_vehicle[entering.vehicle_id] = 2

    controller._advance_native_hdv_service_recovery_batch(
        state=entering,
        simulation_time=12.0,
    )

    assert not controller.native_hdv_service_recovery_vehicle_ids
    assert not controller.native_hdv_service_recovery_remaining_by_vehicle
    assert controller.native_hdv_service_recovery_promotion_count == 0


def test_reservation_request_uses_stable_target_incoming_lane() -> None:
    controller = _controller()
    state = VehicleState(
        simulation_time=0.0,
        vehicle_id="icv",
        vehicle_type="ICV",
        movement_id="S_S",
        approach="S",
        turn="S",
        edge_id=":29.26_0",
        lane_id=":29.26_0_1",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=10.0,
        acceleration=0.0,
        waiting_time=0.0,
        time_loss=0.0,
        inside_target_junction=False,
        distance_to_stop_line=45.0,
    )

    request = controller._request_from_state(state, 0.0)

    assert request.lane_id == "-54_1"
    assert request.lane_id != state.lane_id


def test_native_bypass_icv_remains_a_predicted_fixed_occupancy() -> None:
    controller = _controller()
    state = VehicleState(
        simulation_time=0.0,
        vehicle_id="icv_native",
        vehicle_type="ICV",
        movement_id="N_S",
        approach="N",
        turn="S",
        edge_id="incoming_n",
        lane_id="incoming_n_0",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=8.0,
        acceleration=0.0,
        waiting_time=0.0,
        time_loss=0.0,
        inside_target_junction=False,
        distance_to_stop_line=25.0,
    )
    controller.state_by_vehicle = {state.vehicle_id: state}
    controller.sumo_native_ungranted_vehicle_ids.add(state.vehicle_id)

    fixed = controller._fixed_reservation_occupancies(0.0)
    request = controller._request_from_state(state, 0.0)
    replanned = controller._fixed_reservation_occupancies(0.0, requests=[request])

    assert len(fixed) == 1
    assert fixed[0].vehicle_id == state.vehicle_id
    assert fixed[0].source == "sumo_native_icv"
    assert replanned == []

    controller.sumo_native_ungranted_vehicle_ids.clear()
    controller.sumo_native_arbitration_vehicle_ids.add(state.vehicle_id)
    arbitration_fixed = controller._fixed_reservation_occupancies(
        0.0, requests=[request]
    )
    assert len(arbitration_fixed) == 1
    assert arbitration_fixed[0].vehicle_id == state.vehicle_id
    assert arbitration_fixed[0].source == "sumo_native_icv"


def test_no_regret_filter_rejects_delayed_open_gap_candidate(monkeypatch) -> None:
    controller = _controller()
    controller.rule_config.setdefault("coordination", {}).update(
        {
            "no_regret_late_binding": True,
            "maximum_unstopped_reservation_delay_seconds": 1.0,
        }
    )
    state = VehicleState(
        simulation_time=0.0,
        vehicle_id="icv_open_gap",
        vehicle_type="ICV",
        movement_id="N_S",
        approach="N",
        turn="S",
        edge_id="incoming_n",
        lane_id="incoming_n_0",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=10.0,
        acceleration=0.0,
        waiting_time=0.0,
        time_loss=0.0,
        inside_target_junction=False,
        distance_to_stop_line=30.0,
    )
    controller.state_by_vehicle = {state.vehicle_id: state}
    request = controller._request_from_state(state, 0.0)
    delayed = ReservationWindow(
        vehicle_id=state.vehicle_id,
        movement_id=state.movement_id,
        entry_time=5.0,
        exit_time=11.5,
        natural_entry_time=2.5,
        lane_id=state.lane_id,
    )
    candidate = ReservationPlanCandidate(
        "reservation_earliest_arrival",
        "earliest_arrival",
        0.0,
        ReservationPlan((delayed,), (), delayed.delay_seconds, 0),
        (0.0,) * 16,
        True,
    )
    monkeypatch.setattr(
        controller,
        "_no_regret_native_opportunity",
        lambda **_kwargs: True,
    )

    filtered, bypass = controller._filter_no_regret_reservation_candidates(
        requests=[request],
        candidates=(candidate,),
        simulation_time=0.0,
        libsumo=object(),
    )

    assert filtered == ()
    assert bypass == {state.vehicle_id: 2.5}


def test_no_regret_filter_keeps_executable_yield_behind_controlled_slot(
    monkeypatch,
) -> None:
    controller = _controller()
    controller.rule_config.setdefault("coordination", {}).update(
        {
            "no_regret_late_binding": True,
            "no_regret_maximum_proactive_delay_seconds": 0.0,
            "no_regret_maximum_proactive_distance_m": 40.0,
            "no_regret_coordinated_yield_enabled": True,
            "no_regret_maximum_coordinated_deceleration_mps2": 3.0,
        }
    )
    state = VehicleState(
        simulation_time=0.0,
        vehicle_id="icv_yielding",
        vehicle_type="ICV",
        movement_id="N_S",
        approach="N",
        turn="S",
        edge_id="incoming_n",
        lane_id="incoming_n_0",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=10.0,
        acceleration=0.0,
        waiting_time=0.0,
        time_loss=0.0,
        inside_target_junction=False,
        distance_to_stop_line=30.0,
    )
    controller.state_by_vehicle = {state.vehicle_id: state}
    request = controller._request_from_state(state, 0.0)
    earlier = Grant(
        grant_id="grant_earlier",
        vehicle_id="icv_earlier",
        movement_id="E_S",
        phase_id="reservation_timeline",
        issued_time=0.0,
        valid_from=0.0,
        valid_until=20.0,
        reserved_entry_time=0.0,
        reserved_exit_time=6.5,
        reserved_lane_id="incoming_e_0",
    )
    controller.grant_manager.grants[earlier.grant_id] = earlier
    delayed_entry = controller.reservation_manager.next_safe_entry(
        movement_id=state.movement_id,
        lane_id=state.lane_id,
        initial_entry=float(request.estimated_arrival_time),
        blockers=[
            ReservationWindow(
                vehicle_id=earlier.vehicle_id,
                movement_id=earlier.movement_id,
                entry_time=float(earlier.reserved_entry_time),
                exit_time=float(earlier.reserved_exit_time),
                natural_entry_time=float(earlier.reserved_entry_time),
                lane_id=earlier.reserved_lane_id or "",
            )
        ],
    )
    delayed = ReservationWindow(
        vehicle_id=state.vehicle_id,
        movement_id=state.movement_id,
        entry_time=delayed_entry,
        exit_time=delayed_entry + 6.5,
        natural_entry_time=float(request.estimated_arrival_time),
        lane_id=state.lane_id,
    )
    candidate = ReservationPlanCandidate(
        "reservation_earliest_arrival",
        "earliest_arrival",
        0.0,
        ReservationPlan((delayed,), (), delayed.delay_seconds, 1),
        (0.0,) * 16,
        True,
    )
    monkeypatch.setattr(
        controller,
        "_no_regret_native_opportunity",
        lambda **_kwargs: True,
    )

    filtered, bypass = controller._filter_no_regret_reservation_candidates(
        requests=[request],
        candidates=(candidate,),
        simulation_time=0.0,
        libsumo=object(),
    )

    assert filtered == (candidate,)
    assert bypass == {}


def test_no_regret_filter_defers_even_prompt_slot_until_native_approach_ends(
    monkeypatch,
) -> None:
    controller = _controller()
    controller.rule_config.setdefault("coordination", {}).update(
        {
            "no_regret_late_binding": True,
        }
    )
    state = VehicleState(
        simulation_time=0.0,
        vehicle_id="icv_open_gap",
        vehicle_type="ICV",
        movement_id="N_S",
        approach="N",
        turn="S",
        edge_id="incoming_n",
        lane_id="incoming_n_0",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=10.0,
        acceleration=0.0,
        waiting_time=0.0,
        time_loss=0.0,
        inside_target_junction=False,
        distance_to_stop_line=30.0,
    )
    controller.state_by_vehicle = {state.vehicle_id: state}
    request = controller._request_from_state(state, 0.0)
    prompt = ReservationWindow(
        vehicle_id=state.vehicle_id,
        movement_id=state.movement_id,
        entry_time=3.0,
        exit_time=9.5,
        natural_entry_time=2.5,
        lane_id=state.lane_id,
    )
    candidate = ReservationPlanCandidate(
        "reservation_earliest_arrival",
        "earliest_arrival",
        0.0,
        ReservationPlan((prompt,), (), prompt.delay_seconds, 0),
        (0.0,) * 16,
        True,
    )
    monkeypatch.setattr(
        controller,
        "_no_regret_native_opportunity",
        lambda **_kwargs: True,
    )

    filtered, bypass = controller._filter_no_regret_reservation_candidates(
        requests=[request],
        candidates=(candidate,),
        simulation_time=0.0,
        libsumo=object(),
    )

    assert filtered == ()
    assert bypass == {state.vehicle_id: 0.5}


def test_no_regret_filter_keeps_zero_delay_proactive_slot(monkeypatch) -> None:
    controller = _controller()
    controller.rule_config.setdefault("coordination", {}).update(
        {
            "no_regret_late_binding": True,
            "no_regret_maximum_proactive_delay_seconds": 0.0,
        }
    )
    state = VehicleState(
        simulation_time=0.0,
        vehicle_id="icv_open_gap",
        vehicle_type="ICV",
        movement_id="N_S",
        approach="N",
        turn="S",
        edge_id="incoming_n",
        lane_id="incoming_n_0",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=10.0,
        acceleration=0.0,
        waiting_time=0.0,
        time_loss=0.0,
        inside_target_junction=False,
        distance_to_stop_line=30.0,
    )
    controller.state_by_vehicle = {state.vehicle_id: state}
    request = controller._request_from_state(state, 0.0)
    natural_entry = float(request.estimated_arrival_time)
    prompt = ReservationWindow(
        vehicle_id=state.vehicle_id,
        movement_id=state.movement_id,
        entry_time=natural_entry,
        exit_time=natural_entry + 6.5,
        natural_entry_time=natural_entry,
        lane_id=state.lane_id,
    )
    candidate = ReservationPlanCandidate(
        "reservation_earliest_arrival",
        "earliest_arrival",
        0.0,
        ReservationPlan((prompt,), (), 0.0, 0),
        (0.0,) * 16,
        True,
    )
    monkeypatch.setattr(
        controller,
        "_no_regret_native_opportunity",
        lambda **_kwargs: True,
    )

    filtered, bypass = controller._filter_no_regret_reservation_candidates(
        requests=[request],
        candidates=(candidate,),
        simulation_time=0.0,
        libsumo=object(),
    )

    assert filtered == (candidate,)
    assert bypass == {}


def test_no_regret_filter_defers_zero_delay_slot_at_perception_boundary(
    monkeypatch,
) -> None:
    controller = _controller()
    controller.rule_config.setdefault("coordination", {}).update(
        {
            "no_regret_late_binding": True,
            "no_regret_maximum_proactive_delay_seconds": 0.0,
            "no_regret_maximum_proactive_distance_m": 40.0,
        }
    )
    state = VehicleState(
        simulation_time=0.0,
        vehicle_id="icv_boundary",
        vehicle_type="ICV",
        movement_id="N_S",
        approach="N",
        turn="S",
        edge_id="incoming_n",
        lane_id="incoming_n_0",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=10.0,
        acceleration=0.0,
        waiting_time=0.0,
        time_loss=0.0,
        inside_target_junction=False,
        distance_to_stop_line=45.0,
    )
    controller.state_by_vehicle = {state.vehicle_id: state}
    request = controller._request_from_state(state, 0.0)
    natural_entry = float(request.estimated_arrival_time)
    reservation = ReservationWindow(
        vehicle_id=state.vehicle_id,
        movement_id=state.movement_id,
        entry_time=natural_entry,
        exit_time=natural_entry + 6.5,
        natural_entry_time=natural_entry,
        lane_id=state.lane_id,
    )
    candidate = ReservationPlanCandidate(
        "reservation_earliest_arrival",
        "earliest_arrival",
        0.0,
        ReservationPlan((reservation,), (), 0.0, 0),
        (0.0,) * 16,
        True,
    )
    monkeypatch.setattr(
        controller,
        "_no_regret_native_opportunity",
        lambda **_kwargs: True,
    )

    filtered, bypass = controller._filter_no_regret_reservation_candidates(
        requests=[request],
        candidates=(candidate,),
        simulation_time=0.0,
        libsumo=object(),
    )

    assert filtered == ()
    assert bypass == {state.vehicle_id: 0.0}


def test_control_wait_budget_releases_stale_reservation_to_sumo() -> None:
    controller = _controller()
    controller.rule_config.setdefault("coordination", {})[
        "no_regret_controlled_wait_budget_seconds"
    ] = 3.0
    state = VehicleState(
        simulation_time=8.0,
        vehicle_id="icv_wait_budget",
        vehicle_type="ICV",
        movement_id="N_S",
        approach="N",
        turn="S",
        edge_id="incoming_n",
        lane_id="incoming_n_0",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=0.0,
        acceleration=0.0,
        waiting_time=3.0,
        time_loss=3.0,
        inside_target_junction=False,
        distance_to_stop_line=0.1,
    )
    request = controller._request_from_state(state, 6.0)
    grant = Grant(
        grant_id="grant_wait_budget",
        vehicle_id=state.vehicle_id,
        movement_id=state.movement_id,
        phase_id="reservation_timeline",
        issued_time=4.0,
        valid_from=4.0,
        valid_until=20.0,
        reserved_entry_time=15.0,
        reserved_exit_time=21.5,
    )
    controller.state_by_vehicle = {state.vehicle_id: state}
    controller.request_manager.submit(vehicle_type="ICV", request=request)
    controller.grant_manager.grants[grant.grant_id] = grant
    controller.wait_controller.constraints[state.vehicle_id] = 30.0

    controller._release_exhausted_control_wait_budgets([request], 8.0)

    assert grant.grant_status == GRANT_REVOKED
    assert grant.revoke_reason == "no_regret_controlled_wait_budget_exhausted"
    assert state.vehicle_id in controller.sumo_native_ungranted_vehicle_ids
    assert state.vehicle_id not in controller.wait_controller.constraints
    assert controller.no_regret_wait_budget_release_vehicle_ids == {state.vehicle_id}


def test_full_reservation_mode_does_not_delegate_wait_budget_to_sumo() -> None:
    controller = _controller()
    controller.rule_config.setdefault("coordination", {}).update(
        {
            "full_reservation_minimum_icv_penetration": 0.6,
            "no_regret_controlled_wait_budget_seconds": 3.0,
        }
    )
    controller.rule_config["scenario_context"] = {"icv_penetration": 0.8}
    state = VehicleState(
        simulation_time=8.0,
        vehicle_id="icv_full_reservation",
        vehicle_type="ICV",
        movement_id="N_S",
        approach="N",
        turn="S",
        edge_id="incoming_n",
        lane_id="incoming_n_0",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=0.0,
        acceleration=0.0,
        waiting_time=5.0,
        time_loss=5.0,
        inside_target_junction=False,
        distance_to_stop_line=0.1,
    )
    request = controller._request_from_state(state, 3.0)
    grant = Grant(
        grant_id="grant_full_reservation",
        vehicle_id=state.vehicle_id,
        movement_id=state.movement_id,
        phase_id="reservation_timeline",
        issued_time=3.0,
        valid_from=3.0,
        valid_until=20.0,
        reserved_entry_time=15.0,
        reserved_exit_time=21.5,
    )
    controller.state_by_vehicle[state.vehicle_id] = state
    controller.grant_manager.grants[grant.grant_id] = grant

    controller._release_exhausted_control_wait_budgets([request], 8.0)

    assert controller._full_icv_reservation_mode()
    assert grant.grant_status != GRANT_REVOKED
    assert state.vehicle_id not in controller.sumo_native_ungranted_vehicle_ids


def test_control_wait_budget_preserves_moving_or_committed_reservation() -> None:
    controller = _controller()
    controller.rule_config.setdefault("coordination", {})[
        "no_regret_controlled_wait_budget_seconds"
    ] = 3.0
    waiting = VehicleState(
        simulation_time=8.0,
        vehicle_id="icv_waiting",
        vehicle_type="ICV",
        movement_id="N_S",
        approach="N",
        turn="S",
        edge_id="incoming_n",
        lane_id="incoming_n_0",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=0.0,
        acceleration=0.0,
        waiting_time=2.8,
        time_loss=3.0,
        inside_target_junction=False,
        distance_to_stop_line=0.1,
    )
    committed = replace(
        waiting,
        vehicle_id="icv_committed",
        speed=13.0,
        waiting_time=3.2,
        distance_to_stop_line=1.0,
    )
    controller.state_by_vehicle = {
        waiting.vehicle_id: waiting,
        committed.vehicle_id: committed,
    }
    grants = []
    requests = []
    for state in (waiting, committed):
        request = controller._request_from_state(state, 4.0)
        requests.append(request)
        grant = Grant(
            grant_id=f"grant_{state.vehicle_id}",
            vehicle_id=state.vehicle_id,
            movement_id=state.movement_id,
            phase_id="reservation_timeline",
            issued_time=4.0,
            valid_from=4.0,
            valid_until=20.0,
            reserved_entry_time=15.0,
            reserved_exit_time=21.5,
        )
        grants.append(grant)
        controller.grant_manager.grants[grant.grant_id] = grant

    controller._release_exhausted_control_wait_budgets(requests, 8.0)

    assert all(grant.grant_status != GRANT_REVOKED for grant in grants)


def test_control_wait_budget_serializes_conflicting_native_handoffs() -> None:
    controller = _controller()
    controller.rule_config.setdefault("coordination", {})[
        "no_regret_controlled_wait_budget_seconds"
    ] = 3.0
    first = VehicleState(
        simulation_time=8.0,
        vehicle_id="icv_first",
        vehicle_type="ICV",
        movement_id="W_L",
        approach="W",
        turn="L",
        edge_id="incoming_w",
        lane_id="incoming_w_0",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=0.0,
        acceleration=0.0,
        waiting_time=3.2,
        time_loss=3.2,
        inside_target_junction=False,
        distance_to_stop_line=0.1,
    )
    conflicting = replace(
        first,
        vehicle_id="icv_conflicting",
        movement_id="E_S",
        approach="E",
        turn="S",
        edge_id="incoming_e",
        lane_id="incoming_e_0",
        waiting_time=3.0,
    )
    requests = []
    grants = []
    controller.state_by_vehicle = {
        first.vehicle_id: first,
        conflicting.vehicle_id: conflicting,
    }
    for state in (first, conflicting):
        request = controller._request_from_state(state, 4.0)
        requests.append(request)
        grant = Grant(
            grant_id=f"grant_{state.vehicle_id}",
            vehicle_id=state.vehicle_id,
            movement_id=state.movement_id,
            phase_id="reservation_timeline",
            issued_time=4.0,
            valid_from=4.0,
            valid_until=20.0,
            reserved_entry_time=15.0,
            reserved_exit_time=21.5,
        )
        grants.append(grant)
        controller.grant_manager.grants[grant.grant_id] = grant

    controller._release_exhausted_control_wait_budgets(requests, 8.0)

    assert grants[0].grant_status == GRANT_REVOKED
    assert grants[1].grant_status != GRANT_REVOKED
    assert controller.sumo_native_ungranted_vehicle_ids == {first.vehicle_id}


def test_control_wait_budget_does_not_handoff_across_committed_icv() -> None:
    controller = _controller()
    controller.rule_config.setdefault("coordination", {})[
        "no_regret_controlled_wait_budget_seconds"
    ] = 3.0
    waiting = VehicleState(
        simulation_time=8.0,
        vehicle_id="icv_waiting",
        vehicle_type="ICV",
        movement_id="W_L",
        approach="W",
        turn="L",
        edge_id="incoming_w",
        lane_id="incoming_w_0",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=0.0,
        acceleration=0.0,
        waiting_time=4.0,
        time_loss=4.0,
        inside_target_junction=False,
        distance_to_stop_line=0.1,
    )
    committed = replace(
        waiting,
        vehicle_id="icv_committed",
        movement_id="N_S",
        approach="N",
        edge_id="incoming_n",
        lane_id="incoming_n_0",
        speed=3.0,
        waiting_time=0.0,
        distance_to_stop_line=1.0,
    )
    request = controller._request_from_state(waiting, 4.0)
    grant = Grant(
        grant_id="grant_waiting",
        vehicle_id=waiting.vehicle_id,
        movement_id=waiting.movement_id,
        phase_id="reservation_timeline",
        issued_time=4.0,
        valid_from=4.0,
        valid_until=20.0,
        reserved_entry_time=15.0,
        reserved_exit_time=21.5,
    )
    controller.state_by_vehicle = {
        waiting.vehicle_id: waiting,
        committed.vehicle_id: committed,
    }
    controller.crossing_authorized_vehicle_ids.add(committed.vehicle_id)
    controller.grant_manager.grants[grant.grant_id] = grant

    controller._release_exhausted_control_wait_budgets([request], 8.0)

    assert grant.grant_status != GRANT_REVOKED
    assert waiting.vehicle_id not in controller.sumo_native_ungranted_vehicle_ids


def test_control_wait_budget_keeps_compatible_native_handoffs_parallel() -> None:
    controller = _controller()
    controller.rule_config.setdefault("coordination", {})[
        "no_regret_controlled_wait_budget_seconds"
    ] = 3.0
    request = controller._request_from_state(
        VehicleState(
            simulation_time=8.0,
            vehicle_id="icv_compatible",
            vehicle_type="ICV",
            movement_id="E_R",
            approach="E",
            turn="R",
            edge_id="incoming_e",
            lane_id="incoming_e_0",
            lane_position=0.0,
            x=0.0,
            y=0.0,
            speed=0.0,
            acceleration=0.0,
            waiting_time=3.0,
            time_loss=3.0,
            inside_target_junction=False,
            distance_to_stop_line=0.1,
        ),
        4.0,
    )
    controller.state_by_vehicle[request.vehicle_id] = VehicleState(
        simulation_time=8.0,
        vehicle_id=request.vehicle_id,
        vehicle_type="ICV",
        movement_id=request.movement_id,
        approach="E",
        turn="R",
        edge_id="incoming_e",
        lane_id=request.lane_id,
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=0.0,
        acceleration=0.0,
        waiting_time=3.0,
        time_loss=3.0,
        inside_target_junction=False,
        distance_to_stop_line=0.1,
    )
    controller.sumo_native_ungranted_vehicle_ids.add("icv_existing")
    controller.state_by_vehicle["icv_existing"] = replace(
        controller.state_by_vehicle[request.vehicle_id],
        vehicle_id="icv_existing",
        movement_id="W_R",
        approach="W",
        edge_id="incoming_w",
        lane_id="incoming_w_0",
    )
    grant = Grant(
        grant_id="grant_compatible",
        vehicle_id=request.vehicle_id,
        movement_id=request.movement_id,
        phase_id="reservation_timeline",
        issued_time=4.0,
        valid_from=4.0,
        valid_until=20.0,
        reserved_entry_time=15.0,
        reserved_exit_time=21.5,
    )
    controller.grant_manager.grants[grant.grant_id] = grant

    controller._release_exhausted_control_wait_budgets([request], 8.0)

    assert grant.grant_status == GRANT_REVOKED
    assert request.vehicle_id in controller.sumo_native_ungranted_vehicle_ids


def test_ungranted_icv_uses_native_sumo_and_crossing_is_audited() -> None:
    controller = _controller()
    controller.rule_config.setdefault("integration", {})[
        "ungranted_icv_sumo_native"
    ] = True
    approaching = VehicleState(
        simulation_time=0.0,
        vehicle_id="icv_native",
        vehicle_type="ICV",
        movement_id="N_S",
        approach="N",
        turn="S",
        edge_id="incoming",
        lane_id="incoming_0",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=5.0,
        acceleration=0.0,
        waiting_time=0.0,
        time_loss=0.0,
        inside_target_junction=False,
        distance_to_stop_line=10.0,
    )
    controller.observe(
        simulation_time=0.0,
        vehicle_states=[approaching],
        arrived=[],
        teleported=[],
        collided=[],
    )
    controller.decide_vehicles(0.0)

    row = controller.rows["control_modes"][-1]
    assert row["control_mode"] == "SUMO_NATIVE"
    assert row["transition_reason"] == "g_i_zero_sumo_native_fallback"
    assert controller.sumo_native_ungranted_step_count == 1

    inside = replace(
        approaching,
        simulation_time=1.0,
        inside_target_junction=True,
        distance_to_stop_line=None,
    )
    controller.observe(
        simulation_time=1.0,
        vehicle_states=[inside],
        arrived=[],
        teleported=[],
        collided=[],
    )
    controller.decide_vehicles(1.0)

    inside_row = controller.rows["control_modes"][-1]
    assert inside_row["control_mode"] == "SUMO_NATIVE"
    assert inside_row["grant_valid"] is False
    assert inside_row["tactical_action"] == ""
    assert inside_row["safety_allowed"] is False
    assert inside_row["transition_reason"] == "g_i_zero_sumo_native_execution"
    assert controller.sumo_native_ungranted_crossing_count == 1
    assert controller.sumo_native_clearance_vehicle_ids == {
        state.vehicle_id for state in [inside]
    }
    assert controller.sumo_native_clearance_entry_count == 1
    assert controller.hard_counters["unauthorized_stopline_crossing_count"] == 0


def test_ungranted_icv_yields_early_to_committed_conflicting_icv() -> None:
    controller = _controller(rule_config_name="rule_baseline_reservation.yaml")
    controller.coordination_mode = "spatiotemporal_reservation"
    state = VehicleState(
        simulation_time=0.0,
        vehicle_id="icv_yielding",
        vehicle_type="ICV",
        movement_id="E_S",
        approach="E",
        turn="S",
        edge_id="incoming",
        lane_id="incoming_0",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=13.89,
        acceleration=0.0,
        waiting_time=0.0,
        time_loss=0.0,
        inside_target_junction=False,
        distance_to_stop_line=47.7,
    )

    assert controller._ungranted_conflicting_icv_yield_required(
        state,
        ("committed_icv",),
    )
    assert not controller._ungranted_conflicting_icv_yield_required(state, ())
    assert not controller._ungranted_conflicting_icv_yield_required(
        replace(state, distance_to_stop_line=10.0),
        ("committed_icv",),
    )
    assert controller._ungranted_conflicting_hdv_yield_required(
        state,
        ("committed_hdv",),
    )
    assert not controller._ungranted_conflicting_hdv_yield_required(state, ())
    assert not controller._ungranted_conflicting_hdv_yield_required(
        replace(state, distance_to_stop_line=10.0),
        ("committed_hdv",),
    )


def test_native_approach_guard_closes_before_next_tick_consumes_stop_envelope() -> None:
    controller = _controller(rule_config_name="rule_baseline_reservation.yaml")
    state = VehicleState(
        simulation_time=244.6,
        vehicle_id="icv_guarded",
        vehicle_type="ICV",
        movement_id="N_L",
        approach="N",
        turn="L",
        edge_id="-19",
        lane_id="-19_3",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=10.346,
        acceleration=2.6,
        waiting_time=0.0,
        time_loss=0.0,
        inside_target_junction=False,
        distance_to_stop_line=29.459,
    )

    assert _native_approach_preserves_next_tick_stop_envelope(
        state,
        controller.rule_config,
        comfortable_deceleration=controller.wait_controller.comfortable_deceleration,
        maximum_acceleration=3.0,
    )
    assert not _native_approach_preserves_next_tick_stop_envelope(
        replace(state, speed=10.866, distance_to_stop_line=27.286),
        controller.rule_config,
        comfortable_deceleration=controller.wait_controller.comfortable_deceleration,
        maximum_acceleration=3.0,
    )


def test_native_ungranted_icv_retains_clearance_only_until_outgoing() -> None:
    class VehicleAPI:
        def __init__(self) -> None:
            self.speed_modes = {"icv_native": 0b1_1111}
            self.speed_commands: list[tuple[str, float]] = []

        def getSpeedMode(self, vehicle_id):
            return self.speed_modes[vehicle_id]

        def setSpeedMode(self, vehicle_id, mode):
            self.speed_modes[vehicle_id] = mode

        def setSpeed(self, vehicle_id, speed):
            self.speed_commands.append((vehicle_id, speed))

    class Libsumo:
        vehicle = VehicleAPI()

    controller = _controller()
    controller.rule_config.setdefault("integration", {})[
        "ungranted_icv_sumo_native"
    ] = True
    approaching = VehicleState(
        simulation_time=0.0,
        vehicle_id="icv_native",
        vehicle_type="ICV",
        movement_id="N_S",
        approach="N",
        turn="S",
        edge_id="-30",
        lane_id="-30_1",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=5.0,
        acceleration=0.0,
        waiting_time=0.0,
        time_loss=0.0,
        inside_target_junction=False,
        distance_to_stop_line=10.0,
    )
    controller.observe(
        simulation_time=0.0,
        vehicle_states=[approaching],
        arrived=[],
        teleported=[],
        collided=[],
    )
    controller.previous_control_modes[approaching.vehicle_id] = ControlMode.SUMO_NATIVE
    controller.sumo_native_ungranted_vehicle_ids.add(approaching.vehicle_id)

    inside = replace(
        approaching,
        simulation_time=1.0,
        edge_id=":82_13",
        lane_id=":82_13_0",
        inside_target_junction=True,
        distance_to_stop_line=None,
    )
    controller.observe(
        simulation_time=1.0,
        vehicle_states=[inside],
        arrived=[],
        teleported=[],
        collided=[],
    )
    controller.decide_vehicles(1.0)
    controller.execute(Libsumo(), 1.0)

    assert controller._current_control_rows[-1]["control_mode"] == "SUMO_NATIVE"
    assert Libsumo.vehicle.speed_modes[inside.vehicle_id] == 0b1_1111
    assert inside.vehicle_id not in controller.junction_priority_override_vehicle_ids

    stalled_inside = replace(inside, simulation_time=1.2, speed=0.0)
    controller.observe(
        simulation_time=1.2,
        vehicle_states=[stalled_inside],
        arrived=[],
        teleported=[],
        collided=[],
    )
    controller.decide_vehicles(1.2)
    controller.execute(Libsumo(), 1.2)

    assert Libsumo.vehicle.speed_modes[inside.vehicle_id] == 0b11_0111
    assert inside.vehicle_id in controller.junction_priority_override_vehicle_ids

    outgoing = replace(
        inside,
        simulation_time=2.0,
        edge_id="54",
        lane_id="54_0",
        inside_target_junction=False,
    )
    controller.observe(
        simulation_time=2.0,
        vehicle_states=[outgoing],
        arrived=[],
        teleported=[],
        collided=[],
    )
    controller.decide_vehicles(2.0)
    controller.execute(Libsumo(), 2.0)

    assert outgoing.vehicle_id not in controller.sumo_native_clearance_vehicle_ids
    assert Libsumo.vehicle.speed_modes[outgoing.vehicle_id] == 0b1_1111
    assert outgoing.vehicle_id not in controller.junction_priority_override_vehicle_ids


def test_missed_native_arbitration_slot_is_revoked_once_without_retiming() -> None:
    controller = _controller()
    controller.rule_config.setdefault("integration", {})[
        "sumo_native_arbitration_max_lateness_seconds"
    ] = 1.0
    controller.reservation_manager.config = replace(
        controller.reservation_manager.config,
        entry_lateness_tolerance_seconds=1.0,
    )
    state = VehicleState(
        simulation_time=3.2,
        vehicle_id="icv_stale_slot",
        vehicle_type="ICV",
        movement_id="N_L",
        approach="N",
        turn="L",
        edge_id="incoming",
        lane_id="incoming_0",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=0.0,
        acceleration=0.0,
        waiting_time=2.0,
        time_loss=2.0,
        inside_target_junction=False,
        distance_to_stop_line=0.1,
    )
    controller.observe(
        simulation_time=3.2,
        vehicle_states=[state],
        arrived=[],
        teleported=[],
        collided=[],
    )
    grant = Grant(
        grant_id="grant_stale",
        vehicle_id=state.vehicle_id,
        movement_id=state.movement_id,
        phase_id="reservation_timeline",
        issued_time=0.0,
        valid_from=0.0,
        valid_until=20.0,
        reserved_entry_time=2.0,
        reserved_exit_time=8.5,
        reserved_lane_id=state.lane_id,
    )
    controller.grant_manager.grants = {grant.grant_id: grant}
    controller.sumo_native_arbitration_vehicle_ids.add(state.vehicle_id)

    controller._reconcile_missed_reservations(3.2)

    assert grant.grant_status == GRANT_REVOKED
    assert grant.revoke_reason == "reservation_slot_delegated_to_sumo_native"
    assert grant.retime_count == 0
    assert controller.reservation_missed_slot_count == 1
    assert state.vehicle_id in controller.sumo_native_ungranted_vehicle_ids


def test_downstream_lane_scope_uses_movement_connection_lane() -> None:
    controller = _controller()
    movement = next(
        item
        for item in controller.movement_map["movements"]
        if item["movement"] == "N_L"
    )
    ego = VehicleState(
        simulation_time=0.0,
        vehicle_id="ego",
        vehicle_type="ICV",
        movement_id="N_L",
        approach="N",
        turn="L",
        edge_id="-30",
        lane_id="-30_3",
        lane_position=4.0,
        x=0.0,
        y=0.0,
        speed=0.0,
        acceleration=0.0,
        waiting_time=0.0,
        time_loss=0.0,
        inside_target_junction=False,
        distance_to_stop_line=2.0,
    )
    parallel = replace(
        ego,
        vehicle_id="parallel",
        vehicle_type="HDV",
        edge_id="66",
        lane_id="66_0",
        lane_position=1.0,
    )

    assert _movement_target_exit_lanes(movement) == frozenset({"66_1"})
    controller.state_by_vehicle = {ego.vehicle_id: ego, parallel.vehicle_id: parallel}
    assert controller._downstream_available(ego)


def test_downstream_scope_projects_normally_departing_vehicle() -> None:
    controller = _controller()
    ego = VehicleState(
        simulation_time=0.0,
        vehicle_id="ego",
        vehicle_type="ICV",
        movement_id="N_L",
        approach="N",
        turn="L",
        edge_id="-30",
        lane_id="-30_3",
        lane_position=4.0,
        x=0.0,
        y=0.0,
        speed=0.0,
        acceleration=0.0,
        waiting_time=0.0,
        time_loss=0.0,
        inside_target_junction=False,
        distance_to_stop_line=2.0,
    )
    leaving = replace(
        ego,
        vehicle_id="leaving",
        vehicle_type="HDV",
        edge_id="66",
        lane_id="66_1",
        lane_position=1.4,
        speed=13.89,
    )
    stopped = replace(leaving, vehicle_id="stopped", speed=0.0)

    controller.state_by_vehicle = {ego.vehicle_id: ego, leaving.vehicle_id: leaving}
    assert controller._downstream_available(ego)
    controller.state_by_vehicle = {ego.vehicle_id: ego, stopped.vehicle_id: stopped}
    assert not controller._downstream_available(ego)


def test_reservation_approach_preserves_comfortable_stopping_distance() -> None:
    controller = _controller()
    state = VehicleState(
        simulation_time=0.0,
        vehicle_id="icv",
        vehicle_type="ICV",
        movement_id="E_S",
        approach="E",
        turn="S",
        edge_id="incoming",
        lane_id="incoming_0",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=13.89,
        acceleration=0.0,
        waiting_time=0.0,
        time_loss=0.0,
        inside_target_junction=False,
        distance_to_stop_line=20.0,
    )

    assert not _comfortable_stop_before_line_possible(
        state,
        controller.rule_config,
        comfortable_deceleration=4.5,
    )
    assert _comfortable_stop_before_line_possible(
        replace(state, distance_to_stop_line=40.0),
        controller.rule_config,
        comfortable_deceleration=4.5,
    )
    assert _comfortable_stop_before_line_possible(
        replace(state, speed=1.0, distance_to_stop_line=1.5),
        controller.rule_config,
        comfortable_deceleration=3.0,
    )
    assert not _comfortable_stop_before_line_possible(
        replace(state, speed=4.0, distance_to_stop_line=1.5),
        controller.rule_config,
        comfortable_deceleration=3.0,
    )


def test_scheduled_approach_does_not_brake_before_an_achievable_slot() -> None:
    controller = _controller()
    controller.coordination_mode = "spatiotemporal_reservation"
    state = VehicleState(
        simulation_time=6.0,
        vehicle_id="icv",
        vehicle_type="ICV",
        movement_id="S_L",
        approach="S",
        turn="L",
        edge_id="incoming",
        lane_id="incoming_0",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=3.49,
        acceleration=0.0,
        waiting_time=0.0,
        time_loss=0.0,
        inside_target_junction=False,
        distance_to_stop_line=8.0,
    )
    grant = Grant(
        grant_id="grant",
        vehicle_id=state.vehicle_id,
        movement_id=state.movement_id,
        phase_id="reservation_timeline",
        issued_time=4.6,
        valid_from=4.6,
        valid_until=18.4,
        reserved_entry_time=6.884,
        reserved_exit_time=13.4,
    )
    safety = SafetyDecision(True, (), (), (), None, ("safe",))

    assert controller._reservation_approach_tracking_allowed(
        state=state,
        grant=grant,
        simulation_time=6.0,
        safety=safety,
        slot_open=False,
    )


def test_scheduled_approach_preserves_stopping_option_when_current_gap_is_safe() -> (
    None
):
    controller = _controller(rule_config_name="rule_baseline_reservation.yaml")
    controller.coordination_mode = "spatiotemporal_reservation"
    state = VehicleState(
        simulation_time=66.0,
        vehicle_id="icv",
        vehicle_type="ICV",
        movement_id="W_L",
        approach="W",
        turn="L",
        edge_id="incoming",
        lane_id="incoming_0",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=4.75,
        acceleration=0.0,
        waiting_time=0.0,
        time_loss=0.0,
        inside_target_junction=False,
        distance_to_stop_line=6.09,
    )
    grant = Grant(
        grant_id="grant",
        vehicle_id=state.vehicle_id,
        movement_id=state.movement_id,
        phase_id="reservation_timeline",
        issued_time=64.0,
        valid_from=64.0,
        valid_until=80.0,
        reserved_entry_time=67.15,
        reserved_exit_time=73.65,
    )

    assert not controller._reservation_approach_tracking_allowed(
        state=state,
        grant=grant,
        simulation_time=66.0,
        safety=SafetyDecision(True, (), (), (), None, ("safe",)),
        slot_open=False,
    )


def test_scheduled_approach_continues_before_physical_conflict_clears() -> None:
    controller = _controller()
    controller.coordination_mode = "spatiotemporal_reservation"
    state = VehicleState(
        simulation_time=6.0,
        vehicle_id="icv",
        vehicle_type="ICV",
        movement_id="S_L",
        approach="S",
        turn="L",
        edge_id="incoming",
        lane_id="incoming_0",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=5.0,
        acceleration=0.0,
        waiting_time=0.0,
        time_loss=0.0,
        inside_target_junction=False,
        distance_to_stop_line=20.0,
    )
    grant = Grant(
        grant_id="grant",
        vehicle_id=state.vehicle_id,
        movement_id=state.movement_id,
        phase_id="reservation_timeline",
        issued_time=4.0,
        valid_from=4.0,
        valid_until=20.0,
        reserved_entry_time=10.0,
        reserved_exit_time=16.5,
    )
    safety = SafetyDecision(
        False,
        ("hdv_rule_conflict", "physical_hdv_conflict", "pet"),
        ("hdv",),
        ("S_L:E_S",),
        "SUMO_WAIT",
        ("unsafe_for_entry",),
    )

    assert controller._reservation_approach_tracking_allowed(
        state=state,
        grant=grant,
        simulation_time=6.0,
        safety=safety,
        slot_open=False,
    )
    assert not controller._reservation_approach_tracking_allowed(
        state=replace(state, distance_to_stop_line=1.5),
        grant=grant,
        simulation_time=6.0,
        safety=safety,
        slot_open=False,
    )
    assert not controller._reservation_approach_tracking_allowed(
        state=replace(state, speed=0.5, distance_to_stop_line=2.36),
        grant=grant,
        simulation_time=6.0,
        safety=safety,
        slot_open=False,
    )
    assert controller._reservation_approach_tracking_allowed(
        state=replace(state, speed=0.5, distance_to_stop_line=3.1),
        grant=grant,
        simulation_time=6.0,
        safety=safety,
        slot_open=False,
    )


def test_scheduled_approach_stops_once_comfortable_braking_is_no_longer_possible() -> (
    None
):
    controller = _controller()
    controller.coordination_mode = "spatiotemporal_reservation"
    state = VehicleState(
        simulation_time=6.0,
        vehicle_id="icv",
        vehicle_type="ICV",
        movement_id="S_L",
        approach="S",
        turn="L",
        edge_id="incoming",
        lane_id="incoming_0",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=13.89,
        acceleration=0.0,
        waiting_time=0.0,
        time_loss=0.0,
        inside_target_junction=False,
        distance_to_stop_line=33.78,
    )
    grant = Grant(
        grant_id="grant",
        vehicle_id=state.vehicle_id,
        movement_id=state.movement_id,
        phase_id="reservation_timeline",
        issued_time=4.0,
        valid_from=4.0,
        valid_until=20.0,
        reserved_entry_time=10.0,
        reserved_exit_time=16.5,
    )
    transient_conflict = SafetyDecision(
        False,
        ("hdv_rule_conflict", "physical_hdv_conflict", "pet"),
        ("hdv",),
        ("S_L:E_S",),
        "SUMO_WAIT",
        ("unsafe_for_entry",),
    )

    assert not controller._reservation_approach_tracking_allowed(
        state=state,
        grant=grant,
        simulation_time=6.0,
        safety=transient_conflict,
        slot_open=False,
    )


def test_scheduled_approach_tracks_managed_icvs_without_granting_entry() -> None:
    controller = _controller()
    controller.coordination_mode = "spatiotemporal_reservation"
    state = VehicleState(
        simulation_time=6.0,
        vehicle_id="ego",
        vehicle_type="ICV",
        movement_id="S_L",
        approach="S",
        turn="L",
        edge_id="incoming_s",
        lane_id="incoming_s_0",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=13.89,
        acceleration=0.0,
        waiting_time=0.0,
        time_loss=0.0,
        inside_target_junction=False,
        distance_to_stop_line=50.0,
    )
    other = replace(
        state,
        vehicle_id="other",
        movement_id="E_S",
        approach="E",
        turn="S",
        edge_id=":82_1",
        lane_id=":82_1_0",
        speed=8.0,
        inside_target_junction=True,
        distance_to_stop_line=None,
    )
    grant = Grant(
        grant_id="grant_ego",
        vehicle_id=state.vehicle_id,
        movement_id=state.movement_id,
        phase_id="reservation_timeline",
        issued_time=4.0,
        valid_from=4.0,
        valid_until=20.0,
        reserved_entry_time=10.0,
        reserved_exit_time=16.5,
    )
    safety = SafetyDecision(
        False,
        ("physical_icv_conflict", "pet"),
        (other.vehicle_id,),
        ("S_L:E_S",),
        "SUMO_WAIT",
        ("unsafe_for_entry",),
    )
    controller.state_by_vehicle = {
        state.vehicle_id: state,
        other.vehicle_id: other,
    }
    controller.execution_right_vehicle_ids.add(other.vehicle_id)
    separated = SafetyContext(
        conflicting_vehicle_ids=(other.vehicle_id,),
        pet=2.2,
        ttc=3.0,
        exact_junction_foes_available=True,
    )

    assert controller._reservation_approach_tracking_allowed(
        state=state,
        grant=grant,
        simulation_time=6.0,
        safety=safety,
        slot_open=False,
        context=separated,
    )
    assert controller._reservation_approach_tracking_allowed(
        state=state,
        grant=grant,
        simulation_time=6.0,
        safety=safety,
        slot_open=False,
        context=replace(separated, pet=0.8),
    )
    controller.sumo_native_ungranted_vehicle_ids.add(other.vehicle_id)
    assert controller._reservation_approach_tracking_allowed(
        state=state,
        grant=grant,
        simulation_time=6.0,
        safety=safety,
        slot_open=False,
        context=separated,
    )
    assert not controller._reservation_approach_tracking_allowed(
        state=replace(state, distance_to_stop_line=0.4),
        grant=grant,
        simulation_time=6.0,
        safety=safety,
        slot_open=False,
        context=separated,
    )


def test_reservation_entry_requires_exact_current_gap_and_hdv_priority() -> None:
    controller = _controller()
    state = VehicleState(
        simulation_time=6.0,
        vehicle_id="icv",
        vehicle_type="ICV",
        movement_id="S_L",
        approach="S",
        turn="L",
        edge_id="incoming",
        lane_id="incoming_0",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=0.0,
        acceleration=0.0,
        waiting_time=0.0,
        time_loss=0.0,
        inside_target_junction=False,
        distance_to_stop_line=1.0,
    )
    grant = Grant(
        grant_id="grant",
        vehicle_id=state.vehicle_id,
        movement_id=state.movement_id,
        phase_id="reservation_timeline",
        issued_time=4.0,
        valid_from=4.0,
        valid_until=20.0,
        reserved_entry_time=6.0,
        reserved_exit_time=12.5,
    )
    request = controller._request_from_state(state, 6.0)
    allowed = SafetyDecision(True, (), (), (), None, ("safe",))
    exact = SafetyContext(
        downstream_available=True,
        exact_junction_foes_available=True,
        native_priority_open=True,
    )

    assert controller._reservation_entry_gap_is_verified(
        request=request,
        grant=grant,
        slot_open=True,
        context=exact,
        safety=allowed,
        simulation_time=6.0,
    )
    assert not controller._reservation_entry_gap_is_verified(
        request=request,
        grant=grant,
        slot_open=True,
        context=replace(exact, exact_junction_foes_available=False),
        safety=allowed,
        simulation_time=6.0,
    )
    assert controller._reservation_entry_gap_is_verified(
        request=request,
        grant=grant,
        slot_open=True,
        context=replace(exact, native_priority_open=False),
        safety=allowed,
        simulation_time=6.0,
    )

    hdv = replace(
        state,
        vehicle_id="hdv",
        vehicle_type="HDV",
        movement_id="E_S",
        approach="E",
        turn="S",
    )
    controller.state_by_vehicle[hdv.vehicle_id] = hdv
    hdv_context = replace(
        exact,
        conflicting_vehicle_ids=(hdv.vehicle_id,),
        native_priority_open=False,
    )
    assert not controller._reservation_entry_gap_is_verified(
        request=request,
        grant=grant,
        slot_open=True,
        context=hdv_context,
        safety=allowed,
        simulation_time=6.0,
    )


def test_authorized_native_arbitration_only_delegates_sumo_managed_checks() -> None:
    controller = _controller()
    controller.rule_config.setdefault("integration", {})[
        "sumo_native_priority_authority"
    ] = True
    state = VehicleState(
        simulation_time=6.0,
        vehicle_id="icv",
        vehicle_type="ICV",
        movement_id="S_L",
        approach="S",
        turn="L",
        edge_id="incoming",
        lane_id="incoming_0",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=0.0,
        acceleration=0.0,
        waiting_time=5.0,
        time_loss=5.0,
        inside_target_junction=False,
        distance_to_stop_line=1.0,
    )
    request = controller._request_from_state(state, 6.0)
    grant = Grant(
        grant_id="grant",
        vehicle_id=state.vehicle_id,
        movement_id=state.movement_id,
        phase_id="reservation_timeline",
        issued_time=0.0,
        valid_from=0.0,
        valid_until=20.0,
        reserved_entry_time=5.0,
        reserved_exit_time=11.5,
    )
    context = SafetyContext(
        exact_junction_foes_available=True,
        native_priority_open=False,
    )
    native_safety = SafetyDecision(
        False,
        ("hdv_rule_conflict", "physical_hdv_conflict", "pet"),
        ("hdv",),
        ("S_L:E_S",),
        "SUMO_WAIT",
        ("native_yield_required",),
    )

    assert controller._authorized_sumo_native_arbitration_allowed(
        request=request,
        grant=grant,
        context=context,
        safety=native_safety,
        slot_open=True,
    )

    assert not controller._authorized_sumo_native_arbitration_allowed(
        request=request,
        grant=grant,
        context=context,
        safety=replace(
            native_safety,
            failed_checks=("downstream_blocked",),
        ),
        slot_open=True,
    )
    assert not controller._authorized_sumo_native_arbitration_allowed(
        request=request,
        grant=grant,
        context=replace(
            context,
            physical_icv_conflict_vehicle_ids=("other_icv",),
        ),
        safety=replace(
            native_safety,
            failed_checks=("physical_icv_conflict", "pet"),
        ),
        slot_open=True,
    )
    assert not controller._authorized_sumo_native_arbitration_allowed(
        request=request,
        grant=grant,
        context=replace(
            context,
            physical_hdv_conflict_vehicle_ids=("hdv_inside",),
        ),
        safety=native_safety,
        slot_open=True,
    )

    assert controller._authorized_sumo_native_arbitration_allowed(
        request=request,
        grant=grant,
        context=replace(
            context,
            native_priority_open=True,
            downstream_available=True,
        ),
        safety=SafetyDecision(True, (), (), (), None, ("hard_gate_passed",)),
        slot_open=True,
    )
    committed = replace(
        state,
        vehicle_id="committed_icv",
        movement_id="E_L",
        approach="E",
    )
    controller.state_by_vehicle[committed.vehicle_id] = committed
    controller.execution_right_vehicle_ids.add(committed.vehicle_id)
    low_margin_context = replace(
        context,
        native_priority_open=True,
        downstream_available=True,
        conflicting_vehicle_ids=(committed.vehicle_id,),
        pet=1.94,
    )
    assert not controller._authorized_sumo_native_arbitration_allowed(
        request=request,
        grant=grant,
        context=replace(
            context,
            native_priority_open=True,
            downstream_available=True,
        ),
        immediate_context=low_margin_context,
        safety=SafetyDecision(True, (), (), (), None, ("hard_gate_passed",)),
        slot_open=True,
    )
    assert controller._authorized_sumo_native_arbitration_allowed(
        request=request,
        grant=grant,
        context=replace(
            context,
            native_priority_open=True,
            downstream_available=True,
        ),
        immediate_context=replace(low_margin_context, pet=2.0),
        safety=SafetyDecision(True, (), (), (), None, ("hard_gate_passed",)),
        slot_open=True,
    )
    assert controller._authorized_sumo_native_arbitration_allowed(
        request=request,
        grant=grant,
        context=replace(
            context,
            acceleration=-4.5,
            downstream_available=True,
        ),
        safety=SafetyDecision(True, (), (), (), None, ("hard_gate_passed",)),
        slot_open=True,
    )
    controller.proactive_native_approach_vehicle_ids.add(state.vehicle_id)
    assert not controller._authorized_sumo_native_arbitration_allowed(
        request=request,
        grant=grant,
        context=replace(
            context,
            acceleration=-4.5,
            downstream_available=True,
        ),
        safety=SafetyDecision(True, (), (), (), None, ("hard_gate_passed",)),
        slot_open=True,
    )
    controller.proactive_native_approach_vehicle_ids.clear()
    controller.previous_control_modes[state.vehicle_id] = ControlMode.DREAMER_ENTER
    assert not controller._authorized_sumo_native_arbitration_allowed(
        request=request,
        grant=grant,
        context=replace(
            context,
            acceleration=-4.5,
            downstream_available=True,
        ),
        safety=SafetyDecision(True, (), (), (), None, ("hard_gate_passed",)),
        slot_open=True,
    )
    assert not controller._authorized_sumo_native_arbitration_allowed(
        request=request,
        grant=grant,
        context=replace(
            context,
            native_priority_open=True,
            downstream_available=True,
        ),
        safety=SafetyDecision(True, (), (), (), None, ("hard_gate_passed",)),
        slot_open=True,
    )
    assert not controller._authorized_sumo_native_arbitration_allowed(
        request=request,
        grant=grant,
        context=replace(
            context,
            acceleration=-2.9,
            downstream_available=True,
        ),
        safety=SafetyDecision(True, (), (), (), None, ("hard_gate_passed",)),
        slot_open=True,
    )


def test_native_arbitration_uses_exact_hdv_gap_between_hard_and_comfort_floors() -> (
    None
):
    controller = _controller(rule_config_name="rule_baseline_reservation.yaml")
    icv = VehicleState(
        simulation_time=6.0,
        vehicle_id="icv",
        vehicle_type="ICV",
        movement_id="W_S",
        approach="W",
        turn="S",
        edge_id="incoming_w",
        lane_id="incoming_w_1",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=0.0,
        acceleration=0.0,
        waiting_time=4.0,
        time_loss=4.0,
        inside_target_junction=False,
        distance_to_stop_line=1.0,
    )
    hdv = replace(
        icv,
        vehicle_id="hdv_clearing",
        vehicle_type="HDV",
        movement_id="N_L",
        approach="N",
        turn="L",
        inside_target_junction=False,
        distance_to_stop_line=8.0,
        speed=10.0,
    )
    controller.state_by_vehicle = {icv.vehicle_id: icv, hdv.vehicle_id: hdv}
    request = controller._request_from_state(icv, 6.0)
    grant = Grant(
        grant_id="grant",
        vehicle_id=icv.vehicle_id,
        movement_id=icv.movement_id,
        phase_id="reservation_timeline",
        issued_time=0.0,
        valid_from=0.0,
        valid_until=20.0,
        reserved_entry_time=6.0,
        reserved_exit_time=12.5,
    )
    exact_gap = SafetyContext(
        conflicting_vehicle_ids=(hdv.vehicle_id,),
        hdv_conflict_vehicle_ids=(hdv.vehicle_id,),
        physical_hdv_conflict_vehicle_ids=(hdv.vehicle_id,),
        downstream_available=True,
        pet=2.3,
        ttc=3.0,
        native_priority_open=True,
        exact_junction_foes_available=True,
    )
    allowed = SafetyDecision(True, (), (hdv.vehicle_id,), (), None, ())

    assert not controller._authorized_sumo_native_arbitration_allowed(
        request=request,
        grant=grant,
        context=exact_gap,
        safety=allowed,
        slot_open=True,
    )
    assert not controller._robust_icv_gap_margin_satisfied(exact_gap)
    assert controller._authorized_sumo_native_arbitration_allowed(
        request=request,
        grant=grant,
        context=replace(exact_gap, pet=2.7),
        safety=allowed,
        slot_open=True,
    )
    assert not controller._authorized_sumo_native_arbitration_allowed(
        request=request,
        grant=grant,
        context=replace(
            exact_gap,
            pet=2.7,
            hdv_precedence_vehicle_ids=(hdv.vehicle_id,),
        ),
        safety=allowed,
        slot_open=True,
    )
    controller.state_by_vehicle[hdv.vehicle_id] = replace(
        hdv,
        inside_target_junction=True,
        distance_to_stop_line=None,
    )
    assert not controller._authorized_sumo_native_arbitration_allowed(
        request=request,
        grant=grant,
        context=replace(exact_gap, pet=2.7),
        safety=allowed,
        slot_open=True,
    )
    assert not controller._authorized_sumo_native_arbitration_allowed(
        request=request,
        grant=grant,
        context=replace(exact_gap, pet=1.49),
        safety=allowed,
        slot_open=True,
    )


def test_native_arbitration_handoff_restores_control_after_junction_entry() -> None:
    controller = _controller()
    state = VehicleState(
        simulation_time=6.0,
        vehicle_id="icv",
        vehicle_type="ICV",
        movement_id="S_L",
        approach="S",
        turn="L",
        edge_id="incoming",
        lane_id="incoming_0",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=5.0,
        acceleration=0.0,
        waiting_time=0.0,
        time_loss=0.0,
        inside_target_junction=False,
        distance_to_stop_line=1.0,
    )
    controller.sumo_native_arbitration_vehicle_ids.add(state.vehicle_id)

    assert not controller._sumo_native_arbitration_active(
        state=state,
        grant=None,
        simulation_time=6.0,
    )
    assert state.vehicle_id not in controller.sumo_native_arbitration_vehicle_ids

    controller.sumo_native_arbitration_vehicle_ids.add(state.vehicle_id)
    inside = replace(state, inside_target_junction=True)
    assert not controller._sumo_native_arbitration_active(
        state=inside,
        grant=None,
        simulation_time=6.0,
    )
    assert state.vehicle_id not in controller.sumo_native_arbitration_vehicle_ids
    assert state.vehicle_id in controller.execution_right_vehicle_ids
    assert state.vehicle_id in controller.crossing_authorized_vehicle_ids
    assert controller.sumo_native_junction_entry_handoff_count == 1


def test_native_arbitration_yields_to_new_stoppable_icv_conflict() -> None:
    controller = _controller()
    state = VehicleState(
        simulation_time=6.0,
        vehicle_id="icv_native_handoff",
        vehicle_type="ICV",
        movement_id="E_L",
        approach="E",
        turn="L",
        edge_id="incoming_e",
        lane_id="incoming_e_0",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=0.5,
        acceleration=0.0,
        waiting_time=1.0,
        time_loss=1.0,
        inside_target_junction=False,
        distance_to_stop_line=1.8,
    )
    controller.sumo_native_arbitration_vehicle_ids.add(state.vehicle_id)

    revoked = controller._revoke_stoppable_native_arbitration_for_icv_conflict(
        state=state,
        context=SafetyContext(
            physical_icv_conflict_vehicle_ids=("icv_crossing",),
        ),
    )

    assert revoked
    assert state.vehicle_id not in controller.sumo_native_arbitration_vehicle_ids
    assert controller.sumo_native_arbitration_icv_revoke_count == 1


def test_native_arbitration_keeps_sumo_authority_for_low_margin_hdv_gap() -> None:
    controller = _controller(rule_config_name="rule_baseline_reservation.yaml")
    state = VehicleState(
        simulation_time=6.0,
        vehicle_id="icv_native_handoff",
        vehicle_type="ICV",
        movement_id="E_S",
        approach="E",
        turn="S",
        edge_id="incoming_e",
        lane_id="incoming_e_1",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=0.5,
        acceleration=0.0,
        waiting_time=0.0,
        time_loss=0.0,
        inside_target_junction=False,
        distance_to_stop_line=1.8,
    )
    hdv = replace(
        state,
        vehicle_id="hdv_inside",
        vehicle_type="HDV",
        movement_id="N_L",
        approach="N",
        turn="L",
        inside_target_junction=True,
        distance_to_stop_line=None,
        speed=2.0,
    )
    controller.state_by_vehicle = {state.vehicle_id: state, hdv.vehicle_id: hdv}
    controller.sumo_native_arbitration_vehicle_ids.add(state.vehicle_id)

    revoked = controller._revoke_stoppable_native_arbitration_for_icv_conflict(
        state=state,
        context=SafetyContext(
            conflicting_vehicle_ids=(hdv.vehicle_id,),
            hdv_conflict_vehicle_ids=(hdv.vehicle_id,),
            physical_hdv_conflict_vehicle_ids=(hdv.vehicle_id,),
            exact_junction_foes_available=True,
            native_priority_open=True,
            pet=2.2,
        ),
    )

    assert not revoked
    assert state.vehicle_id in controller.sumo_native_arbitration_vehicle_ids
    assert controller.sumo_native_arbitration_icv_revoke_count == 0


def test_native_arbitration_keeps_unstoppable_icv_conflict_handoff() -> None:
    controller = _controller()
    state = VehicleState(
        simulation_time=6.0,
        vehicle_id="icv_committed_handoff",
        vehicle_type="ICV",
        movement_id="E_L",
        approach="E",
        turn="L",
        edge_id="incoming_e",
        lane_id="incoming_e_0",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=10.0,
        acceleration=0.0,
        waiting_time=0.0,
        time_loss=0.0,
        inside_target_junction=False,
        distance_to_stop_line=1.0,
    )
    controller.sumo_native_arbitration_vehicle_ids.add(state.vehicle_id)

    revoked = controller._revoke_stoppable_native_arbitration_for_icv_conflict(
        state=state,
        context=SafetyContext(
            physical_icv_conflict_vehicle_ids=("icv_crossing",),
        ),
    )

    assert not revoked
    assert state.vehicle_id in controller.sumo_native_arbitration_vehicle_ids


def test_authorized_native_arbitration_entry_does_not_become_ungranted_native() -> None:
    controller = _controller()
    controller.rule_config.setdefault("integration", {})[
        "ungranted_icv_sumo_native"
    ] = True
    state = VehicleState(
        simulation_time=6.0,
        vehicle_id="icv_authorized_native",
        vehicle_type="ICV",
        movement_id="S_L",
        approach="S",
        turn="L",
        edge_id=":82_0",
        lane_id=":82_0_0",
        lane_position=1.0,
        x=0.0,
        y=0.0,
        speed=5.0,
        acceleration=0.0,
        waiting_time=0.0,
        time_loss=0.0,
        inside_target_junction=True,
        distance_to_stop_line=None,
    )
    controller.previous_control_modes[state.vehicle_id] = ControlMode.SUMO_NATIVE
    controller.sumo_native_arbitration_vehicle_ids.add(state.vehicle_id)

    controller.observe(
        simulation_time=6.0,
        vehicle_states=[state],
        arrived=[],
        teleported=[],
        collided=[],
    )
    controller.decide_vehicles(6.0)

    row = controller.rows["control_modes"][-1]
    assert row["control_mode"] == "RULE_ENTER"
    assert row["transition_reason"] == "granted_enter_safety_passed"
    assert row["crossing_authorized"] is True
    assert row["sumo_native_arbitration"] is False
    assert state.vehicle_id in controller.execution_right_vehicle_ids
    assert state.vehicle_id not in controller.sumo_native_ungranted_vehicle_ids
    assert controller.sumo_native_ungranted_crossing_count == 0
    assert controller.sumo_native_junction_entry_handoff_count == 1


def test_native_arbitration_releases_grant_when_blocked_by_lane_leader() -> None:
    controller = _controller()
    state = VehicleState(
        simulation_time=10.0,
        vehicle_id="icv",
        vehicle_type="ICV",
        movement_id="N_L",
        approach="N",
        turn="L",
        edge_id="incoming",
        lane_id="incoming_0",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=0.0,
        acceleration=0.0,
        waiting_time=5.0,
        time_loss=5.0,
        inside_target_junction=False,
        distance_to_stop_line=7.5,
    )
    grant = Grant(
        grant_id="grant",
        vehicle_id=state.vehicle_id,
        movement_id=state.movement_id,
        phase_id="reservation_timeline",
        issued_time=0.0,
        valid_from=0.0,
        valid_until=100.0,
        reserved_entry_time=5.0,
        reserved_exit_time=11.5,
    )
    controller.state_by_vehicle[state.vehicle_id] = state
    controller.leader_info_by_vehicle[state.vehicle_id] = ("hdv_leader", 0.1)
    controller.sumo_native_arbitration_vehicle_ids.add(state.vehicle_id)
    request = controller._request_from_state(state, 10.0)

    controller._maintain_sumo_native_grant(
        state=state,
        grant=grant,
        simulation_time=10.0,
    )

    assert grant.valid_until == 10.0 + controller.timing.vehicle_decision_interval
    assert controller.sumo_native_leader_blocked_release_count == 1
    assert controller._grant_is_physically_displaceable(grant, 10.0)
    assert controller._reservation_request_has_close_leader(request)


def test_native_arbitration_does_not_treat_junction_foe_as_lane_leader() -> None:
    controller = _controller()
    state = VehicleState(
        simulation_time=10.0,
        vehicle_id="icv",
        vehicle_type="ICV",
        movement_id="N_L",
        approach="N",
        turn="L",
        edge_id="north_in",
        lane_id="north_in_0",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=0.0,
        acceleration=0.0,
        waiting_time=5.0,
        time_loss=5.0,
        inside_target_junction=False,
        distance_to_stop_line=0.1,
    )
    foe = replace(
        state,
        vehicle_id="hdv_foe",
        vehicle_type="HDV",
        movement_id="W_S",
        approach="W",
        turn="S",
        edge_id="west_in",
        lane_id="west_in_0",
    )
    controller.state_by_vehicle = {state.vehicle_id: state, foe.vehicle_id: foe}
    controller.leader_info_by_vehicle[state.vehicle_id] = (foe.vehicle_id, 0.1)

    assert controller._longitudinal_leader_info(state) == (None, None)
    assert not controller._sumo_native_leader_blocked(state)


def test_native_arbitration_retains_grant_after_safe_stopping_point() -> None:
    controller = _controller()
    state = VehicleState(
        simulation_time=10.0,
        vehicle_id="icv",
        vehicle_type="ICV",
        movement_id="W_L",
        approach="W",
        turn="L",
        edge_id="incoming",
        lane_id="incoming_0",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=4.46,
        acceleration=0.0,
        waiting_time=0.0,
        time_loss=0.0,
        inside_target_junction=False,
        distance_to_stop_line=2.98,
    )
    leader = replace(state, vehicle_id="leader", distance_to_stop_line=0.5)
    grant = Grant(
        grant_id="grant",
        vehicle_id=state.vehicle_id,
        movement_id=state.movement_id,
        phase_id="reservation_timeline",
        issued_time=0.0,
        valid_from=0.0,
        valid_until=10.2,
        reserved_entry_time=5.0,
        reserved_exit_time=11.5,
    )
    controller.state_by_vehicle = {
        state.vehicle_id: state,
        leader.vehicle_id: leader,
    }
    controller.leader_info_by_vehicle[state.vehicle_id] = (leader.vehicle_id, 5.5)

    controller._maintain_sumo_native_grant(
        state=state,
        grant=grant,
        simulation_time=10.0,
    )

    assert grant.valid_until == 13.0
    assert controller.sumo_native_leader_blocked_release_count == 0


def test_native_safe_handoff_requires_continuous_legal_open_window() -> None:
    controller = _controller()
    state = VehicleState(
        simulation_time=10.0,
        vehicle_id="icv",
        vehicle_type="ICV",
        movement_id="N_L",
        approach="N",
        turn="L",
        edge_id="north_in",
        lane_id="north_in_0",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=0.0,
        acceleration=0.0,
        waiting_time=5.0,
        time_loss=5.0,
        inside_target_junction=False,
        distance_to_stop_line=0.1,
    )
    grant = Grant(
        grant_id="grant",
        vehicle_id=state.vehicle_id,
        movement_id=state.movement_id,
        phase_id="reservation_timeline",
        issued_time=0.0,
        valid_from=0.0,
        valid_until=100.0,
        reserved_entry_time=5.0,
        reserved_exit_time=11.5,
    )
    allowed = SafetyDecision(True, (), (), (), None, ())
    open_context = SafetyContext(
        native_priority_open=True,
        exact_junction_foes_available=True,
    )
    closed_context = replace(open_context, native_priority_open=False)

    assert (
        controller._update_sumo_native_safe_open_duration(
            state=state,
            grant=grant,
            simulation_time=10.0,
            slot_open=True,
            safety=allowed,
            immediate_entry_safety=allowed,
            immediate_entry_context=open_context,
        )
        == 0.0
    )
    assert (
        round(
            controller._update_sumo_native_safe_open_duration(
                state=state,
                grant=grant,
                simulation_time=10.4,
                slot_open=True,
                safety=allowed,
                immediate_entry_safety=allowed,
                immediate_entry_context=open_context,
            ),
            6,
        )
        == 0.4
    )
    assert (
        controller._update_sumo_native_safe_open_duration(
            state=state,
            grant=grant,
            simulation_time=10.6,
            slot_open=True,
            safety=allowed,
            immediate_entry_safety=allowed,
            immediate_entry_context=closed_context,
        )
        == 0.0
    )


def test_decision_intervals_are_step_aligned() -> None:
    config = load_traffic_config(
        PROJECT_ROOT / "configs" / "experiments" / "rule_low_50_seed7.yaml",
        PROJECT_ROOT,
    )
    rule_config = load_rule_config(
        PROJECT_ROOT / "configs" / "rule_baseline.yaml", config
    )
    step = rule_config["timing"]["simulation_step"]

    for key in (
        "vehicle_decision_interval",
        "roadside_decision_interval",
        "minimum_phase_hold",
        "clearance_duration",
        "grant_validity_duration",
    ):
        ratio = rule_config["timing"][key] / step
        assert ratio == round(ratio)


def test_traffic_context_is_injected_into_rule_config() -> None:
    traffic = load_traffic_config(
        PROJECT_ROOT / "configs" / "experiments" / "rule_formal_low_50_seed7.yaml",
        PROJECT_ROOT,
    )
    rule_config = load_rule_config(
        PROJECT_ROOT / "configs" / "rule_baseline_reservation.yaml",
        traffic,
    )

    assert rule_config["scenario_context"] == {
        "icv_penetration": traffic.icv_penetration,
        "target_vehicles_per_hour": traffic.target_vehicles_per_hour,
        "traffic_level": traffic.traffic_level,
        "seed": traffic.seed,
    }


def test_minimum_phase_hold_respected() -> None:
    _ensure_debug()
    rows = _csv_rows(DEBUG_DIR / "phase_decisions.csv")
    rule_config = load_rule_config(PROJECT_ROOT / "configs" / "rule_baseline.yaml")
    minimum_hold = float(rule_config["timing"]["minimum_phase_hold"])
    last_phase = rows[0]["selected_phase_id"]
    last_change_time = float(rows[0]["simulation_time"])

    for row in rows[1:]:
        phase = row["selected_phase_id"]
        time = float(row["simulation_time"])
        if phase != last_phase:
            assert time - last_change_time >= minimum_hold
            last_phase = phase
            last_change_time = time


def test_clearance_blocks_new_conflicting_grants() -> None:
    _ensure_debug()
    rows = _csv_rows(DEBUG_DIR / "phase_decisions.csv")

    assert any(row["selected_phase_id"] == "phase_clearance" for row in rows)
    assert all(
        int(row["grant_count"]) == 0
        for row in rows
        if row["selected_phase_id"] == "phase_clearance"
    )


def test_clearance_still_advances_shadow_roadside_clock() -> None:
    class Runtime:
        def __init__(self):
            self.calls = []

        def reset(self):
            self.calls.clear()

        def select_roadside(self, context):
            self.calls.append(context)
            return RuntimeRoadsideDecision(
                "phase_clearance", {}, "m7_5_rule_controller", None
            )

    runtime = Runtime()
    controller = _controller(hierarchical_runtime=runtime)
    controller.roadside.clearance_until = 5.0
    controller.decide_roadside(1.0)

    assert len(runtime.calls) == 1
    assert runtime.calls[0].clearance_required is True
    assert controller.roadside.current_phase_id == "phase_clearance"


def test_nonconflicting_phase_transition_does_not_require_clearance() -> None:
    controller = _controller()
    single = next(
        phase["phase_id"]
        for phase in controller.phase_library["phases"]
        if set(phase["movement_ids"]) == {"E_S"}
    )
    parallel = next(
        phase["phase_id"]
        for phase in controller.phase_library["phases"]
        if set(phase["movement_ids"]) == {"E_S", "W_S"}
    )

    assert not controller._phase_transition_requires_clearance(single, parallel)


def test_conflicting_phase_transition_requires_clearance() -> None:
    controller = _controller()
    phase_ids = [
        phase["phase_id"]
        for phase in controller.phase_library["phases"]
        if phase["phase_id"] != "phase_clearance"
    ]
    conflicting_pair = next(
        (left, right)
        for left in phase_ids
        for right in phase_ids
        if left != right
        and controller._phase_transition_requires_clearance(left, right)
    )

    assert controller._phase_transition_requires_clearance(*conflicting_pair)


def test_single_debug_episode_completes() -> None:
    summary = _debug_summary()

    assert summary["generated_vehicle_count"] == 46
    assert summary["departed_vehicle_count"] == 46
    assert summary["arrived_vehicle_count"] == 46
    assert summary["actual_backend"] == "libsumo"
    assert summary["backend_fallback_used"] is False


def test_all_hard_constraint_counts_zero() -> None:
    summary = _debug_summary()

    assert all(value == 0 for value in summary["hard_counters"].values())


def test_no_hdv_grants_in_integrated_run() -> None:
    _ensure_debug()
    control_rows = _csv_rows(DEBUG_DIR / "control_modes.csv")
    icv_with_grants = {
        row["vehicle_id"] for row in control_rows if row["vehicle_type"] == "ICV"
    }
    grant_rows = _csv_rows(DEBUG_DIR / "grant_log.csv")

    assert grant_rows
    assert all(row["vehicle_id"] in icv_with_grants for row in grant_rows)


def test_wait_vehicle_never_calls_motion_proxy() -> None:
    summary = _debug_summary()

    assert summary["wait_vehicle_motion_proxy_call_count"] == 0
    assert summary["wait_motion_action_leakage_count"] == 0


def test_inside_vehicle_keeps_execution_right() -> None:
    _ensure_debug()
    rows = _csv_rows(DEBUG_DIR / "control_modes.csv")
    inside_after_enter = [
        row
        for row in rows
        if row["inside_conflict_zone"] == "True"
        and row["previous_control_mode"] == "RULE_ENTER"
    ]

    assert inside_after_enter
    assert all(row["control_mode"] == "RULE_ENTER" for row in inside_after_enter)


def test_sumo_priority_foes_only_include_vehicles_ego_must_yield_to() -> None:
    class VehicleAPI:
        @staticmethod
        def getJunctionFoes(vehicle_id, distance):
            assert vehicle_id == "icv"
            assert distance == 60.0
            return (
                ("priority_hdv", 1, 2, 3, 4, "a", "b", True, False),
                ("yielding_hdv", 1, 2, 3, 4, "a", "b", False, True),
            )

    class Libsumo:
        vehicle = VehicleAPI()

    assert _sumo_priority_foe_ids(Libsumo(), "icv", 60.0) == frozenset({"priority_hdv"})
    assert set(_sumo_junction_foe_records(Libsumo(), "icv", 60.0) or ()) == {
        "priority_hdv",
        "yielding_hdv",
    }


def test_stopped_yielding_hdv_is_omitted_but_moving_hdv_is_previewed() -> None:
    class VehicleAPI:
        @staticmethod
        def getJunctionFoes(vehicle_id, _distance):
            assert vehicle_id == "icv"
            return (("hdv", 4.0, 8.0, 12.0, 20.0, "ego", "foe", False, True),)

    class Libsumo:
        vehicle = VehicleAPI()

    controller = _controller()
    icv = VehicleState(
        simulation_time=0.0,
        vehicle_id="icv",
        vehicle_type="ICV",
        movement_id="E_S",
        approach="E",
        turn="S",
        edge_id="incoming",
        lane_id="incoming_0",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=0.0,
        acceleration=0.0,
        waiting_time=1.0,
        time_loss=1.0,
        inside_target_junction=False,
        distance_to_stop_line=2.0,
    )
    yielding_hdv = replace(
        icv,
        vehicle_id="hdv",
        vehicle_type="HDV",
        movement_id="N_L",
        approach="N",
        turn="L",
        speed=0.0,
        distance_to_stop_line=5.0,
    )
    controller.state_by_vehicle = {icv.vehicle_id: icv, "hdv": yielding_hdv}

    stopped_context = controller._safety_context_for(
        icv, libsumo=Libsumo(), simulation_time=0.0
    )
    controller.state_by_vehicle["hdv"] = replace(
        yielding_hdv, speed=13.0, distance_to_stop_line=10.0
    )
    unavoidable_context = controller._safety_context_for(
        icv, libsumo=Libsumo(), simulation_time=0.0
    )

    assert "hdv" not in stopped_context.conflicting_vehicle_ids
    assert "hdv" in unavoidable_context.conflicting_vehicle_ids


def test_outgoing_hdv_is_not_retained_as_a_conflict_foe() -> None:
    class VehicleAPI:
        @staticmethod
        def getJunctionFoes(_vehicle_id, _distance):
            return ()

    class Libsumo:
        vehicle = VehicleAPI()

    controller = _controller()
    icv = VehicleState(
        simulation_time=0.0,
        vehicle_id="icv",
        vehicle_type="ICV",
        movement_id="N_S",
        approach="N",
        turn="S",
        edge_id="-30",
        lane_id="-30_1",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=0.0,
        acceleration=0.0,
        waiting_time=0.0,
        time_loss=0.0,
        inside_target_junction=False,
        distance_to_stop_line=1.0,
    )
    outgoing_hdv = replace(
        icv,
        vehicle_id="hdv",
        vehicle_type="HDV",
        movement_id="W_L",
        approach="W",
        turn="L",
        edge_id="30",
        lane_id="30_1",
        speed=10.0,
        distance_to_stop_line=None,
    )
    controller.state_by_vehicle = {"icv": icv, "hdv": outgoing_hdv}

    context = controller._safety_context_for(
        icv, libsumo=Libsumo(), simulation_time=0.0
    )

    assert context.conflicting_vehicle_ids == ()
    assert context.pet is None


def test_fast_hdv_is_previewed_before_sumo_reports_an_exact_foe() -> None:
    class VehicleAPI:
        @staticmethod
        def getJunctionFoes(vehicle_id, distance):
            assert vehicle_id == "icv"
            assert distance == 98.0
            return (
                (
                    "hdv_preview",
                    18.0,
                    72.9,
                    42.0,
                    96.0,
                    "ego_lane",
                    "foe_lane",
                    True,
                    False,
                ),
            )

        @staticmethod
        def getNextLinks(_vehicle_id):
            return (("next_lane", True, True, True),)

    class Libsumo:
        vehicle = VehicleAPI()

    controller = _controller(rule_config_name="rule_baseline_reservation.yaml")
    icv = VehicleState(
        simulation_time=0.0,
        vehicle_id="icv",
        vehicle_type="ICV",
        movement_id="N_L",
        approach="N",
        turn="L",
        edge_id="incoming_n",
        lane_id="incoming_n_0",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=0.0,
        acceleration=0.0,
        waiting_time=1.0,
        time_loss=1.0,
        inside_target_junction=False,
        distance_to_stop_line=0.1,
    )
    approaching_hdv = replace(
        icv,
        vehicle_id="hdv_preview",
        vehicle_type="HDV",
        movement_id="E_S",
        approach="E",
        turn="S",
        speed=13.6,
        distance_to_stop_line=72.9,
    )
    controller.state_by_vehicle = {
        icv.vehicle_id: icv,
        approaching_hdv.vehicle_id: approaching_hdv,
    }

    context = controller._safety_context_for(
        icv,
        libsumo=Libsumo(),
        simulation_time=0.0,
        immediate_entry_prediction=True,
    )

    assert approaching_hdv.vehicle_id in context.conflicting_vehicle_ids
    assert context.pet is not None
    assert context.pet < controller.rule_config["safety"]["minimum_pet"]
    safety = controller.safety_gate.evaluate(
        request=controller._request_from_state(icv, 0.0),
        grant=None,
        simulation_time=0.0,
        context=context,
    )
    assert not safety.allowed
    assert "pet" in safety.failed_checks

    assert _hard_hdv_safety_preview_distance(icv, controller.rule_config) == 80.0
    assert (
        _hard_hdv_safety_preview_distance(
            replace(icv, turn="S", movement_id="N_S"), controller.rule_config
        )
        == 60.0
    )
    assert (
        _hard_hdv_safety_preview_distance(
            replace(icv, speed=2.1), controller.rule_config
        )
        == 60.0
    )


def test_distant_hdv_that_must_yield_does_not_close_left_turn_startup() -> None:
    class VehicleAPI:
        @staticmethod
        def getJunctionFoes(_vehicle_id, distance):
            assert distance == 98.0
            return (
                (
                    "hdv_yielding",
                    18.0,
                    72.9,
                    42.0,
                    96.0,
                    "ego_lane",
                    "foe_lane",
                    False,
                    True,
                ),
            )

        @staticmethod
        def getNextLinks(_vehicle_id):
            return (("next_lane", True, True, True),)

    class Libsumo:
        vehicle = VehicleAPI()

    controller = _controller(rule_config_name="rule_baseline_reservation.yaml")
    icv = VehicleState(
        simulation_time=0.0,
        vehicle_id="icv",
        vehicle_type="ICV",
        movement_id="N_L",
        approach="N",
        turn="L",
        edge_id="incoming_n",
        lane_id="incoming_n_0",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=0.0,
        acceleration=0.0,
        waiting_time=1.0,
        time_loss=1.0,
        inside_target_junction=False,
        distance_to_stop_line=0.1,
    )
    yielding_hdv = replace(
        icv,
        vehicle_id="hdv_yielding",
        vehicle_type="HDV",
        movement_id="S_S",
        approach="S",
        turn="S",
        speed=13.6,
        distance_to_stop_line=72.9,
    )
    controller.state_by_vehicle = {
        icv.vehicle_id: icv,
        yielding_hdv.vehicle_id: yielding_hdv,
    }

    context = controller._safety_context_for(
        icv,
        libsumo=Libsumo(),
        simulation_time=0.0,
        immediate_entry_prediction=True,
    )

    assert yielding_hdv.vehicle_id not in context.conflicting_vehicle_ids
    assert context.pet is None


def test_junction_foe_occupancy_uses_exact_sumo_conflict_distances() -> None:
    config = load_rule_config(
        PROJECT_ROOT / "configs" / "rule_baseline_reservation.yaml"
    )
    hdv = VehicleState(
        simulation_time=0.0,
        vehicle_id="hdv",
        vehicle_type="HDV",
        movement_id="N_S",
        approach="N",
        turn="S",
        edge_id="incoming",
        lane_id="incoming_0",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=10.0,
        acceleration=0.0,
        waiting_time=0.0,
        time_loss=0.0,
        inside_target_junction=False,
        distance_to_stop_line=40.0,
    )
    foe = ("hdv", 4.0, 10.0, 14.0, 30.0, "ego", "foe", True, False)

    occupancy = _junction_foe_conflict_occupancy(foe, hdv, config)
    inside_occupancy = _junction_foe_conflict_occupancy(
        foe,
        replace(hdv, inside_target_junction=True),
        config,
    )

    assert 0.9 < occupancy.entry_time < 1.0
    assert 2.5 < occupancy.exit_time < 2.6
    assert inside_occupancy == occupancy


def test_hdv_foe_occupancy_encloses_next_tick_braking_reprediction() -> None:
    config = load_rule_config(
        PROJECT_ROOT / "configs" / "rule_baseline_reservation.yaml"
    )
    hdv = VehicleState(
        simulation_time=0.0,
        vehicle_id="hdv",
        vehicle_type="HDV",
        movement_id="N_S",
        approach="N",
        turn="S",
        edge_id="incoming",
        lane_id="incoming_0",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=10.0,
        acceleration=0.0,
        waiting_time=0.0,
        time_loss=0.0,
        inside_target_junction=False,
        distance_to_stop_line=40.0,
    )
    foe = ("hdv", 4.0, 10.0, 14.0, 30.0, "ego", "foe", True, False)
    horizon = 0.2
    deceleration = float(config["integration"]["hdv_comfortable_deceleration"])
    travelled = hdv.speed * horizon - 0.5 * deceleration * horizon**2
    next_speed = hdv.speed - deceleration * horizon
    next_foe = (
        "hdv",
        4.0,
        10.0 - travelled,
        14.0,
        30.0 - travelled,
        "ego",
        "foe",
        True,
        False,
    )

    envelope = _junction_foe_conflict_occupancy(
        foe,
        hdv,
        config,
        revalidation_horizon_seconds=horizon,
    )
    next_prediction = _junction_foe_conflict_occupancy(
        next_foe,
        replace(hdv, simulation_time=horizon, speed=next_speed),
        config,
    )
    nominal = _junction_foe_conflict_occupancy(foe, hdv, config)

    assert envelope.entry_time == pytest.approx(nominal.entry_time)
    assert envelope.exit_time >= horizon + next_prediction.exit_time - 1.0e-9
    assert envelope.exit_time > nominal.exit_time


def test_exact_foe_occupancy_rejects_nonlocal_or_unbounded_interval() -> None:
    config = load_rule_config(
        PROJECT_ROOT / "configs" / "rule_baseline_reservation.yaml"
    )

    assert _exact_conflict_occupancy_is_plausible(ConflictOccupancy(1.0, 3.0), config)
    assert not _exact_conflict_occupancy_is_plausible(
        ConflictOccupancy(1.0, 181.0), config
    )
    assert not _exact_conflict_occupancy_is_plausible(
        ConflictOccupancy(180.0, 181.0), config
    )


def test_stopped_hdv_prediction_uses_configured_acceleration_not_creep_speed() -> None:
    config = load_rule_config(
        PROJECT_ROOT / "configs" / "rule_baseline_reservation.yaml"
    )
    hdv = VehicleState(
        simulation_time=0.0,
        vehicle_id="stopped_hdv",
        vehicle_type="HDV",
        movement_id="S_S",
        approach="S",
        turn="S",
        edge_id="incoming_s",
        lane_id="incoming_s_1",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=0.0,
        acceleration=0.0,
        waiting_time=20.0,
        time_loss=20.0,
        inside_target_junction=False,
        distance_to_stop_line=0.1,
    )

    occupancy = _predicted_conflict_occupancy(hdv, config)

    assert 4.0 < occupancy.entry_time < 6.0
    assert occupancy.entry_time < occupancy.exit_time < 8.0
    assert occupancy.exit_time - occupancy.entry_time < float(
        config["coordination"]["traversal_seconds"]
    )


def test_fixed_inside_icv_occupancy_protects_remaining_exact_conflict_point() -> None:
    class VehicleAPI:
        @staticmethod
        def getJunctionFoes(vehicle_id, _distance):
            assert vehicle_id == "ego"
            return (
                (
                    "inside",
                    30.0,
                    12.0,
                    35.0,
                    18.0,
                    "ego_lane",
                    "foe_lane",
                    False,
                    False,
                ),
            )

    class Libsumo:
        vehicle = VehicleAPI()

    controller = _controller()
    ego = VehicleState(
        simulation_time=0.0,
        vehicle_id="ego",
        vehicle_type="ICV",
        movement_id="N_L",
        approach="N",
        turn="L",
        edge_id="incoming_n",
        lane_id="incoming_n_0",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=0.0,
        acceleration=0.0,
        waiting_time=0.0,
        time_loss=0.0,
        inside_target_junction=False,
        distance_to_stop_line=2.0,
    )
    inside = replace(
        ego,
        vehicle_id="inside",
        movement_id="E_S",
        approach="E",
        turn="S",
        edge_id=":junction",
        lane_id=":junction_0",
        speed=6.0,
        inside_target_junction=True,
        distance_to_stop_line=None,
    )
    controller.state_by_vehicle = {ego.vehicle_id: ego, inside.vehicle_id: inside}
    request = controller._request_from_state(ego, 0.0)

    fixed = controller._fixed_reservation_occupancies(
        0.0,
        libsumo=Libsumo(),
        requests=[request],
    )

    assert len(fixed) == 1
    assert fixed[0].vehicle_id == inside.vehicle_id
    assert fixed[0].source == "icv_inside_intersection"
    assert fixed[0].occupancy_is_conflict_interval
    assert fixed[0].entry_time > 1.0
    assert fixed[0].exit_time > fixed[0].entry_time


def test_inside_hdv_fallback_uses_actual_lane_conflict_progress() -> None:
    class VehicleAPI:
        @staticmethod
        def getJunctionFoes(vehicle_id, _distance):
            assert vehicle_id == "ego"
            return ()

        @staticmethod
        def getLength(vehicle_id):
            assert vehicle_id == "inside_hdv"
            return 5.0

    class LaneAPI:
        @staticmethod
        def getLength(_lane_id):
            return 40.0

    class Libsumo:
        vehicle = VehicleAPI()
        lane = LaneAPI()

    controller = _controller(rule_config_name="rule_baseline_reservation.yaml")
    ego = VehicleState(
        simulation_time=270.8,
        vehicle_id="ego",
        vehicle_type="ICV",
        movement_id="S_S",
        approach="S",
        turn="S",
        edge_id="-54",
        lane_id="-54_1",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=0.0,
        acceleration=0.0,
        waiting_time=0.0,
        time_loss=0.0,
        inside_target_junction=False,
        distance_to_stop_line=0.13,
    )
    inside_hdv = replace(
        ego,
        vehicle_id="inside_hdv",
        vehicle_type="HDV",
        movement_id="N_L",
        approach="N",
        turn="L",
        edge_id=":82_15",
        lane_id=":82_15_0",
        lane_position=0.244,
        speed=0.93,
        acceleration=1.5,
        inside_target_junction=True,
        distance_to_stop_line=None,
    )
    controller.state_by_vehicle = {
        ego.vehicle_id: ego,
        inside_hdv.vehicle_id: inside_hdv,
    }

    fixed = controller._fixed_reservation_occupancies(
        270.8,
        libsumo=Libsumo(),
        requests=[controller._request_from_state(ego, 270.8)],
    )

    assert len(fixed) == 1
    assert fixed[0].vehicle_id == inside_hdv.vehicle_id
    assert fixed[0].source == "sumo_native_hdv"
    assert fixed[0].entry_time > 275.0
    assert fixed[0].exit_time > fixed[0].entry_time
    assert not fixed[0].blocks_until_vehicle_clears


def test_inside_hdv_fallback_drops_cleared_lane_pair() -> None:
    class VehicleAPI:
        @staticmethod
        def getJunctionFoes(vehicle_id, _distance):
            assert vehicle_id == "ego"
            return ()

        @staticmethod
        def getLength(vehicle_id):
            assert vehicle_id == "inside_hdv"
            return 5.0

    class LaneAPI:
        @staticmethod
        def getLength(_lane_id):
            return 40.0

    class Libsumo:
        vehicle = VehicleAPI()
        lane = LaneAPI()

    controller = _controller(rule_config_name="rule_baseline_reservation.yaml")
    ego = VehicleState(
        simulation_time=275.8,
        vehicle_id="ego",
        vehicle_type="ICV",
        movement_id="S_S",
        approach="S",
        turn="S",
        edge_id="-54",
        lane_id="-54_1",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=0.0,
        acceleration=0.0,
        waiting_time=0.0,
        time_loss=0.0,
        inside_target_junction=False,
        distance_to_stop_line=0.13,
    )
    inside_hdv = replace(
        ego,
        vehicle_id="inside_hdv",
        vehicle_type="HDV",
        movement_id="N_L",
        approach="N",
        turn="L",
        edge_id=":82_15",
        lane_id=":82_15_0",
        lane_position=31.0,
        speed=9.0,
        acceleration=0.0,
        inside_target_junction=True,
        distance_to_stop_line=None,
    )
    controller.state_by_vehicle = {
        ego.vehicle_id: ego,
        inside_hdv.vehicle_id: inside_hdv,
    }

    fixed = controller._fixed_reservation_occupancies(
        275.8,
        libsumo=Libsumo(),
        requests=[controller._request_from_state(ego, 275.8)],
    )

    assert fixed == []


def test_exact_foe_pet_does_not_release_uncleared_inside_icv() -> None:
    class VehicleAPI:
        @staticmethod
        def getJunctionFoes(vehicle_id, _distance):
            assert vehicle_id == "ego"
            return (
                (
                    "inside",
                    30.0,
                    0.0,
                    40.0,
                    4.0,
                    "ego_lane",
                    "foe_lane",
                    False,
                    False,
                ),
            )

    class Libsumo:
        vehicle = VehicleAPI()

    controller = _controller()
    controller.rule_config.setdefault("integration", {})[
        "predictive_conflict_zone_release"
    ] = True
    controller.rule_config.setdefault("coordination", {}).update(
        {
            "conflict_entry_distance_m": 18.0,
            "conflict_exit_distance_m": 42.0,
            "conflict_occupancy_seconds": 1.5,
        }
    )
    controller.safety_gate.config = replace(
        controller.safety_gate.config,
        occupancy_requires_predicted_overlap=True,
    )
    ego = VehicleState(
        simulation_time=0.0,
        vehicle_id="ego",
        vehicle_type="ICV",
        movement_id="N_L",
        approach="N",
        turn="L",
        edge_id="incoming_n",
        lane_id="incoming_n_0",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=0.0,
        acceleration=0.0,
        waiting_time=1.0,
        time_loss=1.0,
        inside_target_junction=False,
        distance_to_stop_line=2.0,
    )
    inside = replace(
        ego,
        vehicle_id="inside",
        movement_id="E_S",
        approach="E",
        turn="S",
        edge_id=":82_1",
        lane_id=":82_1_0",
        x=100.0,
        y=100.0,
        speed=10.0,
        inside_target_junction=True,
        distance_to_stop_line=None,
    )
    controller.state_by_vehicle = {ego.vehicle_id: ego, inside.vehicle_id: inside}
    context = controller._safety_context_for(
        ego,
        libsumo=Libsumo(),
        simulation_time=0.0,
        immediate_entry_prediction=True,
    )
    request = controller._request_from_state(ego, 0.0)
    grant = Grant(
        grant_id="probe",
        vehicle_id=ego.vehicle_id,
        movement_id=ego.movement_id,
        phase_id="reservation_timeline",
        issued_time=0.0,
        valid_from=0.0,
        valid_until=10.0,
    )

    decision = controller.safety_gate.evaluate(
        request=request,
        grant=grant,
        simulation_time=0.0,
        context=context,
    )

    assert context.pet is not None
    assert context.pet >= controller.safety_gate.config.minimum_pet
    assert context.physical_icv_conflict_vehicle_ids == ("inside",)
    assert not decision.allowed


def test_exact_foe_pet_does_not_release_inside_icv_before_observed_clearance() -> None:
    class VehicleAPI:
        @staticmethod
        def getJunctionFoes(vehicle_id, _distance):
            assert vehicle_id == "ego"
            return (
                (
                    "inside",
                    0.0,
                    60.0,
                    2.0,
                    70.0,
                    "ego_lane",
                    "foe_lane",
                    False,
                    False,
                ),
            )

    class Libsumo:
        vehicle = VehicleAPI()

    controller = _controller()
    controller.rule_config.setdefault("integration", {})[
        "predictive_conflict_zone_release"
    ] = True
    controller.rule_config.setdefault("coordination", {})[
        "safe_gap_minimum_pet_seconds"
    ] = 2.0
    controller.safety_gate.config = replace(
        controller.safety_gate.config,
        occupancy_requires_predicted_overlap=True,
    )
    ego = VehicleState(
        simulation_time=0.0,
        vehicle_id="ego",
        vehicle_type="ICV",
        movement_id="N_L",
        approach="N",
        turn="L",
        edge_id="incoming_n",
        lane_id="incoming_n_0",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=0.0,
        acceleration=0.0,
        waiting_time=1.0,
        time_loss=1.0,
        inside_target_junction=False,
        distance_to_stop_line=1.0,
    )
    inside = replace(
        ego,
        vehicle_id="inside",
        movement_id="E_S",
        approach="E",
        turn="S",
        edge_id=":82_1",
        lane_id=":82_1_0",
        x=100.0,
        speed=10.0,
        inside_target_junction=True,
        distance_to_stop_line=None,
    )
    grant = Grant(
        grant_id="grant_ego",
        vehicle_id=ego.vehicle_id,
        movement_id=ego.movement_id,
        phase_id="reservation_timeline",
        issued_time=0.0,
        valid_from=0.0,
        valid_until=10.0,
        reserved_entry_time=0.0,
        reserved_exit_time=6.5,
    )
    controller.state_by_vehicle = {ego.vehicle_id: ego, inside.vehicle_id: inside}
    controller.execution_right_vehicle_ids.add(inside.vehicle_id)
    controller.grant_manager.grants[grant.grant_id] = grant

    context = controller._safety_context_for(
        ego,
        libsumo=Libsumo(),
        simulation_time=0.0,
        immediate_entry_prediction=True,
    )
    decision = controller.safety_gate.evaluate(
        request=controller._request_from_state(ego, 0.0),
        grant=grant,
        simulation_time=0.0,
        context=context,
    )

    assert context.pet is not None and context.pet >= 2.0
    assert context.physical_icv_conflict_vehicle_ids == ("inside",)
    assert not decision.allowed


def test_startup_entry_latch_uses_hard_pet_floor_without_relaxing_new_entry() -> None:
    class VehicleAPI:
        @staticmethod
        def getJunctionFoes(vehicle_id, _distance):
            assert vehicle_id == "ego"
            return (
                (
                    "inside",
                    0.0,
                    32.0,
                    0.0,
                    34.0,
                    "ego_lane",
                    "foe_lane",
                    False,
                    False,
                ),
            )

    class Libsumo:
        vehicle = VehicleAPI()

    controller = _controller()
    controller.rule_config.setdefault("integration", {})[
        "predictive_conflict_zone_release"
    ] = True
    controller.rule_config.setdefault("coordination", {})[
        "safe_gap_minimum_pet_seconds"
    ] = 2.0
    controller.safety_gate.config = replace(
        controller.safety_gate.config,
        minimum_pet=1.5,
        occupancy_requires_predicted_overlap=True,
    )
    ego = VehicleState(
        simulation_time=0.0,
        vehicle_id="ego",
        vehicle_type="ICV",
        movement_id="N_L",
        approach="N",
        turn="L",
        edge_id="incoming_n",
        lane_id="incoming_n_0",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=0.0,
        acceleration=0.0,
        waiting_time=1.0,
        time_loss=1.0,
        inside_target_junction=False,
        distance_to_stop_line=1.0,
    )
    inside = replace(
        ego,
        vehicle_id="inside",
        movement_id="E_S",
        approach="E",
        turn="S",
        edge_id=":82_1",
        lane_id=":82_1_0",
        x=100.0,
        speed=10.0,
        inside_target_junction=True,
        distance_to_stop_line=None,
    )
    grant = Grant(
        grant_id="grant_ego",
        vehicle_id=ego.vehicle_id,
        movement_id=ego.movement_id,
        phase_id="reservation_timeline",
        issued_time=0.0,
        valid_from=0.0,
        valid_until=10.0,
        reserved_entry_time=0.0,
        reserved_exit_time=6.5,
    )
    controller.state_by_vehicle = {ego.vehicle_id: ego, inside.vehicle_id: inside}
    controller.execution_right_vehicle_ids.add(inside.vehicle_id)
    controller.grant_manager.grants[grant.grant_id] = grant

    fresh_context = controller._safety_context_for(
        ego,
        libsumo=Libsumo(),
        simulation_time=0.0,
        immediate_entry_prediction=True,
    )
    controller.reservation_entry_right_until[ego.vehicle_id] = 1.2
    latched_context = controller._safety_context_for(
        ego,
        libsumo=Libsumo(),
        simulation_time=0.0,
        immediate_entry_prediction=True,
    )
    decision = controller.safety_gate.evaluate(
        request=controller._request_from_state(ego, 0.0),
        grant=grant,
        simulation_time=0.0,
        context=latched_context,
    )

    assert fresh_context.pet is not None
    assert 1.5 <= fresh_context.pet < 2.0
    assert fresh_context.physical_icv_conflict_vehicle_ids == ("inside",)
    assert latched_context.physical_icv_conflict_vehicle_ids == ()
    assert decision.allowed


def test_absent_exact_foe_uses_realtime_mapped_conflict_point_pet() -> None:
    class VehicleAPI:
        @staticmethod
        def getJunctionFoes(vehicle_id, _distance):
            assert vehicle_id == "ego"
            return ()

        @staticmethod
        def getLength(_vehicle_id):
            return 5.0

    class LaneAPI:
        @staticmethod
        def getLength(_lane_id):
            return 60.0

    class Libsumo:
        vehicle = VehicleAPI()
        lane = LaneAPI()

    controller = _controller()
    controller.rule_config.setdefault("integration", {})[
        "predictive_conflict_zone_release"
    ] = True
    controller.rule_config.setdefault("coordination", {})[
        "safe_gap_minimum_pet_seconds"
    ] = 2.0
    controller.safety_gate.config = replace(
        controller.safety_gate.config,
        occupancy_requires_predicted_overlap=True,
    )
    ego = VehicleState(
        simulation_time=0.0,
        vehicle_id="ego",
        vehicle_type="ICV",
        movement_id="E_S",
        approach="E",
        turn="S",
        edge_id="-66",
        lane_id="-66_1",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=6.0,
        acceleration=0.0,
        waiting_time=0.0,
        time_loss=0.0,
        inside_target_junction=False,
        distance_to_stop_line=2.0,
    )
    other = replace(
        ego,
        vehicle_id="other",
        movement_id="N_R",
        approach="N",
        turn="R",
        edge_id="23",
        lane_id="23_0",
        lane_position=5.0,
        x=100.0,
        y=100.0,
        speed=10.0,
        inside_target_junction=False,
        distance_to_stop_line=None,
    )
    ego_grant = Grant(
        "ego_grant",
        ego.vehicle_id,
        ego.movement_id,
        "reservation_timeline",
        0.0,
        0.0,
        20.0,
        reserved_entry_time=0.0,
        reserved_exit_time=6.5,
        reserved_lane_id="-66_1",
    )
    other_grant = Grant(
        "other_grant",
        other.vehicle_id,
        other.movement_id,
        "reservation_timeline",
        0.0,
        0.0,
        20.0,
        grant_status="CONSUMED",
        consumed_time=0.0,
        reserved_entry_time=-6.5,
        reserved_exit_time=0.0,
        reserved_lane_id="-30_0",
    )
    controller.state_by_vehicle = {ego.vehicle_id: ego, other.vehicle_id: other}
    controller.execution_right_vehicle_ids.add(other.vehicle_id)
    controller.grant_manager.grants = {
        ego_grant.grant_id: ego_grant,
        other_grant.grant_id: other_grant,
    }

    context = controller._safety_context_for(
        ego,
        libsumo=Libsumo(),
        simulation_time=0.0,
        immediate_entry_prediction=True,
    )

    assert context.pet is not None and context.pet >= 2.0
    assert context.physical_icv_conflict_vehicle_ids == ()


def test_absent_exact_foe_releases_explicit_nonconflicting_lane_pair() -> None:
    class VehicleAPI:
        @staticmethod
        def getJunctionFoes(vehicle_id, _distance):
            assert vehicle_id == "ego"
            return ()

    class Libsumo:
        vehicle = VehicleAPI()

    controller = _controller()
    controller.rule_config.setdefault("integration", {})[
        "predictive_conflict_zone_release"
    ] = True
    controller.safety_gate.config = replace(
        controller.safety_gate.config,
        occupancy_requires_predicted_overlap=True,
    )
    ego = VehicleState(
        simulation_time=0.0,
        vehicle_id="ego",
        vehicle_type="ICV",
        movement_id="S_R",
        approach="S",
        turn="R",
        edge_id="-54",
        lane_id="-54_0",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=6.0,
        acceleration=0.0,
        waiting_time=0.0,
        time_loss=0.0,
        inside_target_junction=False,
        distance_to_stop_line=1.0,
    )
    other = replace(
        ego,
        vehicle_id="other",
        movement_id="W_S",
        approach="W",
        turn="S",
        edge_id=":82_9",
        lane_id=":82_9_1",
        lane_position=10.0,
        x=100.0,
        y=100.0,
        speed=10.0,
        inside_target_junction=True,
        distance_to_stop_line=None,
    )
    ego_grant = Grant(
        "ego_grant",
        ego.vehicle_id,
        ego.movement_id,
        "reservation_timeline",
        0.0,
        0.0,
        20.0,
        reserved_entry_time=0.0,
        reserved_exit_time=6.5,
        reserved_lane_id="-54_0",
    )
    other_grant = Grant(
        "other_grant",
        other.vehicle_id,
        other.movement_id,
        "reservation_timeline",
        0.0,
        0.0,
        20.0,
        grant_status="CONSUMED",
        consumed_time=0.0,
        reserved_entry_time=-2.0,
        reserved_exit_time=4.5,
        reserved_lane_id="-23_2",
    )
    controller.state_by_vehicle = {ego.vehicle_id: ego, other.vehicle_id: other}
    controller.execution_right_vehicle_ids.add(other.vehicle_id)
    controller.grant_manager.grants = {
        ego_grant.grant_id: ego_grant,
        other_grant.grant_id: other_grant,
    }

    context = controller._safety_context_for(
        ego,
        libsumo=Libsumo(),
        simulation_time=0.0,
        immediate_entry_prediction=True,
    )

    assert context.pet is None
    assert context.conflicting_vehicle_ids == ()
    assert context.physical_icv_conflict_vehicle_ids == ()
    assert not context.conflict_zone_occupied


def test_exact_foe_does_not_restore_lane_resolved_nonconflicting_inside_icv() -> None:
    class VehicleAPI:
        @staticmethod
        def getJunctionFoes(vehicle_id, _distance):
            assert vehicle_id == "ego"
            return (
                (
                    "inside",
                    1.0,
                    1.0,
                    2.0,
                    2.0,
                    "ego_lane",
                    "foe_lane",
                    False,
                    False,
                ),
            )

    class Libsumo:
        vehicle = VehicleAPI()

    controller = _controller(rule_config_name="rule_baseline_reservation.yaml")
    ego = VehicleState(
        simulation_time=0.0,
        vehicle_id="ego",
        vehicle_type="ICV",
        movement_id="W_L",
        approach="W",
        turn="L",
        edge_id="-37",
        lane_id="-37_3",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=13.89,
        acceleration=0.0,
        waiting_time=0.0,
        time_loss=0.0,
        inside_target_junction=False,
        distance_to_stop_line=49.0,
    )
    inside = replace(
        ego,
        vehicle_id="inside",
        movement_id="S_S",
        approach="S",
        turn="S",
        edge_id=":82_5",
        lane_id=":82_5_0",
        lane_position=0.3,
        speed=2.4,
        inside_target_junction=True,
        distance_to_stop_line=None,
    )
    ego_grant = Grant(
        "ego_grant",
        ego.vehicle_id,
        ego.movement_id,
        "reservation_timeline",
        0.0,
        0.0,
        20.0,
        reserved_entry_time=5.4,
        reserved_exit_time=11.9,
        reserved_lane_id="-23_3",
    )
    inside_grant = Grant(
        "inside_grant",
        inside.vehicle_id,
        inside.movement_id,
        "reservation_timeline",
        0.0,
        0.0,
        20.0,
        grant_status="CONSUMED",
        consumed_time=0.0,
        reserved_entry_time=-0.2,
        reserved_exit_time=6.3,
        reserved_lane_id="-54_1",
    )
    controller.state_by_vehicle = {
        ego.vehicle_id: ego,
        inside.vehicle_id: inside,
    }
    controller.execution_right_vehicle_ids.add(inside.vehicle_id)
    controller.grant_manager.grants = {
        ego_grant.grant_id: ego_grant,
        inside_grant.grant_id: inside_grant,
    }

    context = controller._safety_context_for(
        ego,
        libsumo=Libsumo(),
        simulation_time=0.0,
    )

    assert context.conflicting_vehicle_ids == ()
    assert context.physical_icv_conflict_vehicle_ids == ()
    assert not context.conflict_zone_occupied
    assert context.pet is None


def test_absent_exact_foe_keeps_incomplete_lane_geometry_fail_closed() -> None:
    controller = _controller()
    relation = controller.conflict_matrix["matrix"]["S_R"]["W_S"]
    relation["geometry_evidence"]["crossing_points"][0].pop("incoming_lanes_b")
    ego_grant = Grant(
        "ego_grant",
        "ego",
        "S_R",
        "reservation_timeline",
        0.0,
        0.0,
        20.0,
        reserved_lane_id="-54_0",
    )
    other_grant = Grant(
        "other_grant",
        "other",
        "W_S",
        "reservation_timeline",
        0.0,
        0.0,
        20.0,
        reserved_lane_id="-23_2",
    )

    result = controller._realtime_pair_conflict_pet(
        ego=VehicleState(
            simulation_time=0.0,
            vehicle_id="ego",
            vehicle_type="ICV",
            movement_id="S_R",
            approach="S",
            turn="R",
            edge_id="-54",
            lane_id="-54_0",
            lane_position=0.0,
            x=0.0,
            y=0.0,
            speed=6.0,
            acceleration=0.0,
            waiting_time=0.0,
            time_loss=0.0,
            inside_target_junction=False,
            distance_to_stop_line=1.0,
        ),
        other=VehicleState(
            simulation_time=0.0,
            vehicle_id="other",
            vehicle_type="ICV",
            movement_id="W_S",
            approach="W",
            turn="S",
            edge_id=":82_9",
            lane_id=":82_9_1",
            lane_position=10.0,
            x=100.0,
            y=100.0,
            speed=10.0,
            acceleration=0.0,
            waiting_time=0.0,
            time_loss=0.0,
            inside_target_junction=True,
            distance_to_stop_line=None,
        ),
        ego_grant=ego_grant,
        other_grant=other_grant,
        libsumo=object(),
    )

    assert result is None


def test_absent_exact_foe_releases_inside_icv_after_safe_predicted_pet() -> None:
    class VehicleAPI:
        @staticmethod
        def getJunctionFoes(vehicle_id, _distance):
            assert vehicle_id == "ego"
            return ()

        @staticmethod
        def getLength(vehicle_id):
            assert vehicle_id == "inside"
            return 5.0

    class LaneAPI:
        @staticmethod
        def getLength(lane_id):
            return {":82_11_0": 10.0, ":82_17_0": 50.0}[lane_id]

        @staticmethod
        def getShape(lane_id):
            assert lane_id == ":82_17_0"
            return ((610.93, 300.0), (610.93, 350.0))

    class Libsumo:
        vehicle = VehicleAPI()
        lane = LaneAPI()

    controller = _controller()
    controller.rule_config.setdefault("integration", {})[
        "predictive_conflict_zone_release"
    ] = True
    controller.rule_config.setdefault("coordination", {}).update(
        {
            "conflict_entry_distance_m": 18.0,
            "conflict_exit_distance_m": 42.0,
            "conflict_occupancy_seconds": 1.5,
        }
    )
    controller.safety_gate.config = replace(
        controller.safety_gate.config,
        occupancy_requires_predicted_overlap=True,
    )
    ego = VehicleState(
        simulation_time=0.0,
        vehicle_id="ego",
        vehicle_type="ICV",
        movement_id="S_S",
        approach="S",
        turn="S",
        edge_id="incoming_s",
        lane_id="incoming_s_0",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=0.0,
        acceleration=0.0,
        waiting_time=1.0,
        time_loss=1.0,
        inside_target_junction=False,
        distance_to_stop_line=2.0,
    )
    inside = replace(
        ego,
        vehicle_id="inside",
        movement_id="W_L",
        approach="W",
        turn="L",
        edge_id=":82_17",
        lane_id=":82_17_0",
        lane_position=48.0,
        x=610.93,
        y=348.0,
        speed=10.0,
        inside_target_junction=True,
        distance_to_stop_line=None,
    )
    controller.state_by_vehicle = {ego.vehicle_id: ego, inside.vehicle_id: inside}

    context = controller._safety_context_for(
        ego,
        libsumo=Libsumo(),
        simulation_time=0.0,
        immediate_entry_prediction=True,
    )

    assert context.exact_junction_foes_available
    assert context.pet is None
    assert context.conflicting_vehicle_ids == ()
    assert context.physical_icv_conflict_vehicle_ids == ()
    assert not context.conflict_zone_occupied


def test_absent_exact_foe_does_not_release_icv_before_pair_conflict_point() -> None:
    class VehicleAPI:
        @staticmethod
        def getJunctionFoes(vehicle_id, _distance):
            assert vehicle_id == "ego"
            return ()

        @staticmethod
        def getLength(vehicle_id):
            assert vehicle_id == "inside"
            return 5.0

    class LaneAPI:
        @staticmethod
        def getLength(lane_id):
            return {":82_3_0": 6.77, ":82_16_0": 38.48}[lane_id]

        @staticmethod
        def getShape(lane_id):
            assert lane_id == ":82_16_0"
            return ((627.0, 313.0), (606.0, 307.0))

    class Libsumo:
        vehicle = VehicleAPI()
        lane = LaneAPI()

    controller = _controller()
    controller.rule_config.setdefault("integration", {})[
        "predictive_conflict_zone_release"
    ] = True
    controller.rule_config.setdefault("coordination", {}).update(
        {
            "conflict_entry_distance_m": 18.0,
            "conflict_exit_distance_m": 42.0,
            "conflict_occupancy_seconds": 1.5,
        }
    )
    controller.safety_gate.config = replace(
        controller.safety_gate.config,
        occupancy_requires_predicted_overlap=True,
    )
    ego = VehicleState(
        simulation_time=0.0,
        vehicle_id="ego",
        vehicle_type="ICV",
        movement_id="W_S",
        approach="W",
        turn="S",
        edge_id="incoming_w",
        lane_id="incoming_w_0",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=0.0,
        acceleration=0.0,
        waiting_time=1.0,
        time_loss=1.0,
        inside_target_junction=False,
        distance_to_stop_line=2.0,
    )
    inside = replace(
        ego,
        vehicle_id="inside",
        movement_id="E_L",
        approach="E",
        turn="L",
        edge_id=":82_3",
        lane_id=":82_3_0",
        lane_position=6.6,
        x=626.0,
        y=313.0,
        speed=5.0,
        inside_target_junction=True,
        distance_to_stop_line=None,
    )
    controller.state_by_vehicle = {ego.vehicle_id: ego, inside.vehicle_id: inside}

    context = controller._safety_context_for(
        ego,
        libsumo=Libsumo(),
        simulation_time=0.0,
        immediate_entry_prediction=True,
    )

    assert context.exact_junction_foes_available
    assert context.physical_icv_conflict_vehicle_ids == ("inside",)


def test_stopped_icv_enter_prediction_uses_acceleration() -> None:
    assert 1.2 < _accelerating_travel_time(2.0, speed=0.0, acceleration=2.6) < 1.3


def test_fast_native_icv_approach_is_a_physical_conflict() -> None:
    controller = _controller()
    ego = VehicleState(
        simulation_time=0.0,
        vehicle_id="ego",
        vehicle_type="ICV",
        movement_id="W_S",
        approach="W",
        turn="S",
        edge_id="incoming_w",
        lane_id="incoming_w_0",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=0.0,
        acceleration=0.0,
        waiting_time=1.0,
        time_loss=1.0,
        inside_target_junction=False,
        distance_to_stop_line=2.0,
    )
    native = replace(
        ego,
        vehicle_id="native",
        movement_id="E_L",
        approach="E",
        turn="L",
        edge_id="incoming_e",
        lane_id="incoming_e_0",
        x=50.0,
        speed=13.89,
        waiting_time=0.0,
        time_loss=0.0,
        distance_to_stop_line=25.0,
    )
    controller.state_by_vehicle = {
        ego.vehicle_id: ego,
        native.vehicle_id: native,
    }
    controller.previous_control_modes[native.vehicle_id] = ControlMode.SUMO_NATIVE

    context = controller._safety_context_for(
        ego,
        simulation_time=0.0,
        immediate_entry_prediction=True,
    )

    assert native.vehicle_id in context.conflicting_vehicle_ids
    assert context.physical_icv_conflict_vehicle_ids == (native.vehicle_id,)


def test_delegated_native_icv_is_reacquired_once_after_stopped_cooldown() -> None:
    controller = _controller()
    controller.rule_config.setdefault("coordination", {}).update(
        {
            "sumo_native_reacquire_cooldown_seconds": 3.0,
            "sumo_native_reacquire_wait_seconds": 3.0,
        }
    )
    state = VehicleState(
        simulation_time=5.0,
        vehicle_id="delegated",
        vehicle_type="ICV",
        movement_id="N_S",
        approach="N",
        turn="S",
        edge_id="incoming_n",
        lane_id="incoming_n_0",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=0.0,
        acceleration=0.0,
        waiting_time=5.0,
        time_loss=5.0,
        inside_target_junction=False,
        distance_to_stop_line=1.0,
    )
    controller.state_by_vehicle = {state.vehicle_id: state}
    controller.sumo_native_ungranted_vehicle_ids.add(state.vehicle_id)
    controller.sumo_native_delegated_at[state.vehicle_id] = 1.0
    request = controller._request_from_state(state, 5.0)

    controller._reacquire_waiting_native_handoff([request], 5.0)

    assert state.vehicle_id not in controller.sumo_native_ungranted_vehicle_ids
    assert controller.sumo_native_reacquired_vehicle_ids == {state.vehicle_id}
    assert controller.sumo_native_reacquire_count == 1

    controller.sumo_native_ungranted_vehicle_ids.add(state.vehicle_id)
    controller.sumo_native_delegated_at[state.vehicle_id] = 5.0
    controller._reacquire_waiting_native_handoff([request], 9.0)

    assert state.vehicle_id in controller.sumo_native_ungranted_vehicle_ids
    assert controller.sumo_native_reacquire_count == 1


def test_reservation_tracking_uses_distance_equation_not_average_speed() -> None:
    target = _reservation_tracking_target_speed(
        distance=42.7,
        current_speed=12.4,
        remaining_time=4.55,
        control_interval=0.2,
        maximum_acceleration=3.0,
        maximum_deceleration=-6.0,
        speed_limit=13.89,
    )

    assert 12.0 < target < 12.4


def test_speed_limited_arrival_time_does_not_accelerate_above_road_limit() -> None:
    target = _accelerating_travel_time(
        47.736,
        speed=13.89,
        acceleration=2.6,
        speed_limit=13.89,
    )

    assert abs(target - 47.736 / 13.89) < 1.0e-9


def test_reservation_tracking_preserves_traversable_terminal_speed() -> None:
    distance = 49.0
    speed = 13.89
    remaining_time = 6.5
    control_interval = 0.1
    while remaining_time > 1.0e-9:
        next_speed = _reservation_tracking_target_speed(
            distance=distance,
            current_speed=speed,
            remaining_time=remaining_time,
            control_interval=control_interval,
            maximum_acceleration=3.0,
            maximum_deceleration=-3.0,
            speed_limit=13.89,
            minimum_terminal_speed=6.0,
        )
        distance = max(
            0.0,
            distance - 0.5 * (speed + next_speed) * control_interval,
        )
        speed = next_speed
        remaining_time -= control_interval

    assert distance < 1.0e-6
    assert abs(speed - 6.0) < 1.0e-6


def test_reservation_tracking_honors_exact_conflict_profile_terminal_speed() -> None:
    distance = 13.587
    speed = 3.02
    remaining_time = 3.173677697
    control_interval = 0.1
    while remaining_time > 1.0e-9:
        step = min(control_interval, remaining_time)
        next_speed = _reservation_tracking_target_speed(
            distance=distance,
            current_speed=speed,
            remaining_time=remaining_time,
            control_interval=step,
            maximum_acceleration=3.0,
            maximum_deceleration=-2.8,
            speed_limit=13.89,
            minimum_terminal_speed=6.0,
            target_terminal_speed=3.0,
        )
        distance = max(0.0, distance - 0.5 * (speed + next_speed) * step)
        speed = next_speed
        remaining_time -= step

    assert distance < 1.0e-6
    assert speed == pytest.approx(3.0, abs=0.01)


def test_authorized_vehicle_latches_crossing_inside_braking_distance() -> None:
    config = load_rule_config(PROJECT_ROOT / "configs" / "rule_baseline.yaml")
    state = VehicleState(
        simulation_time=10.0,
        vehicle_id="icv_committed",
        vehicle_type="ICV",
        movement_id="N_S",
        approach="N",
        turn="S",
        edge_id="incoming",
        lane_id="incoming_0",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=7.0,
        acceleration=0.0,
        waiting_time=0.0,
        time_loss=0.0,
        inside_target_junction=False,
        distance_to_stop_line=2.5,
    )
    assert _crossing_commitment_required(state, config)

    outside = VehicleState(**{**state.__dict__, "distance_to_stop_line": 30.0})
    assert not _crossing_commitment_required(outside, config)

    stopped_at_line = VehicleState(
        **{**state.__dict__, "speed": 0.0, "distance_to_stop_line": 1.0}
    )
    assert not _crossing_commitment_required(stopped_at_line, config)

    moving_in_commit_zone = VehicleState(
        **{**state.__dict__, "speed": 0.5, "distance_to_stop_line": 1.0}
    )
    assert not _crossing_commitment_required(moving_in_commit_zone, config)


def test_stopped_icv_before_line_releases_stale_crossing_commitment() -> None:
    controller = _controller(rule_config_name="rule_baseline_reservation.yaml")
    moving = VehicleState(
        simulation_time=10.0,
        vehicle_id="icv_recovered",
        vehicle_type="ICV",
        movement_id="N_L",
        approach="N",
        turn="L",
        edge_id="incoming",
        lane_id="incoming_0",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=2.0,
        acceleration=-4.5,
        waiting_time=0.0,
        time_loss=0.0,
        inside_target_junction=False,
        distance_to_stop_line=0.1,
    )
    controller.previous_control_modes[moving.vehicle_id] = ControlMode.RULE_ENTER
    controller.execution_right_vehicle_ids.add(moving.vehicle_id)
    controller.crossing_commitment_vehicle_ids.add(moving.vehicle_id)
    controller.crossing_authorized_vehicle_ids.add(moving.vehicle_id)
    controller.reservation_entry_right_until[moving.vehicle_id] = 12.0

    stopped = replace(moving, simulation_time=10.2, speed=0.0)
    controller.observe(
        simulation_time=10.2,
        vehicle_states=[stopped],
        arrived=[],
        teleported=[],
        collided=[],
    )

    assert moving.vehicle_id not in controller.execution_right_vehicle_ids
    assert moving.vehicle_id not in controller.crossing_commitment_vehicle_ids
    assert moving.vehicle_id not in controller.crossing_authorized_vehicle_ids
    assert moving.vehicle_id not in controller.reservation_entry_right_until
    assert controller.stopped_preentry_commitment_release_count == 1


def test_only_physically_committed_icv_conflicts_are_unavoidable() -> None:
    config = load_rule_config(PROJECT_ROOT / "configs" / "rule_baseline.yaml")
    stopped = VehicleState(
        simulation_time=10.0,
        vehicle_id="icv_stopped",
        vehicle_type="ICV",
        movement_id="N_S",
        approach="N",
        turn="S",
        edge_id="incoming",
        lane_id="incoming_0",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=0.0,
        acceleration=0.0,
        waiting_time=3.0,
        time_loss=3.0,
        inside_target_junction=False,
        distance_to_stop_line=1.0,
    )
    inside = replace(
        stopped,
        vehicle_id="icv_inside",
        speed=6.0,
        inside_target_junction=True,
    )

    conflicts = _unavoidable_icv_conflict_vehicle_ids(
        (stopped.vehicle_id, inside.vehicle_id),
        state_by_vehicle={
            stopped.vehicle_id: stopped,
            inside.vehicle_id: inside,
        },
        crossing_commitment_vehicle_ids=set(),
        execution_right_vehicle_ids=set(),
        crossing_authorized_vehicle_ids=set(),
        rule_config=config,
    )

    assert conflicts == (inside.vehicle_id,)

    authorized_conflicts = _unavoidable_icv_conflict_vehicle_ids(
        (stopped.vehicle_id,),
        state_by_vehicle={stopped.vehicle_id: stopped},
        crossing_commitment_vehicle_ids=set(),
        execution_right_vehicle_ids=set(),
        crossing_authorized_vehicle_ids={stopped.vehicle_id},
        rule_config=config,
    )
    assert authorized_conflicts == (stopped.vehicle_id,)


def test_future_reservation_alone_is_not_a_physical_icv_conflict() -> None:
    state = VehicleState(
        simulation_time=10.0,
        vehicle_id="icv_reserved",
        vehicle_type="ICV",
        movement_id="N_S",
        approach="N",
        turn="S",
        edge_id="incoming",
        lane_id="incoming_0",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=0.0,
        acceleration=0.0,
        waiting_time=3.0,
        time_loss=3.0,
        inside_target_junction=False,
        distance_to_stop_line=1.0,
    )

    assert not _icv_requires_physical_conflict_protection(
        state,
        execution_right_vehicle_ids=set(),
        crossing_commitment_vehicle_ids=set(),
        crossing_authorized_vehicle_ids=set(),
    )
    assert _icv_requires_physical_conflict_protection(
        state,
        execution_right_vehicle_ids=set(),
        crossing_commitment_vehicle_ids=set(),
        crossing_authorized_vehicle_ids={state.vehicle_id},
    )


def test_fast_close_nonpriority_hdv_is_still_a_physical_blocker() -> None:
    controller = _controller()
    hdv = VehicleState(
        simulation_time=10.0,
        vehicle_id="hdv_close",
        vehicle_type="HDV",
        movement_id="N_S",
        approach="N",
        turn="S",
        edge_id="incoming",
        lane_id="incoming_0",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=12.6,
        acceleration=0.0,
        waiting_time=0.0,
        time_loss=0.0,
        inside_target_junction=False,
        distance_to_stop_line=17.8,
    )

    assert _physical_hdv_conflict_vehicle_ids(
        (hdv.vehicle_id,),
        state_by_vehicle={hdv.vehicle_id: hdv},
        rule_config=controller.rule_config,
    ) == (hdv.vehicle_id,)


def test_safe_open_reservation_latches_execution_before_physical_commitment() -> None:
    class VehicleAPI:
        @staticmethod
        def getJunctionFoes(_vehicle_id, _distance):
            return ()

        @staticmethod
        def getNextLinks(_vehicle_id):
            return (("next_lane", True, True, True),)

    class Libsumo:
        vehicle = VehicleAPI()

    controller = _controller()
    state = VehicleState(
        simulation_time=0.0,
        vehicle_id="icv",
        vehicle_type="ICV",
        movement_id="N_S",
        approach="N",
        turn="S",
        edge_id="incoming",
        lane_id="incoming_0",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=0.0,
        acceleration=0.0,
        waiting_time=5.0,
        time_loss=5.0,
        inside_target_junction=False,
        distance_to_stop_line=1.0,
    )
    controller.observe(
        simulation_time=0.0,
        vehicle_states=[state],
        arrived=[],
        teleported=[],
        collided=[],
    )
    grant = Grant(
        grant_id="grant",
        vehicle_id=state.vehicle_id,
        movement_id=state.movement_id,
        phase_id="reservation_timeline",
        issued_time=0.0,
        valid_from=0.0,
        valid_until=10.0,
        reserved_entry_time=0.0,
        reserved_exit_time=6.5,
        reserved_lane_id=state.lane_id,
    )
    controller.grant_manager.grants = {grant.grant_id: grant}

    controller.decide_vehicles(0.0, libsumo=Libsumo())

    assert state.vehicle_id in controller.crossing_authorized_vehicle_ids
    assert state.vehicle_id not in controller.execution_right_vehicle_ids
    assert state.vehicle_id in controller.reservation_entry_right_until
    assert state.vehicle_id not in controller.crossing_commitment_vehicle_ids
    assert controller.crossing_commitment_latched_count == 0
    assert controller.reservation_execution_right_latched_count == 1

    controller.observe(
        simulation_time=2.0,
        vehicle_states=[state],
        arrived=[],
        teleported=[],
        collided=[],
    )

    assert state.vehicle_id not in controller.execution_right_vehicle_ids
    assert state.vehicle_id not in controller.reservation_entry_right_until


def test_reservation_startup_latch_requires_stopline_and_no_close_leader() -> None:
    controller = _controller(rule_config_name="rule_baseline_reservation.yaml")
    state = VehicleState(
        simulation_time=0.0,
        vehicle_id="icv_follower",
        vehicle_type="ICV",
        movement_id="W_L",
        approach="W",
        turn="L",
        edge_id="incoming",
        lane_id="incoming_0",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=4.0,
        acceleration=0.0,
        waiting_time=0.0,
        time_loss=0.0,
        inside_target_junction=False,
        distance_to_stop_line=18.0,
    )

    assert not controller._reservation_startup_latch_allowed(state)

    near = replace(state, distance_to_stop_line=1.0)
    assert controller._reservation_startup_latch_allowed(near)

    controller.leader_info_by_vehicle[near.vehicle_id] = ("icv_leader", 3.5)
    assert not controller._reservation_startup_latch_allowed(near)


def test_reservation_is_not_revoked_before_its_exit_window_is_missed() -> None:
    controller = _controller()
    state = VehicleState(
        simulation_time=7.5,
        vehicle_id="icv_reserved",
        vehicle_type="ICV",
        movement_id="N_S",
        approach="N",
        turn="S",
        edge_id="incoming",
        lane_id="incoming_0",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=0.0,
        acceleration=0.0,
        waiting_time=0.0,
        time_loss=0.0,
        inside_target_junction=False,
        distance_to_stop_line=2.0,
    )
    grant = Grant(
        grant_id="grant_test",
        vehicle_id=state.vehicle_id,
        movement_id=state.movement_id,
        phase_id="reservation_timeline",
        issued_time=0.0,
        valid_from=0.0,
        valid_until=20.0,
        reserved_entry_time=5.0,
        reserved_exit_time=7.0,
    )
    controller.state_by_vehicle[state.vehicle_id] = state
    controller.grant_manager.grants[grant.grant_id] = grant

    tolerance = controller.reservation_manager.config.missed_slot_tolerance_seconds
    controller._revoke_missed_reservations(7.0 + tolerance)
    assert grant.grant_status != GRANT_REVOKED

    controller._revoke_missed_reservations(7.0 + tolerance + 0.01)
    assert grant.grant_status == GRANT_REVOKED


def test_late_reservation_entry_is_replanned_before_commitment() -> None:
    controller = _controller()
    controller.reservation_manager.config = replace(
        controller.reservation_manager.config,
        entry_lateness_tolerance_seconds=1.0,
    )
    state = VehicleState(
        simulation_time=6.1,
        vehicle_id="icv_late",
        vehicle_type="ICV",
        movement_id="N_S",
        approach="N",
        turn="S",
        edge_id="incoming",
        lane_id="incoming_0",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=0.0,
        acceleration=0.0,
        waiting_time=0.0,
        time_loss=0.0,
        inside_target_junction=False,
        distance_to_stop_line=2.0,
    )
    grant = Grant(
        grant_id="grant_late",
        vehicle_id=state.vehicle_id,
        movement_id=state.movement_id,
        phase_id="reservation_timeline",
        issued_time=0.0,
        valid_from=0.0,
        valid_until=20.0,
        reserved_entry_time=5.0,
        reserved_exit_time=11.5,
    )
    controller.state_by_vehicle[state.vehicle_id] = state
    controller.grant_manager.grants[grant.grant_id] = grant

    controller._revoke_missed_reservations(6.01)

    assert grant.grant_status == GRANT_REVOKED
    assert grant.revoke_reason == "reservation_entry_missed"


def test_late_reservation_is_retimed_in_place_during_roadside_control() -> None:
    controller = _controller()
    controller.reservation_manager.config = replace(
        controller.reservation_manager.config,
        entry_lateness_tolerance_seconds=1.0,
    )
    state = VehicleState(
        simulation_time=6.1,
        vehicle_id="icv_retime",
        vehicle_type="ICV",
        movement_id="N_S",
        approach="N",
        turn="S",
        edge_id="incoming",
        lane_id="incoming_0",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=0.0,
        acceleration=0.0,
        waiting_time=1.0,
        time_loss=1.0,
        inside_target_junction=False,
        distance_to_stop_line=10.0,
    )
    grant = Grant(
        grant_id="grant_retime",
        vehicle_id=state.vehicle_id,
        movement_id=state.movement_id,
        phase_id="reservation_timeline",
        issued_time=0.0,
        valid_from=0.0,
        valid_until=20.0,
        reserved_entry_time=5.0,
        reserved_exit_time=11.5,
    )
    controller.state_by_vehicle[state.vehicle_id] = state
    controller.grant_manager.grants[grant.grant_id] = grant

    controller._reconcile_missed_reservations(6.01)

    assert grant.grant_status != GRANT_REVOKED
    assert grant.reserved_entry_time > 6.01
    assert grant.retime_count == 1
    assert grant.last_retime_time == 6.01
    assert controller.reservation_retime_count == 1


def test_started_reservation_is_not_retimed_during_startup_entry_right() -> None:
    controller = _controller()
    controller.reservation_manager.config = replace(
        controller.reservation_manager.config,
        entry_lateness_tolerance_seconds=1.0,
    )
    state = VehicleState(
        simulation_time=6.1,
        vehicle_id="icv_starting",
        vehicle_type="ICV",
        movement_id="N_S",
        approach="N",
        turn="S",
        edge_id="incoming",
        lane_id="incoming_0",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=0.5,
        acceleration=2.5,
        waiting_time=0.0,
        time_loss=1.0,
        inside_target_junction=False,
        distance_to_stop_line=1.8,
    )
    grant = Grant(
        grant_id="grant_starting",
        vehicle_id=state.vehicle_id,
        movement_id=state.movement_id,
        phase_id="reservation_timeline",
        issued_time=0.0,
        valid_from=0.0,
        valid_until=20.0,
        reserved_entry_time=5.0,
        reserved_exit_time=11.5,
    )
    controller.state_by_vehicle[state.vehicle_id] = state
    controller.grant_manager.grants[grant.grant_id] = grant
    controller.reservation_entry_right_until[state.vehicle_id] = 7.0

    controller._reconcile_missed_reservations(6.1)

    assert grant.reserved_entry_time == 5.0
    assert grant.reserved_exit_time == 11.5
    assert grant.retime_count == 0


def test_safe_stop_releases_recoverable_startup_entry_latch() -> None:
    controller = _controller()
    state = VehicleState(
        simulation_time=6.0,
        vehicle_id="icv_recoverable_start",
        vehicle_type="ICV",
        movement_id="W_S",
        approach="W",
        turn="S",
        edge_id="incoming_w",
        lane_id="incoming_w_0",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=0.0,
        acceleration=0.0,
        waiting_time=1.0,
        time_loss=1.0,
        inside_target_junction=False,
        distance_to_stop_line=5.7,
    )
    controller.reservation_entry_right_until[state.vehicle_id] = 9.0
    controller.crossing_authorized_vehicle_ids.add(state.vehicle_id)
    wait = ControlDecision(
        vehicle_id=state.vehicle_id,
        control_mode=ControlMode.SUMO_WAIT,
        previous_control_mode=ControlMode.DREAMER_ENTER,
        grant_valid=True,
        tactical_action=None,
        safety_allowed=False,
        stop_constraint_active=True,
        transition_reason="enter_blocked_by_safety_gate",
    )

    assert controller._release_recoverable_entry_latch(state, wait)
    assert state.vehicle_id not in controller.reservation_entry_right_until
    assert state.vehicle_id not in controller.crossing_authorized_vehicle_ids

    committed = replace(state, speed=8.0, distance_to_stop_line=2.0)
    controller.reservation_entry_right_until[state.vehicle_id] = 9.0
    controller.crossing_authorized_vehicle_ids.add(state.vehicle_id)
    assert not controller._release_recoverable_entry_latch(committed, wait)
    assert state.vehicle_id in controller.reservation_entry_right_until
    assert state.vehicle_id in controller.crossing_authorized_vehicle_ids


def test_closed_native_priority_releases_recoverable_startup_entry_latch() -> None:
    controller = _controller()
    state = VehicleState(
        simulation_time=6.0,
        vehicle_id="icv_recoverable_start",
        vehicle_type="ICV",
        movement_id="N_L",
        approach="N",
        turn="L",
        edge_id="incoming_n",
        lane_id="incoming_n_0",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=0.6,
        acceleration=2.6,
        waiting_time=0.0,
        time_loss=1.0,
        inside_target_junction=False,
        distance_to_stop_line=0.9,
    )
    controller.reservation_entry_right_until[state.vehicle_id] = 9.0
    controller.crossing_authorized_vehicle_ids.add(state.vehicle_id)
    hdv = replace(
        state,
        vehicle_id="hdv_priority",
        vehicle_type="HDV",
        movement_id="E_S",
        approach="E",
        turn="S",
        speed=13.0,
        distance_to_stop_line=50.0,
    )
    controller.state_by_vehicle = {state.vehicle_id: state, hdv.vehicle_id: hdv}

    assert controller._release_startup_entry_latch_for_rolling_safety(
        state=state,
        context=SafetyContext(
            conflicting_vehicle_ids=(hdv.vehicle_id,),
            pet=1.0,
            native_priority_open=False,
            exact_junction_foes_available=True,
        ),
        safety=SafetyDecision(True, (), (), (), None, ()),
    )
    assert state.vehicle_id not in controller.reservation_entry_right_until
    assert state.vehicle_id not in controller.crossing_authorized_vehicle_ids


def test_startup_latch_uses_controller_reviewed_gap_margin() -> None:
    controller = _controller()
    state = VehicleState(
        simulation_time=6.0,
        vehicle_id="icv_verified_gap",
        vehicle_type="ICV",
        movement_id="N_L",
        approach="N",
        turn="L",
        edge_id="incoming_n",
        lane_id="incoming_n_0",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=0.0,
        acceleration=0.0,
        waiting_time=1.0,
        time_loss=1.0,
        inside_target_junction=False,
        distance_to_stop_line=0.1,
    )
    context = SafetyContext(
        pet=2.2,
        native_priority_open=True,
        exact_junction_foes_available=True,
    )
    safety = SafetyDecision(True, (), (), (), None, ())
    controller.reservation_entry_right_until[state.vehicle_id] = 9.0
    controller.crossing_authorized_vehicle_ids.add(state.vehicle_id)
    controller._verified_native_gap_margin_satisfied = lambda _context: True
    controller._robust_icv_gap_margin_satisfied = lambda _context: False

    assert not controller._release_startup_entry_latch_for_rolling_safety(
        state=state,
        context=context,
        safety=safety,
    )
    assert state.vehicle_id in controller.reservation_entry_right_until

    controller._verified_native_gap_margin_satisfied = lambda _context: False
    assert controller._release_startup_entry_latch_for_rolling_safety(
        state=state,
        context=context,
        safety=safety,
    )


def test_missed_earlier_reservation_displaces_later_conflicting_slot() -> None:
    controller = _controller()
    controller.reservation_manager.config = replace(
        controller.reservation_manager.config,
        entry_lateness_tolerance_seconds=1.0,
    )
    target = VehicleState(
        simulation_time=6.1,
        vehicle_id="icv_earlier",
        vehicle_type="ICV",
        movement_id="N_S",
        approach="N",
        turn="S",
        edge_id="incoming_n",
        lane_id="incoming_n_0",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=0.0,
        acceleration=0.0,
        waiting_time=1.0,
        time_loss=1.0,
        inside_target_junction=False,
        distance_to_stop_line=10.0,
    )
    later = replace(
        target,
        vehicle_id="icv_later",
        movement_id="E_S",
        approach="E",
        edge_id="incoming_e",
        lane_id="incoming_e_0",
        distance_to_stop_line=20.0,
    )
    earlier_grant = Grant(
        grant_id="grant_earlier",
        vehicle_id=target.vehicle_id,
        movement_id=target.movement_id,
        phase_id="reservation_timeline",
        issued_time=0.0,
        valid_from=0.0,
        valid_until=30.0,
        reserved_entry_time=5.0,
        reserved_exit_time=11.5,
        reserved_lane_id=target.lane_id,
    )
    later_grant = Grant(
        grant_id="grant_later",
        vehicle_id=later.vehicle_id,
        movement_id=later.movement_id,
        phase_id="reservation_timeline",
        issued_time=1.0,
        valid_from=1.0,
        valid_until=30.0,
        reserved_entry_time=9.0,
        reserved_exit_time=15.5,
        reserved_lane_id=later.lane_id,
    )
    controller.state_by_vehicle = {
        target.vehicle_id: target,
        later.vehicle_id: later,
    }
    controller.grant_manager.grants = {
        earlier_grant.grant_id: earlier_grant,
        later_grant.grant_id: later_grant,
    }

    controller._reconcile_missed_reservations(6.1)

    assert earlier_grant.reserved_entry_time > 6.1
    assert earlier_grant.reserved_entry_time < later_grant.reserved_entry_time
    assert controller.reservation_manager.windows_have_safe_pet(
        ReservationWindow(
            target.vehicle_id,
            target.movement_id,
            earlier_grant.reserved_entry_time,
            earlier_grant.reserved_exit_time,
            earlier_grant.reserved_entry_time,
            lane_id=target.lane_id,
        ),
        ReservationWindow(
            later.vehicle_id,
            later.movement_id,
            later_grant.reserved_entry_time,
            later_grant.reserved_exit_time,
            later_grant.reserved_entry_time,
            lane_id=later.lane_id,
        ),
    )
    assert earlier_grant.retime_count == 1
    assert later_grant.retime_count == 1


def test_safe_current_gap_advances_future_reservation_at_stop_line() -> None:
    controller = _controller()
    controller.protected_request_vehicle_id = "icv_protected"
    state = VehicleState(
        simulation_time=6.0,
        vehicle_id="icv_protected",
        vehicle_type="ICV",
        movement_id="N_S",
        approach="N",
        turn="S",
        edge_id="incoming",
        lane_id="incoming_0",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=0.0,
        acceleration=0.0,
        waiting_time=20.0,
        time_loss=20.0,
        inside_target_junction=False,
        distance_to_stop_line=2.0,
    )
    grant = Grant(
        grant_id="grant_future",
        vehicle_id=state.vehicle_id,
        movement_id=state.movement_id,
        phase_id="reservation_timeline",
        issued_time=0.0,
        valid_from=0.0,
        valid_until=30.0,
        reserved_entry_time=20.0,
        reserved_exit_time=26.5,
    )
    controller.state_by_vehicle[state.vehicle_id] = state
    controller.grant_manager.grants[grant.grant_id] = grant

    controller._reconcile_missed_reservations(6.0)

    assert grant.reserved_entry_time == 20.0
    assert grant.retime_count == 0
    assert state.vehicle_id not in controller.safe_gap_override_vehicle_ids

    controller._issue_safe_gap_insertions(
        requests=[controller._request_from_state(state, 6.0)],
        simulation_time=6.0,
    )

    assert state.vehicle_id in controller.safe_gap_override_vehicle_ids
    assert controller.safe_gap_advance_count == 1
    assert grant.reserved_entry_time == 6.0
    assert grant.reserved_exit_time == (
        6.0 + controller.reservation_manager.config.traversal_seconds
    )
    assert grant.retime_count == 1


def test_safe_gap_can_advance_a_target_with_exhausted_delay_retime_budget() -> None:
    controller = _controller()
    state = VehicleState(
        simulation_time=6.0,
        vehicle_id="icv",
        vehicle_type="ICV",
        movement_id="N_S",
        approach="N",
        turn="S",
        edge_id="incoming",
        lane_id="incoming_0",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=0.0,
        acceleration=0.0,
        waiting_time=10.0,
        time_loss=10.0,
        inside_target_junction=False,
        distance_to_stop_line=0.1,
    )
    grant = Grant(
        grant_id="grant_future",
        vehicle_id=state.vehicle_id,
        movement_id=state.movement_id,
        phase_id="reservation_timeline",
        issued_time=0.0,
        valid_from=0.0,
        valid_until=30.0,
        reserved_entry_time=15.0,
        reserved_exit_time=21.5,
        reserved_lane_id=state.lane_id,
        retime_count=1,
        delay_retime_count=1,
    )
    controller.state_by_vehicle = {state.vehicle_id: state}
    controller.vehicle_types = {state.vehicle_id: "ICV"}
    controller.grant_manager.grants = {grant.grant_id: grant}

    controller._issue_safe_gap_insertions(
        requests=[controller._request_from_state(state, 6.0)],
        simulation_time=6.0,
    )

    assert state.vehicle_id in controller.safe_gap_override_vehicle_ids
    assert grant.reserved_entry_time == 6.0
    assert grant.delay_retime_count == 1
    assert grant.advance_retime_count == 1
    assert controller.safe_gap_diagnostics_by_vehicle[state.vehicle_id]["status"] == (
        "existing_grant_opened"
    )


def test_safe_gap_override_accelerates_instead_of_tracking_stale_future_slot() -> None:
    controller = _controller()
    controller.coordination_mode = "spatiotemporal_reservation"
    state = VehicleState(
        simulation_time=6.0,
        vehicle_id="icv",
        vehicle_type="ICV",
        movement_id="N_S",
        approach="N",
        turn="S",
        edge_id="incoming",
        lane_id="incoming_0",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=0.0,
        acceleration=0.0,
        waiting_time=10.0,
        time_loss=10.0,
        inside_target_junction=False,
        distance_to_stop_line=0.8,
    )
    grant = Grant(
        grant_id="grant_future",
        vehicle_id=state.vehicle_id,
        movement_id=state.movement_id,
        phase_id="reservation_timeline",
        issued_time=0.0,
        valid_from=0.0,
        valid_until=30.0,
        reserved_entry_time=15.0,
        reserved_exit_time=21.5,
    )
    controller.safe_gap_override_vehicle_ids.add(state.vehicle_id)

    target_speed = controller._reservation_target_speed(state, grant, 6.0)

    assert target_speed == (
        float(controller.rule_config["safety"]["maximum_acceleration"])
        * controller.timing.vehicle_decision_interval
    )


def test_verified_safe_gap_restores_controlled_enter_from_native_arbitration(
    monkeypatch,
) -> None:
    controller = _controller()
    controller.coordination_mode = "spatiotemporal_reservation"
    state = VehicleState(
        simulation_time=5.0,
        vehicle_id="icv",
        vehicle_type="ICV",
        movement_id="N_S",
        approach="N",
        turn="S",
        edge_id="incoming",
        lane_id="incoming_0",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=0.0,
        acceleration=0.0,
        waiting_time=2.0,
        time_loss=2.0,
        inside_target_junction=False,
        distance_to_stop_line=0.8,
    )
    controller.observe(
        simulation_time=5.0,
        vehicle_states=[state],
        arrived=[],
        teleported=[],
        collided=[],
    )
    grant = Grant(
        grant_id="grant_now",
        vehicle_id=state.vehicle_id,
        movement_id=state.movement_id,
        phase_id="reservation_timeline",
        issued_time=1.0,
        valid_from=1.0,
        valid_until=20.0,
        reserved_entry_time=5.0,
        reserved_exit_time=11.5,
        reserved_lane_id=state.lane_id,
    )
    controller.grant_manager.grants = {grant.grant_id: grant}
    controller.safe_gap_override_vehicle_ids.add(state.vehicle_id)
    controller.sumo_native_arbitration_vehicle_ids.add(state.vehicle_id)
    monkeypatch.setattr(
        controller,
        "_safety_context_for",
        lambda *_args, **_kwargs: SafetyContext(
            downstream_available=True,
            native_priority_open=True,
            exact_junction_foes_available=True,
        ),
    )

    controller.decide_vehicles(5.0)

    row = controller.rows["control_modes"][-1]
    assert row["control_mode"] == "RULE_ENTER"
    assert row["crossing_authorized"] is True
    assert row["sumo_native_arbitration"] is False
    assert state.vehicle_id not in controller.sumo_native_arbitration_vehicle_ids
    assert state.vehicle_id in controller.safe_gap_direct_control_vehicle_ids


def test_safe_gap_insertion_uses_space_before_future_conflicting_reservation(
    monkeypatch,
) -> None:
    controller = _controller()
    candidate = VehicleState(
        simulation_time=0.0,
        vehicle_id="icv_candidate",
        vehicle_type="ICV",
        movement_id="N_S",
        approach="N",
        turn="S",
        edge_id="incoming",
        lane_id="incoming_0",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=0.0,
        acceleration=0.0,
        waiting_time=10.0,
        time_loss=10.0,
        inside_target_junction=False,
        distance_to_stop_line=2.0,
    )
    future_state = replace(
        candidate,
        vehicle_id="icv_future",
        movement_id="W_L",
        approach="W",
        turn="L",
        lane_id="future_0",
    )
    future_grant = Grant(
        grant_id="grant_future",
        vehicle_id=future_state.vehicle_id,
        movement_id=future_state.movement_id,
        phase_id="reservation_timeline",
        issued_time=0.0,
        valid_from=0.0,
        valid_until=30.0,
        reserved_entry_time=10.0,
        reserved_exit_time=16.5,
        reserved_lane_id=future_state.lane_id,
    )
    controller.state_by_vehicle = {
        candidate.vehicle_id: candidate,
        future_state.vehicle_id: future_state,
    }
    controller.vehicle_types = {
        candidate.vehicle_id: "ICV",
        future_state.vehicle_id: "ICV",
    }
    controller.grant_manager.grants = {future_grant.grant_id: future_grant}
    monkeypatch.setattr(
        controller,
        "_safety_context_for",
        lambda *_args, **_kwargs: SafetyContext(),
    )
    request = controller._request_from_state(candidate, 0.0)

    grants = controller._issue_safe_gap_insertions(
        requests=[request], simulation_time=0.0
    )

    assert [grant.vehicle_id for grant in grants] == [candidate.vehicle_id]
    assert grants[0].reserved_entry_time == 0.0
    assert future_grant.reserved_entry_time == 10.0
    assert candidate.vehicle_id in controller.safe_gap_override_vehicle_ids
    assert controller.safe_gap_insertion_count == 1


def test_safe_gap_insertion_rejects_gap_without_future_pet(monkeypatch) -> None:
    controller = _controller()
    candidate = VehicleState(
        simulation_time=0.0,
        vehicle_id="icv_candidate",
        vehicle_type="ICV",
        movement_id="N_S",
        approach="N",
        turn="S",
        edge_id="incoming",
        lane_id="incoming_0",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=0.0,
        acceleration=0.0,
        waiting_time=10.0,
        time_loss=10.0,
        inside_target_junction=False,
        distance_to_stop_line=2.0,
    )
    future_state = replace(
        candidate,
        vehicle_id="icv_future",
        movement_id="W_L",
        approach="W",
        turn="L",
        lane_id="future_0",
    )
    future_grant = Grant(
        grant_id="grant_future",
        vehicle_id=future_state.vehicle_id,
        movement_id=future_state.movement_id,
        phase_id="reservation_timeline",
        issued_time=0.0,
        valid_from=0.0,
        valid_until=20.0,
        reserved_entry_time=0.1,
        reserved_exit_time=6.6,
        reserved_lane_id=future_state.lane_id,
    )
    controller.state_by_vehicle = {
        candidate.vehicle_id: candidate,
        future_state.vehicle_id: future_state,
    }
    controller.vehicle_types = {
        candidate.vehicle_id: "ICV",
        future_state.vehicle_id: "ICV",
    }
    controller.grant_manager.grants = {future_grant.grant_id: future_grant}
    monkeypatch.setattr(
        controller,
        "_safety_context_for",
        lambda *_args, **_kwargs: SafetyContext(),
    )

    grants = controller._issue_safe_gap_insertions(
        requests=[controller._request_from_state(candidate, 0.0)],
        simulation_time=0.0,
    )

    assert grants == []
    assert candidate.vehicle_id not in controller.safe_gap_override_vehicle_ids

    monkeypatch.setattr(
        controller,
        "_safety_context_for",
        lambda *_args, **_kwargs: SafetyContext(exact_junction_foes_available=True),
    )
    exact_grants = controller._issue_safe_gap_insertions(
        requests=[controller._request_from_state(candidate, 0.0)],
        simulation_time=0.0,
    )

    assert [grant.vehicle_id for grant in exact_grants] == [candidate.vehicle_id]
    assert future_grant.grant_status != GRANT_REVOKED
    assert future_grant.reserved_entry_time == (
        controller.reservation_manager.config.traversal_seconds
        + controller.reservation_manager.config.minimum_pet
    )
    assert future_grant.retime_count == 1


def test_safe_gap_opens_future_grant_issued_in_current_cycle(monkeypatch) -> None:
    controller = _controller()
    state = VehicleState(
        simulation_time=5.0,
        vehicle_id="icv",
        vehicle_type="ICV",
        movement_id="N_S",
        approach="N",
        turn="S",
        edge_id="incoming",
        lane_id="incoming_0",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=0.0,
        acceleration=0.0,
        waiting_time=20.0,
        time_loss=20.0,
        inside_target_junction=False,
        distance_to_stop_line=2.0,
    )
    grant = Grant(
        grant_id="grant_current_cycle",
        vehicle_id=state.vehicle_id,
        movement_id=state.movement_id,
        phase_id="reservation_timeline",
        issued_time=5.0,
        valid_from=5.0,
        valid_until=30.0,
        reserved_entry_time=15.0,
        reserved_exit_time=21.5,
        reserved_lane_id=state.lane_id,
    )
    controller.state_by_vehicle = {state.vehicle_id: state}
    controller.vehicle_types = {state.vehicle_id: "ICV"}
    controller.grant_manager.grants = {grant.grant_id: grant}
    monkeypatch.setattr(
        controller,
        "_safety_context_for",
        lambda *_args, **_kwargs: SafetyContext(),
    )

    new_grants = controller._issue_safe_gap_insertions(
        requests=[controller._request_from_state(state, 5.0)],
        simulation_time=5.0,
    )

    assert new_grants == []
    assert grant.reserved_entry_time == 5.0
    assert grant.reserved_exit_time == (
        5.0 + controller.reservation_manager.config.traversal_seconds
    )
    assert grant.retime_count == 1
    assert state.vehicle_id in controller.safe_gap_override_vehicle_ids
    assert controller.safe_gap_advance_count == 1


def test_verified_native_gap_advances_stale_future_reservation() -> None:
    controller = _controller()
    controller.coordination_mode = "spatiotemporal_reservation"
    controller.rule_config.setdefault("integration", {})[
        "sumo_native_priority_authority"
    ] = True
    state = VehicleState(
        simulation_time=5.0,
        vehicle_id="icv",
        vehicle_type="ICV",
        movement_id="N_S",
        approach="N",
        turn="S",
        edge_id="incoming",
        lane_id="incoming_0",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=0.0,
        acceleration=0.0,
        waiting_time=2.0,
        time_loss=2.0,
        inside_target_junction=False,
        distance_to_stop_line=0.1,
    )
    grant = Grant(
        grant_id="future",
        vehicle_id=state.vehicle_id,
        movement_id=state.movement_id,
        phase_id="reservation_timeline",
        issued_time=1.0,
        valid_from=1.0,
        valid_until=30.0,
        reserved_entry_time=15.0,
        reserved_exit_time=21.5,
        reserved_lane_id=state.lane_id,
    )
    controller.state_by_vehicle = {state.vehicle_id: state}
    controller.grant_manager.grants = {grant.grant_id: grant}
    request = controller._request_from_state(state, 5.0)
    context = SafetyContext(
        downstream_available=True,
        native_priority_open=True,
        exact_junction_foes_available=True,
    )
    safety = SafetyDecision(
        allowed=True,
        failed_checks=(),
        conflicting_vehicle_ids=(),
        conflict_zones=(),
        override_action=None,
        decision_trace=("verified",),
    )

    released = controller._release_verified_native_gap(
        state=state,
        request=request,
        grant=grant,
        context=context,
        immediate_safety=safety,
        simulation_time=5.0,
    )

    assert released
    assert grant.reserved_entry_time == 5.0
    assert state.vehicle_id in controller.safe_gap_override_vehicle_ids
    assert controller.verified_native_gap_release_count == 1

    # A vehicle that has started under controlled ENTER must not be handed
    # back to SUMO when its reservation is replanned on the next frame.
    grant.reserved_entry_time = 15.0
    grant.reserved_exit_time = 21.5
    controller.safe_gap_override_vehicle_ids.discard(state.vehicle_id)
    controller.crossing_authorized_vehicle_ids.add(state.vehicle_id)

    released_after_start = controller._release_verified_native_gap(
        state=state,
        request=request,
        grant=grant,
        context=context,
        immediate_safety=safety,
        simulation_time=5.2,
    )

    assert not released_after_start
    assert grant.reserved_entry_time == 15.0
    assert controller.verified_native_gap_release_count == 1


def test_safe_gap_advance_preserves_other_conflicting_reservation_pet() -> None:
    controller = _controller()
    controller.coordination_mode = "spatiotemporal_reservation"
    state = VehicleState(
        simulation_time=6.0,
        vehicle_id="icv_target",
        vehicle_type="ICV",
        movement_id="N_S",
        approach="N",
        turn="S",
        edge_id="incoming",
        lane_id="incoming_0",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=0.0,
        acceleration=0.0,
        waiting_time=20.0,
        time_loss=20.0,
        inside_target_junction=False,
        distance_to_stop_line=2.0,
    )
    target = Grant(
        grant_id="grant_target",
        vehicle_id=state.vehicle_id,
        movement_id=state.movement_id,
        phase_id="reservation_timeline",
        issued_time=0.0,
        valid_from=0.0,
        valid_until=30.0,
        reserved_entry_time=20.0,
        reserved_exit_time=26.5,
    )
    blocker = Grant(
        grant_id="grant_blocker",
        vehicle_id="icv_blocker",
        movement_id="W_L",
        phase_id="reservation_timeline",
        issued_time=0.0,
        valid_from=0.0,
        valid_until=20.0,
        reserved_entry_time=8.0,
        reserved_exit_time=14.5,
    )
    blocker_state = replace(
        state,
        vehicle_id=blocker.vehicle_id,
        movement_id=blocker.movement_id,
        approach="W",
        turn="L",
        x=100.0,
        y=100.0,
    )
    controller.state_by_vehicle = {
        state.vehicle_id: state,
        blocker_state.vehicle_id: blocker_state,
    }
    controller.grant_manager.grants = {
        target.grant_id: target,
        blocker.grant_id: blocker,
    }

    controller._reconcile_missed_reservations(6.0)

    assert target.reserved_entry_time == 20.0
    assert target.vehicle_id not in controller.safe_gap_override_vehicle_ids

    controller.safe_gap_override_vehicle_ids.clear()
    controller.protected_request_vehicle_id = target.vehicle_id
    controller._reconcile_missed_reservations(6.0)

    assert target.reserved_entry_time == 20.0
    assert blocker.grant_status == GRANT_REVOKED
    assert blocker.revoke_reason == "safe_gap_priority_preemption"
    assert target.vehicle_id not in controller.safe_gap_override_vehicle_ids
    assert controller.starvation_preemption_count == 1
    assert controller.safe_gap_preemptions_by_vehicle[blocker.vehicle_id] == 1
    assert not controller._grant_is_safely_preemptable(blocker, 6.0)


def test_safe_gap_displaces_only_uncommitted_future_grant() -> None:
    controller = _controller()
    controller.coordination_mode = "spatiotemporal_reservation"
    target_state = VehicleState(
        simulation_time=6.0,
        vehicle_id="target",
        vehicle_type="ICV",
        movement_id="N_S",
        approach="N",
        turn="S",
        edge_id="incoming",
        lane_id="incoming_0",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=0.0,
        acceleration=0.0,
        waiting_time=20.0,
        time_loss=20.0,
        inside_target_junction=False,
        distance_to_stop_line=2.0,
    )
    blocker_state = replace(
        target_state,
        vehicle_id="blocker",
        movement_id="W_L",
        approach="W",
        turn="L",
    )
    blocker = Grant(
        grant_id="grant_blocker",
        vehicle_id=blocker_state.vehicle_id,
        movement_id=blocker_state.movement_id,
        phase_id="reservation_timeline",
        issued_time=0.0,
        valid_from=0.0,
        valid_until=30.0,
        reserved_entry_time=8.0,
        reserved_exit_time=14.5,
    )
    controller.state_by_vehicle = {
        target_state.vehicle_id: target_state,
        blocker_state.vehicle_id: blocker_state,
    }
    controller.grant_manager.grants = {blocker.grant_id: blocker}
    request = controller._request_from_state(target_state, 6.0)
    immediate = ReservationWindow(
        vehicle_id=request.vehicle_id,
        movement_id=request.movement_id,
        entry_time=6.0,
        exit_time=12.5,
        natural_entry_time=6.0,
        lane_id=request.lane_id,
    )
    expected_entry = controller.reservation_manager.next_safe_entry(
        movement_id=blocker.movement_id,
        lane_id=blocker.reserved_lane_id or "",
        initial_entry=float(blocker.reserved_entry_time),
        blockers=[immediate],
    )

    displaced = controller._displace_conflicting_future_grants(
        request=request,
        reservation=immediate,
        active_windows=controller._active_reservation_windows(6.0),
        simulation_time=6.0,
    )

    assert displaced == (blocker.vehicle_id,)
    assert blocker.grant_status != GRANT_REVOKED
    assert blocker.reserved_entry_time == expected_entry
    assert blocker.retime_count == 1
    assert controller.reservation_retime_count == 1


def test_safe_gap_displaces_uncommitted_same_lane_follower() -> None:
    controller = _controller()
    target_state = VehicleState(
        simulation_time=6.0,
        vehicle_id="target",
        vehicle_type="ICV",
        movement_id="E_L",
        approach="E",
        turn="L",
        edge_id="incoming",
        lane_id="incoming_3",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=0.0,
        acceleration=0.0,
        waiting_time=65.0,
        time_loss=65.0,
        inside_target_junction=False,
        distance_to_stop_line=2.0,
    )
    follower_state = replace(
        target_state,
        vehicle_id="follower",
        waiting_time=0.0,
        time_loss=0.0,
        distance_to_stop_line=10.0,
    )
    follower = Grant(
        grant_id="grant_follower",
        vehicle_id=follower_state.vehicle_id,
        movement_id=follower_state.movement_id,
        phase_id="reservation_timeline",
        issued_time=0.0,
        valid_from=0.0,
        valid_until=30.0,
        reserved_entry_time=6.1,
        reserved_exit_time=12.6,
        reserved_lane_id=follower_state.lane_id,
    )
    controller.state_by_vehicle = {
        target_state.vehicle_id: target_state,
        follower_state.vehicle_id: follower_state,
    }
    controller.grant_manager.grants = {follower.grant_id: follower}
    request = controller._request_from_state(target_state, 6.0)
    immediate = ReservationWindow(
        vehicle_id=request.vehicle_id,
        movement_id=request.movement_id,
        entry_time=6.0,
        exit_time=12.5,
        natural_entry_time=6.0,
        lane_id=request.lane_id,
    )

    displaced = controller._displace_conflicting_future_grants(
        request=request,
        reservation=immediate,
        active_windows=controller._active_reservation_windows(6.0),
        simulation_time=6.0,
    )

    assert displaced == (follower.vehicle_id,)
    assert follower.grant_status != GRANT_REVOKED
    assert follower.reserved_entry_time == (
        immediate.entry_time
        + controller.reservation_manager.config.same_lane_headway_seconds
    )
    assert follower.retime_count == 1


def test_active_reservation_stabilizer_repairs_conflict_without_revoking() -> None:
    controller = _controller()
    state = VehicleState(
        simulation_time=6.0,
        vehicle_id="first",
        vehicle_type="ICV",
        movement_id="N_S",
        approach="N",
        turn="S",
        edge_id="incoming",
        lane_id="incoming_0",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=0.0,
        acceleration=0.0,
        waiting_time=0.0,
        time_loss=0.0,
        inside_target_junction=False,
        distance_to_stop_line=10.0,
    )
    first = Grant(
        grant_id="grant_first",
        vehicle_id=state.vehicle_id,
        movement_id=state.movement_id,
        phase_id="reservation_timeline",
        issued_time=1.0,
        valid_from=1.0,
        valid_until=30.0,
        reserved_entry_time=8.0,
        reserved_exit_time=14.5,
        reserved_lane_id=state.lane_id,
    )
    second_state = replace(
        state,
        vehicle_id="second",
        movement_id="W_L",
        approach="W",
        turn="L",
        lane_id="incoming_1",
    )
    second = Grant(
        grant_id="grant_second",
        vehicle_id=second_state.vehicle_id,
        movement_id=second_state.movement_id,
        phase_id="reservation_timeline",
        issued_time=2.0,
        valid_from=2.0,
        valid_until=30.0,
        reserved_entry_time=8.0,
        reserved_exit_time=14.5,
        reserved_lane_id=second_state.lane_id,
    )
    controller.state_by_vehicle = {
        state.vehicle_id: state,
        second_state.vehicle_id: second_state,
    }
    controller.grant_manager.grants = {
        first.grant_id: first,
        second.grant_id: second,
    }

    controller._stabilize_active_reservations(6.0)

    assert first.grant_status != GRANT_REVOKED
    assert second.grant_status != GRANT_REVOKED
    assert controller.reservation_manager.windows_have_safe_pet(
        ReservationWindow(
            first.vehicle_id,
            first.movement_id,
            first.reserved_entry_time,
            first.reserved_exit_time,
            first.reserved_entry_time,
            lane_id=first.reserved_lane_id or "",
        ),
        ReservationWindow(
            second.vehicle_id,
            second.movement_id,
            second.reserved_entry_time,
            second.reserved_exit_time,
            second.reserved_entry_time,
            lane_id=second.reserved_lane_id or "",
        ),
    )
    assert second.retime_count == 1
    assert controller.reservation_consistency_retime_count == 1


def test_hard_reservation_consistency_delegates_after_retime_budget() -> None:
    controller = _controller()
    controller.rule_config.setdefault("coordination", {})[
        "maximum_reservation_retimes_per_vehicle"
    ] = 1
    state = VehicleState(
        simulation_time=6.0,
        vehicle_id="older",
        vehicle_type="ICV",
        movement_id="N_S",
        approach="N",
        turn="S",
        edge_id="incoming_n",
        lane_id="incoming_n_0",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=0.0,
        acceleration=0.0,
        waiting_time=0.0,
        time_loss=0.0,
        inside_target_junction=False,
        distance_to_stop_line=10.0,
    )
    newer_state = replace(
        state,
        vehicle_id="newer",
        movement_id="W_L",
        approach="W",
        turn="L",
        lane_id="incoming_w_0",
    )
    older = Grant(
        "grant_older",
        state.vehicle_id,
        state.movement_id,
        "reservation_timeline",
        1.0,
        1.0,
        30.0,
        reserved_entry_time=8.0,
        reserved_exit_time=14.5,
        reserved_lane_id=state.lane_id,
        retime_count=1,
        delay_retime_count=1,
    )
    newer = Grant(
        "grant_newer",
        newer_state.vehicle_id,
        newer_state.movement_id,
        "reservation_timeline",
        2.0,
        2.0,
        30.0,
        reserved_entry_time=8.0,
        reserved_exit_time=14.5,
        reserved_lane_id=newer_state.lane_id,
        retime_count=1,
        delay_retime_count=1,
    )
    controller.state_by_vehicle = {
        state.vehicle_id: state,
        newer_state.vehicle_id: newer_state,
    }
    controller.grant_manager.grants = {
        older.grant_id: older,
        newer.grant_id: newer,
    }

    controller._stabilize_active_reservations(6.0)

    assert newer.retime_count == 1
    assert newer.grant_status == GRANT_REVOKED
    assert newer.revoke_reason == "reservation_retime_budget_conflict"
    assert newer.vehicle_id not in controller.sumo_native_ungranted_vehicle_ids
    assert newer.vehicle_id in controller.reservation_replan_wait_vehicle_ids
    assert controller.reservation_retime_budget_delegated_vehicle_ids == {
        newer.vehicle_id
    }
    assert controller.reservation_consistency_retime_count == 0


def test_identical_reservation_retime_is_not_counted_twice() -> None:
    controller = _controller()
    grant = Grant(
        "grant_stable",
        "icv_stable",
        "N_S",
        "reservation_timeline",
        1.0,
        1.0,
        30.0,
        reserved_entry_time=8.0,
        reserved_exit_time=14.5,
        reserved_lane_id="incoming_n_0",
        retime_count=1,
    )

    changed = controller._apply_reservation_retime(
        grant,
        entry_time=8.0,
        exit_time=14.5,
        lane_id="incoming_n_0",
        simulation_time=6.0,
        valid_until=19.5,
    )

    assert not changed
    assert grant.retime_count == 1
    assert controller.reservation_retime_count == 0


def test_subgrid_reservation_retime_updates_schedule_without_spending_budget() -> None:
    controller = _controller()
    grant = Grant(
        "grant_rolling",
        "icv_rolling",
        "N_S",
        "reservation_timeline",
        1.0,
        1.0,
        30.0,
        reserved_entry_time=8.0,
        reserved_exit_time=14.5,
        reserved_lane_id="incoming_n_0",
        retime_count=1,
        predicted_entry_speed_mps=4.0,
    )

    changed = controller._apply_reservation_retime(
        grant,
        entry_time=8.1,
        exit_time=14.6,
        lane_id="incoming_n_0",
        simulation_time=6.0,
        valid_until=19.6,
        predicted_entry_speed_mps=4.5,
        retime_counter_deadband_seconds=0.1,
    )

    assert not changed
    assert grant.reserved_entry_time == 8.1
    assert grant.reserved_exit_time == 14.6
    assert grant.predicted_entry_speed_mps == 4.5
    assert grant.retime_count == 1
    assert controller.reservation_retime_count == 0


def test_rolling_joint_replan_freezes_committed_and_updates_provisional_slot() -> None:
    controller = _controller(rule_config_name="rule_baseline_reservation.yaml")
    controller.rule_config["coordination"]["rolling_joint_replan_enabled"] = True
    movable_state = VehicleState(
        simulation_time=10.0,
        vehicle_id="movable",
        vehicle_type="ICV",
        movement_id="N_S",
        approach="N",
        turn="S",
        edge_id="incoming_n",
        lane_id="incoming_n_0",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=2.0,
        acceleration=0.0,
        waiting_time=0.0,
        time_loss=0.0,
        inside_target_junction=False,
        distance_to_stop_line=20.0,
    )
    committed_state = replace(
        movable_state,
        vehicle_id="committed",
        movement_id="E_S",
        approach="E",
        lane_id="incoming_e_0",
    )
    movable = Grant(
        "grant_movable",
        movable_state.vehicle_id,
        movable_state.movement_id,
        "reservation_timeline",
        8.0,
        8.0,
        30.0,
        reserved_entry_time=20.0,
        reserved_exit_time=26.5,
        reserved_lane_id=movable_state.lane_id,
        retime_count=1,
        delay_retime_count=1,
    )
    committed = Grant(
        "grant_committed",
        committed_state.vehicle_id,
        committed_state.movement_id,
        "reservation_timeline",
        8.0,
        8.0,
        30.0,
        reserved_entry_time=18.0,
        reserved_exit_time=24.5,
        reserved_lane_id=committed_state.lane_id,
    )
    requests = [
        controller._request_from_state(movable_state, 10.0),
        controller._request_from_state(committed_state, 10.0),
    ]
    controller.state_by_vehicle = {
        movable_state.vehicle_id: movable_state,
        committed_state.vehicle_id: committed_state,
    }
    controller.grant_manager.grants = {
        movable.grant_id: movable,
        committed.grant_id: committed,
    }
    controller.crossing_authorized_vehicle_ids.add(committed.vehicle_id)

    variable = controller._rolling_joint_replan_grants(requests, 10.0)

    assert set(variable) == {movable.vehicle_id}
    reservation = ReservationWindow(
        movable.vehicle_id,
        movable.movement_id,
        16.0,
        22.5,
        16.0,
        lane_id=movable.reserved_lane_id or "",
    )
    candidate = ReservationPlanCandidate(
        "reservation_earliest_arrival",
        "earliest_arrival",
        10.0,
        ReservationPlan((reservation,), (), 0.0, 0),
        (0.0,) * 16,
        True,
    )

    assert controller._apply_rolling_joint_replan(
        candidate,
        rolling_replan_grants=variable,
        simulation_time=10.0,
    )
    assert movable.reserved_entry_time == 16.0
    assert movable.retime_count == 1
    assert movable.delay_retime_count == 1
    assert controller.reservation_retime_count == 0
    assert controller.rolling_joint_replan_count == 1
    assert controller.rolling_joint_replan_retime_count == 1
    assert committed.reserved_entry_time == 18.0


def test_rolling_joint_replan_rejects_incomplete_candidate_without_mutation() -> None:
    controller = _controller(rule_config_name="rule_baseline_reservation.yaml")
    state = VehicleState(
        simulation_time=10.0,
        vehicle_id="movable",
        vehicle_type="ICV",
        movement_id="N_S",
        approach="N",
        turn="S",
        edge_id="incoming_n",
        lane_id="incoming_n_0",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=2.0,
        acceleration=0.0,
        waiting_time=0.0,
        time_loss=0.0,
        inside_target_junction=False,
        distance_to_stop_line=20.0,
    )
    grant = Grant(
        "grant_movable",
        state.vehicle_id,
        state.movement_id,
        "reservation_timeline",
        8.0,
        8.0,
        30.0,
        reserved_entry_time=20.0,
        reserved_exit_time=26.5,
        reserved_lane_id=state.lane_id,
    )
    controller.state_by_vehicle = {state.vehicle_id: state}
    empty = ReservationPlanCandidate(
        "reservation_earliest_arrival",
        "earliest_arrival",
        10.0,
        ReservationPlan((), (), 0.0, 0),
        (0.0,) * 16,
        True,
    )

    assert not controller._apply_rolling_joint_replan(
        empty,
        rolling_replan_grants={grant.vehicle_id: grant},
        simulation_time=10.0,
    )
    assert grant.reserved_entry_time == 20.0
    assert controller.rolling_joint_replan_count == 0


def test_rolling_joint_replan_due_on_interval_or_request_set_change() -> None:
    controller = _controller(rule_config_name="rule_baseline_reservation.yaml")
    controller.rule_config["coordination"].update(
        {
            "rolling_joint_replan_enabled": True,
            "rolling_joint_replan_interval_seconds": 1.0,
        }
    )
    state = VehicleState(
        simulation_time=10.0,
        vehicle_id="first",
        vehicle_type="ICV",
        movement_id="N_S",
        approach="N",
        turn="S",
        edge_id="incoming_n",
        lane_id="incoming_n_0",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=2.0,
        acceleration=0.0,
        waiting_time=0.0,
        time_loss=0.0,
        inside_target_junction=False,
        distance_to_stop_line=20.0,
    )
    first = controller._request_from_state(state, 10.0)
    second = controller._request_from_state(replace(state, vehicle_id="second"), 10.2)

    assert controller._rolling_joint_replan_due([first], 10.0)
    assert not controller._rolling_joint_replan_due([first], 10.2)
    assert controller._rolling_joint_replan_due([first, second], 10.2)
    assert not controller._rolling_joint_replan_due([first, second], 10.8)
    assert controller._rolling_joint_replan_due([first, second], 11.2)


def test_runtime_reservation_selection_cannot_escape_feasible_candidates() -> None:
    first = ReservationPlanCandidate(
        "reservation_earliest_arrival",
        "earliest_arrival",
        1.0,
        ReservationPlan((), (), 0.0, 0),
        (0.0,) * 16,
        True,
    )
    second = ReservationPlanCandidate(
        "reservation_longest_wait",
        "longest_wait",
        1.0,
        ReservationPlan((), (), 0.0, 0),
        (0.0,) * 16,
        True,
    )

    class Runtime:
        def reset(self):
            pass

        @staticmethod
        def select_reservation(_context):
            return RuntimeReservationDecision(
                second.candidate_id,
                second.candidate_id,
                {second.candidate_id: 1.0},
                {second.candidate_id: 0.0},
                "dreamerv3_rs_reservation_actor_after_pet_and_diffusion",
                None,
            )

    controller = _controller(hierarchical_runtime=Runtime())
    selected, _scores, _risks, source, error = (
        controller._runtime_reservation_selection(1.0, (first, second), first)
    )
    assert selected is second
    assert source.startswith("dreamerv3")
    assert error == ""

    class InvalidRuntime(Runtime):
        @staticmethod
        def select_reservation(_context):
            return RuntimeReservationDecision(
                "reservation_unknown", None, {}, {}, "dreamerv3_invalid", None
            )

    controller = _controller(hierarchical_runtime=InvalidRuntime())
    selected, *_rest = controller._runtime_reservation_selection(
        1.0, (first, second), first
    )
    assert selected is first
    assert controller.hard_counters["hierarchical_invalid_phase_count"] == 1

    class AbstainingRuntime(Runtime):
        @staticmethod
        def select_reservation(_context):
            return RuntimeReservationDecision(
                None,
                None,
                {},
                {first.candidate_id: 0.8, second.candidate_id: 0.7},
                "dreamerv3_rs_reservation_diffusion_abstain_rule_candidate",
                None,
            )

    controller = _controller(hierarchical_runtime=AbstainingRuntime())
    selected, _scores, risks, source, error = controller._runtime_reservation_selection(
        1.0, (first, second), first
    )
    assert selected is None
    assert risks[first.candidate_id] == 0.8
    assert source.endswith("diffusion_abstain_rule_candidate")
    assert error == ""
    assert controller.dreamer_reservation_abstention_count == 1
    assert controller.hard_counters["hierarchical_invalid_phase_count"] == 0


def _controller(
    hierarchical_runtime=None,
    *,
    rule_config_name: str = "rule_baseline.yaml",
) -> RuleController:
    movement_map = json.loads(
        (PROJECT_ROOT / "data" / "metadata" / "movement_map.json").read_text(
            encoding="utf-8"
        )
    )
    conflict_matrix = load_conflict_matrix(
        PROJECT_ROOT / "data" / "metadata" / "junction_82_conflict_matrix.json"
    )
    phase_library = json.loads(
        (
            PROJECT_ROOT / "data" / "metadata" / "junction_82_phase_library.json"
        ).read_text(encoding="utf-8")
    )
    rule_config = load_rule_config(PROJECT_ROOT / "configs" / rule_config_name)
    return RuleController(
        movement_map=movement_map,
        conflict_matrix=conflict_matrix,
        phase_library=phase_library,
        hdv_rule_config=load_hdv_rule_config(
            PROJECT_ROOT / "configs" / "hdv_rules.yaml"
        ),
        rule_config=rule_config,
        hierarchical_runtime=hierarchical_runtime,
    )


def _debug_summary() -> dict:
    _ensure_debug()
    return json.loads((DEBUG_DIR / "episode_summary.json").read_text(encoding="utf-8"))


def _ensure_debug() -> None:
    if (DEBUG_DIR / "episode_summary.json").exists():
        return
    subprocess.run(
        [
            sys.executable,
            "scripts/17_run_rule_baseline.py",
            "--config",
            "configs/experiments/rule_low_50_seed7.yaml",
        ],
        cwd=PROJECT_ROOT,
        check=True,
    )


def _csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))
