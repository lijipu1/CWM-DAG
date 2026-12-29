from __future__ import annotations

from collections import Counter
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.baselines.rule_controller import RuleController
from src.control.joint_coordination import (
    JOINT_COORDINATION_SCHEMA,
    CoordinatedVehiclePassage,
    JointCoordinationAction,
    JointCoordinationConfig,
    JointCoordinationContext,
    JointCoordinationPlan,
    JointCoordinationProjector,
    JointIntentCodec,
    PairwiseConflictSchedule,
    TeacherJointIntentProvider,
    VehiclePassageIntent,
    _conflict_profile_efficiency_score,
    _is_reliable_native_hdv_conflict_profile_blocker,
    abortable_rolling_tracking_contract_satisfied,
    conflict_profile_execution_contract_satisfied,
    continuous_tracking_contract_satisfied,
    deterministic_joint_occupancies,
    live_joint_tracking_risk_requires_hold,
    next_tick_clearance_coast_contract_satisfied,
    no_regret_takeover_rejection_reason,
    projected_joint_action,
    required_stop_staging_hold_required,
    risk_mitigating_tracking_contract_satisfied,
    staged_hdv_follower_schedule_contract_satisfied,
    startup_line_crossing_delay_seconds,
    teacher_joint_action,
    temporary_joint_fallback_recovery_allowed,
    verified_clear_terminal_acceleration_target_speed,
)
from src.control.joint_coordination_controller import (
    JOINT_EMERGENCY_ICV_CONFLICT_HOLD_REASON,
    JOINT_FAILED_YIELD_PREVIEW_REPLAN_REASON,
    JOINT_NATIVE_HDV_SERVICE_ARBITRATION_REASON,
    JOINT_STOPPABLE_UNSAFE_COMMITMENT_REPLAN_REASON,
    JOINT_UNVERIFIED_TRACKING_NATIVE_ARBITRATION_REASON,
    JointCoordinationController,
    _joint_config_from_rule_config,
)
from src.control.spatiotemporal_reservation import (
    ReservationConfig,
    ReservationWindow,
    SpatiotemporalReservationManager,
)
from src.control.v26_residual_runtime import V26ResidualCoordinationProjector
from src.control.safety_gate import (
    SafetyContext,
    SafetyDecision,
    SafetyGate,
    SafetyGateConfig,
)
from src.models.vlm_planner import VLMGuidance
from src.phase.icv_request import ICVRequest
from src.phase.grant_manager import GRANT_ACTIVE, Grant


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_conflict_profile_score_prefers_speed_within_execution_tick() -> None:
    slower = _conflict_profile_efficiency_score(
        clearance_time=10.01,
        planning_time=0.0,
        control_interval_seconds=0.2,
        speed_cap_mps=5.0,
        entry_time=6.0,
    )
    faster = _conflict_profile_efficiency_score(
        clearance_time=10.19,
        planning_time=0.0,
        control_interval_seconds=0.2,
        speed_cap_mps=7.0,
        entry_time=6.1,
    )

    assert faster < slower


def test_conflict_profile_score_preserves_earlier_clearance_cycle() -> None:
    earlier = _conflict_profile_efficiency_score(
        clearance_time=10.0,
        planning_time=0.0,
        control_interval_seconds=0.2,
        speed_cap_mps=4.0,
        entry_time=6.0,
    )
    later_but_faster = _conflict_profile_efficiency_score(
        clearance_time=10.01,
        planning_time=0.0,
        control_interval_seconds=0.2,
        speed_cap_mps=8.0,
        entry_time=5.9,
    )

    assert earlier < later_but_faster


def _live_pair_manager(
    *movement_pairs: tuple[str, str],
    minimum_pet: float = 2.7,
) -> SpatiotemporalReservationManager:
    matrix: dict[str, dict[str, dict[str, bool]]] = {}
    for left, right in movement_pairs:
        matrix.setdefault(left, {})[right] = {"conflict": True}
        matrix.setdefault(right, {})[left] = {"conflict": True}
    return SpatiotemporalReservationManager(
        {"matrix": matrix},
        ReservationConfig(
            minimum_pet=minimum_pet,
            traversal_seconds=1.0,
            conflict_occupancy_seconds=1.0,
        ),
    )


@pytest.mark.parametrize(
    ("configured_hdv_pet", "reservation_pet", "safe_gap_hdv_pet", "expected"),
    (
        (2.0, 2.7, 2.7, 2.7),
        (2.8, 2.7, 2.7, 2.8),
        (2.0, 2.7, 3.0, 3.0),
    ),
)
def test_hdv_conflict_profile_pet_cannot_undercut_mixed_traffic_contract(
    configured_hdv_pet: float,
    reservation_pet: float,
    safe_gap_hdv_pet: float,
    expected: float,
) -> None:
    config = _joint_config_from_rule_config(
        {
            "coordination": {
                "minimum_pet": reservation_pet,
                "safe_gap_minimum_hdv_pet_seconds": safe_gap_hdv_pet,
                "joint_conflict_profile_minimum_pet_seconds": 1.5,
                "joint_conflict_profile_minimum_hdv_pet_seconds": (configured_hdv_pet),
            }
        }
    )

    assert config.minimum_conflict_profile_pet_seconds == pytest.approx(1.5)
    assert config.minimum_hdv_conflict_profile_pet_seconds == pytest.approx(expected)
    assert config.minimum_leading_hdv_conflict_profile_pet_seconds == pytest.approx(1.5)


@pytest.mark.parametrize(
    ("source", "blocks_until_clear", "expected"),
    (
        ("sumo_native_hdv", False, True),
        ("sumo_native_hdv", True, False),
        ("sumo_native_hdv_approach_prediction", False, True),
        ("sumo_native_hdv_internal_geometry", True, True),
        ("icv_internal_geometry", True, False),
    ),
)
def test_hdv_conflict_profile_accepts_only_native_lane_resolved_windows(
    source: str,
    blocks_until_clear: bool,
    expected: bool,
) -> None:
    window = ReservationWindow(
        vehicle_id="hdv",
        movement_id="E_L",
        lane_id=":internal",
        geometry_lane_id="east_left",
        entry_time=10.0,
        exit_time=16.5,
        natural_entry_time=10.0,
        source=source,
        blocks_until_vehicle_clears=blocks_until_clear,
        predicted_entry_speed_mps=8.0,
    )

    assert _is_reliable_native_hdv_conflict_profile_blocker(window) is expected


def test_conflict_profile_uses_lane_geometry_after_hdv_enters_junction() -> None:
    matrix = json.loads(
        (PROJECT_ROOT / "data/metadata/junction_82_conflict_matrix.json").read_text(
            encoding="utf-8"
        )
    )
    manager = SpatiotemporalReservationManager(
        matrix,
        ReservationConfig(
            minimum_pet=2.7,
            traversal_seconds=6.5,
            planning_horizon_seconds=30.0,
            maximum_delay_seconds=30.0,
            conflict_entry_offset_seconds=3.8,
            conflict_occupancy_seconds=1.5,
            conflict_point_path_distance_m=52.5,
            conflict_prediction_acceleration_mps2=2.6,
        ),
    )
    projector = JointCoordinationProjector(
        manager,
        JointCoordinationConfig(
            planning_horizon_seconds=30.0,
            traversal_seconds=6.5,
            minimum_entry_speed_mps=6.0,
            maximum_entry_speed_mps=13.89,
            maximum_acceleration_mps2=2.6,
            comfortable_deceleration_mps2=2.8,
            control_interval_seconds=0.2,
            stopline_release_distance_m=5.0,
            conflict_point_profile_enabled=True,
            minimum_conflict_profile_speed_mps=3.0,
            maximum_conflict_profile_speed_mps=13.89,
            conflict_profile_speed_step_mps=0.5,
            minimum_rolling_profile_speed_mps=0.5,
            maximum_conflict_profile_delay_seconds=8.0,
            maximum_residual_slot_delay_seconds=8.0,
            minimum_conflict_profile_pet_seconds=1.5,
            minimum_hdv_conflict_profile_pet_seconds=2.7,
        ),
    )
    request = ICVRequest(
        vehicle_id="veh_00004_S_L",
        movement_id="S_L",
        approach="S",
        turn="L",
        lane_id="-54_3",
        distance_to_stop_line=21.089601629972968,
        speed=3.786565774596216,
        request_time=63.0,
        waiting_time=0.0,
        estimated_arrival_time=75.62659344303567,
        downstream_available=True,
        inside_conflict_zone=False,
    )
    internal_hdv = ReservationWindow(
        vehicle_id="veh_00003_E_L",
        movement_id="E_L",
        lane_id=":82_3_0",
        geometry_lane_id="-66_3",
        entry_time=72.8,
        exit_time=79.3,
        natural_entry_time=72.8,
        source="sumo_native_hdv_internal_geometry",
        blocks_until_vehicle_clears=True,
        predicted_entry_speed_mps=7.064,
    )

    profile = projector.conflict_profile_proposal(
        request,
        planning_time=72.8,
        earliest=request.estimated_arrival_time,
        blockers=(internal_hdv,),
        planned=(),
        native_hdv_predecessor_ids={internal_hdv.vehicle_id},
        minimum_pet_seconds=2.7,
    )

    assert profile is not None
    assert profile.entry_time < internal_hdv.exit_time
    assert profile.predecessor_ids == (internal_hdv.vehicle_id,)
    bounded_speed = max(4.0, profile.entry_speed_mps - 0.5)
    bounded_profile = projector.conflict_profile_proposal(
        request,
        planning_time=72.8,
        earliest=request.estimated_arrival_time,
        blockers=(internal_hdv,),
        planned=(),
        native_hdv_predecessor_ids={internal_hdv.vehicle_id},
        minimum_pet_seconds=2.7,
        maximum_entry_speed_mps=bounded_speed,
    )
    assert bounded_profile is not None
    assert bounded_profile.entry_speed_mps <= bounded_speed + 1.0e-9
    candidate = ReservationWindow(
        vehicle_id=request.vehicle_id,
        movement_id=request.movement_id,
        lane_id=request.lane_id,
        entry_time=profile.entry_time,
        exit_time=profile.entry_time + 6.5,
        natural_entry_time=request.estimated_arrival_time,
        predicted_entry_speed_mps=profile.entry_speed_mps,
        conflict_profile_speed_cap_mps=profile.speed_cap_mps,
        conflict_profile_predecessor_ids=profile.predecessor_ids,
        conflict_profile_minimum_pet_seconds=profile.minimum_pet_seconds,
    )
    assert manager.windows_have_safe_pet(candidate, internal_hdv)


def test_v43_profile_uses_seed42_gap_between_internal_and_future_hdv() -> None:
    matrix = json.loads(
        (PROJECT_ROOT / "data/metadata/junction_82_conflict_matrix.json").read_text(
            encoding="utf-8"
        )
    )
    manager = SpatiotemporalReservationManager(
        matrix,
        ReservationConfig(
            minimum_pet=2.7,
            traversal_seconds=6.5,
            planning_horizon_seconds=30.0,
            maximum_delay_seconds=30.0,
            conflict_entry_offset_seconds=3.8,
            conflict_occupancy_seconds=1.5,
            conflict_point_path_distance_m=52.5,
            conflict_prediction_acceleration_mps2=2.6,
        ),
    )
    projector = JointCoordinationProjector(
        manager,
        JointCoordinationConfig(
            planning_horizon_seconds=30.0,
            traversal_seconds=6.5,
            minimum_entry_speed_mps=6.0,
            maximum_entry_speed_mps=13.89,
            maximum_acceleration_mps2=2.6,
            comfortable_deceleration_mps2=2.8,
            control_interval_seconds=0.2,
            conflict_point_profile_enabled=True,
            minimum_conflict_profile_speed_mps=3.0,
            maximum_conflict_profile_speed_mps=13.89,
            conflict_profile_speed_step_mps=0.1,
            minimum_rolling_profile_speed_mps=0.5,
            maximum_conflict_profile_delay_seconds=8.0,
            minimum_conflict_profile_pet_seconds=1.5,
            minimum_hdv_conflict_profile_pet_seconds=2.7,
            minimum_leading_hdv_conflict_profile_pet_seconds=1.5,
        ),
    )
    request = ICVRequest(
        vehicle_id="veh_00111_N_S",
        movement_id="N_S",
        approach="N",
        turn="S",
        lane_id="-30_1",
        distance_to_stop_line=41.967999999997986,
        speed=13.89,
        acceleration=0.0,
        request_time=313.6,
        waiting_time=0.0,
        estimated_arrival_time=320.62145428365716,
        downstream_available=True,
        inside_conflict_zone=False,
    )
    internal_hdv = ReservationWindow(
        vehicle_id="veh_00122_W_L",
        movement_id="W_L",
        lane_id=":82_17_0",
        geometry_lane_id="-23_3",
        entry_time=315.6,
        exit_time=322.1,
        natural_entry_time=315.6,
        predicted_entry_speed_mps=8.237314042438536,
        source="sumo_native_hdv_internal_geometry",
        blocks_until_vehicle_clears=True,
    )
    future_hdv = ReservationWindow(
        vehicle_id="veh_00128_W_R",
        movement_id="W_R",
        lane_id="16_0",
        geometry_lane_id="-23_0",
        entry_time=324.7862232547365,
        exit_time=331.2862232547365,
        natural_entry_time=324.7862232547365,
        predicted_entry_speed_mps=10.98,
        source="sumo_native_hdv_approach_prediction",
    )

    profile = projector.conflict_profile_proposal(
        request,
        planning_time=317.6,
        earliest=request.estimated_arrival_time,
        blockers=(internal_hdv, future_hdv),
        planned=(),
        native_hdv_predecessor_ids={
            internal_hdv.vehicle_id,
            future_hdv.vehicle_id,
        },
        minimum_pet_seconds=1.5,
    )

    assert profile is not None
    assert profile.entry_time == pytest.approx(request.estimated_arrival_time)
    assert profile.predecessor_ids == (internal_hdv.vehicle_id,)
    assert profile.successor_ids == (future_hdv.vehicle_id,)
    assert profile.minimum_pet_seconds == pytest.approx(2.7)
    assert profile.successor_minimum_pet_seconds == pytest.approx(1.5)
    candidate = ReservationWindow(
        vehicle_id=request.vehicle_id,
        movement_id=request.movement_id,
        lane_id=request.lane_id,
        entry_time=profile.entry_time,
        exit_time=profile.entry_time + 6.5,
        natural_entry_time=request.estimated_arrival_time,
        predicted_entry_speed_mps=profile.entry_speed_mps,
        conflict_profile_speed_cap_mps=profile.speed_cap_mps,
        conflict_profile_control_distance_m=profile.control_distance_m,
        conflict_profile_predecessor_ids=profile.predecessor_ids,
        conflict_profile_minimum_pet_seconds=profile.minimum_pet_seconds,
        conflict_profile_successor_ids=profile.successor_ids,
        conflict_profile_successor_minimum_pet_seconds=(
            profile.successor_minimum_pet_seconds
        ),
    )
    assert manager.windows_have_safe_pet(candidate, internal_hdv)
    assert manager.windows_have_safe_pet(candidate, future_hdv)
    assert not manager.windows_have_safe_pet(candidate, future_hdv, minimum_pet=2.7)


def test_joint_config_aligns_stopped_restart_with_required_stop_envelope() -> None:
    config = _joint_config_from_rule_config(
        {
            "coordination": {
                "joint_stopline_release_distance_m": 1.0,
                "joint_required_stop_staging_buffer_m": 2.0,
                "joint_required_stop_completion_tolerance_m": 0.1,
                "joint_conflict_profile_quantization_guard_seconds": 0.2,
            },
            "safety": {"stop_line_buffer": 2.0},
        }
    )

    assert config.stopline_release_distance_m == pytest.approx(2.0)
    assert config.stopped_restart_position_tolerance_m == pytest.approx(0.1)
    assert config.conflict_profile_quantization_guard_seconds == pytest.approx(0.2)


def test_v26_native_fallback_is_closed_at_last_safe_stopping_boundary() -> None:
    controller = object.__new__(JointCoordinationController)
    controller.v26_residual_control_enabled = True
    controller.joint_native_fallback_vehicle_ids = set()
    controller.rule_config = {
        "timing": {"vehicle_decision_interval": 0.2},
        "safety": {
            "stop_line_buffer": 2.0,
            "maximum_acceleration": 3.0,
        },
    }
    controller.wait_controller = SimpleNamespace(comfortable_deceleration=3.0)
    reversible = SimpleNamespace(
        vehicle_id="icv",
        speed=10.346,
        distance_to_stop_line=29.459,
        inside_target_junction=False,
    )

    assert controller._ungranted_icv_native_approach_allowed(reversible)
    assert not controller._ungranted_icv_native_approach_allowed(
        SimpleNamespace(
            vehicle_id="icv",
            speed=10.866,
            distance_to_stop_line=27.286,
            inside_target_junction=False,
        )
    )


def test_v26_commitment_uses_the_executable_comfortable_stop_boundary() -> None:
    controller = object.__new__(JointCoordinationController)
    controller.v26_residual_control_enabled = True
    controller.joint_config = SimpleNamespace(comfortable_deceleration_mps2=3.0)
    controller.rule_config = {
        "timing": {"vehicle_decision_interval": 0.2},
        "safety": {
            "stop_line_buffer": 2.0,
            "maximum_deceleration": -4.5,
        },
    }
    state = SimpleNamespace(
        speed=7.647381895241633,
        distance_to_stop_line=10.990362700365448,
        inside_target_junction=False,
    )

    assert controller._crossing_commitment_required(state)

    controller.v26_residual_control_enabled = False
    assert not controller._crossing_commitment_required(state)


def test_joint_codec_decodes_slot_aligned_continuous_vehicle_intents() -> None:
    config = JointCoordinationConfig(maximum_controlled_icvs=2)
    codec = JointIntentCodec(config)
    request = _request("icv", "E_S", "-66_1", eta=4.0)
    action = np.asarray([0.9, 0.5, 0.75, 0.2, 5.0, -2.0, 0.0, 0.0])

    decoded = codec.decode(
        action,
        slot_vehicle_ids=("icv", None),
        requests={"icv": request},
        simulation_time=0.0,
        source="dreamerv3_rs_joint_actor",
    )

    assert codec.action_dimension == 8
    assert decoded.schema_version == JOINT_COORDINATION_SCHEMA
    assert len(decoded.intents) == 1
    intent = decoded.intents[0]
    assert intent.priority == pytest.approx(0.9)
    assert intent.desired_arrival_time == pytest.approx(6.0)
    assert intent.target_crossing_speed == pytest.approx(11.4175)
    assert intent.flexibility == pytest.approx(0.2)


def test_joint_codec_round_trips_structured_action_in_stable_slots() -> None:
    config = JointCoordinationConfig(maximum_controlled_icvs=2)
    codec = JointIntentCodec(config)
    request = _request("icv", "E_S", "-66_1", eta=4.0)
    original = np.asarray([0.9, 0.5, 0.75, 0.2, 0.0, 0.0, 0.0, 0.0])
    decoded = codec.decode(
        original,
        slot_vehicle_ids=("icv", None),
        requests={"icv": request},
        simulation_time=0.0,
        source="round_trip",
    )

    encoded, slot_mask = codec.encode(
        decoded,
        slot_vehicle_ids=("icv", None),
        requests={"icv": request},
    )

    np.testing.assert_allclose(encoded, original, atol=1.0e-6)
    np.testing.assert_array_equal(slot_mask, np.asarray([1.0, 0.0]))


def test_projected_joint_action_records_the_actually_committed_timeline() -> None:
    request = _request("icv", "E_S", "-66_1", eta=5.0)
    proposed = JointCoordinationAction(
        simulation_time=0.0,
        intents=(VehiclePassageIntent("icv", 0.8, 5.0, 12.0, 0.4),),
        source="model_proposal",
    )
    plan = _projector().project(proposed, requests=(request,))
    passage = plan.passage_for("icv")
    assert passage is not None

    executed = projected_joint_action(proposed, plan)

    assert executed.intents[0].desired_arrival_time == passage.target_stopline_time
    assert executed.intents[0].target_crossing_speed == passage.target_crossing_speed
    assert executed.intents[0].priority == proposed.intents[0].priority
    assert executed.source.endswith("executed_hard_projection")


def test_free_flow_projection_cannot_turn_late_intent_into_virtual_red() -> None:
    request = _request("icv", "E_S", "-66_1", eta=5.0)
    action = JointCoordinationAction(
        simulation_time=0.0,
        intents=(VehiclePassageIntent("icv", 1.0, 12.0, 6.0),),
        source="deliberately_slow_model_action",
    )

    passage = _projector().project(action, requests=(request,)).passage_for("icv")

    assert passage is not None
    assert passage.target_stopline_time == pytest.approx(passage.earliest_arrival_time)
    assert passage.target_crossing_speed >= request.speed
    assert passage.scheduled_arrival_delay_seconds == pytest.approx(0.0)
    assert passage.free_flow_earliest_arrival is True


def test_no_regret_takeover_accepts_stable_reachable_passage() -> None:
    passage = CoordinatedVehiclePassage(
        vehicle_id="icv",
        movement_id="E_S",
        lane_id="-66_1",
        target_stopline_time=5.4,
        target_crossing_speed=8.0,
        earliest_arrival_time=5.0,
        latest_no_stop_arrival_time=5.8,
        requires_stop=False,
        priority=1.0,
        projection_delay_seconds=0.4,
    )

    assert (
        no_regret_takeover_rejection_reason(
            passage,
            original_target_time=5.0,
            delay_retime_count=1,
        )
        is None
    )


@pytest.mark.parametrize(
    ("updates", "expected"),
    [
        ({"requires_stop": True}, "joint_plan_requires_stop"),
        (
            {"target_stopline_time": 6.0},
            "joint_target_delay_budget_exhausted",
        ),
    ],
)
def test_no_regret_takeover_rejects_implicit_signal_behavior(
    updates: dict[str, object], expected: str
) -> None:
    values = {
        "vehicle_id": "icv",
        "movement_id": "E_S",
        "lane_id": "-66_1",
        "target_stopline_time": 5.4,
        "target_crossing_speed": 8.0,
        "earliest_arrival_time": 5.0,
        "latest_no_stop_arrival_time": 6.2,
        "requires_stop": False,
        "priority": 1.0,
        "projection_delay_seconds": 0.4,
    }
    values.update(updates)
    passage = CoordinatedVehiclePassage(**values)

    assert (
        no_regret_takeover_rejection_reason(
            passage,
            original_target_time=5.0,
            delay_retime_count=1,
        )
        == expected
    )


def test_no_regret_takeover_rejects_unstable_retiming() -> None:
    passage = CoordinatedVehiclePassage(
        vehicle_id="icv",
        movement_id="E_S",
        lane_id="-66_1",
        target_stopline_time=5.4,
        target_crossing_speed=8.0,
        earliest_arrival_time=5.0,
        latest_no_stop_arrival_time=6.0,
        requires_stop=False,
        priority=1.0,
        projection_delay_seconds=0.4,
    )

    assert (
        no_regret_takeover_rejection_reason(
            passage,
            original_target_time=5.0,
            delay_retime_count=2,
        )
        == "joint_delay_retime_budget_exhausted"
    )


def test_stopped_vehicle_at_line_can_be_restarted_after_safe_projection() -> None:
    passage = CoordinatedVehiclePassage(
        vehicle_id="icv",
        movement_id="E_S",
        lane_id="-66_1",
        target_stopline_time=5.0,
        target_crossing_speed=8.0,
        earliest_arrival_time=5.0,
        latest_no_stop_arrival_time=None,
        requires_stop=True,
        priority=1.0,
        projection_delay_seconds=0.0,
    )

    assert (
        no_regret_takeover_rejection_reason(passage, allow_stopline_start=True) is None
    )
    assert no_regret_takeover_rejection_reason(passage) == "joint_plan_requires_stop"


def test_required_stop_passage_stages_until_startup_window() -> None:
    passage = CoordinatedVehiclePassage(
        vehicle_id="icv",
        movement_id="E_S",
        lane_id="-66_1",
        target_stopline_time=8.0,
        target_crossing_speed=8.0,
        earliest_arrival_time=3.0,
        latest_no_stop_arrival_time=None,
        requires_stop=True,
        priority=1.0,
        projection_delay_seconds=5.0,
    )

    assert required_stop_staging_hold_required(
        passage,
        simulation_time=0.0,
        distance_to_stop_line_m=12.0,
        speed_mps=0.0,
        acceleration_mps2=2.6,
        release_lead_seconds=0.4,
    )
    assert not required_stop_staging_hold_required(
        passage,
        simulation_time=5.0,
        distance_to_stop_line_m=12.0,
        speed_mps=0.0,
        acceleration_mps2=2.6,
        release_lead_seconds=0.4,
    )


def test_required_stop_prepare_lookahead_does_not_move_launch_boundary() -> None:
    now = 5.0
    control_interval = 0.2
    distance = 2.0
    acceleration = 2.6
    release_lead = 0.6
    startup_delay = startup_line_crossing_delay_seconds(
        distance_to_stop_line_m=distance,
        speed_mps=0.0,
        acceleration_mps2=acceleration,
    )
    passage = CoordinatedVehiclePassage(
        vehicle_id="icv",
        movement_id="S_S",
        lane_id="south_straight",
        target_stopline_time=(now + startup_delay + release_lead + control_interval),
        target_crossing_speed=2.0,
        earliest_arrival_time=now + startup_delay,
        latest_no_stop_arrival_time=None,
        requires_stop=True,
        priority=1.0,
        projection_delay_seconds=release_lead + control_interval,
    )

    # Prepare can freeze the row now; physical launch remains blocked until the
    # following control tick because Commit/Execute use zero lookahead.
    assert not required_stop_staging_hold_required(
        passage,
        simulation_time=now,
        distance_to_stop_line_m=distance,
        speed_mps=0.0,
        acceleration_mps2=acceleration,
        release_lead_seconds=release_lead,
        lookahead_seconds=control_interval,
    )
    assert required_stop_staging_hold_required(
        passage,
        simulation_time=now,
        distance_to_stop_line_m=distance,
        speed_mps=0.0,
        acceleration_mps2=acceleration,
        release_lead_seconds=release_lead,
    )
    assert not required_stop_staging_hold_required(
        passage,
        simulation_time=now + control_interval,
        distance_to_stop_line_m=distance,
        speed_mps=0.0,
        acceleration_mps2=acceleration,
        release_lead_seconds=release_lead,
    )


def test_moving_required_stop_plan_cannot_use_approach_tracking() -> None:
    controller = object.__new__(JointCoordinationController)
    controller.joint_config = JointCoordinationConfig()
    controller.rule_config = {"metrics": {"stopped_speed_threshold": 0.1}}
    controller.joint_required_stop_staging_buffer_m = 12.0
    controller.joint_required_stop_release_lead_seconds = 0.4
    controller.joint_required_stop_completed_vehicle_ids = set()
    controller.joint_required_stop_completed_at = {}
    controller.joint_required_stop_completion_hold_steps = 0
    controller.joint_required_stop_completion_hold_vehicle_ids = set()
    state = SimpleNamespace(
        vehicle_id="moving",
        speed=3.06,
        distance_to_stop_line=5.07,
        inside_target_junction=False,
    )
    passage = CoordinatedVehiclePassage(
        vehicle_id=state.vehicle_id,
        movement_id="N_S",
        lane_id="-30_2",
        target_stopline_time=10.9,
        target_crossing_speed=8.0,
        earliest_arrival_time=10.8,
        latest_no_stop_arrival_time=None,
        requires_stop=True,
        priority=1.0,
        projection_delay_seconds=0.1,
    )
    controller.current_joint_plan = JointCoordinationPlan(
        simulation_time=10.0,
        passages=(passage,),
        rejected_vehicle_ids=(),
        conflict_schedule=(),
        all_hard_constraints_satisfied=True,
        no_stop_vehicle_count=0,
        source="test",
    )

    allowed = controller._reservation_approach_tracking_allowed(
        state=state,
        grant=None,
        simulation_time=10.0,
        safety=None,
        slot_open=False,
    )

    assert not allowed
    assert controller.joint_required_stop_completion_hold_steps == 1
    assert controller.joint_required_stop_completion_hold_vehicle_ids == {
        state.vehicle_id
    }
    assert not controller.joint_required_stop_completed_vehicle_ids


def test_upstream_required_stop_plan_can_track_to_staging_zone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller = object.__new__(JointCoordinationController)
    controller.joint_config = JointCoordinationConfig()
    controller.rule_config = {"metrics": {"stopped_speed_threshold": 0.1}}
    controller.joint_required_stop_staging_buffer_m = 12.0
    controller.joint_required_stop_release_lead_seconds = 0.4
    controller.joint_required_stop_completed_vehicle_ids = set()
    controller.joint_required_stop_completed_at = {}
    controller.joint_required_stop_completion_hold_steps = 0
    controller.joint_required_stop_completion_hold_vehicle_ids = set()
    controller.joint_approaching_hdv_yield_pairs = {("hdv", "icv")}
    controller.safety_gate = SafetyGate(
        SafetyGateConfig(minimum_ttc=1.5, minimum_pet=1.5)
    )
    state = SimpleNamespace(
        vehicle_id="upstream",
        speed=8.0,
        distance_to_stop_line=20.0,
        inside_target_junction=False,
    )
    passage = CoordinatedVehiclePassage(
        vehicle_id=state.vehicle_id,
        movement_id="N_S",
        lane_id="-30_2",
        target_stopline_time=14.0,
        target_crossing_speed=8.0,
        earliest_arrival_time=12.5,
        latest_no_stop_arrival_time=None,
        requires_stop=True,
        priority=1.0,
        projection_delay_seconds=1.5,
    )
    controller.current_joint_plan = JointCoordinationPlan(
        simulation_time=12.0,
        passages=(passage,),
        rejected_vehicle_ids=(),
        conflict_schedule=(),
        all_hard_constraints_satisfied=True,
        no_stop_vehicle_count=0,
        source="test",
    )
    monkeypatch.setattr(
        RuleController,
        "_reservation_approach_tracking_allowed",
        lambda _self, **_kwargs: True,
    )

    allowed = controller._reservation_approach_tracking_allowed(
        state=state,
        grant=None,
        simulation_time=12.0,
        safety=None,
        slot_open=False,
    )

    assert allowed
    assert controller.joint_required_stop_completion_hold_steps == 0
    assert not controller.joint_required_stop_completion_hold_vehicle_ids


def test_newly_staged_required_stop_confirms_one_tick_before_tracking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller = object.__new__(JointCoordinationController)
    controller.joint_config = JointCoordinationConfig()
    controller.rule_config = {"metrics": {"stopped_speed_threshold": 0.1}}
    controller.joint_required_stop_staging_buffer_m = 12.0
    controller.joint_required_stop_release_lead_seconds = 0.4
    controller.joint_required_stop_completed_vehicle_ids = set()
    controller.joint_required_stop_completed_at = {}
    controller.joint_required_stop_completion_hold_steps = 0
    controller.joint_required_stop_completion_hold_vehicle_ids = set()
    controller.joint_approaching_hdv_yield_pairs = set()
    controller.safety_gate = SafetyGate(
        SafetyGateConfig(minimum_ttc=1.5, minimum_pet=1.5)
    )
    state = SimpleNamespace(
        vehicle_id="staged",
        speed=0.0,
        distance_to_stop_line=7.0,
        inside_target_junction=False,
    )
    passage = CoordinatedVehiclePassage(
        vehicle_id=state.vehicle_id,
        movement_id="E_L",
        lane_id="-66_3",
        target_stopline_time=10.5,
        target_crossing_speed=8.0,
        earliest_arrival_time=12.0,
        latest_no_stop_arrival_time=None,
        requires_stop=True,
        priority=1.0,
        projection_delay_seconds=0.4,
    )
    controller.current_joint_plan = JointCoordinationPlan(
        simulation_time=10.0,
        passages=(passage,),
        rejected_vehicle_ids=(),
        conflict_schedule=(),
        all_hard_constraints_satisfied=True,
        no_stop_vehicle_count=0,
        source="test",
    )
    monkeypatch.setattr(
        RuleController,
        "_reservation_approach_tracking_allowed",
        lambda _self, **_kwargs: True,
    )

    first_allowed = controller._reservation_approach_tracking_allowed(
        state=state,
        grant=None,
        simulation_time=10.0,
        safety=None,
        slot_open=False,
    )
    second_allowed = controller._reservation_approach_tracking_allowed(
        state=state,
        grant=None,
        simulation_time=10.2,
        safety=None,
        slot_open=False,
    )

    assert not first_allowed
    assert second_allowed
    assert controller.joint_required_stop_completion_hold_steps == 1
    assert controller.joint_required_stop_completed_at == {state.vehicle_id: 10.0}


def test_required_stop_completion_is_latched_only_inside_staging_zone() -> None:
    controller = object.__new__(JointCoordinationController)
    controller.rule_config = {"metrics": {"stopped_speed_threshold": 0.1}}
    controller.joint_config = JointCoordinationConfig(
        stopline_release_distance_m=2.0,
        stopped_restart_position_tolerance_m=0.1,
    )
    controller.joint_required_stop_staging_buffer_m = 2.0
    controller.joint_required_stop_completion_tolerance_m = 0.1
    controller.joint_required_stop_completed_vehicle_ids = set()
    controller.joint_required_stop_completed_at = {}
    passage = CoordinatedVehiclePassage(
        vehicle_id="staged",
        movement_id="N_S",
        lane_id="-30_2",
        target_stopline_time=12.0,
        target_crossing_speed=8.0,
        earliest_arrival_time=10.0,
        latest_no_stop_arrival_time=None,
        requires_stop=True,
        priority=1.0,
        projection_delay_seconds=2.0,
    )
    controller.current_joint_plan = JointCoordinationPlan(
        simulation_time=10.0,
        passages=(passage,),
        rejected_vehicle_ids=(),
        conflict_schedule=(),
        all_hard_constraints_satisfied=True,
        no_stop_vehicle_count=0,
        source="test",
    )
    state = SimpleNamespace(
        vehicle_id=passage.vehicle_id,
        speed=0.0,
        distance_to_stop_line=20.0,
        inside_target_junction=False,
    )
    controller.state_by_vehicle = {state.vehicle_id: state}

    controller._refresh_joint_required_stop_completions(10.0)
    assert not controller.joint_required_stop_completed_vehicle_ids

    state.distance_to_stop_line = 2.1001
    controller._refresh_joint_required_stop_completions(10.2)
    assert not controller.joint_required_stop_completed_vehicle_ids

    # SUMO can settle a nominal 2.0 m stop at 2.008 m after discretization.
    state.distance_to_stop_line = 2.0080586
    controller._refresh_joint_required_stop_completions(10.4)
    assert controller.joint_required_stop_completed_vehicle_ids == {state.vehicle_id}

    controller.current_joint_plan = replace(
        controller.current_joint_plan,
        passages=(replace(passage, requires_stop=False),),
    )
    controller._refresh_joint_required_stop_completions(10.6)
    assert not controller.joint_required_stop_completed_vehicle_ids


def test_no_stop_passage_never_uses_required_stop_staging() -> None:
    passage = CoordinatedVehiclePassage(
        vehicle_id="icv",
        movement_id="E_S",
        lane_id="-66_1",
        target_stopline_time=8.0,
        target_crossing_speed=8.0,
        earliest_arrival_time=3.0,
        latest_no_stop_arrival_time=8.5,
        requires_stop=False,
        priority=1.0,
        projection_delay_seconds=5.0,
    )

    assert not required_stop_staging_hold_required(
        passage,
        simulation_time=0.0,
        distance_to_stop_line_m=12.0,
        speed_mps=0.0,
        acceleration_mps2=2.6,
        release_lead_seconds=0.4,
    )


def test_atomic_replan_wait_without_passage_preserves_upstream_staging() -> None:
    controller = object.__new__(JointCoordinationController)
    controller.wait_controller = SimpleNamespace(stop_line_buffer=2.0)
    controller.current_joint_plan = None
    controller.reservation_replan_wait_vehicle_ids = {"icv"}
    controller.joint_required_stop_staging_buffer_m = 12.0
    controller.joint_required_stop_staging_steps = 0
    controller.joint_required_stop_staging_vehicle_ids = set()
    state = SimpleNamespace(
        vehicle_id="icv",
        inside_target_junction=False,
    )

    buffer = controller._wait_stop_line_buffer(
        state=state,
        control_row={"transition_reason": "reservation_atomic_replan_wait"},
        simulation_time=10.0,
    )

    assert buffer == pytest.approx(12.0)
    assert controller.joint_required_stop_staging_steps == 1
    assert controller.joint_required_stop_staging_vehicle_ids == {"icv"}


def test_joint_request_set_respects_atomic_replan_cycle_barrier() -> None:
    controller = object.__new__(JointCoordinationController)
    request = _request("icv", "E_S", "-66_1", eta=12.0)
    controller.request_manager = SimpleNamespace(active_requests=lambda: [request])
    controller.execution_right_vehicle_ids = set()
    controller.crossing_commitment_vehicle_ids = set()
    controller.crossing_authorized_vehicle_ids = set()
    controller.reservation_entry_right_until = {}
    controller.joint_native_fallback_vehicle_ids = set()
    controller.reservation_replan_wait_vehicle_ids = {request.vehicle_id}
    controller.reservation_replan_not_before = {request.vehicle_id: 10.2}

    assert controller._joint_control_requests(10.0) == []

    controller.reservation_replan_wait_vehicle_ids.clear()
    assert controller._joint_control_requests(10.0) == []
    assert controller._joint_control_requests(10.2) == [request]


def test_retime_budget_revoke_becomes_one_sticky_native_completion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller = object.__new__(JointCoordinationController)
    controller.reservation_replan_wait_vehicle_ids = {"icv"}
    controller.reservation_replan_not_before = {"icv": 10.2}
    controller.sumo_native_ungranted_vehicle_ids = set()
    controller.sumo_native_delegated_at = {}
    controller.wait_controller = SimpleNamespace(constraints={"icv": object()})
    controller.joint_native_fallback_vehicle_ids = set()
    controller.joint_native_fallback_reason_by_vehicle = {}
    controller.joint_native_fallback_reason_counts = Counter()
    controller.joint_native_fallback_count = 0
    controller.no_regret_deferred_vehicle_ids_ever = set()
    parent_calls: list[tuple[str, str, float]] = []
    monkeypatch.setattr(
        RuleController,
        "_revoke_single_grant_for_atomic_replan",
        lambda _self, grant, *, reason, simulation_time: parent_calls.append(
            (grant.vehicle_id, reason, simulation_time)
        ),
    )
    grant = SimpleNamespace(vehicle_id="icv")
    reason = "reservation_retime_budget_fixed_occupancy_conflict"

    controller._revoke_single_grant_for_atomic_replan(
        grant,
        reason=reason,
        simulation_time=10.0,
    )
    controller._revoke_single_grant_for_atomic_replan(
        grant,
        reason=reason,
        simulation_time=10.2,
    )

    assert parent_calls == [
        ("icv", reason, 10.0),
        ("icv", reason, 10.2),
    ]
    assert controller.joint_native_fallback_vehicle_ids == {"icv"}
    assert controller.joint_native_fallback_reason_by_vehicle == {"icv": reason}
    assert controller.joint_native_fallback_reason_counts == Counter({reason: 1})
    assert controller.joint_native_fallback_count == 1
    assert controller.sumo_native_ungranted_vehicle_ids == {"icv"}
    assert controller.sumo_native_delegated_at == {"icv": 10.2}
    # The in-memory owner must survive until the next libsumo actuation frame;
    # SUMOWaitController.release then removes SUMO's persistent stop and resumes.
    assert "icv" in controller.wait_controller.constraints
    assert "icv" not in controller.reservation_replan_wait_vehicle_ids
    assert "icv" not in controller.reservation_replan_not_before


def test_retime_budget_revoke_keeps_stoppable_icv_under_controlled_hold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller = object.__new__(JointCoordinationController)
    controller.joint_config = JointCoordinationConfig(
        control_interval_seconds=0.2,
        comfortable_deceleration_mps2=3.0,
    )
    controller.rule_config = {
        "coordination": {"joint_stoppable_replan_hold_seconds": 0.6},
        "safety": {"stop_line_buffer": 2.0},
        "timing": {"vehicle_decision_interval": 0.2},
    }
    controller.state_by_vehicle = {
        "icv": SimpleNamespace(
            vehicle_id="icv",
            speed=13.3,
            distance_to_stop_line=40.8,
            inside_target_junction=False,
        )
    }
    controller.reservation_replan_wait_vehicle_ids = set()
    controller.reservation_replan_not_before = {}
    controller.sumo_native_ungranted_vehicle_ids = set()
    controller.sumo_native_delegated_at = {}
    controller.joint_stoppable_unsafe_commitment_replan_count = 0
    controller.joint_stoppable_unsafe_commitment_replan_vehicle_ids = set()
    parent_calls: list[tuple[str, str, float]] = []
    monkeypatch.setattr(
        RuleController,
        "_revoke_single_grant_for_atomic_replan",
        lambda _self, grant, *, reason, simulation_time: parent_calls.append(
            (grant.vehicle_id, reason, simulation_time)
        ),
    )
    grant = SimpleNamespace(vehicle_id="icv")
    reason = "reservation_retime_budget_fixed_occupancy_conflict"

    controller._revoke_single_grant_for_atomic_replan(
        grant,
        reason=reason,
        simulation_time=10.0,
    )

    assert parent_calls == [("icv", reason, 10.0)]
    assert controller.reservation_replan_wait_vehicle_ids == {"icv"}
    assert controller.reservation_replan_not_before == {"icv": pytest.approx(10.6)}
    assert controller.sumo_native_ungranted_vehicle_ids == set()
    assert controller.sumo_native_delegated_at == {}
    assert controller.joint_stoppable_unsafe_commitment_replan_count == 1
    assert controller.joint_stoppable_unsafe_commitment_replan_vehicle_ids == {"icv"}


def test_temporary_native_fallback_recovers_after_cooldown() -> None:
    assert temporary_joint_fallback_recovery_allowed(
        simulation_time=4.4,
        delegated_at=4.0,
        cooldown_seconds=0.4,
        request_active=True,
        inside_target_junction=False,
        physically_locked=False,
    )
    assert not temporary_joint_fallback_recovery_allowed(
        simulation_time=4.2,
        delegated_at=4.0,
        cooldown_seconds=0.4,
        request_active=True,
        inside_target_junction=False,
        physically_locked=False,
    )


def test_nonconflicting_icvs_keep_simultaneous_no_stop_passage() -> None:
    projector = _projector()
    requests = (
        _request("left", "E_L", "-66_3", eta=5.0),
        _request("straight", "E_S", "-66_1", eta=5.0),
    )

    plan = projector.project(
        teacher_joint_action(requests, simulation_time=0.0),
        requests=requests,
    )

    assert plan.all_hard_constraints_satisfied
    assert plan.no_stop_vehicle_count == 2
    assert [passage.target_stopline_time for passage in plan.passages] == [5.0, 5.0]
    assert plan.conflict_schedule == ()


def test_same_movement_on_distinct_lanes_is_not_serialized() -> None:
    projector = _projector()
    requests = (
        _request("lane_1", "E_S", "-66_1", eta=5.0),
        _request("lane_2", "E_S", "-66_2", eta=5.0),
    )

    plan = projector.project(
        teacher_joint_action(requests, simulation_time=0.0),
        requests=requests,
    )

    assert plan.no_stop_vehicle_count == 2
    assert [item.target_stopline_time for item in plan.passages] == [5.0, 5.0]


def test_same_lane_follower_cannot_be_scheduled_before_lane_head() -> None:
    projector = _projector()
    head = _request("head", "E_S", "-66_1", eta=5.0, distance=30.0)
    follower = _request("follower", "E_S", "-66_1", eta=7.0, distance=50.0)
    action = JointCoordinationAction(
        simulation_time=0.0,
        intents=(
            VehiclePassageIntent("head", 1.0, 5.0, 8.0),
            VehiclePassageIntent("follower", 0.9, 7.0, 8.0),
        ),
        source="lane_order_test",
    )

    plan = projector.project(action, requests=(head, follower))

    head_passage = plan.passage_for("head")
    follower_passage = plan.passage_for("follower")
    assert head_passage is not None and follower_passage is not None
    assert follower_passage.target_stopline_time >= (
        head_passage.target_stopline_time
        + projector.reservation_manager.config.same_lane_headway_seconds
        - 1.0e-9
    )


def test_teacher_preserves_previous_executable_target_across_replans() -> None:
    projector = _projector()
    request = _request("icv", "E_S", "-66_1", eta=5.0)
    first = projector.project(
        teacher_joint_action((request,), simulation_time=0.0),
        requests=(request,),
    )
    provider = TeacherJointIntentProvider()

    action = provider.select(
        JointCoordinationContext(
            simulation_time=0.2,
            requests=(request,),
            vehicle_states=(),
            fixed_occupancies=(),
            previous_plan=first,
        )
    )

    assert action.intents[0].desired_arrival_time == pytest.approx(5.0)
    assert action.source.endswith("with_plan_continuity")


def test_teacher_refreshes_fairness_priority_without_postponing_old_target() -> None:
    projector = _projector()
    old = _request("old", "E_S", "-66_1", eta=12.0)
    new = _request(
        "new",
        "N_S",
        "-30_1",
        eta=10.5,
        request_time=9.0,
    )
    first = projector.project(
        JointCoordinationAction(
            simulation_time=0.0,
            intents=(VehiclePassageIntent("old", 0.1, 12.0, 8.0),),
            source="initial_low_rank",
        ),
        requests=(old,),
    )
    waiting_old = ICVRequest(
        **{
            **old.__dict__,
            "waiting_time": 10.0,
            "estimated_arrival_time": 18.0,
        }
    )

    action = TeacherJointIntentProvider().select(
        JointCoordinationContext(
            simulation_time=10.0,
            requests=(waiting_old, new),
            vehicle_states=(),
            fixed_occupancies=(),
            previous_plan=first,
        )
    )

    intents = {intent.vehicle_id: intent for intent in action.intents}
    assert intents["old"].priority > intents["new"].priority
    assert intents["old"].desired_arrival_time == pytest.approx(12.0)


def test_service_age_and_teacher_priority_survive_sumo_creeping_reset() -> None:
    old = _request(
        "old",
        "E_L",
        "-66_3",
        eta=10.0,
        request_time=0.0,
        waiting_time=30.0,
    )
    later = _request(
        "later",
        "N_S",
        "-30_1",
        eta=5.0,
        request_time=8.0,
        waiting_time=0.0,
    )

    action = teacher_joint_action((old, later), simulation_time=10.0)
    priority = {intent.vehicle_id: intent.priority for intent in action.intents}

    assert old.service_age_at(10.0) == pytest.approx(10.0)
    assert later.service_age_at(10.0) == pytest.approx(2.0)
    assert priority["old"] > priority["later"]


def test_protected_old_request_precedes_later_conflicting_request() -> None:
    projector = _projector()
    old = _request(
        "old",
        "E_L",
        "-66_3",
        eta=5.2,
        distance=2.0,
        request_time=0.0,
    )
    later = _request(
        "later",
        "N_S",
        "-30_1",
        eta=5.2,
        distance=2.0,
        request_time=4.0,
    )
    action = JointCoordinationAction(
        simulation_time=5.0,
        intents=(
            VehiclePassageIntent("later", 1.0, 5.2, 8.0),
            VehiclePassageIntent("old", 0.0, 5.2, 8.0),
        ),
        source="adversarial_priority",
    )

    plan = projector.project(action, requests=(old, later))
    old_passage = plan.passage_for("old")
    later_passage = plan.passage_for("later")

    assert old_passage is not None and later_passage is not None
    assert old_passage.target_stopline_time <= later_passage.target_stopline_time
    assert plan.service_order_inversion_count == 0


def test_failed_yield_priority_preserves_next_conflicting_service_slot() -> None:
    projector = _projector()
    old = _request(
        "old",
        "W_S",
        "-23_2",
        eta=7.0,
        distance=20.0,
        request_time=0.0,
    )
    later = _request(
        "later",
        "S_S",
        "-54_2",
        eta=7.0,
        distance=20.0,
        request_time=4.0,
    )
    action = JointCoordinationAction(
        simulation_time=5.0,
        intents=(
            VehiclePassageIntent("later", 1.0, 7.0, 8.0),
            VehiclePassageIntent("old", 0.0, 7.0, 8.0),
        ),
        source="adversarial_priority",
    )

    unprotected = projector.project(action, requests=(old, later))
    protected = projector.project(
        action,
        requests=(old, later),
        service_order_priority_vehicle_ids={"old"},
    )

    assert unprotected.passage_for("later").target_stopline_time < (
        unprotected.passage_for("old").target_stopline_time
    )
    assert protected.passage_for("old").target_stopline_time <= (
        protected.passage_for("later").target_stopline_time
    )
    assert protected.service_order_inversion_count == 0


def test_pairwise_statutory_precedence_overrides_actor_left_turn_order() -> None:
    projector = _projector()
    yielding_left = _request(
        "yielding_left",
        "N_L",
        "-30_3",
        eta=5.0,
        request_time=0.0,
    )
    priority_straight = _request(
        "priority_straight",
        "S_S",
        "-54_2",
        eta=5.2,
        request_time=2.0,
    )
    action = JointCoordinationAction(
        simulation_time=0.0,
        intents=(
            VehiclePassageIntent("yielding_left", 1.0, 5.0, 8.0),
            VehiclePassageIntent("priority_straight", 0.0, 5.2, 8.0),
        ),
        source="adversarial_left_turn_priority",
    )

    unconstrained = projector.project(
        action,
        requests=(yielding_left, priority_straight),
    )
    constrained = projector.project(
        action,
        requests=(yielding_left, priority_straight),
        statutory_precedence_pairs={("priority_straight", "yielding_left")},
    )

    assert unconstrained.passage_for("yielding_left").target_stopline_time < (
        unconstrained.passage_for("priority_straight").target_stopline_time
    )
    assert constrained.passage_for("priority_straight").target_stopline_time < (
        constrained.passage_for("yielding_left").target_stopline_time
    )
    assert constrained.all_hard_constraints_satisfied


def test_conflict_point_profile_keeps_statutory_follower_rolling() -> None:
    matrix = json.loads(
        (PROJECT_ROOT / "data/metadata/junction_82_conflict_matrix.json").read_text(
            encoding="utf-8"
        )
    )
    manager = SpatiotemporalReservationManager(
        matrix,
        ReservationConfig(
            minimum_pet=2.7,
            traversal_seconds=6.5,
            conflict_entry_offset_seconds=3.8,
            conflict_occupancy_seconds=1.5,
            conflict_point_path_distance_m=52.5,
            planning_horizon_seconds=30.0,
        ),
    )
    base_config = JointCoordinationConfig(
        maximum_controlled_icvs=16,
        planning_horizon_seconds=30.0,
        traversal_seconds=6.5,
        minimum_entry_speed_mps=6.0,
        maximum_entry_speed_mps=13.89,
        maximum_acceleration_mps2=2.6,
        comfortable_deceleration_mps2=2.8,
    )
    planning_time = 401.4
    priority_straight = replace(
        _request(
            "priority_straight",
            "S_S",
            "-54_2",
            eta=403.45,
            distance=25.3,
            request_time=398.0,
        ),
        speed=9.79,
    )
    yielding_left = replace(
        _request(
            "yielding_left",
            "N_L",
            "-30_3",
            eta=403.67,
            distance=13.587,
            request_time=397.0,
        ),
        speed=3.02,
    )
    action = JointCoordinationAction(
        simulation_time=planning_time,
        intents=(
            VehiclePassageIntent("yielding_left", 1.0, 403.67, 8.0),
            VehiclePassageIntent("priority_straight", 0.0, 403.45, 8.0),
        ),
        source="adversarial_conflict_profile_probe",
    )
    precedence = {("priority_straight", "yielding_left")}

    stopped_plan = JointCoordinationProjector(manager, base_config).project(
        action,
        requests=(yielding_left, priority_straight),
        statutory_precedence_pairs=precedence,
    )
    rolling_plan = JointCoordinationProjector(
        manager,
        replace(base_config, conflict_point_profile_enabled=True),
    ).project(
        action,
        requests=(yielding_left, priority_straight),
        statutory_precedence_pairs=precedence,
    )
    managed_pair_plan = JointCoordinationProjector(
        manager,
        replace(
            base_config,
            conflict_point_profile_enabled=True,
            maximum_conflict_profile_speed_mps=6.0,
            minimum_conflict_profile_pet_seconds=1.5,
        ),
    ).project(
        action,
        requests=(yielding_left, priority_straight),
        statutory_precedence_pairs=precedence,
    )

    stopped = stopped_plan.passage_for("yielding_left")
    rolling = rolling_plan.passage_for("yielding_left")
    priority = rolling_plan.passage_for("priority_straight")
    assert stopped is not None and rolling is not None and priority is not None
    assert stopped.requires_stop
    assert rolling.requires_stop is False
    assert rolling.target_stopline_time < stopped.target_stopline_time
    assert rolling.conflict_profile_speed_cap_mps == pytest.approx(5.0)
    assert rolling.predicted_stopline_speed == pytest.approx(5.0)
    assert rolling.conflict_profile_control_distance_m == pytest.approx(17.072)
    assert rolling.conflict_profile_predecessor_ids == ("priority_straight",)
    intervals = manager.pair_conflict_intervals(
        rolling.as_window(6.5), priority.as_window(6.5)
    )
    assert intervals
    assert all(
        follower[0] >= leader[1] + manager.config.minimum_pet - 1.0e-9
        for follower, leader in intervals
    )
    assert rolling_plan.all_hard_constraints_satisfied
    assert conflict_profile_execution_contract_satisfied(
        rolling_plan,
        vehicle_id="yielding_left",
        simulation_time=planning_time,
        observed_physical_icv_ids=("priority_straight",),
        hard_occupancy_vehicle_ids=set(),
        minimum_pet_seconds=manager.config.minimum_pet,
    )
    assert not conflict_profile_execution_contract_satisfied(
        rolling_plan,
        vehicle_id="yielding_left",
        simulation_time=rolling.target_stopline_time + 0.2,
        observed_physical_icv_ids=("priority_straight",),
        hard_occupancy_vehicle_ids=set(),
        minimum_pet_seconds=manager.config.minimum_pet,
    )
    assert conflict_profile_execution_contract_satisfied(
        rolling_plan,
        vehicle_id="yielding_left",
        simulation_time=rolling.target_stopline_time + 0.2,
        observed_physical_icv_ids=("priority_straight",),
        hard_occupancy_vehicle_ids=set(),
        minimum_pet_seconds=manager.config.minimum_pet,
        committed_follower=True,
    )
    assert not conflict_profile_execution_contract_satisfied(
        rolling_plan,
        vehicle_id="yielding_left",
        simulation_time=planning_time,
        observed_physical_icv_ids=("unplanned_icv",),
        hard_occupancy_vehicle_ids=set(),
        minimum_pet_seconds=manager.config.minimum_pet,
    )
    assert not conflict_profile_execution_contract_satisfied(
        rolling_plan,
        vehicle_id="yielding_left",
        simulation_time=planning_time,
        observed_physical_icv_ids=("priority_straight",),
        hard_occupancy_vehicle_ids=set(),
        minimum_pet_seconds=manager.config.minimum_pet + 0.1,
    )

    managed_follower = managed_pair_plan.passage_for("yielding_left")
    assert managed_follower is not None
    assert managed_follower.requires_stop is False
    assert managed_follower.target_stopline_time < rolling.target_stopline_time
    assert managed_follower.conflict_profile_speed_cap_mps == pytest.approx(5.5)
    assert managed_pair_plan.all_hard_constraints_satisfied
    managed_pair_pets = tuple(
        row.pet_seconds
        for row in managed_pair_plan.conflict_schedule
        if {row.first_vehicle_id, row.second_vehicle_id}
        == {"yielding_left", "priority_straight"}
    )
    assert managed_pair_pets
    assert min(managed_pair_pets) >= 1.5
    assert min(managed_pair_pets) < manager.config.minimum_pet
    assert conflict_profile_execution_contract_satisfied(
        managed_pair_plan,
        vehicle_id="yielding_left",
        simulation_time=planning_time,
        observed_physical_icv_ids=("priority_straight",),
        hard_occupancy_vehicle_ids=set(),
        minimum_pet_seconds=1.5,
    )
    assert not conflict_profile_execution_contract_satisfied(
        managed_pair_plan,
        vehicle_id="yielding_left",
        simulation_time=planning_time,
        observed_physical_icv_ids=("priority_straight",),
        hard_occupancy_vehicle_ids=set(),
        minimum_pet_seconds=manager.config.minimum_pet,
    )


def test_conflict_profile_searches_above_entry_floor_for_minimum_delay() -> None:
    matrix = json.loads(
        (PROJECT_ROOT / "data/metadata/junction_82_conflict_matrix.json").read_text(
            encoding="utf-8"
        )
    )
    manager = SpatiotemporalReservationManager(
        matrix,
        ReservationConfig(
            minimum_pet=2.7,
            traversal_seconds=6.5,
            conflict_entry_offset_seconds=3.8,
            conflict_occupancy_seconds=1.5,
            conflict_point_path_distance_m=52.5,
            planning_horizon_seconds=30.0,
        ),
    )
    request = replace(
        _request(
            "follower",
            "S_S",
            "-54_1",
            eta=194.68797696184305,
            distance=98.452,
            request_time=187.6,
        ),
        speed=13.89,
    )
    predecessor = ReservationWindow(
        vehicle_id="native_hdv",
        movement_id="E_L",
        lane_id="-11_3",
        entry_time=194.1189844817744,
        exit_time=195.8468462528327,
        natural_entry_time=194.1189844817744,
        source="sumo_native_hdv",
        geometry_lane_id="-66_3",
    )
    base_config = JointCoordinationConfig(
        planning_horizon_seconds=30.0,
        traversal_seconds=6.5,
        minimum_entry_speed_mps=6.0,
        maximum_entry_speed_mps=13.89,
        maximum_acceleration_mps2=2.6,
        comfortable_deceleration_mps2=2.8,
        control_interval_seconds=0.2,
        conflict_point_profile_enabled=True,
        minimum_conflict_profile_speed_mps=3.0,
        conflict_profile_speed_step_mps=0.5,
        maximum_conflict_profile_delay_seconds=8.0,
    )

    def proposal(maximum_speed: float, minimum_pet: float = 2.7):
        projector = JointCoordinationProjector(
            manager,
            replace(
                base_config,
                maximum_conflict_profile_speed_mps=maximum_speed,
            ),
        )
        return projector.conflict_profile_proposal(
            request,
            planning_time=187.6,
            earliest=request.estimated_arrival_time,
            blockers=(predecessor,),
            planned=(),
            native_hdv_predecessor_ids={predecessor.vehicle_id},
            minimum_pet_seconds=minimum_pet,
        )

    fixed_floor = proposal(6.0)
    optimized = proposal(13.89)
    undercut_attempt = proposal(13.89, minimum_pet=2.0)

    assert fixed_floor is not None and optimized is not None
    assert undercut_attempt is not None
    assert undercut_attempt.minimum_pet_seconds == pytest.approx(2.7)
    assert optimized.speed_cap_mps > fixed_floor.speed_cap_mps
    assert optimized.speed_cap_mps > base_config.minimum_entry_speed_mps
    fixed_point_arrival = (
        fixed_floor.entry_time
        + fixed_floor.control_distance_m / fixed_floor.speed_cap_mps
    )
    optimized_point_arrival = (
        optimized.entry_time + optimized.control_distance_m / optimized.speed_cap_mps
    )
    assert optimized_point_arrival < fixed_point_arrival - 1.0
    optimized_window = ReservationWindow(
        vehicle_id=request.vehicle_id,
        movement_id=request.movement_id,
        lane_id=request.lane_id,
        entry_time=optimized.entry_time,
        exit_time=optimized.entry_time + base_config.traversal_seconds,
        natural_entry_time=request.estimated_arrival_time,
        predicted_entry_speed_mps=optimized.entry_speed_mps,
        conflict_profile_speed_cap_mps=optimized.speed_cap_mps,
        conflict_profile_control_distance_m=optimized.control_distance_m,
        conflict_profile_predecessor_ids=optimized.predecessor_ids,
        conflict_profile_minimum_pet_seconds=optimized.minimum_pet_seconds,
    )
    assert manager.windows_have_safe_pet(optimized_window, predecessor)


def test_conflict_profile_can_occupy_gap_before_future_native_hdv() -> None:
    matrix = json.loads(
        (PROJECT_ROOT / "data/metadata/junction_82_conflict_matrix.json").read_text(
            encoding="utf-8"
        )
    )
    manager = SpatiotemporalReservationManager(
        matrix,
        ReservationConfig(
            minimum_pet=2.7,
            traversal_seconds=6.5,
            conflict_entry_offset_seconds=3.8,
            conflict_occupancy_seconds=1.5,
            conflict_point_path_distance_m=52.5,
            planning_horizon_seconds=30.0,
        ),
    )
    projector = JointCoordinationProjector(
        manager,
        JointCoordinationConfig(
            planning_horizon_seconds=30.0,
            traversal_seconds=6.5,
            minimum_entry_speed_mps=3.0,
            maximum_entry_speed_mps=13.89,
            maximum_acceleration_mps2=2.6,
            comfortable_deceleration_mps2=2.8,
            control_interval_seconds=0.2,
            conflict_point_profile_enabled=True,
            minimum_conflict_profile_speed_mps=3.0,
            maximum_conflict_profile_speed_mps=13.89,
            minimum_hdv_conflict_profile_pet_seconds=3.0,
        ),
    )
    request = ICVRequest(
        vehicle_id="icv",
        movement_id="S_S",
        approach="S",
        turn="S",
        lane_id="-54_1",
        distance_to_stop_line=40.0,
        speed=3.0,
        request_time=0.0,
        waiting_time=0.0,
        estimated_arrival_time=7.0,
        downstream_available=True,
        inside_conflict_zone=False,
    )
    predecessor = ReservationWindow(
        vehicle_id="earlier_hdv",
        movement_id="E_L",
        lane_id="-66_3",
        geometry_lane_id="-66_3",
        entry_time=2.0,
        exit_time=8.5,
        natural_entry_time=2.0,
        source="sumo_native_hdv_approach_prediction",
        predicted_entry_speed_mps=8.0,
    )
    successor = replace(
        predecessor,
        vehicle_id="future_hdv",
        entry_time=11.0,
        exit_time=17.5,
        natural_entry_time=11.0,
    )
    ordinary_entry = manager.next_safe_entry(
        movement_id=request.movement_id,
        lane_id=request.lane_id,
        initial_entry=request.estimated_arrival_time,
        blockers=(predecessor, successor),
        candidate_vehicle_id=request.vehicle_id,
        predicted_entry_speed_mps=4.0,
    )

    profile = projector.conflict_profile_proposal(
        request,
        planning_time=0.0,
        earliest=request.estimated_arrival_time,
        blockers=(predecessor, successor),
        planned=(),
        native_hdv_predecessor_ids={
            predecessor.vehicle_id,
            successor.vehicle_id,
        },
        minimum_pet_seconds=3.0,
    )

    assert profile is not None
    assert profile.entry_time < ordinary_entry
    assert profile.predecessor_ids == (predecessor.vehicle_id,)
    candidate = ReservationWindow(
        vehicle_id=request.vehicle_id,
        movement_id=request.movement_id,
        lane_id=request.lane_id,
        entry_time=profile.entry_time,
        exit_time=profile.entry_time + 6.5,
        natural_entry_time=request.estimated_arrival_time,
        predicted_entry_speed_mps=profile.entry_speed_mps,
        conflict_profile_speed_cap_mps=profile.speed_cap_mps,
        conflict_profile_control_distance_m=profile.control_distance_m,
        conflict_profile_predecessor_ids=profile.predecessor_ids,
        conflict_profile_minimum_pet_seconds=profile.minimum_pet_seconds,
    )
    predecessor_intervals = manager.pair_conflict_intervals(candidate, predecessor)
    successor_intervals = manager.pair_conflict_intervals(candidate, successor)
    assert predecessor_intervals and successor_intervals
    assert all(
        icv_interval[0] >= hdv_interval[1] + 3.0 - 1.0e-9
        for icv_interval, hdv_interval in predecessor_intervals
    )
    assert all(
        hdv_interval[0] >= icv_interval[1] + manager.config.minimum_pet - 1.0e-9
        for icv_interval, hdv_interval in successor_intervals
    )


def test_conflict_profile_survives_predecessor_crossing_commitment() -> None:
    matrix = json.loads(
        (PROJECT_ROOT / "data/metadata/junction_82_conflict_matrix.json").read_text(
            encoding="utf-8"
        )
    )
    manager = SpatiotemporalReservationManager(
        matrix,
        ReservationConfig(
            minimum_pet=2.7,
            traversal_seconds=6.5,
            conflict_entry_offset_seconds=3.8,
            conflict_occupancy_seconds=1.5,
            conflict_point_path_distance_m=52.5,
            planning_horizon_seconds=30.0,
        ),
    )
    projector = JointCoordinationProjector(
        manager,
        JointCoordinationConfig(
            maximum_controlled_icvs=16,
            planning_horizon_seconds=30.0,
            traversal_seconds=6.5,
            minimum_entry_speed_mps=6.0,
            maximum_entry_speed_mps=13.89,
            maximum_acceleration_mps2=2.6,
            comfortable_deceleration_mps2=2.8,
            conflict_point_profile_enabled=True,
        ),
    )
    request = replace(
        _request(
            "yielding_left",
            "N_L",
            "-30_3",
            eta=403.470393301,
            distance=11.449,
            request_time=390.0,
        ),
        speed=5.875,
    )
    committed = ReservationWindow(
        vehicle_id="priority_straight",
        movement_id="S_S",
        entry_time=405.624439424,
        exit_time=406.624439424,
        natural_entry_time=405.624439424,
        source="icv_crossing_commitment",
        lane_id="-29_2",
        occupancy_is_conflict_interval=True,
    )
    action = JointCoordinationAction(
        simulation_time=402.0,
        intents=(VehiclePassageIntent("yielding_left", 1.0, 403.47, 8.0),),
        source="crossing_commitment_transition_probe",
    )

    controlled_plan = projector.project(
        action,
        requests=(request,),
        fixed_occupancies=(committed,),
    )
    uncontrolled_plan = projector.project(
        action,
        requests=(request,),
        fixed_occupancies=(replace(committed, source="sumo_native_hdv"),),
    )

    rolling = controlled_plan.passage_for("yielding_left")
    native_blocked = uncontrolled_plan.passage_for("yielding_left")
    assert rolling is not None and native_blocked is not None
    assert rolling.requires_stop is False
    assert rolling.conflict_profile_speed_cap_mps == pytest.approx(3.5)
    assert rolling.conflict_profile_control_distance_m == pytest.approx(24.221)
    assert rolling.conflict_profile_predecessor_ids == ("priority_straight",)
    assert native_blocked.requires_stop
    assert native_blocked.conflict_profile_speed_cap_mps is None
    assert conflict_profile_execution_contract_satisfied(
        controlled_plan,
        vehicle_id="yielding_left",
        simulation_time=402.0,
        observed_physical_icv_ids=("priority_straight",),
        hard_occupancy_vehicle_ids={"priority_straight"},
        minimum_pet_seconds=manager.config.minimum_pet,
    )
    assert not conflict_profile_execution_contract_satisfied(
        controlled_plan,
        vehicle_id="yielding_left",
        simulation_time=402.0,
        observed_physical_icv_ids=("priority_straight",),
        hard_occupancy_vehicle_ids=set(),
        minimum_pet_seconds=manager.config.minimum_pet,
    )


def test_statutory_precedence_does_not_reverse_physical_commitment() -> None:
    projector = _projector()
    yielding_left = _request("yielding_left", "N_L", "-30_3", eta=5.0)
    priority_straight = _request(
        "priority_straight",
        "S_S",
        "-54_2",
        eta=5.2,
    )
    committed_left = CoordinatedVehiclePassage(
        vehicle_id="yielding_left",
        movement_id="N_L",
        lane_id="-30_3",
        target_stopline_time=5.0,
        target_crossing_speed=8.0,
        earliest_arrival_time=5.0,
        latest_no_stop_arrival_time=5.0,
        requires_stop=False,
        priority=1.0,
        projection_delay_seconds=0.0,
        source="physical_commitment",
    )

    plan = projector.project(
        teacher_joint_action((yielding_left, priority_straight), simulation_time=0.0),
        requests=(yielding_left, priority_straight),
        committed_passages=(committed_left,),
        statutory_precedence_pairs={("priority_straight", "yielding_left")},
    )

    assert plan.passage_for("yielding_left") == committed_left
    assert plan.passage_for("priority_straight").target_stopline_time > 5.0
    assert plan.all_hard_constraints_satisfied


def test_blocked_old_request_does_not_become_a_virtual_red_signal() -> None:
    projector = _projector()
    old = _request(
        "old",
        "E_L",
        "-66_3",
        eta=5.2,
        distance=2.0,
        request_time=0.0,
    )
    later_conflict = _request(
        "later_conflict",
        "N_S",
        "-30_1",
        eta=5.2,
        distance=2.0,
        request_time=4.0,
    )
    compatible = _request(
        "compatible",
        "E_R",
        "-66_0",
        eta=5.2,
        distance=2.0,
        request_time=4.0,
    )
    statutory_hdv = ReservationWindow(
        vehicle_id="hdv",
        movement_id="N_L",
        entry_time=5.0,
        exit_time=5.0,
        natural_entry_time=5.0,
        source="statutory_hdv",
        lane_id="-30_3",
        blocks_until_vehicle_clears=True,
    )

    requests = (old, later_conflict, compatible)
    plan = projector.project(
        teacher_joint_action(requests, simulation_time=5.0),
        requests=requests,
        fixed_occupancies=(statutory_hdv,),
    )

    assert plan.passage_for("old") is None
    assert plan.passage_for("later_conflict") is not None
    assert plan.passage_for("compatible") is not None
    assert plan.service_order_barrier_vehicle_ids == ()
    assert plan.service_order_inversion_count == 0


def test_committed_executable_request_is_not_blocked_by_unsafe_older_request() -> None:
    projector = _projector()
    earlier = _request(
        "earlier",
        "N_S",
        "-30_1",
        eta=5.2,
        distance=2.0,
        request_time=0.0,
    )
    blocked_old = _request(
        "blocked_old",
        "E_L",
        "-66_3",
        eta=5.2,
        distance=2.0,
        request_time=1.0,
    )
    statutory_hdv = ReservationWindow(
        vehicle_id="hdv",
        movement_id="N_L",
        entry_time=5.0,
        exit_time=5.0,
        natural_entry_time=5.0,
        source="statutory_hdv",
        lane_id="-30_3",
        blocks_until_vehicle_clears=True,
    )
    requests = (earlier, blocked_old)
    committed = CoordinatedVehiclePassage(
        vehicle_id="earlier",
        movement_id="N_S",
        lane_id="-30_1",
        target_stopline_time=5.0,
        target_crossing_speed=8.0,
        earliest_arrival_time=5.0,
        latest_no_stop_arrival_time=5.0,
        requires_stop=True,
        priority=1.0,
        projection_delay_seconds=0.0,
        source="test_exact_gap_immediate_commitment",
    )

    plan = projector.project(
        teacher_joint_action(requests, simulation_time=5.0),
        requests=requests,
        fixed_occupancies=(statutory_hdv,),
        committed_passages=(committed,),
    )

    assert plan.passage_for("earlier") == committed
    assert plan.passage_for("blocked_old") is None
    assert plan.service_order_barrier_vehicle_ids == ()
    assert plan.all_hard_constraints_satisfied


@pytest.mark.parametrize("exempt_vehicle_id", ("old", "later_conflict"))
def test_immediate_commitment_can_exempt_a_fixed_service_order_pair(
    exempt_vehicle_id: str,
) -> None:
    projector = _projector()
    old = _request(
        "old",
        "E_L",
        "-66_3",
        eta=5.2,
        distance=2.0,
        request_time=0.0,
    )
    later_conflict = _request(
        "later_conflict",
        "N_S",
        "-30_1",
        eta=5.2,
        distance=2.0,
        request_time=4.0,
    )
    committed = CoordinatedVehiclePassage(
        vehicle_id="later_conflict",
        movement_id="N_S",
        lane_id="-30_1",
        target_stopline_time=5.0,
        target_crossing_speed=8.0,
        earliest_arrival_time=5.0,
        latest_no_stop_arrival_time=5.0,
        requires_stop=True,
        priority=1.0,
        projection_delay_seconds=0.0,
        source="test_exact_gap_immediate_commitment",
    )
    requests = (old, later_conflict)
    action = teacher_joint_action(requests, simulation_time=5.0)

    plan = projector.project(
        action,
        requests=requests,
        committed_passages=(committed,),
        service_order_exempt_vehicle_ids={exempt_vehicle_id},
    )

    assert plan.passage_for("later_conflict") == committed
    assert plan.passage_for("old") is not None
    assert plan.passage_for("old").target_stopline_time > committed.target_stopline_time
    assert plan.service_order_inversion_count == 0


def test_service_order_exemption_rejects_unknown_vehicle() -> None:
    request = _request("old", "E_L", "-66_3", eta=5.2, distance=2.0)

    with pytest.raises(ValueError, match="unknown ICVs"):
        _projector().project(
            teacher_joint_action((request,), simulation_time=5.0),
            requests=(request,),
            service_order_exempt_vehicle_ids={"missing"},
        )


def test_nonexempt_protected_request_still_prevents_priority_inversion() -> None:
    projector = _projector()
    old = _request(
        "old",
        "E_L",
        "-66_3",
        eta=5.2,
        distance=2.0,
        request_time=0.0,
    )
    later = _request(
        "later",
        "N_S",
        "-30_1",
        eta=5.2,
        distance=2.0,
        request_time=4.0,
    )

    plan = projector.project(
        JointCoordinationAction(
            simulation_time=5.0,
            intents=(
                VehiclePassageIntent("later", 1.0, 5.2, 8.0),
                VehiclePassageIntent("old", 0.0, 5.2, 8.0),
            ),
            source="adversarial_priority",
        ),
        requests=(old, later),
    )

    assert plan.passage_for("old") is not None
    assert plan.passage_for("later") is not None
    assert (
        plan.passage_for("old").target_stopline_time
        <= plan.passage_for("later").target_stopline_time
    )
    assert plan.service_order_inversion_count == 0


def test_exemption_is_conflict_local_and_keeps_hard_pet_projection() -> None:
    projector = _projector()
    old = _request(
        "old",
        "E_L",
        "-66_3",
        eta=5.2,
        distance=2.0,
        request_time=0.0,
    )
    later = _request(
        "later",
        "N_S",
        "-30_1",
        eta=5.2,
        distance=2.0,
        request_time=4.0,
    )

    plan = projector.project(
        teacher_joint_action((old, later), simulation_time=5.0),
        requests=(old, later),
        service_order_exempt_vehicle_ids={"old"},
    )

    assert plan.all_hard_constraints_satisfied
    assert all(row.pet_seconds >= 2.0 - 1.0e-9 for row in plan.conflict_schedule)


def test_exemption_only_changes_service_order_not_capacity_or_membership() -> None:
    projector = _projector()
    requests = (
        _request("old", "E_L", "-66_3", eta=5.2, distance=2.0),
        _request(
            "later",
            "N_S",
            "-30_1",
            eta=5.2,
            distance=2.0,
            request_time=4.0,
        ),
    )

    plan = projector.project(
        teacher_joint_action(requests, simulation_time=5.0),
        requests=requests,
        service_order_exempt_vehicle_ids={"old"},
    )

    assert {passage.vehicle_id for passage in plan.passages} == {
        "old",
        "later",
    }


def test_stopped_vehicle_at_line_gets_current_release_time_not_moving_target() -> None:
    projector = _projector()
    request = ICVRequest(
        vehicle_id="stopped",
        movement_id="E_S",
        approach="E",
        turn="S",
        lane_id="-66_1",
        distance_to_stop_line=0.4,
        speed=0.0,
        request_time=0.0,
        waiting_time=5.0,
        estimated_arrival_time=10.6,
        downstream_available=True,
        inside_conflict_zone=False,
    )

    plan = projector.project(
        teacher_joint_action((request,), simulation_time=10.0),
        requests=(request,),
    )

    passage = plan.passage_for("stopped")
    assert passage is not None
    assert passage.target_stopline_time == pytest.approx(10.0)
    assert passage.requires_stop


def test_recovered_vehicle_replaces_its_stale_native_occupancy() -> None:
    projector = _projector()
    request = _request("recovered", "E_S", "-66_1", eta=5.0)
    stale_native_prediction = ReservationWindow(
        vehicle_id="recovered",
        movement_id="E_S",
        entry_time=4.8,
        exit_time=6.8,
        natural_entry_time=4.8,
        lane_id="-66_1",
        source="sumo_native_icv",
        occupancy_is_conflict_interval=True,
    )

    plan = projector.project(
        teacher_joint_action((request,), simulation_time=0.0),
        requests=(request,),
        fixed_occupancies=(stale_native_prediction,),
    )

    passage = plan.passage_for("recovered")
    assert passage is not None
    assert passage.target_stopline_time == pytest.approx(5.0)
    assert plan.all_hard_constraints_satisfied


def test_committed_passage_is_preserved_while_conflicting_icv_is_reprojected() -> None:
    projector = _projector()
    committed_request = _request("committed", "E_S", "-66_1", eta=0.0, distance=0.1)
    other_request = _request("other", "N_S", "-30_1", eta=0.0, distance=0.1)
    action = teacher_joint_action(
        (committed_request, other_request), simulation_time=0.0
    )
    committed = CoordinatedVehiclePassage(
        vehicle_id="committed",
        movement_id="E_S",
        lane_id="-66_1",
        target_stopline_time=0.0,
        target_crossing_speed=6.0,
        earliest_arrival_time=0.0,
        latest_no_stop_arrival_time=0.0,
        requires_stop=True,
        priority=1.0,
        projection_delay_seconds=0.0,
        source="test_immediate_commitment",
    )

    plan = projector.project(
        action,
        requests=(committed_request, other_request),
        committed_passages=(committed,),
    )

    assert plan.passage_for("committed") == committed
    other = plan.passage_for("other")
    assert other is not None
    assert other.target_stopline_time > committed.target_stopline_time
    assert plan.all_hard_constraints_satisfied


def test_stopped_hdv_is_probabilistic_not_a_sliding_deterministic_window() -> None:
    stopped = ReservationWindow(
        vehicle_id="stopped_hdv",
        movement_id="N_L",
        entry_time=5.0,
        exit_time=7.0,
        natural_entry_time=5.0,
        source="sumo_native_hdv",
    )
    moving = ReservationWindow(
        vehicle_id="moving_hdv",
        movement_id="S_L",
        entry_time=4.0,
        exit_time=6.0,
        natural_entry_time=4.0,
        source="sumo_native_hdv",
    )

    fixed, probabilistic = deterministic_joint_occupancies(
        (stopped, moving),
        vehicle_states={
            "stopped_hdv": SimpleNamespace(
                vehicle_type="HDV", speed=0.0, inside_target_junction=False
            ),
            "moving_hdv": SimpleNamespace(
                vehicle_type="HDV", speed=2.0, inside_target_junction=False
            ),
        },
    )

    assert fixed == (moving,)
    assert probabilistic == ("stopped_hdv",)


def test_every_moving_approaching_hdv_remains_a_physical_occupancy() -> None:
    yield_capable = ReservationWindow(
        vehicle_id="yield_capable",
        movement_id="W_L",
        entry_time=5.0,
        exit_time=7.0,
        natural_entry_time=5.0,
        source="sumo_native_hdv",
    )
    unavoidable = ReservationWindow(
        vehicle_id="unavoidable",
        movement_id="S_S",
        entry_time=4.0,
        exit_time=6.0,
        natural_entry_time=4.0,
        source="sumo_native_hdv",
    )

    fixed, probabilistic = deterministic_joint_occupancies(
        (yield_capable, unavoidable),
        vehicle_states={
            "yield_capable": SimpleNamespace(
                vehicle_type="HDV", speed=8.0, inside_target_junction=False
            ),
            "unavoidable": SimpleNamespace(
                vehicle_type="HDV", speed=8.0, inside_target_junction=False
            ),
        },
        hard_approaching_hdv_ids={"unavoidable"},
    )

    assert fixed == (yield_capable, unavoidable)
    assert probabilistic == ()


def test_stopped_legal_priority_hdv_remains_a_hard_occupancy() -> None:
    stopped = ReservationWindow(
        vehicle_id="priority_hdv",
        movement_id="S_S",
        entry_time=4.0,
        exit_time=7.0,
        natural_entry_time=4.0,
        source="sumo_native_hdv",
    )

    fixed, probabilistic = deterministic_joint_occupancies(
        (stopped,),
        vehicle_states={
            "priority_hdv": SimpleNamespace(
                vehicle_type="HDV", speed=0.0, inside_target_junction=False
            )
        },
        hard_approaching_hdv_ids={"priority_hdv"},
    )

    assert len(fixed) == 1
    assert fixed[0].vehicle_id == stopped.vehicle_id
    assert probabilistic == ()
    assert fixed[0].blocks_until_vehicle_clears


def test_joint_hdv_follower_is_queue_causal_not_an_independent_occupancy() -> None:
    controller = object.__new__(JointCoordinationController)
    leader = SimpleNamespace(
        vehicle_id="icv_queue_head",
        vehicle_type="ICV",
        movement_id="N_L",
        edge_id="incoming_n",
        lane_id="incoming_n_3",
        inside_target_junction=False,
        distance_to_stop_line=2.0,
    )
    follower = SimpleNamespace(
        vehicle_id="hdv_follower",
        vehicle_type="HDV",
        movement_id="N_L",
        edge_id="incoming_n",
        lane_id="incoming_n_3",
        inside_target_junction=False,
        distance_to_stop_line=9.5,
    )
    controller.rule_config = {
        "coordination": {"joint_queue_causal_hdv_maximum_leader_gap_m": 12.0}
    }
    controller.state_by_vehicle = {
        leader.vehicle_id: leader,
        follower.vehicle_id: follower,
    }
    controller.leader_info_by_vehicle = {follower.vehicle_id: (leader.vehicle_id, 2.5)}

    assert controller._hdv_is_causally_blocked_for_conflict_prediction(follower)
    assert controller._joint_queue_occluded_hdv_ids() == {follower.vehicle_id}


def test_immediate_commitment_ignores_only_lane_pair_cleared_inside_hdv() -> None:
    controller = object.__new__(JointCoordinationController)
    inside_hdv = SimpleNamespace(vehicle_type="HDV", inside_target_junction=True)
    controller.state_by_vehicle = {"inside_hdv": inside_hdv}
    controller._inside_vehicle_has_cleared_pair_conflict = (
        lambda *, ego, other, libsumo: bool(
            ego is not None and other is inside_hdv and libsumo == "sumo"
        )
    )
    occupancy = ReservationWindow(
        vehicle_id="inside_hdv",
        movement_id="S_S",
        entry_time=1.0,
        exit_time=7.0,
        natural_entry_time=1.0,
    )

    assert controller._inside_hdv_occupancy_cleared_for_immediate_commitment(
        occupancy=occupancy,
        ego=SimpleNamespace(vehicle_id="ego"),
        libsumo="sumo",
    )

    controller.state_by_vehicle["inside_hdv"] = SimpleNamespace(
        vehicle_type="HDV", inside_target_junction=False
    )
    assert not controller._inside_hdv_occupancy_cleared_for_immediate_commitment(
        occupancy=occupancy,
        ego=SimpleNamespace(vehicle_id="ego"),
        libsumo="sumo",
    )


def test_joint_roadside_refreshes_native_hdv_service_before_projection() -> None:
    controller = object.__new__(JointCoordinationController)
    controller.roadside = SimpleNamespace(last_decision_time=-1.0)
    controller.joint_config = SimpleNamespace(control_interval_seconds=0.2)
    controller.phase_decision_count = 0
    controller.safe_gap_override_vehicle_ids = set()
    controller.safe_gap_diagnostics_by_vehicle = {}
    controller.safe_gap_non_displaceable_ids_by_vehicle = {}
    controller.sumo_native_deferred_vehicle_ids = set()
    calls: list[tuple[str, float]] = []

    controller._update_native_hdv_service_protection = lambda now: calls.append(
        ("service", now)
    )
    controller._adopt_joint_native_hdv_service_revocations = (
        lambda now: calls.append(("adopt", now)) or False
    )
    controller._release_expired_reservation_replan_waits = lambda now: calls.append(
        ("release", now)
    )

    class ProjectionReached(RuntimeError):
        pass

    def stop_before_projection(now: float) -> None:
        calls.append(("projection", now))
        raise ProjectionReached

    controller._maintain_joint_native_fallbacks = stop_before_projection

    with pytest.raises(ProjectionReached):
        controller.decide_roadside(1.0)

    assert calls == [
        ("service", 1.0),
        ("adopt", 1.0),
        ("release", 1.0),
        ("projection", 1.0),
    ]


def test_joint_roadside_revalidates_after_vlm_tightens_pet(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller = object.__new__(JointCoordinationController)
    controller.roadside = SimpleNamespace(last_decision_time=-1.0)
    controller.joint_config = JointCoordinationConfig(
        maximum_controlled_icvs=1,
        control_interval_seconds=0.2,
    )
    controller.phase_decision_count = 0
    controller.safe_gap_override_vehicle_ids = set()
    controller.safe_gap_diagnostics_by_vehicle = {}
    controller.safe_gap_non_displaceable_ids_by_vehicle = {}
    controller.sumo_native_deferred_vehicle_ids = set()
    controller.joint_stopped_hdv_probabilistic_steps = 0
    controller.current_joint_plan = None
    controller.current_joint_guidance = VLMGuidance()
    controller.current_joint_diffusion_assessment = None
    controller.reservation_manager = _projector().reservation_manager
    controller._base_joint_reservation_config = controller.reservation_manager.config
    base_pet = controller.reservation_manager.config.minimum_pet
    controller.safety_gate = SafetyGate(
        SafetyGateConfig(minimum_ttc=1.5, minimum_pet=1.5)
    )
    controller._base_joint_safety_config = controller.safety_gate.config
    controller.joint_vlm_guidance_step_count = 0
    controller.joint_vlm_nondefault_step_count = 0
    controller.joint_effective_collision_threshold_multiplier = 1.0
    controller.joint_effective_reward_multipliers = {}
    request = _request("icv", "S_S", "-54_1", eta=6.0)
    observed_pet: list[float] = []

    monkeypatch.setattr(
        controller, "_update_native_hdv_service_protection", lambda *_: None
    )
    monkeypatch.setattr(
        controller, "_adopt_joint_native_hdv_service_revocations", lambda *_: False
    )
    monkeypatch.setattr(
        controller, "_release_expired_reservation_replan_waits", lambda *_: None
    )
    monkeypatch.setattr(controller, "_maintain_joint_native_fallbacks", lambda *_: None)
    monkeypatch.setattr(
        controller, "_record_joint_replay_execution_events", lambda: None
    )
    monkeypatch.setattr(
        controller,
        "_reconcile_missed_reservations",
        lambda *_args, **_kwargs: None,
    )

    def revalidate(*_args: object, **_kwargs: object):
        observed_pet.append(controller.reservation_manager.config.minimum_pet)
        return [request], [], ()

    monkeypatch.setattr(controller, "_joint_revalidated_projection_inputs", revalidate)
    scene = SimpleNamespace(icv_slot_vehicle_ids=(request.vehicle_id,))
    monkeypatch.setattr(
        controller, "_encode_joint_scene", lambda *_args, **_kwargs: scene
    )
    monkeypatch.setattr(controller, "_perceived_states", lambda: {})
    monkeypatch.setattr(
        controller,
        "_joint_vlm_guidance",
        lambda _context: VLMGuidance(minimum_pet_delta=0.5),
    )

    class GuidanceApplied(RuntimeError):
        pass

    class StopBeforeActor:
        def select(self, _context: object) -> object:
            raise GuidanceApplied

    controller.joint_intent_provider = StopBeforeActor()
    controller.joint_model_error_count = 0
    controller.joint_model_errors = []
    monkeypatch.setattr(
        TeacherJointIntentProvider,
        "select",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(GuidanceApplied),
    )

    with pytest.raises(GuidanceApplied):
        controller.decide_roadside(1.0)

    assert observed_pet == [base_pet, base_pet + 0.5]


def test_joint_execution_delegates_plan_bounded_native_checks(monkeypatch) -> None:
    controller = object.__new__(JointCoordinationController)
    calls: list[tuple[str, object]] = []

    monkeypatch.setattr(
        RuleController,
        "_authorized_sumo_native_arbitration_allowed",
        lambda self, **kwargs: calls.append(("arbitration", kwargs)) or True,
    )
    monkeypatch.setattr(
        RuleController,
        "_native_hdv_service_holds_icv",
        lambda self, state: calls.append(("service", state)) or True,
    )

    assert controller._authorized_sumo_native_arbitration_allowed(proof="exact")
    state = SimpleNamespace(vehicle_id="icv")
    assert controller._native_hdv_service_holds_icv(state)
    assert calls == [
        ("arbitration", {"proof": "exact"}),
        ("service", state),
    ]


def test_joint_native_hdv_service_arbitration_bypasses_upstream_hold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller = object.__new__(JointCoordinationController)
    controller.joint_native_fallback_vehicle_ids = {"icv"}
    controller.joint_native_fallback_reason_by_vehicle = {
        "icv": JOINT_NATIVE_HDV_SERVICE_ARBITRATION_REASON
    }
    controller.native_hdv_service_wait_vehicle_ids = {"icv"}
    monkeypatch.setattr(
        RuleController,
        "_native_hdv_service_holds_icv",
        lambda self, state: True,
    )

    assert not controller._native_hdv_service_holds_icv(
        SimpleNamespace(vehicle_id="icv")
    )
    assert "icv" not in controller.native_hdv_service_wait_vehicle_ids


def test_service_revoke_enters_joint_native_arbitration_before_request_filter() -> None:
    controller = object.__new__(JointCoordinationController)
    controller.grant_manager = SimpleNamespace(
        grants={
            "grant": SimpleNamespace(
                vehicle_id="icv",
                revoke_reason="native_hdv_service_protection",
            )
        }
    )
    controller.native_hdv_service_recovery_vehicle_ids = {"icv"}
    controller.joint_native_fallback_vehicle_ids = set()
    controller.reservation_replan_wait_vehicle_ids = {"icv"}
    controller.reservation_replan_not_before = {"icv": 80.2}
    controller.sumo_native_ungranted_vehicle_ids = set()
    controller.sumo_native_delegated_at = {}
    controller.joint_native_fallback_reason_by_vehicle = {}
    controller.joint_native_fallback_reason_counts = Counter()
    controller.joint_native_hdv_service_arbitration_vehicle_ids = set()
    controller.no_regret_deferred_vehicle_ids_ever = set()
    controller.native_hdv_service_events = []
    controller.joint_native_hdv_service_arbitration_count = 0
    controller.joint_native_fallback_count = 0
    controller._joint_native_hdv_service_arbitration_candidate = (
        lambda vehicle_id: vehicle_id == "icv"
    )

    changed = controller._adopt_joint_native_hdv_service_revocations(80.0)

    assert changed
    assert controller.joint_native_fallback_vehicle_ids == {"icv"}
    assert controller.sumo_native_ungranted_vehicle_ids == {"icv"}
    assert controller.sumo_native_delegated_at == {"icv": 80.0}
    assert controller.reservation_replan_wait_vehicle_ids == set()
    assert controller.reservation_replan_not_before == {}
    assert controller.joint_native_fallback_reason_by_vehicle == {
        "icv": JOINT_NATIVE_HDV_SERVICE_ARBITRATION_REASON
    }
    assert controller.joint_native_fallback_reason_counts == Counter(
        {JOINT_NATIVE_HDV_SERVICE_ARBITRATION_REASON: 1}
    )
    assert controller.joint_native_hdv_service_arbitration_vehicle_ids == {"icv"}
    assert controller.joint_native_hdv_service_arbitration_count == 1
    assert controller.joint_native_fallback_count == 1
    assert controller.native_hdv_service_events[-1]["action"] == (
        "adopt_joint_native_arbitration_after_service_revoke"
    )


def test_service_revoke_retains_atomic_wait_under_v26_default_contract() -> None:
    controller = object.__new__(JointCoordinationController)
    controller.rule_config = {"coordination": {}}
    controller.state_by_vehicle = {
        "icv": SimpleNamespace(
            vehicle_id="icv",
            vehicle_type="ICV",
            movement_id="N_L",
            inside_target_junction=False,
        )
    }
    controller.request_manager = SimpleNamespace(
        get=lambda vehicle_id: (
            _request("icv", "N_L", "incoming_n_3", eta=8.0, distance=24.0)
            if vehicle_id == "icv"
            else None
        )
    )
    controller.grant_manager = SimpleNamespace(
        grants={
            "grant": SimpleNamespace(
                vehicle_id="icv",
                revoke_reason="native_hdv_service_protection",
            )
        }
    )
    controller.native_hdv_service_recovery_vehicle_ids = {"icv"}
    controller.joint_native_fallback_vehicle_ids = set()
    controller.reservation_replan_wait_vehicle_ids = {"icv"}
    controller.reservation_replan_not_before = {"icv": 80.2}
    controller.sumo_native_ungranted_vehicle_ids = set()
    controller.sumo_native_delegated_at = {}
    controller.joint_native_fallback_reason_by_vehicle = {}
    controller.joint_native_fallback_reason_counts = Counter()
    controller.joint_native_hdv_service_arbitration_vehicle_ids = set()
    controller.no_regret_deferred_vehicle_ids_ever = set()
    controller.native_hdv_service_events = []
    controller.joint_native_hdv_service_arbitration_count = 0
    controller.joint_native_fallback_count = 0
    controller._protected_native_hdv_conflict_vehicle_ids = (
        lambda _movement_id, **_kwargs: ("hdv",)
    )
    controller._native_handoff_has_conflicting_icv = lambda _request: False

    changed = controller._adopt_joint_native_hdv_service_revocations(80.0)

    assert not changed
    assert controller.reservation_replan_wait_vehicle_ids == {"icv"}
    assert controller.reservation_replan_not_before == {"icv": 80.2}
    assert controller.joint_native_fallback_vehicle_ids == set()
    assert controller.sumo_native_ungranted_vehicle_ids == set()


def test_v26_service_debt_blocks_consecutive_hdv_service_until_icv_recovery(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller = object.__new__(JointCoordinationController)
    controller.v26_residual_control_enabled = True
    controller.rule_config = {
        "request": {"control_zone_distance": 80.0},
        "coordination": {"native_hdv_service_recovery_debt_maximum_distance_m": 80.0},
    }
    controller.native_hdv_service_recovery_vehicle_ids = {"recovery_icv"}
    controller.joint_native_fallback_vehicle_ids = set()
    controller.state_by_vehicle = {
        "recovery_icv": SimpleNamespace(
            vehicle_id="recovery_icv",
            vehicle_type="ICV",
            movement_id="N_L",
            inside_target_junction=False,
            distance_to_stop_line=12.0,
        )
    }
    request = _request("recovery_icv", "N_L", "incoming_n_3", eta=8.0, distance=12.0)
    controller.request_manager = SimpleNamespace(
        get=lambda vehicle_id: request if vehicle_id == "recovery_icv" else None
    )
    controller.reservation_manager = SimpleNamespace(
        movements_conflict=lambda left, right: (left, right) == ("N_L", "E_S")
    )
    monkeypatch.setattr(
        RuleController,
        "_native_hdv_service_recovery_blockers",
        lambda self, _movement, *, simulation_time: ("existing_blocker",),
    )

    blockers = controller._native_hdv_service_recovery_blockers(
        "E_S", simulation_time=20.0
    )

    assert blockers == ("existing_blocker", "recovery_icv")
    controller.joint_native_fallback_vehicle_ids.add("recovery_icv")
    assert controller._native_hdv_service_recovery_blockers(
        "E_S", simulation_time=20.0
    ) == ("existing_blocker",)


def test_joint_native_completion_does_not_add_a_second_hdv_wait(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller = object.__new__(JointCoordinationController)
    controller.joint_native_fallback_vehicle_ids = {"icv"}
    controller.current_joint_projection_native_approach_vehicle_ids = set()
    state = SimpleNamespace(vehicle_id="icv")
    monkeypatch.setattr(
        RuleController,
        "_ungranted_conflicting_hdv_yield_required",
        lambda _self, _state, _conflicts: True,
    )

    assert not controller._ungranted_conflicting_hdv_yield_required(state, ("hdv",))

    controller.joint_native_fallback_vehicle_ids.clear()
    assert controller._ungranted_conflicting_hdv_yield_required(state, ("hdv",))

    controller.current_joint_projection_native_approach_vehicle_ids.add("icv")
    assert not controller._ungranted_conflicting_hdv_yield_required(state, ("hdv",))


def test_joint_rejected_hdv_only_passage_keeps_rolling_request_active() -> None:
    controller = object.__new__(JointCoordinationController)
    request = _request("icv", "N_L", "incoming_n_3", eta=8.0, distance=48.0)
    icv = SimpleNamespace(
        vehicle_id="icv",
        vehicle_type="ICV",
        movement_id="N_L",
        lane_id="incoming_n_3",
        inside_target_junction=False,
    )
    hdv = SimpleNamespace(
        vehicle_id="hdv",
        vehicle_type="HDV",
        movement_id="E_S",
        lane_id="incoming_e_1",
        inside_target_junction=True,
    )
    controller.rule_config = {"coordination": {}}
    controller.state_by_vehicle = {"icv": icv, "hdv": hdv}
    controller.request_manager = SimpleNamespace(
        get=lambda vehicle_id: request if vehicle_id == "icv" else None
    )
    controller.reservation_manager = SimpleNamespace(
        movements_conflict=lambda first, second: {first, second} == {"N_L", "E_S"}
    )
    controller.current_joint_hard_occupancy_ids = frozenset({"hdv"})
    controller._native_handoff_has_conflicting_icv = lambda _request: False
    controller._joint_native_hdv_service_arbitration_candidate = (
        lambda _vehicle_id: False
    )
    controller.execution_right_vehicle_ids = set()
    controller.crossing_commitment_vehicle_ids = set()
    controller.crossing_authorized_vehicle_ids = set()
    controller.reservation_entry_right_until = {}
    controller.joint_native_fallback_vehicle_ids = set()
    controller.reservation_replan_wait_vehicle_ids = {"icv"}
    controller.reservation_replan_not_before = {"icv": 9.0}
    controller.sumo_native_ungranted_vehicle_ids = set()
    controller.sumo_native_delegated_at = {}
    controller.joint_projection_native_approach_vehicle_steps = 0
    controller.joint_projection_native_approach_vehicle_ids = set()
    controller._joint_projection_native_approach_samples = set()
    controller.joint_native_hdv_service_arbitration_count = 0
    controller.joint_native_hdv_service_arbitration_vehicle_ids = set()
    controller.joint_native_fallback_reason_by_vehicle = {}
    controller.joint_native_fallback_reason_counts = Counter()
    controller.no_regret_deferred_vehicle_ids_ever = set()
    controller.joint_projection_hold_vehicle_steps = 0
    controller.joint_projection_hold_vehicle_ids = set()
    controller.joint_native_fallback_count = 0
    controller.joint_failed_yield_service_priority_vehicle_ids = set()
    plan = JointCoordinationPlan(
        simulation_time=8.0,
        passages=(),
        rejected_vehicle_ids=("icv",),
        conflict_schedule=(),
        all_hard_constraints_satisfied=True,
        no_stop_vehicle_count=0,
        source="test_hdv_horizon_block",
    )

    assert controller._joint_rejected_hdv_native_approach_candidate("icv")
    changed = controller._adopt_nonexecutable_joint_passages(plan, simulation_time=8.0)

    assert not changed
    assert controller.reservation_replan_wait_vehicle_ids == set()
    assert controller.reservation_replan_not_before == {}
    assert controller.current_joint_projection_native_approach_vehicle_ids == {"icv"}
    assert controller.joint_projection_native_approach_vehicle_ids == {"icv"}
    assert controller.joint_projection_native_approach_vehicle_steps == 1
    assert controller.joint_projection_hold_vehicle_steps == 0

    controller.joint_failed_yield_service_priority_vehicle_ids.add("icv")
    assert not controller._joint_rejected_hdv_native_approach_candidate("icv")


def test_joint_rejected_hdv_only_pair_uses_fixed_native_arbitration() -> None:
    controller = object.__new__(JointCoordinationController)
    request = _request("icv", "E_R", "-66_0", eta=5.0)
    state = SimpleNamespace(
        vehicle_id="icv",
        vehicle_type="ICV",
        movement_id="E_R",
        inside_target_junction=False,
    )
    controller.rule_config = {
        "coordination": {"joint_native_hdv_service_sumo_arbitration": True}
    }
    controller.state_by_vehicle = {"icv": state}
    controller.request_manager = SimpleNamespace(
        get=lambda vehicle_id: request if vehicle_id == "icv" else None
    )
    controller._protected_native_hdv_conflict_vehicle_ids = (
        lambda movement_id, **_kwargs: ("hdv",) if movement_id == "E_R" else ()
    )
    controller._native_handoff_has_conflicting_icv = lambda candidate: False

    assert controller._joint_native_hdv_service_arbitration_candidate("icv")

    controller._native_handoff_has_conflicting_icv = lambda candidate: True
    assert not controller._joint_native_hdv_service_arbitration_candidate("icv")


def test_joint_staged_vehicle_reclaims_continuously_verified_idle_gap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller = object.__new__(JointCoordinationController)
    controller.joint_config = JointCoordinationConfig()
    controller.rule_config = {
        "coordination": {"safe_gap_advance_distance_m": 3.0},
        "integration": {
            "sumo_native_priority_authority": True,
            "sumo_native_safe_handoff_speed_threshold": 2.0,
            "joint_stopped_safe_gap_reclaim_seconds": 0.2,
        },
    }
    passage = CoordinatedVehiclePassage(
        vehicle_id="icv",
        movement_id="N_S",
        lane_id="incoming_0",
        target_stopline_time=8.0,
        target_crossing_speed=8.0,
        earliest_arrival_time=5.0,
        latest_no_stop_arrival_time=None,
        requires_stop=True,
        priority=1.0,
        projection_delay_seconds=3.0,
    )
    controller.current_joint_plan = JointCoordinationPlan(
        simulation_time=5.0,
        passages=(passage,),
        rejected_vehicle_ids=(),
        conflict_schedule=(),
        all_hard_constraints_satisfied=True,
        no_stop_vehicle_count=0,
        source="test",
    )
    controller.crossing_authorized_vehicle_ids = set()
    controller.execution_right_vehicle_ids = set()
    controller.crossing_commitment_vehicle_ids = set()
    controller.reservation_entry_right_until = {}
    controller.joint_stopped_safe_gap_open_since = {}
    controller.joint_stopped_safe_gap_reclaim_count = 0
    controller.joint_stopped_safe_gap_reclaim_vehicle_ids = set()
    controller._verified_native_gap_margin_satisfied = lambda _context: True
    controller._longitudinal_leader_info = lambda _state: (None, None)
    controller._joint_stopped_safe_gap_schedule_open = lambda **_kwargs: True
    state = SimpleNamespace(
        vehicle_id="icv",
        speed=0.0,
        distance_to_stop_line=0.1,
        inside_target_junction=False,
    )
    request = replace(
        _request("icv", "N_S", "incoming_0", eta=5.0),
        speed=0.0,
        distance_to_stop_line=0.1,
    )
    grant = SimpleNamespace(
        phase_id="reservation_timeline",
        reserved_entry_time=8.0,
        valid_at=lambda _now: True,
    )
    context = SafetyContext(
        downstream_available=True,
        exact_junction_foes_available=True,
        native_priority_open=False,
    )
    safety = SimpleNamespace(allowed=True)
    base_calls: list[float] = []
    monkeypatch.setattr(
        RuleController,
        "_release_verified_native_gap",
        lambda self, **kwargs: base_calls.append(kwargs["simulation_time"]) or True,
    )

    assert not controller._release_verified_native_gap(
        state=state,
        request=request,
        grant=grant,
        context=context,
        immediate_safety=safety,
        simulation_time=5.0,
    )
    assert controller._release_verified_native_gap(
        state=state,
        request=request,
        grant=grant,
        context=context,
        immediate_safety=safety,
        simulation_time=5.2,
    )
    assert base_calls == [5.2]
    assert controller.joint_stopped_safe_gap_reclaim_count == 1
    assert controller.joint_stopped_safe_gap_reclaim_vehicle_ids == {"icv"}
    assert controller.joint_stopped_safe_gap_open_since == {}

    unsafe_context = SafetyContext(
        downstream_available=True,
        exact_junction_foes_available=True,
        native_priority_open=False,
        physical_icv_conflict_vehicle_ids=("other_icv",),
    )
    assert not controller._release_verified_native_gap(
        state=state,
        request=request,
        grant=grant,
        context=unsafe_context,
        immediate_safety=safety,
        simulation_time=5.4,
    )
    assert base_calls == [5.2]


def test_joint_empty_gap_priority_override_rejects_every_dynamic_conflict() -> None:
    controller = object.__new__(JointCoordinationController)
    empty = SafetyContext(
        native_priority_open=False,
        exact_junction_foes_available=True,
    )

    assert controller._verified_native_gap_priority_authority_allows(empty)
    assert not controller._verified_native_gap_priority_authority_allows(
        replace(empty, exact_junction_foes_available=False)
    )
    assert not controller._verified_native_gap_priority_authority_allows(
        replace(empty, conflict_zone_occupied=True)
    )
    for field in (
        "conflicting_vehicle_ids",
        "hdv_conflict_vehicle_ids",
        "physical_hdv_conflict_vehicle_ids",
        "hdv_precedence_vehicle_ids",
        "physical_icv_conflict_vehicle_ids",
    ):
        assert not controller._verified_native_gap_priority_authority_allows(
            replace(empty, **{field: ("conflict",)})
        )


def test_joint_stopped_gap_reclaim_only_displaces_stoppable_younger_icv() -> None:
    controller = object.__new__(JointCoordinationController)
    projector = _projector()
    controller.joint_config = projector.config
    controller.reservation_manager = projector.reservation_manager
    request = replace(
        _request("icv", "N_S", "incoming_0", eta=5.0),
        speed=0.0,
        distance_to_stop_line=0.1,
    )
    blocker = ReservationWindow(
        vehicle_id="other_icv",
        movement_id=request.movement_id,
        lane_id=request.lane_id,
        entry_time=5.0,
        exit_time=11.5,
        natural_entry_time=5.0,
        source="joint_plan",
    )
    controller._active_reservation_windows = lambda _now: [blocker]
    younger_grant = SimpleNamespace(vehicle_id="other_icv")
    controller.grant_manager = SimpleNamespace(
        active_grant_for=lambda vehicle_id, _now: (
            younger_grant if vehicle_id == "other_icv" else None
        )
    )
    controller._grant_is_physically_displaceable = (
        lambda grant, _now: grant is younger_grant
    )
    controller.current_joint_plan = JointCoordinationPlan(
        simulation_time=5.0,
        passages=(
            CoordinatedVehiclePassage(
                vehicle_id="icv",
                movement_id=request.movement_id,
                lane_id=request.lane_id,
                target_stopline_time=5.0,
                target_crossing_speed=4.0,
                earliest_arrival_time=5.0,
                latest_no_stop_arrival_time=None,
                requires_stop=True,
                priority=1.0,
                projection_delay_seconds=0.0,
                source="test",
            ),
            CoordinatedVehiclePassage(
                vehicle_id="other_icv",
                movement_id=request.movement_id,
                lane_id=request.lane_id,
                target_stopline_time=8.0,
                target_crossing_speed=4.0,
                earliest_arrival_time=8.0,
                latest_no_stop_arrival_time=None,
                requires_stop=True,
                priority=0.5,
                projection_delay_seconds=0.0,
                source="test",
            ),
        ),
        rejected_vehicle_ids=(),
        conflict_schedule=(),
        all_hard_constraints_satisfied=True,
        no_stop_vehicle_count=0,
        source="test",
    )

    assert controller._joint_stopped_safe_gap_schedule_open(
        request=request,
        simulation_time=5.0,
    )

    controller._grant_is_physically_displaceable = lambda _grant, _now: False
    assert not controller._joint_stopped_safe_gap_schedule_open(
        request=request,
        simulation_time=5.0,
    )


def test_joint_native_arbitration_transition_is_atomic_and_plan_ordered() -> None:
    controller = object.__new__(JointCoordinationController)
    controller.reservation_manager = _live_pair_manager(("E_S", "N_L"))
    controller.joint_config = SimpleNamespace(traversal_seconds=6.5)
    controller.rule_config = {
        "coordination": {
            "conflict_entry_distance_m": 18.0,
            "conflict_exit_distance_m": 42.0,
            "conflict_occupancy_seconds": 1.5,
        }
    }
    east_request = replace(
        _request("east", "E_S", "east_straight", eta=332.64),
        speed=0.0,
        distance_to_stop_line=2.01,
    )
    north_request = replace(
        _request("north", "N_L", "north_left", eta=335.32),
        speed=0.0,
        distance_to_stop_line=0.16,
    )
    controller.state_by_vehicle = {
        "east": SimpleNamespace(
            vehicle_id="east",
            vehicle_type="ICV",
            movement_id="E_S",
            lane_id="east_straight",
            speed=0.0,
            distance_to_stop_line=2.01,
            inside_target_junction=False,
        ),
        "north": SimpleNamespace(
            vehicle_id="north",
            vehicle_type="ICV",
            movement_id="N_L",
            lane_id="north_left",
            speed=0.0,
            distance_to_stop_line=0.16,
            inside_target_junction=False,
        ),
    }
    east_grant = Grant(
        grant_id="grant_east",
        vehicle_id="east",
        movement_id="E_S",
        phase_id="reservation_timeline",
        issued_time=319.8,
        valid_from=319.8,
        valid_until=350.0,
        reserved_entry_time=332.64,
        reserved_exit_time=339.14,
        reserved_lane_id="east_straight",
    )
    north_grant = Grant(
        grant_id="grant_north",
        vehicle_id="north",
        movement_id="N_L",
        phase_id="reservation_timeline",
        issued_time=330.8,
        valid_from=330.8,
        valid_until=350.0,
        reserved_entry_time=335.32,
        reserved_exit_time=341.82,
        reserved_lane_id="north_left",
    )
    grants = {"east": east_grant, "north": north_grant}
    controller.grant_manager = SimpleNamespace(
        active_grant_for=lambda vehicle_id, _now: grants.get(vehicle_id)
    )
    controller._active_reservation_windows = lambda _now: [
        ReservationWindow(
            vehicle_id=grant.vehicle_id,
            movement_id=grant.movement_id,
            lane_id=grant.reserved_lane_id or "",
            entry_time=float(grant.reserved_entry_time),
            exit_time=float(grant.reserved_exit_time),
            natural_entry_time=float(grant.reserved_entry_time),
            source="joint_plan",
        )
        for grant in grants.values()
    ]
    controller.current_joint_hard_occupancies_by_id = {}
    controller.sumo_native_arbitration_vehicle_ids = set()
    controller._grant_is_physically_displaceable = lambda grant, _now: (
        grant.vehicle_id not in controller.sumo_native_arbitration_vehicle_ids
    )
    controller.current_joint_plan = JointCoordinationPlan(
        simulation_time=330.8,
        passages=(
            CoordinatedVehiclePassage(
                vehicle_id="east",
                movement_id="E_S",
                lane_id="east_straight",
                target_stopline_time=332.64,
                target_crossing_speed=2.31,
                earliest_arrival_time=332.64,
                latest_no_stop_arrival_time=None,
                requires_stop=True,
                priority=0.45,
                projection_delay_seconds=0.0,
                source="test",
            ),
            CoordinatedVehiclePassage(
                vehicle_id="north",
                movement_id="N_L",
                lane_id="north_left",
                target_stopline_time=335.32,
                target_crossing_speed=0.43,
                earliest_arrival_time=331.75,
                latest_no_stop_arrival_time=None,
                requires_stop=True,
                priority=0.49,
                projection_delay_seconds=3.57,
                source="test",
            ),
        ),
        rejected_vehicle_ids=(),
        conflict_schedule=(),
        all_hard_constraints_satisfied=True,
        no_stop_vehicle_count=0,
        source="test",
    )

    # Iteration order cannot let the later N->L passage steal the earlier E->S
    # transaction. The earlier passage may atomically displace the later slot.
    assert not controller._joint_stopped_safe_gap_schedule_open(
        request=north_request,
        simulation_time=330.8,
    )
    assert controller._joint_stopped_safe_gap_schedule_open(
        request=east_request,
        simulation_time=330.8,
    )

    # Once E->S is handed to SUMO, its live trajectory is immutable. The
    # overlapping N->L handoff is rejected rather than paper-retiming E->S.
    controller.sumo_native_arbitration_vehicle_ids.add("east")
    assert not controller._joint_stopped_safe_gap_schedule_open(
        request=north_request,
        simulation_time=330.8,
    )

    # Conflicting movements remain concurrent when their live occupancies meet
    # the unchanged 2.7 s PET requirement.
    controller.state_by_vehicle["north"].distance_to_stop_line = 150.0
    assert controller._joint_stopped_safe_gap_schedule_open(
        request=north_request,
        simulation_time=330.8,
    )


def test_joint_stopped_gap_reclaim_respects_current_hdv_hard_occupancy() -> None:
    controller = object.__new__(JointCoordinationController)
    projector = _projector()
    controller.joint_config = projector.config
    controller.reservation_manager = projector.reservation_manager
    controller._active_reservation_windows = lambda _now: []
    request = replace(
        _request("icv", "W_L", "incoming_w_left", eta=176.2),
        speed=0.0,
        distance_to_stop_line=0.1,
    )
    hdv = ReservationWindow(
        vehicle_id="hdv",
        movement_id="N_L",
        lane_id="incoming_n_left",
        entry_time=176.0,
        exit_time=182.5,
        natural_entry_time=176.0,
        source="joint_fixed_hdv",
    )
    controller.current_joint_hard_occupancies_by_id = {"hdv": hdv}

    assert not controller._joint_stopped_safe_gap_schedule_open(
        request=request,
        simulation_time=176.2,
    )

    controller.current_joint_hard_occupancies_by_id = {
        "hdv": replace(hdv, nonblocking_vehicle_ids=frozenset({"icv"}))
    }
    assert controller._joint_stopped_safe_gap_schedule_open(
        request=request,
        simulation_time=176.2,
    )

    # An HDV-yield label is a prepare-phase ordering hypothesis, not physical
    # free space.  Once this pair reaches the entry boundary, the unlabelled
    # conflict-point schedule must still satisfy the absolute PET floor.
    controller.joint_approaching_hdv_precedence_planning_pairs = {("hdv", "icv")}
    assert not controller._joint_stopped_safe_gap_schedule_open(
        request=request,
        simulation_time=176.2,
    )
    assert controller.joint_conditional_nonblocking_pet_rejection_count == 1
    assert controller.joint_conditional_nonblocking_pet_rejected_pairs == {
        ("hdv", "icv")
    }

    controller.current_joint_plan = JointCoordinationPlan(
        simulation_time=176.2,
        passages=(
            CoordinatedVehiclePassage(
                vehicle_id="icv",
                movement_id="W_L",
                lane_id="incoming_w_left",
                target_stopline_time=176.2,
                target_crossing_speed=4.0,
                earliest_arrival_time=176.2,
                latest_no_stop_arrival_time=None,
                requires_stop=True,
                priority=1.0,
                projection_delay_seconds=0.0,
                source="joint_exact_gap_immediate_commitment",
                predicted_stopline_speed=0.0,
            ),
        ),
        rejected_vehicle_ids=(),
        conflict_schedule=(),
        all_hard_constraints_satisfied=True,
        no_stop_vehicle_count=0,
        source="test",
    )
    assert not controller._joint_stopped_safe_gap_schedule_open(
        request=request,
        simulation_time=176.2,
    )

    # A concrete lane-level nonconflict remains concurrent even when the pair
    # appeared in the historical planning relation set.
    controller.joint_lane_resolved_nonconflict_pairs = {("hdv", "icv")}
    assert controller._joint_stopped_safe_gap_schedule_open(
        request=request,
        simulation_time=176.2,
    )


def test_native_hdv_nonblocking_label_is_rechecked_after_pair_latch_release() -> None:
    controller = object.__new__(JointCoordinationController)
    projector = _projector()
    controller.joint_config = projector.config
    controller.reservation_manager = projector.reservation_manager
    controller.safety_gate = SafetyGate(SafetyGateConfig(minimum_pet=1.5))
    controller.rule_config = {
        "coordination": {
            "minimum_pet": 2.7,
            "safe_gap_minimum_hdv_pet_seconds": 2.7,
        }
    }
    controller.state_by_vehicle = {
        "hdv": SimpleNamespace(
            vehicle_id="hdv",
            vehicle_type="HDV",
            inside_target_junction=True,
        )
    }
    controller.current_joint_plan = None
    controller.current_joint_hard_occupancies_by_id = {
        "hdv": ReservationWindow(
            vehicle_id="hdv",
            movement_id="N_L",
            entry_time=176.0,
            exit_time=182.5,
            natural_entry_time=176.0,
            source="sumo_native_hdv",
            lane_id="incoming_n_left",
            nonblocking_vehicle_ids=frozenset({"icv"}),
        )
    }
    controller.joint_approaching_hdv_yield_pairs = set()
    controller.joint_approaching_hdv_precedence_planning_pairs = set()
    controller.joint_lane_resolved_nonconflict_pairs = set()
    controller.joint_cleared_internal_pair_nonblocking_pairs = set()
    controller.joint_longitudinal_follower_nonblocking_pairs = set()
    controller.joint_conditional_nonblocking_pet_rejection_count = 0
    controller.joint_conditional_nonblocking_pet_rejected_vehicle_ids = set()
    controller.joint_conditional_nonblocking_pet_rejected_pairs = set()

    request = replace(
        _request("icv", "W_L", "incoming_w_left", eta=176.2),
        speed=0.0,
        distance_to_stop_line=0.1,
    )

    # The approaching-yield pair has already been removed because the HDV is
    # inside the junction, but its stale prepare annotation must not bypass the
    # live conflict-point PET check.
    assert not controller._joint_conditional_nonblocking_entry_pet_safe(
        request=request,
        simulation_time=176.2,
        boundary="reservation_entry",
    )
    assert controller.joint_conditional_nonblocking_pet_rejected_pairs == {
        ("hdv", "icv")
    }


def test_joint_grant_consistency_uses_committed_physical_occupancy() -> None:
    controller = object.__new__(JointCoordinationController)
    projector = _projector()
    controller.reservation_manager = projector.reservation_manager
    controller.conflict_matrix = json.loads(
        (PROJECT_ROOT / "data/metadata/junction_82_conflict_matrix.json").read_text(
            encoding="utf-8"
        )
    )
    controller.hard_counters = {
        "duplicate_active_grant_count": 0,
        "conflicting_parallel_grant_count": 0,
    }
    controller.grant_consistency_events = []
    earlier = Grant(
        grant_id="grant_earlier",
        vehicle_id="earlier",
        movement_id="S_L",
        phase_id="reservation_timeline",
        issued_time=170.0,
        valid_from=170.0,
        valid_until=205.0,
        reserved_entry_time=183.6,
        reserved_exit_time=190.1,
        reserved_lane_id="incoming_s_left",
        original_reserved_entry_time=183.6,
        original_reserved_exit_time=190.1,
        predicted_entry_speed_mps=0.0,
        predicted_entry_delay_seconds=1.7,
    )
    later = Grant(
        grant_id="grant_later",
        vehicle_id="later",
        movement_id="W_L",
        phase_id="reservation_timeline",
        issued_time=171.0,
        valid_from=171.0,
        valid_until=205.0,
        reserved_entry_time=186.0,
        reserved_exit_time=192.5,
        reserved_lane_id="incoming_w_left",
        original_reserved_entry_time=186.0,
        original_reserved_exit_time=192.5,
        predicted_entry_speed_mps=6.0,
    )
    controller.grant_manager = SimpleNamespace(
        grants={earlier.grant_id: earlier, later.grant_id: later}
    )
    controller.current_joint_hard_occupancies_by_id = {}

    controller._count_grant_consistency(185.2)
    assert controller.hard_counters["conflicting_parallel_grant_count"] == 1

    controller.hard_counters["conflicting_parallel_grant_count"] = 0
    controller.grant_consistency_events.clear()
    controller.current_joint_hard_occupancies_by_id = {
        "earlier": ReservationWindow(
            vehicle_id="earlier",
            movement_id="S_L",
            entry_time=187.0,
            exit_time=187.5,
            natural_entry_time=187.0,
            source="icv_crossing_commitment",
            lane_id="incoming_s_left",
            occupancy_is_conflict_interval=True,
        )
    }

    controller._count_grant_consistency(185.2)
    assert controller.hard_counters["conflicting_parallel_grant_count"] == 0
    assert not controller.grant_consistency_events


def test_joint_grant_consistency_honors_final_pair_nonblocking_transaction() -> None:
    controller = object.__new__(JointCoordinationController)
    controller.reservation_manager = _projector().reservation_manager
    controller.conflict_matrix = json.loads(
        (PROJECT_ROOT / "data/metadata/junction_82_conflict_matrix.json").read_text(
            encoding="utf-8"
        )
    )
    controller.hard_counters = {
        "duplicate_active_grant_count": 0,
        "conflicting_parallel_grant_count": 0,
    }
    controller.grant_consistency_events = []
    east = Grant(
        grant_id="grant_east",
        vehicle_id="east",
        movement_id="E_S",
        phase_id="reservation_timeline",
        issued_time=10.0,
        valid_from=10.0,
        valid_until=30.0,
        reserved_entry_time=20.0,
        reserved_exit_time=26.5,
        reserved_lane_id="-66_1",
    )
    north = Grant(
        grant_id="grant_north",
        vehicle_id="north",
        movement_id="N_R",
        phase_id="reservation_timeline",
        issued_time=10.0,
        valid_from=10.0,
        valid_until=30.0,
        reserved_entry_time=22.0,
        reserved_exit_time=28.5,
        reserved_lane_id="-30_0",
    )
    controller.grant_manager = SimpleNamespace(
        grants={east.grant_id: east, north.grant_id: north}
    )
    final_north_occupancy = ReservationWindow(
        vehicle_id="north",
        movement_id="N_R",
        entry_time=22.0,
        exit_time=28.5,
        natural_entry_time=22.0,
        source="joint_startup_right_locked",
        lane_id="-30_0",
        nonblocking_vehicle_ids=frozenset({"east"}),
    )

    controller._publish_joint_hard_occupancies([final_north_occupancy])
    controller._count_grant_consistency(15.0)

    assert controller.current_joint_hard_occupancy_ids == frozenset({"north"})
    assert controller.hard_counters["conflicting_parallel_grant_count"] == 0
    assert not controller.grant_consistency_events


def test_joint_grant_consistency_uses_frozen_lane_conflict_geometry() -> None:
    controller = object.__new__(JointCoordinationController)
    controller.reservation_manager = _projector().reservation_manager
    common = {
        "phase_id": "reservation_timeline",
        "issued_time": 470.0,
        "valid_from": 470.0,
        "valid_until": 490.0,
        "reserved_entry_time": 477.0,
        "reserved_exit_time": 483.5,
    }
    east_left = Grant(
        grant_id="grant_east_left",
        vehicle_id="east_left",
        movement_id="E_L",
        reserved_lane_id="-66_3",
        **common,
    )
    parallel_north_straight = Grant(
        grant_id="grant_north_straight_parallel",
        vehicle_id="north_straight_parallel",
        movement_id="N_S",
        reserved_lane_id="-30_1",
        **common,
    )
    crossing_north_straight = replace(
        parallel_north_straight,
        grant_id="grant_north_straight_crossing",
        vehicle_id="north_straight_crossing",
        reserved_lane_id="-30_2",
    )
    controller.current_joint_hard_occupancies_by_id = {
        "east_left": ReservationWindow(
            vehicle_id="east_left",
            movement_id="E_L",
            entry_time=480.0,
            exit_time=482.0,
            natural_entry_time=480.0,
            source="icv_crossing_commitment",
            lane_id=":82_0_0",
            geometry_lane_id="-66_3",
            occupancy_is_conflict_interval=True,
        ),
        "north_straight_parallel": ReservationWindow(
            vehicle_id="north_straight_parallel",
            movement_id="N_S",
            entry_time=480.0,
            exit_time=482.0,
            natural_entry_time=480.0,
            source="icv_crossing_commitment",
            lane_id=":82_13_0",
            geometry_lane_id="-30_1",
            occupancy_is_conflict_interval=True,
        ),
    }

    assert controller._grants_have_safe_reservations(east_left, parallel_north_straight)
    assert not controller._grants_have_safe_reservations(
        east_left, crossing_north_straight
    )


def test_joint_gap_reclaim_uses_reviewed_hdv_pet_margin() -> None:
    controller = object.__new__(JointCoordinationController)
    controller.rule_config = {
        "coordination": {
            "safe_gap_minimum_hdv_pet_seconds": 2.7,
            "joint_safe_gap_reclaim_minimum_hdv_pet_seconds": 2.2,
        }
    }
    controller.safety_gate = SimpleNamespace(
        config=SimpleNamespace(minimum_pet=1.5, minimum_ttc=1.5)
    )
    controller.state_by_vehicle = {
        "icv": SimpleNamespace(vehicle_id="icv", vehicle_type="ICV"),
        "hdv": SimpleNamespace(vehicle_id="hdv", vehicle_type="HDV"),
    }
    controller.execution_right_vehicle_ids = set()
    controller.crossing_commitment_vehicle_ids = set()
    controller.crossing_authorized_vehicle_ids = set()
    context = SafetyContext(
        conflicting_vehicle_ids=("hdv",),
        pet=2.2,
        ttc=1.5,
    )

    assert controller._verified_native_gap_margin_satisfied(context)
    assert not controller._verified_native_gap_margin_satisfied(
        replace(context, pet=2.19)
    )
    assert not controller._verified_native_gap_margin_satisfied(
        replace(context, ttc=1.49)
    )


def test_joint_exact_hdv_first_gap_requires_complete_transactional_proof() -> None:
    controller = object.__new__(JointCoordinationController)
    controller.rule_config = {
        "coordination": {
            "joint_exact_hdv_first_gap_execution": True,
            "joint_exact_hdv_first_gap_minimum_pet_seconds": 2.7,
        }
    }
    controller.safety_gate = SimpleNamespace(
        config=SimpleNamespace(minimum_pet=1.5, minimum_ttc=2.5)
    )
    controller.emergency_vehicle_ids = set()
    controller.state_by_vehicle = {
        "hdv": SimpleNamespace(vehicle_id="hdv", vehicle_type="HDV")
    }
    controller.current_joint_hard_occupancies_by_id = {
        "hdv": ReservationWindow(
            vehicle_id="hdv",
            movement_id="E_L",
            entry_time=4.0,
            exit_time=5.5,
            natural_entry_time=4.0,
            source="sumo_native_hdv",
            nonblocking_vehicle_ids=frozenset({"icv"}),
        )
    }
    request = _request("icv", "N_L", "incoming_n_left", eta=5.0)
    context = SafetyContext(
        conflicting_vehicle_ids=("hdv",),
        hdv_conflict_vehicle_ids=("hdv",),
        physical_hdv_conflict_vehicle_ids=("hdv",),
        hdv_precedence_vehicle_ids=("hdv",),
        downstream_available=True,
        pet=2.7,
        ttc=2.5,
        native_priority_open=True,
        exact_junction_foes_available=True,
    )
    safety = SafetyDecision(
        allowed=False,
        failed_checks=("hdv_precedence",),
        conflicting_vehicle_ids=("hdv",),
        conflict_zones=("N_L:E_L",),
        override_action="SUMO_WAIT",
        decision_trace=("check_hdv_precedence",),
    )

    assert controller._joint_exact_hdv_first_gap_execution_allowed(
        request=request,
        context=context,
        safety=safety,
    )
    assert not controller._joint_exact_hdv_first_gap_execution_allowed(
        request=request,
        context=replace(context, pet=2.69),
        safety=safety,
    )
    assert not controller._joint_exact_hdv_first_gap_execution_allowed(
        request=request,
        context=replace(context, native_priority_open=False),
        safety=safety,
    )
    assert not controller._joint_exact_hdv_first_gap_execution_allowed(
        request=request,
        context=context,
        safety=replace(safety, failed_checks=("hdv_precedence", "pet")),
    )

    controller.current_joint_hard_occupancies_by_id["hdv"] = replace(
        controller.current_joint_hard_occupancies_by_id["hdv"],
        nonblocking_vehicle_ids=frozenset(),
    )
    assert not controller._joint_exact_hdv_first_gap_execution_allowed(
        request=request,
        context=context,
        safety=safety,
    )


def test_joint_scheduled_slot_consumes_exact_hdv_first_temporal_gap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller = object.__new__(JointCoordinationController)
    controller.joint_config = JointCoordinationConfig()
    controller.rule_config = {
        "coordination": {
            "joint_exact_hdv_first_gap_execution": True,
            "joint_exact_hdv_first_gap_minimum_pet_seconds": 2.7,
        }
    }
    controller.safety_gate = SimpleNamespace(
        config=SimpleNamespace(minimum_pet=1.5, minimum_ttc=2.5)
    )
    controller.emergency_vehicle_ids = set()
    state = SimpleNamespace(
        vehicle_id="icv",
        vehicle_type="ICV",
        inside_target_junction=False,
    )
    controller.state_by_vehicle = {
        "icv": state,
        "hdv": SimpleNamespace(vehicle_id="hdv", vehicle_type="HDV"),
    }
    controller.current_joint_hard_occupancies_by_id = {
        "hdv": ReservationWindow(
            vehicle_id="hdv",
            movement_id="E_L",
            entry_time=4.0,
            exit_time=5.5,
            natural_entry_time=4.0,
            source="sumo_native_hdv",
            nonblocking_vehicle_ids=frozenset({"icv"}),
        )
    }
    passage = CoordinatedVehiclePassage(
        vehicle_id="icv",
        movement_id="N_L",
        lane_id="incoming_n_left",
        target_stopline_time=5.0,
        target_crossing_speed=6.0,
        earliest_arrival_time=5.0,
        latest_no_stop_arrival_time=5.5,
        requires_stop=False,
        priority=1.0,
        projection_delay_seconds=0.0,
    )
    controller.current_joint_plan = JointCoordinationPlan(
        simulation_time=5.0,
        passages=(passage,),
        rejected_vehicle_ids=(),
        conflict_schedule=(),
        all_hard_constraints_satisfied=True,
        no_stop_vehicle_count=1,
        source="test",
    )
    controller.joint_exact_hdv_first_gap_clearance_steps = 0
    controller.joint_exact_hdv_first_gap_clearance_vehicle_ids = set()
    controller.joint_exact_hdv_first_gap_clearance_pairs = set()
    controller._joint_exact_hdv_first_gap_clearance_samples = set()
    controller.joint_exact_hdv_first_gap_contract_hdv_ids_by_vehicle = {}
    controller.joint_exact_hdv_first_gap_contract_until_by_vehicle = {}
    leader_blocked = False
    controller._sumo_native_leader_blocked = lambda _state: leader_blocked
    controller._joint_stopped_safe_gap_schedule_open = lambda **_kwargs: True
    monkeypatch.setattr(
        RuleController,
        "_reservation_entry_gap_is_verified",
        lambda self, **_kwargs: False,
    )
    request = _request("icv", "N_L", "incoming_n_left", eta=5.0)
    grant = Grant(
        grant_id="grant_icv",
        vehicle_id="icv",
        movement_id="N_L",
        phase_id="reservation_timeline",
        issued_time=4.0,
        valid_from=4.0,
        valid_until=8.0,
        reserved_entry_time=5.0,
        reserved_exit_time=6.8,
        reserved_lane_id="incoming_n_left",
    )
    context = SafetyContext(
        conflicting_vehicle_ids=("hdv",),
        hdv_conflict_vehicle_ids=("hdv",),
        physical_hdv_conflict_vehicle_ids=("hdv",),
        hdv_precedence_vehicle_ids=("hdv",),
        downstream_available=True,
        pet=2.7,
        native_priority_open=True,
        exact_junction_foes_available=True,
    )
    safety = SafetyDecision(
        allowed=False,
        failed_checks=("hdv_precedence",),
        conflicting_vehicle_ids=("hdv",),
        conflict_zones=("N_L:E_L",),
        override_action="SUMO_WAIT",
        decision_trace=("check_hdv_precedence",),
    )

    assert controller._reservation_entry_gap_is_verified(
        request=request,
        grant=grant,
        slot_open=True,
        context=context,
        safety=safety,
        simulation_time=5.0,
    )
    assert controller.joint_exact_hdv_first_gap_clearance_steps == 1
    assert controller.joint_exact_hdv_first_gap_clearance_vehicle_ids == {"icv"}
    assert controller.joint_exact_hdv_first_gap_clearance_pairs == {("hdv", "icv")}
    assert controller.joint_exact_hdv_first_gap_contract_hdv_ids_by_vehicle == {
        "icv": frozenset({"hdv"})
    }
    assert controller.joint_exact_hdv_first_gap_contract_until_by_vehicle == {
        "icv": 7.0
    }
    effective_safety = controller._verified_controlled_gap_safety_decision(
        request=request,
        context=context,
        safety=safety,
    )
    assert effective_safety.allowed
    assert effective_safety.failed_checks == ()
    assert effective_safety.override_action is None
    assert effective_safety.decision_trace[-1] == (
        "hdv_first_precedence_discharged_by_exact_joint_gap"
    )

    leader_blocked = True
    assert not controller._reservation_entry_gap_is_verified(
        request=request,
        grant=grant,
        slot_open=True,
        context=context,
        safety=safety,
        simulation_time=5.2,
    )
    leader_blocked = False
    assert not controller._reservation_entry_gap_is_verified(
        request=request,
        grant=grant,
        slot_open=True,
        context=replace(context, pet=2.69),
        safety=safety,
        simulation_time=5.2,
    )


def test_joint_rolling_gap_reclaim_has_bounded_stoppable_envelope() -> None:
    controller = object.__new__(JointCoordinationController)
    controller.rule_config = {
        "coordination": {
            "safe_gap_advance_distance_m": 3.0,
            "joint_rolling_safe_gap_reclaim_distance_m": 18.0,
            "joint_rolling_safe_gap_reclaim_maximum_speed_mps": 6.0,
        },
        "metrics": {"stopped_speed_threshold": 0.1},
        "integration": {},
    }
    controller._distance_to_stop_line_for_joint = (
        lambda state: state.distance_to_stop_line
    )

    rolling = SimpleNamespace(speed=4.0, distance_to_stop_line=15.0)
    assert controller._verified_native_gap_position_allows(rolling)
    assert controller._joint_safe_gap_reclaim_is_rolling(rolling)
    assert not controller._verified_native_gap_position_allows(
        SimpleNamespace(speed=4.0, distance_to_stop_line=18.1)
    )
    assert not controller._verified_native_gap_position_allows(
        SimpleNamespace(speed=6.1, distance_to_stop_line=15.0)
    )


def test_joint_rolling_no_stop_plan_reclaims_verified_earlier_gap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller = object.__new__(JointCoordinationController)
    controller.joint_config = JointCoordinationConfig()
    controller.rule_config = {
        "coordination": {
            "safe_gap_advance_distance_m": 3.0,
            "joint_rolling_safe_gap_reclaim_distance_m": 18.0,
            "joint_rolling_safe_gap_reclaim_maximum_speed_mps": 6.0,
        },
        "metrics": {"stopped_speed_threshold": 0.1},
        "integration": {
            "sumo_native_priority_authority": True,
            "joint_stopped_safe_gap_reclaim_seconds": 0.2,
            "joint_rolling_safe_gap_reclaim_seconds": 0.0,
        },
    }
    passage = CoordinatedVehiclePassage(
        vehicle_id="icv",
        movement_id="N_S",
        lane_id="incoming_0",
        target_stopline_time=8.0,
        target_crossing_speed=6.0,
        earliest_arrival_time=7.0,
        latest_no_stop_arrival_time=9.0,
        requires_stop=False,
        priority=1.0,
        projection_delay_seconds=1.0,
    )
    controller.current_joint_plan = JointCoordinationPlan(
        simulation_time=5.0,
        passages=(passage,),
        rejected_vehicle_ids=(),
        conflict_schedule=(),
        all_hard_constraints_satisfied=True,
        no_stop_vehicle_count=1,
        source="test",
    )
    controller.crossing_authorized_vehicle_ids = set()
    controller.execution_right_vehicle_ids = set()
    controller.crossing_commitment_vehicle_ids = set()
    controller.reservation_entry_right_until = {}
    controller.joint_stopped_safe_gap_open_since = {}
    controller.joint_stopped_safe_gap_reclaim_count = 0
    controller.joint_stopped_safe_gap_reclaim_vehicle_ids = set()
    controller.joint_rolling_safe_gap_reclaim_count = 0
    controller.joint_rolling_safe_gap_reclaim_vehicle_ids = set()
    controller.joint_lane_resolved_nonconflict_pairs = {("other_icv", "icv")}
    controller._verified_native_gap_margin_satisfied = lambda _context: True
    controller._longitudinal_leader_info = lambda _state: (None, None)
    controller._joint_stopped_safe_gap_schedule_open = lambda **_kwargs: True
    state = SimpleNamespace(
        vehicle_id="icv",
        speed=4.0,
        distance_to_stop_line=6.0,
        inside_target_junction=False,
    )
    request = replace(
        _request("icv", "N_S", "incoming_0", eta=7.0),
        speed=4.0,
        distance_to_stop_line=6.0,
    )
    grant = SimpleNamespace(
        phase_id="reservation_timeline",
        reserved_entry_time=8.0,
        valid_at=lambda _now: True,
    )
    context = SafetyContext(
        downstream_available=True,
        exact_junction_foes_available=True,
        native_priority_open=True,
        physical_icv_conflict_vehicle_ids=("other_icv",),
    )
    safety = SimpleNamespace(allowed=True)
    base_calls: list[float] = []
    monkeypatch.setattr(
        RuleController,
        "_release_verified_native_gap",
        lambda self, **kwargs: base_calls.append(kwargs["simulation_time"]) or True,
    )

    assert controller._release_verified_native_gap(
        state=state,
        request=request,
        grant=grant,
        context=context,
        immediate_safety=safety,
        simulation_time=5.0,
    )
    assert base_calls == [5.0]
    assert controller.joint_rolling_safe_gap_reclaim_count == 1
    assert controller.joint_rolling_safe_gap_reclaim_vehicle_ids == {"icv"}


def test_joint_pre_slot_gap_uses_sumo_native_row_arbitration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller = object.__new__(JointCoordinationController)
    controller.state_by_vehicle = {
        "icv": SimpleNamespace(vehicle_id="icv", simulation_time=5.0)
    }
    controller.rule_config = {"integration": {}}
    controller.joint_required_stop_staging_buffer_m = 12.0
    controller.joint_pre_slot_native_arbitration_count = 0
    controller.joint_pre_slot_native_arbitration_vehicle_ids = set()
    controller._joint_stopped_gap_plan_owned = lambda **_kwargs: True
    controller._joint_native_gap_meets_hard_floor = lambda _context: True
    monkeypatch.setattr(
        RuleController,
        "_authorized_sumo_native_arbitration_allowed",
        lambda self, **kwargs: False,
    )
    request = SimpleNamespace(vehicle_id="icv")
    context = SimpleNamespace()
    safety = SimpleNamespace(allowed=True)

    assert controller._authorized_sumo_native_arbitration_allowed(
        request=request,
        grant=SimpleNamespace(),
        context=context,
        immediate_context=context,
        safety=safety,
        slot_open=False,
    )
    assert controller.joint_pre_slot_native_arbitration_count == 1
    assert controller.joint_pre_slot_native_arbitration_vehicle_ids == {"icv"}
    assert not controller._authorized_sumo_native_arbitration_allowed(
        request=request,
        grant=SimpleNamespace(),
        context=context,
        immediate_context=context,
        safety=safety,
        slot_open=True,
    )


def test_prepared_legal_hdv_yield_delegates_final_row_without_wait(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller = object.__new__(JointCoordinationController)
    pair = ("hdv", "icv")
    controller.joint_config = JointCoordinationConfig(comfortable_deceleration_mps2=3.0)
    controller.rule_config = {
        "integration": {
            "joint_approaching_hdv_yield_response_deceleration_mps2": -0.5,
        },
        "timing": {"vehicle_decision_interval": 0.2},
        "safety": {"stop_line_buffer": 2.0},
    }
    icv = SimpleNamespace(
        vehicle_id="icv",
        simulation_time=5.0,
        speed=8.0,
        distance_to_stop_line=24.0,
        inside_target_junction=False,
    )
    hdv = SimpleNamespace(
        vehicle_id="hdv",
        vehicle_type="HDV",
        speed=8.0,
        distance_to_stop_line=20.0,
        acceleration=-1.2,
        inside_target_junction=False,
    )
    controller.state_by_vehicle = {"icv": icv, "hdv": hdv}
    controller.current_joint_plan = JointCoordinationPlan(
        simulation_time=5.0,
        passages=(
            CoordinatedVehiclePassage(
                vehicle_id="icv",
                movement_id="W_L",
                lane_id="-23_3",
                target_stopline_time=7.8,
                target_crossing_speed=8.0,
                earliest_arrival_time=7.5,
                latest_no_stop_arrival_time=8.0,
                requires_stop=False,
                priority=1.0,
                projection_delay_seconds=0.0,
            ),
        ),
        rejected_vehicle_ids=(),
        conflict_schedule=(),
        all_hard_constraints_satisfied=True,
        no_stop_vehicle_count=1,
        source="test",
    )
    controller.current_joint_hard_occupancies_by_id = {
        "hdv": ReservationWindow(
            vehicle_id="hdv",
            movement_id="N_L",
            entry_time=7.0,
            exit_time=8.0,
            natural_entry_time=7.0,
            nonblocking_vehicle_ids=frozenset({"icv"}),
        )
    }
    controller.joint_approaching_hdv_yield_pairs = {pair}
    controller.joint_approaching_hdv_prepare_response_pairs = {pair}
    controller.joint_failed_yield_preview_pairs = set()
    controller.joint_prepare_yield_native_arbitration_count = 0
    controller.joint_prepare_yield_native_arbitration_vehicle_ids = set()
    controller.joint_prepare_yield_native_arbitration_pairs = set()
    controller.joint_prepare_yield_native_hdv_uncomfortable_rejection_count = 0
    controller.joint_prepare_yield_native_speed_discontinuity_rejection_count = 0
    controller.joint_pre_slot_native_arbitration_count = 0
    controller.joint_pre_slot_native_arbitration_vehicle_ids = set()
    controller.joint_required_stop_staging_buffer_m = 12.0
    controller._longitudinal_leader_info = lambda _state: (None, None)
    controller._joint_stopped_gap_plan_owned = lambda **_kwargs: False
    monkeypatch.setattr(
        RuleController,
        "_authorized_sumo_native_arbitration_allowed",
        lambda self, **kwargs: False,
    )
    request = SimpleNamespace(vehicle_id="icv", downstream_available=True)
    grant = SimpleNamespace(phase_id="reservation_timeline", valid_at=lambda _now: True)
    context = SafetyContext(
        downstream_available=True,
        exact_junction_foes_available=True,
        physical_hdv_conflict_vehicle_ids=("hdv",),
    )
    safety = SimpleNamespace(
        allowed=False,
        failed_checks=("physical_hdv_conflict", "pet"),
    )

    assert controller._authorized_sumo_native_arbitration_allowed(
        request=request,
        grant=grant,
        context=context,
        immediate_context=context,
        safety=safety,
        slot_open=False,
    )
    assert controller.joint_prepare_yield_native_arbitration_count == 1
    assert controller.joint_prepare_yield_native_arbitration_vehicle_ids == {"icv"}
    assert controller.joint_prepare_yield_native_arbitration_pairs == {pair}

    hdv.acceleration = 0.0
    assert not controller._joint_prepare_yield_native_arbitration_allowed(
        state=icv,
        request=request,
        grant=grant,
        context=context,
        safety=safety,
        simulation_time=5.0,
    )


def test_prepared_native_handoff_rejects_late_hdv_and_unreachable_speed() -> None:
    controller = object.__new__(JointCoordinationController)
    controller.joint_config = JointCoordinationConfig(
        control_interval_seconds=0.2,
        maximum_acceleration_mps2=2.6,
        comfortable_deceleration_mps2=3.0,
    )
    controller.rule_config = {
        "integration": {
            "joint_approaching_hdv_yield_response_deceleration_mps2": -0.5,
            "joint_hdv_yield_comfortable_deceleration_mps2": 3.0,
            "hdv_physical_yield_buffer_m": 2.0,
        },
        "metrics": {"stopped_speed_threshold": 0.1},
        "timing": {"vehicle_decision_interval": 0.2},
        "safety": {"stop_line_buffer": 2.0},
    }
    icv = SimpleNamespace(
        vehicle_id="icv",
        simulation_time=5.0,
        speed=8.0,
        distance_to_stop_line=24.0,
        inside_target_junction=False,
    )
    hdv = SimpleNamespace(
        vehicle_id="hdv",
        vehicle_type="HDV",
        speed=13.0,
        distance_to_stop_line=15.0,
        acceleration=-1.2,
        inside_target_junction=False,
    )
    controller.state_by_vehicle = {"icv": icv, "hdv": hdv}
    controller.current_joint_plan = JointCoordinationPlan(
        simulation_time=5.0,
        passages=(
            CoordinatedVehiclePassage(
                vehicle_id="icv",
                movement_id="W_L",
                lane_id="-23_3",
                target_stopline_time=7.8,
                target_crossing_speed=8.0,
                earliest_arrival_time=7.5,
                latest_no_stop_arrival_time=8.0,
                requires_stop=False,
                priority=1.0,
                projection_delay_seconds=0.0,
            ),
        ),
        rejected_vehicle_ids=(),
        conflict_schedule=(),
        all_hard_constraints_satisfied=True,
        no_stop_vehicle_count=1,
        source="test",
    )
    controller.current_joint_hard_occupancies_by_id = {
        "hdv": ReservationWindow(
            vehicle_id="hdv",
            movement_id="N_L",
            entry_time=7.0,
            exit_time=8.0,
            natural_entry_time=7.0,
            nonblocking_vehicle_ids=frozenset({"icv"}),
        )
    }
    pair = ("hdv", "icv")
    controller.joint_approaching_hdv_yield_pairs = {pair}
    controller.joint_approaching_hdv_prepare_response_pairs = {pair}
    controller.joint_failed_yield_preview_pairs = set()
    controller.joint_prepare_yield_native_hdv_uncomfortable_rejection_count = 0
    controller.joint_prepare_yield_native_speed_discontinuity_rejection_count = 0
    controller._longitudinal_leader_info = lambda _state: (None, None)
    request = SimpleNamespace(vehicle_id="icv", downstream_available=True)
    grant = SimpleNamespace(phase_id="reservation_timeline", valid_at=lambda _now: True)
    context = SafetyContext(
        downstream_available=True,
        exact_junction_foes_available=True,
        physical_hdv_conflict_vehicle_ids=("hdv",),
    )
    safety = SimpleNamespace(
        allowed=False,
        failed_checks=("physical_hdv_conflict", "pet"),
    )

    assert not controller._joint_prepare_yield_native_arbitration_allowed(
        state=icv,
        request=request,
        grant=grant,
        context=context,
        safety=safety,
        simulation_time=5.0,
    )
    assert controller.joint_prepare_yield_native_hdv_uncomfortable_rejection_count == 1

    hdv.distance_to_stop_line = 40.0
    controller.current_joint_plan = replace(
        controller.current_joint_plan,
        passages=(
            replace(
                controller.current_joint_plan.passages[0],
                target_crossing_speed=10.0,
            ),
        ),
    )
    assert controller._joint_prepare_yield_native_arbitration_allowed(
        state=icv,
        request=request,
        grant=grant,
        context=context,
        safety=safety,
        simulation_time=5.0,
    )
    assert (
        controller.joint_prepare_yield_native_speed_discontinuity_rejection_count == 0
    )

    controller.current_joint_plan = replace(
        controller.current_joint_plan,
        passages=(
            replace(
                controller.current_joint_plan.passages[0],
                target_stopline_time=5.2,
            ),
        ),
    )
    assert not controller._joint_prepare_yield_native_arbitration_allowed(
        state=icv,
        request=request,
        grant=grant,
        context=context,
        safety=safety,
        simulation_time=5.0,
    )
    assert (
        controller.joint_prepare_yield_native_speed_discontinuity_rejection_count == 1
    )


def test_mutual_stop_delegates_only_final_row_arbitration_to_sumo() -> None:
    controller = object.__new__(JointCoordinationController)
    controller.joint_config = JointCoordinationConfig(control_interval_seconds=0.2)
    controller.rule_config = {
        "integration": {
            "sumo_native_priority_authority": True,
            "joint_mutual_stop_native_arbitration_minimum_hold_seconds": 0.4,
            "joint_mutual_stop_hdv_maximum_stopline_distance_m": 3.0,
            "joint_staged_native_arbitration_distance_m": 12.5,
            "joint_approaching_hdv_yield_maximum_acceleration_mps2": 0.1,
        },
        "metrics": {"stopped_speed_threshold": 0.1},
    }
    icv = SimpleNamespace(
        vehicle_id="icv",
        vehicle_type="ICV",
        speed=0.0,
        distance_to_stop_line=2.0,
        inside_target_junction=False,
    )
    hdv = SimpleNamespace(
        vehicle_id="hdv",
        vehicle_type="HDV",
        speed=0.0,
        acceleration=0.0,
        waiting_time=0.6,
        distance_to_stop_line=0.1,
        inside_target_junction=False,
    )
    controller.state_by_vehicle = {"icv": icv, "hdv": hdv}
    controller.current_joint_plan = JointCoordinationPlan(
        simulation_time=5.0,
        passages=(
            CoordinatedVehiclePassage(
                vehicle_id="icv",
                movement_id="W_S",
                lane_id="-23_2",
                target_stopline_time=8.0,
                target_crossing_speed=6.0,
                earliest_arrival_time=5.0,
                latest_no_stop_arrival_time=5.0,
                requires_stop=True,
                priority=1.0,
                projection_delay_seconds=3.0,
            ),
        ),
        rejected_vehicle_ids=(),
        conflict_schedule=(),
        all_hard_constraints_satisfied=True,
        no_stop_vehicle_count=0,
        source="test",
    )
    controller.crossing_authorized_vehicle_ids = set()
    controller.execution_right_vehicle_ids = set()
    controller.crossing_commitment_vehicle_ids = set()
    controller.joint_approaching_hdv_yield_pairs = {("hdv", "icv")}
    controller.emergency_vehicle_ids = set()
    controller.safety_gate = SimpleNamespace(config=SimpleNamespace(minimum_ttc=1.5))
    controller.reservation_manager = SpatiotemporalReservationManager(
        {"W_S": {"S_S": {"conflict": True}}},
        ReservationConfig(minimum_pet=2.7, traversal_seconds=6.5),
    )
    controller.current_joint_hard_occupancies_by_id = {}
    controller._longitudinal_leader_info = lambda _state: (None, None)
    controller._native_handoff_has_conflicting_icv = lambda _request: False
    request = SimpleNamespace(
        vehicle_id="icv",
        movement_id="W_S",
        lane_id="-23_2",
        downstream_available=True,
        waiting_time=0.6,
    )
    grant = SimpleNamespace(phase_id="reservation_timeline", valid_at=lambda _now: True)
    context = SafetyContext(
        conflicting_vehicle_ids=("hdv",),
        hdv_conflict_vehicle_ids=("hdv",),
        downstream_available=True,
        ttc=8.0,
        pet=0.0,
        native_priority_open=False,
        exact_junction_foes_available=True,
    )
    safety = SimpleNamespace(
        allowed=False,
        failed_checks=("hdv_rule_conflict", "pet"),
    )

    assert controller._joint_mutual_stop_native_arbitration_allowed(
        state=icv,
        request=request,
        grant=grant,
        context=context,
        safety=safety,
        simulation_time=5.0,
    )
    assert not controller._joint_mutual_stop_native_arbitration_allowed(
        state=icv,
        request=request,
        grant=grant,
        context=replace(context, physical_hdv_conflict_vehicle_ids=("hdv",)),
        safety=safety,
        simulation_time=5.0,
    )
    hdv.speed = 0.2
    assert not controller._joint_mutual_stop_native_arbitration_allowed(
        state=icv,
        request=request,
        grant=grant,
        context=context,
        safety=safety,
        simulation_time=5.0,
    )


def test_mutual_stop_rejects_a_conflicting_later_hdv_window() -> None:
    controller = object.__new__(JointCoordinationController)
    controller.joint_config = JointCoordinationConfig(
        control_interval_seconds=0.2,
        traversal_seconds=6.5,
        maximum_acceleration_mps2=2.6,
    )
    controller.reservation_manager = SpatiotemporalReservationManager(
        {
            "W_S": {"E_L": {"conflict": True}},
            "E_L": {"W_S": {"conflict": True}},
        },
        ReservationConfig(minimum_pet=2.7, traversal_seconds=6.5),
    )
    controller.state_by_vehicle = {
        "later_hdv": SimpleNamespace(
            vehicle_id="later_hdv",
            vehicle_type="HDV",
            inside_target_junction=False,
        )
    }
    controller.current_joint_hard_occupancies_by_id = {
        "later_hdv": ReservationWindow(
            vehicle_id="later_hdv",
            movement_id="E_L",
            lane_id="east_left",
            entry_time=7.0,
            exit_time=8.0,
            natural_entry_time=7.0,
            source="sumo_native_hdv",
            occupancy_is_conflict_interval=True,
        )
    }
    controller.joint_mutual_stop_future_window_rejection_count = 0
    controller.joint_mutual_stop_future_window_rejected_pairs = set()
    state = SimpleNamespace(
        vehicle_id="icv",
        speed=0.0,
        distance_to_stop_line=2.0,
    )
    request = SimpleNamespace(
        vehicle_id="icv",
        movement_id="W_S",
        lane_id="west_straight",
    )

    assert not controller._joint_mutual_stop_future_windows_safe(
        state=state,
        request=request,
        simulation_time=5.0,
        mutual_stop_hdv_ids=frozenset({"stopped_hdv"}),
    )
    assert controller.joint_mutual_stop_future_window_rejection_count == 1
    assert controller.joint_mutual_stop_future_window_rejected_pairs == {
        ("later_hdv", "icv")
    }


def test_pending_hdv_response_tracks_the_hdv_first_rollback_slot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller = object.__new__(JointCoordinationController)
    controller.joint_config = JointCoordinationConfig(
        control_interval_seconds=0.2,
        traversal_seconds=6.5,
        maximum_acceleration_mps2=2.6,
        comfortable_deceleration_mps2=2.8,
    )
    controller.rule_config = {
        "coordination": {
            "reservation_tracking_minimum_entry_speed_mps": 6.0,
        },
        "integration": {
            "joint_pending_response_native_yield_buffer_seconds": 2.5,
        },
    }
    controller.reservation_manager = SpatiotemporalReservationManager(
        {
            "W_S": {"S_S": {"conflict": True}},
            "S_S": {"W_S": {"conflict": True}},
        },
        ReservationConfig(minimum_pet=2.7, traversal_seconds=6.5),
    )
    request = _request(
        "icv",
        "W_S",
        "west_straight",
        eta=5.0,
        distance=50.0,
    )
    controller.request_manager = SimpleNamespace(
        get=lambda vehicle_id: request if vehicle_id == "icv" else None
    )
    controller.current_joint_plan = JointCoordinationPlan(
        simulation_time=0.0,
        passages=(
            CoordinatedVehiclePassage(
                vehicle_id="icv",
                movement_id="W_S",
                lane_id="west_straight",
                target_stopline_time=5.0,
                target_crossing_speed=8.0,
                earliest_arrival_time=5.0,
                latest_no_stop_arrival_time=20.0,
                requires_stop=False,
                priority=1.0,
                projection_delay_seconds=0.0,
                predicted_stopline_speed=8.0,
            ),
        ),
        rejected_vehicle_ids=(),
        conflict_schedule=(),
        all_hard_constraints_satisfied=True,
        no_stop_vehicle_count=1,
        source="test",
    )
    controller.joint_arrival_precedence_response_required_pairs = {("hdv", "icv")}
    controller.joint_approaching_hdv_response_pairs = set()
    controller.current_joint_hard_occupancies_by_id = {
        "hdv": ReservationWindow(
            vehicle_id="hdv",
            movement_id="S_S",
            lane_id="south_straight",
            entry_time=7.0,
            exit_time=8.0,
            natural_entry_time=7.0,
            source="sumo_native_hdv",
            occupancy_is_conflict_interval=True,
            nonblocking_vehicle_ids=frozenset({"icv"}),
        )
    }
    controller.state_by_vehicle = {
        "hdv": SimpleNamespace(vehicle_id="hdv", vehicle_type="HDV")
    }
    controller.joint_pending_response_fallback_tracking_steps = 0
    controller.joint_pending_response_fallback_tracking_vehicle_ids = set()
    controller.joint_pending_response_fallback_maximum_delay_seconds = 0.0
    controller.joint_pending_response_fallback_samples = []
    controller.joint_pending_response_native_yield_buffer_evaluation_count = 0
    controller.joint_pending_response_native_yield_buffer_vehicle_ids = set()
    controller.joint_pending_response_native_yield_buffer_maximum_seconds = 0.0
    controller.joint_arrival_precedence_rolling_hold_steps = 0
    controller.joint_arrival_precedence_rolling_hold_vehicle_ids = set()
    controller._joint_arrival_precedence_rolling_hold_samples = set()
    controller.v26_residual_control_enabled = False
    controller._current_control_rows = ()
    state = SimpleNamespace(
        vehicle_id="icv",
        speed=8.0,
        distance_to_stop_line=50.0,
        inside_target_junction=False,
    )
    grant = SimpleNamespace(
        phase_id="reservation_timeline",
        reserved_entry_time=5.0,
        valid_at=lambda _now: True,
    )
    monkeypatch.setattr(
        RuleController,
        "_reservation_target_speed",
        lambda self, state, grant, simulation_time: 13.89,
    )

    fallback_entry = controller._joint_pending_response_fallback_entry_time(
        state=state,
        grant=grant,
        simulation_time=0.0,
    )
    target_speed = controller._reservation_target_speed(state, grant, 0.0)

    assert fallback_entry == pytest.approx(13.2)
    assert target_speed < 13.89
    assert controller.joint_pending_response_fallback_tracking_steps == 1
    assert controller.joint_pending_response_fallback_tracking_vehicle_ids == {"icv"}
    assert controller.joint_pending_response_native_yield_buffer_evaluation_count == 2
    assert controller.joint_pending_response_native_yield_buffer_vehicle_ids == {"icv"}
    assert (
        controller.joint_pending_response_native_yield_buffer_maximum_seconds
        == pytest.approx(2.5)
    )


def test_authorized_arbitration_records_mutual_stop_transaction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller = object.__new__(JointCoordinationController)
    controller.state_by_vehicle = {
        "icv": SimpleNamespace(vehicle_id="icv", simulation_time=5.0)
    }
    controller.joint_mutual_stop_native_arbitration_count = 0
    controller.joint_mutual_stop_native_arbitration_vehicle_ids = set()
    controller.joint_mutual_stop_native_arbitration_pairs = set()
    controller._joint_mutual_stop_native_arbitration_allowed = lambda **_kwargs: True
    monkeypatch.setattr(
        RuleController,
        "_authorized_sumo_native_arbitration_allowed",
        lambda self, **kwargs: False,
    )
    context = SafetyContext(hdv_conflict_vehicle_ids=("hdv",))

    assert controller._authorized_sumo_native_arbitration_allowed(
        request=SimpleNamespace(vehicle_id="icv"),
        grant=SimpleNamespace(),
        context=context,
        immediate_context=context,
        safety=SimpleNamespace(),
        slot_open=False,
    )
    assert controller.joint_mutual_stop_native_arbitration_count == 1
    assert controller.joint_mutual_stop_native_arbitration_vehicle_ids == {"icv"}
    assert controller.joint_mutual_stop_native_arbitration_pairs == {("hdv", "icv")}


def test_joint_pre_slot_arbitration_accepts_an_exact_dynamically_empty_gap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller = object.__new__(JointCoordinationController)
    controller.state_by_vehicle = {
        "icv": SimpleNamespace(vehicle_id="icv", simulation_time=5.0)
    }
    controller.rule_config = {"integration": {}}
    controller.joint_required_stop_staging_buffer_m = 12.0
    controller.joint_pre_slot_native_arbitration_count = 0
    controller.joint_pre_slot_native_arbitration_vehicle_ids = set()
    controller._joint_stopped_gap_plan_owned = lambda **_kwargs: True
    controller._exact_native_hdv_gap_meets_hard_floor = lambda _context: False
    monkeypatch.setattr(
        RuleController,
        "_authorized_sumo_native_arbitration_allowed",
        lambda self, **kwargs: False,
    )
    context = SafetyContext(
        downstream_available=True,
        exact_junction_foes_available=True,
        native_priority_open=False,
    )

    assert controller._joint_native_gap_meets_hard_floor(context)
    assert controller._authorized_sumo_native_arbitration_allowed(
        request=SimpleNamespace(vehicle_id="icv"),
        grant=SimpleNamespace(),
        context=context,
        immediate_context=context,
        safety=SimpleNamespace(allowed=True),
        slot_open=False,
    )


def test_joint_empty_gap_hard_floor_rejects_dynamic_conflict() -> None:
    controller = object.__new__(JointCoordinationController)
    controller._exact_native_hdv_gap_meets_hard_floor = lambda _context: False
    context = SafetyContext(
        downstream_available=True,
        exact_junction_foes_available=True,
        native_priority_open=False,
        physical_hdv_conflict_vehicle_ids=("hdv",),
    )

    assert not controller._joint_native_gap_meets_hard_floor(context)


def test_upstream_fixed_occupancy_preserves_lane_resolved_nonconflicts() -> None:
    controller = object.__new__(JointCoordinationController)
    controller.movement_map = json.loads(
        (PROJECT_ROOT / "data/metadata/movement_map.json").read_text(encoding="utf-8")
    )
    projector = _projector()
    controller.joint_config = projector.config
    controller.reservation_manager = projector.reservation_manager
    controller.state_by_vehicle = {
        "hdv": SimpleNamespace(
            vehicle_id="hdv",
            movement_id="S_R",
            # Extended upstream lane; target-lane resolution maps this to -54_0.
            lane_id="-26_0",
        )
    }
    controller.joint_lane_resolved_nonconflict_pair_steps = 0
    controller.joint_lane_resolved_nonconflict_pairs = set()
    occupancy = ReservationWindow(
        vehicle_id="hdv",
        movement_id="S_R",
        entry_time=5.0,
        exit_time=7.0,
        natural_entry_time=5.0,
        source="sumo_native_hdv",
        lane_id="-26_0",
        occupancy_is_conflict_interval=True,
    )
    requests = [
        _request("clear", "W_S", "-23_2", eta=5.0),
        _request("conflicting", "W_S", "-23_1", eta=5.0),
    ]

    annotated = controller._annotate_lane_resolved_nonconflicts(
        [occupancy], requests=requests
    )

    assert annotated[0].nonblocking_vehicle_ids == frozenset({"clear"})
    assert annotated[0].geometry_lane_id == "-54_0"
    assert controller.joint_lane_resolved_nonconflict_pair_steps == 1
    assert controller.joint_lane_resolved_nonconflict_pairs == {("hdv", "clear")}

    controller.state_by_vehicle = {
        "inside": SimpleNamespace(
            vehicle_id="inside",
            movement_id="S_S",
            lane_id=":82_5_1",
        )
    }
    internal = replace(
        occupancy,
        vehicle_id="inside",
        movement_id="S_S",
        lane_id=":82_5_1",
    )
    resolved_internal = controller._annotate_lane_resolved_nonconflicts(
        [internal], requests=[]
    )
    assert resolved_internal[0].geometry_lane_id == "-54_2"


def test_internal_union_occupancy_only_unblocks_cleared_vehicle_pair() -> None:
    controller = object.__new__(JointCoordinationController)
    controller.reservation_manager = SimpleNamespace(
        movements_conflict=lambda _first, _second: True
    )
    controller.state_by_vehicle = {
        "inside_hdv": SimpleNamespace(
            vehicle_id="inside_hdv",
            movement_id="S_S",
            inside_target_junction=True,
        ),
        "clear_icv": SimpleNamespace(vehicle_id="clear_icv"),
        "blocked_icv": SimpleNamespace(vehicle_id="blocked_icv"),
    }
    controller.joint_cleared_internal_pair_nonblocking_steps = 0
    controller.joint_cleared_internal_pair_nonblocking_pairs = set()
    controller._inside_vehicle_has_cleared_pair_conflict = (
        lambda *, ego, other, libsumo: (
            ego.vehicle_id == "clear_icv"
            and other.vehicle_id == "inside_hdv"
            and libsumo == "sumo"
        )
    )
    occupancy = ReservationWindow(
        vehicle_id="inside_hdv",
        movement_id="S_S",
        entry_time=5.0,
        exit_time=8.0,
        natural_entry_time=5.0,
        source="sumo_native_hdv",
        occupancy_is_conflict_interval=True,
    )
    requests = [
        _request("clear_icv", "N_S", "-82_1", eta=5.0),
        _request("blocked_icv", "W_S", "-23_1", eta=5.0),
    ]

    annotated = controller._annotate_cleared_internal_pairs(
        [occupancy], requests=requests, libsumo="sumo"
    )

    assert annotated[0].nonblocking_vehicle_ids == frozenset({"clear_icv"})
    assert controller.joint_cleared_internal_pair_nonblocking_steps == 1
    assert controller.joint_cleared_internal_pair_nonblocking_pairs == {
        ("inside_hdv", "clear_icv")
    }


def test_native_hdv_service_uses_concrete_lane_conflict_geometry() -> None:
    controller = object.__new__(JointCoordinationController)
    controller.movement_map = json.loads(
        (PROJECT_ROOT / "data/metadata/movement_map.json").read_text(encoding="utf-8")
    )
    controller.reservation_manager = _projector().reservation_manager
    controller.emergency_vehicle_ids = set()
    controller.joint_lane_resolved_nonconflict_pairs = set()
    controller.joint_native_hdv_service_lane_nonconflict_suppression_steps = 0
    controller.joint_native_hdv_service_lane_nonconflict_suppression_pairs = set()
    controller._downstream_available = lambda _state: True
    controller._joint_opposing_left_turn_hdv_yields_to_straight_icv = (
        lambda **_kwargs: False
    )
    controller._joint_right_side_hdv_yields_to_icv = lambda **_kwargs: False
    controller._joint_static_approaching_hdv_yield_pair = lambda **_kwargs: False
    icv = SimpleNamespace(
        vehicle_id="veh_00093_E_S",
        vehicle_type="ICV",
        movement_id="E_S",
        lane_id="-66_1",
    )
    hdv = SimpleNamespace(
        vehicle_id="veh_00091_S_L",
        vehicle_type="HDV",
        movement_id="S_L",
        lane_id="-54_3",
    )

    assert not controller._native_hdv_service_protects_icv(
        hdv_state=hdv,
        icv_state=icv,
    )
    assert controller.joint_native_hdv_service_lane_nonconflict_suppression_steps == 1
    assert controller.joint_native_hdv_service_lane_nonconflict_suppression_pairs == {
        ("veh_00091_S_L", "veh_00093_E_S")
    }

    # The adjacent E_S lane shares both the crossing and merge point with S_L;
    # absent a statutory-yield proof, HDV service must still protect that pair.
    conflicting_icv = SimpleNamespace(
        vehicle_id="conflicting_icv",
        vehicle_type="ICV",
        movement_id="E_S",
        lane_id="-66_2",
    )
    assert controller._native_hdv_service_protects_icv(
        hdv_state=hdv,
        icv_state=conflicting_icv,
    )


def test_fixed_native_follower_cannot_reverse_same_lane_order() -> None:
    controller = object.__new__(JointCoordinationController)
    controller.movement_map = json.loads(
        (PROJECT_ROOT / "data/metadata/movement_map.json").read_text(encoding="utf-8")
    )
    controller.rule_config = {
        "coordination": {"joint_longitudinal_order_minimum_gap_m": 1.0}
    }
    controller.joint_longitudinal_follower_nonblocking_pair_steps = 0
    controller.joint_longitudinal_follower_nonblocking_pairs = set()
    controller.state_by_vehicle = {
        "behind_hdv": SimpleNamespace(
            vehicle_id="behind_hdv",
            movement_id="E_S",
            lane_id="-11_1",
            distance_to_stop_line=78.0,
            inside_target_junction=False,
        ),
        "ahead_hdv": SimpleNamespace(
            vehicle_id="ahead_hdv",
            movement_id="E_S",
            lane_id="-66_1",
            distance_to_stop_line=30.0,
            inside_target_junction=False,
        ),
    }
    request = _request(
        "icv",
        "E_S",
        "-66_1",
        eta=5.0,
        distance=47.0,
    )
    occupancies = [
        ReservationWindow(
            vehicle_id=vehicle_id,
            movement_id="E_S",
            entry_time=5.0,
            exit_time=7.0,
            natural_entry_time=5.0,
            source="sumo_native_hdv",
            lane_id=state.lane_id,
            occupancy_is_conflict_interval=True,
        )
        for vehicle_id, state in controller.state_by_vehicle.items()
    ]

    annotated = controller._annotate_longitudinal_follower_nonblockers(
        occupancies,
        requests=[request],
    )

    assert annotated[0].nonblocking_vehicle_ids == frozenset({"icv"})
    assert annotated[1].nonblocking_vehicle_ids == frozenset()
    assert controller.joint_longitudinal_follower_nonblocking_pair_steps == 1
    assert controller.joint_longitudinal_follower_nonblocking_pairs == {
        ("behind_hdv", "icv")
    }


def test_response_validated_hdv_yield_transaction_is_pair_specific() -> None:
    controller = object.__new__(JointCoordinationController)
    controller.rule_config = {
        "metrics": {"stopped_speed_threshold": 0.1},
        "integration": {"joint_approaching_hdv_yield_maximum_acceleration_mps2": 0.1},
    }
    controller.safety_gate = SafetyGate(SafetyGateConfig(minimum_ttc=2.5))
    controller.emergency_vehicle_ids = set()
    controller.joint_approaching_hdv_yield_pairs = {
        ("hdv_a", "icv"),
    }
    controller.joint_arrival_precedence_response_required_pairs = {
        ("hdv_a", "icv"),
    }
    controller.joint_approaching_hdv_response_pairs = {
        ("hdv_a", "icv"),
    }
    controller.joint_conflict_window_prevalidated_pairs = set()
    controller.current_joint_hard_occupancies_by_id = {
        "hdv_b": ReservationWindow(
            vehicle_id="hdv_b",
            movement_id="S_L",
            entry_time=8.0,
            exit_time=10.0,
            natural_entry_time=8.0,
            source="sumo_native_hdv",
            lane_id="-54_3",
            occupancy_is_conflict_interval=True,
            nonblocking_vehicle_ids=frozenset({"icv"}),
        )
    }
    controller.state_by_vehicle = {
        vehicle_id: SimpleNamespace(
            vehicle_id=vehicle_id,
            vehicle_type="HDV",
            inside_target_junction=False,
            speed=8.0,
            acceleration=-1.2,
        )
        for vehicle_id in ("hdv_a", "hdv_b")
    }
    request = _request("icv", "E_S", "-66_1", eta=5.0)
    context = SafetyContext(
        conflicting_vehicle_ids=("hdv_a", "hdv_b"),
        hdv_conflict_vehicle_ids=("hdv_a", "hdv_b"),
        downstream_available=True,
        pet=0.0,
        native_priority_open=False,
        exact_junction_foes_available=True,
    )
    safety = SafetyDecision(
        allowed=False,
        failed_checks=("hdv_rule_conflict", "pet"),
        conflicting_vehicle_ids=("hdv_a", "hdv_b"),
        conflict_zones=(),
        override_action="STOP",
        decision_trace=("check_pet",),
    )

    assert controller._joint_established_hdv_yield_execution_allowed(
        request=request,
        context=context,
        safety=safety,
    )
    released = controller._verified_controlled_gap_safety_decision(
        request=request,
        context=context,
        safety=safety,
    )
    assert released.allowed
    assert released.failed_checks == ()
    assert released.decision_trace[-1] == ("response_validated_hdv_yield_transaction")

    assert not controller._joint_established_hdv_yield_execution_allowed(
        request=request,
        context=replace(
            context,
            physical_hdv_conflict_vehicle_ids=("hdv_a",),
        ),
        safety=replace(
            safety,
            failed_checks=("hdv_rule_conflict", "physical_hdv_conflict", "pet"),
        ),
    )
    controller.joint_approaching_hdv_response_pairs.clear()
    assert not controller._joint_established_hdv_yield_execution_allowed(
        request=request,
        context=context,
        safety=safety,
    )


def test_serviced_hdv_cannot_be_reclassified_as_internal_yielding() -> None:
    controller = object.__new__(JointCoordinationController)
    controller.native_hdv_service_activated_vehicle_ids = {"hdv"}
    controller.emergency_vehicle_ids = set()

    assert not controller._joint_internal_hdv_yields_to_icv(
        ego=SimpleNamespace(vehicle_type="ICV"),
        hdv=SimpleNamespace(
            vehicle_id="hdv",
            vehicle_type="HDV",
            inside_target_junction=True,
            speed=0.0,
            acceleration=0.0,
        ),
        libsumo=object(),
    )


def test_starting_internal_hdv_cannot_be_reclassified_as_yielding() -> None:
    controller = object.__new__(JointCoordinationController)
    controller.native_hdv_service_activated_vehicle_ids = set()
    controller.emergency_vehicle_ids = set()
    controller.rule_config = {
        "integration": {
            "joint_internal_hdv_yield_speed_threshold_mps": 0.5,
            "joint_internal_hdv_yield_maximum_acceleration_mps2": 0.1,
        }
    }

    assert not controller._joint_internal_hdv_yields_to_icv(
        ego=SimpleNamespace(vehicle_type="ICV"),
        hdv=SimpleNamespace(
            vehicle_id="hdv_starting",
            vehicle_type="HDV",
            inside_target_junction=True,
            speed=0.48,
            acceleration=2.4,
        ),
        libsumo=object(),
    )


def test_exact_sumo_yielding_approaching_hdv_is_pair_nonblocking() -> None:
    class VehicleAPI:
        @staticmethod
        def getJunctionFoes(vehicle_id: str, distance: float):
            assert vehicle_id == "icv"
            assert distance == 78.0
            return (("hdv", 20.0, 35.0, 25.0, 40.0, "ego", "foe", False, True),)

    class Libsumo:
        vehicle = VehicleAPI()

    controller = object.__new__(JointCoordinationController)
    controller.native_hdv_service_activated_vehicle_ids = set()
    controller.emergency_vehicle_ids = set()
    controller.rule_config = {
        "coordination": {
            "minimum_pet": 2.7,
            "safe_gap_minimum_hdv_pet_seconds": 2.7,
            "conflict_entry_distance_m": 18.0,
            "conflict_exit_distance_m": 42.0,
        },
        "integration": {
            "hdv_priority_detection_distance": 60.0,
            "hdv_reaction_time_seconds": 1.0,
            "hdv_comfortable_deceleration": 4.2,
            "hdv_physical_yield_buffer_m": 2.0,
            "hdv_prediction_acceleration": 1.5,
        },
    }
    controller._downstream_available = lambda _state: True
    controller.joint_approaching_hdv_yield_pairs = set()
    controller.joint_approaching_hdv_yield_pair_lock_count = 0
    controller.joint_approaching_hdv_yield_pair_release_count = 0
    controller.joint_approaching_hdv_restart_gap_rejection_count = 0
    controller.joint_approaching_hdv_restart_gap_rejected_pairs = set()
    ego = SimpleNamespace(
        vehicle_id="icv",
        vehicle_type="ICV",
        inside_target_junction=False,
        distance_to_stop_line=0.0,
        speed=13.89,
    )
    hdv = SimpleNamespace(
        vehicle_id="hdv",
        vehicle_type="HDV",
        inside_target_junction=False,
        distance_to_stop_line=50.0,
        speed=10.0,
        acceleration=0.0,
    )

    assert not controller._joint_approaching_hdv_yields_to_icv(
        ego=ego,
        hdv=hdv,
        libsumo=Libsumo(),
    )
    assert controller.joint_approaching_hdv_yield_pairs == {("hdv", "icv")}

    controller.state_by_vehicle = {"icv": ego, "hdv": hdv}
    occupancy = ReservationWindow(
        vehicle_id="hdv",
        movement_id="W_L",
        entry_time=5.0,
        exit_time=7.0,
        natural_entry_time=5.0,
        source="sumo_native_hdv",
        nonblocking_vehicle_ids=frozenset({"previous"}),
    )
    annotated = controller._annotate_hdv_yield_pairs(
        [occupancy],
        requests=[_request("icv", "E_S", "-66_1", eta=5.0)],
        libsumo=Libsumo(),
    )

    assert annotated[0].nonblocking_vehicle_ids == frozenset({"previous", "icv"})

    hdv.distance_to_stop_line = 15.0
    hdv.speed = 0.0
    hdv.acceleration = 0.0
    assert controller._joint_approaching_hdv_yields_to_icv(
        ego=ego,
        hdv=hdv,
        libsumo=Libsumo(),
    )
    assert controller.joint_approaching_hdv_yield_pair_lock_count == 1

    annotated = controller._annotate_hdv_yield_pairs(
        [occupancy],
        requests=[_request("icv", "E_S", "-66_1", eta=5.0)],
        libsumo=Libsumo(),
    )
    assert annotated[0].nonblocking_vehicle_ids == frozenset({"previous", "icv"})

    fixed, probabilistic = deterministic_joint_occupancies(
        annotated,
        vehicle_states=controller.state_by_vehicle,
        stopped_speed_threshold=0.1,
        hard_approaching_hdv_ids=set(),
    )

    assert fixed == ()
    assert probabilistic == ("hdv",)
    assert controller._approaching_hdv_is_yielding_before_pair_conflict(
        ego=ego,
        other=hdv,
        libsumo=Libsumo(),
    )


def test_arrival_order_preview_removes_comfortably_yielding_hdv_occupancy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller = object.__new__(JointCoordinationController)
    pair = ("hdv", "icv")
    controller.joint_approaching_hdv_yield_pairs = {pair}
    controller.joint_arrival_order_only_yield_pairs = {pair}
    controller.joint_equal_priority_arrival_precedence_pairs = {pair}
    controller.joint_arrival_order_preview_steps = 0
    controller.joint_arrival_order_preview_pairs = set()
    controller.joint_approaching_hdv_yield_pair_release_count = 0
    controller.joint_arrival_order_unconfirmed_block_steps = 0
    controller.joint_arrival_order_unconfirmed_block_pairs = set()
    controller.execution_right_vehicle_ids = set()
    controller.crossing_commitment_vehicle_ids = set()
    controller.crossing_authorized_vehicle_ids = set()
    controller.state_by_vehicle = {
        "icv": SimpleNamespace(
            vehicle_id="icv",
            vehicle_type="ICV",
            inside_target_junction=False,
            speed=10.0,
        ),
        "hdv": SimpleNamespace(
            vehicle_id="hdv",
            vehicle_type="HDV",
            inside_target_junction=False,
            distance_to_stop_line=60.0,
            speed=10.0,
            acceleration=0.0,
        ),
    }
    controller.current_joint_plan = None
    controller.rule_config = {
        "metrics": {"stopped_speed_threshold": 0.1},
        "integration": {
            "hdv_reaction_time_seconds": 1.0,
            "joint_hdv_yield_comfortable_deceleration_mps2": 3.0,
            "hdv_physical_yield_buffer_m": 2.0,
        },
    }
    monkeypatch.setattr(
        controller,
        "_joint_approaching_hdv_precedence_allows_icv",
        lambda **_kwargs: True,
    )
    physically_yielding = False
    monkeypatch.setattr(
        controller,
        "_approaching_hdv_is_yielding_before_pair_conflict",
        lambda **_kwargs: physically_yielding,
    )
    occupancy = ReservationWindow(
        vehicle_id="hdv",
        movement_id="N_L",
        entry_time=5.0,
        exit_time=7.0,
        natural_entry_time=5.0,
        source="sumo_native_hdv",
    )
    request = _request("icv", "W_L", "-37_0", eta=5.0)

    annotated = controller._annotate_hdv_yield_pairs(
        [occupancy], requests=[request], libsumo=object()
    )

    assert annotated[0].nonblocking_vehicle_ids == frozenset({"icv"})
    assert controller.joint_arrival_order_preview_steps == 1
    assert controller.joint_arrival_order_preview_pairs == {pair}
    assert controller.joint_arrival_order_unconfirmed_block_steps == 0
    assert controller.joint_arrival_order_unconfirmed_block_pairs == set()

    controller.joint_failed_yield_preview_pairs = {pair}
    annotated = controller._annotate_hdv_yield_pairs(
        [occupancy], requests=[request], libsumo=object()
    )
    assert annotated[0].nonblocking_vehicle_ids == frozenset()
    assert controller.joint_failed_yield_preview_pairs == {pair}

    physically_yielding = True
    annotated = controller._annotate_hdv_yield_pairs(
        [occupancy], requests=[request], libsumo=object()
    )
    assert annotated[0].nonblocking_vehicle_ids == frozenset({"icv"})
    assert controller.joint_failed_yield_preview_pairs == set()

    physically_yielding = False
    controller.state_by_vehicle["hdv"].distance_to_stop_line = 20.0
    annotated = controller._annotate_hdv_yield_pairs(
        [occupancy], requests=[request], libsumo=object()
    )

    assert annotated[0].nonblocking_vehicle_ids == frozenset()
    assert controller.joint_arrival_order_unconfirmed_block_steps == 1
    assert controller.joint_arrival_order_unconfirmed_block_pairs == {pair}

    physically_yielding = True
    annotated = controller._annotate_hdv_yield_pairs(
        [occupancy], requests=[request], libsumo=object()
    )

    assert annotated[0].nonblocking_vehicle_ids == frozenset({"icv"})


def test_arrival_order_preview_retains_a_reversible_previous_stop_plan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller = object.__new__(JointCoordinationController)
    pair = ("hdv", "icv")
    controller.joint_approaching_hdv_yield_pairs = {pair}
    controller.joint_arrival_order_only_yield_pairs = {pair}
    controller.joint_equal_priority_arrival_precedence_pairs = {pair}
    controller.joint_arrival_order_preview_steps = 0
    controller.joint_arrival_order_preview_pairs = set()
    controller.joint_approaching_hdv_yield_pair_release_count = 0
    controller.joint_arrival_order_unconfirmed_block_steps = 0
    controller.joint_arrival_order_unconfirmed_block_pairs = set()
    controller.joint_persistent_priority_claim_steps = 0
    controller.joint_persistent_priority_claim_pairs = set()
    controller.execution_right_vehicle_ids = set()
    controller.crossing_commitment_vehicle_ids = set()
    controller.crossing_authorized_vehicle_ids = set()
    controller.rule_config = {
        "metrics": {"stopped_speed_threshold": 0.1},
        "integration": {
            "hdv_reaction_time_seconds": 1.0,
            "joint_hdv_yield_comfortable_deceleration_mps2": 3.0,
            "hdv_physical_yield_buffer_m": 2.0,
        },
    }
    ego = SimpleNamespace(
        vehicle_id="icv",
        vehicle_type="ICV",
        inside_target_junction=False,
        speed=8.0,
    )
    hdv = SimpleNamespace(
        vehicle_id="hdv",
        vehicle_type="HDV",
        inside_target_junction=False,
        distance_to_stop_line=60.0,
        speed=8.0,
        acceleration=0.0,
    )
    controller.state_by_vehicle = {"icv": ego, "hdv": hdv}
    stop_passage = CoordinatedVehiclePassage(
        vehicle_id="icv",
        movement_id="W_L",
        lane_id="-37_0",
        target_stopline_time=12.0,
        target_crossing_speed=8.0,
        earliest_arrival_time=7.0,
        latest_no_stop_arrival_time=None,
        requires_stop=True,
        priority=1.0,
        projection_delay_seconds=5.0,
    )
    controller.current_joint_plan = JointCoordinationPlan(
        simulation_time=5.0,
        passages=(stop_passage,),
        rejected_vehicle_ids=(),
        conflict_schedule=(),
        all_hard_constraints_satisfied=True,
        no_stop_vehicle_count=0,
        source="test",
    )
    monkeypatch.setattr(
        controller,
        "_joint_approaching_hdv_precedence_allows_icv",
        lambda **_kwargs: True,
    )
    monkeypatch.setattr(
        controller,
        "_approaching_hdv_is_yielding_before_pair_conflict",
        lambda **_kwargs: False,
    )
    occupancy = ReservationWindow(
        vehicle_id="hdv",
        movement_id="N_L",
        entry_time=5.0,
        exit_time=7.0,
        natural_entry_time=5.0,
        source="sumo_native_hdv",
    )

    annotated = controller._annotate_hdv_yield_pairs(
        [occupancy],
        requests=[_request("icv", "W_L", "-37_0", eta=5.0)],
        libsumo=object(),
    )

    assert annotated[0].nonblocking_vehicle_ids == frozenset({"icv"})
    assert controller.joint_arrival_order_preview_steps == 1
    assert controller.joint_arrival_order_unconfirmed_block_pairs == set()
    assert controller.joint_persistent_priority_claim_steps == 1
    assert controller.joint_persistent_priority_claim_pairs == {pair}


def test_hdv_yield_precedence_uses_the_full_hard_preview_horizon() -> None:
    class VehicleAPI:
        @staticmethod
        def getJunctionFoes(vehicle_id: str, distance: float):
            assert vehicle_id == "icv"
            assert distance == pytest.approx(98.0)
            return (
                (
                    "hdv",
                    60.0,
                    95.0,
                    65.0,
                    100.0,
                    "ego",
                    "foe",
                    False,
                    True,
                ),
            )

    class Libsumo:
        vehicle = VehicleAPI()

    controller = object.__new__(JointCoordinationController)
    controller.native_hdv_service_activated_vehicle_ids = set()
    controller.emergency_vehicle_ids = set()
    controller.rule_config = {
        "coordination": {"conflict_entry_distance_m": 18.0},
        "integration": {
            "hdv_priority_detection_distance": 60.0,
            "hdv_hard_safety_preview_distance_m": 80.0,
            "hdv_reaction_time_seconds": 1.0,
            "joint_hdv_yield_comfortable_deceleration_mps2": 3.0,
            "hdv_physical_yield_buffer_m": 2.0,
        },
    }
    controller._downstream_available = lambda _state: True
    controller.joint_approaching_hdv_yield_pairs = set()
    controller.joint_approaching_hdv_yield_pair_lock_count = 0
    controller.joint_approaching_hdv_yield_pair_release_count = 0
    ego = SimpleNamespace(vehicle_id="icv", vehicle_type="ICV", speed=13.89)
    hdv = SimpleNamespace(
        vehicle_id="hdv",
        vehicle_type="HDV",
        inside_target_junction=False,
        distance_to_stop_line=77.0,
        speed=13.89,
    )

    assert controller._joint_approaching_hdv_precedence_allows_icv(
        ego=ego,
        hdv=hdv,
        libsumo=Libsumo(),
    )
    assert controller.joint_approaching_hdv_yield_pairs == {("hdv", "icv")}


def test_exact_active_sumo_yield_does_not_add_a_second_reaction_interval() -> None:
    class VehicleAPI:
        @staticmethod
        def getJunctionFoes(_vehicle_id: str, _distance: float):
            return (
                (
                    "hdv",
                    50.0,
                    40.0,
                    55.0,
                    45.0,
                    "ego",
                    "foe",
                    False,
                    True,
                ),
            )

    class Libsumo:
        vehicle = VehicleAPI()

    controller = object.__new__(JointCoordinationController)
    controller.native_hdv_service_activated_vehicle_ids = set()
    controller.emergency_vehicle_ids = set()
    controller.rule_config = {
        "coordination": {"conflict_entry_distance_m": 18.0},
        "integration": {
            "hdv_priority_detection_distance": 60.0,
            "hdv_reaction_time_seconds": 1.0,
            "joint_hdv_yield_comfortable_deceleration_mps2": 3.0,
            "hdv_physical_yield_buffer_m": 2.0,
        },
    }
    controller._downstream_available = lambda _state: True
    controller.joint_approaching_hdv_yield_pairs = set()
    controller.joint_approaching_hdv_yield_pair_lock_count = 0
    controller.joint_approaching_hdv_yield_pair_release_count = 0
    ego = SimpleNamespace(vehicle_id="icv", vehicle_type="ICV", speed=13.89)
    hdv = SimpleNamespace(
        vehicle_id="hdv",
        vehicle_type="HDV",
        inside_target_junction=False,
        distance_to_stop_line=40.0,
        speed=13.89,
    )

    assert controller._joint_hdv_cannot_comfortably_yield(hdv)
    assert not controller._joint_hdv_cannot_comfortably_yield(
        hdv,
        native_response_already_active=True,
    )
    assert controller._joint_approaching_hdv_precedence_allows_icv(
        ego=ego,
        hdv=hdv,
        libsumo=Libsumo(),
    )


def test_equal_minor_arrival_order_survives_dynamic_sumo_response() -> None:
    class VehicleAPI:
        @staticmethod
        def getJunctionFoes(_vehicle_id: str, _distance: float):
            # Current speed-based SUMO arbitration asks the already-slowed ICV
            # to respond. The frozen natural ETA still proves it arrived first.
            return (
                (
                    "hdv",
                    20.0,
                    40.0,
                    25.0,
                    45.0,
                    "ego",
                    "foe",
                    True,
                    False,
                ),
            )

    class Libsumo:
        vehicle = VehicleAPI()

    controller = object.__new__(JointCoordinationController)
    controller.movement_map = json.loads(
        (PROJECT_ROOT / "data/metadata/movement_map.json").read_text(encoding="utf-8")
    )
    controller.joint_config = JointCoordinationConfig(control_interval_seconds=0.2)
    controller.hdv_rule_config = SimpleNamespace(
        minimum_time_gap=2.5,
        movement_priority={"L": 1, "R": 2, "S": 3},
    )
    controller.rule_config = {
        "coordination": {
            "joint_equal_priority_arrival_minimum_lead_seconds": 0.4,
        },
        "integration": {
            "hdv_priority_detection_distance": 60.0,
            "hdv_reaction_time_seconds": 1.0,
            "joint_hdv_yield_comfortable_deceleration_mps2": 3.0,
            "hdv_physical_yield_buffer_m": 2.0,
        },
    }
    controller.native_hdv_service_activated_vehicle_ids = set()
    controller.emergency_vehicle_ids = set()
    controller.joint_approaching_hdv_yield_pairs = set()
    controller.joint_approaching_hdv_yield_pair_lock_count = 0
    controller.joint_approaching_hdv_yield_pair_release_count = 0
    controller.joint_natural_stopline_arrival_at = {"icv": 100.0, "hdv": 105.0}
    controller.joint_equal_priority_arrival_precedence_steps = 0
    controller.joint_equal_priority_arrival_precedence_pairs = set()
    controller._downstream_available = lambda _state: True
    ego = SimpleNamespace(
        vehicle_id="icv",
        vehicle_type="ICV",
        movement_id="E_L",
        lane_id="-66_3",
        turn="L",
        inside_target_junction=False,
        speed=6.0,
    )
    hdv = SimpleNamespace(
        vehicle_id="hdv",
        vehicle_type="HDV",
        movement_id="N_S",
        lane_id="-30_2",
        turn="S",
        inside_target_junction=False,
        distance_to_stop_line=60.0,
        speed=8.0,
    )

    assert controller._joint_approaching_hdv_precedence_allows_icv(
        ego=ego,
        hdv=hdv,
        libsumo=Libsumo(),
    )
    assert controller.joint_approaching_hdv_yield_pairs == {("hdv", "icv")}
    assert controller.joint_equal_priority_arrival_precedence_steps == 1
    assert controller.joint_equal_priority_arrival_precedence_pairs == {("hdv", "icv")}
    assert controller.joint_arrival_order_only_yield_pairs == {("hdv", "icv")}


def test_opposing_left_turn_hdv_yields_to_straight_icv_despite_dynamic_response() -> (
    None
):
    class VehicleAPI:
        @staticmethod
        def getJunctionFoes(_vehicle_id: str, _distance: float):
            # The ICV was already slowed, so SUMO's dynamic response fields now
            # describe it as yielding. They must not reverse turn-vs-straight law.
            return (
                (
                    "hdv",
                    20.0,
                    40.0,
                    25.0,
                    45.0,
                    "ego",
                    "foe",
                    True,
                    False,
                ),
            )

    class Libsumo:
        vehicle = VehicleAPI()

    controller = object.__new__(JointCoordinationController)
    controller.movement_map = json.loads(
        (PROJECT_ROOT / "data/metadata/movement_map.json").read_text(encoding="utf-8")
    )
    controller.conflict_matrix = json.loads(
        (PROJECT_ROOT / "data/metadata/junction_82_conflict_matrix.json").read_text(
            encoding="utf-8"
        )
    )
    controller.joint_config = JointCoordinationConfig(control_interval_seconds=0.2)
    controller.hdv_rule_config = SimpleNamespace(
        minimum_time_gap=2.5,
        movement_priority={"L": 1, "R": 2, "S": 3},
    )
    controller.rule_config = {
        "coordination": {},
        "integration": {
            "hdv_priority_detection_distance": 60.0,
            "hdv_reaction_time_seconds": 1.0,
            "joint_hdv_yield_comfortable_deceleration_mps2": 3.0,
            "hdv_physical_yield_buffer_m": 2.0,
        },
    }
    controller.native_hdv_service_activated_vehicle_ids = {"hdv"}
    controller.emergency_vehicle_ids = set()
    controller.joint_native_hdv_service_statutory_yield_suppression_pairs = set()
    controller.joint_approaching_hdv_yield_pairs = set()
    controller.joint_approaching_hdv_yield_pair_lock_count = 0
    controller.joint_approaching_hdv_yield_pair_release_count = 0
    controller.joint_natural_stopline_arrival_at = {"icv": 105.0, "hdv": 100.0}
    controller.joint_equal_priority_arrival_precedence_steps = 0
    controller.joint_equal_priority_arrival_precedence_pairs = set()
    controller._downstream_available = lambda _state: True
    ego = SimpleNamespace(
        vehicle_id="icv",
        vehicle_type="ICV",
        movement_id="S_S",
        lane_id="-54_1",
        turn="S",
        inside_target_junction=False,
        speed=8.0,
    )
    hdv = SimpleNamespace(
        vehicle_id="hdv",
        vehicle_type="HDV",
        movement_id="N_L",
        lane_id="-30_3",
        turn="L",
        inside_target_junction=False,
        distance_to_stop_line=60.0,
        speed=8.0,
    )

    assert controller._joint_opposing_left_turn_hdv_yields_to_straight_icv(
        ego=ego,
        hdv=hdv,
    )
    assert not controller._native_hdv_service_protects_icv(
        hdv_state=hdv,
        icv_state=ego,
    )
    assert controller._joint_approaching_hdv_precedence_allows_icv(
        ego=ego,
        hdv=hdv,
        libsumo=Libsumo(),
    )
    assert controller.joint_approaching_hdv_yield_pairs == {("hdv", "icv")}
    assert controller.joint_arrival_order_only_yield_pairs == set()
    assert controller.joint_native_hdv_service_statutory_yield_suppression_pairs == {
        ("hdv", "icv")
    }


def test_near_simultaneous_opposing_icvs_receive_pairwise_statutory_order() -> None:
    controller = object.__new__(JointCoordinationController)
    controller.movement_map = json.loads(
        (PROJECT_ROOT / "data/metadata/movement_map.json").read_text(encoding="utf-8")
    )
    controller.conflict_matrix = json.loads(
        (PROJECT_ROOT / "data/metadata/junction_82_conflict_matrix.json").read_text(
            encoding="utf-8"
        )
    )
    controller.reservation_manager = _projector().reservation_manager
    controller.joint_config = JointCoordinationConfig(
        minimum_statutory_clearance_pet_seconds=1.5
    )
    controller.hdv_rule_config = SimpleNamespace(minimum_time_gap=2.5)
    controller.emergency_vehicle_ids = set()
    controller.state_by_vehicle = {}
    controller.joint_natural_stopline_speed_at = {
        "left": 13.89,
        "straight": 13.89,
    }
    controller.joint_icv_statutory_temporal_clearance_steps = 0
    controller.joint_icv_statutory_temporal_clearance_pairs = set()
    controller.joint_natural_stopline_arrival_at = {
        "left": 400.62,
        "straight": 401.5,
    }
    left = _request("left", "N_L", "-30_3", eta=400.62)
    straight = _request("straight", "S_S", "-54_2", eta=401.5)

    assert controller._joint_icv_statutory_precedence_pairs((left, straight)) == {
        ("straight", "left")
    }

    controller.joint_natural_stopline_arrival_at["straight"] = 402.63
    assert not controller._joint_icv_statutory_precedence_pairs((left, straight))
    assert controller.joint_icv_statutory_temporal_clearance_pairs == {
        ("straight", "left")
    }

    controller.joint_natural_stopline_arrival_at["straight"] = 403.3
    controller.emergency_vehicle_ids = {"straight"}
    assert controller._joint_icv_statutory_precedence_pairs((left, straight)) == {
        ("straight", "left")
    }


def test_natural_stopline_snapshot_freezes_uncontrolled_speed_and_arrival() -> None:
    controller = object.__new__(JointCoordinationController)
    controller.rule_config = {
        "request": {"control_zone_distance": 80.0},
        "integration": {
            "hdv_hard_safety_preview_distance_m": 80.0,
            "hdv_priority_detection_distance": 60.0,
        },
        "metrics": {"stopped_speed_threshold": 0.1},
    }
    state = SimpleNamespace(
        vehicle_id="icv",
        inside_target_junction=False,
        speed=10.0,
    )
    controller.state_by_vehicle = {state.vehicle_id: state}
    controller.joint_natural_stopline_arrival_at = {}
    controller.joint_natural_stopline_speed_at = {}
    controller._distance_to_stop_line_for_joint = lambda _state: 50.0

    controller._record_joint_natural_stopline_arrivals(100.0)
    state.speed = 2.0
    controller._record_joint_natural_stopline_arrivals(101.0)

    assert controller.joint_natural_stopline_arrival_at == {"icv": 105.0}
    assert controller.joint_natural_stopline_speed_at == {"icv": 10.0}


def test_right_side_minor_icv_keeps_statutory_priority_over_hdv() -> None:
    class VehicleAPI:
        @staticmethod
        def getJunctionFoes(_vehicle_id: str, _distance: float):
            # The controlled ICV has begun to slow, so the live response fields
            # have flipped even though W remains legally to the right of N.
            return (
                (
                    "hdv",
                    20.0,
                    40.0,
                    25.0,
                    45.0,
                    "ego",
                    "foe",
                    True,
                    False,
                ),
            )

    class Libsumo:
        vehicle = VehicleAPI()

    controller = object.__new__(JointCoordinationController)
    controller.movement_map = json.loads(
        (PROJECT_ROOT / "data/metadata/movement_map.json").read_text(encoding="utf-8")
    )
    controller.conflict_matrix = json.loads(
        (PROJECT_ROOT / "data/metadata/junction_82_conflict_matrix.json").read_text(
            encoding="utf-8"
        )
    )
    controller.joint_config = JointCoordinationConfig(control_interval_seconds=0.2)
    controller.hdv_rule_config = SimpleNamespace(
        minimum_time_gap=2.5,
        movement_priority={"L": 1, "R": 2, "S": 3},
    )
    controller.rule_config = {
        "coordination": {},
        "integration": {
            "hdv_priority_detection_distance": 60.0,
            "hdv_reaction_time_seconds": 1.0,
            "joint_hdv_yield_comfortable_deceleration_mps2": 3.0,
            "hdv_physical_yield_buffer_m": 2.0,
        },
    }
    controller.native_hdv_service_activated_vehicle_ids = set()
    controller.emergency_vehicle_ids = set()
    controller.joint_approaching_hdv_yield_pairs = set()
    controller.joint_approaching_hdv_yield_pair_lock_count = 0
    controller.joint_approaching_hdv_yield_pair_release_count = 0
    controller.joint_natural_stopline_arrival_at = {"icv": 105.0, "hdv": 100.0}
    controller.joint_equal_priority_arrival_precedence_steps = 0
    controller.joint_equal_priority_arrival_precedence_pairs = set()
    controller._downstream_available = lambda _state: True
    ego = SimpleNamespace(
        vehicle_id="icv",
        vehicle_type="ICV",
        movement_id="W_L",
        lane_id="-23_3",
        turn="L",
        inside_target_junction=False,
        speed=13.89,
    )
    hdv = SimpleNamespace(
        vehicle_id="hdv",
        vehicle_type="HDV",
        movement_id="N_L",
        lane_id="-30_3",
        turn="L",
        inside_target_junction=False,
        distance_to_stop_line=42.2,
        speed=13.79,
    )

    assert controller._joint_right_side_hdv_yields_to_icv(ego=ego, hdv=hdv)
    assert not controller._joint_right_side_hdv_yields_to_icv(ego=hdv, hdv=ego)
    assert controller._joint_hdv_cannot_comfortably_yield(hdv)
    assert not controller._joint_hdv_cannot_comfortably_yield(
        hdv,
        native_response_already_active=True,
    )
    assert controller._joint_approaching_hdv_precedence_allows_icv(
        ego=ego,
        hdv=hdv,
        libsumo=Libsumo(),
    )
    assert controller.joint_approaching_hdv_yield_pairs == {("hdv", "icv")}
    assert controller.joint_arrival_order_only_yield_pairs == set()


def test_opposing_left_turn_yield_is_not_misclassified_as_hdv_legal_priority() -> None:
    class VehicleAPI:
        @staticmethod
        def getJunctionFoes(_vehicle_id: str, _distance: float):
            return (("hdv", 5.0, 20.0, 10.0, 25.0, "ego", "foe", True, False),)

    class Libsumo:
        vehicle = VehicleAPI()

    controller = object.__new__(JointCoordinationController)
    controller.movement_map = json.loads(
        (PROJECT_ROOT / "data/metadata/movement_map.json").read_text(encoding="utf-8")
    )
    controller.conflict_matrix = json.loads(
        (PROJECT_ROOT / "data/metadata/junction_82_conflict_matrix.json").read_text(
            encoding="utf-8"
        )
    )
    controller.rule_config = {
        "coordination": {"conflict_entry_distance_m": 18.0},
        "integration": {"hdv_priority_detection_distance": 60.0},
    }
    ego = SimpleNamespace(
        vehicle_id="icv",
        vehicle_type="ICV",
        movement_id="S_S",
        inside_target_junction=False,
    )
    hdv = SimpleNamespace(
        vehicle_id="hdv",
        vehicle_type="HDV",
        movement_id="N_L",
        inside_target_junction=False,
        distance_to_stop_line=0.1,
    )
    controller.state_by_vehicle = {"icv": ego, "hdv": hdv}
    controller._hdv_is_causally_blocked_for_conflict_prediction = lambda _state: False

    assert (
        controller._joint_legal_priority_hdv_ids(
            [_request("icv", "S_S", "-54_1", eta=5.0)],
            libsumo=Libsumo(),
        )
        == set()
    )


def test_near_simultaneous_straight_hdv_keeps_minor_link_precedence() -> None:
    controller = object.__new__(JointCoordinationController)
    controller.movement_map = json.loads(
        (PROJECT_ROOT / "data/metadata/movement_map.json").read_text(encoding="utf-8")
    )
    controller.joint_config = JointCoordinationConfig(control_interval_seconds=0.2)
    controller.hdv_rule_config = SimpleNamespace(
        minimum_time_gap=2.5,
        movement_priority={"L": 1, "R": 2, "S": 3},
    )
    controller.rule_config = {"coordination": {}}
    controller.joint_natural_stopline_arrival_at = {"icv": 100.0, "hdv": 101.0}
    ego = SimpleNamespace(
        vehicle_id="icv",
        movement_id="E_L",
        lane_id="-66_3",
        turn="L",
    )
    hdv = SimpleNamespace(
        vehicle_id="hdv",
        movement_id="N_S",
        lane_id="-30_2",
        turn="S",
    )

    assert not controller._joint_equal_priority_arrival_order_allows_icv(
        ego=ego,
        hdv=hdv,
    )


def test_arrival_precedence_braking_prepares_but_does_not_commit() -> None:
    controller = object.__new__(JointCoordinationController)
    pair = ("hdv", "icv")
    controller.joint_config = JointCoordinationConfig(control_interval_seconds=0.2)
    controller.rule_config = {
        "coordination": {
            "joint_equal_priority_arrival_response_maximum_lead_seconds": 2.5,
        },
        "metrics": {
            "stopped_speed_threshold": 0.1,
            "decelerating_acceleration_threshold": -0.5,
        },
        "integration": {
            "joint_approaching_hdv_yield_response_deceleration_mps2": -0.5,
            "joint_approaching_hdv_yield_immediate_response_deceleration_mps2": -1.0,
            "joint_approaching_hdv_yield_response_duration_seconds": 0.2,
        },
    }
    hdv = SimpleNamespace(
        vehicle_id="hdv",
        inside_target_junction=False,
        speed=8.0,
        acceleration=-0.8,
    )
    icv = SimpleNamespace(vehicle_id="icv", inside_target_junction=False)
    controller.state_by_vehicle = {"hdv": hdv, "icv": icv}
    controller.joint_approaching_hdv_yield_pairs = {pair}
    # Statutory ICV priority requires the same physical response handshake;
    # this pair is deliberately absent from the equal-priority set.
    controller.joint_equal_priority_arrival_precedence_pairs = set()
    controller.joint_natural_stopline_arrival_at = {"icv": 10.0, "hdv": 12.0}
    controller.joint_approaching_hdv_response_started_at = {}
    # The current ST transaction, not the generic refresh loop, owns this lock.
    controller.joint_arrival_precedence_response_required_pairs = {pair}
    controller.joint_approaching_hdv_prepare_response_pairs = set()
    controller.joint_approaching_hdv_prepare_response_pair_count = 0
    controller.joint_approaching_hdv_response_pairs = set()
    controller.joint_approaching_hdv_response_pair_count = 0
    controller.joint_commitment_preview_vehicle_ids = {"icv"}

    controller._refresh_joint_approaching_hdv_response_pairs(10.0)
    assert controller.joint_approaching_hdv_response_pairs == set()
    assert controller.joint_arrival_precedence_response_required_pairs == {pair}
    assert controller._joint_commitment_preview_validated_vehicle_ids() == frozenset()

    hdv.acceleration = 0.0
    controller.joint_approaching_hdv_yield_pairs.clear()
    controller._refresh_joint_approaching_hdv_response_pairs(10.2)
    assert controller.joint_approaching_hdv_response_started_at == {}
    assert controller.joint_arrival_precedence_response_required_pairs == {pair}

    hdv.acceleration = -0.8
    controller._refresh_joint_approaching_hdv_response_pairs(11.0)
    controller._refresh_joint_approaching_hdv_response_pairs(11.2)
    assert controller.joint_approaching_hdv_prepare_response_pairs == {pair}
    assert controller.joint_approaching_hdv_prepare_response_pair_count == 1
    assert controller.joint_approaching_hdv_response_pairs == set()
    assert controller.joint_approaching_hdv_response_pair_count == 0
    assert controller._joint_commitment_preview_validated_vehicle_ids() == frozenset()

    controller.joint_approaching_hdv_response_pairs.add(pair)
    assert controller._joint_commitment_preview_validated_vehicle_ids() == frozenset(
        {"icv"}
    )

    controller.joint_natural_stopline_arrival_at["hdv"] = 15.0
    assert not controller._joint_arrival_precedence_response_required(pair)


def test_conflict_window_uses_reversible_prepare_before_response_commit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller = object.__new__(JointCoordinationController)
    pair = ("hdv", "icv")
    controller.joint_config = SimpleNamespace(traversal_seconds=6.5)
    controller.rule_config = {
        "coordination": {
            "minimum_pet": 2.7,
            "safe_gap_minimum_hdv_pet_seconds": 2.7,
            "joint_equal_priority_arrival_response_maximum_lead_seconds": 2.5,
            "conflict_entry_distance_m": 18.0,
            "conflict_exit_distance_m": 42.0,
            "conflict_occupancy_seconds": 1.5,
        },
        "integration": {"hdv_prediction_acceleration": 1.5},
    }
    controller.reservation_manager = SpatiotemporalReservationManager(
        {"N_L": {"E_L": {"conflict": True}}},
        ReservationConfig(
            minimum_pet=2.7,
            traversal_seconds=6.5,
            conflict_entry_offset_seconds=3.8,
            conflict_occupancy_seconds=1.5,
        ),
    )
    controller.state_by_vehicle = {
        "icv": SimpleNamespace(
            vehicle_id="icv",
            vehicle_type="ICV",
            movement_id="N_L",
            distance_to_stop_line=9.59,
            speed=4.58,
            inside_target_junction=False,
        ),
        "hdv": SimpleNamespace(
            vehicle_id="hdv",
            vehicle_type="HDV",
            movement_id="E_L",
            distance_to_stop_line=97.3,
            speed=13.89,
            inside_target_junction=False,
        ),
    }
    controller.joint_natural_stopline_arrival_at = {
        "icv": 120.0,
        "hdv": 125.5,
    }
    controller.current_joint_plan = None
    controller.joint_approaching_hdv_yield_pairs = {pair}
    controller.joint_arrival_order_only_yield_pairs = set()
    controller.joint_approaching_hdv_yield_pair_release_count = 0
    controller.execution_right_vehicle_ids = set()
    controller.crossing_commitment_vehicle_ids = set()
    controller.crossing_authorized_vehicle_ids = set()
    controller.joint_arrival_precedence_response_required_pairs = set()
    controller.joint_approaching_hdv_response_pairs = set()
    controller.joint_commitment_preview_vehicle_ids = {"icv"}
    controller.joint_conflict_window_pending_response_preview_steps = 0
    controller.joint_conflict_window_pending_response_preview_pairs = set()
    controller.joint_approaching_hdv_precedence_planning_steps = 0
    controller.joint_approaching_hdv_precedence_planning_pairs = set()
    monkeypatch.setattr(
        controller,
        "_joint_approaching_hdv_precedence_allows_icv",
        lambda **_kwargs: True,
    )
    monkeypatch.setattr(
        controller,
        "_approaching_hdv_is_yielding_before_pair_conflict",
        lambda **_kwargs: False,
    )
    request = ICVRequest(
        vehicle_id="icv",
        movement_id="N_L",
        approach="N",
        turn="L",
        lane_id="north_left",
        distance_to_stop_line=9.59,
        speed=4.58,
        request_time=110.2,
        waiting_time=0.0,
        estimated_arrival_time=119.48,
        downstream_available=True,
        inside_conflict_zone=False,
    )
    occupancy = ReservationWindow(
        vehicle_id="hdv",
        movement_id="E_L",
        entry_time=126.30,
        exit_time=128.03,
        natural_entry_time=126.30,
        source="sumo_native_hdv",
        occupancy_is_conflict_interval=True,
    )

    assert controller._joint_fixed_occupancy_response_required(
        request=request,
        occupancy=occupancy,
        ego=controller.state_by_vehicle["icv"],
        pair=pair,
    )

    prepared = controller._annotate_hdv_yield_pairs(
        [occupancy], requests=[request], libsumo=object()
    )

    # Prepare is intentionally nonblocking so SUMO can produce the HDV yield,
    # but the response handshake still prevents an irreversible ICV commit.
    assert prepared[0].nonblocking_vehicle_ids == frozenset({"icv"})
    assert controller.joint_arrival_precedence_response_required_pairs == {pair}
    assert controller.joint_conflict_window_pending_response_preview_steps == 1
    assert controller.joint_conflict_window_pending_response_preview_pairs == {pair}
    assert controller._joint_commitment_preview_validated_vehicle_ids() == frozenset()

    controller.joint_approaching_hdv_response_pairs.add(pair)
    committed = controller._annotate_hdv_yield_pairs(
        [occupancy], requests=[request], libsumo=object()
    )

    assert committed[0].nonblocking_vehicle_ids == frozenset({"icv"})
    assert controller._joint_commitment_preview_validated_vehicle_ids() == frozenset(
        {"icv"}
    )


def test_natural_hdv_clearance_does_not_require_a_yield_response() -> None:
    controller = object.__new__(JointCoordinationController)
    pair = ("hdv", "icv")
    controller.joint_config = SimpleNamespace(traversal_seconds=6.5)
    controller.rule_config = {
        "coordination": {
            "safe_gap_minimum_hdv_pet_seconds": 2.7,
            "joint_hdv_response_handshake_minimum_pet_seconds": 2.0,
            "joint_equal_priority_arrival_response_maximum_lead_seconds": 2.5,
        }
    }
    controller.reservation_manager = SpatiotemporalReservationManager(
        {"N_L": {"S_S": {"conflict": True}}},
        ReservationConfig(
            minimum_pet=2.7,
            traversal_seconds=6.5,
            conflict_entry_offset_seconds=0.0,
            conflict_occupancy_seconds=1.0,
        ),
    )
    controller.safety_gate = SimpleNamespace(config=SimpleNamespace(minimum_pet=1.5))
    controller.state_by_vehicle = {
        "icv": SimpleNamespace(
            vehicle_id="icv",
            movement_id="N_L",
            distance_to_stop_line=20.0,
            speed=10.0,
        ),
        "hdv": SimpleNamespace(
            vehicle_id="hdv",
            movement_id="S_S",
            distance_to_stop_line=70.0,
            speed=10.0,
        ),
    }
    controller.joint_natural_stopline_arrival_at = {"icv": 10.0, "hdv": 15.0}
    request = ICVRequest(
        vehicle_id="icv",
        movement_id="N_L",
        approach="N",
        turn="L",
        lane_id="north_left",
        distance_to_stop_line=20.0,
        speed=10.0,
        request_time=8.0,
        waiting_time=0.0,
        estimated_arrival_time=10.0,
        downstream_available=True,
        inside_conflict_zone=False,
    )
    occupancy = ReservationWindow(
        vehicle_id="hdv",
        movement_id="S_S",
        entry_time=13.2,
        exit_time=14.2,
        natural_entry_time=13.2,
        source="sumo_native_hdv",
        occupancy_is_conflict_interval=True,
    )
    assert not controller._joint_arrival_precedence_response_required(pair)
    assert not controller._joint_fixed_occupancy_response_required(
        request=request,
        occupancy=occupancy,
        ego=controller.state_by_vehicle["icv"],
        pair=pair,
    )

    controller.rule_config["coordination"][
        "joint_hdv_response_handshake_minimum_pet_seconds"
    ] = 2.7
    assert not controller._joint_arrival_precedence_response_required(pair)
    assert controller._joint_fixed_occupancy_response_required(
        request=request,
        occupancy=occupancy,
        ego=controller.state_by_vehicle["icv"],
        pair=pair,
    )


def test_invariant_major_road_precedence_does_not_enter_response_rollback() -> None:
    controller = object.__new__(JointCoordinationController)
    controller.movement_map = json.loads(
        (PROJECT_ROOT / "data/metadata/movement_map.json").read_text(encoding="utf-8")
    )
    controller.conflict_matrix = json.loads(
        (PROJECT_ROOT / "data/metadata/junction_82_conflict_matrix.json").read_text(
            encoding="utf-8"
        )
    )
    controller.joint_config = SimpleNamespace(traversal_seconds=6.5)
    controller.rule_config = {
        "coordination": {
            "safe_gap_minimum_hdv_pet_seconds": 2.7,
            "joint_hdv_response_handshake_minimum_pet_seconds": 2.0,
        }
    }
    controller.reservation_manager = SpatiotemporalReservationManager(
        controller.conflict_matrix,
        ReservationConfig(
            minimum_pet=2.7,
            traversal_seconds=6.5,
            conflict_entry_offset_seconds=0.0,
            conflict_occupancy_seconds=1.0,
        ),
    )
    controller.safety_gate = SimpleNamespace(config=SimpleNamespace(minimum_pet=1.5))
    ego = SimpleNamespace(
        vehicle_id="icv",
        vehicle_type="ICV",
        movement_id="E_S",
        lane_id="-66_2",
        distance_to_stop_line=98.704,
        speed=13.89,
    )
    hdv = SimpleNamespace(
        vehicle_id="hdv",
        vehicle_type="HDV",
        movement_id="N_L",
        lane_id="-30_3",
        distance_to_stop_line=94.309,
        speed=13.623,
    )
    controller.state_by_vehicle = {"icv": ego, "hdv": hdv}
    controller.current_joint_plan = None
    controller.joint_invariant_native_precedence_steps = 0
    controller.joint_invariant_native_precedence_pairs = set()
    request = ICVRequest(
        vehicle_id="icv",
        movement_id="E_S",
        approach="E",
        turn="S",
        lane_id="-66_2",
        distance_to_stop_line=98.704,
        speed=13.89,
        request_time=89.0,
        waiting_time=0.0,
        estimated_arrival_time=96.106,
        downstream_available=True,
        inside_conflict_zone=False,
    )
    occupancy = ReservationWindow(
        vehicle_id="hdv",
        movement_id="N_L",
        lane_id="46#0_3",
        geometry_lane_id="-30_3",
        entry_time=97.087,
        exit_time=98.815,
        natural_entry_time=97.087,
        source="sumo_native_hdv",
        occupancy_is_conflict_interval=True,
    )

    assert controller._joint_static_approaching_hdv_yield_pair(ego=ego, hdv=hdv)
    assert not controller._joint_fixed_occupancy_response_required(
        request=request,
        occupancy=occupancy,
        ego=ego,
        pair=("hdv", "icv"),
    )
    assert controller.joint_invariant_native_precedence_steps == 1
    assert controller.joint_invariant_native_precedence_pairs == {("hdv", "icv")}


def test_strong_hdv_braking_immediately_latches_prepare_only() -> None:
    controller = object.__new__(JointCoordinationController)
    pair = ("hdv", "icv")
    controller.joint_config = JointCoordinationConfig(control_interval_seconds=0.2)
    controller.rule_config = {
        "coordination": {
            "joint_equal_priority_arrival_response_maximum_lead_seconds": 2.5,
        },
        "metrics": {
            "stopped_speed_threshold": 0.1,
            "decelerating_acceleration_threshold": -0.5,
        },
        "integration": {
            "joint_approaching_hdv_yield_response_deceleration_mps2": -0.5,
            "joint_approaching_hdv_yield_immediate_response_deceleration_mps2": -1.0,
            "joint_approaching_hdv_yield_response_duration_seconds": 0.6,
        },
    }
    controller.state_by_vehicle = {
        "hdv": SimpleNamespace(
            vehicle_id="hdv",
            inside_target_junction=False,
            speed=8.0,
            acceleration=-1.2,
        ),
        "icv": SimpleNamespace(vehicle_id="icv", inside_target_junction=False),
    }
    controller.joint_approaching_hdv_yield_pairs = {pair}
    controller.joint_natural_stopline_arrival_at = {"icv": 10.0, "hdv": 12.0}
    controller.joint_approaching_hdv_response_started_at = {}
    controller.joint_arrival_precedence_response_required_pairs = {pair}
    controller.joint_approaching_hdv_prepare_response_pairs = set()
    controller.joint_approaching_hdv_prepare_response_pair_count = 0
    controller.joint_approaching_hdv_response_pairs = set()
    controller.joint_approaching_hdv_response_pair_count = 0

    controller._refresh_joint_approaching_hdv_response_pairs(10.0)

    assert controller.joint_approaching_hdv_prepare_response_pairs == {pair}
    assert controller.joint_approaching_hdv_prepare_response_pair_count == 1
    assert controller.joint_approaching_hdv_response_pairs == set()
    assert controller.joint_approaching_hdv_response_started_at == {}
    assert controller.joint_approaching_hdv_response_pair_count == 0


def test_pending_arrival_precedence_response_blocks_only_acceleration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        RuleController,
        "_reservation_target_speed",
        lambda _self, _state, _grant, _simulation_time: 12.0,
    )
    controller = object.__new__(JointCoordinationController)
    pair = ("hdv", "icv")
    controller.joint_config = JointCoordinationConfig(control_interval_seconds=0.2)
    # The preview set is cleared after the no-stop commitment latches; the
    # physical response pair must keep shaping the final speed command.
    controller.joint_commitment_preview_vehicle_ids = set()
    controller.joint_approaching_hdv_yield_pairs = {pair}
    controller.joint_equal_priority_arrival_precedence_pairs = {pair}
    controller.joint_natural_stopline_arrival_at = {"icv": 10.0, "hdv": 12.0}
    controller.rule_config = {
        "coordination": {
            "joint_equal_priority_arrival_response_maximum_lead_seconds": 2.5,
        },
        "integration": {
            "joint_arrival_precedence_pending_maximum_acceleration_mps2": 2.0,
        },
    }
    controller.joint_approaching_hdv_response_pairs = set()
    controller.joint_arrival_precedence_response_required_pairs = {pair}
    controller.joint_arrival_precedence_rolling_hold_steps = 0
    controller.joint_arrival_precedence_rolling_hold_vehicle_ids = set()
    controller._joint_arrival_precedence_rolling_hold_samples = set()
    hdv = SimpleNamespace(vehicle_id="hdv", inside_target_junction=False)
    state = SimpleNamespace(
        vehicle_id="icv",
        inside_target_junction=False,
        speed=9.0,
    )
    controller.state_by_vehicle = {"hdv": hdv, "icv": state}

    assert controller._reservation_target_speed(state, None, 20.0) == pytest.approx(9.4)
    assert controller.joint_arrival_precedence_rolling_hold_steps == 1
    assert controller.joint_arrival_precedence_rolling_hold_vehicle_ids == {"icv"}

    controller.joint_approaching_hdv_response_pairs.add(pair)
    assert controller._reservation_target_speed(state, None, 20.2) == pytest.approx(
        12.0
    )


def test_v26_tracking_rebuilds_request_from_current_physical_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        RuleController,
        "_reservation_target_speed",
        lambda _self, _state, _grant, _simulation_time: 4.0,
    )
    controller = object.__new__(JointCoordinationController)
    controller.v26_residual_control_enabled = True
    controller.current_joint_plan = SimpleNamespace(
        passage_for=lambda vehicle_id: (
            SimpleNamespace(vehicle_id=vehicle_id) if vehicle_id == "icv" else None
        )
    )
    manager = SpatiotemporalReservationManager({"E_S": ()}, ReservationConfig())
    controller.joint_projector = V26ResidualCoordinationProjector(
        manager, JointCoordinationConfig()
    )
    captured: list[ICVRequest] = []

    def target_speed(_passage, request, **_kwargs):
        captured.append(request)
        return 8.0

    monkeypatch.setattr(controller.joint_projector, "target_speed", target_speed)
    stale = _request("icv", "E_S", "incoming_e_1", eta=10.0, distance=39.2)
    fresh = replace(stale, distance_to_stop_line=3.4, speed=5.6)
    controller.request_manager = SimpleNamespace(get=lambda _vehicle_id: stale)
    controller._request_from_state = lambda _state, _now: fresh
    controller.joint_conflict_profile_commitment_vehicle_ids = set()
    controller._verified_clear_terminal_acceleration_target = lambda **kwargs: kwargs[
        "target_speed"
    ]
    controller._joint_arrival_precedence_response_pending = lambda _state: False
    state = SimpleNamespace(
        vehicle_id="icv",
        speed=5.6,
        acceleration=-0.2,
        inside_target_junction=False,
    )

    assert controller._reservation_target_speed(state, None, 20.0) == 8.0
    assert captured == [fresh]
    assert captured[0].distance_to_stop_line == pytest.approx(3.4)


def test_conflict_profile_speed_cap_is_executed_inside_junction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        RuleController,
        "execute",
        lambda _self, _libsumo, _simulation_time: None,
    )
    commands: list[tuple[str, float, float]] = []

    class VehicleAPI:
        @staticmethod
        def slowDown(vehicle_id: str, speed: float, duration: float) -> None:
            commands.append((vehicle_id, speed, duration))

    controller = object.__new__(JointCoordinationController)
    controller.joint_conflict_speed_profiles = {
        "icv": (3.0, 23.072, ("priority_straight",))
    }
    controller.joint_conflict_profile_progress_m = {"icv": 5.0}
    controller.joint_conflict_profile_execution_steps = 0
    controller.joint_conflict_profile_execution_vehicle_ids = set()
    controller.state_by_vehicle = {
        "icv": SimpleNamespace(vehicle_id="icv", inside_target_junction=True)
    }
    controller._current_control_rows = [
        {"vehicle_id": "icv", "control_mode": "RULE_ENTER"}
    ]
    controller.timing = SimpleNamespace(vehicle_decision_interval=0.2)

    controller.execute(SimpleNamespace(vehicle=VehicleAPI()), 10.0)

    assert commands == [("icv", 3.0, 0.2)]
    assert controller.joint_conflict_profile_execution_steps == 1
    assert controller.joint_conflict_profile_execution_vehicle_ids == {"icv"}


def test_network_major_minor_pair_is_yield_fallback_when_sumo_foe_is_absent() -> None:
    class VehicleAPI:
        @staticmethod
        def getJunctionFoes(vehicle_id: str, distance: float):
            assert vehicle_id == "icv"
            assert distance == 78.0
            return ()

    class Libsumo:
        vehicle = VehicleAPI()

    controller = object.__new__(JointCoordinationController)
    controller.movement_map = json.loads(
        (PROJECT_ROOT / "data/metadata/movement_map.json").read_text(encoding="utf-8")
    )
    controller.conflict_matrix = json.loads(
        (PROJECT_ROOT / "data/metadata/junction_82_conflict_matrix.json").read_text(
            encoding="utf-8"
        )
    )
    controller.native_hdv_service_activated_vehicle_ids = set()
    controller.emergency_vehicle_ids = set()
    controller.rule_config = {
        "coordination": {"conflict_entry_distance_m": 18.0},
        "integration": {
            "hdv_priority_detection_distance": 60.0,
            "hdv_reaction_time_seconds": 1.0,
            "hdv_comfortable_deceleration": 4.2,
            "hdv_physical_yield_buffer_m": 2.0,
        },
    }
    controller._downstream_available = lambda _state: True
    controller.joint_approaching_hdv_yield_pairs = set()
    controller.joint_approaching_hdv_yield_pair_lock_count = 0
    controller.joint_approaching_hdv_yield_pair_release_count = 0
    ego = SimpleNamespace(
        vehicle_id="icv",
        vehicle_type="ICV",
        movement_id="E_S",
        lane_id="-5#1_1",
    )
    hdv = SimpleNamespace(
        vehicle_id="hdv",
        vehicle_type="HDV",
        movement_id="W_L",
        lane_id="13#0_3",
        inside_target_junction=False,
        distance_to_stop_line=58.0,
        speed=13.7,
    )

    assert controller._joint_static_approaching_hdv_yield_pair(ego=ego, hdv=hdv)
    assert not controller._joint_approaching_hdv_yields_to_icv(
        ego=ego,
        hdv=hdv,
        libsumo=Libsumo(),
    )
    assert controller.joint_approaching_hdv_yield_pairs == {("hdv", "icv")}

    controller.joint_approaching_hdv_yield_pairs.clear()
    hdv.distance_to_stop_line = 40.0
    assert controller._joint_hdv_cannot_comfortably_yield(hdv)
    assert controller._joint_approaching_hdv_precedence_allows_icv(
        ego=ego,
        hdv=hdv,
        libsumo=Libsumo(),
    )

    minor_ego = SimpleNamespace(
        vehicle_id="minor_icv",
        vehicle_type="ICV",
        movement_id="N_S",
        lane_id="-54_1",
    )
    assert not controller._joint_static_approaching_hdv_yield_pair(
        ego=minor_ego,
        hdv=hdv,
    )


def test_stopped_icv_releases_stale_yield_lock_when_hdv_cannot_comfortably_yield() -> (
    None
):
    class VehicleAPI:
        @staticmethod
        def getJunctionFoes(_vehicle_id: str, _distance: float):
            return (("hdv", 5.0, 20.0, 10.0, 25.0, "ego", "foe", False, True),)

    class Libsumo:
        vehicle = VehicleAPI()

    controller = object.__new__(JointCoordinationController)
    controller.native_hdv_service_activated_vehicle_ids = set()
    controller.emergency_vehicle_ids = set()
    controller.execution_right_vehicle_ids = set()
    controller.crossing_commitment_vehicle_ids = set()
    controller.rule_config = {
        "coordination": {"conflict_entry_distance_m": 0.0},
        "integration": {
            "hdv_priority_detection_distance": 60.0,
            "hdv_reaction_time_seconds": 1.0,
            "joint_hdv_yield_comfortable_deceleration_mps2": 3.0,
            "hdv_physical_yield_buffer_m": 2.0,
        },
        "metrics": {"stopped_speed_threshold": 0.1},
    }
    controller._downstream_available = lambda _state: True
    controller.joint_approaching_hdv_yield_pairs = {("hdv", "icv")}
    controller.joint_approaching_hdv_yield_pair_lock_count = 1
    controller.joint_approaching_hdv_yield_pair_release_count = 0
    ego = SimpleNamespace(vehicle_id="icv", vehicle_type="ICV", speed=0.0)
    hdv = SimpleNamespace(
        vehicle_id="hdv",
        vehicle_type="HDV",
        inside_target_junction=False,
        distance_to_stop_line=10.0,
        speed=10.0,
    )

    assert not controller._joint_approaching_hdv_yields_to_icv(
        ego=ego,
        hdv=hdv,
        libsumo=Libsumo(),
    )
    assert controller.joint_approaching_hdv_yield_pairs == set()
    assert controller.joint_approaching_hdv_yield_pair_release_count == 1


def test_stopped_hdv_yield_requires_robust_restart_gap() -> None:
    controller = object.__new__(JointCoordinationController)
    controller.rule_config = {
        "metrics": {"stopped_speed_threshold": 0.1},
        "integration": {
            "joint_approaching_hdv_yield_maximum_acceleration_mps2": 0.1,
            "hdv_prediction_acceleration": 1.5,
        },
        "coordination": {
            "minimum_pet": 2.7,
            "safe_gap_minimum_hdv_pet_seconds": 2.7,
            "conflict_entry_distance_m": 18.0,
            "conflict_exit_distance_m": 42.0,
        },
    }
    controller.joint_approaching_hdv_yield_pairs = {("hdv", "icv")}
    controller.joint_approaching_hdv_restart_gap_rejection_count = 0
    controller.joint_approaching_hdv_restart_gap_rejected_pairs = set()
    ego = SimpleNamespace(
        vehicle_id="icv",
        vehicle_type="ICV",
        inside_target_junction=False,
        distance_to_stop_line=5.0,
        speed=3.5,
    )
    stopped_hdv = SimpleNamespace(
        vehicle_id="hdv",
        vehicle_type="HDV",
        inside_target_junction=False,
        distance_to_stop_line=0.1,
        speed=0.0,
        acceleration=0.0,
    )

    assert not controller._joint_hdv_cannot_comfortably_yield(stopped_hdv)
    assert not controller._approaching_hdv_is_yielding_before_pair_conflict(
        ego=ego,
        other=stopped_hdv,
        libsumo=None,
    )
    assert controller.joint_approaching_hdv_restart_gap_rejection_count == 1
    assert controller.joint_approaching_hdv_restart_gap_rejected_pairs == {
        ("hdv", "icv")
    }

    ego.distance_to_stop_line = 0.0
    ego.speed = 13.89
    stopped_hdv.distance_to_stop_line = 10.0
    assert controller._approaching_hdv_is_yielding_before_pair_conflict(
        ego=ego,
        other=stopped_hdv,
        libsumo=None,
    )


def test_locked_joint_occupancies_include_execution_right_without_duplicates() -> None:
    controller = object.__new__(JointCoordinationController)
    controller.execution_right_vehicle_ids = {"executing", "already_fixed"}
    controller.crossing_commitment_vehicle_ids = set()
    controller.crossing_authorized_vehicle_ids = set()
    controller.reservation_entry_right_until = {}
    grants = {
        vehicle_id: SimpleNamespace(
            vehicle_id=vehicle_id,
            movement_id="E_S",
            reserved_entry_time=5.0,
            reserved_exit_time=11.5,
            reserved_lane_id="-66_1",
            predicted_entry_speed_mps=8.0,
            predicted_entry_delay_seconds=0.0,
        )
        for vehicle_id in ("executing", "already_fixed")
    }
    controller.grant_manager = SimpleNamespace(
        active_grant_for=lambda vehicle_id, _now: grants.get(vehicle_id)
    )

    windows = controller._locked_joint_occupancies(
        4.0,
        excluded_vehicle_ids={"already_fixed"},
    )

    assert [window.vehicle_id for window in windows] == ["executing"]


def test_hdv_yield_pair_survives_until_authorized_icv_clears() -> None:
    controller = object.__new__(JointCoordinationController)
    controller.state_by_vehicle = {
        "hdv": SimpleNamespace(
            vehicle_id="hdv",
            vehicle_type="HDV",
            inside_target_junction=False,
        ),
        "icv": SimpleNamespace(
            vehicle_id="icv",
            vehicle_type="ICV",
            inside_target_junction=True,
        ),
    }
    controller.execution_right_vehicle_ids = {"icv"}
    controller.crossing_commitment_vehicle_ids = {"icv"}
    controller.crossing_authorized_vehicle_ids = {"icv"}
    controller.joint_approaching_hdv_yield_pairs = {("hdv", "icv")}
    controller.joint_approaching_hdv_yield_pair_release_count = 0

    assert controller._annotate_hdv_yield_pairs([], requests=[], libsumo=None) == []
    assert controller.joint_approaching_hdv_yield_pairs == {("hdv", "icv")}
    assert controller.joint_approaching_hdv_yield_pair_release_count == 0


def test_hdv_yield_pair_uses_live_physical_priority_override_gate() -> None:
    controller = object.__new__(JointCoordinationController)
    controller.joint_approaching_hdv_yield_pairs = {("hdv", "icv")}
    controller.junction_priority_override_suppressed_step_count = 0
    controller.junction_priority_override_suppressed_vehicle_ids = set()
    state = SimpleNamespace(vehicle_id="icv", inside_target_junction=False)

    assert controller._controlled_priority_override_allowed(
        state,
        crossing_authorized=True,
        physical_icv_conflict_vehicle_ids=(),
        physical_hdv_conflict_vehicle_ids=(),
    )
    assert not controller._controlled_priority_override_allowed(
        state,
        crossing_authorized=True,
        physical_icv_conflict_vehicle_ids=(),
        physical_hdv_conflict_vehicle_ids=("hdv",),
    )
    assert controller.junction_priority_override_suppressed_step_count == 1
    assert controller.junction_priority_override_suppressed_vehicle_ids == {"icv"}


def test_exact_hdv_first_priority_override_is_pair_bound_and_short_lived() -> None:
    controller = object.__new__(JointCoordinationController)
    controller.joint_config = JointCoordinationConfig(traversal_seconds=1.0)
    controller.reservation_manager = _live_pair_manager(("S_S", "E_R"))
    controller.safety_gate = SimpleNamespace(config=SimpleNamespace(minimum_pet=1.5))
    controller.rule_config = {"coordination": {"safe_gap_minimum_hdv_pet_seconds": 2.7}}
    controller.current_joint_plan = None
    controller.joint_conflict_speed_profiles = {}
    controller.joint_conflict_profile_commitment_vehicle_ids = set()
    controller.state_by_vehicle = {
        "icv": SimpleNamespace(vehicle_id="icv", vehicle_type="ICV"),
        "cleared_hdv": SimpleNamespace(vehicle_id="cleared_hdv", vehicle_type="HDV"),
    }
    controller.current_joint_hard_occupancies_by_id = {
        "icv": ReservationWindow(
            vehicle_id="icv",
            movement_id="S_S",
            lane_id="south_straight",
            entry_time=14.0,
            exit_time=15.0,
            natural_entry_time=14.0,
            occupancy_is_conflict_interval=True,
        ),
        "cleared_hdv": ReservationWindow(
            vehicle_id="cleared_hdv",
            movement_id="E_R",
            lane_id="east_right",
            entry_time=10.0,
            exit_time=11.3,
            natural_entry_time=10.0,
            source="sumo_native_hdv",
            occupancy_is_conflict_interval=True,
        ),
    }
    controller.joint_exact_hdv_first_gap_contract_hdv_ids_by_vehicle = {
        "icv": frozenset({"cleared_hdv"})
    }
    controller.joint_exact_hdv_first_gap_contract_until_by_vehicle = {"icv": 12.0}
    controller.joint_exact_hdv_first_gap_priority_override_steps = 0
    controller.joint_exact_hdv_first_gap_priority_override_vehicle_ids = set()
    controller.joint_exact_hdv_first_gap_priority_override_pairs = set()
    controller.reservation_entry_right_until = {"icv": 11.0}
    controller.crossing_commitment_vehicle_ids = set()
    controller.junction_priority_override_suppressed_step_count = 0
    controller.junction_priority_override_suppressed_vehicle_ids = set()
    state = SimpleNamespace(
        vehicle_id="icv", simulation_time=10.0, inside_target_junction=False
    )

    assert controller._controlled_priority_override_allowed(
        state,
        crossing_authorized=True,
        physical_icv_conflict_vehicle_ids=(),
        physical_hdv_conflict_vehicle_ids=("cleared_hdv",),
    )
    assert not controller._controlled_priority_override_allowed(
        state,
        crossing_authorized=True,
        physical_icv_conflict_vehicle_ids=("another_icv",),
        physical_hdv_conflict_vehicle_ids=("cleared_hdv",),
    )
    assert not controller._controlled_priority_override_allowed(
        state,
        crossing_authorized=True,
        physical_icv_conflict_vehicle_ids=(),
        physical_hdv_conflict_vehicle_ids=("new_hdv",),
    )

    controller.reservation_entry_right_until = {}
    controller.crossing_commitment_vehicle_ids = {"icv"}
    state.simulation_time = 10.2
    assert controller._controlled_priority_override_allowed(
        state,
        crossing_authorized=True,
        physical_icv_conflict_vehicle_ids=(),
        physical_hdv_conflict_vehicle_ids=("cleared_hdv",),
    )
    suppression_before_drift = getattr(
        controller, "joint_live_priority_override_suppression_steps", 0
    )
    safe_candidate = controller.current_joint_hard_occupancies_by_id["icv"]
    controller.current_joint_hard_occupancies_by_id["icv"] = replace(
        safe_candidate,
        entry_time=11.68,
        exit_time=12.68,
        natural_entry_time=11.68,
    )
    assert not controller._controlled_priority_override_allowed(
        state,
        crossing_authorized=True,
        physical_icv_conflict_vehicle_ids=(),
        physical_hdv_conflict_vehicle_ids=(),
    )
    assert (
        controller.joint_live_priority_override_suppression_steps
        == suppression_before_drift + 1
    )
    controller.current_joint_hard_occupancies_by_id["icv"] = safe_candidate
    state.simulation_time = 12.0
    assert not controller._controlled_priority_override_allowed(
        state,
        crossing_authorized=True,
        physical_icv_conflict_vehicle_ids=(),
        physical_hdv_conflict_vehicle_ids=("cleared_hdv",),
    )
    assert controller.joint_exact_hdv_first_gap_priority_override_steps == 2
    assert controller.joint_exact_hdv_first_gap_priority_override_vehicle_ids == {"icv"}
    assert controller.joint_exact_hdv_first_gap_priority_override_pairs == {
        ("cleared_hdv", "icv")
    }


def test_crossing_authorized_icv_is_not_reintroduced_as_joint_request() -> None:
    controller = object.__new__(JointCoordinationController)
    request = _request("icv", "E_S", "-66_1", eta=5.0)
    controller.request_manager = SimpleNamespace(active_requests=lambda: [request])
    controller.execution_right_vehicle_ids = set()
    controller.crossing_commitment_vehicle_ids = set()
    controller.crossing_authorized_vehicle_ids = {request.vehicle_id}
    controller.reservation_entry_right_until = {}
    controller.joint_native_fallback_vehicle_ids = set()

    assert controller._joint_control_requests(0.0) == []


def test_sumo_native_arbitration_icv_is_a_fixed_joint_input() -> None:
    controller = object.__new__(JointCoordinationController)
    request = _request("native_arbitration", "S_L", "-54_3", eta=5.0)
    controller.request_manager = SimpleNamespace(active_requests=lambda: [request])
    controller.execution_right_vehicle_ids = set()
    controller.crossing_commitment_vehicle_ids = set()
    controller.crossing_authorized_vehicle_ids = set()
    controller.sumo_native_arbitration_vehicle_ids = {request.vehicle_id}
    controller.reservation_entry_right_until = {}
    controller.joint_native_fallback_vehicle_ids = set()
    controller.reservation_replan_wait_vehicle_ids = set()
    controller.reservation_replan_not_before = {}

    assert controller._joint_control_requests(0.0) == []


@pytest.mark.parametrize(
    "lock_source", ("crossing_authorized", "sumo_native_arbitration")
)
def test_joint_grant_sync_preserves_physically_owned_vehicle(
    lock_source: str,
) -> None:
    controller = object.__new__(JointCoordinationController)
    controller.execution_right_vehicle_ids = set()
    controller.crossing_commitment_vehicle_ids = set()
    controller.crossing_authorized_vehicle_ids = set()
    controller.sumo_native_arbitration_vehicle_ids = set()
    if lock_source == "crossing_authorized":
        controller.crossing_authorized_vehicle_ids.add("authorized")
    else:
        controller.sumo_native_arbitration_vehicle_ids.add("authorized")
    controller.reservation_entry_right_until = {}
    controller.state_by_vehicle = {}
    controller.vehicle_types = {"authorized": "ICV"}
    controller.joint_config = JointCoordinationConfig()
    controller.reservation_manager = SimpleNamespace(
        config=SimpleNamespace(validity_grace_seconds=1.0)
    )
    grant = SimpleNamespace(
        vehicle_id="authorized",
        grant_status=GRANT_ACTIVE,
    )
    revoked: list[tuple[str, str]] = []
    controller.grant_manager = SimpleNamespace(
        grants={"grant": grant},
        revoke=lambda vehicle_id, reason: revoked.append((vehicle_id, reason)),
        active_grant_for=lambda _vehicle_id, _now: grant,
        issue_for_reservations=lambda **_kwargs: [],
    )
    controller.grant_issued_count = 0
    controller.reservation_grant_count = 0
    controller.reservation_plan_count = 0
    controller.reservation_rejected_count = 0
    controller.reservation_delays = []
    controller.reservation_safe_conflicting_pair_count = 0
    controller.granting_decision_count = 0
    controller.maximum_grants_per_decision = 0
    controller.parallel_grant_decision_count = 0
    controller.multi_movement_grant_decision_count = 0
    controller.rows = {"grant_log": []}
    plan = JointCoordinationPlan(
        simulation_time=10.0,
        passages=(),
        rejected_vehicle_ids=(),
        conflict_schedule=(),
        all_hard_constraints_satisfied=True,
        no_stop_vehicle_count=0,
        source="test",
    )

    controller._synchronize_joint_grants(
        plan=plan,
        requests=[],
        fixed_occupancies=[],
        simulation_time=10.0,
    )

    assert revoked == []


def test_joint_grant_sync_commits_subgrid_retime_before_same_tick_lock() -> None:
    controller = object.__new__(JointCoordinationController)
    controller.execution_right_vehicle_ids = set()
    controller.crossing_commitment_vehicle_ids = set()
    controller.crossing_authorized_vehicle_ids = set()
    controller.sumo_native_arbitration_vehicle_ids = set()
    controller.joint_staged_hdv_follower_prepared_vehicle_ids = {"earlier"}
    controller.reservation_entry_right_until = {}
    controller.state_by_vehicle = {}
    controller.vehicle_types = {"earlier": "ICV", "later": "ICV"}
    controller.joint_config = JointCoordinationConfig(
        projection_step_seconds=0.1,
        traversal_seconds=1.0,
    )
    controller.reservation_manager = _live_pair_manager(
        ("N_L", "E_S"),
        minimum_pet=2.7,
    )
    controller.conflict_matrix = {
        "matrix": controller.reservation_manager.conflict_matrix
    }
    earlier = Grant(
        grant_id="grant_earlier",
        vehicle_id="earlier",
        movement_id="N_L",
        phase_id="reservation_timeline",
        issued_time=9.0,
        valid_from=9.0,
        valid_until=20.0,
        reserved_entry_time=10.052,
        reserved_exit_time=11.052,
        reserved_lane_id="north_left",
        original_reserved_entry_time=10.052,
        original_reserved_exit_time=11.052,
    )
    later = Grant(
        grant_id="grant_later",
        vehicle_id="later",
        movement_id="E_S",
        phase_id="reservation_timeline",
        issued_time=9.0,
        valid_from=9.0,
        valid_until=20.0,
        reserved_entry_time=13.7,
        reserved_exit_time=14.7,
        reserved_lane_id="east_straight",
        original_reserved_entry_time=13.7,
        original_reserved_exit_time=14.7,
    )
    grants_by_id = {earlier.grant_id: earlier, later.grant_id: later}
    controller.grant_manager = SimpleNamespace(
        grants=grants_by_id,
        active_grant_for=lambda vehicle_id, _now: next(
            (
                grant
                for grant in grants_by_id.values()
                if grant.vehicle_id == vehicle_id and grant.grant_status == GRANT_ACTIVE
            ),
            None,
        ),
        issue_for_reservations=lambda **_kwargs: [],
    )
    controller.current_joint_grant_commitment_vehicle_ids = set()
    controller.joint_native_fallback_vehicle_ids = set()
    controller.joint_conflict_speed_profiles = {}
    controller.joint_conflict_profile_progress_m = {}
    controller.joint_conflict_profile_last_observation = {}
    controller.joint_conflict_profile_inside_vehicle_ids = set()
    controller.joint_conflict_profile_commitment_vehicle_ids = set()
    controller.joint_conflict_profile_contract_plan_by_vehicle = {}
    controller.current_joint_hard_occupancies_by_id = {}
    controller.reservation_retime_count = 0
    controller.grant_issued_count = 0
    controller.reservation_grant_count = 0
    controller.reservation_plan_count = 0
    controller.reservation_rejected_count = 0
    controller.reservation_delays = []
    controller.reservation_safe_conflicting_pair_count = 0
    controller.granting_decision_count = 0
    controller.maximum_grants_per_decision = 0
    controller.parallel_grant_decision_count = 0
    controller.multi_movement_grant_decision_count = 0
    controller.rows = {"grant_log": []}
    plan = JointCoordinationPlan(
        simulation_time=9.8,
        passages=(
            CoordinatedVehiclePassage(
                vehicle_id="earlier",
                movement_id="N_L",
                lane_id="north_left",
                target_stopline_time=10.0,
                target_crossing_speed=4.0,
                earliest_arrival_time=10.0,
                latest_no_stop_arrival_time=None,
                requires_stop=True,
                priority=1.0,
                projection_delay_seconds=0.0,
            ),
            CoordinatedVehiclePassage(
                vehicle_id="later",
                movement_id="E_S",
                lane_id="east_straight",
                target_stopline_time=13.7,
                target_crossing_speed=4.0,
                earliest_arrival_time=13.7,
                latest_no_stop_arrival_time=None,
                requires_stop=True,
                priority=1.0,
                projection_delay_seconds=0.0,
            ),
        ),
        rejected_vehicle_ids=(),
        conflict_schedule=(
            PairwiseConflictSchedule(
                first_vehicle_id="earlier",
                second_vehicle_id="later",
                first_interval=(10.0, 11.0),
                second_interval=(13.7, 14.7),
                pet_seconds=2.7,
            ),
        ),
        all_hard_constraints_satisfied=True,
        no_stop_vehicle_count=0,
        source="same_tick_lock_test",
    )
    controller.current_joint_plan = plan

    assert not controller._grants_have_safe_reservations(
        earlier,
        later,
        simulation_time=9.8,
    )

    controller._synchronize_joint_grants(
        plan=plan,
        requests=[
            _request("earlier", "N_L", "north_left", eta=10.0),
            _request("later", "E_S", "east_straight", eta=13.7),
        ],
        fixed_occupancies=[],
        simulation_time=9.8,
    )

    assert earlier.reserved_entry_time == pytest.approx(10.0)
    assert earlier.reserved_exit_time == pytest.approx(11.0)
    assert earlier.retime_count == 0
    assert controller.reservation_retime_count == 0

    controller.hard_counters = {
        "duplicate_active_grant_count": 0,
        "conflicting_parallel_grant_count": 0,
    }
    controller.grant_consistency_events = []
    controller._count_grant_consistency(9.8)

    assert controller.hard_counters["conflicting_parallel_grant_count"] == 0
    assert not controller.grant_consistency_events


def test_joint_grant_sync_atomically_holds_rejected_active_request() -> None:
    controller = object.__new__(JointCoordinationController)
    controller.execution_right_vehicle_ids = set()
    controller.crossing_commitment_vehicle_ids = set()
    controller.crossing_authorized_vehicle_ids = set()
    controller.sumo_native_arbitration_vehicle_ids = set()
    controller.reservation_entry_right_until = {}
    controller.state_by_vehicle = {
        "icv": SimpleNamespace(
            vehicle_id="icv",
            speed=0.09,
            distance_to_stop_line=0.008,
            inside_target_junction=False,
        )
    }
    controller.vehicle_types = {"icv": "ICV"}
    controller.joint_config = JointCoordinationConfig()
    controller.rule_config = {
        "coordination": {"joint_stoppable_replan_hold_seconds": 0.6},
        "metrics": {"stopped_speed_threshold": 0.1},
        "safety": {"stop_line_buffer": 2.0},
        "timing": {"vehicle_decision_interval": 0.2},
    }
    controller.reservation_manager = SimpleNamespace(
        config=SimpleNamespace(validity_grace_seconds=1.0)
    )
    grant = SimpleNamespace(vehicle_id="icv", grant_status=GRANT_ACTIVE)
    direct_revocations: list[tuple[str, str]] = []
    controller.grant_manager = SimpleNamespace(
        grants={"grant": grant},
        revoke=lambda vehicle_id, reason: direct_revocations.append(
            (vehicle_id, reason)
        ),
        active_grant_for=lambda _vehicle_id, _now: None,
        issue_for_reservations=lambda **_kwargs: [],
    )
    controller.grant_issued_count = 0
    controller.reservation_grant_count = 0
    controller.reservation_plan_count = 0
    controller.reservation_rejected_count = 0
    controller.reservation_delays = []
    controller.reservation_safe_conflicting_pair_count = 0
    controller.granting_decision_count = 0
    controller.maximum_grants_per_decision = 0
    controller.parallel_grant_decision_count = 0
    controller.multi_movement_grant_decision_count = 0
    controller.rows = {"grant_log": []}
    controller.reservation_replan_wait_vehicle_ids = set()
    controller.reservation_replan_not_before = {}
    controller.sumo_native_ungranted_vehicle_ids = set()
    controller.sumo_native_delegated_at = {}
    controller.joint_stoppable_unsafe_commitment_replan_count = 0
    controller.joint_stoppable_unsafe_commitment_replan_vehicle_ids = set()
    atomic_revocations: list[tuple[object, str, float]] = []
    controller._revoke_grant_for_atomic_replan = (
        lambda candidate, *, reason, simulation_time: atomic_revocations.append(
            (candidate, reason, simulation_time)
        )
    )
    plan = JointCoordinationPlan(
        simulation_time=10.0,
        passages=(),
        rejected_vehicle_ids=("icv",),
        conflict_schedule=(),
        all_hard_constraints_satisfied=True,
        no_stop_vehicle_count=0,
        source="test",
    )

    controller._synchronize_joint_grants(
        plan=plan,
        requests=[_request("icv", "E_S", "-66_1", eta=12.0)],
        fixed_occupancies=[],
        simulation_time=10.0,
    )

    assert direct_revocations == []
    assert atomic_revocations == [(grant, "joint_plan_replaced", 10.0)]
    assert controller.reservation_replan_wait_vehicle_ids == {"icv"}
    assert controller.reservation_replan_not_before == {"icv": pytest.approx(10.6)}
    assert controller.sumo_native_ungranted_vehicle_ids == set()
    assert controller.joint_stoppable_unsafe_commitment_replan_count == 1
    assert controller.joint_stoppable_unsafe_commitment_replan_vehicle_ids == {"icv"}


def test_displaceable_joint_grant_reenters_receding_horizon_projection() -> None:
    controller = object.__new__(JointCoordinationController)
    controller.joint_config = JointCoordinationConfig()
    controller.joint_required_stop_staging_buffer_m = 12.0
    controller.rule_config = {"metrics": {"stopped_speed_threshold": 0.1}}
    request = _request("committed", "E_S", "-66_1", eta=5.0)
    previous = CoordinatedVehiclePassage(
        vehicle_id=request.vehicle_id,
        movement_id=request.movement_id,
        lane_id=request.lane_id,
        target_stopline_time=9.0,
        target_crossing_speed=8.0,
        earliest_arrival_time=5.0,
        latest_no_stop_arrival_time=9.0,
        requires_stop=False,
        priority=0.8,
        projection_delay_seconds=4.0,
    )
    controller.current_joint_plan = JointCoordinationPlan(
        simulation_time=0.0,
        passages=(previous,),
        rejected_vehicle_ids=(),
        conflict_schedule=(),
        all_hard_constraints_satisfied=True,
        no_stop_vehicle_count=1,
        source="previous",
    )
    grant = Grant(
        grant_id="grant_committed",
        vehicle_id=request.vehicle_id,
        movement_id=request.movement_id,
        phase_id="reservation_timeline",
        issued_time=0.0,
        valid_from=0.0,
        valid_until=12.0,
        reserved_entry_time=9.0,
        reserved_exit_time=15.5,
        reserved_lane_id=request.lane_id,
        original_reserved_entry_time=9.0,
        original_reserved_exit_time=15.5,
    )
    controller.grant_manager = SimpleNamespace(
        active_grant_for=lambda vehicle_id, _now: (
            grant if vehicle_id == request.vehicle_id else None
        )
    )
    controller._grant_is_physically_displaceable = lambda *_args, **_kwargs: True
    commitments = controller._active_joint_grant_commitments(
        (request,), simulation_time=1.0
    )
    drifting_action = JointCoordinationAction(
        simulation_time=1.0,
        intents=(
            VehiclePassageIntent(
                request.vehicle_id,
                priority=1.0,
                desired_arrival_time=9.0,
                target_crossing_speed=6.0,
            ),
        ),
        source="moving_horizon_actor",
    )

    plan = _projector().project(
        drifting_action,
        requests=(request,),
        committed_passages=commitments,
    )

    passage = plan.passage_for(request.vehicle_id)
    assert passage is not None
    assert passage.target_stopline_time < 9.0
    assert passage.target_stopline_time == pytest.approx(passage.earliest_arrival_time)
    assert commitments == ()
    assert passage.source == "joint_coordination_projection"
    assert grant.retime_count == 0


def test_joint_rolling_planner_owns_only_physically_displaceable_grants() -> None:
    controller = object.__new__(JointCoordinationController)
    grant = SimpleNamespace(vehicle_id="icv")
    calls: list[tuple[object, float, bool]] = []

    def displaceable(
        candidate: object,
        simulation_time: float,
        *,
        enforce_retime_limit: bool = True,
    ) -> bool:
        calls.append((candidate, simulation_time, enforce_retime_limit))
        return True

    controller._grant_is_physically_displaceable = displaceable

    assert controller._fixed_occupancy_revalidation_owned_by_rolling_planner(
        grant,
        10.0,
    )
    assert calls == [(grant, 10.0, False)]

    controller._grant_is_physically_displaceable = lambda *_args, **_kwargs: False
    assert not controller._fixed_occupancy_revalidation_owned_by_rolling_planner(
        grant,
        10.0,
    )

    controller.sumo_native_arbitration_vehicle_ids = {"icv"}
    controller._grant_is_physically_displaceable = lambda *_args, **_kwargs: (
        pytest.fail("SUMO-native occupancy must not be paper-retimed")
    )
    assert controller._fixed_occupancy_revalidation_owned_by_rolling_planner(
        grant,
        10.0,
    )

    controller.joint_staged_hdv_follower_prepared_vehicle_ids = {"icv"}
    controller._grant_is_physically_displaceable = lambda *_args, **_kwargs: (
        pytest.fail("generic displaceability must not inspect a prepared transaction")
    )
    assert controller._fixed_occupancy_revalidation_owned_by_rolling_planner(
        grant,
        10.0,
    )


@pytest.mark.parametrize(
    ("ego_response", "foe_response", "distance_to_stop_line"),
    (
        (True, False, 50.0),
        (False, False, 50.0),
        (False, True, 15.0),
        (False, True, 61.0),
    ),
)
def test_approaching_hdv_requires_exact_comfortable_sumo_yield_proof(
    ego_response: bool,
    foe_response: bool,
    distance_to_stop_line: float,
) -> None:
    class VehicleAPI:
        @staticmethod
        def getJunctionFoes(_vehicle_id: str, _distance: float):
            return (
                (
                    "hdv",
                    20.0,
                    35.0,
                    25.0,
                    40.0,
                    "ego",
                    "foe",
                    ego_response,
                    foe_response,
                ),
            )

    class Libsumo:
        vehicle = VehicleAPI()

    controller = object.__new__(JointCoordinationController)
    controller.native_hdv_service_activated_vehicle_ids = set()
    controller.emergency_vehicle_ids = set()
    controller.rule_config = {
        "coordination": {"conflict_entry_distance_m": 0.0},
        "integration": {
            "hdv_priority_detection_distance": 60.0,
            "hdv_reaction_time_seconds": 1.0,
            "hdv_comfortable_deceleration": 4.2,
            "hdv_physical_yield_buffer_m": 2.0,
        },
    }
    controller._downstream_available = lambda _state: True
    controller.joint_approaching_hdv_yield_pairs = set()
    controller.joint_approaching_hdv_yield_pair_lock_count = 0
    controller.joint_approaching_hdv_yield_pair_release_count = 0

    assert not controller._joint_approaching_hdv_yields_to_icv(
        ego=SimpleNamespace(vehicle_id="icv", vehicle_type="ICV"),
        hdv=SimpleNamespace(
            vehicle_id="hdv",
            vehicle_type="HDV",
            inside_target_junction=False,
            distance_to_stop_line=distance_to_stop_line,
            speed=10.0,
        ),
        libsumo=Libsumo(),
    )


def test_conflicting_icvs_are_minimally_time_shifted_without_stopping() -> None:
    projector = _projector()
    requests = (
        _request("east", "E_L", "-66_3", eta=5.0),
        _request("north", "N_L", "-30_3", eta=5.0),
    )
    action = JointCoordinationAction(
        simulation_time=0.0,
        intents=(
            VehiclePassageIntent("east", 0.9, 5.0, 8.0),
            VehiclePassageIntent("north", 0.8, 5.0, 8.0),
        ),
        source="dreamerv3_rs_joint_actor",
    )

    plan = projector.project(action, requests=requests)

    assert plan.no_stop_vehicle_count == 2
    east = plan.passage_for("east")
    north = plan.passage_for("north")
    assert east is not None and north is not None
    assert east.target_stopline_time == pytest.approx(5.0)
    assert north.target_stopline_time > 5.0
    assert north.target_stopline_time < 8.0
    assert plan.conflict_schedule
    assert min(row.pet_seconds for row in plan.conflict_schedule) >= 2.0 - 1.0e-9


def test_locked_passage_is_not_moved_by_new_joint_projection() -> None:
    projector = _projector()
    request = _request("new", "N_L", "-30_3", eta=5.0)
    locked = CoordinatedVehiclePassage(
        vehicle_id="locked",
        movement_id="E_L",
        lane_id="-66_3",
        target_stopline_time=5.0,
        target_crossing_speed=8.0,
        earliest_arrival_time=5.0,
        latest_no_stop_arrival_time=8.0,
        requires_stop=False,
        priority=1.0,
        projection_delay_seconds=0.0,
    )
    action = JointCoordinationAction(
        simulation_time=0.0,
        intents=(VehiclePassageIntent("new", 1.0, 5.0, 8.0),),
        source="dreamerv3_rs_joint_actor",
    )

    plan = projector.project(
        action,
        requests=(request,),
        locked_passages=(locked,),
    )

    passage = plan.passage_for("new")
    assert passage is not None
    assert locked.target_stopline_time == 5.0
    assert passage.target_stopline_time != locked.target_stopline_time


def test_continuous_tracking_contract_covers_planned_hard_conflicts_only() -> None:
    projector = _projector()
    request = _request("ego", "S_L", "-54_3", eta=5.0)
    blocker = ReservationWindow(
        vehicle_id="inside_icv",
        movement_id="E_L",
        entry_time=0.0,
        exit_time=2.0,
        natural_entry_time=0.0,
        source="icv_inside_intersection",
        occupancy_is_conflict_interval=True,
    )
    plan = projector.project(
        teacher_joint_action((request,), simulation_time=0.0),
        requests=(request,),
        fixed_occupancies=(blocker,),
    )

    assert continuous_tracking_contract_satisfied(
        plan,
        vehicle_id="ego",
        simulation_time=1.0,
        observed_conflict_vehicle_ids=("inside_icv",),
        hard_occupancy_vehicle_ids={"inside_icv"},
    )
    assert not continuous_tracking_contract_satisfied(
        plan,
        vehicle_id="ego",
        simulation_time=1.0,
        observed_conflict_vehicle_ids=("unplanned_hdv",),
        hard_occupancy_vehicle_ids={"inside_icv"},
    )


def test_continuous_tracking_contract_rejects_stop_plan() -> None:
    passage = CoordinatedVehiclePassage(
        vehicle_id="ego",
        movement_id="E_S",
        lane_id="-66_1",
        target_stopline_time=5.0,
        target_crossing_speed=8.0,
        earliest_arrival_time=3.0,
        latest_no_stop_arrival_time=4.0,
        requires_stop=True,
        priority=1.0,
        projection_delay_seconds=2.0,
    )
    plan = JointCoordinationPlan(
        simulation_time=0.0,
        passages=(passage,),
        rejected_vehicle_ids=(),
        conflict_schedule=(),
        all_hard_constraints_satisfied=True,
        no_stop_vehicle_count=0,
        source="test",
    )

    assert not continuous_tracking_contract_satisfied(
        plan,
        vehicle_id="ego",
        simulation_time=1.0,
        observed_conflict_vehicle_ids=(),
        hard_occupancy_vehicle_ids=set(),
    )


def test_live_joint_tracking_holds_when_exact_pet_contradicts_plan() -> None:
    assert live_joint_tracking_risk_requires_hold(
        exact_conflict_evidence=True,
        has_physical_conflict=True,
        ttc=None,
        pet=0.82,
        minimum_ttc=1.5,
        minimum_pet=1.5,
    )
    assert not live_joint_tracking_risk_requires_hold(
        exact_conflict_evidence=True,
        has_physical_conflict=True,
        ttc=None,
        pet=2.1,
        minimum_ttc=1.5,
        minimum_pet=1.5,
    )
    assert not live_joint_tracking_risk_requires_hold(
        exact_conflict_evidence=True,
        has_physical_conflict=False,
        ttc=None,
        pet=0.82,
        minimum_ttc=1.5,
        minimum_pet=1.5,
    )


def test_live_joint_tracking_holds_when_exact_pair_metric_is_unavailable() -> None:
    assert live_joint_tracking_risk_requires_hold(
        exact_conflict_evidence=True,
        has_physical_conflict=True,
        ttc=None,
        pet=None,
        minimum_ttc=1.5,
        minimum_pet=1.5,
    )
    assert not live_joint_tracking_risk_requires_hold(
        exact_conflict_evidence=False,
        has_physical_conflict=True,
        ttc=None,
        pet=None,
        minimum_ttc=1.5,
        minimum_pet=1.5,
    )


def test_rejected_stopline_request_can_build_exact_gap_commitment() -> None:
    controller = object.__new__(JointCoordinationController)
    controller.joint_config = JointCoordinationConfig()
    request = _request(
        "rejected",
        "E_L",
        "-66_3",
        eta=5.0,
        distance=0.2,
        request_time=0.0,
    )
    intent = VehiclePassageIntent(
        vehicle_id=request.vehicle_id,
        priority=0.9,
        desired_arrival_time=8.0,
        target_crossing_speed=9.0,
    )

    passage = controller._immediate_joint_passage(
        request=request,
        intent=intent,
        passage=None,
        simulation_time=5.0,
    )

    assert passage.vehicle_id == request.vehicle_id
    assert passage.target_stopline_time == pytest.approx(5.0)
    assert passage.target_crossing_speed == pytest.approx(9.0)
    assert passage.requires_stop
    assert passage.source == "joint_exact_gap_immediate_commitment"


def test_immediate_commitment_models_command_to_line_startup_delay() -> None:
    controller = object.__new__(JointCoordinationController)
    controller.joint_config = JointCoordinationConfig(maximum_acceleration_mps2=2.6)
    request = replace(
        _request("stopped", "W_L", "-23_3", eta=5.0, distance=0.986),
        speed=0.012,
    )
    intent = VehiclePassageIntent(
        vehicle_id=request.vehicle_id,
        priority=1.0,
        desired_arrival_time=5.0,
        target_crossing_speed=6.0,
    )

    passage = controller._immediate_joint_passage(
        request=request,
        intent=intent,
        passage=None,
        simulation_time=5.0,
    )

    expected = startup_line_crossing_delay_seconds(
        distance_to_stop_line_m=0.986,
        speed_mps=0.012,
        acceleration_mps2=2.6,
    )
    assert expected == pytest.approx(0.866, abs=0.002)
    assert passage.predicted_stopline_speed == pytest.approx(0.012)
    assert passage.predicted_stopline_delay_seconds == pytest.approx(expected)
    assert passage.as_window(6.5).predicted_entry_delay_seconds == pytest.approx(
        expected
    )


def test_exact_gap_recognizes_accelerating_inside_hdv_as_clearing() -> None:
    controller = object.__new__(JointCoordinationController)
    controller.rule_config = {"metrics": {"stopped_speed_threshold": 0.1}}
    hdv = SimpleNamespace(
        vehicle_id="hdv",
        vehicle_type="HDV",
        inside_target_junction=True,
        speed=0.48,
        acceleration=2.4,
    )
    controller.state_by_vehicle = {"hdv": hdv}
    occupancy = ReservationWindow(
        vehicle_id="hdv",
        movement_id="S_L",
        lane_id=":junction_0",
        entry_time=5.0,
        exit_time=6.0,
        natural_entry_time=5.0,
        source="sumo_native_hdv",
        blocks_until_vehicle_clears=True,
    )
    context = SimpleNamespace(
        conflicting_vehicle_ids=("hdv",),
        physical_hdv_conflict_vehicle_ids=("hdv",),
        hdv_precedence_vehicle_ids=(),
        exact_junction_foes_available=True,
        native_priority_open=True,
    )

    assert controller._inside_hdv_occupancy_is_clearing_for_immediate_commitment(
        occupancy=occupancy,
        context=context,
    )

    hdv.acceleration = -0.1
    assert not controller._inside_hdv_occupancy_is_clearing_for_immediate_commitment(
        occupancy=occupancy,
        context=context,
    )
    hdv.acceleration = 2.4
    hdv.speed = 0.0
    assert not controller._inside_hdv_occupancy_is_clearing_for_immediate_commitment(
        occupancy=occupancy,
        context=context,
    )


def test_clearing_hdv_exemption_uses_execution_handshake_pet() -> None:
    controller = object.__new__(JointCoordinationController)
    observed_minimum_pets: list[float] = []

    class ReservationManager:
        def windows_have_safe_pet(
            self,
            _candidate: ReservationWindow,
            _occupancy: ReservationWindow,
            *,
            minimum_pet: float,
        ) -> bool:
            observed_minimum_pets.append(minimum_pet)
            return False

    controller.reservation_manager = ReservationManager()
    controller._joint_hdv_response_handshake_minimum_pet = lambda: 2.7
    candidate = ReservationWindow(
        vehicle_id="icv",
        movement_id="E_S",
        lane_id="-66_1",
        entry_time=5.0,
        exit_time=6.0,
        natural_entry_time=5.0,
        source="candidate",
    )
    occupancy = ReservationWindow(
        vehicle_id="hdv",
        movement_id="N_L",
        lane_id=":junction_0",
        entry_time=1.0,
        exit_time=4.0,
        natural_entry_time=1.0,
        source="sumo_native_hdv",
        blocks_until_vehicle_clears=True,
    )

    assert not controller._joint_clearing_hdv_pet_safe_for_immediate_commitment(
        candidate_window=candidate,
        occupancy=occupancy,
    )
    assert observed_minimum_pets == [2.7]


def test_staged_stop_uses_atomic_restart_margin_while_rolling_uses_robust_margin() -> (
    None
):
    controller = object.__new__(JointCoordinationController)
    controller._distance_to_stop_line_for_joint = (
        lambda state: state.distance_to_stop_line
    )
    controller._verified_native_gap_margin_satisfied = lambda _context: True
    controller._robust_icv_gap_margin_satisfied = lambda _context: False
    context = object()
    stopped = SimpleNamespace(speed=0.0, distance_to_stop_line=2.0)
    rolling = SimpleNamespace(speed=0.2, distance_to_stop_line=2.0)

    assert controller._joint_immediate_commitment_gap_margin_satisfied(
        state=stopped,
        context=context,
        stopped_speed=0.1,
        release_distance=12.5,
    )
    assert not controller._joint_immediate_commitment_gap_margin_satisfied(
        state=rolling,
        context=context,
        stopped_speed=0.1,
        release_distance=12.5,
    )


def test_exact_gap_plan_and_synced_grant_form_one_executable_transaction() -> None:
    controller = object.__new__(JointCoordinationController)
    controller.joint_config = JointCoordinationConfig()
    controller.rule_config = {
        "coordination": {"joint_immediate_commitment_distance_m": 12.5},
        "metrics": {"stopped_speed_threshold": 0.1},
    }
    controller.joint_required_stop_staging_buffer_m = 12.0
    request = replace(
        _request("icv", "W_S", "-23_2", eta=8.0, distance=2.0),
        speed=0.0,
    )
    controller.state_by_vehicle = {
        "icv": SimpleNamespace(
            vehicle_id="icv",
            inside_target_junction=False,
            speed=0.0,
            distance_to_stop_line=2.0,
        )
    }
    immediate = CoordinatedVehiclePassage(
        vehicle_id="icv",
        movement_id="W_S",
        lane_id="-23_2",
        target_stopline_time=5.0,
        target_crossing_speed=6.0,
        earliest_arrival_time=5.0,
        latest_no_stop_arrival_time=5.0,
        requires_stop=True,
        priority=1.0,
        projection_delay_seconds=0.0,
        source="joint_exact_gap_immediate_commitment",
    )
    controller.current_joint_plan = JointCoordinationPlan(
        simulation_time=5.0,
        passages=(immediate,),
        rejected_vehicle_ids=(),
        conflict_schedule=(),
        all_hard_constraints_satisfied=True,
        no_stop_vehicle_count=0,
        source="test_atomic_exact_gap",
    )
    controller._joint_immediate_commitment_gap_margin_satisfied = lambda **_kwargs: True
    controller._native_hdv_priority_allows_controlled_entry = lambda _context: True
    controller._longitudinal_leader_info = lambda _state: (None, None)
    controller._joint_stopped_safe_gap_schedule_open = lambda **_kwargs: True
    grant = SimpleNamespace(
        phase_id="reservation_timeline",
        reserved_entry_time=5.0,
        valid_at=lambda _now: True,
    )
    context = SimpleNamespace(
        exact_junction_foes_available=True,
        downstream_available=True,
    )

    assert controller._joint_atomic_immediate_entry_gap_is_verified(
        request=request,
        grant=grant,
        slot_open=True,
        context=context,
        safety=SimpleNamespace(allowed=True),
        simulation_time=5.0,
    )
    controller.current_joint_plan = replace(
        controller.current_joint_plan,
        passages=(replace(immediate, source="ordinary_future_passage"),),
    )
    assert not controller._joint_atomic_immediate_entry_gap_is_verified(
        request=request,
        grant=grant,
        slot_open=True,
        context=context,
        safety=SimpleNamespace(allowed=True),
        simulation_time=5.0,
    )


def test_exact_gap_promotes_nonabortable_rolling_icv_without_forced_stop() -> None:
    controller = object.__new__(JointCoordinationController)
    controller.joint_config = JointCoordinationConfig()
    controller.rule_config = {
        "coordination": {"joint_immediate_commitment_distance_m": 12.5},
        "metrics": {"stopped_speed_threshold": 0.1},
        "safety": {"stop_line_buffer": 2.0},
        "timing": {"vehicle_decision_interval": 0.2},
    }
    controller.joint_required_stop_staging_buffer_m = 12.0
    controller.joint_immediate_commitment_count = 0
    controller.joint_immediate_commitment_vehicle_ids = set()
    controller.joint_rolling_gap_commitment_count = 0
    controller.joint_rolling_gap_commitment_vehicle_ids = set()
    request = replace(
        _request("rolling", "W_L", "-23_3", eta=9.0, distance=4.1),
        speed=3.5,
    )
    state = SimpleNamespace(
        vehicle_id=request.vehicle_id,
        speed=request.speed,
        distance_to_stop_line=request.distance_to_stop_line,
        inside_target_junction=False,
    )
    controller.state_by_vehicle = {request.vehicle_id: state}
    controller._distance_to_stop_line_for_joint = lambda _state: 4.1
    controller._safety_context_for = lambda *_args, **_kwargs: SimpleNamespace(
        exact_junction_foes_available=True,
        downstream_available=True,
        conflicting_vehicle_ids=(),
    )
    controller._immediate_entry_safety_decision = lambda **_kwargs: SimpleNamespace(
        allowed=True
    )
    controller._robust_icv_gap_margin_satisfied = lambda _context: True
    controller._native_hdv_priority_allows_controlled_entry = lambda _context: True
    controller._longitudinal_leader_info = lambda _state: (None, None)

    class CapturingProjector:
        def __init__(self) -> None:
            self.committed: tuple[CoordinatedVehiclePassage, ...] = ()

        def project(self, _action: JointCoordinationAction, **kwargs: object):
            self.committed = tuple(kwargs["committed_passages"])
            return JointCoordinationPlan(
                simulation_time=5.0,
                passages=self.committed,
                rejected_vehicle_ids=(),
                conflict_schedule=(),
                all_hard_constraints_satisfied=True,
                no_stop_vehicle_count=0,
                source="test_projector",
            )

    projector = CapturingProjector()
    controller.joint_projector = projector
    controller.reservation_manager = _projector().reservation_manager
    future_passage = CoordinatedVehiclePassage(
        vehicle_id=request.vehicle_id,
        movement_id=request.movement_id,
        lane_id=request.lane_id,
        target_stopline_time=9.0,
        target_crossing_speed=6.0,
        earliest_arrival_time=8.0,
        latest_no_stop_arrival_time=None,
        requires_stop=True,
        priority=1.0,
        projection_delay_seconds=0.0,
    )
    existing_commitment = CoordinatedVehiclePassage(
        vehicle_id="already_granted",
        movement_id="N_S",
        lane_id="-30_1",
        target_stopline_time=12.0,
        target_crossing_speed=8.0,
        earliest_arrival_time=8.0,
        latest_no_stop_arrival_time=None,
        requires_stop=True,
        priority=0.8,
        projection_delay_seconds=4.0,
    )
    plan = JointCoordinationPlan(
        simulation_time=5.0,
        passages=(future_passage,),
        rejected_vehicle_ids=(),
        conflict_schedule=(),
        all_hard_constraints_satisfied=True,
        no_stop_vehicle_count=0,
        source="future_required_stop",
    )
    action = JointCoordinationAction(
        simulation_time=5.0,
        intents=(
            VehiclePassageIntent(
                request.vehicle_id,
                priority=1.0,
                desired_arrival_time=9.0,
                target_crossing_speed=6.0,
            ),
        ),
        source="test",
    )

    promoted, _fixed = controller._promote_safe_stopline_commitments(
        action=action,
        plan=plan,
        requests=[request],
        fixed_occupancies=[],
        grant_commitments=(existing_commitment,),
        simulation_time=5.0,
        libsumo=object(),
    )

    assert promoted.passage_for(request.vehicle_id) is not None
    assert projector.committed[0].target_stopline_time == pytest.approx(5.0)
    assert projector.committed[1] == existing_commitment
    assert controller.joint_rolling_gap_commitment_count == 1
    assert controller.joint_rolling_gap_commitment_vehicle_ids == {"rolling"}


def test_exact_gap_does_not_overlap_an_existing_conflicting_grant() -> None:
    controller = object.__new__(JointCoordinationController)
    controller.joint_config = JointCoordinationConfig()
    controller.rule_config = {
        "coordination": {"joint_immediate_commitment_distance_m": 12.5},
        "metrics": {"stopped_speed_threshold": 0.1},
        "safety": {"stop_line_buffer": 2.0},
        "timing": {"vehicle_decision_interval": 0.2},
    }
    controller.joint_required_stop_staging_buffer_m = 12.0
    controller.joint_immediate_commitment_count = 0
    controller.joint_immediate_commitment_vehicle_ids = set()
    controller.joint_rolling_gap_commitment_count = 0
    controller.joint_rolling_gap_commitment_vehicle_ids = set()
    request = replace(
        _request("candidate", "W_S", "-23_1", eta=9.0, distance=4.1),
        speed=3.5,
    )
    controller.state_by_vehicle = {
        request.vehicle_id: SimpleNamespace(
            vehicle_id=request.vehicle_id,
            speed=request.speed,
            distance_to_stop_line=request.distance_to_stop_line,
            inside_target_junction=False,
        )
    }
    controller._distance_to_stop_line_for_joint = lambda _state: 4.1
    controller._safety_context_for = lambda *_args, **_kwargs: SimpleNamespace(
        exact_junction_foes_available=True,
        downstream_available=True,
        conflicting_vehicle_ids=(),
    )
    controller._immediate_entry_safety_decision = lambda **_kwargs: SimpleNamespace(
        allowed=True
    )
    controller._robust_icv_gap_margin_satisfied = lambda _context: True
    controller._native_hdv_priority_allows_controlled_entry = lambda _context: True
    controller._longitudinal_leader_info = lambda _state: (None, None)
    controller.reservation_manager = _projector().reservation_manager

    class FailingProjector:
        def project(self, *_args: object, **_kwargs: object) -> JointCoordinationPlan:
            raise AssertionError("unsafe immediate commitment reached projector")

    controller.joint_projector = FailingProjector()
    future = CoordinatedVehiclePassage(
        vehicle_id=request.vehicle_id,
        movement_id=request.movement_id,
        lane_id=request.lane_id,
        target_stopline_time=9.0,
        target_crossing_speed=6.0,
        earliest_arrival_time=8.0,
        latest_no_stop_arrival_time=None,
        requires_stop=True,
        priority=1.0,
        projection_delay_seconds=0.0,
    )
    existing = CoordinatedVehiclePassage(
        vehicle_id="already_granted",
        movement_id="S_L",
        lane_id="-54_3",
        target_stopline_time=5.0,
        target_crossing_speed=8.0,
        earliest_arrival_time=5.0,
        latest_no_stop_arrival_time=5.0,
        requires_stop=False,
        priority=1.0,
        projection_delay_seconds=0.0,
    )
    plan = JointCoordinationPlan(
        simulation_time=5.0,
        passages=(future,),
        rejected_vehicle_ids=(),
        conflict_schedule=(),
        all_hard_constraints_satisfied=True,
        no_stop_vehicle_count=0,
        source="future_required_stop",
    )
    action = JointCoordinationAction(
        simulation_time=5.0,
        intents=(
            VehiclePassageIntent(
                request.vehicle_id,
                priority=1.0,
                desired_arrival_time=9.0,
                target_crossing_speed=6.0,
            ),
        ),
        source="test",
    )

    promoted, _fixed = controller._promote_safe_stopline_commitments(
        action=action,
        plan=plan,
        requests=[request],
        fixed_occupancies=[],
        grant_commitments=(existing,),
        simulation_time=5.0,
        libsumo=object(),
    )

    assert promoted is plan
    assert controller.joint_immediate_commitment_count == 0


def test_exact_gap_prepare_uses_execution_pet_before_atomic_commit() -> None:
    controller = object.__new__(JointCoordinationController)
    controller.joint_config = JointCoordinationConfig()
    controller.rule_config = {
        "coordination": {"joint_immediate_commitment_distance_m": 12.5},
        "metrics": {"stopped_speed_threshold": 0.1},
        "safety": {"stop_line_buffer": 2.0},
        "timing": {"vehicle_decision_interval": 0.2},
    }
    controller.joint_required_stop_staging_buffer_m = 12.0
    controller.joint_immediate_commitment_count = 0
    controller.joint_immediate_commitment_vehicle_ids = set()
    controller.joint_rolling_gap_commitment_count = 0
    controller.joint_rolling_gap_commitment_vehicle_ids = set()
    request = replace(
        _request("candidate", "W_S", "-23_1", eta=9.0, distance=2.0),
        speed=0.0,
    )
    controller.state_by_vehicle = {
        request.vehicle_id: SimpleNamespace(
            vehicle_id=request.vehicle_id,
            speed=request.speed,
            distance_to_stop_line=request.distance_to_stop_line,
            inside_target_junction=False,
        )
    }
    controller._distance_to_stop_line_for_joint = lambda _state: 2.0
    controller._safety_context_for = lambda *_args, **_kwargs: SimpleNamespace(
        exact_junction_foes_available=True,
        downstream_available=True,
        conflicting_vehicle_ids=("hdv",),
    )
    controller._immediate_entry_safety_decision = lambda **_kwargs: SimpleNamespace(
        allowed=True
    )
    controller._verified_native_gap_margin_satisfied = lambda _context: True
    controller._native_hdv_priority_allows_controlled_entry = lambda _context: True
    controller._longitudinal_leader_info = lambda _state: (None, None)
    prepare_calls: list[str] = []

    def reject_prepare(**kwargs: object) -> bool:
        prepare_calls.append(str(kwargs["boundary"]))
        return False

    controller._joint_conditional_nonblocking_entry_pet_safe = reject_prepare

    class FailingProjector:
        def project(self, *_args: object, **_kwargs: object) -> JointCoordinationPlan:
            raise AssertionError("PET-rejected prepare reached atomic commit")

    controller.joint_projector = FailingProjector()
    controller.reservation_manager = _projector().reservation_manager
    future = CoordinatedVehiclePassage(
        vehicle_id=request.vehicle_id,
        movement_id=request.movement_id,
        lane_id=request.lane_id,
        target_stopline_time=9.0,
        target_crossing_speed=6.0,
        earliest_arrival_time=8.0,
        latest_no_stop_arrival_time=None,
        requires_stop=True,
        priority=1.0,
        projection_delay_seconds=0.0,
    )
    plan = JointCoordinationPlan(
        simulation_time=5.0,
        passages=(future,),
        rejected_vehicle_ids=(),
        conflict_schedule=(),
        all_hard_constraints_satisfied=True,
        no_stop_vehicle_count=0,
        source="future_required_stop",
    )
    action = JointCoordinationAction(
        simulation_time=5.0,
        intents=(
            VehiclePassageIntent(
                request.vehicle_id,
                priority=1.0,
                desired_arrival_time=9.0,
                target_crossing_speed=6.0,
            ),
        ),
        source="test",
    )

    promoted, _fixed = controller._promote_safe_stopline_commitments(
        action=action,
        plan=plan,
        requests=[request],
        fixed_occupancies=[],
        simulation_time=5.0,
        libsumo=object(),
    )

    assert promoted is plan
    assert prepare_calls == ["immediate_commitment_prepare"]
    assert controller.joint_immediate_commitment_count == 0


def test_exact_gap_cannot_bypass_active_statutory_priority_passage() -> None:
    controller = object.__new__(JointCoordinationController)
    controller.joint_config = JointCoordinationConfig()
    controller.rule_config = {
        "coordination": {"joint_immediate_commitment_distance_m": 12.5},
        "metrics": {"stopped_speed_threshold": 0.1},
        "safety": {"stop_line_buffer": 2.0},
        "timing": {"vehicle_decision_interval": 0.2},
    }
    controller.joint_required_stop_staging_buffer_m = 12.0
    controller.joint_immediate_commitment_count = 0
    controller.joint_immediate_commitment_vehicle_ids = set()
    controller.joint_rolling_gap_commitment_count = 0
    controller.joint_rolling_gap_commitment_vehicle_ids = set()
    yielding = replace(
        _request("yielding", "N_L", "-30_3", eta=5.0, distance=6.0),
        speed=4.0,
    )
    priority = _request(
        "priority",
        "S_S",
        "-54_2",
        eta=5.5,
        distance=20.0,
    )
    controller.state_by_vehicle = {
        yielding.vehicle_id: SimpleNamespace(
            vehicle_id=yielding.vehicle_id,
            speed=yielding.speed,
            distance_to_stop_line=yielding.distance_to_stop_line,
            inside_target_junction=False,
        ),
        priority.vehicle_id: SimpleNamespace(
            vehicle_id=priority.vehicle_id,
            speed=priority.speed,
            distance_to_stop_line=priority.distance_to_stop_line,
            inside_target_junction=False,
        ),
    }
    controller._distance_to_stop_line_for_joint = (
        lambda state: state.distance_to_stop_line
    )
    controller._safety_context_for = lambda *_args, **_kwargs: SimpleNamespace(
        exact_junction_foes_available=True,
        downstream_available=True,
        conflicting_vehicle_ids=(),
    )
    controller._immediate_entry_safety_decision = lambda **_kwargs: SimpleNamespace(
        allowed=True
    )
    controller._robust_icv_gap_margin_satisfied = lambda _context: True
    controller._native_hdv_priority_allows_controlled_entry = lambda _context: True
    controller._longitudinal_leader_info = lambda _state: (None, None)
    controller.reservation_manager = _projector().reservation_manager

    class FailingProjector:
        def project(self, *_args: object, **_kwargs: object) -> JointCoordinationPlan:
            raise AssertionError("yielding ICV bypassed statutory precedence")

    controller.joint_projector = FailingProjector()
    plan = JointCoordinationPlan(
        simulation_time=5.0,
        passages=(
            CoordinatedVehiclePassage(
                vehicle_id="priority",
                movement_id="S_S",
                lane_id="-54_2",
                target_stopline_time=5.5,
                target_crossing_speed=8.0,
                earliest_arrival_time=5.5,
                latest_no_stop_arrival_time=5.5,
                requires_stop=False,
                priority=1.0,
                projection_delay_seconds=0.0,
            ),
            CoordinatedVehiclePassage(
                vehicle_id="yielding",
                movement_id="N_L",
                lane_id="-30_3",
                target_stopline_time=11.0,
                target_crossing_speed=6.0,
                earliest_arrival_time=5.0,
                latest_no_stop_arrival_time=None,
                requires_stop=True,
                priority=0.0,
                projection_delay_seconds=6.0,
            ),
        ),
        rejected_vehicle_ids=(),
        conflict_schedule=(),
        all_hard_constraints_satisfied=True,
        no_stop_vehicle_count=1,
        source="statutory_order",
    )
    action = teacher_joint_action((yielding, priority), simulation_time=5.0)

    promoted, _fixed = controller._promote_safe_stopline_commitments(
        action=action,
        plan=plan,
        requests=[yielding, priority],
        fixed_occupancies=[],
        simulation_time=5.0,
        libsumo=object(),
        statutory_precedence_pairs={("priority", "yielding")},
    )

    assert promoted is plan
    assert controller.joint_immediate_commitment_count == 0


def test_active_joint_commitment_tracks_current_legal_connection_lane() -> None:
    controller = object.__new__(JointCoordinationController)
    controller.joint_config = JointCoordinationConfig()
    controller.joint_required_stop_staging_buffer_m = 12.0
    controller.rule_config = {"metrics": {"stopped_speed_threshold": 0.1}}
    request = _request("lane_change", "W_S", "-23_2", eta=5.0)
    grant = Grant(
        grant_id="grant_lane_change",
        vehicle_id=request.vehicle_id,
        movement_id=request.movement_id,
        phase_id="reservation_timeline",
        issued_time=0.0,
        valid_from=0.0,
        valid_until=12.0,
        reserved_entry_time=5.0,
        reserved_exit_time=11.5,
        reserved_lane_id="-23_1",
    )
    controller.current_joint_plan = None
    controller.grant_manager = SimpleNamespace(
        active_grant_for=lambda vehicle_id, _now: (
            grant if vehicle_id == request.vehicle_id else None
        )
    )
    controller._grant_is_physically_displaceable = lambda *_args, **_kwargs: False

    commitments = controller._active_joint_grant_commitments(
        (request,), simulation_time=1.0
    )

    assert len(commitments) == 1
    assert commitments[0].lane_id == request.lane_id
    plan = _projector().project(
        JointCoordinationAction(
            simulation_time=1.0,
            intents=(
                VehiclePassageIntent(
                    request.vehicle_id,
                    priority=1.0,
                    desired_arrival_time=5.0,
                    target_crossing_speed=8.0,
                ),
            ),
            source="test",
        ),
        requests=(request,),
        committed_passages=commitments,
    )
    assert plan.passage_for(request.vehicle_id) == commitments[0]


def test_v26_transaction_reprojects_a_stoppable_issued_grant_atomically() -> None:
    controller = object.__new__(JointCoordinationController)
    controller.v26_residual_control_enabled = True
    controller.joint_config = JointCoordinationConfig()
    controller.joint_required_stop_staging_buffer_m = 12.0
    controller.rule_config = {"metrics": {"stopped_speed_threshold": 0.1}}
    request = _request("v26_committed", "S_S", "-54_1", eta=5.0)
    grant = Grant(
        grant_id="grant_v26_atomic",
        vehicle_id=request.vehicle_id,
        movement_id=request.movement_id,
        phase_id="reservation_timeline",
        issued_time=0.0,
        valid_from=0.0,
        valid_until=12.0,
        reserved_entry_time=5.0,
        reserved_exit_time=11.5,
        reserved_lane_id=request.lane_id,
        original_reserved_entry_time=5.0,
        original_reserved_exit_time=11.5,
    )
    controller.current_joint_plan = None
    controller.grant_manager = SimpleNamespace(
        active_grant_for=lambda vehicle_id, _now: (
            grant if vehicle_id == request.vehicle_id else None
        )
    )
    controller._grant_is_physically_displaceable = lambda *_args, **_kwargs: True

    commitments = controller._active_joint_grant_commitments(
        (request,), simulation_time=1.0
    )

    assert commitments == ()


def test_v26_transaction_freezes_a_physically_locked_issued_grant() -> None:
    controller = object.__new__(JointCoordinationController)
    controller.v26_residual_control_enabled = True
    controller.joint_config = JointCoordinationConfig()
    controller.joint_required_stop_staging_buffer_m = 12.0
    controller.rule_config = {"metrics": {"stopped_speed_threshold": 0.1}}
    request = _request("v26_locked", "S_S", "-54_1", eta=5.0)
    grant = Grant(
        grant_id="grant_v26_locked",
        vehicle_id=request.vehicle_id,
        movement_id=request.movement_id,
        phase_id="reservation_timeline",
        issued_time=0.0,
        valid_from=0.0,
        valid_until=12.0,
        reserved_entry_time=5.0,
        reserved_exit_time=11.5,
        reserved_lane_id=request.lane_id,
        original_reserved_entry_time=5.0,
        original_reserved_exit_time=11.5,
    )
    controller.current_joint_plan = None
    controller.grant_manager = SimpleNamespace(
        active_grant_for=lambda vehicle_id, _now: (
            grant if vehicle_id == request.vehicle_id else None
        )
    )
    controller._grant_is_physically_displaceable = lambda *_args, **_kwargs: False

    commitments = controller._active_joint_grant_commitments(
        (request,), simulation_time=1.0
    )

    assert len(commitments) == 1
    assert commitments[0].target_stopline_time == 5.0
    assert commitments[0].source == "joint_issued_grant_commitment"


def test_no_stop_tracking_latches_only_an_executable_hard_braking_commitment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller = object.__new__(JointCoordinationController)
    controller.joint_config = JointCoordinationConfig()
    controller.rule_config = {
        "safety": {"maximum_deceleration": -6.0, "stop_line_buffer": 2.0},
        "timing": {"vehicle_decision_interval": 0.2},
    }
    controller.reservation_approach_vehicle_ids = {"committed"}
    controller.crossing_commitment_vehicle_ids = set()
    controller.execution_right_vehicle_ids = set()
    controller.crossing_authorized_vehicle_ids = set()
    controller.reservation_entry_right_until = {}
    controller.crossing_commitment_latched_count = 0
    controller.joint_tracking_commitment_latched_count = 0
    controller.joint_tracking_commitment_vehicle_ids = set()
    controller.joint_tracking_commitment_safety_rejection_count = 0
    controller.joint_tracking_commitment_safety_rejected_vehicle_ids = set()
    state = SimpleNamespace(
        vehicle_id="committed",
        vehicle_type="ICV",
        speed=12.0,
        inside_target_junction=False,
        distance_to_stop_line=3.0,
    )
    controller.state_by_vehicle = {state.vehicle_id: state}
    passage = CoordinatedVehiclePassage(
        vehicle_id=state.vehicle_id,
        movement_id="E_R",
        lane_id="-66_0",
        target_stopline_time=10.25,
        target_crossing_speed=10.0,
        earliest_arrival_time=10.2,
        latest_no_stop_arrival_time=10.4,
        requires_stop=False,
        priority=1.0,
        projection_delay_seconds=0.05,
    )
    controller.current_joint_plan = JointCoordinationPlan(
        simulation_time=10.0,
        passages=(passage,),
        rejected_vehicle_ids=(),
        conflict_schedule=(),
        all_hard_constraints_satisfied=True,
        no_stop_vehicle_count=1,
        source="test",
    )
    grant = SimpleNamespace(
        phase_id="reservation_timeline",
        reserved_entry_time=10.25,
        valid_at=lambda _now: True,
    )
    controller.grant_manager = SimpleNamespace(
        active_grant_for=lambda _vehicle_id, _now: grant
    )
    monkeypatch.setattr(
        controller,
        "_joint_tracking_commitment_live_safety_allows",
        lambda **_kwargs: False,
    )
    monkeypatch.setattr(
        controller,
        "_joint_unverified_tracking_native_arbitration_allowed",
        lambda **_kwargs: False,
    )

    controller._latch_joint_tracking_commitments(10.0, libsumo=object())

    assert not controller.execution_right_vehicle_ids
    assert controller.joint_tracking_commitment_safety_rejection_count == 1
    assert controller.joint_tracking_commitment_safety_rejected_vehicle_ids == {
        state.vehicle_id
    }

    monkeypatch.setattr(
        controller,
        "_joint_tracking_commitment_live_safety_allows",
        lambda **_kwargs: True,
    )

    controller._latch_joint_tracking_commitments(10.0, libsumo=object())

    assert controller.execution_right_vehicle_ids == {state.vehicle_id}
    assert controller.crossing_commitment_vehicle_ids == {state.vehicle_id}
    assert controller.crossing_authorized_vehicle_ids == {state.vehicle_id}
    assert controller.joint_tracking_commitment_latched_count == 1


def test_stoppable_live_contract_failure_rolls_back_to_controlled_wait(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller = object.__new__(JointCoordinationController)
    controller.joint_config = JointCoordinationConfig()
    controller.rule_config = {
        "safety": {"maximum_deceleration": -6.0, "stop_line_buffer": 2.0},
        "timing": {"vehicle_decision_interval": 0.2},
    }
    controller.reservation_approach_vehicle_ids = {"icv"}
    controller.joint_commitment_preview_vehicle_ids = {"icv"}
    controller.joint_required_stop_completed_vehicle_ids = set()
    controller.joint_arrival_precedence_rolling_hold_vehicle_ids = set()
    controller.joint_invariant_native_precedence_pairs = {("hdv", "icv")}
    controller.joint_conflict_window_prevalidated_pairs = {("hdv", "icv")}
    controller.crossing_commitment_vehicle_ids = set()
    controller.execution_right_vehicle_ids = set()
    controller.crossing_authorized_vehicle_ids = set()
    controller.reservation_entry_right_until = {}
    controller.crossing_commitment_latched_count = 0
    controller.joint_tracking_commitment_latched_count = 0
    controller.joint_tracking_commitment_vehicle_ids = set()
    controller.joint_tracking_commitment_safety_rejection_count = 0
    controller.joint_tracking_commitment_safety_rejected_vehicle_ids = set()
    state = SimpleNamespace(
        vehicle_id="icv",
        vehicle_type="ICV",
        speed=2.0,
        inside_target_junction=False,
        distance_to_stop_line=20.0,
    )
    controller.state_by_vehicle = {"icv": state}
    passage = CoordinatedVehiclePassage(
        vehicle_id="icv",
        movement_id="E_S",
        lane_id="east_straight",
        target_stopline_time=10.25,
        target_crossing_speed=8.0,
        earliest_arrival_time=10.2,
        latest_no_stop_arrival_time=10.4,
        requires_stop=False,
        priority=1.0,
        projection_delay_seconds=0.05,
    )
    controller.current_joint_plan = JointCoordinationPlan(
        simulation_time=10.0,
        passages=(passage,),
        rejected_vehicle_ids=(),
        conflict_schedule=(),
        all_hard_constraints_satisfied=True,
        no_stop_vehicle_count=1,
        source="test",
    )
    grant = SimpleNamespace(
        phase_id="reservation_timeline",
        reserved_entry_time=10.25,
        valid_at=lambda _now: True,
    )
    controller.grant_manager = SimpleNamespace(
        active_grant_for=lambda _vehicle_id, _now: grant
    )
    revoked: list[tuple[object, str, float]] = []
    retained: list[tuple[str, float]] = []
    controller._revoke_grant_for_atomic_replan = (
        lambda candidate, *, reason, simulation_time: revoked.append(
            (candidate, reason, simulation_time)
        )
    )
    controller._retain_stoppable_joint_replan_hold = (
        lambda *, vehicle_id, simulation_time: retained.append(
            (vehicle_id, simulation_time)
        )
        or True
    )
    monkeypatch.setattr(
        controller,
        "_joint_service_debt_barrier_active",
        lambda _vehicle_id: False,
    )
    monkeypatch.setattr(
        controller,
        "_joint_tracking_commitment_live_safety_allows",
        lambda **_kwargs: False,
    )
    monkeypatch.setattr(
        controller,
        "_joint_unverified_tracking_native_arbitration_allowed",
        lambda **_kwargs: pytest.fail(
            "stoppable failure must not enter native handoff"
        ),
    )

    controller._latch_joint_tracking_commitments(
        10.0,
        libsumo=object(),
        preview_validated_vehicle_ids={"icv"},
    )

    assert revoked == [(grant, JOINT_STOPPABLE_UNSAFE_COMMITMENT_REPLAN_REASON, 10.0)]
    assert retained == [("icv", 10.0)]
    assert not controller.crossing_commitment_vehicle_ids


def test_joint_tracking_commitment_requires_live_exact_safety_evidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller = object.__new__(JointCoordinationController)
    state = SimpleNamespace(vehicle_id="committed")
    request = _request("committed", "E_S", "-66_2", eta=10.0)
    context = SimpleNamespace(
        exact_junction_foes_available=False,
        downstream_available=True,
    )
    safety = SimpleNamespace(allowed=True)
    controller.request_manager = SimpleNamespace(get=lambda _vehicle_id: request)
    monkeypatch.setattr(
        controller,
        "_safety_context_for",
        lambda *_args, **_kwargs: context,
    )
    monkeypatch.setattr(
        controller,
        "_immediate_entry_safety_decision",
        lambda **_kwargs: safety,
    )
    monkeypatch.setattr(
        controller,
        "_robust_icv_gap_margin_satisfied",
        lambda _context: True,
    )
    monkeypatch.setattr(
        controller,
        "_native_hdv_priority_allows_controlled_entry",
        lambda _context: True,
    )

    assert not controller._joint_tracking_commitment_live_safety_allows(
        state=state,
        simulation_time=10.0,
        libsumo=None,
    )
    assert not controller._joint_tracking_commitment_live_safety_allows(
        state=state,
        simulation_time=10.0,
        libsumo=object(),
    )

    context.exact_junction_foes_available = True
    assert controller._joint_tracking_commitment_live_safety_allows(
        state=state,
        simulation_time=10.0,
        libsumo=object(),
    )

    safety.allowed = False
    assert not controller._joint_tracking_commitment_live_safety_allows(
        state=state,
        simulation_time=10.0,
        libsumo=object(),
    )


def test_conflict_profile_live_contract_replaces_only_coarse_icv_mutex() -> None:
    controller = object.__new__(JointCoordinationController)
    controller.joint_config = JointCoordinationConfig()
    passage = CoordinatedVehiclePassage(
        vehicle_id="follower",
        movement_id="N_L",
        lane_id="-30_3",
        target_stopline_time=10.0,
        target_crossing_speed=5.0,
        earliest_arrival_time=9.5,
        latest_no_stop_arrival_time=10.2,
        requires_stop=False,
        priority=1.0,
        projection_delay_seconds=0.5,
        predicted_stopline_speed=5.0,
        conflict_profile_speed_cap_mps=5.0,
        conflict_profile_control_distance_m=30.221,
        conflict_profile_predecessor_ids=("predecessor",),
    )
    controller.current_joint_plan = JointCoordinationPlan(
        simulation_time=8.0,
        passages=(passage,),
        rejected_vehicle_ids=(),
        conflict_schedule=(
            PairwiseConflictSchedule(
                first_vehicle_id="follower",
                second_vehicle_id="predecessor",
                first_interval=(14.0, 15.0),
                second_interval=(10.0, 11.3),
                pet_seconds=2.7,
            ),
        ),
        all_hard_constraints_satisfied=True,
        no_stop_vehicle_count=1,
        source="test",
    )
    controller.current_joint_hard_occupancy_ids = frozenset({"follower", "predecessor"})
    controller.reservation_manager = _live_pair_manager(("N_L", "S_S"))
    controller.safety_gate = SimpleNamespace(config=SimpleNamespace(minimum_pet=1.5))
    controller.rule_config = {"coordination": {"safe_gap_minimum_hdv_pet_seconds": 2.7}}
    controller.state_by_vehicle = {
        "follower": SimpleNamespace(vehicle_id="follower", vehicle_type="ICV"),
        "predecessor": SimpleNamespace(vehicle_id="predecessor", vehicle_type="ICV"),
    }
    controller.current_joint_hard_occupancies_by_id = {
        "follower": ReservationWindow(
            vehicle_id="follower",
            movement_id="N_L",
            lane_id="-30_3",
            entry_time=14.0,
            exit_time=15.0,
            natural_entry_time=14.0,
            occupancy_is_conflict_interval=True,
        ),
        "predecessor": ReservationWindow(
            vehicle_id="predecessor",
            movement_id="S_S",
            lane_id="south_straight",
            entry_time=10.0,
            exit_time=11.3,
            natural_entry_time=10.0,
            occupancy_is_conflict_interval=True,
        ),
    }
    request = _request("follower", "N_L", "-30_3", eta=10.0)
    state = SimpleNamespace(vehicle_id="follower")
    context = SafetyContext(
        conflict_zone_occupied=True,
        conflicting_vehicle_ids=("predecessor",),
        physical_icv_conflict_vehicle_ids=("predecessor",),
        downstream_available=True,
        ttc=2.0,
        pet=0.2,
        exact_junction_foes_available=True,
    )
    safety = SimpleNamespace(
        failed_checks=("conflict_zone_occupied", "physical_icv_conflict", "pet")
    )

    assert controller._joint_conflict_profile_live_contract_allows(
        state=state,
        request=request,
        context=context,
        safety=safety,
        simulation_time=8.0,
    )
    assert not controller._joint_conflict_profile_live_contract_allows(
        state=state,
        request=request,
        context=replace(
            context,
            physical_hdv_conflict_vehicle_ids=("hdv",),
        ),
        safety=safety,
        simulation_time=8.0,
    )
    assert not controller._joint_conflict_profile_live_contract_allows(
        state=state,
        request=request,
        context=replace(
            context,
            physical_icv_conflict_vehicle_ids=("unplanned_icv",),
        ),
        safety=safety,
        simulation_time=8.0,
    )


def test_conflict_profile_live_contract_accepts_only_scheduled_hdv_predecessor() -> (
    None
):
    controller = object.__new__(JointCoordinationController)
    controller.joint_config = JointCoordinationConfig(
        minimum_conflict_profile_pet_seconds=1.5
    )
    passage = CoordinatedVehiclePassage(
        vehicle_id="follower",
        movement_id="S_S",
        lane_id="-54_1",
        target_stopline_time=10.0,
        target_crossing_speed=9.5,
        earliest_arrival_time=9.5,
        latest_no_stop_arrival_time=10.2,
        requires_stop=False,
        priority=1.0,
        projection_delay_seconds=0.5,
        predicted_stopline_speed=9.5,
        conflict_profile_speed_cap_mps=9.5,
        conflict_profile_control_distance_m=21.494,
        conflict_profile_predecessor_ids=("hdv",),
    )
    controller.current_joint_plan = JointCoordinationPlan(
        simulation_time=8.0,
        passages=(passage,),
        rejected_vehicle_ids=(),
        conflict_schedule=(
            PairwiseConflictSchedule(
                first_vehicle_id="follower",
                second_vehicle_id="hdv",
                first_interval=(14.0, 15.0),
                second_interval=(10.0, 11.3),
                pet_seconds=2.7,
            ),
        ),
        all_hard_constraints_satisfied=True,
        no_stop_vehicle_count=1,
        source="test_hdv_profile",
    )
    controller.current_joint_hard_occupancy_ids = frozenset({"follower", "hdv"})
    controller.reservation_manager = _live_pair_manager(("S_S", "E_R"))
    controller.safety_gate = SimpleNamespace(config=SimpleNamespace(minimum_pet=1.5))
    controller.rule_config = {"coordination": {"safe_gap_minimum_hdv_pet_seconds": 2.7}}
    controller.state_by_vehicle = {
        "follower": SimpleNamespace(vehicle_id="follower", vehicle_type="ICV"),
        "hdv": SimpleNamespace(vehicle_id="hdv", vehicle_type="HDV"),
    }
    controller.current_joint_hard_occupancies_by_id = {
        "follower": ReservationWindow(
            vehicle_id="follower",
            movement_id="S_S",
            lane_id="-54_1",
            entry_time=14.0,
            exit_time=15.0,
            natural_entry_time=14.0,
            occupancy_is_conflict_interval=True,
        ),
        "hdv": ReservationWindow(
            vehicle_id="hdv",
            movement_id="E_R",
            lane_id="east_right",
            entry_time=10.0,
            exit_time=11.3,
            natural_entry_time=10.0,
            source="sumo_native_hdv",
            occupancy_is_conflict_interval=True,
        ),
    }
    request = _request("follower", "S_S", "-54_1", eta=10.0)
    state = SimpleNamespace(vehicle_id="follower")
    context = SafetyContext(
        conflict_zone_occupied=True,
        conflicting_vehicle_ids=("hdv",),
        hdv_conflict_vehicle_ids=("hdv",),
        physical_hdv_conflict_vehicle_ids=("hdv",),
        hdv_precedence_vehicle_ids=("hdv",),
        downstream_available=True,
        ttc=2.0,
        pet=0.2,
        exact_junction_foes_available=True,
    )
    safety = SimpleNamespace(
        failed_checks=(
            "conflict_zone_occupied",
            "hdv_rule_conflict",
            "physical_hdv_conflict",
            "hdv_precedence",
            "pet",
        )
    )

    assert controller._joint_conflict_profile_live_contract_allows(
        state=state,
        request=request,
        context=context,
        safety=safety,
        simulation_time=8.0,
    )
    controller.joint_conflict_profile_commitment_vehicle_ids = {"follower"}
    controller.joint_conflict_profile_contract_plan_by_vehicle = {
        "follower": controller.current_joint_plan
    }
    controller.current_joint_hard_occupancies_by_id["follower"] = replace(
        controller.current_joint_hard_occupancies_by_id["follower"],
        entry_time=11.68,
        exit_time=12.68,
        natural_entry_time=11.68,
    )
    assert not controller._joint_conflict_profile_live_contract_allows(
        state=state,
        request=request,
        context=context,
        safety=safety,
        simulation_time=8.0,
    )
    assert controller.joint_live_occupancy_contract_rejection_count == 1
    assert controller.joint_live_occupancy_contract_rejected_pairs == {
        ("hdv", "follower")
    }
    assert not controller._joint_conflict_profile_live_contract_allows(
        state=state,
        request=request,
        context=replace(
            context,
            conflicting_vehicle_ids=("hdv", "unplanned_hdv"),
            hdv_conflict_vehicle_ids=("hdv", "unplanned_hdv"),
        ),
        safety=safety,
        simulation_time=8.0,
    )


@pytest.mark.parametrize(
    ("live_pet", "expected"),
    ((2.7, True), (2.298, False), (0.38, False)),
)
def test_live_hdv_execution_contract_enforces_full_mixed_pet(
    live_pet: float,
    expected: bool,
) -> None:
    controller = object.__new__(JointCoordinationController)
    controller.joint_config = JointCoordinationConfig(traversal_seconds=1.0)
    controller.reservation_manager = _live_pair_manager(("S_S", "E_R"))
    controller.safety_gate = SimpleNamespace(config=SimpleNamespace(minimum_pet=1.5))
    controller.rule_config = {
        "coordination": {
            "safe_gap_minimum_hdv_pet_seconds": 2.7,
            "joint_hdv_response_handshake_minimum_pet_seconds": 2.0,
        }
    }
    controller.state_by_vehicle = {
        "icv": SimpleNamespace(vehicle_id="icv", vehicle_type="ICV"),
        "hdv": SimpleNamespace(vehicle_id="hdv", vehicle_type="HDV"),
    }
    blocker_exit = 11.3
    candidate_entry = blocker_exit + live_pet
    controller.current_joint_hard_occupancies_by_id = {
        "icv": ReservationWindow(
            vehicle_id="icv",
            movement_id="S_S",
            lane_id="south_straight",
            entry_time=candidate_entry,
            exit_time=candidate_entry + 1.0,
            natural_entry_time=candidate_entry,
            occupancy_is_conflict_interval=True,
        ),
        "hdv": ReservationWindow(
            vehicle_id="hdv",
            movement_id="E_R",
            lane_id="east_right",
            entry_time=10.0,
            exit_time=blocker_exit,
            natural_entry_time=10.0,
            source="sumo_native_hdv",
            nonblocking_vehicle_ids=frozenset({"icv"}),
            occupancy_is_conflict_interval=True,
        ),
    }

    allowed = controller._joint_live_occupancy_contract_allows(
        vehicle_id="icv",
        blocker_vehicle_ids={"hdv"},
        simulation_time=8.0,
        boundary="regression",
        ordering="candidate_after",
    )

    assert allowed is expected
    assert getattr(controller, "joint_live_occupancy_contract_rejection_count", 0) == (
        0 if expected else 1
    )


def test_conflict_profile_latches_before_next_tracking_step_becomes_irreversible(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller = object.__new__(JointCoordinationController)
    controller.joint_config = JointCoordinationConfig()
    controller.rule_config = {
        "safety": {"maximum_deceleration": -6.0, "stop_line_buffer": 2.0},
        "timing": {"vehicle_decision_interval": 0.2},
    }
    # A coarse hold on the previous tick removes the vehicle from ordinary
    # approach tracking. Its already projected profile preview must still be
    # eligible to latch at the next irreversible boundary.
    controller.reservation_approach_vehicle_ids = set()
    controller.joint_commitment_preview_vehicle_ids = {"follower"}
    controller.crossing_commitment_vehicle_ids = set()
    controller.execution_right_vehicle_ids = set()
    controller.crossing_authorized_vehicle_ids = set()
    controller.reservation_entry_right_until = {}
    controller.crossing_commitment_latched_count = 0
    controller.joint_tracking_commitment_latched_count = 0
    controller.joint_tracking_commitment_vehicle_ids = set()
    controller.joint_tracking_commitment_safety_rejection_count = 0
    controller.joint_tracking_commitment_safety_rejected_vehicle_ids = set()
    controller.joint_conflict_profile_commitment_latched_count = 0
    controller.joint_conflict_profile_commitment_vehicle_ids = set()
    controller.joint_conflict_profile_contract_plan_by_vehicle = {}
    state = SimpleNamespace(
        vehicle_id="follower",
        vehicle_type="ICV",
        speed=4.6,
        inside_target_junction=False,
        distance_to_stop_line=7.0,
    )
    controller.state_by_vehicle = {state.vehicle_id: state}
    passage = CoordinatedVehiclePassage(
        vehicle_id=state.vehicle_id,
        movement_id="N_L",
        lane_id="-30_3",
        target_stopline_time=10.0,
        target_crossing_speed=5.0,
        earliest_arrival_time=9.5,
        latest_no_stop_arrival_time=10.2,
        requires_stop=False,
        priority=1.0,
        projection_delay_seconds=0.5,
        predicted_stopline_speed=5.0,
        conflict_profile_speed_cap_mps=5.0,
        conflict_profile_control_distance_m=30.221,
        conflict_profile_predecessor_ids=("predecessor",),
    )
    controller.current_joint_plan = JointCoordinationPlan(
        simulation_time=8.5,
        passages=(passage,),
        rejected_vehicle_ids=(),
        conflict_schedule=(),
        all_hard_constraints_satisfied=True,
        no_stop_vehicle_count=1,
        source="test",
    )
    grant = SimpleNamespace(
        phase_id="reservation_timeline",
        reserved_entry_time=10.0,
        valid_at=lambda _now: True,
    )
    controller.grant_manager = SimpleNamespace(
        active_grant_for=lambda _vehicle_id, _now: grant
    )
    monkeypatch.setattr(
        controller,
        "_reservation_target_speed",
        lambda *_args, **_kwargs: 5.0,
    )
    monkeypatch.setattr(
        controller,
        "_joint_tracking_commitment_live_safety_allows",
        lambda **_kwargs: True,
    )

    assert controller._joint_conflict_profile_commitment_boundary_reached(
        state=state,
        passage=passage,
        grant=grant,
        simulation_time=8.5,
    )
    controller._latch_joint_tracking_commitments(
        8.5,
        libsumo=object(),
        preview_validated_vehicle_ids={"follower"},
    )

    assert controller.execution_right_vehicle_ids == {"follower"}
    assert controller.crossing_commitment_vehicle_ids == {"follower"}
    assert controller.joint_conflict_profile_commitment_latched_count == 1
    assert controller.joint_conflict_profile_commitment_vehicle_ids == {"follower"}
    assert controller.joint_conflict_profile_contract_plan_by_vehicle == {
        "follower": controller.current_joint_plan
    }


def test_committed_hdv_follower_uses_frozen_transaction_after_rolling_replan() -> None:
    controller = object.__new__(JointCoordinationController)
    controller.joint_config = JointCoordinationConfig()
    passage = CoordinatedVehiclePassage(
        vehicle_id="follower",
        movement_id="N_S",
        lane_id="-30_1",
        target_stopline_time=10.0,
        target_crossing_speed=6.0,
        earliest_arrival_time=9.0,
        latest_no_stop_arrival_time=10.5,
        requires_stop=False,
        priority=1.0,
        projection_delay_seconds=1.0,
        predicted_stopline_speed=6.0,
        conflict_profile_speed_cap_mps=6.0,
        conflict_profile_control_distance_m=52.31,
        conflict_profile_predecessor_ids=("hdv",),
    )
    frozen = JointCoordinationPlan(
        simulation_time=8.0,
        passages=(passage,),
        rejected_vehicle_ids=(),
        conflict_schedule=(
            PairwiseConflictSchedule(
                first_vehicle_id="follower",
                second_vehicle_id="hdv",
                first_interval=(18.7, 19.7),
                second_interval=(12.0, 14.0),
                pet_seconds=4.7,
            ),
        ),
        all_hard_constraints_satisfied=True,
        no_stop_vehicle_count=1,
        source="frozen_transaction",
    )
    controller.current_joint_plan = JointCoordinationPlan(
        simulation_time=12.2,
        passages=(),
        rejected_vehicle_ids=(),
        conflict_schedule=(),
        all_hard_constraints_satisfied=True,
        no_stop_vehicle_count=0,
        source="later_rolling_plan",
    )
    controller.joint_conflict_speed_profiles = {"follower": (6.0, 52.31, ("hdv",))}
    controller.joint_conflict_profile_commitment_vehicle_ids = {"follower"}
    controller.joint_conflict_profile_contract_plan_by_vehicle = {"follower": frozen}
    controller.current_joint_hard_occupancy_ids = frozenset({"follower", "hdv"})
    controller.reservation_manager = _live_pair_manager(("N_S", "E_R"))
    controller.safety_gate = SimpleNamespace(config=SimpleNamespace(minimum_pet=1.5))
    controller.rule_config = {"coordination": {"safe_gap_minimum_hdv_pet_seconds": 2.7}}
    controller.state_by_vehicle = {
        "follower": SimpleNamespace(vehicle_id="follower", vehicle_type="ICV"),
        "hdv": SimpleNamespace(vehicle_id="hdv", vehicle_type="HDV"),
    }
    controller.current_joint_hard_occupancies_by_id = {
        "follower": ReservationWindow(
            vehicle_id="follower",
            movement_id="N_S",
            lane_id="-30_1",
            entry_time=18.7,
            exit_time=19.7,
            natural_entry_time=18.7,
            occupancy_is_conflict_interval=True,
        ),
        "hdv": ReservationWindow(
            vehicle_id="hdv",
            movement_id="E_R",
            lane_id="east_right",
            entry_time=12.0,
            exit_time=14.0,
            natural_entry_time=12.0,
            source="sumo_native_hdv",
            occupancy_is_conflict_interval=True,
        ),
    }
    controller.joint_conflict_profile_priority_override_steps = 0
    controller.joint_conflict_profile_priority_override_vehicle_ids = set()
    state = SimpleNamespace(
        vehicle_id="follower",
        simulation_time=12.2,
        inside_target_junction=False,
    )

    assert controller._controlled_priority_override_allowed(
        state,
        crossing_authorized=True,
        physical_icv_conflict_vehicle_ids=(),
        physical_hdv_conflict_vehicle_ids=("hdv",),
    )
    assert controller.joint_conflict_profile_priority_override_steps == 1


def test_irreversible_profile_rolls_back_when_icv_predecessor_is_provisional(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller = object.__new__(JointCoordinationController)
    manager = _projector().reservation_manager
    controller.joint_config = JointCoordinationConfig(
        maximum_controlled_icvs=2,
        planning_horizon_seconds=12.0,
        comfortable_deceleration_mps2=2.8,
    )
    controller.joint_projector = V26ResidualCoordinationProjector(
        manager,
        controller.joint_config,
    )
    controller.rule_config = {
        "safety": {"stop_line_buffer": 2.0},
        "timing": {"vehicle_decision_interval": 0.2},
    }
    predecessor = CoordinatedVehiclePassage(
        vehicle_id="predecessor",
        movement_id="E_S",
        lane_id="-66_1",
        target_stopline_time=167.47,
        target_crossing_speed=6.0,
        earliest_arrival_time=166.43,
        latest_no_stop_arrival_time=None,
        requires_stop=True,
        priority=0.5,
        projection_delay_seconds=1.04,
        predicted_stopline_speed=6.0,
    )
    follower = CoordinatedVehiclePassage(
        vehicle_id="follower",
        movement_id="N_S",
        lane_id="-30_1",
        target_stopline_time=168.259491689,
        target_crossing_speed=7.405770587,
        earliest_arrival_time=166.559491689,
        latest_no_stop_arrival_time=168.275250474,
        requires_stop=False,
        priority=0.5,
        projection_delay_seconds=1.7,
        predicted_stopline_speed=3.0,
        conflict_profile_speed_cap_mps=3.0,
        conflict_profile_control_distance_m=18.492,
        conflict_profile_predecessor_ids=("predecessor",),
        conflict_profile_fallback_entry_time=171.0,
    )
    plan = JointCoordinationPlan(
        simulation_time=164.4,
        passages=(predecessor, follower),
        rejected_vehicle_ids=(),
        conflict_schedule=(
            PairwiseConflictSchedule(
                first_vehicle_id="predecessor",
                second_vehicle_id="follower",
                first_interval=(168.0, 169.0),
                second_interval=(170.5, 171.5),
                pet_seconds=1.5,
            ),
        ),
        all_hard_constraints_satisfied=True,
        no_stop_vehicle_count=1,
        source="v26_test_transaction",
    )
    rolled_back_follower = replace(
        follower,
        target_stopline_time=171.0,
        latest_no_stop_arrival_time=None,
        requires_stop=True,
        predicted_stopline_speed=6.0,
        conflict_profile_speed_cap_mps=None,
        conflict_profile_control_distance_m=0.0,
        conflict_profile_predecessor_ids=(),
        conflict_profile_fallback_entry_time=None,
    )
    rolled_back_plan = replace(
        plan,
        passages=(predecessor, rolled_back_follower),
        no_stop_vehicle_count=0,
    )
    controller.state_by_vehicle = {
        "predecessor": SimpleNamespace(
            vehicle_id="predecessor",
            vehicle_type="ICV",
            inside_target_junction=False,
            distance_to_stop_line=5.73,
            speed=0.18,
        ),
        "follower": SimpleNamespace(
            vehicle_id="follower",
            vehicle_type="ICV",
            inside_target_junction=False,
            distance_to_stop_line=28.0,
            speed=11.716,
            acceleration=-1.681,
        ),
    }
    requests = (
        replace(
            _request(
                "predecessor",
                "E_S",
                "-66_1",
                eta=166.43,
                distance=5.73,
            ),
            speed=0.18,
        ),
        replace(
            _request(
                "follower",
                "N_S",
                "-30_1",
                eta=166.56,
                distance=28.0,
            ),
            speed=11.716,
            acceleration=-1.681,
        ),
    )
    request_by_id = {request.vehicle_id: request for request in requests}
    controller._request_from_state = lambda state, _now: request_by_id[state.vehicle_id]
    controller.execution_right_vehicle_ids = set()
    controller.crossing_commitment_vehicle_ids = set()
    controller.crossing_authorized_vehicle_ids = set()
    controller.reservation_entry_right_until = {}
    controller.grant_manager = SimpleNamespace(
        active_grant_for=lambda _vehicle_id, _now: None
    )
    controller.joint_conflict_profile_dependency_rollback_count = 0
    controller.joint_conflict_profile_dependency_rollback_vehicle_ids = set()
    controller.joint_conflict_profile_dependency_rollback_pairs = set()
    controller._joint_conflict_profile_dependency_rollback_samples = set()

    assert follower.conflict_profile_control_distance_m < 28.0
    assert controller._joint_conflict_profile_commitment_boundary_reached(
        state=controller.state_by_vehicle["follower"],
        passage=follower,
        grant=None,
        simulation_time=164.4,
    )

    assert controller._joint_unclosed_conflict_profile_dependencies(
        plan=plan,
        committed_passages=(),
        simulation_time=164.4,
    ) == {"follower": frozenset({"predecessor"})}
    controller.execution_right_vehicle_ids.add("predecessor")
    assert not controller._joint_unclosed_conflict_profile_dependencies(
        plan=plan,
        committed_passages=(),
        simulation_time=164.4,
    )
    controller.execution_right_vehicle_ids.clear()

    calls: list[dict[str, object]] = []

    def project(_action: JointCoordinationAction, **kwargs: object):
        calls.append(kwargs)
        return rolled_back_plan

    monkeypatch.setattr(controller.joint_projector, "project", project)
    action = JointCoordinationAction(
        simulation_time=164.4,
        intents=(
            VehiclePassageIntent("predecessor", 0.5, 167.47, 6.0),
            VehiclePassageIntent("follower", 0.5, 168.26, 7.4),
        ),
        source="test_dependency_rollback",
    )

    result = controller._rollback_unclosed_joint_conflict_profile_dependencies(
        action=action,
        plan=plan,
        requests=requests,
        fixed_occupancies=(),
        committed_passages=(),
        simulation_time=164.4,
        service_order_priority_vehicle_ids=frozenset(),
        statutory_precedence_pairs=frozenset(),
    )

    assert result is rolled_back_plan
    assert calls[0]["conflict_profile_forbidden_vehicle_ids"] == {"follower"}
    assert controller.joint_conflict_profile_dependency_rollback_count == 1
    assert controller.joint_conflict_profile_dependency_rollback_vehicle_ids == {
        "follower"
    }
    assert controller.joint_conflict_profile_dependency_rollback_pairs == {
        ("predecessor", "follower")
    }


def test_committed_profile_consistency_window_uses_frozen_point_schedule() -> None:
    controller = object.__new__(JointCoordinationController)
    controller.reservation_manager = _projector().reservation_manager
    passage = CoordinatedVehiclePassage(
        vehicle_id="follower",
        movement_id="N_S",
        lane_id="-30_1",
        target_stopline_time=15.4,
        target_crossing_speed=6.0,
        earliest_arrival_time=14.0,
        latest_no_stop_arrival_time=15.8,
        requires_stop=False,
        priority=0.5,
        projection_delay_seconds=0.0,
        predicted_stopline_speed=6.0,
        conflict_profile_speed_cap_mps=6.0,
        conflict_profile_control_distance_m=29.018,
        conflict_profile_predecessor_ids=("predecessor",),
    )
    frozen = JointCoordinationPlan(
        simulation_time=13.2,
        passages=(passage,),
        rejected_vehicle_ids=(),
        conflict_schedule=(
            PairwiseConflictSchedule(
                first_vehicle_id="follower",
                second_vehicle_id="predecessor",
                first_interval=(20.0, 21.0),
                second_interval=(14.0, 16.0),
                pet_seconds=4.0,
            ),
        ),
        all_hard_constraints_satisfied=True,
        no_stop_vehicle_count=1,
        source="frozen_transaction",
    )
    controller.current_joint_plan = JointCoordinationPlan(
        simulation_time=13.4,
        passages=(),
        rejected_vehicle_ids=(),
        conflict_schedule=(),
        all_hard_constraints_satisfied=True,
        no_stop_vehicle_count=0,
        source="later_rolling_plan",
    )
    controller.joint_conflict_profile_commitment_vehicle_ids = {"follower"}
    controller.joint_conflict_profile_contract_plan_by_vehicle = {"follower": frozen}
    grant = Grant(
        grant_id="grant",
        vehicle_id="follower",
        movement_id="N_S",
        phase_id="reservation_timeline",
        issued_time=10.0,
        valid_from=10.0,
        valid_until=30.0,
        reserved_entry_time=15.0,
        reserved_exit_time=21.5,
        reserved_lane_id="-30_1",
        predicted_entry_speed_mps=6.0,
        conflict_profile_speed_cap_mps=6.0,
        conflict_profile_control_distance_m=29.018,
        conflict_profile_predecessor_ids=("predecessor",),
    )

    window = controller._grant_consistency_window(grant, 13.4)

    assert window.entry_time == pytest.approx(15.4)
    assert window.conflict_profile_speed_cap_mps == pytest.approx(6.0)
    assert window.conflict_profile_predecessor_ids == ("predecessor",)
    predecessor_grant = Grant(
        grant_id="predecessor_grant",
        vehicle_id="predecessor",
        movement_id="S_L",
        phase_id="reservation_timeline",
        issued_time=8.0,
        valid_from=8.0,
        valid_until=30.0,
        reserved_entry_time=10.0,
        reserved_exit_time=16.5,
        reserved_lane_id="-54_3",
        predicted_entry_speed_mps=6.0,
    )
    assert controller._grants_have_safe_reservations(
        grant,
        predecessor_grant,
        simulation_time=13.4,
    )


def test_committed_profile_uses_live_point_occupancy_for_new_successor() -> None:
    controller = object.__new__(JointCoordinationController)
    matrix = json.loads(
        (PROJECT_ROOT / "data/metadata/junction_82_conflict_matrix.json").read_text(
            encoding="utf-8"
        )
    )
    controller.reservation_manager = SpatiotemporalReservationManager(
        matrix,
        ReservationConfig(
            minimum_pet=2.7,
            traversal_seconds=6.5,
            conflict_entry_offset_seconds=3.8,
            conflict_occupancy_seconds=1.5,
            conflict_point_path_distance_m=52.5,
            conflict_prediction_acceleration_mps2=2.6,
        ),
    )
    passage = CoordinatedVehiclePassage(
        vehicle_id="follower",
        movement_id="S_S",
        lane_id="-54_1",
        target_stopline_time=130.035699764,
        target_crossing_speed=6.0,
        earliest_arrival_time=129.654852689,
        latest_no_stop_arrival_time=130.035699764,
        requires_stop=False,
        priority=0.5,
        projection_delay_seconds=0.0,
        predicted_stopline_speed=6.0,
        conflict_profile_speed_cap_mps=6.0,
        conflict_profile_control_distance_m=33.808,
        conflict_profile_predecessor_ids=("original_predecessor",),
    )
    frozen = JointCoordinationPlan(
        simulation_time=128.0,
        passages=(passage,),
        rejected_vehicle_ids=(),
        conflict_schedule=(),
        all_hard_constraints_satisfied=True,
        no_stop_vehicle_count=1,
        source="frozen_transaction",
    )
    controller.joint_conflict_profile_commitment_vehicle_ids = {"follower"}
    controller.joint_conflict_profile_contract_plan_by_vehicle = {"follower": frozen}
    measured_occupancy = ReservationWindow(
        vehicle_id="follower",
        movement_id="S_S",
        lane_id="-29_1",
        geometry_lane_id="-54_1",
        entry_time=131.21359030010592,
        exit_time=132.94145207116424,
        natural_entry_time=131.21359030010592,
        source="icv_crossing_commitment",
        occupancy_is_conflict_interval=True,
    )
    controller.current_joint_hard_occupancies_by_id = {"follower": measured_occupancy}
    follower_grant = Grant(
        grant_id="follower_grant",
        vehicle_id="follower",
        movement_id="S_S",
        phase_id="reservation_timeline",
        issued_time=120.4,
        valid_from=120.4,
        valid_until=145.0,
        reserved_entry_time=130.035699764,
        reserved_exit_time=136.535699764,
        reserved_lane_id="-54_1",
        predicted_entry_speed_mps=6.0,
        conflict_profile_speed_cap_mps=6.0,
        conflict_profile_control_distance_m=33.808,
        conflict_profile_predecessor_ids=("original_predecessor",),
    )
    successor_grant = Grant(
        grant_id="successor_grant",
        vehicle_id="successor",
        movement_id="W_S",
        phase_id="reservation_timeline",
        issued_time=122.0,
        valid_from=122.0,
        valid_until=145.0,
        reserved_entry_time=133.24361189837805,
        reserved_exit_time=139.74361189837805,
        reserved_lane_id="-23_2",
        predicted_entry_speed_mps=13.89,
    )
    successor_window = ReservationWindow(
        vehicle_id="successor",
        movement_id="W_S",
        lane_id="-23_2",
        entry_time=133.24361189837805,
        exit_time=139.74361189837805,
        natural_entry_time=133.24361189837805,
        source="active_icv_grant",
        predicted_entry_speed_mps=13.89,
    )

    assert not controller.reservation_manager.windows_have_safe_pet(
        passage.as_window(6.5),
        successor_window,
    )
    assert controller.reservation_manager.windows_have_safe_pet(
        measured_occupancy,
        successor_window,
    )
    assert controller._grants_have_safe_reservations(
        follower_grant,
        successor_grant,
        simulation_time=128.6,
    )


def test_committed_profile_speed_target_uses_frozen_transaction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller = object.__new__(JointCoordinationController)
    controller.v26_residual_control_enabled = True
    controller.joint_config = JointCoordinationConfig()
    passage = CoordinatedVehiclePassage(
        vehicle_id="follower",
        movement_id="N_S",
        lane_id="-30_1",
        target_stopline_time=15.4,
        target_crossing_speed=6.0,
        earliest_arrival_time=14.0,
        latest_no_stop_arrival_time=15.8,
        requires_stop=False,
        priority=0.5,
        projection_delay_seconds=0.0,
        predicted_stopline_speed=6.0,
        conflict_profile_speed_cap_mps=6.0,
        conflict_profile_control_distance_m=29.018,
        conflict_profile_predecessor_ids=("predecessor",),
    )
    frozen = JointCoordinationPlan(
        simulation_time=13.2,
        passages=(passage,),
        rejected_vehicle_ids=(),
        conflict_schedule=(),
        all_hard_constraints_satisfied=True,
        no_stop_vehicle_count=1,
        source="frozen_transaction",
    )
    controller.current_joint_plan = JointCoordinationPlan(
        simulation_time=13.4,
        passages=(),
        rejected_vehicle_ids=(),
        conflict_schedule=(),
        all_hard_constraints_satisfied=True,
        no_stop_vehicle_count=0,
        source="later_rolling_plan",
    )
    controller.joint_conflict_profile_commitment_vehicle_ids = {"follower"}
    controller.joint_conflict_profile_contract_plan_by_vehicle = {"follower": frozen}
    controller.joint_projector = object.__new__(V26ResidualCoordinationProjector)
    captured: list[CoordinatedVehiclePassage] = []
    monkeypatch.setattr(
        RuleController,
        "_reservation_target_speed",
        lambda _self, _state, _grant, _time: 5.0,
    )

    def target_speed(_self, selected, _request, **_kwargs):
        captured.append(selected)
        return 4.5

    monkeypatch.setattr(V26ResidualCoordinationProjector, "target_speed", target_speed)
    controller._request_from_state = lambda _state, _time: _request(
        "follower", "N_S", "-30_1", eta=15.4
    )
    controller._verified_clear_terminal_acceleration_target = lambda **kwargs: kwargs[
        "target_speed"
    ]
    controller._joint_arrival_precedence_response_pending = lambda _state: False
    controller.joint_no_regret_hdv_retime_coast_at = {}
    controller.joint_next_tick_clearance_coast_at = {}
    state = SimpleNamespace(
        vehicle_id="follower",
        speed=6.0,
        acceleration=0.0,
    )

    result = controller._reservation_target_speed(state, object(), 13.4)

    assert result == pytest.approx(4.5)
    assert captured == [passage]


def test_conflict_profile_priority_override_is_limited_to_planned_icv_predecessors() -> (
    None
):
    controller = object.__new__(JointCoordinationController)
    controller.joint_config = JointCoordinationConfig(traversal_seconds=1.0)
    controller.reservation_manager = _live_pair_manager(("N_L", "S_S"))
    controller.safety_gate = SimpleNamespace(config=SimpleNamespace(minimum_pet=1.5))
    controller.rule_config = {"coordination": {"safe_gap_minimum_hdv_pet_seconds": 2.7}}
    controller.current_joint_plan = None
    controller.state_by_vehicle = {
        "follower": SimpleNamespace(vehicle_id="follower", vehicle_type="ICV"),
        "predecessor": SimpleNamespace(vehicle_id="predecessor", vehicle_type="ICV"),
    }
    controller.current_joint_hard_occupancies_by_id = {
        "follower": ReservationWindow(
            vehicle_id="follower",
            movement_id="N_L",
            lane_id="north_left",
            entry_time=14.0,
            exit_time=15.0,
            natural_entry_time=14.0,
            occupancy_is_conflict_interval=True,
        ),
        "predecessor": ReservationWindow(
            vehicle_id="predecessor",
            movement_id="S_S",
            lane_id="south_straight",
            entry_time=10.0,
            exit_time=11.3,
            natural_entry_time=10.0,
            occupancy_is_conflict_interval=True,
        ),
    }
    controller.joint_conflict_speed_profiles = {
        "follower": (5.5, 24.221, ("predecessor",))
    }
    controller.joint_conflict_profile_commitment_vehicle_ids = {"follower"}
    controller.joint_conflict_profile_priority_override_steps = 0
    controller.joint_conflict_profile_priority_override_vehicle_ids = set()
    controller.junction_priority_override_suppressed_step_count = 0
    controller.junction_priority_override_suppressed_vehicle_ids = set()
    state = SimpleNamespace(
        vehicle_id="follower",
        simulation_time=8.0,
        inside_target_junction=False,
    )

    assert controller._controlled_priority_override_allowed(
        state,
        crossing_authorized=True,
        physical_icv_conflict_vehicle_ids=("predecessor",),
        physical_hdv_conflict_vehicle_ids=(),
    )
    assert controller.joint_conflict_profile_priority_override_steps == 1
    assert controller.joint_conflict_profile_priority_override_vehicle_ids == {
        "follower"
    }
    assert not controller._controlled_priority_override_allowed(
        state,
        crossing_authorized=True,
        physical_icv_conflict_vehicle_ids=("unplanned_icv",),
        physical_hdv_conflict_vehicle_ids=(),
    )
    assert not controller._controlled_priority_override_allowed(
        state,
        crossing_authorized=True,
        physical_icv_conflict_vehicle_ids=("predecessor",),
        physical_hdv_conflict_vehicle_ids=("hdv",),
    )


def test_unverified_tracking_native_arbitration_is_hdv_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller = object.__new__(JointCoordinationController)
    state = SimpleNamespace(vehicle_id="committed")
    request = _request("committed", "E_S", "-66_2", eta=10.0)
    context = SimpleNamespace(
        exact_junction_foes_available=True,
        downstream_available=True,
        conflicting_vehicle_ids=("hdv",),
        physical_icv_conflict_vehicle_ids=(),
    )
    safety = SimpleNamespace(
        allowed=False,
        failed_checks=("hdv_rule_conflict", "physical_hdv_conflict"),
    )
    controller.rule_config = {
        "coordination": {
            "joint_unverified_tracking_native_hdv_arbitration": True,
        }
    }
    controller.request_manager = SimpleNamespace(get=lambda _vehicle_id: request)
    controller.state_by_vehicle = {
        "committed": state,
        "hdv": SimpleNamespace(vehicle_type="HDV"),
    }
    controller.current_joint_hard_occupancies_by_id = {}
    controller.joint_nonblocking_hdv_fallback_suppression_steps = 0
    controller.joint_nonblocking_hdv_fallback_suppression_vehicle_ids = set()
    controller.joint_nonblocking_hdv_fallback_suppression_pairs = set()
    monkeypatch.setattr(
        controller,
        "_ungranted_icv_sumo_native_enabled",
        lambda: True,
    )
    monkeypatch.setattr(
        controller,
        "_sumo_native_leader_blocked",
        lambda _state: False,
    )
    monkeypatch.setattr(
        controller,
        "_native_handoff_has_conflicting_icv",
        lambda _request: False,
    )
    monkeypatch.setattr(
        controller,
        "_safety_context_for",
        lambda *_args, **_kwargs: context,
    )
    monkeypatch.setattr(
        controller,
        "_immediate_entry_safety_decision",
        lambda **_kwargs: safety,
    )

    assert controller._joint_unverified_tracking_native_arbitration_allowed(
        state=state,
        simulation_time=10.0,
        libsumo=object(),
    )

    state.speed = 6.7
    assert not controller._joint_unverified_tracking_native_arbitration_allowed(
        state=state,
        simulation_time=10.0,
        libsumo=object(),
    )
    state.speed = 0.0

    controller.current_joint_hard_occupancies_by_id = {
        "hdv": ReservationWindow(
            vehicle_id="hdv",
            movement_id="W_L",
            entry_time=12.0,
            exit_time=14.0,
            natural_entry_time=12.0,
            nonblocking_vehicle_ids=frozenset({"committed"}),
        )
    }
    safety.failed_checks = ("pet",)
    assert not controller._joint_unverified_tracking_native_arbitration_allowed(
        state=state,
        simulation_time=10.0,
        libsumo=object(),
    )
    assert controller.joint_nonblocking_hdv_fallback_suppression_pairs == {
        ("hdv", "committed")
    }

    context.physical_hdv_conflict_vehicle_ids = ("hdv",)
    safety.failed_checks = ("physical_hdv_conflict", "pet")
    assert controller._joint_unverified_tracking_native_arbitration_allowed(
        state=state,
        simulation_time=10.0,
        libsumo=object(),
    )

    controller.state_by_vehicle["hdv"].vehicle_type = "ICV"
    assert not controller._joint_unverified_tracking_native_arbitration_allowed(
        state=state,
        simulation_time=10.0,
        libsumo=object(),
    )


def test_recoverable_late_wait_does_not_delegate_to_sumo_native(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller = object.__new__(JointCoordinationController)
    state = SimpleNamespace(
        vehicle_id="icv",
        speed=1.4941863815800445,
        distance_to_stop_line=2.4330341484220894,
        inside_target_junction=False,
    )
    request = _request("icv", "N_L", "-30_3", eta=12.0)
    controller.v26_residual_control_enabled = True
    controller.rule_config = {
        "coordination": {
            "joint_unverified_tracking_native_hdv_arbitration": True,
            "joint_emergency_stop_line_guard_m": 0.1,
        },
        "integration": {"sumo_native_safe_handoff_speed_threshold": 2.0},
    }
    controller.wait_controller = SimpleNamespace(
        control_interval=0.2,
        comfortable_deceleration=3.0,
    )
    controller.request_manager = SimpleNamespace(get=lambda _vehicle_id: request)
    controller.joint_hard_stop_native_fallback_suppression_steps = 0
    controller.joint_hard_stop_native_fallback_suppression_vehicle_ids = set()
    monkeypatch.setattr(controller, "_sumo_native_leader_blocked", lambda _state: False)
    monkeypatch.setattr(controller, "_ungranted_icv_sumo_native_enabled", lambda: True)

    assert not controller._joint_unverified_tracking_native_arbitration_allowed(
        state=state,
        simulation_time=10.0,
        libsumo=object(),
    )
    assert controller.joint_hard_stop_native_fallback_suppression_steps == 1
    assert controller.joint_hard_stop_native_fallback_suppression_vehicle_ids == {"icv"}


def test_unverified_tracking_native_arbitration_is_sticky_and_audited(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller = object.__new__(JointCoordinationController)
    grant = SimpleNamespace(vehicle_id="committed")
    controller.grant_manager = SimpleNamespace(
        active_grant_for=lambda _vehicle_id, _now: grant
    )
    controller.joint_native_fallback_vehicle_ids = set()
    controller.joint_native_fallback_reason_by_vehicle = {}
    controller.joint_native_fallback_reason_counts = Counter()
    controller.joint_native_fallback_count = 0
    controller.joint_tracking_native_hdv_arbitration_count = 0
    controller.joint_tracking_native_hdv_arbitration_vehicle_ids = set()
    controller.sumo_native_ungranted_vehicle_ids = set()
    controller.sumo_native_delegated_at = {}
    controller.reservation_replan_wait_vehicle_ids = {"committed"}
    controller.reservation_replan_not_before = {"committed": 10.0}
    controller.no_regret_deferred_vehicle_ids_ever = set()
    delegated: list[tuple[str, str, float]] = []
    monkeypatch.setattr(
        controller,
        "_delegate_grant_to_sumo_native",
        lambda item, *, reason, simulation_time: delegated.append(
            (item.vehicle_id, reason, simulation_time)
        ),
    )

    controller._adopt_joint_unverified_tracking_native_arbitration(
        vehicle_id="committed",
        simulation_time=10.0,
    )

    assert delegated == [
        (
            "committed",
            JOINT_UNVERIFIED_TRACKING_NATIVE_ARBITRATION_REASON,
            10.0,
        )
    ]
    assert controller.joint_native_fallback_vehicle_ids == {"committed"}
    assert controller.joint_tracking_native_hdv_arbitration_count == 1
    assert controller.joint_tracking_native_hdv_arbitration_vehicle_ids == {"committed"}
    assert "committed" not in controller.reservation_replan_wait_vehicle_ids


def test_unverified_tracking_native_arbitration_reacquires_after_safe_stop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller = object.__new__(JointCoordinationController)
    state = SimpleNamespace(
        vehicle_id="icv",
        vehicle_type="ICV",
        inside_target_junction=False,
        speed=0.5,
    )
    controller.rule_config = {
        "coordination": {
            "joint_native_fallback_recovery_cooldown_seconds": 0.4,
        },
        "metrics": {"stopped_speed_threshold": 0.1},
    }
    controller.joint_config = JointCoordinationConfig(control_interval_seconds=0.2)
    controller.state_by_vehicle = {"icv": state}
    controller.request_manager = SimpleNamespace(requests={"icv": object()})
    controller.execution_right_vehicle_ids = set()
    controller.crossing_commitment_vehicle_ids = set()
    controller.crossing_authorized_vehicle_ids = set()
    controller.sumo_native_arbitration_vehicle_ids = set()
    controller.reservation_entry_right_until = {}
    controller.joint_native_fallback_vehicle_ids = {"icv"}
    controller.joint_native_fallback_reason_by_vehicle = {
        "icv": JOINT_UNVERIFIED_TRACKING_NATIVE_ARBITRATION_REASON
    }
    controller.sumo_native_ungranted_vehicle_ids = {"icv"}
    controller.sumo_native_delegated_at = {"icv": 9.0}
    controller.wait_controller = SimpleNamespace(constraints={"icv": object()})
    controller.reservation_replan_wait_vehicle_ids = set()
    controller.reservation_replan_not_before = {}
    controller.joint_native_fallback_recovery_count = 0
    controller.joint_native_fallback_recovery_vehicle_ids = set()
    controller.joint_native_fallback_vehicle_steps = 0
    monkeypatch.setattr(
        controller,
        "_crossing_commitment_required",
        lambda _state: False,
    )

    controller._maintain_joint_native_fallbacks(10.0)

    assert controller.joint_native_fallback_vehicle_ids == {"icv"}
    assert controller.sumo_native_ungranted_vehicle_ids == {"icv"}

    state.speed = 0.0
    controller._maintain_joint_native_fallbacks(10.2)

    assert controller.joint_native_fallback_vehicle_ids == set()
    assert controller.sumo_native_ungranted_vehicle_ids == set()
    assert controller.sumo_native_delegated_at == {}
    assert controller.wait_controller.constraints == {}
    assert controller.joint_native_fallback_recovery_count == 1
    assert controller.joint_native_fallback_recovery_vehicle_ids == {"icv"}


def test_no_regret_hdv_retime_coast_is_small_reversible_and_hdv_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller = object.__new__(JointCoordinationController)
    controller.rule_config = {
        "coordination": {
            "joint_no_regret_hdv_retime_coast_enabled": True,
            "joint_no_regret_hdv_retime_coast_maximum_shift_seconds": 0.5,
            "joint_no_regret_hdv_retime_coast_initiation_maximum_shift_seconds": 0.2,
            "joint_no_regret_hdv_retime_coast_minimum_distance_m": 50.0,
            "joint_no_regret_hdv_retime_coast_maximum_distance_m": 65.0,
            "joint_no_regret_hdv_retime_coast_minimum_speed_mps": 13.8,
            "joint_no_regret_hdv_retime_coast_latch_seconds": 2.0,
        },
        "safety": {"stop_line_buffer": 2.0},
        "timing": {"vehicle_decision_interval": 0.2},
    }
    controller.joint_config = JointCoordinationConfig(comfortable_deceleration_mps2=3.0)
    state = SimpleNamespace(
        vehicle_id="icv",
        vehicle_type="ICV",
        inside_target_junction=False,
        simulation_time=10.0,
        speed=13.89,
        distance_to_stop_line=55.0,
    )
    grant = SimpleNamespace(
        original_reserved_entry_time=10.0,
        reserved_entry_time=10.1,
    )
    context = SimpleNamespace(
        conflicting_vehicle_ids=("hdv",),
        physical_icv_conflict_vehicle_ids=(),
        exact_junction_foes_available=True,
        downstream_available=True,
    )
    safety = SimpleNamespace(failed_checks=("physical_hdv_conflict", "hdv_precedence"))
    controller.state_by_vehicle = {
        "icv": state,
        "hdv": SimpleNamespace(vehicle_type="HDV"),
    }
    monkeypatch.setattr(controller, "_sumo_native_leader_blocked", lambda _state: False)
    controller.joint_no_regret_hdv_retime_coast_until = {}

    assert controller._joint_no_regret_hdv_retime_coast_allowed(
        state=state,
        grant=grant,
        context=context,
        safety=safety,
        target_speed=13.8,
    )
    state.simulation_time = 10.2
    state.speed = 13.0
    state.distance_to_stop_line = 40.0
    grant.reserved_entry_time = 10.4
    assert controller._joint_no_regret_hdv_retime_coast_allowed(
        state=state,
        grant=grant,
        context=context,
        safety=safety,
        target_speed=12.9,
    )
    grant.reserved_entry_time = 10.6
    assert not controller._joint_no_regret_hdv_retime_coast_allowed(
        state=state,
        grant=grant,
        context=context,
        safety=safety,
        target_speed=12.9,
    )
    state.simulation_time = 10.0
    state.speed = 13.89
    state.distance_to_stop_line = 55.0
    grant.reserved_entry_time = 10.1
    controller.joint_no_regret_hdv_retime_coast_until = {}
    controller.state_by_vehicle["hdv"].vehicle_type = "ICV"
    assert not controller._joint_no_regret_hdv_retime_coast_allowed(
        state=state,
        grant=grant,
        context=context,
        safety=safety,
        target_speed=13.8,
    )


def test_unsafe_hdv_only_commitment_handoffs_before_projection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller = object.__new__(JointCoordinationController)
    controller.joint_config = JointCoordinationConfig(traversal_seconds=6.5)
    controller.reservation_manager = _projector().reservation_manager
    controller.rule_config = {
        "safety": {"maximum_deceleration": -6.0, "stop_line_buffer": 2.0},
        "timing": {"vehicle_decision_interval": 0.2},
    }
    request = _request(
        "committed",
        "S_S",
        "-54_1",
        eta=10.25,
        distance=2.0,
    )
    state = SimpleNamespace(
        vehicle_id=request.vehicle_id,
        vehicle_type="ICV",
        speed=10.0,
        distance_to_stop_line=2.0,
        inside_target_junction=False,
    )
    blocker = ReservationWindow(
        vehicle_id="hdv",
        movement_id="E_S",
        lane_id="-66_1",
        entry_time=10.0,
        exit_time=12.0,
        natural_entry_time=10.0,
        source="sumo_native_hdv",
        occupancy_is_conflict_interval=True,
    )
    controller.state_by_vehicle = {
        state.vehicle_id: state,
        blocker.vehicle_id: SimpleNamespace(vehicle_type="HDV"),
    }
    passage = CoordinatedVehiclePassage(
        vehicle_id=request.vehicle_id,
        movement_id=request.movement_id,
        lane_id=request.lane_id,
        target_stopline_time=10.5,
        target_crossing_speed=10.0,
        earliest_arrival_time=10.25,
        latest_no_stop_arrival_time=10.5,
        requires_stop=False,
        priority=1.0,
        projection_delay_seconds=0.25,
        source="joint_issued_grant_commitment",
    )
    monkeypatch.setattr(
        controller,
        "_active_joint_grant_commitments",
        lambda *_args, **_kwargs: (passage,),
    )
    monkeypatch.setattr(
        controller,
        "_joint_unverified_tracking_native_arbitration_allowed",
        lambda **_kwargs: True,
    )
    adopted: list[tuple[str, float]] = []
    monkeypatch.setattr(
        controller,
        "_adopt_joint_unverified_tracking_native_arbitration",
        lambda *, vehicle_id, simulation_time: adopted.append(
            (vehicle_id, simulation_time)
        ),
    )

    changed = controller._adopt_unsafe_joint_commitment_native_arbitration(
        (request,),
        (blocker,),
        simulation_time=10.0,
        libsumo=object(),
    )

    assert changed
    assert adopted == [(request.vehicle_id, 10.0)]


def test_recoverable_locked_startup_is_revalidated_in_same_transaction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller = object.__new__(JointCoordinationController)
    controller.joint_config = JointCoordinationConfig(
        comfortable_deceleration_mps2=2.8,
    )
    controller.rule_config = {
        "safety": {"stop_line_buffer": 2.0},
        "timing": {"vehicle_decision_interval": 0.2},
    }
    request = _request(
        "recoverable",
        "E_S",
        "-66_1",
        eta=170.0,
        distance=5.69,
    )
    state = SimpleNamespace(
        vehicle_id=request.vehicle_id,
        vehicle_type="ICV",
        speed=0.2,
        distance_to_stop_line=5.69,
        inside_target_junction=False,
    )
    controller.state_by_vehicle = {state.vehicle_id: state}
    controller.execution_right_vehicle_ids = {state.vehicle_id}
    controller.crossing_commitment_vehicle_ids = set()
    controller.crossing_authorized_vehicle_ids = set()
    controller.reservation_entry_right_until = {}
    controller.grant_manager = SimpleNamespace(
        active_grant_for=lambda _vehicle_id, _now: SimpleNamespace()
    )
    controller.joint_recoverable_locked_revalidation_steps = 0
    controller.joint_recoverable_locked_revalidation_vehicle_ids = set()
    controller._joint_recoverable_locked_revalidation_samples = set()
    monkeypatch.setattr(
        controller,
        "_request_from_state",
        lambda _state, _now: request,
    )

    selected = controller._joint_recoverable_locked_commitment_requests(
        (),
        simulation_time=168.0,
    )

    assert selected == [request]
    assert controller.joint_recoverable_locked_revalidation_steps == 1
    assert controller.joint_recoverable_locked_revalidation_vehicle_ids == {
        request.vehicle_id
    }

    state.speed = 10.0
    state.distance_to_stop_line = 1.0
    assert not controller._joint_recoverable_locked_commitment_requests(
        (),
        simulation_time=168.2,
    )


def test_atomic_startup_lock_suppresses_soft_commitment_retime(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller = object.__new__(JointCoordinationController)
    controller.joint_config = JointCoordinationConfig(traversal_seconds=6.5)
    controller.reservation_manager = _projector().reservation_manager
    controller.rule_config = {
        "safety": {"maximum_deceleration": -6.0, "stop_line_buffer": 2.0},
        "timing": {"vehicle_decision_interval": 0.2},
    }
    request = _request("committed", "S_S", "-54_1", eta=10.0, distance=2.0)
    state = SimpleNamespace(
        vehicle_id=request.vehicle_id,
        vehicle_type="ICV",
        speed=0.2,
        distance_to_stop_line=2.0,
        inside_target_junction=False,
    )
    blocker = ReservationWindow(
        vehicle_id="hdv",
        movement_id="E_S",
        lane_id="-66_1",
        entry_time=10.0,
        exit_time=12.0,
        natural_entry_time=10.0,
        source="sumo_native_hdv",
        occupancy_is_conflict_interval=True,
    )
    controller.state_by_vehicle = {
        state.vehicle_id: state,
        blocker.vehicle_id: SimpleNamespace(vehicle_type="HDV"),
    }
    passage = CoordinatedVehiclePassage(
        vehicle_id=request.vehicle_id,
        movement_id=request.movement_id,
        lane_id=request.lane_id,
        target_stopline_time=10.0,
        target_crossing_speed=6.0,
        earliest_arrival_time=10.0,
        latest_no_stop_arrival_time=10.0,
        requires_stop=True,
        priority=1.0,
        projection_delay_seconds=0.0,
        source="joint_exact_gap_immediate_commitment",
    )
    monkeypatch.setattr(
        controller,
        "_active_joint_grant_commitments",
        lambda *_args, **_kwargs: (passage,),
    )
    monkeypatch.setattr(
        controller,
        "_joint_startup_transaction_hard_safe",
        lambda **_kwargs: True,
    )
    retime_calls = 0

    def retime(**_kwargs: object) -> bool:
        nonlocal retime_calls
        retime_calls += 1
        return True

    monkeypatch.setattr(controller, "_retime_unsafe_joint_commitment", retime)
    controller.joint_atomic_startup_soft_replan_suppression_steps = 0
    controller.joint_atomic_startup_soft_replan_suppression_vehicle_ids = set()
    controller._joint_atomic_startup_soft_replan_suppression_samples = set()

    changed = controller._adopt_unsafe_joint_commitment_native_arbitration(
        (request,),
        (blocker,),
        simulation_time=10.0,
        libsumo=object(),
    )

    assert not changed
    assert retime_calls == 0
    assert controller.joint_atomic_startup_soft_replan_suppression_steps == 1
    assert controller.joint_atomic_startup_soft_replan_suppression_vehicle_ids == {
        request.vehicle_id
    }


def test_atomic_startup_uses_hard_gate_after_commit_and_can_roll_back() -> None:
    controller = object.__new__(JointCoordinationController)
    controller.v26_residual_control_enabled = True
    controller.rule_config = {
        "safety": {"stop_line_buffer": 2.0},
        "timing": {"vehicle_decision_interval": 0.2},
    }
    controller.wait_controller = SimpleNamespace(comfortable_deceleration=3.0)
    request = _request("icv", "W_S", "-23_2", eta=10.0, distance=2.0)
    controller.request_manager = SimpleNamespace(get=lambda _vehicle_id: request)
    controller.reservation_entry_right_until = {request.vehicle_id: 12.0}
    controller.crossing_commitment_vehicle_ids = set()
    controller.crossing_authorized_vehicle_ids = {request.vehicle_id}
    controller.joint_atomic_startup_hard_rollback_count = 0
    controller.joint_atomic_startup_hard_rollback_vehicle_ids = set()
    controller._longitudinal_leader_info = lambda _state: (None, None)
    state = SimpleNamespace(
        vehicle_id=request.vehicle_id,
        simulation_time=10.0,
        speed=0.2,
        distance_to_stop_line=2.0,
        inside_target_junction=False,
    )
    context = SimpleNamespace(
        exact_junction_foes_available=True,
        downstream_available=True,
        physical_icv_conflict_vehicle_ids=(),
    )

    assert not controller._release_startup_entry_latch_for_rolling_safety(
        state=state,
        context=context,
        safety=SimpleNamespace(allowed=True),
    )
    assert request.vehicle_id in controller.reservation_entry_right_until

    assert controller._release_startup_entry_latch_for_rolling_safety(
        state=state,
        context=context,
        safety=SimpleNamespace(allowed=False),
    )
    assert request.vehicle_id not in controller.reservation_entry_right_until
    assert request.vehicle_id not in controller.crossing_authorized_vehicle_ids
    assert controller.joint_atomic_startup_hard_rollback_count == 1
    assert controller.joint_atomic_startup_hard_rollback_vehicle_ids == {
        request.vehicle_id
    }


def test_stoppable_unsafe_hdv_commitment_replans_under_wait_control(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller = object.__new__(JointCoordinationController)
    controller.joint_config = JointCoordinationConfig(
        traversal_seconds=6.5,
        comfortable_deceleration_mps2=3.0,
    )
    controller.reservation_manager = _projector().reservation_manager
    controller.rule_config = {
        "safety": {"maximum_deceleration": -6.0, "stop_line_buffer": 2.0},
        "timing": {"vehicle_decision_interval": 0.2},
    }
    request = _request(
        "committed",
        "S_S",
        "-54_1",
        eta=15.0,
        distance=76.0,
    )
    state = SimpleNamespace(
        vehicle_id=request.vehicle_id,
        vehicle_type="ICV",
        speed=13.7,
        distance_to_stop_line=76.0,
        inside_target_junction=False,
    )
    blocker = ReservationWindow(
        vehicle_id="hdv",
        movement_id="E_S",
        lane_id="-66_1",
        entry_time=14.0,
        exit_time=17.0,
        natural_entry_time=14.0,
        source="sumo_native_hdv",
        occupancy_is_conflict_interval=True,
    )
    controller.state_by_vehicle = {
        state.vehicle_id: state,
        blocker.vehicle_id: SimpleNamespace(vehicle_type="HDV"),
    }
    passage = CoordinatedVehiclePassage(
        vehicle_id=request.vehicle_id,
        movement_id=request.movement_id,
        lane_id=request.lane_id,
        target_stopline_time=15.0,
        target_crossing_speed=13.7,
        earliest_arrival_time=15.0,
        latest_no_stop_arrival_time=18.0,
        requires_stop=False,
        priority=1.0,
        projection_delay_seconds=0.0,
        source="joint_issued_grant_commitment",
    )
    grant = SimpleNamespace(vehicle_id=request.vehicle_id)
    controller.grant_manager = SimpleNamespace(
        active_grant_for=lambda _vehicle_id, _now: grant
    )
    controller.joint_stoppable_unsafe_commitment_replan_count = 0
    controller.joint_stoppable_unsafe_commitment_replan_vehicle_ids = set()
    monkeypatch.setattr(
        controller,
        "_active_joint_grant_commitments",
        lambda *_args, **_kwargs: (passage,),
    )
    replans: list[tuple[str, str, float]] = []
    monkeypatch.setattr(
        controller,
        "_revoke_grant_for_atomic_replan",
        lambda item, *, reason, simulation_time: replans.append(
            (item.vehicle_id, reason, simulation_time)
        ),
    )
    native_checks = 0

    def native_check(**_kwargs: object) -> bool:
        nonlocal native_checks
        native_checks += 1
        return True

    monkeypatch.setattr(
        controller,
        "_joint_unverified_tracking_native_arbitration_allowed",
        native_check,
    )

    changed = controller._adopt_unsafe_joint_commitment_native_arbitration(
        (request,),
        (blocker,),
        simulation_time=10.0,
        libsumo=object(),
    )

    assert changed
    assert replans == [
        (
            request.vehicle_id,
            JOINT_STOPPABLE_UNSAFE_COMMITMENT_REPLAN_REASON,
            10.0,
        )
    ]
    assert native_checks == 0
    assert controller.joint_stoppable_unsafe_commitment_replan_count == 1
    assert controller.joint_stoppable_unsafe_commitment_replan_vehicle_ids == {
        request.vehicle_id
    }


def test_unsafe_icv_commitment_emergency_holds_before_projection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller = object.__new__(JointCoordinationController)
    controller.joint_config = JointCoordinationConfig(traversal_seconds=6.5)
    controller.reservation_manager = _projector().reservation_manager
    controller.rule_config = {
        "safety": {"maximum_deceleration": -6.0, "stop_line_buffer": 2.0},
        "timing": {"vehicle_decision_interval": 0.2},
    }
    request = _request(
        "committed",
        "S_S",
        "-54_1",
        eta=10.25,
        distance=2.0,
    )
    state = SimpleNamespace(
        vehicle_id=request.vehicle_id,
        vehicle_type="ICV",
        speed=10.0,
        distance_to_stop_line=2.0,
        inside_target_junction=False,
    )
    blocker = ReservationWindow(
        vehicle_id="other_icv",
        movement_id="E_S",
        lane_id="-66_1",
        entry_time=10.0,
        exit_time=12.0,
        natural_entry_time=10.0,
        source="icv_crossing_commitment",
        occupancy_is_conflict_interval=True,
    )
    controller.state_by_vehicle = {
        state.vehicle_id: state,
        blocker.vehicle_id: SimpleNamespace(vehicle_type="ICV"),
    }
    controller.reservation_replan_wait_vehicle_ids = set()
    controller.reservation_replan_not_before = {}
    controller.execution_right_vehicle_ids = set()
    controller.crossing_commitment_vehicle_ids = set()
    controller.crossing_authorized_vehicle_ids = set()
    controller.sumo_native_ungranted_vehicle_ids = set()
    controller.sumo_native_delegated_at = {}
    passage = CoordinatedVehiclePassage(
        vehicle_id=request.vehicle_id,
        movement_id=request.movement_id,
        lane_id=request.lane_id,
        target_stopline_time=10.5,
        target_crossing_speed=10.0,
        earliest_arrival_time=10.25,
        latest_no_stop_arrival_time=10.5,
        requires_stop=False,
        priority=1.0,
        projection_delay_seconds=0.25,
        source="joint_issued_grant_commitment",
    )
    monkeypatch.setattr(
        controller,
        "_active_joint_grant_commitments",
        lambda *_args, **_kwargs: (passage,),
    )
    native_check_calls = 0

    def native_check(**_kwargs: object) -> bool:
        nonlocal native_check_calls
        native_check_calls += 1
        return True

    monkeypatch.setattr(
        controller,
        "_joint_unverified_tracking_native_arbitration_allowed",
        native_check,
    )
    grant = SimpleNamespace(vehicle_id=request.vehicle_id)
    controller.grant_manager = SimpleNamespace(
        active_grant_for=lambda _vehicle_id, _now: grant
    )
    revoked: list[tuple[str, str, float]] = []
    monkeypatch.setattr(
        controller,
        "_revoke_grant_for_atomic_replan",
        lambda item, *, reason, simulation_time: revoked.append(
            (item.vehicle_id, reason, simulation_time)
        ),
    )
    changed = controller._adopt_unsafe_joint_commitment_native_arbitration(
        (request,),
        (blocker,),
        simulation_time=10.0,
        libsumo=object(),
    )

    assert changed
    assert native_check_calls == 0
    assert revoked == [
        (request.vehicle_id, JOINT_EMERGENCY_ICV_CONFLICT_HOLD_REASON, 10.0)
    ]
    assert controller.reservation_replan_wait_vehicle_ids == {request.vehicle_id}
    assert controller.reservation_replan_not_before[request.vehicle_id] > 12.0
    assert controller.joint_emergency_icv_conflict_hold_count == 1
    assert controller.joint_emergency_icv_conflict_hold_pairs == {
        (request.vehicle_id, blocker.vehicle_id)
    }


def test_executable_unsafe_icv_commitment_is_retimed_before_projection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller = object.__new__(JointCoordinationController)
    controller.joint_config = JointCoordinationConfig(
        traversal_seconds=6.5,
        projection_step_seconds=0.2,
    )
    controller.reservation_manager = _projector().reservation_manager
    controller.rule_config = {
        "coordination": {
            "maximum_reservation_retimes_per_vehicle": 1,
            "joint_maximum_reservation_retimes_per_vehicle": 3,
        },
        "safety": {"maximum_acceleration": 2.6, "maximum_deceleration": -6.0},
        "timing": {"vehicle_decision_interval": 0.2},
    }
    controller.timing = SimpleNamespace(vehicle_decision_interval=0.2)
    controller.wait_controller = SimpleNamespace(comfortable_deceleration=3.0)
    controller.reservation_retime_count = 0
    request = _request(
        "committed",
        "S_S",
        "-54_1",
        eta=11.0,
        distance=76.0,
    )
    state = SimpleNamespace(
        vehicle_id=request.vehicle_id,
        vehicle_type="ICV",
        speed=13.7,
        distance_to_stop_line=76.0,
        inside_target_junction=False,
    )
    blocker = ReservationWindow(
        vehicle_id="other_icv",
        movement_id="E_S",
        lane_id="-66_1",
        entry_time=14.0,
        exit_time=17.0,
        natural_entry_time=14.0,
        source="icv_inside_intersection",
        occupancy_is_conflict_interval=True,
    )
    expected_entry = controller.reservation_manager.next_safe_entry(
        movement_id=request.movement_id,
        lane_id=request.lane_id,
        initial_entry=11.0,
        blockers=(blocker,),
    )
    controller.state_by_vehicle = {
        state.vehicle_id: state,
        blocker.vehicle_id: SimpleNamespace(vehicle_type="ICV"),
    }
    grant = Grant(
        "grant",
        request.vehicle_id,
        request.movement_id,
        "reservation_timeline",
        10.0,
        10.0,
        25.0,
        reserved_entry_time=11.0,
        reserved_exit_time=17.5,
        reserved_lane_id=request.lane_id,
        original_reserved_entry_time=11.0,
        original_reserved_exit_time=17.5,
    )
    controller.grant_manager = SimpleNamespace(
        grants={grant.grant_id: grant},
        active_grant_for=lambda vehicle_id, _now: (
            grant if vehicle_id == grant.vehicle_id else None
        ),
    )
    passage = CoordinatedVehiclePassage(
        vehicle_id=request.vehicle_id,
        movement_id=request.movement_id,
        lane_id=request.lane_id,
        target_stopline_time=11.0,
        target_crossing_speed=13.7,
        earliest_arrival_time=11.0,
        latest_no_stop_arrival_time=18.0,
        requires_stop=False,
        priority=1.0,
        projection_delay_seconds=0.0,
        source="joint_issued_grant_commitment",
    )
    monkeypatch.setattr(
        controller,
        "_active_joint_grant_commitments",
        lambda *_args, **_kwargs: (passage,),
    )
    native_check_calls = 0

    def native_check(**_kwargs: object) -> bool:
        nonlocal native_check_calls
        native_check_calls += 1
        return True

    monkeypatch.setattr(
        controller,
        "_joint_unverified_tracking_native_arbitration_allowed",
        native_check,
    )

    assert controller._retime_unsafe_joint_commitment(
        request=request,
        state=state,
        fixed_occupancies=(blocker,),
        simulation_time=10.0,
        invariant_nonblocking_hdv_ids={blocker.vehicle_id},
    )
    assert grant.reserved_entry_time == pytest.approx(expected_entry)
    assert grant.delay_retime_count == 1
    assert controller.joint_committed_safety_retime_count == 1
    assert controller.joint_committed_safety_retime_seconds == pytest.approx(
        expected_entry - 11.0
    )
    assert controller.joint_committed_safety_retime_vehicle_ids == {"committed"}
    assert native_check_calls == 0


def test_next_safe_entry_preserves_committed_conflict_point_prediction() -> None:
    manager = _projector().reservation_manager
    manager.config = replace(manager.config, minimum_pet=2.7)
    blocker = ReservationWindow(
        vehicle_id="veh_00072_N_L",
        movement_id="N_L",
        lane_id="-30_3",
        entry_time=311.7127049725595,
        exit_time=314.29230739808577,
        natural_entry_time=311.7127049725595,
        source="sumo_native_hdv",
        occupancy_is_conflict_interval=True,
        blocks_until_vehicle_clears=True,
    )
    predicted_speed = 6.492695118173067
    entry = manager.next_safe_entry(
        movement_id="S_S",
        lane_id="-54_2",
        initial_entry=306.92369213045674,
        blockers=(blocker,),
        predicted_entry_speed_mps=predicted_speed,
    )
    commitment = ReservationWindow(
        vehicle_id="veh_00084_S_S",
        movement_id="S_S",
        lane_id="-54_2",
        entry_time=entry,
        exit_time=entry + manager.config.traversal_seconds,
        natural_entry_time=306.92369213045674,
        source="joint_issued_grant_commitment",
        predicted_entry_speed_mps=predicted_speed,
    )

    assert manager.windows_have_safe_pet(blocker, commitment)
    assert entry > 313.5716407314191


def test_projection_inputs_rebuild_after_unsafe_commitment_native_handoff(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller = object.__new__(JointCoordinationController)
    controller.joint_config = JointCoordinationConfig(maximum_controlled_icvs=1)
    request = _request("committed", "S_S", "-54_1", eta=10.25)
    handoff = {"done": False}
    monkeypatch.setattr(
        controller,
        "_joint_control_requests",
        lambda _now: [] if handoff["done"] else [request],
    )
    monkeypatch.setattr(
        controller,
        "_joint_projection_fixed_occupancies",
        lambda *_args, **_kwargs: ([], ()),
    )
    monkeypatch.setattr(
        controller,
        "_revalidate_active_reservations_against_fixed_occupancies",
        lambda *_args, **_kwargs: None,
    )

    def adopt(*_args: object, **_kwargs: object) -> bool:
        if not _args[0]:
            return False
        handoff["done"] = True
        return True

    monkeypatch.setattr(
        controller,
        "_adopt_unsafe_joint_commitment_native_arbitration",
        adopt,
    )

    requests, fixed, deferred = controller._joint_revalidated_projection_inputs(
        10.0,
        libsumo=object(),
    )

    assert requests == []
    assert fixed == []
    assert deferred == ()


def test_no_stop_tracking_latches_at_comfortable_braking_boundary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller = object.__new__(JointCoordinationController)
    controller.joint_config = JointCoordinationConfig()
    controller.rule_config = {
        "safety": {
            "maximum_deceleration": -6.0,
            "stop_line_buffer": 2.0,
        },
        "timing": {"vehicle_decision_interval": 0.2},
    }
    controller.reservation_approach_vehicle_ids = {"committed"}
    controller.crossing_commitment_vehicle_ids = set()
    controller.execution_right_vehicle_ids = set()
    controller.crossing_authorized_vehicle_ids = set()
    controller.reservation_entry_right_until = {}
    controller.crossing_commitment_latched_count = 0
    controller.joint_tracking_commitment_latched_count = 0
    controller.joint_tracking_commitment_vehicle_ids = set()
    state = SimpleNamespace(
        vehicle_id="committed",
        vehicle_type="ICV",
        speed=13.89,
        inside_target_junction=False,
        distance_to_stop_line=33.634,
    )
    controller.state_by_vehicle = {state.vehicle_id: state}
    passage = CoordinatedVehiclePassage(
        vehicle_id=state.vehicle_id,
        movement_id="N_R",
        lane_id="-30_0",
        target_stopline_time=92.821,
        target_crossing_speed=13.89,
        earliest_arrival_time=92.821,
        latest_no_stop_arrival_time=94.54,
        requires_stop=False,
        priority=1.0,
        projection_delay_seconds=0.0,
    )
    controller.current_joint_plan = JointCoordinationPlan(
        simulation_time=90.2,
        passages=(passage,),
        rejected_vehicle_ids=(),
        conflict_schedule=(),
        all_hard_constraints_satisfied=True,
        no_stop_vehicle_count=1,
        source="test",
    )
    grant = SimpleNamespace(
        phase_id="reservation_timeline",
        reserved_entry_time=92.821,
        valid_at=lambda _now: True,
    )
    controller.grant_manager = SimpleNamespace(
        active_grant_for=lambda _vehicle_id, _now: grant
    )
    monkeypatch.setattr(
        controller,
        "_joint_tracking_commitment_live_safety_allows",
        lambda **_kwargs: True,
    )

    controller._latch_joint_tracking_commitments(90.4, libsumo=object())

    assert controller.execution_right_vehicle_ids == {state.vehicle_id}
    assert controller.crossing_commitment_vehicle_ids == {state.vehicle_id}
    assert controller.crossing_authorized_vehicle_ids == {state.vehicle_id}


def test_commitment_preview_blocks_old_plan_until_extended_projection_validates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller = object.__new__(JointCoordinationController)
    controller.joint_config = JointCoordinationConfig(comfortable_deceleration_mps2=2.8)
    controller.rule_config = {
        "safety": {"maximum_deceleration": -6.0, "stop_line_buffer": 2.0},
        "timing": {"vehicle_decision_interval": 0.2},
    }
    controller.reservation_approach_vehicle_ids = {"committed"}
    controller.crossing_commitment_vehicle_ids = set()
    controller.execution_right_vehicle_ids = set()
    controller.crossing_authorized_vehicle_ids = set()
    controller.reservation_entry_right_until = {}
    controller.crossing_commitment_latched_count = 0
    controller.joint_tracking_commitment_latched_count = 0
    controller.joint_tracking_commitment_vehicle_ids = set()
    controller.joint_tracking_commitment_safety_rejection_count = 0
    controller.joint_tracking_commitment_safety_rejected_vehicle_ids = set()
    controller.joint_commitment_preview_vehicle_ids = {"committed"}
    state = SimpleNamespace(
        vehicle_id="committed",
        vehicle_type="ICV",
        speed=13.89,
        inside_target_junction=False,
        distance_to_stop_line=36.6,
    )
    controller.state_by_vehicle = {state.vehicle_id: state}
    passage = CoordinatedVehiclePassage(
        vehicle_id=state.vehicle_id,
        movement_id="E_S",
        lane_id="-66_2",
        target_stopline_time=12.7,
        target_crossing_speed=13.89,
        earliest_arrival_time=12.6,
        latest_no_stop_arrival_time=13.0,
        requires_stop=False,
        priority=1.0,
        projection_delay_seconds=0.1,
    )
    controller.current_joint_plan = JointCoordinationPlan(
        simulation_time=10.0,
        passages=(passage,),
        rejected_vehicle_ids=(),
        conflict_schedule=(),
        all_hard_constraints_satisfied=True,
        no_stop_vehicle_count=1,
        source="test",
    )
    grant = SimpleNamespace(
        phase_id="reservation_timeline",
        reserved_entry_time=12.7,
        valid_at=lambda _now: True,
    )
    controller.grant_manager = SimpleNamespace(
        active_grant_for=lambda _vehicle_id, _now: grant
    )

    controller._latch_joint_tracking_commitments(10.0)

    assert not controller.crossing_commitment_vehicle_ids

    monkeypatch.setattr(
        controller,
        "_joint_tracking_commitment_live_safety_allows",
        lambda **_kwargs: True,
    )
    controller._latch_joint_tracking_commitments(
        10.0,
        libsumo=object(),
        preview_validated_vehicle_ids={state.vehicle_id},
    )

    assert controller.crossing_commitment_vehicle_ids == {state.vehicle_id}


def test_precedence_held_no_stop_preview_triggers_arbitration_at_boundary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller = object.__new__(JointCoordinationController)
    controller.joint_config = JointCoordinationConfig()
    controller.rule_config = {
        "safety": {"maximum_deceleration": -6.0, "stop_line_buffer": 2.0},
        "timing": {"vehicle_decision_interval": 0.2},
    }
    controller.reservation_approach_vehicle_ids = set()
    controller.joint_commitment_preview_vehicle_ids = {"preview_icv"}
    controller.joint_arrival_precedence_rolling_hold_vehicle_ids = set()
    controller.crossing_commitment_vehicle_ids = set()
    controller.execution_right_vehicle_ids = set()
    controller.crossing_authorized_vehicle_ids = set()
    controller.reservation_entry_right_until = {}
    controller.crossing_commitment_latched_count = 0
    controller.joint_tracking_commitment_latched_count = 0
    controller.joint_tracking_commitment_vehicle_ids = set()
    controller.joint_tracking_commitment_safety_rejection_count = 0
    controller.joint_tracking_commitment_safety_rejected_vehicle_ids = set()
    state = SimpleNamespace(
        vehicle_id="preview_icv",
        vehicle_type="ICV",
        speed=12.0,
        inside_target_junction=False,
        distance_to_stop_line=3.0,
    )
    controller.state_by_vehicle = {state.vehicle_id: state}
    passage = CoordinatedVehiclePassage(
        vehicle_id=state.vehicle_id,
        movement_id="E_S",
        lane_id="-66_2",
        target_stopline_time=10.25,
        target_crossing_speed=12.0,
        earliest_arrival_time=10.2,
        latest_no_stop_arrival_time=10.4,
        requires_stop=False,
        priority=1.0,
        projection_delay_seconds=0.05,
    )
    controller.current_joint_plan = JointCoordinationPlan(
        simulation_time=10.0,
        passages=(passage,),
        rejected_vehicle_ids=(),
        conflict_schedule=(),
        all_hard_constraints_satisfied=True,
        no_stop_vehicle_count=1,
        source="test",
    )
    grant = SimpleNamespace(
        phase_id="reservation_timeline",
        reserved_entry_time=10.25,
        valid_at=lambda _now: True,
    )
    controller.grant_manager = SimpleNamespace(
        active_grant_for=lambda _vehicle_id, _now: grant
    )
    adopted: list[str] = []
    monkeypatch.setattr(
        controller,
        "_joint_tracking_commitment_live_safety_allows",
        lambda **_kwargs: False,
    )
    monkeypatch.setattr(
        controller,
        "_joint_unverified_tracking_native_arbitration_allowed",
        lambda **_kwargs: True,
    )
    monkeypatch.setattr(
        controller,
        "_adopt_joint_unverified_tracking_native_arbitration",
        lambda *, vehicle_id, simulation_time: adopted.append(vehicle_id),
    )

    controller._latch_joint_tracking_commitments(
        10.0,
        libsumo=object(),
        preview_validated_vehicle_ids={state.vehicle_id},
    )

    assert adopted == []
    controller.joint_arrival_precedence_rolling_hold_vehicle_ids.add(state.vehicle_id)
    controller._latch_joint_tracking_commitments(
        10.0,
        libsumo=object(),
        preview_validated_vehicle_ids={state.vehicle_id},
    )

    assert adopted == [state.vehicle_id]
    assert not controller.crossing_commitment_vehicle_ids
    assert controller.joint_tracking_commitment_safety_rejected_vehicle_ids == {
        state.vehicle_id
    }


def test_commitment_preview_stays_latched_when_preview_changes_plan_to_stop() -> None:
    controller = object.__new__(JointCoordinationController)
    controller.joint_config = JointCoordinationConfig(comfortable_deceleration_mps2=2.8)
    controller.rule_config = {
        "coordination": {"joint_commitment_preview_lead_seconds": 0.4},
        "metrics": {"stopped_speed_threshold": 0.1},
        "safety": {"stop_line_buffer": 2.0},
        "timing": {"vehicle_decision_interval": 0.2},
    }
    state = SimpleNamespace(
        vehicle_id="preview_icv",
        vehicle_type="ICV",
        speed=13.29,
        inside_target_junction=False,
        distance_to_stop_line=38.0,
    )
    stop_passage = CoordinatedVehiclePassage(
        vehicle_id=state.vehicle_id,
        movement_id="W_L",
        lane_id="-23_3",
        target_stopline_time=20.0,
        target_crossing_speed=8.0,
        earliest_arrival_time=14.0,
        latest_no_stop_arrival_time=16.0,
        requires_stop=True,
        priority=1.0,
        projection_delay_seconds=6.0,
    )
    controller.current_joint_plan = JointCoordinationPlan(
        simulation_time=11.4,
        passages=(stop_passage,),
        rejected_vehicle_ids=(),
        conflict_schedule=(),
        all_hard_constraints_satisfied=True,
        no_stop_vehicle_count=0,
        source="extended_preview_stop",
    )
    controller.state_by_vehicle = {state.vehicle_id: state}
    controller.reservation_approach_vehicle_ids = set()
    controller.execution_right_vehicle_ids = set()
    controller.crossing_commitment_vehicle_ids = set()
    controller.joint_commitment_preview_vehicle_ids = {state.vehicle_id}
    controller.joint_commitment_preview_ever_vehicle_ids = {state.vehicle_id}
    controller.joint_commitment_preview_vehicle_steps = 0

    controller._refresh_joint_commitment_preview_vehicle_ids()

    assert controller.joint_commitment_preview_vehicle_ids == {state.vehicle_id}
    assert controller.joint_commitment_preview_vehicle_steps == 1

    state.speed = 0.1
    controller._refresh_joint_commitment_preview_vehicle_ids()

    assert not controller.joint_commitment_preview_vehicle_ids


def test_commitment_preview_hdv_occupancy_is_pair_specific() -> None:
    controller = object.__new__(JointCoordinationController)
    controller.rule_config = {
        "integration": {
            "hdv_priority_detection_distance": 60.0,
            "hdv_hard_safety_preview_distance_m": 80.0,
        }
    }
    controller.joint_commitment_preview_vehicle_ids = {"preview_icv"}
    controller.joint_commitment_preview_hdv_vehicle_steps = 0
    controller.joint_commitment_preview_hdv_vehicle_ids = set()
    controller.state_by_vehicle = {
        "far_hdv": SimpleNamespace(
            vehicle_type="HDV",
            inside_target_junction=False,
            distance_to_stop_line=72.0,
        )
    }
    far_hdv = ReservationWindow(
        vehicle_id="far_hdv",
        movement_id="N_S",
        entry_time=5.0,
        exit_time=7.0,
        natural_entry_time=5.0,
        source="sumo_native_hdv",
    )

    def fixed_occupancies(_now, **kwargs):
        if kwargs.get("approaching_hdv_preview_distance_m") == 80.0:
            return [far_hdv]
        return []

    controller._fixed_reservation_occupancies = fixed_occupancies
    requests = [
        _request("preview_icv", "E_S", "-66_2", eta=5.0),
        _request("other_icv", "W_S", "-23_2", eta=5.0),
    ]

    fixed = controller._joint_raw_fixed_occupancies(
        0.0,
        libsumo=None,
        requests=requests,
    )

    assert len(fixed) == 1
    assert fixed[0].vehicle_id == "far_hdv"
    assert fixed[0].nonblocking_vehicle_ids == frozenset({"other_icv"})
    assert controller.joint_commitment_preview_hdv_vehicle_steps == 1


def test_stop_plan_never_latches_as_tracking_commitment() -> None:
    controller = object.__new__(JointCoordinationController)
    controller.joint_config = JointCoordinationConfig()
    controller.rule_config = {
        "safety": {"maximum_deceleration": -6.0},
        "timing": {"vehicle_decision_interval": 0.2},
    }
    controller.reservation_approach_vehicle_ids = {"held"}
    controller.crossing_commitment_vehicle_ids = set()
    controller.execution_right_vehicle_ids = set()
    controller.crossing_authorized_vehicle_ids = set()
    controller.reservation_entry_right_until = {}
    controller.crossing_commitment_latched_count = 0
    controller.joint_tracking_commitment_latched_count = 0
    controller.joint_tracking_commitment_vehicle_ids = set()
    state = SimpleNamespace(
        vehicle_id="held",
        vehicle_type="ICV",
        speed=12.0,
        inside_target_junction=False,
        distance_to_stop_line=3.0,
    )
    controller.state_by_vehicle = {state.vehicle_id: state}
    passage = CoordinatedVehiclePassage(
        vehicle_id=state.vehicle_id,
        movement_id="E_R",
        lane_id="-66_0",
        target_stopline_time=14.0,
        target_crossing_speed=6.0,
        earliest_arrival_time=10.2,
        latest_no_stop_arrival_time=10.4,
        requires_stop=True,
        priority=1.0,
        projection_delay_seconds=3.8,
    )
    controller.current_joint_plan = JointCoordinationPlan(
        simulation_time=10.0,
        passages=(passage,),
        rejected_vehicle_ids=(),
        conflict_schedule=(),
        all_hard_constraints_satisfied=True,
        no_stop_vehicle_count=0,
        source="test",
    )
    grant = SimpleNamespace(
        phase_id="reservation_timeline",
        reserved_entry_time=14.0,
        valid_at=lambda _now: True,
    )
    controller.grant_manager = SimpleNamespace(
        active_grant_for=lambda _vehicle_id, _now: grant
    )

    controller._latch_joint_tracking_commitments(10.0)

    assert not controller.execution_right_vehicle_ids
    assert not controller.crossing_commitment_vehicle_ids
    assert controller.joint_tracking_commitment_latched_count == 0


def test_completed_staging_restart_latches_at_comfortable_braking_boundary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller = object.__new__(JointCoordinationController)
    controller.joint_config = JointCoordinationConfig()
    controller.rule_config = {
        "safety": {"maximum_deceleration": -6.0, "stop_line_buffer": 2.0},
        "timing": {"vehicle_decision_interval": 0.2},
    }
    controller.reservation_approach_vehicle_ids = {"restarted"}
    controller.crossing_commitment_vehicle_ids = set()
    controller.execution_right_vehicle_ids = set()
    controller.crossing_authorized_vehicle_ids = set()
    controller.reservation_entry_right_until = {}
    controller.crossing_commitment_latched_count = 0
    controller.joint_tracking_commitment_latched_count = 0
    controller.joint_tracking_commitment_vehicle_ids = set()
    controller.joint_staged_restart_commitment_latched_count = 0
    controller.joint_staged_restart_commitment_vehicle_ids = set()
    controller.joint_required_stop_completed_vehicle_ids = {"restarted"}
    state = SimpleNamespace(
        vehicle_id="restarted",
        vehicle_type="ICV",
        speed=3.9,
        inside_target_junction=False,
        distance_to_stop_line=1.7,
    )
    controller.state_by_vehicle = {state.vehicle_id: state}
    passage = CoordinatedVehiclePassage(
        vehicle_id=state.vehicle_id,
        movement_id="W_S",
        lane_id="-23_2",
        target_stopline_time=10.28,
        target_crossing_speed=6.0,
        earliest_arrival_time=10.2,
        latest_no_stop_arrival_time=None,
        requires_stop=True,
        priority=1.0,
        projection_delay_seconds=0.08,
    )
    controller.current_joint_plan = JointCoordinationPlan(
        simulation_time=10.0,
        passages=(passage,),
        rejected_vehicle_ids=(),
        conflict_schedule=(),
        all_hard_constraints_satisfied=True,
        no_stop_vehicle_count=0,
        source="test",
    )
    grant = SimpleNamespace(
        phase_id="reservation_timeline",
        reserved_entry_time=10.28,
        valid_at=lambda _now: True,
    )
    controller.grant_manager = SimpleNamespace(
        active_grant_for=lambda _vehicle_id, _now: grant
    )
    monkeypatch.setattr(
        controller,
        "_joint_tracking_commitment_live_safety_allows",
        lambda **_kwargs: True,
    )

    controller._latch_joint_tracking_commitments(10.0, libsumo=object())

    assert controller.execution_right_vehicle_ids == {state.vehicle_id}
    assert controller.crossing_commitment_vehicle_ids == {state.vehicle_id}
    assert controller.crossing_authorized_vehicle_ids == {state.vehicle_id}
    assert controller.joint_tracking_commitment_latched_count == 1
    assert controller.joint_staged_restart_commitment_latched_count == 1
    assert controller.joint_staged_restart_commitment_vehicle_ids == {state.vehicle_id}


def test_continuous_coordination_counts_moving_completed_stop_not_static_wait() -> None:
    controller = object.__new__(JointCoordinationController)
    controller.rule_config = {"metrics": {"stopped_speed_threshold": 0.1}}
    controller.joint_required_stop_completed_vehicle_ids = {"moving", "waiting"}
    controller.joint_staged_restart_commitment_vehicle_ids = set()
    controller.crossing_commitment_vehicle_ids = set()
    controller.state_by_vehicle = {
        "moving": SimpleNamespace(speed=1.0, inside_target_junction=False),
        "waiting": SimpleNamespace(speed=0.0, inside_target_junction=False),
    }
    passages = tuple(
        CoordinatedVehiclePassage(
            vehicle_id=vehicle_id,
            movement_id="E_R",
            lane_id="-66_0",
            target_stopline_time=10.0,
            target_crossing_speed=6.0,
            earliest_arrival_time=10.0,
            latest_no_stop_arrival_time=(10.2 if vehicle_id == "no_stop" else None),
            requires_stop=vehicle_id != "no_stop",
            priority=1.0,
            projection_delay_seconds=0.0,
        )
        for vehicle_id in ("no_stop", "moving", "waiting")
    )
    plan = JointCoordinationPlan(
        simulation_time=9.0,
        passages=passages,
        rejected_vehicle_ids=(),
        conflict_schedule=(),
        all_hard_constraints_satisfied=True,
        no_stop_vehicle_count=1,
        source="test",
    )

    assert controller._joint_continuously_coordinated_vehicle_count(plan) == 2


def test_live_risk_can_only_track_a_later_slot_with_nonaccelerating_command() -> None:
    passage = CoordinatedVehiclePassage(
        vehicle_id="ego",
        movement_id="N_L",
        lane_id="-30_3",
        target_stopline_time=8.0,
        target_crossing_speed=8.0,
        earliest_arrival_time=5.0,
        latest_no_stop_arrival_time=7.0,
        requires_stop=True,
        priority=1.0,
        projection_delay_seconds=3.0,
    )
    plan = JointCoordinationPlan(
        simulation_time=1.0,
        passages=(passage,),
        rejected_vehicle_ids=(),
        conflict_schedule=(),
        all_hard_constraints_satisfied=True,
        no_stop_vehicle_count=0,
        source="test",
    )

    assert risk_mitigating_tracking_contract_satisfied(
        plan,
        vehicle_id="ego",
        simulation_time=1.0,
        control_interval_seconds=0.2,
        current_speed_mps=13.89,
        target_speed_mps=13.29,
        observed_conflict_vehicle_ids=("hdv",),
        hard_occupancy_vehicle_ids={"hdv"},
    )
    assert not risk_mitigating_tracking_contract_satisfied(
        plan,
        vehicle_id="ego",
        simulation_time=1.0,
        control_interval_seconds=0.2,
        current_speed_mps=13.89,
        target_speed_mps=14.0,
        observed_conflict_vehicle_ids=("hdv",),
        hard_occupancy_vehicle_ids={"hdv"},
    )
    assert not risk_mitigating_tracking_contract_satisfied(
        plan,
        vehicle_id="ego",
        simulation_time=1.0,
        control_interval_seconds=0.2,
        current_speed_mps=13.89,
        target_speed_mps=13.29,
        observed_conflict_vehicle_ids=("unmodelled_hdv",),
        hard_occupancy_vehicle_ids={"hdv"},
    )


def test_live_risk_acceleration_requires_a_one_step_comfortable_abort() -> None:
    passage = CoordinatedVehiclePassage(
        vehicle_id="ego",
        movement_id="W_L",
        lane_id="-23_3",
        target_stopline_time=8.0,
        target_crossing_speed=6.0,
        earliest_arrival_time=7.0,
        latest_no_stop_arrival_time=8.5,
        requires_stop=False,
        priority=1.0,
        projection_delay_seconds=0.0,
    )
    plan = JointCoordinationPlan(
        simulation_time=5.0,
        passages=(passage,),
        rejected_vehicle_ids=(),
        conflict_schedule=(),
        all_hard_constraints_satisfied=True,
        no_stop_vehicle_count=1,
        source="test",
    )
    common = {
        "plan": plan,
        "vehicle_id": "ego",
        "simulation_time": 5.0,
        "control_interval_seconds": 0.2,
        "distance_to_stop_line_m": 10.0,
        "current_speed_mps": 2.0,
        "stop_line_buffer_m": 2.0,
        "comfortable_deceleration_mps2": 3.0,
        "hard_occupancy_vehicle_ids": {"hdv"},
    }

    assert abortable_rolling_tracking_contract_satisfied(
        target_speed_mps=2.5,
        observed_conflict_vehicle_ids=("hdv",),
        **common,
    )
    assert not abortable_rolling_tracking_contract_satisfied(
        target_speed_mps=8.0,
        observed_conflict_vehicle_ids=("hdv",),
        **common,
    )
    assert not abortable_rolling_tracking_contract_satisfied(
        target_speed_mps=2.5,
        observed_conflict_vehicle_ids=("unmodelled_hdv",),
        **common,
    )


def test_next_tick_clearance_coast_requires_exact_expiring_occupancy() -> None:
    passage = CoordinatedVehiclePassage(
        vehicle_id="ego",
        movement_id="S_S",
        lane_id="-54_1",
        target_stopline_time=69.145,
        target_crossing_speed=6.8,
        earliest_arrival_time=69.145,
        latest_no_stop_arrival_time=69.7,
        requires_stop=False,
        priority=1.0,
        projection_delay_seconds=2.0,
    )
    plan = JointCoordinationPlan(
        simulation_time=68.4,
        passages=(passage,),
        rejected_vehicle_ids=(),
        conflict_schedule=(),
        all_hard_constraints_satisfied=True,
        no_stop_vehicle_count=1,
        source="test",
    )
    occupancy = ReservationWindow(
        vehicle_id="hdv",
        movement_id="N_L",
        entry_time=68.4,
        exit_time=68.556,
        natural_entry_time=68.4,
        source="sumo_native_hdv",
        lane_id=":82_15_0",
        geometry_lane_id="-30_3",
    )
    common = {
        "plan": plan,
        "vehicle_id": "ego",
        "simulation_time": 68.4,
        "control_interval_seconds": 0.2,
        "distance_to_stop_line_m": 7.705,
        "current_speed_mps": 5.816,
        "requested_target_speed_mps": 6.336,
        "maximum_acceleration_mps2": 2.6,
        "observed_conflict_vehicle_ids": ("hdv",),
    }

    assert next_tick_clearance_coast_contract_satisfied(
        hard_occupancies_by_id={"hdv": occupancy},
        **common,
    )
    assert not next_tick_clearance_coast_contract_satisfied(
        hard_occupancies_by_id={"hdv": replace(occupancy, exit_time=69.0)},
        **common,
    )
    assert not next_tick_clearance_coast_contract_satisfied(
        hard_occupancies_by_id={"hdv": replace(occupancy, geometry_lane_id="")},
        **common,
    )
    assert not next_tick_clearance_coast_contract_satisfied(
        hard_occupancies_by_id={"hdv": occupancy},
        **{**common, "distance_to_stop_line_m": 1.0},
    )
    assert not next_tick_clearance_coast_contract_satisfied(
        hard_occupancies_by_id={"hdv": occupancy},
        **{
            **common,
            "plan": replace(
                plan,
                passages=(replace(passage, target_stopline_time=68.55),),
            ),
        },
    )


def test_verified_clear_terminal_acceleration_requires_measured_empty_release() -> None:
    common = {
        "base_target_speed_mps": 8.077,
        "current_speed_mps": 7.883,
        "speed_limit_mps": 13.89,
        "maximum_acceleration_mps2": 2.6,
        "control_interval_seconds": 0.2,
        "simulation_time": 69.4,
        "reserved_entry_time": 68.6,
        "distance_to_stop_line_m": 0.847,
        "stop_line_buffer_m": 2.0,
        "crossing_authorized": True,
        "safety_allowed": True,
        "immediate_entry_safe": True,
        "exact_junction_foes_available": True,
        "native_priority_open": True,
        "reservation_slot_open": True,
        "observed_conflict_vehicle_ids": (),
        "conflict_profile_active": False,
    }

    target = verified_clear_terminal_acceleration_target_speed(**common)
    assert target == pytest.approx(8.403)
    assert verified_clear_terminal_acceleration_target_speed(
        **{**common, "observed_conflict_vehicle_ids": ("hdv",)}
    ) == pytest.approx(8.077)
    assert verified_clear_terminal_acceleration_target_speed(
        **{**common, "native_priority_open": False}
    ) == pytest.approx(8.077)
    assert verified_clear_terminal_acceleration_target_speed(
        **{**common, "reserved_entry_time": 69.6}
    ) == pytest.approx(8.077)
    assert verified_clear_terminal_acceleration_target_speed(
        **{**common, "distance_to_stop_line_m": 2.1}
    ) == pytest.approx(8.077)
    assert verified_clear_terminal_acceleration_target_speed(
        **{**common, "conflict_profile_active": True}
    ) == pytest.approx(8.077)


def test_legal_hdv_yield_does_not_hide_unsafe_live_tracking_margin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller = object.__new__(JointCoordinationController)
    controller.joint_config = JointCoordinationConfig()
    controller.rule_config = {
        "coordination": {
            "joint_tracking_minimum_hdv_ttc_seconds": 3.0,
            "safe_gap_minimum_hdv_pet_seconds": 2.7,
        },
        "metrics": {"stopped_speed_threshold": 0.1},
        "safety": {"stop_line_buffer": 2.0},
    }
    controller.safety_gate = SimpleNamespace(
        config=SimpleNamespace(minimum_ttc=1.5, minimum_pet=1.5)
    )
    controller.joint_required_stop_staging_buffer_m = 12.0
    controller.joint_required_stop_release_lead_seconds = 0.4
    controller.joint_required_stop_completed_vehicle_ids = set()
    controller.joint_required_stop_completed_at = {}
    controller.joint_required_stop_completion_hold_steps = 0
    controller.joint_required_stop_completion_hold_vehicle_ids = set()
    controller.joint_approaching_hdv_yield_pairs = {("hdv", "icv")}
    controller.current_joint_hard_occupancy_ids = {"hdv"}
    controller.joint_live_risk_tracking_hold_steps = 0
    controller.joint_live_risk_tracking_hold_vehicle_ids = set()
    controller.joint_risk_mitigating_tracking_steps = 0
    controller.joint_risk_mitigating_tracking_vehicle_ids = set()
    controller.joint_abortable_rolling_tracking_steps = 0
    controller.joint_abortable_rolling_tracking_vehicle_ids = set()
    passage = CoordinatedVehiclePassage(
        vehicle_id="icv",
        movement_id="W_S",
        lane_id="-23_2",
        target_stopline_time=5.95,
        target_crossing_speed=8.0,
        earliest_arrival_time=5.9,
        latest_no_stop_arrival_time=6.0,
        requires_stop=False,
        priority=1.0,
        projection_delay_seconds=0.0,
    )
    controller.current_joint_plan = JointCoordinationPlan(
        simulation_time=5.0,
        passages=(passage,),
        rejected_vehicle_ids=(),
        conflict_schedule=(),
        all_hard_constraints_satisfied=True,
        no_stop_vehicle_count=1,
        source="test",
    )
    state = SimpleNamespace(
        vehicle_id="icv",
        speed=4.58,
        distance_to_stop_line=5.56,
        inside_target_junction=False,
    )
    context = SimpleNamespace(
        exact_junction_foes_available=True,
        physical_icv_conflict_vehicle_ids=(),
        physical_hdv_conflict_vehicle_ids=("hdv",),
        ttc=None,
        pet=0.0,
    )
    controller._distance_to_stop_line_for_joint = lambda _state: 5.56
    controller._reservation_target_speed = lambda *_args: 5.1
    monkeypatch.setattr(
        RuleController,
        "_reservation_approach_tracking_allowed",
        lambda _self, **_kwargs: True,
    )

    assert not controller._reservation_approach_tracking_allowed(
        state=state,
        grant=SimpleNamespace(phase_id="reservation_timeline", valid_at=lambda _: True),
        simulation_time=5.0,
        safety=SimpleNamespace(allowed=False, failed_checks=("pet",)),
        slot_open=False,
        context=context,
    )
    assert controller.joint_live_risk_tracking_hold_steps == 1
    assert controller.joint_live_risk_tracking_hold_vehicle_ids == {"icv"}


def test_prevalidated_natural_hdv_clearance_uses_transaction_tracking_pet() -> None:
    controller = object.__new__(JointCoordinationController)
    controller.rule_config = {
        "coordination": {
            "safe_gap_minimum_hdv_pet_seconds": 2.7,
            "joint_hdv_response_handshake_minimum_pet_seconds": 2.0,
        }
    }
    controller.safety_gate = SimpleNamespace(config=SimpleNamespace(minimum_pet=1.5))
    controller.joint_conflict_window_prevalidated_pairs = {("hdv", "icv")}
    controller.joint_arrival_precedence_response_required_pairs = set()

    assert controller._joint_hdv_response_handshake_minimum_pet() == pytest.approx(2.0)
    assert controller._joint_hdv_tracking_minimum_pet(
        vehicle_id="icv", physical_hdv_ids={"hdv"}
    ) == pytest.approx(2.7)

    controller.joint_arrival_precedence_response_required_pairs = {("hdv", "icv")}
    assert controller._joint_hdv_tracking_minimum_pet(
        vehicle_id="icv", physical_hdv_ids={"hdv"}
    ) == pytest.approx(2.7)
    assert controller._joint_hdv_tracking_minimum_pet(
        vehicle_id="icv", physical_hdv_ids={"unseen_hdv"}
    ) == pytest.approx(2.7)


def test_lane_resolved_nonconflict_contract_overrides_only_coarse_spatial_checks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller = object.__new__(JointCoordinationController)
    controller.joint_config = JointCoordinationConfig(control_interval_seconds=0.2)
    state = SimpleNamespace(vehicle_id="icv", simulation_time=5.0)
    other = SimpleNamespace(vehicle_id="hdv", vehicle_type="HDV")
    controller.state_by_vehicle = {"icv": state, "hdv": other}
    controller.joint_lane_resolved_nonconflict_pairs = {("hdv", "icv")}
    monkeypatch.setattr(
        controller,
        "_longitudinal_leader_info",
        lambda _state: (None, None),
    )
    monkeypatch.setattr(
        controller,
        "_joint_lane_resolved_pair_is_nonconflicting",
        lambda **_kwargs: True,
    )
    passage = CoordinatedVehiclePassage(
        vehicle_id="icv",
        movement_id="E_S",
        lane_id="east_straight",
        target_stopline_time=5.8,
        target_crossing_speed=13.0,
        earliest_arrival_time=5.8,
        latest_no_stop_arrival_time=6.2,
        requires_stop=False,
        priority=1.0,
        projection_delay_seconds=0.0,
    )
    controller.current_joint_plan = JointCoordinationPlan(
        simulation_time=5.0,
        passages=(passage,),
        rejected_vehicle_ids=(),
        conflict_schedule=(),
        all_hard_constraints_satisfied=True,
        no_stop_vehicle_count=1,
        source="test",
    )
    request = _request("icv", "E_S", "east_straight", eta=5.8)
    context = SimpleNamespace(
        exact_junction_foes_available=True,
        downstream_available=True,
        conflicting_vehicle_ids=("hdv",),
        hdv_conflict_vehicle_ids=(),
        physical_hdv_conflict_vehicle_ids=("hdv",),
        hdv_precedence_vehicle_ids=(),
        physical_icv_conflict_vehicle_ids=(),
    )
    safety = SimpleNamespace(allowed=False, failed_checks=("ttc", "pet"))

    assert controller._joint_lane_resolved_nonconflict_live_contract_allows(
        state=state,
        request=request,
        context=context,
        safety=safety,
        simulation_time=5.0,
        require_current_plan=True,
    )
    assert controller._joint_startup_live_hard_gate_allows(
        request=request,
        state=state,
        context=context,
        safety=safety,
    )

    safety.failed_checks = ("deceleration", "pet")
    assert not controller._joint_lane_resolved_nonconflict_live_contract_allows(
        state=state,
        request=request,
        context=context,
        safety=safety,
        simulation_time=5.0,
        require_current_plan=True,
    )
    safety.failed_checks = ("pet",)
    context.conflicting_vehicle_ids = ("hdv", "unresolved")
    assert not controller._joint_lane_resolved_nonconflict_live_contract_allows(
        state=state,
        request=request,
        context=context,
        safety=safety,
        simulation_time=5.0,
        require_current_plan=True,
    )


def test_natural_clearance_live_contract_requires_atomic_pair_evidence() -> None:
    controller = object.__new__(JointCoordinationController)
    controller.joint_config = JointCoordinationConfig(control_interval_seconds=0.2)
    controller.state_by_vehicle = {
        "icv": SimpleNamespace(vehicle_id="icv", vehicle_type="ICV"),
        "hdv": SimpleNamespace(vehicle_id="hdv", vehicle_type="HDV"),
    }
    controller.reservation_manager = _live_pair_manager(("N_L", "S_S"))
    controller.safety_gate = SimpleNamespace(config=SimpleNamespace(minimum_pet=1.5))
    controller.rule_config = {"coordination": {"safe_gap_minimum_hdv_pet_seconds": 2.7}}
    controller.joint_conflict_window_prevalidated_pairs = {("hdv", "icv")}
    controller.joint_arrival_precedence_response_required_pairs = set()
    controller.current_joint_hard_occupancies_by_id = {
        "icv": ReservationWindow(
            vehicle_id="icv",
            movement_id="N_L",
            lane_id="north_left",
            entry_time=5.2,
            exit_time=6.0,
            natural_entry_time=5.2,
            occupancy_is_conflict_interval=True,
        ),
        "hdv": ReservationWindow(
            vehicle_id="hdv",
            movement_id="S_S",
            entry_time=9.0,
            exit_time=10.0,
            natural_entry_time=9.0,
            source="sumo_native_hdv",
            nonblocking_vehicle_ids=frozenset({"icv"}),
        ),
    }
    passage = CoordinatedVehiclePassage(
        vehicle_id="icv",
        movement_id="N_L",
        lane_id="north_left",
        target_stopline_time=5.2,
        target_crossing_speed=10.0,
        earliest_arrival_time=5.2,
        latest_no_stop_arrival_time=6.0,
        requires_stop=False,
        priority=1.0,
        projection_delay_seconds=0.0,
    )
    controller.current_joint_plan = JointCoordinationPlan(
        simulation_time=5.0,
        passages=(passage,),
        rejected_vehicle_ids=(),
        conflict_schedule=(),
        all_hard_constraints_satisfied=True,
        no_stop_vehicle_count=1,
        source="test",
    )
    state = SimpleNamespace(vehicle_id="icv")
    request = _request("icv", "N_L", "north_left", eta=5.2)
    context = SimpleNamespace(
        exact_junction_foes_available=True,
        downstream_available=True,
        conflicting_vehicle_ids=("hdv",),
        hdv_conflict_vehicle_ids=(),
        physical_hdv_conflict_vehicle_ids=(),
        hdv_precedence_vehicle_ids=(),
        physical_icv_conflict_vehicle_ids=(),
    )
    safety = SimpleNamespace(allowed=True)

    assert controller._joint_natural_clearance_live_contract_allows(
        state=state,
        request=request,
        context=context,
        safety=safety,
        simulation_time=5.0,
    )
    safe_hdv_window = controller.current_joint_hard_occupancies_by_id["hdv"]
    controller.current_joint_hard_occupancies_by_id["hdv"] = replace(
        safe_hdv_window,
        entry_time=8.298,
        exit_time=9.298,
        natural_entry_time=8.298,
        occupancy_is_conflict_interval=True,
    )
    assert not controller._joint_natural_clearance_live_contract_allows(
        state=state,
        request=request,
        context=context,
        safety=safety,
        simulation_time=5.0,
    )
    controller.current_joint_hard_occupancies_by_id["hdv"] = safe_hdv_window

    controller.joint_arrival_precedence_response_required_pairs = {("hdv", "icv")}
    assert not controller._joint_natural_clearance_live_contract_allows(
        state=state,
        request=request,
        context=context,
        safety=safety,
        simulation_time=5.0,
    )
    controller.joint_arrival_precedence_response_required_pairs = set()
    controller.current_joint_hard_occupancies_by_id["hdv"] = replace(
        controller.current_joint_hard_occupancies_by_id["hdv"],
        nonblocking_vehicle_ids=frozenset(),
    )
    assert not controller._joint_natural_clearance_live_contract_allows(
        state=state,
        request=request,
        context=context,
        safety=safety,
        simulation_time=5.0,
    )


def test_invariant_precedence_commitment_requires_stoppable_hdv_and_hard_ttc(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller = object.__new__(JointCoordinationController)
    controller.joint_config = JointCoordinationConfig(control_interval_seconds=0.2)
    controller.safety_gate = SimpleNamespace(
        config=SimpleNamespace(minimum_ttc=2.5, minimum_pet=1.5)
    )
    controller.reservation_manager = _live_pair_manager(("E_S", "N_L"))
    controller.rule_config = {"coordination": {"safe_gap_minimum_hdv_pet_seconds": 2.7}}
    state = SimpleNamespace(vehicle_id="icv")
    hdv = SimpleNamespace(
        vehicle_id="hdv",
        vehicle_type="HDV",
        inside_target_junction=False,
    )
    controller.state_by_vehicle = {
        "icv": SimpleNamespace(vehicle_id="icv", vehicle_type="ICV"),
        "hdv": hdv,
    }
    controller.joint_conflict_window_prevalidated_pairs = {("hdv", "icv")}
    controller.joint_invariant_native_precedence_pairs = {("hdv", "icv")}
    controller.joint_arrival_precedence_response_required_pairs = set()
    controller.current_joint_hard_occupancies_by_id = {
        "icv": ReservationWindow(
            vehicle_id="icv",
            movement_id="E_S",
            lane_id="-66_2",
            entry_time=5.8,
            exit_time=6.2,
            natural_entry_time=5.8,
            occupancy_is_conflict_interval=True,
        ),
        "hdv": ReservationWindow(
            vehicle_id="hdv",
            movement_id="N_L",
            entry_time=9.0,
            exit_time=10.0,
            natural_entry_time=9.0,
            source="sumo_native_hdv",
            nonblocking_vehicle_ids=frozenset({"icv"}),
            occupancy_is_conflict_interval=True,
        ),
    }
    passage = CoordinatedVehiclePassage(
        vehicle_id="icv",
        movement_id="E_S",
        lane_id="-66_2",
        target_stopline_time=5.8,
        target_crossing_speed=13.0,
        earliest_arrival_time=5.8,
        latest_no_stop_arrival_time=6.2,
        requires_stop=False,
        priority=1.0,
        projection_delay_seconds=0.0,
    )
    controller.current_joint_plan = JointCoordinationPlan(
        simulation_time=5.0,
        passages=(passage,),
        rejected_vehicle_ids=(),
        conflict_schedule=(),
        all_hard_constraints_satisfied=True,
        no_stop_vehicle_count=1,
        source="test",
    )
    controller.joint_invariant_precedence_commitment_count = 0
    controller.joint_invariant_precedence_commitment_vehicle_ids = set()
    controller.joint_invariant_precedence_commitment_pairs = set()
    monkeypatch.setattr(
        controller,
        "_sumo_native_leader_blocked",
        lambda _state: False,
    )
    monkeypatch.setattr(
        controller,
        "_joint_invariant_native_hdv_yield_precedence",
        lambda **_kwargs: True,
    )
    monkeypatch.setattr(
        controller,
        "_joint_hdv_cannot_comfortably_yield",
        lambda *_args, **_kwargs: False,
    )
    request = _request("icv", "E_S", "-66_2", eta=5.8)
    context = SimpleNamespace(
        exact_junction_foes_available=True,
        downstream_available=True,
        conflicting_vehicle_ids=("hdv",),
        hdv_conflict_vehicle_ids=(),
        physical_hdv_conflict_vehicle_ids=("hdv",),
        hdv_precedence_vehicle_ids=(),
        physical_icv_conflict_vehicle_ids=(),
        ttc=3.0,
    )
    safety = SimpleNamespace(allowed=False, failed_checks=("pet",))

    assert controller._joint_invariant_precedence_commitment_live_contract_allows(
        state=state,
        request=request,
        context=context,
        safety=safety,
        simulation_time=5.0,
    )
    assert controller.joint_invariant_precedence_commitment_count == 1
    assert controller.joint_invariant_precedence_commitment_pairs == {("hdv", "icv")}

    controller.joint_invariant_precedence_commitment_pairs.clear()
    context.ttc = 2.4
    assert not controller._joint_invariant_precedence_commitment_live_contract_allows(
        state=state,
        request=request,
        context=context,
        safety=safety,
        simulation_time=5.0,
    )
    context.ttc = 3.0
    monkeypatch.setattr(
        controller,
        "_joint_hdv_cannot_comfortably_yield",
        lambda *_args, **_kwargs: True,
    )
    assert not controller._joint_invariant_precedence_commitment_live_contract_allows(
        state=state,
        request=request,
        context=context,
        safety=safety,
        simulation_time=5.0,
    )

    # SUMO has already committed the topology-required HDV yield.  Preserve
    # the ICV-first order instead of making the ICV wait for a braking HDV.
    hdv.acceleration = -0.8
    assert controller._joint_invariant_precedence_commitment_live_contract_allows(
        state=state,
        request=request,
        context=context,
        safety=safety,
        simulation_time=5.0,
    )

    extra_hdv = SimpleNamespace(
        vehicle_id="extra_hdv",
        vehicle_type="HDV",
        inside_target_junction=False,
        acceleration=-0.8,
    )
    controller.state_by_vehicle[extra_hdv.vehicle_id] = extra_hdv
    context.physical_hdv_conflict_vehicle_ids = ("hdv", "extra_hdv")
    assert not controller._joint_invariant_precedence_commitment_live_contract_allows(
        state=state,
        request=request,
        context=context,
        safety=safety,
        simulation_time=5.0,
    )
    context.physical_hdv_conflict_vehicle_ids = ("hdv",)
    monkeypatch.setattr(
        controller,
        "_sumo_native_leader_blocked",
        lambda _state: True,
    )
    assert not controller._joint_invariant_precedence_commitment_live_contract_allows(
        state=state,
        request=request,
        context=context,
        safety=safety,
        simulation_time=5.0,
    )


def test_committed_invariant_precedence_retime_suppression_is_live_and_pair_scoped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller = object.__new__(JointCoordinationController)
    controller.safety_gate = SimpleNamespace(
        config=SimpleNamespace(minimum_ttc=2.5, minimum_pet=1.5)
    )
    state = SimpleNamespace(vehicle_id="icv")
    hdv = SimpleNamespace(
        vehicle_id="hdv",
        vehicle_type="HDV",
        inside_target_junction=False,
    )
    controller.state_by_vehicle = {"icv": state, "hdv": hdv}
    controller.joint_invariant_precedence_commitment_pairs = {("hdv", "icv")}
    controller.joint_invariant_precedence_retime_suppression_steps = 0
    controller.joint_invariant_precedence_retime_suppression_vehicle_ids = set()
    controller.joint_invariant_precedence_retime_suppression_pairs = set()
    controller._joint_invariant_precedence_retime_suppression_samples = set()
    request = _request("icv", "E_S", "-66_2", eta=5.8)
    occupancy = ReservationWindow(
        vehicle_id="hdv",
        movement_id="N_L",
        lane_id="46#0_3",
        entry_time=7.0,
        exit_time=8.0,
        natural_entry_time=7.0,
        source="sumo_native_hdv",
    )
    context = SimpleNamespace(
        exact_junction_foes_available=True,
        downstream_available=True,
        physical_icv_conflict_vehicle_ids=(),
        ttc=3.0,
    )
    safety = SimpleNamespace(allowed=False, failed_checks=("pet",))
    monkeypatch.setattr(controller, "_safety_context_for", lambda *_a, **_k: context)
    monkeypatch.setattr(
        controller,
        "_immediate_entry_safety_decision",
        lambda **_kwargs: safety,
    )
    monkeypatch.setattr(
        controller,
        "_sumo_native_leader_blocked",
        lambda _state: False,
    )
    monkeypatch.setattr(
        controller,
        "_joint_invariant_native_hdv_yield_precedence",
        lambda **_kwargs: True,
    )
    monkeypatch.setattr(
        controller,
        "_joint_hdv_cannot_comfortably_yield",
        lambda *_args, **_kwargs: False,
    )

    assert controller._joint_live_committed_invariant_precedence_hdv_ids(
        request=request,
        state=state,
        fixed_occupancies=(occupancy,),
        simulation_time=5.0,
        libsumo=object(),
    ) == frozenset({"hdv"})
    assert controller.joint_invariant_precedence_retime_suppression_steps == 1
    assert controller.joint_invariant_precedence_retime_suppression_pairs == {
        ("hdv", "icv")
    }

    context.ttc = 2.4
    assert not controller._joint_live_committed_invariant_precedence_hdv_ids(
        request=request,
        state=state,
        fixed_occupancies=(occupancy,),
        simulation_time=5.2,
        libsumo=object(),
    )
    context.ttc = 3.0
    unrelated = replace(occupancy, vehicle_id="new_hdv")
    assert controller._joint_live_committed_invariant_precedence_hdv_ids(
        request=request,
        state=state,
        fixed_occupancies=(occupancy, unrelated),
        simulation_time=5.4,
        libsumo=object(),
    ) == frozenset({"hdv"})


def test_commitment_preview_aborts_tracking_when_live_hdv_gap_closes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller = object.__new__(JointCoordinationController)
    controller.joint_config = JointCoordinationConfig()
    controller.rule_config = {
        "coordination": {
            "joint_tracking_minimum_hdv_ttc_seconds": 3.0,
            "safe_gap_minimum_hdv_pet_seconds": 2.7,
            "joint_failed_yield_preview_response_grace_seconds": 0.4,
        },
        "metrics": {"stopped_speed_threshold": 0.1},
        "safety": {"stop_line_buffer": 2.0},
    }
    controller.safety_gate = SimpleNamespace(
        config=SimpleNamespace(minimum_ttc=1.5, minimum_pet=1.5)
    )
    controller.joint_required_stop_staging_buffer_m = 12.0
    controller.joint_required_stop_release_lead_seconds = 0.4
    controller.joint_required_stop_completed_vehicle_ids = set()
    controller.joint_required_stop_completed_at = {}
    controller.joint_required_stop_completion_hold_steps = 0
    controller.joint_required_stop_completion_hold_vehicle_ids = set()
    controller.joint_approaching_hdv_yield_pairs = {("hdv", "icv")}
    controller.joint_arrival_precedence_response_required_pairs = {("hdv", "icv")}
    controller.joint_approaching_hdv_response_pairs = set()
    controller.joint_failed_yield_preview_pending_since = {("hdv", "icv"): 4.0}
    controller.joint_failed_yield_preview_grace_hold_steps = 0
    controller.joint_failed_yield_preview_grace_hold_vehicle_ids = set()
    controller.current_joint_hard_occupancy_ids = {"hdv"}
    controller.joint_commitment_preview_vehicle_ids = {"icv"}
    controller.joint_live_risk_tracking_hold_steps = 0
    controller.joint_live_risk_tracking_hold_vehicle_ids = set()
    controller.joint_risk_mitigating_tracking_steps = 0
    controller.joint_risk_mitigating_tracking_vehicle_ids = set()
    controller.joint_abortable_rolling_tracking_steps = 0
    controller.joint_abortable_rolling_tracking_vehicle_ids = set()
    controller.current_joint_plan = JointCoordinationPlan(
        simulation_time=5.0,
        passages=(
            CoordinatedVehiclePassage(
                vehicle_id="icv",
                movement_id="W_S",
                lane_id="-23_2",
                target_stopline_time=6.0,
                target_crossing_speed=8.0,
                earliest_arrival_time=5.9,
                latest_no_stop_arrival_time=6.1,
                requires_stop=False,
                priority=1.0,
                projection_delay_seconds=0.0,
            ),
        ),
        rejected_vehicle_ids=(),
        conflict_schedule=(),
        all_hard_constraints_satisfied=True,
        no_stop_vehicle_count=1,
        source="test",
    )
    state = SimpleNamespace(
        vehicle_id="icv",
        vehicle_type="ICV",
        speed=8.0,
        distance_to_stop_line=32.0,
        inside_target_junction=False,
    )
    context = SimpleNamespace(
        exact_junction_foes_available=True,
        physical_icv_conflict_vehicle_ids=(),
        physical_hdv_conflict_vehicle_ids=("hdv",),
        ttc=None,
        pet=1.0,
    )
    controller._distance_to_stop_line_for_joint = lambda _state: 32.0
    controller._reservation_target_speed = lambda *_args: 7.0
    controller.state_by_vehicle = {
        "icv": state,
        "hdv": SimpleNamespace(vehicle_id="hdv", vehicle_type="HDV"),
    }
    grant = SimpleNamespace(phase_id="reservation_timeline", valid_at=lambda _: True)
    controller.grant_manager = SimpleNamespace(
        active_grant_for=lambda vehicle_id, _now: grant if vehicle_id == "icv" else None
    )
    controller._grant_is_physically_displaceable = lambda *_args, **_kwargs: True
    revocations: list[tuple[object, str, float]] = []
    controller._revoke_grant_for_atomic_replan = (
        lambda candidate, *, reason, simulation_time: revocations.append(
            (candidate, reason, simulation_time)
        )
    )
    monkeypatch.setattr(
        RuleController,
        "_reservation_approach_tracking_allowed",
        lambda _self, **_kwargs: True,
    )

    assert not controller._reservation_approach_tracking_allowed(
        state=state,
        grant=grant,
        simulation_time=5.0,
        safety=SimpleNamespace(allowed=False, failed_checks=("pet",)),
        slot_open=False,
        context=context,
    )
    assert controller.joint_live_risk_tracking_hold_steps == 1
    assert controller.joint_live_risk_tracking_hold_vehicle_ids == {"icv"}
    assert controller.joint_risk_mitigating_tracking_steps == 0
    assert controller.joint_abortable_rolling_tracking_steps == 0
    assert controller.joint_failed_yield_preview_pairs == {("hdv", "icv")}
    assert controller.joint_failed_yield_preview_abort_count == 1
    assert controller.joint_failed_yield_preview_abort_vehicle_ids == {"icv"}
    assert controller.joint_failed_yield_service_priority_vehicle_ids == {"icv"}
    assert revocations == [(grant, JOINT_FAILED_YIELD_PREVIEW_REPLAN_REASON, 5.0)]


def test_failed_yield_preview_grace_spans_two_control_ticks() -> None:
    controller = object.__new__(JointCoordinationController)
    controller.joint_config = JointCoordinationConfig(control_interval_seconds=0.2)
    controller.rule_config = {
        "coordination": {
            "joint_failed_yield_preview_response_grace_seconds": 0.4,
        }
    }
    controller.joint_failed_yield_preview_pending_since = {}

    assert controller._joint_failed_yield_preview_grace_active(
        vehicle_id="icv",
        unresponsive_hdv_ids=frozenset({"hdv"}),
        simulation_time=5.0,
    )
    assert controller._joint_failed_yield_preview_grace_active(
        vehicle_id="icv",
        unresponsive_hdv_ids=frozenset({"hdv"}),
        simulation_time=5.2,
    )
    assert not controller._joint_failed_yield_preview_grace_active(
        vehicle_id="icv",
        unresponsive_hdv_ids=frozenset({"hdv"}),
        simulation_time=5.4,
    )
    assert not controller._joint_failed_yield_preview_grace_active(
        vehicle_id="icv",
        unresponsive_hdv_ids=frozenset(),
        simulation_time=5.6,
    )
    assert controller.joint_failed_yield_preview_pending_since == {}


def test_uncontrolled_hdv_is_a_fixed_occupancy_not_an_action_target() -> None:
    projector = _projector()
    request = _request("icv", "N_L", "-30_3", eta=5.0)
    hdv = ReservationWindow(
        vehicle_id="hdv",
        movement_id="E_L",
        entry_time=5.0,
        exit_time=11.5,
        natural_entry_time=5.0,
        source="sumo_native_hdv",
        lane_id="-66_3",
        occupancy_is_conflict_interval=True,
    )

    plan = projector.project(
        teacher_joint_action((request,), simulation_time=0.0),
        requests=(request,),
        fixed_occupancies=(hdv,),
    )

    passage = plan.passage_for("icv")
    assert passage is not None
    assert passage.target_stopline_time > 5.0
    assert all(
        intent.vehicle_id != "hdv"
        for intent in teacher_joint_action((request,), simulation_time=0.0).intents
    )


def test_pair_specific_yielding_hdv_does_not_block_only_named_icv() -> None:
    projector = _projector()
    major = _request("major", "E_S", "-66_1", eta=5.0)
    minor = _request("minor", "N_S", "-30_1", eta=5.0)
    hdv = ReservationWindow(
        vehicle_id="yielding_hdv",
        movement_id="W_L",
        entry_time=5.0,
        exit_time=11.5,
        natural_entry_time=5.0,
        source="sumo_native_hdv",
        occupancy_is_conflict_interval=True,
        nonblocking_vehicle_ids=frozenset({"major"}),
    )

    plan = projector.project(
        teacher_joint_action((major, minor), simulation_time=0.0),
        requests=(major, minor),
        fixed_occupancies=(hdv,),
    )

    major_passage = plan.passage_for("major")
    minor_passage = plan.passage_for("minor")
    assert major_passage is not None and minor_passage is not None
    assert major_passage.target_stopline_time == pytest.approx(5.0)
    assert minor_passage.target_stopline_time > 5.0


def test_stopped_internal_hdv_rejects_non_batch_conflict_until_it_clears() -> None:
    projector = _projector()
    released = _request("released", "E_S", "-66_1", eta=5.0)
    later = _request("later", "N_S", "-30_1", eta=5.0)
    hdv = ReservationWindow(
        vehicle_id="yielding_hdv",
        movement_id="W_L",
        entry_time=5.0,
        exit_time=11.5,
        natural_entry_time=5.0,
        source="sumo_native_hdv",
        occupancy_is_conflict_interval=True,
        nonblocking_vehicle_ids=frozenset({"released"}),
        blocks_until_vehicle_clears=True,
    )

    plan = projector.project(
        teacher_joint_action((released, later), simulation_time=0.0),
        requests=(released, later),
        fixed_occupancies=(hdv,),
    )

    assert plan.passage_for("released") is not None
    assert plan.passage_for("later") is None
    assert plan.rejected_vehicle_ids == ("later",)


def test_service_debt_blocks_later_conflicting_commitment_but_not_legal_priority() -> (
    None
):
    controller = object.__new__(JointCoordinationController)
    controller.joint_config = JointCoordinationConfig()
    controller.reservation_manager = _projector().reservation_manager
    controller.execution_right_vehicle_ids = set()
    controller.crossing_commitment_vehicle_ids = set()
    controller.crossing_authorized_vehicle_ids = set()
    controller.reservation_entry_right_until = {}
    controller.joint_native_fallback_vehicle_ids = set()
    controller.joint_failed_yield_service_priority_vehicle_ids = set()
    early = replace(
        _request(
            "early_north_left",
            "N_L",
            "-30_3",
            eta=40.0,
            distance=0.2,
            request_time=0.0,
            waiting_time=30.0,
        ),
        speed=0.0,
    )
    later = replace(
        _request(
            "later_east_left",
            "E_L",
            "-66_3",
            eta=41.0,
            distance=6.5,
            request_time=10.0,
            waiting_time=14.0,
        ),
        speed=0.0,
    )
    passages = tuple(
        CoordinatedVehiclePassage(
            vehicle_id=request.vehicle_id,
            movement_id=request.movement_id,
            lane_id=request.lane_id,
            target_stopline_time=40.0 + index,
            target_crossing_speed=6.0,
            earliest_arrival_time=40.0 + index,
            latest_no_stop_arrival_time=None,
            requires_stop=True,
            priority=0.5,
            projection_delay_seconds=0.0,
        )
        for index, request in enumerate((early, later))
    )
    plan = JointCoordinationPlan(
        simulation_time=40.0,
        passages=passages,
        rejected_vehicle_ids=(),
        conflict_schedule=(),
        all_hard_constraints_satisfied=True,
        no_stop_vehicle_count=0,
        source="service_debt_test",
    )

    barriers = controller._joint_service_debt_predecessors(
        plan=plan,
        requests=(early, later),
        simulation_time=40.0,
    )
    statutory_override = controller._joint_service_debt_predecessors(
        plan=plan,
        requests=(early, later),
        simulation_time=40.0,
        statutory_precedence_pairs=frozenset({(later.vehicle_id, early.vehicle_id)}),
    )

    assert barriers == {later.vehicle_id: frozenset({early.vehicle_id})}
    assert statutory_override == {}


def test_service_debt_holds_only_at_the_next_tick_rollback_boundary() -> None:
    controller = object.__new__(JointCoordinationController)
    controller.joint_config = JointCoordinationConfig()
    controller.rule_config = {
        "metrics": {"stopped_speed_threshold": 0.1},
        "safety": {"stop_line_buffer": 2.0},
        "timing": {"vehicle_decision_interval": 0.2},
    }
    controller.joint_required_stop_staging_buffer_m = 12.0
    controller.current_joint_service_debt_predecessors_by_vehicle = {
        "later": frozenset({"early"})
    }
    controller.execution_right_vehicle_ids = set()
    controller.crossing_commitment_vehicle_ids = set()
    controller.crossing_authorized_vehicle_ids = set()
    controller.joint_native_fallback_vehicle_ids = set()
    controller.state_by_vehicle = {
        "early": SimpleNamespace(inside_target_junction=False)
    }
    far = SimpleNamespace(
        vehicle_id="later",
        speed=8.0,
        distance_to_stop_line=50.0,
    )
    rollback_boundary = SimpleNamespace(
        vehicle_id="later",
        speed=8.0,
        distance_to_stop_line=12.0,
    )

    assert not controller._joint_service_debt_rollback_hold_required(far)
    assert controller._joint_service_debt_rollback_hold_required(rollback_boundary)


def test_staged_hdv_follower_schedule_contract_is_complete_and_pet_safe() -> None:
    passage = CoordinatedVehiclePassage(
        vehicle_id="icv",
        movement_id="S_S",
        lane_id="south_straight",
        target_stopline_time=12.0,
        target_crossing_speed=6.0,
        earliest_arrival_time=10.0,
        latest_no_stop_arrival_time=None,
        requires_stop=True,
        priority=1.0,
        projection_delay_seconds=2.0,
    )
    safe_plan = JointCoordinationPlan(
        simulation_time=8.0,
        passages=(passage,),
        rejected_vehicle_ids=(),
        conflict_schedule=(
            PairwiseConflictSchedule(
                first_vehicle_id="hdv",
                second_vehicle_id="icv",
                first_interval=(8.0, 9.0),
                second_interval=(11.7, 12.7),
                pet_seconds=2.7,
            ),
        ),
        all_hard_constraints_satisfied=True,
        no_stop_vehicle_count=0,
        source="staged_contract_test",
    )

    assert staged_hdv_follower_schedule_contract_satisfied(
        safe_plan,
        vehicle_id="icv",
        observed_hdv_ids={"hdv"},
        hard_occupancy_vehicle_ids={"hdv"},
        minimum_pet_seconds=2.7,
    )
    assert not staged_hdv_follower_schedule_contract_satisfied(
        safe_plan,
        vehicle_id="icv",
        observed_hdv_ids={"hdv", "new_hdv"},
        hard_occupancy_vehicle_ids={"hdv"},
        minimum_pet_seconds=2.7,
    )
    unsafe_plan = replace(
        safe_plan,
        conflict_schedule=(
            replace(
                safe_plan.conflict_schedule[0],
                second_interval=(11.69, 12.69),
                pet_seconds=2.69,
            ),
        ),
    )
    assert not staged_hdv_follower_schedule_contract_satisfied(
        unsafe_plan,
        vehicle_id="icv",
        observed_hdv_ids={"hdv"},
        hard_occupancy_vehicle_ids={"hdv"},
        minimum_pet_seconds=2.7,
    )


def test_rolling_staged_prepare_requires_synchronized_grant_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller, state, request, context, safety = _staged_follower_controller()
    controller.v26_residual_control_enabled = True
    controller.joint_required_stop_completed_vehicle_ids = {"icv"}
    controller.joint_required_stop_completed_at = {"icv": 4.6}
    context.native_priority_open = True
    grant = SimpleNamespace(reserved_entry_time=5.6)
    controller.grant_manager = SimpleNamespace(
        active_grant_for=lambda _vehicle_id, _now: grant
    )
    monkeypatch.setattr(
        controller,
        "_safety_context_for",
        lambda *_args, **_kwargs: context,
    )
    monkeypatch.setattr(
        controller,
        "_immediate_entry_safety_decision",
        lambda **_kwargs: safety,
    )
    monkeypatch.setattr(
        controller,
        "_longitudinal_leader_info",
        lambda _state: (None, None),
    )

    assert not controller._joint_staged_hdv_follower_prepare_hdv_ids(
        state=state,
        request=request,
        simulation_time=5.0,
        libsumo=object(),
    )

    near_passage = controller.current_joint_plan.passage_for("icv")
    assert near_passage is not None
    controller.current_joint_plan = replace(
        controller.current_joint_plan,
        passages=(replace(near_passage, target_stopline_time=11.0),),
    )
    grant.reserved_entry_time = 11.0
    assert not controller._joint_staged_hdv_follower_prepare_hdv_ids(
        state=state,
        request=request,
        simulation_time=5.0,
        libsumo=object(),
    )

    startup_delay = startup_line_crossing_delay_seconds(
        distance_to_stop_line_m=state.distance_to_stop_line,
        speed_mps=state.speed,
        acceleration_mps2=controller.joint_config.maximum_acceleration_mps2,
    )
    prepare_target = (
        5.0 + startup_delay + 0.4 + controller.joint_config.control_interval_seconds
    )
    prepare_passage = replace(
        near_passage,
        target_stopline_time=prepare_target,
    )
    controller.current_joint_plan = replace(
        controller.current_joint_plan,
        passages=(prepare_passage,),
    )
    grant.reserved_entry_time = prepare_target
    assert required_stop_staging_hold_required(
        prepare_passage,
        simulation_time=5.0,
        distance_to_stop_line_m=state.distance_to_stop_line,
        speed_mps=state.speed,
        acceleration_mps2=controller.joint_config.maximum_acceleration_mps2,
        release_lead_seconds=0.4,
    )
    assert controller._joint_staged_hdv_follower_prepare_hdv_ids(
        state=state,
        request=request,
        simulation_time=5.0,
        libsumo=object(),
    ) == frozenset({"hdv"})


def test_staged_hdv_follower_live_contract_revalidates_every_hard_condition(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller, state, request, context, safety = _staged_follower_controller()
    leader_id: list[str | None] = [None]
    monkeypatch.setattr(
        controller,
        "_longitudinal_leader_info",
        lambda _state: (leader_id[0], None),
    )

    assert controller._joint_staged_hdv_follower_live_contract_allows(
        state=state,
        request=request,
        context=context,
        safety=safety,
        simulation_time=5.0,
    )
    assert controller.joint_staged_hdv_follower_live_hdv_ids_by_vehicle == {
        "icv": frozenset({"hdv"})
    }

    context.ttc = 1.49
    assert not controller._joint_staged_hdv_follower_live_contract_allows(
        state=state,
        request=request,
        context=context,
        safety=safety,
        simulation_time=5.0,
    )
    context.ttc = 3.0
    context.physical_icv_conflict_vehicle_ids = ("other_icv",)
    controller.state_by_vehicle["other_icv"] = SimpleNamespace(
        vehicle_id="other_icv", vehicle_type="ICV"
    )
    assert not controller._joint_staged_hdv_follower_live_contract_allows(
        state=state,
        request=request,
        context=context,
        safety=safety,
        simulation_time=5.0,
    )
    context.physical_icv_conflict_vehicle_ids = ()
    leader_id[0] = "leader"
    assert not controller._joint_staged_hdv_follower_live_contract_allows(
        state=state,
        request=request,
        context=context,
        safety=safety,
        simulation_time=5.0,
    )
    leader_id[0] = None
    context.downstream_available = False
    assert not controller._joint_staged_hdv_follower_live_contract_allows(
        state=state,
        request=request,
        context=context,
        safety=safety,
        simulation_time=5.0,
    )
    context.downstream_available = True
    controller.emergency_vehicle_ids.add("hdv")
    assert not controller._joint_staged_hdv_follower_live_contract_allows(
        state=state,
        request=request,
        context=context,
        safety=safety,
        simulation_time=5.0,
    )


def test_staged_hdv_follower_accepts_only_pet_safe_later_hdv(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller, state, request, context, safety = _staged_follower_controller()
    monkeypatch.setattr(
        controller,
        "_longitudinal_leader_info",
        lambda _state: (None, None),
    )
    later = SimpleNamespace(vehicle_id="later_hdv", vehicle_type="HDV")
    controller.state_by_vehicle[later.vehicle_id] = later
    controller.current_joint_hard_occupancies_by_id[later.vehicle_id] = (
        ReservationWindow(
            vehicle_id=later.vehicle_id,
            movement_id="E_S",
            lane_id="east_straight",
            entry_time=1.5,
            exit_time=2.0,
            natural_entry_time=1.5,
            source="sumo_native_hdv",
            occupancy_is_conflict_interval=True,
        )
    )
    context.conflicting_vehicle_ids = ("hdv", later.vehicle_id)
    context.hdv_conflict_vehicle_ids = ("hdv", later.vehicle_id)
    context.physical_hdv_conflict_vehicle_ids = ("hdv", later.vehicle_id)

    assert controller._joint_staged_hdv_follower_live_contract_allows(
        state=state,
        request=request,
        context=context,
        safety=safety,
        simulation_time=5.0,
    )
    assert (
        controller.joint_staged_hdv_follower_contract_plan_by_vehicle["icv"]
        is controller.current_joint_plan
    )

    controller.reservation_manager.windows_have_safe_pet = (
        lambda _candidate, blocker, minimum_pet: blocker.vehicle_id != later.vehicle_id
    )
    assert not controller._joint_staged_hdv_follower_live_contract_allows(
        state=state,
        request=request,
        context=context,
        safety=safety,
        simulation_time=5.2,
    )
    controller.current_joint_hard_occupancies_by_id.pop(later.vehicle_id)
    assert not controller._joint_staged_hdv_follower_live_contract_allows(
        state=state,
        request=request,
        context=context,
        safety=safety,
        simulation_time=5.2,
    )


def test_staged_hdv_follower_priority_override_requires_same_tick_validation() -> None:
    controller, state, request, context, safety = _staged_follower_controller()
    controller.crossing_commitment_vehicle_ids = {"icv"}
    controller.joint_exact_hdv_first_gap_contract_hdv_ids_by_vehicle = {}
    controller.joint_exact_hdv_first_gap_contract_until_by_vehicle = {}
    controller.joint_conflict_speed_profiles = {}
    controller.joint_conflict_profile_commitment_vehicle_ids = set()
    controller.junction_priority_override_suppressed_step_count = 0
    controller.junction_priority_override_suppressed_vehicle_ids = set()
    controller._longitudinal_leader_info = lambda _state: (None, None)

    assert controller._joint_staged_hdv_follower_live_contract_allows(
        state=state,
        request=request,
        context=context,
        safety=safety,
        simulation_time=5.0,
    )
    assert controller._controlled_priority_override_allowed(
        state,
        crossing_authorized=True,
        physical_icv_conflict_vehicle_ids=(),
        physical_hdv_conflict_vehicle_ids=("hdv",),
    )
    assert not controller._controlled_priority_override_allowed(
        state,
        crossing_authorized=True,
        physical_icv_conflict_vehicle_ids=("other_icv",),
        physical_hdv_conflict_vehicle_ids=("hdv",),
    )
    assert not controller._controlled_priority_override_allowed(
        state,
        crossing_authorized=True,
        physical_icv_conflict_vehicle_ids=(),
        physical_hdv_conflict_vehicle_ids=("new_hdv",),
    )
    state.simulation_time = 5.2
    assert not controller._controlled_priority_override_allowed(
        state,
        crossing_authorized=True,
        physical_icv_conflict_vehicle_ids=(),
        physical_hdv_conflict_vehicle_ids=("hdv",),
    )


def test_prepared_staged_hdv_follower_uses_frozen_plan_on_next_tick(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller, state, request, _context, _safety = _staged_follower_controller()
    frozen_plan = controller.current_joint_plan
    frozen_passage = frozen_plan.passage_for("icv")
    assert frozen_passage is not None
    controller.current_joint_plan = replace(
        frozen_plan,
        passages=(replace(frozen_passage, target_stopline_time=15.0),),
    )
    controller.joint_staged_hdv_follower_prepared_vehicle_ids = {"icv"}
    controller.reservation_approach_vehicle_ids = set()
    controller.joint_commitment_preview_vehicle_ids = set()
    controller.joint_required_stop_completed_vehicle_ids = {"icv"}
    controller.v26_residual_control_enabled = True
    controller.joint_required_stop_release_lead_seconds = 0.6
    controller.execution_right_vehicle_ids = set()
    controller.crossing_commitment_vehicle_ids = set()
    controller.crossing_authorized_vehicle_ids = set()
    controller.reservation_entry_right_until = {}
    controller.crossing_commitment_latched_count = 0
    controller.joint_tracking_commitment_latched_count = 0
    controller.joint_tracking_commitment_vehicle_ids = set()
    controller.joint_staged_restart_commitment_latched_count = 0
    controller.joint_staged_restart_commitment_vehicle_ids = set()
    controller.joint_staged_hdv_follower_commit_count = 0
    controller.joint_staged_hdv_follower_commit_vehicle_ids = set()
    controller.joint_service_debt_commitment_block_steps = 0
    controller.joint_service_debt_commitment_block_vehicle_ids = set()
    controller.request_manager = SimpleNamespace(get=lambda _vehicle_id: request)
    grant = SimpleNamespace(
        phase_id="reservation_timeline",
        reserved_entry_time=frozen_passage.target_stopline_time,
        valid_at=lambda _now: True,
    )
    controller.grant_manager = SimpleNamespace(
        active_grant_for=lambda _vehicle_id, _now: grant
    )
    monkeypatch.setattr(
        controller, "_joint_service_debt_barrier_active", lambda _vehicle_id: False
    )
    monkeypatch.setattr(
        controller,
        "_joint_tracking_commitment_live_safety_allows",
        lambda **_kwargs: True,
    )

    controller._latch_joint_tracking_commitments(5.0, libsumo=object())

    assert controller.execution_right_vehicle_ids == {"icv"}
    assert controller.crossing_commitment_vehicle_ids == {"icv"}
    assert controller.joint_staged_hdv_follower_commit_count == 1


def test_omitted_active_grant_is_prepared_before_actor_reprojection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller, state, request, context, safety = _staged_follower_controller()
    controller.current_joint_plan = replace(
        controller.current_joint_plan,
        passages=(),
        conflict_schedule=(),
    )
    controller.v26_residual_control_enabled = True
    controller.joint_required_stop_staging_buffer_m = 2.0
    controller.joint_required_stop_completed_vehicle_ids = {"icv"}
    controller.joint_required_stop_completed_at = {"icv": 4.6}
    controller.joint_staged_hdv_follower_prepared_vehicle_ids = set()
    controller.joint_staged_hdv_follower_contract_plan_by_vehicle = {}
    controller.joint_staged_hdv_follower_contract_hdv_ids_by_vehicle = {}
    controller.joint_staged_hdv_follower_contract_until_by_vehicle = {}
    controller.joint_staged_hdv_follower_prepare_count = 0
    controller.joint_staged_hdv_follower_prepare_vehicle_ids = set()
    controller.joint_staged_hdv_follower_prepare_events = []
    controller.execution_right_vehicle_ids = set()
    controller.crossing_commitment_vehicle_ids = set()
    controller.crossing_authorized_vehicle_ids = set()
    controller.sumo_native_arbitration_vehicle_ids = set()
    controller.joint_native_fallback_vehicle_ids = set()
    controller.reservation_entry_right_until = {}
    context.native_priority_open = True
    grant = SimpleNamespace(
        phase_id="reservation_timeline",
        movement_id="S_S",
        reserved_entry_time=5.28,
        reserved_exit_time=7.08,
        reserved_lane_id="south_straight",
        predicted_entry_speed_mps=6.0,
        predicted_entry_delay_seconds=0.0,
        conflict_profile_speed_cap_mps=None,
    )
    controller.request_manager = SimpleNamespace(get=lambda _vehicle_id: request)
    controller.grant_manager = SimpleNamespace(
        active_grant_for=lambda _vehicle_id, _now: grant
    )
    controller.reservation_manager.config = replace(
        controller.reservation_manager.config,
        validity_grace_seconds=3.0,
    )
    controller.reservation_manager.movements_conflict = lambda _left, _right: True
    controller.reservation_manager.pair_conflict_intervals = (
        lambda _candidate, _blocker: (((4.7, 5.7), (1.0, 2.0)),)
    )
    monkeypatch.setattr(
        controller,
        "_safety_context_for",
        lambda *_args, **_kwargs: context,
    )
    monkeypatch.setattr(
        controller,
        "_immediate_entry_safety_decision",
        lambda **_kwargs: safety,
    )
    monkeypatch.setattr(
        controller,
        "_longitudinal_leader_info",
        lambda _state: (None, None),
    )

    candidates = controller._joint_preprojection_staged_follower_requests(
        (),
        simulation_time=5.0,
    )
    prepared = controller._prepare_joint_staged_followers_before_projection(
        candidate_requests=candidates,
        fixed_occupancies=tuple(
            controller.current_joint_hard_occupancies_by_id.values()
        ),
        simulation_time=5.0,
        libsumo=object(),
    )

    assert [candidate.vehicle_id for candidate in candidates] == ["icv"]
    assert prepared
    assert controller.joint_staged_hdv_follower_prepared_vehicle_ids == {"icv"}
    frozen = controller.joint_staged_hdv_follower_contract_plan_by_vehicle["icv"]
    frozen_passage = frozen.passage_for("icv")
    assert frozen_passage is not None
    assert frozen_passage.target_stopline_time == pytest.approx(5.28)
    assert frozen.source == "joint_staged_follower_preprojection_prepare"
    assert controller.joint_staged_hdv_follower_prepare_events == [
        {
            "simulation_time": 5.0,
            "vehicle_id": "icv",
            "reason": "preprojection_active_grant_omitted_from_actor",
            "target_stopline_time": 5.28,
            "hdv_vehicle_ids": ["hdv"],
            "plan_source": "joint_staged_follower_preprojection_prepare",
        }
    ]

    locked = controller._locked_joint_occupancies(5.0)
    assert [window.vehicle_id for window in locked] == ["icv"]
    assert locked[0].entry_time == pytest.approx(5.28)

    controller._refresh_joint_required_stop_completions(5.2)
    assert controller.joint_required_stop_completed_vehicle_ids == {"icv"}


def test_omitted_active_grant_waits_for_rolling_target_synchronization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller, state, request, context, safety = _staged_follower_controller()
    passage = controller.current_joint_plan.passage_for("icv")
    assert passage is not None
    controller.current_joint_plan = replace(
        controller.current_joint_plan,
        passages=(replace(passage, target_stopline_time=5.8),),
    )
    controller.joint_staged_hdv_follower_prepared_vehicle_ids = set()
    controller.joint_staged_hdv_follower_contract_plan_by_vehicle = {}
    controller.joint_staged_hdv_follower_contract_hdv_ids_by_vehicle = {}
    controller.joint_staged_hdv_follower_contract_until_by_vehicle = {}
    controller.joint_staged_hdv_follower_prepare_count = 0
    controller.joint_staged_hdv_follower_prepare_vehicle_ids = set()
    controller.joint_staged_hdv_follower_prepare_events = []
    grant = SimpleNamespace(
        movement_id="S_S",
        reserved_entry_time=5.28,
        reserved_exit_time=7.08,
        reserved_lane_id="south_straight",
        predicted_entry_speed_mps=6.0,
        predicted_entry_delay_seconds=0.0,
        conflict_profile_speed_cap_mps=None,
    )
    controller.grant_manager = SimpleNamespace(
        active_grant_for=lambda _vehicle_id, _now: grant
    )
    monkeypatch.setattr(
        controller,
        "_safety_context_for",
        lambda *_args, **_kwargs: context,
    )
    monkeypatch.setattr(
        controller,
        "_immediate_entry_safety_decision",
        lambda **_kwargs: safety,
    )

    prepared = controller._prepare_joint_staged_followers_before_projection(
        candidate_requests=(request,),
        fixed_occupancies=(),
        simulation_time=5.0,
        libsumo=object(),
    )

    assert not prepared
    assert not controller.joint_staged_hdv_follower_prepared_vehicle_ids
    assert not controller.joint_staged_hdv_follower_prepare_events


def _staged_follower_controller() -> tuple[
    JointCoordinationController,
    SimpleNamespace,
    ICVRequest,
    SimpleNamespace,
    SimpleNamespace,
]:
    controller = object.__new__(JointCoordinationController)
    controller.rule_config = {
        "coordination": {"joint_staged_hdv_follower_minimum_pet_seconds": 2.7},
        "safety": {"maximum_deceleration": -4.5, "stop_line_buffer": 2.0},
        "timing": {"vehicle_decision_interval": 0.2},
    }
    controller.joint_config = JointCoordinationConfig(
        control_interval_seconds=0.2,
        minimum_hdv_conflict_profile_pet_seconds=2.7,
    )
    controller.safety_gate = SimpleNamespace(
        config=SimpleNamespace(minimum_ttc=1.5, minimum_pet=1.5)
    )
    controller.reservation_manager = _live_pair_manager(("S_S", "E_S"))
    state = SimpleNamespace(
        vehicle_id="icv",
        vehicle_type="ICV",
        simulation_time=5.0,
        inside_target_junction=False,
        speed=0.0,
        distance_to_stop_line=2.0,
    )
    hdv = SimpleNamespace(vehicle_id="hdv", vehicle_type="HDV")
    controller.state_by_vehicle = {"icv": state, "hdv": hdv}
    passage = CoordinatedVehiclePassage(
        vehicle_id="icv",
        movement_id="S_S",
        lane_id="south_straight",
        target_stopline_time=5.28,
        target_crossing_speed=6.0,
        earliest_arrival_time=5.0,
        latest_no_stop_arrival_time=None,
        requires_stop=True,
        priority=1.0,
        projection_delay_seconds=0.28,
    )
    plan = JointCoordinationPlan(
        simulation_time=5.0,
        passages=(passage,),
        rejected_vehicle_ids=(),
        conflict_schedule=(
            PairwiseConflictSchedule(
                first_vehicle_id="hdv",
                second_vehicle_id="icv",
                first_interval=(1.0, 2.0),
                second_interval=(4.7, 5.7),
                pet_seconds=2.7,
            ),
        ),
        all_hard_constraints_satisfied=True,
        no_stop_vehicle_count=0,
        source="staged_follower_test",
    )
    controller.current_joint_plan = plan
    controller.joint_staged_hdv_follower_contract_plan_by_vehicle = {"icv": plan}
    controller.joint_staged_hdv_follower_contract_hdv_ids_by_vehicle = {
        "icv": frozenset({"hdv"})
    }
    controller.joint_staged_hdv_follower_contract_until_by_vehicle = {"icv": 20.0}
    controller.joint_staged_hdv_follower_live_hdv_ids_by_vehicle = {}
    controller.joint_staged_hdv_follower_live_validation_time_by_vehicle = {}
    controller.current_joint_hard_occupancies_by_id = {
        "icv": ReservationWindow(
            vehicle_id="icv",
            movement_id="S_S",
            lane_id="south_straight",
            entry_time=4.7,
            exit_time=5.7,
            natural_entry_time=4.7,
            occupancy_is_conflict_interval=True,
        ),
        "hdv": ReservationWindow(
            vehicle_id="hdv",
            movement_id="E_S",
            lane_id="east_straight",
            entry_time=1.0,
            exit_time=2.0,
            natural_entry_time=1.0,
            source="sumo_native_hdv",
            occupancy_is_conflict_interval=True,
        ),
    }
    controller.joint_lane_resolved_nonconflict_pairs = set()
    controller.joint_cleared_internal_pair_nonblocking_pairs = set()
    controller.joint_longitudinal_follower_nonblocking_pairs = set()
    controller.emergency_vehicle_ids = set()
    request = _request("icv", "S_S", "south_straight", eta=5.28, distance=2.0)
    context = SimpleNamespace(
        exact_junction_foes_available=True,
        downstream_available=True,
        conflicting_vehicle_ids=("hdv",),
        hdv_conflict_vehicle_ids=("hdv",),
        physical_hdv_conflict_vehicle_ids=("hdv",),
        hdv_precedence_vehicle_ids=("hdv",),
        physical_icv_conflict_vehicle_ids=(),
        ttc=3.0,
    )
    safety = SimpleNamespace(
        allowed=False,
        failed_checks=("hdv_precedence", "pet"),
    )
    return controller, state, request, context, safety


def _projector() -> JointCoordinationProjector:
    matrix = json.loads(
        (PROJECT_ROOT / "data/metadata/junction_82_conflict_matrix.json").read_text(
            encoding="utf-8"
        )
    )
    manager = SpatiotemporalReservationManager(
        matrix,
        ReservationConfig(
            minimum_pet=2.0,
            traversal_seconds=6.5,
            conflict_entry_offset_seconds=3.8,
            conflict_occupancy_seconds=1.5,
            conflict_point_path_distance_m=52.5,
            planning_horizon_seconds=12.0,
        ),
    )
    return JointCoordinationProjector(
        manager,
        JointCoordinationConfig(
            maximum_controlled_icvs=16,
            planning_horizon_seconds=12.0,
            traversal_seconds=6.5,
        ),
    )


def _request(
    vehicle_id: str,
    movement_id: str,
    lane_id: str,
    *,
    eta: float,
    distance: float = 50.0,
    request_time: float = 0.0,
    waiting_time: float = 0.0,
) -> ICVRequest:
    approach, turn = movement_id.split("_")
    return ICVRequest(
        vehicle_id=vehicle_id,
        movement_id=movement_id,
        approach=approach,
        turn=turn,
        lane_id=lane_id,
        distance_to_stop_line=distance,
        speed=8.0,
        request_time=request_time,
        waiting_time=waiting_time,
        estimated_arrival_time=eta,
        downstream_available=True,
        inside_conflict_zone=False,
    )
