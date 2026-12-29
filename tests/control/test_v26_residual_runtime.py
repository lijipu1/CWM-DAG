from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.control.efss_residual import (
    EarliestFeasibleSafeSlot,
    ResidualCoordinationAction,
    ResidualVehicleIntent,
    V26_CONTROL_SEMANTICS,
)
from src.control.joint_coordination import (
    CoordinatedVehiclePassage,
    JointCoordinationAction,
    JointCoordinationConfig,
    JointCoordinationContext,
    JointCoordinationProjector,
    VehiclePassageIntent,
    conflict_profile_execution_contract_satisfied,
)
from src.control.spatiotemporal_reservation import (
    ReservationConfig,
    ReservationWindow,
    SpatiotemporalReservationManager,
)
from src.control.transactional_st_graph import (
    TransactionalSTGraph,
    TransactionalSTGraphConfig,
)
from src.control.v26_residual_runtime import (
    V26ResidualCoordinationProjector,
    V26ResidualJointIntentProvider,
    V26SafeExplorationBackend,
)
from src.phase.icv_request import ICVRequest


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _request(vehicle_id: str, movement_id: str, lane_id: str) -> ICVRequest:
    approach, turn = movement_id.split("_")
    return ICVRequest(
        vehicle_id=vehicle_id,
        movement_id=movement_id,
        approach=approach,
        turn=turn,
        lane_id=lane_id,
        distance_to_stop_line=40.0,
        speed=8.0,
        request_time=0.0,
        waiting_time=0.0,
        estimated_arrival_time=5.0,
        downstream_available=True,
        inside_conflict_zone=False,
    )


def test_v26_safe_residual_allows_nonconflicting_icvs_concurrently() -> None:
    manager = SpatiotemporalReservationManager(
        {"matrix": {}},
        ReservationConfig(
            minimum_pet=2.0,
            traversal_seconds=6.5,
            planning_horizon_seconds=30.0,
            maximum_delay_seconds=8.0,
        ),
    )
    config = JointCoordinationConfig(
        maximum_controlled_icvs=2,
        planning_horizon_seconds=30.0,
    )
    projector = V26ResidualCoordinationProjector(manager, config)
    provider = V26ResidualJointIntentProvider()
    provider.bind_projector(projector)
    requests = (
        _request("left", "E_S", "east"),
        _request("right", "W_S", "west"),
    )
    context = JointCoordinationContext(
        simulation_time=0.0,
        requests=requests,
        vehicle_states=(),
        fixed_occupancies=(),
        previous_plan=None,
        scene_encoding=SimpleNamespace(value=None),
        icv_slot_vehicle_ids=("left", "right"),
    )

    action = provider.select(context)
    plan = projector.project(action, requests=requests)

    assert plan.source.startswith(V26_CONTROL_SEMANTICS)
    assert len(plan.passages) == 2
    assert plan.passages[0].target_stopline_time == plan.passages[1].target_stopline_time
    assert plan.no_stop_vehicle_count == 2
    assert provider.audit()["teacher_fallback_enabled"] is False


def test_v39_stopline_restart_zone_covers_sumo_staging_distance() -> None:
    manager = SpatiotemporalReservationManager(
        {"matrix": {}},
        ReservationConfig(
            planning_horizon_seconds=30.0,
            maximum_delay_seconds=8.0,
        ),
    )
    projector = V26ResidualCoordinationProjector(
        manager,
        JointCoordinationConfig(
            maximum_controlled_icvs=1,
            planning_horizon_seconds=30.0,
            stopline_release_distance_m=5.0,
        ),
    )
    request = replace(
        _request("staged", "S_L", "south"),
        distance_to_stop_line=3.65,
        speed=0.0,
        acceleration=0.0,
    )

    result = projector.compute_efss(
        requests=(request,),
        simulation_time=100.0,
        fixed_occupancies=(),
    )

    assert projector._is_stopped_restart_state(request)
    assert len(result.slots) == 1
    assert result.slots[0].earliest_entry_time > 100.0


def test_v27_delay_residual_is_an_absolute_countdown_not_a_receding_increment() -> None:
    manager = SpatiotemporalReservationManager(
        {"matrix": {}},
        ReservationConfig(
            planning_horizon_seconds=30.0,
            maximum_delay_seconds=8.0,
        ),
    )
    projector = V26ResidualCoordinationProjector(
        manager,
        JointCoordinationConfig(
            maximum_controlled_icvs=1,
            planning_horizon_seconds=30.0,
            maximum_residual_slot_delay_seconds=8.0,
        ),
    )
    raw = np.asarray((0.5, 0.2367207, 0.0544), np.float32)

    def backend(_context, _efss, action_dimension):
        assert action_dimension == 3
        return raw

    provider = V26ResidualJointIntentProvider(backend)
    provider.bind_projector(projector)
    first_request = ICVRequest(
        vehicle_id="veh_00032_E_R",
        movement_id="E_R",
        approach="E",
        turn="R",
        lane_id="-66_0",
        distance_to_stop_line=77.854,
        speed=13.89,
        request_time=261.0,
        waiting_time=0.0,
        estimated_arrival_time=266.605,
        downstream_available=True,
        inside_conflict_zone=False,
    )
    first_context = JointCoordinationContext(
        simulation_time=261.0,
        requests=(first_request,),
        vehicle_states=(),
        fixed_occupancies=(),
        previous_plan=None,
        scene_encoding=SimpleNamespace(value=None),
        icv_slot_vehicle_ids=(first_request.vehicle_id,),
    )
    first_action = provider.select(first_context)
    first_plan = projector.project(first_action, requests=(first_request,))
    first_target = first_action.intents[0].desired_arrival_time
    first_delay = provider.latest_residual_action.intents[0].slot_delay_seconds

    second_request = ICVRequest(
        vehicle_id=first_request.vehicle_id,
        movement_id=first_request.movement_id,
        approach=first_request.approach,
        turn=first_request.turn,
        lane_id=first_request.lane_id,
        distance_to_stop_line=75.116,
        speed=13.69,
        acceleration=-1.0,
        request_time=first_request.request_time,
        waiting_time=0.0,
        estimated_arrival_time=266.688,
        downstream_available=True,
        inside_conflict_zone=False,
    )
    second_context = JointCoordinationContext(
        simulation_time=261.2,
        requests=(second_request,),
        vehicle_states=(),
        fixed_occupancies=(),
        previous_plan=first_plan,
        scene_encoding=SimpleNamespace(value=None),
        icv_slot_vehicle_ids=(second_request.vehicle_id,),
    )
    second_action = provider.select(second_context)
    second_efss = provider.latest_efss_result.slots[0]
    unstabilized_target = second_efss.earliest_entry_time + first_delay

    assert unstabilized_target > first_target + 0.1
    assert second_action.intents[0].desired_arrival_time == pytest.approx(first_target)
    assert provider.audit()["delay_countdown_stabilization_count"] == 1
    assert provider.audit()["delay_countdown_stabilization_vehicle_ids"] == [
        first_request.vehicle_id
    ]


def test_v27_speed_residual_is_not_rewritten_by_quintic_terminal_constraint() -> None:
    manager = SpatiotemporalReservationManager(
        {"matrix": {}},
        ReservationConfig(planning_horizon_seconds=30.0),
    )
    projector = V26ResidualCoordinationProjector(
        manager,
        JointCoordinationConfig(
            maximum_controlled_icvs=1,
            planning_horizon_seconds=30.0,
            control_interval_seconds=0.2,
            minimum_entry_speed_mps=6.0,
            maximum_entry_speed_mps=13.89,
        ),
    )
    distance = 78.082
    speed = 13.89
    natural_entry = distance / speed
    requested_entry = natural_entry + 0.2
    request = ICVRequest(
        vehicle_id="icv",
        movement_id="N_L",
        approach="N",
        turn="L",
        lane_id="north",
        distance_to_stop_line=distance,
        speed=speed,
        request_time=0.0,
        waiting_time=0.0,
        estimated_arrival_time=natural_entry,
        downstream_available=True,
        inside_conflict_zone=False,
    )
    action = JointCoordinationAction(
        simulation_time=0.0,
        intents=(
            VehiclePassageIntent(
                vehicle_id="icv",
                priority=0.5,
                desired_arrival_time=requested_entry,
                target_crossing_speed=13.37,
            ),
        ),
        source="test_residual",
    )

    plan = projector.project(action, requests=(request,))
    passage = plan.passage_for("icv")

    assert passage is not None
    assert passage.target_stopline_time == pytest.approx(requested_entry)
    assert passage.target_crossing_speed == pytest.approx(13.37)
    command = projector.trajectory_planner.command(
        distance_to_entry_m=distance,
        current_speed_mps=speed,
        current_acceleration_mps2=0.0,
        remaining_time_seconds=passage.target_stopline_time,
        target_entry_speed_mps=passage.target_crossing_speed,
    )
    assert command.predicted_terminal_speed_mps == pytest.approx(13.37)
    assert not command.terminal_speed_projected
    assert projector.latest_audit is not None
    assert projector.latest_audit.trajectory_coupling_shift_count == 0
    assert projector.latest_audit.trajectory_coupling_shift_seconds == 0.0
    assert projector.latest_audit.trajectory_terminal_speed_projection_count == 0
    assert projector.latest_audit.shield_intervention_count == 0


def test_v27_receding_tracker_preserves_forward_gap_capture_preference() -> None:
    manager = SpatiotemporalReservationManager(
        {"matrix": {}},
        ReservationConfig(planning_horizon_seconds=30.0),
    )
    projector = V26ResidualCoordinationProjector(
        manager,
        JointCoordinationConfig(
            maximum_controlled_icvs=1,
            planning_horizon_seconds=30.0,
            control_interval_seconds=0.2,
            minimum_entry_speed_mps=6.0,
            maximum_entry_speed_mps=13.89,
        ),
    )
    now = 177.4
    request = ICVRequest(
        vehicle_id="veh_00040_W_L",
        movement_id="W_L",
        approach="W",
        turn="L",
        lane_id="-23_3",
        distance_to_stop_line=21.367,
        speed=3.355,
        acceleration=-1.227,
        request_time=170.8,
        waiting_time=0.0,
        estimated_arrival_time=181.123,
        downstream_available=True,
        inside_conflict_zone=False,
    )
    efss = projector.compute_efss(
        requests=(request,),
        simulation_time=now,
        fixed_occupancies=(),
    )
    baseline = efss.slots[0]
    strict_interval = projector._trajectory_speed_interval(
        request,
        entry_time=baseline.earliest_entry_time,
        simulation_time=now,
    )
    provider = V26ResidualJointIntentProvider()
    provider.bind_projector(projector)
    context = JointCoordinationContext(
        simulation_time=now,
        requests=(request,),
        vehicle_states=(),
        fixed_occupancies=(),
        previous_plan=None,
        scene_encoding=SimpleNamespace(value=None),
        icv_slot_vehicle_ids=(request.vehicle_id,),
    )

    passage = projector.project(
        provider.select(context),
        requests=(request,),
    ).passage_for(request.vehicle_id)

    assert strict_interval is not None
    assert passage is not None
    assert passage.target_crossing_speed > strict_interval[1]
    command = projector.trajectory_planner.command(
        distance_to_entry_m=request.distance_to_stop_line,
        current_speed_mps=request.speed,
        current_acceleration_mps2=request.acceleration,
        remaining_time_seconds=passage.target_stopline_time - now,
        target_entry_speed_mps=passage.target_crossing_speed,
    )
    assert command.fallback_used
    assert command.target_acceleration_mps2 <= (
        request.acceleration
        + projector.trajectory_planner.config.maximum_jerk_mps3
        * projector.config.control_interval_seconds
        + 1.0e-9
    )
    assert projector.latest_audit is not None
    assert projector.latest_audit.shield_intervention_count == 0


def test_v27_efss_lifts_unreachable_eta_before_actor_decode() -> None:
    manager = SpatiotemporalReservationManager(
        {"matrix": {}},
        ReservationConfig(planning_horizon_seconds=30.0),
    )
    projector = V26ResidualCoordinationProjector(
        manager,
        JointCoordinationConfig(
            maximum_controlled_icvs=1,
            planning_horizon_seconds=30.0,
            control_interval_seconds=0.2,
            minimum_entry_speed_mps=6.0,
            maximum_entry_speed_mps=13.89,
        ),
    )
    now = 154.0
    request = ICVRequest(
        vehicle_id="veh_00025_N_R",
        movement_id="N_R",
        approach="N",
        turn="R",
        lane_id="46#0_0",
        distance_to_stop_line=75.8266768,
        speed=12.449844,
        acceleration=0.0,
        request_time=153.8,
        waiting_time=0.0,
        estimated_arrival_time=159.4877993,
        downstream_available=True,
        inside_conflict_zone=False,
    )
    efss = projector.compute_efss(
        requests=(request,),
        simulation_time=now,
        fixed_occupancies=(),
    )
    baseline = efss.slots[0]
    raw = np.asarray([0.23, 0.0, 0.2694], np.float32)
    residual = projector.codec.decode(
        raw,
        slot_vehicle_ids=(request.vehicle_id,),
        efss_by_vehicle=efss.by_vehicle_id(),
        simulation_time=now,
        source="seed13_regression",
    )
    plan = projector.project(
        projector.compatibility_action(residual),
        requests=(request,),
    )

    assert baseline.trajectory_earliest_entry_time is not None
    assert baseline.earliest_entry_time >= request.estimated_arrival_time + 0.19
    assert plan.passage_for(request.vehicle_id) is not None
    assert projector.latest_audit is not None
    assert projector.latest_audit.trajectory_feasibility_rejection_count == 0
    assert projector.latest_audit.shield_intervention_count == 0


def test_v27_efss_uses_physical_tmin_instead_of_self_delaying_speed_eta() -> None:
    manager = SpatiotemporalReservationManager(
        {"matrix": {}},
        ReservationConfig(planning_horizon_seconds=30.0),
    )
    projector = V26ResidualCoordinationProjector(
        manager,
        JointCoordinationConfig(
            maximum_controlled_icvs=1,
            planning_horizon_seconds=30.0,
            control_interval_seconds=0.2,
            minimum_entry_speed_mps=6.0,
            maximum_entry_speed_mps=13.89,
        ),
    )
    now = 177.4
    request = ICVRequest(
        vehicle_id="decelerated_icv",
        movement_id="W_L",
        approach="W",
        turn="L",
        lane_id="-23_3",
        distance_to_stop_line=21.997,
        speed=3.4,
        acceleration=0.0,
        request_time=170.8,
        waiting_time=0.0,
        estimated_arrival_time=183.87,
        downstream_available=True,
        inside_conflict_zone=False,
    )

    efss = projector.compute_efss(
        requests=(request,),
        simulation_time=now,
        fixed_occupancies=(),
    )
    baseline = efss.slots[0]

    assert not efss.rejections
    assert baseline.natural_entry_time < request.estimated_arrival_time - 3.0
    assert baseline.earliest_entry_time < request.estimated_arrival_time - 2.5
    assert baseline.trajectory_earliest_entry_time == pytest.approx(
        baseline.earliest_entry_time
    )


def test_v27_stopped_stopline_efss_holds_then_restarts_inside_safe_slot() -> None:
    manager = SpatiotemporalReservationManager(
        {
            "matrix": {
                "W_L": {"N_L": {"conflict": True}},
                "N_L": {"W_L": {"conflict": True}},
            }
        },
        ReservationConfig(
            minimum_pet=2.7,
            traversal_seconds=6.5,
            planning_horizon_seconds=30.0,
            maximum_delay_seconds=30.0,
        ),
    )
    projector = V26ResidualCoordinationProjector(
        manager,
        JointCoordinationConfig(
            maximum_controlled_icvs=1,
            planning_horizon_seconds=30.0,
            control_interval_seconds=0.2,
            stopline_release_distance_m=1.0,
            stopped_restart_speed_threshold_mps=0.1,
        ),
    )
    now = 186.8
    request = ICVRequest(
        vehicle_id="veh_00040_W_L",
        movement_id="W_L",
        approach="W",
        turn="L",
        lane_id="-23_3",
        distance_to_stop_line=0.15,
        speed=0.0,
        acceleration=0.0,
        request_time=170.8,
        waiting_time=0.4,
        estimated_arrival_time=now,
        downstream_available=True,
        inside_conflict_zone=False,
    )
    blocker = ReservationWindow(
        vehicle_id="hdv",
        movement_id="N_L",
        lane_id="-30_3",
        entry_time=now,
        exit_time=now + 4.0,
        natural_entry_time=now,
        source="sumo_native_hdv",
    )
    provider = V26ResidualJointIntentProvider()
    provider.bind_projector(projector)
    context = JointCoordinationContext(
        simulation_time=now,
        requests=(request,),
        vehicle_states=(),
        fixed_occupancies=(blocker,),
        previous_plan=None,
        scene_encoding=SimpleNamespace(value=None),
        icv_slot_vehicle_ids=(request.vehicle_id,),
    )

    action = provider.select(context)
    plan = projector.project(
        action,
        requests=(request,),
        fixed_occupancies=(blocker,),
    )
    passage = plan.passage_for(request.vehicle_id)
    restart = projector._stopped_restart_profile(request)

    assert restart is not None
    assert passage is not None
    assert passage.requires_stop
    assert passage.target_stopline_time >= blocker.exit_time
    assert 0.0 < passage.target_crossing_speed < 0.5
    assert projector.target_speed(
        passage,
        request,
        simulation_time=now,
    ) == 0.0
    launch_time = passage.target_stopline_time - restart[0]
    assert projector.target_speed(
        passage,
        request,
        simulation_time=launch_time,
    ) > 0.0
    assert projector.latest_audit is not None
    assert not projector.latest_audit.efss_result.rejections
    assert projector.latest_audit.shield_intervention_count == 0


def test_stopped_restart_accepts_sumo_stopline_quantization_tolerance() -> None:
    manager = SpatiotemporalReservationManager(
        {"matrix": {}},
        ReservationConfig(),
    )
    projector = V26ResidualCoordinationProjector(
        manager,
        JointCoordinationConfig(
            stopline_release_distance_m=2.0,
            stopped_restart_position_tolerance_m=0.1,
        ),
    )
    request = ICVRequest(
        vehicle_id="icv",
        movement_id="S_S",
        approach="S",
        turn="S",
        lane_id="south",
        distance_to_stop_line=2.0080586,
        speed=0.0,
        acceleration=0.0,
        request_time=0.0,
        waiting_time=0.0,
        estimated_arrival_time=0.0,
        downstream_available=True,
        inside_conflict_zone=False,
    )

    assert projector._is_stopped_restart_state(request)
    assert not projector._is_stopped_restart_state(
        replace(request, distance_to_stop_line=2.1001)
    )


def test_stopped_restart_uses_cubic_for_millimetre_stopline_remainder() -> None:
    manager = SpatiotemporalReservationManager(
        {
            "matrix": {
                "N_S": {"E_L": {"conflict": True}},
                "E_L": {"N_S": {"conflict": True}},
            }
        },
        ReservationConfig(
            minimum_pet=2.7,
            traversal_seconds=6.5,
            planning_horizon_seconds=30.0,
            maximum_delay_seconds=30.0,
        ),
    )
    projector = V26ResidualCoordinationProjector(
        manager,
        JointCoordinationConfig(
            maximum_controlled_icvs=1,
            planning_horizon_seconds=30.0,
            control_interval_seconds=0.2,
            stopline_release_distance_m=1.0,
            stopped_restart_position_tolerance_m=0.1,
            stopped_restart_minimum_terminal_speed_mps=0.05,
        ),
    )
    now = 372.2
    request = ICVRequest(
        vehicle_id="veh_00061_N_S",
        movement_id="N_S",
        approach="N",
        turn="S",
        lane_id="-30_2",
        distance_to_stop_line=0.006270975039996074,
        speed=0.0,
        acceleration=0.0,
        request_time=347.0,
        waiting_time=24.6,
        estimated_arrival_time=372.269453775663,
        downstream_available=True,
        inside_conflict_zone=False,
    )
    provider = V26ResidualJointIntentProvider()
    provider.bind_projector(projector)
    context = JointCoordinationContext(
        simulation_time=now,
        requests=(request,),
        vehicle_states=(),
        fixed_occupancies=(),
        previous_plan=None,
        scene_encoding=SimpleNamespace(value=None),
        icv_slot_vehicle_ids=(request.vehicle_id,),
    )

    action = provider.select(context)
    plan = projector.project(action, requests=(request,))
    passage = plan.passage_for(request.vehicle_id)
    restart = projector._stopped_restart_profile(request)

    assert projector.latest_audit is not None
    assert not projector.latest_audit.efss_result.rejections
    assert restart is not None
    assert restart[0] == pytest.approx(0.2)
    assert restart[1][0] >= 0.05
    assert passage is not None
    assert passage.target_stopline_time < now + 1.0
    assert projector.target_speed(
        passage,
        request,
        simulation_time=passage.target_stopline_time - restart[0],
    ) > 0.0

    blocker = ReservationWindow(
        vehicle_id="native_hdv",
        movement_id="E_L",
        lane_id="east_left",
        entry_time=now,
        exit_time=now + 4.0,
        natural_entry_time=now,
        source="sumo_native_hdv",
    )
    blocked_efss = projector.compute_efss(
        requests=(request,),
        simulation_time=now,
        fixed_occupancies=(blocker,),
    )
    blocked_slot = blocked_efss.slots[0]
    blocked_window = ReservationWindow(
        vehicle_id=request.vehicle_id,
        movement_id=request.movement_id,
        lane_id=request.lane_id,
        entry_time=blocked_slot.earliest_entry_time,
        exit_time=blocked_slot.earliest_entry_time + 6.5,
        natural_entry_time=blocked_slot.natural_entry_time,
        predicted_entry_speed_mps=blocked_slot.baseline_entry_speed_mps,
    )

    assert not blocked_efss.rejections
    assert blocked_slot.earliest_entry_time >= blocker.exit_time + 2.7
    assert manager.windows_have_safe_pet(
        blocked_window,
        blocker,
        minimum_pet=2.7,
    )


def test_stopped_restart_contracts_speed_floor_at_quantized_stopline() -> None:
    manager = SpatiotemporalReservationManager(
        {"matrix": {}},
        ReservationConfig(
            minimum_pet=2.7,
            traversal_seconds=6.5,
            planning_horizon_seconds=30.0,
            maximum_delay_seconds=30.0,
        ),
    )
    projector = V26ResidualCoordinationProjector(
        manager,
        JointCoordinationConfig(
            maximum_controlled_icvs=1,
            planning_horizon_seconds=30.0,
            control_interval_seconds=0.2,
            stopline_release_distance_m=1.0,
            stopped_restart_position_tolerance_m=0.1,
            stopped_restart_minimum_terminal_speed_mps=0.05,
        ),
    )
    request = ICVRequest(
        vehicle_id="veh_00156_N_S",
        movement_id="N_S",
        approach="N",
        turn="S",
        lane_id="-30_2",
        distance_to_stop_line=0.002523821446270169,
        speed=0.0,
        acceleration=0.0,
        request_time=462.0,
        waiting_time=21.8,
        estimated_arrival_time=483.8,
        downstream_available=True,
        inside_conflict_zone=False,
    )

    efss = projector.compute_efss(
        requests=(request,),
        simulation_time=483.8,
        fixed_occupancies=(),
    )
    restart = projector._stopped_restart_profile(request)

    assert restart is not None
    assert 0.0 < restart[1][1] < 0.05
    assert not efss.rejections
    assert efss.by_vehicle_id()[request.vehicle_id].baseline_entry_speed_mps == (
        pytest.approx(restart[1][1])
    )

def test_stopped_restart_uses_feasible_speed_for_earliest_lane_resolved_gap() -> None:
    matrix = {
        "matrix": {
            "S_S": {
                "E_L": {
                    "conflict": True,
                    "geometry_evidence": {
                        "crossing_points": (
                            {
                                "distance_from_stop_line_a_m": 21.494,
                                "distance_from_stop_line_b_m": 19.848,
                                "incoming_lanes_a": ("south",),
                                "incoming_lanes_b": ("east",),
                            },
                        )
                    },
                }
            },
            "E_L": {
                "S_S": {
                    "conflict": True,
                    "geometry_evidence": {
                        "crossing_points": (
                            {
                                "distance_from_stop_line_a_m": 19.848,
                                "distance_from_stop_line_b_m": 21.494,
                                "incoming_lanes_a": ("east",),
                                "incoming_lanes_b": ("south",),
                            },
                        )
                    },
                }
            },
        }
    }
    manager = SpatiotemporalReservationManager(
        matrix,
        ReservationConfig(
            minimum_pet=2.7,
            traversal_seconds=6.5,
            planning_horizon_seconds=30.0,
            maximum_delay_seconds=30.0,
            conflict_point_path_distance_m=52.5,
            conflict_prediction_acceleration_mps2=2.6,
            minimum_conflict_occupancy_seconds=1.0,
        ),
    )
    projector = V26ResidualCoordinationProjector(
        manager,
        JointCoordinationConfig(
            maximum_controlled_icvs=1,
            planning_horizon_seconds=30.0,
            control_interval_seconds=0.2,
            stopline_release_distance_m=1.0,
            stopped_restart_speed_threshold_mps=0.1,
        ),
    )
    now = 77.6
    request = ICVRequest(
        vehicle_id="icv",
        movement_id="S_S",
        approach="S",
        turn="S",
        lane_id="south",
        distance_to_stop_line=0.195,
        speed=0.0,
        acceleration=0.0,
        request_time=54.6,
        waiting_time=9.0,
        estimated_arrival_time=now,
        downstream_available=True,
        inside_conflict_zone=False,
    )
    blocker = ReservationWindow(
        vehicle_id="hdv",
        movement_id="E_L",
        lane_id="internal",
        geometry_lane_id="east",
        entry_time=82.32374378736121,
        exit_time=84.05160555841952,
        natural_entry_time=82.32374378736121,
        source="sumo_native_hdv",
    )

    efss = projector.compute_efss(
        requests=(request,),
        simulation_time=now,
        fixed_occupancies=(blocker,),
    )

    assert not efss.rejections
    slot = efss.slots[0]
    assert slot.baseline_entry_speed_mps < 0.5
    assert slot.earliest_entry_time == pytest.approx(82.87142731692312)
    assert slot.earliest_entry_time < 83.0


def test_stopped_restart_efss_reserves_prepare_revalidation_guard() -> None:
    matrix = {
        "matrix": {
            "S_S": {
                "E_L": {
                    "conflict": True,
                    "geometry_evidence": {
                        "crossing_points": (
                            {
                                "distance_from_stop_line_a_m": 21.494,
                                "distance_from_stop_line_b_m": 19.848,
                                "incoming_lanes_a": ("south",),
                                "incoming_lanes_b": ("east",),
                            },
                        )
                    },
                }
            },
            "E_L": {"S_S": {"conflict": True}},
        }
    }
    manager = SpatiotemporalReservationManager(
        matrix,
        ReservationConfig(
            minimum_pet=2.7,
            traversal_seconds=6.5,
            planning_horizon_seconds=30.0,
            maximum_delay_seconds=30.0,
            conflict_point_path_distance_m=52.5,
            conflict_prediction_acceleration_mps2=2.6,
            minimum_conflict_occupancy_seconds=1.0,
        ),
    )
    guard = 0.2
    projector = V26ResidualCoordinationProjector(
        manager,
        JointCoordinationConfig(
            maximum_controlled_icvs=1,
            planning_horizon_seconds=30.0,
            control_interval_seconds=0.2,
            stopline_release_distance_m=1.0,
            stopped_restart_speed_threshold_mps=0.1,
            stopped_restart_hdv_prediction_guard_seconds=guard,
        ),
    )
    now = 77.6
    request = ICVRequest(
        vehicle_id="icv",
        movement_id="S_S",
        approach="S",
        turn="S",
        lane_id="south",
        distance_to_stop_line=0.195,
        speed=0.0,
        acceleration=0.0,
        request_time=54.6,
        waiting_time=9.0,
        estimated_arrival_time=now,
        downstream_available=True,
        inside_conflict_zone=False,
    )
    blocker = ReservationWindow(
        vehicle_id="hdv",
        movement_id="E_L",
        lane_id="internal",
        geometry_lane_id="east",
        entry_time=82.32374378736121,
        exit_time=84.05160555841952,
        natural_entry_time=82.32374378736121,
        source="sumo_native_hdv",
    )

    slot = projector.compute_efss(
        requests=(request,),
        simulation_time=now,
        fixed_occupancies=(blocker,),
    ).slots[0]
    candidate = ReservationWindow(
        vehicle_id=request.vehicle_id,
        movement_id=request.movement_id,
        lane_id=request.lane_id,
        entry_time=slot.earliest_entry_time,
        exit_time=slot.earliest_entry_time + 6.5,
        natural_entry_time=slot.natural_entry_time,
        predicted_entry_speed_mps=slot.baseline_entry_speed_mps,
    )
    drifted_blocker = replace(
        blocker,
        entry_time=blocker.entry_time + 0.15,
        exit_time=blocker.exit_time + 0.15,
    )

    assert slot.earliest_entry_time == pytest.approx(83.07142731692312)
    assert manager.windows_have_safe_pet(candidate, blocker, minimum_pet=2.9)
    assert manager.windows_have_safe_pet(candidate, drifted_blocker, minimum_pet=2.7)


def test_v26_receding_trajectory_remains_feasible_below_efficiency_floor() -> None:
    manager = SpatiotemporalReservationManager(
        {"matrix": {}},
        ReservationConfig(planning_horizon_seconds=30.0),
    )
    projector = V26ResidualCoordinationProjector(
        manager,
        JointCoordinationConfig(
            maximum_controlled_icvs=1,
            planning_horizon_seconds=30.0,
            control_interval_seconds=0.2,
            minimum_entry_speed_mps=6.0,
            minimum_rolling_profile_speed_mps=0.5,
        ),
    )
    now = 68.2
    natural_entry = 69.76869986892243
    request = ICVRequest(
        vehicle_id="icv",
        movement_id="E_S",
        approach="E",
        turn="S",
        lane_id="east",
        distance_to_stop_line=11.745556247458032,
        speed=5.44813660942321,
        request_time=61.6,
        waiting_time=0.0,
        estimated_arrival_time=natural_entry,
        downstream_available=True,
        inside_conflict_zone=False,
        acceleration=-3.0,
    )
    target_entry = natural_entry + 8.0 * 0.10021887719631195
    action = JointCoordinationAction(
        simulation_time=now,
        intents=(
            VehiclePassageIntent(
                vehicle_id="icv",
                priority=0.5,
                desired_arrival_time=target_entry,
                target_crossing_speed=9.0,
            ),
        ),
        source="receding_feasibility_regression",
    )

    plan = projector.project(action, requests=(request,))
    passage = plan.passage_for("icv")

    assert passage is not None
    assert passage.target_crossing_speed == pytest.approx(9.0)
    assert passage.target_stopline_time == pytest.approx(target_entry)
    command = projector.trajectory_planner.command(
        distance_to_entry_m=request.distance_to_stop_line,
        current_speed_mps=request.speed,
        current_acceleration_mps2=request.acceleration,
        remaining_time_seconds=passage.target_stopline_time - now,
        target_entry_speed_mps=passage.target_crossing_speed,
    )
    assert command.fallback_used
    assert not command.terminal_speed_projected
    assert projector.latest_audit is not None
    assert projector.latest_audit.trajectory_feasibility_rejection_count == 0
    assert projector.latest_audit.shield_intervention_count == 0


def test_v26_normal_transaction_shift_is_not_a_safety_intervention() -> None:
    manager = SpatiotemporalReservationManager(
        {
            "matrix": {
                "E_S": {"S_S": {"conflict": True}},
                "S_S": {"E_S": {"conflict": True}},
            }
        },
        ReservationConfig(
            minimum_pet=1.0,
            traversal_seconds=2.0,
            planning_horizon_seconds=30.0,
            maximum_delay_seconds=8.0,
        ),
    )
    projector = V26ResidualCoordinationProjector(
        manager,
        JointCoordinationConfig(
            maximum_controlled_icvs=2,
            planning_horizon_seconds=30.0,
            traversal_seconds=2.0,
        ),
    )
    provider = V26ResidualJointIntentProvider()
    provider.bind_projector(projector)
    requests = (
        _request("east", "E_S", "east"),
        _request("south", "S_S", "south"),
    )
    context = JointCoordinationContext(
        simulation_time=0.0,
        requests=requests,
        vehicle_states=(),
        fixed_occupancies=(),
        previous_plan=None,
        scene_encoding=SimpleNamespace(value=None),
        icv_slot_vehicle_ids=("east", "south"),
    )

    plan = projector.project(provider.select(context), requests=requests)

    assert len(plan.passages) == 2
    assert projector.latest_audit is not None
    assert projector.latest_audit.transaction_schedule_shift_count == 1
    assert projector.latest_audit.shield_intervention_count == 0


def test_v26_transaction_rejection_remains_a_safety_intervention() -> None:
    manager = SpatiotemporalReservationManager(
        {
            "matrix": {
                "E_S": {"S_S": {"conflict": True}},
                "S_S": {"E_S": {"conflict": True}},
            }
        },
        ReservationConfig(
            minimum_pet=2.7,
            traversal_seconds=6.5,
            planning_horizon_seconds=30.0,
            maximum_delay_seconds=8.0,
        ),
    )
    projector = V26ResidualCoordinationProjector(
        manager,
        JointCoordinationConfig(
            maximum_controlled_icvs=2,
            planning_horizon_seconds=30.0,
        ),
    )
    provider = V26ResidualJointIntentProvider()
    provider.bind_projector(projector)
    requests = (
        _request("east", "E_S", "east"),
        _request("south", "S_S", "south"),
    )
    context = JointCoordinationContext(
        simulation_time=0.0,
        requests=requests,
        vehicle_states=(),
        fixed_occupancies=(),
        previous_plan=None,
        scene_encoding=SimpleNamespace(value=None),
        icv_slot_vehicle_ids=("east", "south"),
    )

    plan = projector.project(provider.select(context), requests=requests)

    assert len(plan.passages) == 1
    assert projector.latest_audit is not None
    assert projector.latest_audit.transaction_schedule_shift_count == 0
    assert projector.latest_audit.shield_intervention_count == 1


def test_v26_safe_exploration_keeps_each_vehicle_residual_temporally_stable() -> None:
    manager = SpatiotemporalReservationManager(
        {"matrix": {}},
        ReservationConfig(planning_horizon_seconds=30.0),
    )
    projector = V26ResidualCoordinationProjector(
        manager,
        JointCoordinationConfig(
            maximum_controlled_icvs=2,
            planning_horizon_seconds=30.0,
        ),
    )
    requests = (
        _request("first", "E_S", "east"),
        _request("second", "W_S", "west"),
    )
    context = JointCoordinationContext(
        simulation_time=0.0,
        requests=requests,
        vehicle_states=(),
        fixed_occupancies=(),
        previous_plan=None,
        scene_encoding=SimpleNamespace(value=None),
        icv_slot_vehicle_ids=("first", "second"),
    )
    efss = projector.compute_efss(
        requests=requests,
        simulation_time=0.0,
        fixed_occupancies=(),
    )
    backend = V26SafeExplorationBackend(
        seed=17,
        maximum_delay_fraction=0.15,
        maximum_speed_reduction_fraction=0.15,
    )

    first = backend(context, efss, 6).reshape(2, 3)
    second = backend(context, efss, 6).reshape(2, 3)

    assert second[:, 1:].reshape(-1).tolist() == pytest.approx(
        first[:, 1:].reshape(-1).tolist()
    )
    assert backend.audit()["sampled_vehicle_count"] == 2
    assert backend.audit()["temporally_persistent_vehicle_residuals"] is True


def test_v26_transactional_profile_keeps_real_seed7_hdv_follower_rolling() -> None:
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
            conflict_prediction_acceleration_mps2=2.6,
            planning_horizon_seconds=30.0,
            maximum_delay_seconds=30.0,
            same_lane_headway_seconds=0.8,
        ),
    )
    config = JointCoordinationConfig(
        maximum_controlled_icvs=32,
        planning_horizon_seconds=30.0,
        traversal_seconds=6.5,
        minimum_entry_speed_mps=6.0,
        maximum_entry_speed_mps=13.89,
        maximum_acceleration_mps2=2.6,
        comfortable_deceleration_mps2=2.8,
        control_interval_seconds=0.2,
        conflict_point_profile_enabled=True,
        minimum_conflict_profile_speed_mps=3.0,
        maximum_conflict_profile_speed_mps=6.0,
        conflict_profile_speed_step_mps=0.5,
        minimum_rolling_profile_speed_mps=0.5,
        maximum_conflict_profile_delay_seconds=8.0,
        maximum_residual_slot_delay_seconds=8.0,
        minimum_conflict_profile_pet_seconds=1.5,
    )
    request = ICVRequest(
        vehicle_id="veh_00026_S_L",
        movement_id="S_L",
        approach="S",
        turn="L",
        lane_id="-54_3",
        distance_to_stop_line=8.529479155087444,
        speed=2.08,
        request_time=72.2,
        waiting_time=0.0,
        estimated_arrival_time=89.28349358329879,
        downstream_available=True,
        inside_conflict_zone=False,
    )
    native_hdv = ReservationWindow(
        vehicle_id="veh_00013_N_S",
        movement_id="N_S",
        lane_id=":82_13_1",
        entry_time=93.80313879449096,
        exit_time=94.3667215291197,
        natural_entry_time=93.80313879449096,
        source="sumo_native_hdv",
        geometry_lane_id="-30_2",
    )
    projector = V26ResidualCoordinationProjector(manager, config)
    provider = V26ResidualJointIntentProvider()
    provider.bind_projector(projector)
    context = JointCoordinationContext(
        simulation_time=87.4,
        requests=(request,),
        vehicle_states=(),
        fixed_occupancies=(native_hdv,),
        previous_plan=None,
        scene_encoding=SimpleNamespace(value=None),
        icv_slot_vehicle_ids=(request.vehicle_id,) + (None,) * 31,
    )
    normal_slot = projector.compute_efss(
        requests=(request,),
        simulation_time=context.simulation_time,
        fixed_occupancies=(native_hdv,),
    ).slots[0]

    plan = projector.project(
        provider.select(context),
        requests=(request,),
        fixed_occupancies=(native_hdv,),
    )
    passage = plan.passage_for(request.vehicle_id)

    assert passage is not None
    assert passage.requires_stop is False
    assert passage.target_stopline_time < normal_slot.earliest_entry_time - 0.5
    assert passage.conflict_profile_fallback_entry_time == pytest.approx(
        normal_slot.earliest_entry_time
    )
    assert passage.conflict_profile_speed_cap_mps is not None
    assert passage.predicted_stopline_speed == passage.conflict_profile_speed_cap_mps
    assert passage.target_crossing_speed == passage.conflict_profile_speed_cap_mps
    assert passage.conflict_profile_predecessor_ids == (native_hdv.vehicle_id,)
    assert projector.latest_audit is not None
    assert projector.latest_audit.transaction_result.committed
    assert not projector.latest_audit.transaction_result.violations
    preview_command = projector.target_speed(
        passage,
        request,
        simulation_time=context.simulation_time,
    )
    expected_preview = projector.trajectory_planner.command(
        distance_to_entry_m=request.distance_to_stop_line,
        current_speed_mps=request.speed,
        current_acceleration_mps2=0.0,
        remaining_time_seconds=(
            passage.target_stopline_time - context.simulation_time
        ),
        target_entry_speed_mps=passage.predicted_stopline_speed,
    ).target_speed_mps
    committed_command = projector.target_speed(
        passage,
        request,
        simulation_time=context.simulation_time,
        conflict_profile_committed=True,
    )
    expected_committed = projector.trajectory_planner.command(
        distance_to_entry_m=request.distance_to_stop_line,
        current_speed_mps=request.speed,
        current_acceleration_mps2=0.0,
        remaining_time_seconds=(
            passage.target_stopline_time - context.simulation_time
        ),
        target_entry_speed_mps=passage.predicted_stopline_speed,
    ).target_speed_mps
    assert preview_command == pytest.approx(expected_preview)
    assert committed_command == pytest.approx(expected_committed)
    assert preview_command == pytest.approx(committed_command)
    pair_pets = tuple(
        row.pet_seconds
        for row in plan.conflict_schedule
        if {row.first_vehicle_id, row.second_vehicle_id}
        == {request.vehicle_id, native_hdv.vehicle_id}
    )
    assert pair_pets and min(pair_pets) >= manager.config.minimum_pet
    assert conflict_profile_execution_contract_satisfied(
        plan,
        vehicle_id=request.vehicle_id,
        simulation_time=context.simulation_time,
        observed_physical_icv_ids=(),
        observed_physical_hdv_ids=(native_hdv.vehicle_id,),
        hard_occupancy_vehicle_ids={native_hdv.vehicle_id},
        minimum_pet_seconds=config.minimum_conflict_profile_pet_seconds,
        minimum_hdv_pet_seconds=manager.config.minimum_pet,
    )

    rolled_back = projector.project(
        provider.select(context),
        requests=(request,),
        fixed_occupancies=(native_hdv,),
        conflict_profile_forbidden_vehicle_ids={request.vehicle_id},
    )
    rolled_back_passage = rolled_back.passage_for(request.vehicle_id)
    assert rolled_back_passage is not None
    assert rolled_back_passage.conflict_profile_speed_cap_mps is None
    assert rolled_back_passage.conflict_profile_predecessor_ids == ()
    assert rolled_back_passage.target_stopline_time == pytest.approx(
        normal_slot.earliest_entry_time
    )


def test_v39_profile_preserves_native_hdv_stopline_order_from_seed73() -> None:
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
            conflict_prediction_acceleration_mps2=2.6,
            planning_horizon_seconds=30.0,
            maximum_delay_seconds=30.0,
            same_lane_headway_seconds=0.8,
            minimum_conflict_occupancy_seconds=1.0,
        ),
    )
    config = JointCoordinationConfig(
        maximum_controlled_icvs=32,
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
        conflict_profile_speed_step_mps=0.5,
        minimum_rolling_profile_speed_mps=0.5,
        maximum_conflict_profile_delay_seconds=8.0,
        maximum_residual_slot_delay_seconds=8.0,
        minimum_conflict_profile_pet_seconds=1.5,
        minimum_hdv_conflict_profile_pet_seconds=3.0,
    )
    request = ICVRequest(
        vehicle_id="veh_00007_S_S",
        movement_id="S_S",
        approach="S",
        turn="S",
        lane_id="-54_1",
        distance_to_stop_line=62.338,
        speed=13.89,
        acceleration=0.0,
        request_time=64.6,
        waiting_time=0.0,
        estimated_arrival_time=71.68797696184305,
        downstream_available=True,
        inside_conflict_zone=False,
    )
    native_hdv = ReservationWindow(
        vehicle_id="veh_00006_E_R",
        movement_id="E_R",
        lane_id="-17#2_0",
        geometry_lane_id="-66_0",
        entry_time=75.02503159531,
        exit_time=81.52503159531,
        natural_entry_time=75.02503159531,
        source="sumo_native_hdv_approach_prediction",
        predicted_entry_speed_mps=5.696364601314044,
    )
    action = JointCoordinationAction(
        simulation_time=67.2,
        intents=(
            VehiclePassageIntent(
                vehicle_id=request.vehicle_id,
                priority=0.0,
                desired_arrival_time=77.84349302038515,
                target_crossing_speed=13.888682568402729,
                flexibility=0.0,
            ),
        ),
        source="seed73_causal_regression",
    )
    projector = V26ResidualCoordinationProjector(manager, config)

    plan = projector.project(
        action,
        requests=(request,),
        fixed_occupancies=(native_hdv,),
    )
    passage = plan.passage_for(request.vehicle_id)

    assert passage is not None
    assert passage.requires_stop is False
    assert passage.conflict_profile_predecessor_ids == (native_hdv.vehicle_id,)
    assert passage.target_stopline_time + 1.0e-9 >= (
        native_hdv.entry_time + config.control_interval_seconds
    )
    assert passage.target_stopline_time < action.intents[0].desired_arrival_time
    assert min(row.pet_seconds for row in plan.conflict_schedule) >= 2.7


def test_v43_seed42_leading_gap_survives_v26_efss_and_transaction() -> None:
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
            conflict_prediction_acceleration_mps2=2.6,
            planning_horizon_seconds=30.0,
            maximum_delay_seconds=30.0,
        ),
    )
    config = JointCoordinationConfig(
        maximum_controlled_icvs=32,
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
        conflict_profile_speed_step_mps=0.1,
        minimum_rolling_profile_speed_mps=0.5,
        maximum_conflict_profile_delay_seconds=8.0,
        maximum_residual_slot_delay_seconds=8.0,
        minimum_conflict_profile_pet_seconds=1.5,
        minimum_hdv_conflict_profile_pet_seconds=2.7,
        minimum_leading_hdv_conflict_profile_pet_seconds=1.5,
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
    nonconflicting_hdv = ReservationWindow(
        vehicle_id="veh_00120_S_S",
        movement_id="S_S",
        lane_id=":82_5_0",
        geometry_lane_id="-54_1",
        entry_time=317.2,
        exit_time=323.7,
        natural_entry_time=317.2,
        predicted_entry_speed_mps=0.9380923732370138,
        source="sumo_native_hdv",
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
    action = ResidualCoordinationAction(
        simulation_time=317.6,
        intents=(
            ResidualVehicleIntent(
                vehicle_id=request.vehicle_id,
                service_priority=0.5038900375366211,
                slot_delay_seconds=0.0,
                speed_residual_mps=0.0,
                target_entry_time=325.39974783745265,
                target_entry_speed_mps=3.716926668579982,
            ),
        ),
        source="seed42_v43_end_to_end_regression",
    )
    projector = V26ResidualCoordinationProjector(manager, config)
    baseline = EarliestFeasibleSafeSlot(
        vehicle_id=request.vehicle_id,
        movement_id=request.movement_id,
        lane_id=request.lane_id,
        earliest_entry_time=325.39974783745265,
        latest_entry_time=330.0,
        baseline_entry_speed_mps=3.716926668579982,
        natural_entry_time=request.estimated_arrival_time,
        requires_stop=False,
        # The ordinary fallback's low terminal speed has a later trajectory
        # witness. It must not become the physical floor of a separately proven
        # high-speed conflict profile.
        trajectory_earliest_entry_time=322.0,
    )
    graph = TransactionalSTGraph(
        manager,
        TransactionalSTGraphConfig(
            traversal_seconds=6.5,
            planning_horizon_seconds=30.0,
            maximum_schedule_delay_seconds=8.0,
            maximum_entries=32,
            control_interval_seconds=0.2,
            comfortable_deceleration_mps2=2.8,
            strict_actor_timing=True,
        ),
    )
    fixed = (internal_hdv, nonconflicting_hdv, future_hdv)
    proposals = projector.conflict_profile_proposals(
        graph=graph,
        action=action,
        requests=(request,),
        efss_by_vehicle={request.vehicle_id: baseline},
        external_windows=fixed,
        committed_windows=(),
        statutory_precedence_pairs=frozenset(),
        service_order_priority_vehicle_ids=frozenset(),
        forbidden_vehicle_ids=frozenset(),
    )
    proposal = proposals.get(request.vehicle_id)

    assert proposal is not None
    assert proposal.predecessor_ids == (internal_hdv.vehicle_id,)
    assert proposal.successor_ids == (future_hdv.vehicle_id,)
    assert proposal.entry_time == pytest.approx(request.estimated_arrival_time)
    assert proposal.minimum_pet_seconds == pytest.approx(2.7)
    assert proposal.successor_minimum_pet_seconds == pytest.approx(1.5)
    transaction = graph.prepare(
        action=action,
        requests=(request,),
        efss_by_vehicle={request.vehicle_id: baseline},
        fixed_windows=fixed,
        conflict_profile_proposals=proposals,
    )
    result = graph.commit(transaction)
    assert result.committed
    assert result.passages[0].conflict_profile_successor_ids == (
        future_hdv.vehicle_id,
    )

    curvature_capped = projector.conflict_profile_proposals(
        graph=graph,
        action=action,
        requests=(request,),
        efss_by_vehicle={request.vehicle_id: baseline},
        external_windows=fixed,
        committed_windows=(),
        statutory_precedence_pairs=frozenset(),
        service_order_priority_vehicle_ids=frozenset(),
        forbidden_vehicle_ids=frozenset(),
        maximum_entry_speed_by_vehicle={
            request.vehicle_id: baseline.baseline_entry_speed_mps
        },
    )
    assert curvature_capped == {}


def test_v107_profile_inserts_between_planned_and_committed_icvs() -> None:
    """A future fixed ICV is a safe successor, not an automatic predecessor."""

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
            conflict_prediction_acceleration_mps2=2.6,
            planning_horizon_seconds=30.0,
            maximum_delay_seconds=30.0,
            same_lane_headway_seconds=0.8,
        ),
    )
    config = JointCoordinationConfig(
        maximum_controlled_icvs=32,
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
        conflict_profile_speed_step_mps=0.1,
        minimum_rolling_profile_speed_mps=0.5,
        maximum_conflict_profile_delay_seconds=8.0,
        maximum_residual_slot_delay_seconds=8.0,
        minimum_conflict_profile_pet_seconds=1.5,
        minimum_hdv_conflict_profile_pet_seconds=2.0,
        minimum_leading_hdv_conflict_profile_pet_seconds=1.5,
        conflict_profile_quantization_guard_seconds=0.2,
    )
    request = ICVRequest(
        vehicle_id="veh_00049_W_S",
        movement_id="W_S",
        approach="W",
        turn="S",
        lane_id="-23_2",
        distance_to_stop_line=67.23264697226803,
        speed=13.722164270356341,
        acceleration=0.0,
        request_time=121.4,
        waiting_time=0.0,
        estimated_arrival_time=132.4407533517187,
        downstream_available=True,
        inside_conflict_zone=False,
    )
    predecessor = CoordinatedVehiclePassage(
        vehicle_id="veh_00032_N_S",
        movement_id="N_S",
        lane_id="-30_1",
        target_stopline_time=128.478733399,
        target_crossing_speed=0.29930555555555566,
        earliest_arrival_time=127.87873339895374,
        latest_no_stop_arrival_time=None,
        requires_stop=False,
        priority=0.52,
        projection_delay_seconds=0.6,
        predicted_stopline_speed=0.29930555555555566,
        conflict_profile_speed_cap_mps=13.89,
        conflict_profile_control_distance_m=21.126,
        conflict_profile_predecessor_ids=("veh_00045_W_L",),
        conflict_profile_minimum_pet_seconds=2.0,
    )
    successor = ReservationWindow(
        vehicle_id="veh_00048_S_S",
        movement_id="S_S",
        lane_id="-54_1",
        entry_time=137.34258685634742,
        exit_time=143.84258685634742,
        natural_entry_time=132.53767807507296,
        predicted_entry_speed_mps=12.148942620318195,
        source="v26_transactional_st_graph",
    )
    predecessor_window = predecessor.as_window(config.traversal_seconds)
    profile = JointCoordinationProjector(manager, config).conflict_profile_proposal(
        request,
        planning_time=127.6,
        earliest=request.estimated_arrival_time,
        blockers=(predecessor_window, successor),
        planned=(predecessor,),
        conflict_predecessor_ids=frozenset({predecessor.vehicle_id}),
        minimum_pet_seconds=1.5,
    )

    assert profile is not None
    assert profile.entry_time == pytest.approx(133.340753352)
    assert profile.speed_cap_mps == pytest.approx(7.49)
    assert profile.control_distance_m == pytest.approx(18.875)
    assert profile.predecessor_ids == (predecessor.vehicle_id,)
    assert profile.successor_ids == (successor.vehicle_id,)
    assert profile.minimum_pet_seconds == pytest.approx(1.7)
    assert profile.successor_minimum_pet_seconds == pytest.approx(1.7)
    candidate = ReservationWindow(
        vehicle_id=request.vehicle_id,
        movement_id=request.movement_id,
        lane_id=request.lane_id,
        entry_time=profile.entry_time,
        exit_time=profile.entry_time + config.traversal_seconds,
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
    assert manager.windows_have_safe_pet(candidate, predecessor_window)
    assert manager.windows_have_safe_pet(candidate, successor)


def test_v27_conflict_profile_tracks_from_upstream_before_commitment() -> None:
    manager = SpatiotemporalReservationManager(
        {"matrix": {}},
        ReservationConfig(planning_horizon_seconds=30.0),
    )
    projector = V26ResidualCoordinationProjector(
        manager,
        JointCoordinationConfig(
            maximum_controlled_icvs=1,
            planning_horizon_seconds=30.0,
            control_interval_seconds=0.2,
        ),
    )
    simulation_time = 170.8
    request = ICVRequest(
        vehicle_id="veh_00040_W_L",
        movement_id="W_L",
        approach="W",
        turn="L",
        lane_id="-70_3",
        distance_to_stop_line=79.614,
        speed=13.89,
        request_time=simulation_time,
        waiting_time=0.0,
        estimated_arrival_time=176.531,
        downstream_available=True,
        inside_conflict_zone=False,
    )
    passage = CoordinatedVehiclePassage(
        vehicle_id=request.vehicle_id,
        movement_id=request.movement_id,
        lane_id=request.lane_id,
        target_stopline_time=180.531,
        target_crossing_speed=13.89,
        earliest_arrival_time=request.estimated_arrival_time,
        latest_no_stop_arrival_time=181.0,
        requires_stop=False,
        priority=0.5,
        projection_delay_seconds=0.0,
        predicted_stopline_speed=6.0,
        conflict_profile_speed_cap_mps=6.0,
        conflict_profile_control_distance_m=12.151,
        conflict_profile_predecessor_ids=("veh_00041_S_L",),
        conflict_profile_fallback_entry_time=181.65,
    )

    command = projector.target_speed(
        passage,
        request,
        simulation_time=simulation_time,
        conflict_profile_committed=False,
    )
    expected_profile = projector.trajectory_planner.command(
        distance_to_entry_m=request.distance_to_stop_line,
        current_speed_mps=request.speed,
        current_acceleration_mps2=0.0,
        remaining_time_seconds=passage.target_stopline_time - simulation_time,
        target_entry_speed_mps=passage.predicted_stopline_speed,
    ).target_speed_mps
    obsolete_late_activation_fallback = projector.trajectory_planner.command(
        distance_to_entry_m=request.distance_to_stop_line,
        current_speed_mps=request.speed,
        current_acceleration_mps2=0.0,
        remaining_time_seconds=(
            passage.conflict_profile_fallback_entry_time - simulation_time
        ),
        target_entry_speed_mps=passage.target_crossing_speed,
    ).target_speed_mps

    assert request.distance_to_stop_line > passage.conflict_profile_control_distance_m
    assert command == pytest.approx(expected_profile)
    assert command != pytest.approx(obsolete_late_activation_fallback)


def test_v79_stopped_restart_commits_one_atomic_hdv_predecessor_profile() -> None:
    matrix = json.loads(
        (PROJECT_ROOT / "data/metadata/junction_82_conflict_matrix.json").read_text(
            encoding="utf-8"
        )
    )
    manager = SpatiotemporalReservationManager(
        matrix,
        ReservationConfig(
            minimum_pet=1.5,
            traversal_seconds=6.5,
            planning_horizon_seconds=30.0,
            maximum_delay_seconds=30.0,
            conflict_point_path_distance_m=52.5,
        ),
    )
    config = JointCoordinationConfig(
        maximum_controlled_icvs=1,
        planning_horizon_seconds=30.0,
        traversal_seconds=6.5,
        control_interval_seconds=0.2,
        conflict_point_profile_enabled=True,
        minimum_conflict_profile_speed_mps=3.0,
        maximum_conflict_profile_speed_mps=13.89,
        conflict_profile_speed_step_mps=0.1,
        minimum_conflict_profile_pet_seconds=1.5,
        minimum_hdv_conflict_profile_pet_seconds=2.0,
        minimum_leading_hdv_conflict_profile_pet_seconds=1.5,
        maximum_conflict_profile_delay_seconds=8.0,
    )
    projector = V26ResidualCoordinationProjector(
        manager,
        config,
        efss_maximum_slot_delay_seconds=8.0,
    )
    request = ICVRequest(
        vehicle_id="stopped_icv",
        movement_id="N_L",
        approach="N",
        turn="L",
        lane_id="-30_3",
        distance_to_stop_line=0.101,
        speed=0.0,
        acceleration=0.0,
        request_time=8.0,
        waiting_time=2.0,
        estimated_arrival_time=10.0,
        downstream_available=True,
        inside_conflict_zone=False,
    )
    predecessor = ReservationWindow(
        vehicle_id="internal_hdv",
        movement_id="E_S",
        lane_id=":82_internal",
        geometry_lane_id="-66_2",
        entry_time=10.0,
        exit_time=15.0,
        natural_entry_time=10.0,
        source="sumo_native_hdv",
        occupancy_is_conflict_interval=True,
        predicted_entry_speed_mps=10.0,
    )
    efss = projector.compute_efss(
        requests=(request,),
        simulation_time=10.0,
        fixed_occupancies=(predecessor,),
    )
    baseline = efss.slots[0]
    action = ResidualCoordinationAction(
        simulation_time=10.0,
        intents=(
            ResidualVehicleIntent(
                vehicle_id=request.vehicle_id,
                service_priority=0.9,
                slot_delay_seconds=0.0,
                speed_residual_mps=0.0,
                target_entry_time=baseline.earliest_entry_time,
                target_entry_speed_mps=baseline.baseline_entry_speed_mps,
            ),
        ),
        source="v79_stopped_restart_regression",
    )
    graph = TransactionalSTGraph(
        manager,
        TransactionalSTGraphConfig(
            traversal_seconds=6.5,
            planning_horizon_seconds=30.0,
            maximum_schedule_delay_seconds=8.0,
            maximum_entries=1,
            control_interval_seconds=0.2,
            comfortable_deceleration_mps2=3.0,
            strict_actor_timing=False,
        ),
    )

    proposals = projector.conflict_profile_proposals(
        graph=graph,
        action=action,
        requests=(request,),
        efss_by_vehicle=efss.by_vehicle_id(),
        external_windows=(predecessor,),
        committed_windows=(),
        statutory_precedence_pairs=frozenset(),
        service_order_priority_vehicle_ids=frozenset(),
        forbidden_vehicle_ids=frozenset(),
    )

    proposal = proposals[request.vehicle_id]
    assert proposal.entry_speed_mps < config.minimum_rolling_profile_speed_mps
    assert proposal.speed_cap_mps >= config.minimum_conflict_profile_speed_mps
    assert proposal.predecessor_ids == (predecessor.vehicle_id,)
    assert proposal.entry_time > baseline.earliest_entry_time
    assert proposal.entry_time - baseline.earliest_entry_time < 0.6
    transaction = graph.prepare(
        action=action,
        requests=(request,),
        efss_by_vehicle=efss.by_vehicle_id(),
        fixed_windows=(predecessor,),
        conflict_profile_proposals=proposals,
    )
    result = graph.commit(transaction)
    assert result.committed
    passage = result.passages[0]
    assert passage.entry_time == pytest.approx(proposal.entry_time)
    assert passage.conflict_profile_predecessor_ids == (predecessor.vehicle_id,)
