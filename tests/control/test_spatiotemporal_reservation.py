from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from src.control.spatiotemporal_reservation import (
    RESERVATION_CANDIDATE_FEATURE_DIMENSION,
    ReservationConfig,
    ReservationPlan,
    ReservationWindow,
    SpatiotemporalReservationManager,
)
from src.phase.grant_manager import GrantManager
from src.phase.icv_request import ICVRequest


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_conflicting_movements_receive_nonoverlapping_time_windows() -> None:
    manager = _manager()
    plan = manager.plan(
        requests=[
            _request("east", "E_L", eta=5.0),
            _request("north", "N_L", eta=5.0),
        ],
        simulation_time=0.0,
    )

    assert len(plan.reservations) == 2
    east, north = plan.reservations
    assert manager.movements_conflict(east.movement_id, north.movement_id)
    assert manager.windows_have_safe_pet(east, north)
    assert north.entry_time >= east.exit_time + 1.5
    assert plan.safe_conflicting_pair_count == 1


def test_naturally_staggered_conflicting_movements_are_not_serialized_at_request_time() -> None:
    manager = _manager()
    plan = manager.plan(
        requests=[
            _request("east", "E_L", eta=2.0),
            _request("north", "N_L", eta=8.0),
        ],
        simulation_time=0.0,
    )

    assert [item.entry_time for item in plan.reservations] == [2.0, 8.0]
    assert all(item.delay_seconds == 0.0 for item in plan.reservations)


def test_hdv_occupancy_is_a_fixed_blocker_not_a_control_target() -> None:
    manager = _manager()
    hdv = ReservationWindow("hdv", "N_L", 4.0, 6.0, 4.0, "sumo_native_hdv")
    plan = manager.plan(
        requests=[_request("icv", "E_L", eta=5.0)],
        simulation_time=0.0,
        fixed_occupancies=[hdv],
    )

    assert plan.reservations[0].entry_time == pytest.approx(7.5)
    assert plan.reservations[0].source == "icv_request"


def test_shifted_slot_outside_rolling_horizon_is_not_committed() -> None:
    manager = _manager()
    blocker = ReservationWindow(
        "hdv", "N_L", 2.0, 12.0, 2.0, "sumo_native_hdv"
    )
    plan = manager.plan(
        requests=[_request("icv", "E_L", eta=2.0)],
        simulation_time=0.0,
        fixed_occupancies=[blocker],
    )

    assert plan.reservations == ()
    assert plan.rejected_vehicle_ids == ("icv",)


def test_same_lane_platoon_uses_headway_without_full_conflict_pet() -> None:
    manager = _manager()
    plan = manager.plan(
        requests=[
            _request("leader", "E_S", eta=5.0),
            _request("follower", "E_S", eta=5.1),
        ],
        simulation_time=0.0,
    )

    leader, follower = plan.reservations
    assert follower.entry_time == pytest.approx(leader.entry_time + 0.8)
    assert follower.entry_time < leader.exit_time + 1.5


def test_same_movement_platoon_uses_headway_across_upstream_lane_ids() -> None:
    manager = _manager()
    leader = replace(
        _request("leader", "N_L", eta=5.0), lane_id="upstream_connector"
    )
    follower = replace(
        _request("follower", "N_L", eta=5.1), lane_id="target_incoming"
    )

    plan = manager.plan(
        requests=[leader, follower],
        simulation_time=0.0,
    )

    first, second = plan.reservations
    assert second.entry_time == pytest.approx(first.entry_time + 0.8)
    assert manager.validate_plan(plan, requests=[leader, follower]).allowed


def test_reservation_grants_are_immediately_valid_but_carry_future_occupancy() -> None:
    request = _request("east", "E_L", eta=5.0)
    reservation = ReservationWindow("east", "E_L", 5.0, 6.8, 5.0)
    manager = GrantManager(validity_seconds=20.0, max_per_movement=6)

    grants = manager.issue_for_reservations(
        reservations=[reservation],
        requests=[request],
        vehicle_types={"east": "ICV"},
        simulation_time=0.0,
        validity_grace_seconds=3.0,
    )

    assert len(grants) == 1
    assert grants[0].valid_at(0.0)
    assert grants[0].phase_id == "reservation_timeline"
    assert grants[0].reserved_entry_time == 5.0
    assert grants[0].reserved_exit_time == 6.8
    assert grants[0].valid_until == pytest.approx(9.8)


def test_conflicting_icvs_can_hold_simultaneous_grants_for_safe_staggered_windows() -> None:
    requests = [
        _request("east", "E_L", eta=5.0),
        _request("north", "N_L", eta=5.0),
    ]
    planner = _manager()
    plan = planner.plan(requests=requests, simulation_time=0.0)
    grants = GrantManager(validity_seconds=20.0, max_per_movement=6).issue_for_reservations(
        reservations=list(plan.reservations),
        requests=requests,
        vehicle_types={"east": "ICV", "north": "ICV"},
        simulation_time=0.0,
        validity_grace_seconds=3.0,
    )

    assert len(grants) == 2
    assert all(grant.valid_at(0.0) for grant in grants)
    assert planner.movements_conflict(grants[0].movement_id, grants[1].movement_id)
    assert planner.windows_have_safe_pet(
        plan.reservations[0], plan.reservations[1]
    )


def test_candidate_plans_are_bounded_feature_encoded_and_hard_validated() -> None:
    manager = _manager()
    requests = [
        _request("east", "E_L", eta=5.0),
        _request("north", "N_L", eta=5.0),
        _request("east_follow", "E_L", eta=5.1),
    ]
    candidates = manager.candidate_plans(
        requests=requests,
        simulation_time=0.0,
        phase_prior_movements=("N_L",),
    )

    assert 1 <= len(candidates) <= 4
    assert len({item.candidate_id for item in candidates}) == len(candidates)
    assert all(
        len(item.feature_vector) == RESERVATION_CANDIDATE_FEATURE_DIMENSION
        for item in candidates
    )
    assert all(0.0 <= value <= 1.0 for item in candidates for value in item.feature_vector)
    assert all(item.feasible for item in candidates)
    assert all(
        manager.validate_plan(item.plan, requests=requests).allowed
        for item in candidates
    )


def test_joint_rolling_horizon_can_expand_plan_capacity() -> None:
    manager = SpatiotemporalReservationManager(
        {},
        ReservationConfig(
            maximum_new_reservations=2,
            planning_horizon_seconds=12.0,
        ),
    )
    requests = [
        _request("first", "E_S", eta=2.0),
        _request("second", "N_S", eta=2.0),
        _request("third", "W_S", eta=2.0),
    ]

    bounded = manager.plan(requests=requests, simulation_time=0.0)
    expanded = manager.plan(
        requests=requests,
        simulation_time=0.0,
        maximum_reservations=3,
    )

    assert len(bounded.reservations) == 2
    assert len(expanded.reservations) == 3
    assert expanded.rejected_vehicle_ids == ()
    features = manager.encode_plan_features(
        expanded,
        requests=requests,
        simulation_time=0.0,
        maximum_reservations=3,
    )
    assert features[0] == pytest.approx(1.0)


def test_candidate_plans_deduplicate_schedule_equivalent_iteration_orders() -> None:
    manager = _manager()
    requests = [
        replace(
            _request("later_left", "W_L", eta=5.0), lane_id="edge_W_1"
        ),
        replace(
            _request("earlier_straight", "W_S", eta=4.0), lane_id="edge_W_2"
        ),
    ]

    candidates = manager.candidate_plans(
        requests=requests,
        simulation_time=0.0,
        phase_prior_movements=("W_L",),
    )

    assert len(candidates) == 1
    assert {item.vehicle_id for item in candidates[0].plan.reservations} == {
        "later_left",
        "earlier_straight",
    }


def test_plan_validator_rejects_conflicting_overlapping_windows() -> None:
    manager = _manager()
    requests = [
        _request("east", "E_L", eta=5.0),
        _request("north", "N_L", eta=5.0),
    ]
    unsafe = ReservationPlan(
        reservations=(
            ReservationWindow("east", "E_L", 5.0, 6.8, 5.0, lane_id="edge_E_0"),
            ReservationWindow("north", "N_L", 5.2, 7.0, 5.0, lane_id="edge_N_0"),
        ),
        rejected_vehicle_ids=(),
        maximum_delay_seconds=0.2,
        safe_conflicting_pair_count=0,
    )

    result = manager.validate_plan(unsafe, requests=requests)

    assert not result.allowed
    assert "minimum_pet_violation" in result.rejection_reasons


def test_lane_specific_conflict_points_allow_shorter_stop_line_separation() -> None:
    manager = _geometry_manager()
    requests = [
        replace(_request("early_point", "E_S", eta=5.0), lane_id="lane_a"),
        replace(_request("late_point", "N_S", eta=5.0), lane_id="lane_b"),
    ]

    plan = manager.plan(requests=requests, simulation_time=0.0)

    first, second = plan.reservations
    assert first.entry_time == pytest.approx(5.0)
    assert second.entry_time == pytest.approx(5.0)
    assert manager.windows_have_safe_pet(first, second)


def test_full_merge_lock_serializes_shared_outgoing_lane() -> None:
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
            full_merge_interval_lock=True,
        ),
    )
    north_left = ReservationWindow(
        "north_left",
        "N_L",
        10.0,
        16.5,
        10.0,
        "test",
        lane_id="-30_3",
        predicted_entry_speed_mps=9.13,
    )
    west_straight = ReservationWindow(
        "west_straight",
        "W_S",
        10.1,
        16.6,
        10.1,
        "test",
        lane_id="-23_2",
        predicted_entry_speed_mps=13.89,
    )

    assert manager.pair_conflict_intervals(north_left, west_straight) == (
        ((10.0, 16.5), (10.1, 16.6)),
    )
    assert not manager.windows_have_safe_pet(north_left, west_straight)


def test_approaching_hdv_prediction_uses_conflict_point_not_full_junction() -> None:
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
            conflict_occupancy_seconds=1.5,
            conflict_point_path_distance_m=52.5,
            conflict_prediction_acceleration_mps2=2.6,
            minimum_conflict_occupancy_seconds=1.0,
        ),
    )
    approaching_hdv = ReservationWindow(
        vehicle_id="hdv",
        movement_id="E_L",
        lane_id="-66_3",
        entry_time=74.564,
        exit_time=81.064,
        natural_entry_time=74.564,
        source="sumo_native_hdv_approach_prediction",
        predicted_entry_speed_mps=12.882,
    )

    icv_entry = manager.next_safe_entry(
        movement_id="S_L",
        lane_id="-54_3",
        initial_entry=76.4,
        blockers=(approaching_hdv,),
        candidate_vehicle_id="icv",
        predicted_entry_speed_mps=0.3,
    )
    icv = ReservationWindow(
        vehicle_id="icv",
        movement_id="S_L",
        lane_id="-54_3",
        entry_time=icv_entry,
        exit_time=icv_entry + 6.5,
        natural_entry_time=icv_entry,
        predicted_entry_speed_mps=0.3,
    )

    assert icv_entry == pytest.approx(77.7123064454)
    assert icv_entry < approaching_hdv.exit_time
    assert manager.windows_have_safe_pet(icv, approaching_hdv)


def test_unmatched_lane_pair_skips_an_aggregate_movement_conflict() -> None:
    manager = _geometry_manager()
    requests = [
        replace(_request("crossing", "E_S", eta=5.0), lane_id="lane_a"),
        replace(_request("other_lane", "N_S", eta=5.0), lane_id="lane_b_other"),
    ]

    plan = manager.plan(requests=requests, simulation_time=0.0)

    assert [item.entry_time for item in plan.reservations] == [5.0, 5.0]
    assert manager.windows_have_safe_pet(*plan.reservations)


def test_unknown_lane_falls_back_to_conservative_conflict_window() -> None:
    manager = _geometry_manager()
    left = ReservationWindow("left", "E_S", 5.0, 11.5, 5.0)
    right = ReservationWindow("right", "N_S", 5.0, 11.5, 5.0)

    assert not manager.windows_have_safe_pet(left, right)


def test_pair_specific_pet_does_not_mutate_the_global_safety_margin() -> None:
    manager = _manager()
    left = ReservationWindow(
        "left", "E_L", 5.0, 6.0, 5.0, occupancy_is_conflict_interval=True
    )
    right = ReservationWindow(
        "right", "N_L", 7.6, 8.6, 7.6, occupancy_is_conflict_interval=True
    )

    assert manager.config.minimum_pet == pytest.approx(1.5)
    assert manager.windows_have_safe_pet(left, right)
    assert not manager.windows_have_safe_pet(left, right, minimum_pet=2.0)
    assert manager.config.minimum_pet == pytest.approx(1.5)
    with pytest.raises(ValueError, match="minimum_pet"):
        manager.windows_have_safe_pet(left, right, minimum_pet=-0.1)


def test_profile_pet_applies_only_to_the_transactional_predecessor_pair() -> None:
    matrix = {
        "E_L": {"N_L": {"conflict": True}},
        "N_L": {"E_L": {"conflict": True}},
    }
    manager = SpatiotemporalReservationManager(
        matrix,
        ReservationConfig(minimum_pet=2.7, traversal_seconds=1.0),
    )
    predecessor = ReservationWindow(
        "hdv",
        "N_L",
        5.0,
        6.0,
        5.0,
        occupancy_is_conflict_interval=True,
    )
    profiled_follower = ReservationWindow(
        "icv",
        "E_L",
        8.1,
        9.1,
        8.1,
        occupancy_is_conflict_interval=True,
        conflict_profile_speed_cap_mps=10.0,
        conflict_profile_control_distance_m=20.0,
        conflict_profile_predecessor_ids=("hdv",),
        conflict_profile_minimum_pet_seconds=2.0,
    )

    assert manager.minimum_pet_for_pair(profiled_follower, predecessor) == pytest.approx(
        2.0
    )
    assert manager.windows_have_safe_pet(profiled_follower, predecessor)

    ordinary_follower = replace(
        profiled_follower,
        conflict_profile_speed_cap_mps=None,
        conflict_profile_control_distance_m=0.0,
        conflict_profile_predecessor_ids=(),
        conflict_profile_minimum_pet_seconds=None,
    )
    unrelated_follower = replace(
        profiled_follower,
        conflict_profile_predecessor_ids=("another_hdv",),
    )
    assert not manager.windows_have_safe_pet(ordinary_follower, predecessor)
    assert not manager.windows_have_safe_pet(unrelated_follower, predecessor)
    assert manager.config.minimum_pet == pytest.approx(2.7)


def test_profile_successor_pet_opens_only_the_declared_leading_gap() -> None:
    matrix = {
        "E_S": {"N_S": {"conflict": True}},
        "N_S": {"E_S": {"conflict": True}},
    }
    manager = SpatiotemporalReservationManager(
        matrix,
        ReservationConfig(minimum_pet=2.7, traversal_seconds=1.0),
    )
    future_hdv = ReservationWindow(
        "hdv",
        "N_S",
        2.51,
        3.51,
        2.51,
        occupancy_is_conflict_interval=True,
    )
    leading_icv = ReservationWindow(
        "icv",
        "E_S",
        0.0,
        1.0,
        0.0,
        occupancy_is_conflict_interval=True,
        conflict_profile_speed_cap_mps=10.0,
        conflict_profile_control_distance_m=20.0,
        conflict_profile_successor_ids=(future_hdv.vehicle_id,),
        conflict_profile_successor_minimum_pet_seconds=1.5,
    )

    assert manager.minimum_pet_for_pair(leading_icv, future_hdv) == pytest.approx(1.5)
    assert manager.windows_have_safe_pet(leading_icv, future_hdv)
    assert not manager.windows_have_safe_pet(
        leading_icv, future_hdv, minimum_pet=2.7
    )
    unrelated = replace(
        leading_icv,
        conflict_profile_successor_ids=("another_hdv",),
    )
    assert not manager.windows_have_safe_pet(unrelated, future_hdv)


def test_profile_speed_cap_does_not_leak_to_unrelated_downstream_merge() -> None:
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
            maximum_delay_seconds=30.0,
            planning_horizon_seconds=30.0,
            conflict_entry_offset_seconds=3.8,
            conflict_occupancy_seconds=1.5,
            conflict_point_path_distance_m=52.5,
            conflict_prediction_acceleration_mps2=2.6,
            conflict_prediction_speed_limit_mps=13.89,
            conflict_vehicle_length_m=5.0,
            conflict_clearance_buffer_m=1.0,
            minimum_conflict_occupancy_seconds=1.0,
        ),
    )
    earlier_profiled_straight = ReservationWindow(
        vehicle_id="veh_00174_S_S",
        movement_id="S_S",
        lane_id="-54_1",
        entry_time=492.130396413,
        exit_time=498.630396413,
        natural_entry_time=486.5745806347133,
        source="v26_transactional_st_graph",
        predicted_entry_speed_mps=4.89,
        conflict_profile_speed_cap_mps=4.89,
        conflict_profile_control_distance_m=21.494,
        conflict_profile_predecessor_ids=("veh_00176_E_L", "veh_00180_E_L"),
        conflict_profile_minimum_pet_seconds=2.7,
    )
    later_right_turn = ReservationWindow(
        vehicle_id="veh_00181_E_R",
        movement_id="E_R",
        lane_id="-66_0",
        entry_time=492.97177674463103,
        exit_time=499.47177674463103,
        natural_entry_time=491.50611951043913,
        source="v26_transactional_st_graph",
        predicted_entry_speed_mps=9.241508774536877,
    )

    # This is the exact v36 seed-13 collision pair.  The S_S profile ends at
    # 21.494 m and names only two E_L predecessors, so it cannot slow the S_S
    # prediction at the unrelated 52.46 m E_R merge.
    assert not manager.windows_have_safe_pet(later_right_turn, earlier_profiled_straight)
    safe_entry = manager.next_safe_entry(
        movement_id=later_right_turn.movement_id,
        lane_id=later_right_turn.lane_id,
        initial_entry=later_right_turn.entry_time,
        blockers=(earlier_profiled_straight,),
        candidate_vehicle_id=later_right_turn.vehicle_id,
        predicted_entry_speed_mps=later_right_turn.predicted_entry_speed_mps,
    )
    assert safe_entry > later_right_turn.entry_time + 1.0e-6


def test_explicit_occupancy_uses_preserved_incoming_lane_geometry() -> None:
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
        ),
    )
    follower = ReservationWindow(
        "follower",
        "N_L",
        405.6,
        412.1,
        405.1,
        lane_id="-30_3",
        predicted_entry_speed_mps=5.0,
        conflict_profile_speed_cap_mps=5.0,
    )
    internal_predecessor = ReservationWindow(
        "predecessor",
        "S_S",
        405.66,
        406.66,
        403.45,
        source="icv_inside_intersection",
        lane_id=":82_5_1",
        occupancy_is_conflict_interval=True,
    )

    assert manager.pair_conflict_path_distances(
        follower, internal_predecessor
    ) == ((24.221, 29.789), (17.072, 35.917))

    resolved = replace(internal_predecessor, geometry_lane_id="-54_2")
    assert manager.pair_conflict_path_distances(follower, resolved) == (
        (17.072, 35.917),
    )
    assert len(manager.pair_conflict_intervals(follower, resolved)) == 1


def test_entry_speed_uses_kinematic_conflict_point_occupancy() -> None:
    manager = _geometry_manager()
    slow = ReservationWindow(
        "slow",
        "E_S",
        5.0,
        11.5,
        5.0,
        lane_id="lane_a",
        predicted_entry_speed_mps=0.0,
    )
    fast = replace(slow, vehicle_id="fast", predicted_entry_speed_mps=10.0)
    foe = ReservationWindow(
        "foe",
        "N_S",
        5.0,
        11.5,
        5.0,
        lane_id="lane_b",
        predicted_entry_speed_mps=8.0,
    )

    slow_interval = manager.pair_conflict_intervals(slow, foe)[0][0]
    fast_interval = manager.pair_conflict_intervals(fast, foe)[0][0]

    assert fast_interval[0] < slow_interval[0]
    assert slow_interval[1] - slow_interval[0] >= 1.0
    assert fast_interval[1] - fast_interval[0] >= 1.0


def test_entry_delay_shifts_kinematic_conflict_occupancy() -> None:
    manager = _geometry_manager()
    base = ReservationWindow(
        "base",
        "E_S",
        5.0,
        11.5,
        5.0,
        lane_id="lane_a",
        predicted_entry_speed_mps=0.0,
    )
    delayed = replace(
        base,
        vehicle_id="delayed",
        predicted_entry_delay_seconds=0.8,
    )
    foe = ReservationWindow(
        "foe",
        "N_S",
        12.0,
        18.5,
        12.0,
        lane_id="lane_b",
        predicted_entry_speed_mps=8.0,
    )

    base_interval = manager.pair_conflict_intervals(base, foe)[0][0]
    delayed_interval = manager.pair_conflict_intervals(delayed, foe)[0][0]

    assert delayed_interval[0] == pytest.approx(base_interval[0] + 0.8)
    assert delayed_interval[1] == pytest.approx(base_interval[1] + 0.8)


def _geometry_manager() -> SpatiotemporalReservationManager:
    relation = {
        "conflict": True,
        "geometry_evidence": {
            "incoming_lanes_a": ["lane_a"],
            "incoming_lanes_b": ["lane_b", "lane_b_other"],
            "crossing_points": [
                {
                    "distance_from_stop_line_a_m": 5.0,
                    "distance_from_stop_line_b_m": 45.0,
                    "incoming_lanes_a": ["lane_a"],
                    "incoming_lanes_b": ["lane_b"],
                }
            ],
            "merge_points": [],
        },
    }
    mirrored = {
        "conflict": True,
        "geometry_evidence": {
            "incoming_lanes_a": ["lane_b", "lane_b_other"],
            "incoming_lanes_b": ["lane_a"],
            "crossing_points": [
                {
                    "distance_from_stop_line_a_m": 45.0,
                    "distance_from_stop_line_b_m": 5.0,
                    "incoming_lanes_a": ["lane_b"],
                    "incoming_lanes_b": ["lane_a"],
                }
            ],
            "merge_points": [],
        },
    }
    return SpatiotemporalReservationManager(
        {"E_S": {"N_S": relation}, "N_S": {"E_S": mirrored}},
        ReservationConfig(
            minimum_pet=2.0,
            traversal_seconds=6.5,
            conflict_entry_offset_seconds=3.8,
            conflict_occupancy_seconds=1.5,
            conflict_point_path_distance_m=52.5,
            planning_horizon_seconds=12.0,
        ),
    )


def _manager() -> SpatiotemporalReservationManager:
    matrix = json.loads(
        (PROJECT_ROOT / "data/metadata/junction_82_conflict_matrix.json").read_text(
            encoding="utf-8"
        )
    )
    return SpatiotemporalReservationManager(
        matrix,
        ReservationConfig(
            minimum_pet=1.5,
            traversal_seconds=1.8,
            maximum_delay_seconds=12.0,
            maximum_new_reservations=8,
            planning_horizon_seconds=12.0,
        ),
    )


def _request(vehicle_id: str, movement_id: str, *, eta: float) -> ICVRequest:
    approach, turn = movement_id.split("_")
    return ICVRequest(
        vehicle_id=vehicle_id,
        movement_id=movement_id,
        approach=approach,
        turn=turn,
        lane_id=f"edge_{approach}_0",
        distance_to_stop_line=30.0,
        speed=8.0,
        request_time=0.0,
        waiting_time=0.0,
        estimated_arrival_time=eta,
        downstream_available=True,
        inside_conflict_zone=False,
    )
