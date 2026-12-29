from __future__ import annotations

from dataclasses import replace

import numpy as np

from src.control.efss_residual import (
    EFSSConfig,
    FeasibleSetResidualCodec,
    ResidualCoordinationAction,
    ResidualVehicleIntent,
    compute_earliest_feasible_safe_slots,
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
from src.phase.icv_request import ICVRequest


def _manager() -> SpatiotemporalReservationManager:
    matrix = {
        "matrix": {
            "E_S": {"S_S": {"conflict": True}},
            "S_S": {"E_S": {"conflict": True}},
        }
    }
    return SpatiotemporalReservationManager(
        matrix,
        ReservationConfig(
            minimum_pet=2.7,
            traversal_seconds=6.5,
            planning_horizon_seconds=30.0,
            maximum_delay_seconds=8.0,
            same_lane_headway_seconds=0.8,
        ),
    )


def _request(vehicle_id: str, movement_id: str, lane_id: str, eta: float) -> ICVRequest:
    approach, turn = movement_id.split("_")
    return ICVRequest(
        vehicle_id=vehicle_id,
        movement_id=movement_id,
        approach=approach,
        turn=turn,
        lane_id=lane_id,
        distance_to_stop_line=20.0,
        speed=6.0,
        request_time=260.0,
        waiting_time=0.0,
        estimated_arrival_time=eta,
        downstream_available=True,
        inside_conflict_zone=False,
    )


def test_seed42_style_internal_occupancy_is_shifted_without_runtime_error() -> None:
    manager = _manager()
    request = _request("veh_00073_S_S", "S_S", "-54_1", 274.0041355148137)
    internal = ReservationWindow(
        vehicle_id="veh_00075_E_S",
        movement_id="E_S",
        lane_id=":82_1_0",
        entry_time=273.8,
        exit_time=274.8,
        natural_entry_time=273.8,
        source="icv_inside_intersection",
        occupancy_is_conflict_interval=True,
    )
    efss_config = EFSSConfig(maximum_controlled_icvs=1)
    efss = compute_earliest_feasible_safe_slots(
        requests=(request,),
        simulation_time=273.0,
        fixed_occupancies=(internal,),
        reservation_manager=manager,
        config=efss_config,
    ).by_vehicle_id()
    action = FeasibleSetResidualCodec(efss_config).decode(
        np.asarray([1.0, 0.0, 0.5], np.float32),
        slot_vehicle_ids=(request.vehicle_id,),
        efss_by_vehicle=efss,
        simulation_time=273.0,
        source="v26_test_actor",
    )
    graph = TransactionalSTGraph(
        manager,
        TransactionalSTGraphConfig(
            traversal_seconds=6.5,
            planning_horizon_seconds=30.0,
            maximum_schedule_delay_seconds=8.0,
            maximum_entries=1,
        ),
    )

    transaction = graph.prepare(
        action=action,
        requests=(request,),
        efss_by_vehicle=efss,
        fixed_windows=(internal,),
    )
    result = graph.commit(transaction)

    assert result.committed
    assert not result.violations
    assert result.passages[0].entry_time >= 277.5
    assert manager.windows_have_safe_pet(
        internal,
        result.passages[0].as_window(),
    )


def test_transaction_rolls_back_all_staged_windows_on_revalidation_failure() -> None:
    manager = _manager()
    request = _request("icv", "S_S", "south", 5.0)
    efss_config = EFSSConfig(maximum_controlled_icvs=1)
    efss = compute_earliest_feasible_safe_slots(
        requests=(request,),
        simulation_time=0.0,
        fixed_occupancies=(),
        reservation_manager=manager,
        config=efss_config,
    ).by_vehicle_id()
    action = FeasibleSetResidualCodec(efss_config).decode(
        np.asarray([1.0, 0.0, 0.5], np.float32),
        slot_vehicle_ids=("icv",),
        efss_by_vehicle=efss,
        simulation_time=0.0,
        source="actor",
    )
    graph = TransactionalSTGraph(manager)
    transaction = graph.prepare(
        action=action,
        requests=(request,),
        efss_by_vehicle=efss,
    )
    graph._version += 1

    result = graph.commit(transaction)

    assert not result.committed
    assert result.status == "stale_snapshot_rollback"
    assert not result.passages


def test_service_debt_protection_precedes_learned_absolute_preference() -> None:
    manager = _manager()
    protected = _request("protected", "E_S", "east", 266.0)
    protected = replace(protected, waiting_time=5.0)
    unprotected = _request("unprotected", "S_S", "south", 265.0)
    action = ResidualCoordinationAction(
        simulation_time=265.0,
        source="test",
        intents=(
            ResidualVehicleIntent(
                vehicle_id="protected",
                service_priority=0.0,
                slot_delay_seconds=0.0,
                speed_residual_mps=0.0,
                target_entry_time=266.0,
                target_entry_speed_mps=6.0,
            ),
            ResidualVehicleIntent(
                vehicle_id="unprotected",
                service_priority=1.0,
                slot_delay_seconds=0.0,
                speed_residual_mps=0.0,
                target_entry_time=265.0,
                target_entry_speed_mps=6.0,
            ),
        ),
    )
    graph = TransactionalSTGraph(manager)

    ordered = graph.ordered_intents(
        action.intents,
        simulation_time=265.0,
        request_by_id={
            protected.vehicle_id: protected,
            unprotected.vehicle_id: unprotected,
        },
    )

    assert [intent.vehicle_id for intent in ordered] == [
        "protected",
        "unprotected",
    ]


def test_priority_residual_changes_flexible_conflicting_icv_order() -> None:
    manager = _manager()
    natural_first = _request("natural_first", "E_S", "east", 266.0)
    learned_first = _request("learned_first", "S_S", "south", 267.0)
    requests = (natural_first, learned_first)
    config = EFSSConfig(maximum_controlled_icvs=2)
    efss = compute_earliest_feasible_safe_slots(
        requests=requests,
        simulation_time=265.0,
        fixed_occupancies=(),
        reservation_manager=manager,
        config=config,
    ).by_vehicle_id()
    codec = FeasibleSetResidualCodec(config)
    neutral = codec.decode(
        np.asarray([0.5, 0.0, 0.0, 0.5, 0.0, 0.0], np.float32),
        slot_vehicle_ids=("natural_first", "learned_first"),
        efss_by_vehicle=efss,
        simulation_time=265.0,
        source="neutral",
    )
    reversed_preference = codec.decode(
        np.asarray([0.0, 0.0, 0.0, 1.0, 0.0, 0.0], np.float32),
        slot_vehicle_ids=("natural_first", "learned_first"),
        efss_by_vehicle=efss,
        simulation_time=265.0,
        source="actor",
    )
    graph = TransactionalSTGraph(manager)
    request_by_id = {request.vehicle_id: request for request in requests}

    neutral_order = graph.ordered_intents(
        neutral.intents,
        simulation_time=265.0,
        request_by_id=request_by_id,
    )
    learned_order = graph.ordered_intents(
        reversed_preference.intents,
        simulation_time=265.0,
        request_by_id=request_by_id,
    )

    assert [intent.vehicle_id for intent in neutral_order] == [
        "natural_first",
        "learned_first",
    ]
    assert [intent.vehicle_id for intent in learned_order] == [
        "learned_first",
        "natural_first",
    ]


def test_same_movement_across_lane_segments_preserves_physical_order() -> None:
    manager = _manager()
    leader = replace(
        _request("leader", "N_L", "-30_3", 266.0),
        distance_to_stop_line=0.1,
    )
    follower = replace(
        _request("follower", "N_L", "-19_3", 267.0),
        distance_to_stop_line=12.0,
    )
    intents = (
        ResidualVehicleIntent(
            vehicle_id="leader",
            service_priority=0.0,
            slot_delay_seconds=0.0,
            speed_residual_mps=0.0,
            target_entry_time=266.0,
            target_entry_speed_mps=6.0,
        ),
        ResidualVehicleIntent(
            vehicle_id="follower",
            service_priority=1.0,
            slot_delay_seconds=0.0,
            speed_residual_mps=0.0,
            target_entry_time=267.0,
            target_entry_speed_mps=6.0,
        ),
    )
    graph = TransactionalSTGraph(manager)

    ordered = graph.ordered_intents(
        intents,
        simulation_time=265.0,
        request_by_id={"leader": leader, "follower": follower},
    )

    assert manager.same_entry_stream("N_L", "-30_3", "N_L", "-19_3")
    assert [intent.vehicle_id for intent in ordered] == ["leader", "follower"]


def test_same_movement_across_lane_segments_enforces_entry_headway() -> None:
    manager = _manager()
    graph = TransactionalSTGraph(manager)
    windows = (
        ReservationWindow(
            vehicle_id="leader",
            movement_id="N_L",
            lane_id="-30_3",
            entry_time=10.0,
            exit_time=16.5,
            natural_entry_time=10.0,
        ),
        ReservationWindow(
            vehicle_id="follower",
            movement_id="N_L",
            lane_id="-19_3",
            entry_time=10.2,
            exit_time=16.7,
            natural_entry_time=10.2,
        ),
    )

    violations = graph._violations(windows, controlled_ids={"leader", "follower"})

    assert [violation.reason for violation in violations] == [
        "same_lane_headway_violation"
    ]



