from __future__ import annotations

import numpy as np
import pytest

from src.control.efss_residual import (
    EFSSConfig,
    FeasibleSetResidualCodec,
    compute_earliest_feasible_safe_slots,
)
from src.control.spatiotemporal_reservation import (
    ReservationConfig,
    ReservationWindow,
    SpatiotemporalReservationManager,
)
from src.phase.icv_request import ICVRequest


def _request(vehicle_id: str, *, eta: float = 5.0) -> ICVRequest:
    return ICVRequest(
        vehicle_id=vehicle_id,
        movement_id="E_S",
        approach="E",
        turn="S",
        lane_id="east_1",
        distance_to_stop_line=40.0,
        speed=8.0,
        request_time=0.0,
        waiting_time=0.0,
        estimated_arrival_time=eta,
        downstream_available=True,
        inside_conflict_zone=False,
    )


def _manager() -> SpatiotemporalReservationManager:
    return SpatiotemporalReservationManager(
        {
            "matrix": {
                "E_S": {"N_S": {"conflict": True}},
                "N_S": {"E_S": {"conflict": True}},
            }
        },
        ReservationConfig(
            minimum_pet=2.0,
            traversal_seconds=6.5,
            planning_horizon_seconds=30.0,
            maximum_delay_seconds=8.0,
        ),
    )


def test_efss_is_computed_before_policy_residual() -> None:
    request = _request("icv")
    fixed = ReservationWindow(
        vehicle_id="hdv",
        movement_id="N_S",
        lane_id="north_1",
        entry_time=5.0,
        exit_time=7.0,
        natural_entry_time=5.0,
        source="sumo_native_hdv",
        occupancy_is_conflict_interval=True,
    )
    config = EFSSConfig(maximum_controlled_icvs=2)

    result = compute_earliest_feasible_safe_slots(
        requests=(request,),
        simulation_time=0.0,
        fixed_occupancies=(fixed,),
        reservation_manager=_manager(),
        config=config,
    )

    assert not result.rejections
    assert result.slots[0].earliest_entry_time >= 9.0


def test_efss_honors_pair_specific_nonblocking_occupancy() -> None:
    request = _request("icv")
    fixed = ReservationWindow(
        vehicle_id="yielding_hdv",
        movement_id="N_S",
        lane_id="north_1",
        entry_time=5.0,
        exit_time=7.0,
        natural_entry_time=5.0,
        source="sumo_native_hdv",
        occupancy_is_conflict_interval=True,
        nonblocking_vehicle_ids=frozenset({request.vehicle_id}),
    )

    result = compute_earliest_feasible_safe_slots(
        requests=(request,),
        simulation_time=0.0,
        fixed_occupancies=(fixed,),
        reservation_manager=_manager(),
        config=EFSSConfig(maximum_controlled_icvs=2),
    )
    unblocked = compute_earliest_feasible_safe_slots(
        requests=(request,),
        simulation_time=0.0,
        fixed_occupancies=(),
        reservation_manager=_manager(),
        config=EFSSConfig(maximum_controlled_icvs=2),
    )

    assert not result.rejections
    assert result.slots[0].earliest_entry_time == pytest.approx(
        unblocked.slots[0].earliest_entry_time
    )
    assert result.slots[0].earliest_entry_time < request.estimated_arrival_time


def test_residual_codec_bounds_delay_and_speed_inside_efss() -> None:
    request = _request("icv")
    config = EFSSConfig(maximum_controlled_icvs=2, maximum_slot_delay_seconds=8.0)
    efss = compute_earliest_feasible_safe_slots(
        requests=(request,),
        simulation_time=0.0,
        fixed_occupancies=(),
        reservation_manager=_manager(),
        config=config,
    ).by_vehicle_id()
    codec = FeasibleSetResidualCodec(config)
    raw = np.asarray([0.9, 0.5, 1.0, 0.0, 0.0, 0.0], np.float32)

    decoded = codec.decode(
        raw,
        slot_vehicle_ids=("icv", None),
        efss_by_vehicle=efss,
        simulation_time=0.0,
        source="test_actor",
    )

    assert codec.action_dimension == 6
    intent = decoded.intents[0]
    assert efss["icv"].baseline_service_priority == pytest.approx(0.5)
    assert intent.service_priority == pytest.approx(0.62)
    assert intent.slot_delay_seconds == pytest.approx(4.0)
    assert intent.target_entry_time == pytest.approx(
        efss["icv"].earliest_entry_time + 4.0
    )
    assert intent.speed_residual_mps == pytest.approx(-2.0)
    encoded, mask = codec.encode(
        decoded,
        slot_vehicle_ids=("icv", None),
        efss_by_vehicle=efss,
    )
    np.testing.assert_allclose(encoded, raw, atol=1.0e-6)
    np.testing.assert_array_equal(mask, np.asarray([1.0, 0.0], np.float32))


def test_bounded_priority_residual_can_select_unprotected_service_order() -> None:
    older = _request("older", eta=5.0)
    newer = _request("newer", eta=6.0)
    config = EFSSConfig(maximum_controlled_icvs=2)
    efss = compute_earliest_feasible_safe_slots(
        requests=(older, newer),
        simulation_time=0.0,
        fixed_occupancies=(),
        reservation_manager=_manager(),
        config=config,
    ).by_vehicle_id()

    decoded = FeasibleSetResidualCodec(config).decode(
        np.asarray([0.0, 0.0, 0.0, 1.0, 0.0, 0.0], np.float32),
        slot_vehicle_ids=("older", "newer"),
        efss_by_vehicle=efss,
        simulation_time=0.0,
        source="test_actor",
    )

    priorities = {
        intent.vehicle_id: intent.service_priority for intent in decoded.intents
    }
    assert efss["older"].baseline_service_priority == pytest.approx(0.5)
    assert efss["newer"].baseline_service_priority == pytest.approx(0.5)
    assert priorities["older"] == pytest.approx(0.35)
    assert priorities["newer"] == pytest.approx(0.65)


def test_sub_control_resolution_residuals_decode_to_exact_efss_baseline() -> None:
    request = _request("icv")
    config = EFSSConfig(maximum_controlled_icvs=1)
    efss = compute_earliest_feasible_safe_slots(
        requests=(request,),
        simulation_time=0.0,
        fixed_occupancies=(),
        reservation_manager=_manager(),
        config=config,
    ).by_vehicle_id()
    codec = FeasibleSetResidualCodec(config)

    decoded = codec.decode(
        np.asarray([0.5, 0.0125, 0.025], np.float32),
        slot_vehicle_ids=("icv",),
        efss_by_vehicle=efss,
        simulation_time=0.0,
        source="resolution_test_actor",
    )

    intent = decoded.intents[0]
    assert intent.slot_delay_seconds == 0.0
    assert intent.speed_residual_mps == 0.0
    assert intent.target_entry_time == efss["icv"].earliest_entry_time
    assert intent.target_entry_speed_mps == efss["icv"].baseline_entry_speed_mps
    encoded, mask = codec.encode(
        decoded,
        slot_vehicle_ids=("icv",),
        efss_by_vehicle=efss,
    )
    np.testing.assert_allclose(encoded, np.asarray([0.5, 0.0, 0.0], np.float32))
    np.testing.assert_array_equal(mask, np.asarray([1.0], np.float32))
