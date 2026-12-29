from __future__ import annotations

import pytest

from src.control.dreamer_motion_controller import DreamerMotionController


class _VehicleAPI:
    def __init__(self, speed: float = 5.0) -> None:
        self.speed = speed
        self.commands: list[tuple[str, float, float]] = []
        self.resume_calls: list[str] = []

    def getSpeed(self, vehicle_id: str) -> float:
        del vehicle_id
        return self.speed

    def resume(self, vehicle_id: str) -> None:
        self.resume_calls.append(vehicle_id)

    def slowDown(self, vehicle_id: str, speed: float, duration: float) -> None:
        self.commands.append((vehicle_id, speed, duration))


class _Libsumo:
    def __init__(self, speed: float = 5.0) -> None:
        self.vehicle = _VehicleAPI(speed)


def test_accelerate_is_limited_by_acceleration_and_speed_limit() -> None:
    libsumo = _Libsumo(speed=5.0)
    controller = DreamerMotionController(decision_interval=0.2, maximum_acceleration=3.0)
    result = controller.apply(
        libsumo,
        vehicle_id="icv_1",
        motion_action="ACCELERATE",
        speed_limit=5.4,
        downstream_available=True,
        leader_gap=None,
        minimum_leader_gap=6.0,
    )
    assert result.applied
    assert result.target_speed == pytest.approx(5.4)
    assert libsumo.vehicle.commands == [("icv_1", pytest.approx(5.4), 0.2)]
    assert libsumo.vehicle.resume_calls == []


def test_blocked_downstream_never_sends_motion_command() -> None:
    libsumo = _Libsumo()
    result = DreamerMotionController(decision_interval=0.2).apply(
        libsumo,
        vehicle_id="icv_1",
        motion_action="KEEP",
        speed_limit=13.89,
        downstream_available=False,
        leader_gap=None,
        minimum_leader_gap=6.0,
    )
    assert result.fallback_required
    assert libsumo.vehicle.commands == []


def test_low_leader_gap_is_delegated_to_sumo_longitudinal_safety() -> None:
    libsumo = _Libsumo(speed=5.0)
    result = DreamerMotionController(decision_interval=0.2).apply(
        libsumo,
        vehicle_id="icv_1",
        motion_action="ACCELERATE",
        speed_limit=13.89,
        downstream_available=True,
        leader_gap=3.0,
        minimum_leader_gap=6.0,
        delegate_leader_gap_to_sumo=True,
    )
    assert result.applied
    assert not result.fallback_required
    assert result.reason_code == "bounded_discrete_action_with_sumo_leader_safety"
    assert libsumo.vehicle.commands


def test_keep_tracks_reservation_reference_with_acceleration_bound() -> None:
    libsumo = _Libsumo(speed=5.0)
    result = DreamerMotionController(
        decision_interval=0.2, maximum_acceleration=3.0
    ).apply(
        libsumo,
        vehicle_id="icv_1",
        motion_action="KEEP",
        speed_limit=13.89,
        downstream_available=True,
        leader_gap=None,
        minimum_leader_gap=6.0,
        reference_speed=10.0,
    )

    assert result.target_speed == pytest.approx(5.6)
    assert result.reason_code == "bounded_reservation_reference_action_applied"


def test_stop_respects_maximum_deceleration() -> None:
    libsumo = _Libsumo(speed=5.0)
    result = DreamerMotionController(
        decision_interval=0.2, maximum_deceleration=-6.0
    ).apply(
        libsumo,
        vehicle_id="icv_1",
        motion_action="STOP",
        speed_limit=13.89,
        downstream_available=True,
        leader_gap=None,
        minimum_leader_gap=6.0,
        reference_speed=10.0,
    )

    assert result.target_speed == pytest.approx(3.8)


def test_decelerate_reduces_current_speed_even_when_reference_is_higher() -> None:
    libsumo = _Libsumo(speed=5.0)
    result = DreamerMotionController(
        decision_interval=0.2, maximum_deceleration=-6.0
    ).apply(
        libsumo,
        vehicle_id="icv_1",
        motion_action="DECELERATE",
        speed_limit=13.89,
        downstream_available=True,
        leader_gap=None,
        minimum_leader_gap=6.0,
        reference_speed=13.89,
    )

    assert result.target_speed == pytest.approx(3.8)


def test_unknown_motion_action_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unsupported"):
        DreamerMotionController(decision_interval=0.2).apply(
            _Libsumo(),
            vehicle_id="icv_1",
            motion_action="FLY",
            speed_limit=13.89,
            downstream_available=True,
            leader_gap=None,
            minimum_leader_gap=6.0,
        )
