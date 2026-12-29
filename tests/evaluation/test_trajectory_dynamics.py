from __future__ import annotations

import pytest

from src.evaluation.trajectory_dynamics import (
    trajectory_dynamics_metrics,
    trajectory_emergency_deceleration_events,
)


def test_trajectory_dynamics_counts_events_and_separates_vehicle_types() -> None:
    rows = [
        _row(0.0, "icv_1", "ICV", 0.0),
        _row(0.2, "icv_1", "ICV", -4.5),
        _row(0.4, "icv_1", "ICV", -4.5),
        _row(0.6, "icv_1", "ICV", -2.0),
        _row(0.8, "icv_1", "ICV", -4.5),
        _row(0.0, "hdv_1", "HDV", 0.0),
        _row(0.2, "hdv_1", "HDV", -3.2),
        _row(1.2, "outside", "ICV", -4.5),
    ]

    metrics = trajectory_dynamics_metrics(rows, 0.0, 1.0)

    assert metrics["observed_vehicle_count"] == 2
    assert metrics["harsh_braking_event_count"] == 3
    assert metrics["emergency_deceleration_event_count"] == 2
    assert metrics["icv_observed_vehicle_count"] == 1
    assert metrics["icv_harsh_braking_event_count"] == 2
    assert metrics["icv_emergency_deceleration_event_count"] == 2
    assert metrics["hdv_harsh_braking_event_count"] == 1
    assert metrics["hdv_emergency_deceleration_event_count"] == 0
    assert metrics["icv_minimum_acceleration_mps2"] == -4.5
    assert metrics["high_jerk_sample_count"] == 4


def test_trajectory_dynamics_rejects_empty_window() -> None:
    with pytest.raises(ValueError, match="positive duration"):
        trajectory_dynamics_metrics([], 2.0, 2.0)


def test_trajectory_emergency_events_match_icv_threshold_crossings() -> None:
    rows = [
        _row(0.0, "icv_1", "ICV", 0.0),
        _row(0.2, "icv_1", "ICV", -4.5),
        _row(0.4, "icv_1", "ICV", -4.5),
        _row(0.6, "icv_1", "ICV", -2.0),
        _row(0.8, "icv_1", "ICV", -4.5),
        _row(0.2, "hdv_1", "HDV", -4.5),
    ]

    events = trajectory_emergency_deceleration_events(
        rows, 0.0, 1.0, vehicle_type="ICV"
    )

    assert [event["measure_time"] for event in events] == [0.2, 0.8]
    assert all(event["icv_ids"] == ["icv_1"] for event in events)
    assert all(
        event["measure"] == "trajectory_emergency_deceleration"
        for event in events
    )


def test_trajectory_emergency_events_use_sumo_measurement_tolerance() -> None:
    rows = [
        _row(0.0, "icv_1", "ICV", 0.0),
        # This is just above the nominal -4.5 threshold, but is equivalent at
        # SUMO's reported acceleration precision to a threshold crossing.
        _row(0.2, "icv_1", "ICV", -4.413),
        _row(0.4, "icv_1", "ICV", -2.0),
        _row(0.6, "icv_1", "ICV", -4.413),
    ]

    events = trajectory_emergency_deceleration_events(
        rows, 0.0, 1.0, vehicle_type="ICV"
    )

    assert [event["measure_time"] for event in events] == [0.2, 0.6]


def test_trajectory_metrics_do_not_split_tolerant_braking_episode() -> None:
    rows = [
        _row(0.0, "icv_1", "ICV", 0.0),
        _row(0.2, "icv_1", "ICV", -4.413),
        _row(0.4, "icv_1", "ICV", -4.45),
        _row(0.6, "icv_1", "ICV", -2.0),
    ]

    metrics = trajectory_dynamics_metrics(rows, 0.0, 1.0)

    assert metrics["emergency_deceleration_event_count"] == 1
    assert metrics["icv_emergency_deceleration_event_count"] == 1


def _row(
    simulation_time: float,
    vehicle_id: str,
    vehicle_type: str,
    acceleration: float,
) -> dict[str, str | float]:
    return {
        "simulation_time": simulation_time,
        "vehicle_id": vehicle_id,
        "vehicle_type": vehicle_type,
        "acceleration": acceleration,
    }
