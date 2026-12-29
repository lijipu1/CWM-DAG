from __future__ import annotations

import pytest

from src.control.smooth_trajectory import (
    QuinticLongitudinalPlanner,
    SmoothTrajectoryConfig,
)


def test_quintic_executor_hits_the_assigned_terminal_contract() -> None:
    planner = QuinticLongitudinalPlanner(
        SmoothTrajectoryConfig(maximum_jerk_mps3=20.0)
    )
    command = planner.command(
        distance_to_entry_m=40.0,
        current_speed_mps=8.0,
        current_acceleration_mps2=0.0,
        remaining_time_seconds=5.0,
        target_entry_speed_mps=8.0,
    )

    assert command.predicted_terminal_position_m == pytest.approx(40.0)
    assert command.predicted_terminal_speed_mps == pytest.approx(8.0)
    assert command.target_speed_mps > 0.0


def test_infeasible_quintic_uses_bounded_jerk_fallback() -> None:
    config = SmoothTrajectoryConfig(
        control_interval_seconds=0.2,
        maximum_acceleration_mps2=2.0,
        maximum_deceleration_mps2=4.0,
        maximum_jerk_mps3=3.0,
    )
    command = QuinticLongitudinalPlanner(config).command(
        distance_to_entry_m=2.0,
        current_speed_mps=12.0,
        current_acceleration_mps2=0.0,
        remaining_time_seconds=0.5,
        target_entry_speed_mps=4.0,
    )

    assert command.fallback_used
    assert command.target_acceleration_mps2 >= -config.maximum_jerk_mps3 * 0.2
    assert 0.0 <= command.target_speed_mps <= config.speed_limit_mps


def test_delayed_slot_uses_bounded_tracking_without_rewriting_speed_intent() -> None:
    config = SmoothTrajectoryConfig(
        control_interval_seconds=0.2,
        maximum_acceleration_mps2=2.6,
        maximum_deceleration_mps2=4.5,
        maximum_jerk_mps3=5.0,
        speed_limit_mps=13.89,
    )
    command = QuinticLongitudinalPlanner(config).command(
        distance_to_entry_m=78.082,
        current_speed_mps=13.89,
        current_acceleration_mps2=0.0,
        remaining_time_seconds=8.8596935154564,
        target_entry_speed_mps=13.89,
    )

    assert not command.terminal_speed_projected
    assert not command.feasible_without_clipping
    assert command.fallback_used
    assert command.execution_mode == "jerk_limited_cubic_tracking"
    assert command.predicted_terminal_position_m == pytest.approx(78.082)
    assert command.predicted_terminal_speed_mps == pytest.approx(13.89)
    assert command.target_acceleration_mps2 <= config.maximum_acceleration_mps2
    assert command.target_acceleration_mps2 >= -config.maximum_jerk_mps3 * 0.2
    assert 0.0 <= command.target_speed_mps <= config.speed_limit_mps


def test_cubic_fallback_tracks_delayed_position_and_speed_without_wrong_way_braking() -> None:
    config = SmoothTrajectoryConfig(
        control_interval_seconds=0.2,
        maximum_acceleration_mps2=2.6,
        maximum_deceleration_mps2=4.5,
        maximum_jerk_mps3=5.0,
    )
    command = QuinticLongitudinalPlanner(config).command(
        distance_to_entry_m=47.714,
        current_speed_mps=5.36,
        current_acceleration_mps2=-2.92,
        remaining_time_seconds=6.14,
        target_entry_speed_mps=6.0,
    )

    assert command.fallback_used
    assert command.execution_mode == "jerk_limited_cubic_tracking"
    assert command.target_acceleration_mps2 > command.target_speed_mps * 0.0 - 2.0
    assert command.target_acceleration_mps2 <= (
        -2.92 + config.maximum_jerk_mps3 * config.control_interval_seconds
        + 1.0e-9
    )


def test_cubic_restart_resolves_millimetre_stopline_remainder() -> None:
    config = SmoothTrajectoryConfig(
        control_interval_seconds=0.2,
        maximum_acceleration_mps2=2.6,
        maximum_deceleration_mps2=4.5,
        maximum_jerk_mps3=5.0,
    )
    planner = QuinticLongitudinalPlanner(config)

    terminal_speed = planner.cubic_restart_terminal_speed(
        distance_to_entry_m=0.006270975039996074,
        current_speed_mps=0.0,
        current_acceleration_mps2=0.0,
        remaining_time_seconds=0.2,
    )

    assert terminal_speed == pytest.approx(0.0940646256)
    command = planner.command(
        distance_to_entry_m=0.006270975039996074,
        current_speed_mps=0.0,
        current_acceleration_mps2=0.0,
        remaining_time_seconds=0.2,
        target_entry_speed_mps=terminal_speed,
        minimum_horizon_seconds=0.2,
    )
    assert command.target_speed_mps > 0.0
    assert command.target_acceleration_mps2 <= config.maximum_acceleration_mps2
    assert command.maximum_absolute_jerk_mps3 <= config.maximum_jerk_mps3 + 1.0e-9
