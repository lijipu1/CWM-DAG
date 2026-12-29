from __future__ import annotations

import pytest

from src.control.jerk_limited_s_curve import (
    JerkSettledArrivalProfile,
    StopHoldRestartArrivalProfile,
    build_jerk_continuous_arrival_profile,
    build_jerk_limited_arrival_profile,
    build_stop_hold_restart_arrival_profile,
    fastest_feasible_jerk_limited_arrival_profile,
    minimum_jerk_limited_arrival_duration,
    slowest_feasible_jerk_limited_arrival_profile,
)


def test_stop_hold_restart_profile_is_one_exact_atomic_contract() -> None:
    profile = build_stop_hold_restart_arrival_profile(
        start_time_seconds=487.0,
        duration_seconds=3.0,
        distance_m=3.07249978412149,
        initial_speed_mps=3.878070158093748,
        initial_acceleration_mps2=-2.796,
        target_speed_mps=0.75,
        maximum_acceleration_mps2=2.6,
        maximum_deceleration_mps2=2.8,
        maximum_jerk_mps3=4.0,
    )

    assert isinstance(profile, StopHoldRestartArrivalProfile)
    stop_time = profile.start_time_seconds + profile.braking_duration_seconds
    assert profile.speed_at(stop_time) == pytest.approx(0.0, abs=1.0e-7)
    assert profile.distance_at(stop_time) == pytest.approx(profile.braking_distance_m)
    assert profile.suffix.coast_before_seconds > 0.0
    assert profile.arrival_time_seconds == pytest.approx(490.0)
    assert profile.speed_at(profile.arrival_time_seconds) == pytest.approx(0.75)
    assert profile.distance_at(profile.arrival_time_seconds) == pytest.approx(
        3.07249978412149
    )


def test_stop_restart_search_is_explicitly_opt_in() -> None:
    parameters = {
        "start_time_seconds": 487.0,
        "duration_seconds": 3.0,
        "distance_m": 3.07249978412149,
        "initial_speed_mps": 3.878070158093748,
        "initial_acceleration_mps2": -2.796,
        "maximum_target_speed_mps": 6.0,
        "minimum_target_speed_mps": 0.5,
        "maximum_acceleration_mps2": 2.6,
        "maximum_deceleration_mps2": 2.8,
        "maximum_jerk_mps3": 4.0,
    }

    assert fastest_feasible_jerk_limited_arrival_profile(**parameters) is None
    profile = fastest_feasible_jerk_limited_arrival_profile(
        **parameters,
        allow_stop_restart=True,
    )
    assert isinstance(profile, StopHoldRestartArrivalProfile)
    assert 0.7 < profile.target_speed_mps < 0.8


def test_stop_restart_normalizes_zero_length_initial_jerk_ramp() -> None:
    """A floating-point zero duration must not abort an episode search."""

    profile = build_stop_hold_restart_arrival_profile(
        start_time_seconds=0.0,
        duration_seconds=10.0,
        distance_m=20.0,
        initial_speed_mps=0.9799999993,
        initial_acceleration_mps2=-2.8,
        target_speed_mps=5.0,
        maximum_acceleration_mps2=2.6,
        maximum_deceleration_mps2=2.8,
        maximum_jerk_mps3=4.0,
    )

    assert isinstance(profile, StopHoldRestartArrivalProfile)
    assert profile.braking_segment_durations_seconds[0] == 0.0
    assert min(profile.braking_segment_durations_seconds) >= 0.0


def test_left_turn_profile_preserves_free_flow_until_bounded_deceleration() -> None:
    duration = minimum_jerk_limited_arrival_duration(
        distance_m=98.704,
        initial_speed_mps=13.89,
        target_speed_mps=7.8532671183,
        maximum_acceleration_mps2=2.6,
        maximum_deceleration_mps2=2.8,
        maximum_jerk_mps3=5.0,
    )

    assert duration == pytest.approx(7.69631468)
    profile = build_jerk_limited_arrival_profile(
        start_time_seconds=43.2,
        duration_seconds=duration,
        distance_m=98.704,
        initial_speed_mps=13.89,
        initial_acceleration_mps2=0.0,
        target_speed_mps=7.8532671183,
        maximum_acceleration_mps2=2.6,
        maximum_deceleration_mps2=2.8,
        maximum_jerk_mps3=5.0,
    )

    assert profile is not None
    assert profile.control_start_time_seconds == pytest.approx(48.18033865)
    assert profile.speed_at(profile.control_start_time_seconds) == pytest.approx(13.89)
    assert profile.speed_at(profile.control_start_time_seconds + 0.2) == pytest.approx(
        13.79
    )
    assert profile.speed_at(profile.arrival_time_seconds) == pytest.approx(
        7.8532671183
    )
    assert profile.distance_at(profile.arrival_time_seconds) == pytest.approx(98.704)


def test_delayed_profile_moves_the_speed_transition_earlier() -> None:
    earliest = minimum_jerk_limited_arrival_duration(
        distance_m=98.704,
        initial_speed_mps=13.89,
        target_speed_mps=7.8532671183,
        maximum_acceleration_mps2=2.6,
        maximum_deceleration_mps2=2.8,
        maximum_jerk_mps3=5.0,
    )
    early = build_jerk_limited_arrival_profile(
        start_time_seconds=0.0,
        duration_seconds=earliest,
        distance_m=98.704,
        initial_speed_mps=13.89,
        initial_acceleration_mps2=0.0,
        target_speed_mps=7.8532671183,
        maximum_acceleration_mps2=2.6,
        maximum_deceleration_mps2=2.8,
        maximum_jerk_mps3=5.0,
    )
    delayed = build_jerk_limited_arrival_profile(
        start_time_seconds=0.0,
        duration_seconds=earliest + 2.0,
        distance_m=98.704,
        initial_speed_mps=13.89,
        initial_acceleration_mps2=0.0,
        target_speed_mps=7.8532671183,
        maximum_acceleration_mps2=2.6,
        maximum_deceleration_mps2=2.8,
        maximum_jerk_mps3=5.0,
    )

    assert early is not None and delayed is not None
    assert delayed.control_start_time_seconds < early.control_start_time_seconds
    assert delayed.coast_after_seconds > early.coast_after_seconds
    assert delayed.distance_at(delayed.arrival_time_seconds) == pytest.approx(98.704)


def test_profile_uses_a_speed_valley_for_a_long_nonstopping_contract() -> None:
    profile = build_jerk_limited_arrival_profile(
        start_time_seconds=0.0,
        duration_seconds=20.0,
        distance_m=98.704,
        initial_speed_mps=13.89,
        initial_acceleration_mps2=0.0,
        target_speed_mps=7.8532671183,
        maximum_acceleration_mps2=2.6,
        maximum_deceleration_mps2=2.8,
        maximum_jerk_mps3=5.0,
    )

    assert profile is not None
    assert profile.intermediate_speed_mps is not None
    assert profile.intermediate_speed_mps < profile.target_speed_mps
    assert profile.speed_at(profile.arrival_time_seconds) == pytest.approx(
        7.8532671183
    )
    assert profile.distance_at(profile.arrival_time_seconds) == pytest.approx(98.704)


def test_two_transition_profile_fits_the_seed73_delayed_slot() -> None:
    profile = build_jerk_limited_arrival_profile(
        start_time_seconds=536.8,
        duration_seconds=549.9688383312853 - 536.8,
        distance_m=97.528,
        initial_speed_mps=13.89,
        initial_acceleration_mps2=0.0,
        target_speed_mps=7.161405714482629,
        maximum_acceleration_mps2=2.6,
        maximum_deceleration_mps2=2.8,
        maximum_jerk_mps3=5.0,
    )

    assert profile is not None
    assert profile.intermediate_speed_mps is not None
    assert 0.0 < profile.intermediate_speed_mps < profile.target_speed_mps
    assert profile.arrival_time_seconds == pytest.approx(549.9688383312853)
    assert profile.speed_at(profile.arrival_time_seconds) == pytest.approx(
        7.161405714482629
    )
    assert profile.distance_at(profile.arrival_time_seconds) == pytest.approx(97.528)


def test_equal_terminal_speed_uses_a_speed_valley_for_a_delayed_slot() -> None:
    profile = build_jerk_limited_arrival_profile(
        start_time_seconds=122.6,
        duration_seconds=132.54961994755055 - 122.6,
        distance_m=97.99,
        initial_speed_mps=13.89,
        initial_acceleration_mps2=0.0,
        target_speed_mps=13.89,
        maximum_acceleration_mps2=2.6,
        maximum_deceleration_mps2=3.0,
        maximum_jerk_mps3=5.0,
    )

    assert profile is not None
    assert profile.intermediate_speed_mps == pytest.approx(8.49472116)
    assert profile.control_start_time_seconds == pytest.approx(122.6)
    assert profile.arrival_time_seconds == pytest.approx(132.54961994755055)
    assert profile.speed_at(profile.arrival_time_seconds) == pytest.approx(13.89)
    assert profile.distance_at(profile.arrival_time_seconds) == pytest.approx(97.99)


def test_feasible_terminal_speed_search_returns_physical_interval() -> None:
    parameters = {
        "start_time_seconds": 43.2,
        "duration_seconds": 8.0,
        "distance_m": 98.704,
        "initial_speed_mps": 13.89,
        "initial_acceleration_mps2": 0.0,
        "maximum_target_speed_mps": 7.8532671183,
        "minimum_target_speed_mps": 0.5,
        "maximum_acceleration_mps2": 2.6,
        "maximum_deceleration_mps2": 2.8,
        "maximum_jerk_mps3": 5.0,
    }

    fastest = fastest_feasible_jerk_limited_arrival_profile(**parameters)
    slowest = slowest_feasible_jerk_limited_arrival_profile(**parameters)

    assert fastest is not None and slowest is not None
    assert fastest.target_speed_mps == pytest.approx(7.8532671183)
    assert 6.2 < slowest.target_speed_mps < 6.4
    assert slowest.target_speed_mps < fastest.target_speed_mps
    assert fastest.arrival_time_seconds == pytest.approx(51.2)
    assert slowest.arrival_time_seconds == pytest.approx(51.2)


def test_feasible_speed_boundary_treats_negative_coast_as_infeasible() -> None:
    """The seed-42 binary-search boundary must not crash the SUMO episode."""

    profile = build_jerk_limited_arrival_profile(
        start_time_seconds=127.0,
        duration_seconds=4.637138692527202,
        distance_m=55.123199919219225,
        initial_speed_mps=7.584052570814222,
        initial_acceleration_mps2=0.0,
        target_speed_mps=13.889967691474013,
        maximum_acceleration_mps2=2.6,
        maximum_deceleration_mps2=2.8,
        maximum_jerk_mps3=5.0,
    )

    assert profile is None


def test_nonzero_acceleration_is_settled_before_exact_s_curve() -> None:
    profile = build_jerk_continuous_arrival_profile(
        start_time_seconds=80.8,
        duration_seconds=84.7130145132661 - 80.8,
        distance_m=52.47324790615269,
        initial_speed_mps=13.840862515046357,
        initial_acceleration_mps2=0.261,
        target_speed_mps=11.79332,
        maximum_acceleration_mps2=2.6,
        maximum_deceleration_mps2=2.8,
        maximum_jerk_mps3=5.0,
    )

    assert isinstance(profile, JerkSettledArrivalProfile)
    assert profile.settling_duration_seconds == pytest.approx(0.261 / 5.0)
    assert profile.settling_jerk_mps3 == pytest.approx(-5.0)
    assert profile.arrival_time_seconds == pytest.approx(84.7130145132661)
    assert profile.target_speed_mps == pytest.approx(11.79332)
    assert profile.distance_at(profile.arrival_time_seconds) == pytest.approx(
        52.47324790615269
    )
    assert profile.speed_at(profile.arrival_time_seconds) == pytest.approx(11.79332)


def test_measured_deceleration_can_recover_into_comfortable_profile_set() -> None:
    """A small actuator overshoot must not erase an otherwise feasible action."""

    parameters = {
        "start_time_seconds": 486.2,
        "duration_seconds": 1.3,
        "distance_m": 6.8386,
        "initial_speed_mps": 6.1342,
        "initial_acceleration_mps2": -2.866,
        "maximum_target_speed_mps": 6.0,
        "minimum_target_speed_mps": 0.5,
        "maximum_acceleration_mps2": 2.6,
        "maximum_deceleration_mps2": 2.8,
        "maximum_jerk_mps3": 4.0,
    }

    assert fastest_feasible_jerk_limited_arrival_profile(**parameters) is None
    profile = fastest_feasible_jerk_limited_arrival_profile(
        **parameters,
        maximum_initial_deceleration_mps2=6.0,
    )
    assert isinstance(profile, JerkSettledArrivalProfile)
    assert profile.initial_acceleration_mps2 == pytest.approx(-2.866)
    assert profile.arrival_time_seconds == pytest.approx(487.5)
