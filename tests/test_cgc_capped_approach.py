import numpy as np
import pytest

from src.control.conflict_gap_controller import _approach_profiles, _travel_time


def accelerating_distance(speed, duration, acceleration, speed_limit):
    ramp = min(duration, (speed_limit - speed) / acceleration)
    return speed * ramp + 0.5 * acceleration * ramp**2 + speed_limit * (duration - ramp)


def test_earliest_capped_profile_accelerates_immediately():
    duration = _travel_time(70.0, 5.0, 2.3, 13.89)
    entry, command = _approach_profiles(v0=5.0, distance=70.0, tau=np.array([duration]),
                                        a=2.3, b=2.0, vmax=13.89, dt=0.2)
    np.testing.assert_allclose([entry[0], command[0]], [13.89, 5.46], atol=1e-9)


@pytest.mark.parametrize("coast,accel_time,dt", [(0.12, 1.0, 0.2), (0.12, 6.0, 0.2), (1.5, 5.0, 0.2)])
def test_coast_then_accelerate_integrates_the_actual_speed_cap(coast, accel_time, dt):
    speed, limit, a = 6.0, 13.89, 2.3
    distance = speed * coast + accelerating_distance(speed, accel_time, a, limit)
    entry, command = _approach_profiles(v0=speed, distance=distance, tau=np.array([coast + accel_time]),
                                        a=a, b=2.0, vmax=limit, dt=dt)
    assert entry[0] == pytest.approx(min(limit, speed + a * accel_time))
    assert command[0] == pytest.approx(min(limit, speed + a * max(0.0, dt - coast)))


@pytest.mark.parametrize("speed,brake,accelerate", [(13.89, 1.0, 3.0), (12., 2., 4.0), (11., 1.5, 1.)])
def test_braking_curve_travels_the_requested_distance(speed, brake, accelerate):
    a, b, limit = 2.3, 2.0, 13.89
    valley = speed - b * brake
    duration = brake + accelerate
    distance = 0.5 * (speed + valley) * brake + accelerating_distance(valley, accelerate, a, limit)
    assert distance < speed * duration
    # Check both sides of the brake-to-acceleration switch and the arrival.
    for dt in (brake / 2, brake, brake + 0.3, duration):
        entry, command = _approach_profiles(v0=speed, distance=distance, tau=np.array([duration]),
                                            a=a, b=b, vmax=limit, dt=dt)
        expected = speed - b * dt if dt < brake else min(limit, valley + a * (dt - brake))
        assert command[0] == pytest.approx(expected)
        assert entry[0] == pytest.approx(min(limit, valley + a * accelerate))


def test_at_limit_mixed_horizons_remain_finite_and_keep_stop_fallback():
    entry, command = _approach_profiles(v0=10., distance=10., tau=np.array([1., 1.02, 20.]),
                                        a=2., b=2., vmax=10., dt=0.2)
    np.testing.assert_allclose(entry[[0, 2]], [10., 0.])
    np.testing.assert_allclose(command[[0, 2]], [10., 9.])
    assert np.all(np.isfinite(entry)) and np.all((command >= 0.) & (command <= 10.))
