import numpy as np
import pytest

from src.control.conflict_gap_controller import _approach_free_time, _approach_profiles, _limit_approach_endpoint, _travel_time


def limited(distance, speed, horizons, dt, cap=10.129845):
    horizons=np.asarray(horizons,dtype=float)
    args=dict(distance=distance,v0=speed,tau=horizons,a=2.3,b=2.,vmax=13.89,dt=dt)
    entry,nxt=_approach_profiles(**args)
    return _limit_approach_endpoint(entry,nxt,entry_cap=cap,**args)


def test_selected_right_turn_cannot_cover_38m_with_its_reported_entry_speed():
    ends,nxt,valid=limited(38.39296288321039,13.511916392745729,[2.821454283657147,3.25],.2)
    np.testing.assert_array_equal(valid,[False,True])
    assert ends[1]==pytest.approx(10.129845)
    assert np.all(np.isfinite(nxt))


def test_feasible_clipped_curve_integrates_to_the_hold_with_bounded_acceleration():
    distance,speed,horizon=38.39296288321039,13.511916392745729,3.25
    times=np.linspace(0,horizon,1025)
    actual=[]
    for t in times:
        end,nxt,ok=limited(distance,speed,[horizon],t)
        assert ok[0]
        actual.append(nxt[0])
    actual=np.array(actual)
    assert actual[0]==pytest.approx(speed) and actual[-1]==pytest.approx(end[0])
    assert np.trapezoid(actual,times)==pytest.approx(distance,abs=2e-5)
    assert np.all((actual>=0)&(actual<=13.89+1e-9))
    derivative=np.diff(actual)/np.diff(times)
    assert derivative.min()>=-2.-1e-8 and derivative.max()<=2.3+1e-8


def test_unclipped_profile_keeps_its_original_commands_and_hold_tolerance():
    args=dict(v0=7.,distance=43.,tau=np.asarray([3.9,5.,7.,9.]),a=2.3,b=2.,vmax=13.89,dt=.2)
    entry,nxt=_approach_profiles(**args)
    e,n,ok=_limit_approach_endpoint(entry,nxt,entry_cap=13.89,**args)
    np.testing.assert_array_equal(e,entry)
    np.testing.assert_array_equal(n,nxt)
    assert ok.all()
    _,_,valid=limited(.02,.1,[.1,.3],.2)
    assert valid.all()


def test_near_hold_cannot_instantly_brake_to_a_tighter_cap():
    _,_,valid=limited(2.,13.89,[.15,.17],.2,cap=7.5)
    assert not valid.any()


@pytest.mark.parametrize("speed,distance,end", [(13.511916392745729,38.39296288321039,10.129845),
                                                (4.,18.,5.),(4.,120.,5.),(6.,40.,8.)])
def test_unobstructed_reference_is_the_first_reachable_slot(speed,distance,end):
    t=_approach_free_time(distance,speed,2.3,2.,13.89,end)
    _,_,valid=limited(distance,speed,[t-1e-3,t,t+.2],.2,cap=end)
    np.testing.assert_array_equal(valid,[False,True,True])


def test_nonbinding_entry_limit_preserves_unrestricted_reference():
    assert _approach_free_time(1.,1.,2.3,2.,13.89,10.)==_travel_time(1.,1.,2.3,13.89)


@pytest.mark.parametrize("distance", [40., 25.3, 19.915, 1., .1])
def test_turn_speed_cap_reserves_braking_room_after_the_command(distance):
    from src.control.conflict_gap_controller import _turn_speed_cap

    cap = _turn_speed_cap(distance, entry_limit=10.115, maximum_speed=13.89,
                          deceleration=2., interval=.2)
    if distance == 40.:
        assert cap is None
        return
    assert cap is not None and 10.115 <= cap < 13.89
    after_one_command = max(0., distance - cap * .2)
    assert (cap**2 - 10.115**2) / 4 <= after_one_command + 1e-8


def test_nonbinding_curve_and_past_hold_leave_native_command_available():
    from src.control.conflict_gap_controller import _turn_speed_cap

    assert _turn_speed_cap(2., 13.89, 13.89, 2., .2) is None
    assert _turn_speed_cap(-.2, 10.115, 13.89, 2., .2) is None


@pytest.mark.parametrize("speed,cap,observed_distance,now", [
    (13.617687962205608, 12.081042, 9.872462407558874, 140.2),
    (12.006011664138848, 10.906434, 6.298503370770503, 33.8),
])
def test_braking_boundary_survives_coordinate_and_simulation_clock_roundoff(speed, cap, observed_distance, now):
    braking_distance = (speed**2 - cap**2) / 4
    for distance in (observed_distance, braking_distance, np.nextafter(braking_distance, np.inf)):
        first = _approach_free_time(distance, speed, 2.3, 2., 13.89, cap)
        horizons = (now + first + np.arange(226) * .2) - now
        end, command, feasible = limited(distance, speed, horizons, .2, cap)
        assert np.flatnonzero(feasible).tolist() == [0]
        assert first == pytest.approx((speed - cap) / 2, abs=1e-12)
        assert end[0] == pytest.approx(cap, abs=1e-7)
        assert command[0] == pytest.approx(speed - .4, abs=1e-7)

    # A real distance shortfall still disqualifies the entire planning grid.
    short = braking_distance - 1e-4
    first = _approach_free_time(short, speed, 2.3, 2., 13.89, cap)
    assert first == _travel_time(short, speed, 2.3, 13.89)
    _, _, feasible = limited(short, speed, (now + first + np.arange(226) * .2) - now, .2, cap)
    assert not feasible.any()
