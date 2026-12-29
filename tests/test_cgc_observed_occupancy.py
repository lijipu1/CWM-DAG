"""Observed internal overlap must bind even when a waiting foe is uncommitted."""
from types import SimpleNamespace
from dataclasses import replace
import pytest
from src.control.conflict_gap_controller import (
    ConflictGapController, ConflictGapConfig, _Connection, _Vehicle,
    _occupies_conflict, SPEED_MODE_CERTIFIED,
)


def situation(enabled, kind='ICV'):
    # Geometry/positions reconstructed from the 1014 diagnostic collision.
    # Identifiers are deliberately unrelated to the real case.
    a = _Connection('S_L', 'south', ('s_internal',), (0.,), 45.63, 13.99, 7, 'west', 0.)
    b = _Connection('W_L', 'west', ('w_wait', 'w_internal'), (0., 8.92), 45.07, 13.91, 11, 'north', 8.92)
    ego = _Vehicle('arbitrary_ego', 'ICV', a, 8.899, 10.241, 0., True, 0., 's_internal')
    foe = _Vehicle('arbitrary_foe', kind, b, 8.57, 0., 0., True, 0., 'w_wait')
    c = object.__new__(ConflictGapController)
    c.gap_config = ConflictGapConfig(observed_occupancy_guard=enabled)
    c.geometry = SimpleNamespace(conflicts={('south','west'): [(33.287,12.151,False,3.92168794,3.62229220)]}, yields=lambda *_: False)
    c.timing = SimpleNamespace(vehicle_decision_interval=.2)
    c.managed_ids = {ego.vehicle_id,foe.vehicle_id}; c.plans = {}; c.committed_certified = set()
    c.rl_delay = {}; c.yield_model = None; c.occupancy_model = None
    c.policy_rules = None; c.operators_custom = False; c._log_intervals_now = False
    c._inside_limit = lambda _: 13.89
    c._hdv_interval = lambda *_args, **_kwargs: (105.,110.)
    return c,ego,foe


@pytest.mark.parametrize('kind', ['ICV','HDV','NATIVE_ICV'])
def test_stopped_footprint_binds_without_commitment_or_priority(kind):
    c,ego,foe = situation(False,kind)
    old = c._plan_vehicle(ego,{ego.vehicle_id:ego,foe.vehicle_id:foe},103.)
    assert old[2] and old[3]  # Reproduces the missing constraint.
    c.gap_config = replace(c.gap_config,observed_occupancy_guard=True)
    new = c._plan_vehicle(ego,{ego.vehicle_id:ego,foe.vehicle_id:foe},103.)
    assert not new[2] and not new[3] and foe.vehicle_id in new[1]
    # A physically cleared rear must not keep blocking the crossing.
    foe.s = 21.
    cleared = c._plan_vehicle(ego,{ego.vehicle_id:ego,foe.vehicle_id:foe},103.)
    assert cleared[2] and cleared[3]


def test_footprint_uses_front_rear_and_internal_observation():
    _,_,foe = situation(True)
    assert _occupies_conflict(foe,12.151,3.6222922,5.)
    assert not _occupies_conflict(replace(foe,s=8.5),12.151,3.6222922,5.)
    assert not _occupies_conflict(replace(foe,inside=False),12.151,3.6222922,5.)
    assert not _occupies_conflict(replace(foe,s=21.),12.151,3.6222922,5.)


@pytest.mark.parametrize('enabled',[False,True])
def test_execution_preserves_internal_sumo_check_only_when_opted_in(enabled):
    c,ego,_ = situation(enabled)
    plan,*_ = c._plan_vehicle(ego,{ego.vehicle_id:ego},103.)
    c.plans = {ego.vehicle_id:plan}; c.gap_vehicles = {ego.vehicle_id:ego}
    c.certified = {ego.vehicle_id}; c.commanded = set(); c.speed_modes = {}
    c.standstill_release = set(); c.hard_floor_ok = {}
    c._current_control_rows = [dict(vehicle_id=ego.vehicle_id,certificate=True)]
    calls=[]
    lib = SimpleNamespace(vehicle=SimpleNamespace(
        setSpeedMode=lambda vid,mode:calls.append((vid,mode)),setSpeed=lambda *_:None))
    c.execute(lib,103.)
    assert calls==[(ego.vehicle_id,SPEED_MODE_CERTIFIED & ~(1<<5) if enabled else SPEED_MODE_CERTIFIED)]
    assert ConflictGapConfig().observed_occupancy_guard is False


@pytest.mark.parametrize('speed,certified,owes_priority,in_conflict,expected',[
    (10.,True,True,True,False), (0.,True,True,True,True), (10.,False,True,True,True),
    (10.,True,False,True,True), (10.,True,True,False,True)])
def test_moving_native_handback_respects_other_icv_certificate(speed,certified,owes_priority,in_conflict,expected):
    c,ego,other=situation(True)
    ego.speed=speed
    c.gap_config=replace(c.gap_config,handback_dependency_lock=True,handback_dependency_lock_stopped_exempt=True)
    c.gap_audit=SimpleNamespace(handback_dependency_blocked=0)
    c.certified={other.vehicle_id} if certified else set()
    c.geometry.yields=lambda low,high:owes_priority and low==other.connection and high==ego.connection
    if not in_conflict:c.geometry.conflicts={}
    assert c._handback_allowed(ego,{other.vehicle_id:other,ego.vehicle_id:ego},100.) is expected
    assert c.gap_audit.handback_dependency_blocked==int(not expected)


def test_wait_before_first_swept_contact_keeps_native_hold_for_uncontrolled_vehicles():
    from src.control.conflict_gap_controller import _approach_holds, _physically_committed

    c, south, west = situation(True)
    links = {"south": south.connection, "west": west.connection}
    pairs = [
        dict(lane_a="west", lane_b="south", front_bounds=[6.6, 19.1, 31.2, 43.9]),
        dict(lane_a="south", lane_b="west", front_bounds=[25., 31., 8., 16.]),
    ]
    holds = _approach_holds(links, pairs, clearance=1.5)
    assert holds == {"west": pytest.approx(5.1)}
    arriving = replace(west, s=-20., speed=12., approach_hold=holds["west"])
    assert _physically_committed(arriving, c.gap_config)
    for native in (replace(arriving, vehicle_type="HDV"),
                   replace(arriving, vehicle_type="NATIVE_ICV"), replace(arriving, approach_hold=None)):
        assert native.planning_hold == 8.92
        assert not _physically_committed(native, c.gap_config)
    c.gap_config = replace(c.gap_config, preconflict_hold_guard=True, swept_footprint_guard=True)
    c._pass_proxy = None
    c.native_proxy_entry = {}
    plan, *_ = c._plan_vehicle(arriving, {arriving.vehicle_id: arriving}, 100.)
    assert plan.hold_point == pytest.approx(5.1)
    assert plan.time_at(6.6, 100., arriving) > plan.entry_time
    assert plan.time_at(8.92, 100., arriving) > plan.time_at(6.6, 100., arriving)
    with pytest.raises(ValueError, match="swept footprints"):
        ConflictGapConfig.from_mapping(dict(preconflict_hold_guard=True, observed_occupancy_guard=True))


def test_free_admission_remains_controllable_during_turn_braking():
    c, ego, _ = situation(True)
    c._pass_proxy = {}
    ego = replace(ego, s=-25.3, speed=13.89, inside=False,
                  connection=replace(ego.connection, hold_point=0.))
    c._inside_limit = lambda _: 10.115
    plan, _, certificate, _ = c._plan_vehicle(ego, {ego.vehicle_id: ego}, 60.)
    assert plan.feasible and certificate
    assert plan.entry_time == pytest.approx(plan.free_flow_entry_time)
    c.plans = {ego.vehicle_id: plan}
    c.gap_vehicles = {ego.vehicle_id: ego}
    c.certified, c.commanded, c.speed_modes = {ego.vehicle_id}, set(), {}
    c.standstill_release, c.hard_floor_ok = set(), {}
    c._current_control_rows = [dict(vehicle_id=ego.vehicle_id, certificate=True)]
    commands = []
    lib = SimpleNamespace(vehicle=SimpleNamespace(
        setSpeedMode=lambda *_: None, setSpeed=lambda vid, speed: commands.append(speed)))
    c.execute(lib, 60.)
    assert 10.115 <= commands[0] < 13.89
    assert (commands[0]**2 - 10.115**2) / 4 <= 25.3 - .2 * commands[0] + 1e-8
