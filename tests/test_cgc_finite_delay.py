"""Regression: a bounded delay must not renew itself at every MPC step."""
from types import SimpleNamespace
import numpy as np
import pytest
from src.control.conflict_gap_controller import (ConflictGapController,ConflictGapConfig,
    _Connection,_Vehicle,_travel_time)


def planner(mode,shift,identity='test_car'):
    c=object.__new__(ConflictGapController)
    c.gap_config=ConflictGapConfig(rl_enabled=True,rl_bilateral_enabled=True,
        rl_delay_reference=mode,rl_delay_max_s=2.4,plan_log=True)
    c.geometry=SimpleNamespace(conflicts={});c.timing=SimpleNamespace(vehicle_decision_interval=.2)
    conn=_Connection('N_S','in_0',('internal',),(0.,),20.,14.,0,'out',0.)
    v=_Vehicle(identity,'ICV',conn,-.32,0.,0.,False,.32,'in_0')
    c.managed_ids={identity};c.rl_delay={identity:shift};c.rl_entry_reference={}
    c.plans={};c._pass_proxy=None;c.native_proxy_entry={};c.plan_binding={};c.committed_certified=set()
    c._inside_limit=lambda _:14.;c._committed=lambda _:False
    return c,v


def trajectory(mode,shift,identity='test_car'):
    c,v=planner(mode,shift,identity);result=[]
    for tick in range(100):
        now=tick*.2;before=v.speed
        plan,*_=c._plan_vehicle(v,{v.vehicle_id:v},now)
        v.speed=plan.next_speed;v.s+=.5*(before+v.speed)*.2
        v.distance=max(0.,-v.s)
        result.append((v.s,v.speed,plan.entry_time))
        if v.s>=0:break
    return np.array(result),c


def test_reproduces_receding_deadlock_and_finite_reference_releases():
    old,_=trajectory('receding_v2',1.72)
    new,c=trajectory('admission_v3',1.72)
    assert len(old)==100 and old[-1,0]<0 and old[-1,1]==0
    assert new[-1,0]>=0 and len(new)<20
    np.testing.assert_allclose(old[-10:,2]-np.arange(90,100)*.2,old[-1,2]-19.8)
    assert c.rl_entry_reference['test_car']+1.72<4


def test_zero_and_rush_keep_original_dynamics_and_id_is_only_state_key():
    for shift in (0.,-.8):
        old,_=trajectory('receding_v2',shift);new,_=trajectory('admission_v3',shift)
        np.testing.assert_array_equal(new,old)
    a,_=trajectory('admission_v3',1.72,'arbitrary_a')
    b,_=trajectory('admission_v3',1.72,'completely_different')
    np.testing.assert_array_equal(a,b)


def test_reference_does_not_renew_after_late_action_changes_or_blockage():
    c,v=planner('admission_v3',1.)
    assert c._rl_positive_delay_bound(v,10.,1.)==11.
    assert c._rl_positive_delay_bound(v,10.5,2.)==12.
    assert c._rl_positive_delay_bound(v,14.,2.4)==14.
    assert c._rl_positive_delay_bound(v,15.,0.)==15.
    assert c._rl_positive_delay_bound(v,16.,2.4)==16.
    v.vehicle_type='HDV'
    assert c._rl_positive_delay_bound(v,9.,2.)==9.
    with pytest.raises(ValueError):ConflictGapConfig.from_mapping({'rl_delay_reference':'unknown'})


def test_expired_voluntary_delay_does_not_bypass_conflict_certificate():
    c,v=planner('admission_v3',1.72)
    c.rl_entry_reference[v.vehicle_id]=0.
    plan,*_=c._plan_vehicle(v,{v.vehicle_id:v},5.)
    blockers=set()
    assert not c._certify(plan,v,{v.vehicle_id:v},5.,[(0.,5.,0.,100.,1.5,'crossing',1.5)],blockers)
    assert blockers=={'crossing'}


def test_binding_evidence_stays_with_selected_plan_after_another_trial():
    controller, vehicle = planner('receding_v2', 1.72)
    vehicles = {vehicle.vehicle_id: vehicle}
    selected, *_ = controller._plan_vehicle(vehicle, vehicles, 0.)
    controller.rl_delay[vehicle.vehicle_id] = 0.
    trial, *_ = controller._plan_vehicle(vehicle, vehicles, 0.)
    assert selected.binding_vehicle_ids == ('__rl_delay__',)
    assert trial.binding_vehicle_ids == ()
    assert trial.entry_time < selected.entry_time

    vehicle.s = 0.1
    vehicle.inside = True
    entered, *_ = controller._plan_vehicle(vehicle, vehicles, 0.)
    assert entered.binding_vehicle_ids == ()
