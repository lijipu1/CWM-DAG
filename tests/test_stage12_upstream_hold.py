from types import SimpleNamespace as N
from src.control.upstream_hold_certificate import certified_hold


def fixture():
    controller=N(timing=N(vehicle_decision_interval=.2),
                 gap_config=N(plan_deceleration_mps2=3.),_committed=lambda v:False)
    vehicle=N(vehicle_type='ICV',inside=False,s=-20.,speed=5.)
    plan=N(feasible=True,next_speed=4.4,entry_time=10.)
    return controller,vehicle,(plan,set(),False,False)


def test_only_upstream_braking_can_replace_immediate_release():
    c,v,r=fixture()
    assert certified_hold(c,v,r,0.)
    for name,value in [('inside',True),('vehicle_type','HDV'),('s',-1.),('speed',20.)]:
        c,v,r=fixture();setattr(v,name,value)
        assert not certified_hold(c,v,r,0.)


def test_commitment_and_unreachable_or_immediate_plan_fail_closed():
    c,v,r=fixture();c._committed=lambda v:True
    assert not certified_hold(c,v,r,0.)
    for name,value in [('feasible',False),('next_speed',20.),('next_speed',float('nan')),('entry_time',.1)]:
        c,v,r=fixture();setattr(r[0],name,value)
        assert not certified_hold(c,v,r,0.)
