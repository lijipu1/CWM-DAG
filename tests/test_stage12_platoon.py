from types import SimpleNamespace as NS
from src.control.compatible_platoon import promote


def scene():
    movements=['A','A','A','B','B','B','C']
    vehicles=[NS(vehicle_id=str(i),vehicle_type='ICV',inside=False,distance=10.+i*8,
        s=-10.-i*8,speed=0.,connection=NS(movement=m,from_lane=m)) for i,m in enumerate(movements)]
    c=NS(gap_config=NS(icv_dynamic_row_enabled=True),
         geometry=NS(conflicts={('A','C'):[1],('C','A'):[1],('B','C'):[1],('C','B'):[1]}),
         _committed=lambda v:False,_free_flow_time=lambda v,t:t+2.)
    return c,vehicles


def test_low_pressure_order_unchanged():
    c,v=scene();v=[v[0],v[3],v[-1]]
    got,edges=promote(c,v,0.)
    assert got==v and not edges and not c._burst_members


def test_two_compatible_queues_share_finite_burst():
    c,v=scene();got,edges=promote(c,v,0.)
    assert len(c._burst_members)==6
    assert {x.connection.movement for x in got[:6]}=={'A','B'}
    assert all(a in c._burst_members and b=='6' for a,b in edges)
    extra=NS(**vars(v[0]));extra.vehicle_id='new';extra.s=-90.;extra.distance=90.
    before=c._burst_members
    promote(c,[extra,*v],1.)
    assert c._burst_members==before and 'new' not in c._burst_members


def test_hdv_and_committed_vehicles_never_reordered_by_burst_edges():
    c,v=scene();v[-1].vehicle_type='HDV'
    c._committed=lambda x:x is v[-1]
    got,edges=promote(c,v,0.)
    assert got[0] is v[-1]
    assert all(v[-1].vehicle_id not in e for e in edges)


def test_overdue_single_vehicle_and_feature_disabled():
    c,v=scene();v=[v[-1]]
    promote(c,v,0.)
    promote(c,v,8.)
    assert c._burst_members==(v[0].vehicle_id,)
    c.gap_config.icv_dynamic_row_enabled=False
    assert promote(c,v,20.)==(v,[])
