from types import SimpleNamespace as NS
from src.control.conflict_gap_controller import ConflictGapController, ConflictGapConfig
from src.control.reciprocal_passby import dynamic_order_safe
from src.baselines.trc_sota_controllers import FCFSController
from scripts.stage10_benchmark import gap_config

def v(vid,lane,eta,distance=60,s=None):
    return NS(vehicle_id=vid,connection=NS(from_lane=lane),eta=eta,distance=distance,
              s=-distance if s is None else s,vehicle_type='ICV',inside=False)

def controller():
    c=object.__new__(ConflictGapController)
    c.gap_config=ConflictGapConfig(icv_dynamic_row_enabled=True)
    c._dynamic_pair_lock={}; c._committed=lambda v:False
    c._free_flow_time=lambda v,t:v.eta
    c.geometry=NS(conflicts={('A','B'):[1],('B','A'):[1]},yields=lambda a,b:a.from_lane=='A' and b.from_lane=='B')
    return c

def test_fcfs_timestamp_is_immutable_and_departed_pruned():
    c=object.__new__(FCFSController); c._committed=lambda v:False
    a,b=v('z','A',20),v('a','B',1)
    assert c._planning_order([a],0)==[a]
    assert c._planning_order([b,a],1)==[a,b]
    a.distance=90; b.distance=1
    assert c._planning_order([b,a],2)==[a,b]
    assert c.request_arrival_time['z']==(0,60)
    c._planning_order([b],3)
    assert 'z' not in c.request_arrival_time

def test_dynamic_eta_and_hysteresis_then_upstream_reversal():
    c=controller();a,b=v('a','A',2),v('b','B',3)
    assert c._dynamic_icv_order([b,a],0,{'A':1,'B':0})==[a,b]
    b.eta=1.8
    assert c._dynamic_icv_order([b,a],.2,{'A':1,'B':0})==[a,b]
    b.eta=1
    assert c._dynamic_icv_order([b,a],.4,{'A':1,'B':0})==[b,a]
    a.eta=0;a.distance=10
    assert c._dynamic_icv_order([a,b],.6,{'A':1,'B':0})==[b,a]

def test_ties_statutory_lane_leader_and_pruning():
    c=controller();a,b=v('a','A',2),v('b','B',2.2)
    assert c._dynamic_icv_order([a,b],0,{'A':1,'B':0})==[b,a]
    lead=v('leader','A',20,distance=30)
    order=c._dynamic_icv_order([a,lead,b],.2,{'A':1,'B':0})
    assert order.index(lead)<order.index(a)
    c._dynamic_icv_order([a],.4,{'A':1})
    assert not c._dynamic_pair_lock

def test_cycle_never_inverts_same_lane():
    c=controller();a,b,d=v('a','A',1,30),v('b','B',2),v('d','A',3,60)
    c._dynamic_pair_lock={('a','b'):('b','a'),('b','d'):('d','b')}
    order=c._dynamic_icv_order([a,b,d],0,{'A':1,'B':0})
    assert order.index(a)<order.index(d)

def test_near_entry_requires_feasible_certificate_and_hard_floor(monkeypatch):
    import src.control.reciprocal_passby as rp
    c=controller();a,b=v('a','A',1,20),v('b','B',2,30)
    good=(NS(feasible=True),set(),True,True); trial={'a':good,'b':good}
    monkeypatch.setattr(rp,'hdv_guard',lambda *a,**kw:True)
    for item in [(NS(feasible=False),set(),True,True),(NS(feasible=True),set(),False,True),(NS(feasible=True),set(),True,False)]:
        assert not dynamic_order_safe(c,[a,b],dict(trial,a=item),trial,{'a':a,'b':b},0)
    assert dynamic_order_safe(c,[a,b],trial,trial,{'a':a,'b':b},0)
    monkeypatch.setattr(rp,'hdv_guard',lambda *a,**kw:False)
    assert not dynamic_order_safe(c,[a,b],trial,trial,{'a':a,'b':b},0)

def test_baseline_isolation_and_ablation_contract():
    for m in ('FCFS-AIM','VP-DFST'):
        cfg=gap_config(m)
        for k in ('occupancy_model_path','ncf_model_path','yield_model_path','policy_rules_path','policy_operators_path','dynamic_row_operator_path'):
            assert cfg[k] is None
        for k in ('staging_enabled','native_deferral_enabled','reciprocal_passby_enabled','courtesy_enabled','nrce_enabled','wm_counterfactual_scorer_enabled','ncf_promotion'):
            assert not cfg[k]
        assert cfg['pet_icv_s']==1.5
    assert not gap_config('A0_CGC_Statutory').get('icv_dynamic_row_enabled',False)
    assert gap_config('A1_Dynamic_ICV_ROW')['icv_dynamic_row_enabled']
    assert not gap_config('A1_Dynamic_ICV_ROW')['reciprocal_passby_enabled']
    assert gap_config('Ours')['wm_counterfactual_scorer_enabled']
    assert gap_config('A_NoOccWM')['occupancy_model_path'] is None

def test_aim_reservation_cannot_overtake_earlier_conflicting_slot():
    from test_reciprocal_passby import scene
    c,order,vehicles=scene(False,gap=-1.8)
    # First request is deliberately farther away. Later request must reserve after it.
    fcfs=object.__new__(FCFSController);fcfs.__dict__.update(c.__dict__)
    result=fcfs._plan_pass(order,vehicles,0.)
    u,w=order
    pu,pw=result[u.vehicle_id][0],result[w.vehicle_id][0]
    points=c.geometry.conflicts[(u.connection.from_lane,w.connection.from_lane)]
    for su,sw,merge,bu,bw in points:
        assert pw.time_at(sw-bw,0.,w)>=pu.time_at(su+bu+c.gap_config.vehicle_length_m,0.,u)+c.gap_config.pet_icv_s-1e-6
