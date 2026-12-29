from collections import Counter
from dataclasses import replace
from types import SimpleNamespace
import ast
import numpy as np
import pytest
from test_reciprocal_passby import scene, packed
from src.control import reciprocal_passby as rp
from src.control.llm_dynamic_row_synthesizer import DynamicRowOperator, DEFAULT
from src.wmrl.counterfactual_passby_scorer import bind_counterfactual_ranker, standardize, encode_proposals


def test_large_cluster_disjoint_connected_cores_prioritize_starvation():
    c,order,vehicles=scene(gap=0)
    first=order[0]
    order=[replace(first,vehicle_id=str(i),connection=replace(first.connection,from_lane='lane'+str(i))) for i in range(7)]
    points=[(5.,5.,False,1.,1.)]
    c.geometry.conflicts={(u.connection.from_lane,v.connection.from_lane):points for u in order for v in order if u is not v}
    c.managed_ids={v.vehicle_id for v in order}
    shadow={v.vehicle_id:(SimpleNamespace(entry_time=10 if i==6 else 0,free_flow_entry_time=0),) for i,v in enumerate(order)}
    cores=rp.conflict_clusters(c,order,0,shadow)
    assert sorted(len(nodes) for nodes,_ in cores)==[3,4]
    assert '6' in {v.vehicle_id for v in cores[0][0]}
    ids=[v.vehicle_id for nodes,_ in cores for v in nodes]
    assert len(ids)==len(set(ids))==7
    for nodes,edges in cores:
        assert 2<=len(nodes)<=4 and edges
        assert {k for edge in edges for k in edge}=={v.vehicle_id for v in nodes}


@pytest.mark.parametrize('kind,bound',[('HDV',0.),('NATIVE_ICV',1.5)])
def test_hdv_vs_handed_back_waiter_bounds_and_persisted_shadow(kind,bound):
    c,order,vehicles=scene(human=True)
    vehicles['beta'].vehicle_type=kind
    base=c._plan_pass(order[:1],vehicles,0.)
    c.geometry.conflicts={}  # isolate waiter protection, not occupancy certificates
    c._waiter_departure=lambda h,vs,now,plans,leaders:(plans['alpha'].entry_time,False)
    c._priority_planner_copy=lambda:c
    shadow={k:(replace(r[0],entry_time=5),*r[1:]) for k,r in base.items()}
    flipped={k:(replace(r[0],entry_time=1),*r[1:]) for k,r in base.items()}
    equal={k:(replace(r[0],entry_time=5+bound),*r[1:]) for k,r in base.items()}
    assert rp.hdv_guard(c,equal,flipped,vehicles,0,shadow,True)
    if kind=='HDV': assert not rp.hdv_guard(c,equal,flipped,vehicles,0,shadow,False)
    beyond={k:(replace(r[0],entry_time=5+bound+.01),*r[1:]) for k,r in base.items()}
    assert not rp.hdv_guard(c,beyond,flipped,vehicles,0,shadow,True)


@pytest.mark.parametrize('kind',['HDV','NATIVE_ICV'])
def test_both_noncontrolled_types_keep_physical_occupancy_veto(kind):
    c,order,vehicles=scene(human=True)
    vehicles['beta'].vehicle_type=kind
    base=c._plan_pass(order[:1],vehicles,0.)
    c._hdv_interval=lambda *a,**kw:(0.,100.)
    assert not rp.hdv_guard(c,base,base,vehicles,0,base,True)


def test_tighter_shadow_incremental_bound_rejects_old_one_second_reversal():
    c,order,vehicles=scene(gap=0)
    order[0].s=-40.;order[0].distance=40.;order[0].speed=4.
    base=c._plan_pass(order,vehicles,0)
    rp.choose(c,order,base,base,vehicles,0)
    assert c.gap_config.reciprocal_max_yield_s==.95
    assert ('beta','alpha') not in c.reciprocal_pairs
    assert c.reciprocal_stats['rejected_shift_bound']>0


def test_hybrid_courtesy_runs_after_reciprocal_and_skips_active(monkeypatch):
    from src.baselines.rule_controller import RuleController
    from src.control.conflict_gap_controller import ConflictGapController,ConflictGapConfig
    from pathlib import Path
    monkeypatch.setattr(RuleController,'reset',lambda self:None)
    c=object.__new__(ConflictGapController)
    c.gap_config=ConflictGapConfig(reciprocal_passby_enabled=True,reciprocal_courtesy_fallback=True,
        observed_occupancy_guard=True,swept_footprint_guard=True,preconflict_hold_guard=True)
    c.project_root=Path(__file__).resolve().parents[1];c.audit_dir=None
    c.supervisor_hook=None;c.arbiter_hook=None;c.edge_hook=None;c.reset()
    template,cars,vehicles=scene(gap=1.9)
    c.geometry=template.geometry;c.geometry.connections={v.connection.from_lane:v.connection for v in cars}
    c.timing=template.timing;c._inside_limit=template._inside_limit;c._vehicles=lambda api:vehicles
    c.state_by_vehicle={};c.crossing_authorized_vehicle_ids=set();c.execution_right_vehicle_ids=set()
    c.previous_control_modes={};c.rows={'control_modes':[],'safety_decisions':[]};c._internal_junction_cap=lambda _:None
    calls=[]
    def choose(controller,order,result,shadow,vehicles,now):
        calls.append('reciprocal');controller.reciprocal_active=set(vehicles);return order,result
    original=c._try_new_promotion
    def courtesy(*args):
        calls.append('courtesy');assert c.reciprocal_active==set(vehicles)
        assert original(*args) is None
    monkeypatch.setattr(rp,'choose',choose);monkeypatch.setattr(c,'_try_new_promotion',courtesy)
    c.decide_vehicles(0,libsumo=SimpleNamespace())
    assert calls==['reciprocal','courtesy']


def test_four_expression_validation_backward_compatibility_and_threshold_bounds():
    old={k:v for k,v in DEFAULT.items() if k!='net_benefit_threshold_s'}
    assert DynamicRowOperator(old).net_benefit_threshold_s({}, {})==.25
    for value,expected in [('0',.1),('100',1.5)]:
        assert DynamicRowOperator({**DEFAULT,'net_benefit_threshold_s':value}).net_benefit_threshold_s({},{})==expected
    for expression in ['u_feat["vehicle_id"]','__import__("os")','2 ** 3', '+'.join(['1']*40)]:
        with pytest.raises(ValueError):DynamicRowOperator({**DEFAULT,'net_benefit_threshold_s':expression})


def test_live_binding_joint_ranking_incumbent_and_between_tick_fallback():
    snapshot=dict(time=1.,posterior={'deter':np.zeros((1,3))},vehicle_ids=['a','b'],control=[True,True])
    captured=[]
    scorer=SimpleNamespace(score=lambda post,p,t,c,seed:(captured.append((p,t)) or np.array([0.,20.])))
    order=[SimpleNamespace(vehicle_id=v) for v in ['a','b']]
    result={v:(SimpleNamespace(entry_time=10.,free_flow_entry_time=0.),) for v in ['a','b']}
    candidates=[dict(edges=[],order=order,result=result,score=1.),dict(edges=[('a','b')],order=order,result=result,score=.99)]
    controller=SimpleNamespace()
    rank=bind_counterfactual_ranker(controller,scorer,lambda:snapshot,max_age_s=.4,clip_timing=True,joint_beta=.35)
    scores=rank(candidates,now=1.2)
    np.testing.assert_allclose(scores,-standardize([1.,.99])+.35*standardize([0.,20.]))
    # Stage 6 uses actual active edges: the incumbent has no priority edge.
    np.testing.assert_array_equal(captured[0][0], [[0.,0.],[1.,-1.]])
    assert np.max(captured[0][1])==2.4
    with pytest.raises(ValueError,match='Stale'):rank(candidates,now=1.5)
    snapshot['vehicle_ids'][1]='new'
    with pytest.raises(ValueError,match='Uncontrollable'):rank(candidates,now=1.2)
    assert encode_proposals(np.zeros((5,2)),np.zeros((5,2)),[True,True])['residual'].shape==(5,8,2,2)


def test_choose_includes_incumbent_and_counts_changed_choice(monkeypatch):
    c,order,vehicles=scene(gap=1.9);c.gap_config=replace(c.gap_config,wm_counterfactual_scorer_enabled=True)
    base=c._plan_pass(order,vehicles,0.)
    batches=[]
    def rank(candidates,now):batches.append(candidates);return [1.]+[0.]*(len(candidates)-1)
    c.counterfactual_ranker=rank
    _,result=rp.choose(c,order,base,base,vehicles,0)
    assert packed(result)==packed(base) and 2<=len(batches[0])<=5
    assert c.reciprocal_stats['wm_ranked_clusters']==c.reciprocal_stats['wm_changed_choice_count']==1


def test_zero_observer_updates_history_without_actor_actions():
    from src.wmrl.dreamer_traffic import TrafficPolicy,N,F
    snapshots=[]
    policy=TrafficPolicy(None,zero=True,observer_step=lambda carry,obs:(snapshots.append(obs) or {'deter':np.ones((1,2))}))
    for _ in range(2):
        result=policy.mean(np.zeros((N,F)),np.zeros(N,bool),None,None,controllable=np.zeros(N,bool),
                           vid=np.full(N,-1),lane=np.full(N,-1))
        assert not np.any(result)
    assert bool(snapshots[0]['is_first']) and not bool(snapshots[1]['is_first'])
    assert policy.observations.frames==2 and not np.any(policy.rows[-1]['residual'])


def test_training_selection_safety_then_tails_then_externality():
    from scripts.stage4_ablation_benchmark import selection_key,TRAIN,DEV,ARMS
    assert TRAIN==((1000,.6,1002),(1200,.8,1003),(1400,1.,1004)) and len(ARMS)==6
    assert not {s for _,_,s in TRAIN}&{s for _,_,s in DEV}
    base=dict(all_train_safety_gates_passed=True,ICV_over2s_tails=2,HDV_over2s_tails=0,
              ICV_tl_delta=-1.,HDV_tl_delta_vs_G0=0.)
    assert selection_key(base)<selection_key({**base,'all_train_safety_gates_passed':False,'ICV_over2s_tails':0})
    assert selection_key(base)<selection_key({**base,'HDV_over2s_tails':1,'ICV_tl_delta':-10.})
    assert selection_key(base)<selection_key({**base,'HDV_tl_delta_vs_G0':1.})


def test_net_benefit_operator_receives_actual_geometric_deficit(monkeypatch):
    c,order,vehicles=scene(gap=0)
    c.gap_config=replace(c.gap_config,reciprocal_max_yield_s=1.,dynamic_row_operator_path='test_operator')
    order[0].s=-40.;order[0].distance=40.;order[0].speed=4.
    base=c._plan_pass(order,vehicles,0.)
    seen=[]
    class Operator(DynamicRowOperator):
        def net_benefit_threshold_s(self,u_feat,v_feat,gap_deficit_s):
            seen.append(gap_deficit_s)
            return .1
    c.dynamic_row_operator=Operator()
    rp.choose(c,order,base,base,vehicles,0.)
    expected=rp.geometric_deficit_s(c,order[1],order[0],base,0.)
    assert seen==[pytest.approx(expected)] and expected>0
