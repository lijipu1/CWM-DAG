from collections import Counter
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import json
import os
import numpy as np
import pytest
from src.wmrl.counterfactual_passby_scorer import make_official_scorer,official_rollout,plan_residual,LiveDreamerRanker
from src.control import reciprocal_passby as rp
from src.control.conflict_gap_controller import ConflictGapConfig
from test_reciprocal_passby import scene,packed


def test_tiny_official_rssm_exact_crn():
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'third_party/dreamerv3'))
    import elements
    import embodied.jax
    import jax
    import jax.numpy as jnp
    import ninjax as nj
    from dreamerv3.rssm import RSSM
    from src.wmrl.counterfactual_passby_scorer import encode_proposals
    dyn=RSSM(dict(residual=elements.Space(np.float32,(3,2),-1,1),gate=elements.Space(np.int32,(3,),0,3)),deter=32,hidden=16,stoch=4,classes=4,blocks=4,name='stage6_dyn')
    head=dict(layers=1,units=16,act='silu',norm='rms',output='symexp_twohot',outscale=1.,bins=31)
    agent=SimpleNamespace(dyn=dyn,feat2tensor=lambda x:jnp.concatenate((x['deter'],x['stoch'].reshape((*x['stoch'].shape[:-2],-1))),axis=-1),
        rew=embodied.jax.MLPHead(elements.Space(np.float32,()),name='stage6_rew',**head),
        slowval=embodied.jax.MLPHead(elements.Space(np.float32,()),name='stage6_val',**head),
        con=embodied.jax.MLPHead(elements.Space(bool,(),0,2),name='stage6_con',layers=1,units=16,output='binary'),valnorm=SimpleNamespace(stats=lambda:(jnp.array(0.),jnp.array(1.))))
    posterior=dyn.initial(1);p=np.array([[.5,-.5,0],[-.5,.5,0],[0,0,0],[.5,-.5,0]],np.float32);t=p*.7
    actions=encode_proposals(p[:1],t[:1],[True,True,False],horizon=3)
    params,_=nj.pure(lambda p,a:official_rollout(agent,p,a))({},posterior,actions,seed=11,create=True)
    scorer=make_official_scorer(agent,params,horizon=3)
    for seed in (1,11,71):
        score=scorer.score(posterior,p,t,[True,True,False],seed=seed)
        assert abs(float(score[0]-score[3]))==0.
        np.testing.assert_array_equal(score,scorer.score(posterior,p,t,[True,True,False],seed=seed))
        assert score[0]!=score[1]


def test_production_checkpoint_exact_crn():
    # Real checkpoint, no traffic seed or heldout observation is consumed.
    root=Path(__file__).resolve().parents[1]
    checkpoint=root/'outputs/stage2_scorer/production_checkpoint.pkl'
    ranker=LiveDreamerRanker(checkpoint,root,platform='cuda' if os.environ.get('JAX_PLATFORMS')=='cuda' else 'cpu')
    from src.wmrl.dreamer_traffic import N,F
    for _ in range(2):ranker.policy.mean(np.zeros((N,F)),np.zeros(N,bool),None,None,controllable=np.zeros(N,bool),vid=np.full(N,-1),lane=np.full(N,-1))
    control=np.zeros(N,bool);control[:2]=True
    p=np.zeros((4,N),np.float32);p[1,:2]=[.5,-.5];p[2,:2]=[-.4,.4];t=p*.7
    score=ranker.scorer.score(ranker.policy.carry[1],p,t,control,seed=17)
    assert float(score[0]-score[3])==0.
    p[1]=p[0];t[1]=t[0]
    second=ranker.scorer.score(ranker.policy.carry[1],p,t,control,seed=17)
    assert float(second[0]-second[1])==0.
    assert float(second[0]-second[3])==0.


def test_noop_or_order_only_never_reaches_ranker(monkeypatch):
    c,order,vehicles=scene(gap=1.9);base=c._plan_pass(order,vehicles,0.)
    c.gap_config=replace(c.gap_config,wm_counterfactual_scorer_enabled=True)
    monkeypatch.setattr(rp,'rejection',lambda *a,**kw:None)
    original=c._priority_planner_copy
    def copy():
        p=original();p._plan_pass=lambda *a,**kw:base;return p
    monkeypatch.setattr(c,'_priority_planner_copy',copy)
    c.counterfactual_ranker=lambda *a,**kw:pytest.fail('No-op reached WM')
    _,result=rp.choose(c,order,base,base,vehicles,0.)
    assert packed(result)==packed(base)
    assert c.reciprocal_stats['skipped_noop_candidate']==2
    assert not c.reciprocal_stats['accepted']


def test_safe_corridor_promotes_only_certified_candidate():
    # Synthetic ROW reversal, but real kinematics and every real certificate.
    for enabled in (False,True):
        c,order,vehicles=scene(gap=1.8)
        c.gap_config=replace(c.gap_config,wm_counterfactual_scorer_enabled=enabled)
        base=c._plan_pass(order,vehicles,0.)
        c.geometry.yields=lambda a,b:True
        captured=[]
        def rank(batch,**kw):
            captured.extend(batch)
            for candidate in batch[1:]:
                assert rp.rejection(candidate['probe'],candidate['result'],base,base,vehicles,0.,candidate['edges']) is None
            return [0.]+[10. if x['wm_only_corridor'] else -1. for x in batch[1:]]
        c.counterfactual_ranker=rank
        _,result=rp.choose(c,order,base,base,vehicles,0.)
        if enabled:
            assert any(x.get('wm_only_corridor') for x in captured)
            assert c.reciprocal_stats['wm_promoted_count']==c.reciprocal_stats['accepted']==1
            assert c._regret_bounded(result,base,vehicles,0.,protect_all=True)
        else:
            assert not captured and packed(result)==packed(base)
            assert c.reciprocal_stats['rejected_net_benefit']>=1


def test_plan_action_slot_alignment_and_observer_previous_action():
    plans={'a':SimpleNamespace(entry_time=2.2,free_flow_entry_time=3.),'b':SimpleNamespace(entry_time=5.4,free_flow_entry_time=3.)}
    residual=plan_residual(['b','hdv','a',None],[True,False,True,False],plans,[('a','b')])
    np.testing.assert_allclose(residual,[[-1,1],[0,0],[1,-1],[0,0]],atol=1e-6)
    ranker=object.__new__(LiveDreamerRanker);ranker.prev_residual=np.zeros((96,2),np.float32);ranker.prev_residual[:4]=residual
    captured=[];ranker._observe=lambda c,o,a:(captured.append(np.array(a)) or c)
    ranker._observer_step((np.zeros(1),np.zeros(1)),{'is_first':np.array(False)})
    np.testing.assert_array_equal(captured[0][0],ranker.prev_residual)


def test_disabled_config_and_invalid_new_options():
    c,_,_=scene(False)
    for name in ('wm_net_benefit_relax_s','reciprocal_explore_prob','reciprocal_explore_seed'):assert name not in c._config_audit()
    for raw in ({'wm_net_benefit_relax_s':-1},{'wm_net_benefit_relax_s':float('nan')},{'reciprocal_explore_prob':1.1},{'reciprocal_explore_seed':.5}):
        with pytest.raises(ValueError):ConflictGapConfig.from_mapping(raw)


def test_stage6_registration_bounds_budget_and_pareto():
    from scripts.stage6_ablation_benchmark import mock_preflight,selection_key
    assert mock_preflight()['cli_calls']==0
    good=dict(six_safety_pass_cases=5,rolling_passby_rate=.52,icv_tl_mean_delta_s=-1.,icv_either_over_2s_count=5,hdv_tl_mean_delta_vs_G0_s=0.)
    collapsed={**good,'rolling_passby_rate':.2,'icv_either_over_2s_count':0}
    assert selection_key(good,.5)<selection_key(collapsed,.5)


def test_observe_stores_active_action_and_consumes_it_next_tick(monkeypatch):
    from src.wmrl.arrivals import physical_lanes
    from src.wmrl import obs as observation
    ranker=object.__new__(LiveDreamerRanker)
    ranker.reset()
    captured=[]
    ranker.agent=SimpleNamespace(enc=SimpleNamespace(initial=lambda _:np.zeros((1,1))),dyn=SimpleNamespace(initial=lambda _:dict(deter=np.zeros((1,2)))))
    ranker._observe=lambda carry,obs,prev:(captured.append(np.array(prev)) or carry)
    ranker.policy.costs.observe=lambda *a:None
    lane=physical_lanes()[0]
    cars={k:SimpleNamespace(vehicle_type=kind,connection=SimpleNamespace(from_lane=lane)) for k,kind in [('a','ICV'),('h','HDV')]}
    x=np.zeros((96,32),np.float32);mask=np.zeros(96,bool);mask[:2]=True
    monkeypatch.setattr(observation,'build_tokens',lambda *a:(x,mask,['a','h'],None))
    def mean(*a,**kw):
        ranker.policy.carry=ranker._observer_step(ranker.policy.carry,{'is_first':np.array(False)})
        ranker.policy.observations.slots=np.array([0,1]+[-1]*94)
        ranker.policy.rows.append(dict(control=np.array([1,0]+[0]*94)))
    ranker.policy.mean=mean
    c=SimpleNamespace(managed_ids={'a'},reciprocal_pairs={('a','h')},plans={},
        last_plans={'a':SimpleNamespace(entry_time=3.2,free_flow_entry_time=2.)},reciprocal_stats=Counter())
    ranker.observe(c,cars,0.,None)
    assert not np.any(captured[0])
    np.testing.assert_allclose(ranker.prev_residual[0],[1,.5])
    ranker.observe(c,cars,.2,None);assert len(captured)==1
    ranker.observe(c,cars,.4,None)
    np.testing.assert_allclose(captured[1][0,0],[1,.5])
    assert not np.any(captured[1][0,1:])
    ranker.reset();assert not np.any(ranker.prev_residual)


def test_deduplicate_and_exploration_deterministic(monkeypatch):
    original=rp.orientations
    monkeypatch.setattr(rp,'orientations',lambda *a,**kw:original(*a,**kw)*2)
    results=[]
    for _ in range(2):
        c,order,vehicles=scene(gap=1.9)
        c.gap_config=replace(c.gap_config,reciprocal_explore_prob=1.,reciprocal_explore_seed=2026112606)
        base=c._plan_pass(order,vehicles,0.)
        _,result=rp.choose(c,order,base,base,vehicles,0.)
        results.append(packed(result))
        assert c.reciprocal_stats['deduplicated_candidate']==1
        assert c.reciprocal_stats['explored_clusters']==1
        assert c._regret_bounded(result,base,vehicles,0.,protect_all=True)
    assert results[0]==results[1]


def test_incumbent_bonus_is_subtracted_symmetrically(monkeypatch):
    from src.control.llm_dynamic_row_synthesizer import DynamicRowOperator
    c,order,vehicles=scene(gap=1.9);base=c._plan_pass(order,vehicles,0.)
    rp.choose(c,order,base,base,vehicles,0.)
    assert c.reciprocal_pairs=={('alpha','beta')}
    bonus_calls=[]
    class Bonus(DynamicRowOperator):
        def cooperative_priority_bonus(self,u,v,gap):
            bonus_calls.append((u['arrival_shift'],v['arrival_shift'],gap))
            return .2
    c.dynamic_row_operator=Bonus()
    # No new orientations: the only bonus call must belong to the incumbent.
    monkeypatch.setattr(rp,'orientations',lambda *a,**kw:[])
    base=c._plan_pass(order,vehicles,.2)
    rp.choose(c,order,base,base,vehicles,.2)
    assert len(bonus_calls)==1
