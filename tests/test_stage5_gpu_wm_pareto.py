from dataclasses import replace
from types import SimpleNamespace
import numpy as np
import pytest
from src.wmrl.counterfactual_passby_scorer import seconds_joint_cost,bind_counterfactual_ranker,LiveDreamerRanker
from test_reciprocal_passby import scene,packed
from src.control import reciprocal_passby as rp

@pytest.mark.parametrize('physical,wm,expected', [([0,-.08],[0,-.006],[0,.07]),([0,.06],[0,.008],[0,-.14])])
def test_two_candidate_live_fusion_veto_and_promotion(physical,wm,expected):
    snapshot=dict(time=0.,posterior={'deter':np.zeros((1,3))},vehicle_ids=['a','b'],control=[True,True])
    ranker=object.__new__(LiveDreamerRanker)
    ranker.scorer=SimpleNamespace(score=lambda *a,**kw:np.array(wm))
    ranker.reset=lambda:None;ranker._snapshot=lambda:snapshot
    controller=SimpleNamespace(gap_config=SimpleNamespace(wm_seconds_weight=.5))
    ranker.attach(controller)
    order=[SimpleNamespace(vehicle_id=v) for v in ['a','b']]
    result={v:(SimpleNamespace(entry_time=0.,free_flow_entry_time=0.),) for v in ['a','b']}
    batch=[dict(edges=[],order=order,result=result,score=physical[0]),dict(edges=[('a','b')],order=order,result=result,score=physical[1])]
    scores=controller.counterfactual_ranker(batch,now=0.)
    np.testing.assert_allclose(-scores,expected,atol=1e-9)
    assert int(np.argmax(scores))==(0 if physical[1]<0 else 1)

def test_seconds_clip_and_invalid_inputs():
    np.testing.assert_allclose(seconds_joint_cost([7,7,7],[2,-100,100]),[0,1.5,-1.5])
    for p,w in [([0,float('nan')],[0,0]),([0],[0,1]),([],[])]:
        with pytest.raises(ValueError):seconds_joint_cost(p,w)

def test_choose_veto_counts_and_safe_margin_pool():
    c,order,vehicles=scene(gap=1.9)
    c.gap_config=replace(c.gap_config,wm_counterfactual_scorer_enabled=True)
    base=c._plan_pass(order,vehicles,0.);batches=[]
    def rank(cs,now):
        batches.append(cs)
        assert all(x['score']<=cs[0]['score']+.35 for x in cs[1:])
        return [0.]+[-1.]*(len(cs)-1)
    c.counterfactual_ranker=rank
    _,result=rp.choose(c,order,base,base,vehicles,0.)
    assert packed(result)==packed(base) and 2<=len(batches[0])<=5
    assert c.reciprocal_stats['wm_vetoed_count']==1

def test_exact_schema_local_mock_and_pareto_selection():
    from scripts.stage5_ablation_benchmark import mock_preflight,selection_key
    r=mock_preflight();assert r['passed'] and r['cli_calls']==0
    assert all(n<=100 for c in r['mock_ast_nodes'] for n in c.values())
    m=dict(all_train_safety_gates_passed=True,ICV_over2s_tails=2,HDV_over2s_tails=0,ICV_tl_delta=-1,rolling_rate=.5,HDV_tl_delta_vs_G0=0)
    assert selection_key(m)<selection_key({**m,'rolling_rate':0})
    assert selection_key(m)<selection_key({**m,'all_train_safety_gates_passed':False,'ICV_over2s_tails':0})
    assert selection_key(m)<selection_key({**m,'HDV_over2s_tails':1,'ICV_tl_delta':-100})

def test_choose_promotes_nonimproving_certified_candidate_and_respects_margin():
    for margin,expected in ((.35,1),(.01,0)):
        c,order,vehicles=scene(gap=1.9)
        c.gap_config=replace(c.gap_config,wm_counterfactual_scorer_enabled=True,wm_candidate_margin=margin)
        # Sparsity penalty makes the otherwise certified candidate cost +0.061.
        c.dynamic_row_operator.cooperative_priority_bonus=lambda *args:-.84
        base=c._plan_pass(order,vehicles,0.);seen=[]
        def rank(cs,now):
            seen.append(cs)
            assert 0 < cs[1]['score']-cs[0]['score'] < .35
            return -seconds_joint_cost([x['score'] for x in cs],[0,.008])
        c.counterfactual_ranker=rank
        rp.choose(c,order,base,base,vehicles,0.)
        assert len(seen)==expected
        assert c.reciprocal_stats['wm_promoted_count']==expected
        assert c.reciprocal_stats['wm_changed_choice_count']==expected
