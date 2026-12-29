import numpy as np
import pytest
from src.wmrl.counterfactual_passby_scorer import CounterfactualPassbyScorer, bilateral_exploration, encode_proposals, lambda_scores


def test_batched_shape_determinism_and_single_rollout():
    calls=[]
    def rollout(posterior,actions,seed):
        calls.append(actions['residual'].shape)
        r=actions['residual'].sum(axis=(2,3))
        return r,np.ones_like(r),np.ones_like(r)
    scorer=CounterfactualPassbyScorer(rollout,horizon=4)
    p=np.array([[.5,-.5,0.],[.2,-.2,0.]],np.float32)
    t=np.array([[-.7,1.,0.],[-.2,.2,0.]],np.float32)
    args=({'deter':np.ones((1,4))},p,t,[True,True,False])
    result=scorer.score(*args,seed=7)
    np.testing.assert_array_equal(result,scorer.score(*args,seed=7))
    assert result.shape==(2,) and calls==[(2,4,3,2)]*2
    with pytest.raises(ValueError): scorer.score(args[0],p,t,[True,False,False])


def test_lambda_return_matches_hand_calculation_and_terminal_mask():
    r=np.array([[1.,2.],[2.,3.]])
    v=np.ones_like(r)*10
    c=np.array([[1.,0.],[1.,1.]])
    np.testing.assert_allclose(lambda_scores(r,v,c,discount=.5,lambda_=1,tail_weight=0),[2.,6.])
    np.testing.assert_allclose(lambda_scores(r,v,c,discount=.5,lambda_=0,tail_weight=0),[6.,7.])
    with pytest.raises(ValueError): lambda_scores(r,v,np.full_like(r,np.nan))


def test_structured_exploration_only_on_matching_icv_edges():
    p,t=bilateral_exploration([(0,1),(1,2)],[True,True,True,False],seed=7)
    assert p[0]*p[1]<0 and t[0]*t[1]<0 and p[2]==t[2]==p[3]==t[3]==0
    np.testing.assert_array_equal(t,bilateral_exploration([(0,1),(1,2)],[True,True,True,False],seed=7)[1])
    with pytest.raises(ValueError): bilateral_exploration([(0,3)],[True,True,True,False])


def test_official_rssm_and_real_heads_batched_cpu(tmp_path):
    import sys
    from pathlib import Path
    from types import SimpleNamespace
    vendor=Path(__file__).resolve().parents[1]/'third_party/dreamerv3'
    sys.path.insert(0,str(vendor))
    import elements
    import embodied.jax
    import jax
    import jax.numpy as jnp
    import ninjax as nj
    from dreamerv3.rssm import RSSM
    from src.wmrl.counterfactual_passby_scorer import official_rollout
    action_space=dict(residual=elements.Space(np.float32,(3,2),-1,1),gate=elements.Space(np.int32,(3,),0,3))
    dyn=RSSM(action_space,deter=32,hidden=16,stoch=4,classes=4,blocks=4,name='stage1_dyn')
    head=dict(layers=1,units=16,act='silu',norm='rms',output='symexp_twohot',outscale=1.,bins=31)
    agent=SimpleNamespace(dyn=dyn,
        feat2tensor=lambda x:jnp.concatenate((x['deter'],x['stoch'].reshape((*x['stoch'].shape[:-2],-1))),axis=-1),
        rew=embodied.jax.MLPHead(elements.Space(np.float32,()),name='stage1_rew',**head),
        slowval=embodied.jax.MLPHead(elements.Space(np.float32,()),name='stage1_slowval',**head),
        con=embodied.jax.MLPHead(elements.Space(bool,(),0,2),name='stage1_con',layers=1,units=16,output='binary'),
        valnorm=SimpleNamespace(stats=lambda:(jnp.array(0.),jnp.array(1.))))
    pure=nj.pure(lambda posterior,actions:official_rollout(agent,posterior,actions))
    posterior=dyn.initial(1)
    actions=encode_proposals([[.5,-.5,0.],[-.5,.5,0.]], [[-.7,1.,0.],[1.,-.7,0.]], [True,True,False],horizon=3)
    single={k:v[:1] for k,v in actions.items()}
    params,first=pure({},posterior,single,seed=11,create=True)
    def mapped(params,p,a,key):
        result=jax.vmap(lambda r,g:pure(params,p,dict(residual=r[None],gate=g[None]),seed=key)[1])(a['residual'],a['gate'])
        return params,jax.tree.map(lambda x:x[:,0],result)
    compiled=jax.jit(mapped)
    new,second=compiled(params,posterior,actions,jax.random.PRNGKey(11))
    _,third=compiled(params,posterior,actions,jax.random.PRNGKey(11))
    for a,b in zip(second,third):
        assert a.shape==(2,3)
        np.testing.assert_array_equal(a,b)
        assert np.isfinite(a).all()
    for k in params: np.testing.assert_array_equal(params[k],new[k])
    assert not np.array_equal(second[0][0],second[0][1])


def test_online_binding_requires_current_posterior_and_controllable_slots():
    from types import SimpleNamespace
    from src.wmrl.counterfactual_passby_scorer import bind_counterfactual_ranker
    controller=SimpleNamespace()
    snapshot={'time':1.,'posterior':{'deter':np.zeros((1,3))},'vehicle_ids':['v','u',None],
              'control':[True,True,False]}
    captured=[]
    scorer=SimpleNamespace(score=lambda posterior,p,t,c,seed:(captured.append((p,t,c)) or np.array([1.])))
    candidate=dict(edges=[('u','v')],order=[SimpleNamespace(vehicle_id=x) for x in ('u','v')],
        result={x:(SimpleNamespace(entry_time=t,free_flow_entry_time=2.),) for x,t in [('u',1.8),('v',2.4)]})
    rank=bind_counterfactual_ranker(controller,scorer,lambda:snapshot)
    assert rank([candidate],now=1.)[0]==1.
    np.testing.assert_allclose(captured[0][1],[[.4,-.2,0.]])
    with pytest.raises(ValueError,match='Stale'):rank([candidate],now=1.2)
    snapshot['control'][0]=False
    with pytest.raises(ValueError,match='Uncontrollable'):rank([candidate],now=1.)
