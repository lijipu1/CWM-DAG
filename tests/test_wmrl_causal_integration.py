import numpy as np
import pytest
from src.wmrl import rssm as M,causal_rewards as C,causal_features as F


def readout(seed,dim=193):
    rng=np.random.default_rng(seed);p={}
    for name,sizes in [('cost',[dim,128,64,4]),('exit',[dim,64,1])]:
        for i,(a,b) in enumerate(zip(sizes[:-1],sizes[1:])):
            p[f'{name}_w{i}']=(rng.normal(size=(a,b))*.03).astype(np.float32)
            p[f'{name}_b{i}']=np.full(b,.1,np.float32)
    p['mean']=np.zeros(dim,np.float32);p['scale']=np.ones(dim,np.float32)
    return p


def inputs(rich=False,signed=False):
    raw=np.zeros((1,3,M.F),np.float32);raw[...,0]=1;raw[0,:2,12]=1;raw[0,2,14]=1
    raw[0,:,15]=[.2,.5,.8];mask=np.ones((1,3),np.float32);ctrl=raw[...,12]
    state=(np.zeros((1,3,M.H),np.float32),np.zeros((1,3,M.Z),np.float32))
    return state,np.zeros((1,3,3),np.float32),dict(raw=raw,mask=mask,ctrl=ctrl,lane=np.zeros((1,3),np.int32),
        history=F.initialize(raw,mask,ctrl,rich=rich,signed=signed))


@pytest.mark.parametrize('dim',[193,277,349])
def test_migration_preserves_backbone_and_exact_member_reward_expectation(dim):
    old=M.init(98);members=[readout(1,dim),readout(2,dim),readout(3,dim)];p=C.upgrade(old,members);C.validate(p)
    for k in old:np.testing.assert_array_equal(p[k],old[k])
    state,a,c=inputs(rich=dim>=277,signed=dim==349);r,s=M.token_rewards(p,state,a,np,**c)
    individual=[M.token_rewards(C.upgrade(old,[m]),state,a,np,**c) for m in members]
    np.testing.assert_allclose(r,np.mean([v[0] for v in individual],0),atol=1e-7)
    np.testing.assert_allclose(M.sigmoid(s,np),np.mean([M.sigmoid(v[1],np) for v in individual],0),atol=1e-7)
    amp,_,_=M.event_reward_components(p,state,a,np,**c)
    np.testing.assert_allclose(r,(1-M.sigmoid(s,np))[...,None]*amp,atol=1e-7)
    with pytest.raises(ValueError,match='prefix ledger'):M.token_rewards(p,state,a,np,**(c|{'history':None}))


def test_graph_action_adapter_has_live_gradient_and_full_loss_accepts_history():
    import jax,jax.numpy as jnp
    from src.wmrl import rssm_training as T
    old=M.init(99);p=jax.tree.map(jnp.asarray,C.upgrade(old,[readout(1)]));state,a,c=inputs()
    a[...,0]=.4
    grad=jax.grad(lambda p:M.token_rewards(p,state,a,jnp,**c)[0].sum())(p)
    assert np.linalg.norm(np.asarray(grad['causal_graph_w']))>0
    # The complete RSSM, reconstruction, auxiliary, event and one-step losses run.
    frames=6;repeat=lambda v:jnp.asarray(np.repeat(v[None],frames,axis=0))
    b={k:repeat(c[k]) for k in ('mask','ctrl','lane')}
    b.update(x=repeat(c['raw']),vid=repeat(np.arange(3,dtype=np.int32)[None]),action=repeat(a),previous=repeat(a),
        reward_history=repeat(c['history']),has=b['mask'],survival=b['mask'],
        token_reward=jnp.zeros((frames,1,3,3)),reward=jnp.zeros((frames,1,3)),done=jnp.zeros((frames,1)),
        y=jnp.zeros((frames,1,3,2)))
    loss,_=jax.jit(lambda p:T.model_loss(p,b,jnp.zeros(M.F),jnp.ones(M.F),jax.random.key(1),multi_step_weight=0))(p)
    assert np.isfinite(float(loss))
    updated,metrics=jax.jit(lambda p:T.model_loss(p,b,jnp.zeros(M.F),jnp.ones(M.F),jax.random.key(1),
        multi_step_weight=0,prior_control_weight=1.))(p)
    np.testing.assert_allclose(updated-loss,metrics['prior_control'],rtol=1e-5,atol=1e-6)
    assert np.isfinite(float(metrics['prior_control_brier']))
    states,_=T.posterior(p,b,jnp.zeros(M.F),jnp.ones(M.F),jax.random.key(2))
    rollout=T.fixed_cohort_rollout(p,states,b,jnp.zeros(M.F),jnp.ones(M.F),0,3)
    assert len(rollout)==3 and np.isfinite(np.asarray(rollout[-1][0])).all()


@pytest.mark.parametrize('dim',[193,277,349])
def test_versioned_runtime_tracks_same_prefix_and_does_not_alter_old_policy(tmp_path,dim):
    from src.wmrl.policy_runtime import ResidualPolicy
    p=C.upgrade(M.init(100),[readout(2,dim)]);path=tmp_path/'causal.npz'
    M.export(path,dict(params=p,mean=np.zeros(M.F),scale=np.ones(M.F)),M.init_actor(101),{})
    runtime=ResidualPolicy(path,M.F,2.4,bilateral=True).recurrent
    x=np.zeros((M.N,M.F),np.float32);mask=np.zeros(M.N,np.float32);mask[0]=1;x[0,0]=1;x[0,12]=1
    ids=np.full(M.N,-1,np.int32);ids[0]=12;lane=np.full(M.N,-1,np.int32);lane[0]=0
    ledger=F.PrefixTracker(.4,rich=dim>=277,signed=dim==349)
    for _ in range(3):
        runtime.act(x,mask,mask,ids,lane=lane)
        np.testing.assert_array_equal(runtime.reward_history[0],ledger.update(x,mask,ids,mask))
