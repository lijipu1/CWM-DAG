import numpy as np
import pytest
from src.wmrl import rssm as M,history_policy as HP,causal_rewards as C
from test_wmrl_causal_integration import readout,inputs


def test_history_migration_preserves_every_original_weight_and_prediction():
    old=M.init_actor(51);new=M.init_actor(51,history_dim=259)
    value=M.init_critic(52);extended=M.init_critic(52,history_dim=259)
    for a,b in ((old,new),(value,extended)):
        for k in a:np.testing.assert_array_equal(a[k],b[k])
    old['a_mu_w'][:]=.01;new['a_mu_w'][:]=.01
    state,_,ctx=inputs(signed=True);raw=ctx['raw'];history=ctx['history']
    kwargs=dict(raw=raw,mask=ctx['mask'],lane=ctx['lane'])
    before=M.actor_dist(old,state,raw,ctx['ctrl'],np,**kwargs)
    after=M.actor_dist(new,state,raw,ctx['ctrl'],np,history=history,**kwargs)
    for x,y in zip(before,after):np.testing.assert_array_equal(x,y)
    for p in (value,extended):
        result=M.critic_per_token(p,state,raw,ctx['mask'],ctx['ctrl'],np,lane=ctx['lane'],history=history)
        if p is value:reference=result
        else:np.testing.assert_array_equal(result,reference)
    with pytest.raises(ValueError,match='full observable prefix'):
        M.actor_dist(new,state,raw,ctx['ctrl'],np,**kwargs)
    new['actor_history1_w'][:]=.01
    changed=M.actor_dist(new,state,raw,ctx['ctrl'],np,history=history+1,**kwargs)
    assert not np.allclose(changed[0],before[0])


def test_history_runtime_uses_the_same_normalization_and_full_ledger(tmp_path):
    from src.wmrl.policy_runtime import ResidualPolicy
    p=C.upgrade(M.init(70),[readout(70,349)]);actor=M.init_actor(71,history_dim=259)
    actor['actor_history1_w'][:]=.03;actor['a_mu_w'][:]=.02
    path=tmp_path/'policy.npz';M.export(path,dict(params=p,mean=np.zeros(M.F),scale=np.ones(M.F)),actor,{})
    rt=ResidualPolicy(path,M.F,bilateral=True).recurrent
    raw=np.zeros((M.N,M.F),np.float32);raw[0,0]=1;raw[0,12]=1;raw[0,15]=1
    mask=np.zeros(M.N,np.float32);mask[0]=1;vid=np.full(M.N,-1,np.int32);vid[0]=4
    lane=np.full(M.N,-1,np.int32);lane[0]=0
    for _ in range(3):
        actual=rt.act(raw,mask,mask,vid,lane=lane)
        expected=M.actor(actor,rt.state,raw[None],mask[None],np,raw=raw[None],mask=mask[None],lane=lane[None],
                         history=HP.normalize(p,rt.reward_history,np))
        np.testing.assert_allclose(actual,expected[0],atol=1e-6)


def test_imagination_and_value_updates_keep_full_history_and_live_gradients():
    import jax,jax.numpy as jnp
    from src.wmrl import rssm_training as T
    p=jax.tree.map(jnp.asarray,C.upgrade(M.init(72),[readout(73,349)]))
    state,_,c=inputs(signed=True);raw=c['raw'];mask=c['mask'];ctrl=c['ctrl']
    b=jax.tree.map(jnp.asarray,dict(h=state[0],z=state[1],raw=raw,x=raw,mask=mask,ctrl=ctrl,lane=c['lane'],
        reward_history=c['history'],has=mask,returns=np.ones((1,3,3),np.float32)))
    actor=jax.tree.map(jnp.asarray,M.init_actor(74,history_dim=259))
    critic=jax.tree.map(jnp.asarray,M.init_critic(75,history_dim=259))
    optimizer,warmup,update=T.actor_critic_updaters(p,horizon=2,mean=jnp.zeros(M.F),scale=jnp.ones(M.F),interval_s=.4)
    value,_,loss=warmup(critic,optimizer.init(critic),b)
    assert np.isfinite(float(loss)) and np.linalg.norm(np.asarray(value['coop_history1_w']))>0
    trajectory=jax.jit(update.imagine_with_history)(actor,b,jax.random.key(76))
    np.testing.assert_allclose(trajectory[16][0],b['reward_history'])
    np.testing.assert_allclose(trajectory[16][1],trajectory[17][0])
    loss,grad=jax.jit(jax.value_and_grad(lambda a:update.actor_loss(a,value,b,jax.random.key(77),jnp.ones(2))[0]))(actor)
    assert np.isfinite(float(loss)) and all(np.isfinite(np.asarray(v)).all() for v in grad.values())


def test_teacher_prior_tracks_its_recorded_scale_and_freezes_gate_term():
    import jax.numpy as jnp
    from src.wmrl import rssm_training as T
    sigma=np.array([.15,.15,.314]);mu=np.zeros(3);active=np.array([1.,1.,0.])
    assert float(T.teacher_prior_kl(mu,sigma,active,sigma))==pytest.approx(0,abs=1e-6)
    mu[2]=100 # A frozen gate does not alter the prior penalty.
    assert float(T.teacher_prior_kl(mu,sigma,active,sigma))==pytest.approx(0,abs=1e-6)
    mu[1]=.3
    assert float(T.teacher_prior_kl(mu,sigma,active,sigma))==pytest.approx(2,abs=1e-5)
    old=.5*np.sum((mu**2+sigma**2-np.log(sigma**2)-1)*active)
    assert float(T.teacher_prior_kl(mu,sigma,active,(1.,1.,1.)))==pytest.approx(old,rel=1e-6)


def test_independent_continuous_and_gate_exploration_initialization():
    state,_,ctx=inputs(signed=True)
    p=M.init_actor(79,history_dim=259,initial_std=(.15,.15,.314))
    mu,sigma=M.actor_dist(p,state,ctx['raw'],ctx['ctrl'],np,raw=ctx['raw'],mask=ctx['mask'],lane=ctx['lane'],history=ctx['history'])
    np.testing.assert_allclose(mu,0,atol=1e-7)
    np.testing.assert_allclose(sigma[0,:2],np.tile([.15,.15,.314],(2,1)),atol=1e-7)
    with pytest.raises(ValueError,match='initial deviations'):M.init_actor(79,initial_std=(.15,.15,.7))
