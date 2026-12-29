"""Numerical/runtime contracts for the new research recurrent policy."""
import csv,json
import numpy as np
import pytest
from src.wmrl import rssm_legacy as M


def test_posterior_and_policy_numpy_jax_match():
    import jax.numpy as jnp
    p=M.init(7);a=M.init_actor(8);rng=np.random.default_rng(9)
    x=rng.normal(size=(2,M.N,M.F)).astype(np.float32)
    mask=rng.random((2,M.N))>.4;ctrl=mask&(rng.random((2,M.N))>.5)
    state=(np.zeros((2,M.H),np.float32),np.zeros((2,M.Z),np.float32))
    previous=np.zeros((2,M.N,3),np.float32)
    mean=np.zeros(M.F,np.float32);scale=np.ones(M.F,np.float32);noise=np.zeros((2,M.Z),np.float32)
    for _ in range(3):
        ns,_=M.observe(p,state,previous,x,mask,ctrl,mean,scale,noise,np)
        js,_=M.observe(p,state,previous,x,mask,ctrl,mean,scale,noise,jnp)
        for n,j in zip(ns,js):np.testing.assert_allclose(n,j,atol=1e-5)
        logits=M.actor(a,ns,x,ctrl,np)
        np.testing.assert_allclose(logits,M.actor(a,js,x,ctrl,jnp),atol=1e-5)
        assert np.all(np.argmax(logits,axis=-1)==0)
        state=ns


def test_lambda_return_known_terminal_and_bootstrap():
    from src.wmrl.rssm_training import lambda_returns
    import jax.numpy as jnp
    r=jnp.array([[[1.,2.,3.]],[[4.,5.,6.]]]);v=jnp.ones_like(r)*10
    # lambda=1, terminal second transition: r0+gamma*r1, regardless of V.
    actual=np.asarray(lambda_returns(r,jnp.array([[.9],[0.]]),v,v[-1],1.))
    np.testing.assert_allclose(actual[:,0],[[4.6,6.5,8.4],[4,5,6]],rtol=1e-6)
    # lambda=0 is the one-step target, not an off-by-one bootstrap.
    actual=np.asarray(lambda_returns(r,jnp.array([[.9],[.9]]),v,v[-1],0.))
    np.testing.assert_allclose(actual[:,0],[[10,11,12],[13,14,15]],rtol=1e-6)


def test_reward_conservation_including_unobserved_vehicle(tmp_path):
    from src.wmrl.sequence_data import episode
    pair=tmp_path/'teacher/f800/penetration_100/seed_1001';runtime=pair/'controlled/runtime';runtime.mkdir(parents=True)
    x=np.zeros((2,M.N,M.F),np.float16);mask=np.zeros((2,M.N),bool);mask[:,0]=True
    ids=np.full((2,M.N),-1);ids[:,0]=0
    np.savez(runtime/'rl_transitions.npz',time=[0,1],tokens=x,mask=mask,vid=ids,action=np.zeros((2,M.N,2)),controllable=mask)
    (runtime/'rl_vehicle_ids.json').write_text('["observed"]')
    (pair/'paired_comparison.json').write_text('{"eligible_for_aggregate":true}')
    with (pair/'paired_vehicle_deltas.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=['vehicle_id','vehicle_type','time_loss_delta','waiting_time_delta']);w.writeheader()
        w.writerows([dict(vehicle_id='observed',vehicle_type='ICV',time_loss_delta=-4,waiting_time_delta=-1),
                     dict(vehicle_id='unobserved',vehicle_type='ICV',time_loss_delta=3,waiting_time_delta=1),
                     dict(vehicle_id='hdv',vehicle_type='HDV',time_loss_delta=2,waiting_time_delta=1)])
    e=episode(pair)
    assert e['vehicles']==3 and e['unobserved']==2
    np.testing.assert_allclose(e['reward'].sum(0),e['paired_sum'],atol=1e-6)
    assert e['paired_sum'][0]==.5 and e['paired_sum'][2]==2
    np.testing.assert_allclose(e['returns'][1],e['reward'][2])
    np.testing.assert_allclose(e['returns'][0],.99*e['reward'][2])
    assert e['done'].tolist()==[False,False,True]


def test_export_replay_and_actual_action_feedback(tmp_path):
    from src.wmrl.policy_runtime import ResidualPolicy
    p=M.init(8);a=M.init_actor(9);path=tmp_path/'policy.npz'
    M.export(path,dict(params=p,mean=np.zeros(M.F),scale=np.ones(M.F)),a,{})
    policy=ResidualPolicy(path,M.F)
    x=np.zeros((M.N,M.F),np.float32);mask=np.ones(M.N,bool)
    out=policy.mean(x,mask,None,None,controllable=mask)
    assert np.all(out==0)
    executed=out.copy();executed[3]=[0,0,-1]
    policy.record_action(executed)
    np.testing.assert_array_equal(policy.recurrent.previous[0],executed)


def test_auc_ties_are_not_artificially_ranked():
    from src.wmrl.rssm_training import auc
    assert auc([1,1,1,1],[True,True,False,False])==.5


def test_twenty_step_imagination_updates_actor_and_all_critics():
    import jax
    import jax.numpy as jnp
    from src.wmrl.rssm_training_legacy import actor_critic_updaters
    model=jax.tree.map(jnp.asarray,M.init(31))
    actor=jax.tree.map(jnp.asarray,M.init_actor(32))
    values=jax.tree.map(jnp.asarray,M.init_critic(33))
    batch=dict(h=jnp.zeros((2,M.H)),z=jnp.ones((2,M.Z))*.1,
        x=jnp.zeros((2,M.N,M.F)),ctrl=jnp.ones((2,M.N)),returns=jnp.ones((2,3)))
    opt,_,update=actor_critic_updaters(model,horizon=20)
    trained,_,critics,_,_,metrics=update(actor,opt.init(actor),values,opt.init(values),values,
                                      batch,jax.random.key(34),jnp.ones(2))
    assert float(jnp.linalg.norm(trained['a1_w']-actor['a1_w']))>0
    for k in ('coop','tail','hdv'):
        assert float(jnp.linalg.norm(critics[k+'1_w']-values[k+'1_w']))>0
    assert all(np.isfinite(float(v)) for v in metrics.values())
