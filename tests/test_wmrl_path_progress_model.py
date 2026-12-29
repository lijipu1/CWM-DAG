import json
import numpy as np
import pytest
from src.wmrl import rssm as M,causal_rewards as C,path_progress as PP,causal_features as CF
from tests.test_wmrl_lane_geometry import model,scene
from scripts.wmrl_upgrade_lane_geometry import migrate as physical
from scripts.wmrl_upgrade_kinematics import migrate as coupled
from scripts.wmrl_upgrade_cumulative_motion import migrate as bounded
from scripts.wmrl_upgrade_recorded_clock import migrate as clock
from scripts.wmrl_upgrade_noncooperative_graph import migrate as obstacle
from scripts.wmrl_upgrade_path_progress import migrate


def parent():return obstacle(clock(bounded(coupled(physical(model())))))


def sequence(n=6,t=22):
    raw,mask,ctrl,lane=scene(n);raw[0,15]=.02
    raw=np.broadcast_to(raw,(t,1,n,M.F)).copy()
    raw[1:,0,0,15]=0;raw[1:,0,0,18]=1
    mask=np.broadcast_to(mask,(t,1,n)).copy();ctrl=np.broadcast_to(ctrl,mask.shape).copy()
    lane=np.broadcast_to(lane,mask.shape).copy()
    ids=np.where(mask,np.broadcast_to(np.arange(n),mask.shape),-1).astype(np.int32)
    progress=PP.trajectory(raw[:,0],mask[:,0],ids[:,0])[:,None]
    history=np.stack([CF.initialize(x,m,c,rich=True,signed=True) for x,m,c in zip(raw,mask,ctrl)])
    return dict(x=raw,mask=mask,ctrl=ctrl,lane=lane,vid=ids,previous=np.zeros((t,1,n,3),np.float32),
        action=np.zeros((t,1,n,3),np.float32),progress=progress,reward_history=history,
        canonical_lane=np.ones((t,1),np.float32),arrival_state=np.zeros((t,1,24),np.float32))


def test_migration_preserves_all_modules_and_fails_closed_on_missing_context(tmp_path):
    old=parent();new=migrate(old);C.validate(new['params'])
    assert C.kind(new['params'])==C.PROGRESS_POLICY_KIND and not new['joint_qualified']
    for k,v in old['params'].items():assert v.tobytes()==new['params'][k].tobytes()
    p=new['params'];raw,mask,ctrl,lane=scene();state=(np.zeros((3,M.H),np.float32),np.zeros((3,M.Z),np.float32))
    with pytest.raises(ValueError,match='path-memory'):
        M.prior(p,state,np.zeros((3,3),np.float32),np,raw=raw,mask=mask,ctrl=ctrl,lane=lane)
    actor=M.init_actor(11,lane_geometry=True,noncooperative_obstacles=True)
    M.export(tmp_path/'v13.npz',new,actor,{})
    from src.wmrl.policy_runtime import ResidualPolicy
    runtime=ResidualPolicy(tmp_path/'v13.npz',M.F,2.4,bilateral=True).recurrent
    b=sequence(M.N,3)
    for t in range(3):runtime.act(b['x'][t,0],b['mask'][t,0],b['ctrl'][t,0],b['vid'][t,0],lane=b['lane'][t,0])
    np.testing.assert_array_equal(runtime.prev_progress,b['progress'][2])
    meta=json.loads((tmp_path/'v13.json').read_text());meta.pop('path_progress_schema');(tmp_path/'v13.json').write_text(json.dumps(meta))
    with pytest.raises(ValueError,match='provenance'):ResidualPolicy(tmp_path/'v13.npz',M.F,2.4,bilateral=True)


def test_zero_adapters_preserve_complete_posterior_and_twenty_step_forecast():
    import jax,jax.numpy as jnp
    from src.wmrl import rssm_training as T
    before=parent()['params'];after=M.with_path_progress(before);b=jax.tree.map(jnp.asarray,sequence())
    mean=jnp.zeros(M.F);scale=jnp.ones(M.F);key=jax.random.key(71)
    fn=jax.jit(lambda p,b:T.posterior(p,b,mean,scale,key))
    left=fn(before,b);right=fn(after,b)
    for x,y in zip(jax.tree.leaves(left),jax.tree.leaves(right)):np.testing.assert_allclose(x,y,rtol=1e-6,atol=1e-7)
    forecast=jax.jit(lambda p,s:T.fixed_cohort_rollout(p,s,b,mean,scale,1,20))
    for x,y in zip(jax.tree.leaves(forecast(before,left[0])),jax.tree.leaves(forecast(after,right[0]))):
        np.testing.assert_allclose(x,y,rtol=1e-6,atol=1e-7)
    missing=dict(b);missing.pop('progress')
    with pytest.raises(ValueError,match='observed-prefix'):fn(after,missing)


def test_observed_position_reaches_full_prior_and_posterior_with_trainable_gradients():
    import jax,jax.numpy as jnp
    b=sequence();p=M.with_path_progress(parent()['params'])
    raw,mask,ctrl,lane,progress=[jnp.asarray(b[k][2]) for k in ('x','mask','ctrl','lane','progress')]
    state=(jnp.ones((1,6,M.H))*.1,jnp.ones((1,6,M.Z))*.1)
    def loss(p):
        prior=M.prior(p,state,jnp.zeros((1,6,3)),jnp,raw=raw,mask=mask,ctrl=ctrl,lane=lane,progress=progress)
        emb=M.encode(p,raw,mask,ctrl,jnp.zeros(M.F),jnp.ones(M.F),jnp,progress)
        return sum(jnp.square(v).sum() for v in prior)+jnp.square(emb).sum()
    gradient=jax.jit(jax.grad(loss))(p)
    for name in ('enc0','prior_ego','msg_stat','msg_coop','msg_follow'):
        assert np.isfinite(gradient['progress_'+name+'_w']).all()
    for name in ('enc0','prior_ego','msg_stat','msg_follow'):
        assert np.max(np.abs(gradient['progress_'+name+'_w']))>1e-8
    p['progress_prior_ego_w'][:]=.1
    before=M.prior(p,state,jnp.zeros((1,6,3)),jnp,raw=raw,mask=mask,ctrl=ctrl,lane=lane,progress=progress)
    after=M.prior(p,state,jnp.zeros((1,6,3)),jnp,raw=raw,mask=mask,ctrl=ctrl,lane=lane,progress=progress.at[0,0,0].add(.2))
    assert max(np.max(np.abs(x-y)) for x,y in zip(before,after))>1e-6


def test_population_and_actor_share_predicted_progress_and_ignore_future_observations():
    import jax,jax.numpy as jnp
    from src.wmrl import rssm_training as T,population_rollout as P,graph as G
    from tests.test_wmrl_arrivals import model as arrival_model
    params=M.with_path_progress(parent()['params'])
    params['ctrl_w'][:]=0;params['ctrl_b'][:]=-100
    params['progress_prior_ego_w'][:]=.1
    arrival=arrival_model(.03)
    graph=G.geometry_contract()
    for group in range(24):
        candidates=np.flatnonzero(graph['lane_movements']==group//2)
        arrival['bank_lane'][group,0]=int(candidates[0])
    b=sequence();b['ctrl'][:]=0
    p=jax.tree.map(jnp.asarray,params);arrival=jax.tree.map(jnp.asarray,arrival)
    seq=jax.tree.map(jnp.asarray,b);mean=jnp.zeros(M.F);scale=jnp.ones(M.F)
    h=jnp.zeros((1,6,M.H));z=jnp.zeros((1,6,M.Z))
    start=dict(h=h,z=z,raw=seq['x'][0],x=seq['x'][0],mask=seq['mask'][0],ctrl=seq['ctrl'][0],lane=seq['lane'][0],
        reward_history=seq['reward_history'][0],arrival_state=seq['arrival_state'][0],progress=seq['progress'][0])
    _,_,update=T.actor_critic_updaters(p,horizon=3,mean=mean,scale=scale,interval_s=.4,arrival=arrival)
    actor=M.init_actor(81,lane_geometry=True,noncooperative_obstacles=True)
    key=jax.random.key(82);actual=jax.jit(update.imagine)(actor,start,key)
    states=(jnp.stack([h]*22),jnp.stack([z]*22))
    run=jax.jit(lambda b:P.rollout(p,arrival,states,b,mean,scale,key,start=0,horizon=3,stochastic_dynamics=True))
    rows=run(seq)
    for index,name in [(3,'raw'),(5,'mask'),(7,'ctrl'),(14,'lane')]:
        np.testing.assert_allclose(actual[index],jnp.stack([r[name] for r in rows]),rtol=1e-6,atol=2e-6)
    changed=dict(seq,progress=seq['progress'].at[1:].set(100),x=seq['x'].at[1:].set(20))
    for left,right in zip(rows,run(changed)):
        for name in ('raw','mask','ctrl','ids','lane','progress'):np.testing.assert_array_equal(left[name],right[name])
    assert any(np.any(np.asarray(r['ids'])>=1_000_000) for r in rows)
    for row in rows:
        assert np.all(np.asarray(row['progress'])[np.asarray(row['mask'])==0]==0)
