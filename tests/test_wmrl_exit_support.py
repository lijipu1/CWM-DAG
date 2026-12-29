import numpy as np
import pytest
from src.wmrl import exit_support as ES,rssm as M,causal_rewards as C
from tests.test_wmrl_path_progress_model import parent,sequence


def model():
    result=parent();result['params']=M.with_path_progress(result['params'])
    result['policy_kind']=C.kind(result['params'])
    from scripts.wmrl_upgrade_exit_support import migrate
    return result,migrate(result)


def test_complete_heads_preserved_and_only_impossible_events_excluded(tmp_path):
    old,new=model();C.validate(new['params'])
    assert set(new['params'])-set(old['params'])=={M.EXIT_SUPPORT_KEY}
    for name,value in old['params'].items():np.testing.assert_array_equal(value,new['params'][name])
    b=sequence(6,3);raw=b['x'][0];mask=b['mask'][0];lane=b['lane'][0]
    progress=b['progress'][0].copy()
    progress[0,1,0]=(ES.boundaries()[lane[0,1]]+.1)/100
    progress[0,2,1]=0
    state=(np.ones((1,6,M.H),np.float32),np.ones((1,6,M.Z),np.float32))
    context=dict(raw=raw,mask=mask,ctrl=b['ctrl'][0],lane=lane,history=b['reward_history'][0],progress=progress)
    before=M.causal_outputs(old['params'],state,b['action'][0],np,**context)
    after=M.causal_outputs(new['params'],state,b['action'][0],np,**context)
    allowed=ES.possible(raw,mask,lane,progress,np)
    assert not allowed[0,0] and allowed[0,1] and allowed[0,2]
    np.testing.assert_array_equal(after[0][~allowed],0)
    np.testing.assert_array_equal(after[1][~allowed],30)
    for left,right in zip(before,after):np.testing.assert_array_equal(left[allowed],right[allowed])
    for left,right in zip(before[2:],after[2:]):np.testing.assert_array_equal(left,right)
    with pytest.raises(ValueError,match='causal path memory'):
        M.token_rewards(new['params'],state,b['action'][0],np,**(context|{'progress':None}))
    with pytest.raises(ValueError,match='clearance'):ES.validate_config(dict(vehicle_length_m=4.,conflict_buffer_m=1.5))
    actor=M.init_actor(11,lane_geometry=True,noncooperative_obstacles=True)
    M.export(tmp_path/'policy.npz',new,actor,{})
    from src.wmrl.policy_runtime import ResidualPolicy
    runtime=ResidualPolicy(tmp_path/'policy.npz',M.F,2.4,bilateral=True)
    assert runtime.meta['exit_support_schema']==ES.SCHEMA


def test_numpy_jax_support_and_original_conditional_gradients():
    import jax,jax.numpy as jnp
    old,new=model();b=sequence(6,3)
    state=(jnp.ones((1,6,M.H)),jnp.ones((1,6,M.Z)))
    context={k:jnp.asarray(b[v][0]) for k,v in [('raw','x'),('mask','mask'),('ctrl','ctrl'),('lane','lane'),('history','reward_history'),('progress','progress')]}
    action=jnp.asarray(b['action'][0])
    before=jax.jit(lambda p:M.causal_outputs(p,state,action,jnp,**context))(old['params'])
    after=jax.jit(lambda p:M.causal_outputs(p,state,action,jnp,**context))(new['params'])
    for left,right in zip(before[2:],after[2:]):np.testing.assert_allclose(left,right,rtol=1e-6,atol=1e-7)
    from src.wmrl import rssm_training as T
    assert np.isfinite(T.bce(after[1],jnp.ones_like(after[1]))).all()
    np.testing.assert_array_equal(jax.nn.sigmoid(after[1])[context['mask']>0],1)
    loss=lambda p:jnp.sum(M.event_reward_components(p,state,action,jnp,**context)[0])
    grad=jax.grad(loss)(new['params'])
    assert max(float(jnp.max(jnp.abs(v))) for k,v in grad.items() if k.startswith('causal_cost_'))>0
    raw=np.asarray(context['raw']);mask=np.asarray(context['mask']);lane=np.asarray(context['lane']);progress=np.asarray(context['progress'])
    np.testing.assert_array_equal(ES.possible(raw,mask,lane,progress,np),jax.jit(lambda x:ES.possible(x,context['mask'],context['lane'],context['progress'],jnp))(context['raw']))


def test_population_and_actor_use_identical_supported_survival():
    import jax,jax.numpy as jnp
    from src.wmrl import rssm_training as T,population_rollout as P,graph as G
    from tests.test_wmrl_arrivals import model as arrival_model
    _,new=model();params=new['params'];params['ctrl_w'][:]=0;params['ctrl_b'][:]=-100
    # Make the original learned hazard favor departure. Reachability must
    # preserve impossible-to-exit real vehicles in both imagination paths.
    params['causal_exit_w1'][:]=0;params['causal_exit_b1'][:]=20
    arrival=arrival_model(.03);graph=G.geometry_contract()
    for group in range(24):arrival['bank_lane'][group,0]=int(np.flatnonzero(graph['lane_movements']==group//2)[0])
    b=sequence();b['ctrl'][:]=0;seq=jax.tree.map(jnp.asarray,b)
    p=jax.tree.map(jnp.asarray,params);arrival=jax.tree.map(jnp.asarray,arrival)
    mean=jnp.zeros(M.F);scale=jnp.ones(M.F);h=jnp.zeros((1,6,M.H));z=jnp.zeros((1,6,M.Z))
    start=dict(h=h,z=z,raw=seq['x'][0],x=seq['x'][0],mask=seq['mask'][0],ctrl=seq['ctrl'][0],lane=seq['lane'][0],
        reward_history=seq['reward_history'][0],arrival_state=seq['arrival_state'][0],progress=seq['progress'][0])
    _,_,update=T.actor_critic_updaters(p,horizon=3,mean=mean,scale=scale,interval_s=.4,arrival=arrival)
    actor=M.init_actor(81,lane_geometry=True,noncooperative_obstacles=True);key=jax.random.key(82)
    actual=jax.jit(update.imagine)(actor,start,key)
    states=(jnp.stack([h]*22),jnp.stack([z]*22))
    rows=jax.jit(lambda b:P.rollout(p,arrival,states,b,mean,scale,key,start=0,horizon=3,stochastic_dynamics=True))(seq)
    for index,name in [(3,'raw'),(5,'mask'),(7,'ctrl'),(14,'lane')]:
        np.testing.assert_allclose(actual[index],jnp.stack([r[name] for r in rows]),rtol=1e-6,atol=2e-6)
    np.testing.assert_array_equal(rows[0]['mask']*seq['mask'][0],seq['mask'][0])
