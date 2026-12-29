import numpy as np
from src.wmrl import arrivals as A


def test_arrivals_ignore_padding_initial_population_and_reappearance():
    x=np.zeros((5,3,30),np.float32);x[...,0]=1;x[...,12]=1
    ids=np.array([[-1,-1,-1],[5,-1,-1],[-1,-1,-1],[5,8,-1],[8,5,9]],np.int32)
    m=ids>=0;c=m.astype(np.float32)
    counts,birth,reappear=A.observed_counts(x,m,ids)
    np.testing.assert_array_equal(counts.sum(-1),[0,1,0,1,1]);assert reappear==1
    count2,_,_=A.observed_counts(x[1:],m[1:],ids[1:]);assert count2[0].sum()==0
    rates=A.prefix_rates(counts,.4);state=np.zeros(24)
    for t,row in enumerate(counts):
        state=A.update_rate(state,row,.4);np.testing.assert_allclose(state,rates[t],atol=1e-7)
    before=A.inputs(x[:3],m[:3],c[:3],rates[:3]);x[3:]=3
    np.testing.assert_array_equal(before,A.inputs(x,m,c,rates)[:3])


def model(rate):
    p=dict(mean=np.zeros(144,np.float32),scale=np.ones(144,np.float32),bank_count=np.ones(24,np.int32),
        bank_raw=np.zeros((24,1,30),np.float32),bank_lane=np.arange(24,dtype=np.int32)[:,None],bank_ctrl=np.zeros((24,1),np.float32))
    for i,(a,b) in enumerate([(144,64),(64,64),(64,24)]):p[f'w{i}']=np.zeros((a,b),np.float32);p[f'b{i}']=np.zeros(b,np.float32)
    p['b2'][:]=np.log(rate)
    for g in range(24):p['bank_raw'][g,0,g//2]=1;p['bank_raw'][g,0,14 if g%2 else 12]=1
    p['bank_raw'][...,15]=2.1;p['bank_raw'][...,16]=.9
    return p


def test_generated_arrivals_use_empty_slots_and_keep_overflow_and_stop_gradient():
    import jax,jax.numpy as jnp
    p=jax.tree.map(jnp.asarray,model(1.));raw=jnp.zeros((2,4,30));mask=jnp.array([[1.,1.,1.,1.],[1.,0,0,0]])
    raw=raw.at[:,0,15].set(.3);ctrl=jnp.zeros((2,4));lane=jnp.zeros((2,4),jnp.int32);state=jnp.zeros((2,24))
    fn=lambda raw:A.sample_into_empty(p,raw,mask,ctrl,lane,state,jax.random.key(6),.4)
    out=jax.jit(fn)(raw)
    np.testing.assert_array_equal(out['raw'][:,0],raw[:,0]);assert np.all(np.asarray(out['mask'])==1)
    assert np.all(np.asarray(out['requested'])==np.asarray(out['counts']).sum(-1)+np.asarray(out['overflow']))
    assert int(out['overflow'][0])>0
    assert np.all(np.asarray(out['raw'][1,1:,15])==2.1)
    gradient=jax.grad(lambda x:fn(x)['raw'][1,1:].sum())(raw)
    assert np.all(np.asarray(gradient)==0)


def test_population_imagination_does_not_transfer_departed_value_to_new_slot_entity():
    import jax,jax.numpy as jnp
    from src.wmrl import rssm as M,rssm_training as T,causal_features as C
    p=M.init(1);p['survival_w'][:]=0;p['survival_b'][:]=-100
    p=jax.tree.map(jnp.asarray,p);arrival=jax.tree.map(jnp.asarray,model(.3))
    raw=np.zeros((1,6,M.F),np.float32);raw[0,0,0]=1;raw[0,0,12]=1
    mask=np.zeros((1,6),np.float32);mask[0,0]=1;ctrl=mask.copy()
    b=jax.tree.map(jnp.asarray,dict(h=np.zeros((1,6,M.H)),z=np.zeros((1,6,M.Z)),raw=raw,x=raw,
        mask=mask,ctrl=ctrl,lane=np.zeros((1,6),np.int32),has=mask,returns=np.zeros((1,6,3)),
        reward_history=C.initialize(raw,mask,ctrl),arrival_state=np.zeros((1,24))))
    _,_,update=T.actor_critic_updaters(p,horizon=2,mean=jnp.zeros(M.F),scale=jnp.ones(M.F),interval_s=.4,arrival=arrival)
    actor=jax.tree.map(jnp.asarray,M.init_actor(2));critic=jax.tree.map(jnp.asarray,M.init_critic(3))
    trajectory=jax.jit(update.imagine)(actor,b,jax.random.key(4))
    assert np.any(np.asarray(trajectory[5])>0) # New vehicles occupy vacated/empty slots.
    assert np.all(np.asarray(trajectory[9])==0) # Old entities never inherit their value.
    assert np.asarray(trajectory[4])[1].sum()>0 # New entities participate in subsequent objectives.
    loss,_=jax.jit(update.actor_loss)(actor,critic,b,jax.random.key(4),jnp.ones(2))
    assert np.isfinite(float(loss))


def test_canonical_lanes_remove_encounter_order_without_changing_existing_graph():
    from src.wmrl import graph as G
    names=A.physical_lanes()[:4]
    left={name:i for name,i in zip(names,[3,1,0,2])};right={name:i for name,i in zip(names,[1,2,3,0])}
    physical=[names[0],names[0],names[2],names[3]]
    old=np.array([[left[n] for n in physical]],np.int32)
    other=np.array([[right[n] for n in physical]],np.int32)
    canonical=A.canonical_lane_lookup(left)[old]
    np.testing.assert_array_equal(canonical,A.canonical_lane_lookup(right)[other])
    raw=np.zeros((1,4,30),np.float32);raw[...,0]=1;raw[...,12]=1;raw[0,:,15]=[.1,.2,.3,.4]
    mask=np.ones((1,4),np.float32)
    for x,y in zip(G.relations(raw,mask,mask,np,old),G.relations(raw,mask,mask,np,canonical)):
        np.testing.assert_array_equal(x,y)
    import pytest
    with pytest.raises(ValueError,match='canonical physical lane'):A.validate_model(model(.1))


def test_stochastic_population_audit_matches_actor_imagination_for_fixed_actions():
    import jax,jax.numpy as jnp
    from src.wmrl import rssm as M,rssm_training as T,population_rollout as P,causal_features as C
    parameters=M.init(61);parameters['ctrl_w'][:]=0;parameters['ctrl_b'][:]=-100
    p=jax.tree.map(jnp.asarray,parameters);arrival=jax.tree.map(jnp.asarray,model(.03))
    raw=np.zeros((1,6,M.F),np.float32);raw[...,0]=1;raw[...,12]=1;raw[...,15]=1.2;raw[...,16]=.6
    mask=np.ones((1,6),np.float32);ctrl=np.zeros_like(mask);lane=np.zeros((1,6),np.int32)
    h=np.zeros((1,6,M.H),np.float32);z=np.zeros((1,6,M.Z),np.float32)
    b=jax.tree.map(jnp.asarray,dict(h=h,z=z,raw=raw,x=raw,mask=mask,ctrl=ctrl,lane=lane,
        reward_history=C.initialize(raw,mask,ctrl),arrival_state=np.zeros((1,24),np.float32)))
    _,_,update=T.actor_critic_updaters(p,horizon=2,mean=jnp.zeros(M.F),scale=jnp.ones(M.F),interval_s=.4,arrival=arrival)
    actor=jax.tree.map(jnp.asarray,M.init_actor(62));key=jax.random.key(63)
    actual=jax.jit(update.imagine)(actor,b,key)
    repeated=lambda x:jnp.stack([x]*3)
    seq={k:repeated(b[source]) for k,source in [('x','raw'),('mask','mask'),('ctrl','ctrl'),('lane','lane'),('reward_history','reward_history'),('arrival_state','arrival_state')]}
    seq['vid']=repeated(jnp.arange(6,dtype=jnp.int32)[None]);seq['action']=jnp.zeros((3,1,6,3))
    rows=jax.jit(lambda key:P.rollout(p,arrival,(repeated(b['h']),repeated(b['z'])),seq,jnp.zeros(M.F),jnp.ones(M.F),key,
                                    start=0,horizon=2,stochastic_dynamics=True))(key)
    for index,name in [(3,'raw'),(5,'mask'),(7,'ctrl'),(14,'lane')]:
        np.testing.assert_allclose(actual[index],jnp.stack([row[name] for row in rows]),atol=2e-6)
    # Intervention audits may attach future observations only as targets.
    # They must never affect the forecast when initial state/actions are fixed.
    altered=dict(seq,x=seq['x'].at[1:].set(20),mask=seq['mask'].at[1:].set(0),
                 ctrl=seq['ctrl'].at[1:].set(1),lane=seq['lane'].at[1:].set(99))
    other=jax.jit(lambda key:P.rollout(p,arrival,(repeated(b['h']),repeated(b['z'])),altered,jnp.zeros(M.F),jnp.ones(M.F),key,
                                    start=0,horizon=2,stochastic_dynamics=True))(key)
    for before,after in zip(rows,other):
        for name in ('raw','mask','ctrl','ids','lane'):np.testing.assert_array_equal(before[name],after[name])
