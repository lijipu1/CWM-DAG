import copy
import numpy as np
import pytest
from src.wmrl import graph as G,rssm as M,causal_rewards as C,causal_features as F
from scripts.wmrl_audit_lane_geometry import lane_contract
from scripts.wmrl_upgrade_lane_geometry import migrate


def readout():
    rng=np.random.default_rng(91);p={}
    for name,sizes in [('cost',[349,128,64,4]),('exit',[349,64,1])]:
        for i,(a,b) in enumerate(zip(sizes[:-1],sizes[1:])):
            p[f'{name}_w{i}']=(rng.normal(size=(a,b))*.03).astype(np.float32)
            p[f'{name}_b{i}']=np.full(b,.1,np.float32)
    p.update(mean=np.zeros(349,np.float32),scale=np.ones(349,np.float32))
    return p


def scene(n=3):
    names=G.geometry_contract()['lane_names'];chosen=['-23_0','-30_2','-23_0']
    lane=np.full(n,-1,np.int32);lane[:3]=[names.index(name) for name in chosen]
    mask=np.zeros(n,np.float32);mask[:3]=1
    raw=np.zeros((n,M.F),np.float32)
    raw[np.arange(3),G.geometry_contract()['lane_movements'][lane[:3]]]=1
    raw[:2,12]=1;raw[2,14]=1;raw[:3,15]=[.4,.6,.8];raw[:3,16]=.8
    ctrl=raw[:,12].copy()
    return raw,mask,ctrl,lane


def model():
    params=C.upgrade(M.init(91),[readout()])
    return dict(params=params,policy_kind=C.SIGNED_POLICY_KIND,mean=np.zeros(M.F,np.float32),
                scale=np.ones(M.F,np.float32),modulator=G.DEFAULT_MODULATOR,protocol={},report={'old':True})


def test_complete_lane_graph_matches_actual_cgc_and_keeps_legal_yielding():
    names,_,conflict,yielding=lane_contract();contract=G.geometry_contract()
    assert tuple(names)==contract['lane_names']
    np.testing.assert_array_equal(conflict,contract['lane_conflict'])
    np.testing.assert_array_equal(yielding,contract['lane_yields'])
    raw,mask,ctrl,lane=scene();legacy=G.relations(raw,mask,ctrl,np,lane)
    exact=G.relations(raw,mask,ctrl,np,lane,lane_geometry=True)
    assert legacy[0][0,1]==1 and exact[0][0,1]==0
    np.testing.assert_array_equal(exact[4],legacy[4])
    np.testing.assert_array_equal(exact[2],legacy[2])
    assert exact[1][1,0]==1  # Legal yielding remains despite no geometric crossing.
    with pytest.raises(ValueError,match='disagree'):
        G.relations(raw,mask,ctrl,np,np.zeros_like(lane),lane_geometry=True)


def test_explicit_migration_preserves_every_parameter_and_rejects_stale_actor(tmp_path):
    old=model();new=migrate(old)
    assert C.kind(new['params'])==C.LANE_POLICY_KIND
    assert set(new['params'])==set(old['params'])|{M.LANE_GEOMETRY_KEY}
    for k in old['params']:np.testing.assert_array_equal(new['params'][k],old['params'][k])
    assert new['report']['prior_audits_invalidated'] and not new['joint_qualified']
    invalid=copy.deepcopy(new['params']);invalid[M.LANE_GEOMETRY_KEY]=np.asarray(0.,np.float32)
    with pytest.raises(ValueError,match='marker'):C.validate(invalid)
    with pytest.raises(ValueError,match='schemas differ'):M.export(tmp_path/'bad.npz',new,M.init_actor(1),{})
    actor=M.init_actor(1,lane_geometry=True)
    M.export(tmp_path/'v8.npz',new,actor,{})
    from src.wmrl.policy_runtime import ResidualPolicy
    runtime=ResidualPolicy(tmp_path/'v8.npz',M.F,2.4,bilateral=True).recurrent
    raw,mask,ctrl,lane=scene(M.N);ids=np.full(M.N,-1,np.int32);ids[:3]=[0,1,2]
    action=runtime.act(raw,mask,ctrl,ids,lane=lane)
    np.testing.assert_array_equal(action,0)
    np.testing.assert_allclose(runtime.last_cond,G.conditioning(raw,mask,ctrl,np,G.DEFAULT_MODULATOR,lane,lane_geometry=True),atol=1e-7)


@pytest.mark.parametrize('coupled',[0,1,2,3,4])
def test_full_v8_loss_and_actor_imagination_require_consistent_graph_schema(coupled):
    import jax,jax.numpy as jnp
    from src.wmrl import rssm_training as T
    old=model();params=migrate(old)['params']
    if coupled:params=M.with_kinematic_coupling(params)
    if coupled>=2:params=M.with_cumulative_motion(params)
    if coupled>=3:params=M.with_recorded_clock(params)
    if coupled==4:params=M.with_noncooperative_obstacles(params)
    p=jax.tree.map(jnp.asarray,params)
    raw,mask,ctrl,lane=scene();repeat=lambda x:jnp.asarray(np.stack([x]*6)[:,None])
    b=dict(x=repeat(raw),mask=repeat(mask),ctrl=repeat(ctrl),lane=repeat(lane),
           vid=repeat(np.arange(3,dtype=np.int32)),previous=jnp.zeros((6,1,3,3)),action=jnp.zeros((6,1,3,3)),
           canonical_lane=jnp.ones((6,1)),has=repeat(mask),survival=repeat(mask),
           token_reward=jnp.zeros((6,1,3,3)),reward=jnp.zeros((6,1,3)),done=jnp.zeros((6,1)),y=jnp.zeros((6,1,3,2)),
           reward_history=repeat(F.initialize(raw,mask,ctrl,signed=True)))
    with pytest.raises(ValueError,match='canonical replay'):
        T.posterior(p,{k:v for k,v in b.items() if k!='canonical_lane'},jnp.zeros(M.F),jnp.ones(M.F),jax.random.key(1))
    loss,grad=jax.jit(jax.value_and_grad(lambda p:T.model_loss(p,b,jnp.zeros(M.F),jnp.ones(M.F),jax.random.key(1),multi_step_weight=0)[0]))(p)
    assert np.isfinite(float(loss)) and float(grad[M.LANE_GEOMETRY_KEY])==0
    for name in ('msg_stat_w','msg_coop_w','msg_follow_w','gates_w','candidate_w','prior_ego_w'):
        assert np.isfinite(np.asarray(grad[name])).all()
    states,_=T.posterior(p,b,jnp.zeros(M.F),jnp.ones(M.F),jax.random.key(2))
    initial=dict(h=states[0][-1],z=states[1][-1],raw=b['x'][-1],x=b['x'][-1],mask=b['mask'][-1],
                 ctrl=b['ctrl'][-1],lane=b['lane'][-1],reward_history=b['reward_history'][-1],has=b['has'][-1],returns=jnp.zeros((1,3,3)))
    _,_,updater=T.actor_critic_updaters(p,horizon=2,mean=jnp.zeros(M.F),scale=jnp.ones(M.F),interval_s=.4)
    with pytest.raises(ValueError,match='Actor and world-model'):
        updater.imagine(M.init_actor(1),initial,jax.random.key(3))
    actor=jax.tree.map(jnp.asarray,M.init_actor(1,lane_geometry=True,noncooperative_obstacles=coupled==4))
    critic=jax.tree.map(jnp.asarray,M.init_critic(1,lane_geometry=True,noncooperative_obstacles=coupled==4))
    value,_=jax.jit(updater.actor_loss)(actor,critic,initial,jax.random.key(3),jnp.ones(2))
    assert np.isfinite(float(value))


def test_v8_shaping_uses_only_actual_lane_crossings():
    raw,mask,ctrl,lane=scene()
    value=G.grazing_potential(raw,ctrl,mask,np,lane=lane,lane_geometry=True)
    # Both controlled vehicles are on nonintersecting paths and above crawl floor.
    np.testing.assert_array_equal(value,0)


@pytest.mark.parametrize('coupled',[0,1,2,3,4])
def test_v8_twenty_step_population_matches_imagination_and_keeps_lane_identity(coupled):
    import jax,jax.numpy as jnp
    from src.wmrl import rssm_training as T,population_rollout as P,arrivals as A
    # Every generated movement/type has an actual lane, including empty-slot
    # reuse. No future lane/observation can enter either rollout implementation.
    params=migrate(model())['params'];params['ctrl_w'][:]=0;params['ctrl_b'][:]=-100
    if coupled:params=M.with_kinematic_coupling(params)
    if coupled>=2:params=M.with_cumulative_motion(params)
    if coupled>=3:params=M.with_recorded_clock(params)
    if coupled==4:params=M.with_noncooperative_obstacles(params)
    p=jax.tree.map(jnp.asarray,params)
    arrival=dict(mean=np.zeros(A.FEATURE_DIM,np.float32),scale=np.ones(A.FEATURE_DIM,np.float32),
        bank_count=np.ones(24,np.int32),bank_raw=np.zeros((24,1,M.F),np.float32),
        bank_lane=np.zeros((24,1),np.int32),bank_ctrl=np.zeros((24,1),np.float32),lane_schema=np.array(1,np.int32))
    for i,(a,z) in enumerate([(A.FEATURE_DIM,64),(64,64),(64,24)]):
        arrival[f'w{i}']=np.zeros((a,z),np.float32);arrival[f'b{i}']=np.zeros(z,np.float32)
    arrival['b2'][:]=np.log(.03)
    for g in range(24):
        arrival['bank_raw'][g,0,g//2]=1;arrival['bank_raw'][g,0,14 if g%2 else 13]=1
        arrival['bank_lane'][g,0]=np.flatnonzero(G.geometry_contract()['lane_movements']==g//2)[0]
    arrival['bank_raw'][...,15]=2.1;arrival['bank_raw'][...,16]=.9
    A.validate_model(arrival);arrival=jax.tree.map(jnp.asarray,arrival)
    raw,mask,_,lane=scene(8);ctrl=np.zeros_like(mask);raw[:2,12]=0;raw[:2,13]=1
    if coupled>=3:raw[:3,27]=.2
    b=dict(raw=raw[None],x=raw[None],mask=mask[None],ctrl=ctrl[None],lane=lane[None],
           h=np.zeros((1,8,M.H),np.float32),z=np.zeros((1,8,M.Z),np.float32),
           reward_history=F.initialize(raw,mask,ctrl,signed=True)[None],arrival_state=np.zeros((1,24),np.float32))
    b=jax.tree.map(jnp.asarray,b);horizon=20;key=jax.random.key(463)
    _,_,update=T.actor_critic_updaters(p,horizon=horizon,mean=jnp.zeros(M.F),scale=jnp.ones(M.F),interval_s=.4,arrival=arrival)
    actor=jax.tree.map(jnp.asarray,M.init_actor(462,lane_geometry=True,noncooperative_obstacles=coupled==4))
    actual=jax.jit(update.imagine)(actor,b,key)
    repeat=lambda v:jnp.stack([v]*(horizon+1))
    seq={k:repeat(b[source]) for k,source in [('x','raw'),('mask','mask'),('ctrl','ctrl'),('lane','lane'),('reward_history','reward_history'),('arrival_state','arrival_state')]}
    seq['vid']=repeat(jnp.arange(8,dtype=jnp.int32)[None]);seq['action']=jnp.zeros((horizon+1,1,8,3))
    predict=jax.jit(lambda batch:P.rollout(p,arrival,(repeat(b['h']),repeat(b['z'])),batch,
        jnp.zeros(M.F),jnp.ones(M.F),key,start=0,horizon=horizon,stochastic_dynamics=True))
    rows=predict(seq)
    for index,name in [(3,'raw'),(5,'mask'),(7,'ctrl'),(14,'lane')]:
        np.testing.assert_allclose(actual[index],jnp.stack([row[name] for row in rows]),atol=2e-6)
    assert sum(int(row['requested'].sum()) for row in rows)>0
    previous_ids=np.asarray(seq['vid'][0]);births=reuses=0
    for offset,row in enumerate(rows):
        G.validate_canonical_lanes(row['raw'],row['mask'],row['lane'])
        if coupled>=2:
            live=np.asarray(row['mask'])>0;ids=np.asarray(row['ids']);born=live&(ids!=previous_ids)
            births+=born.sum();reuses+=(born&(previous_ids>=1_000_000)).sum()
            np.testing.assert_array_equal(np.asarray(row['motion_distance'])[born],np.asarray(row['raw'])[...,15][born])
            np.testing.assert_array_equal(np.asarray(row['motion_distance'])[~live],0)
            assert np.max(np.abs(np.asarray(row['raw'])[...,15]-np.asarray(row['motion_distance'])))<=.00401
            if coupled==3:
                np.testing.assert_array_equal(np.asarray(row['recorded_clock'])[born],False)
                np.testing.assert_array_equal(np.asarray(row['recorded_clock'])[~live],False)
                initial=live&(ids<1_000_000)
                np.testing.assert_array_equal(np.asarray(row['recorded_clock'])[initial],True)
                np.testing.assert_allclose(np.asarray(row['raw'])[...,27][initial],.2+(offset+1)*.4/60,atol=2e-6)
            previous_ids=ids
    if coupled>=2:assert births>0 and reuses>0
    altered=dict(seq,x=seq['x'].at[1:].set(20),mask=seq['mask'].at[1:].set(0),lane=seq['lane'].at[1:].set(99))
    other=predict(altered)
    for before,after in zip(rows,other):
        for name in ('raw','mask','ctrl','ids','lane'):np.testing.assert_array_equal(before[name],after[name])


def test_physical_lane_predictions_are_entity_permutation_equivariant():
    p=migrate(model())['params'];raw,mask,ctrl,lane=scene()
    rng=np.random.default_rng(721);state=(rng.normal(size=(3,M.H)).astype(np.float32),rng.normal(size=(3,M.Z)).astype(np.float32))
    action=rng.uniform(-1,1,(3,3)).astype(np.float32);order=np.array([2,0,1])
    left=M.prior(p,state,action,np,raw=raw,mask=mask,ctrl=ctrl,lane=lane)
    right=M.prior(p,tuple(v[order] for v in state),action[order],np,raw=raw[order],mask=mask[order],ctrl=ctrl[order],lane=lane[order])
    for a,b in zip(left,right):np.testing.assert_allclose(a[order],b,atol=2e-6)


@pytest.mark.parametrize('exact',[False,True])
def test_live_controller_uses_model_lane_schema_but_preserves_replay_registry(tmp_path,monkeypatch,exact):
    from types import SimpleNamespace as NS
    from src.control.conflict_gap_controller import ConflictGapController
    from src.wmrl.policy_runtime import ResidualPolicy
    from src.wmrl import obs
    wm=migrate(model()) if exact else model();path=tmp_path/'policy.npz'
    M.export(path,wm,M.init_actor(12,lane_geometry=exact),{})
    policy=ResidualPolicy(path,M.F,2.4,bilateral=True)
    raw,mask,ctrl,lane=scene(M.N);names=G.geometry_contract()['lane_names']
    registry={name:len(names)-1-i for i,name in enumerate(names)}
    ids=['test_entity_a','test_entity_b','test_entity_c']
    vehicles={name:NS(vehicle_type='ICV' if i<2 else 'HDV',connection=NS(from_lane=names[lane[i]])) for i,name in enumerate(ids)}
    mv=np.full(M.N,-1,np.int32);mv[:3]=raw[:3,:12].argmax(-1)
    monkeypatch.setattr(obs,'build_tokens',lambda *_:(raw,mask.astype(bool),ids,mv))
    controller=NS(gap_config=NS(rl_interval_s=.4,rl_explore_std=0.,rl_explore_gate=0.,rl_transition_log=True),
        _rl_updated=-1.,_rl_relations=(np.zeros((12,12)),np.zeros((12,12))),managed_ids=set(ids[:2]),
        _rl_entity_ids={},_rl_lane_ids=registry.copy(),rl_policy=policy,rl_noise={},rl_override={},rl_log=[])
    ConflictGapController._rl_act(controller,vehicles,1.)
    recorded=np.full(M.N,-1,np.int32);recorded[:3]=[registry[names[i]] for i in lane[:3]]
    np.testing.assert_array_equal(controller.rl_log[-1][-1],recorded)
    np.testing.assert_array_equal(policy.recurrent.prev_lane[0],lane if exact else recorded)
    assert controller._rl_lane_ids==registry
    np.testing.assert_array_equal(controller.rl_log[-1][5],0)
