"""Architecture invariants, not reward or acceptance threshold changes."""
import json
from pathlib import Path
import numpy as np
import pytest
from src.wmrl import rssm as M, graph as G


def scene(n=6,batch=1):
    x=np.zeros((batch,n,M.F),np.float32)
    for i in range(n):
        x[:,i,(i*3)%12]=1
        x[:,i,14 if i%3==2 else 12]=1
        x[:,i,15]=.2+.12*i;x[:,i,16]=.4+.06*i
        x[:,i,25]=.2*i;x[:,i,26]=1
    mask=np.ones((batch,n),np.float32);ctrl=mask*x[...,12]
    lane=np.broadcast_to(np.arange(n)//2,(batch,n)).astype(np.int32)
    ids=np.broadcast_to(np.arange(n),(batch,n)).astype(np.int32)
    return x,mask,ctrl,lane,ids


def test_prior_causal_and_entity_permutation_and_action_alignment():
    p=M.init(4);x,m,c,l,ids=scene();n=x.shape[-2];rng=np.random.default_rng(6)
    state=(rng.normal(size=(1,n,M.H)).astype(np.float32),rng.normal(size=(1,n,M.Z)).astype(np.float32))
    a=rng.uniform(-1,1,(1,n,3)).astype(np.float32);noise=np.zeros((1,n,M.Z),np.float32)
    def step(x,ids,m=m):
        return M.observe(p,state,a,x,m,c,np.zeros(M.F),np.ones(M.F),noise,np,
            prev_vid=np.arange(n)[None],curr_vid=ids,prev_x=old,prev_mask=m,prev_ctrl=c,prev_lane=l)
    old=x.copy();ns,stats=step(x,ids)
    changed=x.copy();changed[...,15]=2
    other,other_stats=step(changed,ids)
    np.testing.assert_array_equal(stats[2],other_stats[2])
    np.testing.assert_array_equal(ns[0],other[0])
    assert not np.allclose(ns[1],other[1])
    order=np.array([4,0,2,1,5,3]);inv=np.argsort(order)
    shuffled,shstats=M.observe(p,tuple(v[:,order] for v in state),a[:,order],x[:,order],m[:,order],c[:,order],
        np.zeros(M.F),np.ones(M.F),noise,np,prev_vid=ids[:,order],curr_vid=ids[:,order],
        prev_x=x[:,order],prev_mask=m[:,order],prev_ctrl=c[:,order],prev_lane=l[:,order])
    for left,right in zip(ns,shuffled): np.testing.assert_allclose(left,right[:,inv],atol=2e-6)
    newids=ids.copy();newids[0,0]=999
    new,st=step(x,newids)
    assert np.all(new[0][0,0]==0) and np.all(st[2][0,0]==0) and np.all(st[3][0,0]==1)


def test_numpy_jax_and_four_conditions_in_physical_units():
    import jax.numpy as jnp
    x,m,c,l,_=scene();w=G.validate_modulator();cond=G.conditioning(x,m,c,np,w,l)
    np.testing.assert_allclose(cond,G.conditioning(jnp.array(x),jnp.array(m),jnp.array(c),jnp,w,jnp.array(l)),atol=1e-6)
    mean=np.arange(M.F,dtype=np.float32)/50;scale=np.ones(M.F,np.float32)*.4
    restored=G.denormalized((x-mean)/scale,mean,scale,m,np)
    np.testing.assert_allclose(G.conditioning(restored,m,c,np,w,l),cond,atol=1e-6)
    # A trailing native ICV is not an HDV for cascade pressure.
    raw=np.zeros((1,2,M.F),np.float32);raw[...,0]=1;raw[...,12]=1
    raw[0,:,15]=[.2,.3];raw[0,:,16]=.5;lanes=np.array([[3,3]])
    raw[0,1,12]=0;raw[0,1,13]=1
    assert G.conditioning(raw,np.ones((1,2)),np.array([[1,0]]),np,w,lanes)[0,0,1]==0
    raw[0,1,13]=0;raw[0,1,14]=1
    assert G.conditioning(raw,np.ones((1,2)),np.array([[1,0]]),np,w,lanes)[0,0,1]>0


def test_real_geometry_matches_runtime():
    import xml.etree.ElementTree as ET
    from types import SimpleNamespace
    from src.wmrl.obs import movement_relations
    from src.control.conflict_gap_controller import _JunctionGeometry
    # Geometry construction needs lane lengths and shape for the actual net.
    root=G.ROOT;net=root/'data/sumo/chongqing_full.net.xml'
    lanes={l.get('id'):l for e in ET.parse(net).getroot().findall('edge') for l in e.findall('lane')}
    laneapi=SimpleNamespace(getWidth=lambda k:float(lanes[k].get('width','3.2')),getMaxSpeed=lambda k:float(lanes[k].get('speed')),getLength=lambda k:float(lanes[k].get('length')),
        getShape=lambda k:[tuple(map(float,p.split(','))) for p in lanes[k].get('shape').split()])
    mov=json.loads((root/'data/metadata/movement_map.json').read_text());mov['source']=str(net)
    geometry=_JunctionGeometry(project_root=root,movement_map=mov,libsumo=SimpleNamespace(lane=laneapi),junction_id='82')
    for actual,expected in zip(movement_relations(geometry),(G.geometry_contract()['conflict'],G.geometry_contract()['yields'])):
        np.testing.assert_array_equal(actual,expected)


def test_checkpoint_contract_and_signed_actions(tmp_path):
    from src.wmrl.policy_runtime import ResidualPolicy
    path=tmp_path/'entity.npz';wm=dict(params=M.init(1),mean=np.zeros(M.F),scale=np.ones(M.F))
    M.export(path,wm,M.init_actor(2),dict(protocol=dict(action_interval_s=.4)))
    policy=ResidualPolicy(path,M.F,2.4,bilateral=True)
    x,m,c,l,ids=scene(M.N)
    out=policy.mean(x[0],m[0],None,None,controllable=c[0],vid=ids[0],lane=l[0])
    np.testing.assert_array_equal(out,np.zeros_like(out))
    np.testing.assert_allclose(policy.to_actions(np.array([[0,-1,-.7],[.6,1,.4]]))[1],[-.8,2.4])
    for action in [(1,-.6,1),(-1,1.2,-1),(0,0,0)]:
        normalized=policy.from_actions(*action)
        np.testing.assert_allclose(np.stack(policy.to_actions(normalized[None]),-1)[0],action,atol=1e-6)
    policy.record_action(np.array([[.4,-.5,.2]]*M.N))
    assert np.all(policy.recurrent.previous[...,2]==0)
    meta=json.loads(path.with_suffix('.json').read_text());meta['geometry_sha256']={}
    path.with_suffix('.json').write_text(json.dumps(meta))
    with pytest.raises(ValueError,match='geometry'): ResidualPolicy(path,M.F,bilateral=True)


def test_film_and_padding_do_not_disable_per_entity_network():
    x,m,c,l,ids=scene();p=M.init(2);a=M.init_actor(3);rng=np.random.default_rng(4)
    a['a_mu_w']=rng.normal(size=a['a_mu_w'].shape).astype(np.float32)*.1
    state=(rng.normal(size=(1,6,M.H)).astype(np.float32),rng.normal(size=(1,6,M.Z)).astype(np.float32))
    baseline=M.actor(a,state,x,c,np,raw=x,mask=m,lane=l)
    altered=M.actor(a,state,x,c,np,raw=x,mask=m,cond=np.ones((1,6,4),np.float32)*3,lane=l)
    assert np.max(abs(baseline-altered))>1e-4
    values=M.init_critic(2);v=M.critic_per_token(values,state,x,m,c,np,lane=l)
    pad=lambda t:np.pad(t,((0,0),(0,3))+((0,0),)*(t.ndim-2))
    vv=M.critic_per_token(values,tuple(map(pad,state)),pad(x),pad(m),pad(c),np,lane=np.pad(l,((0,0),(0,3)),constant_values=-1))
    np.testing.assert_allclose(v,vv[:,:6],atol=2e-6)
    assert np.all(vv[:,6:]==0)


def test_export_keeps_trained_modulator_without_credit_protocol(tmp_path):
    from src.wmrl.policy_runtime import ResidualPolicy
    weights=G.validate_modulator();weights['hdv_cascade_gain']=1.6
    weights['kinetic_asymmetry_gain']=1.8
    wm=dict(params=M.init(11),mean=np.zeros(M.F),scale=np.ones(M.F),modulator=weights)
    actor=M.init_actor(12)
    actor['a_mu_w']=np.random.default_rng(13).normal(size=actor['a_mu_w'].shape).astype(np.float32)*.1
    path=tmp_path/'candidate.npz';M.export(path,wm,actor,dict(protocol=dict(action_interval_s=.4)))
    meta=json.loads(path.with_suffix('.json').read_text())
    assert meta['modulator_weights']==weights
    policy=ResidualPolicy(path,M.F,2.4,bilateral=True)
    x,m,c,l,ids=scene(M.N)
    actual=policy.mean(x[0],m[0],None,None,controllable=c[0],vid=ids[0],lane=l[0])
    xn=M.normalized(x,m,wm['mean'],wm['scale'],np)
    expected=M.actor(actor,policy.recurrent.state,xn,c,np,raw=x,mask=m,lane=l,modulator=weights)
    np.testing.assert_allclose(actual,expected[0],atol=1e-6)
    with pytest.raises(ValueError,match='Export FiLM modulator'):
        M.export(tmp_path/'mismatch.npz',wm,actor,dict(protocol=dict(credit=dict(modulator_weights=G.validate_modulator()))))


def test_actor_exploration_diagnostics_exclude_uncontrolled_dummy_distributions():
    import jax,jax.numpy as jnp
    from src.wmrl import rssm_training as T
    raw=np.zeros((1,6,M.F),np.float32);raw[...,0]=1;raw[...,14]=1;raw[...,15]=.5
    mask=np.ones((1,6),np.float32);ctrl=np.zeros_like(mask)
    b=jax.tree.map(jnp.asarray,dict(h=np.zeros((1,6,M.H),np.float32),z=np.zeros((1,6,M.Z),np.float32),
        raw=raw,x=raw,mask=mask,ctrl=ctrl,lane=np.zeros((1,6),np.int32)))
    model=jax.tree.map(jnp.asarray,M.init(71));actor=jax.tree.map(jnp.asarray,M.init_actor(72))
    critic=jax.tree.map(jnp.asarray,M.init_critic(73))
    _,_,update=T.actor_critic_updaters(model,horizon=2,mean=jnp.zeros(M.F),scale=jnp.ones(M.F),interval_s=.4)
    loss,aux=jax.jit(update.actor_loss)(actor,critic,b,jax.random.key(74),jnp.ones(2))
    assert np.isfinite(float(loss)) and float(aux[2])==0 and float(aux[3])==0


def test_pathwise_gradients_and_twenty_step_update():
    import jax
    import jax.numpy as jnp
    from src.wmrl import rssm_training as T
    n=M.N
    x,m,c,l,_=scene(n,1)
    model=jax.tree.map(jnp.asarray,M.init(3));actor=jax.tree.map(jnp.asarray,M.init_actor(4));v=jax.tree.map(jnp.asarray,M.init_critic(5))
    b=jax.tree.map(jnp.asarray,dict(h=np.zeros((1,n,M.H),np.float32),z=np.ones((1,n,M.Z),np.float32)*.1,
        x=x,raw=x,mask=m,ctrl=c,lane=l,has=m,returns=np.ones((1,n,3),np.float32)))
    for k in ('h','z','x','raw','mask','ctrl','lane'): b['anchor_'+k]=b[k]
    b['anchor_action']=jnp.zeros((1,n,3)).at[0,0,1].set(-.75)
    b['anchor_weight']=jnp.zeros((1,n)).at[0,0].set(1.)
    original=jax.tree.map(np.asarray,model)
    optim,_,update=T.actor_critic_updaters(model,horizon=20,mean=jnp.zeros(M.F),scale=jnp.ones(M.F),interval_s=.4)
    trained,_,critics,_,_,metrics=update(actor,optim.init(actor),v,optim.init(v),v,b,jax.random.key(6),jnp.ones(2))
    assert float(jnp.linalg.norm(trained['a_mu_w']-actor['a_mu_w']))>0
    for kind in ('coop','tail','hdv'): assert float(jnp.linalg.norm(critics[kind+'1_w']-v[kind+'1_w']))>0
    assert all(np.isfinite(float(val)) for val in metrics.values())
    assert float(metrics['fork_anchor_kl'])>0
    for k in model: np.testing.assert_array_equal(model[k],original[k])
    # Direct reward path derivative must survive a frozen model, including timing.
    def value(action): return M.token_rewards(model,(b['h'],b['z']),action,jnp,raw=b['raw'],mask=b['mask'],ctrl=b['ctrl'],lane=b['lane'])[0].sum()
    g=jax.grad(value)(jnp.zeros((1,n,3)))
    assert np.all(np.linalg.norm(np.asarray(g),axis=(0,1))>0)


def test_rush_reaches_physical_earliest_and_keeps_nominal_reference():
    from types import SimpleNamespace as NS
    from src.control.conflict_gap_controller import ConflictGapController as Controller,ConflictGapConfig,_Vehicle,_travel_time
    controller=object.__new__(Controller)
    controller.gap_config=ConflictGapConfig(rl_bilateral_enabled=True,plan_log=False)
    controller.geometry=NS(conflicts={})
    controller.timing=NS(vehicle_decision_interval=.2)
    controller.committed_certified=set();controller.plans={};controller._pass_proxy=None
    controller.native_proxy_entry={};controller._inside_limit=lambda v:13.89
    controller._committed=lambda v:False;controller._certify=lambda *a:True
    conn=NS(hold_point=0.,from_lane='entry',movement='N_S')
    vehicle=_Vehicle('test','ICV',conn,-60.,4.,0.,False,60.,'entry')
    controller.rl_delay={};nominal=Controller._plan_vehicle(controller,vehicle,{'test':vehicle},100.)[0]
    controller.rl_delay={'test':-.8};rush=Controller._plan_vehicle(controller,vehicle,{'test':vehicle},100.)[0]
    assert rush.entry_time<nominal.entry_time
    assert rush.free_flow_entry_time==nominal.free_flow_entry_time
    assert rush.acceleration==2.6
    assert rush.entry_time>=100+_travel_time(60,4,2.6,controller.gap_config.maximum_speed_mps)-1e-8
    controller._committed=lambda v:True
    committed=Controller._plan_vehicle(controller,vehicle,{'test':vehicle},100.)[0]
    assert committed.acceleration==2.3 and committed.entry_time==nominal.entry_time


def test_dynamic_priority_cannot_pass_same_lane_leader_or_commitment():
    from types import SimpleNamespace as NS
    from src.control.conflict_gap_controller import ConflictGapController as Controller,ConflictGapConfig
    controller=object.__new__(Controller);a=NS(from_lane='a');b=NS(from_lane='b')
    controller.geometry=NS(connections={'a':a,'b':b},yields=lambda *args:False)
    controller.gap_config=ConflictGapConfig(rl_bilateral_enabled=True)
    controller._committed=lambda v:v.vehicle_id=='committed'
    controller._free_flow_time=lambda v,t:t-v.s
    controller.rl_priority={'follower':1.,'leader':-.5,'other':.5}
    vehicles=[NS(connection=a,vehicle_id='follower',s=-30),NS(connection=a,vehicle_id='leader',s=-10),
        NS(connection=b,vehicle_id='other',s=-20),NS(connection=b,vehicle_id='committed',s=1)]
    order=[v.vehicle_id for v in Controller._planning_order(controller,vehicles,0)]
    assert order==['committed','other','leader','follower']


def test_llm_and_anchor_schema_rejects_silent_clipping():
    from scripts.wmrl_design_credit import validate,manual_parameters
    from src.wmrl.fork_credit import validate_anchor_weights
    p=manual_parameters();assert validate(p)==p
    p['modulator_weights']['hdv_cascade_gain']=100
    with pytest.raises(ValueError):validate(p)
    p=manual_parameters();p['near_weight']=True
    with pytest.raises(ValueError):validate(p)
    cards=[dict(case_id='win',verified_window_win=True),dict(case_id='loss',verified_window_win=False)]
    assert validate_anchor_weights({'win':.5},cards)=={'win':.5}
    for weights in ({'loss':1},{'win':float('nan')},{'win':True},{'win':3},{}):
        with pytest.raises(ValueError):validate_anchor_weights(weights,cards)


def test_dense_entity_returns_telescope_across_slot_changes(tmp_path):
    import csv
    from src.wmrl import sequence_data as D
    pair=tmp_path/'teacher/f800/penetration_100/seed_1001';runtime=pair/'controlled/runtime';runtime.mkdir(parents=True)
    x=np.zeros((3,M.N,M.F),np.float32);mask=np.zeros((3,M.N),bool)
    vid=np.full((3,M.N),-1,np.int32);lanes=vid.copy()
    for t,ids in enumerate(([0,1],[1,0],[1])):
        for slot,i in enumerate(ids):
            mask[t,slot]=True;vid[t,slot]=i;lanes[t,slot]=i
            x[t,slot,i*3]=1;x[t,slot,12]=1;x[t,slot,15]=.3-.05*t+i*.1
            x[t,slot,16]=.6;x[t,slot,25]=.2*t;x[t,slot,26]=1
    np.savez(runtime/'rl_transitions.npz',time=np.array([0,.4,.8]),tokens=x,mask=mask,vid=vid,lane=lanes,
        action=np.zeros((3,M.N,3)),controllable=mask)
    (runtime/'rl_vehicle_ids.json').write_text('["a","b"]')
    (pair/'paired_comparison.json').write_text('{"eligible_for_aggregate":true}')
    with (pair/'paired_vehicle_deltas.csv').open('w') as f:
        writer=csv.writer(f);writer.writerow(['vehicle_id','vehicle_type','time_loss_delta','waiting_time_delta'])
        writer.writerow(['a','ICV',-1,0]);writer.writerow(['b','ICV',4,3])
    e=D.episode(pair,.4);shaped=D.dense_targets(e)
    for t in range(3):
        nxt=M.align_by_vid(shaped['returns'][t+1],e['vid'][t+1],e['vid'][t],e['mask'][t],np)
        np.testing.assert_allclose(shaped['returns'][t],shaped['reward'][t]+e['gamma']*nxt,atol=2e-6)
    np.testing.assert_allclose(e['token_reward'].sum((0,1))[0],-3)
    with pytest.raises(ValueError,match='clock'): D.episode(pair,.2)
    b=D.sample([e],np.random.default_rng(1),2,3,tail_fraction=.5)
    assert b['vid'].dtype==np.int32 and b['lane'].dtype==np.int32


def test_gradient_flows_through_future_model_without_entropy_or_anchor():
    import jax
    import jax.numpy as jnp
    from src.wmrl import rssm_training as T
    x,m,c,l,_=scene();x,m,c,l=map(jnp.asarray,(x,m,c,l))
    p=jax.tree.map(jax.lax.stop_gradient,jax.tree.map(jnp.asarray,M.init(71)))
    a=jax.tree.map(jnp.asarray,M.init_actor(72))
    state=(jnp.zeros((1,6,M.H)),jnp.ones((1,6,M.Z))*.1)
    def future_loss(actor):
        action=T.action_for_model(M.actor(actor,state,x,c,jnp,raw=x,mask=m,lane=l))
        h,z,_=M.prior(p,state,action,jnp,raw=x,mask=m,ctrl=c,lane=l)
        raw,xn,_,_=T.predicted_frame(p,(h,z),x,m,jnp.zeros(M.F),jnp.ones(M.F))
        prediction=M.auxiliary(p,(h,z),xn,jnp,mask=m,raw=raw,ctrl=c,lane=l)
        return jnp.sum(prediction[...,0]*c)
    gradient=jax.grad(future_loss)(a)['a_mu_w']
    assert np.all(np.linalg.norm(np.asarray(gradient),axis=0)>1e-7)


def test_forecast_reports_new_entities_in_denominator():
    from src.wmrl.sequence_data import forecast_coverage
    ids=np.array([[[1,2,-1]],[[2,3,4]]]);mask=ids>=0
    result=forecast_coverage(dict(vid=ids,mask=mask),start=0,horizons=(1,))
    assert result['1']==dict(forecast_entities=1,all_future_entities=3,new_entities=2)


def test_imagination_presence_is_binary_and_departure_has_no_future_reward():
    import jax
    import jax.numpy as jnp
    from src.wmrl import rssm_training as T
    x,m,c,l,_=scene();p=M.init(11)
    p['survival_w'][:]=0;p['survival_b'][:]=-100  # All depart after this transition.
    p['token_reward0_w'][:]=0;p['token_reward1_w'][:]=0;p['token_reward1_b'][:]=1
    model=jax.tree.map(jnp.asarray,p);a=jax.tree.map(jnp.asarray,M.init_actor(12))
    b=jax.tree.map(jnp.asarray,dict(h=np.zeros((1,6,M.H)),z=np.zeros((1,6,M.Z)),raw=x,x=x,
        mask=m,ctrl=c,lane=l,has=m,returns=np.zeros((1,6,3))))
    _,_,update=T.actor_critic_updaters(model,horizon=3,mean=jnp.zeros(M.F),scale=jnp.ones(M.F))
    result=jax.jit(update.imagine)(a,b,jax.random.key(13))
    _,_,raw,nraw,mask,nmask,ctrl,nctrl,reward,discount,_,_,bonus=result
    assert np.all((np.asarray(mask)==0)|(np.asarray(mask)==1))
    assert np.all(np.asarray(nmask)==0) and np.all(np.asarray(discount)==0)
    assert np.all(np.asarray(reward)[1:]==0) and np.all(np.asarray(bonus)[1:]==0)
    assert np.all(np.asarray(raw)[1:]==0) and np.all(np.asarray(nraw)==0)
