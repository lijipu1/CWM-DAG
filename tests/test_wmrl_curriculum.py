"""Regression checks for causal residual dynamics and actual capability gates."""
import numpy as np
import pytest
from src.wmrl import rssm as M, curriculum as U


def batch():
    t,n=32,3
    x=np.zeros((t,1,n,M.F),np.float32)
    x[...,0]=1;x[...,12]=1;x[...,15]=1-np.arange(t)[:,None,None]*.02
    x[...,16]=.4;x[...,26]=1
    mask=np.ones((t,1,n),np.float32)
    return dict(x=x,mask=mask,ctrl=mask,vid=np.broadcast_to(np.arange(n),(t,1,n)).astype(np.int32),
        lane=np.zeros((t,1,n),np.int32),previous=np.zeros((t,1,n,3),np.float32),action=np.zeros((t,1,n,3),np.float32),
        reward=np.zeros((t,1,3),np.float32),done=np.zeros((t,1),np.float32),
        token_reward=np.zeros((t,1,n,3),np.float32),survival=mask,has=mask,
        y=np.broadcast_to(np.array([[3.,1.],[0.,0.],[2.,1.]],np.float32),(t,1,n,2)))


def test_isolated_ego_has_direct_causal_physical_input():
    p=M.init(51);raw=batch()['x'][0,:,:1];mask=np.ones((1,1),np.float32)
    state=(np.zeros((1,1,M.H),np.float32),np.zeros((1,1,M.Z),np.float32));action=np.zeros((1,1,3),np.float32)
    h,_,_=M.prior(p,state,action,np,raw=raw,mask=mask,ctrl=mask,lane=np.zeros((1,1)))
    for idx in (17,20,25,26,27):
        changed=raw.copy();changed[...,idx]+=.3
        other,_,_=M.prior(p,state,action,np,raw=changed,mask=mask,ctrl=mask,lane=np.zeros((1,1)))
        assert np.max(abs(h-other))>1e-5


def test_residual_physics_dynamic_ncf_and_identity_and_padding():
    import jax.numpy as jnp
    from src.wmrl import rssm_training as T
    p={k:jnp.asarray(v) for k,v in M.init(1).items()}
    raw=jnp.asarray(batch()['x'][0]);raw=raw.at[...,17].set(.2).at[...,27].set(.3).at[...,26].set(0)
    state=(jnp.zeros((1,3,M.H)),jnp.zeros((1,3,M.Z)))
    mask=jnp.array([[1.,1.,0.]])
    mean=jnp.arange(M.F)/20;scale=jnp.ones(M.F)*.25
    x,xn,_,_=T.predicted_frame(p,state,raw,mask,mean,scale,.4)
    np.testing.assert_allclose(x[0,:2,15],1-(5.6+5.84)*.2/100,atol=1e-6)
    np.testing.assert_allclose(x[0,:2,16],5.84/14,atol=1e-6)
    np.testing.assert_allclose(xn,M.normalized(x,mask,mean,scale,jnp),atol=1e-6)
    assert np.all(np.asarray(x[0,2])==0)
    p['delta1_b']=p['delta1_b'].at[26].set(4).at[12].set(-2)
    modified,_,_,_=T.predicted_frame(p,state,raw,mask,mean,scale)
    assert modified[0,0,26]==1
    assert modified[0,0,13]>.4
    np.testing.assert_allclose(modified[...,:12],raw[...,:12]*mask[...,None])
    np.testing.assert_allclose(modified[...,12]+modified[...,13],mask)


def test_auxiliary_stop_gradient_and_stage1_disabled_heads():
    import jax
    import jax.numpy as jnp
    from src.wmrl import rssm_training as T
    p=jax.tree.map(jnp.asarray,M.init(9));b=jax.tree.map(jnp.asarray,batch())
    def gradients(aux_weight,reward_weight=0.):
        return jax.jit(jax.grad(lambda p:T.model_loss(p,b,jnp.zeros(M.F),jnp.ones(M.F),jax.random.key(4),
            aux_weight=aux_weight,aux_backbone_grad=0.,reward_weight=reward_weight,multi_step_weight=0.)[0]))(p)
    g0=gradients(0.);g1=gradients(1.)
    assert np.linalg.norm(g1['aux1_w'])>0
    for name in p:
        if not name.startswith('aux'): np.testing.assert_allclose(g0[name],g1[name],atol=1e-7)
    for name in ('aux1_w','reward1_w','token_reward1_w','done_w'):
        assert np.all(np.asarray(g0[name])==0)
    assert np.linalg.norm(g0['prior_ego_w'])>0 and np.linalg.norm(g0['delta1_w'])>0


def test_adam_backbone_actual_update_uses_two_timescales():
    import jax
    import jax.numpy as jnp
    from src.wmrl import rssm_training as T
    p=jax.tree.map(jnp.asarray,M.init(4));b=jax.tree.map(jnp.asarray,batch())
    b['survival']=b['survival'].at[-1].set(0)
    b['token_reward']=b['token_reward'].at[-1,:,0].set(jnp.array([2.,.8,0.]))
    params=[]
    for rate in (1.,.1):
        optim,upd=T.model_updater(jnp.zeros(M.F),jnp.ones(M.F),backbone_lr_scale=rate,multi_step_weight=0.)
        trained,_,_=upd(p,optim.init(p),b,jax.random.key(4));params.append(trained)
    for name in ('prior_ego_w','delta1_w','aux1_w','event_reward1_w','reward1_w','survival_w'):
        ratio=1. if name in ('aux1_w','event_reward1_w','reward1_w') else .1
        np.testing.assert_allclose(params[1][name]-p[name],ratio*(params[0][name]-p[name]),atol=3e-8)
    assert np.linalg.norm(np.asarray(params[0]['event_reward1_w']-p['event_reward1_w']))>0


def test_gates_do_not_promote_by_budget_or_relax_r2():
    report=dict(auc_over2_icv=.749,mae_tl_icv=1.,mae_tl_train_constant=2.,token_reward_mse=.1,
        open_loop_mse={'1':dict(model=.76,persistence=1.),'5':dict(model=2.,persistence=1.)})
    assert not U.gate(1,report,[])[0] and not U.gate(2,report,[report]*3)[0] and not U.r2_pass(report)
    report['open_loop_mse']['1']['model']=.7;report['open_loop_mse']['5']['model']=.9
    assert U.gate(1,report,[])[0]
    assert not U.gate(2,report,[report]*2)[0] and U.gate(2,report,[report]*3)[0]
    report['auc_over2_icv']=.75;assert U.r2_pass(report)
    report['mae_tl_icv']=2.;assert not U.r2_pass(report)
    with pytest.raises(ValueError,match='no full-pool fallback'):U.stage1_pool([dict(flow=1400,penetration=.1)])
    assert [U.actor_stage(i,12)['horizon'] for i in (1,4,7)]==[5,10,20]
    assert not U.actor_stage(6,12)['update_duals'] and U.actor_stage(7,12)['update_duals']


def test_v2_checkpoint_keeps_original_loader(tmp_path):
    from src.wmrl import rssm_v2
    from src.wmrl.policy_runtime import ResidualPolicy
    path=tmp_path/'v2.npz'
    rssm_v2.export(path,dict(params=rssm_v2.init(1),mean=np.zeros(M.F),scale=np.ones(M.F)),
                   rssm_v2.init_actor(2),dict(protocol=dict(action_interval_s=.4)))
    loaded=ResidualPolicy(path,M.F,2.4,bilateral=True)
    assert isinstance(loaded.recurrent,rssm_v2.RecurrentPolicy)
    assert 'prior_ego_w' not in loaded.recurrent.wm


def test_training_presence_is_binary_with_learning_gradient_only():
    import jax
    import jax.numpy as jnp
    from src.wmrl import rssm_training as T
    logits=jnp.array([-3.,-.1,0.,.1,3.])
    np.testing.assert_array_equal(T.predicted_presence(logits,True),T.predicted_presence(logits,False))
    assert set(np.asarray(T.predicted_presence(logits,True)))=={0.,1.}
    assert np.all(np.asarray(jax.grad(lambda v:T.predicted_presence(v,True).sum())(logits))>0)
    assert np.all(np.asarray(jax.grad(lambda v:T.predicted_presence(v,False).sum())(logits))==0)


def test_standardized_residual_cannot_teleport_or_reverse_vehicle():
    import jax.numpy as jnp
    from src.wmrl import rssm_training as T
    p={k:jnp.asarray(v) for k,v in M.init(1).items()}
    raw=jnp.asarray(batch()['x'][0]).at[...,16].set(0.)
    state=(jnp.zeros((1,3,M.H)),jnp.zeros((1,3,M.Z)))
    mask=jnp.ones((1,3))
    for sign in (-1,1):
        p['delta1_b']=jnp.ones(M.F)*100*sign
        x,_,_,_=T.predicted_frame(p,state,raw,mask,jnp.zeros(M.F),jnp.ones(M.F),.4)
        assert np.all(np.asarray(x[...,15])<=np.asarray(raw[...,15]))
        assert np.all(np.asarray(x[...,15])>=np.asarray(raw[...,15])-.0048-1e-6)
        assert np.all(np.asarray(x[...,16])<=1.2/14+1e-6)


def test_outgoing_prior_loss_retains_departures_and_excludes_birth_information():
    import jax.numpy as jnp
    from src.wmrl import rssm_training as T
    b={k:jnp.asarray(v) for k,v in batch().items()}
    # Old entity 0 leaves; a new entity takes exactly the same slot.
    b['vid']=b['vid'].at[1:,0,0].set(999)
    states=(jnp.zeros((32,1,3,M.H)),jnp.zeros((32,1,3,M.Z)))
    p={k:jnp.asarray(v) for k,v in M.init(5).items()}
    forecast,target,mask=T.one_step_predictions(p,states,b,jnp.zeros(M.F),jnp.ones(M.F))
    assert mask[0,0,0]==1 and np.all(np.asarray(target[0,0,0])==0)
    assert np.linalg.norm(np.asarray(forecast[0,0,0]))>0  # A ghost incurs loss.
    changed=dict(b,x=b['x'].at[1:].set(b['x'][1:]*.3))
    other,_,_=T.one_step_predictions(p,states,changed,jnp.zeros(M.F),jnp.ones(M.F))
    np.testing.assert_array_equal(forecast[0],other[0])
    conditional=T.fixed_cohort_rollout(p,states,b,jnp.zeros(M.F),jnp.ones(M.F),0,1)[0][2]
    whole=T.fixed_cohort_rollout(p,states,b,jnp.zeros(M.F),jnp.ones(M.F),0,1,training_survival=True)[0][2]
    assert conditional[0,0]==0 and whole[0,0]==1


def test_clipped_state_can_recover_without_relaxing_forward_constraints():
    import jax
    import jax.numpy as jnp
    from src.wmrl import rssm_training as T
    value=jnp.array([-2.,.3,2.])
    np.testing.assert_allclose(T.projected_feature(value,0,1,True),[0,.3,1])
    train=jax.grad(lambda x:((T.projected_feature(x,0,1,True)-jnp.array([1.,0.,0.]))**2).sum())(value)
    actual=jax.grad(lambda x:((T.projected_feature(x,0,1)-jnp.array([1.,0.,0.]))**2).sum())(value)
    assert train[0]<0 and train[-1]>0
    assert actual[0]==0 and actual[-1]==0


def test_planner_jumps_and_executed_action_are_not_slow_kinematics():
    import jax.numpy as jnp
    from src.wmrl import rssm_training as T
    p={k:jnp.asarray(v) for k,v in M.init(1).items()}
    p['delta1_b']=p['delta1_b'].at[20].set(4).at[25].set(-4)
    raw=jnp.asarray(batch()['x'][0]);mask=jnp.ones((1,3))
    state=(jnp.zeros((1,3,M.H)),jnp.zeros((1,3,M.Z)))
    action=jnp.array([[[.6,-.75,0],[-.3,.5,1],[0,0,0]]])
    result,_,_,_=T.predicted_frame(p,state,raw,mask,jnp.zeros(M.F),jnp.ones(M.F)*.25,action=action)
    np.testing.assert_allclose(result[...,20],1)
    np.testing.assert_allclose(result[...,25],-1)
    np.testing.assert_allclose(result[...,28],action[...,0])
    np.testing.assert_allclose(result[0,:,29],[-.2,.4,0],atol=1e-7)


def test_factorized_dynamics_cannot_reward_deletion_or_omit_departure_labels():
    import jax
    import jax.numpy as jnp
    from src.wmrl import rssm_training as T
    b=jax.tree.map(jnp.asarray,batch());p=jax.tree.map(jnp.asarray,M.init(7))
    b['survival']=b['survival'].at[6,0,0].set(0)
    b['vid']=b['vid'].at[7:,0,0].set(999)
    def gradient(one):
        return jax.jit(jax.grad(lambda p:T.model_loss(p,b,jnp.zeros(M.F),jnp.ones(M.F),jax.random.key(8),
            one_step_weight=one,multi_step_weight=0.,aux_weight=0.,reward_weight=0.,
            transition_objective='factorized')[0]))(p)
    g0=gradient(0.);g1=gradient(1.)
    for name in ('survival_w','survival_b'):
        np.testing.assert_allclose(g0[name],g1[name],atol=1e-8)
    assert np.linalg.norm(g1['survival_w'])>0
    # A departed entity still explicitly contributes its Bernoulli exit label.
    alive=jnp.array([0.,1.]);logit=jnp.array([2.,2.])
    g=jax.grad(lambda v:T.bce(v,alive).sum())(logit)
    assert g[0]>0 and g[1]<0


def test_short_window_win_is_vetoed_when_full_episode_loses(tmp_path):
    import json
    from src.wmrl.fork_credit import full_episode_weights
    directory=tmp_path/'group_00';directory.mkdir()
    def row(cid,effect):
        return dict(case_id=cid,accepted=True,all_vehicles_accounted=True,all_completed=True,collisions=[],
                    full_episode=dict(time_loss_effect=effect,maximum_time_loss_effect=.1,maximum_waiting_effect=0))
    report=dict(teacher_continuation_matches_full_original=True,
        validation={k:True for k in ('teacher_replays_equal','main_tripinfo_equal','complete_vehicle_outcomes','action_observation_aligned')},
        results=[row('short_only',3.644),row('lasting',-.869)])
    (directory/'completion_report.json').write_text(json.dumps(report))
    adjusted,audit=full_episode_weights({'short_only':1.8,'lasting':1.6},tmp_path)
    assert adjusted=={'short_only':0.,'lasting':1.6}
    assert not audit['cases'][0]['full_episode_win']
    report['teacher_continuation_matches_full_original']=False
    (directory/'completion_report.json').write_text(json.dumps(report))
    assert full_episode_weights({'lasting':1.6},tmp_path)[0]=={'lasting':0.}
    with pytest.raises(ValueError,match='Missing full-episode'):full_episode_weights({'missing':1},tmp_path)


def test_history_precedes_unchanged_scored_window_and_preserves_ids():
    from src.wmrl import sequence_data as D
    e={k:np.concatenate([v[:,0],v[:,0]]) for k,v in batch().items()}
    e['x'][:,0,15]=np.arange(64)
    e['returns']=np.zeros((64,3),np.float32);e['token_returns']=np.zeros((64,3,3),np.float32)
    cold=D.sample([e],np.random.default_rng(53),1,32)
    warm=D.sample([e],np.random.default_rng(53),1,32,history_length=32)
    for k in cold:np.testing.assert_array_equal(cold[k],warm[k])
    e.update(flow=800,penetration=.4,seed=1001)
    tagged=D.sample([e],np.random.default_rng(53),1,32,history_length=32,include_scene=True)
    for k in warm:np.testing.assert_array_equal(tagged[k],warm[k])
    np.testing.assert_array_equal(tagged['scene'][0,0],[800,40,1001])
    start=int(warm['x'][0,0,0,15]);valid=min(start,32)
    explicit=D.window(e,start,32,history_length=32,include_scene=True)
    for k in tagged:np.testing.assert_array_equal(explicit[k],tagged[k][:,0])
    np.testing.assert_array_equal(warm['history_x'][-valid:,0],e['x'][start-valid:start])
    assert np.all(warm['history_vid'][:32-valid]==-1)
    assert np.all(warm['history_mask'][:32-valid]==0)


def test_prefix_initializes_memory_without_future_observation_leakage():
    import jax
    import jax.numpy as jnp
    from src.wmrl import rssm_training as T
    b=jax.tree.map(jnp.asarray,batch());p=jax.tree.map(jnp.asarray,M.init(11))
    for k in ('x','mask','ctrl','vid','lane','previous'):b['history_'+k]=b[k][:8]
    run=jax.jit(lambda data:T.posterior(p,data,jnp.zeros(M.F),jnp.ones(M.F),jax.random.key(17))[0])
    actual=run(b)
    changed=dict(b,x=b['x'].at[1:].set(0))
    other=run(changed)
    for x,y in zip(actual,other):np.testing.assert_array_equal(x[0],y[0])
    cold=run({k:v for k,v in b.items() if not k.startswith('history_')})
    assert np.linalg.norm(np.asarray(actual[0][0]-cold[0][0]))>1e-4


def test_multistep_population_is_predicted_but_physical_loss_cannot_delete_cars():
    import jax
    import jax.numpy as jnp
    from src.wmrl import rssm_training as T
    b=jax.tree.map(jnp.asarray,batch());p=jax.tree.map(jnp.asarray,M.init(17))
    b['vid']=b['vid'].at[3:,0,0].set(999)
    states=(jnp.zeros((32,1,3,M.H)),jnp.zeros((32,1,3,M.Z)))
    def rollout(p,data=b):return T.fixed_cohort_rollout(p,states,data,jnp.zeros(M.F),jnp.ones(M.F),0,5,
                                                       training_survival=True,factorized_survival=True)
    def physical(p):
        pred,target,alive,_,cohort=rollout(p)[-1]
        return jnp.sum((pred-target)**2*alive[...,None])/cohort.sum()
    g=jax.jit(jax.grad(physical))(p)
    assert np.all(np.asarray(g['survival_w'])==0) and np.all(np.asarray(g['survival_b'])==0)
    def population(p):return sum((r[3]*r[4]).sum() for r in rollout(p))
    nll_grad=jax.jit(jax.grad(population))(p)
    assert np.linalg.norm(np.asarray(nll_grad['survival_w']))>0
    a=rollout(p)
    # Even a true departure cannot be injected as a forward mask/observation.
    changed=dict(b,vid=b['vid'].at[1:].set(-1),x=b['x'].at[1:].set(0))
    other=rollout(p,changed)
    # Keep outgoing recorded actions zero in both; all future inputs agree.
    for row1,row2 in zip(a,other):np.testing.assert_array_equal(row1[0],row2[0])
    assert a[-1][2][0,0]==0 and a[-1][4][0,0]==1  # Exit is still supervised by population NLL.
