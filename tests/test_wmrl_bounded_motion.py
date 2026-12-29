import copy,json
import numpy as np
import pytest
from src.wmrl import rssm as M,causal_rewards as C
from scripts.wmrl_upgrade_cumulative_motion import migrate
from scripts.wmrl_upgrade_kinematics import migrate as coupled
from scripts.wmrl_upgrade_lane_geometry import migrate as lane
from tests.test_wmrl_lane_geometry import model,scene


def test_v10_preserves_all_modules_and_validates_runtime_contract(tmp_path):
    before=coupled(lane(model()));after=migrate(before)
    assert C.kind(after['params'])==C.CUMULATIVE_POLICY_KIND
    assert set(after['params'])==set(before['params'])|{M.CUMULATIVE_MOTION_KEY}
    for k,v in before['params'].items():
        assert v.dtype==after['params'][k].dtype and v.shape==after['params'][k].shape
        assert v.tobytes()==after['params'][k].tobytes()
    assert not after['joint_qualified'] and after['report']['prior_audits_invalidated']
    from src.wmrl.rssm_training import outcome_readout
    assert outcome_readout(M.CUMULATIVE_MOTION_KEY)
    bad=copy.deepcopy(after['params']);bad[M.CUMULATIVE_MOTION_KEY]=np.asarray(0.,np.float32)
    with pytest.raises(ValueError,match='schema marker'):C.validate(bad)
    actor=M.init_actor(41,lane_geometry=True)
    for meta in ({'distance_cumulative_bound_m':.2},{'protocol':{'motion_horizon_steps':21}}):
        with pytest.raises(ValueError,match='bound and horizon'):M.export(tmp_path/'bad.npz',after,actor,meta)
    M.export(tmp_path/'v10.npz',after,actor,{})
    from src.wmrl.policy_runtime import ResidualPolicy
    runtime=ResidualPolicy(tmp_path/'v10.npz',M.F,2.4,bilateral=True).recurrent
    raw,mask,ctrl,lanes=scene(M.N);ids=np.full(M.N,-1,np.int32);ids[:3]=[0,1,2]
    np.testing.assert_array_equal(runtime.act(raw,mask,ctrl,ids,lane=lanes),0)
    meta=json.loads((tmp_path/'v10.json').read_text())
    assert meta['motion_schema']=='coupled_distance_bounded_v2'
    for field in ('distance_cumulative_bound_m','motion_horizon_steps','simulator_substep_s'):
        bad=dict(meta);bad.pop(field);(tmp_path/'v10.json').write_text(json.dumps(bad))
        with pytest.raises(ValueError):ResidualPolicy(tmp_path/'v10.npz',M.F,2.4,bilateral=True)
    M.validate_motion_horizon(after['params'],20)
    for h in (0,21):
        with pytest.raises(ValueError,match='20 steps'):M.validate_motion_horizon(after['params'],h)


def test_distance_memory_preserves_head_gradients_and_prevents_clipping_ratchet(monkeypatch):
    import jax,jax.numpy as jnp
    from src.wmrl import rssm_training as T
    monkeypatch.setattr(M,'decode',lambda p,state,xp,residual=True:(state,None,jnp.zeros(state.shape[:-1])))
    raw=jnp.zeros((1,1,M.F)).at[...,0].set(1).at[...,12].set(1).at[...,15].set(.5).at[...,16].set(10/14).at[...,17].set(2/3)
    mask=jnp.ones((1,1));old={M.LANE_GEOMETRY_KEY:jnp.asarray(1.),M.KINEMATIC_KEY:jnp.asarray(1.)}
    p=dict(old,**{M.CUMULATIVE_MOTION_KEY:jnp.asarray(1.)});delta=jnp.zeros_like(raw)
    def predict(x,m,d):return T.predicted_frame(p,d,x,mask,jnp.zeros(M.F),jnp.ones(M.F),.4,motion_distance=m,return_motion_distance=True)
    first=predict(raw,raw[...,15],delta)
    legacy=T.predicted_frame(old,delta,raw,mask,jnp.zeros(M.F),jnp.ones(M.F),.4)
    for a,b in zip(first[:4],legacy):
        if a is not None:np.testing.assert_array_equal(a,b)
    grad=jax.grad(lambda d:predict(raw,raw[...,15],d)[0][...,15].sum())(delta)
    assert float(grad[...,15].item())>0 and float(grad[...,16].item())<0 and float(grad[...,17].item())>0
    with pytest.raises(ValueError,match='explicit per-entity'):T.predicted_frame(p,delta,raw,mask,jnp.zeros(M.F),jnp.ones(M.F))
    for speed,accel in ((0.,0.),(10.,2.),(.1,-4.)):
        x=raw.at[...,16].set(speed/14).at[...,17].set(accel/3);memory=x[...,15]
        initial=memory
        for i in range(20):
            # Alternation plus nonincreasing-distance clipping used to defeat
            # a telescoping adjacent-head residual; physical memory must persist.
            d=delta.at[...,15].set(-100. if i%2==0 else 100.)
            before=x;out=predict(x,memory,d);x=out[0];next_memory=out[4]
            vmax=jnp.minimum(before[...,16]*14+1.2,16.8)
            travel=jnp.clip(.4*x[...,16]*14-.04*x[...,17]*3,0,vmax*.4)
            np.testing.assert_allclose(next_memory,jnp.maximum(memory-travel/100,0),atol=1e-7)
            assert float(jnp.max(jnp.abs(x[...,15]-next_memory)))<=.004001
            assert bool(jnp.all(x[...,15]<=before[...,15]))
            memory=next_memory
        if speed==0:np.testing.assert_array_equal(memory,initial)


def test_all_horizon_certificate_keeps_missing_entities_and_slot_permutations():
    from scripts.wmrl_audit_motion_memory_bound import summarize
    x=np.zeros((25,2,M.F),np.float32);x[...,15]=2;x[...,16]=1
    x[:,:,15]-=np.arange(25)[:,None]*5.6/100
    vid=np.tile([10,11],(25,1));mask=np.ones((25,2));mask[7,0]=0
    result=summarize(x,mask,vid)
    order=np.array([1,0]);other=summarize(x[:,order],mask[:,order],vid[:,order])
    assert result==other and result['20']['eligible']>result['20']['continuous']
    assert all(v['max_abs_m']<1e-4 for v in result.values())


@pytest.mark.parametrize('recorded',[False,True])
def test_full_v10_response_scan_retains_shared_noise_action_gradients_and_no_target_leak(recorded):
    import jax,jax.numpy as jnp
    from src.wmrl import action_response as R,causal_features as F
    from tests.test_wmrl_action_response import small_batch
    params=migrate(coupled(lane(model())))['params']
    if recorded:params=M.with_recorded_clock(params)
    p=jax.tree.map(jnp.asarray,params)
    b=small_batch();raw,mask,ctrl,lanes=scene(4)
    if recorded:raw[:3,27]=.2
    for name,value in [('x',raw),('mask',mask),('ctrl',ctrl),('lane',lanes)]:b['prefix_'+name]=np.stack([value]*4)[:,None]
    b['prefix_canonical_lane']=np.ones((4,1),np.float32)
    b['reward_history']=F.initialize(raw,mask,ctrl,signed=True)[None]
    b['action']=np.zeros((20,2,1,4,3),np.float32);b=jax.tree.map(jnp.asarray,b)
    def run(batch):return R.response_predictions(p,batch,jnp.zeros(M.F),jnp.ones(M.F),jax.random.key(9412),20,exact_projection_gradients=True)
    first=jax.jit(run)(b)
    assert first['raw'].shape==(20,2,1,4,M.F)
    if recorded:
        for step in range(20):
            known=np.asarray(first['recorded_clock'][step]);assert known.shape==(2,1,4)
            np.testing.assert_allclose(np.asarray(first['raw'][step,...,27])[known],.2+(step+1)*.4/60,atol=1e-6)
        clock_grad=jax.jit(jax.grad(lambda a:run(dict(b,action=a))['raw'][0,1,...,27].sum()))(b['action'])
        np.testing.assert_array_equal(clock_grad,0)
    for value in first.values():np.testing.assert_array_equal(value[:,0],value[:,1])
    assert np.max(np.abs(np.asarray(first['raw'][...,15]-first['motion_distance'])))<=.00401
    altered=dict(b,target_x=b['target_x']+100,target_alive=b['target_alive']*0,target_ctrl=b['target_ctrl']*0)
    other=jax.jit(run)(altered)
    for name in first:np.testing.assert_array_equal(first[name],other[name])
    gradient=jax.jit(jax.grad(lambda a:run(dict(b,action=a))['control_logit'][0,1].sum()))(b['action'])
    assert np.isfinite(gradient).all() and np.max(abs(np.asarray(gradient[0,1])))>1e-6
    np.testing.assert_array_equal(gradient[1:],0)
