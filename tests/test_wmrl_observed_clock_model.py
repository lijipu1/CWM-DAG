import json
import numpy as np
import pytest
from src.wmrl import rssm as M,causal_rewards as C
from scripts.wmrl_upgrade_recorded_clock import migrate
from scripts.wmrl_upgrade_cumulative_motion import migrate as bounded
from scripts.wmrl_upgrade_kinematics import migrate as coupled
from scripts.wmrl_upgrade_lane_geometry import migrate as lane
from tests.test_wmrl_lane_geometry import model,scene


def test_clock_migration_keeps_complete_weights_and_requires_explicit_metadata(tmp_path):
    before=bounded(coupled(lane(model())));after=migrate(before)
    assert C.kind(after['params'])==C.CLOCK_POLICY_KIND
    assert set(after['params'])==set(before['params'])|{M.RECORDED_CLOCK_KEY}
    for k,v in before['params'].items():
        assert v.dtype==after['params'][k].dtype and v.shape==after['params'][k].shape
        assert v.tobytes()==after['params'][k].tobytes()
    bad=dict(after['params'],**{M.RECORDED_CLOCK_KEY:np.asarray(0.,np.float32)})
    with pytest.raises(ValueError,match='schema marker'):C.validate(bad)
    from src.wmrl.rssm_training import outcome_readout
    assert outcome_readout(M.RECORDED_CLOCK_KEY) and not after['joint_qualified']
    actor=M.init_actor(41,lane_geometry=True)
    with pytest.raises(ValueError,match='observed-prefix'):
        M.export(tmp_path/'bad.npz',after,actor,{'boundary_clock_schema':'generated'})
    M.export(tmp_path/'v11.npz',after,actor,{})
    from src.wmrl.policy_runtime import ResidualPolicy
    policy=ResidualPolicy(tmp_path/'v11.npz',M.F,2.4,bilateral=True)
    raw,mask,ctrl,lanes=scene(M.N);raw[:3,27]=.1;ids=np.full(M.N,-1,np.int32);ids[:3]=[0,1,2]
    np.testing.assert_array_equal(policy.recurrent.act(raw,mask,ctrl,ids,lane=lanes),0)
    meta=json.loads((tmp_path/'v11.json').read_text());meta.pop('boundary_clock_schema')
    (tmp_path/'v11.json').write_text(json.dumps(meta))
    with pytest.raises(ValueError,match='observed-prefix'):ResidualPolicy(tmp_path/'v11.npz',M.F,2.4,bilateral=True)


def test_observed_clock_cannot_be_changed_by_residual_but_unknown_head_remains_live(monkeypatch):
    import jax,jax.numpy as jnp
    from src.wmrl import rssm_training as T
    monkeypatch.setattr(M,'decode',lambda p,state,xp,residual=True:(state,None,jnp.zeros(state.shape[:-1])))
    raw=jnp.zeros((1,3,M.F)).at[...,0].set(1).at[...,12].set(1).at[...,15].set(1).at[...,27].set(jnp.array([.1,0,1.999]))
    mask=jnp.ones((1,3));known=jnp.array([[True,False,True]])
    old={M.LANE_GEOMETRY_KEY:jnp.asarray(1.),M.KINEMATIC_KEY:jnp.asarray(1.),M.CUMULATIVE_MOTION_KEY:jnp.asarray(1.)}
    p=dict(old,**{M.RECORDED_CLOCK_KEY:jnp.asarray(1.)})
    def predict(x,d,params=p):return T.predicted_frame(params,d,x,mask,jnp.zeros(M.F),jnp.ones(M.F),.4,motion_distance=x[...,15],recorded_clock=known)[0]
    delta=jnp.zeros_like(raw).at[...,27].set(.2)
    first=predict(raw,delta);legacy=predict(raw,delta,old)
    np.testing.assert_array_equal(first[:,1],legacy[:,1])
    np.testing.assert_array_equal(np.delete(np.asarray(first),27,-1),np.delete(np.asarray(legacy),27,-1))
    grad=jax.grad(lambda d:predict(raw,d)[...,27].sum())(delta)
    np.testing.assert_array_equal(np.asarray(grad)[0,[0,2],27],0)
    assert float(grad[0,1,27])>0
    x=raw
    for step in range(20):
        x=predict(x,delta.at[:,0,27].set(100 if step%2 else -100))
        np.testing.assert_allclose(np.asarray(x)[0,[0,2],27],np.minimum([.1+(step+1)*.4/60,1.999+(step+1)*.4/60],2),atol=1e-6)
    assert float(x[0,1,27])>20*.4/60  # Generated positivity never becomes observed provenance.
    with pytest.raises(ValueError,match='observed-prefix'):
        T.predicted_frame(p,delta,raw,mask,jnp.zeros(M.F),jnp.ones(M.F),motion_distance=raw[...,15])
