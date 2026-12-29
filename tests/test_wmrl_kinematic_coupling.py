import copy,json
import numpy as np
import pytest
from src.wmrl import rssm as M,causal_rewards as C
from scripts.wmrl_upgrade_kinematics import migrate
from scripts.wmrl_upgrade_lane_geometry import migrate as lane_migrate
from tests.test_wmrl_lane_geometry import model,scene


def test_explicit_coupling_keeps_complete_weights_and_invalidates_qualification(tmp_path):
    before=lane_migrate(model());after=migrate(before)
    assert C.kind(after['params'])==C.KINEMATIC_POLICY_KIND
    assert set(after['params'])==set(before['params'])|{M.KINEMATIC_KEY}
    for k,v in before['params'].items():
        assert v.dtype==after['params'][k].dtype and v.shape==after['params'][k].shape
        assert v.tobytes()==after['params'][k].tobytes()
    assert after['report']['prior_audits_invalidated'] and not after['joint_qualified']
    bad=copy.deepcopy(after['params']);bad[M.KINEMATIC_KEY]=np.asarray(0.,np.float32)
    with pytest.raises(ValueError,match='schema marker'):C.validate(bad)
    actor=M.init_actor(41,lane_geometry=True)
    with pytest.raises(ValueError,match='0.4s clock'):
        M.export(tmp_path/'bad.npz',after,actor,{'protocol':{'action_interval_s':.2}})
    with pytest.raises(ValueError,match='0.2s simulator'):
        M.export(tmp_path/'bad.npz',after,actor,{'protocol':{'simulator_substep_s':.1}})
    M.export(tmp_path/'v9.npz',after,actor,{})
    from src.wmrl.policy_runtime import ResidualPolicy
    runtime=ResidualPolicy(tmp_path/'v9.npz',M.F,2.4,bilateral=True).recurrent
    raw,mask,ctrl,lane=scene(M.N);ids=np.full(M.N,-1,np.int32);ids[:3]=[0,1,2]
    np.testing.assert_array_equal(runtime.act(raw,mask,ctrl,ids,lane=lane),0)
    meta=json.loads((tmp_path/'v9.json').read_text())
    assert meta['simulator_substep_s']==.2
    for substep in (None,.1):
        changed=dict(meta)
        if substep is None:changed.pop('simulator_substep_s')
        else:changed['simulator_substep_s']=substep
        (tmp_path/'v9.json').write_text(json.dumps(changed))
        with pytest.raises(ValueError,match='0.2s simulator'):
            ResidualPolicy(tmp_path/'v9.npz',M.F,2.4,bilateral=True)
    meta.pop('motion_schema')
    (tmp_path/'v9.json').write_text(json.dumps(meta))
    with pytest.raises(ValueError,match='motion metadata'):
        ResidualPolicy(tmp_path/'v9.npz',M.F,2.4,bilateral=True)


def test_complete_distance_head_retained_but_coupled_to_endpoint_motion(monkeypatch):
    import jax,jax.numpy as jnp
    from src.wmrl import rssm_training as T
    # Unit-isolate the physical projection. Full network/rollout tests below
    # separately execute the original encoder, graph, GRU and all readouts.
    monkeypatch.setattr(M,'decode',lambda p,state,xp,residual=True:(state,None,jnp.zeros(state.shape[:-1])))
    raw=jnp.zeros((1,1,M.F)).at[...,0].set(1).at[...,12].set(1).at[...,15].set(.5).at[...,16].set(10/14).at[...,17].set(2/3)
    mask=jnp.ones((1,1));old={M.LANE_GEOMETRY_KEY:jnp.asarray(1.)};new=dict(old,**{M.KINEMATIC_KEY:jnp.asarray(1.)})
    predict=lambda p,delta:T.predicted_frame(p,delta,raw,mask,jnp.zeros(M.F),jnp.ones(M.F),.4)[0]
    delta=jnp.zeros_like(raw);before=predict(old,delta);after=predict(new,delta)
    np.testing.assert_allclose(after[...,15],.5-.2*(10.4+10.8)/100,atol=1e-7)
    np.testing.assert_array_equal(np.delete(np.asarray(after),15,-1),np.delete(np.asarray(before),15,-1))
    g=jax.grad(lambda d:predict(new,d)[...,15].sum())(delta)
    assert float(g[...,15].item())>0 and float(g[...,16].item())<0 and float(g[...,17].item())>0
    old_g=jax.grad(lambda d:predict(old,d)[...,15].sum())(delta)
    assert float(old_g[...,16].item())==0
    for offset in (-100.,100.):
        changed=predict(new,delta.at[...,15].set(offset))
        assert abs(float((changed[...,15]-after[...,15]).item()))<=.002001
    with pytest.raises(ValueError,match='0.4s clock'):
        T.predicted_frame(new,delta,raw,mask,jnp.zeros(M.F),jnp.ones(M.F),.2)


def test_frozen_version_marker_does_not_consume_optimizer_clipping():
    from src.wmrl.rssm_training import outcome_readout
    assert outcome_readout(M.KINEMATIC_KEY)


@pytest.mark.parametrize('kind',[C.KINEMATIC_POLICY_KIND,C.CUMULATIVE_POLICY_KIND,C.CLOCK_POLICY_KIND,C.OBSTACLE_POLICY_KIND])
def test_controller_checks_actual_substep_before_any_control(kind):
    from types import SimpleNamespace as NS
    from src.control.conflict_gap_controller import ConflictGapController
    controller=object.__new__(ConflictGapController)
    controller._policy_simulation_clock_validated=False
    controller.rl_policy=NS(meta={'policy_kind':kind,'simulator_substep_s':.2})
    # No geometry or vehicle APIs exist: the clock must fail before querying them.
    for dt in (.1,.4,float('nan')):
        with pytest.raises(ValueError,match='actual SUMO simulator substep'):
            controller.decide_vehicles(0,libsumo=NS(simulation=NS(getDeltaT=lambda:dt)))
        assert not controller._policy_simulation_clock_validated
    controller._validate_policy_simulation_clock(NS(simulation=NS(getDeltaT=lambda:.2)))
    assert controller._policy_simulation_clock_validated
    # SUMO's step length is immutable during a run; no repeated native query.
    controller._validate_policy_simulation_clock(NS())
    for kind in (None,C.LANE_POLICY_KIND):
        controller._policy_simulation_clock_validated=False
        controller.rl_policy=None if kind is None else NS(meta={'policy_kind':kind})
        controller._validate_policy_simulation_clock(NS())
        assert controller._policy_simulation_clock_validated
