import json
import numpy as np
import pytest
from src.wmrl import graph as G,rssm as M,causal_rewards as C
from scripts.wmrl_upgrade_noncooperative_graph import migrate
from scripts.wmrl_upgrade_recorded_clock import migrate as clock
from scripts.wmrl_upgrade_cumulative_motion import migrate as bounded
from scripts.wmrl_upgrade_kinematics import migrate as coupled
from scripts.wmrl_upgrade_lane_geometry import migrate as physical
from tests.test_wmrl_lane_geometry import model


def witness(receiver,sender):
    geometry=G.geometry_contract();lane=np.array([[sender,receiver]],np.int32)
    raw=np.zeros((1,2,M.F),np.float32)
    for i,k in enumerate(lane[0]):raw[0,i,geometry['lane_movements'][k]]=1
    raw[0,0,12]=1;raw[0,1,14]=1;raw[...,15]=.4;raw[...,16]=.6
    return raw,np.ones((1,2),np.float32),np.array([[1.,0.]],np.float32),lane


def test_all_priority_hdv_conflicts_keep_legal_edges_and_gain_physical_visibility():
    graph=G.geometry_contract();pairs=np.argwhere((graph['lane_conflict']>0)&(graph['lane_yields']==0))
    assert len(pairs)==44
    for receiver,sender in pairs:
        raw,mask,ctrl,lane=witness(receiver,sender)
        old=G.relations(raw,mask,ctrl,np,lane,lane_geometry=True)
        new=G.relations(raw,mask,ctrl,np,lane,lane_geometry=True,noncooperative_obstacles=True)
        assert [q[0,1,0] for q in old[:3]]==[0,0,0]
        assert new[1][0,1,0]==1 and np.all(new[1]>=old[1])
        for i in (0,2,3,4):np.testing.assert_array_equal(new[i],old[i])
    with pytest.raises(ValueError,match='canonical'):
        G.relations(raw,mask,ctrl,np,lane,noncooperative_obstacles=True)


def test_full_prior_and_cost_and_critic_can_receive_managed_obstacle():
    graph=G.geometry_contract();receiver,sender=np.argwhere((graph['lane_conflict']>0)&(graph['lane_yields']==0))[0]
    raw,mask,ctrl,lane=witness(receiver,sender)
    p=M.with_lane_geometry(M.init(17));new=M.with_noncooperative_obstacles(p)
    rng=np.random.default_rng(18);state=(rng.normal(size=(1,2,M.H)).astype(np.float32),rng.normal(size=(1,2,M.Z)).astype(np.float32))
    altered=tuple(v.copy() for v in state);altered[0][0,0]+=1;altered[1][0,0]-=1
    action=np.zeros((1,2,3),np.float32)
    prior=lambda params,s:M.prior(params,s,action,np,raw=raw,mask=mask,ctrl=ctrl,lane=lane)
    for a,b in zip(prior(p,state),prior(p,altered)):np.testing.assert_array_equal(a[0,1],b[0,1])
    assert max(np.abs(a[0,1]-b[0,1]).max() for a,b in zip(prior(new,state),prior(new,altered)))>1e-5
    for params in (p,new):
        external=action.copy();external[0,1]=1
        for a,b in zip(prior(params,state),M.prior(params,state,external,np,raw=raw,mask=mask,ctrl=ctrl,lane=lane)):
            np.testing.assert_array_equal(a,b) # No control authority over HDV.
    graph_input=lambda flag,s:M.event_reward_inputs(s,action,np,raw=raw,mask=mask,ctrl=ctrl,lane=lane,lane_geometry=True,noncooperative_obstacles=flag)
    np.testing.assert_array_equal(graph_input(False,state)[0,1],graph_input(False,altered)[0,1])
    assert np.max(np.abs(graph_input(True,state)[0,1]-graph_input(True,altered)[0,1]))>0
    critic=M.init_critic(19,lane_geometry=True,noncooperative_obstacles=True)
    assert np.max(np.abs(M.critic_per_token(critic,state,raw,mask,ctrl,np,lane=lane)[0,1]-M.critic_per_token(critic,altered,raw,mask,ctrl,np,lane=lane)[0,1]))>1e-6


def test_hdv_physical_prediction_receives_icv_action_gradient_without_hdv_authority():
    import jax
    import jax.numpy as jnp
    graph=G.geometry_contract();receiver,sender=np.argwhere((graph['lane_conflict']>0)&(graph['lane_yields']==0))[0]
    raw,mask,ctrl,lane=map(jnp.asarray,witness(receiver,sender))
    old=M.with_lane_geometry(M.init(17));new=M.with_noncooperative_obstacles(old)
    rng=np.random.default_rng(18)
    state=tuple(jnp.asarray(rng.normal(size=(1,2,n)),dtype=jnp.float32) for n in (M.H,M.Z))
    action=jnp.full((1,2,3),.2)
    def sensitivity(params):
        return np.asarray(jax.jacfwd(lambda a:M.prior(params,state,a,jnp,raw=raw,mask=mask,ctrl=ctrl,lane=lane)[0][0,1])(action))
    before=sensitivity(old);after=sensitivity(new)
    assert np.all(before==0)
    assert np.isfinite(after).all() and np.max(np.abs(after[:,0,0]))>1e-8
    assert np.all(after[:,0,1]==0)


def test_v12_migration_preserves_every_v11_module_and_export_contract(tmp_path):
    before=clock(bounded(coupled(physical(model()))));after=migrate(before)
    assert C.kind(after['params'])==C.OBSTACLE_POLICY_KIND
    assert set(after['params'])==set(before['params'])|{M.NONCOOPERATIVE_KEY}
    for k,v in before['params'].items():assert v.tobytes()==after['params'][k].tobytes()
    assert not after['joint_qualified']
    with pytest.raises(ValueError,match='v11'):migrate(after)
    wrong=dict(after['params']);wrong[M.NONCOOPERATIVE_KEY]=np.asarray(0.,np.float32)
    with pytest.raises(ValueError,match='schema marker'):C.validate(wrong)
    old_actor=M.init_actor(21,lane_geometry=True)
    with pytest.raises(ValueError,match='schemas differ'):M.export(tmp_path/'wrong.npz',after,old_actor,{})
    actor=M.init_actor(21,lane_geometry=True,noncooperative_obstacles=True)
    M.export(tmp_path/'model.npz',after,actor,{})
    from src.wmrl.policy_runtime import ResidualPolicy
    loaded=ResidualPolicy(tmp_path/'model.npz',M.F,2.4,bilateral=True)
    assert M.same_graph_schema(loaded.recurrent.wm,loaded.recurrent.policy)
    meta=json.loads((tmp_path/'model.json').read_text());meta.pop('obstacle_graph_schema')
    (tmp_path/'model.json').write_text(json.dumps(meta))
    with pytest.raises(ValueError,match='explicit metadata'):ResidualPolicy(tmp_path/'model.npz',M.F,2.4,bilateral=True)
    from scripts.wmrl_assemble_causal_model import assemble_params
    from src.wmrl.rssm_training import outcome_readout
    assert outcome_readout(M.NONCOOPERATIVE_KEY)
    members=[{k.removeprefix('causal_'):v[i] for k,v in after['params'].items() if k.startswith('causal_') and k not in ('causal_graph_w','causal_graph_b')} for i in range(after['params']['causal_mean'].shape[0])]
    rebuilt,_=assemble_params(after,members)
    assert C.kind(rebuilt)==C.OBSTACLE_POLICY_KIND
    for k,v in after['params'].items():assert rebuilt[k].tobytes()==v.tobytes()
