from pathlib import Path
from types import SimpleNamespace as NS
import json
import numpy as np
import pytest
from src.baselines.trc_sota_controllers import FCFSController,conflict_levels
from scripts.stage9_benchmark import gap_config,TRAIN_RL,CASES,ROOT,OUT

def vehicle(name,lane,eta,distance):
    return NS(vehicle_id=name,connection=NS(from_lane=lane),eta=eta,distance=distance)

def test_fcfs_uses_arrival_distance_not_vehicle_identity():
    c=object.__new__(FCFSController);c._committed=lambda v:False;c._free_flow_time=lambda v,t:v.eta
    a,b=vehicle('z','minor',2,10),vehicle('a','major',2,20)
    assert c._planning_order([b,a],0)==[a,b]
    a.vehicle_id,b.vehicle_id='a','z'
    # Relabel an independent episode, not identities of live requests.
    c.request_arrival_time={}
    assert c._planning_order([b,a],0)==[a,b]

def test_virtual_tree_levels_and_lane_precedence():
    vs=[vehicle(str(i),lane,i,i) for i,lane in enumerate(('A','B','C','A'))]
    assert conflict_levels(vs,{('A','C'):[1],('C','A'):[1]})==[0,0,1,2]

def test_guards_and_seeds():
    for method in ('FCFS-AIM','VP-DFST','PPO','MAPPO','SAC'):
        cfg=gap_config(method)
        assert not cfg['courtesy_enabled'] and not cfg['reciprocal_passby_enabled']
        assert all(cfg[k] for k in ('observed_occupancy_guard','swept_footprint_guard','preconflict_hold_guard','native_hold_handback_guard','replan_committed_crossing_pair','handback_dependency_lock'))
    assert not {c[2] for c in TRAIN_RL}&{c[2] for c in CASES}
    assert not {c[2] for c in TRAIN_RL+CASES}&(set(range(2001,2013))|set(range(8001,8305)))

@pytest.mark.parametrize('method',['VTL-Phase','FCFS-AIM','VP-DFST'])
def test_real_sumo_execution_and_no_hdv_commands(method):
    path=OUT/'f800_p0.1_s42'/method/'complete.json'
    if not path.exists():pytest.skip('Run registered SUMO integration case first')
    result=json.loads(path.read_text())
    assert result['collision_check_junctions'] and result['vehicle_manifest_identity']['passed']
    assert result['summary']['hdv_control_command_count']==0
    assert result['summary']['total_arrived']>0

def test_local_actor_has_no_two_hop_information_leak():
    import jax
    from src.baselines.rl_marl_baselines import Actor,empty_obs
    o=empty_obs();o['mask'][:3]=True;o['control'][:3]=True
    o['local'][:3,:3]=np.array([[1,1,0],[1,1,1],[0,1,1]])
    actor=Actor(local=True);params=actor.init(jax.random.PRNGKey(9),o)
    a=np.asarray(actor.apply(params,o)[0]);o['x'][2,:]=10
    b=np.asarray(actor.apply(params,o)[0]);np.testing.assert_array_equal(a[0],b[0])
    assert not np.allclose(a[1],b[1])

def test_squashed_logprob_formula():
    import jax.numpy as jnp
    from src.baselines.rl_marl_baselines import squash_logprob,gaussian_logprob
    u=jnp.array([[-2.,.3],[8.,-8.]])
    exact=gaussian_logprob(jnp.zeros_like(u),jnp.zeros_like(u),u)-jnp.log(1-jnp.tanh(u)**2).sum(-1)
    np.testing.assert_allclose(np.asarray(squash_logprob(jnp.zeros_like(u),jnp.zeros_like(u),u))[0],np.asarray(exact)[0],rtol=1e-5)
    assert np.isfinite(np.asarray(squash_logprob(u,u*0,u))).all()


def test_diagnostic_index_preserves_every_full_same_step_event(tmp_path):
    from scripts.stage9_benchmark import diagnostic_supervisor_class
    from src.training.supervisor import SupervisorConfig
    supervisor=diagnostic_supervisor_class()(tmp_path,SupervisorConfig())
    a=supervisor._record('first',12,'first message',{'large_context':[1,2,3]})
    b=supervisor._record('second',12,'second message',{'large_context':[4,5,6]})
    assert a.snapshot=={'large_context':[1,2,3]}
    assert b.snapshot=={'large_context':[4,5,6]}
    paths=[Path(e.snapshot['full_diagnosis_path']) for e in supervisor.failure_events]
    assert paths[0]!=paths[1] and all(p.exists() for p in paths)
    assert json.loads(paths[0].read_text())['failure']['snapshot']==a.snapshot
    assert json.loads(paths[1].read_text())['failure']['snapshot']==b.snapshot

@pytest.mark.parametrize('variant,valid',[('continuous',True),('changed_path',False),('missing_samples',False),('other_junction',True)])
def test_passage_requires_complete_matching_internal_path(monkeypatch,variant,valid):
    import scripts.stage9_metrics as metrics
    conn=NS(internal=[':82_1_0'],offsets=[0.],outgoing_edge='out',path_length=10.)
    geom=NS(connections={'A':conn,'B':conn},conflicts={('A','B'):[(2.,2.,False,.5,.5)],('B','A'):[(2.,2.,False,.5,.5)]})
    monkeypatch.setattr(metrics,'geometry',lambda:geom)
    rows=[dict(vehicle_id='u',lane_id=':82_1_0',edge_id=':82_1_0',lane_position=str(i*2.),distance_to_stop_line='',simulation_time=str(i*.2),speed='10') for i in range(5)]
    if variant=='changed_path':rows[2]['lane_id']=':82_2_0'
    if variant=='missing_samples':rows.pop(2)
    if variant=='other_junction':rows.insert(0,dict(rows[0],lane_id=':99_1_0',simulation_time='-2'))
    p=metrics.passages(rows,[('u','v','A','B',0)])[('u','A','B',0)]
    assert p['cleared']==valid
