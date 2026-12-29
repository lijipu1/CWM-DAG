import json
import numpy as np
import pytest
from src.wmrl import fork_credit as F


def test_retained_branch_evidence_survives_disposable_state_cleanup(tmp_path):
    import hashlib,shutil
    from pathlib import Path
    from src.evaluation.counterfactual_worker import retain_policy_replay
    state=tmp_path/'group/state';out=state/'branch_outputs/0';runtime=out/'runtime';runtime.mkdir(parents=True)
    for name in ('rl_transitions.npz','rl_vehicle_ids.json','rl_contract.json'):
        (runtime/name).write_bytes(('evidence '+name).encode())
    (out/'tripinfo.xml').write_text('<tripinfos/>')
    result=retain_policy_replay(state,out,'../untrusted/name',250.)
    destination=Path(result['path'])
    assert destination.parent==tmp_path/'group/branch_replays/250.0'
    for name,digest in result['sha256'].items():
        assert hashlib.sha256((destination/name).read_bytes()).hexdigest()==digest
    with pytest.raises(FileExistsError):retain_policy_replay(state,out,'../untrusted/name',250.)
    shutil.rmtree(state)
    assert len(list(destination.iterdir()))==4


def test_full_anchor_prefix_includes_pre_burnin_history_and_ignores_future(tmp_path):
    runtime=tmp_path/'pair/controlled/runtime';runtime.mkdir(parents=True)
    (tmp_path/'done.json').write_text(json.dumps(dict(pair=str(tmp_path/'pair'))))
    (runtime/'rl_vehicle_ids.json').write_text(json.dumps(['v']))
    raw=np.zeros((22,F.N,F.F),np.float32);raw[:,0,0]=1;raw[:,0,12]=1;raw[:,0,15]=1
    mask=np.zeros((22,F.N),bool);mask[:,0]=True;ids=np.full(mask.shape,-1,np.int32);ids[:,0]=0
    times=np.arange(22)*.4;case=dict(source=str(tmp_path/'forks.jsonl'))
    frames=[dict(time=times[i],x=raw[i].tolist(),mask=mask[i].tolist(),ctrl=mask[i].tolist(),ids=['v']) for i in range(2,19)]
    def write():np.savez(runtime/'rl_transitions.npz',tokens=raw,mask=mask,controllable=mask,vid=ids,time=times)
    write();actual=F.anchor_prefix(case,frames,.4,'signed')
    assert actual.shape==(17,F.N,259)
    assert actual[0,0,90]==pytest.approx(.08) # Full observed elapsed time, not a burn-in reset.
    raw[19:]=100;write()
    np.testing.assert_array_equal(actual,F.anchor_prefix(case,frames,.4,'signed'))
    frames[-1]['x'][0][15]=2
    with pytest.raises(ValueError,match='observation differs'):F.anchor_prefix(case,frames,.4,'signed')


def test_role_pareto_gate_vetoes_hdv_harm_even_when_total_improves(tmp_path):
    folder=tmp_path/'case';folder.mkdir()
    row=dict(case_id='case',accepted=True,all_vehicles_accounted=True,all_completed=True,collisions=[],
        full_episode=dict(time_loss_effect=-2,maximum_time_loss_effect=1,maximum_waiting_effect=0),
        icv=dict(time_loss_effect=-3),hdv=dict(time_loss_effect=1))
    report=dict(teacher_continuation_matches_full_original=True,
        validation={k:True for k in ('teacher_replays_equal','main_tripinfo_equal','complete_vehicle_outcomes','action_observation_aligned')},results=[row])
    (folder/'completion_report.json').write_text(json.dumps(report))
    old,_=F.full_episode_weights({'case':1},tmp_path)
    strict,audit=F.full_episode_weights({'case':1},[tmp_path],require_role_nonworsening=True)
    assert old['case']==1 and strict['case']==0 and audit['require_role_nonworsening']


def test_counterfactual_forecast_trace_retains_arrivals_without_outcome_features():
    from src.evaluation.counterfactual_worker import forecast_frames
    rows=[]
    for i in range(25):
        x=np.zeros((3,30),np.float32);mask=np.array([True,i>=5,False]);ids=['v','new'] if i>=5 else ['v']
        rows.append((round(250+i*.4,1),x,mask,ids,np.zeros(3,np.int32),np.zeros((3,3)),None,mask,np.zeros(3,np.int32)))
    frames=forecast_frames(rows,250)
    assert len(frames)==21 and frames[-1]['time']==258
    assert frames[0]['ids']==['v'] and frames[5]['ids']==['v','new']
    assert set(frames[0])=={'time','x','mask','ids','mv','ctrl','action','lane'}


def test_canonical_anchor_uses_replay_registry_and_rejects_same_movement_lane_alias(tmp_path):
    from src.wmrl import graph as G
    graph=G.geometry_contract();names=graph['lane_names'];movement=next(m for m in range(12) if (graph['lane_movements']==m).sum()>1)
    a,b=np.flatnonzero(graph['lane_movements']==movement)[:2]
    registry={names[b]:0,names[a]:1}
    runtime=tmp_path/'pair/controlled/runtime';runtime.mkdir(parents=True)
    (tmp_path/'done.json').write_text(json.dumps(dict(pair=str(tmp_path/'pair'))))
    (runtime/'rl_contract.json').write_text(json.dumps(dict(lane_ids=registry)))
    (runtime/'rl_vehicle_ids.json').write_text(json.dumps(['v']))
    raw=np.zeros((17,F.N,F.F),np.float32);raw[:,0,movement]=1;raw[:,0,12]=1
    mask=np.zeros((17,F.N),bool);mask[:,0]=True;ids=np.full(mask.shape,-1,np.int32);ids[:,0]=0
    lane=np.full(mask.shape,-1,np.int32);lane[:,0]=1;times=np.arange(17)*.4
    actions=np.zeros((17,F.N,3),np.float32)
    np.savez(runtime/'rl_transitions.npz',time=times,tokens=raw,vid=ids,mask=mask,controllable=mask,lane=lane)
    frames=[dict(time=times[i],x=raw[i].tolist(),mask=mask[i].tolist(),ctrl=mask[i].tolist(),
                 ids=['v'],lane=lane[i].tolist(),action=actions[i].tolist()) for i in range(17)]
    requested=actions[-1].copy();requested[0,0]=.5
    case=dict(source=str(tmp_path/'forks.jsonl'),slot=0,
        card=dict(case_id='case',seed=1001,verified_window_win=True,intervention_s=.4),
        contract=dict(execution_schema='cgc_bilateral_v2',bilateral=True,interval_s=.4),
        branch=dict(executed_first_action=requested.tolist()),
        record=dict(policy_context=frames[:16],observation=frames[-1],
                    branches=[dict(option='teacher',executed_first_action=actions[-1].tolist())]))
    actual=F.anchor_sequences([case],{'case':1},.4,causal_history='signed',canonical_lanes=True)[0]['sequence']
    np.testing.assert_array_equal(actual['lane'][:,0],a)
    assert actual['reward_history'].shape==(17,F.N,259) and 'lane_ids' not in case['contract']
    frames[-1]['lane'][0]=0  # Same movement, different physical lane.
    with pytest.raises(ValueError,match='lane identity differs'):
        F.anchor_sequences([case],{'case':1},.4,canonical_lanes=True)
