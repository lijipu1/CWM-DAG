"""Counterfactual replay must retain unfinished outcomes and causal prefixes."""
import json
import numpy as np
import pytest
from scripts.wmrl_build_intervention_replay import completion_prefix,join_runtime
from scripts.wmrl_repair_fork_from_origin import verify_prefix
from src.wmrl.arrivals import physical_lanes


def write_runtime(path,times,ids=('a','b'),lane_names=None):
    path.mkdir(parents=True)
    t=len(times);mask=np.ones((t,2),bool)
    data=dict(time=np.array(times,np.float32),tokens=np.zeros((t,2,30),np.float32),mask=mask,
        vid=np.tile(np.arange(2),(t,1)),movement=np.zeros((t,2),np.int32),
        action=np.zeros((t,2,3),np.float32),action_mean=np.zeros((t,2,3),np.float32),
        controllable=mask.copy(),lane=np.zeros((t,2),np.int32))
    np.savez(path/'rl_transitions.npz',**data)
    (path/'rl_vehicle_ids.json').write_text(json.dumps(ids))
    contract=dict(schema='entity_replay_v2',execution_schema='cgc_bilateral_v2',interval_s=.4,
        bilateral=True,delay_max_s=2.4,rush_max_s=.8,geometry_sha256='test',
        lane_ids={physical_lanes()[0]:0} if lane_names is None else lane_names)
    (path/'rl_contract.json').write_text(json.dumps(contract))
    return data


def test_only_post_completion_empty_clock_is_trimmed(tmp_path):
    path=tmp_path/'tripinfo.xml';path.write_text('<tripinfos><tripinfo id="a" arrival="1.0"/></tripinfos>')
    data=dict(time=np.arange(5,dtype=np.float32)*.4,mask=np.array([[1],[0],[1],[0],[0]],bool))
    out,audit=completion_prefix(data,path,[])
    assert out['time'].tolist()==pytest.approx([0,.4,.8])
    assert out['mask'][1,0]==0 # Genuine empty frame before final arrival remains.
    assert audit['trimmed_empty_frames']==2
    out,audit=completion_prefix(data,path,['b'])
    assert len(out['time'])==5 and not audit['all_demand_completed']
    path.write_text('<tripinfos><tripinfo id="a" arrival="-1"/></tripinfos>')
    assert len(completion_prefix(data,path,[])[0]['time'])==5
    path.write_text('<tripinfos><tripinfo id="a" arrival="0.4"/></tripinfos>')
    with pytest.raises(ValueError,match='Nonempty'):completion_prefix(data,path,[])


def test_join_uses_real_prefix_and_actual_suffix_and_remaps_lanes(tmp_path):
    teacher=tmp_path/'teacher';branch=tmp_path/'branch'
    old=write_runtime(teacher,[0,.4,.8,1.2]);new=write_runtime(branch,[.8,1.2])
    new['action'][0,0,1]=-.6;new['tokens'][1,0,15]=.25
    lanes=physical_lanes();new['lane'][:]=1
    contract=json.loads((branch/'rl_contract.json').read_text());contract['lane_ids']={lanes[1]:0,lanes[0]:1}
    (branch/'rl_contract.json').write_text(json.dumps(contract))
    np.savez(branch/'rl_transitions.npz',**new)
    (branch/'tripinfo.xml').write_text('<tripinfos><tripinfo id="a" arrival="-1"/></tripinfos>')
    joined,_,_,audit=join_runtime(teacher,branch,.8,['a'])
    assert joined['tokens'][-1,0,15]==.25 and joined['action'][2,0,1]==np.float32(-.6)
    assert np.all(joined['lane']==0) and audit['prefix_frames']==2
    old['tokens'][3]=999;np.savez(teacher/'rl_transitions.npz',**old)
    second=join_runtime(teacher,branch,.8,['a'])[0]
    for k in joined:np.testing.assert_array_equal(joined[k],second[k])


def test_origin_verification_checks_all_pre_action_frames(tmp_path):
    original=tmp_path/'original';branch=tmp_path/'branch'
    old=write_runtime(original,[0,.4,.8,1.2]);new=write_runtime(branch,[0,.4,.8,1.2])
    new['action'][2,0,1]=-.6;new['tokens'][3]=999
    np.savez(branch/'rl_transitions.npz',**new)
    assert verify_prefix(original,branch,.8)==2
    with pytest.raises(AssertionError):verify_prefix(original,branch,.8,True)
    new['tokens'][0,0,15]=.1;np.savez(branch/'rl_transitions.npz',**new)
    with pytest.raises(AssertionError):verify_prefix(original,branch,.8)


def test_sustained_request_cannot_be_relabelled_as_one_action_anchor():
    from src.wmrl.fork_credit import anchor_sequences
    case=dict(card=dict(case_id='held',seed=1001,verified_window_win=True,intervention_s=2.4),
        record={},contract=dict(execution_schema='cgc_bilateral_v2',bilateral=True,interval_s=.4))
    with pytest.raises(ValueError,match='multi-decision'):
        anchor_sequences([case],{'held':1.},.4)
    assert anchor_sequences([case],{'held':0.},.4)==[]


def test_equal_restart_repetitions_do_not_excuse_a_wrong_teacher_future():
    import copy
    from src.wmrl.action_response import verify_teacher_forecast
    replay=dict(time=np.arange(21)*.4,tokens=np.zeros((21,2,30),np.float32),mask=np.ones((21,2),bool),
        controllable=np.ones((21,2),bool),lane=np.zeros((21,2),np.int32),action=np.zeros((21,2,3),np.float32),vid=np.tile([0,1],(21,1)))
    frames=[dict(time=float(replay['time'][i]),ids=['a','b'],**{k:replay[v][i].tolist() for k,v in
        [('x','tokens'),('mask','mask'),('ctrl','controllable'),('lane','lane'),('action','action')]}) for i in range(21)]
    record=dict(branches=[dict(option='teacher',policy_forecast_trace=frames)])
    verify_teacher_forecast(record,replay,['a','b'])
    wrong=copy.deepcopy(record);wrong['branches'][0]['policy_forecast_trace'][5]['x'][0][15]=.01
    with pytest.raises(ValueError,match='Teacher forecast diverges'):
        verify_teacher_forecast(wrong,replay,['a','b'])
