import copy
import numpy as np
import pytest
from scripts.wmrl_compare_noncooperative_graph import GRAPH_FILES,MARKER,verify_protocols,verify_parent


def test_graph_control_rejects_trainer_sampling_or_data_changes():
    files={n:'old' for n in GRAPH_FILES}|{'scripts/wmrl_adapt_action_dynamics.py':'frozen'}
    before=dict(parent_sha256='v11',code_sha256=files,steps=4000,sources={'old':'old','new':'expanded'},response_batch=8)
    after=dict(before,parent_sha256='v12',code_sha256={n:'new' if n in GRAPH_FILES else h for n,h in files.items()})
    assert verify_protocols(before,after)==['code_sha256','parent_sha256']
    for key,value in [('steps',5000),('sources',{'old':'old','new':'different'}),('response_batch',2)]:
        with pytest.raises(ValueError,match='Uncontrolled'):verify_protocols(before,dict(after,**{key:value}))
    wrong=copy.deepcopy(after);wrong['code_sha256']['scripts/wmrl_adapt_action_dynamics.py']='modified'
    with pytest.raises(ValueError,match='Only'):verify_protocols(before,wrong)


def test_graph_control_rejects_changed_parent_weights_or_normalization():
    before=dict(policy_kind='entity_graph_recorded_clock_rssm_v11',params={'network':np.ones(3,np.float32)},
        mean=np.zeros(2,np.float32),scale=np.ones(2,np.float32),modulator={})
    after=copy.deepcopy(before);after.update(policy_kind='entity_graph_noncooperative_obstacle_rssm_v12',joint_qualified=False)
    after['params'][MARKER]=np.asarray(1.,np.float32);verify_parent(before,after)
    wrong=copy.deepcopy(after);wrong['params']['network'][0]+=1
    with pytest.raises(ValueError,match='network'):verify_parent(before,wrong)
    wrong=copy.deepcopy(after);wrong['scale'][0]*=2
    with pytest.raises(ValueError,match='normalization'):verify_parent(before,wrong)
