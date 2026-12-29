import hashlib,json
import numpy as np
import pytest
from src.wmrl import path_progress as P,path_progress_data as D
from scripts.wmrl_path_progress_contract import verify_protocols
from tests.test_wmrl_path_progress import example


def test_cached_intervention_recovers_full_origin_and_rejects_mismatched_history(tmp_path):
    raw,mask,vid=example();source=tmp_path/'source';runtime=source/'controlled/runtime';runtime.mkdir(parents=True)
    np.savez(runtime/'rl_transitions.npz',tokens=raw,mask=mask,vid=vid,time=np.arange(len(raw))*.4)
    start=5;length=2;history=2
    window={k:v[start:start+length] for k,v in [('x',raw),('mask',mask),('vid',vid)]}
    window.update({'history_'+k:v[start-history:start] for k,v in [('x',raw),('mask',mask),('vid',vid)]})
    path=tmp_path/'0000.npz';np.savez(path,**window)
    (tmp_path/'manifest.json').write_text(json.dumps([dict(path=path.name,source=str(source),start=start,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest())]))
    result=D.supplement(path,window);full=P.trajectory(raw,mask,vid)
    np.testing.assert_array_equal(result['progress'],full[start:start+length])
    np.testing.assert_array_equal(result['history_progress'],full[start-history:start])
    assert np.all(result['progress'][...,1]) and not P.initialize(raw[start],mask[start])[...,1].any()
    wrong=dict(window,history_x=window['history_x']+1)
    with pytest.raises(ValueError,match='History differs'):D.supplement(path,wrong)


def test_progress_control_refuses_changed_objective_budget_or_selector():
    old=dict(parent_sha256='old',code_sha256={},steps=4000,loss='all',selection='original')
    new=dict(old,parent_sha256='new',code_sha256={'new':'source'},
        path_progress_schema='signed_observed_prefix_two_substeps_v1',path_progress_inputs='causal')
    verify_protocols(old,new)
    for key,value in [('steps',2000),('loss','subset'),('selection','final')]:
        with pytest.raises(ValueError):verify_protocols(old,dict(new,**{key:value}))
