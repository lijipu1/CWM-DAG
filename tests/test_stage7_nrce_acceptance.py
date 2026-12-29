"""Online envelope contracts; simulation acceptance is reported separately."""
from dataclasses import replace
import inspect
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest
from src.control.conflict_gap_controller import ConflictGapConfig, ConflictGapController
from src.control import reciprocal_passby as rp
from test_reciprocal_passby import scene, packed


def envelope():
    c,order,vehicles=scene()
    c.gap_config=replace(c.gap_config,nrce_enabled=True,nrce_budget_s=.8)
    for name in ('online_time_loss_s','initial_proxy_gap_s','admission_proxy_entry',
                 'admission_ncf_deadline','_nrce_observation'):
        setattr(c,name,{})
    return c,order,vehicles


def test_default_config_exact_stage6_audit():
    import importlib.util
    import sys
    import tempfile
    root=Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory(dir=root/'.runtime_tmp') as d:
        path=Path(d)/'old.py'
        path.write_bytes(subprocess.check_output(['git','show','1e2b3bf:src/control/conflict_gap_controller.py']))
        spec=importlib.util.spec_from_file_location('stage7_reference',path)
        old=importlib.util.module_from_spec(spec);sys.modules[spec.name]=old;spec.loader.exec_module(old)
        for enabled in (False,True):
            c,order,vehicles=scene(enabled)
            reference=object.__new__(old.ConflictGapController)
            reference.__dict__.update(c.__dict__)
            reference.gap_config=old.ConflictGapConfig(**c._config_audit())
            assert c._config_audit()==reference._config_audit()
            assert packed(c._plan_pass(order,vehicles,0.))==packed(reference._plan_pass(order,vehicles,0.))


def test_anchor_does_not_follow_slowing_or_refreshed_ncf():
    c,order,v=envelope();vid=order[0].vehicle_id
    c.ncf_deadline[vid]=8.
    c._nrce_observe(v,0.);ref=c._nrce_reference(vid)
    c.ncf_deadline[vid]=30.
    v={k:replace(x,speed=0.) for k,x in v.items()}
    c._nrce_observe(v,.2);c._nrce_observe(v,1.2)
    assert c._nrce_reference(vid)==ref
    assert c.admission_ncf_deadline[vid]==8.
    assert c.online_time_loss_s[vid]>1.
    loss=c.online_time_loss_s.copy();c._nrce_observe(v,1.2)
    assert loss==c.online_time_loss_s
    with pytest.raises(ValueError):c._nrce_observe(v,1.)


def test_release_retains_all_commitment_and_handback_locks():
    c,order,v=envelope();u,w=order
    c._committed=lambda vehicle:False
    c._handback_allowed=lambda *args:True
    assert c._nrce_can_release(w,v,0.)
    c.reciprocal_pairs={(u.vehicle_id,w.vehicle_id)}
    assert not c._nrce_can_release(w,v,0.)
    c.reciprocal_pairs=set();c.promotions={u.vehicle_id:frozenset({w.vehicle_id})}
    assert not c._nrce_can_release(w,v,0.)
    c.promotions={};c.certified.add(w.vehicle_id)
    assert not c._nrce_can_release(w,v,0.)
    c.certified.clear();c._handback_allowed=lambda *args:False
    assert not c._nrce_can_release(w,v,0.)
    assert not c._nrce_can_release(replace(w,inside=True),v,0.)
    assert not c._nrce_can_release(replace(w,vehicle_type='HDV'),v,0.)


def test_icv_waiters_are_protected_only_when_enabled():
    c,order,v=envelope()
    v={k:replace(x,s=-2.,distance=2.,speed=0.) for k,x in v.items()}
    assert not c._waiters(v)
    c.gap_config=replace(c.gap_config,cliff_include_icv_waiters=True)
    assert {w.vehicle_id for w in c._waiters(v)}==set(v)


def test_upstream_waiter_departure_is_physically_reachable():
    c,order,v=envelope()
    c.gap_config=replace(c.gap_config,nrce_upstream_cliff_guard=True)
    waiter=order[0]
    assert waiter in c._waiters(v)
    departure,_=c._waiter_departure(waiter,{waiter.vehicle_id:waiter},0.,{}, {})
    assert departure==c._free_flow_time(waiter,0.) and departure>0.


def test_readmission_requires_feasible_free_slot_and_both_certificates():
    from src.control.conflict_gap_controller import _Plan
    plan=_Plan(5.,8.,0.,2.3,13.89,5.,8.,True)
    check=ConflictGapController._nrce_free_slot
    assert check((plan,set(),True,True))
    for cert,hard in ((False,True),(True,False),(False,False)):
        assert not check((plan,set(),cert,hard))
    assert not check((replace(plan,entry_time=5.1),set(),True,True))
    assert not check((replace(plan,feasible=False),set(),True,True))


def test_readmitted_vehicle_gets_native_reference_for_all_safety_checks(monkeypatch):
    c,order,vehicles=scene(parallel=True)
    c.gap_config=replace(c.gap_config,nrce_enabled=True,nrce_budget_s=1.2,
                        nrce_readmit_free_slot=True,reversible_handback=True)
    trial=c._plan_pass(order,vehicles,0.)
    u,v=order
    assert c._nrce_free_slot(trial[v.vehicle_id])
    vehicles[v.vehicle_id]=replace(v,vehicle_type='NATIVE_ICV')
    c.deferred={v.vehicle_id};c.deferred_time={v.vehicle_id:-10.}
    c.readmit_checked={};c.readmit_time={};c.reciprocal_pairs=set()
    c.managed_ids={u.vehicle_id}
    c.native_proxy_entry[v.vehicle_id]=trial[v.vehicle_id][0].entry_time
    monkeypatch.setattr(c,'_planning_order',lambda expanded,now:list(expanded))
    monkeypatch.setattr(c,'_plan_pass',lambda *args:trial)
    current={u.vehicle_id:trial[u.vehicle_id]}
    result=c._try_readmission([u],[u],current,current,vehicles,0.)
    assert result is not None and v.vehicle_id not in c.deferred


def test_new_pair_not_rejected_as_duplicate(monkeypatch):
    c,order,vehicles=scene(gap=1.9);base=c._plan_pass(order,vehicles,0.)
    c.gap_config=replace(c.gap_config,reciprocal_upstream_precommit=True)
    monkeypatch.setattr(rp,'rejection',lambda *a,**kw:None)
    original=c._priority_planner_copy
    def copy():
        p=original();p._plan_pass=lambda *a,**kw:base;return p
    monkeypatch.setattr(c,'_priority_planner_copy',copy)
    rp.choose(c,order,base,base,vehicles,0.)
    assert c.reciprocal_stats['skipped_noop_candidate']==0
    # The default Stage 6 test verifies both proposals are skipped when disabled.


def test_online_envelope_has_no_offline_input_access():
    for method in ('_nrce_observe','_nrce_reference','_nrce_obligated','_nrce_can_release'):
        source=inspect.getsource(getattr(ConflictGapController,method))
        assert not any(word in source for word in ('open(', 'read_text', 'read_bytes', 'native_baseline', 'paired_vehicle_deltas'))


def test_training_runner_rejects_validation_and_blind_seeds(tmp_path):
    from scripts.stage7_train_benchmark import run_pair
    for seed in (42,73,2001,2012,8001,8102,8203,8304,1069):
        with pytest.raises(ValueError,match='Training-only'):
            run_pair(tmp_path,1200,seed,'G1_NRCE_CPDAG',penetration=.6)


def test_invalid_envelope_budget_is_rejected():
    for budget in (None,0.,-1.,2.1,float('nan')):
        with pytest.raises(ValueError):
            ConflictGapConfig.from_mapping(dict(nrce_enabled=True,nrce_budget_s=budget))


def test_operator_selection_prioritizes_each_requested_gate_level():
    from scripts.stage7_operator_evolution import selection_key
    base=dict(no_regression_pass_cases=4,stage_acceptance_pass_cases=3,six_safety_pass_cases=8,
        max_unjustified_tl_regression_s=10.,icv_over_2s_count=5,icv_tl_mean_delta_s=-1.,rolling_passby_rate=.2)
    for field in ('no_regression_pass_cases','stage_acceptance_pass_cases','six_safety_pass_cases'):
        improved=dict(base);improved[field]+=1;improved['max_unjustified_tl_regression_s']=1000.
        assert selection_key(improved)<selection_key(base)


def test_official_claim_is_atomic_and_never_retried(tmp_path,monkeypatch):
    from scripts import stage7_official_validation as official
    permit=dict(frozen_sha256='frozen',dev_ablation_sha256='ablation',dev_matrix_sha256='matrix')
    monkeypatch.setattr(official,'prerequisites',lambda:permit)
    monkeypatch.setattr(official,'OUT',tmp_path)
    monkeypatch.setattr(official,'JOURNAL',tmp_path/'journal.json')
    official.JOURNAL.write_text(json.dumps(permit))
    official.claim_official_case((800,.1,42))
    with pytest.raises(FileExistsError):official.claim_official_case((800,.1,42))
    assert len(list((tmp_path/'claims').glob('*.json')))==1


def test_official_entry_rejects_blind_seeds_before_any_file_access(monkeypatch):
    from scripts import stage7_official_validation as official
    monkeypatch.setattr(official,'prerequisites',lambda:pytest.fail('Forbidden seed reached prerequisites'))
    for seed in (2001,2012,8001,8102,8203,8304,1069,1001):
        with pytest.raises(ValueError):official.claim_official_case((1200,.6,seed))


def test_passive_replay_immediately_excludes_deferred_slots_and_restores_controller(monkeypatch):
    from scripts.stage7_gpu_finetune import Collector,legacy
    c=SimpleNamespace(managed_ids={'controlled','handed_back'},deferred={'handed_back'})
    original=c.managed_ids;seen=[]
    def observe(self,controller,vehicles,now):
        seen.append(controller.managed_ids.copy())
        raise RuntimeError('Observer failure fixture')
    monkeypatch.setattr(legacy.DiscreteCollector,'observe',observe)
    with pytest.raises(RuntimeError):object.__new__(Collector).observe(c,{},0.)
    assert seen==[{'controlled'}] and c.managed_ids is original
