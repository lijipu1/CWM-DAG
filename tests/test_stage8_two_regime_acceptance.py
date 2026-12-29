"""Two-regime contracts, independent of official acceptance outcomes."""
from dataclasses import replace
import importlib.util
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import pytest
from test_stage7_nrce_acceptance import envelope
from test_reciprocal_passby import packed, scene


def configured():
    c,order,vehicles=envelope()
    c.gap_config=replace(c.gap_config,nrce_two_regime=True)
    c._committed=lambda v:False
    c._handback_allowed=lambda *a:True
    c._icv_share=1.
    return c,order,vehicles


@pytest.mark.parametrize('lane',['-23_3','-66_3'])
def test_hold_geometry_never_released(lane):
    c,order,vehicles=configured();v=order[0]
    c.geometry.approach_holds={lane:4.1}
    v=replace(v,connection=replace(v.connection,from_lane=lane),distance=12.)
    assert not c._nrce_can_release(v,vehicles,0.)


@pytest.mark.parametrize('distance',[22.01,66.,146.])
def test_far_upstream_keeps_cohort(distance):
    c,order,vehicles=configured()
    assert not c._nrce_can_release(replace(order[0],distance=distance),vehicles,0.)


@pytest.mark.parametrize('kind',['HDV','NATIVE_ICV'])
def test_exogenous_blocker_required(kind):
    c,order,vehicles=configured();u,v=order
    c.admission_proxy_entry[u.vehicle_id]=5.
    plan=SimpleNamespace(entry_time=8.)
    assert not c._nrce_release_trigger(u,plan,{v.vehicle_id},vehicles)
    vehicles[v.vehicle_id]=replace(v,vehicle_type=kind)
    assert c._nrce_release_trigger(u,plan,{v.vehicle_id},vehicles)


def test_stop_trap_and_loss_are_online_triggers():
    c,order,vehicles=configured();u=replace(order[0],distance=12.,speed=0.)
    c.admission_proxy_entry[u.vehicle_id]=100.;c._icv_share=.7
    plan=SimpleNamespace(entry_time=10.)
    assert not c._nrce_release_trigger(u,plan,set(),vehicles)
    c.state_by_vehicle[u.vehicle_id]=SimpleNamespace(waiting_time=.8)
    assert c._nrce_release_trigger(u,plan,set(),vehicles)
    c.state_by_vehicle.clear();c.online_time_loss_s[u.vehicle_id]=1.2
    assert c._nrce_release_trigger(u,plan,set(),vehicles)


def test_deadline_rejects_transferred_delay():
    c,order,vehicles=configured();u=order[0];k=u.vehicle_id
    c.admission_proxy_entry[k]=5.
    current={k:(SimpleNamespace(entry_time=6.),)}
    assert c._nrce_deadlines_preserved({k:(SimpleNamespace(entry_time=6.5),)},current,vehicles)
    assert not c._nrce_deadlines_preserved({k:(SimpleNamespace(entry_time=6.51),)},current,vehicles)
    assert c._nrce_deadlines_preserved(current,current,vehicles)


def test_disabled_stage7_exact_plan_and_audit_parity(tmp_path):
    p=tmp_path/'stage7.py'
    p.write_bytes(subprocess.check_output(['git','show','4b15d24:src/control/conflict_gap_controller.py']))
    spec=importlib.util.spec_from_file_location('stage8_parity_reference',p)
    old=importlib.util.module_from_spec(spec);sys.modules[spec.name]=old;spec.loader.exec_module(old)
    for enabled in (False,True):
        for gap in (0.,.3,1.8,3.,5.):
            c,order,vehicles=scene(enabled,gap=gap)
            baseline=object.__new__(old.ConflictGapController);baseline.__dict__.update(c.__dict__)
            baseline.gap_config=old.ConflictGapConfig(**c._config_audit())
            assert c._config_audit()==baseline._config_audit()
            assert packed(c._plan_pass(order,vehicles,0.))==packed(baseline._plan_pass(order,vehicles,0.))


def test_absolute_safety_precedes_any_efficiency_score():
    from scripts.stage8_operator_evolution import selection_key
    safe=dict(absolute_safety_qualified=True,design_flow_pass_cases=0,no_regression_pass_cases=0,
        active_rolling_all_high_pen=False,max_unjustified_tl_regression_s=100.,icv_over_2s_count=100,
        icv_tl_mean_delta_s=10.,rolling_passby_rate=0.)
    unsafe=dict(safe,absolute_safety_qualified=False,design_flow_pass_cases=4,no_regression_pass_cases=10,
        active_rolling_all_high_pen=True,max_unjustified_tl_regression_s=0.,icv_over_2s_count=0,
        icv_tl_mean_delta_s=-100.,rolling_passby_rate=1.)
    assert selection_key(safe)<selection_key(unsafe)


def test_official_claim_is_atomic_and_blind_rejected(tmp_path,monkeypatch):
    import json
    from scripts import stage8_official_validation as official
    monkeypatch.setattr(official,'OUT',tmp_path)
    monkeypatch.setattr(official,'JOURNAL',tmp_path/'journal.json')
    monkeypatch.setattr(official,'prerequisites',lambda:dict(frozen_sha256='test'))
    official.JOURNAL.write_text(json.dumps(dict(frozen_sha256='test')))
    official.claim_official_case((1400,.1,42),official.ARMS[6])
    with pytest.raises(FileExistsError):official.claim_official_case((1400,.1,42),official.ARMS[6])
    with pytest.raises(ValueError):official.claim_official_case((1400,.1,2001),official.ARMS[6])


def test_nearline_still_retains_commitment_and_obligation_locks():
    c,order,v=configured();u,w=order;w=replace(w,distance=12.)
    assert c._nrce_can_release(w,v,0.)
    c.reciprocal_pairs={(u.vehicle_id,w.vehicle_id)}
    assert not c._nrce_can_release(w,v,0.)
    c.reciprocal_pairs=set();c._committed=lambda _:True
    assert not c._nrce_can_release(w,v,0.)


def test_two_regime_config_requires_nrce_and_positive_bounds():
    from src.control.conflict_gap_controller import ConflictGapConfig
    with pytest.raises(ValueError):ConflictGapConfig.from_mapping(dict(nrce_two_regime=True))
    with pytest.raises(ValueError):ConflictGapConfig.from_mapping(dict(nrce_two_regime=True,nrce_enabled=True,nrce_budget_s=.8,nrce_max_release_distance_m=-1))
