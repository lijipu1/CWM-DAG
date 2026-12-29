import copy
import pytest
from scripts.wmrl_compare_reward_coverage import verify_protocols,verify_extension,verify_wait_resume,sha


def protocols():
    before=dict(steps=5000,source_sha256={'trainer':'fixed'},intervention_cache='old',
        intervention_cache_verification=dict(cases=2,rows=10,seeds=[1],cache_sha256='old'),
        training_denominators=dict(rows=30,population=[[2],[3],[4]]),domain_training_zero_mse=[[2],[3],[4]])
    after=copy.deepcopy(before);after.update(intervention_cache='new',
        intervention_cache_verification=dict(cases=4,rows=20,seeds=[1,2],cache_sha256='new'),
        training_denominators=dict(rows=40,population=[[2],[3],[8]]),domain_training_zero_mse=[[2],[3],[7]])
    return before,after


def test_reward_data_control_rejects_changed_budget_source_and_factual_population():
    before,after=protocols();assert len(verify_protocols(before,after))==4
    for field,value in [('steps',6000),('source_sha256',{'trainer':'changed'}),
        ('domain_training_zero_mse',[[5],[3],[7]]),('training_denominators',dict(rows=41,population=[[2],[3],[8]]))]:
        with pytest.raises(ValueError):verify_protocols(before,dict(after,**{field:value}))


def test_reward_cache_certificate_rejects_dropped_old_rows_and_wrong_cache():
    before,after=protocols()
    report=dict(status='complete',all_original_rows_byte_equal=True,all_input_hashes_verified=True,
        response_held_rows_excluded=True,all_fitting_outcomes_retained=True,
        source_compatibility=dict(feature_target_sampling_source_files_byte_equal=True,only_used_eligibility_guard_ast_equal=True))
    for side,protocol in [('old',before),('new',after)]:
        report.update({side+'_'+k:protocol['intervention_cache_verification'][k] for k in ('cases','rows','cache_sha256')})
    verify_extension(report,before,after['intervention_cache_verification'])
    for field,value in [('all_original_rows_byte_equal',False),('new_cache_sha256','different'),('response_held_rows_excluded',False)]:
        with pytest.raises(ValueError):verify_extension(dict(report,**{field:value}),before,after['intervention_cache_verification'])


def test_resource_resume_rejects_a_live_waiter_or_started_training(tmp_path,monkeypatch):
    output=tmp_path/'fit';source=tmp_path/'source';source.write_text('original')
    command=['python','complete_trainer','--steps','5000']
    previous=dict(status='waiting_for_memory',command=command,frozen_sha256={str(source):sha(source)})
    monkeypatch.setattr('scripts.wmrl_compare_reward_coverage.os.kill',lambda *args:None)
    with pytest.raises(ValueError,match='still alive'):verify_wait_resume(previous,command,output,123)
    def gone(*args):raise ProcessLookupError()
    monkeypatch.setattr('scripts.wmrl_compare_reward_coverage.os.kill',gone)
    verify_wait_resume(previous,command,output,123)
    output.mkdir()
    with pytest.raises(ValueError):verify_wait_resume(previous,command,output,123)


def test_resource_resume_keeps_exact_command_and_frozen_sources(tmp_path,monkeypatch):
    output=tmp_path/'fit';source=tmp_path/'source';source.write_text('original')
    command=['python','complete_trainer','--steps','5000']
    previous=dict(status='waiting_for_memory',command=command,frozen_sha256={str(source):sha(source)})
    def gone(*args):raise ProcessLookupError()
    monkeypatch.setattr('scripts.wmrl_compare_reward_coverage.os.kill',gone)
    for bad in (dict(previous,status='running'),dict(previous,command=command[:-1]+['1000'])):
        with pytest.raises(ValueError):verify_wait_resume(bad,command,output,123)
    source.write_text('changed')
    with pytest.raises(ValueError,match='inputs changed'):verify_wait_resume(previous,command,output,123)
