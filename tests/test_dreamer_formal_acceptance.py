"""Failure injection for readiness, full coverage, provenance and blind reuse."""
import copy
import json
from pathlib import Path
import pytest
from src.wmrl import dreamer_acceptance as A


ROOT=Path(__file__).resolve().parents[1]


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


@pytest.fixture
def protocol():
    return A.read(ROOT/'configs/wmrl/dreamer_final_acceptance_protocol.json')


def test_full_matrix_split_and_dimensions_cannot_be_shrunk(protocol):
    dev,blind=A.jobs(protocol,'development'),A.jobs(protocol,'blind')
    assert len(dev)==len(blind)==288
    assert not {x['seed'] for x in dev}&{x['seed'] for x in blind}
    assert len({A.key(x) for x in dev})==288
    changed=copy.deepcopy(protocol);changed['flows']=[800];changed['expected_cases_per_mode_per_split']=72
    with pytest.raises(ValueError,match='preregistered'):A.jobs(changed,'development')
    changed=copy.deepcopy(protocol);changed['blind_seeds']=protocol['development_seeds']
    with pytest.raises(ValueError):A.jobs(changed,'blind')


def test_incomplete_training_flag_cannot_start_formal_matrix(tmp_path):
    write(tmp_path/'protocol.json',{})
    write(tmp_path/'status.json',dict(status='budget_complete',curriculum_mastered=False,stage=0))
    with pytest.raises(ValueError,match='six difficulty stages'):
        A.candidate_snapshot(tmp_path,tmp_path)


def test_blind_claim_is_idempotent_only_for_identical_candidate_and_output(tmp_path):
    ledger=tmp_path/'blind.json';out=tmp_path/'run'
    A.claim_blind(ledger,out,'candidate-a')
    before=ledger.read_bytes()
    A.claim_blind(ledger,out,'candidate-a')
    assert ledger.read_bytes()==before
    for destination,fp in [(out,'candidate-b'),(tmp_path/'rerun','candidate-a')]:
        with pytest.raises(ValueError,match='already reserved'):A.claim_blind(ledger,destination,fp)
    assert ledger.read_bytes()==before


@pytest.mark.parametrize('change',[{'split':'blind'},{'candidate_fingerprint':'other'},
    {'coverage_complete':False},{'formal_acceptance_passed':False}])
def test_blind_requires_same_candidate_complete_passing_development(change):
    good=dict(split='development',candidate_fingerprint='fixed',coverage_complete=True,
              formal_acceptance_passed=True)
    A.validate_development(good,'fixed')
    with pytest.raises(ValueError):A.validate_development(dict(good,**change),'fixed')


def test_frozen_evidence_or_manifest_mutation_is_detected(tmp_path):
    file=tmp_path/'model';file.write_bytes(b'frozen')
    snapshot=dict(files={str(file):A.digest(file)})
    snapshot['fingerprint']=A.fingerprint(snapshot);A.verify_files(snapshot)
    altered=dict(snapshot,checkpoint='other')
    with pytest.raises(ValueError,match='fingerprint'):A.verify_files(altered)
    file.write_bytes(b'changed')
    with pytest.raises(ValueError,match='Frozen'):A.verify_files(snapshot)


def make_records(protocol):
    records=[]
    for job in A.jobs(protocol,'development'):
        comparison=dict(pair_contract=dict(target_vehicles_per_hour=job['flow'],
            target_icv_penetration=job['penetration'],seed=job['seed']))
        actor=dict(comparison=comparison,complete_pair=True,
            versus_zero=dict(icv_time_loss_change=-.2,fleet_time_loss_change=-.1))
        records.append(dict(job,completed=True,zero={'comparison':comparison},
            actors={m:copy.deepcopy(actor) for m in protocol['evaluation_modes']}))
    return records


def test_missing_case_failure_or_one_mode_cannot_be_accepted_even_if_aggregator_passes(protocol,monkeypatch):
    calls=[]
    def aggregate(rows):
        calls.append(len(rows));return dict(formal_acceptance_passed=bool(rows))
    monkeypatch.setattr(A,'aggregate_paired_matrix',aggregate)
    records=make_records(protocol)
    passed=A.summarize(protocol,'development',records,'candidate')
    assert passed['formal_acceptance_passed']
    assert calls.count(288)==2 and calls.count(72)==8
    assert not passed['full_research_goal_complete'] and not passed['llm_incremental_benefit_demonstrated']
    assert not A.summarize(protocol,'development',records[:-1],'candidate')['formal_acceptance_passed']
    failed=copy.deepcopy(records);failed[4].update(completed=False,error='preserved failure')
    result=A.summarize(protocol,'development',failed,'candidate')
    assert not result['formal_acceptance_passed'] and len(result['failures'])==1
    failed=copy.deepcopy(records);failed[5]['actors']['mean_stress']['complete_pair']=False
    assert not A.summarize(protocol,'development',failed,'candidate')['formal_acceptance_passed']
    with pytest.raises(ValueError,match='Duplicated'):A.summarize(protocol,'development',records+[records[0]],'candidate')
    failed=copy.deepcopy(records);del failed[3]['actors']['mean_stress']
    with pytest.raises(ValueError,match='policy mode'):A.summarize(protocol,'development',failed,'candidate')
    failed=copy.deepcopy(records);failed[3]['actors']['sample']['comparison']['pair_contract']['seed']=2001
    with pytest.raises(ValueError,match='actual pair contract'):A.summarize(protocol,'development',failed,'candidate')


def test_original_aggregate_failure_blocks_pass_despite_full_coverage(protocol,monkeypatch):
    monkeypatch.setattr(A,'aggregate_paired_matrix',lambda rows:dict(formal_acceptance_passed=len(rows)==288))
    report=A.summarize(protocol,'development',make_records(protocol),'candidate')
    assert report['coverage_complete'] and not report['formal_acceptance_passed']


@pytest.fixture
def curriculum(tmp_path):
    group=dict(count=1,time_loss_delta=0.,wait_delta=0.,tail_count=0)
    base=dict(native={'v':['ICV','0','1']},route_sha256='identical',icv=group,all=group,
        hdv=dict(count=0,time_loss_delta=None,wait_delta=None,tail_count=0),
        eligible=True,all_arrived=True,pending=0,early_stop=False,collisions=0,teleports=0,
        hdv_commands=0,original_gates={'original_safety':True})
    cases={};history=[];seeds=list(range(1069,1073))
    def register(directory,stage,zero,seed,mode,checkpoint):
        c=copy.deepcopy(base)
        if stage>=2 and not zero:
            c['icv']['time_loss_delta']=c['all']['time_loss_delta']=-.2
        cases[str(directory)]=c
        write(directory/'replay.json',dict(mode='eval',evaluation_action=mode,
            behavior_checkpoint_sha256=checkpoint,seed=seed,zero_residual=zero))
    for stage in range(6):
        run=tmp_path/f'run{stage}'
        for count in (12,24):
            cp=f'stage{stage}-count{count}'
            row=dict(stage=stage,stage_episodes=count,training_episodes=stage*24+count,
                segment_training_episodes=count,checkpoint_sha256=cp,passed=True,
                cases=[],mean_stress_cases=[],retention=[])
            for variant,seed in enumerate(seeds):
                zero=run/f'dev_zero_l{stage}_v{variant}_s{seed}'/'attempt_000'
                register(zero,stage,True,seed,'sample','zero')
                for mode,field in [('sample','cases'),('mean_stress','mean_stress_cases')]:
                    actor=run/f'eval_{count:03d}_{mode}_l{stage}_v{variant}_s{seed}'/'attempt_000'
                    register(actor,stage,False,seed,mode,cp)
                    row[field].append(dict(seed=seed,actor_directory=str(actor),zero_directory=str(zero),
                        assessment={'passed':True}))
            variant=(count//12)%4;seed=seeds[variant]
            for previous in range(stage):
                zero=run/f'dev_zero_l{previous}_v{variant}_s{seed}'/'attempt_003'
                actor=run/f'retention_{count:03d}_l{previous}_v{variant}_s{seed}'/'attempt_002'
                register(zero,previous,True,seed,'sample','zero')
                register(actor,previous,False,seed,'sample',cp)
                for directory in (zero,actor):write(directory.parent/'done.json',dict(directory=str(directory)))
                row['retention'].append(dict(stage=previous,passed=True))
            history.append(row)
    spec=dict(dev_seeds=seeds,eval_interval=12,minimum_stage_episodes=24,consecutive_passes=2)
    return history,spec,cases


def test_readiness_recomputes_raw_cases_and_recovers_actual_retention_attempts(curriculum):
    history,spec,cases=curriculum
    dirs=A.curriculum_evidence(history,spec,case_reader=lambda p:cases[str(p)])
    assert any(x.name=='attempt_002' for x in dirs)
    bad=history[0]['cases'][0]['actor_directory'];cases[bad]['all_arrived']=False
    with pytest.raises(ValueError,match='Stage 0 has not mastered'):
        A.curriculum_evidence(history,spec,case_reader=lambda p:cases[str(p)])


def test_another_checkpoint_cannot_supply_qualifying_cases(curriculum):
    history,spec,cases=curriculum
    path=Path(history[-1]['cases'][0]['actor_directory'])/'replay.json'
    data=A.read(path);write(path,dict(data,behavior_checkpoint_sha256='wrong'))
    with pytest.raises(ValueError,match='another checkpoint'):
        A.curriculum_evidence(history,spec,case_reader=lambda p:cases[str(p)])


def test_one_retention_stage_cannot_be_omitted(curriculum):
    history,spec,cases=curriculum
    history[-1]['retention'].pop()
    with pytest.raises(ValueError,match='retention evidence'):
        A.curriculum_evidence(history,spec,case_reader=lambda p:cases[str(p)])


def test_retention_uses_source_global_clock_after_qualification_reset(tmp_path):
    seeds=list(range(1069,1073))
    spec=dict(dev_seeds=seeds,eval_interval=12,cadence_contract='stage_evaluations_global_retention_v1')
    write(tmp_path/'protocol.json',spec)
    row=dict(training_episodes=135,segment_training_episodes=3,
        cases=[dict(actor_directory=str(tmp_path/'eval_003_l2_v0_s1069/attempt_000'))])
    z=tmp_path/'dev_zero_l0_v3_s1072/attempt_003'
    a=tmp_path/'retention_003_l0_v3_s1072/attempt_002'
    for p in (z,a):write(p.parent/'done.json',dict(directory=str(p)))
    # Final run spec may differ: use the immutable source run's cadence.
    assert A.retention_locations(row,0,dict(spec,cadence_contract='legacy'))==(z,a,1072)
    row['retention_cases']=[dict(stage=0,variant=3,seed=1072,zero_directory=str(z),actor_directory=str(a))]
    assert A.retention_locations(row,0,spec)==(z,a,1072)
    row['retention_cases'][0]['seed']=1069
    with pytest.raises(ValueError,match='source cadence'):A.retention_locations(row,0,spec)


def test_blind_prerequisite_recomputes_report_instead_of_trusting_pass_boolean(protocol,tmp_path,monkeypatch):
    import importlib.util
    import sys
    monkeypatch.syspath_prepend(str(ROOT/'scripts'))
    spec=importlib.util.spec_from_file_location('formal_cli_test',ROOT/'scripts/wmrl_evaluate_dreamer_matrix.py')
    cli=importlib.util.module_from_spec(spec);spec.loader.exec_module(cli)
    candidate=dict(fingerprint='fixed',formal_protocol=protocol)
    write(tmp_path/'manifest.json',dict(split='development',candidate={'fingerprint':'fixed'}))
    write(tmp_path/'records.json',[])
    write(tmp_path/'paired_matrix_report.json',dict(split='development',candidate_fingerprint='fixed',
        coverage_complete=True,formal_acceptance_passed=True))
    with pytest.raises(ValueError,match='raw completed evidence'):
        cli.development_readiness(tmp_path/'paired_matrix_report.json',candidate)
