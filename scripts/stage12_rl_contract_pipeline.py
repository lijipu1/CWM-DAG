"""Retrain finite-delay RL baselines while retaining byte-equivalent non-RL runs."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from queue import Queue,Empty
import argparse,json,os,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage11_resources import protect_worker,wait_for_memory,worker_environment
from scripts.stage12_resources import ResourceMonitor,worker_admission
from scripts.stage12_benchmark import EVIDENCE,OUT,sha,write,case_name
from scripts.stage12_continue_pipeline import call
REV=EVIDENCE/'revisions/rl_admission_v3'
ALGORITHMS=('PPO','MAPPO','SAC')


def validation_worker(method,case):
    from scripts import stage12_m2_benchmark as benchmark
    from scripts.stage12_config import calibrated_gap_config
    benchmark.environment(True);wait_for_memory()
    registered=json.loads((EVIDENCE/'rl_contract_validation_registration.json').read_text())
    assert all(sha(ROOT/p)==h for p,h in registered['files'].items())
    assert list(case) in registered['cases'] and method in ALGORITHMS
    assert calibrated_gap_config(method)['rl_delay_reference']=='admission_v3'
    original=benchmark.registered_cases
    benchmark.registered_cases=lambda group:tuple(tuple(c) for c in registered['cases']) if group=='rl_contract_validation' else original(group)
    from src.baselines.rl_marl_baselines import Learner
    learner=Learner(method,seed=2101,diagnostic_dir=EVIDENCE/'rl_training'/method)
    learner.load(EVIDENCE/'rl_training'/method/'checkpoint.pkl')
    benchmark.run(case,method,group='rl_contract_validation',learner=learner,training=False)


def validate():
    training=json.loads((EVIDENCE/'training_frozen_inputs.json').read_text())
    cases=json.loads((EVIDENCE/'development_plan.json').read_text())['cases']
    paths=set(training['files'])|{str(Path(__file__).relative_to(ROOT))}
    paths.update(f'stage12_evidence/rl_training/{m}/checkpoint.pkl' for m in ALGORITHMS)
    registration=dict(time=time.time(),cases=cases,files={p:sha(ROOT/p) for p in sorted(paths)},
        protocol='Final 24-episode policies, no updates; twelve disjoint development cases; no checkpoint selection.')
    target=EVIDENCE/'rl_contract_validation_registration.json'
    if target.exists():assert json.loads(target.read_text())['files']==registration['files']
    else:write(target,registration)
    queue=Queue()
    for case in cases:
        for method in ALGORITHMS:queue.put((case,method))
    from scripts.stage11_native_ssm import launch_environment
    def consume(device):
        results=[]
        while True:
            try:case,method=queue.get_nowait()
            except Empty:break
            destination=OUT/'rl_contract_validation'/case_name(case)/method
            if (destination/'complete.json').exists():continue
            if destination.exists():
                archive=OUT/'interrupted_rl_validation'/case_name(case)/(method+'_'+str(time.time_ns()))
                archive.parent.mkdir(parents=True,exist_ok=True);destination.rename(archive)
            log=EVIDENCE/'logs'/f'rl_contract_validation_{case_name(case)}_{method}.log'
            with log.open('a') as stream,worker_admission(device):
                child=subprocess.Popen([sys.executable,'-u',__file__,'--validate-worker',method,
                    '--case',*map(str,case)],env=dict(os.environ,**worker_environment(device),**launch_environment()),
                    stdout=stream,stderr=subprocess.STDOUT)
            code=child.wait();results.append(code)
            assert code==0,(method,case,code)
        return results
    with ThreadPoolExecutor(max_workers=6) as pool:
        for result in pool.map(consume,[1,2,3,1,2,3]):assert all(code==0 for code in result)
    assert all(sha(ROOT/p)==h for p,h in registration['files'].items())
    rows={};sources={}
    for method in ALGORITHMS:
        selected=[]
        for case in cases:
            path=OUT/'rl_contract_validation'/case_name(case)/method/'complete.json'
            row=json.loads(path.read_text());selected.append(row);sources[str(path.relative_to(ROOT))]=sha(path)
            assert row['hdv_control_commands']==0 and row['controller_sha256']==training['controller_sha256']
        rows[method]=dict(scenarios=len(selected),all_completed=all(r['completed']==r['generated_population'] for r in selected),
            icv_collisions=sum(r['icv_collisions'] for r in selected),
            incomplete=[dict(case=r['case'],completed=r['completed'],generated=r['generated_population'])
                        for r in selected if r['completed']!=r['generated_population']],runs=selected)
    write(EVIDENCE/'rl_contract_validation.json',dict(integrity_passed=True,methods=rows,source_sha256=sources,
        registration_sha256=sha(target),policy_updates=False,
        interpretation='Policy outcome failures remain observations. This validation does not select checkpoints or tune parameters.'))


def freeze():
    existing=json.loads((EVIDENCE/'frozen_before_eval.json').read_text())
    if existing.get('revision')=='rl_admission_v3':
        assert all(sha(ROOT/p)==h for p,h in existing['files'].items());return
    previous=json.loads((REV/'frozen_before_eval.json').read_text())
    proof=json.loads((EVIDENCE/'rl_contract_configuration_equivalence.json').read_text());assert proof['passed']
    assert json.loads((EVIDENCE/'rl_contract_diagnostic_gate.json').read_text())['passed']
    assert json.loads((EVIDENCE/'rl_contract_validation.json').read_text())['integrity_passed']
    training=json.loads((EVIDENCE/'training_frozen_inputs.json').read_text())
    assert all(sha(ROOT/p)==h for p,h in training['files'].items())
    current=sha(ROOT/'src/control/conflict_gap_controller.py')
    assert current==previous['controller_sha256']==training['controller_sha256']
    algorithms={}
    for method in ALGORITHMS:
        folder=EVIDENCE/'rl_training'/method;record=json.loads((folder/'complete.json').read_text())
        assert record['episodes']==24 and record['controller_sha256']==current
        assert record['checkpoint_sha256']==sha(folder/'checkpoint.pkl')
        rows=[json.loads(p.read_text()) for p in (OUT/'m2_training').glob(f'*/{method}/complete.json')]
        assert len(rows)==24 and all(r['controller_sha256']==current and r['hdv_control_commands']==0 for r in rows)
        algorithms[method]=dict(episodes=24,all_completed=all(r['completed']==r['generated_population'] for r in rows),
            icv_collisions=sum(r['icv_collisions'] for r in rows),total_collisions=sum(r['total_collisions'] for r in rows),
            hdv_commands=0,controller_sha256=[current],checkpoint_sha256=record['checkpoint_sha256'])
    write(EVIDENCE/'rl_training_integrity.json',dict(algorithms=algorithms,all_24_episodes=True,
        controller_identical=True,revision='rl_admission_v3',delay_reference='admission_v3'))
    allowed={'scripts/stage12_config.py','stage12_evidence/rl_training_integrity.json'}
    allowed.update(f'stage12_evidence/rl_training/{m}/{name}' for m in ALGORITHMS for name in ('checkpoint.pkl','complete.json'))
    changed=[p for p,h in previous['files'].items() if sha(ROOT/p)!=h]
    assert set(changed)<=allowed,changed
    for method,old in proof['before'].items():
        from scripts.stage12_config import calibrated_gap_config
        assert calibrated_gap_config(method)==proof['after'][method]
        if method not in ('PPO','MAPPO','SAC','DreamerV3-Actor'):assert old==proof['after'][method]
    retirement=json.loads((EVIDENCE/'rl_contract_retirement.json').read_text())
    for path,digest in retirement['retained_completion_sha256'].items():assert sha(ROOT/path)==digest
    revision=dict(controller_sha256=current,changed_existing_frozen_files=changed,
        prior_freeze_path=str((REV/'frozen_before_eval.json').relative_to(ROOT)),prior_freeze_sha256=sha(REV/'frozen_before_eval.json'),
        configuration_equivalence_sha256=sha(EVIDENCE/'rl_contract_configuration_equivalence.json'),
        diagnostic_gate_sha256=sha(EVIDENCE/'rl_contract_diagnostic_gate.json'),
        retirement_sha256=sha(EVIDENCE/'rl_contract_retirement.json'),
        validation_sha256=sha(EVIDENCE/'rl_contract_validation.json'),
        corrected_methods=['PPO','MAPPO','SAC','DreamerV3-Actor'],newly_trained_algorithms=list(ALGORITHMS),
        explanation='Positive RL delay now uses the existing finite first-admission reference. All controller source is unchanged. All non-RL effective configurations, models, operators and route inputs are unchanged. Prior RL comparison rows and the prior 72 training episodes are retained separately; all four RL methods are evaluated again. The discovery used earlier evaluation diagnostics, so the corrected evaluation is disclosed regression evidence, not an untouched holdout.')
    write(EVIDENCE/'rl_contract_revision.json',revision)
    paths=set(previous['files'])|set(training['files'])
    paths.update(['scripts/stage12_rl_contract_pipeline.py','scripts/stage12_retire_rl_contract.py',
        'scripts/stage12_rl_contract_diagnostic.py'])
    paths.update('stage12_evidence/'+n for n in ('rl_contract_revision.json','rl_contract_retirement.json',
        'rl_contract_configuration_equivalence.json','rl_contract_diagnostic_gate.json',
        'rl_contract_validation.json','rl_contract_validation_registration.json','training_frozen_inputs.json',
        'm1_summary.json','m1_regime_summary.json','m2_plan.json'))
    moment=time.time()
    write(EVIDENCE/'frozen_before_eval.json',dict(time=moment,controller_sha256=current,
        files={p:sha(ROOT/p) for p in sorted(paths)},routes=previous['routes'],evaluation_seeds=[42,73],
        calibration_seeds=list(range(2201,2213)),audit_seeds=list(range(3101,3113)),operator_gain_verified=True,
        physics_pilots_preceded_freeze=True,revision='rl_admission_v3',
        superseded_freeze_path=str((REV/'frozen_before_eval.json').relative_to(ROOT)),superseded_freeze_sha256=sha(REV/'frozen_before_eval.json'),
        phase_freezes=[dict(name='guard_authority_v2_primary_grid',time=previous['time'],end_time=moment),
                      dict(name='corrected_rl_and_remaining_evaluation',time=moment,end_time=None)],
        disclosure=revision['explanation']))


def augment_master():
    path=EVIDENCE/'trc_stage12_master_results.json';data=json.loads(path.read_text())
    data['baseline_action_contract_revision']=json.loads((EVIDENCE/'rl_contract_revision.json').read_text())
    data['baseline_development_validation']=json.loads((EVIDENCE/'rl_contract_validation.json').read_text())
    data['evaluation_phase_freezes']=json.loads((EVIDENCE/'frozen_before_eval.json').read_text())['phase_freezes']
    data['analysis_source_sha256'][str(Path(__file__).relative_to(ROOT))]=sha(__file__)
    write(path,data)


def main():
    protect_worker();wait_for_memory();parser=argparse.ArgumentParser()
    parser.add_argument('--validate-worker',choices=ALGORITHMS);parser.add_argument('--case',nargs=3,type=float)
    args=parser.parse_args()
    if args.validate_worker:
        assert args.case;validation_worker(args.validate_worker,(int(args.case[0]),args.case[1],int(args.case[2])));return
    try:
        with ResourceMonitor(EVIDENCE/'resource_samples.jsonl'):
            ready=EVIDENCE/'rl_contract_apply_ready.json'
            while not ready.exists():time.sleep(2)
            assert json.loads(ready.read_text())['passed']
            training_path=EVIDENCE/'training_frozen_inputs.json'
            trained=training_path.exists() and all((EVIDENCE/'rl_training'/m/'complete.json').exists() for m in ALGORITHMS)
            if trained:
                registered=json.loads(training_path.read_text())
                assert all(sha(ROOT/p)==h for p,h in registered['files'].items())
                assert all(json.loads((EVIDENCE/'rl_training'/m/'complete.json').read_text())['episodes']==24 for m in ALGORITHMS)
            else:call('stage12_train_rl.py')
            validate();freeze()
            call('stage12_batch.py','--group','m2_sota')
            call('stage12_batch.py','--group','m2_calibration')
            call('stage12_conformal.py')
            call('stage12_latency.py')
            call('stage12_m2_metrics.py','--workers','4')
            augment_master();call('stage12_comparison_tables.py')
            write(EVIDENCE/'pipeline_complete.json',dict(empirical_matrix_completed=True,time=time.time(),
                figures_pending=True,revision='rl_admission_v3'))
    except BaseException as error:
        write(EVIDENCE/'pipeline_rl_contract_stop.json',dict(time=time.time(),reason=repr(error)));raise


if __name__=='__main__':main()
