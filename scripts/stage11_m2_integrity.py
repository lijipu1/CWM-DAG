"""Audit Stage 11 M2 without rewriting the frozen M1 reports."""
from pathlib import Path
import gzip,hashlib,json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage11_benchmark import OUT,EVIDENCE,sha,write,case_name,demand,gap_config
from scripts.stage11_resources import protect_worker
from scripts.stage11_m2_metrics import METHODS,ALIASES,REUSED,folder
from scripts.stage11_integrity import verify_collision_counts


def verify_trajectory(directory,expected):
    raw=directory/'vehicle_trajectory.csv'
    if raw.exists():assert sha(raw)==expected;return
    archive=directory/'vehicle_trajectory.csv.gz'
    manifest=json.loads((directory.parent.parent/'trajectory_archive.json').read_text())
    assert manifest['metrics_cached_before_compression']
    assert sha(archive)==manifest['compressed_sha256']
    h=hashlib.sha256()
    with gzip.open(archive,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    assert h.hexdigest()==expected==manifest['original_sha256']


def verify_copy(directory):
    copied=json.loads((directory/'copy_verification.json').read_text())
    assert copied['verified'] and not Path(copied['scratch_path']).exists()
    for name,digest in copied['sha256'].items():
        path=directory/name
        if path.name=='vehicle_trajectory.csv':verify_trajectory(path.parent,digest)
        else:assert sha(path)==digest,str(path)


def main():
    protect_worker()
    plan=json.loads((EVIDENCE/'m2_plan.json').read_text())
    assert sha(EVIDENCE/'m1_summary.json')==plan['m1_summary_sha256']
    assert sha(EVIDENCE/'integrity_verification.json')==plan['m1_integrity_sha256']
    m1_frozen=json.loads((EVIDENCE/'m1_frozen_final.json').read_text())
    for name,digest in m1_frozen['files'].items():assert sha(EVIDENCE/name)==digest
    frozen=json.loads((EVIDENCE/'frozen_before_m2_eval.json').read_text())
    for name,digest in frozen['files'].items():assert sha(ROOT/name)==digest,name
    master=json.loads((EVIDENCE/'trc_stage11_master_results.json').read_text())
    assert master['complete'] and not master['missing'] and master['ours_zero_icv_collisions']
    for name,digest in master['analysis_source_sha256'].items():assert sha(ROOT/name)==digest
    cases={tuple(c) for c in plan['evaluation']};rows=[]
    from scripts.stage11_m2_plan import domains
    m1=json.loads((EVIDENCE/'m1_summary.json').read_text())
    primary,joint=domains(m1)
    assert [list(c) for c in primary]==plan['domain'] and len(cases)==54
    assert [list(c) for c in joint]==plan['domain_joint_strict']
    strict=master['strict_joint_50_summary']
    strict_cases={tuple(c) for c in strict['benchmark_cases']}
    assert strict_cases=={(q,p,s) for q,p in joint for s in (42,73)} and len(strict_cases)==50
    from scripts.stage11_m2_metrics import summarize_records,SOTA
    recomputed=summarize_records({m:[r for r in rs if tuple(r['case']) in strict_cases]
                                 for m,rs in master['scenarios'].items()})
    assert recomputed['tables']==strict['tables'] and recomputed['wilcoxon']==strict['wilcoxon']
    assert all(master['wilcoxon'][m][k]['n']==54 and strict['wilcoxon'][m][k]['n']==50
               for m in SOTA[:-1] for k in ('waiting_time','time_loss'))
    for method in METHODS:
        records=master['scenarios'][method];assert {tuple(r['case']) for r in records}==cases
        for r in records:
            case=tuple(r['case']);directory=folder(case,method)
            done=json.loads((directory.parent.parent/'complete.json').read_text())
            verify_collision_counts(directory.parent.parent,done)
            assert sha(directory.parent.parent/'complete.json')==r['completion_sha256']
            assert done['hdv_control_commands']==0 and r['hdv_control_commands']==0
            manifest=json.loads((demand(case)/'manifest.json').read_text())
            assert done['generated_population']==r['groups']['All']['n']==manifest['generated_population']
            assert done['route_sha256']==manifest['sha256']['traffic.rou.xml']
            cmd=json.loads((directory/'simulation_command.json').read_text())
            assert cmd[cmd.index('--collision.check-junctions')+1]=='true'
            assert cmd[cmd.index('--time-to-teleport')+1]=='-1'
            for name,digest in r['source_sha256'].items():
                if name=='vehicle_trajectory.csv':verify_trajectory(directory,digest)
                else:assert sha(directory/name)==digest
            assert sha(EVIDENCE/'opportunities'/f'{case_name(case)}.json')==r['opportunity_sha256']
            if method=='Ours':assert r['icv_collisions']==0 and r['completion_pct']==100
            if method not in REUSED:
                cfg=json.loads((directory.parent.parent/'gap_config.json').read_text())
                expected=dict(frozen['effective_configs'][method],reciprocal_explore_seed=case[2])
                assert cfg==expected
                verify_copy(directory.parent.parent)
            rows.append(dict(case=case,method=method,generated=done['generated_population'],completed=done['completed']))
    assert set(frozen['training_seeds'])==set(range(2101,2125))
    assert set(frozen['calibration_seeds'])==set(range(3101,3113))
    assert not set(frozen['training_seeds'])&set(frozen['evaluation_seeds'])
    assert not set(frozen['calibration_seeds'])&set(frozen['evaluation_seeds'])
    for method in ('PPO','MAPPO','SAC'):
        complete=json.loads((EVIDENCE/'rl_training'/method/'complete.json').read_text())
        assert complete['episodes']==24 and complete['curriculum']==plan['curriculum']
    auxiliary=[]
    for group,case_list,methods in (
            ('m2_training',plan['curriculum'],('PPO','MAPPO','SAC')),
            ('m2_calibration',plan['calibration'],('NonCoop-Rule','Ours')),
            ('m2_latency',plan['latency'],tuple(m for m in SOTA if m not in ('NonCoop-Rule','Signal-Control')))):
        for case in case_list:
            manifest=json.loads((demand(tuple(case))/'manifest.json').read_text())
            for method in methods:
                directory=OUT/group/case_name(case)/method
                done=json.loads((directory/'complete.json').read_text())
                verify_collision_counts(directory,done)
                assert done['hdv_control_commands']==0
                if method=='NonCoop-Rule':assert done['icv_control_commands']==0
                assert done['generated_population']==manifest['generated_population']
                assert done['route_sha256']==manifest['sha256']['traffic.rou.xml']
                command=json.loads((directory/'pair/controlled/simulation_command.json').read_text())
                assert command[command.index('--collision.check-junctions')+1]=='true'
                assert command[command.index('--time-to-teleport')+1]=='-1'
                verify_copy(directory)
                if group=='m2_latency':
                    timing=master['latency']['results'][method][str(case[0])]
                    assert timing['source_sha256']==sha(directory/'latency.json')
                    ticks={}
                    for entry in json.loads((directory/'latency.json').read_text()):
                        ticks[entry['t']]=ticks.get(entry['t'],0)+entry['ms']
                    assert timing['samples_ms']==[value for t,value in ticks.items() if t>=60.]
                auxiliary.append(dict(group=group,case=case,method=method))
    from scripts.stage11_conformal import source_sha
    coverage=json.loads((EVIDENCE/'conformal_highflow_audit.json').read_text())
    assert {tuple(r['case']) for r in coverage['scenarios']}=={tuple(c) for c in plan['calibration']}
    for row in coverage['scenarios']:
        for name,digest in row['input_sha256'].items():assert source_sha(ROOT/name)==digest
    samples=[json.loads(line) for line in (EVIDENCE/'m2_resource_samples.jsonl').read_text().splitlines()]
    assert samples
    for sample in samples:
        assert sample['available_kb']>=48_000_000
        assert len(sample['workers'])<=9
        assert all(w['gpu'] in ('','1','2','3') and w['fraction']=='0.22'
                   and w['preallocate']=='false' and w['oom']==800 for w in sample['workers'])
        simulations=[w for w in sample['workers'] if any(Path(arg).name in
                     ('stage11_benchmark.py','stage11_m2_benchmark.py') for arg in w['args'])]
        assert sum(w['gpu']=='' for w in simulations)<=4
        assert all(sum(w['gpu']==str(gpu) for w in simulations)<=2 for gpu in (1,2,3))
    write(EVIDENCE/'stage11_m2_integrity.json',dict(passed=True,complete=True,
          scope='Data, provenance, official-matrix safety counts and resources; not a universal scientific acceptance certificate.',
          domain_transfer_audit=master['domain_transfer_audit'],
          audited_runs=len(rows),expected_runs=len(cases)*len(METHODS),rows=rows,
          audited_auxiliary_runs=len(auxiliary),auxiliary_runs=auxiliary,
          audited_training_and_calibration_runs=sum(r['group']!='m2_latency' for r in auxiliary),
          audited_latency_runs=sum(r['group']=='m2_latency' for r in auxiliary),
          m1_reports_unchanged=True,disjoint_seeds_verified=True,ours_zero_icv_collisions=True,
          collision_participant_identity_and_counts_verified=True,
          aliases=ALIASES,master_results_sha256=sha(EVIDENCE/'trc_stage11_master_results.json'),
          minimum_available_kb=min(s['available_kb'] for s in samples),
          maximum_processes=max(len(s['workers']) for s in samples),
          frozen_before_m2_eval_sha256=sha(EVIDENCE/'frozen_before_m2_eval.json')))


if __name__=='__main__':main()
