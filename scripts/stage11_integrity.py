"""Read-only experiment audit, with reports confined to Stage 11."""
from pathlib import Path
import argparse
import csv
import json
import subprocess
import sys
import xml.etree.ElementTree as ET
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage11_benchmark import sha,write,OUT,EVIDENCE,CASES,REGRESSION,SATURATION,demand,case_name
from scripts.stage11_resources import MIN_AVAILABLE_KB


def start_record(directory, result, legacy):
    """Old direct-output baselines predate atomic claims; never invent metadata."""
    path=directory/'started.json'
    if path.exists():return json.loads(path.read_text())
    key=f'{directory.parent.name}/{directory.name}'
    record=legacy['runs'][key]
    assert result['method'] in ('NonCoop-Rule','Signal-Control','VTL-Phase')
    assert not (directory/'copy_verification.json').exists()
    assert record['completion_sha256']==sha(directory/'complete.json')
    assert all(sha(directory/name)==digest for name,digest in record['files'].items())
    return {}


def verify_collision_counts(directory,result):
    with (directory/'pair/controlled/vehicle_summary.csv').open() as f:
        rows=list(csv.DictReader(f))
    types={r['vehicle_id']:r['vehicle_type'] for r in rows}
    assert len(types)==len(rows)==result['generated_population']
    collisions=list(ET.parse(directory/'pair/controlled/collisions.xml').getroot().iter('collision'))
    assert all(c.get(k) in types for c in collisions for k in ('collider','victim')), 'Unknown collision participant'
    involved=sum(any(types[c.get(k)]=='ICV' for k in ('collider','victim')) for c in collisions)
    assert len(collisions)==result['total_collisions']
    assert involved==result['icv_collisions']


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--freeze',action='store_true');a=ap.parse_args()
    baseline=json.loads((EVIDENCE/'baseline_inputs.json').read_text())
    assert sha(ROOT/'data/sumo/chongqing_full.net.xml')==baseline['sha256']['data/sumo/chongqing_full.net.xml']
    for name in ('stage8_evidence/frozen_before_eval.json','stage10_evidence/frozen_before_eval.json'):
        assert sha(ROOT/name)==baseline['sha256'][name]
    models=json.loads((EVIDENCE/'model_inputs.json').read_text())
    for info in models.values():assert sha(info['path'])==info['sha256']
    manifest=json.loads((EVIDENCE/'frozen_routes.json').read_text())
    for case in CASES+REGRESSION+SATURATION:
        row=manifest[case_name(case)]
        assert all(sha(demand(case)/'demand'/n)==h for n,h in row['sha256'].items())
    from scripts.stage11_signal import verify
    signal=verify()
    files=list((ROOT/'scripts').glob('stage11*.py'))+[ROOT/'scripts/stage10_benchmark.py',
        ROOT/'src/control/conflict_gap_controller.py',ROOT/'tests/test_stage11_zero_collision_and_signal.py',
        ROOT/'data/sumo/chongqing_full_signal82.net.xml']
    hashes={str(p.relative_to(ROOT)):sha(p) for p in files}
    if a.freeze:
        path=EVIDENCE/'frozen_before_scan.json'
        assert not path.exists(),'Never overwrite a frozen scan manifest'
        write(path,dict(files=hashes,model_inputs=models,route_manifest_sha256=sha(EVIDENCE/'frozen_routes.json'),
                        parent_commit=baseline['parent_commit'],branch=subprocess.check_output(['git','branch','--show-current'],text=True).strip()))
    elif (EVIDENCE/'frozen_before_scan.json').exists():
        frozen=json.loads((EVIDENCE/'frozen_before_scan.json').read_text())
        amendment_path=EVIDENCE/'resource_guardrail_amendment.json'
        amendment=json.loads(amendment_path.read_text()) if amendment_path.exists() else None
        # Reporting tools may gain validation details, but executed inputs cannot change.
        for name in ('src/control/conflict_gap_controller.py','scripts/stage11_benchmark.py',
                     'scripts/stage10_benchmark.py','data/sumo/chongqing_full_signal82.net.xml'):
            expected=frozen['files'][name]
            if name=='scripts/stage11_benchmark.py' and amendment:
                assert amendment['original_freeze_sha256']==sha(EVIDENCE/'frozen_before_scan.json')
                assert amendment['previous_benchmark_sha256']==expected
                assert amendment['controller_sha256']==hashes['src/control/conflict_gap_controller.py']
                expected=amendment['files'][name]
            assert hashes[name]==expected,name
    runs=[]
    legacy_path=EVIDENCE/'legacy_preclaim_runs.json'
    legacy=json.loads(legacy_path.read_text()) if legacy_path.exists() else {'runs':{}}
    for p in (OUT/'scan').glob('*/*/complete.json'):
        result=json.loads(p.read_text());d=p.parent
        verify_collision_counts(d,result)
        cmd=json.loads((d/'pair/controlled/simulation_command.json').read_text())
        assert cmd[cmd.index('--time-to-teleport')+1]=='-1'
        assert cmd[cmd.index('--collision.check-junctions')+1]=='true'
        assert result['hdv_control_commands']==0
        if result['method'] in ('Signal-Control','NonCoop-Rule'):assert result['icv_control_commands']==0
        if result['method']=='Ours':assert result['controller_sha256']==hashes['src/control/conflict_gap_controller.py']
        started=start_record(d,result,legacy)
        for name,record in started.get('equivalent_accelerators',{}).items():
            proof=EVIDENCE/'accelerators'/f'{name}.json'
            assert sha(proof)==record['manifest_sha256']
            assert json.loads(proof.read_text())['passed']
        native=d/'native_cache_audit.json'
        if native.exists():
            from scripts.stage11_native_ssm import launch_environment
            assert launch_environment()
            record=json.loads(native.read_text())
            assert record['original_sumo_binary_unchanged'] and record['compacted_encounter_updates']>0
        assert result['route_sha256']==manifest[case_name(result['case'])]['sha256']['traffic.rou.xml']
        assert result['generated_population']==manifest[case_name(result['case'])]['generated_population']
        # SSD runs publish completion only after all files have been copied.
        copy=d/'copy_verification.json'
        if copy.exists():
            copied=json.loads(copy.read_text())
            assert copied['verified']
            assert all((d/name).is_file() and sha(d/name)==digest for name,digest in copied['sha256'].items())
            assert not Path(copied['scratch_path']).exists(),copied['scratch_path']
        runs.append(dict(case=result['case'],method=result['method'],completed=result['completed'],generated=result['generated_population']))
    expected={(case_name(c),m) for c in CASES+SATURATION for m in ('NonCoop-Rule','Signal-Control','VTL-Phase','Ours')}
    expected.update((case_name(c),'Ours') for c in REGRESSION)
    actual={(case_name(r['case']),r['method']) for r in runs}
    assert not actual-expected
    resource_report=None
    resource_violations=[]
    samples_path=EVIDENCE/'resource_samples.jsonl'
    if samples_path.exists():
        samples=[json.loads(line) for line in samples_path.read_text().splitlines() if line]
        if samples:
            parallel=[]
            secondary=EVIDENCE/'m2_resource_samples.jsonl'
            if secondary.exists():
                cutoff=samples[-1]['time']
                parallel=[json.loads(line) for line in secondary.read_text().splitlines() if line]
                parallel=[s for s in parallel if s['time']<=cutoff]
                samples.extend(dict(s,policy='compact_v2',worker_rss_kb=sum(w['rss_kb'] for w in s['workers'])) for s in parallel)
                samples.sort(key=lambda s:s['time'])
            for sample in samples:
                workers=sample['workers']
                checks={'ram_reserve':sample['available_kb']>=MIN_AVAILABLE_KB,'total_workers':len(workers)<=9}
                if sample.get('policy')=='compact_v2':
                    checks.update(cpu_workers=sum(w['gpu']=='' for w in workers)<=4,
                                  gpu_workers=sum(bool(w['gpu']) for w in workers)<=5,
                                  preallocate=all(w['preallocate']=='false' for w in workers))
                else:
                    checks.update(cpu_workers=sum(w['gpu']=='' for w in workers)<=6,
                                  heavy_vtl_workers=sum(w['method']=='VTL-Phase' and w['flow']>=2000 for w in workers)<=2)
                checks['worker_environment']=all(w['gpu'] in ('','1','2','3') and w['fraction']=='0.22' and w['oom']==800 for w in workers)
                failed=[name for name,passed in checks.items() if not passed]
                if failed:resource_violations.append(dict(time=sample['time'],failed=failed,
                    pids=[w['pid'] for w in workers],available_kb=sample['available_kb']))
            resource_report=dict(samples=len(samples),
                source_sha256=sha(samples_path),
                concurrent_calibration_samples=parallel,
                concurrent_calibration_scope='These retained samples include all M1 and M2 workers during the M1 observation window; later calibration samples belong to M2.',
                minimum_available_kb=min(s['available_kb'] for s in samples),
                required_available_kb=MIN_AVAILABLE_KB,
                ram_reserve_preserved_in_guarded_samples=all(s['available_kb']>=MIN_AVAILABLE_KB for s in samples),
                peak_worker_rss_gib=max(s['worker_rss_kb'] for s in samples)/(1024**2),
                peak_combined_worker_rss_gib=max(s['worker_rss_kb'] for s in samples)/(1024**2),
                peak_single_worker_rss_gib=max((w['rss_kb'] for s in samples for w in s['workers']),default=0)/(1024**2),
                maximum_sampling_gap_seconds=max((b['time']-a['time'] for a,b in zip(samples,samples[1:])),default=0),
                max_simulation_workers=max(len(s['workers']) for s in samples),
                gpu_zero_unused_in_guarded_samples=all(w['gpu']!='0' for s in samples for w in s['workers']),
                worker_oom_scores_800=all(w['oom']==800 for s in samples for w in s['workers']),
                passed=not resource_violations,violations=resource_violations,
                incident_reports=[json.loads(p.read_text()) for p in EVIDENCE.glob('resource_incident_*.json')],
                note='Earlier workers used the original two-heavy-VTL cap; compact_v2 samples allow at most four CPU and five GPU workers. Logging-only VTL still exceeded 18 GiB; native-cache pilots have separate measured resource and equivalence reports. Measurements are retained, not replaced by estimates.')
    write(EVIDENCE/'integrity_verification.json',dict(passed=not resource_violations,
        data_integrity_passed=True,resource_compliance_passed=not resource_violations,audited_complete_runs=len(runs),
        collision_participant_identity_and_counts_verified=True,
        complete_matrix=actual==expected,expected_runs=len(expected),missing_runs=sorted(expected-actual),
        guarded_runtime_resources=resource_report,
        legacy_preclaim_provenance=dict(count=len(legacy['runs']),
            manifest_sha256=sha(legacy_path) if legacy_path.exists() else None,
            limitation='These preserved direct-output baselines predate started.json and copy verification. The retrospective manifest locks their existing evaluation files; it does not reconstruct worker or loaded-source provenance.'),
        original_net_unchanged=True,frozen_routes_verified=len(manifest),signal_geometry_identical=signal['geometry_identical'],
        source_sha256=hashes,runs=runs,
        scope='Original net, frozen reference manifests, all Stage 11 demand hashes, model inputs, explicit runtime safety flags and mutation counters. No claim that incomplete jobs passed.'))
    print('Audited',len(runs),'completed runs and',len(manifest),'frozen routes',flush=True)


if __name__=='__main__':main()
