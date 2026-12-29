"""Independent disjoint calibration; never chooses an unresolved RL curriculum."""
from pathlib import Path
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage11_benchmark import EVIDENCE,FLOWS,sha,write
from scripts.stage11_resources import protect_worker


def registered_calibration():
    path=EVIDENCE/'m2_calibration_plan.json'
    if not path.exists():path=EVIDENCE/'m2_calibration_registration.json'
    record=json.loads(path.read_text())
    for name,digest in record.get('m1_files',{}).items():assert sha(EVIDENCE/name)==digest
    for name,digest in record.get('pre_run_files',{}).items():assert sha(ROOT/name)==digest
    expected=[(q,p,3101+2*i+j) for i,q in enumerate(FLOWS) for j,p in enumerate((.6,.8))]
    assert record['calibration']==[list(c) for c in expected]
    return record


def main():
    protect_worker()
    parser=argparse.ArgumentParser()
    parser.add_argument('--independent-prefinal',action='store_true',
        help='Run only pre-specified independent calibration, using GPU3 and two CPU workers; no RL training or official evaluation.')
    args=parser.parse_args()
    cases=[(q,p,3101+2*i+j) for i,q in enumerate(FLOWS) for j,p in enumerate((.6,.8))]
    if args.independent_prefinal:
        from scripts.stage11_benchmark import OUT,case_name
        files=[ROOT/'src/control/conflict_gap_controller.py',ROOT/'scripts/stage11_m2_benchmark.py',
               ROOT/'scripts/stage11_benchmark.py',ROOT/'scripts/stage11_calibration.py',
               ROOT/'scripts/stage11_m2_batch.py',EVIDENCE/'model_inputs.json',EVIDENCE/'m2_calibration_routes_prepared.json']
        for entry in json.loads((EVIDENCE/'model_inputs.json').read_text()).values():
            model=Path(entry['path']);model.relative_to(ROOT)
            assert sha(model)==entry['sha256'];files.append(model)
        for case in cases:
            folder=OUT/'frozen_routes'/case_name(case)
            manifest=json.loads((folder/'manifest.json').read_text())
            assert all(sha(folder/'demand'/n)==h for n,h in manifest['sha256'].items())
            files.append(folder/'manifest.json')
        record=dict(calibration=cases,training_protocol_selected=False,
            m1_required_for_independent_calibration=False,
            purpose='Disjoint checks fixed by the master specification; no M1 outcomes are used to select cases, train models, or control vehicles.',
            pre_run_files={str(p.relative_to(ROOT)):sha(p) for p in files})
        path=EVIDENCE/'m2_calibration_registration.json'
        if path.exists():assert json.loads(path.read_text())==json.loads(json.dumps(record))
        else:write(path,record)
        from scripts.stage11_m2_batch import matrix,invoke
        from scripts.stage11_monitor import ResourceMonitor
        with ResourceMonitor(EVIDENCE/'m2_resource_samples.jsonl'):
            matrix([(tuple(c),m,'m2_calibration') for c in cases for m in ('NonCoop-Rule','Ours')],
                   cpu_workers=2,gpu_devices=(3,))
            invoke([],'m2_conformal',script='stage11_conformal.py')
        write(EVIDENCE/'m2_independent_calibration_complete.json',dict(complete=True,
            registration_sha256=sha(path),audit_sha256=sha(EVIDENCE/'conformal_highflow_audit.json'),time=time.time()))
        return
    # An independently launched calibration can overlap the slow protected
    # final M1 worker. Formal attachment waits, without touching either worker.
    while True:
        active=False
        for proc in Path('/proc').iterdir():
            if not proc.name.isdigit():continue
            try:argv=(proc/'cmdline').read_bytes().split(b'\0')
            except OSError:continue
            if b'--independent-prefinal' in argv and any(Path(v.decode(errors='replace')).name=='stage11_calibration.py' for v in argv):active=True
        if not active:break
        time.sleep(5)
    frozen=json.loads((EVIDENCE/'m1_frozen_final.json').read_text())
    for name,digest in frozen['files'].items():assert sha(EVIDENCE/name)==digest
    summary=json.loads((EVIDENCE/'m1_summary.json').read_text())
    audit=json.loads((EVIDENCE/'integrity_verification.json').read_text())
    assert summary['complete'] and summary['completed_runs']==324
    assert audit['data_integrity_passed'] and audit['complete_matrix']
    record=dict(calibration=cases,
        m1_files=frozen['files'],training_protocol_selected=False,
        purpose='Twelve pre-specified disjoint calibration checks, independent of the pending RL curriculum domain.')
    independent=EVIDENCE/'m2_calibration_registration.json'
    if independent.exists():
        assert registered_calibration()['calibration']==[list(c) for c in cases]
        record['independent_registration_sha256']=sha(independent)
    path=EVIDENCE/'m2_calibration_plan.json'
    if path.exists():assert json.loads(path.read_text())==json.loads(json.dumps(record))
    else:write(path,record)
    from scripts.stage11_m2_batch import matrix,invoke
    from scripts.stage11_monitor import ResourceMonitor
    with ResourceMonitor(EVIDENCE/'m2_resource_samples.jsonl'):
        matrix([(tuple(c),m,'m2_calibration') for c in record['calibration'] for m in ('NonCoop-Rule','Ours')])
        invoke([],'m2_conformal',script='stage11_conformal.py')


if __name__=='__main__':main()
