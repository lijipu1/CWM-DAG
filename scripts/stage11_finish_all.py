"""Resume M1 -> frozen M2 -> verified M3 without publishing partial success."""
from pathlib import Path
import json,os,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage11_benchmark import OUT,EVIDENCE,sha,write
from scripts.stage11_dynamic import running_workers
from scripts.stage11_resources import protect_worker,worker_environment,wait_for_memory


def metrics_running():
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit():continue
        try:argv=(proc/'cmdline').read_bytes().split(b'\0')
        except OSError:continue
        if any(Path(a.decode(errors='replace')).name in ('stage11_metrics.py','stage11_metrics_when_idle.py') for a in argv):return True
    return False


def command(args,name,python=None):
    wait_for_memory();log=EVIDENCE/(name+'.log')
    write(EVIDENCE/'all_milestones_status.json',dict(stage=name,running=True,time=time.time(),log=str(log)))
    with log.open('w') as f:
        code=subprocess.call([python or sys.executable,'-u',*args],stdout=f,stderr=subprocess.STDOUT,
             env=dict(os.environ,**worker_environment()),cwd=ROOT)
    if code:raise RuntimeError(f'{name} exited {code}; {log}')


def main():
    protect_worker()
    while len(list((OUT/'scan').glob('*/*/complete.json')))<324 or running_workers() or metrics_running():
        write(EVIDENCE/'all_milestones_status.json',dict(stage='waiting_for_M1_and_validation_workers',running=True,
             completed_runs=len(list((OUT/'scan').glob('*/*/complete.json'))),time=time.time()))
        time.sleep(10)
    frozen=EVIDENCE/'m1_frozen_final.json'
    if not frozen.exists():
        # The simulation monitor exits naturally at 324 runs and no workers.
        # Wait for its final sample before freezing its complete evidence.
        observed=set()
        while True:
            live=[]
            for proc in Path('/proc').iterdir():
                if not proc.name.isdigit():continue
                try:argv=(proc/'cmdline').read_bytes().split(b'\0')
                except OSError:continue
                if b'stage11_evidence/monitor_resources.py' in argv:live.append(int(proc.name))
            if not live:break
            observed.update(live);time.sleep(2)
        write(EVIDENCE/'m1_resource_monitor_closed.json',dict(time=time.time(),pids=sorted(observed),
              reason='M1 monitor exited naturally; M2 uses its own resource ledger.'))
        command(['scripts/stage11_batch.py'],'stage11_batch_final')
        amendment=EVIDENCE/'resource_guardrail_amendment.json';a=json.loads(amendment.read_text())
        a['files']={str(p.relative_to(ROOT)):sha(p) for p in list((ROOT/'scripts').glob('stage11*.py'))+list((ROOT/'tests').glob('test_stage11*.py'))}
        a['updated_at']=time.time();write(amendment,a)
        command(['scripts/stage11_metrics.py','--workers','4'],'stage11_metrics_final')
        command(['scripts/stage11_integrity.py'],'stage11_integrity_final')
        m=json.loads((EVIDENCE/'m1_summary.json').read_text());i=json.loads((EVIDENCE/'integrity_verification.json').read_text())
        assert m['complete'] and m['completed_runs']==324 and m['ours_zero_icv_collisions']
        assert i['data_integrity_passed'] and i['complete_matrix']
        write(frozen,dict(time=time.time(),files={n:sha(EVIDENCE/n) for n in ('m1_summary.json','m1_summary.md','integrity_verification.json','resource_samples.jsonl','resource_incident_20261129.json')},
              resource_compliance_passed=i['resource_compliance_passed'],
              scientific_gate_failures=[] if m['regression_36_passed'] else ['Original regression efficiency threshold 1.56 s not met'],
              historical_resource_failures=i['guarded_runtime_resources']['violations'],
              continuation_basis='Verified data remain usable downstream; the historical resource failure is preserved, not relabelled as passing.'))
    else:
        for name,digest in json.loads(frozen.read_text())['files'].items():assert sha(EVIDENCE/name)==digest
    command(['scripts/stage11_calibration.py'],'stage11_m2_independent_calibration')
    command(['scripts/stage11_m2_batch.py'],'stage11_m2_all')
    plot='/home/abc/Mjm/miniconda3/bin/python3'
    command(['scripts/build_trc_figures_v7.py'],'build_trc_figures_v7',plot)
    command(['scripts/verify_trc_figures_v7.py','--sync'],'verify_trc_figures_v7',plot)
    write(EVIDENCE/'all_milestones_status.json',dict(stage='all_artifacts_verified',running=False,complete=True,time=time.time(),
          m1_resource_compliance_passed=json.loads((EVIDENCE/'integrity_verification.json').read_text())['resource_compliance_passed'],
          note='Artifact verification does not erase empirical target failures or the retained M1 resource incident.'))


if __name__=='__main__':
    try:main()
    except BaseException as error:
        write(EVIDENCE/'all_milestones_status.json',dict(stage='stopped_on_error',running=False,complete=False,time=time.time(),error=repr(error)))
        raise
