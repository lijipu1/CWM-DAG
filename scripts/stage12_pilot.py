"""Run registered A1 pilots with one worker per permitted device."""
from pathlib import Path
import concurrent.futures
import json
import os
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.stage11_resources import protect_worker, wait_for_memory, worker_environment
from scripts.stage12_resources import ResourceMonitor, worker_admission
from scripts.stage12_benchmark import OUT, EVIDENCE, sha, write, case_name

CASES = ((2400,.2,42),(2400,.6,42),(2400,.4,42),(2400,.8,42),
         (2000,.8,42),(1400,.6,42),(1400,.6,73))
ADMISSION = threading.Lock()


def main():
    protect_worker()
    from scripts.stage11_native_ssm import launch_environment
    native = launch_environment()
    assert native['STAGE11_COMPACT_NATIVE_SSM'] == '1'
    EVIDENCE.mkdir(exist_ok=True)
    group = sys.argv[1] if len(sys.argv) > 1 else 'pilot_a1_v1'
    freeze = EVIDENCE / (group + '_freeze.json')
    assert not freeze.exists(), 'Use a new version for every source change'
    write(freeze, dict(time=time.time(), cases=CASES,
        source_sha256={str(p.relative_to(ROOT)):sha(p) for base in ('src','scripts')
                       for p in (ROOT/base).rglob('*.py')},
        role='Diagnostic pilots explicitly requested on evaluation seeds; not an independent confirmatory test'))
    checked={p:sha(ROOT/p) for p in ('src/control/conflict_gap_controller.py',
        'src/control/reciprocal_passby.py','src/control/compatible_platoon.py',
        'src/control/upstream_hold_certificate.py','src/control/live_swept_guard.py',
        'scripts/stage12_benchmark.py')}
    def shard(device):
        results = []
        env = dict(os.environ, **worker_environment(device), **native)
        for case in CASES[device-1::3]:
            assert all(sha(ROOT/p)==h for p,h in checked.items()), 'Pilot source changed'
            log = EVIDENCE / 'logs' / f'{group}_{case_name(case)}.log'
            log.parent.mkdir(exist_ok=True)
            with log.open('x') as f, ADMISSION, worker_admission(device):
                wait_for_memory()
                child = subprocess.Popen([sys.executable,'-u',str(ROOT/'scripts/stage12_benchmark.py'),
                    '--method','CWM-DAG','--case',*map(str,case),'--group',group],
                    stdout=f, stderr=subprocess.STDOUT, env=env)
            code=child.wait()
            results.append(dict(case=case,returncode=code,log=str(log)))
            print(json.dumps(results[-1]), flush=True)
        return results
    with ResourceMonitor(EVIDENCE/'resource_samples.jsonl'):
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            results = sum(list(pool.map(shard,(1,2,3))),[])
    rows=[]
    for case in CASES:
        path=OUT/group/case_name(case)/'CWM-DAG/complete.json'
        rows.append(json.loads(path.read_text()) if path.exists() else dict(case=case,missing=True))
    passed=all(not r.get('missing') and r['completed']==r['generated_population']
               and r['icv_collisions']==0 and r['hdv_control_commands']==0 for r in rows)
    write(EVIDENCE/(group+'_gate.json'),dict(passed=passed,results=rows,processes=results))


if __name__=='__main__':
    main()
