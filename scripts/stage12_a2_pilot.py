"""Full-penetration high-demand pilots; final signal comparison waits for tuning."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json
import os
import subprocess
import sys
import threading
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage11_resources import protect_worker,wait_for_memory,worker_environment
from scripts.stage11_native_ssm import launch_environment
from scripts.stage12_benchmark import EVIDENCE,OUT,write,sha,case_name
from scripts.stage12_resources import ResourceMonitor, worker_admission

CASES=tuple((q,1.,s) for q in (2400,2600,2800,3000) for s in (42,73))
LOCK=threading.Lock()


def main():
    protect_worker();wait_for_memory()
    group=sys.argv[1] if len(sys.argv)>1 else 'pilot_a2_v4'
    assert group.startswith('pilot_a2_') and '/' not in group
    files=[ROOT/'src/control/conflict_gap_controller.py',ROOT/'src/control/reciprocal_passby.py',
           ROOT/'src/control/compatible_platoon.py',ROOT/'src/control/upstream_hold_certificate.py',
           ROOT/'src/control/live_swept_guard.py',ROOT/'scripts/stage12_benchmark.py']
    frozen={str(p.relative_to(ROOT)):sha(p) for p in files}
    assert not (EVIDENCE/(group+'_freeze.json')).exists(), 'Use a new pilot group'
    write(EVIDENCE/(group+'_freeze.json'),dict(time=time.time(),files=frozen,cases=CASES,
        role='Explicitly requested diagnostic pilot on evaluation seeds; not untouched confirmatory data'))
    native=launch_environment()
    def shard(device):
        rows=[]
        for case in CASES[device-2::2]:
            assert all(sha(ROOT/p)==h for p,h in frozen.items()), 'Pilot source changed'
            for method in ('CWM-DAG','Max-Pressure'):
                gpu=device if method=='CWM-DAG' else None
                env=dict(os.environ,**worker_environment(gpu),**native)
                script='stage12_benchmark.py' if gpu else 'stage12_native.py'
                log=EVIDENCE/'logs'/f'{group}_{case_name(case)}_{method}.log'
                with log.open('x') as f,LOCK,worker_admission(gpu):
                    wait_for_memory()
                    child=subprocess.Popen([sys.executable,'-u',str(ROOT/'scripts'/script),
                        '--case',*map(str,case),'--method',method,'--group',group],
                        env=env,stdout=f,stderr=subprocess.STDOUT)
                code=child.wait();r=dict(case=case,method=method,returncode=code)
                rows.append(r);print(json.dumps(r),flush=True)
        return rows
    with ResourceMonitor(EVIDENCE/'resource_samples.jsonl'):
        with ThreadPoolExecutor(max_workers=2) as pool:results=sum(list(pool.map(shard,(2,3))),[])
    write(EVIDENCE/(group+'_processes.json'),results)


if __name__=='__main__':main()
