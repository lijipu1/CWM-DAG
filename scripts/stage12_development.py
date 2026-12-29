"""Pre-register disjoint calibration development and collect paired traces."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse
import json
import os
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage12_benchmark import EVIDENCE,write,sha,case_name
from scripts.stage12_native import prepare
from scripts.stage11_resources import protect_worker,wait_for_memory,worker_environment
from scripts.stage11_native_ssm import launch_environment
from scripts.stage12_resources import ResourceMonitor,worker_admission


def main():
    protect_worker();wait_for_memory()
    parser=argparse.ArgumentParser();parser.add_argument('--native-only',action='store_true');a=parser.parse_args()
    cases=[(q,p,2201+2*i+j) for i,q in enumerate((800,1200,1600,2000,2400,2800)) for j,p in enumerate((.6,.8))]
    protocol=EVIDENCE/'development_plan.json'
    if protocol.exists():assert json.loads(protocol.read_text())['cases']==[list(c) for c in cases]
    else:write(protocol,dict(time=time.time(),cases=cases,training_seeds=list(range(2201,2213)),
        audit_seeds=list(range(3101,3113)),evaluation_seeds=[42,73],
        scope='Native NCF labels and controlled occupancy residuals. Audit seeds never fit offsets. Native outcomes are offline labels only.'))
    for case in cases:prepare(case)
    native=launch_environment()
    sources={p:sha(ROOT/p) for p in ('src/control/conflict_gap_controller.py',
        'src/control/reciprocal_passby.py','src/control/compatible_platoon.py',
        'src/control/upstream_hold_certificate.py','src/control/live_swept_guard.py',
        'scripts/stage12_m2_benchmark.py')}
    frozen=EVIDENCE/'development_v5_freeze.json'
    assert not frozen.exists(), 'Do not overwrite an existing collection registration'
    write(frozen,dict(sources=sources,controlled_group='m2_development_v5',native_group='m2_development',cases=cases))
    jobs=[(c,'NonCoop-Rule',None) for c in cases]
    if not a.native_only:jobs += [(c,'CWM-DAG',1+i%3) for i,c in enumerate(cases)]
    def launch(job):
        case,method,device=job
        assert all(sha(ROOT/p)==h for p,h in sources.items()), 'Development collector changed'
        group='m2_development' if method=='NonCoop-Rule' else 'm2_development_v5'
        env=dict(os.environ,**worker_environment(device),**native)
        log=EVIDENCE/'logs'/f'{group}_{case_name(case)}_{method}.log'
        with log.open('a') as f,worker_admission(device):
            child=subprocess.Popen([sys.executable,'-u',str(ROOT/'scripts/stage12_m2_benchmark.py'),
                '--case',*map(str,case),'--method',method,'--group',group],
                env=env,stdout=f,stderr=subprocess.STDOUT)
        code=child.wait();r=dict(case=case,method=method,returncode=code);print(json.dumps(r),flush=True);return r
    with ResourceMonitor(EVIDENCE/'resource_samples.jsonl'):
        with ThreadPoolExecutor(max_workers=3) as pool:results=list(pool.map(launch,jobs))
    write(EVIDENCE/'development_v5_processes.json',results)


if __name__=='__main__':main()
