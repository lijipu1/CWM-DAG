"""Full demand/penetration safety check on a development seed."""
from pathlib import Path
import argparse
import json
import os
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.stage11_resources import protect_worker,wait_for_memory,worker_environment
from scripts.stage11_native_ssm import launch_environment
from scripts.stage12_benchmark import EVIDENCE,OUT,write,sha,case_name
from scripts.stage12_native import run
from scripts.stage12_resources import ResourceMonitor


def main():
    protect_worker();wait_for_memory()
    p=argparse.ArgumentParser();p.add_argument('--penetration',type=float);args=p.parse_args()
    if args.penetration is not None:
        for flow in range(800,3001,200):
            r=run((flow,args.penetration,2102),'Max-Pressure',group='pressure_development')
            print(json.dumps(r),flush=True)
        return
    env=dict(os.environ,**worker_environment(),**launch_environment())
    write(EVIDENCE/'pressure_development_freeze.json',dict(seed=2102,
        source_sha256=sha(ROOT/'src/baselines/max_pressure_signal.py'),
        flows=list(range(800,3001,200)),penetrations=[.1,.2,.4,.6,.8,1.]))
    children=[]
    with ResourceMonitor(EVIDENCE/'resource_samples.jsonl'):
        for pen in (.1,.2,.4,.6,.8,1.):
            wait_for_memory()
            f=(EVIDENCE/'logs'/f'pressure_development_p{pen}.log').open('x')
            child=subprocess.Popen([sys.executable,'-u',str(Path(__file__)),'--penetration',str(pen)],
                env=env,stdout=f,stderr=subprocess.STDOUT)
            children.append((child,f))
        codes=[]
        for child,f in children:codes.append(child.wait());f.close()
    rows=[json.loads(p.read_text()) for p in (OUT/'pressure_development').glob('*/Max-Pressure/0/complete.json')]
    write(EVIDENCE/'pressure_development_gate.json',dict(passed=len(rows)==72 and all(r['eligible'] for r in rows),
        expected=72,results=rows,returncodes=codes))


if __name__=='__main__':main()
