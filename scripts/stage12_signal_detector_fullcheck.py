"""Check full recording against native tuning physics before official runs."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse
import json
import os
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage12_benchmark import EVIDENCE,OUT,case_name,write,sha
from scripts.stage11_resources import protect_worker,wait_for_memory,worker_environment
from scripts.stage12_resources import ResourceMonitor,worker_admission
CASES=((800,.6,2102),(3000,.6,2102))
GROUP='signal_fullcheck_v3'


def main():
    protect_worker();wait_for_memory()
    parser=argparse.ArgumentParser();parser.add_argument('--worker',action='store_true')
    parser.add_argument('--case',nargs=3,type=float);parser.add_argument('--method')
    args=parser.parse_args()
    if args.worker:
        from scripts import stage12_m2_benchmark as benchmark
        benchmark.environment(False)
        benchmark.registered_cases=lambda group:CASES
        case=(int(args.case[0]),args.case[1],int(args.case[2]));assert case in CASES
        benchmark.run(case,args.method,group=GROUP);return
    from scripts.stage11_native_ssm import launch_environment
    env=dict(os.environ,**worker_environment(),**launch_environment())
    def launch(job):
        case,method=job
        with (EVIDENCE/'logs'/f'{GROUP}_{case_name(case)}_{method}.log').open('x') as log,worker_admission():
            child=subprocess.Popen([sys.executable,'-u',str(Path(__file__)),'--worker',
                '--case',*map(str,case),'--method',method],env=env,stdout=log,stderr=subprocess.STDOUT)
        return child.wait()
    jobs=[(case,method) for case in CASES for method in ('Signal-Control','Max-Pressure')]
    with ResourceMonitor(EVIDENCE/'resource_samples.jsonl'):
        with ThreadPoolExecutor(max_workers=4) as pool:codes=list(pool.map(launch,jobs))
    pressure=json.loads((EVIDENCE/'pressure_development_v2_gate.json').read_text())
    plans=json.loads((EVIDENCE/'signal_plans_frozen.json').read_text())
    rows=[]
    for case,method in jobs:
        path=OUT/GROUP/case_name(case)/method/'complete.json'
        full=json.loads(path.read_text())
        if method=='Max-Pressure':native=next(r for r in pressure['results'] if r['case']==list(case))
        else:
            index=plans['plans'][str(case[0])]['index']
            native=json.loads((OUT/'signal_selected_development'/case_name(case)/method/str(index)/'complete.json').read_text())
        passed=(full['completed']==native['completed']==full['generated_population']==native['generated_population']
            and full['total_collisions']==native['total_collisions']==0
            and full['command_audit']==native['command_audit']=={'ICV':0,'HDV':0}
            and full['route_sha256']==native['route_sha256']
            and all(abs(full['All'][k]-native['All'][k])<1e-9 for k in ('waiting_time','time_loss')))
        rows.append(dict(case=case,method=method,passed=passed,full=full,native=native))
    write(EVIDENCE/'signal_full_recording_equivalence_v2.json',dict(passed=all(r['passed'] for r in rows)
        and all(c==0 for c in codes),runs=rows,returncodes=codes,
        runtime_source_sha256=sha(ROOT/'scripts/stage12_signal_runtime.py')))


if __name__=='__main__':main()
