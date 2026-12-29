"""Six CPU workers, three isolated GPUs, and memory-gated admission."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import json
import argparse
import os
import subprocess
import sys
import threading
from contextlib import nullcontext
from contextlib import contextmanager
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.stage11_benchmark import CASES,SATURATION,OUT,EVIDENCE,case_name,write
from scripts.stage11_resources import GPU_IDS,CPU_WORKERS,wait_for_memory,worker_environment

HEAVY_VTL = threading.Semaphore(2)
ADMISSION = threading.Lock()
VTL_BUDGET = threading.Condition()
VTL_UNITS = 0


@contextmanager
def vtl_memory_slots(flow):
    # Measured 2000-veh/h episodes already exceed 18 GiB individually.
    # Higher demand therefore holds both permits, even with six CPU threads.
    global VTL_UNITS
    units = 2 if flow >= 2400 else 1
    with VTL_BUDGET:
        VTL_BUDGET.wait_for(lambda: VTL_UNITS + units <= 2)
        VTL_UNITS += units
    try:
        with HEAVY_VTL:
            yield
    finally:
        with VTL_BUDGET:
            VTL_UNITS -= units
            VTL_BUDGET.notify_all()


def invoke(args,name,gpu=None,heavy_vtl=False):
    env=dict(os.environ,**worker_environment(gpu))
    path=EVIDENCE/'logs'/(name+'.log');path.parent.mkdir(exist_ok=True)
    attempt=1
    while path.exists():
        attempt+=1;path=EVIDENCE/'logs'/f'{name}_attempt{attempt}.log'
    with path.open('x') as log:
        flow = int(float(args[args.index('--case')+1])) if heavy_vtl else 0
        with vtl_memory_slots(flow) if heavy_vtl else nullcontext():
            with ADMISSION:
                wait_for_memory()
                p=subprocess.Popen([sys.executable,'-u',str(ROOT/'scripts/stage11_benchmark.py'),*args],
                                   stdout=log,stderr=subprocess.STDOUT,env=env)
            p.wait()
    result=dict(job=name,returncode=p.returncode,log=str(path))
    print(json.dumps(result),flush=True)
    return result


def static_main():
    ap=argparse.ArgumentParser();ap.add_argument('--cpu-only',action='store_true');ap.add_argument('--gpu-only',action='store_true');ap.add_argument('--regression',action='store_true');a=ap.parse_args()
    label='cpu' if a.cpu_only else 'gpu' if a.gpu_only else 'all'
    if a.regression:label+='_regression'
    with ThreadPoolExecutor(max_workers=CPU_WORKERS) as cpu_pool, ThreadPoolExecutor(max_workers=len(GPU_IDS)) as gpu_pool:
        extra=['--regression'] if a.regression else []
        gpu_jobs=[] if a.cpu_only else [gpu_pool.submit(invoke,['--method','Ours','--shards','3','--shard',str(shard),*extra],f'Ours_gpu{gpu}',gpu) for shard,gpu in enumerate(GPU_IDS)]
        results=[]
        # Complete passive baselines before admitting any VTL workload.
        for methods in (('NonCoop-Rule','Signal-Control'),('VTL-Phase',)):
            jobs=[]
            for case in (() if a.gpu_only else CASES+SATURATION):
                for method in methods:
                    if (OUT/'scan'/case_name(case)/method/'complete.json').exists():continue
                    jobs.append(cpu_pool.submit(invoke,['--method',method,'--case',*map(str,case)],
                        # Measured low-flow gridlock also retains large histories.
                        # Keep all VTL episodes within the stricter two-job cap.
                        f'{method}_{case_name(case)}',None,method=='VTL-Phase'))
            for job in as_completed(jobs):
                results.append(job.result())
                write(EVIDENCE/f'batch_{label}_progress.json',results)
        for job in as_completed(gpu_jobs):
            results.append(job.result())
            write(EVIDENCE/f'batch_{label}_progress.json',results)
    write(EVIDENCE/f'batch_{label}_complete.json',results)
    if any(x['returncode'] for x in results):raise SystemExit(1)


def main():
    from scripts.stage11_dynamic import main as dynamic_main
    dynamic_main()


if __name__=='__main__':main()
