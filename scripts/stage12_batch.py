"""Bounded shared-queue dispatch for frozen evaluation; resume completed cases."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,ProcessPoolExecutor
from queue import Queue,Empty
import argparse,json,os,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage12_benchmark import OUT,EVIDENCE,CASES,METHODS,case_name,sha,write
from scripts.stage11_resources import protect_worker,wait_for_memory,worker_environment
from scripts.stage12_resources import ResourceMonitor,worker_admission
ACCELERATED={'CWM-DAG','PPO','MAPPO','SAC','DreamerV3-Actor','A_NoOccWM'}
CPU_WORKERS=24


def cache_metrics(job):
    wait_for_memory()
    from scripts.stage12_m2_metrics import individual
    record=individual(job)
    assert record is not None
    return dict(case=record['case'],method=record['method'],cached=True)


def invoke(case,method,group,device=None):
    from scripts.stage11_native_ssm import launch_environment
    target=OUT/group/case_name(case)/method
    if (target/'complete.json').exists():
        result=json.loads((target/'complete.json').read_text())
        assert result['controller_sha256']==sha(ROOT/'src/control/conflict_gap_controller.py')
        return dict(case=case,method=method,returncode=0,reused=True)
    if target.exists():
        # Failed evidence is retained, and a retry receives a new claim.
        backup=OUT/'interrupted_evaluation'/group/case_name(case)/(method+'_'+str(time.time_ns()))
        backup.parent.mkdir(parents=True,exist_ok=True);target.rename(backup)
    script='stage12_benchmark.py' if group=='scan' else 'stage12_m2_benchmark.py'
    log=EVIDENCE/'logs'/f'{group}_{case_name(case)}_{method}_{time.time_ns()}.log'
    env=dict(os.environ,**worker_environment(device),**launch_environment())
    with log.open('x') as f,worker_admission(device):
        child=subprocess.Popen([sys.executable,'-u',str(ROOT/'scripts'/script),
            '--method',method,'--case',*map(str,case),'--group',group],env=env,stdout=f,stderr=subprocess.STDOUT)
    code=child.wait()
    return dict(case=case,method=method,returncode=code,log=str(log.relative_to(ROOT)),reused=False)


def matrix(group):
    if group=='scan':return [(c,m) for c in CASES for m in METHODS]
    if group=='m2_calibration':
        cases=json.loads((EVIDENCE/'audit_plan.json').read_text())['calibration']
        return [(tuple(c),m) for c in cases for m in ('NonCoop-Rule','CWM-DAG')]
    from scripts.stage12_m2_metrics import METHODS as ALL,REUSED
    cases=json.loads((EVIDENCE/'m2_plan.json').read_text())['evaluation']
    return [(tuple(c),m) for c in cases for m in ALL if m not in REUSED]


def main():
    protect_worker();wait_for_memory()
    parser=argparse.ArgumentParser();parser.add_argument('--group',choices=('scan','m2_sota','m2_calibration'),required=True)
    args=parser.parse_args()
    # The second block also keeps four metric processes resident. Reserve their
    # RAM explicitly instead of copying the simulation-only first-block width.
    cpu_workers=12 if args.group=='m2_sota' else CPU_WORKERS
    frozen=json.loads((EVIDENCE/'frozen_before_eval.json').read_text())
    assert all(sha(ROOT/p)==h for p,h in frozen['files'].items())
    queues={False:Queue(),True:Queue()};results=[];metric_futures=[]
    metric_pool=None
    if args.group=='m2_sota':
        from scripts.stage12_metric_pool import MemoryGuardedPool
        metric_pool=MemoryGuardedPool(max_workers=4)
    for case,method in matrix(args.group):queues[method in ACCELERATED].put((case,method))
    def consume(device):
        queue=queues[device is not None];local=[]
        while True:
            try:case,method=queue.get_nowait()
            except Empty:break
            item=invoke(case,method,args.group,device);local.append(item)
            if metric_pool is not None and item['returncode']==0:
                metric_futures.append(metric_pool.submit(cache_metrics,(case,method)))
            print(json.dumps(item),flush=True)
        return local
    with ResourceMonitor(EVIDENCE/'resource_samples.jsonl'):
        with ThreadPoolExecutor(max_workers=cpu_workers+6) as pool:
            futures=[pool.submit(consume,d) for d in [None]*cpu_workers+[1,2,3,1,2,3]]
            for future in futures:results.extend(future.result())
        if metric_pool is not None:
            try:
                for future in metric_futures:future.result()
            finally:metric_pool.shutdown()
    write(EVIDENCE/(args.group+'_processes.json'),dict(results=results,
        all_processes_succeeded=all(r['returncode']==0 for r in results)))
    assert all(r['returncode']==0 for r in results),'Evaluation failures are preserved in logs'


if __name__=='__main__':main()
