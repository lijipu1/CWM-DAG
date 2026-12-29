"""Stage 11 training, disjoint calibration and isolated per-case evaluation."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import argparse,json,os,subprocess,sys,threading,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage11_benchmark import OUT,EVIDENCE,write,case_name
from scripts.stage11_resources import protect_worker,worker_environment,wait_for_memory
from scripts.stage11_native_ssm import launch_environment
from scripts.stage11_m2_metrics import METHODS,REUSED
GPU_METHODS={'PPO','MAPPO','SAC','DreamerV3-Actor','Ours','A_NoOccWM'}
METRIC_SLOTS=threading.Semaphore(4)


def invoke(arguments,name,gpu=None,script='stage11_m2_benchmark.py'):
    wait_for_memory()
    path=EVIDENCE/'logs'/f'{name}_{time.time_ns()}.log';path.parent.mkdir(exist_ok=True)
    env=dict(os.environ,**worker_environment(gpu),**launch_environment())
    with path.open('x') as f:
        result=subprocess.run([sys.executable,'-u',str(ROOT/'scripts'/script),*arguments],
                              stdout=f,stderr=subprocess.STDOUT,env=env,cwd=ROOT)
    if result.returncode:raise RuntimeError(f'{name} failed; see {path}')
    return dict(job=name,returncode=0,log=str(path))


def episode(job,gpu):
    case,method,group=job;target=OUT/group/case_name(case)/method
    if not (target/'complete.json').exists():
        if target.exists():
            import shutil
            info=json.loads((target/'started.json').read_text()) if (target/'started.json').exists() else {}
            if info.get('worker_pid') and Path(f"/proc/{info['worker_pid']}").exists():
                raise RuntimeError(f'Case is still owned by a live worker: {target}')
            scratch=Path(info.get('scratch_path','/nonexistent-stage11'))
            if scratch.parent==Path('/tmp/stage11_work'):shutil.rmtree(scratch,ignore_errors=True)
            shutil.rmtree(target)
        invoke(['--method',method,'--case',*map(str,case),'--group',group],
               f'{group}_{case_name(case)}_{method}',gpu)
    if group=='m2_sota':
        with METRIC_SLOTS:
            invoke(['--method',method,'--case',*map(str,case)],
                   f'm2_metrics_{case_name(case)}_{method}',script='stage11_m2_metrics.py')
    return dict(case=case,method=method,group=group)


def matrix(jobs,cpu_workers=4,gpu_devices=(1,2,3)):
    import queue
    cpu=queue.Queue();gpu_jobs=queue.Queue();results=[]
    for job in jobs:(gpu_jobs if job[1] in GPU_METHODS else cpu).put(job)
    lock=threading.Lock()
    def worker(jobs,device):
        while True:
            try:job=jobs.get_nowait()
            except queue.Empty:return
            result=episode(job,device)
            with lock:
                results.append(result);write(EVIDENCE/'m2_batch_progress.json',results)
    # One process per physical GPU avoids sequential XLA accumulation and
    # leaves each V100's memory budget independent. Four compact CPU workers.
    assert 1<=cpu_workers<=4 and gpu_devices and set(gpu_devices)<=set((1,2,3))
    assert len(set(gpu_devices))==len(gpu_devices)
    with ThreadPoolExecutor(max_workers=cpu_workers+len(gpu_devices)) as pool:
        futures=[pool.submit(worker,cpu,None) for _ in range(cpu_workers)]
        futures.extend(pool.submit(worker,gpu_jobs,g) for g in gpu_devices)
        for future in as_completed(futures):future.result()
    return results


def main():
    protect_worker()
    ap=argparse.ArgumentParser();ap.add_argument('--phase',choices=('train','calibrate','evaluate','all'),default='all');a=ap.parse_args()
    from scripts.stage11_m2_plan import build
    build();plan=json.loads((EVIDENCE/'m2_plan.json').read_text())
    from scripts.stage11_opportunities import freeze
    for case in plan['evaluation']:freeze(tuple(case))
    if a.phase in ('all','train'):
        with ThreadPoolExecutor(max_workers=3) as pool:
            futures=[]
            for gpu,method in zip((1,2,3),('PPO','MAPPO','SAC')):
                if not (EVIDENCE/'rl_training'/method/'complete.json').exists():
                    futures.append(pool.submit(invoke,['--method',method,'--train'],f'm2_training_{method}',gpu))
            for future in as_completed(futures):future.result()
    if a.phase in ('all','calibrate'):
        matrix([(tuple(c),m,'m2_calibration') for c in plan['calibration'] for m in ('NonCoop-Rule','Ours')])
        invoke([], 'm2_conformal',script='stage11_conformal.py')
    if a.phase in ('all','evaluate'):
        from scripts.stage11_m2_freeze import freeze
        freeze()
        jobs=[(tuple(c),m,'m2_sota') for c in plan['evaluation'] for m in METHODS if m not in REUSED]
        matrix(jobs)
        invoke([], 'm2_latency',script='stage11_latency.py')
        invoke(['--workers','4'],'m2_metrics',script='stage11_m2_metrics.py')
        invoke([],'m2_integrity',script='stage11_m2_integrity.py')


if __name__=='__main__':
    from scripts.stage11_monitor import ResourceMonitor
    with ResourceMonitor(EVIDENCE/'m2_resource_samples.jsonl'):main()
