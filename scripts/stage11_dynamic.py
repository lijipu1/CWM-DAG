"""Claim unstarted cases dynamically, alongside preserved legacy workers."""
from pathlib import Path
from collections import Counter
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.stage11_benchmark import CASES,REGRESSION,SATURATION,METHODS,OUT,EVIDENCE,case_name,write
from scripts.stage11_resources import protect_worker,worker_environment,available_memory_kb,MIN_AVAILABLE_KB

GPU_LIMIT=5
CPU_LIMIT=4


def running_workers():
    result=[]
    for p in Path('/proc').iterdir():
        if not p.name.isdigit():continue
        try:
            args=[a.decode() for a in (p/'cmdline').read_bytes().split(b'\0') if a]
            if not any(Path(a).name=='stage11_benchmark.py' for a in args[1:]):continue
            env=dict(v.decode().split('=',1) for v in (p/'environ').read_bytes().split(b'\0') if b'=' in v)
            result.append(dict(pid=int(p.name),method=args[args.index('--method')+1],
                gpu=env.get('CUDA_VISIBLE_DEVICES',''),args=args))
        except (OSError,ValueError,UnicodeError):pass
    return result


def choose_gpu(workers):
    counts=Counter(w['gpu'] for w in workers if w['gpu'])
    if sum(counts.values())>=GPU_LIMIT:return None
    choices=[g for g in (2,3,1) if counts[str(g)]<2]
    return min(choices,key=lambda g:counts[str(g)]) if choices else None


def is_alive(pid):
    try:
        state=next(line for line in Path(f'/proc/{pid}/status').read_text().splitlines() if line.startswith('State:'))
        return state.split()[1]!='Z'
    except FileNotFoundError:return False


def recover_inactive_claim(case,method,workers):
    d=OUT/'scan'/case_name(case)/method
    if not d.exists() or (d/'complete.json').exists():return
    start=d/'started.json'
    info=json.loads(start.read_text()) if start.exists() else {}
    if time.time()-info.get('time',d.stat().st_mtime)<60:return
    if info.get('worker_pid') and is_alive(info['worker_pid']):
        owner=next((w for w in workers if w['pid']==info['worker_pid']),None)
        if owner is not None and owner['method']==method:return
    if not info.get('worker_pid'):
        scratch=Path(info.get('scratch_path','/nonexistent-stage11-scratch'))
        # Old shard processes did not record their PID. Their live scratch
        # and matching method protect the claim until that process exits.
        if scratch.exists() and any(w['method']==method for w in workers):return
    shutil.rmtree(d)
    if info.get('scratch_path'):
        scratch=Path(info['scratch_path'])
        if scratch.parent==Path('/tmp/stage11_work'):shutil.rmtree(scratch,ignore_errors=True)


def main():
    protect_worker()
    parser=argparse.ArgumentParser()
    parser.add_argument('--cpu-only',action='store_true')
    parser.add_argument('--gpu-only',action='store_true')
    parser.add_argument('--cpu-limit',type=int,default=CPU_LIMIT)
    parser.add_argument('--profile-next-vtl',action='store_true')
    args=parser.parse_args()
    label='gpu' if args.gpu_only else 'cpu' if args.cpu_only else 'all'
    if not 1<=args.cpu_limit<=CPU_LIMIT:parser.error('CPU limit must be 1..4')
    expected=[(c,m) for c in CASES+SATURATION for m in METHODS]+[(c,'Ours') for c in REGRESSION]
    # Fast regression and far-end cases fill idle GPUs without waiting behind
    # a long static shard. Existing directories are atomic ownership claims.
    gpu_order=list(REGRESSION)+list(reversed(SATURATION))+list(reversed(CASES))
    attempts=Counter();children={};results=[]
    while True:
        for pid,(child,log,job) in list(children.items()):
            code=child.poll()
            if code is None:continue
            log.close();del children[pid]
            results.append(dict(case=job[0],method=job[1],pid=pid,returncode=code))
            write(EVIDENCE/f'dynamic_batch_{label}_progress.json',results)
        workers=running_workers()
        active_jobs={job for child,log,job in children.values()}
        for worker in workers:
            argv=worker['args']
            if '--case' in argv and ('--group' not in argv or argv[argv.index('--group')+1]=='scan'):
                i=argv.index('--case')
                active_jobs.add(((int(float(argv[i+1])),float(argv[i+2]),int(float(argv[i+3]))),worker['method']))
        def unclaimed(c,m):
            return (c,m) not in active_jobs and not (OUT/'scan'/case_name(c)/m).exists()
        relevant=[(c,m) for c,m in expected if not (args.cpu_only and m=='Ours') and not (args.gpu_only and m!='Ours')]
        missing=[(c,m) for c,m in relevant if not (OUT/'scan'/case_name(c)/m/'complete.json').exists()]
        if not missing and not children:
            write(EVIDENCE/f'dynamic_batch_{label}_complete.json',dict(expected=len(relevant),completed=len(relevant),jobs=results))
            return
        for c,m in missing:recover_inactive_claim(c,m,workers)
        if available_memory_kb()<MIN_AVAILABLE_KB:
            time.sleep(5);continue
        candidate=None;gpu=None
        if not args.gpu_only and sum(not w['gpu'] for w in workers)<args.cpu_limit:
            passive=[(c,m) for c,m in missing if m in ('NonCoop-Rule','Signal-Control')]
            cpu=passive if passive else [(c,m) for c,m in missing if m=='VTL-Phase']
            candidate=next(((c,m) for c,m in cpu if unclaimed(c,m)),None)
        if candidate is None and not args.cpu_only:
            gpu=choose_gpu(workers)
            if gpu is not None:
                candidate=next(((c,'Ours') for c in gpu_order if unclaimed(c,'Ours')),None)
        if candidate is None:
            time.sleep(2);continue
        case,method=candidate;key=(case_name(case),method);attempts[key]+=1
        if attempts[key]>3:raise RuntimeError(f'Repeated worker failure: {key}')
        logdir=EVIDENCE/'logs';logdir.mkdir(exist_ok=True)
        path=logdir/f'dynamic_{case_name(case)}_{method}_{time.time_ns()}.log'
        log=path.open('x')
        from scripts.stage11_native_ssm import launch_environment
        native_env=launch_environment()
        command=[sys.executable,'-u',str(ROOT/'scripts/stage11_benchmark.py'),
                 '--method',method,'--case',*map(str,case)]
        if args.profile_next_vtl and method=='VTL-Phase':
            command.insert(2,str(ROOT/'scripts/stage11_profile_worker.py'))
            args.profile_next_vtl=False
        child=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,
            env=dict(os.environ,**worker_environment(gpu if method=='Ours' else None),**native_env))
        children[child.pid]=(child,log,candidate)
        print(json.dumps(dict(started=child.pid,case=case,method=method,gpu=gpu)),flush=True)
        # Allow the child to publish its atomic claim before the next scan.
        time.sleep(1)


if __name__=='__main__':main()
