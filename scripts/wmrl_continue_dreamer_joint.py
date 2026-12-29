#!/usr/bin/env python3
"""Predeclared multi-episode joint-learning budget with periodic held-out curves.

Performance failures are measurements, not loop termination conditions. Only
data corruption, numerical errors, process failures or resource exhaustion stop
this runner. All checkpoints, raw interactions and failed evaluations survive.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from wmrl_train_dreamer_joint import ROOT, TRAIN, DEV, digest


def read(p): return json.loads(Path(p).read_text())


def write(p,d):
    p=Path(p);tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(d,indent=2,ensure_ascii=False,allow_nan=False)+'\n');tmp.replace(p)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--parent',type=Path,required=True)
    p.add_argument('--gpu',type=int,default=0)
    p.add_argument('--passes-per-stage',type=int,default=1)
    p.add_argument('--updates',type=int,default=512)
    p.add_argument('--resume',action='store_true')
    a=p.parse_args();out=a.output.resolve();parent=a.parent.resolve()
    if a.passes_per_stage<1 or a.updates<1:raise ValueError('Positive interaction and update budgets required')
    if not out.is_relative_to(ROOT/'outputs'): raise ValueError('Output must be in outputs')
    if not a.resume and out.exists(): raise FileExistsError(out)
    out.mkdir(exist_ok=a.resume)
    lock=(out/'runner.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if not a.resume:
        prior=read(parent/'protocol.json');status=read(parent/'status.json')
        if status['status']!='complete': raise ValueError('Parent must be finished')
        checkpoint=Path(status['checkpoint'])
        replay=[str((parent/f'collect_{i:02d}_s{seed}'/'replay.npz').resolve())
                for i,seed in enumerate(prior['train_seeds'])]
        # Same network, reward and 4A action contract. Continue optimizer,
        # normalization, slow value, replay and update counter from step 512.
        curriculum=[
            dict(name='easy_sparse_cooperative',flow=400,penetration=1.0,gate_enabled=False),
            dict(name='moderate_mostly_cooperative',flow=800,penetration=.8,gate_enabled=False),
            dict(name='dense_mixed_traffic',flow=1200,penetration=.4,gate_enabled=False),
            dict(name='high_demand_mixed_gate',flow=1400,penetration=.4,gate_enabled=True)]
        plan=[dict(seed=seed,stage=stage,pass_index=turn+1)
              for stage in range(len(curriculum)) for turn in range(a.passes_per_stage) for seed in sorted(TRAIN)]
        stride=len(TRAIN)*a.passes_per_stage
        spec={**prior,'purpose':'complexity_curriculum_joint_learning_predeclared_budget',
            'updates_per_iteration':a.updates,'gpu_index':a.gpu,
            'parent_run':str(parent),'parent_checkpoint':str(checkpoint),
            'parent_checkpoint_sha256':digest(checkpoint),'parent_joint_updates':status['joint_updates'],
            'initial_replay':[{'path':p,'sha256':digest(p)} for p in replay],
            'source_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
            'train_seeds':sorted(TRAIN),'passes_per_stage':a.passes_per_stage,
            'curriculum':curriculum,'plan':plan,
            'periodic_dev_seeds':[1070],'final_dev_seeds':sorted(DEV),
            'evaluation_after_episodes':[0,*range(stride,len(plan)+1,stride)],
            'difficulty_definition':'Increase arrival density, then HDV fraction; retain every movement, full road geometry and all safety checks. Stage 4 also opens the existing gate head consistently in learning and execution.',
            'curriculum_progression':'Predeclared experience budget per stage; early failed policies do not terminate learning. Stage changes do not constitute formal acceptance.',
            'performance_failure_stops_training':False,
            'replay_context':'official posterior-entry writeback; unique episode/frame addresses; persisted across workers',
            'context_retention':'latest and evaluation-milestone caches; all checkpoints/raw replay/metrics retained',
            'metrics':'one record per actual update, final pending wrapper output flushed',
            'budget_boundary':'This is a fixed first sustained budget, not a guarantee of convergence or formal promotion',
            'gate_enabled':False,'curriculum_stage':'complexity_curriculum'}
        spec['code_sha256']={p:digest(ROOT/p) for p in prior['code_sha256']}
        spec['code_sha256']['scripts/wmrl_continue_dreamer_joint.py']=digest(__file__)
        write(out/'protocol.json',spec)
        files=subprocess.check_output(['git','ls-files','-z'],cwd=ROOT).decode().split('\0')
        write(out/'source_manifest.json',{p:digest(ROOT/p) for p in files if p and (ROOT/p).is_file()})
        write(out/'environment.json',dict(python=sys.executable,gpu=a.gpu,version=sys.version))
        (out/'pip_freeze.txt').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True))
        (out/'gpu.txt').write_text(subprocess.check_output(['nvidia-smi'],text=True))
    spec=read(out/'protocol.json');frozen=read(out/'source_manifest.json')
    if any(not (ROOT/p).exists() or digest(ROOT/p)!=h for p,h in frozen.items()):
        raise RuntimeError('Frozen source differs; do not resume under different code')
    for p,h in spec['historical_weights_sha256'].items():
        if digest(ROOT/p)!=h: raise RuntimeError('Historical weight differs')
    checkpoint=Path(spec['parent_checkpoint']);replay=[Path(x['path']) for x in spec['initial_replay']]
    assert digest(checkpoint)==spec['parent_checkpoint_sha256']
    assert all(digest(x['path'])==x['sha256'] for x in spec['initial_replay'])
    cache=None;progress=[];curves=[];evaluated=set()
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=str(spec['gpu_index']),JAX_PLATFORMS='cuda',
        XLA_PYTHON_CLIENT_PREALLOCATE='false',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
        JAX_COMPILATION_CACHE_DIR=str(Path.home()/'.cache/traffic_dreamer_joint'))
    worker=ROOT/'scripts/wmrl_train_dreamer_joint.py'
    def worker_protocol(name,domain,gate_enabled):
        directory=out/'worker_protocols';directory.mkdir(exist_ok=True)
        path=directory/(name+'.json')
        value={**spec,**domain,'gate_enabled':gate_enabled}
        if path.exists():assert read(path)==value
        else:write(path,value)
        return path
    def phase(name,operation,*extra,protocol=None):
        directory=out/name;directory.mkdir(parents=True,exist_ok=True)
        done=directory/'done.json'
        if done.exists():
            item=read(done);result=Path(item['directory'])
            assert all(digest(result/k)==v for k,v in item['artifacts'].items())
            return result
        if shutil.disk_usage(out).free<3*1024**3: raise RuntimeError('Less than 3 GiB output space remains')
        attempt=directory/f'attempt_{len(list(directory.glob("attempt_*"))):03d}';attempt.mkdir()
        cmd=[sys.executable,'-u',str(worker),'--worker',operation,'--output',str(attempt),
            '--protocol',str(protocol or out/'protocol.json'),*map(str,extra)]
        write(attempt/'command.json',cmd)
        write(out/'status.json',dict(status='running',phase=name,completed_training_episodes=len(progress),
            joint_updates=spec['parent_joint_updates']+len(progress)*spec['updates_per_iteration'],
            planned_episodes=len(spec['plan']),planned_new_updates=len(spec['plan'])*spec['updates_per_iteration'],
            latest_checkpoint=str(checkpoint),pid=os.getpid(),promoted=False))
        print('START',name,flush=True)
        with (attempt/'stdout.log').open('w') as log:
            code=subprocess.run(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT).returncode
        if code: raise RuntimeError(f'Worker {name} failed with {code}; preserved {attempt}')
        keys=['checkpoint.pkl','update_audit.json','updates.jsonl'] if operation=='train' else ['replay.npz','replay.json','comparison.json']
        write(done,dict(directory=str(attempt),artifacts={k:digest(attempt/k) for k in keys}))
        print('COMPLETE',name,flush=True);return attempt
    def evaluate(count):
        nonlocal curves
        if count in evaluated:return
        stage=spec['plan'][max(count-1,0)]['stage']
        gate=spec['curriculum'][stage]['gate_enabled']
        cases=[(level,seed) for level in range(len(spec['curriculum'])) for seed in spec['periodic_dev_seeds']]
        if count==len(spec['plan']):
            cases+= [(len(spec['curriculum'])-1,seed) for seed in spec['final_dev_seeds']
                     if seed not in spec['periodic_dev_seeds']]
        for level,seed in cases:
            domain=spec['curriculum'][level]
            zspec=worker_protocol(f'zero_l{level}',domain,False)
            aspec=worker_protocol(f'eval_{count:03d}_l{level}',domain,gate)
            zero=phase(f'dev_zero_l{level}_s{seed}','collect','--checkpoint',spec['parent_checkpoint'],
                       '--seed',seed,'--mode','eval','--zero',protocol=zspec)
            actor=phase(f'eval_{count:03d}_l{level}_s{seed}','collect','--checkpoint',checkpoint,
                        '--seed',seed,'--mode','eval',protocol=aspec)
            curves.append(dict(training_episodes=count,updates=spec['parent_joint_updates']+count*spec['updates_per_iteration'],
                seed=seed,difficulty=level,domain=domain,gate_enabled=gate,
                checkpoint_sha256=digest(checkpoint),zero_directory=str(zero),actor_directory=str(actor),
                zero=read(zero/'comparison.json'),actor=read(actor/'comparison.json')))
            write(out/'development_curve.json',curves)
        evaluated.add(count)
    try:
        evaluate(0)
        for i,item in enumerate(spec['plan'],1):
            before=checkpoint
            domain=spec['curriculum'][item['stage']]
            protocol=worker_protocol(f'train_stage_{item["stage"]}',domain,domain['gate_enabled'])
            collected=phase(f'iteration_{i:03d}/collect_s{item["seed"]}','collect',
                '--checkpoint',checkpoint,'--seed',item['seed'],'--mode','train',protocol=protocol)
            meta=read(collected/'replay.json');replay.append(collected/'replay.npz')
            args=['--checkpoint',checkpoint]
            if cache:args+=['--context-cache',cache]
            update=phase(f'iteration_{i:03d}/update','train',*args,'--replay',*replay,protocol=protocol)
            audit=read(update/'update_audit.json')
            assert audit['after']['updates']-audit['before']['updates']==spec['updates_per_iteration']
            assert audit['context_records_refreshed']==spec['updates_per_iteration']*spec['batch_size']*spec['batch_length']
            checkpoint=update/'checkpoint.pkl';previous_cache=cache;cache=update/'context_cache'
            progress.append(dict(iteration=i,**item,collection=str(collected),update=str(update),
                before_checkpoint_sha256=digest(before),checkpoint_sha256=digest(checkpoint),
                interaction_frames=meta['frames'],pair_passed=meta['pair_supervision_passed'],
                termination_reason=meta['termination_reason'],hdv_action_slots=meta['hdv_action_slots']))
            write(out/'training_progress.json',progress)
            # Derived recurrent caches can be reconstructed from retained raw
            # replay and checkpoints. Keep milestone caches and the latest one.
            if previous_cache and i-1 not in spec['evaluation_after_episodes']:
                if previous_cache.exists():shutil.rmtree(previous_cache)
            if i in spec['evaluation_after_episodes']:evaluate(i)
        assert all(digest(ROOT/p)==h for p,h in frozen.items())
        write(out/'status.json',dict(status='complete',checkpoint=str(checkpoint),
            joint_updates=spec['parent_joint_updates']+len(progress)*spec['updates_per_iteration'],
            new_training_episodes=len(progress),new_observed_frames=sum(x['interaction_frames'] for x in progress),
            development_evaluations=len(curves),blind_test_used=False,promoted=False,
            budget_exhausted=True,method_failure_concluded=False))
    except Exception as error:
        write(out/'failure.json',dict(error=repr(error),time=time.time()))
        status=read(out/'status.json') if (out/'status.json').exists() else {}
        write(out/'status.json',dict(status,**{'status':'execution_error','error':repr(error),
            'method_failure_concluded':False,'promoted':False}))
        raise


if __name__=='__main__':main()
