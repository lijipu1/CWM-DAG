#!/usr/bin/env python3
"""Isolate the physical obstacle graph after the complete expanded-data control.

Reuse its exact trainer, data, sampling, steps, and predeclared final/selected
audits. A separately frozen source tree carries only the explicit v12 graph.
"""
from pathlib import Path
import argparse,hashlib,json,os,pickle,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.wmrl_atomic_json import write
from scripts.wmrl_verify_optimizer_control import compare_numeric

GRAPH_FILES={'src/wmrl/graph.py','src/wmrl/rssm.py','src/wmrl/causal_rewards.py',
             'src/wmrl/rssm_training.py','src/wmrl/policy_runtime.py'}
MARKER='noncooperative_obstacles_v1'


def verify_protocols(before,after):
    changed={k for k in before.keys()|after.keys() if before.get(k)!=after.get(k)}
    if changed!={'parent_sha256','code_sha256'}:
        raise ValueError('Uncontrolled graph comparison differences: '+str(sorted(changed)))
    old,new=before['code_sha256'],after['code_sha256']
    if old.keys()!=new.keys() or {k for k in old if old[k]!=new[k]}!=GRAPH_FILES:
        raise ValueError('Only the complete graph schema implementation may change')
    return sorted(changed)


def verify_parent(before,after):
    old,new=before['params'],after['params']
    if before['policy_kind']!='entity_graph_recorded_clock_rssm_v11' or after['policy_kind']!='entity_graph_noncooperative_obstacle_rssm_v12':
        raise ValueError('Require explicit v11 to v12 migration')
    if set(new)!=set(old)|{MARKER} or new[MARKER].shape!=() or float(new[MARKER])!=1.:
        raise ValueError('Incorrect graph schema marker')
    for k,v in old.items():
        if v.shape!=new[k].shape or v.dtype!=new[k].dtype or v.tobytes()!=new[k].tobytes():
            raise ValueError('Original network parameter changed: '+k)
    for k in ('mean','scale'):
        if before[k].dtype!=after[k].dtype or before[k].shape!=after[k].shape or before[k].tobytes()!=after[k].tobytes():
            raise ValueError('Original normalization changed')
    if before['modulator']!=after['modulator'] or after.get('joint_qualified') is not False:
        raise ValueError('Migration must preserve modulation and invalidate qualification')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('baseline-queue','training-root','parent','preflight','baseline-environment','arrival','output'):
        ap.add_argument('--'+name,type=Path,required=True)
    a=ap.parse_args();a.training_root=a.training_root.resolve()
    queue_path=a.output.with_name(a.output.name+'_queue_state.json')
    comparison_path=a.output.with_name(a.output.name+'_comparison_state.json')
    log_path=a.output.with_suffix('.log')
    if any(p.exists() for p in (a.output,queue_path,comparison_path,log_path)):raise FileExistsError(a.output)
    source_files=[Path(__file__),ROOT/'scripts/wmrl_atomic_json.py',ROOT/'scripts/wmrl_verify_optimizer_control.py',
        a.training_root/'scripts/wmrl_adapt_action_dynamics.py',a.training_root/'scripts/wmrl_audit_fixed_dynamics.py',
        a.training_root/'scripts/wmrl_audit_action_responses.py',a.training_root/'scripts/wmrl_atomic_json.py',
        a.training_root/'src/control/conflict_gap_controller.py',*sorted((a.training_root/'src/wmrl').glob('*.py'))]
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    hashes={str(p):sha(p) for p in source_files}
    state=dict(status='waiting_for_expanded_control',baseline_queue=str(a.baseline_queue),training_root=str(a.training_root),
        source_sha256=hashes,parent_sha256=sha(a.parent),arrival_sha256=sha(a.arrival),
        predeclared_models=['final_model.pkl','selected_model.pkl'],draws=8,
        scope='Only explicit physical obstacle graph changes; same complete expanded data and original batch8 trainer',
        actor_trained=False,joint_qualified=False,formal_acceptance_evaluated=False)
    save=lambda:write(queue_path,state)
    def frozen():
        if any(sha(Path(p))!=h for p,h in hashes.items()) or sha(a.parent)!=state['parent_sha256'] or sha(a.arrival)!=state['arrival_sha256']:
            raise ValueError('Frozen experiment inputs changed')
    save();deadline=time.monotonic()+28800
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='2',XLA_PYTHON_CLIENT_PREALLOCATE='false',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    comparison=None
    try:
        while True:
            control_queue=json.loads(a.baseline_queue.read_text())
            if control_queue['status']=='failed':raise RuntimeError('Expanded control failed')
            if control_queue['status']=='complete' and a.preflight.exists():break
            if time.monotonic()>deadline:raise TimeoutError('Expanded control/legacy parity incomplete')
            time.sleep(5)
        frozen()
        train_stage=next(s for s in control_queue['stages'] if s['name']=='training')
        baseline=Path(train_stage['command'][train_stage['command'].index('--output')+1])
        control=json.loads(baseline.with_name(baseline.name+'_comparison_state.json').read_text())
        if control['status']!='complete':raise ValueError('Complete expanded control required')
        before=json.loads((baseline/'protocol.json').read_text());command=list(control['command'])
        original_root=Path(command[1]).resolve().parents[1]
        if any(sha(original_root/n)!=h for n,h in before['code_sha256'].items()):raise ValueError('Original control source changed')
        actual={n:sha(a.training_root/n) for n in before['code_sha256']}
        verify_protocols(before,dict(before,code_sha256=actual,parent_sha256=state['parent_sha256']))
        parity=json.loads(a.preflight.read_text())
        if not parity['all_arrays_byte_equal'] or not any(r['sha256']==before['parent_sha256'] for r in parity['models']):
            raise ValueError('Original v11 parent lacks exact legacy parity')
        if any(actual.get(n)!=h for n,h in parity['source_sha256']['candidate'].items()):
            raise ValueError('Legacy parity source differs from the candidate model')
        old_parent=Path(command[command.index('--parent')+1])
        if sha(old_parent)!=before['parent_sha256']:raise ValueError('Original parent changed')
        verify_parent(pickle.loads(old_parent.read_bytes()),pickle.loads(a.parent.read_bytes()))
        package_code='import json,importlib.metadata as m;print(json.dumps(sorted([[d.metadata["Name"],d.version] for d in m.distributions()])))'
        packages=json.loads(subprocess.check_output([command[0],'-c',package_code],env=env,text=True))
        if packages!=json.loads(a.baseline_environment.read_text())['packages']:raise ValueError('GPU environment changed')
        gpu=subprocess.check_output(['nvidia-smi','--id=2','--query-gpu=index,name,uuid,driver_version,memory.total','--format=csv,noheader'],text=True).strip()
        if 'GPU-33a272d8-8284-b6c9-5284-40b328b5674e' not in gpu:raise ValueError('GPU2 identity changed')
        state.update(status='waiting_for_memory',gpu=gpu,packages_exactly_equal=True,legacy_parity_sha256=sha(a.preflight));save()
        while True:
            available=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))
            if available>=85*1024**2:break
            if time.monotonic()>deadline:raise TimeoutError('Insufficient memory for complete model')
            time.sleep(5)
        frozen();command[1]=str(a.training_root/'scripts/wmrl_adapt_action_dynamics.py')
        command[command.index('--parent')+1]=str(a.parent.resolve());command[command.index('--output')+1]=str(a.output.resolve())
        comparison=dict(status='running',baseline=str(baseline),command=command,source_sha256=hashes,
            started_at=time.time(),available_host_memory_kib_at_start=available,
            equal_steps_and_examples=True,steps=before['steps'],factual_windows=(before['steps']+1)//2*before['factual_batch'],
            response_examples=before['steps']//2*before['response_batch'],actor_trained=False,joint_qualified=False,formal_acceptance_evaluated=False)
        write(comparison_path,comparison);state.update(status='running',active_stage='training');save()
        with log_path.open('x') as log:
            subprocess.run(command,cwd=a.training_root,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        after=json.loads((a.output/'protocol.json').read_text());changed=verify_protocols(before,after)
        zeros=lambda d:{n:{k:r[k] for k in ('zero_control','zero_effect','zero_motion')} for n,r in d.items()}
        target_check=compare_numeric(zeros(json.loads((baseline/'initial_held_domains.json').read_text())),
            zeros(json.loads((a.output/'initial_held_domains.json').read_text())))
        frozen();comparison.update(status='complete',finished_at=time.time(),controlled_differences=changed,
            target_numeric_verification=target_check,candidate_report=json.loads((a.output/'response_report.json').read_text()))
        write(comparison_path,comparison);state.update(active_stage='independent_audit');save()
        audit=[command[0],str(a.training_root/'scripts/wmrl_audit_fixed_dynamics.py'),'--training-state',str(comparison_path),
            '--parent',str(a.parent),'--responses',*before['sources']['responses'],'--arrival',str(a.arrival),'--output-prefix',str(a.output)]
        with a.output.with_name(a.output.name+'_independent_audit_queue.log').open('x') as log:
            subprocess.run(audit,cwd=a.training_root,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        frozen();state.update(status='complete');save()
    except BaseException as error:
        if comparison is not None and comparison['status']=='running':
            comparison.update(status='failed',error=repr(error));write(comparison_path,comparison)
        state.update(status='failed',error=repr(error));save();raise


if __name__=='__main__':main()
