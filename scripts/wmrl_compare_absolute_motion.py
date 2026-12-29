#!/usr/bin/env python3
"""Isolate one additional absolute-motion loss in the complete v12 experiment.

Every original training operation is AST-checked. Independent inference uses
the original frozen v12 tree, so its audits can be compared without exceptions.
"""
from pathlib import Path
import argparse,ast,hashlib,json,os,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.wmrl_atomic_json import write
from scripts.wmrl_verify_optimizer_control import compare_numeric

CHANGED={'scripts/wmrl_adapt_action_dynamics.py','src/wmrl/action_response.py'}
SCOPE='Both branches and every real-live initial entity; fixed parent distance/speed scales; original physical/control/effect/survival/factual terms and selection unchanged'


def verify_protocols(before,after):
    changed={k for k in before.keys()|after.keys() if before.get(k)!=after.get(k)}
    if changed!={'code_sha256','absolute_motion_weight','absolute_motion_scope'}:
        raise ValueError('Uncontrolled motion-loss protocol differences: '+str(sorted(changed)))
    if before.get('absolute_motion_weight',0.)!=0. or after['absolute_motion_weight']!=1. or after['absolute_motion_scope']!=SCOPE:
        raise ValueError('Only the predeclared unit-weight auxiliary is allowed')
    old,new=before['code_sha256'],after['code_sha256']
    if old.keys()!=new.keys() or {k for k in old if old[k]!=new[k]}!=CHANGED:
        raise ValueError('Only the objective and its explicit trainer option may change')
    return sorted(changed)


def verify_training_change(before,after):
    """Remove only auxiliary plumbing; the complete original trainer must remain."""
    def auxiliary(node):
        return isinstance(node,ast.Attribute) and isinstance(node.value,ast.Name) and node.value.id=='a' and node.attr=='absolute_motion_weight'
    class RemoveAuxiliary(ast.NodeTransformer):
        def visit_Expr(self,node):
            c=node.value
            if isinstance(c,ast.Call) and isinstance(c.func,ast.Attribute) and c.func.attr=='add_argument' and c.args and isinstance(c.args[0],ast.Constant) and c.args[0].value=='--absolute-motion-weight':
                return None
            return self.generic_visit(node)
        def visit_If(self,node):
            if any(auxiliary(n) for n in ast.walk(node.test)):return None
            return self.generic_visit(node)
        def visit_Call(self,node):
            if isinstance(node.func,ast.Attribute) and isinstance(node.func.value,ast.Name) and node.func.value.id=='R' and node.func.attr=='response_loss':
                node.args=[n for n in node.args if not auxiliary(n)]
                node.keywords=[n for n in node.keywords if n.arg!='absolute_motion_weight']
            return self.generic_visit(node)
    old=ast.dump(ast.parse(before),include_attributes=False)
    new=ast.dump(RemoveAuxiliary().visit(ast.parse(after)),include_attributes=False)
    if old!=new:raise ValueError('Original trainer operations were changed')


def verify_inference_change(before,after):
    # No import, global, class or forward function may differ. The loss itself
    # has a separate complete real-batch gradient parity certificate.
    nodes=lambda s:[ast.dump(n,include_attributes=False) for n in ast.parse(s).body
        if not (isinstance(n,ast.FunctionDef) and n.name in ('response_loss','absolute_motion_error'))]
    if nodes(before)!=nodes(after):raise ValueError('Forward inference changed')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('baseline-queue','baseline-comparison','wait-state','audit-root','preflight','environment','arrival','output'):
        ap.add_argument('--'+name,type=Path,required=True)
    a=ap.parse_args();a.audit_root=a.audit_root.resolve()
    queue=a.output.with_name(a.output.name+'_queue_state.json')
    comparison_path=a.output.with_name(a.output.name+'_comparison_state.json')
    log_path=a.output.with_suffix('.log')
    if any(p.exists() for p in (a.output,queue,comparison_path,log_path)):raise FileExistsError(a.output)
    load=lambda p:json.loads(p.read_text())
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    control=load(a.baseline_comparison);command=list(control['command'])
    baseline=Path(command[command.index('--output')+1]);before=load(baseline/'protocol.json')
    if Path(command[1]).resolve().parents[1]!=a.audit_root:raise ValueError('Use the actual original training/inference tree')
    if (before['steps'],before['factual_batch'],before['response_batch'],before['response_horizon'],before['response_mean_weight'],before['balance_response_gradients'])!=(4000,2,8,20,.5,False):
        raise ValueError('Full original v12 budget and objectives required')
    actual={n:sha(ROOT/n) for n in before['code_sha256']}
    verify_protocols(before,dict(before,code_sha256=actual,absolute_motion_weight=1.,absolute_motion_scope=SCOPE))
    if any(sha(a.audit_root/n)!=h for n,h in before['code_sha256'].items()):raise ValueError('Original tree changed')
    verify_training_change((a.audit_root/'scripts/wmrl_adapt_action_dynamics.py').read_text(),(ROOT/'scripts/wmrl_adapt_action_dynamics.py').read_text())
    verify_inference_change((a.audit_root/'src/wmrl/action_response.py').read_text(),(ROOT/'src/wmrl/action_response.py').read_text())
    probe=load(a.preflight)
    if probe['status']!='complete' or len(probe['batches'])!=8 or probe['legacy_loss_metric_gradient_arrays_byte_equal']<=0 or not probe['prediction_function_ast_equal']:
        raise ValueError('Complete eight-batch gradient/forward parity required')
    if probe['model_sha256']!=before['parent_sha256'] or probe['protocol_sha256']!=sha(baseline/'protocol.json') or probe['absolute_motion_weight']!=1.:
        raise ValueError('Probe used different model, data or auxiliary weight')
    for n,h in actual.items():
        if n.startswith('src/wmrl/') and probe['source_sha256'][n]!=h:raise ValueError('Probe source differs: '+n)
    if probe['original_source_sha256']!=before['code_sha256']['src/wmrl/action_response.py']:raise ValueError('Probe original loss differs')
    parent=Path(command[command.index('--parent')+1])
    if sha(parent)!=before['parent_sha256']:raise ValueError('Common parent changed')
    files=[Path(__file__),ROOT/'scripts/wmrl_atomic_json.py',ROOT/'scripts/wmrl_verify_optimizer_control.py',
        a.preflight,a.environment,parent,a.arrival,baseline/'protocol.json',*[ROOT/n for n in actual],
        *[a.audit_root/n for n in actual],a.audit_root/'scripts/wmrl_audit_fixed_dynamics.py',
        a.audit_root/'scripts/wmrl_audit_action_responses.py',a.audit_root/'scripts/wmrl_atomic_json.py']
    frozen_hashes={str(p.resolve()):sha(p) for p in files}
    command[1]=str(ROOT/'scripts/wmrl_adapt_action_dynamics.py')
    command[command.index('--output')+1]=str(a.output.resolve());command+=['--absolute-motion-weight','1']
    state=dict(status='waiting_for_complete_controls',command=command,baseline=str(baseline),source_sha256=frozen_hashes,
        wait_states=[str(a.baseline_queue),str(a.wait_state)],original_trainer_ast_preserved=True,forward_ast_preserved=True,
        predeclared_models=['final_model.pkl','selected_model.pkl'],draws=8,absolute_motion_weight=1.,
        scope=__doc__,actor_trained=False,joint_qualified=False,formal_acceptance_evaluated=False)
    save=lambda:write(queue,state)
    def frozen():
        if any(sha(Path(p))!=h for p,h in frozen_hashes.items()):raise ValueError('Frozen input changed')
    save();comparison=None;deadline=time.monotonic()+43200
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='2',XLA_PYTHON_CLIENT_PREALLOCATE='false',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    try:
        while True:
            waiting=[load(p) for p in (a.baseline_queue,a.wait_state)]
            if any(r['status']=='failed' for r in waiting):raise RuntimeError('Preceding control failed operationally')
            if all(r['status']=='complete' for r in waiting):break
            if time.monotonic()>deadline:raise TimeoutError('Preceding complete controls unavailable')
            time.sleep(5)
        if load(a.baseline_comparison)['status']!='complete':raise ValueError('Baseline comparison incomplete')
        frozen()
        packages=json.loads(subprocess.check_output([command[0],'-c','import json,importlib.metadata as m;print(json.dumps(sorted([[d.metadata["Name"],d.version] for d in m.distributions()])))'],env=env,text=True))
        if packages!=load(a.environment)['packages']:raise ValueError('GPU environment changed')
        gpu=subprocess.check_output(['nvidia-smi','--id=2','--query-gpu=uuid,name','--format=csv,noheader'],text=True).strip()
        if 'GPU-33a272d8-8284-b6c9-5284-40b328b5674e' not in gpu:raise ValueError('GPU2 identity changed')
        state.update(status='waiting_for_memory',gpu=gpu,packages_exactly_equal=True);save()
        while True:
            available=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))
            if available>=85*1024**2:break
            if time.monotonic()>deadline:raise TimeoutError('Insufficient memory for complete model')
            time.sleep(5)
        frozen();state.update(status='running',active_stage='training');save()
        comparison=dict(status='running',command=command,baseline=str(baseline),steps=4000,equal_steps_and_examples=True,
            factual_windows=4000,response_examples=16000,started_at=time.time(),available_host_memory_kib_at_start=available,
            actor_trained=False,joint_qualified=False,formal_acceptance_evaluated=False)
        write(comparison_path,comparison)
        with log_path.open('x') as log:subprocess.run(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        changed=verify_protocols(before,load(a.output/'protocol.json'))
        def original_metrics(value):
            return {k:original_metrics(v) for k,v in value.items() if k!='absolute_motion'} if isinstance(value,dict) else value
        initial={n:compare_numeric(load(baseline/n),original_metrics(load(a.output/n)),rtol=5e-6)
            for n in ('initial_held.json','initial_held_domains.json')}
        frozen();comparison.update(status='complete',finished_at=time.time(),controlled_differences=changed,
            initial_numeric_verification=initial,candidate_report=load(a.output/'response_report.json'))
        write(comparison_path,comparison);state.update(active_stage='independent_audit');save()
        audit=[command[0],str(a.audit_root/'scripts/wmrl_audit_fixed_dynamics.py'),'--training-state',str(comparison_path),
            '--parent',str(parent),'--responses',*before['sources']['responses'],'--arrival',str(a.arrival),'--output-prefix',str(a.output)]
        with a.output.with_name(a.output.name+'_independent_audit_queue.log').open('x') as log:
            subprocess.run(audit,cwd=a.audit_root,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        frozen();state.update(status='complete');save()
    except BaseException as error:
        if comparison is not None and comparison['status']=='running':
            comparison.update(status='failed',error=repr(error));write(comparison_path,comparison)
        state.update(status='failed',error=repr(error));save();raise


if __name__=='__main__':main()
