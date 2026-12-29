#!/usr/bin/env python3
"""Expand only verified intervention histories in the original full reward fit."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.wmrl_atomic_json import write


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def verify_protocols(before,after):
    allowed={'intervention_cache','intervention_cache_verification','training_denominators','domain_training_zero_mse'}
    changed={k for k in before.keys()|after.keys() if before.get(k)!=after.get(k)}
    if changed!=allowed:raise ValueError('Uncontrolled reward comparison differences: '+str(sorted(changed)))
    old,new=before['intervention_cache_verification'],after['intervention_cache_verification']
    if new['cases']<=old['cases'] or new['rows']<=old['rows'] or not set(old['seeds'])<=set(new['seeds']):
        raise ValueError('Every original training case/seed must remain')
    for key in ('domain_training_zero_mse',):
        if before[key][:2]!=after[key][:2]:raise ValueError('Original factual domain statistics changed')
    if before['training_denominators']['population'][:2]!=after['training_denominators']['population'][:2]:
        raise ValueError('Original factual population changed')
    if after['training_denominators']['rows']-before['training_denominators']['rows']!=new['rows']-old['rows']:
        raise ValueError('Training row increase differs from the verified expansion')
    return sorted(changed)


def verify_extension(report,before,cache_protocol):
    required=('all_original_rows_byte_equal','all_input_hashes_verified','response_held_rows_excluded','all_fitting_outcomes_retained')
    if report['status']!='complete' or not all(report.get(k) is True for k in required):
        raise ValueError('Complete byte-verified training extension required')
    for key in ('cases','rows','cache_sha256'):
        if report['old_'+key]!=before['intervention_cache_verification'][key] or report['new_'+key]!=cache_protocol[key]:
            raise ValueError('Cache extension certificate differs: '+key)
    compatibility=report['source_compatibility']
    if not compatibility['feature_target_sampling_source_files_byte_equal'] or not compatibility['only_used_eligibility_guard_ast_equal']:
        raise ValueError('Numerical extraction and used eligibility guard must remain identical')


def verify_wait_resume(previous,command,output,previous_pid):
    """A resource-only restart is legal before any training process/output exists."""
    if previous.get('status')!='waiting_for_memory' or previous.get('command')!=command:
        raise ValueError('Only the identical, not-yet-started memory wait may resume')
    if output.exists() or output.with_suffix('.log').exists() or previous_pid is None or previous_pid<=1:
        raise ValueError('Training has started or the prior waiting process is unidentified')
    try:os.kill(previous_pid,0)
    except ProcessLookupError:pass
    else:raise ValueError('The prior waiting process is still alive')
    if any(sha(p)!=h for p,h in previous['frozen_sha256'].items()):
        raise ValueError('Original queued inputs changed')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('source-root','control','readout','intervention-cache','verification','wait-state','environment','output'):
        ap.add_argument('--'+name,type=Path,required=True)
    ap.add_argument('--minimum-memory-gib',type=int,choices=(85,100),default=100)
    ap.add_argument('--resume-wait-pid',type=int,help='Explicitly resume only a terminated pre-training memory waiter; preserve its exact command and inputs')
    a=ap.parse_args();a.source_root=a.source_root.resolve()
    state_path=a.output.with_name(a.output.name+'_control_state.json')
    if a.output.exists() or (state_path.exists() and a.resume_wait_pid is None):raise FileExistsError(a.output)
    if a.resume_wait_pid is not None and not state_path.exists():raise ValueError('Original waiting state required')
    previous_bytes=state_path.read_bytes() if a.resume_wait_pid is not None else None
    previous=json.loads(previous_bytes) if previous_bytes is not None else None
    before=json.loads((a.control/'protocol.json').read_text())
    if (before['steps'],before['seed'],before['lr'],before['batch'],before['prediction_loss_weight'],
        before['seed_balanced_weight'],before['unbiased_event_sampling'],before['preserve_normalization'],
        before['freeze_conditional_cost'])!=(5000,7937,.0001,2048,.25,0.,True,True,False):
        raise ValueError('Original complete preserved-normalization control required')
    original_root=a.control.resolve().parents[2]
    absolute=lambda s:str((Path(s) if Path(s).is_absolute() else original_root/s).resolve())
    expected=dict(before)
    for name in ('old_cache','cache_from'):expected[name]=absolute(expected[name])
    source=a.source_root/'scripts/wmrl_adapt_policy_readout.py'
    hashes={n:sha(a.source_root/n) for n in before['source_sha256']}
    if hashes!=before['source_sha256']:raise ValueError('All five numerical training sources must be byte-identical')
    if sha(a.readout)!=before['parent_readout_sha256']:raise ValueError('Common parent changed')
    certificate=json.loads(a.verification.read_text());cache=json.loads((a.intervention_cache/'protocol.json').read_text())
    verify_extension(certificate,before,cache)
    # The strict original loader still checks the entire current source module.
    # Only its unchanged eligibility function is called by reward extraction.
    extraction_hashes={n:sha(a.source_root/n) for n in cache['source_sha256']}
    if extraction_hashes!=cache['source_sha256']:raise ValueError('Expanded extraction sources differ')
    frozen_files={str(a.source_root/n):h for n,h in (hashes|extraction_hashes).items()}
    for path in (Path(__file__),ROOT/'scripts/wmrl_atomic_json.py',a.readout,a.verification,
                 a.control/'protocol.json',a.intervention_cache/'protocol.json'):
        frozen_files[str(path.resolve())]=sha(path)
    command=[sys.executable,str(source),'--old-cache',expected['old_cache'],'--readout',str(a.readout),
        '--train-data',before['train_data'],'--validation-data',before['validation_data'],
        '--cache-from',expected['cache_from'],'--intervention-cache',str(a.intervention_cache),
        '--output',str(a.output),'--steps','5000','--seed','7937','--lr','0.0001',
        '--prediction-loss-weight','0.25','--unbiased-event-sampling','--preserve-normalization']
    if previous is not None:verify_wait_resume(previous,command,a.output,a.resume_wait_pid)
    state=dict(status='waiting_for_complete_world_controls',wait_state=str(a.wait_state),command=command,
        frozen_sha256=frozen_files,control=str(a.control),expanded_cache_cases=cache['cases'],
        expanded_cache_rows=cache['rows'],scope='Data-only extension; all five numerical source files exact; full 349-128-64-4 cost and 349-64-1 hazard; original 5000 steps, sampling, losses, frozen normalization, 96-window selection and 1024-window domain audits',
        source_module_compatibility=certificate['source_compatibility'],actor_trained=False,
        joint_qualified=False,formal_acceptance_evaluated=False)
    state['minimum_available_memory_gib']=a.minimum_memory_gib
    if previous is not None:
        archive=state_path.with_name(state_path.stem+'_before_memory_resume.json')
        with archive.open('xb') as f:f.write(previous_bytes)
        state['resource_only_resume']=dict(previous_state=str(archive),previous_state_sha256=sha(archive),
            previous_pid=a.resume_wait_pid,previous_minimum_gib=previous.get('minimum_available_memory_gib',100),
            command_exactly_equal=True,original_queued_inputs_hash_verified=True)
    save=lambda:write(state_path,state)
    def frozen():
        if any(sha(p)!=h for p,h in frozen_files.items()):raise ValueError('Frozen experiment inputs changed')
    save();deadline=time.monotonic()+43200
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='2',XLA_PYTHON_CLIENT_PREALLOCATE='false',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    try:
        while True:
            wait=json.loads(a.wait_state.read_text())
            if wait['status']=='failed':raise RuntimeError('Preceding world comparison failed operationally')
            if wait['status']=='complete':break
            if time.monotonic()>deadline:raise TimeoutError('World controls incomplete')
            time.sleep(5)
        frozen()
        packages=json.loads(subprocess.check_output([sys.executable,'-c',
            'import json,importlib.metadata as m;print(json.dumps(sorted([[d.metadata["Name"],d.version] for d in m.distributions()])))'],env=env,text=True))
        if packages!=json.loads(a.environment.read_text())['packages']:raise ValueError('GPU dependency environment changed')
        gpu=subprocess.check_output(['nvidia-smi','--id=2','--query-gpu=uuid,name','--format=csv,noheader'],text=True).strip()
        if 'GPU-33a272d8-8284-b6c9-5284-40b328b5674e' not in gpu:raise ValueError('GPU2 identity changed')
        state.update(status='waiting_for_memory',gpu=gpu,packages_exactly_equal=True);save()
        while True:
            available=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))
            if available>=a.minimum_memory_gib*1024**2:break
            if time.monotonic()>deadline:raise TimeoutError('Insufficient memory for complete reward training')
            time.sleep(5)
        frozen()
        if sha(a.intervention_cache/'train_cache.npz')!=certificate['new_cache_sha256']:raise ValueError('Expanded cache bytes changed')
        state.update(status='running',started_at=time.time(),available_host_memory_kib_at_start=available);save()
        with a.output.with_suffix('.log').open('x') as log:
            subprocess.run(command,cwd=a.source_root,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        after=json.loads((a.output/'protocol.json').read_text());changed=verify_protocols(expected,after)
        first=lambda p:json.loads((p/'fit.jsonl').open().readline())
        if first(a.control)!=first(a.output):raise ValueError('Exact initial functions/selection population changed')
        frozen();state.update(status='complete',finished_at=time.time(),controlled_differences=changed,
            initial_metrics_exactly_equal=True,readout_sha256=sha(a.output/'readout.npz'),
            report=json.loads((a.output/'reward_audit.json').read_text()))
        save()
    except BaseException as error:
        state.update(status='failed',error=repr(error));save();raise


if __name__=='__main__':main()
