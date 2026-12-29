#!/usr/bin/env python3
"""Resume completed motion training audits after full forward-byte verification.

Keep the failed original scalar guard unchanged. Require all824 held cases and
all original forward arrays to match exactly before accepting loss-only source
equivalence. This neither repeats training nor relaxes a model admission gate.
"""
from pathlib import Path
import argparse,json,os,pickle,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from scripts.wmrl_atomic_json import write
from scripts.wmrl_audit_reward_training_fit import sha
from scripts.wmrl_compare_absolute_motion import verify_protocols


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for n in ('failed-queue','proof','environment','audit-root','arrival'):ap.add_argument('--'+n,type=Path,required=True)
    a=ap.parse_args();load=lambda p:json.loads(p.read_text());old=load(a.failed_queue);proof=load(a.proof)
    if old['status']!='failed' or 'Initial computation differs beyond float32 tolerance:' not in old.get('error','') or not old['error'].endswith("/survival')"):
        raise ValueError('This recovery only handles the recorded initial survival scalar guard')
    if proof['status']!='complete' or proof['held_cases']!=824 or not proof['all_original_forward_tensors_byte_equal']:
        raise ValueError('Complete exact GPU forward comparison required')
    if proof['forward_arrays_byte_equal']!=5150:raise ValueError('Missing full-domain/mean/four-draw comparison')
    for path,digest in {**old['source_sha256'],**proof['source_sha256']}.items():
        if sha(path)!=digest:raise ValueError('Verified frozen source changed: '+path)
    command=old['command'];directory=Path(command[command.index('--output')+1]);baseline=Path(old['baseline'])
    protocol=load(directory/'protocol.json');changed=verify_protocols(load(baseline/'protocol.json'),protocol)
    if protocol['steps']!=4000 or load(directory/'selection.json')['step']!=0:raise ValueError('Different completed training run')
    report=load(directory/'response_report.json')
    if report['selection']['step']!=0:raise ValueError('Different original selection')
    parent=Path(command[command.index('--parent')+1]);state_path=directory.with_name(directory.name+'_recovered_queue_state.json')
    completed=directory.with_name(directory.name+'_verified_completion_state.json')
    if state_path.exists() or completed.exists():raise FileExistsError(state_path)
    with parent.open('rb') as f:original=pickle.load(f)
    from src.wmrl.rssm_training import outcome_readout
    integrity={}
    for name in ('final_model.pkl','selected_model.pkl'):
        with (directory/name).open('rb') as f:model=pickle.load(f)
        for field in ('mean','scale'):np.testing.assert_array_equal(original[field],model[field])
        checked=[]
        for k,v in original['params'].items():
            if not outcome_readout(k):continue
            w=model['params'][k]
            if v.dtype!=w.dtype or v.shape!=w.shape or v.tobytes()!=w.tobytes():raise ValueError('Frozen outcome changed: '+k)
            checked.append(k)
        integrity[name]=checked
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='2',XLA_PYTHON_CLIENT_PREALLOCATE='false',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1');env.pop('JAX_PLATFORMS',None)
    packages=json.loads(subprocess.check_output([command[0],'-c','import json,importlib.metadata as m;print(json.dumps(sorted([[d.metadata["Name"],d.version] for d in m.distributions()])))'],env=env,text=True))
    if packages!=load(a.environment)['packages']:raise ValueError('Original environment changed')
    gpu=subprocess.check_output(['nvidia-smi','--id=2','--query-gpu=uuid,name','--format=csv,noheader'],text=True).strip()
    if 'GPU-33a272d8-8284-b6c9-5284-40b328b5674e' not in gpu:raise ValueError('GPU2 changed')
    files=[Path(__file__),a.failed_queue,a.proof,a.environment,parent,a.arrival,directory/'protocol.json',
        directory/'response_report.json',directory/'final_model.pkl',directory/'selected_model.pkl',
        a.audit_root/'scripts/wmrl_audit_fixed_dynamics.py',a.audit_root/'scripts/wmrl_audit_action_responses.py',
        *sorted((a.audit_root/'src/wmrl').glob('*.py'))]
    hashes={str(p.resolve()):sha(p) for p in files}
    completion=dict(status='complete',command=command,steps=4000,training_already_completed=True,training_repeated=False,
        controlled_differences=changed,candidate_report=report,frozen_outcome_integrity=integrity,
        initial_forward_equality_proof=str(a.proof),original_scalar_guard='failed; original queue/comparison retained unchanged',
        source_sha256=hashes,joint_qualified=False,actor_trained=False,formal_acceptance_evaluated=False)
    write(completed,completion)
    state=dict(status='running',command=command,scope=__doc__,active_stage='independent_audit',source_sha256=hashes,
        failed_original_queue=str(a.failed_queue),verified_completion_state=str(completed),gpu=gpu,
        training_repeated=False,qualification_gates_changed=False,actor_trained=False,joint_qualified=False)
    write(state_path,state)
    try:
        audit=[command[0],str(a.audit_root/'scripts/wmrl_audit_fixed_dynamics.py'),'--training-state',str(completed),
            '--parent',str(parent),'--responses',*protocol['sources']['responses'],'--arrival',str(a.arrival),'--output-prefix',str(directory)]
        with directory.with_name(directory.name+'_recovered_audit_driver.log').open('x') as stream:
            subprocess.run(audit,cwd=a.audit_root,env=env,stdout=stream,stderr=subprocess.STDOUT,check=True)
        if any(sha(path)!=digest for path,digest in hashes.items()):raise ValueError('Frozen input changed during independent audit')
        state.update(status='complete',active_stage='complete',finished_at=time.time());write(state_path,state)
    except BaseException as error:
        state.update(status='failed',error=repr(error));write(state_path,state);raise


if __name__=='__main__':main()
