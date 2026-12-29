#!/usr/bin/env python3
"""Predeclare complete arrival integration after joint HDV training and audits.

Keep every world checkpoint, case, inference source and random draw fixed.
Change only the previously completed full arrival-model weights; compare all
three predeclared endpoints and both development durations. No Actor or blind
evaluation is launched by this diagnostic integration.
"""
from pathlib import Path
import argparse,json,os,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from scripts.wmrl_atomic_json import write
from scripts.wmrl_audit_reward_training_fit import sha


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('joint-state','arrival-state','canonical-arrival','audit-root','environment','output'):
        ap.add_argument('--'+name,type=Path,required=True)
    a=ap.parse_args();a.output=a.output.resolve();load=lambda p:json.loads(p.read_text())
    if a.output.exists():raise FileExistsError(a.output)
    arrival_state=load(a.arrival_state)
    if arrival_state['status']!='complete':raise ValueError('Complete calibrated arrival experiment required')
    arrival_command=arrival_state['command'];arrival=Path(arrival_command[arrival_command.index('--output')+1])/'final_arrival_model.npz'
    if sha(arrival)!=arrival_state['report']['final_sha256']:raise ValueError('Different calibrated arrival checkpoint')
    with np.load(a.canonical_arrival) as left,np.load(arrival) as right:
        if set(left.files)!=set(right.files):raise ValueError('Arrival architecture changed')
        for k in left.files:
            if left[k].shape!=right[k].shape or left[k].dtype!=right[k].dtype:raise ValueError('Arrival parameter schema changed')
        for k in arrival_state['report']['frozen_arrays_byte_equal']:
            if left[k].tobytes()!=right[k].tobytes():raise ValueError('Frozen arrival bank/normalization changed: '+k)
    joint=load(a.joint_state);training=joint['command'];directory=Path(training[training.index('--output')+1])
    models=[directory/'final_model.pkl',directory/'selected_model.pkl',directory.parent/'assembled_parent/world_model.pkl']
    files=[Path(__file__),ROOT/'scripts/wmrl_compare_response_audits.py',ROOT/'scripts/wmrl_atomic_json.py',
        ROOT/'scripts/wmrl_audit_reward_training_fit.py',a.arrival_state,arrival,a.canonical_arrival,a.environment,
        a.audit_root/'scripts/wmrl_audit_action_responses.py',*sorted((a.audit_root/'src/wmrl').glob('*.py'))]
    hashes={str(p.resolve()):sha(p) for p in files}
    a.output.mkdir();queue=a.output/'queue_state.json'
    state=dict(status='waiting_for_complete_joint_stage',scope=__doc__,source_sha256=hashes,
        joint_state=str(a.joint_state),models=[str(p) for p in models],arrival=str(arrival),
        canonical_arrival=str(a.canonical_arrival),predeclared_draws=8,completed=[],
        actor_trained=False,joint_qualified=False,formal_acceptance_evaluated=False)
    save=lambda:write(queue,state);save()
    def frozen():
        if any(sha(path)!=h for path,h in hashes.items()):raise ValueError('Frozen integration input changed')
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='2',XLA_PYTHON_CLIENT_PREALLOCATE='false',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    env.pop('JAX_PLATFORMS',None)
    try:
        deadline=time.monotonic()+43200
        while load(a.joint_state)['status']!='complete':
            if load(a.joint_state)['status']=='failed':raise RuntimeError('Joint stage failed operationally')
            if time.monotonic()>deadline:raise TimeoutError('Joint stage incomplete')
            time.sleep(5)
        frozen();joint=load(a.joint_state)
        if joint['predeclared_models']!=['final_model.pkl','selected_model.pkl','assembled_parent/world_model.pkl']:
            raise ValueError('Different predeclared world endpoints')
        for p in models:
            digest=sha(p)
            if joint['models_sha256'][str(p)]!=digest:raise ValueError('Completed world weights changed')
            hashes[str(p)]=digest
        packages=json.loads(subprocess.check_output([training[0],'-c','import json,importlib.metadata as m;print(json.dumps(sorted([[d.metadata["Name"],d.version] for d in m.distributions()])))'],env=env,text=True))
        if packages!=load(a.environment)['packages']:raise ValueError('Original GPU environment changed')
        gpu=subprocess.check_output(['nvidia-smi','--id=2','--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
        if gpu!='GPU-33a272d8-8284-b6c9-5284-40b328b5674e':raise ValueError('GPU2 identity changed')
        state.update(status='running',gpu=gpu,models_sha256={str(p):sha(p) for p in models});save()
        protocol=load(directory/'protocol.json')
        for label,response in zip(('short','sustained'),protocol['sources']['responses']):
            baseline=directory.parent/(label+'_dev8');output=a.output/(label+'_dev8')
            original=load(baseline/'protocol.json')
            if original['arrival_sha256']!=sha(a.canonical_arrival) or original['models']!=state['models_sha256']:
                raise ValueError('Different original audit model combination')
            command=[training[0],str(a.audit_root/'scripts/wmrl_audit_action_responses.py'),'--responses',response,
                '--models',*[str(p) for p in models],'--arrival',str(arrival),'--output',str(output),'--draws','8','--decompose-population']
            state['current_command']=command;save();frozen()
            with (a.output/(label+'_dev8.log')).open('x') as stream:
                subprocess.run(command,cwd=a.audit_root,env=env,stdout=stream,stderr=subprocess.STDOUT,check=True)
            frozen()
            comparison=[training[0],str(ROOT/'scripts/wmrl_compare_response_audits.py'),'--baseline',str(baseline),
                '--candidate',str(output),'--output',str(a.output/(label+'_paired_comparison.json')),'--allow-arrival-change']
            with (a.output/(label+'_comparison.log')).open('x') as stream:
                subprocess.run(comparison,cwd=ROOT,env=dict(env,JAX_PLATFORMS='cpu',CUDA_VISIBLE_DEVICES=''),stdout=stream,stderr=subprocess.STDOUT,check=True)
            state['completed'].append(str(output));save()
        frozen();state.update(status='complete',finished_at=time.time());save()
    except BaseException as error:
        state.update(status='failed',error=repr(error));save();raise


if __name__=='__main__':main()
