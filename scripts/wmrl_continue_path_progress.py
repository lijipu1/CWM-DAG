#!/usr/bin/env python3
"""Complete paired path-memory control after the frozen joint/arrival experiments.

Preserve the entire joint HDV trainer, objectives, sources, seed and 4000 steps.
Only causal path-memory inputs/adapters differ. Re-audit the fixed final,
selected checkpoint, migrated parent and original joint final with one shared
calibrated arrival model. Eight-draw audits cannot qualify an Actor.
"""
from pathlib import Path
import argparse,json,os,pickle,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.wmrl_atomic_json import write
from scripts.wmrl_audit_reward_training_fit import sha
from scripts.wmrl_path_progress_contract import verify_training_change,verify_protocols
from scripts.wmrl_continue_joint_hdv import frozen_integrity


def verify_completed_parity(proof_path,proof_protocol,planned,required):
    proof=json.loads(proof_path.read_text());original=json.loads(proof_protocol.read_text())
    if {k:v for k,v in original.items() if k!='code_sha256'}!={k:v for k,v in planned.items() if k!='code_sha256'}:
        raise ValueError('Completed parity used different data/model/training settings')
    if (proof.get('status')!='complete' or proof.get('held_cases')!=824 or
        proof.get('rtol')!=5e-6 or proof.get('atol')!=1e-7 or proof.get('arrays',0)<=0 or
        proof.get('arrays_byte_equal')!=proof['arrays'] or proof.get('max_absolute_difference')!=0):
        raise ValueError('Complete original-tolerance byte-identical parity required')
    hashes=proof['source_sha256']
    for path in [*required,proof_protocol]:
        if hashes.get(str(path.resolve()))!=sha(path):raise ValueError('Parity source/model input changed or missing')
    if any(sha(path)!=digest for path,digest in hashes.items()):raise ValueError('Completed parity provenance changed')
    return proof


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('joint-state','arrival-state','parent','data-proof','environment','output'):
        ap.add_argument('--'+name,type=Path,required=True)
    ap.add_argument('--verified-parity',type=Path)
    ap.add_argument('--verified-parity-protocol',type=Path)
    a=ap.parse_args();load=lambda p:json.loads(Path(p).read_text())
    if (a.verified_parity is None)!=(a.verified_parity_protocol is None):raise ValueError('Both completed parity arguments required')
    queue=a.output/'queue_state.json'
    if queue.exists():raise FileExistsError(queue)
    planned_path=a.output/'planned_training_protocol.json';planned=load(planned_path)
    joint=load(a.joint_state);original_command=joint['command']
    old_root=Path(original_command[1]).parents[1]
    old_directory=Path(original_command[original_command.index('--output')+1])
    old_protocol=load(old_directory.parent/'planned_training_protocol.json')
    verify_protocols(old_protocol,planned)
    verify_training_change((old_root/'scripts/wmrl_adapt_action_dynamics.py').read_text(),(ROOT/'scripts/wmrl_adapt_action_dynamics.py').read_text())
    proof=load(a.data_proof)
    if proof['status']!='complete' or proof['teachers']!=72 or proof['contexts']!=888821:
        raise ValueError('Complete measured path-memory provenance proof required')
    arrival_stage=load(a.arrival_state);arrival=Path(arrival_stage['arrival'])
    original_parent=old_directory.parent/'assembled_parent/world_model.pkl'
    command=list(original_command);command[1]=str(ROOT/'scripts/wmrl_adapt_action_dynamics.py')
    command[command.index('--parent')+1]=str(a.parent)
    train=a.output/'training';command[command.index('--output')+1]=str(train)
    files=[Path(__file__),planned_path,a.parent,original_parent,a.data_proof,a.environment,arrival,
        ROOT/'scripts/wmrl_verify_path_progress_forward.py',ROOT/'scripts/wmrl_path_progress_contract.py',
        ROOT/'scripts/wmrl_atomic_json.py',ROOT/'scripts/wmrl_audit_reward_training_fit.py',
        ROOT/'scripts/wmrl_continue_joint_hdv.py',ROOT/'scripts/wmrl_audit_action_responses.py',ROOT/'scripts/wmrl_audit_rewards.py',
        *[ROOT/n for n in planned['code_sha256']]]
    hashes={str(p.resolve()):sha(p) for p in files}
    if sha(a.parent)!=planned['parent_sha256']:raise ValueError('Wrong migrated initial weights')
    if any(sha(ROOT/n)!=h for n,h in planned['code_sha256'].items()):raise ValueError('Planned trainer source changed')
    state=dict(status='waiting_for_prerequisites',scope=__doc__,source_sha256=hashes,command=command,
        original_training_ast_preserved=True,train_steps=4000,equal_budget_to_joint_stage=True,
        predeclared_models=[str(train/'final_model.pkl'),str(train/'selected_model.pkl'),str(a.parent),str(old_directory/'final_model.pkl')],
        arrival=str(arrival),draws=8,reward_batches_per_domain=1024,completed_audits=[],
        actor_trained=False,joint_qualified=False,formal_acceptance_evaluated=False)
    save=lambda:write(queue,state);save()
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='2',XLA_PYTHON_CLIENT_PREALLOCATE='false',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    env.pop('JAX_PLATFORMS',None);deadline=time.monotonic()+43200
    def frozen():
        if any(sha(p)!=h for p,h in hashes.items()):raise ValueError('Frozen path-memory input changed')
    def run(cmd,log):
        frozen()
        with log.open('x') as stream:subprocess.run(cmd,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,check=True)
        frozen()
    try:
        probe=a.output/'actual_parent_gradient_probe.json'
        while True:
            joint=load(a.joint_state);arrivals=load(a.arrival_state);gradient=load(probe)
            if joint['status']=='failed' or arrivals['status']=='failed':raise RuntimeError('Predecessor experiment failed operationally')
            if joint['status']=='complete' and arrivals['status']=='complete' and gradient['status']=='complete':break
            if time.monotonic()>deadline:raise TimeoutError('Complete prerequisites unavailable')
            time.sleep(5)
        frozen()
        if len(gradient['batches'])!=8 or not all(r['after']['joint_hdv_graph']['hdv_gradient_norms']['path_progress']>0 for r in gradient['batches']):
            raise ValueError('Complete factual probe did not reach the new representation')
        hashes[str(probe.resolve())]=sha(probe)
        baseline=old_directory/'final_model.pkl';hashes[str(baseline.resolve())]=sha(baseline)
        if load(old_directory/'protocol.json')!=old_protocol:raise ValueError('Actual baseline protocol changed')
        packages=json.loads(subprocess.check_output([command[0],'-c','import json,importlib.metadata as m;print(json.dumps(sorted([[d.metadata["Name"],d.version] for d in m.distributions()])))'],env=env,text=True))
        if packages!=load(a.environment)['packages']:raise ValueError('GPU environment changed')
        gpu=subprocess.check_output(['nvidia-smi','--id=2','--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
        if gpu!='GPU-33a272d8-8284-b6c9-5284-40b328b5674e':raise ValueError('GPU2 identity changed')
        state.update(status='running',stage='full_held_zero_adapter_parity',gpu=gpu);save()
        parity=a.output/'full_held_forward_parity.json'
        if a.verified_parity is not None:
            required=[ROOT/'scripts/wmrl_verify_path_progress_forward.py',*sorted((ROOT/'src/wmrl').glob('*.py')),original_parent,a.parent]
            proof=verify_completed_parity(a.verified_parity,a.verified_parity_protocol,planned,required)
            hashes[str(a.verified_parity.resolve())]=sha(a.verified_parity)
            hashes[str(a.verified_parity_protocol.resolve())]=sha(a.verified_parity_protocol)
            state['completed_parity_reused_from']=str(a.verified_parity.resolve());write(parity,proof)
        else:
            run([command[0],str(ROOT/'scripts/wmrl_verify_path_progress_forward.py'),'--parent',str(original_parent),
                 '--migrated',str(a.parent),'--protocol',str(planned_path),'--output',str(parity)],a.output/'full_held_forward_parity.log')
        if load(parity)['status']!='complete' or load(parity)['held_cases']!=824:raise ValueError('Full migration forward check incomplete')
        hashes[str(parity.resolve())]=sha(parity)
        state.update(stage='waiting_for_memory');save()
        while True:
            available=int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:')))
            if available>=85*1024**2:break
            if time.monotonic()>deadline:raise TimeoutError('Complete training memory unavailable')
            time.sleep(5)
        state.update(stage='full_training',started_at=time.time());save();run(command,a.output/'training.log')
        if load(train/'protocol.json')!=planned:raise ValueError('Actual training differs from predeclared protocol')
        original=pickle.loads(a.parent.read_bytes())['params']
        integrity={}
        models=[Path(p) for p in state['predeclared_models']]
        for p in models[:3]:
            params=pickle.loads(p.read_bytes())['params'];integrity[str(p)]=frozen_integrity(original,params)
        write(a.output/'frozen_integrity.json',integrity)
        for p in models:hashes[str(p.resolve())]=sha(p)
        state.update(stage='independent_audits',models_sha256={str(p):sha(p) for p in models});save()
        for label,response in zip(('short','sustained'),planned['sources']['responses']):
            out=a.output/(label+'_dev8')
            run([command[0],str(ROOT/'scripts/wmrl_audit_action_responses.py'),'--responses',response,
                 '--models',*[str(p) for p in models],'--arrival',str(arrival),'--output',str(out),
                 '--draws','8','--decompose-population'],a.output/(label+'_dev8.log'))
            state['completed_audits'].append(str(out));save()
        # Use the same old/new fixed development domains as the original stage.
        for label in ('old','new'):
            prior=load(old_directory.parent/(label+'_reward1024/protocol.json'))
            if prior['batches']!=1024 or prior['sampling_seed']!=29021:raise ValueError('Different original reward audit')
            out=a.output/(label+'_reward1024')
            run([command[0],str(ROOT/'scripts/wmrl_audit_rewards.py'),'--data',*prior['data_sources'],
                 '--models',*[str(p) for p in models],'--output',str(out),'--batches','1024','--sampling-seed','29021'],a.output/(label+'_reward1024.log'))
            state['completed_audits'].append(str(out));save()
        state.update(status='complete',stage='complete',finished_at=time.time());save()
    except BaseException as error:
        state.update(status='failed',error=repr(error));save();raise


if __name__=='__main__':main()
