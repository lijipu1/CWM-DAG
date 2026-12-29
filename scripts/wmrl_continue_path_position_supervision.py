#!/usr/bin/env python3
"""Continue the complete exit-supported model with one internal-position loss.

Wait for complete fixed-weight audits, all4968 coordinate diagnostics and the
eight full-gradient probes. Retain original4144/824 data, all factual objectives,
optimizer,4000-step budget and selector. This is additional continuation compute,
not an equal-total-budget ablation. Audit fixed final/selected/parent completely.
"""
from pathlib import Path
import argparse,ast,hashlib,importlib.util,json,os,pickle,shutil,subprocess,sys,time
import numpy as np


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('code','audit-code','prior-state','original-training-state','gradient-proof','position-proof','environment','output'):
        ap.add_argument('--'+name,type=Path,required=True)
    a=ap.parse_args();load=lambda p:json.loads(Path(p).read_text())
    for name,value in vars(a).items():setattr(a,name,value.resolve())
    if a.output.exists():raise FileExistsError(a.output)
    prior=load(a.prior_state);original=load(a.original_training_state)
    if prior['status']!='complete' or len(prior['completed_audits'])!=4 or not prior['original_parameters_byte_equal']:
        raise ValueError('Complete unchanged-weight physical-support comparison required')
    if original['status']!='complete' or original['train_steps']!=4000:raise ValueError('Original full4000-step experiment required')
    parent=Path(next(k for k in prior['models_sha256'] if '/supported_model/' in k))
    if sha(parent)!=prior['models_sha256'][str(parent)]:raise ValueError('Fixed supported parent changed')
    command=list(original['command']);command[0]=sys.executable;command[1]=str(a.code/'scripts/wmrl_adapt_action_dynamics.py')
    command[command.index('--parent')+1]=str(parent)
    command[command.index('--output')+1]=str(a.output/'training')
    command+=['--path-position-weight','1']
    if command[command.index('--steps')+1]!='4000' or command[command.index('--pair-batch')+1]!='8':
        raise ValueError('Original complete optimization budget changed')
    data_protocol_path=a.original_training_state.parent/'training/protocol.json'
    reward_contracts={label:a.prior_state.parent/(label+'_reward1024/protocol.json') for label in ('old','new')}
    files=[Path(__file__).resolve(),a.prior_state,a.original_training_state,a.environment,parent,
        Path(prior['arrival']),data_protocol_path,*reward_contracts.values(),
        a.code/'scripts/wmrl_adapt_action_dynamics.py',a.code/'scripts/wmrl_atomic_json.py',
        *sorted((a.code/'src/wmrl').glob('*.py')),*sorted((a.audit_code/'src/wmrl').glob('*.py')),
        a.audit_code/'scripts/wmrl_audit_action_responses.py',a.audit_code/'scripts/wmrl_audit_rewards.py']
    hashes={str(p.resolve()):sha(p) for p in files}
    for path in sorted((a.audit_code/'src/wmrl').glob('*.py')):
        if prior['source_sha256'].get(str(path.resolve()))!=sha(path):raise ValueError('Audited inference code changed')
        corresponding=a.code/'src/wmrl'/path.name
        if path.name!='action_response.py' and corresponding.read_bytes()!=path.read_bytes():
            raise ValueError('Unrelated full-model module changed: '+path.name)
    def prediction_ast(path):
        return ast.dump(next(n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='response_predictions'),include_attributes=False)
    if prediction_ast(a.code/'src/wmrl/action_response.py')!=prediction_ast(a.audit_code/'src/wmrl/action_response.py'):
        raise ValueError('Forecast changed alongside the training-only loss')
    a.output.mkdir(parents=True);queue=a.output/'queue_state.json'
    state=dict(status='waiting_for_full_proofs',scope=__doc__,source_sha256=hashes,command=command,parent=str(parent),
        gradient_proof=str(a.gradient_proof.resolve()),position_proof=str(a.position_proof.resolve()),
        training_code=str(a.code.resolve()),inference_code=str(a.audit_code.resolve()),steps=4000,
        added_compute=True,equal_total_budget_ablation=False,draws=8,reward_batches_per_domain=1024,
        completed_audits=[],actor_trained=False,joint_qualified=False,formal_acceptance_evaluated=False)
    def save():
        tmp=queue.with_suffix('.tmp');tmp.write_text(json.dumps(state,indent=2,allow_nan=False)+'\n');tmp.replace(queue)
    def frozen():
        if any(sha(p)!=h for p,h in hashes.items()):raise ValueError('Frozen continuation input changed')
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='2',XLA_PYTHON_CLIENT_PREALLOCATE='false',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    env.pop('JAX_PLATFORMS',None)
    def run(cmd,log,code):
        frozen()
        with log.open('x') as stream:subprocess.run(cmd,cwd=code,env=env,stdout=stream,stderr=subprocess.STDOUT,check=True)
        frozen()
    save()
    try:
        deadline=time.monotonic()+4*3600
        while True:
            proofs=[load(p) if p.exists() else {} for p in (a.gradient_proof,a.position_proof)]
            if any(p.get('status')=='failed' for p in proofs):raise RuntimeError('A required complete probe failed')
            if all(p.get('status')=='complete' for p in proofs):break
            if time.monotonic()>deadline:raise TimeoutError('Complete mechanism evidence unavailable')
            time.sleep(5)
        gradient,position=proofs
        if len(gradient['batches'])!=8 or not gradient['prediction_function_ast_equal'] or gradient['legacy_loss_metric_gradient_arrays_byte_equal']<=0:
            raise ValueError('Complete default-loss/gradient identity evidence required')
        if position['cases']!=4968 or gradient['source_sha256'].get(str(parent))!=sha(parent):
            raise ValueError('Mechanism evidence uses a different population or parent')
        for proof in (gradient,position):
            if any(sha(path)!=h for path,h in proof['source_sha256'].items()):
                raise ValueError('Completed mechanism proof inputs changed')
        local=gradient['summary']['inside_path_position']
        if local['mean_new_step']>=local['mean_original_step']:
            raise ValueError('Fixed local probe does not support this auxiliary direction')
        # This screening condition never grants qualification or alters any gate.
        for p in (a.gradient_proof,a.position_proof):hashes[str(p.resolve())]=sha(p)
        frozen();state['status']='waiting_for_memory';save()
        while True:
            memory={line.split(':')[0]:int(line.split()[1]) for line in Path('/proc/meminfo').read_text().splitlines()}
            available=memory['MemAvailable']/2**20
            if available>=85:break
            if time.monotonic()>deadline:raise TimeoutError('85GiB available memory required')
            time.sleep(5)
        if shutil.disk_usage(Path.home()).free/2**30<50:raise RuntimeError('Preserve50GiB home free-space floor')
        packages=json.loads(subprocess.check_output([sys.executable,'-c',
            'import json,importlib.metadata as m;print(json.dumps(sorted([[d.metadata["Name"],d.version] for d in m.distributions()])))'],text=True,env=env))
        if packages!=load(a.environment)['packages']:raise ValueError('Original GPU environment changed')
        gpu=subprocess.check_output(['nvidia-smi','--id=2','--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
        if gpu!='GPU-33a272d8-8284-b6c9-5284-40b328b5674e':raise ValueError('GPU identity changed')
        state.update(status='running',stage='training',started_at=time.time(),gpu=gpu,available_memory_gib=available);save()
        run(command,a.output/'training.log',a.code)
        final=a.output/'training/final_model.pkl';selected=a.output/'training/selected_model.pkl'
        models=[final,selected,parent]
        parent_params=pickle.loads(parent.read_bytes())['params']
        sys.path.insert(0,str(a.code))
        from src.wmrl.rssm_training import outcome_readout
        spec=importlib.util.spec_from_file_location('frozen_position_trainer',command[1])
        trainer=importlib.util.module_from_spec(spec);spec.loader.exec_module(trainer)
        for path in models:
            params=pickle.loads(path.read_bytes())['params']
            if set(params)!=set(parent_params) or any(params[k].shape!=v.shape for k,v in parent_params.items()):
                raise ValueError('An original full-model module was removed or resized')
            delta={k:np.asarray(params[k])-np.asarray(v) for k,v in parent_params.items()}
            allowed=trainer.mask_joint_hdv_graph_gradients(delta,outcome_readout,np)
            if any(not np.array_equal(delta[k],allowed[k]) for k in delta):
                raise ValueError('A frozen outcome module or correction column changed')
        hashes.update({str(p.resolve()):sha(p) for p in models})
        state.update(stage='independent_audits',models_sha256={str(p.resolve()):sha(p) for p in models});save()
        data_protocol=load(data_protocol_path)
        for label,source in zip(('short','sustained'),data_protocol['sources']['responses']):
            out=a.output/(label+'_dev8')
            run([sys.executable,str(a.audit_code/'scripts/wmrl_audit_action_responses.py'),
                '--responses',source,'--models',*map(str,models),'--arrival',prior['arrival'],
                '--output',str(out),'--draws','8','--decompose-population'],a.output/(label+'_dev8.log'),a.audit_code)
            state['completed_audits'].append(str(out));save()
        for label in ('old','new'):
            contract=load(reward_contracts[label]);out=a.output/(label+'_reward1024')
            run([sys.executable,str(a.audit_code/'scripts/wmrl_audit_rewards.py'),'--data',*contract['data_sources'],
                '--models',*map(str,models),'--output',str(out),'--batches','1024','--sampling-seed','29021'],
                a.output/(label+'_reward1024.log'),a.audit_code)
            state['completed_audits'].append(str(out));save()
        state.update(status='complete',stage='complete',finished_at=time.time());save()
    except BaseException as error:
        state.update(status='failed',error=repr(error),finished_at=time.time());save();raise


if __name__=='__main__':main()
