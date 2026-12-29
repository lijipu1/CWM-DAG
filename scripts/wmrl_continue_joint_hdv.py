#!/usr/bin/env python3
"""Continue the complete physical model with the calibrated HDV graph branch.

Use the predeclared final4000 motion model, replace only its zero-correction
causal readout with the complete expanded-data readout, then run4000 additional
full updates. This is a staged integration experiment, NOT an equal-budget
single-factor comparison. Every original objective and selector remains.
"""
from pathlib import Path
import argparse,hashlib,json,os,pickle,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from scripts.wmrl_atomic_json import write
from scripts.wmrl_joint_hdv_contract import verify_training_change
from scripts.wmrl_compare_absolute_motion import verify_inference_change


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def frozen_integrity(parent,candidate):
    from src.wmrl.rssm_training import outcome_readout
    if set(parent)!=set(candidate):raise ValueError('Full parameter schema changed')
    checked=[]
    for k,v in parent.items():
        after=candidate[k]
        if v.shape!=after.shape or v.dtype!=after.dtype:raise ValueError('Parameter shape/dtype changed: '+k)
        if k in ('event_reward0_w','event_reward0_b'):continue
        if k in ('causal_graph_w','causal_graph_b'):
            np.testing.assert_array_equal(v[..., [0,1,4]],after[..., [0,1,4]])
            checked.append(k+'[...,0,1,4]')
        elif outcome_readout(k):
            if v.tobytes()!=after.tobytes():raise ValueError('Frozen calibrated module changed: '+k)
            checked.append(k)
    return checked


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for n in ('previous-queue','baseline-root','readout','reward-state','probe-batches','audit-root','environment','arrival','output'):
        ap.add_argument('--'+n,type=Path,required=True)
    a=ap.parse_args();a.output=a.output.resolve();a.audit_root=a.audit_root.resolve();a.baseline_root=a.baseline_root.resolve()
    queue=a.output.with_name(a.output.name+'_queue_state.json')
    if a.output.exists() or queue.exists():raise FileExistsError(a.output)
    load=lambda p:json.loads(p.read_text())
    previous=load(a.previous_queue);oldcommand=previous['command']
    previous_output=Path(oldcommand[oldcommand.index('--output')+1]);before=load(previous_output/'protocol.json')
    if Path(oldcommand[1]).resolve().parents[1]!=a.baseline_root:raise ValueError('Wrong complete motion training source')
    if (before['steps'],before['factual_batch'],before['response_batch'],before['response_horizon'],before['absolute_motion_weight'])!=(4000,2,8,20,1.):
        raise ValueError('Full original motion experiment required')
    original=a.baseline_root/'scripts/wmrl_adapt_action_dynamics.py';trainer=ROOT/'scripts/wmrl_adapt_action_dynamics.py'
    verify_training_change(original.read_text(),trainer.read_text())
    for n,h in before['code_sha256'].items():
        if sha(a.baseline_root/n)!=h:raise ValueError('Baseline source changed: '+n)
        if n!='scripts/wmrl_adapt_action_dynamics.py' and sha(ROOT/n)!=h:raise ValueError('A numerical inference/loss module changed: '+n)
        if n not in ('scripts/wmrl_adapt_action_dynamics.py','src/wmrl/action_response.py') and sha(a.audit_root/n)!=h:
            raise ValueError('Audit inference source differs: '+n)
    verify_inference_change((a.audit_root/'src/wmrl/action_response.py').read_text(),(ROOT/'src/wmrl/action_response.py').read_text())
    reward=load(a.reward_state)
    if reward['status']!='complete':raise ValueError('Complete expanded reward experiment required')
    if a.readout.resolve()!=Path(reward['command'][reward['command'].index('--output')+1]).resolve()/'readout.npz':
        raise ValueError('Different calibrated reward experiment')
    if sha(a.readout)!=reward['readout_sha256']:raise ValueError('Calibrated reward weights changed')
    reward_protocol=load(a.readout.parent/'protocol.json')
    if reward_protocol['train_data']!=before['sources']['new']:raise ValueError('Reward/factual training populations differ')
    files=[Path(__file__),ROOT/'scripts/wmrl_joint_hdv_contract.py',ROOT/'scripts/wmrl_atomic_json.py',
           ROOT/'scripts/wmrl_assemble_causal_model.py',ROOT/'scripts/wmrl_probe_joint_hdv_graph.py',
           ROOT/'scripts/wmrl_audit_reward_training_fit.py',a.environment,a.arrival,a.readout,a.readout.parent/'reward_audit.json',
           a.readout.parent/'protocol.json',previous_output/'protocol.json',a.probe_batches,original,*[ROOT/n for n in before['code_sha256']],
           ROOT/'scripts/wmrl_compare_absolute_motion.py',
           *[a.audit_root/n for n in before['code_sha256']],a.audit_root/'scripts/wmrl_audit_action_responses.py',
           a.audit_root/'scripts/wmrl_audit_rewards.py']
    hashes={str(p.resolve()):sha(p) for p in files}
    state=dict(status='waiting_for_previous_complete',scope=__doc__,source_sha256=hashes,
        previous_queue=str(a.previous_queue),previous_fixed_final=str(previous_output/'final_model.pkl'),
        readout=str(a.readout),original_training_ast_preserved=True,
        train_steps=4000,additional_compute_not_equal_budget=True,predeclared_models=['final_model.pkl','selected_model.pkl','assembled_parent/world_model.pkl'],
        draws=8,reward_batches_per_domain=1024,completed_audits=[],actor_trained=False,joint_qualified=False,
        formal_acceptance_evaluated=False)
    save=lambda:write(queue,state)
    def frozen():
        if any(sha(p)!=h for p,h in hashes.items()):raise ValueError('Frozen stage input changed')
    save();env=dict(os.environ,CUDA_VISIBLE_DEVICES='2',XLA_PYTHON_CLIENT_PREALLOCATE='false',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    env.pop('JAX_PLATFORMS',None);deadline=time.monotonic()+43200
    def run(command,log,environment=env,cwd=ROOT):
        frozen()
        with log.open('x') as stream:subprocess.run(command,cwd=cwd,env=environment,stdout=stream,stderr=subprocess.STDOUT,check=True)
        frozen()
    try:
        while load(a.previous_queue)['status']!='complete':
            if load(a.previous_queue)['status']=='failed':raise RuntimeError('Previous complete experiment failed operationally')
            if time.monotonic()>deadline:raise TimeoutError('Previous full experiment unavailable')
            time.sleep(5)
        packages=json.loads(subprocess.check_output([oldcommand[0],'-c','import json,importlib.metadata as m;print(json.dumps(sorted([[d.metadata["Name"],d.version] for d in m.distributions()])))'],env=env,text=True))
        if packages!=load(a.environment)['packages']:raise ValueError('GPU environment changed')
        gpu=subprocess.check_output(['nvidia-smi','--id=2','--query-gpu=uuid,name','--format=csv,noheader'],text=True).strip()
        if 'GPU-33a272d8-8284-b6c9-5284-40b328b5674e' not in gpu:raise ValueError('GPU2 identity changed')
        final=previous_output/'final_model.pkl';hashes[str(final)]=sha(final)
        a.output.mkdir(parents=True);assembled=a.output/'assembled_parent';state.update(status='running',stage='assembly',gpu=gpu,packages_exactly_equal=True);save()
        run([oldcommand[0],str(ROOT/'scripts/wmrl_assemble_causal_model.py'),'--model',str(final),'--readout',str(a.readout),'--output',str(assembled)],a.output/'assembly.log')
        parent=assembled/'world_model.pkl';hashes[str(parent)]=sha(parent)
        command=list(oldcommand);command[1]=str(trainer);command[command.index('--parent')+1]=str(parent)
        train=a.output/'training';command[command.index('--output')+1]=str(train);command+=['--joint-hdv-graph']
        planned=dict(before,parent_sha256=sha(parent),joint_hdv_graph=True,
            code_sha256={n:sha(ROOT/n) for n in before['code_sha256']},
            frozen='All original outcome readouts and normalization except existing event_reward0 and HDV graph correction columns2:4; every physical/graph/recurrent parameter remains trainable; ICV/departure corrections stay zero')
        planned_path=a.output/'planned_training_protocol.json';write(planned_path,planned);hashes[str(planned_path)]=sha(planned_path)
        probe=a.output/'actual_parent_gradient_probe.json';state.update(stage='actual_parent_full_gradient_probe',command=command);save()
        run([oldcommand[0],str(ROOT/'scripts/wmrl_probe_joint_hdv_graph.py'),'--model',str(parent),'--protocol',str(planned_path),
             '--batches',str(a.probe_batches),'--output',str(probe)],a.output/'actual_parent_gradient_probe.log',
             dict(env,JAX_PLATFORMS='cpu',CUDA_VISIBLE_DEVICES=''))
        proof=load(probe)
        if proof['status']!='complete' or len(proof['batches'])!=8:raise ValueError('Actual parent full probe incomplete')
        for group in ('encoder','stat','coop','follow','gru','posterior','event_hidden'):
            if not any(r['after']['joint_hdv_graph']['hdv_gradient_norms'][group]>0 for r in proof['batches']):
                raise ValueError('HDV gradient cannot reach '+group)
        hashes[str(probe)]=sha(probe);state.update(stage='waiting_for_memory');save()
        while True:
            available=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))
            if available>=85*1024**2:break
            if time.monotonic()>deadline:raise TimeoutError('Complete model memory unavailable')
            time.sleep(5)
        state.update(stage='full_training',started_at=time.time(),available_host_memory_kib_at_start=available);save()
        run(command,a.output/'training.log')
        if load(train/'protocol.json')!=planned:raise ValueError('Actual complete training protocol differs from predeclared protocol')
        with parent.open('rb') as f:parent_params=pickle.load(f)['params']
        models=[train/'final_model.pkl',train/'selected_model.pkl',parent]
        integrity={}
        for model in models:
            with model.open('rb') as f:params=pickle.load(f)['params']
            integrity[str(model)]=frozen_integrity(parent_params,params);hashes[str(model)]=sha(model)
        write(a.output/'frozen_integrity.json',integrity)
        state.update(stage='independent_audits',models_sha256={str(p):sha(p) for p in models});save()
        for label,response in zip(('short','sustained'),before['sources']['responses']):
            output=a.output/(label+'_dev8')
            run([oldcommand[0],str(a.audit_root/'scripts/wmrl_audit_action_responses.py'),'--responses',response,'--models',*[str(p) for p in models],
                '--arrival',str(a.arrival),'--output',str(output),'--draws','8','--decompose-population'],a.output/(label+'_dev8.log'),cwd=a.audit_root)
            state['completed_audits'].append(str(output));save()
        for label,data in [('old',before['sources']['old']),('new',reward_protocol['validation_data'])]:
            output=a.output/(label+'_reward1024')
            run([oldcommand[0],str(a.audit_root/'scripts/wmrl_audit_rewards.py'),'--data',data,'--models',*[str(p) for p in models],
                '--output',str(output),'--batches','1024','--sampling-seed','29021'],a.output/(label+'_reward1024.log'),cwd=a.audit_root)
            state['completed_audits'].append(str(output));save()
        state.update(status='complete',stage='complete',finished_at=time.time());save()
    except BaseException as error:
        state.update(status='failed',error=repr(error));save();raise


if __name__=='__main__':main()
