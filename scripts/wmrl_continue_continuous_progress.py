#!/usr/bin/env python3
"""Audit continuous forecast position with unchanged complete learned weights.

Wait for the complete six-model training experiment and bounded integration
proofs. Compare the fixed v15 parent and its one-marker v16 migration using
identical original development populations, arrivals and random draws. No
training, checkpoint selection, promotion or change to acceptance gates occurs.
"""
from pathlib import Path
import argparse,hashlib,json,os,pickle,subprocess,sys,time


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('code','predecessor','preflight','tests-proof','runtime-proof','gradient-proof','model','environment','output','summary'):
        ap.add_argument('--'+name,type=Path,required=True)
    a=ap.parse_args()
    for name,value in vars(a).items():setattr(a,name,value.resolve())
    if a.output.exists() or a.summary.exists():raise FileExistsError('New immutable outputs required')
    sys.path.insert(0,str(a.code))
    from scripts.wmrl_atomic_json import write
    from src.wmrl import rssm as M,causal_rewards as C,graph as G
    if Path(M.__file__).resolve()!=a.code/'src/wmrl/rssm.py':raise ValueError('Wrong inference tree')
    load=lambda p:json.loads(Path(p).read_text());sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    predecessor=load(a.predecessor);parent=Path(predecessor['parent'])
    protocol=load(a.predecessor.parent/'training/protocol.json')
    graph=load(Path(predecessor['graph_state']));arrival=Path(graph['arrival'])
    before=pickle.loads(parent.read_bytes());after=pickle.loads(a.model.read_bytes())
    C.validate(before['params']);C.validate(after['params'])
    if C.kind(after['params'])!=C.CONTINUOUS_PROGRESS_POLICY_KIND:
        raise ValueError('Complete explicit continuous-position model required')
    if set(after['params'])-set(before['params'])!={M.CONTINUOUS_PROGRESS_KEY} or set(before['params'])-set(after['params']):
        raise ValueError('Only the position semantic marker may be added')
    if any(after['params'][k].tobytes()!=v.tobytes() for k,v in before['params'].items()):
        raise ValueError('An original learned array changed')
    local=Path(__file__).resolve().parent
    summaries=[local/name for name in ('wmrl_summarize_fixed_graph_control.py','wmrl_compare_audit_members.py',
        'wmrl_compare_reward_members.py','wmrl_compare_response_audits.py')]
    files=[Path(__file__).resolve(),a.model,parent,arrival,a.environment,a.preflight,a.tests_proof,a.runtime_proof,
        a.predecessor.parent/'training/protocol.json',a.code/'scripts/wmrl_atomic_json.py',
        a.code/'scripts/wmrl_audit_action_responses.py',a.code/'scripts/wmrl_audit_rewards.py',
        a.code/'src/control/conflict_gap_controller.py',*sorted((a.code/'src/wmrl').glob('*.py')),
        *[a.code/name for name in G.geometry_contract()['sha256']],*summaries]
    reference_code=Path(predecessor['inference_code'])
    for name in ['src/control/conflict_gap_controller.py',*G.geometry_contract()['sha256']]:
        reference_file=reference_code/name
        if sha(reference_file)!=sha(a.code/name):raise ValueError('Original controller or geometry changed')
        files.append(reference_file)
    hashes={str(p):sha(p) for p in files};a.output.mkdir(parents=True)
    state=dict(status='waiting_for_complete_predecessor_and_probe',scope=__doc__,source_sha256=hashes,
        predecessor=str(a.predecessor),baseline=str(parent),candidate=str(a.model),arrival=str(arrival),
        inference_code=str(a.code),models_sha256={str(p):sha(p) for p in (parent,a.model)},
        original_parameters_byte_equal=True,completed_audits=[],train_steps=0,draws=8,
        reward_batches_per_domain=1024,actor_trained=False,joint_qualified=False,
        formal_acceptance_evaluated=False,summary=str(a.summary))
    save=lambda:write(a.output/'queue_state.json',state)
    def frozen():
        if any(sha(p)!=h for p,h in hashes.items()):raise ValueError('Frozen position-control input changed')
    def proof(path):
        d=load(path)
        if d['status']!='complete':raise ValueError('Complete proof required: '+str(path))
        if any(sha(p)!=h for p,h in d['source_sha256'].items()):raise ValueError('Proof sources changed: '+str(path))
        return d
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='2',XLA_PYTHON_CLIENT_PREALLOCATE='false',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    env.pop('JAX_PLATFORMS',None)
    def run(command,log):
        frozen()
        with log.open('x') as stream:subprocess.run(command,cwd=a.code,env=env,stdout=stream,stderr=subprocess.STDOUT,check=True)
        frozen()
    save()
    try:
        preflight=proof(a.preflight);tests=proof(a.tests_proof);runtime=proof(a.runtime_proof)
        if tests['exit_code']!=0 or tests['tests_passed']!=17 or runtime['frames_completed']!=1722 or runtime['observations']!=11185:
            raise ValueError('Full fixed integration tests and runtime replay required')
        if runtime['source_sha256'].get(str(a.model))!=sha(a.model):raise ValueError('Different runtime model')
        if not preflight['observed_label_and_fit_statistics_ast_unchanged']:raise ValueError('Observed targets changed')
        deadline=time.monotonic()+4*3600
        while True:
            previous=load(a.predecessor);gradient=load(a.gradient_proof) if a.gradient_proof.exists() else {}
            if any(d.get('status') in ('failed','aborted') for d in (previous,gradient)):
                raise RuntimeError('A predecessor or bounded probe failed operationally')
            if previous['status']=='complete' and gradient.get('status')=='complete':break
            if time.monotonic()>deadline:raise TimeoutError('Complete prior experiment and probe required')
            time.sleep(5)
        if len(previous['completed_audits'])!=4 or len(previous['model_roles'])!=6 or previous['steps']!=4000:
            raise ValueError('Complete six-model4000-step predecessor required')
        gradient=proof(a.gradient_proof)
        if len(gradient['batches'])!=8 or gradient['legacy_loss_metric_gradient_arrays_byte_equal']!=904:
            raise ValueError('Full original eight-batch compatibility proof required')
        hashes.update({str(p):sha(p) for p in (a.predecessor,a.gradient_proof)})
        for label in ('short_dev8','sustained_dev8','old_reward1024','new_reward1024'):
            path=a.predecessor.parent/label/'protocol.json';hashes[str(path)]=sha(path)
        packages=json.loads(subprocess.check_output([sys.executable,'-c',
            'import json,importlib.metadata as m;print(json.dumps(sorted([[d.metadata["Name"],d.version] for d in m.distributions()])))'],text=True,env=env))
        if packages!=load(a.environment)['packages']:raise ValueError('Original execution environment changed')
        gpu=subprocess.check_output(['nvidia-smi','--id=2','--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
        if gpu!='GPU-33a272d8-8284-b6c9-5284-40b328b5674e':raise ValueError('GPU identity changed')
        frozen();state.update(status='running',stage='independent_audits',started_at=time.time(),gpu=gpu);save()
        models=[str(parent),str(a.model)]
        for label,source in zip(('short','sustained'),protocol['sources']['responses']):
            out=a.output/(label+'_dev8')
            run([sys.executable,str(a.code/'scripts/wmrl_audit_action_responses.py'),'--responses',source,
                 '--models',*models,'--arrival',str(arrival),'--output',str(out),'--draws','8','--decompose-population'],
                a.output/(label+'_dev8.log'))
            state['completed_audits'].append(str(out));save()
        for label in ('old','new'):
            contract=load(a.predecessor.parent/(label+'_reward1024/protocol.json'));out=a.output/(label+'_reward1024')
            run([sys.executable,str(a.code/'scripts/wmrl_audit_rewards.py'),'--data',*contract['data_sources'],
                 '--models',*models,'--output',str(out),'--batches','1024','--sampling-seed','29021'],a.output/(label+'_reward1024.log'))
            state['completed_audits'].append(str(out));save()
        state.update(status='complete',stage='complete',finished_at=time.time());save()
        run([sys.executable,str(summaries[0]),'--state',str(a.output/'queue_state.json'),
             '--reference-state',str(a.predecessor),'--output',str(a.summary)],a.output/'summary.log')
    except BaseException as error:
        state.update(status='failed',error=repr(error),finished_at=time.time());save();raise


if __name__=='__main__':main()
