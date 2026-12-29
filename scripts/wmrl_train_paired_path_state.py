#!/usr/bin/env python3
"""Train the full continuous-position model with complementary paired targets.

Retain all original learned modules, facts,4144 fitting/824 held responses,
4000-step budget, Adam, sampling and selector. The explicit changes are v16
position evolution and the difference-plus-common position terms. Compare all
six final/selected/parent weights to the completed v15 training experiment.
This is an equal-budget complete-model comparison, not a single-factor claim.
"""
from pathlib import Path
import argparse,hashlib,json,os,pickle,shutil,subprocess,sys,time
import numpy as np


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('code','reference-state','fixed-state','position-proof','tests-proof','gradient-proof','runtime-proof','environment','output','summary'):
        ap.add_argument('--'+name,type=Path,required=True)
    a=ap.parse_args()
    for k,v in vars(a).items():setattr(a,k,v.resolve())
    if a.output.exists() or a.summary.exists():raise FileExistsError('New immutable outputs required')
    # Set device visibility before importing any model/JAX module.
    os.environ.update(CUDA_VISIBLE_DEVICES='2',XLA_PYTHON_CLIENT_PREALLOCATE='false',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    os.environ.pop('JAX_PLATFORMS',None)
    sys.path.insert(0,str(a.code))
    from scripts.wmrl_atomic_json import write
    from src.wmrl import rssm as M,causal_rewards as C,graph as G,rssm_training as T
    from scripts.wmrl_adapt_action_dynamics import mask_joint_hdv_graph_gradients
    if Path(M.__file__).resolve()!=a.code/'src/wmrl/rssm.py':raise ValueError('Wrong training tree')
    load=lambda p:json.loads(Path(p).read_text());sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    reference=load(a.reference_state);fixed=load(a.fixed_state);parent=Path(fixed['candidate']);old_parent=Path(reference['parent'])
    if reference['status']!='complete' or len(reference['completed_audits'])!=4 or reference['steps']!=4000:
        raise ValueError('Complete original4000-step experiment required')
    before=pickle.loads(old_parent.read_bytes())['params'];after=pickle.loads(parent.read_bytes())['params'];C.validate(before);C.validate(after)
    if set(after)-set(before)!={M.CONTINUOUS_PROGRESS_KEY} or not M.uses_continuous_progress(after):raise ValueError('Only continuous position migration may alter initialization')
    if any(after[k].tobytes()!=v.tobytes() for k,v in before.items()):raise ValueError('Original learned initialization changed')
    code=Path(reference['inference_code']);geometry=['src/control/conflict_gap_controller.py',*G.geometry_contract()['sha256']]
    for name in geometry:
        if (a.code/name).read_bytes()!=(code/name).read_bytes():raise ValueError('Original road/controller changed')
    protocol_path=a.reference_state.parent/'training/protocol.json';original_protocol=load(protocol_path)
    command=list(reference['command']);command[0]=sys.executable;command[1]=str(a.code/'scripts/wmrl_adapt_action_dynamics.py')
    command[command.index('--parent')+1]=str(parent);command[command.index('--output')+1]=str(a.output/'training')
    if '--inside-path-effect' in command or '--inside-path-common' in command:raise ValueError('Unexpected preexisting auxiliary targets')
    command+=['--inside-path-effect','--inside-path-common']
    if command[command.index('--steps')+1]!='4000':raise ValueError('Original complete budget required')
    local=Path(__file__).resolve().parent
    summary_files=[local/name for name in ('wmrl_summarize_complete_training.py','wmrl_compare_audit_members.py','wmrl_compare_reward_members.py','wmrl_compare_response_audits.py')]
    files=[Path(__file__).resolve(),a.reference_state,protocol_path,a.tests_proof,a.gradient_proof,a.runtime_proof,a.environment,
        parent,old_parent,Path(fixed['arrival']),*map(Path,reference['model_roles'].values()),*summary_files,
        *[a.code/name for name in geometry],*[code/name for name in geometry],
        *[a.code/'scripts'/name for name in ('wmrl_atomic_json.py','wmrl_adapt_action_dynamics.py','wmrl_audit_action_responses.py','wmrl_audit_rewards.py')],
        *sorted((a.code/'src/wmrl').glob('*.py'))]
    hashes={str(p):sha(p) for p in files};a.output.mkdir(parents=True)
    state=dict(status='waiting_for_complete_fixed_control',scope=__doc__,source_sha256=hashes,
        reference_state=str(a.reference_state),fixed_state=str(a.fixed_state),position_proof=str(a.position_proof),
        parent=str(parent),reference_parent=str(old_parent),command=command,training_code=str(a.code),inference_code=str(a.code),
        equal_total_budget_complete_model_comparison=True,isolated_single_factor=False,identical_learned_initialization=True,
        steps=4000,draws=8,reward_batches_per_domain=1024,completed_audits=[],actor_trained=False,joint_qualified=False,formal_acceptance_evaluated=False)
    save=lambda:write(a.output/'queue_state.json',state)
    def frozen():
        if any(sha(p)!=h for p,h in hashes.items()):raise ValueError('Frozen complete training input changed')
    def proof(path):
        d=load(path)
        if d['status']!='complete' or any(sha(p)!=h for p,h in d['source_sha256'].items()):raise ValueError('Incomplete or changed proof: '+str(path))
        return d
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='2',XLA_PYTHON_CLIENT_PREALLOCATE='false',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    env.pop('JAX_PLATFORMS',None)
    def run(cmd,log):
        frozen()
        with log.open('x') as stream:subprocess.run(cmd,cwd=a.code,env=env,stdout=stream,stderr=subprocess.STDOUT,check=True)
        frozen()
    save()
    try:
        tests=proof(a.tests_proof);gradient=proof(a.gradient_proof);runtime=proof(a.runtime_proof)
        if tests['test_exit_code']!=0 or tests['tests_passed']!=7 or not tests['trainer_ast_equal_without_new_common_term']:
            raise ValueError('Complete new supervision regression/AST proof required')
        if not tests['prediction_labels_fit_statistics_ast_equal']:
            raise ValueError('Complete unchanged prediction and target contract required')
        runtime_code=Path(fixed['inference_code'])
        for name in tests['unchanged_model_modules']:
            if (a.code/'src/wmrl'/name).read_bytes()!=(runtime_code/'src/wmrl'/name).read_bytes():
                raise ValueError('Runtime proof cannot be reused for a changed model module: '+name)
        if len(gradient['batches'])!=8 or gradient['legacy_loss_metric_gradient_arrays_byte_equal']!=928 or gradient['source_sha256'].get(str(parent))!=sha(parent):
            raise ValueError('Complete exact-parent full-gradient proof required')
        summary=gradient['summary']['joint_inside_path']
        if not summary['difference_and_common']<min(summary['before'],summary['difference_only']):raise ValueError('No local complete paired-position improvement')
        if runtime['frames_completed']!=1722 or runtime['source_sha256'].get(str(parent))!=sha(parent):raise ValueError('Complete actual-parent runtime proof required')
        deadline=time.monotonic()+5*3600
        while True:
            fixed=load(a.fixed_state);position=load(a.position_proof) if a.position_proof.exists() else {}
            if any(d.get('status') in ('failed','aborted') for d in (fixed,position)):raise RuntimeError('A prerequisite failed operationally')
            if fixed['status']=='complete' and position.get('status')=='complete':break
            if time.monotonic()>deadline:raise TimeoutError('Complete fixed-weight audits and coordinate evidence required')
            time.sleep(5)
        fixed=proof(a.fixed_state);position=proof(a.position_proof)
        if len(fixed['completed_audits'])!=4 or position['cases']!=4968:raise ValueError('Incomplete fixed comparison population')
        hashes.update({str(p):sha(p) for p in (a.fixed_state,a.position_proof)})
        for label in ('short_dev8','sustained_dev8','old_reward1024','new_reward1024'):
            path=a.reference_state.parent/label/'protocol.json';hashes[str(path)]=sha(path)
        state['status']='waiting_for_memory';save()
        while True:
            memory={line.split(':')[0]:int(line.split()[1]) for line in Path('/proc/meminfo').read_text().splitlines()}
            available=memory['MemAvailable']/2**20
            if available>=85:break
            if time.monotonic()>deadline:raise TimeoutError('85GiB available memory required')
            time.sleep(5)
        if shutil.disk_usage(Path.home()).free/2**30<50:raise RuntimeError('Preserve50GiB home free-space floor')
        packages=json.loads(subprocess.check_output([sys.executable,'-c','import json,importlib.metadata as m;print(json.dumps(sorted([[d.metadata["Name"],d.version] for d in m.distributions()])))'],text=True,env=env))
        if packages!=load(a.environment)['packages']:raise ValueError('Original environment changed')
        gpu=subprocess.check_output(['nvidia-smi','--id=2','--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
        if gpu!='GPU-33a272d8-8284-b6c9-5284-40b328b5674e':raise ValueError('GPU identity changed')
        state.update(status='running',stage='full_training',started_at=time.time(),available_memory_gib=available,gpu=gpu);save();run(command,a.output/'training.log')
        current_protocol=load(a.output/'training/protocol.json')
        changes={k for k in original_protocol.keys()|current_protocol.keys() if original_protocol.get(k)!=current_protocol.get(k)}
        expected={'parent_sha256','code_sha256','autonomous_path_progress_schema','inside_path_effect_statistics','inside_path_effect_scope','inside_path_common_weight','inside_path_common_scope'}
        if changes!=expected:raise ValueError('Unplanned training contract change: '+repr(changes))
        write(a.output/'protocol_preservation.json',dict(changed_fields=sorted(changes),original_budget_sampling_optimizer_selector_preserved=True,
            explicit_model_and_supervision_changes=True,reference_sha256=sha(protocol_path),candidate_sha256=sha(a.output/'training/protocol.json')))
        current=dict(final=str(a.output/'training/final_model.pkl'),selected=str(a.output/'training/selected_model.pkl'),parent=str(parent))
        for path in current.values():
            params=pickle.loads(Path(path).read_bytes())['params'];C.validate(params)
            if set(params)!=set(after) or any(params[k].shape!=v.shape for k,v in after.items()):raise ValueError('A complete module changed shape or disappeared')
            delta={k:np.asarray(params[k])-v for k,v in after.items()};allowed=mask_joint_hdv_graph_gradients(delta,T.outcome_readout,np)
            if any(not np.array_equal(delta[k],allowed[k]) for k in delta):raise ValueError('Frozen calibrated module changed')
        models={**current,**{'reference_'+name:path for name,path in reference['model_roles'].items() if name in ('final','selected','parent')}}
        hashes.update({p:sha(p) for p in models.values()});state.update(stage='independent_audits',model_roles=models,models_sha256={p:sha(p) for p in models.values()});save()
        for label,source in zip(('short','sustained'),original_protocol['sources']['responses']):
            out=a.output/(label+'_dev8');run([sys.executable,str(a.code/'scripts/wmrl_audit_action_responses.py'),'--responses',source,'--models',*models.values(),'--arrival',fixed['arrival'],'--output',str(out),'--draws','8','--decompose-population'],a.output/(label+'_dev8.log'))
            state['completed_audits'].append(str(out));save()
        for label in ('old','new'):
            contract=load(a.reference_state.parent/(label+'_reward1024/protocol.json'));out=a.output/(label+'_reward1024')
            run([sys.executable,str(a.code/'scripts/wmrl_audit_rewards.py'),'--data',*contract['data_sources'],'--models',*models.values(),'--output',str(out),'--batches','1024','--sampling-seed','29021'],a.output/(label+'_reward1024.log'))
            state['completed_audits'].append(str(out));save()
        state.update(status='complete',stage='complete',finished_at=time.time());save()
        run([sys.executable,str(summary_files[0]),'--state',str(a.output/'queue_state.json'),'--output',str(a.summary)],a.output/'summary.log')
    except BaseException as error:
        state.update(status='failed',error=repr(error),finished_at=time.time());save();raise


if __name__=='__main__':main()
