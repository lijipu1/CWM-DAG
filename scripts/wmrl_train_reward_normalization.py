#!/usr/bin/env python3
"""Run full fixed factual reward population normalization against its control.

Preserve every102-array model module, inference, target, data,4000-step budget,
Adam, response losses, sampling, departure supervision and original selector.
Change only the four factual event denominators to the exact complete training
stratum expectations. Require all prior full audits and both local diagnostics.
"""
from pathlib import Path
import argparse,hashlib,json,os,pickle,shutil,subprocess,sys,time
import numpy as np


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('code','reference-state','reference-summary','reference-positions','prior-state','prior-summary','prior-positions','tests-proof','gradient-proof','sequence-proof','runtime-proof','population-proof','environment','output','summary'):
        ap.add_argument('--'+name,type=Path,required=True)
    a=ap.parse_args()
    for k,v in vars(a).items():setattr(a,k,v.resolve())
    if a.output.exists() or a.summary.exists():raise FileExistsError('New immutable outputs required')
    os.environ.update(CUDA_VISIBLE_DEVICES='2',XLA_PYTHON_CLIENT_PREALLOCATE='false',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    os.environ.pop('JAX_PLATFORMS',None);sys.path.insert(0,str(a.code))
    from scripts.wmrl_atomic_json import write
    from src.wmrl import rssm as M,causal_rewards as C,graph as G,rssm_training as T
    from scripts.wmrl_adapt_action_dynamics import mask_joint_hdv_graph_gradients
    if Path(M.__file__).resolve()!=a.code/'src/wmrl/rssm.py':raise ValueError('Wrong training tree')
    load=lambda p:json.loads(Path(p).read_text());sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    reference=load(a.reference_state);parent=Path(reference['parent']);code=Path(reference['inference_code'])
    before=pickle.loads(parent.read_bytes())['params'];C.validate(before)
    if not M.uses_continuous_progress(before):raise ValueError('Exact complete continuous-position parent required')
    geometry=['src/control/conflict_gap_controller.py',*G.geometry_contract()['sha256']]
    for name in [*geometry,*[str(p.relative_to(code)) for p in (code/'src/wmrl').glob('*.py') if p.name!='rssm_training.py']]:
        if (a.code/name).read_bytes()!=(code/name).read_bytes():raise ValueError('Model inference/controller changed: '+name)
    command=list(reference['command']);command[0]=sys.executable;command[1]=str(a.code/'scripts/wmrl_adapt_action_dynamics.py')
    command[command.index('--output')+1]=str(a.output/'training')
    if '--factual-reward-denominator-audit' in command or not all(v in command for v in ('--confirmed-departure-supervision','--balance-common-position-gradients','--phase-proposal-supervision','--inside-path-common','--inside-path-effect','--joint-hdv-graph')):
        raise ValueError('Unchanged complete paired-position control required')
    command.extend(['--factual-reward-denominator-audit',str(a.population_proof)])
    if command[command.index('--steps')+1]!='4000' or Path(command[command.index('--parent')+1])!=parent:
        raise ValueError('Original full budget and identical parent required')
    local=Path(__file__).resolve().parent
    summary_files=[local/name for name in ('wmrl_summarize_reward_normalization.py','wmrl_compare_audit_members.py','wmrl_compare_reward_members.py','wmrl_compare_response_audits.py')]
    files=[Path(__file__).resolve(),parent,a.tests_proof,a.gradient_proof,a.sequence_proof,a.runtime_proof,a.population_proof,a.environment,*summary_files,
        *[a.code/name for name in geometry],*[code/name for name in geometry],
        *[a.code/'scripts'/name for name in ('wmrl_atomic_json.py','wmrl_adapt_action_dynamics.py','wmrl_audit_action_responses.py','wmrl_audit_rewards.py')],
        *sorted((a.code/'src/wmrl').glob('*.py'))]
    hashes={str(p):sha(p) for p in files};a.output.mkdir(parents=True)
    state=dict(status='waiting_for_reference_completion',scope=__doc__,source_sha256=hashes,
        reference_state=str(a.reference_state),reference_summary=str(a.reference_summary),reference_positions=str(a.reference_positions),
        prior_state=str(a.prior_state),prior_summary=str(a.prior_summary),prior_positions=str(a.prior_positions),
        parent=str(parent),reference_parent=str(parent),command=command,training_code=str(a.code),inference_code=str(a.code),
        equal_total_budget_complete_model_comparison=True,isolated_single_factor=True,identical_learned_initialization=True,
        steps=4000,draws=8,reward_batches_per_domain=1024,completed_audits=[],actor_trained=False,joint_qualified=False,formal_acceptance_evaluated=False)
    save=lambda:write(a.output/'queue_state.json',state)
    def frozen():
        if any(sha(p)!=h for p,h in hashes.items()):raise ValueError('Frozen training input changed')
    def proof(path):
        d=load(path)
        if d['status']!='complete' or any(sha(p)!=h for p,h in d['source_sha256'].items()):raise ValueError('Incomplete or changed proof: '+str(path))
        return d
    env=dict(os.environ)
    def run(cmd,log):
        frozen()
        with log.open('x') as stream:subprocess.run(cmd,cwd=a.code,env=env,stdout=stream,stderr=subprocess.STDOUT,check=True)
        frozen()
    save()
    try:
        tests=proof(a.tests_proof);gradient=proof(a.gradient_proof);sequence=proof(a.sequence_proof)
        runtime=proof(a.runtime_proof);population=proof(a.population_proof)
        if (tests['tests_passed']!=4 or len(tests['unchanged_original_model_modules'])!=28
                or not tests['all_inference_and_controller_bytes_unchanged']
                or not tests['all_original_losses_and_sampler_ast_preserved']):
            raise ValueError('Complete original model and four conditional event terms must be preserved')
        if len(gradient['batches'])!=8 or gradient['default_arrays_byte_equal']!=952:
            raise ValueError('Complete original factual losses and102 gradients must match byte for byte')
        if (len(sequence['updates'])!=16 or sequence['predeclared_optimizer_steps']!=16
                or any(len(rows)!=8 for rows in sequence['evaluations'].values())):
            raise ValueError('Complete persistent-Adam alternating comparison required')
        if sequence['summary']['events']['hdv_event']['population']>=sequence['summary']['events']['hdv_event']['original']:
            raise ValueError('No local cross-batch HDV event benefit; review before long training')
        if population['frozen_files_verified']!=19746 or set(population['pools'])!={'old','new','intervention'}:
            raise ValueError('Full original fitting-pool event distribution required')
        for evidence in (gradient,sequence):
            if evidence['source_sha256'].get(str(parent))!=sha(parent):raise ValueError('Exact-parent local probe required')
        if runtime['frames_completed']!=1722 or runtime['source_sha256'].get(str(parent))!=sha(parent):
            raise ValueError('Complete exact-parent runtime proof required')
        for evidence in (tests,gradient,sequence,runtime,population):hashes.update(evidence['source_sha256'])
        state['single_reset_step_summary']=gradient['summary']
        state['persistent_optimizer_summary']=sequence['summary']
        state['local_scope']='Predeclared fitting-only short sequence; mixed effects retained, no generalization or traffic claim'
        save()
        deadline=time.monotonic()+5*3600
        while True:
            reference=load(a.reference_state)
            positions=load(a.reference_positions) if a.reference_positions.exists() else {}
            summary=load(a.reference_summary) if a.reference_summary.exists() else {}
            prior=load(a.prior_state)
            prior_positions=load(a.prior_positions) if a.prior_positions.exists() else {}
            prior_summary=load(a.prior_summary) if a.prior_summary.exists() else {}
            all_prerequisites=(reference,positions,summary,prior,prior_positions,prior_summary)
            if any(d.get('status') in ('failed','aborted') for d in all_prerequisites):raise RuntimeError('Prerequisite failed operationally')
            if all(d.get('status')=='complete' for d in all_prerequisites):break
            if time.monotonic()>deadline:raise TimeoutError('Complete reference audits and full position evidence required')
            time.sleep(5)
        reference=proof(a.reference_state);positions=proof(a.reference_positions)
        prior=proof(a.prior_state);prior_positions=proof(a.prior_positions)
        if len(prior['completed_audits'])!=4 or prior['steps']!=4000 or prior_positions['cases']!=4968:raise ValueError('Complete previous experiment required')
        if any(sha(p)!=h for p,h in prior_summary['input_sha256'].items()):raise ValueError('Previous complete summary inputs changed')
        if len(reference['completed_audits'])!=4 or reference['steps']!=4000 or positions['cases']!=4968:raise ValueError('Incomplete original comparison population')
        if any(sha(p)!=h for p,h in summary['input_sha256'].items()):raise ValueError('Completed reference summary changed')
        if any(report['models'][r]['diagnostic_screen_pass'] for report in (summary,prior_summary) for r in ('final','selected')):
            state.update(status='not_started_reference_passed_screen',reason='Proceed to original formal64 qualification before another diagnostic training');save();return
        protocol_path=a.reference_state.parent/'training/protocol.json';original_protocol=load(protocol_path)
        arrival=Path(reference['arrival'])
        hashes.update({str(p):sha(p) for p in (a.reference_state,a.reference_summary,a.reference_positions,a.prior_state,a.prior_summary,a.prior_positions,protocol_path,arrival)})
        for label in ('short_dev8','sustained_dev8','old_reward1024','new_reward1024'):
            path=a.reference_state.parent/label/'protocol.json';hashes[str(path)]=sha(path)
        # Freeze nested audit and model inputs as well as summary containers.
        hashes.update(summary['input_sha256']);hashes.update(prior_summary['input_sha256'])
        state.update(status='waiting_for_memory',arrival=str(arrival));save()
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
        if changes!={'code_sha256','factual_event_denominators','factual_event_normalization','factual_event_normalization_audit'}:raise ValueError('Unplanned training contract change: '+repr(changes))
        write(a.output/'protocol_preservation.json',dict(changed_fields=sorted(changes),original_budget_sampling_adam_selector_preserved=True,
            isolated_factual_event_normalization_change=True,reference_sha256=sha(protocol_path),candidate_sha256=sha(a.output/'training/protocol.json')))
        current=dict(final=str(a.output/'training/final_model.pkl'),selected=str(a.output/'training/selected_model.pkl'),parent=str(parent))
        for path in current.values():
            params=pickle.loads(Path(path).read_bytes())['params'];C.validate(params)
            if set(params)!=set(before) or any(params[k].shape!=v.shape for k,v in before.items()):raise ValueError('Complete module changed shape or disappeared')
            delta={k:np.asarray(params[k])-v for k,v in before.items()};allowed=mask_joint_hdv_graph_gradients(delta,T.outcome_readout,np)
            if any(not np.array_equal(delta[k],allowed[k]) for k in delta):raise ValueError('Frozen calibrated module changed')
        models={**current,**{'reference_'+name:path for name,path in reference['model_roles'].items() if name in ('final','selected','parent')}}
        unique_models=list(dict.fromkeys(models.values()))
        hashes.update({p:sha(p) for p in unique_models});state.update(stage='independent_audits',model_roles=models,models_sha256={p:sha(p) for p in unique_models});save()
        for label,source in zip(('short','sustained'),original_protocol['sources']['responses']):
            out=a.output/(label+'_dev8');run([sys.executable,str(a.code/'scripts/wmrl_audit_action_responses.py'),'--responses',source,'--models',*unique_models,'--arrival',str(arrival),'--output',str(out),'--draws','8','--decompose-population'],a.output/(label+'_dev8.log'))
            state['completed_audits'].append(str(out));save()
        for label in ('old','new'):
            contract=load(a.reference_state.parent/(label+'_reward1024/protocol.json'));out=a.output/(label+'_reward1024')
            run([sys.executable,str(a.code/'scripts/wmrl_audit_rewards.py'),'--data',*contract['data_sources'],'--models',*unique_models,'--output',str(out),'--batches','1024','--sampling-seed','29021'],a.output/(label+'_reward1024.log'))
            state['completed_audits'].append(str(out));save()
        state.update(status='complete',stage='complete',finished_at=time.time());save()
        run([sys.executable,str(summary_files[0]),'--state',str(a.output/'queue_state.json'),'--output',str(a.summary)],a.output/'summary.log')
    except BaseException as error:
        state.update(status='failed',error=repr(error),finished_at=time.time());save();raise


if __name__=='__main__':main()
