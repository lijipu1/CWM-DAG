#!/usr/bin/env python3
"""Train a candidate only from exact-checkpoint reward/R2/population evidence.

The world model, boundary generator and original acceptance contract stay fixed.
A learned candidate is not a promoted/default policy or a paired-return result.
"""
from pathlib import Path
import argparse,json,pickle,hashlib,sys,os,shutil,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE','false')
import numpy as np
from src.wmrl import rssm as M,sequence_data as D,causal_rewards as C,curriculum as U,fork_credit as F,arrivals as A,history_policy as HP


FORECAST_SOURCE_FILES=tuple('src/wmrl/'+name+'.py' for name in (
    'arrivals','population_rollout','sequence_data','rssm_training','rssm','graph',
    'causal_features','causal_rewards','obs','path_progress','exit_support',
    'path_progress_data','history_policy'))


def policy_history_dimension(model,enabled=True):
    """Use the complete causal ledger already supplied to imagined rewards."""
    if not enabled or 'causal_mean' not in model:return 0
    dimension=model['causal_mean'].shape[-1]-90
    if dimension not in (103,187,259):raise ValueError('Unsupported complete policy history')
    return dimension


def initialize_control_parameters(model,seed,history=True):
    options=dict(history_dim=policy_history_dimension(model,history),
        lane_geometry=M.uses_lane_geometry(model),noncooperative_obstacles=M.uses_noncooperative_obstacles(model))
    return M.init_actor(seed,**options),M.init_critic(seed,**options)


def critic_audit_prediction(model,value,b,xp,modulator=None):
    """Audit with the same frozen normalization and prefix as Critic warmup."""
    history=HP.normalize(model,b.get('reward_history'),xp) if 'causal_mean' in model else None
    return M.critic_per_token(value,(b['h'],b['z']),b['raw'],b['mask'],b['ctrl'],xp,
        modulator,b['lane'],history)


def training_anchor_weights(cases,completion,physical_lane=False):
    """Use every fully audited v8 anchor, not a small display-card shortlist."""
    if physical_lane:
        roots=completion if isinstance(completion,(list,tuple)) else [completion]
        audited={row['case_id'] for root in roots for path in Path(root).glob('*/completion_report.json')
                 for row in json.loads(path.read_text())['results']}
        weights={c['card']['case_id']:1. for c in cases
                 if c['card']['verified_window_win'] and c['card']['case_id'] in audited}
        if not weights:raise ValueError('No full-continuation training anchors in the requested source pools')
    else:
        weights={c['case_id']:1. for c in F.select_cards(cases) if c['verified_window_win']}
    weights,audit=F.full_episode_weights(weights,completion,require_role_nonworsening=physical_lane)
    audit['selection']='all available complete audited cases; ICV and HDV nonworsening' if physical_lane else 'historical per-option display shortlist'
    return weights,audit


def verify_forecast_code(protocol,root=ROOT):
    """A matching checkpoint hash cannot certify changed rollout semantics."""
    hashes=protocol.get('code_sha256',{})
    for name in FORECAST_SOURCE_FILES:
        if hashes.get(name)!=hashlib.sha256((root/name).read_bytes()).hexdigest():
            raise ValueError('Forecast/replay code changed or was not recorded in the audit: '+name)


def verify_reward_domain(protocol,reports,expected_episodes,expected_counts):
    """Recompute the existing reward gate on each full, fixed domain separately."""
    if (protocol.get('batches')!=1024 or protocol.get('sampling_seed')!=29021 or
        protocol.get('episodes')!=expected_episodes or protocol.get('validation_seeds')!=list(range(1061,1073))):
        raise ValueError('Incomplete or different fixed reward audit domain')
    if len(reports)!=1:raise ValueError('One exact checkpoint per reward domain required')
    roles=reports[0]['roles'];names=('icv_cooperative','icv_tail','hdv_externality')
    for name,count in zip(names,expected_counts):
        role=roles[name];values=np.asarray([role['ratio'],*role['bootstrap95_ratio']])
        if (role['contexts']!=count or not np.isfinite(values).all() or role['ratio']>.9 or
            role['bootstrap95_ratio'][1]>=1):raise ValueError('Fixed reward gate failed: '+name)
    if not reports[0]['reward_gate']:raise ValueError('Reward audit explicitly failed')


def verify_response_evidence(protocol,report,model_sha,arrival_sha):
    """Require useful physical effects before trusting model-based action search.

    This is a model capability check, separate from the unchanged real SUMO
    safety/tail/throughput acceptance. Eight-draw diagnostics cannot qualify.
    """
    paths=[name for name,digest in protocol.get('models',{}).items() if digest==model_sha]
    if len(paths)!=1 or protocol.get('arrival_sha256')!=arrival_sha:
        raise ValueError('Action-response audit checkpoint or arrival model differs')
    if protocol.get('draws',0)<64 or protocol.get('horizons')!=[1,5,20]:
        raise ValueError('Action-response qualification needs full64-draw horizons')
    if protocol.get('cases',{}).get('split')!='development' or protocol['cases'].get('cases')!=176:
        raise ValueError('Full fixed development interventions required')
    row=report['models'][paths[0]]
    if row['cases']!=176 or row['overflow']!=0:raise ValueError('Missing action-response cases or population overflow')
    for name,indices in [('initial_cohort',(1,2)),('population',(2,))]:
        r=row['results'][name]
        error=np.asarray(r['effect_mse'],float);zero=np.asarray(r['zero_effect_mse'],float)
        if not np.isfinite(error).all() or not np.isfinite(zero).all() or np.any(error<0) or np.any(zero<0):
            raise ValueError('Invalid action-response metrics')
        if error.shape!=(3,3 if name=='initial_cohort' else 2) or error.shape!=zero.shape:
            raise ValueError('Incomplete physical action-response fields')
        if np.any(error[list(indices)]>zero[list(indices)]):
            raise ValueError('Action-response effects worse than zero effect: '+name)
    return float(protocol['intervention_hold_s'])


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data',type=Path,nargs='+',required=True);ap.add_argument('--model',type=Path,required=True)
    ap.add_argument('--arrival',type=Path,required=True);ap.add_argument('--reward-audit',type=Path,required=True)
    ap.add_argument('--model-audit',type=Path,required=True);ap.add_argument('--population-audit',type=Path,required=True)
    ap.add_argument('--policy-reward-audit',type=Path,required=True)
    ap.add_argument('--policy-model-audit',type=Path,required=True)
    ap.add_argument('--response-audits',type=Path,nargs='+',required=True)
    ap.add_argument('--fork-data',type=Path,nargs='+',required=True);ap.add_argument('--fork-completion',type=Path,nargs='+',required=True)
    ap.add_argument('--output',type=Path,required=True);ap.add_argument('--warmup',type=int,default=5000)
    ap.add_argument('--steps',type=int,default=2000);ap.add_argument('--cache-batches',type=int,default=512)
    ap.add_argument('--legacy-policy-without-history',action='store_true',
        help='Explicit historical reproduction only: disable the existing complete observable-history Actor/Critic adapters')
    a=ap.parse_args()
    if min(a.warmup,a.steps,a.cache_batches)<=0:ap.error('Positive complete training budgets required')
    if a.output.exists():raise FileExistsError(a.output)
    a.output.mkdir(parents=True)
    save=lambda n,v:(a.output/n).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
    def log(**row):
        print(json.dumps(row),flush=True)
        with (a.output/'train.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
    model_bytes=a.model.read_bytes();model_sha=hashlib.sha256(model_bytes).hexdigest()
    model=pickle.loads(model_bytes);C.validate(model['params'])
    evidence={}
    for name,path in [('reward',a.reward_audit),('model',a.model_audit),('population',a.population_audit),
                      ('policy_reward',a.policy_reward_audit),('policy_model',a.policy_model_audit)]:
        protocol=json.loads((path/'protocol.json').read_text())
        hashes=protocol.get('model_sha256')
        values=hashes.values() if isinstance(hashes,dict) else [hashes]
        if model_sha not in values:raise ValueError(name+' audit is for a different checkpoint')
        verify_forecast_code(protocol)
        evidence[name]=protocol
    rewards=json.loads((a.reward_audit/'reward_audit.json').read_text())
    verify_reward_domain(evidence['reward'],rewards,576,(676580,676580,702080))
    verify_reward_domain(evidence['policy_reward'],json.loads((a.policy_reward_audit/'reward_audit.json').read_text()),
                         288,(659090,659090,694974))
    physics=json.loads((a.model_audit/'model_report.json').read_text())
    if not (physics['r2_pass'] and physics['stage1_pass'] and physics['one_and_five_step_below_persistence']):
        raise ValueError('Original R2/physical capability gate failed')
    policy_physics=json.loads((a.policy_model_audit/'model_report.json').read_text())
    if not (policy_physics['domain_r2_pass'] and policy_physics['one_and_five_step_below_persistence']):
        raise ValueError('Known policy-domain R2/physical capability gate failed')
    population=json.loads((a.population_audit/'population_report.json').read_text())
    if not evidence['population'].get('stochastic_dynamics',False):
        raise ValueError('Actor qualification requires matching latent and survival sampling, not only mean dynamics')
    verify_forecast_code(evidence['population'])
    with np.load(a.arrival) as z:A.validate_model({k:z[k] for k in z.files})
    arrival_sha=hashlib.sha256(a.arrival.read_bytes()).hexdigest()
    if not population['population_diagnostic_pass'] or evidence['population']['arrival_sha256']!=arrival_sha:
        raise ValueError('Population model is not qualified for this exact boundary generator')
    response_holds=[];evidence['responses']=[]
    for path in a.response_audits:
        audit_protocol=json.loads((path/'protocol.json').read_text());verify_forecast_code(audit_protocol)
        if audit_protocol.get('code_sha256',{}).get('src/wmrl/action_response.py')!=hashlib.sha256((ROOT/'src/wmrl/action_response.py').read_bytes()).hexdigest():
            raise ValueError('Action-response target alignment/verification code changed')
        response_holds.append(verify_response_evidence(audit_protocol,json.loads((path/'response_report.json').read_text()),model_sha,arrival_sha))
        evidence['responses'].append(audit_protocol)
    if sorted(response_holds)!=[.4,2.4]:raise ValueError('Both short and sustained intervention qualifications required')
    protocol=dict(seed=61119,policy_kind=model['policy_kind'],model_sha256=model_sha,arrival_sha256=arrival_sha,
        train_seeds=[*range(1001,1025),*range(1049,1061)],warmup=a.warmup,steps=a.steps,cache_batches=a.cache_batches,
        action_interval_s=.4,delay_max_s=2.4,rush_max_s=.8,history=32,
        critic_gate='each role return MSE below zero baseline on separate uniform training replay windows',
        curriculum='4A H5 frozen gate, anchor .05;4B H10 frozen gate, anchor0;4C H20 gate live,anchor0',
        dual_initial=[1.5,2.4],dual_lr=.003,dual_bounds=[1,20],teacher_weight=.01,
        actor_history_dim=policy_history_dimension(model['params'],not a.legacy_policy_without_history),
        critic_history_dim=policy_history_dimension(model['params'],not a.legacy_policy_without_history),
        history_scope='complete observed prefix with frozen reward normalization; zero output adapters preserve all original parameters and initial function',
        qualification=evidence,formal_acceptance_evaluated=False,default_policy_replaced=False,
        code_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),*sorted((ROOT/'src/wmrl').glob('*.py'))]})
    save('protocol.json',protocol)
    for name in protocol['code_sha256']:
        path=a.output/'code_snapshot'/name;path.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,path)
    import jax,jax.numpy as jnp
    from src.wmrl import rssm_training as T
    if not any(d.platform=='gpu' for d in jax.devices()):raise RuntimeError('GPU required')
    p=jax.tree.map(jnp.asarray,model['params']);mean=jnp.asarray(model['mean']);scale=jnp.asarray(model['scale']);mod=model['modulator']
    with np.load(a.arrival) as z:arrival={k:jnp.asarray(z[k]) for k in z.files}
    log(event='qualification_passed',model_sha256=model_sha,arrival_sha256=arrival_sha)
    episodes=D.load(a.data,seeds=set(protocol['train_seeds']),interval_s=.4,exit_support=M.uses_exit_support(model['params']))
    if len(episodes)!=1728 or {e['seed'] for e in episodes}!=set(protocol['train_seeds']):raise ValueError('Full36-seed training pool required')
    log(event='replay_loaded',episodes=len(episodes))
    rng=np.random.default_rng(61119);build=T.cache_builder(mean,scale,mod);key=jax.random.key(61119)
    def cache(count,seed):
        crng=np.random.default_rng(seed);rows=[]
        for i in range(count):
            b=D.sample(episodes,crng,8,32,history_length=32,causal_history=C.history_mode(p),arrival_context=True,path_progress=M.uses_path_progress(p))
            rows.append(jax.device_get(build(p,b,jax.random.key(seed+i))))
            if (i+1)%64==0:log(event='cache_build',seed=seed,batches=i+1,total=count)
        return {k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
    train=cache(a.cache_batches,61119);held=cache(128,61120)
    for name,data in [('train',train),('held',held)]:np.savez_compressed(a.output/(name+'_cache.npz'),**data)
    cases=F.cases(a.fork_data,interval_s=.4)
    weights,audit=training_anchor_weights(cases,a.fork_completion,M.uses_lane_geometry(p))
    anchors=F.anchor_sequences(cases,weights,.4,causal_history=C.history_mode(p) if 'causal_mean' in p else False,canonical_lanes=M.uses_lane_geometry(p),path_progress=M.uses_path_progress(p))
    save('anchor_completion.json',audit);anchor_cache=[]
    for item in anchors:
        b={k:jnp.asarray(v[:,None]) for k,v in item['sequence'].items()}
        state,_=T.posterior(p,b,mean,scale,jax.random.key(61121))
        x=b['x'][-1];mask=b['mask'][-1]
        entry=dict(h=state[0][-1][0],z=state[1][-1][0],raw=x[0],
            x=M.normalized(x,mask,mean,scale,jnp)[0],mask=mask[0],ctrl=b['ctrl'][-1][0],lane=b['lane'][-1][0],
            action=item['action'],weight=item['weight'])
        if 'causal_mean' in p:entry['reward_history']=b['reward_history'][-1][0]
        anchor_cache.append(jax.device_get(entry))
    def replay():
        indices=rng.integers(len(train['h']),size=16);b={k:v[indices] for k,v in train.items()}
        if anchor_cache:
            rows=[anchor_cache[i] for i in rng.integers(len(anchor_cache),size=16)]
            b.update({'anchor_'+k:np.stack([r[k] for r in rows]) for k in rows[0]})
        return b
    actor,value=jax.tree.map(jnp.asarray,initialize_control_parameters(p,61119,not a.legacy_policy_without_history))
    optimizer,warmup,_=T.actor_critic_updaters(p,mean=mean,scale=scale,modulator=mod,interval_s=.4,arrival=arrival)
    vo=optimizer.init(value)
    for step in range(1,a.warmup+1):
        value,vo,loss=warmup(value,vo,replay())
        if step%500==0:log(event='critic_warmup',step=step,loss=float(loss))
        if step%1000==0:np.savez(a.output/'critic_warmup.npz',**jax.device_get(value))
    @jax.jit
    def critic_prediction(value,b):return critic_audit_prediction(p,value,b,jnp,mod)
    predictions=np.concatenate([np.asarray(critic_prediction(value,{k:v[i:i+32] for k,v in held.items()})) for i in range(0,len(held['h']),32)])
    icv=np.clip(held['raw'][...,12]+held['raw'][...,13],0,1)
    roles=np.stack([icv,icv,held['raw'][...,14]],-1)*held['has'][...,None]
    error=((predictions-held['returns'])**2*roles).sum((0,1),dtype=np.float64);zero=(held['returns']**2*roles).sum((0,1),dtype=np.float64)
    ratio=error/np.maximum(zero,1e-12);critic_report=dict(ratios=ratio.tolist(),passed=bool(np.all(ratio<1)),scope='separate train-pool windows, not validation/test',warmup=a.warmup)
    save('critic_report.json',critic_report);np.savez(a.output/'critic_warmup.npz',**jax.device_get(value))
    log(event='critic_audit',**critic_report)
    if not critic_report['passed']:
        save('status.json',dict(actor_trained=False,reason='critic calibration gate failed'));return
    target=value;ao=optimizer.init(actor);physical=train['returns']*D.TOKEN_REWARD_SCALE
    icv=train['has']*np.clip(train['raw'][...,12]+train['raw'][...,13],0,1);hdv=train['has']*train['raw'][...,14]
    tail=np.maximum(physical[...,1],0)*icv
    budgets=np.array([np.mean(.5*(tail.sum(-1)/np.maximum(icv.sum(-1),1)+tail.max(-1))),np.mean((np.maximum(physical[...,2],0)*hdv).sum(-1)/np.maximum(hdv.sum(-1),1))])
    duals=np.array(protocol['dual_initial'],np.float32);save('constraint_budgets.json',dict(budgets=budgets.tolist(),source='fixed training replay before actor updates'))
    updates={}
    for step in range(1,a.steps+1):
        stage=U.actor_stage(step,a.steps)
        if stage['stage'] not in updates:
            _,_,updates[stage['stage']]=T.actor_critic_updaters(p,horizon=stage['horizon'],anchor_weight=stage['anchor_weight'],
                gate_enabled=stage['gate_enabled'],mean=mean,scale=scale,modulator=mod,interval_s=.4,arrival=arrival)
            log(event='actor_stage',step=step,**stage)
        key,sub=jax.random.split(key)
        actor,ao,value,vo,target,metrics=updates[stage['stage']](actor,ao,value,vo,target,replay(),sub,duals)
        metrics={k:float(v) for k,v in metrics.items()}
        if not all(np.isfinite(list(metrics.values()))) or metrics['imagined_arrival_overflow']:
            raise ValueError('Nonfinite update or hidden population overflow')
        if stage['update_duals']:duals=np.clip(duals+.003*(np.array([metrics['imagined_tail'],metrics['imagined_hdv']])-budgets),1,20).astype(np.float32)
        if step==1 or step%100==0:log(event='actor_step',step=step,stage=stage['stage'],duals=duals.tolist(),**metrics)
        if step%500==0:
            destination=a.output/f'step_{step:05d}';destination.mkdir()
            M.export(destination/'policy.npz',model,jax.device_get(actor),dict(protocol=protocol,step=step,
                model_qualified=True,formal_acceptance_evaluated=False))
            with (destination/'training_state.pkl').open('wb') as f:
                pickle.dump(jax.device_get(dict(actor=actor,actor_optimizer=ao,critic=value,critic_optimizer=vo,
                    target=target,key=jax.random.key_data(key),duals=duals,step=step,rng_state=rng.bit_generator.state)),f)
    M.export(a.output/'policy.npz',model,jax.device_get(actor),dict(protocol=protocol,model_qualified=True,formal_acceptance_evaluated=False))
    np.savez(a.output/'critic.npz',**jax.device_get(value));save('status.json',dict(actor_trained=True,formal_acceptance_evaluated=False,default_policy_replaced=False))
    log(event='complete',actor_trained=True,formal_acceptance_evaluated=False)


if __name__=='__main__':main()
