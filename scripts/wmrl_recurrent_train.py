#!/usr/bin/env python3
"""Frozen-budget entity-graph world-model / per-vehicle imagined actor-critic experiment.

Uses only the approved training and validation pools. Development, selection,
and blind outcomes must never enter this script's replay. A failed R2 check
is saved explicitly and prevents actor training and export.
"""
from __future__ import annotations
import argparse, hashlib, json, os, pickle, sys, time, shutil, platform
from importlib.metadata import version
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE','false')
os.environ.setdefault('OMP_NUM_THREADS','1')
import numpy as np
from src.wmrl import sequence_data as D, rssm as M, graph as G, fork_credit as C, curriculum as U, causal_rewards as CR
from scripts.wmrl_design_credit import validate as validate_credit, manual_parameters
from src.wmrl.obs import RL_FEATURES

TRAIN=set(range(1001,1025))|set(range(1049,1061))
VAL=set(range(1061,1073))


def save_json(path,data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data',nargs='+',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--steps',type=int,default=2500,help='Update budget for explicit flat-training ablation')
    ap.add_argument('--actor-steps',type=int,default=2000)
    ap.add_argument('--batch',type=int,default=8)
    ap.add_argument('--curriculum',action='store_true',default=True,help='Default: strict capability-gated world model and H5/10/20 actor')
    ap.add_argument('--flat-training',dest='curriculum',action='store_false',help='Explicit single-stage ablation; original R2 still required')
    ap.add_argument('--stage-steps',type=int,nargs=3,default=[1500,1500,1500],help='Maximum updates per stage; no automatic promotion')
    ap.add_argument('--eval-every',type=int,default=250)
    ap.add_argument('--seed',type=int,default=7341)
    ap.add_argument('--credit',type=Path)
    ap.add_argument('--resume-model',type=Path)
    ap.add_argument('--use-resume-normalization',action='store_true',help='Explicitly retain parent training normalization when expanding the training pool')
    ap.add_argument('--overshoot-weight',type=float,default=.25)
    ap.add_argument('--actor-prior-bias',type=float,default=.5)
    ap.add_argument('--flows',type=int,nargs='+',default=[800,1000,1200,1400])
    ap.add_argument('--penetrations',type=float,nargs='+',default=[.1,.2,.4,.6,.8,1.])
    ap.add_argument('--train-seeds',type=int,nargs='+',default=sorted(TRAIN))
    ap.add_argument('--val-seeds',type=int,nargs='+',default=sorted(VAL))
    ap.add_argument('--interval',type=float,default=.4,choices=[.2,.4])
    ap.add_argument('--fork-data',type=Path,nargs='+')
    ap.add_argument('--fork-completion',type=Path,help='Audited complete-episode continuations; required for candidate actor fork anchors')
    ap.add_argument('--validation-batches',type=int,default=32)
    ap.add_argument('--cache-batches',type=int,default=128)
    ap.add_argument('--actor-batch',type=int,default=8)
    ap.add_argument('--critic-warmup',type=int,default=1000)
    ap.add_argument('--tail-sample-fraction',type=float,default=.5)
    ap.add_argument('--require-gpu',action='store_true')
    ap.add_argument('--model-only',action='store_true')
    ap.add_argument('--transition-objective',choices=['factorized','joint_st'],default='factorized',
                    help='Factor physical state likelihood from full-population survival; joint_st is the recorded ablation')
    ap.add_argument('--history',type=int,default=32,help='Strictly preceding burn-in frames; scored 32-frame windows stay identical')
    ap.add_argument('--start-stage',type=int,choices=[1,2],default=1,help='Stage 2 requires a previously certified Stage-1 checkpoint and fresh revalidation')
    a=ap.parse_args()
    if a.use_resume_normalization and not a.resume_model:ap.error('Parent normalization requires --resume-model')
    if not 0<=a.tail_sample_fraction<=1: ap.error("Tail sample fraction must be in [0,1]")
    if not 0<=a.overshoot_weight<=1 or not .5<=a.actor_prior_bias<=5:
        ap.error('Require overshoot weight in [0,1] and teacher prior bias in [.5,5]')
    if not set(a.train_seeds)<=TRAIN or not set(a.val_seeds)<=VAL:
        ap.error('Replay cannot use development, selection, or blind seeds')
    if a.curriculum and (len(set(a.train_seeds))<6 or len(set(a.val_seeds))<4):
        ap.error('Curriculum requires at least six training and four validation seeds')
    if any(v<=0 for v in (a.batch,a.actor_batch,a.cache_batches,a.validation_batches)):
        ap.error('Batch and cache counts must be positive')
    if a.eval_every<1 or min(a.stage_steps)<1: ap.error('Invalid curriculum/evaluation budget')
    if not 0<=a.history<=128:ap.error('History must contain 0..128 frames')
    if a.start_stage==2 and (not a.curriculum or not a.resume_model):ap.error('Stage-2 continuation requires curriculum and --resume-model')
    if a.curriculum and a.actor_steps<3 and not a.model_only: ap.error('Actor curriculum requires at least three updates')
    if any(v<0 for v in (a.steps,a.actor_steps,a.critic_warmup)): ap.error('Negative training budget')
    if a.output.exists() and any(a.output.iterdir()):
        raise FileExistsError('Use a fresh output directory to preserve experiment evidence')
    a.output.mkdir(parents=True,exist_ok=True)
    logf=(a.output/'train.log').open('w')
    def log(event,**kw):
        line=json.dumps(dict(event=event,**kw),allow_nan=False)
        print(line,flush=True);logf.write(line+'\n');logf.flush()
    import jax
    import jax.numpy as jnp
    from src.wmrl import rssm_training as T
    devices=[str(d) for d in jax.devices()]
    if a.require_gpu and not any(d.platform=='gpu' for d in jax.devices()):
        raise RuntimeError('Actual GPU training was required but no GPU backend is available')
    log('devices',devices=devices)
    proposal=None
    credit=manual_parameters()
    if a.credit:
        proposal=json.loads(a.credit.read_text())
        credit=validate_credit(proposal['parameters'])
        if not np.isclose(proposal['action_interval_s'],a.interval): raise ValueError('LLM proposal clock mismatch')
    modulator=credit['modulator_weights']
    anchors=[];anchor_completion=None
    if a.fork_data:
        all_cases=C.cases(a.fork_data,set(a.train_seeds),a.interval)
        if proposal:
            weights=C.validate_anchor_weights(proposal['anchor_weights'],proposal['training_cards'])
        else:
            weights={c['case_id']:1. for c in C.select_cards(all_cases) if c['verified_window_win']}
        if a.fork_completion:
            weights,anchor_completion=C.full_episode_weights(weights,a.fork_completion)
            save_json(a.output/'anchor_completion.json',anchor_completion)
        elif not a.model_only and any(weights.values()):
            raise ValueError('Candidate actor anchors require --fork-completion; short-window wins alone are insufficient')
        anchors=C.anchor_sequences(all_cases,weights,a.interval)
    elif proposal and any(proposal['anchor_weights'].values()):
        raise ValueError('Weighted causal anchors require their verified raw fork evidence')
    resume_payload=None
    if a.resume_model:
        with a.resume_model.open('rb') as f:resume_payload=pickle.load(f)
        if resume_payload.get('policy_kind') not in (M.POLICY_KIND,*CR.KINDS):
            raise ValueError('Unsupported resume architecture')
        if 'causal_mean' in resume_payload['params']:CR.validate(resume_payload['params'])
    selected_kind=resume_payload['policy_kind'] if resume_payload else M.POLICY_KIND
    protocol=dict(seed=a.seed,steps=sum(a.stage_steps[a.start_stage-1:]) if a.curriculum else a.steps,curriculum=a.curriculum,start_stage=a.start_stage,stage_steps=a.stage_steps,eval_every=a.eval_every,actor_steps=a.actor_steps,batch=a.batch,sequence=32,burnin=4,
                  train_seeds=a.train_seeds,val_seeds=a.val_seeds,flows=a.flows,penetrations=a.penetrations,
                  policy_kind=selected_kind,action_interval_s=a.interval,delay_max_s=2.4,rush_max_s=.8,
                  token_reward_scale=D.TOKEN_REWARD_SCALE.tolist(),geometry_sha256=G.geometry_contract()['sha256'],
                  tail_sample_fraction=a.tail_sample_fraction,fork_anchors=len(anchors),fork_case_ids=[r['case_id'] for r in anchors],
                  fork_completion=str(a.fork_completion) if a.fork_completion else None,anchor_completion=anchor_completion,
                  validation_batches=a.validation_batches,cache_batches=a.cache_batches,actor_batch=a.actor_batch,
                  critic_warmup=a.critic_warmup,full_seed_coverage=set(a.train_seeds)==TRAIN and set(a.val_seeds)==VAL,
                  min_auc=.75,imagination_horizon=20,lambda_return=.95,discount=.99**a.interval,
                  model_lr=.0003,actor_lr=.00015,devices=devices,credit=credit,
                  cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
                  checkpoint_selection='R2 and all reward ratios<=.9 first; then R2, lower worst reward ratio, higher AUC',
                  overshoot_weight=a.overshoot_weight,teacher_prior_bias=a.actor_prior_bias,
                  resume_model=str(a.resume_model) if a.resume_model else None,
                  use_resume_normalization=a.use_resume_normalization,reward_ratio_gate=.9,
                  sampling_contract='uniform-window target with exact stratified proposal importance correction',
                  auxiliary_regression='population MAE, separately normalized ICV/HDV; no proximity/class credit',
                  learning_rate_groups='all outcome readouts at full rate; physical dynamics retain backbone_lr_scale',
                  stage3_promotion='original R2 AND all three reward ratios <= .9, two consecutive checks',
                  reward_schema='exit_probability_times_typed_graph_conditional_cost',
                  causal_history=CR.history_mode(resume_payload['params']) if resume_payload and 'causal_mean' in resume_payload['params'] else False,
                  acceptance_unchanged=True,model_only=a.model_only,
                  transition_training='factorized_free_rollout_population_v2',transition_objective=a.transition_objective,preceding_history=a.history,
                  resume_model_sha256=hashlib.sha256(a.resume_model.read_bytes()).hexdigest() if a.resume_model else None,
                  environment=dict(python=sys.version,executable=sys.executable,platform=platform.platform(),
                    packages={k:version(k) for k in ('jax','jaxlib','numpy','optax','scipy')},
                    devices=[d.device_kind for d in jax.devices()]),
                  frozen_assets_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in [ROOT/'weights/world_model/checkpoint.pkl',ROOT/'weights/actor/checkpoint.pkl',
                        ROOT/'weights/ncf/ncf_v3b.npz',ROOT/'training_assets/occupancy_wm/occ_wm_r5.npz',
                        ROOT/'configs/wmrl/entity_graph_zero.yaml',ROOT/'configs/conflict_gap/rules/r5_llm_only.yaml']},
                  code_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in [*sorted((ROOT/'src/wmrl').glob('*.py')),ROOT/'src/control/conflict_gap_controller.py',ROOT/'scripts/wmrl_design_credit.py',Path(__file__)]})
    save_json(a.output/'protocol.json',protocol)
    for name in protocol['code_sha256']:
        snapshot=a.output/'code_snapshot'/name;snapshot.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(ROOT/name,snapshot)
    start=time.time()
    train=D.load(a.data,flows=a.flows,seeds=set(a.train_seeds),penetrations=a.penetrations,interval_s=a.interval)
    val=D.load(a.data,flows=a.flows,seeds=set(a.val_seeds),penetrations=a.penetrations,interval_s=a.interval)
    for split,seeds,episodes in [('train',a.train_seeds,train),('validation',a.val_seeds,val)]:
        expected={(f,round(p,3),seed) for f in a.flows for p in a.penetrations for seed in seeds}
        actual={(e['flow'],round(e['penetration'],3),e['seed']) for e in episodes}
        if expected-actual: raise ValueError(f'Missing {split} scenes: {sorted(expected-actual)}')
        for e in episodes:
            contract_path=Path(e['source'])/'controlled/runtime/rl_contract.json'
            if not contract_path.exists(): raise ValueError('Entity training requires an explicit replay contract')
            contract=json.loads(contract_path.read_text())
            if (not e['lane_identity_available'] or not contract['bilateral'] or contract.get('execution_schema')!='cgc_bilateral_v2' or
                contract['geometry_sha256']!=G.geometry_contract()['sha256'] or
                not np.isclose(contract['delay_max_s'],2.4) or not np.isclose(contract['rush_max_s'],.8)):
                raise ValueError('Replay geometry, lane, or signed action contract differs from model')
    log('replay',train_episodes=len(train),val_episodes=len(val),train_steps=sum(len(e['x']) for e in train),
        val_steps=sum(len(e['x']) for e in val),seconds=round(time.time()-start,1))
    manifest=[{k:e[k] for k in ('source','seed','flow','penetration','exploration_std','exploration_gate','interval_s','lane_identity_available','hdv_count','vehicles','unobserved')}|{'paired_sum':e['paired_sum'].tolist(),'input_sha256':{name:hashlib.sha256((Path(e['source'])/name).read_bytes()).hexdigest()
                  for name in ('controlled/runtime/rl_transitions.npz','controlled/runtime/rl_vehicle_ids.json','controlled/runtime/rl_contract.json','paired_vehicle_deltas.csv','paired_comparison.json','../../run_spec.json')}}
              for e in train+val]
    save_json(a.output/'replay_manifest.json',manifest)
    mean,scale=D.normalization(train)
    p={k:jnp.asarray(v) for k,v in M.init(a.seed).items()}
    if a.resume_model:
        old=resume_payload
        if old.get('policy_kind')!=selected_kind or old.get('modulator')!=modulator:
            raise ValueError('Resume architecture or FiLM contract mismatch')
        if a.use_resume_normalization:
            save_json(a.output/'normalization_comparison.json',dict(full_training_mean=mean.tolist(),full_training_scale=scale.tolist(),parent_mean=old['mean'].tolist(),parent_scale=old['scale'].tolist()))
            mean,scale=old['mean'],old['scale']
        if not np.array_equal(mean,old['mean']) or not np.array_equal(scale,old['scale']):
            raise ValueError('Resume normalization mismatch')
        if a.start_stage==2:
            parent=a.resume_model.parent
            gates=json.loads((parent/'curriculum_gates.json').read_text())
            certified=[r for r in gates if r['stage']==1 and r['step']<=old['report']['step']]
            if (old['report'].get('stage')!=1 or len(certified)<2 or
                not all(r['passed'] for r in certified[-2:]) or not certified[-1]['promoted'] or
                certified[-1]['step']!=old['report']['step']):
                raise ValueError('The parent checkpoint did not pass Stage 1 twice')
            for name in ('seed','batch','train_seeds','val_seeds','flows','penetrations','validation_batches','preceding_history','action_interval_s'):
                if old['protocol'].get(name)!=protocol.get(name):raise ValueError('Stage-1 continuation changes validation contract: '+name)
            if json.loads((parent/'replay_manifest.json').read_text())!=manifest:raise ValueError('Stage-1 continuation replay changed')
        p=jax.tree.map(jnp.asarray,old['params'])
    rng=np.random.default_rng(a.seed);key=jax.random.key(a.seed)
    optimizer,update=T.model_updater(jnp.asarray(mean),jnp.asarray(scale),credit=(credit['near_weight'],credit['overdue_weight']),overshoot_weight=a.overshoot_weight,modulator=modulator,interval_s=a.interval,transition_objective=a.transition_objective)
    opt=optimizer.init(p)
    evaluate=T.evaluator(jnp.asarray(mean),jnp.asarray(scale),modulator,a.interval,diagnostics=True)
    train_labels=np.concatenate([e['y'][e['has']&((e['x'][...,12]+e['x'][...,13])>.5),0] for e in train])
    constant=float(np.median(train_labels))
    def validate(p,pool=None):
        vrng=np.random.default_rng(19021);scores=[];truth=[];pred=[];steps=[];coverage=[];reward_errors=[];feature_errors=[];populations=[];role_errors=[]
        for index in range(a.validation_batches):
            b=D.sample(val if pool is None else pool,vrng,a.batch,32,history_length=a.history,causal_history=protocol['causal_history'])
            coverage.append(D.forecast_coverage(b))
            aux,errors,re=evaluate(p,b,jax.random.key(19021+index))
            reward_errors.append(np.asarray(re['reward']));feature_errors.append(np.asarray(re['features']))
            populations.append(np.asarray(re['population']));role_errors.append(np.asarray(re['reward_roles']))
            aux=np.asarray(aux);errors=np.asarray(errors);steps.append(errors)
            valid=b['has'].astype(bool)&((b['x'][...,12]+b['x'][...,13])>.5);valid[:4]=False
            scores.append(aux[...,2][valid]);truth.append(b['y'][valid]);pred.append(aux[...,:2][valid]*5)
        scores=np.concatenate(scores);truth=np.concatenate(truth);pred=np.concatenate(pred)
        if not np.isfinite(pred).all() or not np.isfinite(scores).all():raise ValueError('Nonfinite validation prediction')
        label=np.max(truth,axis=-1)>2
        auc=T.auc(scores,label)
        if not np.isfinite(auc):raise ValueError('Validation needs both loser and non-loser examples')
        n,live,depart,fp,fn,bce,whole,squared=map(float,np.sum(populations,axis=0))
        role_counts,role_model,role_zero=np.sum(role_errors,axis=0)
        role_ratios=role_model/np.maximum(role_zero,1e-12)
        return dict(reward_ratio_pass=bool(np.all(role_ratios<=.9)),reward_by_role={name:dict(mse=float(m/max(n,1)),zero=float(z/max(n,1)),ratio=float(r)) for name,n,m,z,r in zip(('icv_cooperative','icv_tail','hdv_externality'),role_counts,role_model,role_zero,role_ratios)},token_reward_mse=float(np.mean(reward_errors,axis=0)[0]),token_reward_zero_mse=float(np.mean(reward_errors,axis=0)[1]),forecast_scope='start_entities_still_observed_at_horizon',
                    outgoing_population=dict(contexts=int(n),true_survivals=int(live),true_departures=int(depart),
                        false_departures=int(fp),missed_departures=int(fn),survival_bce=bce/max(n,1),
                        departure_recall=1-fn/max(depart,1),full_cohort_one_step_mse=squared/max(whole,1)),
                    forecast_coverage={k:{name:sum(c[k][name] for c in coverage) for name in coverage[0][k]} for k in coverage[0]},
                    auc_over2_icv=auc,mae_tl_icv=float(np.mean(abs(pred[:,0]-truth[:,0]))),
                    mae_tl_train_constant=float(np.mean(abs(constant-truth[:,0]))),tokens=len(scores),loser_tokens=int(label.sum()),
                    open_loop_feature_mse={str(k):{name:dict(zip(('model','persistence'),map(float,pair)))
                        for name,pair in zip(RL_FEATURES,features)} for k,features in zip((1,5,20),np.mean(feature_errors,axis=0))},
                    open_loop_mse={str(k):dict(zip(('model','persistence','zero'),map(float,err)))
                                   for k,err in zip((1,5,20),np.mean(steps,axis=0))})
    best_key=(False,False,-float('inf'),-1.);best_report=None
    curriculum_complete=not a.curriculum
    stages=tuple(range(a.start_stage,4)) if a.curriculum else (0,)
    stage1_train=U.stage1_pool(train) if a.curriculum else train
    stage1_val=U.stage1_pool(val) if a.curriculum else val
    initial=validate(p)
    save_json(a.output/'initial_evaluation.json',initial)
    log('initial_validation',**initial)
    optimizer_cache={}
    global_step=0;gate_records=[]
    if a.start_stage==2:
        recheck=validate(p,stage1_val);passed,detail=U.gate(1,recheck,[])
        if not passed:raise ValueError('Certified Stage-1 checkpoint fails the current unchanged capability metric')
        proof=dict(parent_checkpoint=str(a.resume_model),sha256=protocol['resume_model_sha256'],
                   original_consecutive_checks=certified[-2:],current_revalidation=recheck)
        save_json(a.output/'stage1_revalidation.json',proof)
        gate_records.append(dict(stage=1,step=0,local_step=0,passed=True,promoted=True,consecutive=2,
            inherited=True,details=detail,report=recheck))
        save_json(a.output/'curriculum_gates.json',gate_records)
        log('stage1_revalidated',details=detail,parent_checkpoint=str(a.resume_model))
    def checkpoint(path,report):
        with path.open('wb') as f:
            pickle.dump(dict(params=jax.device_get(p),mean=mean,scale=scale,report=report,
                policy_kind=selected_kind,modulator=modulator,protocol=protocol),f)
    for stage in stages:
        budget=a.stage_steps[stage-1] if stage else a.steps
        pool=stage1_train if stage==1 else train
        stage_history=[];consecutive=0;stage_passed=False
        log('stage_start',stage=stage,budget=budget,episodes=len(pool),seeds=sorted({e['seed'] for e in pool}))
        if stage==3:
            # Auxiliary readout has already been warmed. Reset moments at the
            # two-timescale boundary, so inactive Stage-1 aux momentum cannot leak.
            opt=optimizer.init(p)
        for local_step in range(1,budget+1):
            global_step+=1
            progress=(local_step-1)/max(budget-1,1)
            if stage:
                settings=U.stage_settings(stage,progress,credit,a.overshoot_weight)
                settings['interval_s']=a.interval
                settings['transition_objective']=a.transition_objective
                signature=json.dumps(settings,sort_keys=True)
                if signature not in optimizer_cache:
                    _,optimizer_cache[signature]=T.model_updater(jnp.asarray(mean),jnp.asarray(scale),
                        modulator=modulator,**settings)
                update=optimizer_cache[signature]
            fraction=(.2+(a.tail_sample_fraction-.2)*progress) if stage==3 else (0. if stage in (1,2) else a.tail_sample_fraction)
            key,sub=jax.random.split(key)
            p,opt,metrics=update(p,opt,D.sample(pool,rng,a.batch,32,tail_fraction=fraction,critical_only=stage==3,history_length=a.history,causal_history=protocol['causal_history']),sub)
            if local_step==1 or local_step%100==0:
                metrics={k:float(v) for k,v in metrics.items()}
                if not all(np.isfinite(list(metrics.values()))):raise ValueError('Nonfinite training loss')
                log('model_step',stage=stage,local_step=local_step,step=global_step,seconds=round(time.time()-start,1),**metrics)
            if local_step%a.eval_every==0 or local_step==budget:
                report=validate(p);log('validation',stage=stage,step=global_step,**report)
                qualified=U.r2_pass(report)
                # Model checkpoint selection for an actor is restricted to Stage 3.
                candidate_key=(qualified and report['reward_ratio_pass'],qualified,-max(x['ratio'] for x in report['reward_by_role'].values()),report['auc_over2_icv'])
                if stage in (0,3) and candidate_key>best_key:
                    best_key=candidate_key;best_report=dict(report,step=global_step,stage=stage)
                    checkpoint(a.output/'world_model.pkl',best_report)
                if stage:
                    gate_report=validate(p,stage1_val) if stage==1 else report
                    stage_history.append(gate_report)
                    passed,detail=U.gate(stage,gate_report,stage_history)
                    if stage==3:
                        detail.update(original_r2_passed=bool(passed),reward_ratio_passed=report['reward_ratio_pass'])
                        passed=passed and report['reward_ratio_pass']
                    consecutive=consecutive+1 if passed else 0
                    # Require two validation checkpoints, using identical held-out
                    # windows throughout, before promoting a capability stage.
                    stage_passed=consecutive>=2
                    record=dict(stage=stage,step=global_step,local_step=local_step,passed=passed,
                        promoted=stage_passed,consecutive=consecutive,details=detail,report=gate_report)
                    gate_records.append(record);save_json(a.output/'curriculum_gates.json',gate_records)
                    log('curriculum_gate',**record)
                    checkpoint(a.output/f'stage{stage}_latest.pkl',dict(report,step=global_step,stage=stage))
                    if stage_passed:
                        checkpoint(a.output/f'stage{stage}_passed.pkl',dict(report,step=global_step,stage=stage))
                        break
        if stage and not stage_passed:
            if best_report is None:
                best_report=dict(report,step=global_step,stage=stage)
                checkpoint(a.output/'world_model.pkl',best_report)
            log('curriculum_blocked',stage=stage,reason='Capability gate did not pass within frozen budget')
            break
        if stage==3: curriculum_complete=True
    if not a.curriculum and a.steps==0:
        best_report=validate(p)
        checkpoint(a.output/'world_model.pkl',best_report)
    model_qualified=U.r2_pass(best_report) and curriculum_complete and best_report['reward_ratio_pass']
    # Fitted arrival modules alone do not qualify a candidate. The exact joint
    # checkpoint needs independent reward/population and physical gate evidence.
    population_complete=False
    passed=model_qualified and population_complete
    best_report['r2_pass']=bool(U.r2_pass(best_report))
    best_report['curriculum_complete']=curriculum_complete
    best_report['world_model_qualified']=bool(model_qualified)
    best_report['population_complete']=population_complete
    best_report['actor_eligible']=bool(passed)
    best_report['formal_acceptance_evaluated']=False
    save_json(a.output/'wm_report.json',best_report)
    if not passed or a.model_only:
        log('stopped',reason=('Quality/curriculum/reward gate failed' if not model_qualified else 'Future-arrival model is not validated') if not passed else 'model-only phase complete',actor_trained=False)
        return
    with (a.output/'world_model.pkl').open('rb') as f:model=pickle.load(f)
    p=jax.tree.map(jnp.asarray,model['params'])
    build=T.cache_builder(jnp.asarray(mean),jnp.asarray(scale),modulator)
    caches=[]
    for _ in range(a.cache_batches):
        key,sub=jax.random.split(key);caches.append(jax.device_get(build(p,D.sample(train,rng,a.batch,32,history_length=a.history,causal_history=protocol['causal_history']),sub)))
    cache={k:np.concatenate([c[k] for c in caches]) for k in caches[0]}
    anchor_cache=[]
    for item in anchors:
        ab={k:jnp.asarray(v[:,None]) for k,v in item['sequence'].items()}
        key,sub=jax.random.split(key)
        states,_=T.posterior(p,ab,jnp.asarray(mean),jnp.asarray(scale),sub)
        raw=ab['x'][-1];mask=ab['mask'][-1]
        anchor_cache.append(jax.device_get(dict(h=states[0][-1][0],z=states[1][-1][0],raw=raw[0],
            x=M.normalized(raw,mask,mean,scale,jnp)[0],mask=mask[0],ctrl=ab['ctrl'][-1][0],lane=ab['lane'][-1][0],
            action=item['action'],weight=item['weight'])))
    def replay():
        ids=rng.integers(len(cache['h']),size=a.actor_batch)
        batch={k:v[ids] for k,v in cache.items()}
        if anchor_cache:
            rows=[anchor_cache[i] for i in rng.integers(len(anchor_cache),size=a.actor_batch)]
            batch.update({'anchor_'+k:np.stack([r[k] for r in rows]) for k in rows[0]})
        return batch
    graph_schema=dict(lane_geometry=M.uses_lane_geometry(p),noncooperative_obstacles=M.uses_noncooperative_obstacles(p))
    actor=jax.tree.map(jnp.asarray,M.init_actor(a.seed,teacher_bias=a.actor_prior_bias,**graph_schema));v=jax.tree.map(jnp.asarray,M.init_critic(a.seed,**graph_schema))
    optim,warmup,update_ac=T.actor_critic_updaters(p,teacher_weight=credit['teacher_weight'],tail_weight=credit['tail_weight'],hdv_weight=credit['hdv_weight'],teacher_bias=a.actor_prior_bias,mean=jnp.asarray(mean),scale=jnp.asarray(scale),interval_s=a.interval,modulator=modulator)
    ao=optim.init(actor);vo=optim.init(v)
    for step in range(a.critic_warmup):
        v,vo,loss=warmup(v,vo,replay())
        if step%250==0:log('critic_warmup',step=step,loss=float(loss))
    target=v
    # Freeze data-derived training budgets before optimization. These are
    # critic budgets only; formal acceptance still uses the original gates.
    physical=cache['returns']*D.TOKEN_REWARD_SCALE
    icv=cache['has']*np.clip(cache['raw'][...,12]+cache['raw'][...,13],0,1)
    hdv=cache['has']*np.clip(cache['raw'][...,14],0,1)
    tail=np.maximum(physical[...,1],0)*icv
    budgets=np.array([np.mean(.5*(tail.sum(-1)/np.maximum(icv.sum(-1),1)+tail.max(-1))),
        np.mean((np.maximum(physical[...,2],0)*hdv).sum(-1)/np.maximum(hdv.sum(-1),1))])
    duals=np.array([credit['tail_weight'],credit['hdv_weight']],np.float32)
    save_json(a.output/'constraint_budgets.json',dict(tail=float(budgets[0]),hdv=float(budgets[1]),
        source='train replay discounted cost, fixed before actor updates',dual_lr=.001,dual_bounds=[1,20]))
    ac_updates={}
    for step in range(1,a.actor_steps+1):
        ac=U.actor_stage(step,a.actor_steps) if a.curriculum else dict(stage='flat',horizon=20,anchor_weight=.02,update_duals=True)
        if ac['stage'] not in ac_updates:
            _,_,ac_updates[ac['stage']]=T.actor_critic_updaters(p,horizon=ac['horizon'],anchor_weight=ac['anchor_weight'],gate_enabled=ac.get('gate_enabled',True),teacher_weight=credit['teacher_weight'],tail_weight=credit['tail_weight'],hdv_weight=credit['hdv_weight'],teacher_bias=a.actor_prior_bias,mean=jnp.asarray(mean),scale=jnp.asarray(scale),interval_s=a.interval,modulator=modulator)
            log('actor_stage_start',step=step,**ac)
        update_ac=ac_updates[ac['stage']]
        key,sub=jax.random.split(key)
        actor,ao,v,vo,target,metrics=update_ac(actor,ao,v,vo,target,replay(),sub,duals)
        costs=np.array([float(metrics['imagined_tail']),float(metrics['imagined_hdv'])])
        if ac['update_duals']:
            duals=np.clip(duals+.001*(costs-budgets),1,20).astype(np.float32)
        if step==1 or step%100==0:
            metrics={k:float(v) for k,v in metrics.items()}
            if not all(np.isfinite(list(metrics.values()))):raise ValueError('Nonfinite actor-critic loss')
            log('actor_step',step=step,duals=duals.tolist(),**metrics)
    M.export(a.output/'policy.npz',model,jax.device_get(actor),dict(protocol=protocol,wm_report=best_report))
    np.savez(a.output/'critics.npz',**jax.device_get(v))
    log('complete',policy=str(a.output/'policy.npz'),seconds=round(time.time()-start,1),formal_acceptance_evaluated=False)


if __name__=='__main__':main()
