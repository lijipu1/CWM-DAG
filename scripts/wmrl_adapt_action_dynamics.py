#!/usr/bin/env python3
"""Retain full factual model losses and add same-state intervention dynamics.

All physical/graph/recurrent modules train; reward readouts stay frozen by
default. An explicit joint HDV graph control opens the existing nonlinear graph
correction while preserving calibrated readouts. No Actor is trained or promoted.
Development cases are reported only after train-pool-held checkpoint selection.
"""
from pathlib import Path
import argparse,functools,hashlib,json,os,pickle,shutil,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE','false')
import numpy as np
from src.wmrl import sequence_data as D,action_response as R,causal_rewards as C,rssm as M
from src.wmrl import response_sampling as S
TRAIN=set(range(1001,1025))|set(range(1049,1061))
HELD={1006,1012,1018,1024,1054,1060}


def mask_frozen_gradients(gradients,frozen,xp):
    """Frozen heads must not consume clipping capacity or Adam moments."""
    return {k:xp.zeros_like(v) if frozen(k) else v for k,v in gradients.items()}


def mask_joint_hdv_graph_gradients(gradients,frozen,xp):
    """Open the existing HDV graph correction and its full nonlinear layer.

    Preserve calibrated causal readouts, normalization, ICV and departure
    correction columns. The physical graph/GRU remain trainable and now receive
    HDV outcome gradients once the initially zero correction starts learning.
    Apply the same mask before clipping/Adam and to the resulting updates.
    """
    result=mask_frozen_gradients(gradients,frozen,xp)
    for name in ('event_reward0_w','event_reward0_b'):
        result[name]=gradients[name]
    for name in ('causal_graph_w','causal_graph_b'):
        value=gradients[name]
        if value.shape[-1]!=5:raise ValueError('Full five-channel causal graph correction required')
        result[name]=xp.where(xp.asarray([False,False,True,True,False]),value,xp.zeros_like(value))
    return result


def response_objective(loss,metrics,absolute_weight=1.):
    """Optional repeated-response absolute supervision control, not a model change.

    Factual replay keeps every original state/control/survival objective. Every
    response metric also remains in evaluation and the unchanged selector.
    """
    if absolute_weight==1.:
        return loss
    absolute=metrics['physical']+metrics['control']+.2*metrics['survival']
    return loss+(absolute_weight-1.)*absolute


def load_windows(root):
    """Check every cached intervention, then expose fitting seeds only."""
    root=Path(root);protocol=json.loads((root/'protocol.json').read_text())
    rows=json.loads((root/'manifest.json').read_text())
    if not (protocol['all_outcomes_retained'] and protocol['length']==32 and protocol['burnin']==4
            and protocol['history_length']==32 and protocol['causal_history']=='signed'):
        raise ValueError('Incorrect intervention replay window contract')
    if len(rows)!=protocol['windows']:raise ValueError('Incomplete intervention windows')
    for row in rows:
        if row['seed'] not in TRAIN:raise ValueError('Development seed in training windows')
        if hashlib.sha256((root/row['path']).read_bytes()).hexdigest()!=row['sha256']:
            raise ValueError('Intervention window bytes changed')
    return [root/r['path'] for r in rows if r['seed'] not in HELD],dict(
        all_cases=len(rows),fitting=sum(r['seed'] not in HELD for r in rows),
        excluded_held=sum(r['seed'] in HELD for r in rows),
        manifest_sha256=hashlib.sha256((root/'manifest.json').read_bytes()).hexdigest())


@functools.lru_cache(maxsize=32)
def read_window(path,path_progress=False):
    with np.load(path) as z:result={k:z[k] for k in z.files}
    if path_progress:
        from src.wmrl.path_progress_data import supplement
        result.update(supplement(path,result))
    return result


def sample_windows(paths,rng,batch,path_progress=False):
    rows=[read_window(paths[int(i)],path_progress) for i in rng.integers(len(paths),size=batch)]
    return {k:np.stack([r[k] for r in rows],axis=1) for k in rows[0]}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--old-data',type=Path,required=True);ap.add_argument('--new-data',type=Path,required=True)
    ap.add_argument('--responses',type=Path,nargs='+',required=True);ap.add_argument('--parent',type=Path,required=True)
    ap.add_argument('--additional-training-responses',type=Path,nargs='*',default=[],help='Training-only additional fixed clocks; the original development pools remain unchanged')
    ap.add_argument('--intervention-windows',type=Path)
    ap.add_argument('--additional-intervention-windows',type=Path,nargs='*',default=[],help='Complete additional verified clock windows; apply the same response-held seed exclusion')
    ap.add_argument('--output',type=Path,required=True);ap.add_argument('--steps',type=int,default=1000)
    ap.add_argument('--batch',type=int,default=2);ap.add_argument('--pair-batch',type=int,default=2)
    ap.add_argument('--horizon',type=int,default=5,choices=[5,20])
    ap.add_argument('--motion-recovery',action='store_true',help='Exact bounded forward motion with decoder recovery gradients during WM fitting only')
    ap.add_argument('--motion-effect',action='store_true',help='Add distance/speed intervention loss normalized by fitting-pool effect RMS')
    ap.add_argument('--response-mean-weight',type=float,default=0.,help='Also fit mean-prior rollouts; remaining weight fits sampled priors')
    ap.add_argument('--audit-draws',type=int,default=0,help='Shared sampled-prior draws in held selection, in addition to mean-prior reporting')
    ap.add_argument('--exact-rollout-gradients',action='store_true',help='Use exact projection derivatives in5/20-step rollouts; local teacher-forced recovery remains available')
    ap.add_argument('--balance-response-gradients',action='store_true',help='Balance control and remaining response gradient norms before Adam; retain all objectives and held gates')
    ap.add_argument('--stratify-motion-responses',action='store_true',help='Half uniform and half physically effective fitting cases, with exact p/q and fixed training population denominators')
    ap.add_argument('--retain-checkpoints',action='store_true',help='Save each fixed100-step held audit checkpoint; do not change selection or admission')
    ap.add_argument('--response-rng-reference-batch',type=int,help='Preserve factual RNG advancement of this original response batch in an explicit stratified batch-size comparison')
    ap.add_argument('--response-absolute-weight',type=float,default=1.,help='Controlled weight for additional absolute supervision at repeated response origins; full factual losses and every response selection metric remain')
    ap.add_argument('--absolute-motion-weight',type=float,default=0.,help='Additional two-branch absolute distance/speed loss in fixed original state units; retain every original objective and selector')
    ap.add_argument('--joint-hdv-graph',action='store_true',help='Train the existing nonlinear HDV graph correction together with the full physical backbone; calibrated causal readouts, ICV and departure corrections stay frozen')
    a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    if min(a.steps,a.batch,a.pair_batch)<1:raise ValueError('Positive budgets required')
    if not 0<=a.response_mean_weight<=1 or a.audit_draws<0:raise ValueError('Invalid latent weighting')
    if a.response_mean_weight>0 and a.audit_draws<1:raise ValueError('Mixed-prior fitting requires matching held sampled-prior evaluation')
    if a.balance_response_gradients and not a.exact_rollout_gradients:
        raise ValueError('Gradient balancing requires the verified exact rollout derivatives')
    if a.stratify_motion_responses and (a.pair_batch<2 or a.pair_batch%2):raise ValueError('Stratification needs an even response batch')
    if a.response_rng_reference_batch is not None and (not a.stratify_motion_responses or a.response_rng_reference_batch<1):
        raise ValueError('A positive reference response batch requires stratified sampling')
    if not np.isfinite(a.response_absolute_weight) or a.response_absolute_weight<0:
        raise ValueError('Response absolute weight must be finite and nonnegative')
    if not np.isfinite(a.absolute_motion_weight) or a.absolute_motion_weight<0:
        raise ValueError('Absolute motion weight must be finite and nonnegative')
    if a.absolute_motion_weight and (a.response_absolute_weight!=1 or a.balance_response_gradients):
        raise ValueError('Isolate the absolute motion term from other response-weight/optimizer changes')
    if a.response_absolute_weight!=1 and a.balance_response_gradients:
        raise ValueError('Do not combine the absolute-weight control with task-gradient balancing')
    if a.joint_hdv_graph and (a.balance_response_gradients or a.response_absolute_weight!=1):
        raise ValueError('Isolate joint HDV graph learning from optimizer/absolute-weight changes')
    a.output.mkdir(parents=True)
    save=lambda name,v:(a.output/name).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
    log=lambda **row:print(json.dumps(row),flush=True)
    data=a.parent.read_bytes();parent=pickle.loads(data)
    if a.joint_hdv_graph:
        C.validate(parent['params'])
        if any(np.any(parent['params'][n][..., [0,1,4]]) for n in ('causal_graph_w','causal_graph_b')):
            raise ValueError('Joint HDV control requires initially zero ICV/departure graph corrections')
    cases=[];development=[];manifest={};development_manifest={}
    for root in a.responses:
        name=str(root.resolve())
        if name in manifest:raise ValueError('Duplicate response source')
        rows,manifest[name]=R.load(root,'train',path_progress=M.uses_path_progress(parent['params']),exit_support=M.uses_exit_support(parent['params']));dev,development_manifest[name]=R.load(root,'development',path_progress=M.uses_path_progress(parent['params']),exit_support=M.uses_exit_support(parent['params']))
        for row in rows+dev:row['metadata']['domain']=name
        cases.extend(rows);development.extend(dev)
    for root in a.additional_training_responses:
        name=str(root.resolve())
        if name in manifest:raise ValueError('Duplicate additional response source')
        source_protocol=json.loads((root/'protocol.json').read_text())
        if not source_protocol.get('training_only') or source_protocol.get('development_seeds'):
            raise ValueError('Additional source must declare training only')
        rows,manifest[name]=R.load(root,'train',path_progress=M.uses_path_progress(parent['params']),exit_support=M.uses_exit_support(parent['params']))
        for row in rows:row['metadata']['domain']=name
        cases.extend(rows)
    fit=[r for r in cases if r['metadata']['seed'] not in HELD]
    held=[r for r in cases if r['metadata']['seed'] in HELD]
    if not fit or not held:raise ValueError('Missing fitting/held training response groups')
    windows,window_manifest=load_windows(a.intervention_windows) if a.intervention_windows else (None,None)
    additional_window_manifests={}
    for root in a.additional_intervention_windows:
        if windows is None:raise ValueError('Additional windows require the original intervention stratum')
        extra,additional_window_manifests[str(root.resolve())]=load_windows(root)
        if set(extra)&set(windows):raise ValueError('Duplicate intervention fitting windows')
        windows.extend(extra)
    motion_scale=R.motion_effect_normalization(fit,a.horizon) if a.motion_effect else None
    sampling=S.training_statistics(fit,a.horizon) if a.stratify_motion_responses else None
    protocol=dict(parent_sha256=hashlib.sha256(data).hexdigest(),seed=9511,steps=a.steps,lr=3e-5,
        factual_batch=a.batch,response_batch=a.pair_batch,response_horizon=a.horizon,motion_recovery=a.motion_recovery,
        response_mean_weight=a.response_mean_weight,audit_draws=a.audit_draws,intervention_window_manifest=window_manifest,
        additional_intervention_window_manifests=additional_window_manifests,
        exact_rollout_gradients=a.exact_rollout_gradients,
        balance_response_gradients=a.balance_response_gradients,
        response_sampling=None if sampling is None else {k:np.asarray(v).tolist() for k,v in sampling.items()},
        response_sampling_contract=('half uniform/half fitting-only >0.1m or >0.1mps motion; exact p/q; fixed full fitting-pool denominators; separate RNG9512, legacy RNG advancement preserved for identical factual windows' if sampling else 'legacy uniform response cases and within-batch ratios'),
        response_optimizer=('two task Jacobian: control BCE + control effect versus all remaining losses; normalize trainable task gradients, restore combined norm, then original Adam; frozen readout gradients excluded from balance'
                            if a.balance_response_gradients else 'original combined gradient and Adam'),
        motion_effect_normalization=None if motion_scale is None else motion_scale.tolist(),
        motion_effect_normalization_scope='fitting interventions only; exclude held and development; floors 0.1m/0.1mps',
        factual='all original reconstruction, mask/control, reward, survival, R2, KL, one/five-step losses; outgoing prior control weight1 added',
        response='equal absolute state/control + five times paired standardized state effect + paired control effect; shared initial posterior/noise',
        schedule='alternate factual and response updates; factual old/new/intervention 2:1:1' if windows else 'alternate factual and response updates; factual old/new domains 2:1; one shared Adam state',
        frozen='outcome readouts and normalization; every physical/graph/recurrent parameter remains trainable',
        gradient_freeze='zero frozen gradients before global clipping and Adam, then assert frozen updates remain zero',
        training_seeds=sorted(TRAIN),response_held_training_seeds=sorted(HELD),
        checkpoint_selection='min worst relative physical/control/effect loss separately in each duration domain on fixed held training-seed interventions, including parent',
        validation_is_blind=False,actor_trained=False,joint_qualified=False,formal_acceptance_evaluated=False,
        retain_fixed_audit_checkpoints=a.retain_checkpoints,
        sources=dict(old=str(a.old_data.resolve()),new=str(a.new_data.resolve()),responses=[str(p.resolve()) for p in a.responses],
                     additional_training_responses=[str(p.resolve()) for p in a.additional_training_responses],
                     additional_intervention_windows=[str(p.resolve()) for p in a.additional_intervention_windows],
                     intervention_windows=str(a.intervention_windows.resolve()) if a.intervention_windows else None),
        response_manifest=manifest,development_manifest=development_manifest,
        code_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),*sorted((ROOT/'src/wmrl').glob('*.py'))]})
    if M.uses_path_progress(parent['params']):
        protocol['path_progress_schema']='signed_observed_prefix_two_substeps_v1'
        protocol['path_progress_inputs']='complete observed prefix at fitting origins; predicted frames only during every rollout; explicit unknown origins and stop-gradient births; no graph topology/objective/gate change'
    if a.response_rng_reference_batch is not None:
        protocol['response_rng_reference_batch']=a.response_rng_reference_batch
    if a.response_absolute_weight!=1:
        protocol['response_absolute_weight']=a.response_absolute_weight
        protocol['response']=f'{a.response_absolute_weight:g} repeated-origin absolute state/control/survival + unchanged paired state/control/motion effects; full original factual objectives and response selection metrics retained'
    if a.absolute_motion_weight:
        protocol['absolute_motion_weight']=a.absolute_motion_weight
        protocol['absolute_motion_scope']='Both branches and every real-live initial entity; fixed parent distance/speed scales; original physical/control/effect/survival/factual terms and selection unchanged'
    if a.joint_hdv_graph:
        protocol['joint_hdv_graph']=True
        protocol['frozen']='All original outcome readouts and normalization except existing event_reward0 and HDV graph correction columns2:4; every physical/graph/recurrent parameter remains trainable; ICV/departure corrections stay zero'
    save('protocol.json',protocol)
    for name in protocol['code_sha256']:
        dest=a.output/'code_snapshot'/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,dest)
    log(event='responses',fitting=len(fit),held=len(held),development=len(development))
    old=D.load([a.old_data],seeds=TRAIN,interval_s=.4,exit_support=M.uses_exit_support(parent['params']));log(event='loaded',domain='old',episodes=len(old))
    new=D.load([a.new_data],seeds=TRAIN,interval_s=.4,exit_support=M.uses_exit_support(parent['params']));log(event='loaded',domain='new',episodes=len(new))
    if len(old)!=1728 or len(new)!=864 or any({r['seed'] for r in rows}!=TRAIN for rows in (old,new)):
        raise ValueError('Complete original and policy factual training pools required')
    import jax,jax.numpy as jnp,optax
    from src.wmrl import rssm_training as T
    from src.wmrl.response_optimization import balance_gradients
    if not any(d.platform=='gpu' for d in jax.devices()):raise RuntimeError('GPU required')
    p=jax.tree.map(jnp.asarray,parent['params']);mean=jnp.asarray(parent['mean']);scale=jnp.asarray(parent['scale'])
    opt=optax.chain(optax.clip_by_global_norm(10),optax.adam(3e-5));state=opt.init(p)
    def apply(p,state,g):
        g=(mask_joint_hdv_graph_gradients(g,T.outcome_readout,jnp) if a.joint_hdv_graph
           else mask_frozen_gradients(g,T.outcome_readout,jnp))
        updates,state=opt.update(g,state,p)
        updates=(mask_joint_hdv_graph_gradients(updates,T.outcome_readout,jnp) if a.joint_hdv_graph
                 else {k:jnp.zeros_like(v) if T.outcome_readout(k) else v for k,v in updates.items()})
        return optax.apply_updates(p,updates),state
    @jax.jit
    def factual(p,state,b,key):
        (_,metrics),g=jax.value_and_grad(T.model_loss,has_aux=True)(p,b,mean,scale,key,
            modulator=parent['modulator'],prior_control_weight=1.,interval_s=.4,motion_recovery=a.motion_recovery,
            rollout_exact_gradients=a.exact_rollout_gradients)
        p,state=apply(p,state,g);return p,state,metrics
    @jax.jit
    def response(p,state,b,key):
        def objective(params):
            loss,metrics=R.response_loss(params,b,mean,scale,key,a.horizon,True,a.motion_recovery,motion_scale,a.exact_rollout_gradients,a.absolute_motion_weight)
            if a.response_mean_weight:
                mean_loss,mean_metrics=R.response_loss(params,b,mean,scale,key,a.horizon,False,a.motion_recovery,motion_scale,a.exact_rollout_gradients,a.absolute_motion_weight)
                w=a.response_mean_weight;loss=(1-w)*loss+w*mean_loss
                metrics={k:(1-w)*metrics[k]+w*mean_metrics[k] for k in metrics}
            return response_objective(loss,metrics,a.response_absolute_weight),metrics
        if a.balance_response_gradients:
            def tasks(params):
                loss,metrics=objective(params)
                control=metrics['control']+metrics['control_effect']
                return jnp.stack([control,loss-control]),metrics
            jacobian,metrics=jax.jacrev(tasks,has_aux=True)(p)
            g,gradient_metrics=balance_gradients(jacobian,T.outcome_readout)
            metrics=dict(metrics,**gradient_metrics)
        else:
            (_,metrics),g=jax.value_and_grad(objective,has_aux=True)(p)
        p,state=apply(p,state,g);return p,state,metrics
    @jax.jit
    def evaluate(p,b,key):return R.response_loss(p,b,mean,scale,key,a.horizon,False,motion_effect_scale=motion_scale,
                                               exact_projection_gradients=a.exact_rollout_gradients,absolute_motion_weight=a.absolute_motion_weight)[1]
    @jax.jit
    def evaluate_sampled(p,b,key):return R.response_loss(p,b,mean,scale,key,a.horizon,True,motion_effect_scale=motion_scale,
                                                       exact_projection_gradients=a.exact_rollout_gradients,absolute_motion_weight=a.absolute_motion_weight)[1]
    def audit(p,rows):
        metrics=[]
        for i in range(0,len(rows),4):
            indices=np.arange(i,min(i+4,len(rows)));b=R.sample(rows,indices)
            r=jax.device_get(evaluate(p,b,jax.random.key(19511+i)))
            if a.audit_draws:
                draws=[jax.device_get(evaluate_sampled(p,b,jax.random.key(29511+i+10000*d))) for d in range(a.audit_draws)]
                w=a.response_mean_weight
                r={k:w*r[k]+(1-w)*sum(d[k] for d in draws)/a.audit_draws for k in r}
            metrics.append((len(indices),r))
        return {k:float(sum(n*r[k] for n,r in metrics)/len(rows)) for k in metrics[0][1]}
    held_domains={name:[r for r in held if r['metadata']['domain']==name] for name in manifest}
    def audit_domains(params):return {name:audit(params,rows) for name,rows in held_domains.items()}
    initial_domains=audit_domains(p)
    initial=audit(p,held);save('initial_held.json',initial);save('initial_held_domains.json',initial_domains)
    keys=('physical','control','effect','control_effect')
    if motion_scale is not None:keys+=('motion_effect',)
    score=lambda domains:max(r[k]/max(initial_domains[name][k],1e-8) for name,r in domains.items() for k in keys)
    selected=dict(step=0,score=1.,metrics=initial,domains=initial_domains);best=jax.device_get(p)
    def checkpoint(name,params,step):
        with (a.output/name).open('wb') as f:pickle.dump(dict(parent,params=params,protocol=protocol,
            dynamics_adaptation=dict(step=step,selected=selected),joint_qualified=False),f)
    checkpoint('selected_model.pkl',best,0)
    rng=np.random.default_rng(9511);event_rng=np.random.default_rng(9512);start=time.time();factual_steps=0
    for step in range(1,a.steps+1):
        if step%2:
            which=factual_steps%(4 if windows else 3);factual_steps+=1
            if which==3:
                b=sample_windows(windows,rng,a.batch,M.uses_path_progress(parent['params']))
            else:
                domain=new if which==2 else old
                b=D.sample(domain,rng,a.batch,32,history_length=32,causal_history=C.history_mode(parent['params']),arrival_context=True,path_progress=M.uses_path_progress(parent['params']))
            p,state,metrics=factual(p,state,b,jax.random.key(9511+step));kind='factual'
        else:
            if sampling is None:b=R.sample(fit,rng.integers(len(fit),size=a.pair_batch))
            else:
                indices,importance=S.sample_preserving_factual_rng(rng,event_rng,len(fit),sampling['active_indices'],a.pair_batch,
                    reference_batch=a.response_rng_reference_batch)
                b=R.sample(fit,indices)
                b.update(sampling_importance=importance,loss_denominators=sampling['mean_denominators'])
            p,state,metrics=response(p,state,b,jax.random.key(9511+step));kind='response'
        values={k:float(v) for k,v in metrics.items()}
        if not all(np.isfinite(v) for v in values.values()):raise ValueError('Nonfinite dynamics update')
        if step<=2 or step%25==0:log(event='fit',step=step,kind=kind,seconds=time.time()-start,metrics=values)
        if step%100==0 or step==a.steps:
            held_metrics=audit(p,held);domains=audit_domains(p);s=score(domains)
            if s<selected['score']:
                selected=dict(step=step,score=s,metrics=held_metrics,domains=domains);best=jax.device_get(p)
                checkpoint('selected_model.pkl',best,step)
            if a.retain_checkpoints:checkpoint(f'step_{step:05d}.pkl',jax.device_get(p),step)
            save('selection.json',selected);log(event='held',step=step,score=s,metrics=held_metrics,selected_step=selected['step'])
    checkpoint('final_model.pkl',jax.device_get(p),a.steps)
    for k,v in parent['params'].items():
        if a.joint_hdv_graph and k in ('event_reward0_w','event_reward0_b'):continue
        if a.joint_hdv_graph and k in ('causal_graph_w','causal_graph_b'):
            if not np.array_equal(v[..., [0,1,4]],best[k][..., [0,1,4]]):raise AssertionError('Frozen ICV/departure correction changed')
            continue
        if T.outcome_readout(k) and not np.array_equal(v,best[k]):raise AssertionError('Frozen outcome module changed')
    report=dict(selection=selected,development_parent=audit(jax.tree.map(jnp.asarray,parent['params']),development),
        development_selected=audit(jax.tree.map(jnp.asarray,best),development),joint_qualified=False,
        original_and_new_domain_reaudits_required=True,formal_acceptance_evaluated=False)
    save('response_report.json',report);log(event='complete',**report)


if __name__=='__main__':main()
