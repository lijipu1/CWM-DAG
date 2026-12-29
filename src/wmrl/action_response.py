"""Same-state intervention supervision for the complete entity Graph-RSSM.

Future frames are targets only. Recorded requests are reindexed onto initial
entities; no final returns, native outcomes or ID values enter a predictor.
This conditional cohort objective supplements, never replaces, factual replay
and unconditional population/arrival audits.
"""
from pathlib import Path
import hashlib,json
import numpy as np
from src.wmrl import rssm as M,arrivals as A,causal_features as C
from src.wmrl.obs import validate_model_zones


def verify_teacher_forecast(record,replay,registry):
    """Independent repeats are insufficient: match the actual original future.

    This is an offline data-integrity check only. These future observations do
    not become a model input, nor do they filter interventions by their reward.
    """
    teacher=next(b for b in record['branches'] if b['option']=='teacher')
    frames=teacher['policy_forecast_trace']
    if len(frames)!=21:raise ValueError('Incomplete teacher forecast')
    for frame in frames:
        at=np.flatnonzero(np.isclose(replay['time'],frame['time'],rtol=0,atol=1e-4))
        if len(at)!=1:raise ValueError('Missing original teacher forecast clock')
        pos=at[0]
        for name,key in [('x','tokens'),('mask','mask'),('ctrl','controllable'),('lane','lane'),('action','action')]:
            if not np.array_equal(np.asarray(frame[name]),replay[key][pos]):
                raise ValueError(f'Teacher forecast diverges from the original at {frame["time"]}: {name}; repair from the episode origin')
        if frame['ids']!=[registry[i] for i in replay['vid'][pos] if i>=0]:
            raise ValueError('Teacher forecast entity population differs from original')


def load(root,split,*,path_progress=False,exit_support=False):
    from src.wmrl.fork_credit import TRAIN,VALIDATION
    allowed=TRAIN if split=='train' else VALIDATION if split=='development' else None
    if allowed is None:raise ValueError('Explicit train/development split required')
    root=Path(root);protocol=json.loads((root/'protocol.json').read_text())
    summary=json.loads((root/'summary.json').read_text())
    if summary['failures'] or summary['completed']!=summary['submitted']:
        raise ValueError('Action-response collection is incomplete')
    rows=[];empty=[];sources={}
    for path in sorted((root/split).rglob('done.json')):
        done=json.loads(path.read_text());pair=Path(done['pair']);seed=int(pair.name.split('_')[1])
        if seed not in allowed or done['backend'] not in ('isolated_restart_v1','independent_from_origin_v1') or not all(done['validation'].values()):
            raise ValueError('Unverified intervention or incorrect seed split')
        if done['backend']=='independent_from_origin_v1' and not (
            protocol.get('verified_full_completion') and done['validation'].get('complete_prefix_checked')):
            raise ValueError('From-origin responses require verified complete causal prefixes')
        runtime=pair/'controlled/runtime';registry=json.loads((runtime/'rl_vehicle_ids.json').read_text())
        validate_model_zones(json.loads((runtime/'rl_contract.json').read_text()))
        audit_path=runtime/'conflict_gap_audit.json'
        if audit_path.exists():validate_model_zones(json.loads(audit_path.read_text()).get('config',{}))
        if exit_support:
            from src.wmrl.exit_support import validate_config
            if not audit_path.is_file():raise ValueError('Exit support requires the actual replay observation config')
            validate_config(json.loads(audit_path.read_text())['config'])
        lookup={name:i for i,name in enumerate(registry)}
        lanes=A.canonical_lane_lookup(json.loads((runtime/'rl_contract.json').read_text())['lane_ids'])
        source=path.parent/'forks.jsonl';sources[str(source)]=hashlib.sha256(source.read_bytes()).hexdigest()
        with np.load(runtime/'rl_transitions.npz') as z:
            replay={k:z[k] for k in ('time','tokens','mask','controllable','vid','lane','action')}
        if path_progress:
            from src.wmrl import path_progress as PP
            # The ledger is causal; precomputing the episode never backfills an
            # unknown origin from later observations. Only the prefix is used.
            progress=PP.trajectory(replay['tokens'],replay['mask'],replay['vid'],.4)
        for line in source.read_text().splitlines():
            record=json.loads(line)
            verify_teacher_forecast(record,replay,registry)
            at=np.flatnonzero(np.isclose(replay['time'],record['fork_time'],rtol=0,atol=1e-5))
            if len(at)!=1 or at[0]<32:raise ValueError('Missing causal prefix')
            end=int(at[0])+1;raw=replay['tokens'][:end].astype(np.float32);mask=replay['mask'][:end]
            ctrl=replay['controllable'][:end];ids=replay['vid'][:end];act=replay['action'][:end].astype(np.float32)
            lane=replay['lane'][:end];lane=np.where(lane>=0,lanes[np.maximum(lane,0)],-1)
            previous=np.concatenate([np.zeros_like(act[:1]),act[:-1]])
            prefix={k:v[-33:].astype(np.int32 if k in ('vid','lane') else np.float32)
                    for k,v in dict(x=raw,mask=mask,ctrl=ctrl,vid=ids,lane=lane,previous=previous).items()}
            prefix['canonical_lane']=np.ones(33,np.float32)
            if path_progress:prefix['progress']=progress[end-33:end]
            features=C.signed_trajectory_prefix_features(raw,mask,ids,ctrl,.4)
            take=features['frame']==end-1;history=np.zeros((M.N,C.SIGNED_HISTORY_DIM),np.float32)
            history[features['slot'][take]]=features['history'][take]
            teachers=[b for b in record['branches'] if b['option']=='teacher']
            if len(teachers)!=2 or {k:v for k,v in teachers[0].items() if k!='name'}!={k:v for k,v in teachers[1].items() if k!='name'}:
                raise ValueError('Independent teacher continuations differ')
            def targets(branch):
                frames=branch['policy_forecast_trace']
                if len(frames)!=21 or not np.allclose(np.diff([f['time'] for f in frames]),.4,atol=1e-5):
                    raise ValueError('Incomplete twenty-step intervention trace')
                x=np.asarray([f['x'] for f in frames],np.float32);ma=np.asarray([f['mask'] for f in frames],np.float32)
                co=np.asarray([f['ctrl'] for f in frames],np.float32);vi=np.full(ma.shape,-1,np.int32)
                for t,f in enumerate(frames):
                    for slot,name in enumerate(f['ids']):vi[t,slot]=lookup.setdefault(name,len(lookup))
                if not np.array_equal(x[0],raw[-1]) or not np.array_equal(vi[0],ids[-1]) or not np.array_equal(co[0],ctrl[-1]):
                    raise ValueError('Intervention initial state differs from source teacher')
                initial_ids=np.broadcast_to(ids[-1],vi.shape);initial_mask=np.broadcast_to(mask[-1],ma.shape)
                align=lambda v:M.align_by_vid(v,vi,initial_ids,initial_mask,np)
                return dict(action=align(np.asarray([f['action'] for f in frames],np.float32)),
                    target_x=align(x),target_alive=align(ma[...,None])[...,0],target_ctrl=align(co[...,None])[...,0])
            reference=targets(teachers[0])
            for branch in record['branches']:
                if branch['option']=='teacher':continue
                if branch['option'] not in protocol['options']:raise ValueError('Unexpected action option')
                target=targets(branch)
                row={k:np.stack([reference[k],target[k]],axis=1) for k in target}
                row.update({'prefix_'+k:v for k,v in prefix.items()})
                row['reward_history']=history
                row['metadata']=dict(seed=seed,flow=int(pair.parents[1].name[1:]),time=record['fork_time'],
                    option=branch['option'],source=str(source),name=branch['name'])
                rows.append(row)
    for path in sorted((root/split).rglob('no_candidate.json')):empty.append(str(path))
    if not rows:raise ValueError('No verified action-response cases')
    return rows,dict(cases=len(rows),empty=empty,source_sha256=sources,
        seeds=sorted({r['metadata']['seed'] for r in rows}),split=split,
        objective_scope='initial-cohort conditional state/control response; full-population audit still required')


def sample(rows,indices):
    selected=[rows[int(i)] for i in indices]
    # Prefix: time,batch,entity; branch: time,branch,batch,entity.
    return {k:np.stack([r[k] for r in selected],axis=2 if k in ('action','target_x','target_alive','target_ctrl') else 0 if k=='reward_history' else 1)
            for k in selected[0] if k!='metadata'}


def response_predictions(p,b,mean,scale,key,horizon=5,stochastic=True,motion_recovery=False,exact_projection_gradients=False):
    import jax,jax.numpy as jnp
    from src.wmrl import rssm_training as T
    M.validate_motion_horizon(p,horizon)
    prefix={k.removeprefix('prefix_'):v for k,v in b.items() if k.startswith('prefix_')}
    states,_=T.posterior(p,prefix,mean,scale,jax.random.fold_in(key,9311))
    # An explicit branch axis shares each initial latent and every noise draw.
    duplicate=lambda x:jnp.stack([x,x])
    state=tuple(duplicate(v[-1]) for v in states);raw=duplicate(prefix['x'][-1])
    initial=duplicate(prefix['mask'][-1]);mask=initial;ctrl=duplicate(prefix['ctrl'][-1]);lane=duplicate(prefix['lane'][-1])
    history=duplicate(b['reward_history']);log_alive=jnp.zeros_like(mask)
    from src.wmrl import path_progress as PP
    progress=duplicate(prefix['progress'][-1]) if M.uses_path_progress(p) else jnp.zeros(mask.shape+(PP.DIM,))
    # Keep the complete recurrence in one scan so a twenty-step fitting horizon
    # does not duplicate the graph/GRU/decoder computation in the compiled graph.
    def step(carry,inputs):
        state,raw,mask,ctrl,history,log_alive,motion_distance,recorded_clock,progress=carry
        t,action=inputs
        h,mu,std=M.prior(p,state,action,jnp,raw=raw,mask=mask,ctrl=ctrl,lane=lane,progress=progress)
        _,alive_logit=M.token_rewards(p,state,action,jnp,raw=raw,mask=mask,ctrl=ctrl,lane=lane,history=history,progress=progress)
        noise=jax.random.normal(jax.random.fold_in(key,t),mu.shape[1:])
        state=(h,mu+std*noise[None] if stochastic else mu)
        # Local teacher-forced fitting can recover a clipped decoder endpoint.
        # In long autonomous recurrences that surrogate tangent compounds even
        # at unchanged binary flags. The exact path retains full backpropagation
        # through the graph/GRU and the true bounded transition derivative.
        raw,_,_,cl,motion_distance=T.predicted_frame(p,state,raw,mask,mean,scale,.4,action=action,
                                     training=not exact_projection_gradients,motion_recovery=motion_recovery,
                                     motion_distance=motion_distance,return_motion_distance=True,recorded_clock=recorded_clock)
        log_alive=log_alive+jax.nn.log_sigmoid(alive_logit)
        forecast=dict(raw=raw,control_logit=cl,log_alive=log_alive)
        if M.uses_cumulative_motion(p):forecast['motion_distance']=motion_distance
        if M.uses_recorded_clock(p):forecast['recorded_clock']=recorded_clock
        # Population decisions remain model predictions. Labels never advance
        # the model; survival is separately scored for the entire initial set.
        mask=mask*T.predicted_presence(alive_logit)
        ctrl=T.predicted_control(raw,mask,cl)
        raw=raw*mask[...,None];state=tuple(v*mask[...,None] for v in state)
        motion_distance=motion_distance*mask;recorded_clock=recorded_clock&(mask>0)
        history=C.advance(history,raw,mask,ctrl,.4,jnp)
        if M.uses_path_progress(p):
            progress=PP.advance(progress,raw,mask,.4,jnp)
            forecast['progress']=progress
        return (state,raw,mask,ctrl,history,log_alive,motion_distance,recorded_clock,progress),forecast
    _,forecasts=jax.lax.scan(step,(state,raw,mask,ctrl,history,log_alive,raw[...,15],jax.lax.stop_gradient(raw[...,27]>0),progress),
                           (jnp.arange(horizon),b['action'][:horizon]))
    return forecasts


def motion_effect_normalization(rows,horizon):
    """Training-only RMS effects; floors reflect 0.1m / 0.1m/s resolution."""
    squared=np.zeros((horizon,2),np.float64);counts=np.zeros(horizon,np.float64)
    for row in rows:
        valid=row['prefix_mask'][-1]*row['target_alive'][1:horizon+1,0]*row['target_alive'][1:horizon+1,1]
        delta=(row['target_x'][1:horizon+1,1]-row['target_x'][1:horizon+1,0])[...,[15,16]]
        squared+=(delta**2*valid[...,None]).sum(-2);counts+=valid.sum(-1)
    if np.any(counts==0):raise ValueError('Missing paired motion training targets')
    return np.maximum(np.sqrt(squared/counts[:,None]),np.array([.1/100,.1/14])).astype(np.float32)


def absolute_motion_error(prediction,truth,scale,xp):
    """Both branch motion states, in the original fixed state-normalization units.

    Paired differences alone cannot identify a shared speed/position bias. Keep
    every original30-feature loss and additionally expose this physical group;
    do not divide it by the number of unrelated flags or by tiny action effects.
    """
    return xp.mean(((prediction[..., [15,16]]-truth[..., [15,16]])/scale[xp.asarray([15,16])])**2,-1)


def response_loss(p,b,mean,scale,key,horizon=5,stochastic=True,motion_recovery=False,motion_effect_scale=None,
                  exact_projection_gradients=False,absolute_motion_weight=0.):
    import jax,jax.numpy as jnp
    from src.wmrl import rssm_training as T
    predictions=response_predictions(p,b,mean,scale,key,horizon,stochastic,motion_recovery,exact_projection_gradients)
    initial=b['prefix_mask'][-1];icv=jnp.clip(b['prefix_x'][-1,...,12]+b['prefix_x'][-1,...,13],0,1)
    physical=control=survival=effect=control_effect=jnp.asarray(0.)
    zero_effect=zero_control=jnp.asarray(0.)
    motion_effect=zero_motion=jnp.asarray(0.)
    if absolute_motion_weight<0:raise ValueError('Nonnegative absolute motion weight required')
    absolute_motion=jnp.asarray(0.)
    for t in range(horizon):
        def mean_loss(err,w,kind):
            if 'sampling_importance' in b:
                from src.wmrl.response_sampling import population_mean
                return population_mean(err,w,b['sampling_importance'],b['loss_denominators'][kind,t],jnp)
            return jnp.sum(err*w)/jnp.maximum(w.sum(),1)
        raw=predictions['raw'][t];cl=predictions['control_logit'][t];log_alive=predictions['log_alive'][t]
        alive=b['target_alive'][t+1];truth=b['target_x'][t+1];tc=b['target_ctrl'][t+1]
        valid=initial[None]*alive
        physical+=mean_loss(jnp.mean(((raw-truth)/scale)**2,-1),valid,0)
        if absolute_motion_weight:
            absolute_motion+=mean_loss(absolute_motion_error(raw,truth,jnp.asarray(scale),jnp),valid,0)
        control+=mean_loss(T.bce(cl,tc),valid*icv[None],1)
        survival+=mean_loss(-alive*log_alive-(1-alive)*jnp.log(jnp.maximum(-jnp.expm1(log_alive),1e-7)),jnp.broadcast_to(initial,alive.shape),2)
        common=valid[0]*valid[1]
        delta=(truth[1]-truth[0])/scale;pred=(raw[1]-raw[0])/scale
        effect+=mean_loss(jnp.mean((pred-delta)**2,-1),common,3)
        zero_effect+=mean_loss(jnp.mean(delta**2,-1),common,3)
        if motion_effect_scale is not None:
            # Retain every original state objective. This extra physical target
            # excludes deterministic action-memory fields and uses only fit-pool
            # effect magnitudes, so global state variance cannot hide failures.
            md=(truth[1]-truth[0])[...,[15,16]]/motion_effect_scale[t]
            mp=(raw[1]-raw[0])[...,[15,16]]/motion_effect_scale[t]
            motion_effect+=mean_loss(jnp.mean((mp-md)**2,-1),common,3)
            zero_motion+=mean_loss(jnp.mean(md**2,-1),common,3)
        cd=tc[1]-tc[0];cp=jax.nn.sigmoid(cl[1])-jax.nn.sigmoid(cl[0])
        control_effect+=mean_loss((cp-cd)**2,common*icv,4)
        zero_control+=mean_loss(cd**2,common*icv,4)
    metrics={k:v/horizon for k,v in dict(physical=physical,control=control,survival=survival,
        effect=effect,control_effect=control_effect,zero_effect=zero_effect,zero_control=zero_control).items()}
    loss=metrics['physical']+metrics['control']+.2*metrics['survival']+5*metrics['effect']+metrics['control_effect']
    if motion_effect_scale is not None:
        metrics.update(motion_effect=motion_effect/horizon,zero_motion=zero_motion/horizon)
        loss+=metrics['motion_effect']
    if absolute_motion_weight:
        metrics['absolute_motion']=absolute_motion/horizon
        loss+=absolute_motion_weight*metrics['absolute_motion']
    return loss,metrics
