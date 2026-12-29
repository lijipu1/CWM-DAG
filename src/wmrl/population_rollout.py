"""Anonymous future arrivals in the complete entity graph RSSM forecast.

Keeps fixed-cohort evaluation intact. Population evaluation uses unconditional
movement/type/spatial statistics and explicitly counts new/overflow entities.
"""
import jax
import jax.numpy as jnp
from src.wmrl import rssm as M,causal_features as C,arrivals as A
from src.wmrl import path_progress as PP

sg=jax.lax.stop_gradient


def insert(p,arrival,state,raw,mask,ctrl,lane,history,rate_state,source_features,key,mean,scale,interval_s):
    ka,kz=jax.random.split(key)
    born=A.sample_into_empty(arrival,raw,mask,ctrl,lane,rate_state,ka,interval_s,source_features)
    raw=born['raw'];mask=born['mask'];ctrl=born['ctrl'];birth=born['birth']
    xn=M.normalized(raw,mask,mean,scale,jnp)
    # Same birth posterior as observe(), with no predecessor recurrent state.
    # Only born slots use this encoding. Their provenance starts at the sampled
    # observed boundary, and is stop-gradient together with the generated state.
    emb=M.encode(p,raw,mask,ctrl,mean,scale,jnp,sg(PP.initialize(raw,mask,jnp)) if M.uses_path_progress(p) else None)
    zero=jnp.zeros_like(state[0])
    mu,st=jnp.split(M.dense(p,'post1',M.relu(M.dense(p,'post0',jnp.concatenate([zero,emb],-1)),jnp)),2,-1)
    z=mu+M.std(st,jnp)*jax.random.normal(kz,mu.shape)
    future=(jnp.where(birth[...,None],zero,state[0]),jnp.where(birth[...,None],sg(z),state[1]))
    prefix=C.advance(history,raw,mask,ctrl,interval_s,jnp)
    prefix=jnp.where(birth[...,None],sg(C.initialize(raw,mask,ctrl,jnp,rich=history.shape[-1]>=C.RICH_HISTORY_DIM,signed=history.shape[-1]==C.SIGNED_HISTORY_DIM)),prefix)
    return future,prefix,born


def rollout(p,arrival,states,b,mean,scale,key,start=7,horizon=20,interval_s=.4,generate=True,stochastic_dynamics=False):
    from src.wmrl import rssm_training as T
    M.validate_motion_horizon(p,horizon)
    if 'reward_history' not in b or 'arrival_state' not in b:raise ValueError('Population forecast needs causal prefix states')
    state=(states[0][start],states[1][start]);raw=b['x'][start];mask=b['mask'][start]
    ctrl=b['ctrl'][start];lane=b['lane'][start];ids=b['vid'][start]
    history=b['reward_history'][start];rate=b['arrival_state'][start];rows=[]
    motion_distance=raw[...,15];recorded_clock=sg(raw[...,27]>0)
    progress=b['progress'][start] if M.uses_path_progress(p) else None
    n=mask.shape[-1]
    step_keys=jax.random.split(key,horizon) if stochastic_dynamics else None
    for offset in range(horizon):
        # Future real actions are permitted only for the start entities. Generated
        # IDs live in a reserved namespace, so they never get future replay actions.
        action=M.align_by_vid(b['action'][start+offset],b['vid'][start+offset],ids,mask,jnp)
        source=A.inputs(raw,mask,ctrl,rate,jnp)
        h,mu,sd=M.prior(p,state,action,jnp,raw=raw,mask=mask,ctrl=ctrl,lane=lane,progress=progress)
        _,survival=M.token_rewards(p,state,action,jnp,raw=raw,mask=mask,ctrl=ctrl,lane=lane,history=history,progress=progress)
        if stochastic_dynamics:
            _,kz,ks=jax.random.split(step_keys[offset],3)
            state=(h,mu+sd*jax.random.normal(kz,mu.shape))
            alive=sg((jax.random.uniform(ks,mask.shape)<jax.nn.sigmoid(survival)).astype(mask.dtype))
            birth_key=jax.random.fold_in(step_keys[offset],1927)
        else:
            state=(h,mu);alive=T.predicted_presence(survival)
            birth_key=jax.random.fold_in(key,offset)
        raw,_,_,cl,motion_distance=T.predicted_frame(p,state,raw,mask,mean,scale,interval_s,action=action,
            motion_distance=motion_distance,return_motion_distance=True,recorded_clock=recorded_clock)
        mask=mask*alive
        motion_distance=motion_distance*mask;recorded_clock=recorded_clock&(mask>0)
        ctrl=T.predicted_control(raw,mask,cl)
        raw=raw*mask[...,None];state=tuple(v*mask[...,None] for v in state)
        if progress is not None:progress=PP.advance(progress,raw,mask,interval_s,jnp)
        if generate:
            state,history,born=insert(p,arrival,state,raw,mask,ctrl,lane,history,rate,source,
                birth_key,mean,scale,interval_s)
        else:
            history=C.advance(history,raw,mask,ctrl,interval_s,jnp)
            zeros=jnp.zeros(mask.shape[0],jnp.int32)
            born=dict(raw=raw,mask=mask,ctrl=ctrl,lane=lane,rate_state=A.update_rate(rate,jnp.zeros_like(rate),interval_s,jnp),
                      birth=jnp.zeros_like(mask,bool),requested=zeros,counts=jnp.zeros_like(rate),overflow=zeros)
        raw=born['raw'];mask=born['mask'];ctrl=born['ctrl'];lane=born['lane'];rate=born['rate_state']
        motion_distance=jnp.where(born['birth'],sg(raw[...,15]),motion_distance)
        recorded_clock=recorded_clock&~born['birth']
        if progress is not None:
            progress=jnp.where(born['birth'][...,None],sg(PP.initialize(raw,mask,jnp)),progress)
        virtual=jnp.arange(n,dtype=jnp.int32)+1_000_000+offset*n
        ids=jnp.where(born['birth'],virtual,ids)
        rows.append(dict(raw=raw,mask=mask,ctrl=ctrl,lane=lane,history=history,rate_state=rate,
            requested=born['requested'],counts=born['counts'],overflow=born['overflow'],ids=ids))
        if M.uses_cumulative_motion(p):rows[-1]['motion_distance']=motion_distance
        if M.uses_recorded_clock(p):rows[-1]['recorded_clock']=recorded_clock
        if progress is not None:rows[-1]['progress']=progress
    return rows


def field(raw,mask):
    """Anonymous joint population counts/speed moments; unmatched cars stay visible."""
    # 12 movements x 2 types x 6 spatial bins; last bin is the interior.
    spatial=jnp.where(raw[...,18]>.5,5,jnp.clip((raw[...,15]/.52).astype(jnp.int32),0,4))
    group=A.groups(raw,jnp)*6+spatial
    onehot=jax.nn.one_hot(group,24*6)*mask[...,None]
    count=onehot.sum(-2);speed=(onehot*raw[...,16,None]).sum(-2)
    return jnp.stack([count,speed],-1)
