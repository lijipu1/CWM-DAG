"""Learned observable boundary arrivals and stopped empty-slot insertion.

New vehicles are anonymous generated entities. Their joint movement/type rates
and empirical boundary-state distributions are trained only on training replay.
Generated identities are bookkeeping; no future identity or native state enters.
"""
import numpy as np
import json
from pathlib import Path
from functools import lru_cache
from src.wmrl import causal_features as C

GROUPS=24
FEATURE_DIM=144
TAU_S=20.


@lru_cache(maxsize=1)
def physical_lanes():
    path=Path(__file__).resolve().parents[2]/'data/metadata/movement_map.json'
    movements=json.loads(path.read_text())['movements']
    return tuple(sorted({lane['from_lane'] for movement in movements for lane in movement['connection_lanes']}))


def canonical_lane_lookup(lane_ids):
    """Replay IDs are encounter-order labels; generated lanes use physical names."""
    names=physical_lanes();lookup=np.full(max(lane_ids.values(),default=-1)+1,-1,np.int32)
    for name,index in lane_ids.items():
        if name not in names or index<0 or lookup[index]>=0:raise ValueError('Invalid physical lane registry')
        lookup[index]=names.index(name)
    if np.any(lookup<0):raise ValueError('Incomplete lane registry')
    return lookup


def validate_model(p):
    if int(np.asarray(p.get('lane_schema',0)))!=1:raise ValueError('Arrival model needs canonical physical lane identities')
    for group,count in enumerate(np.asarray(p['bank_count'])):
        lanes=np.asarray(p['bank_lane'])[group,:count]
        if np.any(lanes<0) or np.any(lanes>=len(physical_lanes())):raise ValueError('Invalid arrival lane')


def groups(raw,xp=np):
    return xp.argmax(raw[...,:12],axis=-1)*2+(raw[...,14]>.5).astype('int32')


def inputs(raw,mask,ctrl,rate_state,xp=np):
    denominator=xp.maximum(mask.sum(-1,keepdims=True),1)
    mean=(raw*mask[...,None]).sum(-2)/denominator
    maximum=xp.max(xp.where(mask[...,None]>0,raw,-1e6),-2)
    maximum=xp.where(mask.sum(-1,keepdims=True)>0,maximum,0)
    return xp.concatenate([mean,maximum,C.movement_context(raw,mask,ctrl,xp),rate_state],-1)


def update_rate(rate_state,counts,interval_s,xp=np):
    decay=xp.exp(-interval_s/TAU_S)
    return decay*rate_state+(1-decay)*counts/interval_s


def observed_counts(raw,mask,vid):
    """First observed identity after t=0 is an arrival; reappearances are counted separately."""
    count=np.zeros((len(raw),GROUPS),np.float32);birth=np.zeros_like(mask,bool)
    seen=set();reappearances=0;previous=set()
    for t in range(len(raw)):
        slots=np.flatnonzero(mask[t]);current=set(map(int,vid[t,slots]))
        if len(current)!=len(slots) or any(v<0 for v in current):raise ValueError('Invalid live identity')
        novel=np.array([int(vid[t,s]) not in seen for s in slots],dtype=bool)
        if t:
            birth[t,slots[novel]]=True
            np.add.at(count[t],groups(raw[t,slots[novel]]),1)
            reappearances+=len((current & seen)-previous)
        seen.update(current);previous=current
    return count,birth,reappearances


def prefix_rates(counts,interval_s):
    from scipy.signal import lfilter
    decay=np.exp(-interval_s/TAU_S)
    return lfilter([(1-decay)/interval_s],[1,-decay],counts,axis=0).astype(np.float32)


def rates(p,features,xp=np):
    x=xp.clip((features-p['mean'])/p['scale'],-20,20)
    for i in (0,1):
        x=x@p[f'w{i}']+p[f'b{i}'];x=xp.maximum(x,0)+.01*xp.minimum(x,0)
    log_rate=x@p['w2']+p['b2']
    return xp.exp(xp.clip(log_rate,-12,2))


def sample_into_empty(p,raw,mask,ctrl,lane,rate_state,key,interval_s,source_features=None):
    """Poisson arrivals; retain overflow explicitly instead of silently dropping it.

    Assumes one leading batch axis. Distribution and insertion have no Actor
    gradient. The remaining physical states retain their own gradient paths.
    """
    import jax,jax.numpy as jnp
    sg=jax.lax.stop_gradient
    kr,kg,kb=jax.random.split(key,3)
    features=inputs(raw,mask,ctrl,rate_state,jnp) if source_features is None else source_features
    lam=sg(rates(p,features,jnp))
    all_count=jax.random.poisson(kr,lam).astype(jnp.int32)
    total=all_count.sum(-1)
    batch,n=mask.shape
    order=jnp.argsort(jax.random.uniform(kg,(batch,GROUPS)),-1)
    cumulative=jnp.cumsum(jnp.take_along_axis(all_count,order,-1),-1)
    position=jnp.minimum((jnp.arange(n)[None,:,None]>=cumulative[:,None,:]).sum(-1),GROUPS-1)
    group=jnp.take_along_axis(order,position,-1)
    draw=(jax.random.uniform(kb,(batch,n))*p['bank_count'][group]).astype(jnp.int32)
    candidate=sg(p['bank_raw'][group,draw]);candidate_lane=sg(p['bank_lane'][group,draw])
    candidate_ctrl=sg(p['bank_ctrl'][group,draw])
    free=mask<.5;rank=jnp.cumsum(free,-1)-1
    birth=sg(free & (rank<total[:,None]));safe=jnp.maximum(rank,0)
    gather=lambda v:jnp.take_along_axis(v,safe[...,None],axis=1) if v.ndim==3 else jnp.take_along_axis(v,safe,axis=1)
    newborn=gather(candidate);newlane=gather(candidate_lane);newctrl=gather(candidate_ctrl)
    out_raw=jnp.where(birth[...,None],newborn,raw)
    out_mask=jnp.where(birth,1.,mask);out_ctrl=jnp.where(birth,newctrl,ctrl)
    out_lane=jnp.where(birth,newlane,lane)
    birth_groups=gather(group)
    count=jax.nn.one_hot(birth_groups,GROUPS)*birth[...,None]
    count=count.sum(-2)
    # Update with every sampled arrival, even when token capacity overflows.
    overflow=jnp.maximum(total-free.sum(-1),0)
    return dict(raw=out_raw,mask=out_mask,ctrl=out_ctrl,lane=out_lane,birth=birth,
        rate_state=sg(update_rate(rate_state,all_count,interval_s,jnp)),counts=count,
        requested=total,overflow=overflow,rate=lam)
