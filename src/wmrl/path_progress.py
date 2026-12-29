"""Causal signed path-position memory, separate from censored observation distance.

Coordinates are metres/100: negative on approach, positive inside the junction.
The second coordinate says whether the absolute origin is known. IDs associate
history only and never enter a feature. No native outcomes or future positions
are accepted. Keep every existing observation, latent and prediction module.
"""
import numpy as np
from functools import lru_cache

DIM=2
INTERVAL_S=.4


@lru_cache(maxsize=1)
def _jax_identity_add():
    # Keep NumPy deployment independent of the training backend.
    import jax
    import jax.numpy as jnp
    @jax.custom_jvp
    def add(value,delta):
        return jnp.where(delta==0,value,value+delta)
    @add.defjvp
    def add_jvp(primals,tangents):
        value,delta=primals;dv,dd=tangents
        # This is ordinary addition's exact derivative, including at zero.
        # A plain where would incorrectly erase the adapter's initial gradient.
        return add(value,delta),dv+dd
    return add


def identity_add(value,delta,xp=np):
    """Preserve the original operand at a zero adapter, with addition's JVP."""
    if xp is np:return np.where(delta==0,value,value+delta)
    return _jax_identity_add()(value,delta)


def _clock(interval_s):
    if not np.isclose(interval_s,INTERVAL_S,atol=1e-4,rtol=0):
        raise ValueError('Path progress requires the validated 0.4s two-substep clock')


def initialize(raw,mask,xp=np):
    """Fresh observed/boundary entity; a first-seen inside origin is unknown."""
    known=(raw[...,18]<=.5).astype(raw.dtype)*mask
    return xp.stack([-raw[...,15]*known,known],-1)


def advance(memory,next_raw,next_mask,interval_s=.4,xp=np):
    """Autonomous update using only the newly predicted frame.

    An imagined outside flag cannot upgrade an unknown absolute origin. Births
    explicitly call initialize; existing entities retain their provenance.
    """
    _clock(interval_s)
    if memory.shape!=next_mask.shape+(DIM,):raise ValueError('Aligned per-entity path memory required')
    travel=xp.clip(.4*next_raw[...,16]*14-.04*next_raw[...,17]*3,0,16.8*.4)/100
    position=xp.where(next_raw[...,18]>.5,memory[...,0]+travel,-next_raw[...,15])
    return xp.stack([position,memory[...,1]],-1)*next_mask[...,None]


def features(memory,raw,mask,xp=np):
    if memory is None or memory.shape!=mask.shape+(DIM,):raise ValueError('Complete path-memory context required')
    known=memory[...,1]*mask
    return xp.stack([memory[...,0]*known,known],-1)


def following_order(memory,raw,xp=np):
    """Use signed position only when both origins are known; retain old fallback."""
    known=(memory[...,1]>0)
    pair=known[..., :,None]&known[...,None,:]
    ahead=memory[...,None,:,0]>memory[..., :,None,0]
    old=raw[...,None,:,15]<raw[..., :,None,15]
    return xp.where(pair,ahead,old)


class PrefixTracker:
    def __init__(self,interval_s=.4):
        _clock(interval_s);self.frame=-1;self.entities={}

    def update(self,raw,mask,vid):
        self.frame+=1;result=np.zeros(mask.shape+(DIM,),np.float32)
        live=np.flatnonzero(mask)
        if np.any(vid[live]<0) or len(set(vid[live]))!=len(live):raise ValueError('Invalid persistent identity')
        for slot in live:
            identity=int(vid[slot]);old=self.entities.get(identity);x=raw[slot]
            if x[18]<=.5:
                position=-float(x[15])*100;known=True
            elif old is not None and old[0]==self.frame-1:
                travel=np.clip(.4*float(x[16])*14-.04*float(x[17])*3,0,16.8*.4)
                position=old[1]+travel;known=old[2]
            else:position=0.;known=False
            self.entities[identity]=(self.frame,position,known)
            result[slot]=position/100,float(known)
        return result


def trajectory(raw,mask,vid,interval_s=.4):
    """Vectorize entities while retaining the exact causal float64 recurrence.

    Dense identity indices are bookkeeping only; future identity membership
    cannot alter a prefix's values or provide a position observation.
    """
    _clock(interval_s)
    if raw.shape[:-1]!=mask.shape or vid.shape!=mask.shape:raise ValueError('Unaligned progress replay')
    live=np.asarray(mask,bool);identities=np.unique(vid[live])
    if np.any(identities<0):raise ValueError('Invalid persistent identity')
    position=np.zeros(len(identities),np.float64);known=np.zeros(len(identities),bool)
    last=np.full(len(identities),-2,np.int64);result=np.zeros(mask.shape+(DIM,),np.float32)
    for t in range(len(raw)):
        slots=np.flatnonzero(live[t]);index=np.searchsorted(identities,vid[t,slots])
        if len(np.unique(index))!=len(index):raise ValueError('Invalid persistent identity')
        x=raw[t,slots].astype(np.float64);outside=x[:,18]<=.5;continued=last[index]==t-1
        travel=np.clip(.4*x[:,16]*14-.04*x[:,17]*3,0,16.8*.4)
        position[index]=np.where(outside,-x[:,15]*100,np.where(continued,position[index]+travel,0))
        known[index]=outside|(continued&known[index]);last[index]=t
        result[t,slots,0]=position[index]/100;result[t,slots,1]=known[index]
    return result


def replay_window(episode,start,length):
    """Sparse full-prefix cache; sampled fitting windows never reset origin."""
    key='_path_progress'
    if key not in episode:
        value=trajectory(episode['x'],episode['mask'],episode['vid'],episode['interval_s'])
        frame,slot=np.nonzero(episode['mask']);n=episode['x'].shape[1]
        episode[key]=(frame*n+slot,value[frame,slot])
    index,values=episode[key];n=episode['x'].shape[1]
    lo,hi=np.searchsorted(index,[start*n,(start+length)*n])
    result=np.zeros((length*n,DIM),np.float32);result[index[lo:hi]-start*n]=values[lo:hi]
    return result.reshape(length,n,DIM)
