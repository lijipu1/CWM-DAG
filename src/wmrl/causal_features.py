"""Observable prefix features for diagnosing missing cost history.

No paired/native quantities, seed, vehicle-ID value or future observation is a
feature. IDs only associate an observed prefix with its entity. These features
are a diagnostic addition; they do not replace the heterogeneous graph RSSM.
"""
import numpy as np
from src.wmrl import graph as G

CURRENT_DIM=90
HISTORY_DIM=103
RICH_HISTORY_DIM=187
SIGNED_HISTORY_DIM=259


def movement_context(raw,mask,ctrl,xp=np):
    mv=raw[...,:12]*mask[...,None]
    count=mv.sum(-2)
    pool=lambda value:(xp.swapaxes(mv,-1,-2) @ value[...,None])[...,0]/xp.maximum(count,1)
    return xp.concatenate([count/10,pool(raw[...,16]),pool(ctrl),
                           pool(xp.abs(raw[...,28])*ctrl),pool(xp.abs(raw[...,29])*ctrl)],-1)


def cost_rates(raw,ctrl,context,xp=np):
    """Observable speed-deficit proxy and executed-request exposure, not SUMO TL."""
    mv=raw[...,:12]
    pressure=context[...,36:48] @ xp.asarray(G.geometry_contract()['conflict']).T
    conflict_effort=xp.sum(mv*pressure,axis=-1)
    return xp.stack([xp.ones_like(ctrl),xp.maximum(1-raw[...,16]*14/13.89,0),
        (raw[...,16]*14<.1).astype(raw.dtype),xp.maximum(-raw[...,17]*3,0),ctrl,
        xp.abs(raw[...,28]),xp.abs(raw[...,29])*3,raw[...,13],
        xp.maximum(raw[...,20],0),conflict_effort,raw[...,18],raw[...,18]*raw[...,16]*14/10],-1)


def trajectory_prefix_features(raw,mask,vid,ctrl,interval_s,terminal_only=False):
    """Vectorized exact prefix accumulation, returning each observed entity's end.

    Missing intervals are not filled using future observations. Elapsed time and
    covered duration stay separate. A future frame cannot change past features.
    """
    context=movement_context(raw,mask,ctrl)
    frame,slot=np.nonzero(mask)
    ids=vid[frame,slot]
    if np.any(ids<0):raise ValueError('Live entity needs an ID')
    order=np.argsort(ids,kind='stable');ids=ids[order];frame=frame[order];slot=slot[order]
    if not len(ids):return dict(ids=ids,frame=frame,slot=slot,current=np.empty((0,CURRENT_DIM)),history=np.empty((0,HISTORY_DIM)))
    starts=np.r_[0,np.flatnonzero(np.diff(ids))+1];ends=np.r_[starts[1:]-1,len(ids)-1]
    first=np.repeat(starts,ends-starts+1)
    x=raw[frame,slot].astype(np.float32);c=context[frame].astype(np.float32)
    current=np.concatenate([x,c],-1)
    duration=np.r_[False,np.diff(frame)==1].astype(np.float64)*interval_s
    duration[starts]=0
    increments=cost_rates(x,ctrl[frame,slot],c).astype(np.float64)*duration[:,None]
    total=np.cumsum(increments,axis=0);base=total[starts]-increments[starts]
    total-=np.repeat(base,ends-starts+1,axis=0)
    elapsed=(frame-frame[first])*interval_s
    history=np.concatenate([current[first],elapsed[:,None]/10,total/10],-1)
    index=ends if terminal_only else np.arange(len(ids))
    return dict(ids=ids[index],frame=frame[index],slot=slot[index],
                current=current[index].astype(np.float32),history=history[index].astype(np.float32))


def terminal_prefix_features(raw,mask,vid,ctrl,interval_s):
    return trajectory_prefix_features(raw,mask,vid,ctrl,interval_s,terminal_only=True)


def rich_trajectory_prefix_features(raw,mask,vid,ctrl,interval_s):
    """Keep the complete own ledger, append observed network exposure history.

    Entry/current snapshots cannot reconstruct a conflicting queue that formed
    and dispersed while this entity travelled. Integrate all 12 movement
    contexts and retain their peak population/slow-vehicle pressure. The input
    remains causal and independent of paired outcomes or future observations.
    """
    f=trajectory_prefix_features(raw,mask,vid,ctrl,interval_s)
    ids=f['ids'];frame=f['frame'];n=len(ids)
    if not n:
        f['history']=np.empty((0,RICH_HISTORY_DIM),np.float32);return f
    context=movement_context(raw,mask,ctrl)[frame].astype(np.float64)
    starts=np.r_[0,np.flatnonzero(np.diff(ids))+1];ends=np.r_[starts[1:],n]
    duration=np.r_[False,np.diff(frame)==1].astype(np.float64)*interval_s;duration[starts]=0
    increments=context*duration[:,None]/10
    total=np.cumsum(increments,axis=0);base=total[starts]-increments[starts]
    total-=np.repeat(base,ends-starts,axis=0)
    peaks=np.concatenate([context[:,:12],context[:,:12]*np.maximum(1-context[:,12:24],0)],-1)
    for lo,hi in zip(starts,ends):peaks[lo:hi]=np.maximum.accumulate(peaks[lo:hi],axis=0)
    f['history']=np.concatenate([f['history'],total,peaks],-1).astype(np.float32)
    return f


def signed_trajectory_prefix_features(raw,mask,vid,ctrl,interval_s):
    """Retain priority/rush direction, which absolute request magnitudes lose."""
    f=rich_trajectory_prefix_features(raw,mask,vid,ctrl,interval_s)
    ids=f['ids'];frame=f['frame'];n=len(ids)
    if not n:
        f['history']=np.empty((0,RICH_HISTORY_DIM+72),np.float32);return f
    mv=raw[...,:12]*mask[...,None];counts=mv.sum(-2)
    pool=lambda value:(np.swapaxes(mv,-1,-2) @ value[...,None])[...,0]/np.maximum(counts,1)
    signed=np.concatenate([pool(raw[...,28]*ctrl),pool(raw[...,29]*ctrl)],-1)[frame].astype(np.float64)
    starts=np.r_[0,np.flatnonzero(np.diff(ids))+1];ends=np.r_[starts[1:],n]
    first=np.repeat(starts,ends-starts)
    duration=np.r_[False,np.diff(frame)==1].astype(np.float64)*interval_s;duration[starts]=0
    increments=signed*duration[:,None]/10
    total=np.cumsum(increments,axis=0);base=total[starts]-increments[starts]
    total-=np.repeat(base,ends-starts,axis=0)
    f['history']=np.concatenate([f['history'],signed,signed[first],total],-1).astype(np.float32)
    return f


def initialize(raw,mask,ctrl,xp=np,rich=False,signed=False):
    rich=rich or signed
    context=movement_context(raw,mask,ctrl,xp)
    context=xp.broadcast_to(context[...,None,:],raw.shape[:-1]+(60,))
    current=xp.concatenate([raw,context],-1)
    result=xp.concatenate([current,xp.zeros(raw.shape[:-1]+(13,),dtype=raw.dtype)],-1)
    if rich:
        peaks=xp.concatenate([context[...,:12],context[...,:12]*xp.maximum(1-context[...,12:24],0)],-1)
        result=xp.concatenate([result,xp.zeros_like(context),peaks],-1)
    if signed:
        current_signed=signed_context(raw,mask,ctrl,xp)
        current_signed=xp.broadcast_to(current_signed[...,None,:],raw.shape[:-1]+(24,))
        result=xp.concatenate([result,current_signed,current_signed,xp.zeros_like(current_signed)],-1)
    return result*mask[...,None]


def signed_context(raw,mask,ctrl,xp=np):
    mv=raw[...,:12]*mask[...,None];counts=mv.sum(-2)
    pool=lambda value:(xp.swapaxes(mv,-1,-2) @ value[...,None])[...,0]/xp.maximum(counts,1)
    return xp.concatenate([pool(raw[...,28]*ctrl),pool(raw[...,29]*ctrl)],-1)


def advance(history,raw,mask,ctrl,interval_s,xp=np):
    """One imagined step for surviving entities; births must use initialize.

    Uses the newly predicted frame, matching the right-endpoint observed-prefix
    integral. No future replay frame or paired target is accepted by this API.
    """
    context=movement_context(raw,mask,ctrl,xp)
    context=xp.broadcast_to(context[...,None,:],raw.shape[:-1]+(60,))
    rates=cost_rates(raw,ctrl,context,xp)
    result=xp.concatenate([history[...,:90],history[...,90:91]+interval_s/10,
                           history[...,91:103]+rates*(interval_s/10)],-1)
    if history.shape[-1]>=RICH_HISTORY_DIM:
        peaks=xp.concatenate([context[...,:12],context[...,:12]*xp.maximum(1-context[...,12:24],0)],-1)
        result=xp.concatenate([result,history[...,103:163]+context*(interval_s/10),
                               xp.maximum(history[...,163:187],peaks)],-1)
    if history.shape[-1]==SIGNED_HISTORY_DIM:
        current_signed=signed_context(raw,mask,ctrl,xp)
        current_signed=xp.broadcast_to(current_signed[...,None,:],raw.shape[:-1]+(24,))
        result=xp.concatenate([result,current_signed,history[...,211:235],
                               history[...,235:259]+current_signed*(interval_s/10)],-1)
    return result*mask[...,None]


class PrefixTracker:
    """Persistent online ledger; ID values only select storage, never features."""
    def __init__(self,interval_s,rich=False,signed=False):
        self.signed=bool(signed);self.rich=bool(rich or signed)
        self.interval_s=float(interval_s);self.frame=-1;self.entities={}

    def update(self,raw,mask,vid,ctrl):
        self.frame+=1
        context=movement_context(raw,mask,ctrl)
        current=np.concatenate([raw,np.broadcast_to(context,raw.shape[:-1]+(60,))],-1)
        rates=cost_rates(raw,ctrl,np.broadcast_to(context,raw.shape[:-1]+(60,)))
        result=np.zeros(raw.shape[:-1]+(SIGNED_HISTORY_DIM if self.signed else RICH_HISTORY_DIM if self.rich else HISTORY_DIM,),np.float32)
        current_signed=signed_context(raw,mask,ctrl)
        observed_peaks=np.r_[context[:12],context[:12]*np.maximum(1-context[12:24],0)]
        live=np.flatnonzero(mask)
        if len(set(vid[live]))!=len(live) or np.any(vid[live]<0):raise ValueError('Invalid entity identity')
        for slot in live:
            key=int(vid[slot]);previous=self.entities.get(key)
            if previous is None:
                first=self.frame;entry=current[slot].copy();total=np.zeros(12,np.float64)
                exposure=np.zeros(60,np.float64);peaks=observed_peaks.copy()
                entry_signed=current_signed.copy();signed_total=np.zeros(24,np.float64)
            else:
                first,entry,total,last,exposure,peaks,entry_signed,signed_total=previous
                if last==self.frame-1:
                    total=total+rates[slot].astype(np.float64)*self.interval_s
                    exposure=exposure+context.astype(np.float64)*self.interval_s/10
                    signed_total=signed_total+current_signed.astype(np.float64)*self.interval_s/10
                peaks=np.maximum(peaks,observed_peaks)
            base=np.r_[entry,(self.frame-first)*self.interval_s/10,total/10]
            result[slot]=np.r_[base,exposure,peaks,current_signed,entry_signed,signed_total] if self.signed else np.r_[base,exposure,peaks] if self.rich else base
            self.entities[key]=(first,entry,total,self.frame,exposure,peaks,entry_signed,signed_total)
        return result


def replay_window(episode,start,length,rich=False,signed=False):
    """Sparse full-prefix storage; sampled windows never reset entry histories."""
    cache_key='_causal_prefix_signed' if signed else '_causal_prefix_rich' if rich else '_causal_prefix'
    if cache_key not in episode:
        extract=signed_trajectory_prefix_features if signed else rich_trajectory_prefix_features if rich else trajectory_prefix_features
        f=extract(episode['x'].astype(np.float32),episode['mask'],
            episode['vid'],episode['ctrl'],episode['interval_s'])
        index=f['frame']*episode['x'].shape[1]+f['slot'];order=np.argsort(index)
        episode[cache_key]=(index[order],f['history'][order])
    index,values=episode[cache_key];n=episode['x'].shape[1]
    lo,hi=np.searchsorted(index,[start*n,(start+length)*n])
    result=np.zeros((length*n,values.shape[-1]),np.float32)
    result[index[lo:hi]-start*n]=values[lo:hi]
    return result.reshape(length,n,values.shape[-1])
