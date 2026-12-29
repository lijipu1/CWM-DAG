"""Causal local-control exposure for a training-only information diagnostic.

Retain all original features and networks. These optional additional features
record nearby controlled ICVs along real conflict/following edges. ETA proximity
is the existing three-second semantic kernel, not a collision certificate.
No reward, native outcome, future frame, seed, or numeric ID is an input.
"""
import numpy as np
from src.wmrl import graph as G, path_progress as P
from src.wmrl.obs import RL_FEATURES

CURRENT_DIM=12
DIM=36


def current(raw,mask,ctrl,lane,progress):
    """Two edge streams, six observable controlled-source signals per stream."""
    _,_,_,conflict,_=G.relations(raw,mask,ctrl,np,lane,
        lane_geometry=True,noncooperative_obstacles=True)
    valid=mask[..., :,None]*mask[...,None,:]*(1-np.eye(raw.shape[-2]))
    same=(lane[..., :,None]==lane[...,None,:])&(lane[..., :,None]>=0)
    follow=same*P.following_order(progress,raw)*valid
    signed=np.where(progress[...,1]>0,progress[...,0]*100,-raw[...,15]*100)
    gap=np.maximum(signed[...,None,:]-signed[..., :,None],0)
    follow=follow*np.exp(-gap/25)
    eta=np.maximum(-signed,0)/np.maximum(raw[...,16]*14,1)
    conflict=conflict*np.exp(-np.abs(eta[..., :,None]-eta[...,None,:])/3)
    # Native ICVs and HDVs are observations, never controlled-source exposure.
    managed=ctrl*np.clip(raw[...,RL_FEATURES.index('is_icv')],0,1)*mask
    signal=np.stack([np.ones_like(mask)/10,np.maximum(1-raw[...,16],0),
        np.maximum(-raw[...,17],0),raw[...,28],raw[...,29],raw[...,18]],-1)
    result=[]
    for edge in (conflict,follow):
        weight=edge*managed[...,None,:]
        # Retain weighted population in channel0; average the other signals.
        aggregated=weight@signal
        aggregated[...,1:]/=np.maximum(weight.sum(-1,keepdims=True),1)
        result.append(aggregated)
    return np.concatenate(result,-1).astype(np.float32)*mask[...,None]


def trajectory(raw,mask,vid,ctrl,lane):
    """Current, time-integrated and peak absolute exposure for every live entity.

    Missing intervals are never imputed; peaks retain only already seen values.
    Signed integrals retain priority/delay direction. IDs associate storage only.
    """
    progress=P.trajectory(raw,mask,vid,.4)
    values=np.concatenate([current(raw[i:i+32],mask[i:i+32],ctrl[i:i+32],
        lane[i:i+32],progress[i:i+32]) for i in range(0,len(raw),32)])
    result=np.zeros(mask.shape+(DIM,),np.float32)
    frame,slot=np.nonzero(mask);ids=vid[frame,slot]
    order=np.argsort(ids,kind='stable');ids=ids[order];frame=frame[order];slot=slot[order]
    if not len(ids):return result
    starts=np.r_[0,np.flatnonzero(np.diff(ids))+1];ends=np.r_[starts[1:],len(ids)]
    x=values[frame,slot].astype(np.float64)
    duration=np.r_[False,np.diff(frame)==1].astype(np.float64)*.4;duration[starts]=0
    increment=x*duration[:,None]/10
    total=np.cumsum(increment,axis=0)
    total-=np.repeat(total[starts]-increment[starts],ends-starts,axis=0)
    peaks=np.abs(x)
    for lo,hi in zip(starts,ends):peaks[lo:hi]=np.maximum.accumulate(peaks[lo:hi],axis=0)
    result[frame,slot]=np.concatenate([x,total,peaks],-1)
    return result
