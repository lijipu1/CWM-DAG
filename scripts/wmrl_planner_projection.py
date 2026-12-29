"""Experimental weighted projection onto replay-verified planner constraints.

Not connected to the RSSM or controller. Preserve every predicted component;
project jointly instead of erasing a value using an uncertain predicted flag.
"""
import numpy as np


def partitions():
    # Tree: known <= planned, delay/3 <= planned, abs(overdue)/3 <= known.
    edges=((0,1),(0,2),(1,3));rows=[]
    for active in range(8):
        groups=[{i} for i in range(4)]
        for e,(a,b) in enumerate(edges):
            if not active&(1<<e):continue
            union=groups[a]|groups[b]
            for i in union:groups[i]=union
        rows.append([[float(j in groups[i]) for j in range(4)] for i in range(4)])
    return np.asarray(rows,np.float32)


PARTITIONS=partitions()


def project(raw,scale,icv,xp=np,*,present=None):
    """Exact tree isotonic projection for bounded decoder outputs.

    The 8 active-edge partitions exhaust the possible equality blocks. Each
    block takes its weighted mean. The feasible minimum is the unique weighted
    least-squares projection; branch derivatives are exact off active-set ties.
    Scope: standardized squared state error, not paired-effect or rollout error.
    """
    values=xp.stack([raw[...,21],raw[...,26],raw[...,20]/3,xp.abs(raw[...,25])/3],-1)
    w=1/xp.asarray(scale)[xp.asarray([21,26,20,25])]**2*xp.asarray([1,1,9,9])
    w=w/xp.max(w)
    matrix=xp.asarray(PARTITIONS)
    candidates=xp.einsum('kij,...j->...ki',matrix,values*w)/xp.einsum('kij,j->ki',matrix,w)
    feasible=(candidates[...,1]<=candidates[...,0])&(candidates[...,2]<=candidates[...,0])&(candidates[...,3]<=candidates[...,1])
    error=xp.sum((candidates-values[...,None,:])**2*w,-1)
    chosen=xp.argmin(xp.where(feasible,error,xp.inf),-1)
    result=xp.take_along_axis(candidates,chosen[...,None,None],axis=-2)[...,0,:]
    out=xp.array(raw)
    def set_field(x,i,value):
        if hasattr(x,'at'):return x.at[...,i].set(value)
        x[...,i]=value;return x
    for i,v in [(21,result[...,0]),(26,result[...,1]),(20,3*result[...,2]),(25,3*result[...,3]*xp.sign(raw[...,25]))]:
        out=set_field(out,i,v)
    # Identity must come from the observed origin, never the rounded sum of
    # two predicted float32 components. Project BOTH components onto their
    # fixed-sum plane before pooling with committed, so the weighted objective
    # includes native as well as managed error. Replacing native by 1-managed
    # alone can increase error even when the discrepancy is only one ULP.
    identity=xp.asarray(icv)
    wm=scale[12]**-2+scale[13]**-2;wc=scale[23]**-2
    mean=(raw[...,12]/scale[12]**2+(identity-raw[...,13])/scale[13]**2)/wm
    managed=xp.clip(mean,0,identity);committed=xp.clip(raw[...,23],0,identity)
    pool=xp.clip((wm*mean+wc*raw[...,23])/(wm+wc),0,identity)
    merge=committed>managed
    managed=xp.where(merge,pool,managed);committed=xp.where(merge,pool,committed)
    out=set_field(out,12,managed);out=set_field(out,13,identity-managed);out=set_field(out,23,committed)
    for i in range(20,27):out=set_field(out,i,out[...,i]*identity)
    # This output-only diagnostic must not resurrect a model-departed entity.
    return out if present is None else xp.where(xp.asarray(present)[...,None],out,raw)
