"""Training-only stratification for sparse same-state physical interventions.

All cases retain positive inclusion probability. Future labels are used only to
construct training loss/sampling statistics, never to advance a forecast.
"""
import numpy as np

DENOMINATOR_NAMES=('physical','control','survival','effect','control_effect')


def training_statistics(rows,horizon):
    counts=np.zeros((5,horizon),np.float64);active=[]
    for i,row in enumerate(rows):
        initial=row['prefix_mask'][-1]
        icv=np.clip(row['prefix_x'][-1,:,12]+row['prefix_x'][-1,:,13],0,1)
        valid=initial[None,None,:]*row['target_alive'][1:horizon+1]
        common=valid[:,0]*valid[:,1]
        counts[0]+=valid.sum((1,2));counts[1]+=(valid*icv).sum((1,2))
        counts[2]+=2*initial.sum();counts[3]+=common.sum(-1)
        counts[4]+=(common*icv).sum(-1)
        motion=(row['target_x'][1:horizon+1,1]-row['target_x'][1:horizon+1,0])[...,[15,16]]*np.array([100.,14.])
        if np.any((np.abs(motion)>.1)&(common[...,None]>0)):active.append(i)
    if not rows or np.any(counts<=0):raise ValueError('Missing training response population')
    return dict(mean_denominators=(counts/len(rows)).astype(np.float32),
                active_indices=np.asarray(active,np.int32),cases=len(rows))


def sample(rng,rows,active,batch):
    """Equal uniform/active strata with exact p/q; keep the original batch size."""
    if batch%2 or batch<2:raise ValueError('An even response batch is required')
    if not len(active):return rng.integers(rows,size=batch),np.ones(batch,np.float32)
    ix=np.r_[rng.integers(rows,size=batch//2),rng.choice(active,size=batch//2)]
    probability=.5/rows+.5*np.isin(ix,active)/len(active)
    return ix,(1/(rows*probability)).astype(np.float32)


def sample_preserving_factual_rng(legacy_rng,event_rng,rows,active,batch,*,reference_batch=None):
    """Consume the legacy response draw so subsequent factual windows match.

    The trainer historically shared its factual/response RNG. Stratification
    needs additional draws, which must come from a separate reproducible stream.
    """
    # A larger response batch can be compared against the same factual windows.
    # Keep the original behavior unless that comparison is explicitly requested.
    reference_batch=batch if reference_batch is None else reference_batch
    if reference_batch<1:raise ValueError('Positive reference response batch required')
    legacy_rng.integers(rows,size=reference_batch)
    return sample(event_rng,rows,active,batch)


def population_mean(error,mask,importance,denominator,xp):
    """Estimate the full fitting-pool ratio using a fixed denominator per case.

    The case axis is immediately before the entity axis; an optional leading
    axis indexes paired branches. importance already contains exact p/q.
    """
    shape=(1,)*(mask.ndim-2)+(importance.shape[0],1)
    return xp.sum(error*mask*importance.reshape(shape))/(importance.shape[0]*denominator)
