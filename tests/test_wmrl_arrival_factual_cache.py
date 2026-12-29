import numpy as np
from scripts.wmrl_cache_arrival_facts import arrays


def test_factual_arrival_cache_targets_are_future_counts_not_future_features():
    x=np.zeros((25,2,30),np.float32);mask=np.zeros((25,2));ids=np.full((25,2),-1)
    mask[:,0]=1;ids[:,0]=10;x[:,0,0]=1;x[:,0,12]=1
    mask[2:,1]=1;ids[2:,1]=40;x[2:,1,1]=1;x[2:,1,14]=1
    out=arrays(x,mask,ids,np.zeros_like(mask))
    assert out['features'].shape==(5,144) and out['target'].shape==(5,24)
    assert out['target'][1,3]==1 and out['target20'][0,3]==1 and out['target20'][2,3]==0
    xx=x.copy();xx[3:,1,16]=1
    changed=arrays(xx,mask,ids,np.zeros_like(mask))
    np.testing.assert_array_equal(out['features'][:3],changed['features'][:3])
    np.testing.assert_array_equal(out['target'],changed['target'])
