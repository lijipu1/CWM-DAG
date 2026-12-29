import numpy as np
from scripts.wmrl_audit_response_error_sources import accumulate,finalize


def test_role_response_partition_retains_spurious_effects_and_conserves_errors():
    x=np.zeros((21,2,1,3,30),np.float32);initial=np.zeros((1,1,3,30),np.float32)
    initial[...,0,12]=1;initial[...,1,14]=1;initial[...,2,13]=1
    x[1:,1,0,1,15]=.003;x[1:,1,0,2,15]=.0005
    pred=x[1:].copy();pred[:,1,0,0,15]=.002
    b=dict(prefix_x=initial,prefix_mask=np.ones((1,1,3)),target_alive=np.ones((21,2,1,3)),target_x=x)
    total={};accumulate(total,pred,b);r=finalize(total)
    assert r['H20/icv/distance_m/exact_zero']['contexts']==1
    assert r['H20/icv/distance_m/exact_zero']['squared_error']>.03999
    assert r['H20/icv/distance_m/small_nonzero']['contexts']==1
    assert r['H20/hdv/distance_m/over_point1']['contexts']==1
    assert r['H20/hdv/distance_m/over_point1']['squared_error']==0
    assert sum(v['contexts'] for k,v in r.items() if k.startswith('H20/') and '/distance_m/' in k)==3
