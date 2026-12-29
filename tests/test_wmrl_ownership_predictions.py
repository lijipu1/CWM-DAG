import numpy as np
from scripts.wmrl_audit_ownership_predictions import accumulate


def test_attribution_uses_observed_origin_and_keeps_wrong_departure_error():
    x=np.zeros((21,2,1,2,30));x[...,0,13]=1;x[...,1,12]=1
    b=dict(prefix_x=x[:1,0],prefix_mask=np.ones((1,1,2)),target_x=x,target_alive=np.ones((21,2,1,2)))
    prediction=x[1:].copy();prediction[...,0,12:14]=[.7,.3];prediction[...,1,:]=0
    totals={};accumulate(totals,prediction,b,np.ones(30))
    n=totals['H20/observed_native'];all_=totals['H20/all_icv'];m=totals['H20/observed_managed']
    assert n['contexts']==2 and n['predicted_managed_over_half']==2 and n['truth_native_to_managed']==0
    assert all_['contexts']==n['contexts']+m['contexts']==4
    assert m['state_sse'][12]==2
    np.testing.assert_allclose(all_['state_sse'],n['state_sse']+m['state_sse'])
