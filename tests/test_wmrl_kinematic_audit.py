import numpy as np
from scripts.wmrl_audit_kinematic_distance import accumulate


def test_conservative_travel_diagnostic_allows_braking_quantization_and_stop_line_clipping():
    before=np.zeros((4,30),np.float32);before[:,15]=1;before[:,16]=1
    after=before.copy();after[:,15]-=np.array([4.16,0,4.0,0])/100
    before[3,15]=.01;after[3,15]=0
    result=accumulate(before,after,np.ones(4))
    assert result['contexts']==3 and result['violations']==1 and result['near_zero_travel']==1
    assert abs(result['max_deficit_m']-3.96)<1e-5
    result=accumulate(before,after,np.array([1,0,1,1]))
    assert result['violations']==0
