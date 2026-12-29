import numpy as np
import pytest
from scripts.wmrl_audit_plan_conditions import accumulate


def test_plan_output_attribution_uses_own_flags_and_retains_false_departures():
    truth=np.zeros((21,2,1,1,30));pred=np.zeros((20,2,1,1,30));pred[...,20]=2;pred[...,21]=.25
    b=dict(target_x=truth,target_alive=np.ones((21,2,1,1)),prefix_mask=np.ones((1,1,1)))
    out={};accumulate(out,pred,b,np.ones(30));row=out['plan_delay/actual_absent']
    np.testing.assert_allclose(row,[40,160,10,0,2.5,40])
    # An illegal real label must fail instead of suggesting a model repair.
    b['target_x'][1,0,0,0,20]=1
    with pytest.raises(ValueError,match='contract violated'):accumulate({},pred,b,np.ones(30))
