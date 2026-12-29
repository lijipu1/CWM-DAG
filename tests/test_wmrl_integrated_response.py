import numpy as np
from scripts.wmrl_audit_integrated_response import integrated_distance,aggregate


def test_cumulative_motion_effect_uses_initial_distance_and_clips_at_stopline():
    x=np.zeros((21,2,2,30),np.float64)
    x[0,...,15]=[.5,.001]
    x[1:,0,:,16]=10/14;x[1:,1,:,16]=11/14
    distance=integrated_distance(x)
    np.testing.assert_allclose(distance[:5,:,0],50-.4*np.arange(1,6)[:,None]*[10,11])
    np.testing.assert_array_equal(distance[:,:,1],0)
    x[1:,...,15]=distance/100
    row=dict(target_x=x,target_alive=np.ones((21,2,2)),prefix_mask=np.ones((1,2)),metadata={'seed':1001})
    report=aggregate([row])
    assert report['horizons']['5']['zero_effect_mse_m2']>0
    assert report['horizons']['5']['reconstructed_effect_mse_m2']<1e-20
    # Departed entities remain excluded from the explicitly conditional metric.
    row['target_alive'][5,1,0]=0
    assert aggregate([row])['horizons']['5']['contexts']==1
