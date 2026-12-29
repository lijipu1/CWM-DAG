import numpy as np
from scripts.wmrl_audit_response_features import accumulate,finalize


def test_feature_attribution_conserves_roles_and_keeps_wrongly_missing_predictions():
    truth=np.ones((21,2,1,3,30));pred=np.zeros((20,2,1,3,30))
    raw=np.zeros((1,1,3,30));raw[0,0,0,12]=1;raw[0,0,1:,14]=1
    alive=np.ones((21,2,1,3));alive[1:,1,0,2]=0
    b=dict(target_x=truth,target_alive=alive,prefix_x=raw,prefix_mask=np.ones((1,1,3)))
    totals={};accumulate(totals,pred,b,np.ones(30));out=finalize(totals)
    assert out['all20/all']['contexts']==100 and out['all20/all']['paired_contexts']==40
    for name in ('state_sse','effect_sse','zero_effect_sse','common_mode_sse','differential_sse','paired_state_sse'):
        np.testing.assert_array_equal(totals['all20/all'][name],totals['all20/icv'][name]+totals['all20/hdv'][name])
    np.testing.assert_array_equal(out['all20/all']['state_mse'],1)
    np.testing.assert_array_equal(out['all20/all']['effect_mse'],0)


def test_common_motion_bias_is_scored_on_the_same_paired_live_population():
    truth=np.zeros((21,2,1,2,30));pred=np.zeros((20,2,1,2,30))
    pred[:,0,0,0,16]=2;pred[:,1,0,0,16]=4
    pred[:,:,0,1,16]=1000
    raw=np.zeros((1,1,2,30));raw[...,12]=1
    alive=np.ones((21,2,1,2));alive[1:,1,0,1]=0
    b=dict(target_x=truth,target_alive=alive,prefix_x=raw,prefix_mask=np.ones((1,1,2)))
    totals={};accumulate(totals,pred,b,np.ones(30));out=finalize(totals)['all20/all']
    assert out['paired_contexts']==20 and out['contexts']==60
    assert out['common_mode_mse'][16]==9
    assert out['differential_mse'][16]==1
    assert out['paired_state_mse'][16]==10
    assert out['effect_mse'][16]==4
    assert out['state_mse'][16]>10000
