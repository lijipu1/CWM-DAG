import numpy as np
from scripts.wmrl_audit_phase_reversals import accumulate


def test_count_requires_continuous_prediction_but_preserves_wrong_departure_error():
    # Two branches, three entities: persistent HDV reverses, ICV departs,
    # another ICV has P(alive) < .5 cumulatively but every transition survives.
    first=np.zeros((1,3,30));first[...,18]=1;first[...,0]=1
    first[0,0,14]=1;first[0,1:,12]=1
    raw=np.broadcast_to(first,(3,2,1,3,30)).copy()
    raw[1:,...,0,18]=0;raw[1:,...,2,18]=0
    raw[2:,...,1,:]=0
    step=np.full((3,2,1,3),np.log(.6));step[1:,...,1]=np.log(.4)
    truth=np.broadcast_to(first,(4,2,1,3,30)).copy();truth[...,16]=1
    b=dict(prefix_mask=np.ones((1,1,3)),prefix_x=first[None],
           target_x=truth,target_alive=np.ones((4,2,1,3)))
    totals=accumulate({},dict(raw=raw,log_alive=np.cumsum(step,axis=0)),b,np.ones(30))
    assert totals['all']['reversal_events']==4
    assert totals['all']['entities_with_reversal']==4
    assert totals['all']['observed_reversal_events']==0
    assert totals['all']['wrong_departure_contexts']==4
    assert totals['all']['true_live_contexts']==18
    assert totals['all']['motion_sse'][1]==18
    assert totals['all']['after_reversal_motion_sse'][1]==8
    for key in totals['all']:
        np.testing.assert_array_equal(totals['all'][key],totals['icv'][key]+totals['hdv'][key])
