import numpy as np
from scripts.wmrl_audit_factual_cumulative_motion import residuals


def test_twenty_step_integration_tracks_entities_across_slot_reordering_and_gaps():
    x=np.zeros((25,2,30));ids=np.tile([2,9],(25,1));mask=np.ones((25,2),bool)
    x[...,15]=2-np.arange(25)[:,None]*.04;x[...,16]=10/14
    x[1::2]=x[1::2,::-1];ids[1::2]=ids[1::2,::-1]
    complete=residuals(x,mask,ids)
    assert complete['eligible']==10 and len(complete['errors'])==10
    np.testing.assert_allclose(complete['errors'],0,atol=1e-10)
    mask[10,0]=False
    missing=residuals(x,mask,ids)
    assert missing['eligible']==10 and len(missing['errors'])==5
