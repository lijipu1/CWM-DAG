import numpy as np
from scripts.wmrl_audit_recorded_clock import summarize


def test_recorded_clock_tracks_entities_not_slots_and_detects_resets():
    x=np.zeros((5,2,30),np.float16);x[:,:,27]=(np.arange(5)[:,None]*.4/60+.1).astype(np.float16)
    ids=np.tile([11,12],(5,1));mask=np.ones((5,2));x[3]=x[3,::-1];ids[3]=ids[3,::-1]
    r=summarize(x,mask,ids);assert r['contexts']==8 and r['beyond_float16_rounding']==0
    x[4,0,27]=0;r=summarize(x,mask,ids);assert r['reset_to_zero']==1 and r['beyond_float16_rounding']==1
