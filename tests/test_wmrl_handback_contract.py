import numpy as np
from scripts.wmrl_audit_handback_contract import summarize


def test_ownership_persistence_tracks_entities_across_slots_and_observation_gaps():
    x=np.zeros((4,2,30),np.float32);ids=np.array([[7,8],[8,7],[8,-1],[7,8]])
    mask=(ids>=0).astype(float)
    x[...,12]=(ids==8);x[...,13]=(ids==7)
    r=summarize(x,mask,ids)
    assert r['observed_pairs']==5 and r['continuous_pairs']==4
    assert r['native_followups']==2 and r['native_to_managed']==0 and r['identity_changes']==0
    x[3,0,12:14]=[1,0]
    assert summarize(x,mask,ids)['native_to_managed']==1
