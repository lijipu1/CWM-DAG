import numpy as np
from scripts.wmrl_audit_reachable_departures import summarize


def test_departure_audit_keeps_missing_entities_capacity_and_episode_censoring():
    ids=np.array([[7,8],[8,7],[8,-1]]);mask=(ids>=0).astype(float);x=np.zeros((3,2,30),np.float16)
    x[...,15]=1.;x[1,1,18]=1;x[1,1,15]=0
    r=summarize(x,mask,ids)
    assert r['departures']==1 and r['unreachable_departures']==0 and r['end_censored']==1
    assert r['full_capacity_frames']==2 and r['max_observed_population']==2
    x[1,1,18]=0;x[1,1,15]=1
    r=summarize(x,mask,ids)
    assert r['unreachable_departures']==1 and r['max_departure_distance_m']==100
