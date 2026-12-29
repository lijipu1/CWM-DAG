import numpy as np
from scripts.wmrl_audit_arrival_accounting import true_arrivals


def test_birth_departure_accounting_keeps_real_lost_newborns_and_reappearance():
    frames=[]
    for ids in [['old'],['new','old'],['old'],['old','new','next']]:
        raw=np.zeros((len(ids),30));raw[:,0]=1;raw[:,12]=1
        frames.append(dict(ids=ids,x=raw.tolist()))
    result=true_arrivals(dict(policy_forecast_trace=frames))
    np.testing.assert_array_equal(result[:,0],[2,0,2])
    frames[-1]['ids']=['old','next'];frames[-1]['x']=frames[-1]['x'][:2]
    result=true_arrivals(dict(policy_forecast_trace=frames))
    np.testing.assert_array_equal(result[:,0],[2,1,1])
