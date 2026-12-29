import numpy as np
from scripts.wmrl_audit_observed_exit_support import measure


def test_slot_reordering_not_departure_and_final_record_is_censored():
    raw=np.zeros((3,3,30));raw[...,16]=.5;raw[...,18]=1
    vid=np.array([[1,2,3],[3,1,-1],[3,-1,-1]])
    mask=vid>=0;lane=np.zeros((3,3),int)
    pos=np.array([[10.,35.,20.],[22.,12.,0.],[24.,0.,0.]])
    out=measure(raw,mask,vid,lane,pos,np.ones_like(mask),[30.],6.5)
    assert out['departures']==2
    assert out['physically_impossible_departures']==1
    assert out['unknown_departures']==0
    assert out['right_censored_entities']==1
    assert out['contexts']==5


def test_short_outgoing_edge_is_a_valid_observation_exit():
    raw=np.zeros((2,1,30));raw[...,16]=13.89/14;raw[...,18]=1
    mask=np.array([[True],[False]]);vid=np.array([[4],[-1]])
    args=(raw,mask,vid,np.zeros_like(vid),np.array([[30.1],[0.]]),mask,[30.],6.5)
    assert measure(*args)['physically_impossible_departures']==1
    assert measure(*args,outgoing_lengths=[5.61])['physically_impossible_departures']==0
