import numpy as np
from src.wmrl import graph as G,local_exposure_diagnostic as L
from src.wmrl.obs import RL_FEATURES


def fixture():
    graph=G.geometry_contract();a,b=np.argwhere(graph['lane_conflict']>0)[0]
    raw=np.zeros((4,3,30),np.float32);mask=np.ones((4,3),np.float32)
    lane=np.tile([a,b,a],(4,1));vid=np.tile([11,21,31],(4,1))
    for i,l in enumerate(lane[0]):raw[:,i,graph['lane_movements'][l]]=1
    raw[:,:,15]=[.5,.5,.7];raw[:,:,16]=.6;raw[:,1,RL_FEATURES.index('is_icv')]=1;raw[:,1,28]=.7
    raw[:,[0,2],14]=1;ctrl=np.zeros_like(mask);ctrl[:,1]=1
    return raw,mask,vid,ctrl,lane


def test_exposure_is_prefix_only_and_identity_equivariant():
    raw,mask,vid,ctrl,lane=fixture();full=L.trajectory(raw,mask,vid,ctrl,lane)
    assert full[0,0,0]>0 and full[3,0,12]>0
    np.testing.assert_array_equal(full[:2],L.trajectory(raw[:2],mask[:2],vid[:2],ctrl[:2],lane[:2]))
    np.testing.assert_array_equal(full,L.trajectory(raw,mask,vid+300,ctrl,lane))
    order=[2,0,1]
    np.testing.assert_allclose(full[:,order],L.trajectory(raw[:,order],mask[:,order],vid[:,order],ctrl[:,order],lane[:,order]),rtol=0,atol=1e-7)
    changed=raw.copy();changed[2:,:,16]=0
    np.testing.assert_array_equal(full[:2],L.trajectory(changed,mask,vid,ctrl,lane)[:2])


def test_no_control_or_missing_interval_cannot_create_exposure():
    raw,mask,vid,ctrl,lane=fixture()
    np.testing.assert_array_equal(L.trajectory(raw,mask,vid,ctrl*0,lane),0)
    # A changed permission bit cannot turn a real HDV into a controlled ICV.
    raw[:,1,RL_FEATURES.index('is_icv')]=0;raw[:,1,14]=1
    np.testing.assert_array_equal(L.trajectory(raw,mask,vid,ctrl,lane),0)
    raw[:,1,14]=0;raw[:,1,RL_FEATURES.index('is_native_icv')]=1
    np.testing.assert_array_equal(L.trajectory(raw,mask,vid,ctrl,lane),0)
    raw,mask,vid,ctrl,lane=fixture();mask[1,0]=0;vid[1,0]=-1
    out=L.trajectory(raw,mask,vid,ctrl,lane)
    np.testing.assert_array_equal(out[2,0,12:24],0)
    np.testing.assert_allclose(out[3,0,12:24],out[3,0,:12]*.04,atol=1e-7)
