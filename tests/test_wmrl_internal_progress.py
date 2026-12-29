import numpy as np
from scripts.wmrl_audit_internal_progress import recover_progress


def test_progress_is_causal_and_slot_identity_equivariant():
    x=np.zeros((6,2,30));x[...,16]=10/14;x[:2,:,15]=np.array([[.05,.06],[.01,.02]])
    x[2:,:,18]=1;mask=np.ones((6,2),bool);vid=np.tile([10,20],(6,1))
    full,known=recover_progress(x,mask,vid);prefix,_=recover_progress(x[:4],mask[:4],vid[:4])
    np.testing.assert_array_equal(full[:4],prefix);assert known.all()
    np.testing.assert_allclose(full[2],[3,2]);np.testing.assert_allclose(full[3],[7,6])
    x[3:]=x[3:,::-1];vid[3:]=vid[3:,::-1]+0
    switched,_=recover_progress(x,mask,vid)
    np.testing.assert_array_equal(switched[3:],full[3:,::-1])
    renamed,_=recover_progress(x,mask,vid*7+1);np.testing.assert_array_equal(renamed,switched)


def test_first_inside_and_gaps_remain_explicitly_unknown():
    x=np.zeros((4,1,30));x[...,18]=1;mask=np.ones((4,1),bool);vid=np.ones((4,1),int)
    _,known=recover_progress(x,mask,vid);assert not known.any()
    x[0,0,18]=0;mask[1]=False
    _,known=recover_progress(x,mask,vid);assert known[0,0] and not known[2:].any()
