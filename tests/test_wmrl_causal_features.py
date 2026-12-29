import numpy as np
import pytest
from src.wmrl import causal_features as C


def trajectory():
    x=np.zeros((6,3,30),np.float32);m=np.zeros((6,3),bool)
    ids=np.full((6,3),-1,np.int32);ctrl=np.zeros((6,3),np.float32)
    x[:,:2,0]=1;x[:,0,12]=1;x[:,1,14]=1;x[:,:2,16]=6.945/14
    x[:,:2,15]=.6-np.arange(6)[:,None]*.02778
    m[:,:2]=True;ids[:,0]=10;ids[:,1]=27;ctrl[:,0]=1
    x[:,0,28]=np.arange(6)*.1
    return x,m,ids,ctrl


def test_prefix_features_are_causal_and_not_slot_or_id_values():
    x,m,ids,c=trajectory();prefix=C.terminal_prefix_features(x[:3],m[:3],ids[:3],c[:3],.4)
    # End this entity at t=2; arbitrary later traffic cannot rewrite its prefix.
    x2=x.copy();m2=m.copy();ids2=ids.copy();c2=c.copy()
    m2[3:,0]=False;ids2[3:,0]=-1;c2[3:,0]=0;x2[3:]=7
    full=C.terminal_prefix_features(x2,m2,ids2,c2,.4)
    for name in ('current','history'):np.testing.assert_allclose(prefix[name][0],full[name][0])
    np.testing.assert_allclose(prefix['history'][0,90:93],[.08,.08,.04],atol=1e-7)
    rng=np.random.default_rng(4)
    for t in range(6):
        order=rng.permutation(3);x[t]=x[t,order];m[t]=m[t,order];ids[t]=ids[t,order];c[t]=c[t,order]
    permuted=C.terminal_prefix_features(x,m,ids,c,.4)
    a,b,d,e=trajectory();reference=C.terminal_prefix_features(a,b,d,e,.4)
    for name in ('current','history'):np.testing.assert_allclose(permuted[name],reference[name],atol=1e-7)
    renamed=np.where(ids==10,800,np.where(ids==27,500,-1))
    other=C.terminal_prefix_features(x,m,renamed,c,.4)
    for name in ('current','history'):np.testing.assert_allclose(other[name][::-1],reference[name],atol=1e-7)


def test_same_current_frame_retains_different_observed_cost_history():
    x,m,ids,c=trajectory();other=x.copy();other[1:4,1,16]=0
    a=C.terminal_prefix_features(x,m,ids,c,.4);b=C.terminal_prefix_features(other,m,ids,c,.4)
    np.testing.assert_array_equal(a['current'],b['current'])
    assert b['history'][1,92]>a['history'][1,92]
    assert b['history'][1,93]>a['history'][1,93]


@pytest.mark.parametrize('rich',[False,True])
def test_online_ledger_matches_full_prefix_with_slot_changes_and_observation_gaps(rich):
    x,m,ids,c=trajectory();m[2,1]=False;ids[2,1]=-1;c[2,1]=0
    x[3:]=x[3:,::-1];m[3:]=m[3:,::-1];ids[3:]=ids[3:,::-1];c[3:]=c[3:,::-1]
    extract=C.rich_trajectory_prefix_features if rich else C.trajectory_prefix_features
    f=extract(x,m,ids,c,.4)
    tracker=C.PrefixTracker(.4,rich=rich);online=np.stack([tracker.update(a,b,d,e) for a,b,d,e in zip(x,m,ids,c)])
    np.testing.assert_allclose(online[f['frame'],f['slot']],f['history'],atol=1e-7)
    e=dict(x=x,mask=m,vid=ids,ctrl=c,interval_s=.4)
    np.testing.assert_allclose(C.replay_window(e,2,3,rich=rich),online[2:5],atol=1e-7)


@pytest.mark.parametrize('rich',[False,True])
def test_imagined_ledger_update_matches_observed_continuous_prefix(rich):
    x,m,ids,c=trajectory();h=C.initialize(x[0],m[0],c[0],rich=rich)
    for t in range(1,len(x)):h=C.advance(h,x[t],m[t],c[t],.4)
    f=C.rich_trajectory_prefix_features(x,m,ids,c,.4) if rich else C.trajectory_prefix_features(x,m,ids,c,.4)
    ends=np.r_[np.flatnonzero(np.diff(f['ids'])),len(f['ids'])-1]
    np.testing.assert_allclose(h[f['slot'][ends]],f['history'][ends],atol=1e-7)


def test_rich_prefix_retains_dispersed_neighbor_queue_without_future_leakage():
    x,m,ids,c=trajectory();x[:,:2,16]=1
    queued=x.copy();queued[1:4,1,16]=0
    a=C.rich_trajectory_prefix_features(x,m,ids,c,.4);b=C.rich_trajectory_prefix_features(queued,m,ids,c,.4)
    end=np.flatnonzero((a['ids']==10)&(a['frame']==5))[0]
    np.testing.assert_array_equal(a['current'][end],b['current'][end])
    np.testing.assert_array_equal(a['history'][end,:103],b['history'][end,:103])
    assert np.linalg.norm(a['history'][end,103:]-b['history'][end,103:])>0
    prefix=C.rich_trajectory_prefix_features(queued[:3],m[:3],ids[:3],c[:3],.4)
    for row,(vid,t) in enumerate(zip(prefix['ids'],prefix['frame'])):
        other=np.flatnonzero((b['ids']==vid)&(b['frame']==t))[0]
        np.testing.assert_allclose(prefix['history'][row],b['history'][other],atol=1e-7)


def test_signed_exposure_distinguishes_rush_from_yield_for_hdv():
    x,m,ids,c=trajectory();x[:,0,28]=.4;x[:,0,29]=.2
    other=x.copy();other[:4,0,28:30]*=-1
    a=C.rich_trajectory_prefix_features(x,m,ids,c,.4);b=C.rich_trajectory_prefix_features(other,m,ids,c,.4)
    index=np.flatnonzero((a['ids']==27)&(a['frame']==5))[0]
    np.testing.assert_array_equal(a['history'][index],b['history'][index])
    a=C.signed_trajectory_prefix_features(x,m,ids,c,.4);b=C.signed_trajectory_prefix_features(other,m,ids,c,.4)
    assert np.linalg.norm(a['history'][index]-b['history'][index])>0
    before=C.signed_trajectory_prefix_features(x[:3],m[:3],ids[:3],c[:3],.4)
    for row,(vid,t) in enumerate(zip(before['ids'],before['frame'])):
        ref=np.flatnonzero((a['ids']==vid)&(a['frame']==t))[0]
        np.testing.assert_allclose(before['history'][row],a['history'][ref],atol=1e-7)


def test_signed_history_matches_online_and_imagined_prefix():
    x,m,ids,c=trajectory();x[:,0,29]=np.linspace(-.2,.2,len(x))
    f=C.signed_trajectory_prefix_features(x,m,ids,c,.4)
    tracker=C.PrefixTracker(.4,signed=True)
    online=np.stack([tracker.update(a,b,d,e) for a,b,d,e in zip(x,m,ids,c)])
    np.testing.assert_allclose(online[f['frame'],f['slot']],f['history'],atol=1e-7)
    h=C.initialize(x[0],m[0],c[0],signed=True)
    for t in range(1,len(x)):h=C.advance(h,x[t],m[t],c[t],.4)
    np.testing.assert_allclose(h,online[-1],atol=1e-7)
    e=dict(x=x,mask=m,vid=ids,ctrl=c,interval_s=.4)
    np.testing.assert_allclose(C.replay_window(e,2,3,signed=True),online[2:5],atol=1e-7)
