import numpy as np
import pytest

from src.wmrl import paired_timing as pair


def test_discounted_background_uses_next_reward_and_both_natural_terminals():
    factual = [0., -.02, -.04]
    neutral = [0., -.04, -.02, -.02]
    np.testing.assert_allclose(pair.paired_returns(factual,neutral,.5),[.75,-.5])
    np.testing.assert_allclose(pair.paired_returns(neutral,factual,.5),[-.75,.5,-1])
    np.testing.assert_array_equal(pair.paired_returns(factual,factual,.5),[0,0])
    with pytest.raises(ValueError):
        pair.paired_returns([.02,0],neutral,.5)


def test_actual_timing_score_ignores_other_channels_and_uncontrolled_slots():
    class Element:
        def logp(self, action):
            return -action**2
    raw = np.array([[.5,2.,-.25]])
    control = np.array([[True,False,True]])
    assert pair.timing_score(Element(),raw,control,np)[0] == -(.5**2+.25**2)
    old = pair.timing_score(Element(),raw,control,np)
    loss, ratio = pair.surrogate(Element(),raw,control,old,np.array([2.]),np.ones(1),np)
    assert loss == 0 and ratio == 1
    target, _ = pair.surrogate(Element(),raw,control,old+.4,np.array([2.]),np.zeros(1),np)
    assert target == 0


def test_state_sampling_keeps_labels_aligned_and_retires_fresh_term():
    size=9
    keys=np.arange(size,dtype=np.float32)
    data={pair.FEATURE:keys[:,None],pair.ACTION:np.zeros((size,2),np.float32),
          pair.CONTROL:np.tile([True,False],(size,1)),pair.SCORE:keys+1,pair.ADVANTAGE:keys-1}
    a=pair.TimingBatches(data,17,385)
    b=pair.TimingBatches(data,17,385)
    ordinary={'reward':np.ones((2,3),np.float32)}
    samples=[]
    for _ in range(pair.ACTIVE_UPDATES):
        x,y=a.attach(ordinary),b.attach(ordinary)
        assert x['reward'] is ordinary['reward'] and set(ordinary)=={'reward'}
        for k in pair.FIELDS:
            np.testing.assert_array_equal(x[k],y[k])
        assert x[pair.PRESENT].all()
        np.testing.assert_array_equal(x[pair.FEATURE][...,0]-1,x[pair.ADVANTAGE])
        samples.extend(x[pair.FEATURE][...,0].ravel())
    assert set(samples[:size])==set(keys)
    assert not a.attach(ordinary)[pair.PRESENT].any()
    data[pair.CONTROL][:]=False
    assert not pair.TimingBatches(data,17,385).attach(ordinary)[pair.PRESENT].any()
