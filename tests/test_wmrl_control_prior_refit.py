import numpy as np
from scripts.wmrl_refit_control_prior import flatten_pairs


def test_mean_sample_branch_entity_alignment_survives_flattening():
    y=np.arange(2*3*4).reshape(2,3,4)
    x=np.stack([y[...,None],(100+y)[...,None]])
    v=np.ones_like(y);v[:,1,2]=0
    features,target,valid=flatten_pairs(x,y,v)
    assert features.shape==(22,2,1) and target.shape==valid.shape==(22,2)
    np.testing.assert_array_equal(features[:11,:,0],target[:11])
    np.testing.assert_array_equal(features[11:,:,0]-100,target[11:])
    np.testing.assert_array_equal(target[:11],target[11:])


def test_normalized_linear_control_projection_preserves_raw_logits():
    rng=np.random.default_rng(518)
    x=rng.normal(size=(50,7));w=rng.normal(size=7);b=.4
    mean=x.mean(0);scale=np.maximum(x.std(0),.1)
    nw=w*scale;nb=b+mean@w
    np.testing.assert_allclose((x-mean)/scale@nw+nb,x@w+b,atol=1e-12)
    np.testing.assert_allclose(nw/scale,w,atol=1e-12)
    np.testing.assert_allclose(nb-mean@(nw/scale),b,atol=1e-12)
