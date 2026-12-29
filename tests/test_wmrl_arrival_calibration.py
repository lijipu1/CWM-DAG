import numpy as np
import pytest
from scripts.wmrl_calibrate_arrival_responses import consistency,validate_pairs,poisson_nll


def test_poisson_consistency_is_symmetric_and_nonzero_targets_are_never_filtered():
    r=np.array([[[.01,.02],[.02,.01]]])
    assert consistency(r)>0 and consistency(r)==consistency(r[:,::-1])
    assert consistency(np.repeat(r[:,:1],2,axis=1))==0
    y=np.zeros((3,20,2,24));validate_pairs(y);y[2,17,1,4]=1
    with pytest.raises(ValueError,match='never drop'):validate_pairs(y)


def test_complete_arrival_network_keeps_every_layer_trainable():
    import jax,jax.numpy as jnp
    from src.wmrl import arrivals as A
    rng=np.random.default_rng(214);p={};n=144
    for i,m in enumerate((64,64,24)):
        p[f'w{i}']=jnp.asarray(rng.normal(0,.03,(n,m)).astype(np.float32));p[f'b{i}']=jnp.zeros(m);n=m
    norm=dict(mean=jnp.zeros(144),scale=jnp.ones(144));x=jnp.asarray(rng.normal(size=(2,3,2,144)).astype(np.float32))
    grad=jax.grad(lambda h:poisson_nll(A.rates({**h,**norm},x,jnp),jnp.zeros((2,3,2,24)),jnp)+10*consistency(A.rates({**h,**norm},x,jnp),jnp))(p)
    assert all(np.isfinite(v).all() and np.any(np.asarray(v)!=0) for v in grad.values())
