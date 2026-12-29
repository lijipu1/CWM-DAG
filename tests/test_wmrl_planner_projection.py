import numpy as np
from scripts.wmrl_planner_projection import project


def test_planner_projection_pools_all_heads_instead_of_erasing_unmatched_values():
    x=np.zeros((1,30));x[:,12]=.2;x[:,13]=.8;x[:,23]=.8
    x[:,26]=1;x[:,20]=3;x[:,25]=3
    y=project(x,np.ones(30),np.ones(1))
    np.testing.assert_allclose(y[0,[21,26,20,25]],[.95,.95,2.85,2.85])
    np.testing.assert_allclose(y[0,[12,13,23]],[.4,.6,.4])


def test_projection_preserves_hdv_clock_and_decreases_error_to_feasible_states():
    rng=np.random.default_rng(842);x=rng.uniform(0,1,(1000,30));truth=rng.uniform(0,1,(1000,30));scale=rng.uniform(.1,1,30)
    for z in (x,truth):
        z[:,13]=1-z[:,12];z[:,20]*=3;z[:,25]=6*z[:,25]-3
        z[:500,12:14]=0;z[:500,14]=1;z[500:,14]=0
    truth[:,26]*=truth[:,21];truth[:,20]*=truth[:,21];truth[:,25]*=truth[:,26];truth[:,23]*=truth[:,12]
    truth[:500,20:27]=0
    identity=np.r_[np.zeros(500),np.ones(500)]
    y=project(x,scale,identity)
    assert np.all(y[:,26]<=y[:,21]+1e-12)
    assert np.all(y[:,20]<=3*y[:,21]+1e-12) and np.all(abs(y[:,25])<=3*y[:,26]+1e-12)
    assert np.all(y[:,23]<=y[:,12]+1e-12)
    np.testing.assert_array_equal(y[:500,20:27],0)
    np.testing.assert_array_equal(y[:,27:],x[:,27:])
    assert np.all((((y-truth)/scale)**2).sum(-1)<=(((x-truth)/scale)**2).sum(-1)+1e-10)
    np.testing.assert_allclose(project(y,scale,identity),y,atol=1e-12)


def test_projection_jit_keeps_gradients_for_all_pooled_heads():
    import jax,jax.numpy as jnp
    x=jnp.zeros((1,30)).at[:,12].set(1).at[:,26].set(.9).at[:,20].set(2.7).at[:,25].set(2.7)
    g=jax.jit(jax.grad(lambda v:project(v,jnp.ones(30),jnp.ones(1),jnp)[...,20].sum()))(x)
    assert np.isfinite(g).all() and np.all(np.asarray(g)[0,[20,21,25,26]]>0)


def test_float32_identity_rounding_is_projected_jointly_and_departures_stay_absent():
    rng=np.random.default_rng(105);x=rng.uniform(0,1,(10000,30)).astype(np.float32)
    x[:,13]=1-x[:,12];x[:,14]=0;x[:,20]*=3;x[:,25]*=3;x=x.astype(np.float64)
    # These sums straddle 1 after conversion. They are not soft identities.
    assert np.any(x[:,12]+x[:,13]<1) and np.any(x[:,12]+x[:,13]>1)
    truth=x.copy();truth[:,12]=1;truth[:,13]=0;truth[:,21]=1;truth[:,26]=1;truth[:,23]=1
    scale=rng.uniform(.1,1,30);y=project(x,scale,np.ones(len(x)))
    before=(((x-truth)/scale)**2).sum(-1);after=(((y-truth)/scale)**2).sum(-1)
    assert np.all(after<=before+1e-10)
    x[::2]=0;present=np.arange(len(x))%2==1
    y=project(x,scale,np.ones(len(x)),present=present)
    np.testing.assert_array_equal(y[~present],x[~present])
