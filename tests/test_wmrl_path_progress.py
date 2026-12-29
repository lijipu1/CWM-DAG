import numpy as np
from src.wmrl import path_progress as P
from scripts.wmrl_audit_internal_progress import recover_progress


def example():
    raw=np.zeros((8,3,30),np.float32);raw[...,16]=10/14
    raw[:2,:,15]=np.array([[.06,.07,.08],[.02,.03,.04]])
    raw[2:,:,18]=1;mask=np.ones((8,3),bool);vid=np.tile([7,2,90],(8,1))
    return raw,mask,vid


def test_matches_original_verified_observability_and_full_prefix_cache():
    raw,mask,vid=example();position,known=recover_progress(raw,mask,vid)
    result=P.trajectory(raw,mask,vid)
    np.testing.assert_array_equal(result[...,0],(position/100).astype(np.float32))
    np.testing.assert_array_equal(result[...,1],known)
    episode=dict(x=raw,mask=mask,vid=vid,interval_s=.4)
    np.testing.assert_array_equal(P.replay_window(episode,4,3),result[4:7])
    np.testing.assert_array_equal(P.trajectory(raw[:4],mask[:4],vid[:4]),result[:4])


def test_unknown_cannot_become_known_by_imagined_outside_flag_and_birth_is_explicit():
    raw,mask,_=example();unknown=P.initialize(raw[3],mask[3]);assert not unknown[...,1].any()
    future=P.advance(unknown,raw[0],mask[0]);assert not future[...,1].any()
    birth=P.initialize(raw[0],mask[0]);assert birth[...,1].all()
    assert not P.features(unknown,raw[3],mask[3]).any()


def test_internal_following_order_and_unknown_fallback():
    raw,mask,_=example();raw=raw[3];memory=np.array([[.10,1],[.20,1],[.30,0]],np.float32)
    order=P.following_order(memory,raw)
    assert order[0,1] and not order[1,0]
    assert not order[:,2].any() and not order[2].any()


def test_numpy_jax_forward_and_physical_derivatives():
    import jax,jax.numpy as jnp
    raw,mask,vid=example();memory=P.trajectory(raw,mask,vid)[3]
    fn=jax.jit(lambda m,x:P.advance(m,x,jnp.asarray(mask[4]),xp=jnp))
    np.testing.assert_allclose(np.asarray(fn(memory,raw[4])),P.advance(memory,raw[4],mask[4]),rtol=1e-6,atol=1e-7)
    gradient=jax.grad(lambda x:fn(jnp.asarray(memory),x)[...,0].sum())(jnp.asarray(raw[4]))
    np.testing.assert_allclose(gradient[:,16],.056,rtol=1e-6)
    np.testing.assert_allclose(gradient[:,17],-.0012,rtol=1e-6)
