import numpy as np
import jax
import jax.numpy as jnp
from src.wmrl import rssm as M,rssm_training as T,action_response as R
from tests.test_wmrl_action_response import small_batch


def setup():
    p=jax.tree.map(jnp.asarray,M.init(9421))
    p=dict(p,delta1_b=p['delta1_b'].at[12].set(-10.),
           survival_w=jnp.zeros_like(p['survival_w']),survival_b=jnp.full_like(p['survival_b'],20.))
    b=jax.tree.map(jnp.asarray,small_batch())
    return p,dict(b,action=jnp.zeros((20,2,1,4,3))),jnp.zeros(M.F),jnp.ones(M.F)


def test_exact_twenty_step_gradient_matches_saturated_forward_and_keeps_local_recovery():
    p,b,mean,scale=setup();key=jax.random.key(9431)
    def predict(bias,exact):
        params=dict(p,delta1_b=p['delta1_b'].at[12].set(bias))
        return R.response_predictions(params,b,mean,scale,key,20,False,True,exact)
    exact=jax.jit(lambda bias:predict(bias,True))
    legacy=jax.jit(lambda bias:predict(bias,False))
    actual=exact(-10.);old=legacy(-10.)
    for k in actual:np.testing.assert_allclose(actual[k],old[k],atol=2e-6,rtol=2e-5)
    loss=lambda bias:exact(bias)['control_logit'][-1].sum()
    grad=float(jax.grad(loss)(-10.));finite=float((loss(-9.99)-loss(-10.01))/.02)
    assert abs(grad)<1e-8 and abs(finite)<1e-8
    surrogate=float(jax.grad(lambda bias:legacy(bias)['control_logit'][-1].sum())(-10.))
    assert abs(surrogate)>1e-6
    raw=b['prefix_x'][-1];mask=b['prefix_mask'][-1]
    state=(jnp.zeros((*mask.shape,M.H)),jnp.zeros((*mask.shape,M.Z)))
    def local(bias):
        params=dict(p,delta1_b=p['delta1_b'].at[12].set(bias))
        return T.predicted_frame(params,state,raw,mask,mean,scale,training=True,motion_recovery=True)[0][...,12].sum()
    assert abs(float(jax.grad(local)(-10.)))>1e-6


def test_factual_multistep_uses_exact_projection_when_requested():
    p,b,mean,scale=setup()
    replay={k.removeprefix('prefix_'):v for k,v in b.items() if k.startswith('prefix_')}
    replay['action']=jnp.zeros((4,1,4,3))
    states,_=T.posterior(p,replay,mean,scale,jax.random.key(9432))
    def value(bias,exact):
        params=dict(p,delta1_b=p['delta1_b'].at[12].set(bias))
        forecast=T.fixed_cohort_rollout(params,states,replay,mean,scale,0,3,training_survival=True,
            factorized_survival=True,motion_recovery=True,exact_projection_gradients=exact)
        return forecast[-1][0][...,12].sum()
    np.testing.assert_allclose(value(-10.,True),value(-10.,False),atol=1e-6)
    assert abs(float(jax.grad(lambda bias:value(bias,True))(-10.)))<1e-8
    assert abs(float(jax.grad(lambda bias:value(bias,False))(-10.)))>1e-6
