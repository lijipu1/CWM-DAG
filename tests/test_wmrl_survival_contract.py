import numpy as np
from scripts.wmrl_audit_survival_contract import predictions
from src.wmrl import rssm as M,action_response as R
from tests.test_wmrl_action_response import small_batch


def test_survival_diagnostic_reproduces_training_transition_and_shared_randomness():
    import jax,jax.numpy as jnp
    p=M.init(9411);p['survival_w'][:]=0;p['survival_b'][:]=1
    p=jax.tree.map(jnp.asarray,p);b=jax.tree.map(jnp.asarray,small_batch());key=jax.random.key(3521)
    hard=jax.jit(lambda b:predictions(p,b,jnp.zeros(M.F),jnp.ones(M.F),key,horizon=2))(b)
    reference=jax.jit(lambda b:R.response_predictions(p,b,jnp.zeros(M.F),jnp.ones(M.F),key,2,True,exact_projection_gradients=True))(b)
    np.testing.assert_allclose(hard['pre_raw'],reference['raw'],rtol=2e-6,atol=2e-6)
    fn=jax.jit(lambda b:predictions(p,b,jnp.zeros(M.F),jnp.ones(M.F),key,sampled_survival=True,horizon=2))
    sampled=fn(b)
    for x in sampled.values():np.testing.assert_array_equal(x[:,0],x[:,1])
    other=fn(dict(b,target_x=b['target_x']+100,target_alive=b['target_alive']*0,target_ctrl=b['target_ctrl']*0))
    for k in sampled:np.testing.assert_array_equal(sampled[k],other[k])
