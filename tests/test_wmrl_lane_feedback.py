import numpy as np
from src.wmrl import rssm as M,action_response as R,graph as G
from scripts.wmrl_audit_lane_feedback import predictions
from tests.test_wmrl_action_response import small_batch


def test_offline_lane_feedback_baseline_keeps_actual_forecast_and_no_truth_inputs():
    import jax,jax.numpy as jnp
    p=jax.tree.map(jnp.asarray,M.with_lane_geometry(M.init(7751)))
    b=small_batch();b['prefix_canonical_lane']=np.ones(b['prefix_mask'].shape[:2],np.float32)
    # All initial tokens in the fixture are the same movement; lane identity
    # here only checks recurrence parity, never a traffic performance metric.
    b['prefix_lane'][:]=np.flatnonzero(G.geometry_contract()['lane_movements']==0)[0]
    b['future_lane_oracle']=np.broadcast_to(b['prefix_lane'][-1],(3,2,*b['prefix_lane'][-1].shape)).copy()
    b=jax.tree.map(jnp.asarray,b);key=jax.random.key(521)
    reference=jax.jit(lambda b:R.response_predictions(p,b,jnp.zeros(M.F),jnp.ones(M.F),key,2,True,exact_projection_gradients=True)['raw'])(b)
    fn=jax.jit(lambda b,feedback:predictions(p,b,jnp.zeros(M.F),jnp.ones(M.F),key,key,feedback,horizon=2),static_argnums=1)
    baseline=fn(b,False);oracle=fn(b,True)
    np.testing.assert_allclose(baseline,reference,atol=2e-6,rtol=2e-6)
    np.testing.assert_array_equal(baseline,oracle)
    changed=dict(b,future_lane_oracle=b['future_lane_oracle'].at[1:].set(1))
    np.testing.assert_array_equal(fn(changed,False),baseline)
