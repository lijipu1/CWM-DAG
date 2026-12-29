import numpy as np


def test_population_error_partition_conserves_fields_and_uses_only_membership():
    import jax.numpy as jnp
    from src.wmrl.population_rollout import field
    from scripts.wmrl_audit_action_responses import population_partition
    raw=jnp.zeros((1,3,30)).at[...,0].set(1)
    raw=raw.at[0,0,12].set(1).at[0,1,14].set(1)
    raw=raw.at[0,:,15].set(jnp.array([.2,2.4,.1])).at[0,:,16].set(jnp.array([.5,.8,1.]))
    mask=jnp.array([[1.,1.,0.]])
    start,arrivals=population_partition(raw,mask,jnp.array([[7,42,-1]]),jnp.array([[7,-1,-1]]))
    np.testing.assert_allclose(start+arrivals,field(raw,mask))
    np.testing.assert_allclose(start.sum((0,1)),[1,.5])
    np.testing.assert_allclose(arrivals.sum((0,1)),[1,.8])
    renamed=population_partition(raw,mask,jnp.array([[832,1,-1]]),jnp.array([[832,-1,-1]]))
    np.testing.assert_array_equal(renamed[0],start)
    np.testing.assert_array_equal(renamed[1],arrivals)
