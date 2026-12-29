import numpy as np
import jax.numpy as jnp
from scripts.wmrl_response_projection import project_conflicts


def test_agreeing_tasks_preserve_original_scale_and_frozen_parameters():
    g={'p':jnp.array([[.001,0.],[10.,10.]]),'frozen':jnp.array([[1e9],[-1e9]])}
    d=project_conflicts(g,lambda k:k=='frozen')
    np.testing.assert_array_equal(d['p'],g['p'].sum(0))
    np.testing.assert_array_equal(d['frozen'],0)


def test_conflicts_have_nonnegative_directional_products_at_unequal_scales():
    rng=np.random.default_rng(12)
    for _ in range(30):
        g=rng.normal(size=(2,10)).astype(np.float32)*np.array([[.01],[100]],np.float32)
        d=np.asarray(project_conflicts({'p':jnp.asarray(g)},lambda _:False)['p'])
        assert np.all(g@d>=-2e-5*np.maximum(np.linalg.norm(g,axis=1)*np.linalg.norm(d),1))
    for g,expected in [([[0.,0.],[3.,4.]],[3.,4.]),([[1.,-2.],[-1.,2.]],[0.,0.])]:
        d=project_conflicts({'p':jnp.array(g)},lambda _:False)['p']
        np.testing.assert_allclose(d,expected,atol=1e-6)
