import numpy as np
from src.wmrl.path_progress import identity_add


def test_zero_adapter_preserves_primal_without_erasing_its_exact_gradient():
    import jax
    import jax.numpy as jnp
    x=jnp.asarray([1.25,-3.,0.],jnp.float32);d=jnp.zeros_like(x)
    np.testing.assert_array_equal(identity_add(np.asarray(x),np.asarray(d)),x)
    f=jax.jit(lambda a,b:identity_add(a,b,jnp))
    np.testing.assert_array_equal(f(x,d),x)
    for delta in (d,jnp.asarray([.4,-.2,1.])):
        np.testing.assert_array_equal(f(x,delta),x+delta)
        for argument in (0,1):
            np.testing.assert_array_equal(jax.jacfwd(f,argument)(x,delta),np.eye(3))
            np.testing.assert_array_equal(jax.grad(lambda a,b:f(a,b).sum(),argument)(x,delta),np.ones(3))
