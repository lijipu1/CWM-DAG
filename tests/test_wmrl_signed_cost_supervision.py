import numpy as np


def test_signed_auxiliary_keeps_reward_and_uses_negative_hdv_labels():
    import jax
    import jax.numpy as jnp
    from scripts.wmrl_probe_signed_cost_supervision import objectives
    # Original HDV positive-part labels alias improved and unchanged vehicles.
    y=jnp.array([[0.,0.,0.],[0.,0.,0.],[-.2,.4,0.],[0.,0.,.5]])
    r=jnp.array([[0.,0.,1.],[0.,0.,1.],[1.,1.,0.],[0.,0.,1.]])
    z=jnp.zeros((4,4));amp=jnp.stack([z[:,0],jax.nn.sigmoid(z[:,1]),jax.nn.sigmoid(z[:,2])*jax.nn.softplus(z[:,3])],-1)
    args=(y,r,jnp.array([.6,0.,-.2,-.5]),jnp.ones(4),r.sum(0),1.,jnp.array([.04,.16,.25/3]),4)
    old,aux=objectives(z,amp,*args)
    changed=list(args);changed[2]=jnp.array([0.,0.,-.2,-.5])
    old_zero,aux_zero=objectives(z,amp,*changed)
    np.testing.assert_array_equal(old,old_zero)
    assert float(aux)>float(aux_zero)
    gradient=jax.grad(lambda zz:objectives(zz,amp,*args)[1])(z)
    assert float(gradient[0,0])<0 and float(gradient[3,0])>0
    np.testing.assert_array_equal(gradient[:,1:],0)
    assert float(gradient[2,0])==0
