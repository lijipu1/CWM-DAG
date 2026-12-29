"""Training can recover a clipped residual without weakening any motion bound."""
import numpy as np


def test_saturated_distance_recovers_while_runtime_forward_stays_exact():
    import jax,jax.numpy as jnp
    from src.wmrl import rssm as M,rssm_training as T
    p=jax.tree.map(jnp.asarray,M.init(9971));p['delta1_w']=jnp.zeros_like(p['delta1_w']);p['delta1_b']=jnp.zeros_like(p['delta1_b'])
    raw=jnp.zeros((1,1,M.F)).at[...,0].set(1).at[...,12].set(1).at[...,15].set(1).at[...,16].set(.7)
    state=(jnp.zeros((1,1,M.H)),jnp.zeros((1,1,M.Z)));mask=jnp.ones((1,1))
    def prediction(bias,training,recovery):
        params=dict(p,delta1_b=p['delta1_b'].at[15].set(bias))
        return T.predicted_frame(params,state,raw,mask,jnp.zeros(M.F),jnp.ones(M.F),training=training,motion_recovery=recovery)[0]
    for bias in (-1000.,-.1,0.,.1,1000.):
        old=prediction(bias,True,False);new=prediction(bias,True,True)
        np.testing.assert_array_equal(new,old)
        np.testing.assert_array_equal(prediction(bias,False,True),prediction(bias,False,False))
        assert float(new[0,0,15])>=float(raw[0,0,15]-(raw[0,0,16]*14+3*.4)*.4/100)
        assert float(new[0,0,15])<=1.
    loss=lambda bias,training,recovery:(prediction(bias,training,recovery)[0,0,15]-.97)**2
    oldgrad=jax.grad(lambda v:loss(v,True,False))(-.1)
    newgrad=jax.grad(lambda v:loss(v,True,True))(-.1)
    runtimegrad=jax.grad(lambda v:loss(v,False,True))(-.1)
    assert float(oldgrad)==0 and float(runtimegrad)==0 and float(newgrad)<0
    initial=float(loss(-.1,True,True));value=jnp.asarray(-.1)
    update=jax.jit(lambda v:v-jax.grad(lambda x:loss(x,True,True))(v))
    for _ in range(30):value=update(value)
    assert float(loss(value,False,False))<initial*.01
