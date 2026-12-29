"""Outgoing control labels must follow entities and never become model inputs."""
import numpy as np
from src.wmrl import rssm as M


def batch():
    import jax.numpy as jnp
    raw=np.zeros((2,1,4,M.F),np.float32);raw[...,0]=1;raw[...,12]=1;raw[...,15]=.5;raw[...,16]=.5
    # Entity 11 leaves; slot1 is reused by new entity99. Entity12 changes slots.
    return dict(x=jnp.asarray(raw),mask=jnp.ones((2,1,4)),
        ctrl=jnp.array([[[1.,1.,0.,1.]],[[1.,1.,0.,0.]]]),
        vid=jnp.array([[[10,11,12,13]],[[12,99,10,13]]]),
        lane=jnp.zeros((2,1,4),dtype=jnp.int32),action=jnp.zeros((2,1,4,3)))


def test_prior_control_alignment_departure_and_future_nonleak():
    import jax,jax.numpy as jnp
    from src.wmrl import rssm_training as T
    b=batch();p=jax.tree.map(jnp.asarray,M.init(9301))
    state=(jnp.ones((2,1,4,M.H))*.1,jnp.ones((2,1,4,M.Z))*.2)
    logits,target,valid=T.prior_control_predictions(p,state,b)
    np.testing.assert_array_equal(target,[[[0,0,1,0]]])
    np.testing.assert_array_equal(valid,[[[1,0,1,1]]])
    changed=dict(b,x=b['x'].at[1].set(100),ctrl=b['ctrl'].at[1].set(0),
                 lane=b['lane'].at[1].set(8),action=b['action'].at[1].set(1))
    changed_state=(state[0].at[1].set(100),state[1].at[1].set(100))
    other=T.prior_control_predictions(p,changed_state,changed)[0]
    np.testing.assert_array_equal(logits,other)
    hdv=dict(b,x=b['x'].at[0,0,2,12].set(0).at[0,0,2,14].set(1))
    assert float(T.prior_control_predictions(p,state,hdv)[2][0,0,2])==0


def test_prior_control_trains_prior_and_control_and_honors_selection():
    import jax,jax.numpy as jnp
    from src.wmrl import rssm_training as T
    b=batch();b['action']=b['action'].at[0,0,0].set(jnp.array([.5,-.5,-1.]))
    p=jax.tree.map(jnp.asarray,M.init(9302))
    state=(jnp.ones((2,1,4,M.H))*.1,jnp.ones((2,1,4,M.Z))*.2)
    loss=lambda p:T.prior_control_loss(p,state,b,jnp.ones((2,1)),jax.random.key(9303))[0]
    value,grad=jax.jit(jax.value_and_grad(loss))(p)
    assert np.isfinite(value)
    for name in ('ctrl_w','prior1_w','action_w','candidate_w'):
        assert np.linalg.norm(grad[name])>0,name
    zero,metrics=T.prior_control_loss(p,state,b,jnp.zeros((2,1)),jax.random.key(9303))
    assert float(zero)==0 and all(float(v)==0 for v in metrics.values())
