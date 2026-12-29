import numpy as np
from src.wmrl.action_response import absolute_motion_error
from src.wmrl.response_sampling import population_mean


def test_motion_supervision_detects_common_bias_invisible_to_paired_effect():
    truth=np.zeros((2,2,3,30),np.float32);truth[1,...,16]=.2
    prediction=truth.copy();prediction[...,16]+=.4;scale=np.ones(30,np.float32);scale[16]=.2
    np.testing.assert_allclose(prediction[1]-prediction[0],truth[1]-truth[0],atol=1e-7)
    np.testing.assert_allclose(absolute_motion_error(prediction,truth,scale,np),2.,rtol=1e-6)
    prediction[...,20]=1000
    np.testing.assert_allclose(absolute_motion_error(prediction,truth,scale,np),2.,rtol=1e-6)


def test_absolute_motion_uses_both_branches_and_original_population_weights():
    truth=np.zeros((2,2,3,30),np.float32);prediction=truth.copy();prediction[1,0,0,15]=2
    error=absolute_motion_error(prediction,truth,np.ones(30,np.float32),np)
    mask=np.ones((2,2,3),np.float32);importance=np.array([2,.5],np.float32)
    assert population_mean(error,mask,importance,6.,np)==1/3
    mask[1,0,0]=0
    assert population_mean(error,mask,importance,6.,np)==0


def test_jax_motion_gradient_is_finite_and_keeps_unrelated_fields_out_of_auxiliary():
    import jax
    import jax.numpy as jnp
    prediction=jnp.ones((2,1,2,30));truth=jnp.zeros_like(prediction);scale=jnp.ones(30)
    value,gradient=jax.jit(jax.value_and_grad(lambda x:jnp.sum(absolute_motion_error(x,truth,scale,jnp))))(prediction)
    assert float(value)==4.
    np.testing.assert_array_equal(np.asarray(gradient)[...,[15,16]],1.)
    np.testing.assert_array_equal(np.asarray(gradient)[...,list(range(15))+list(range(17,30))],0.)
