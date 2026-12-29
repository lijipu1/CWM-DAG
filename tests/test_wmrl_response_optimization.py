import numpy as np
import jax
import jax.numpy as jnp
from src.wmrl.response_optimization import balance_gradients


def test_conflicting_unequal_gradients_keep_both_objectives_descending():
    gradients = {'backbone': jnp.array([[1., 0.], [-100., 100.]]),
                 'frozen': jnp.array([[1e6], [-2e6]])}
    direction, metrics = jax.jit(lambda g: balance_gradients(g, lambda k: k == 'frozen'))(gradients)
    # The unbalanced minimization update increases the first objective.
    assert float(gradients['backbone'][0] @ gradients['backbone'].sum(0)) < 0
    for task in gradients['backbone']:
        assert float(task @ direction['backbone']) > 0
    np.testing.assert_allclose(np.linalg.norm(direction['backbone']),
                               np.linalg.norm(gradients['backbone'].sum(0)), rtol=1e-6)
    np.testing.assert_array_equal(direction['frozen'], np.zeros(1))
    assert float(metrics['response_gradient_cosine']) < 0


def test_zero_task_preserves_the_other_task_and_opposition_is_finite():
    for values, expected in [([[0., 0.], [3., 4.]], [3., 4.]),
                             ([[0., 0.], [0., 0.]], [0., 0.]),
                             ([[1., -2.], [-1., 2.]], [0., 0.])]:
        result, metrics = balance_gradients({'p': jnp.array(values)}, lambda _: False)
        np.testing.assert_allclose(result['p'], expected, atol=1e-6)
        assert all(np.isfinite(v).all() for v in metrics.values())


def test_scalar_and_matrix_parameters_share_one_task_norm():
    gradients = {'bias': jnp.array([2., -1.]),
                 'matrix': jnp.array([[[1., 0.], [0., 1.]], [[0., 1.], [1., 0.]]])}
    result, metrics = balance_gradients(gradients, lambda _: False)
    np.testing.assert_allclose(metrics['control_gradient_norm'], np.sqrt(6), rtol=1e-6)
    np.testing.assert_allclose(metrics['remaining_gradient_norm'], np.sqrt(3), rtol=1e-6)
    for i in range(2):
        assert sum(float(jnp.sum(gradients[k][i]*result[k])) for k in gradients) > 0
