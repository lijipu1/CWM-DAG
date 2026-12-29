import numpy as np
import jax
import jax.numpy as jnp
import pytest
from scipy.stats import norm
from scipy.integrate import quad

from src.wmrl.obs import N_FEATURES, RL_FEATURES
from src.wmrl.visible_timing import (
    approach_masks, delayed_rush_contrast, eligible_observations, expected_positive_shift, mean_rush_cost)


def test_eligible_matches_each_visible_other_including_same_lane_and_hdv():
    rng = np.random.default_rng(411)
    shape = (4, 9, 16)
    graph = rng.integers(2, size=(7, 7)).astype(np.float32)
    active = rng.random(shape) < .6
    lane = np.where(active, rng.integers(7, size=shape), -1)
    obs = dict(mask=active, control=active & (rng.random(shape)<.6),
               tokens=np.zeros((*shape,N_FEATURES),np.float32), lane=lane,
               is_last=rng.random(shape[:-1])<.2)
    inside, committed = map(RL_FEATURES.index, ('inside','committed'))
    obs['tokens'][...,inside] = rng.random(shape)<.2
    obs['tokens'][...,committed] = rng.random(shape)<.3
    actual = eligible_observations(obs,graph)
    goal = np.zeros(shape,bool)
    for b,t,i in np.ndindex(shape):
        goal[b,t,i] = (obs['control'][b,t,i] and not obs['is_last'][b,t]
            and not obs['tokens'][b,t,i,inside] and not obs['tokens'][b,t,i,committed]
            and not any(active[b,t,j] and graph[lane[b,t,i],lane[b,t,j]] for j in range(shape[-1]) if j!=i))
    np.testing.assert_array_equal(actual,goal)


@pytest.mark.parametrize('mu,sigma',[(-.95,.1),(-.2,.5),(0.,.7),(.65,.35),(.95,.95)])
def test_expected_shift_matches_real_clipping_and_gradient(mu,sigma):
    expected=quad(lambda x:x*norm.pdf(x,mu,sigma),0.,1.)[0]+norm.sf(1.,mu,sigma)
    np.testing.assert_allclose(expected_positive_shift(jnp.float32(mu),jnp.float32(sigma)),expected,atol=1e-7)
    grad=jax.grad(expected_positive_shift,argnums=0)(jnp.float32(mu),jnp.float32(sigma))
    np.testing.assert_allclose(grad,norm.cdf(mu/sigma)-norm.cdf((mu-1.)/sigma),atol=2e-7)


def test_visible_hdv_counts_as_a_peer_but_has_no_timing_loss():
    tokens = np.zeros((2, 6, N_FEATURES), np.float32)
    tokens[:, 1, RL_FEATURES.index('is_hdv')] = 1
    tokens[:, 3, RL_FEATURES.index('committed')] = 1
    tokens[:, 4, RL_FEATURES.index('inside')] = 1
    obs = dict(tokens=tokens, mask=np.array([[1, 1, 1, 1, 1, 0]] * 2),
               control=np.array([[1, 0, 1, 1, 1, 0]] * 2),
               lane=np.array([[0, 1, 2, 0, 0, -1]] * 2), is_last=np.array([False, True]))
    graph = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 1]])
    clear, conflicting = approach_masks(obs, graph)
    np.testing.assert_array_equal(conflicting, [[1, 0, 0, 0, 0, 0], [0] * 6])
    np.testing.assert_array_equal(clear, [[0, 0, 1, 0, 0, 0], [0] * 6])
    np.testing.assert_array_equal(clear, eligible_observations(obs, graph))


def test_conflict_rush_cost_moves_only_negative_eligible_means_toward_zero():
    means = jnp.array([-.9, -.2, 0., .8, -.7])
    mask = jnp.array([True, True, True, True, False])
    value, grad = jax.value_and_grad(mean_rush_cost)(means, mask)
    np.testing.assert_allclose(value, (.9**2 + .2**2) / 4, atol=1e-7)
    np.testing.assert_allclose(grad, [-.45, -.1, 0, 0, 0], atol=1e-7)
    empty, no_grad = jax.value_and_grad(mean_rush_cost)(means, jnp.zeros_like(mask))
    assert float(empty) == 0
    np.testing.assert_array_equal(no_grad, 0.)


def paired_inputs():
    # Only slot zero has both observable plan states and a logged reference advance.
    tokens = np.zeros((1, 5, 2, N_FEATURES), np.float32)
    tokens[..., RL_FEATURES.index('planned')] = 1
    tokens[0, 0:2, :, RL_FEATURES.index('plan_delay')] = .05
    tokens[0, 2, :, RL_FEATURES.index('plan_delay')] = .025  # 0.25 s is on time.
    tokens[0, 3, :, RL_FEATURES.index('planned')] = 0
    tokens[0, 3, :, RL_FEATURES.index('plan_delay')] = .5
    obs = dict(tokens=tokens, is_first=np.array([[1, 1, 0, 0, 0]], bool))
    means = jnp.full((1, 5, 2), -.5)
    # prevact at 3 matches observation 2, at 4 matches observation 3.
    issued = jnp.array([[[-1., -1.], [-1., -1.], [1., 1.], [-.4, .5], [-.8, .4]]])
    return means, obs, jnp.ones(means.shape, bool), issued


def test_delayed_contrast_matches_logged_action_and_cancels_common_slot_bias():
    means, obs, eligible, issued = paired_inputs()
    fun = lambda x: delayed_rush_contrast(x, obs, eligible, issued)
    loss, targets, refs = fun(means)
    assert (int(targets), int(refs)) == (1, 2)
    np.testing.assert_allclose(loss, .6 ** 2, atol=1e-7)
    grad = jax.grad(lambda x: fun(x)[0])(means)
    np.testing.assert_allclose(grad[0, :, 0], [0., -1.2, .6, .6, 0.], atol=1e-7)
    np.testing.assert_array_equal(grad[0, :, 1], 0.)
    np.testing.assert_allclose(grad.sum((0, 1)), 0., atol=1e-7)
    positive_target = means.at[0, 1, 0].set(.1)
    assert jax.grad(lambda x: fun(x)[0])(positive_target)[0, 1, 0] == 0
    np.testing.assert_array_equal(jax.grad(lambda x: delayed_rush_contrast(means, obs, eligible, x)[0])(issued), 0.)


def test_delayed_contrast_requires_both_states_in_same_output_slot():
    means, obs, eligible, issued = paired_inputs()
    eligible = eligible.at[:, 1, 0].set(False)
    loss, targets, refs = delayed_rush_contrast(means, obs, eligible, issued)
    assert (float(loss), int(targets), int(refs)) == (0., 0, 0)
    np.testing.assert_array_equal(jax.grad(lambda x: delayed_rush_contrast(x, obs, eligible, issued)[0])(means), 0.)
