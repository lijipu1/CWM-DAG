"""Actor training on observed opportunities for an unnecessary positive delay."""
import jax
import jax.numpy as jnp

from src.wmrl.obs import RL_FEATURES


def approach_masks(obs, lane_conflict):
    """Separate controllable approaches by the presence of a visible conflicting peer."""
    active = obs['mask'].astype(bool)
    lanes = jnp.where(active, obs['lane'], 0).astype(jnp.int32)
    graph = jnp.asarray(lane_conflict, jnp.float32)
    occupancy = (jax.nn.one_hot(lanes, len(graph)) * active[..., None]).sum(-2)
    others_by_lane = occupancy @ graph.T
    # Match the physical intervention even if two vehicles share a lane and
    # even if a geometry table flags a conflict on its own diagonal.
    others = jnp.take_along_axis(others_by_lane, lanes, axis=-1) - active * graph.diagonal()[lanes]
    tokens = obs['tokens']
    approach = (active & obs['control'].astype(bool) & ~obs['is_last'][..., None].astype(bool)
                & (tokens[..., RL_FEATURES.index('inside')] < .5)
                & (tokens[..., RL_FEATURES.index('committed')] < .5))
    return approach & (others == 0), approach & (others > 0)


def eligible_observations(obs, lane_conflict):
    return approach_masks(obs, lane_conflict)[0]


def mean_rush_cost(mean_shift, conflicting):
    """Penalize large advance requests in the policy mean on conflicting approaches."""
    squared = jnp.square(jnp.minimum(mean_shift, 0.))
    return jnp.where(conflicting, squared, 0.).sum() / jnp.maximum(conflicting.sum(), 1)


def delayed_rush_contrast(mean_shift, obs, conflicting, previous_timing):
    """Compare advance requests across observable plan states within each policy output slot."""
    tokens = obs['tokens'][:, :-1]
    delayed = ((tokens[..., RL_FEATURES.index('planned')] > .5) &
               (10 * tokens[..., RL_FEATURES.index('plan_delay')] > .25))
    # Dreamer's prevact at t+1 is the request issued at t, except across reset.
    eligible = conflicting[:, :-1] & ~obs['is_first'][:, 1:, None].astype(bool)
    issued = jax.lax.stop_gradient(jnp.clip(previous_timing[:, 1:], -1., 0.))
    reference = eligible & ~delayed & (issued < 0.)
    target = eligible & delayed
    axes = (0, 1)
    count = reference.sum(axes)
    denom = jnp.maximum(1, count)
    advance_mean = jnp.minimum(mean_shift[:, :-1], 0.)
    reference_mean = jnp.where(reference, advance_mean, 0.).sum(axes) / denom
    margin = -jnp.where(reference, issued, 0.).sum(axes) / denom
    paired_target = target & (count > 0)
    paired_reference = reference & target.any(axes)
    shortfall = jax.nn.relu(margin - (advance_mean - reference_mean))
    loss = jnp.where(paired_target, shortfall ** 2, 0.).sum() / jnp.maximum(1, paired_target.sum())
    return loss, paired_target.sum(), paired_reference.sum()


def expected_positive_shift(mean, std):
    """Expected positive part after the existing physical [-1, 1] projection."""
    def positive_normal(location):
        z = location / std
        return location * jax.scipy.special.ndtr(z) + std * jnp.exp(-.5 * z * z) / jnp.sqrt(2 * jnp.pi)
    return positive_normal(mean) - positive_normal(mean - 1.)
