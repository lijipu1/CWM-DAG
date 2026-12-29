"""Train the existing RSSM and reward head on differences between two observed training rollouts."""
from pathlib import Path
import hashlib
import json

import numpy as np

from src.wmrl.dreamer_traffic import REWARD_FACTOR, replay_execution_signature, validate_training_replay
from src.wmrl.obs import MAX_TOKENS


FEATURE = 'rollout_start_features'
ACTION = 'rollout_actions'
GATE = 'rollout_gates'
TARGET = 'rollout_reward_difference'
FIELDS = (FEATURE, ACTION, GATE, TARGET)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def shared_inactive_requests(actions, gates, controls, executed_actions, executed_gates):
    """Return both factual backgrounds with identical unused requests in the two arms."""
    if not np.all((controls == 0) | (controls == 1)) or actions.shape != (*controls.shape, 2) or gates.shape != controls.shape:
        raise ValueError('Paired requests require one binary control mask per slot in each arm')
    if controls.ndim != 4 or controls.shape[1] != 2:
        raise ValueError('Expected matched windows with two factual arms')
    allowed = controls.astype(bool)
    if (not np.array_equal(executed_actions, np.where(allowed[..., None], np.clip(actions, -1, 1), 0))
            or not np.array_equal(executed_gates, np.where(allowed, gates, 0))):
        raise ValueError('Paired requests disagree with the recorded executed actions')
    union = allowed.any(axis=1, keepdims=True)
    def share(requests, executed, live):
        # (window, shared background, physical arm, time, slot [, component]).
        # A slot available to just one arm keeps the neutral executed request in the other.
        return np.stack([np.where(live, executed, requests[:, background:background + 1])
                         for background in range(2)], axis=1)
    return share(actions, executed_actions, union[..., None]), share(gates, executed_gates, union)


def prepare(spec, config, updates):
    path = Path(spec['paired_rollout_plan'])
    if sha(path) != spec['paired_rollout_plan_sha256']:
        raise ValueError('Paired rollout selection differs from the registered training data')
    plan = json.loads(path.read_text())
    request_encoding = plan.get('request_encoding', 'recorded_v1')
    if request_encoding not in ('recorded_v1', 'shared_inactive_v1'):
        raise ValueError('Unknown paired rollout request encoding')
    shared = request_encoding == 'shared_inactive_v1'
    horizon = config.imag_length
    gamma = 1 - 1 / config.horizon
    if horizon != plan['horizon'] or config.batch_length < horizon or gamma != plan['discount']:
        raise ValueError('Paired rollout and joint training horizons differ')
    discount = gamma ** np.arange(horizon)
    rows = []
    scenes = []
    for case in plan['cases']:
        starts = np.asarray(case['frames'])
        if starts.ndim != 1 or not len(starts) or starts.dtype.kind not in 'iu' or starts[0] < 0 or np.any(np.diff(starts) < horizon):
            raise ValueError('Need distinct nonoverlapping, ordered matched clocks')
        if case['seed'] in scenes or case['seed'] in spec['dev_seeds']:
            raise ValueError('Repeated demand or development demand in paired rollout')
        arms = []
        execution = []
        signatures = []
        for arm in case['arms']:
            episode = Path(arm['path'])
            mpath = episode.with_suffix('.json')
            if sha(episode) != arm['replay_sha256'] or sha(mpath) != arm['metadata_sha256']:
                raise ValueError('Paired factual trajectory or metadata changed')
            meta = json.loads(mpath.read_text())
            validate_training_replay(meta, spec['train_seeds'], spec.get('rl_delay_reference', 'receding_v2'))
            if (meta['seed'] != case['seed'] or meta['behavior_checkpoint_sha256'] != plan['behavior_checkpoint_sha256']
                    or not meta['terminal'] or meta['truncation'] or meta['termination_reason'] != 'all_arrived'
                    or meta['zero_residual'] or sha(episode.parent/'pair/demand/traffic.rou.xml') != case['route_sha256']):
                raise ValueError('Paired rollouts must use matched complete training interactions and one behavior checkpoint')
            signatures.append((meta['scenario_variant'], meta['difficulty_stage'], meta['policy_rng']['start'],
                               replay_execution_signature(meta)))
            at = starts[:, None] + np.arange(horizon)
            with np.load(episode, allow_pickle=False) as data:
                if at.max() + 1 >= len(data['reward']) or data['is_first'][at+1].any() or data['is_terminal'][at].any():
                    raise ValueError('Matched window crosses an episode boundary')
                feat = np.concatenate((data['dyn/deter'][starts], data['dyn/stoch'][starts].reshape(len(starts), -1)), -1)
                arms.append((feat.astype(np.float32), data['residual'][at], data['gate'][at], data['reward'][at+1] @ discount))
                if shared:
                    execution.append(tuple(data[k][at] for k in ('control', 'executed_residual', 'executed_gate')))
        if len(arms) != 2 or signatures[0] != signatures[1]:
            raise ValueError('Training branches use different behavior streams or physical contracts')
        columns = [np.stack([v[i] for v in arms], axis=1) for i in range(3)]
        target = np.asarray(arms[1][3] - arms[0][3], dtype=np.float32)
        dims = config.dyn.rssm
        shapes = [(2, dims.deter + dims.stoch * dims.classes), (2, horizon, MAX_TOKENS, 2),
                  (2, horizon, MAX_TOKENS)]
        if any(x.shape[1:] != dims for x, dims in zip(columns, shapes)) or not all(np.isfinite(x).all() for x in [*columns, target]):
            raise ValueError('Invalid paired rollout tensor')
        if shared:
            if not np.array_equal(columns[0][:, 0], columns[0][:, 1]):
                raise ValueError('The paired action comparison must start at the same posterior')
            controls, executed_actions, executed_gates = (np.stack(v, axis=1) for v in zip(*execution, strict=True))
            columns[1], columns[2] = shared_inactive_requests(columns[1], columns[2], controls, executed_actions, executed_gates)
        rows.append((*columns, target))
        scenes.append(case['seed'])
    if not rows:
        raise ValueError('Empty paired rollout selection')
    rng = np.random.default_rng([spec['model_seed'], int(updates), 923])
    background_rng = np.random.default_rng([spec['model_seed'], int(updates), 924]) if shared else None
    receipt = dict(plan_sha256=sha(path), seeds=scenes, windows=[len(r[-1]) for r in rows],
        horizon=horizon, discount=gamma, behavior_checkpoint_sha256=plan['behavior_checkpoint_sha256'])
    if shared:
        receipt['request_encoding'] = request_encoding
    return RolloutBatches(rows, rng, background_rng), receipt


class RolloutBatches:
    def __init__(self, scenes, rng, background_rng=None):
        self.scenes = scenes
        self.rng = rng
        self.background_rng = background_rng

    def attach(self, batch):
        batch_size, length = batch['reward'].shape
        chosen = []
        for idx in self.rng.integers(len(self.scenes), size=batch_size):
            scene = self.scenes[idx]
            row = self.rng.integers(len(scene[-1]))
            features, actions, gates, target = (column[row] for column in scene)
            if self.background_rng is not None:
                background = self.background_rng.integers(2)
                actions, gates = actions[background], gates[background]
            chosen.append((features, actions, gates, target))
        features, actions, gates, target = map(np.stack, zip(*chosen))
        # Use the standard replay time axis; only the final entry stores the root and label.
        result = dict(batch)
        for key, x in ((FEATURE, features[:, None]), (TARGET, target[:, None]),
                       (ACTION, actions.swapaxes(1, 2)), (GATE, gates.swapaxes(1, 2))):
            out = np.zeros((batch_size, length, *x.shape[2:]), dtype=x.dtype)
            out[:, -x.shape[1]:] = x
            result[key] = out
        return result


def reward_difference(agent, obs, training):
    import jax
    import jax.numpy as jnp

    dims = agent.config.dyn.rssm
    horizon = agent.config.imag_length
    # vmap traces the official read-only imagination once. Both arms therefore
    # use the same stochastic draws at each step, including for identical inputs.
    def forecast(feature, residual, gate):
        deter, flat = jnp.split(jax.lax.stop_gradient(feature), (dims.deter,), axis=-1)
        start = dict(deter=deter, stoch=flat.reshape((-1, dims.stoch, dims.classes)))
        _, states, _ = agent.dyn.imagine(start, dict(residual=residual, gate=gate), horizon, training)
        return agent.rew(agent.feat2tensor(states), 2).pred()
    rewards = jax.vmap(forecast, in_axes=(1, 2, 2), out_axes=0)(
        obs[FEATURE][:, -1], obs[ACTION][:, -horizon:], obs[GATE][:, -horizon:])
    discount = (1 - 1 / agent.config.horizon) ** jnp.arange(horizon)
    return (rewards[1] - rewards[0]) @ discount


def loss(agent, obs, training):
    import jax.numpy as jnp
    predicted = reward_difference(agent, obs, training)
    target = obs[TARGET][:, -1]
    err = (predicted - target) / REWARD_FACTOR
    absolute = jnp.abs(err)
    huber = jnp.where(absolute <= 1., .5 * err ** 2, absolute - .5).mean()
    return huber, dict(predicted_seconds=(jnp.abs(predicted) / REWARD_FACTOR).mean(),
                       observed_seconds=(jnp.abs(target) / REWARD_FACTOR).mean(), error_seconds=absolute.mean())
