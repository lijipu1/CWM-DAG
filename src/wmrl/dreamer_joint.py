"""Traffic adapter around the bundled, unmodified DreamerV3 learning core.

This is a new research architecture, not a checkpoint migration from wmrl RSSM.
The official RSSM, KL balancing, two-hot reward/value heads, imagination,
REINFORCE policy loss, lambda returns, slow value and normalizers are retained.
Traffic additions (three graph streams, FiLM, availability) train in that same
update. No separately fitted causal reward or boundary generator is loaded.
"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
from ruamel.yaml import YAML

ROOT = Path(__file__).resolve().parents[2]
VENDOR = ROOT / 'third_party/dreamerv3'
if str(VENDOR) not in sys.path:
    sys.path.insert(0, str(VENDOR))

import elements
import embodied.jax
import embodied.jax.nets as nn
from embodied.jax.outs import Output
import jax
import jax.numpy as jnp
import ninjax as nj
from dreamerv3.agent import Agent as OfficialAgent
from dreamerv3 import rssm
from src.wmrl import graph as G
from src.wmrl import path_progress as PP
from src.wmrl.obs import MAX_TOKENS as N, N_FEATURES as F
from src.wmrl.dreamer_traffic import MEASURED_RETURN_FIELDS, VALUE_SAMPLE_FEATURE


def spaces():
    # All three cost channels are labels, excluded from the encoder below.
    obs = dict(
        tokens=elements.Space(np.float32, (N, F)),
        mask=elements.Space(np.float32, (N,), 0, 1),
        control=elements.Space(np.float32, (N,), 0, 1),
        lane=elements.Space(np.float32, (N,), -1, len(G.geometry_contract()['lane_names'])),
        history=elements.Space(np.float32, (N, 259)),
        progress=elements.Space(np.float32, (N, PP.DIM)),
        births=elements.Space(np.float32, (12,)),
        costs=elements.Space(np.float32, (3,)),
        reward=elements.Space(np.float32),
        is_first=elements.Space(bool), is_last=elements.Space(bool),
        is_terminal=elements.Space(bool))
    act = dict(residual=elements.Space(np.float32, (N, 2), -1, 1),
               gate=elements.Space(np.int32, (N,), 0, 3))
    return obs, act


def configuration(logdir, *, seed=17, platform='cuda', batch_size=4, batch_length=32, gate_enabled=True,
                  evaluation_action='sample', visible_timing_weight=None, conflict_rush_weight=None,
                  delayed_rush_contrast_weight=None, measured_return_weight=None,
                  measured_return_sampling='joint_window', paired_timing_weight=None, paired_rollout_weight=None,
                  isolated_timing_weight=None, isolated_timing_objective='direction'):
    if evaluation_action not in ('sample','mean_stress'):
        raise ValueError('Unknown evaluation action mode')
    default = YAML(typ='safe').load((VENDOR / 'dreamerv3/configs.yaml').read_text())['defaults']
    c = elements.Config(default).update({
        'logdir': str(logdir), 'seed': seed, 'batch_size': batch_size,
        'batch_length': batch_length, 'replay_context': 1,
        'jax.platform': platform, 'jax.compute_dtype': 'float32',
        'jax.prealloc': False, 'jax.expect_devices': 1,
        'agent.dyn.rssm.deter': 512, 'agent.dyn.rssm.hidden': 128,
        'agent.dyn.rssm.stoch': 32, 'agent.dyn.rssm.classes': 32,
        'agent.enc.simple.units': 256, 'agent.dec.simple.units': 256,
        'agent.rewhead.units': 256, 'agent.conhead.units': 256,
        'agent.policy.units': 256, 'agent.value.units': 256,
        'agent.imag_length': 20, 'agent.reward_grad': True,
        'agent.opt.warmup': 100, 'agent.report': False,
        # Fixed 96-slot request space: entropy weight is per vehicle, not
        # multiplied by the amount of padding in this traffic representation.
        'agent.imag_loss.actent': 3e-4 / N})
    jc = dict(c.jax)
    jc.update(profiler=False, precompile=False)
    extra = {}
    if isolated_timing_objective not in ('direction', 'measured_action'):
        raise ValueError('Unknown isolated timing objective')
    if isolated_timing_objective == 'measured_action':
        if not isolated_timing_weight:
            raise ValueError('The measured timing objective requires a positive comparison weight')
        extra['traffic_measured_timing_action'] = True
    if measured_return_sampling not in ('joint_window', 'separate_states_v1'):
        raise ValueError('Unknown measured-return sampling mode')
    if measured_return_sampling == 'separate_states_v1':
        if not measured_return_weight:
            raise ValueError('Separate value samples require a positive measured-return weight')
        extra['traffic_separate_value_samples'] = True
    for name, weight in (('traffic_visible_timing_weight', visible_timing_weight),
                         ('traffic_conflict_rush_weight', conflict_rush_weight),
                         ('traffic_delayed_rush_contrast_weight', delayed_rush_contrast_weight),
                         ('traffic_measured_return_weight', measured_return_weight),
                         ('traffic_paired_timing_weight', paired_timing_weight),
                         ('traffic_paired_rollout_weight', paired_rollout_weight),
                         ('traffic_isolated_timing_weight', isolated_timing_weight)):
        if weight is not None:
            if type(weight) not in (int, float) or not np.isfinite(weight) or weight < 0:
                raise ValueError(f'{name} must be finite and nonnegative')
            extra[name] = float(weight)
    return elements.Config(**c.agent, logdir=c.logdir, seed=c.seed, jax=jc,
        batch_size=c.batch_size, batch_length=c.batch_length,
        replay_context=c.replay_context, report_length=c.report_length,
        replica=0, replicas=1, traffic_gate_enabled=gate_enabled,
        traffic_evaluation_action=evaluation_action, **extra)


def draw_policy(policy, mode, evaluation_action):
    """Official policy samples in evaluation too; mean is a named stress test."""
    return {k:v.pred() if mode=='eval' and evaluation_action=='mean_stress'
            else v.sample(nj.seed()) for k,v in policy.items()}


class TrafficEncoder(nj.Module):
    """Full observations plus learned statutory/cooperative/following streams."""
    def __init__(self, obs_space, encoder_config):
        inputs = {k: v for k, v in obs_space.items()
                  if k not in ('reward', 'costs', 'is_first', 'is_last', 'is_terminal')}
        self.base = rssm.Encoder(inputs, **encoder_config, name='observations')

    @property
    def entry_space(self):
        return {}

    def initial(self, batch_size):
        return {}

    def truncate(self, entries, carry=None):
        return {}

    def __call__(self, carry, obs, reset, training, single=False):
        _, _, base = self.base({}, obs, reset, training, single)
        x = obs['tokens']; mask = obs['mask'].astype(jnp.float32)
        ctrl = obs['control'].astype(jnp.float32); lane = obs['lane'].astype(jnp.int32)
        coop, stat, follow, _, _ = G.relations(x, mask, ctrl, jnp, lane,
            lane_geometry=True, noncooperative_obstacles=True)
        # Signed inside-junction progress preserves the corrected following order.
        same = (lane[..., :, None] == lane[..., None, :]) & (lane[..., :, None] >= 0)
        valid = mask[..., :, None] * mask[..., None, :] * (1 - jnp.eye(N))
        follow = same * PP.following_order(obs['progress'], x, jnp) * valid
        node = jnp.concatenate([nn.symlog(x), nn.symlog(obs['history']),
            obs['progress'], mask[..., None], ctrl[..., None]], -1)
        node = jax.nn.silu(self.sub('node', nn.Linear, 64)(node)) * mask[..., None]
        messages = []
        for name, adjacency in (('stat', stat), ('coop', coop), ('follow', follow)):
            q = self.sub(name + '_q', nn.Linear, 32)(node)
            k = self.sub(name + '_k', nn.Linear, 32)(node)
            v = self.sub(name + '_v', nn.Linear, 64)(node)
            logits = q @ jnp.swapaxes(k, -1, -2) / np.sqrt(32)
            weight = jax.nn.softmax(jnp.where(adjacency > 0, logits, -1e9), -1) * adjacency
            weight /= jnp.maximum(weight.sum(-1, keepdims=True), 1e-6)
            messages.append(weight @ v)
        node = jax.nn.silu(self.sub('fusion', nn.Linear, 64)(jnp.concatenate([node, *messages], -1)))
        cond = G.conditioning(x, mask, ctrl, jnp, lane=lane, lane_geometry=True)
        gamma = self.sub('film_gain', nn.Linear, 64, outscale=.1)(cond)
        beta = self.sub('film_bias', nn.Linear, 64, outscale=.1)(cond)
        node = ((1 + gamma) * node + beta) * mask[..., None]
        # Persistent slots retain individual action/observation correspondence.
        flat = node.reshape((*reset.shape, N * 64))
        tokens = jax.nn.silu(self.sub('joint', nn.Linear, 256)(jnp.concatenate([base, flat], -1)))
        return carry, {}, tokens


class MaskedOutput(Output):
    """A point mass at zero on unavailable slots; zero entropy/logp contribution."""
    def __init__(self, output, mask):
        self.output = output.output  # Unwrap the official elementwise Agg.
        self.axes = output.axes
        self.mask = mask

    def pred(self):
        return jnp.where(self.mask, self.output.pred(), 0)

    def sample(self, seed, shape=()):
        return jnp.where(self.mask, self.output.sample(seed, shape), 0)

    def logp(self, event):
        return jnp.where(self.mask, self.output.logp(event), 0).sum(self.axes)

    def entropy(self):
        return jnp.where(self.mask, self.output.entropy(), 0).sum(self.axes)


class CurriculumPolicy:
    def __init__(self, policy, gate_enabled=True):
        self.policy = policy
        self.gate_enabled = gate_enabled

    def __call__(self, feat, bdims):
        outputs = self.policy(feat, bdims)
        if not self.gate_enabled:
            outputs['gate'] = MaskedOutput(outputs['gate'],
                jnp.zeros_like(outputs['gate'].pred(), dtype=bool))
        return outputs


class TrafficAgent(OfficialAgent):
    """Inherit the official complete model/actor/critic loss and update methods."""
    def __init__(self, obs_space, act_space, config):
        super().__init__(obs_space, act_space, config)
        self.enc = TrafficEncoder(obs_space, config.enc.simple, name='enc')
        self.availability = embodied.jax.MLPHead(elements.Space(bool, (N,), 0, 2),
            **config.conhead, name='availability')
        base_policy = self.pol
        # Availability remains jointly supervised auxiliary information. Its
        # prediction must never decide whether the policy may receive gradients.
        self.pol = CurriculumPolicy(base_policy, config.traffic_gate_enabled)
        self.modules = [self.dyn, self.enc, self.dec, self.rew, self.con,
                        base_policy, self.val, self.availability]
        self.opt = embodied.jax.Optimizer(self.modules, self._make_opt(**config.opt),
                                         summary_depth=1, name='opt')
        # Official vector likelihoods sum over event dimensions. The traffic
        # adapter adds 24,864 history targets: average each auxiliary field so
        # its size alone cannot outweigh reward/dynamics by four orders.
        for key in ('tokens','history','mask','control','lane','progress','births','costs'):
            self.scales[key] /= int(np.prod(obs_space[key].shape))

    @property
    def policy_keys(self):
        return '^(enc|dyn|dec|pol|availability)/'

    @property
    def ext_space(self):
        extras = super().ext_space
        if self.config.get('traffic_measured_return_weight', 0):
            extras.update(measured_return=elements.Space(np.float32), measured_return_valid=elements.Space(bool))
        if self.config.get('traffic_separate_value_samples', False):
            dims = self.config.dyn.rssm
            extras[VALUE_SAMPLE_FEATURE] = elements.Space(np.float32, (dims.deter + dims.stoch * dims.classes,))
        if self.config.get('traffic_paired_timing_weight', 0):
            from src.wmrl import paired_timing as pair
            dims = self.config.dyn.rssm
            extras.update({pair.FEATURE:elements.Space(np.float32,(dims.deter+dims.stoch*dims.classes,)),
                pair.ACTION:elements.Space(np.float32,(N,)), pair.CONTROL:elements.Space(bool,(N,),0,2),
                pair.SCORE:elements.Space(np.float32),pair.ADVANTAGE:elements.Space(np.float32),
                pair.PRESENT:elements.Space(np.float32)})
        if self.config.get('traffic_paired_rollout_weight', 0):
            from src.wmrl import paired_rollout as rollout
            dims = self.config.dyn.rssm
            width = dims.deter + dims.stoch * dims.classes
            extras.update({rollout.FEATURE: elements.Space(np.float32, (2, width)),
                           rollout.ACTION: elements.Space(np.float32, (2, N, 2), -1, 1),
                           rollout.GATE: elements.Space(np.int32, (2, N), 0, 3),
                           rollout.TARGET: elements.Space(np.float32)})
        if self.config.get('traffic_isolated_timing_weight', 0):
            from src.wmrl import isolated_timing_preference as pref
            dims = self.config.dyn.rssm
            extras.update({pref.FEATURE:elements.Space(np.float32,(dims.deter+dims.stoch*dims.classes,)),
                           pref.DIRECTION:elements.Space(np.float32,(N,),-1,1), pref.THRESHOLD:elements.Space(np.float32,(N,)),
                           pref.WEIGHT:elements.Space(np.float32), pref.TARGET:elements.Space(np.float32,(N,),-1,1)})
        return extras

    def _apply_replay_context(self, carry, data):
        carry, obs, prevact, stepid = super()._apply_replay_context(carry, data)
        if self.config.get('traffic_measured_return_weight', 0):
            length = obs['reward'].shape[1]
            obs.update({key: data[key][:, -length:] for key in MEASURED_RETURN_FIELDS})
        if self.config.get('traffic_separate_value_samples', False):
            obs[VALUE_SAMPLE_FEATURE] = data[VALUE_SAMPLE_FEATURE][:, -1]
        if self.config.get('traffic_paired_timing_weight', 0):
            from src.wmrl import paired_timing as pair
            length = obs['reward'].shape[1]
            obs.update({key:data[key][:,-length:] for key in pair.FIELDS})
        if self.config.get('traffic_paired_rollout_weight', 0):
            from src.wmrl import paired_rollout as rollout
            length = obs['reward'].shape[1]
            obs.update({key: data[key][:, -length:] for key in rollout.FIELDS})
        if self.config.get('traffic_isolated_timing_weight', 0):
            from src.wmrl import isolated_timing_preference as pref
            length = obs['reward'].shape[1]
            obs.update({key:data[key][:,-length:] for key in pref.FIELDS})
        return carry, obs, prevact, stepid

    def loss(self, carry, obs, prevact, training):
        # Hindsight labels are kept outside the policy, encoder, model decoder and original replay losses.
        world_obs = {key: obs[key] for key in self.obs_space}
        loss, (carry, entries, outs, metrics) = super().loss(carry, world_obs, prevact, training)
        logits = self.availability(self.feat2tensor(outs['repfeat']), 2)
        extra = logits.loss(obs['control']).mean() / N
        metrics['loss/availability'] = extra
        metrics['availability/predicted_fraction'] = logits.pred().astype(jnp.float32).mean()
        metrics['availability/observed_fraction'] = obs['control'].mean()
        weight = self.config.get('traffic_measured_return_weight', 0)
        if weight:
            targets, valid = (obs[k] for k in MEASURED_RETURN_FIELDS)
            if VALUE_SAMPLE_FEATURE in obs:
                features = obs[VALUE_SAMPLE_FEATURE]
                targets, valid = targets[:, -1], valid[:, -1]
            else:
                features = self.feat2tensor(outs['repfeat'])
            features = jax.lax.stop_gradient(features)
            output = self.val(features, features.ndim - 1)
            offset, scale = self.valnorm.stats()
            target = jax.lax.stop_gradient((targets - offset) / scale)
            count = valid.sum()
            empirical = jnp.where(valid, output.loss(target), 0).sum() / jnp.maximum(count, 1)
            metrics['measured_return/states'] = count
            metrics['loss/measured_return'] = empirical
            extra = extra + weight * empirical
        if self.config.get('traffic_paired_timing_weight', 0):
            from src.wmrl import paired_timing as pair
            feat = jax.lax.stop_gradient(obs[pair.FEATURE])
            element = self.pol(feat,2)['residual'].output
            present = obs[pair.PRESENT]
            timing, ratio = pair.surrogate(element,obs[pair.ACTION],obs[pair.CONTROL],obs[pair.SCORE],
                                           obs[pair.ADVANTAGE],present,jnp)
            metrics['paired_timing/present'] = present.mean()
            metrics['paired_timing/clipped'] = (present*((ratio < .8) | (ratio > 1.2))).mean()
            metrics['loss/paired_timing'] = timing
            extra = extra + self.config.traffic_paired_timing_weight * timing
        if self.config.get('traffic_paired_rollout_weight', 0):
            from src.wmrl import paired_rollout as rollout
            delta_loss, diagnostics = rollout.loss(self, obs, training)
            metrics['loss/paired_rollout'] = delta_loss
            metrics.update({'paired_rollout/' + k: v for k, v in diagnostics.items()})
            extra = extra + self.config.traffic_paired_rollout_weight * delta_loss
        if self.config.get('traffic_isolated_timing_weight', 0):
            from src.wmrl import isolated_timing_preference as pref
            timing_option, diagnostics = pref.loss(self, obs, measured_action=self.config.get('traffic_measured_timing_action', False))
            metrics['loss/isolated_timing_preference'] = timing_option
            metrics.update({'timing_preference/' + k: v for k, v in diagnostics.items()})
            extra = extra + self.config.traffic_isolated_timing_weight * timing_option
        return loss + extra, (carry, entries, outs, metrics)

    def policy(self, carry, obs, mode='train'):
        # The agent proposes a fixed-space request. Real authority/projection
        # belongs to the environment adapter; replay stores this same request.
        enc, dyn, dec, prevact = carry
        enc, enc_entry, tokens = self.enc(enc, obs, obs['is_first'], False, True)
        dyn, dyn_entry, feat = self.dyn.observe(dyn, tokens, prevact,
                                               obs['is_first'], False, True)
        policy = self.pol(self.feat2tensor(feat), 1)
        act = draw_policy(policy,mode,self.config.traffic_evaluation_action)
        out = {'finite': elements.tree.flatdict(jax.tree.map(
            lambda x: jnp.isfinite(x).all(range(1, x.ndim)),
            dict(obs=obs, feat=feat, act=act)))}
        if self.config.replay_context:
            out.update(elements.tree.flatdict(dict(enc=enc_entry, dyn=dyn_entry, dec={})))
        return (enc, dyn, dec, act), act, out


class VisibleTimingAgent(TrafficAgent):
    def loss(self, carry, obs, prevact, training):
        from src.wmrl.visible_timing import approach_masks, delayed_rush_contrast, expected_positive_shift, mean_rush_cost
        loss, (carry, entries, outs, metrics) = super().loss(carry, obs, prevact, training)
        clear, conflicting = approach_masks(obs, G.geometry_contract()['lane_conflict'])
        features = jax.lax.stop_gradient(self.feat2tensor(outs['repfeat']))
        distribution = self.pol(features, 2)['residual'].output
        mean = distribution.mean[..., 1]
        if 'traffic_visible_timing_weight' in self.config:
            positive = expected_positive_shift(mean, distribution.stddev[..., 1])
            cost = jnp.where(clear, positive, 0.).sum() / jnp.maximum(clear.sum(), 1)
            metrics['visible_timing/eligible_slots'] = clear.sum().astype(jnp.float32)
            metrics['visible_timing/expected_positive_request'] = cost
            loss = loss + self.config.traffic_visible_timing_weight * cost
        if 'traffic_conflict_rush_weight' in self.config:
            cost = mean_rush_cost(mean, conflicting)
            metrics['visible_timing/conflicting_slots'] = conflicting.sum().astype(jnp.float32)
            metrics['visible_timing/squared_mean_rush'] = cost
            loss = loss + self.config.traffic_conflict_rush_weight * cost
        if 'traffic_delayed_rush_contrast_weight' in self.config:
            cost, targets, references = delayed_rush_contrast(mean, obs, conflicting, prevact['residual'][..., 1])
            metrics['visible_timing/delayed_contrast'] = cost
            metrics['visible_timing/paired_delayed_slots'] = targets.astype(jnp.float32)
            metrics['visible_timing/paired_reference_slots'] = references.astype(jnp.float32)
            loss = loss + self.config.traffic_delayed_rush_contrast_weight * cost
        return loss, (carry, entries, outs, metrics)


def make_agent(config):
    enabled = any(key in config for key in (
        'traffic_visible_timing_weight', 'traffic_conflict_rush_weight', 'traffic_delayed_rush_contrast_weight'))
    cls = VisibleTimingAgent if enabled else TrafficAgent
    return cls(*spaces(), config)
