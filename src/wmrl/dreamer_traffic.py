"""Causal SUMO observation/action/replay contract for joint Dreamer research.

Training costs are online absolute increments (ICV time loss, ICV waiting
above 2 s, HDV time loss), NOT hindsight paired-delta labels. Original paired
acceptance remains a separate unchanged test. IDs only maintain slot history.
"""
from __future__ import annotations
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import hashlib
from io import BytesIO
from itertools import islice
import threading
from pathlib import Path
import numpy as np
from src.wmrl import causal_features as CF, path_progress as PP, graph as G
from src.wmrl.obs import MAX_TOKENS as N, N_FEATURES as F

COST_WEIGHTS = np.array([1., .25, 1.], np.float32)
REWARD_FACTOR = .02
MEASURED_RETURN_FIELDS = ('measured_return', 'measured_return_valid')
VALUE_SAMPLE_FEATURE = 'value_sample_feature'


def interaction_validity(comparison, episode):
    """Integrity of observed experience, independent of policy performance.

    A supervisor-stopped rollout is useful causal experience up to its last
    observation. It stays a truncation, never a fabricated absorbing success.
    Original complete-trip evaluation and all its failure gates stay separate.
    """
    contract = comparison.get('pair_contract', {})
    return bool(
        comparison.get('route_identity', {}).get('passed', False)
        and comparison.get('vehicle_manifest_identity', {}).get('passed', False)
        and contract.get('same_route_file', False)
        and contract.get('only_control_condition_differs', False)
        and episode.get('actual_backend') == 'libsumo'
        and not episode.get('backend_fallback_used', True)
        and episode.get('route_error_count') == 0
        and episode.get('hdv_control_command_count') == 0)


def validate_training_replay(meta, train_seeds, delay_reference=None):
    if meta['seed'] not in train_seeds or meta['mode'] != 'train':
        raise ValueError('Development/blind/evaluation data cannot enter replay')
    # Earlier successful files did not yet separate integrity from acceptance.
    valid = meta.get('interaction_valid', meta.get('complete_pair', False))
    if not valid or meta['hdv_action_slots']:
        raise ValueError('Corrupt or unauthorized-control interaction')
    if delay_reference is not None and meta.get('rl_delay_reference','receding_v2')!=delay_reference:
        raise ValueError('Replay was collected under a different delay execution contract')


def scalar_reward(costs):
    return np.asarray(-REWARD_FACTOR * (np.asarray(costs) @ COST_WEIGHTS), np.float32)


def replay_execution_signature(metadata):
    """Recorded transition and action semantics, independent of outcomes and identities."""
    fields = ('rl_delay_reference', 'rl_priority_order', 'observed_occupancy_guard',
              'swept_footprint_guard', 'moving_handback_dependency_lock', 'preconflict_hold_guard',
              'native_hold_handback_guard', 'approach_profile', 'action_semantics')
    # Archived replay predates the correction and used the unadjusted forecast.
    return tuple(metadata.get(field) for field in fields) + (metadata.get('native_service_delay_s', 0.0),)


def add_measured_returns(episodes, metadata, horizon, recent_count):
    """Attach value-only training labels after complete real interactions have been loaded."""
    if not episodes or len(episodes) != len(metadata) or horizon <= 1 or recent_count < 1:
        raise ValueError('Expected aligned replay episodes, a positive history window and horizon above one')
    current = metadata[-1]
    signature = replay_execution_signature(current)
    discount = 1.0 - 1.0 / horizon
    counts = dict(eligible_episodes=0, eligible_states=0, recent_truncations=0, recent_count=recent_count)
    for i, (episode, meta) in enumerate(zip(episodes, metadata, strict=True)):
        rewards = episode['reward']
        target = np.zeros(len(rewards), np.float32)
        valid = np.zeros(len(rewards), bool)
        episode['measured_return'], episode['measured_return_valid'] = target, valid
        if (i < len(episodes) - recent_count or meta.get('difficulty_stage') != current.get('difficulty_stage')
                or replay_execution_signature(meta) != signature):
            continue
        if not meta.get('terminal') or meta.get('truncation') or meta.get('termination_reason') != 'all_arrived':
            counts['recent_truncations'] += 1
            continue
        if meta.get('mode') != 'train' or meta.get('zero_residual') or meta.get('hdv_action_slots'):
            raise ValueError('Measured-return supervision requires actual authorized training interactions')
        first, last, terminal = (episode[k] for k in ('is_first', 'is_last', 'is_terminal'))
        if not (first[0] and not first[1:].any() and last[-1] and not last[:-1].any()
                and terminal[-1] and not terminal[:-1].any()):
            raise ValueError('Natural-terminal replay metadata disagrees with the recorded episode boundaries')
        # reward[t+1] is the measured cost of the transition starting at t.
        remaining = 0.0
        for t in range(len(rewards) - 2, -1, -1):
            remaining = float(rewards[t + 1]) + discount * remaining
            target[t] = remaining
        valid[:] = ~first & ~terminal & np.any(episode['control'] != 0, axis=-1)
        counts['eligible_episodes'] += int(valid.any())
        counts['eligible_states'] += int(valid.sum())
    return counts


class StableObservation:
    def __init__(self):
        self.slots = np.full(N, -1, np.int64)
        self.history = CF.PrefixTracker(.4, signed=True)
        self.progress = PP.PrefixTracker(.4)
        self.frames = 0

    def build(self, raw, mask, control, vid, lane, costs):
        raw = np.asarray(raw, np.float32); mask = np.asarray(mask, bool)
        control = np.asarray(control, bool); vid = np.asarray(vid)
        if raw.shape != (N, F) or mask.shape != (N,):
            raise ValueError('Full 96-slot observation contract required')
        live = np.flatnonzero(mask); identities = vid[live]
        if np.any(identities < 0) or len(np.unique(identities)) != len(live):
            raise ValueError('Duplicate/invalid live entity')
        if np.any(control & (~mask | (raw[:, 14] > .5))):
            raise ValueError('HDV/padding cannot have control authority')
        self.slots[~np.isin(self.slots, identities)] = -1
        lookup = {int(v): i for i, v in enumerate(self.slots) if v >= 0}
        born = []
        for source in live:
            identity = int(vid[source])
            if identity not in lookup:
                slot = int(np.flatnonzero(self.slots < 0)[0])
                self.slots[slot] = identity; lookup[identity] = slot; born.append(source)
        destination = np.array([lookup[int(v)] for v in identities], np.int32)
        x = np.zeros((N, F), np.float32); x[destination] = raw[live]
        m = np.zeros(N, bool); m[destination] = True
        c = np.zeros(N, bool); c[destination] = control[live]
        l = np.full(N, -1, np.int32); l[destination] = np.asarray(lane)[live]
        G.validate_canonical_lanes(x, m, l)
        births = np.zeros(12, np.float32)
        if self.frames and born:
            births = raw[born, :12].sum(0).astype(np.float32)
        result = dict(tokens=x, mask=m.astype(np.float32), control=c.astype(np.float32), lane=l.astype(np.float32),
            history=self.history.update(x, m, self.slots, c),
            progress=self.progress.update(x, m, self.slots), births=births,
            costs=np.asarray(costs, np.float32), reward=scalar_reward(costs),
            is_first=np.asarray(self.frames == 0), is_last=np.asarray(False),
            is_terminal=np.asarray(False))
        self.frames += 1
        return result, live, destination


class OnlineCosts:
    """Read every live vehicle, including those outside the 96-token horizon.

Only deltas already observed are charged. Departure/cutoff can leave a final
substep unobserved; exact full-trip outcomes are retained by the evaluator,
never imputed backwards into this causal training reward.
"""
    def __init__(self):
        self.previous = {}; self.pending = np.zeros(3, np.float64)
        self.total = np.zeros(3, np.float64); self.last_time = None
        self.negative_increments = 0; self.minimum_increment = 0.

    def observe(self, api, now):
        dt = 0. if self.last_time is None else now - self.last_time
        if dt < 0 or dt > .20001:
            raise ValueError('Online cost ledger requires every 0.2 s simulator substep')
        self.last_time = now
        for vid in api.vehicle.getIDList():
            kind = api.vehicle.getTypeID(vid).split('@')[0]
            if kind not in ('ICV', 'HDV'):
                raise ValueError('Unexpected traffic type: ' + kind)
            tl = float(api.vehicle.getTimeLoss(vid))
            old_tl, old_wait = self.previous.get(vid, (0., 0.))
            waiting = old_wait + (dt if api.vehicle.getWaitingTime(vid) > 0 else 0.)
            delta = tl - old_tl
            if not np.isfinite(tl):
                raise ValueError('Nonfinite SUMO time loss')
            # SUMO's integrated (vmax - vNext)/vmax can be negative when a
            # TraCI-controlled vehicle exceeds its individual desired speed.
            # Preserve signed increments: clamping would break conservation.
            self.negative_increments += int(delta < 0)
            self.minimum_increment = min(self.minimum_increment, delta)
            costs = np.zeros(3, np.float64)
            costs[0 if kind == 'ICV' else 2] = delta
            if kind == 'ICV':
                costs[1] = max(waiting - 2., 0.) - max(old_wait - 2., 0.)
            self.previous[vid] = (tl, waiting)
            self.pending += costs; self.total += costs

    def take(self):
        value = self.pending.astype(np.float32); self.pending[:] = 0
        return value


class TrafficPolicy:
    """CGC's existing residual interface, backed by the official joint agent."""
    bilateral = True
    delta_max_s = 2.4
    rush_max_s = .8
    recurrent = None  # Controller validation uses this adapter's explicit checks.

    def __init__(self, agent, *, mode='train', zero=False, observer_step=None):
        self.observer_step = observer_step
        if observer_step is not None:
            if not zero: raise ValueError('Observer must use zero actions')
            self.agent = None; self.zero = True; self.mode = mode; self.carry = None
            self.observations = StableObservation(); self.costs = OnlineCosts()
            self.rows = []; self.live = self.destination = None; self.finished = False
            self.meta = dict(policy_kind='official_dreamer_joint_traffic_v1',
                             lane_identity_schema='canonical_physical_v1')
            return
        from embodied.jax.internal import device_put
        self.agent = agent; self.mode = mode; self.zero = zero
        self.put_action = lambda value: device_put(value, agent.policy_mirrored)
        self.carry = agent.init_policy(1)
        self.observations = StableObservation(); self.costs = OnlineCosts()
        self.rows = []; self.live = self.destination = None
        self.finished = False
        self.meta = dict(policy_kind='official_dreamer_joint_traffic_v1',
                         lane_identity_schema='canonical_physical_v1')

    def mean(self, x, mask, conflict_tokens, cond, *, controllable, vid, lane):
        obs, self.live, self.destination = self.observations.build(
            x, mask, controllable, vid, lane, self.costs.take())
        if not self.rows:
            obs['costs'][:] = 0; obs['reward'] = scalar_reward(obs['costs'])
        if self.observer_step is not None:
            self.carry = self.observer_step(self.carry, obs)
            self.rows.append({**obs, 'residual': np.zeros((N,2), np.float32),
                              'gate': np.zeros(N, np.int32)})
            return np.zeros((N,3), np.float32)
        self.carry, acts, entries = self.agent.policy(self.carry,
            {k: v[None] for k, v in obs.items()}, self.mode)
        if self.zero:
            acts = {k: np.zeros_like(v) for k,v in acts.items()}
            self.carry = (*self.carry[:3], {k:[self.put_action(v[0])] for k,v in acts.items()})
        row = {**obs, **{k: v[0] for k, v in entries.items()},
               **{k: v[0] for k, v in acts.items()}}
        self.rows.append(row)
        output = np.zeros((N, 3), np.float32)
        if not self.zero:
            output[self.live, :2] = acts['residual'][0, self.destination]
            output[self.live, 2] = np.array([0, -1, 1])[acts['gate'][0, self.destination]]
        output[~np.asarray(controllable,bool)] = 0
        return output

    def executed(self, action):
        a = np.clip(np.asarray(action, np.float32), -1, 1).copy()
        a[..., 2] = np.where(a[..., 2] > .5, 1, np.where(a[..., 2] < -.5, -1, 0))
        return a

    def record_action(self, action):
        a = self.executed(action)
        residual = np.zeros((N, 2), np.float32); gate = np.zeros(N, np.int32)
        residual[self.destination] = a[self.live, :2]
        gate[self.destination] = np.where(a[self.live, 2] < 0, 1,
                                         np.where(a[self.live, 2] > 0, 2, 0))
        ctrl = self.rows[-1]['control'].astype(bool)
        if np.any(residual[~ctrl]) or np.any(gate[~ctrl]):
            raise ValueError('Executed action reached an uncontrollable slot')
        # Requests are the MDP actions. Projection by the actual authority mask
        # and CGC is part of its transition. Keep the sampled request in carry
        # and replay; separately audit what was allowed to reach the controller.
        # The official bounded_normal bounds its mean, not every sample;
        # Dreamer's RSSM clips actions internally, matching this environment.
        np.testing.assert_allclose(residual[ctrl],np.clip(self.rows[-1]['residual'][ctrl],-1,1),atol=1e-6,rtol=0)
        np.testing.assert_array_equal(gate[ctrl],self.rows[-1]['gate'][ctrl])
        self.rows[-1].update(executed_residual=residual, executed_gate=gate)

    def to_actions(self, action):
        a = self.executed(action)
        return a[:, 0], 2.4 * np.maximum(a[:, 1], 0) + .8 * np.minimum(a[:, 1], 0), a[:, 2]

    def from_actions(self, p, delay, gate):
        return self.executed([p, delay / (.8 if delay < 0 else 2.4), gate])

    def finish(self, path, *, terminal_costs=None):
        if self.finished:
            raise ValueError('Interaction already finalized')
        if len(self.rows) < 2:
            raise ValueError('No completed interaction sequence')
        if terminal_costs is not None:
            # The evaluator has observed that every vehicle arrived. Only now
            # append the true empty terminal scene and settle any final substep
            # using CONTROLLED tripinfo; never backfill earlier rewards.
            terminal_costs = np.asarray(terminal_costs, np.float64)
            if terminal_costs.shape != (3,) or not np.isfinite(terminal_costs).all():
                raise ValueError('Invalid completed-trip cost settlement')
            recorded = np.stack([r['costs'] for r in self.rows]).sum(0, dtype=np.float64)
            self.costs.pending[:] = terminal_costs - recorded
            a = self.mean(np.zeros((N,F),np.float32), np.zeros(N,bool), None, None,
                controllable=np.zeros(N,bool), vid=np.full(N,-1), lane=np.full(N,-1))
            self.record_action(a)
            self.rows[-1]['is_terminal'] = np.asarray(True)
        # Time limits and supervisor stops retain unfinished-state bootstrapping.
        self.rows[-1]['is_last'] = np.asarray(True)
        data = {k: np.stack([r[k] for r in self.rows]) for k in self.rows[0]}
        if not all(np.isfinite(v).all() for v in data.values()):
            raise ValueError('Nonfinite interaction record')
        data['stepid'] = np.zeros((len(self.rows), 20), np.uint8)
        data['stepid'][:, :8] = np.arange(len(self.rows), dtype='<u8').view(np.uint8).reshape(-1, 8)
        data['consec'] = np.zeros(len(self.rows), np.int32)
        np.savez_compressed(path, **data)
        self.finished = True
        return dict(frames=len(self.rows), vehicles_observed=len(self.costs.previous),
            online_costs=self.costs.total.tolist(), recorded_costs=data['costs'].sum(0,dtype=np.float64).tolist(),
            completed_trip_costs=None if terminal_costs is None else terminal_costs.tolist(),
            end_unassigned_costs=self.costs.pending.tolist(),
            negative_time_loss_increments=self.costs.negative_increments,
            minimum_time_loss_increment=self.costs.minimum_increment,
            arrivals=float(data['births'].sum()), nonzero_action_slots=int(
                ((np.abs(data['executed_residual']).sum(-1) > 0) | (data['executed_gate'] != 0)).sum()),
            hdv_action_slots=int(((~data['control'].astype(bool)) & ((data['executed_gate'] != 0) |
                (np.abs(data['executed_residual']).sum(-1) > 0))).sum()),
            action_semantics='raw fixed-space request; real authority-projected actions audited separately',
            terminal=terminal_costs is not None, truncation=terminal_costs is None)


def sample_batch(episodes, batch_size, length, rng, episode_weights=None):
    """Official one-frame replay context; no window reset or fabricated history."""
    indices = [i for i,e in enumerate(episodes) if len(e['reward']) >= length + 1]
    valid = [episodes[i] for i in indices]
    if not valid:
        raise ValueError('Insufficient observed real replay')
    probabilities = None
    if episode_weights is not None:
        weights = np.asarray(episode_weights, np.float64)
        if weights.shape != (len(episodes),) or not np.isfinite(weights).all() or np.any(weights <= 0):
            raise ValueError('Positive finite weight required for every replay episode')
        probabilities = weights[indices] / weights[indices].sum()
    rows = []
    for _ in range(batch_size):
        index = int(rng.integers(len(valid))) if probabilities is None else int(rng.choice(len(valid),p=probabilities))
        e = valid[index]; start = int(rng.integers(len(e['reward']) - length))
        rows.append({k: v[start:start + length + 1] for k, v in e.items()})
    return {k: np.stack([r[k] for r in rows]) for k in rows[0]}


class MeasuredValueSampler:
    """Draw one real, labelled posterior per batch row without changing the main replay."""

    def __init__(self, episodes, rng):
        self.rng = rng
        self.eligible = []
        for episode in episodes:
            frames = np.flatnonzero(episode['measured_return_valid'])
            if len(frames):
                self.eligible.append((episode, frames))

    def attach(self, batch):
        size, length = batch['measured_return'].shape
        width = batch['dyn/deter'].shape[-1] + int(np.prod(batch['dyn/stoch'].shape[2:]))
        features = np.zeros((size, length, width), np.float32)
        targets = np.zeros((size, length), np.float32)
        valid = np.zeros((size, length), bool)
        # The learner consumes the last column for this auxiliary only. Targets and
        # features always refer to one physical frame, separate from the model windows.
        if self.eligible:
            for row, index in enumerate(self.rng.integers(len(self.eligible), size=size)):
                episode, frames = self.eligible[index]
                frame = frames[self.rng.integers(len(frames))]
                features[row, -1] = np.concatenate((
                    episode['dyn/deter'][frame], episode['dyn/stoch'][frame].reshape(-1)))
                targets[row, -1] = episode['measured_return'][frame]
                valid[row, -1] = True
        return {**batch, VALUE_SAMPLE_FEATURE: features,
                'measured_return': targets, 'measured_return_valid': valid}


class ReplayContext:
    """Refresh Dreamer's replay entries without editing observed experience.

    Official Agent.train returns posterior entries keyed by stepid. These must
    be written back before future samples, including across learner processes.
    IDs address records only and never enter the observation encoder.
    """
    def __init__(self, episodes, identities, previous=None, episode_weights=None):
        self.episodes = episodes
        self.identities = identities
        self.episode_weights = episode_weights
        self.lock = threading.Lock()
        self.locations = {}
        self.refreshed = 0
        self.restored = 0
        for e, identity in zip(episodes, identities, strict=True):
            n = len(e['reward'])
            ids = np.zeros((n,20),np.uint8)
            ids[:,:12] = np.frombuffer(hashlib.sha256(identity.encode()).digest()[:12],np.uint8)
            ids[:,12:] = np.arange(n,dtype='<u8').view(np.uint8).reshape(n,8)
            e['stepid'] = ids
            if previous:
                path = Path(previous)/(ids[0,:12].tobytes().hex()+'.npz')
                if path.exists():
                    with np.load(path) as z:
                        np.testing.assert_array_equal(z['stepid'],ids)
                        for k in z.files:
                            if k != 'stepid':
                                assert k.startswith(('enc/','dyn/','dec/')) and k in e
                                restored = z[k]
                                assert restored.shape == e[k].shape
                                e[k][:] = restored
                    self.restored += 1
            for t, sid in enumerate(ids):
                key = sid.tobytes()
                if key in self.locations:
                    raise ValueError('Replay step identities must be unique across episodes')
                self.locations[key] = (e,t)

    def sample(self, batch_size, length, rng, value_sampler=None):
        with self.lock:
            batch = sample_batch(self.episodes, batch_size, length, rng, self.episode_weights)
            return value_sampler.attach(batch) if value_sampler is not None else batch

    def update(self, outputs):
        if 'replay' not in outputs:
            return
        data = outputs['replay']
        ids = data['stepid'].reshape(-1,20)
        entries = {k:v.reshape((-1,*v.shape[2:])) for k,v in data.items() if k!='stepid'}
        if not all(k.startswith(('enc/','dyn/','dec/')) for k in entries):
            raise ValueError('Replay refresh may only change recurrent entries')
        with self.lock:
            for i,sid in enumerate(ids):
                e,t = self.locations[sid.tobytes()]
                for k,v in entries.items():
                    if not np.isfinite(v[i]).all():
                        raise ValueError('Nonfinite recurrent replay entry')
                    e[k][t] = v[i]
                self.refreshed += 1

    def save(self, directory, workers=1):
        if type(workers) is not int or workers < 1:
            raise ValueError('Context writer count must be a positive integer')
        directory = Path(directory)
        directory.mkdir()

        def snapshot(episode):
            name = episode['stepid'][0, :12].tobytes().hex() + '.npz'
            fields = {k: v for k, v in episode.items() if k == 'stepid' or k.startswith(('enc/', 'dyn/', 'dec/'))}
            return directory / name, fields

        def encode(episode):
            path, fields = snapshot(episode)
            stream = BytesIO()
            np.savez_compressed(stream, **fields)
            return path, stream.getvalue()

        with self.lock:
            if workers == 1:
                for episode in self.episodes:
                    path, fields = snapshot(episode)
                    np.savez_compressed(path, **fields)
                return
            # Bound compressed buffers and keep disk writes in the original episode order.
            remaining = iter(self.episodes)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                pending = deque(pool.submit(encode, e) for e in islice(remaining, workers))
                for episode in remaining:
                    path, data = pending.popleft().result()
                    pending.append(pool.submit(encode, episode))
                    path.write_bytes(data)
                while pending:
                    path, data = pending.popleft().result()
                    path.write_bytes(data)
