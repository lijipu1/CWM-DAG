"""Use completed single-encounter comparisons as an auxiliary preference for the existing timing action."""
from pathlib import Path
import json

import numpy as np

from src.wmrl.dreamer_traffic import COST_WEIGHTS, REWARD_FACTOR, validate_training_replay
from src.wmrl.paired_rollout import sha


FEATURE = 'timing_preference_start'
DIRECTION = 'timing_preference_direction'
THRESHOLD = 'timing_preference_threshold'
WEIGHT = 'timing_preference_weight'
TARGET = 'timing_preference_measured_request'
FIELDS = (FEATURE, DIRECTION, THRESHOLD, WEIGHT, TARGET)


def prepare(spec, checkpoint, updates):
    report = Path(spec['isolated_timing_comparisons'])
    if sha(report) != spec['isolated_timing_sha256']:
        raise ValueError('The measured action preferences differ from the registered comparisons')
    data = json.loads(report.read_text())
    if data['blind_used'] or data['formal_acceptance']:
        raise ValueError('Action preferences are restricted to training demand')
    samples = {1: [], -1: []}
    option_rows = {1: [], -1: []}
    inventory = []
    parent = sha(checkpoint)
    for row_number, row in enumerate(data['rows']):
        if row['seed'] not in spec['train_seeds'] or row['seed'] in spec['dev_seeds'] or row['checkpoint_sha256'] != parent:
            raise ValueError('Mismatched behavior checkpoint or training demand')
        paths = [Path(row[k]) for k in ('base', 'changed')]
        meta = [json.loads((p/'replay.json').read_text()) for p in paths]
        for index, (p, m) in enumerate(zip(paths, meta)):
            if (m['seed'] != row['seed'] or m['behavior_checkpoint_sha256'] != parent or m['auxiliary_likelihood_source']
                    or sha(p/'replay.npz') != row['replay_hashes'][index]):
                raise ValueError('Unverified single-encounter interaction')
        if (meta[1].get('behavior_exploration') != 'single_observed_priority_encounter'
                or meta[0]['policy_rng']['start'] != meta[1]['policy_rng']['start']
                or sha(paths[0]/'pair/demand/traffic.rou.xml') != sha(paths[1]/'pair/demand/traffic.rou.xml')):
            raise ValueError('Single-encounter branches must share the real demand and behavior stream')
        entry = dict(seed=row['seed'], variant=row['variant'], level=row['level'], ordinal=row['ordinal'])
        inventory.append(entry)
        first = row['first_changed_frame']
        if first is None or not all(x['complete_and_safe'] for x in row['counts']):
            entry['used'] = False
            entry['reason'] = 'no changed request' if first is None else 'incomplete or unsafe comparison'
            continue
        for m in meta:
            validate_training_replay(m, spec['train_seeds'], spec.get('rl_delay_reference', 'receding_v2'))
        gain = float(COST_WEIGHTS @ (np.array(meta[0]['completed_trip_costs']) - meta[1]['completed_trip_costs']))
        if not np.isfinite(gain) or not np.isclose(gain, row['whole_episode_weighted_saved_s'], atol=1e-6):
            raise ValueError('Option label disagrees with completed trips')
        # SUMO reports time loss to hundredths of a second. Exact ties provide no preference.
        if abs(gain) < 1e-7:
            entry.update(used=False, reason='tied measured returns')
            continue
        with np.load(paths[0]/'replay.npz', allow_pickle=False) as a, np.load(paths[1]/'replay.npz', allow_pickle=False) as b:
            for k in ('dyn/deter','dyn/stoch','tokens','lane','mask','control'):
                if not np.array_equal(a[k][first], b[k][first]):
                    raise ValueError('The compared options lack a common factual decision state')
            factual = [src['executed_residual'][first] for src in (a,b)]
            diff = factual[1][:,1] - factual[0][:,1]
            chosen = np.abs(diff) > 1e-7
            if not chosen.any() or not np.all(a['control'][first,chosen]) or not np.array_equal(factual[0][:,0],factual[1][:,0]):
                raise ValueError('The single encounter must differ on authorized timing only')
            value = [x['reward'].sum(dtype=np.float64) for x in (a,b)]
            if not np.isclose((value[1]-value[0])/REWARD_FACTOR, gain, atol=5e-4):
                raise ValueError('Incremental rewards do not reconcile with completed option outcomes')
            feature = np.concatenate((a['dyn/deter'][first], a['dyn/stoch'][first].reshape(-1))).astype(np.float32)
        direction = np.where(chosen, np.sign(gain * diff), 0.).astype(np.float32)
        middle = np.clip((factual[0][:,1]+factual[1][:,1])*.5, -1.+1e-6, 1.-1e-6)
        cut = np.where(chosen, np.arctanh(middle), 0.).astype(np.float32)
        sign = 1 if gain > 0 else -1
        winner = factual[1] if gain > 0 else factual[0]
        target = np.where(chosen, winner[:,1], 0.).astype(np.float32)
        samples[sign].append((feature,direction,cut,np.float32(min(abs(gain),2.)/2.),target))
        option_rows[sign].append(row_number)
        entry.update(used=True, saved_weighted_seconds=gain, slots=int(chosen.sum()), first_changed_frame=first)
    if not all(samples.values()):
        raise ValueError('Both superior baseline options and superior delayed options are needed to compare timing choices')
    metadata = dict(report_sha256=sha(report), behavior_checkpoint_sha256=parent,
                    beneficial=len(samples[1]), adverse=len(samples[-1]), inventory=inventory,
                    sampling='equal option-outcome signs, uniform measured encounter within sign')
    rng = np.random.default_rng([spec['model_seed'], int(updates), 1171])
    if 'isolated_timing_slot_encodings' not in spec:
        return PreferenceSamples(samples, rng), metadata
    path = Path(spec['isolated_timing_slot_encodings'])
    if sha(path) != spec['isolated_timing_slot_encodings_sha256']:
        raise ValueError('The registered slot encoding manifest changed')
    variants, summary = verified_slot_variants(path, data['rows'], option_rows, samples, metadata)
    metadata['slot_augmentation'] = summary
    # Keep all stochastic draws of physical options identical to the unaugmented learner.
    rotation_rng = np.random.default_rng([spec['model_seed'], int(updates), 1187])
    return PreferenceSamples(samples, rng, variants, rotation_rng), metadata


def verified_slot_variants(path, rows, option_rows, samples, metadata):
    record = json.loads(path.read_text())
    if (record['panel'] != 'training' or record['physical_sha256'] != metadata['report_sha256']
            or record['recurrent_checkpoint'] != metadata['behavior_checkpoint_sha256']
            or sha(record['artifact']) != record['sha256']):
        raise ValueError('Slot augmentation requires matched encodings of the original training trajectories')
    names = ('feature', 'direction', 'cut', 'weight', 'target')
    with np.load(record['artifact'], allow_pickle=False) as stored:
        arrays = [stored[name] for name in names]
    if any(len(a) != len(record['records']) or not np.isfinite(a).all() for a in arrays):
        raise ValueError('Incomplete or nonfinite re-encoded training examples')
    eligible = {index: sample for sign in option_rows for index, sample in zip(option_rows[sign], samples[sign], strict=True)}
    grouped = {index: {} for index in eligible}
    occupied_by_row = {}
    for i, item in enumerate(record['records']):
        index, shift = item['row'], item['rotation']
        if index not in eligible:
            raise ValueError('Rotated label lacks an eligible physical comparison')
        factual, row = eligible[index], rows[index]
        occupied = np.array(item['occupied'], dtype=np.int32)
        if (not len(occupied) or np.any(occupied < 0) or np.any(occupied >= len(factual[1]))
                or not np.array_equal(np.unique(occupied), occupied) or not 0 <= shift < len(occupied)
                or shift in grouped[index] or occupied_by_row.setdefault(index, item['occupied']) != item['occupied']):
            raise ValueError('Invalid or duplicate vehicle-slot permutation')
        if (item['seed'] != row['seed'] or item['tick'] != row['first_changed_frame']
                or item['base_replay_sha256'] != row['replay_hashes'][0]
                or not np.isclose(item['whole_trip_saved_s'], row['whole_episode_weighted_saved_s'], atol=1e-7)):
            raise ValueError('Rotated physical action or its return differs from the measured comparison')
        order = np.arange(len(factual[1]))
        order[occupied] = np.roll(occupied, shift)
        variant = tuple(array[i] for array in arrays)
        if (variant[0].shape != factual[0].shape or variant[3] != factual[3]
                or any(not np.array_equal(variant[j], factual[j][order]) for j in (1, 2, 4))
                or item['output_slots'] != np.flatnonzero(variant[1]).tolist()):
            raise ValueError('Re-indexing must preserve every measured option and its authorized targets')
        if shift == 0 and not np.allclose(variant[0], factual[0], rtol=3e-5, atol=3e-5):
            raise ValueError('Replaying original indices must reproduce the measured RSSM posterior')
        grouped[index][shift] = variant
    for index, options in grouped.items():
        if index not in occupied_by_row or set(options) != set(range(len(occupied_by_row[index]))):
            raise ValueError('Each physical option must include all registered rotations and the original')
    variants = {sign: [[grouped[i][j] for j in range(len(grouped[i]))] for i in ids]
                for sign, ids in option_rows.items()}
    summary = dict(manifest_sha256=sha(path), artifact_sha256=record['sha256'], physical_options=len(eligible),
                   encodings=len(record['records']), sampling='uniform slot rotation within the already selected physical option')
    return variants, summary


class PreferenceSamples:
    def __init__(self, samples, rng, variants=None, rotation_rng=None):
        self.samples = samples
        self.rng = rng
        self.variants = variants
        self.rotation_rng = rotation_rng

    def attach(self, batch):
        size, length = batch['reward'].shape
        rows = []
        for sign in self.rng.choice((-1, 1), size=size):
            index = self.rng.integers(len(self.samples[sign]))
            if self.variants is None:
                rows.append(self.samples[sign][index])
            else:
                options = self.variants[sign][index]
                rows.append(options[self.rotation_rng.integers(len(options))])
        result=dict(batch)
        for field, data in zip(FIELDS, map(np.stack, zip(*rows))):
            values=np.zeros((size,length,*data.shape[1:]),dtype=data.dtype)
            values[:,-1]=data
            result[field]=values
        return result


def timing_logits(policy, features):
    """Read the original continuous policy mean before its tanh, with no extra network or parameters."""
    import embodied.jax
    import ninjax as nj
    from embodied.jax import nets

    hidden = policy.mlp(features)
    head = policy.head
    with nj.scope(head.path, absolute=True):
        residual = head.sub('residual',embodied.jax.Head,head.spaces['residual'],head.outputs['residual'],**head.kw)
    if residual.impl != 'bounded_normal':
        raise ValueError('Timing preference requires the bounded-normal Dreamer policy')
    with nj.scope(residual.path, absolute=True):
        mean = residual.sub('mean',nets.Linear,residual.space.shape,**residual.kw)
    return mean(hidden)[...,1]


def measured_action_error(raw, target, xp):
    # At a clipped endpoint, multiple logits produce the same physical request.
    # The endpoint tolerance corresponds to at most 0.00024 s of positive delay.
    limit = 1.0 - 1e-4
    difference = raw - xp.arctanh(xp.clip(target, -limit, limit))
    difference = xp.where(target >= limit, xp.minimum(difference, 0.0), difference)
    difference = xp.where(target <= -limit, xp.maximum(difference, 0.0), difference)
    squared = xp.square(difference)
    return squared / (xp.sqrt(1.0 + squared) + 1.0)


def loss(agent, obs, *, measured_action=False):
    import jax
    import jax.numpy as jnp

    feature=jax.lax.stop_gradient(obs[FEATURE][:,-1])
    raw=timing_logits(agent.pol.policy, feature)
    direction=obs[DIRECTION][:,-1]
    active=direction!=0
    margin=direction*(raw-obs[THRESHOLD][:,-1])
    count = jnp.maximum(active.sum(), 1)
    metrics = dict(eligible_slots=active.sum(), mean_margin=jnp.where(active,margin,0).sum()/count,
                   correct_fraction=jnp.where(active,margin>0,False).sum()/count)
    if measured_action:
        target = jax.lax.stop_gradient(obs[TARGET][:,-1])
        error = measured_action_error(raw, target, jnp)
        metrics['request_mae'] = jnp.where(active, jnp.abs(jnp.tanh(raw)-target), 0).sum()/count
    else:
        error = jax.nn.softplus(-margin)
    per_option = jnp.where(active, error, 0).sum(-1) / jnp.maximum(active.sum(-1), 1)
    return (obs[WEIGHT][:,-1] * per_option).mean(), metrics
