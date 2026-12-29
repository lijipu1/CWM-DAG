#!/usr/bin/env python3
"""Quantify the exact two-window factual terminal-reward sampling objective.

Read original labels from every original/policy training episode and every
fitting intervention window. Enumerate all legal starts, without sampling or
outcome filtering. This is a label-distribution audit, not a model error audit,
an alternative acceptance score, or evidence of a causal training improvement.
"""
from pathlib import Path
import argparse, hashlib, importlib.util, json, os, sys, time
import numpy as np

TRAIN = set(range(1001, 1025)) | set(range(1049, 1061))
GROUPS = {
    'icv_terminal': ('cooperative', 'cooperative_square', 'tail'),
    'hdv_terminal': ('positive_probability',),
    'hdv_positive': ('amount', 'amount_square'),
}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def expectation(hist):
    """Exact E[(sum_a+sum_b)/max(count_a+count_b,1)], IID windows."""
    n = np.array(sorted(hist), np.float64)
    p = np.array([hist[int(k)]['probability'] for k in n])
    if not np.isclose(p.sum(), 1, atol=1e-10):
        raise ValueError('Window probabilities do not sum to one')
    kernel = (p[None] / np.maximum(n[:, None] + n[None], 1)).sum(1)
    expected_count = float(n @ p)
    nonempty = 1 - float(p[n == 0].sum()) ** 2
    stats = {}
    for key in next(iter(hist.values()))['sums']:
        s = np.array([hist[int(k)]['sums'][key] for k in n])
        actual = float(2 * s @ kernel)
        stats[key] = dict(batch_ratio_expectation=actual,
            conditional_on_nonempty_batch=actual / nonempty if nonempty else None,
            population_conditional_mean=float(s.sum() / expected_count) if expected_count else None)
    relative = 2 * expected_count * kernel
    return dict(window_empty_probability=float(p[n == 0].sum()),
        two_window_empty_probability=1 - nonempty, expected_events_per_window=expected_count,
        counts=[dict(count=int(k), probability=float(v),
                     event_relative_weight_vs_fixed_population_denominator=float(w) if k else None,
                     event_relative_weight_after_nonempty_normalization=float(w / nonempty) if k and nonempty else None)
                for k, v, w in zip(n, p, relative)], moments=stats)


def check_formula():
    # Independent exhaustive Cartesian product, including empty windows and
    # unequal sampling probabilities; also check an entirely empty role.
    counts = [0, 1, 2, 5]
    sums = [0., 7., -3., 20.]
    p = [.1, .2, .3, .4]
    hist = {n: dict(probability=w, sums={'v': w * s}) for n, w, s in zip(counts, p, sums)}
    exact = sum(p[i] * p[j] * (sums[i] + sums[j]) / max(counts[i] + counts[j], 1)
                for i in range(4) for j in range(4))
    got = expectation(hist)['moments']['v']['batch_ratio_expectation']
    if not np.isclose(got, exact, rtol=1e-13, atol=1e-13):
        raise AssertionError((got, exact))
    empty = expectation({0: dict(probability=1., sums={'v': 0.})})
    if empty['moments']['v']['population_conditional_mean'] is not None:
        raise AssertionError('Empty population must not be reported as a zero mean')
    return dict(cartesian_product_exact=exact, formula=got, empty_role_checked=True)


def frame_statistics(d, scale):
    if 'sampling_weight' in d and not np.array_equal(d['sampling_weight'], np.ones_like(d['sampling_weight'])):
        raise ValueError('Expected original uniform factual window sampling')
    terminal = (1 - d['survival']) * d['has'] * d['mask']
    icv = np.clip(d['x'][..., 12] + d['x'][..., 13], 0, 1)
    hdv = np.clip(d['x'][..., 14], 0, 1)
    target = d['token_reward'].astype(np.float64) / scale
    weights = dict(icv_terminal=terminal * icv, hdv_terminal=terminal * hdv,
                   hdv_positive=terminal * hdv * (target[..., 2] > 0))
    values = dict(cooperative=target[..., 0], cooperative_square=target[..., 0] ** 2,
                  tail=target[..., 1], positive_probability=(target[..., 2] > 0).astype(float),
                  amount=target[..., 2], amount_square=target[..., 2] ** 2)
    result = {}
    for group, weight in weights.items():
        if not np.isin(weight, [0, 1]).all():
            raise ValueError('Nonbinary type/terminal masks require a different exact count calculation')
        result[group] = dict(count=weight.sum(-1).astype(np.int64),
            sums={k: (values[k] * weight).sum(-1) for k in GROUPS[group]})
    return result


def window_statistics(frames, fixed=False):
    def take(v):
        if fixed:
            if len(v) != 32:
                raise ValueError('Intervention window is not length 32')
            return np.array([v[4:32].sum()])
        prefix = np.concatenate([[0], np.cumsum(v)])
        # Every legal length32 start, with its original four-frame burn-in.
        return prefix[32:] - prefix[4:-28]
    return {k: dict(count=take(v['count']), sums={s: take(x) for s, x in v['sums'].items()})
            for k, v in frames.items()}


def add(hist, windows, episode_probability):
    for group, values in windows.items():
        counts = values['count'].astype(np.int64)
        if not len(counts):
            raise ValueError('No legal factual window')
        probability = episode_probability / len(counts)
        h = hist.setdefault(group, {})
        for n in np.unique(counts):
            mask = counts == n
            row = h.setdefault(int(n), dict(probability=0., sums={k: 0. for k in GROUPS[group]}))
            row['probability'] += float(mask.sum() * probability)
            for key, value in values['sums'].items():
                row['sums'][key] += float(value[mask].sum() * probability)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--code', type=Path, required=True)
    ap.add_argument('--protocol', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    a = ap.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    if os.environ.get('JAX_PLATFORMS') != 'cpu':
        raise ValueError('CPU-only read-only audit required')
    protocol = json.loads(a.protocol.read_text())
    if protocol['factual_batch'] != 2 or protocol['schedule'] != 'alternate factual and response updates; factual old/new/intervention 2:1:1':
        raise ValueError('Unsupported factual schedule')
    sys.path.insert(0, str(a.code.resolve()))
    from src.wmrl import sequence_data as D, exit_support as ES
    trainer_path = a.code / 'scripts/wmrl_adapt_action_dynamics.py'
    spec = importlib.util.spec_from_file_location('frozen_trainer', trainer_path)
    trainer = importlib.util.module_from_spec(spec); spec.loader.exec_module(trainer)
    paths = [Path(__file__).resolve(), a.protocol.resolve(), trainer_path,
             *sorted((a.code / 'src/wmrl').glob('*.py'))]
    hashes = {str(p.resolve()): sha(p) for p in paths}
    result = dict(status='running', scope=__doc__, source_sha256=hashes, started_at=time.time(),
        code=str(a.code.resolve()), formula_verification=check_formula(), pools={},
        batch=2, length=32, burnin=4, target_scale=D.TOKEN_REWARD_SCALE.tolist(),
        interpretation='Exact expected training-label moments under the existing per-batch ratios; not predictions, gradient magnitudes, or proof that changing normalization improves validation',
        model_updated=False, actor_trained=False, formal_acceptance_evaluated=False)
    def save():
        tmp = a.output.with_suffix('.tmp'); tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n'); tmp.replace(a.output)
    save()
    try:
        for pool, expected in [('old', 1728), ('new', 864)]:
            root = Path(protocol['sources'][pool]); pairs = []; seen = set()
            for pattern in ('*/f*/penetration_*/seed_*', 'f*/penetration_*/seed_*'):
                for pair in sorted(root.glob(pattern)):
                    if pair.resolve() in seen: continue
                    seen.add(pair.resolve())
                    if not (pair/'controlled/runtime/rl_transitions.npz').is_file(): continue
                    if int(pair.name.split('_')[1]) in TRAIN: pairs.append(pair)
            if len(pairs) != expected or {int(p.name.split('_')[1]) for p in pairs} != TRAIN:
                raise ValueError('Incomplete factual training pool')
            hist = {}; records = []; starts = 0
            for i, pair in enumerate(pairs):
                runtime = pair/'controlled/runtime'
                inputs = [runtime/n for n in ('rl_transitions.npz', 'rl_vehicle_ids.json', 'conflict_gap_audit.json')]
                inputs += [pair/'paired_vehicle_deltas.csv', pair/'paired_comparison.json']
                inputs += [p for p in (runtime/'rl_contract.json', pair.parents[1]/'run_spec.json') if p.exists()]
                for p in inputs: hashes[str(p.resolve())] = sha(p)
                ES.validate_config(json.loads((runtime/'conflict_gap_audit.json').read_text())['config'])
                data = D.episode(pair, .4)
                stats = window_statistics(frame_statistics(data, D.TOKEN_REWARD_SCALE))
                count = len(stats['icv_terminal']['count']); starts += count
                add(hist, stats, 1 / len(pairs))
                records.append(dict(source=str(pair), seed=data['seed'], flow=data['flow'], penetration=data['penetration'],
                    legal_starts=count, observed_frames=len(data['x']),
                    mean_events_per_window={k: float(v['count'].mean()) for k, v in stats.items()}))
                del data, stats
                if (i+1) % 50 == 0:
                    print(json.dumps(dict(pool=pool, episodes=i+1, total=len(pairs))), flush=True)
            result['pools'][pool] = dict(episodes=len(pairs), legal_starts=starts, schedule_fraction=.5 if pool=='old' else .25,
                seeds=sorted(TRAIN), sampling='uniform episode, then uniform legal start; two IID windows per batch',
                groups={k: expectation(h) for k,h in hist.items()}, records=records)
            save()
        hist = {}; windows = []; manifests = {}
        roots = [protocol['sources']['intervention_windows'], *protocol['sources']['additional_intervention_windows']]
        for root_name in roots:
            root = Path(root_name); fitting, manifest = trainer.load_windows(root); manifests[root_name] = manifest
            for p in [root/'protocol.json', root/'manifest.json']: hashes[str(p.resolve())] = sha(p)
            rows = json.loads((root/'manifest.json').read_text())
            by_path = {str((root/r['path']).resolve()): r for r in rows}
            for p in fitting: windows.append((p, by_path[str(p.resolve())]))
        if len(windows) != 4144: raise ValueError('Incomplete original intervention fitting pool')
        records = []
        for i, (p, meta) in enumerate(windows):
            hashes[str(p.resolve())] = meta['sha256']
            with np.load(p) as z:
                data = {k: z[k] for k in ('x','mask','has','survival','token_reward','sampling_weight')}
            stats = window_statistics(frame_statistics(data, D.TOKEN_REWARD_SCALE), fixed=True)
            add(hist, stats, 1 / len(windows))
            records.append(dict(source=str(p), seed=meta['seed'], flow=meta['flow'], penetration=meta['penetration'],
                events={k: int(v['count'][0]) for k,v in stats.items()}))
            if (i+1) % 500 == 0: print(json.dumps(dict(pool='intervention', windows=i+1, total=len(windows))), flush=True)
        result['pools']['intervention'] = dict(windows=len(windows), manifests=manifests, schedule_fraction=.25,
            seeds=sorted(TRAIN-set(protocol['response_held_training_seeds'])),
            sampling='uniform fitting intervention window, two IID windows per batch; original held split retained',
            groups={k: expectation(h) for k,h in hist.items()}, records=records)
        for path, digest in hashes.items():
            if sha(path) != digest: raise ValueError('Audited input changed: '+path)
        result.update(status='complete', finished_at=time.time(), frozen_files_verified=len(hashes))
        save()
        print(json.dumps(dict(status='complete', pools={k:v['groups'] for k,v in result['pools'].items()})), flush=True)
    except BaseException as exc:
        result.update(status='failed', error=repr(exc)); save(); raise


if __name__ == '__main__':
    main()
