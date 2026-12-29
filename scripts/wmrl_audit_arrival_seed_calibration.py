#!/usr/bin/env python3
"""Full development arrival calibration with complete-seed paired uncertainty.

Uses the immutable cached inputs/targets and reconstructs episode boundaries
from their hashed source clocks. No parameters are fitted or checkpoints chosen.
"""
from pathlib import Path
import argparse, hashlib, json, sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from src.wmrl import arrivals as A
from scripts.wmrl_atomic_json import write


def paired_interval(reference, candidate, counts):
    rng = np.random.default_rng(71531)
    samples = rng.integers(len(counts), size=(10000, len(counts)))
    delta = (candidate-reference)[samples].sum(1)/counts[samples].sum(1)
    return np.quantile(delta, [.025, .975]).tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--facts', type=Path, required=True)
    parser.add_argument('--models', type=Path, nargs='+', required=True, help='Reference first, then all predeclared candidates')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    manifest_bytes = (args.facts/'manifest.json').read_bytes(); manifest = json.loads(manifest_bytes)
    if manifest['status'] != 'complete':
        raise ValueError('Complete factual cache required')
    models = {}
    for path in args.models:
        with np.load(path) as z:
            models[str(path)] = {k: z[k] for k in z.files}
        A.validate_model(models[str(path)])
    domains = {}
    for domain, expected in (('old', 576), ('new', 288)):
        cache = manifest['caches'][domain+'_development']; path = Path(cache['path'])
        if hashlib.sha256(path.read_bytes()).hexdigest() != cache['sha256']:
            raise ValueError('Factual cache changed')
        with np.load(path) as z:
            x, y, twenty = (z[k] for k in ('features', 'target', 'target20'))
        sources = [s for s in manifest['sources'] if s['domain'] == domain and s['split'] == 'development']
        if len(sources) != expected or {s['seed'] for s in sources} != set(range(1061, 1073)):
            raise ValueError('Complete reused development domain required')
        indices = []; offset = 0
        for source in sources:
            path = Path(source['path'])
            if hashlib.sha256(path.read_bytes()).hexdigest() != source['sha256']:
                raise ValueError('Factual episode changed')
            with np.load(path) as z:
                frames = len(z['time'])-20
            if frames < 1:
                raise ValueError('Incomplete episode')
            indices.append((source['seed'], offset, offset+frames)); offset += frames
        if offset != len(x) or offset != cache['frames']:
            raise ValueError('Cached episode boundaries mismatch')
        outputs = {}
        for name, model in models.items():
            sums = {seed: np.zeros(3) for seed in range(1061, 1073)}
            predicted = np.zeros(24); actual = np.zeros(24)
            for seed, start, end in indices:
                for at in range(start, end, 16384):
                    last = min(at+16384, end)
                    rate = A.rates(model, x[at:last]).astype(np.float64)
                    target = y[at:last]; target20 = twenty[at:last]
                    sums[seed] += [np.sum(rate-target*np.log(rate)), np.sum((20*rate-target20)**2), 24*len(rate)]
                    predicted += rate.sum(0); actual += target.sum(0)
            totals = np.sum(list(sums.values()), axis=0)
            outputs[name] = dict(nll=float(totals[0]/totals[2]), constant_current_rate_h20_mse=float(totals[1]/totals[2]),
                seed_sums={str(s): v.tolist() for s, v in sums.items()}, expected_arrivals=predicted.tolist(),
                actual_arrivals=actual.tolist(), expected_over_actual_by_group=np.divide(predicted, actual, out=np.zeros(24), where=actual>0).tolist(),
                zero_actual_groups=np.flatnonzero(actual == 0).tolist())
            print(json.dumps(dict(domain=domain, model=name, nll=outputs[name]['nll'])), flush=True)
        baseline = np.array(list(outputs[str(args.models[0])]['seed_sums'].values()))
        for row in outputs.values():
            values = np.array(list(row['seed_sums'].values()))
            np.testing.assert_array_equal(values[:, 2], baseline[:, 2])
            row['nll_difference_interval95_whole_seed'] = paired_interval(baseline[:, 0], values[:, 0], baseline[:, 2])
            row['constant_rate_h20_mse_difference_interval95_whole_seed'] = paired_interval(baseline[:, 1], values[:, 1], baseline[:, 2])
        domains[domain] = dict(episodes=len(indices), frames=len(x), models=outputs)
    write(args.output, dict(scope='Full already-reused development facts; no training, selection or joint qualification',
        factual_manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
        model_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in args.models},
        source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in
                       [Path(__file__), ROOT/'src/wmrl/arrivals.py', ROOT/'scripts/wmrl_atomic_json.py']},
        domains=domains, bootstrap_draws=10000, bootstrap_seed=71531,
        independent_unit='whole seed across all scenario episodes', formal_acceptance_evaluated=False))


if __name__ == '__main__':
    main()
