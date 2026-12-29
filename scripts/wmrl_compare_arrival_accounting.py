#!/usr/bin/env python3
"""Compare complete fixed-world arrival audits without treating action siblings as independent.

These are training-pool response diagnostics, including intervention-held seeds.
They neither certify the world model nor replace independent development gates.
"""
from pathlib import Path
import argparse, hashlib, json, sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from scripts.wmrl_atomic_json import write

HELD = {1006, 1012, 1018, 1024, 1054, 1060}


def index(report):
    if report['status'] != 'complete':
        raise ValueError('Only complete audits may be compared')
    result = {}
    for row in report['cases']:
        key = (row['domain'], row['source'], row['time'], row['name'])
        if key in result:
            raise ValueError('Duplicate case')
        for field in ('predicted_effect', 'true_effect'):
            value = np.asarray(row[field], np.float64)
            if value.shape != (3, 24) or not np.isfinite(value).all():
                raise ValueError('Invalid complete movement/type accounting')
            np.testing.assert_allclose(value[0]-value[1], value[2], atol=1e-6, rtol=1e-6)
        mse = np.mean((np.asarray(row['predicted_effect'])-row['true_effect'])**2, axis=-1)
        np.testing.assert_allclose(mse, row['effect_mse'], atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(np.mean(np.asarray(row['true_effect'])**2, axis=-1), row['zero_mse'])
        result[key] = row
    return result


def summarize(reference, candidate):
    for key in ('model_sha256', 'source_sha256', 'manifests', 'components'):
        if reference[key] != candidate[key]:
            raise ValueError('Incompatible audit: '+key)
    left, right = index(reference), index(candidate)
    if left.keys() != right.keys():
        raise ValueError('Incomplete matched case pool')
    for key in left:
        for field in ('seed', 'flow', 'option', 'true_effect', 'zero_mse', 'true_departures_per_branch'):
            if left[key][field] != right[key][field]:
                raise ValueError('Changed case target: '+field)
    groups = {}
    for domain in sorted({key[0] for key in left}):
        groups[domain] = {}
        for split in ('fitting', 'intervention_held'):
            keys = [key for key in sorted(left) if key[0] == domain
                    and ((left[key]['seed'] in HELD) == (split == 'intervention_held'))]
            if not keys:
                continue
            seeds = sorted({left[key]['seed'] for key in keys})
            # Whole-seed resampling retains every correlated action and clock.
            sums = np.array([[np.sum([left[k]['effect_mse'] for k in keys if left[k]['seed'] == s], axis=0),
                              np.sum([right[k]['effect_mse'] for k in keys if left[k]['seed'] == s], axis=0)]
                             for s in seeds])
            counts = np.array([sum(left[k]['seed'] == s for k in keys) for s in seeds])
            rng = np.random.default_rng(71337)
            sample = rng.integers(len(seeds), size=(10000, len(seeds)))
            draws = sums[sample].sum(1)/counts[sample].sum(1)[:, None, None]
            mean = sums.sum(0)/len(keys)
            groups[domain][split] = dict(cases=len(keys), seeds=seeds,
                reference_mse=mean[0].tolist(), candidate_mse=mean[1].tolist(),
                zero_mse=np.mean([left[k]['zero_mse'] for k in keys], axis=0).tolist(),
                candidate_minus_reference=(mean[1]-mean[0]).tolist(),
                whole_seed_paired_difference_interval95=np.quantile(draws[:, 1]-draws[:, 0], [.025, .975], axis=0).tolist(),
                reference_overflow=sum(left[k]['overflow'] for k in keys),
                candidate_overflow=sum(right[k]['overflow'] for k in keys),
                reference_departure_sum=np.sum([left[k]['predicted_departures_per_branch'] for k in keys], axis=0).tolist(),
                candidate_departure_sum=np.sum([right[k]['predicted_departures_per_branch'] for k in keys], axis=0).tolist())
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--candidates', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    files = [args.reference, *args.candidates]
    payloads = {str(p): p.read_bytes() for p in files}
    reference = json.loads(payloads[str(args.reference)])
    results = {str(p): summarize(reference, json.loads(payloads[str(p)])) for p in args.candidates}
    write(args.output, dict(scope='Matched full training-pool eight-draw diagnostics; not formal qualification',
        input_sha256={name: hashlib.sha256(data).hexdigest() for name, data in payloads.items()},
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        bootstrap_draws=10000, bootstrap_seed=71337, bootstrap_unit='whole seed including all actions/clocks',
        components=reference['components'], comparisons=results, formal_acceptance_evaluated=False))
    print(json.dumps(results), flush=True)


if __name__ == '__main__':
    main()
