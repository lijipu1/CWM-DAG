#!/usr/bin/env python3
"""Measure full-fitting-population units of common and differential path targets.

The current common-position auxiliary divides a sum of branch errors by an
action-difference RMS. Enumerate the same4144 fitting cases to measure the RMS
of the actual sum target, retaining the complete paired-population denominator.
Reproduce all original effect statistics first. No loss, gradient, model, gate
or inference changes here; measured units alone do not prove an improvement.
"""
from pathlib import Path
import argparse, gc, hashlib, json, os, sys
import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ('code', 'protocol', 'output'):
        ap.add_argument('--' + name, type=Path, required=True)
    a = ap.parse_args()
    for name, value in vars(a).items():
        setattr(a, name, value.resolve())
    if a.output.exists():
        raise FileExistsError(a.output)
    if os.environ.get('JAX_PLATFORMS') != 'cpu':
        raise ValueError('CPU-only target statistics required')
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    protocol = json.loads(a.protocol.read_text())
    files = [Path(__file__).resolve(), a.protocol, *sorted((a.code / 'src/wmrl').glob('*.py'))]
    hashes = {str(p): sha(p) for p in files}
    for name, digest in protocol['code_sha256'].items():
        if sha(a.code / name) != digest:
            raise ValueError('Original training code changed')
    sys.path.insert(0, str(a.code))
    from src.wmrl import action_response as R, path_progress as PP
    if Path(R.__file__).resolve() != a.code / 'src/wmrl/action_response.py':
        raise ValueError('Wrong frozen model source')
    held = set(protocol['response_held_training_seeds'])
    if protocol['inside_path_effect_statistics']['cases'] != 4144:
        raise ValueError('Original complete fitting population required')
    accum = {k: np.zeros(20, np.float64) for k in
             ('effect_squared', 'sum_squared', 'mean_squared', 'paired_count', 'inside_count', 'censored_squared')}
    result = dict(status='running', scope=__doc__, source_sha256=hashes, domains={},
                  cases=0, total_source_cases=0, model_updated=False, training_changed=False,
                  target_scope='Observed two-substep reconstructed coordinates; future labels only, never forecast inputs',
                  joint_qualified=False)
    def save():
        tmp = a.output.with_suffix('.tmp')
        tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
        tmp.replace(a.output)
    save()
    try:
        for source in protocol['sources']['responses'] + protocol['sources']['additional_training_responses']:
            rows, manifest = R.load(source, 'train', path_progress=True, exit_support=True)
            if manifest != protocol['response_manifest'][source]:
                raise ValueError('Complete original response manifest changed')
            hashes.update(manifest['source_sha256'])
            result['total_source_cases'] += len(rows)
            fitting = [row for row in rows if row['metadata']['seed'] not in held]
            for row in fitting:
                initial = row['prefix_mask'][-1]
                known = row['prefix_progress'][-1, :, 1] > .5
                memory = np.stack([row['prefix_progress'][-1]] * 2)
                for t in range(20):
                    raw = row['target_x'][t + 1]; alive = row['target_alive'][t + 1]
                    memory = PP.advance(memory, raw, alive, .4, np)
                    common = initial * alive[0] * alive[1]
                    inside = common * known * (raw[0, :, 18] > .5) * (raw[1, :, 18] > .5)
                    left = memory[0, :, 0].astype(np.float64)
                    right = memory[1, :, 0].astype(np.float64)
                    accum['effect_squared'][t] += np.sum((right - left)**2 * inside)
                    accum['sum_squared'][t] += np.sum((right + left)**2 * inside)
                    accum['mean_squared'][t] += np.sum(((right + left) / 2)**2 * inside)
                    accum['paired_count'][t] += common.sum()
                    accum['inside_count'][t] += inside.sum()
                    accum['censored_squared'][t] += np.sum((raw[1, :, 15].astype(np.float64) - raw[0, :, 15])**2 * inside)
            result['cases'] += len(fitting)
            result['domains'][source] = dict(total_cases=len(rows), fitting_cases=len(fitting),
                                             fitting_seeds=sorted({r['metadata']['seed'] for r in fitting}))
            save(); print(json.dumps(dict(source=source, fitting_cases=len(fitting))), flush=True)
            del rows, fitting; gc.collect()
        if result['cases'] != 4144 or result['total_source_cases'] != 4968:
            raise ValueError('Incomplete original population')
        old = protocol['inside_path_effect_statistics']
        for name, original in [('effect_squared', 'inside_effect_squared'),
                               ('paired_count', 'paired_counts'), ('inside_count', 'inside_counts'),
                               ('censored_squared', 'censored_distance_effect_squared')]:
            np.testing.assert_array_equal(accum[name], np.asarray(old[original]))
        effect = np.maximum(np.sqrt(accum['effect_squared'] / accum['paired_count']), .1 / 100).astype(np.float32)
        np.testing.assert_array_equal(effect, np.asarray(old['scale'], np.float32))
        np.testing.assert_array_equal(accum['sum_squared'], accum['mean_squared'] * 4)
        # A sum of two positions has the sum of their original0.1m resolutions.
        common = np.maximum(np.sqrt(accum['sum_squared'] / accum['paired_count']), .2 / 100).astype(np.float32)
        result.update(original_effect_statistics_exact=True,
                      statistics={k: v.tolist() for k, v in accum.items()},
                      original_effect_scale=effect.tolist(), common_sum_scale=common.tolist(),
                      implied_fixed_common_gradient_weight=(effect.astype(np.float64) / common)**2,
                      normalization='RMS of each actual target over the complete paired fitting population; original inside mask, known-origin mask and case repetition retained')
        result['implied_fixed_common_gradient_weight'] = result['implied_fixed_common_gradient_weight'].tolist()
        if any(sha(path) != digest for path, digest in hashes.items()):
            raise ValueError('Fixed statistical input changed')
        result.update(status='complete', frozen_files_verified=len(hashes)); save()
        print(json.dumps(dict(status='complete', cases=result['cases'], common_sum_scale_m=(common * 100).tolist())))
    except BaseException as error:
        result.update(status='failed', error=repr(error)); save(); raise


if __name__ == '__main__':
    main()
