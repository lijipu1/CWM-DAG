#!/usr/bin/env python3
"""Measure recurrent-prefix truncation with identical scored-window noise.

This diagnostic changes no model, objective, or runtime. It compares the usual
33-frame intervention prefix with the entire causal observation prefix. Future
observations remain labels. Development cases do not select a checkpoint.
"""
from pathlib import Path
import argparse, hashlib, json, os, pickle, sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
import numpy as np
from src.wmrl import action_response as R, arrivals as A

HELD = {1006, 1012, 1018, 1024, 1054, 1060}


def causal_history(row):
    source = Path(row['metadata']['source'])
    done = json.loads((source.parent / 'done.json').read_text())
    runtime = Path(done['pair']) / 'controlled/runtime'
    lane_map = A.canonical_lane_lookup(json.loads((runtime / 'rl_contract.json').read_text())['lane_ids'])
    with np.load(runtime / 'rl_transitions.npz') as z:
        at = np.flatnonzero(np.isclose(z['time'], row['metadata']['time'], rtol=0, atol=1e-5))
        if len(at) != 1:
            raise ValueError('Missing causal boundary')
        end = int(at[0]) + 1
        action = z['action'][:end].astype(np.float32)
        lane = z['lane'][:end]
        values = dict(x=z['tokens'][:end], mask=z['mask'][:end], ctrl=z['controllable'][:end],
                      vid=z['vid'][:end], lane=np.where(lane >= 0, lane_map[np.maximum(lane, 0)], -1),
                      previous=np.concatenate([np.zeros_like(action[:1]), action[:-1]]))
    suffix = row['prefix_x'].shape[0]
    if end <= suffix:
        raise ValueError('No additional preceding history')
    for key, value in values.items():
        if not np.array_equal(value[-suffix:], row['prefix_' + key]):
            raise ValueError('The shared scored suffix changed: ' + key)
    return {key: value[:-suffix].astype(np.int32 if key in ('vid', 'lane') else np.float32)
            for key, value in values.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model', type=Path, required=True)
    ap.add_argument('--responses', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    train, train_manifest = R.load(args.responses, 'train')
    development, dev_manifest = R.load(args.responses, 'development')
    scale = R.motion_effect_normalization([r for r in train if r['metadata']['seed'] not in HELD], 20)
    data = args.model.read_bytes()
    model = pickle.loads(data)
    import jax
    import jax.numpy as jnp
    from src.wmrl import rssm_training as T
    p = jax.tree.map(jnp.asarray, model['params'])

    @jax.jit
    def evaluate(b, key):
        return R.response_loss(p, b, model['mean'], model['scale'], key, 20, False,
                               motion_effect_scale=scale, exact_projection_gradients=True)[1]

    @jax.jit
    def state(b, key):
        prefix = {k.removeprefix('prefix_'): v for k, v in b.items() if k.startswith('prefix_')}
        states, _ = T.posterior(p, prefix, model['mean'], model['scale'], jax.random.fold_in(key, 9311))
        return tuple(v[-1] for v in states)

    results = {}
    for split, rows in [('held_interventions', [r for r in train if r['metadata']['seed'] in HELD]),
                        ('development', development)]:
        groups = {}
        for row in rows:
            groups.setdefault((row['metadata']['source'], row['metadata']['time']), []).append(row)
        reports = []
        for index, (_, group) in enumerate(sorted(groups.items())):
            b = R.sample(group, np.arange(len(group)))
            full = dict(b)
            history = causal_history(group[0])
            full.update({'prefix_history_' + k: np.repeat(v[:, None], len(group), axis=1)
                         for k, v in history.items()})
            key = jax.random.key(97111 + index)
            short_metrics = jax.device_get(evaluate(b, key))
            full_metrics = jax.device_get(evaluate(full, key))
            short_state = jax.device_get(state(b, key))
            full_state = jax.device_get(state(full, key))
            mask = b['prefix_mask'][-1]
            differences = {name: float(np.sum((left-right)**2*mask[..., None]) /
                                       max(mask.sum()*left.shape[-1], 1))
                           for name, left, right in zip(('h_mse', 'z_mse'), short_state, full_state)}
            reports.append(dict(cases=len(group), source=group[0]['metadata']['source'],
                                prefix_frames=int(history['x'].shape[0]+33), state_difference=differences,
                                short={k: float(v) for k, v in short_metrics.items()},
                                full={k: float(v) for k, v in full_metrics.items()}))
            print(json.dumps(dict(split=split, group=index+1, groups=len(groups), **differences)), flush=True)
        totals = {mode: {k: float(sum(r['cases']*r[mode][k] for r in reports)/len(rows))
                         for k in reports[0][mode]} for mode in ('short', 'full')}
        results[split] = dict(cases=len(rows), groups=reports, metrics=totals)
        print(json.dumps(dict(split=split, metrics=totals)), flush=True)
    result = dict(results=results, model_sha256=hashlib.sha256(data).hexdigest(),
                  train_manifest=train_manifest, development_manifest=dev_manifest,
                  method='Identical last-33-frame posterior noise and mean-prior H20; entire causal prefix versus 33 frames',
                  fitting_or_selection=False, formal_acceptance_evaluated=False,
                  code_sha256={str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                               for path in [Path(__file__), *sorted((ROOT/'src/wmrl').glob('*.py'))]})
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
