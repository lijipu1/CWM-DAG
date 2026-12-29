#!/usr/bin/env python3
"""Measure absolute-state versus paired-effect gradient interaction on fitting data.

All current response terms and both latent modes are evaluated. Optional
isolated first-Adam updates are discarded; no saved model or continuing
optimizer changes. This cannot infer factual-objective interference.
"""
from pathlib import Path
import argparse, hashlib, json, os, pickle, sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from scripts.wmrl_atomic_json import write


def summarize(gradients):
    g = np.asarray(gradients, np.float64)
    if g.ndim != 3 or g.shape[1] != 2 or not np.isfinite(g).all():
        raise ValueError('Expected finite batch/task/parameter gradients')
    norms = np.linalg.norm(g, axis=-1)
    dots = np.sum(g[:, 0]*g[:, 1], axis=-1)
    mean = g.mean(0); mn = np.linalg.norm(mean, axis=-1)
    total = g.sum(1)
    return dict(mean_task_gradient_norms=mn.tolist(),
        mean_gradient_cosine=float(mean[0]@mean[1]/max(mn.prod(), 1e-20)),
        mean_batch_gradient_norms=norms.mean(0).tolist(),
        batch_cosine_quantiles=np.quantile(dots/np.maximum(norms.prod(-1), 1e-20), [0, .25, .5, .75, 1]).tolist(),
        fraction_conflicting_batches=float((dots < 0).mean()),
        fraction_combined_raw_descent_increases_effect=float((np.sum(total*g[:, 1], axis=-1) < 0).mean()),
        fraction_combined_raw_descent_increases_absolute=float((np.sum(total*g[:, 0], axis=-1) < 0).mean()),
        interpretation='First-order raw-gradient directions at fixed parameters, not Adam steps or held performance')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', type=Path, nargs='+', required=True)
    parser.add_argument('--responses', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--probe-absolute-weights',type=float,nargs='*',default=[],
        help='Optional isolated first-Adam probes; no continuing optimizer or saved model update')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '2':
        raise ValueError('Explicit GPU2 execution required')
    if any(not np.isfinite(w) or w<0 for w in args.probe_absolute_weights):
        raise ValueError('Invalid probe weights')
    from src.wmrl import action_response as R, response_sampling as S, rssm_training as T
    import jax
    import jax.numpy as jnp
    import optax
    held = {1006, 1012, 1018, 1024, 1054, 1060}; rows = []; manifests = {}
    for path in args.responses:
        cases, manifests[str(path)] = R.load(path, 'train')
        rows.extend(r for r in cases if r['metadata']['seed'] not in held)
    scale = R.motion_effect_normalization(rows, 20); sampling = S.training_statistics(rows, 20)
    files = [Path(__file__), ROOT/'scripts/wmrl_atomic_json.py', *sorted((ROOT/'src/wmrl').glob('*.py'))]
    hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    results = {}
    for path in args.models:
        data = path.read_bytes(); model = pickle.loads(data)
        params = jax.tree.map(jnp.asarray, model['params'])

        def objectives(p, batch, key):
            value = jnp.zeros(2); original = jnp.asarray(0.)
            for stochastic in (False, True):
                total, m = R.response_loss(p, batch, model['mean'], model['scale'], key, 20,
                    stochastic, False, scale, True)
                absolute = m['physical']+m['control']+.2*m['survival']
                paired = 5*m['effect']+m['control_effect']+m['motion_effect']
                value += .5*jnp.stack([absolute, paired]); original += .5*total
            return value, (value, original)

        derivative = jax.jit(jax.jacrev(objectives, has_aux=True))
        evaluate = jax.jit(lambda p,b,k:objectives(p,b,k)[0])
        optimizer = optax.chain(optax.clip_by_global_norm(10),optax.adam(3e-5))
        initial_optimizer = optimizer.init(params)
        @jax.jit
        def first_update(gradient,weight):
            combined={k:jnp.zeros_like(v[0]) if T.outcome_readout(k) else weight*v[0]+v[1]
                      for k,v in gradient.items()}
            updates,_=optimizer.update(combined,initial_optimizer,params)
            updates={k:jnp.zeros_like(v) if T.outcome_readout(k) else v for k,v in updates.items()}
            return optax.apply_updates(params,updates)
        rng = np.random.default_rng(71441); vectors = []; details = []
        for i in range(32):
            indices, importance = S.sample(rng, len(rows), sampling['active_indices'], 8)
            batch = R.sample(rows, indices)
            batch.update(sampling_importance=importance, loss_denominators=sampling['mean_denominators'])
            gradient, (losses, original) = jax.device_get(derivative(params, batch, jax.random.key(71441+i)))
            np.testing.assert_allclose(losses.sum(), original, rtol=2e-6, atol=1e-7)
            vectors.append(np.concatenate([gradient[k].reshape(2, -1) for k in sorted(gradient)
                                           if not T.outcome_readout(k)], axis=-1))
            probes={}
            for weight in args.probe_absolute_weights:
                candidate=first_update(gradient,weight)
                after=np.asarray(evaluate(candidate,batch,jax.random.key(71441+i)))
                if not np.isfinite(after).all():raise ValueError('Nonfinite isolated step')
                probes[str(weight)]=after.tolist()
            details.append(dict(batch=i, losses=losses.tolist(), isolated_first_adam_losses=probes,
                cases=[rows[int(j)]['metadata'] for j in indices]))
            if (i+1) % 8 == 0:
                print(json.dumps(dict(model=str(path), batches=i+1)), flush=True)
        probes={}
        for weight in args.probe_absolute_weights:
            before=np.array([r['losses'] for r in details]);after=np.array([r['isolated_first_adam_losses'][str(weight)] for r in details])
            probes[str(weight)]=dict(mean_before=before.mean(0).tolist(),mean_after=after.mean(0).tolist(),
                fraction_improved_each_task=(after<before).mean(0).tolist(),fraction_both_improved=float(np.all(after<before,axis=-1).mean()))
        results[str(path)] = dict(model_sha256=hashlib.sha256(data).hexdigest(),
            summary=summarize(vectors),isolated_first_adam_probes=probes,batches=details)
        del derivative,evaluate,first_update,initial_optimizer,vectors,params
        jax.clear_caches()
    if any(hashlib.sha256((ROOT/n).read_bytes()).hexdigest() != h for n, h in hashes.items()):
        raise ValueError('Source changed')
    write(args.output, dict(scope='32 fixed batch8 samples, fitting only; full H20/BPTT with shared latent draws; optional isolated first-Adam probes only, no continuing optimizer or saved model update',
        source_sha256=hashes, manifests=manifests, sampling_seed=71441,
        tasks=['physical + control + 0.2 survival', '5 state effect + control effect + standardized motion effect'],
        excludes_frozen_outcome_gradients=True, model_updated=False, formal_acceptance_evaluated=False,
        models=results))
    print(json.dumps({p: r['summary'] for p, r in results.items()}), flush=True)


if __name__ == '__main__':
    main()
