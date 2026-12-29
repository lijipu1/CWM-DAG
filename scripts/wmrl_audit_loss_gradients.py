#!/usr/bin/env python3
"""Measure interference between full response objectives on fitting cases only.

No optimizer or checkpoint is changed. Control and all remaining objectives sum
to the original response loss, including both latent modes and full H20 BPTT.
"""
from pathlib import Path
import argparse, hashlib, json, os, pickle, sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model', type=Path, required=True)
    ap.add_argument('--responses', type=Path, nargs='+', required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--stratified',action='store_true',help='Use the corrected response sampler and fixed fitting denominators')
    args = ap.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    sources = {str(path.relative_to(ROOT)): path.read_bytes()
               for path in [Path(__file__),ROOT/'scripts/wmrl_response_projection.py', *sorted((ROOT/'src/wmrl').glob('*.py'))]}
    code_hashes = {name: hashlib.sha256(data).hexdigest() for name, data in sources.items()}
    snapshot = args.output.with_suffix('').with_name(args.output.stem+'_code_snapshot')
    snapshot.mkdir(parents=True, exist_ok=False)
    for name, data in sources.items():
        destination = snapshot/name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)
    import jax
    import jax.numpy as jnp
    import optax
    from src.wmrl import action_response as R, rssm_training as T
    from src.wmrl.response_optimization import balance_gradients
    from scripts.wmrl_response_projection import project_conflicts
    from src.wmrl import response_sampling as S
    rows = []
    held = {1006, 1012, 1018, 1024, 1054, 1060}
    for path in args.responses:
        cases, _ = R.load(path, 'train')
        rows.extend(r for r in cases if r['metadata']['seed'] not in held)
    scale = R.motion_effect_normalization(rows, 20)
    sampling=S.training_statistics(rows,20) if args.stratified else None
    data = args.model.read_bytes()
    m = pickle.loads(data)
    p = jax.tree.map(jnp.asarray, m['params'])

    def objectives(params, b, key):
        total = control = jnp.asarray(0.)
        for stochastic in (False, True):
            loss, metrics = R.response_loss(params, b, m['mean'], m['scale'], key, 20,
                                            stochastic, False, scale, True)
            total = total + .5*loss
            control = control + .5*(metrics['control'] + metrics['control_effect'])
        return jnp.stack([control, total-control])

    derivatives = jax.jit(jax.jacrev(objectives))
    evaluate = jax.jit(objectives)
    optimizer = optax.chain(optax.clip_by_global_norm(10), optax.adam(3e-5))
    initial_state = optimizer.init(p)

    @jax.jit
    def first_update(g):
        g={k:jnp.zeros_like(v) if T.outcome_readout(k) else v for k,v in g.items()}
        updates, _ = optimizer.update(g, initial_state, p)
        updates = {k: jnp.zeros_like(v) if T.outcome_readout(k) else v for k, v in updates.items()}
        return optax.apply_updates(p, updates)

    rng = np.random.default_rng(9621)
    reports = []
    for i in range(8):
        indices,importance=(S.sample(rng,len(rows),sampling['active_indices'],2)
                            if sampling is not None else (rng.integers(len(rows),size=2),None))
        batch = R.sample(rows, indices)
        if sampling is not None:batch.update(sampling_importance=importance,loss_denominators=sampling['mean_denominators'])
        key = jax.random.key(9621+i)
        g = derivatives(p, batch, key)
        host = jax.device_get(g)
        # The control-only projection is excluded from shared-backbone conflict.
        shared = np.concatenate([v.reshape(2, -1) for k, v in host.items()
                                 if not T.outcome_readout(k) and k not in ('ctrl_w', 'ctrl_b')], axis=-1)
        norms = np.linalg.norm(shared, axis=-1)
        total = {k: v.sum(0) for k, v in g.items()}
        before = np.asarray(evaluate(p, batch, key))
        after = np.asarray(evaluate(first_update(total), batch, key))
        balanced, _ = balance_gradients(g, T.outcome_readout)
        balanced_after = np.asarray(evaluate(first_update(balanced), batch, key))
        projected=project_conflicts(g,T.outcome_readout)
        projected_after=np.asarray(evaluate(first_update(projected),batch,key))
        report = dict(batch=i, control_gradient_norm=float(norms[0]), remaining_gradient_norm=float(norms[1]),
                      shared_gradient_cosine=float(shared[0]@shared[1]/max(norms.prod(), 1e-20)),
                      loss_before=before.tolist(), loss_after_original_first_adam=after.tolist(),
                      loss_after_balanced_first_adam=balanced_after.tolist(),
                      loss_after_projected_first_adam=projected_after.tolist(),
                      control_head_gradient_norm=float(np.sqrt(sum(np.sum(host[k][0]**2) for k in ('ctrl_w', 'ctrl_b')))),
                      cases=[rows[int(j)]['metadata'] for j in indices])
        reports.append(report)
        print(json.dumps({k: v for k, v in report.items() if k != 'cases'}), flush=True)
    result = dict(batches=reports, objective_order=['control BCE + control effect MSE', 'all remaining response losses'],
                  fitting_cases_only=True, model_parameters_unchanged=True, formal_acceptance_evaluated=False,
                  stratified=args.stratified,frozen_gradients_excluded_before_clipping=True,
                  scope='eight fitting batches; isolated first Adam step; not a continuing optimizer trajectory or held qualification',
                  model_sha256=hashlib.sha256(data).hexdigest(),
                  code_sha256=code_hashes, code_snapshot=str(snapshot))
    if any(hashlib.sha256((ROOT/name).read_bytes()).hexdigest() != digest for name, digest in code_hashes.items()):
        raise RuntimeError('Diagnostic source changed during execution; preserved initial snapshot')
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
