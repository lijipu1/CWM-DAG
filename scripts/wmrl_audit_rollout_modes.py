#!/usr/bin/env python3
"""Attribute failed control predictions to presence, type, or control readout.

All fixed training-pool-held interventions are included, without outcome
selection. This is a diagnostic of mean-prior rollouts, not qualification.
"""
from pathlib import Path
import argparse, hashlib, json, os, pickle, sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
import numpy as np
from src.wmrl import action_response as R

HELD = {1006, 1012, 1018, 1024, 1054, 1060}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--models', type=Path, nargs='+', required=True)
    ap.add_argument('--responses', type=Path, nargs='+', required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--control-zone-m', type=float, help='Isolated-process projection diagnostic; keep the original learned control head')
    ap.add_argument('--minimum-travel-projection', action='store_true', help='Isolated-process conservative speed/distance coupling diagnostic')
    args = ap.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    sources = {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
               for path in [Path(__file__), *sorted((ROOT/'src/wmrl').glob('*.py'))]}
    import jax
    import jax.numpy as jnp
    from src.wmrl import rssm_training as T
    if args.control_zone_m is not None:
        if not 0 < args.control_zone_m <= 260:
            raise ValueError('Control zone must lie inside the observation zone')
        original_control = T.predicted_control
        def constrained_control(raw, mask, logits):
            inside_zone = (raw[..., 18] > .5) | (raw[..., 15] <= args.control_zone_m/100)
            return original_control(raw, mask, logits)*jax.lax.stop_gradient(inside_zone.astype(mask.dtype))
        T.predicted_control = constrained_control
    if args.minimum_travel_projection:
        original_frame = T.predicted_frame
        def coupled_frame(p, state, raw, mask, mean, scale, interval_s=.4, **kwargs):
            x, _, ml, cl = original_frame(p, state, raw, mask, mean, scale, interval_s, **kwargs)
            minimum_speed = jnp.maximum(jnp.clip(raw[..., 16]*14, 0, 16.8)-9*interval_s, 0)
            upper = jnp.maximum(raw[..., 15]-minimum_speed*interval_s/100, 0)
            x = x.at[..., 15].set(jnp.minimum(x[..., 15], upper))
            return x, T.M.normalized(x, mask, mean, scale, jnp), ml, cl
        T.predicted_frame = coupled_frame

    @jax.jit
    def predict(p, b, mean, scale, key):
        return R.response_predictions(p, b, mean, scale, key, 20, False, False, True)

    report = {}
    for root in args.responses:
        cases, manifest = R.load(root, 'train')
        rows = [r for r in cases if r['metadata']['seed'] in HELD]
        zones = set()
        for source in manifest['source_sha256']:
            done = json.loads((Path(source).parent/'done.json').read_text())
            config = json.loads((Path(done['pair'])/'controlled/runtime/conflict_gap_audit.json').read_text())['config']
            zones.add(float(config['control_zone_m']))
        if len(zones) != 1 or (args.control_zone_m is not None and zones != {args.control_zone_m}):
            raise ValueError('Diagnostic control zone must match the actual controller configurations')
        zone = next(iter(zones))
        domain = {}
        for model_path in args.models:
            data = model_path.read_bytes()
            model = pickle.loads(data)
            p = jax.tree.map(jnp.asarray, model['params'])
            sums = np.zeros((3, 21), np.float64)
            maximum_violation = np.zeros(3)
            for start in range(0, len(rows), 4):
                b = R.sample(rows, np.arange(start, min(start+4, len(rows))))
                f = jax.device_get(predict(p, b, model['mean'], model['scale'], jax.random.key(19511+start)))
                log_step = np.diff(f['log_alive'], axis=0, prepend=np.zeros_like(f['log_alive'][:1]))
                live = np.cumprod(log_step >= -np.log(2), axis=0)
                initial = b['prefix_mask'][-1]
                icv = np.clip(b['prefix_x'][-1, ..., 12]+b['prefix_x'][-1, ..., 13], 0, 1)
                for index, k in enumerate((1, 5, 20)):
                    raw = f['raw'][k-1]
                    logit = f['control_logit'][k-1]
                    valid = initial[None]*b['target_alive'][k]*icv[None]
                    target = b['target_ctrl'][k]
                    type_ok = raw[..., 12] > .5
                    in_zone = (raw[..., 18] > .5) | (raw[..., 15] <= zone/100)
                    predicted = live[k-1]*type_ok*(logit >= 0)
                    if args.control_zone_m is not None:
                        predicted = predicted*in_zone
                    prob = .5*(np.tanh(logit*.5)+1)
                    bce = np.logaddexp(0, logit)-target*logit
                    positives = valid*target
                    missing = ~live[k-1].astype(bool)
                    wrong_type = live[k-1]*(~type_ok)
                    wrong_head = live[k-1]*type_ok*(logit < 0)
                    previous = np.stack([b['prefix_x'][-1]]*2) if k == 1 else f['raw'][k-2]
                    represented = (raw[..., :12].sum(-1) > .5) & (previous[..., :12].sum(-1) > .5)
                    motion_valid = initial[None]*b['target_alive'][k]*b['target_alive'][k-1]*represented
                    upper = np.maximum(previous[..., 15]*100-np.maximum(np.clip(previous[..., 16]*14, 0, 16.8)-9*.4, 0)*.4, 0)
                    violation = np.maximum(raw[..., 15]*100-upper, 0)*motion_valid
                    maximum_violation[index] = max(maximum_violation[index], float(violation.max()))
                    common = initial*b['target_alive'][k, 0]*b['target_alive'][k, 1]
                    truth = b['target_x'][k]
                    motion_error = ((raw[1]-raw[0])-(truth[1]-truth[0]))**2
                    sums[index] += [valid.sum(), positives.sum(), (bce*valid).sum(),
                                    ((prob-target)**2*valid).sum(), ((predicted-target)**2*valid).sum(),
                                    (positives*missing).sum(), (positives*wrong_type).sum(),
                                    (positives*wrong_head).sum(), ((1-target)*valid*predicted).sum(),
                                    (missing*valid).sum(), (bce*valid*missing).sum(),
                                    (bce*valid*wrong_type).sum(), (bce*valid*live[k-1]*type_ok).sum(),
                                    ((1-target)*valid*predicted*(~in_zone)).sum(),
                                    ((1-target)*valid*predicted*(b['target_x'][k, ..., 12] < .5)).sum(),
                                    ((1-target)*valid*predicted*(b['target_x'][k, ..., 12] >= .5)).sum(),
                                    motion_valid.sum(), (violation > 1e-4).sum(), common.sum(),
                                    (motion_error[..., 15]*common).sum(), (motion_error[..., 16]*common).sum()]
            metrics = {}
            for index, (k, v) in enumerate(zip((1, 5, 20), sums)):
                if not np.isclose(v[10:13].sum(), v[2], atol=1e-4, rtol=1e-5):
                    raise AssertionError('Control-error attribution must conserve total BCE')
                # Presence, type and head failures take precedence. A new zone
                # veto may be the sole remaining cause of a false negative.
                zone_only = int(round(v[4]-v[5:9].sum()))
                if zone_only < 0 or (args.control_zone_m is None and zone_only):
                    raise AssertionError('Binary control-error attribution did not conserve errors')
                metrics[str(k)] = dict(contexts=int(v[0]), true_controlled=int(v[1]),
                                      control_bce=float(v[2]/max(v[0], 1)), head_brier=float(v[3]/max(v[0], 1)),
                                      executed_control_brier=float(v[4]/max(v[0], 1)),
                                      false_negative_departure=int(v[5]), false_negative_type=int(v[6]),
                                      false_negative_head=int(v[7]), false_negative_zone_only=zone_only,
                                      false_positive=int(v[8]),
                                      predicted_missing_true_live=int(v[9]),
                                      bce_fraction_missing=float(v[10]/max(v[2], 1e-12)),
                                      bce_fraction_wrong_type=float(v[11]/max(v[2], 1e-12)),
                                      bce_fraction_live_managed=float(v[12]/max(v[2], 1e-12)),
                                      false_positive_outside_predicted_zone=int(v[13]),
                                      false_positive_actual_native=int(v[14]), false_positive_actual_unmanaged_icv=int(v[15]),
                                      represented_motion_contexts=int(v[16]), minimum_travel_violations=int(v[17]),
                                      maximum_minimum_travel_violation_m=float(maximum_violation[index]),
                                      paired_motion_contexts=int(v[18]), distance_effect_mse=float(v[19]/max(v[18], 1)),
                                      speed_effect_mse=float(v[20]/max(v[18], 1)))
            domain[str(model_path)] = dict(model_sha256=hashlib.sha256(data).hexdigest(), metrics=metrics)
            print(json.dumps(dict(domain=str(root), model=str(model_path), metrics=metrics)), flush=True)
        report[str(root)] = dict(held_cases=len(rows), training_manifest=manifest, models=domain)
    if any(hashlib.sha256((ROOT/name).read_bytes()).hexdigest() != digest for name, digest in sources.items()):
        raise RuntimeError('Diagnostic source changed during execution')
    result = dict(domains=report, code_sha256=sources, formal_acceptance_evaluated=False,
                  isolated_control_zone_projection_m=args.control_zone_m,
                  isolated_minimum_travel_projection=args.minimum_travel_projection,
                  scope='All fixed held-training interventions; mean-prior only; no checkpoint selection', seed=19511)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
