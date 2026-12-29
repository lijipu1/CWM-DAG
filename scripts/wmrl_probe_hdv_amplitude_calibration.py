#!/usr/bin/env python3
"""Fit one HDV severity gain on training moments, then audit both fixed domains.

The complete nonlinear readout is evaluated unchanged. This diagnostic does not
modify a checkpoint or integrate a new reward rule into world-model inference.
"""
from pathlib import Path
import argparse, hashlib, json, os, sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from scripts.wmrl_atomic_json import write


def training_gain(moments):
    """Equal-domain normalized MSE minimizer, limited to nonnegative shrinkage."""
    values = np.asarray(moments, np.float64)  # target², prediction², target*prediction
    if values.ndim != 2 or values.shape[1] != 3 or not np.isfinite(values).all() or np.any(values < 0) or np.any(values[:, 0] <= 0):
        raise ValueError('Positive finite training-domain target moments required')
    denominator = np.sum(values[:, 1]/values[:, 0])
    return float(np.clip(np.sum(values[:, 2]/values[:, 0])/denominator, 0, 1)) if denominator > 0 else 1.


def risks(moments, gain):
    values = np.asarray(moments, np.float64)
    return values[:, 0]+gain*gain*values[:, 1]-2*gain*values[:, 2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '2':
        raise ValueError('Explicit GPU2 execution required')
    protocol_path = args.experiment/'protocol.json'; protocol = json.loads(protocol_path.read_text())
    if not protocol.get('unbiased_event_sampling') or protocol.get('intervention_cache'):
        raise ValueError('This isolated probe requires the complete corrected old/new factual cache experiment')
    old = Path(protocol['old_cache']); new = Path(protocol['cache_from'])
    readout = args.experiment/'readout.npz'
    with np.load(readout) as z:
        head = {k: z[k] for k in z.files}
    hashes = {str(protocol_path): hashlib.sha256(protocol_path.read_bytes()).hexdigest(),
              str(readout): hashlib.sha256(readout.read_bytes()).hexdigest()}
    files = [Path(__file__), ROOT/'scripts/wmrl_atomic_json.py']
    source_hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    import jax
    import jax.numpy as jnp
    p = jax.tree.map(jnp.asarray, head)
    @jax.jit
    def predict(raw):
        x = jnp.clip((raw-p['mean'])/p['scale'], -20, 20)
        value = jax.nn.leaky_relu(x@p['cost_w0']+p['cost_b0'], .01)
        value = jax.nn.leaky_relu(value@p['cost_w1']+p['cost_b1'], .01)
        value = value@p['cost_w2']+p['cost_b2']
        exit_logit = (jax.nn.leaky_relu(x@p['exit_w0']+p['exit_b0'], .01)@p['exit_w1']+p['exit_b1'])[:, 0]
        return jax.nn.sigmoid(exit_logit)*jax.nn.sigmoid(value[:, 2])*jax.nn.softplus(value[:, 3])
    def moments(domain, split):
        path = (old/(split+'_cache.npz')) if domain == 'old_exploration' else (new/(split+'_new_cache.npz'))
        digest = hashlib.sha256(path.read_bytes()).hexdigest(); hashes[str(path)] = digest
        expected = protocol['old_cache_sha256'][path.name] if domain == 'old_exploration' else protocol[split+'_cache_sha256']
        if digest != expected:
            raise ValueError('Frozen cache changed: '+str(path))
        with np.load(path) as z:
            data = {k: z[k] for k in ('inputs', 'target', 'icv', 'has', 'seed', 'weight' if split=='train' else 'audit_weight')}
        seeds = protocol['train_seeds'] if split == 'train' else protocol['validation_seeds']
        if set(data['seed']) != set(seeds):
            raise ValueError('Incomplete seed pool')
        totals = {seed: np.zeros(4) for seed in seeds}
        weight = data['weight' if split == 'train' else 'audit_weight']*(1-data['icv'])*data['has']
        for at in range(0, len(weight), 32768):
            end = min(at+32768, len(weight))
            estimate = np.asarray(predict(data['inputs'][at:end])).astype(np.float64)
            target = data['target'][at:end, 2].astype(np.float64); w = weight[at:end].astype(np.float64)
            frame = np.stack([target*target, estimate*estimate, target*estimate, np.ones_like(target)], -1)*w[:, None]
            for seed in seeds:
                totals[seed] += frame[data['seed'][at:end] == seed].sum(0)
        total = np.sum(list(totals.values()), axis=0)
        if split == 'validation' and total[3] != (702080 if domain == 'old_exploration' else 694974):
            raise ValueError('Original fixed1024 audit denominator changed')
        print(json.dumps(dict(domain=domain, split=split, contexts=float(total[3]))), flush=True)
        return dict(total=total.tolist(), per_seed={str(s): v.tolist() for s,v in totals.items()})
    training = {domain: moments(domain, 'train') for domain in ('old_exploration', 'new_policy')}
    gain = training_gain([row['total'][:3] for row in training.values()])
    # The gain is fixed and published before opening either development cache.
    report = dict(status='training_gain_fixed_before_development', gain=gain, training=training,
        fit_rule='Equal-domain MSE normalized by each training-domain target second moment; one global HDV severity gain clipped to[0,1]',
        all_network_layers_retained=True, departure_and_positive_event_probabilities_unchanged=True,
        scope='Readout-only calibration diagnostic; no checkpoint integration or joint qualification',
        model_updated=False, formal_acceptance_evaluated=False, source_sha256=source_hashes, input_sha256=hashes)
    write(args.output, report)
    baseline = json.loads((args.experiment/'reward_audit.json').read_text())['domains']
    audits = {}
    for domain in ('old_exploration', 'new_policy'):
        stats = moments(domain, 'validation'); values = np.array(list(stats['per_seed'].values()))[:, :3]
        original = risks(values, 1.); calibrated = risks(values, gain); zero = values[:, 0]
        original_ratio = float(original.sum()/zero.sum())
        np.testing.assert_allclose(original_ratio, baseline[domain]['ratios'][2], rtol=2e-6, atol=1e-7)
        samples = np.random.default_rng(61115).integers(len(values), size=(4000, len(values)))
        ratio = float(calibrated.sum()/zero.sum()); ci = np.quantile(calibrated[samples].sum(1)/zero[samples].sum(1), [.025, .975])
        audits[domain] = dict(contexts=int(stats['total'][3]), original_ratio=original_ratio,
            calibrated_ratio=ratio, bootstrap95=ci.tolist(), hdv_gate=bool(ratio <= .9 and ci[1] < 1), per_seed=stats['per_seed'])
    if any(hashlib.sha256((ROOT/n).read_bytes()).hexdigest() != h for n,h in source_hashes.items()):
        raise ValueError('Source changed')
    report.update(status='complete', audits=audits, input_sha256=hashes,
        both_hdv_domains_pass=all(row['hdv_gate'] for row in audits.values()), joint_qualified=False)
    write(args.output, report); print(json.dumps(dict(gain=gain, audits=audits)), flush=True)


if __name__ == '__main__':
    main()
