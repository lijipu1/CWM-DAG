#!/usr/bin/env python3
"""Fit an observable-context mixture of two frozen, complete HDV readouts.

This is a readout feasibility experiment, not an integrated world model. The
fixed final adapter is audited once on each original 1024-window population.
Neither domain labels, seeds, IDs nor future outcomes enter the gate features.
"""
from pathlib import Path
import argparse, hashlib, json, os, sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from scripts.wmrl_atomic_json import write
from scripts.wmrl_reward_sampling import event_sample


def mix_predictions(old, adapted, old_weight):
    return old_weight*old+(1-old_weight)*adapted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', type=Path, required=True)
    parser.add_argument('--original', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '2':
        raise ValueError('Explicit GPU2 execution required')
    protocol_path = args.experiment/'protocol.json'; source = json.loads(protocol_path.read_text())
    if not source.get('unbiased_event_sampling') or source.get('intervention_cache'):
        raise ValueError('Require the frozen complete old/new corrected factual experiment')
    old_cache = Path(source['old_cache']); new_cache = Path(source['cache_from'])
    heads = []
    for path in (args.original, args.experiment/'readout.npz'):
        with np.load(path) as z:
            head = {k: z[k] for k in z.files}
        if head['cost_w0'].shape != (349,128) or head['cost_w1'].shape != (128,64) or head['exit_w0'].shape != (349,64):
            raise ValueError('Require both full nonlinear signed-history readouts')
        heads.append(head)
    args.output.mkdir(parents=True)
    hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in
              (protocol_path, args.original, args.experiment/'readout.npz')}
    source_hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in
                    (Path(__file__), ROOT/'scripts/wmrl_atomic_json.py', ROOT/'scripts/wmrl_reward_sampling.py')}
    protocol = dict(seed=71611, steps=5000, batch_per_domain=2048, lr=.0001, weight_decay=.0001,
        architecture='Two unchanged 349-128-64-4 cost and349-64-1 departure networks; new349-32-1 smooth mixture gate',
        gate_inputs='All current causal signed-history features only; adapted readout training normalization/clipping',
        scope='HDV reward only; both ICV channels remain the adapted readout predictions exactly',
        objective='Equal-domain population MSE normalized by training target second moments; exact event p/q and replay inclusion correction',
        selection='Fixed final5000; no development checkpoint selection or fitted calibration',
        training_seeds=source['train_seeds'], audit_seeds=source['validation_seeds'],
        audit='Original fixed1024-window populations,<=.90 points and whole-seed95percent upper<1 in both domains',
        frozen_readouts=True, all_network_layers_retained=True, architecture_integrated=False,
        actor_trained=False, formal_acceptance_evaluated=False, source_sha256=source_hashes,
        input_sha256=hashes)
    write(args.output/'protocol.json', protocol)
    import jax
    import jax.numpy as jnp
    import optax
    hp = jax.tree.map(jnp.asarray, heads)
    @jax.jit
    def predict(raw):
        result = []
        for h in hp:
            x = jnp.clip((raw-h['mean'])/h['scale'], -20,20)
            z = jax.nn.leaky_relu(x@h['cost_w0']+h['cost_b0'], .01)
            z = jax.nn.leaky_relu(z@h['cost_w1']+h['cost_b1'], .01)@h['cost_w2']+h['cost_b2']
            event = jax.nn.sigmoid((jax.nn.leaky_relu(x@h['exit_w0']+h['exit_b0'], .01)@h['exit_w1']+h['exit_b1'])[:,0])
            amplitude = jnp.stack([z[:,0],jax.nn.sigmoid(z[:,1]),jax.nn.sigmoid(z[:,2])*jax.nn.softplus(z[:,3])],-1)
            result.append(event[:,None]*amplitude)
        return jnp.stack(result, 1)
    def load_cache(domain, split):
        path = old_cache/(split+'_cache.npz') if domain == 0 else new_cache/(split+'_new_cache.npz')
        digest = hashlib.sha256(path.read_bytes()).hexdigest(); hashes[str(path)] = digest
        expected = source['old_cache_sha256'][path.name] if domain == 0 else source[split+'_cache_sha256']
        if digest != expected:
            raise ValueError('Frozen cache changed: '+str(path))
        weight_key = 'weight' if split == 'train' else 'audit_weight'
        with np.load(path) as z:
            data = {k:z[k] for k in ('inputs','target','has','icv','exit','seed',weight_key)}
        if set(data['seed']) != set(source['train_seeds' if split=='train' else 'validation_seeds']):
            raise ValueError('Full seed pool missing')
        if split == 'train':
            keep = (data['has']>0)&(data['icv']==0)&(data[weight_key]>0)
        else:
            keep = data[weight_key]>0
        data = {k:v[keep] for k,v in data.items()}
        predictions = []
        for at in range(0,len(data['inputs']),32768):
            predictions.append(np.asarray(predict(data['inputs'][at:at+32768])))
        data['predictions'] = np.concatenate(predictions)
        data['x'] = np.clip((data.pop('inputs')-heads[1]['mean'])/heads[1]['scale'], -20,20)
        return data
    train = [load_cache(d,'train') for d in (0,1)]
    for d in train:
        d['terminal_indices'] = np.flatnonzero(d['exit']>0)
        d['positive_indices'] = np.flatnonzero(d['target'][:,2]>0)
        d['zero'] = float(np.sum(d['weight'].astype(np.float64)*d['target'][:,2].astype(np.float64)**2))
    protocol['training_rows'] = [len(d['weight']) for d in train]
    protocol['training_zero_sums'] = [d['zero'] for d in train]
    write(args.output/'protocol.json', protocol)
    rng = np.random.default_rng(protocol['seed'])
    gate = dict(w0=jnp.asarray(rng.normal(0, np.sqrt(2/349),(349,32)).astype(np.float32)),
        b0=jnp.zeros(32),w1=jnp.zeros((32,1)),b1=jnp.zeros(1))
    def gate_weight(p,x):
        return jax.nn.sigmoid((jax.nn.leaky_relu(x@p['w0']+p['b0'],.01)@p['w1']+p['b1'])[:,0])
    optimizer = optax.chain(optax.clip_by_global_norm(10),optax.adamw(protocol['lr'],weight_decay=protocol['weight_decay']))
    state = optimizer.init(gate)
    @jax.jit
    def update(p,state,x,old,adapted,y,weight):
        def loss(p):
            estimate = mix_predictions(old,adapted,gate_weight(p,x))
            return jnp.mean((estimate-y)**2*weight)
        value,grad = jax.value_and_grad(loss)(p)
        change,state = optimizer.update(grad,state,p)
        return optax.apply_updates(p,change),state,value
    for step in range(1,protocol['steps']+1):
        batches = []
        for d in train:
            ix,importance = event_sample(rng,d['terminal_indices'],d['positive_indices'],len(d['weight']),2048)
            batches.append((d['x'][ix],d['predictions'][ix,0,2],d['predictions'][ix,1,2],d['target'][ix,2],
                d['weight'][ix]*importance*(len(d['weight'])/d['zero'])))
        gate,state,loss = update(gate,state,*(np.concatenate([b[k] for b in batches]) for k in range(5)))
        if not np.isfinite(float(loss)):
            raise ValueError('Nonfinite fit')
        if step%500 == 0:
            print(json.dumps(dict(event='fit',step=step,loss=float(loss))),flush=True)
    np.savez_compressed(args.output/'diagnostic_gate.npz',**jax.device_get(gate),mean=heads[1]['mean'],scale=heads[1]['scale'])
    protocol['final_gate_sha256'] = hashlib.sha256((args.output/'diagnostic_gate.npz').read_bytes()).hexdigest()
    protocol['gate_fixed_before_opening_development'] = True
    write(args.output/'protocol.json',protocol)
    del train,batches,d
    audits = {}
    infer_gate = jax.jit(gate_weight)
    for domain,name in enumerate(('old_exploration','new_policy')):
        d = load_cache(domain,'validation'); roles = np.stack([d['icv'],d['icv'],1-d['icv']],-1)*d['has'][:,None]
        weights = d['audit_weight'].astype(np.float64)
        expected = [676580,676580,702080] if domain == 0 else [659090,659090,694974]
        np.testing.assert_array_equal((roles*weights[:,None]).sum(0),expected)
        alpha = np.concatenate([np.asarray(infer_gate(gate,d['x'][at:at+32768])) for at in range(0,len(weights),32768)])
        estimate = d['predictions'][:,1].copy()
        estimate[:,2] = mix_predictions(d['predictions'][:,0,2],estimate[:,2],alpha)
        error = (estimate.astype(np.float64)-d['target'])**2*roles*weights[:,None]
        zero = d['target'].astype(np.float64)**2*roles*weights[:,None]
        es = np.stack([error[d['seed']==s].sum(0) for s in range(1061,1073)])
        zs = np.stack([zero[d['seed']==s].sum(0) for s in range(1061,1073)])
        ix = np.random.default_rng(61115).integers(12,size=(4000,12))
        ratios = es.sum(0)/zs.sum(0); ci = np.quantile(es[ix].sum(1)/zs[ix].sum(1),[.025,.975],axis=0).T
        audits[name] = dict(ratios=ratios.tolist(),bootstrap95_ratio=ci.tolist(),reward_gate=bool(np.all(ratios<=.9)&np.all(ci[:,1]<1)),
            mean_old_weight=float(np.sum(alpha*weights*roles[:,2])/expected[2]),
            per_seed={str(s):dict(error=e.tolist(),zero=z.tolist()) for s,e,z in zip(range(1061,1073),es,zs)})
        print(json.dumps(dict(event='audit',domain=name,ratios=ratios.tolist(),bootstrap95=ci.tolist())),flush=True)
        del d,error,zero
    if any(hashlib.sha256((ROOT/n).read_bytes()).hexdigest()!=h for n,h in source_hashes.items()):
        raise ValueError('Source changed')
    write(args.output/'protocol.json',protocol)
    write(args.output/'reward_audit.json',dict(domains=audits,reward_gate=all(r['reward_gate'] for r in audits.values()),
        architecture_integrated=False,joint_qualified=False,actor_trained=False))


if __name__ == '__main__':
    main()
