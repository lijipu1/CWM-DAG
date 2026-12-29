#!/usr/bin/env python3
"""Quantify hard versus sampled departure in the complete response recurrence.

Reuse the predeclared eight fitting batches and unchanged full parent model.
Keep shared posterior/latent noise, graphs, physics, history and hard exit
support. Change only the presence draw in a read-only AST clone. No arrivals
are generated in either cohort arm. This diagnoses a train/runtime contract
difference; it does not train, select a model, or establish population benefit.
"""
from pathlib import Path
import argparse, ast, copy, gc, hashlib, json, os, pickle, sys, time
import numpy as np


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def clone_prediction(module):
    original = next(n for n in ast.parse(Path(module.__file__).read_text()).body
                    if isinstance(n, ast.FunctionDef) and n.name == 'response_predictions')
    function = copy.deepcopy(original)
    function.args.args.append(ast.arg(arg='sample_presence'))
    function.args.defaults.append(ast.Constant(False))
    step = next(n for n in function.body if isinstance(n, ast.FunctionDef) and n.name == 'step')
    changes = 0
    for i, node in enumerate(step.body):
        if isinstance(node, ast.Assign) and ast.unparse(node) == 'mask = mask * T.predicted_presence(alive_logit)':
            replacement = ast.parse('''
if sample_presence and stochastic:
    uniform = jax.random.uniform(jax.random.fold_in(key, 100000+t), mask.shape[1:])
    alive = jax.lax.stop_gradient((uniform[None] < jax.nn.sigmoid(alive_logit)).astype(mask.dtype))
    mask = mask * alive
else:
    mask = mask * T.predicted_presence(alive_logit)
forecast['diagnostic_alive'] = mask
''').body
            step.body[i:i+1] = replacement
            changes += 1
            break
    if changes != 1: raise ValueError('Unexpected original presence transition')
    # Undo the two explicit changes and require the entire original AST.
    restored = copy.deepcopy(function)
    restored.args.args.pop(); restored.args.defaults.pop()
    rs = next(n for n in restored.body if isinstance(n, ast.FunctionDef) and n.name == 'step')
    rs.body[i:i+2] = [copy.deepcopy(node)]
    if ast.dump(restored, include_attributes=False) != ast.dump(original, include_attributes=False):
        raise ValueError('Other recurrence code changed')
    tree = ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[]))
    namespace = dict(module.__dict__)
    exec(compile(tree, str(Path(__file__))+'::presence_only', 'exec'), namespace)
    return namespace['response_predictions'], sha(module.__file__), hashlib.sha256(ast.dump(tree).encode()).hexdigest()


def stats(prediction, batch):
    actual = batch['target_alive'][1:21]
    initial = np.stack([batch['prefix_mask'][-1]]*2)
    present = prediction['diagnostic_alive']
    raw = prediction['raw']
    truth = batch['target_x'][1:21]
    result = {}
    for name, indices in [('all20', np.arange(20)), ('H1', [0]), ('H5', [4]), ('H20', [19])]:
        alive = actual[indices] * initial[None]
        forecast = present[indices]
        error = (raw[indices][...,[15,16]] - truth[indices][...,[15,16]]).astype(np.float64)
        valid = initial[0][None] * actual[indices,0] * actual[indices,1]
        effect = error[:,1] - error[:,0]
        result[name] = dict(real_alive=float(alive.sum()), predicted_alive=float(forecast.sum()),
            false_present=float((forecast*(1-actual[indices])*initial[None]).sum()),
            false_absent=float(((1-forecast)*alive).sum()),
            alive_distance_speed_sse=((error**2)*alive[...,None]).sum(axis=(0,1,2,3)).tolist(),
            # Same initial-cohort mask for each branch; retain erroneous deletion.
            paired_distance_speed_sse=((effect**2)*valid[...,None]).sum(axis=(0,1,2)).tolist())
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ('code','model','protocol','reference-probe','output'):
        ap.add_argument('--'+name, type=Path, required=True)
    a = ap.parse_args()
    for k,v in vars(a).items(): setattr(a,k,v.resolve())
    if a.output.exists(): raise FileExistsError(a.output)
    if os.environ.get('JAX_PLATFORMS') != 'cpu': raise ValueError('CPU-only audit required')
    load = lambda p: json.loads(Path(p).read_text())
    protocol = load(a.protocol); proof = load(a.reference_probe)
    if proof['status'] != 'complete' or len(proof['batches']) != 8 or proof['legacy_arrays_byte_equal'] != 944:
        raise ValueError('Complete original eight-batch evidence required')
    if protocol['parent_sha256'] != sha(a.model): raise ValueError('Original full parent required')
    for p,h in proof['source_sha256'].items():
        if sha(p) != h: raise ValueError('Frozen preceding evidence changed')
    paths = [Path(__file__).resolve(),a.model,a.protocol,a.reference_probe,*sorted((a.code/'src/wmrl').glob('*.py'))]
    hashes = {str(p):sha(p) for p in paths}
    result = dict(status='loading',scope=__doc__,source_sha256=hashes,batches=[],draws=8,
        forecast_arrays_checked=0,forecast_arrays_byte_equal=0,model_updated=False,actor_trained=False,
        joint_qualified=False,formal_acceptance_evaluated=False,
        presence_rng='fold_in(original latent key,100000+t), same uniform for both branches; stopped categorical sample')
    def save():
        temp=a.output.with_suffix('.tmp');temp.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');temp.replace(a.output)
    save()
    try:
        sys.path.insert(0,str(a.code))
        from src.wmrl import action_response as R,causal_rewards as C
        if Path(R.__file__).resolve()!=a.code/'src/wmrl/action_response.py': raise ValueError('Wrong full model source')
        selected={m['source'] for row in proof['batches'] for m in row['cases']}
        function=next(n for n in ast.parse(Path(R.__file__).read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='load')
        original=ast.dump(function,include_attributes=False)
        outer=next(n for n in function.body if isinstance(n,ast.For) and isinstance(n.target,ast.Name) and n.target.id=='path')
        outer.body.insert(0,ast.parse("if str(path.parent/'forks.jsonl') not in _selected_source_paths: continue").body[0])
        instrumented=copy.deepcopy(function);outer.body.pop(0)
        if ast.dump(function,include_attributes=False)!=original: raise ValueError('Loader changed')
        namespace=dict(R.__dict__,_selected_source_paths=selected)
        exec(compile(ast.fix_missing_locations(ast.Module(body=[instrumented],type_ignores=[])),str(__file__)+'::source_guard','exec'),namespace)
        rows=[]
        for source,manifest in protocol['response_manifest'].items():
            pool,subset=namespace['load'](source,'train',path_progress=True,exit_support=True)
            if any(manifest['source_sha256'].get(p)!=h for p,h in subset['source_sha256'].items()): raise ValueError('Original source changed')
            hashes.update(subset['source_sha256']);rows.extend(pool)
        identity=lambda m:json.dumps(m,sort_keys=True)
        mapping={identity(r['metadata']):r for r in rows}
        if len(mapping)!=len(rows): raise ValueError('Nonunique case identity')
        batches=[R.sample([mapping[identity(m)] for m in row['cases']],np.arange(8)) for row in proof['batches']]
        del rows,pool,mapping;gc.collect()
        changed,source_hash,ast_hash=clone_prediction(R)
        result.update(original_ast_preserved_except_presence=True,clone_ast_sha256=ast_hash)
        import jax,jax.numpy as jnp
        wm=pickle.loads(a.model.read_bytes());C.validate(wm['params'])
        if len(wm['params'])!=102: raise ValueError('Full102-array model required')
        p=jax.tree.map(jnp.asarray,wm['params']);mean=jnp.asarray(wm['mean']);scale=jnp.asarray(wm['scale'])
        @jax.jit
        def plain(p,b,key): return R.response_predictions(p,b,mean,scale,key,20,True,exact_projection_gradients=True)
        predict=jax.jit(lambda p,b,key,sample:changed(p,b,mean,scale,key,20,True,exact_projection_gradients=True,sample_presence=sample),static_argnums=3)
        result['status']='running';save()
        for i,b in enumerate(batches):
            record=dict(index=i,cases=proof['batches'][i]['cases'],draws=[])
            for d in range(8):
                key=jax.random.key(88433+i+10000*d)
                base=jax.device_get(plain(p,b,key))
                hard=jax.device_get(predict(p,b,key,False))
                for name,value in base.items():
                    np.testing.assert_allclose(value,hard[name],rtol=2e-6,atol=1e-7)
                    result['forecast_arrays_checked']+=1
                    result['forecast_arrays_byte_equal']+=int(np.array_equal(value,hard[name]))
                sampled=jax.device_get(predict(p,b,key,True))
                record['draws'].append(dict(draw=d,hard=stats(hard,b),sampled=stats(sampled,b),
                    different_presence_contexts=int(np.count_nonzero(hard['diagnostic_alive']!=sampled['diagnostic_alive']))))
            result['batches'].append(record);save()
            print(json.dumps(dict(batch=i+1,draws=8)),flush=True)
        summary={}
        for scope in ('all20','H1','H5','H20'):
            summary[scope]={arm:{name:np.mean([d[arm][scope][name] for b in result['batches'] for d in b['draws']],axis=0).tolist()
                for name in result['batches'][0]['draws'][0][arm][scope]} for arm in ('hard','sampled')}
        result['summary']=summary
        for p,h in hashes.items():
            if sha(p)!=h: raise ValueError('Frozen input changed')
        result.update(status='complete',frozen_files_verified=len(hashes));save()
        print(json.dumps(dict(status='complete',summary=summary)),flush=True)
    except BaseException as exc:
        result.update(status='failed',error=repr(exc));save();raise


if __name__=='__main__':main()
