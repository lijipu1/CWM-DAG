#!/usr/bin/env python3
"""Verify full legacy gradients and probe one fixed absolute-motion weight.

CPU-only, eight fitting batches, complete H20/mean-and-sampled-prior objective.
First Adam steps are private diagnostics and are discarded, never checkpoints.
"""
from pathlib import Path
import argparse,ast,gc,hashlib,importlib.util,json,os,pickle,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from scripts.wmrl_atomic_json import write


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('model','protocol','original-source','output'):ap.add_argument('--'+name,type=Path,required=True)
    a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    if os.environ.get('JAX_PLATFORMS')!='cpu':raise ValueError('CPU diagnostic required')
    from src.wmrl import action_response as R,response_sampling as S,rssm_training as T
    import jax,jax.numpy as jnp,optax
    protocol=json.loads(a.protocol.read_text());data=a.model.read_bytes();wm=pickle.loads(data)
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    if sha(a.model)!=protocol['parent_sha256'] or sha(a.original_source)!=protocol['code_sha256']['src/wmrl/action_response.py']:
        raise ValueError('Actual common parent and original response source required')
    prediction_ast=lambda p:ast.dump(next(n for n in ast.parse(p.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='response_predictions'),include_attributes=False)
    if prediction_ast(a.original_source)!=prediction_ast(ROOT/'src/wmrl/action_response.py'):
        raise ValueError('Forward prediction must remain completely unchanged')
    spec=importlib.util.spec_from_file_location('original_response_for_motion_probe',a.original_source)
    original=importlib.util.module_from_spec(spec);spec.loader.exec_module(original)
    files=[Path(__file__),ROOT/'scripts/wmrl_atomic_json.py',*sorted((ROOT/'src/wmrl').glob('*.py'))]
    hashes={str(p.relative_to(ROOT)):sha(p) for p in files}
    result=dict(status='preparing',scope=__doc__,seed=88433,absolute_motion_weight=1.,source_sha256=hashes,
        original_source_sha256=sha(a.original_source),model_sha256=sha(a.model),protocol_sha256=sha(a.protocol),
        prediction_function_ast_equal=True,model_updated=False,formal_acceptance_evaluated=False,batches=[])
    save=lambda:write(a.output,result)
    save();rows=[];held=set(protocol['response_held_training_seeds'])
    for path in protocol['sources']['responses']+protocol['sources']['additional_training_responses']:
        pool,manifest=R.load(path,'train')
        if manifest!=protocol['response_manifest'][path]:raise ValueError('Response manifest changed')
        rows.extend(r for r in pool if r['metadata']['seed'] not in held)
    scale=R.motion_effect_normalization(rows,20);sampling=S.training_statistics(rows,20)
    if scale.tolist()!=protocol['motion_effect_normalization'] or {k:np.asarray(v).tolist() for k,v in sampling.items()}!=protocol['response_sampling']:
        raise ValueError('Full fitting normalization/sampling statistics changed')
    rng=np.random.default_rng(88433);batches=[];metadata=[]
    for i in range(8):
        ix,importance=S.sample(rng,len(rows),sampling['active_indices'],8)
        b=R.sample(rows,ix);b.update(sampling_importance=importance,loss_denominators=sampling['mean_denominators'])
        batches.append(b);metadata.append([rows[int(k)]['metadata'] for k in ix])
    del rows,pool;gc.collect()
    p=jax.tree.map(jnp.asarray,wm['params']);mean=jnp.asarray(wm['mean']);std=jnp.asarray(wm['scale'])
    def objective(module,weight,p,b,key):
        kwargs={} if module is original else dict(absolute_motion_weight=weight)
        sl,sm=module.response_loss(p,b,mean,std,key,20,True,protocol['motion_recovery'],scale,True,**kwargs)
        ml,mm=module.response_loss(p,b,mean,std,key,20,False,protocol['motion_recovery'],scale,True,**kwargs)
        return .5*sl+.5*ml,{k:.5*sm[k]+.5*mm[k] for k in sm}
    old_grad=jax.jit(jax.value_and_grad(lambda p,b,k:objective(original,0.,p,b,k),has_aux=True))
    zero_grad=jax.jit(jax.value_and_grad(lambda p,b,k:objective(R,0.,p,b,k),has_aux=True))
    extra_grad=jax.jit(jax.value_and_grad(lambda p,b,k:objective(R,1.,p,b,k),has_aux=True))
    evaluate=jax.jit(lambda p,b,k:objective(R,1.,p,b,k)[1])
    optimizer=optax.chain(optax.clip_by_global_norm(10),optax.adam(protocol['lr']));state=optimizer.init(p)
    @jax.jit
    def update(gradient):
        gradient={k:jnp.zeros_like(v) if T.outcome_readout(k) else v for k,v in gradient.items()}
        change,_=optimizer.update(gradient,state,p)
        return optax.apply_updates(p,{k:jnp.zeros_like(v) if T.outcome_readout(k) else v for k,v in change.items()})
    result['status']='probing';save();verified=0
    for i,b in enumerate(batches):
        key=jax.random.key(88433+i)
        (old_value,old_metrics),old_g=jax.device_get(old_grad(p,b,key))
        (zero_value,zero_metrics),zero_g=jax.device_get(zero_grad(p,b,key))
        for before,after in zip(jax.tree.leaves((old_value,old_metrics,old_g)),jax.tree.leaves((zero_value,zero_metrics,zero_g))):
            if before.dtype!=after.dtype or before.shape!=after.shape or before.tobytes()!=after.tobytes():
                raise ValueError('Disabled auxiliary changes a complete original loss/metric/gradient')
            verified+=1
        (extra_value,extra_metrics),extra_g=jax.device_get(extra_grad(p,b,key))
        np.testing.assert_allclose(extra_value,old_value+extra_metrics['absolute_motion'],rtol=2e-6,atol=1e-7)
        after={}
        for name,g in [('original',old_g),('absolute_motion1',extra_g)]:
            q=update(g)
            for k in p:
                if T.outcome_readout(k) and not np.array_equal(np.asarray(q[k]),np.asarray(p[k])):raise ValueError('Frozen parameter changed')
            after[name]={k:float(v) for k,v in jax.device_get(evaluate(q,b,key)).items()}
        row=dict(batch=i,before={k:float(v) for k,v in extra_metrics.items()},after=after,cases=metadata[i])
        if not all(np.isfinite(v) for r in [row['before'],*after.values()] for v in r.values()):raise ValueError('Nonfinite probe')
        result['batches'].append(row);save();print(json.dumps({k:row[k] for k in ('batch','before','after')}),flush=True)
    summary={}
    for metric in ('absolute_motion','physical','motion_effect','control'):
        before=np.array([r['before'][metric] for r in result['batches']])
        old=np.array([r['after']['original'][metric] for r in result['batches']]);new=np.array([r['after']['absolute_motion1'][metric] for r in result['batches']])
        summary[metric]=dict(mean_before=float(before.mean()),mean_original_step=float(old.mean()),mean_new_step=float(new.mean()),
            new_step_better_than_original_batches=int((new<old).sum()),new_step_better_than_parent_batches=int((new<before).sum()))
    if any(sha(ROOT/n)!=h for n,h in hashes.items()):raise ValueError('Source changed')
    result.update(status='complete',legacy_loss_metric_gradient_arrays_byte_equal=verified,summary=summary);save();print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
