#!/usr/bin/env python3
"""CPU-only local interference probe of the complete factual and response losses.

Eight predeclared fitting batches; both full objectives and original first Adam
steps are retained. Private probe updates are discarded. This does not reproduce
an optimizer late in training, establish held performance, or select a model.
"""
from pathlib import Path
import argparse,gc,hashlib,json,os,pickle,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from scripts.wmrl_atomic_json import write


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('model','protocol','output'):ap.add_argument('--'+name,type=Path,required=True)
    a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    if os.environ.get('JAX_PLATFORMS')!='cpu':raise ValueError('This independent probe must not reserve GPU2')
    from src.wmrl import sequence_data as D,action_response as R,response_sampling as S,rssm_training as T
    from scripts.wmrl_adapt_action_dynamics import load_windows
    import jax,jax.numpy as jnp,optax
    if any(d.platform!='cpu' for d in jax.devices()):raise ValueError('CPU-only diagnostic required')
    protocol=json.loads(a.protocol.read_text());data=a.model.read_bytes();model=pickle.loads(data)
    if hashlib.sha256(data).hexdigest()!=protocol['parent_sha256']:raise ValueError('Use the actual common parent')
    if not (protocol['exact_rollout_gradients'] and protocol['response_mean_weight']==.5 and
        protocol['response_batch']==8 and protocol['factual_batch']==2 and not protocol['balance_response_gradients']):
        raise ValueError('Original full batch8 protocol required')
    files=[Path(__file__),ROOT/'scripts/wmrl_atomic_json.py',ROOT/'scripts/wmrl_adapt_action_dynamics.py',
        *sorted((ROOT/'src/wmrl').glob('*.py'))]
    hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    result=dict(status='preparing',scope=__doc__,seed=88431,source_sha256=hashes,
        model_sha256=hashlib.sha256(data).hexdigest(),protocol_sha256=hashlib.sha256(a.protocol.read_bytes()).hexdigest(),
        model_updated=False,formal_acceptance_evaluated=False,batches=[])
    save=lambda:write(a.output,result)
    save();held=set(protocol['response_held_training_seeds']);rows=[]
    for path in protocol['sources']['responses']+protocol['sources']['additional_training_responses']:
        pool,manifest=R.load(path,'train')
        if manifest!=protocol['response_manifest'][path]:raise ValueError('Response source changed')
        rows.extend(r for r in pool if r['metadata']['seed'] not in held)
    scale=R.motion_effect_normalization(rows,20);sampling=S.training_statistics(rows,20)
    if scale.tolist()!=protocol['motion_effect_normalization']:
        raise ValueError('Full fitting effect scales changed')
    actual={k:np.asarray(v).tolist() for k,v in sampling.items()}
    if actual!=protocol['response_sampling']:raise ValueError('Full fitting sampling statistics changed')
    rng=np.random.default_rng(88431);responses=[];response_metadata=[]
    for i in range(8):
        ix,importance=S.sample(rng,len(rows),sampling['active_indices'],8)
        b=R.sample(rows,ix);b.update(sampling_importance=importance,loss_denominators=sampling['mean_denominators'])
        responses.append(b);response_metadata.append([rows[int(j)]['metadata'] for j in ix])
    del rows,pool;gc.collect()
    factual_paths={}
    for name in ('old','new'):
        root=Path(protocol['sources'][name]);paths=[];seen=set()
        for pattern in ('*/f*/penetration_*/seed_*','f*/penetration_*/seed_*'):
            for path in sorted(root.glob(pattern)):
                if path.resolve() in seen:continue
                seen.add(path.resolve())
                if int(path.name.split('_')[1]) not in protocol['training_seeds']:continue
                if (path/'controlled/runtime/rl_transitions.npz').is_file():paths.append(path)
        factual_paths[name]=paths
    for name,count in [('old',1728),('new',864)]:
        paths=factual_paths[name]
        if len(paths)!=count or {int(p.name.split('_')[1]) for p in paths}!=set(protocol['training_seeds']):
            raise ValueError('Complete factual pool required')
    windows=[]
    for path in [protocol['sources']['intervention_windows'],*protocol['sources']['additional_intervention_windows']]:
        extra,_=load_windows(path);windows.extend(extra)
    factual=[];factual_metadata=[]
    for i in range(8):
        name=('old','old','new','intervention')[i%4];parts=[];details=[]
        for _ in range(2):
            if name=='intervention':
                path=windows[int(rng.integers(len(windows)))];details.append(dict(source=str(path)))
                with np.load(path) as z:parts.append({k:z[k] for k in z.files})
            else:
                path=factual_paths[name][int(rng.integers(len(factual_paths[name])))];e=D.episode(path,expected_interval_s=.4)
                start=int(rng.integers(len(e['x'])-32+1));details.append(dict(source=str(path),start=start))
                part=D.window(e,start,32,history_length=32,causal_history='signed',arrival_context=True)
                parts.append({k:np.array(v,copy=True) for k,v in part.items()});del e
        factual.append({k:np.stack([part[k] for part in parts],axis=1).astype(np.int32 if k.removeprefix('history_') in ('vid','lane') else np.float32) for k in parts[0]})
        factual_metadata.append(dict(domain=name,windows=details))
    p=jax.tree.map(jnp.asarray,model['params']);mean=jnp.asarray(model['mean']);std=jnp.asarray(model['scale'])
    def fact_loss(p,b,key):
        return T.model_loss(p,b,mean,std,key,modulator=model['modulator'],prior_control_weight=1.,interval_s=.4,
            motion_recovery=protocol['motion_recovery'],rollout_exact_gradients=True)[0]
    def response_loss(p,b,key):
        return sum(.5*R.response_loss(p,b,mean,std,key,20,stochastic,protocol['motion_recovery'],scale,True)[0]
                   for stochastic in (False,True))
    fact_grad=jax.jit(jax.value_and_grad(fact_loss));response_grad=jax.jit(jax.value_and_grad(response_loss))
    fact_eval=jax.jit(fact_loss);response_eval=jax.jit(response_loss)
    optimizer=optax.chain(optax.clip_by_global_norm(10),optax.adam(protocol['lr']));state=optimizer.init(p)
    @jax.jit
    def first_step(gradient):
        g={k:jnp.zeros_like(v) if T.outcome_readout(k) else v for k,v in gradient.items()}
        updates,_=optimizer.update(g,state,p)
        return optax.apply_updates(p,{k:jnp.zeros_like(v) if T.outcome_readout(k) else v for k,v in updates.items()})
    vectors=[];result['status']='probing';save()
    for i,(fb,rb) in enumerate(zip(factual,responses)):
        key=jax.random.key(88431+i)
        fl,fg=jax.device_get(fact_grad(p,fb,key));rl,rg=jax.device_get(response_grad(p,rb,key))
        flat=lambda g:np.concatenate([g[k].ravel() for k in sorted(g) if not T.outcome_readout(k)]).astype(np.float64)
        fv,rv=flat(fg),flat(rg);norms=np.array([np.linalg.norm(fv),np.linalg.norm(rv)])
        vectors.append(np.stack([fv,rv]));after={}
        for name,g in [('factual',fg),('response',rg)]:
            q=first_step(g);after[name]=[float(fact_eval(q,fb,key)),float(response_eval(q,rb,key))]
            for k in p:
                if T.outcome_readout(k) and not np.array_equal(np.asarray(q[k]),np.asarray(p[k])):
                    raise ValueError('Frozen parameter changed')
        if not np.isfinite(np.r_[fl,rl,norms,*(after.values())]).all():raise ValueError('Nonfinite probe')
        row=dict(batch=i,before=[float(fl),float(rl)],trainable_gradient_norms=norms.tolist(),
            cosine=float(fv@rv/max(norms.prod(),1e-30)),first_adam_losses=after,
            factual=factual_metadata[i],responses=response_metadata[i])
        result['batches'].append(row);save();print(json.dumps({k:row[k] for k in ('batch','before','trainable_gradient_norms','cosine','first_adam_losses')}),flush=True)
    gradients=np.stack(vectors);avg=gradients.mean(0);norms=np.linalg.norm(avg,axis=1)
    result['summary']=dict(mean_gradient_cosine=float(avg[0]@avg[1]/max(norms.prod(),1e-30)),
        conflicting_batches=sum(r['cosine']<0 for r in result['batches']),
        factual_step_increases_response=sum(r['first_adam_losses']['factual'][1]>r['before'][1] for r in result['batches']),
        response_step_increases_factual=sum(r['first_adam_losses']['response'][0]>r['before'][0] for r in result['batches']))
    if any(hashlib.sha256((ROOT/n).read_bytes()).hexdigest()!=h for n,h in hashes.items()):raise ValueError('Source changed')
    result['status']='complete';save();print(json.dumps(result['summary']),flush=True)


if __name__=='__main__':main()
