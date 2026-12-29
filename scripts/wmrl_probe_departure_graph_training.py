#!/usr/bin/env python3
"""Test learning the existing departure graph output with all original losses.

Keep the complete paired-position model, hard stopped population, all102 arrays,
all losses, the eight fixed fitting batches and original Adam step. Only expand
the existing gradient mask to train the departure column4 of causal_graph_w/b.
The calibrated history readouts and ICV amplitude columns stay frozen. No new
network, population surrogate, future input, saved update or long fit is used.
"""
from pathlib import Path
import argparse,gc,hashlib,json,os,pickle,sys
import numpy as np


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('code','model','protocol','reference-probe','output'):ap.add_argument('--'+name,type=Path,required=True)
    a=ap.parse_args()
    for k,v in vars(a).items():setattr(a,k,v.resolve())
    if a.output.exists():raise FileExistsError(a.output)
    if os.environ.get('JAX_PLATFORMS')!='cpu':raise ValueError('CPU-only diagnostic required')
    sys.path.insert(0,str(a.code))
    from scripts.wmrl_atomic_json import write
    from scripts.wmrl_adapt_action_dynamics import mask_joint_hdv_graph_gradients
    from src.wmrl import rssm_training as T,action_response as R,response_sampling as S,causal_rewards as C
    import jax,jax.numpy as jnp,optax
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();load=lambda p:json.loads(Path(p).read_text())
    proof=load(a.reference_probe);protocol=load(a.protocol)
    if proof['status']!='complete' or len(proof['batches'])!=8:raise ValueError('Complete original eight-batch control required')
    if any(sha(p)!=h for p,h in proof['source_sha256'].items()):raise ValueError('Reference inputs changed')
    if proof['source_sha256'].get(str(a.model))!=sha(a.model):raise ValueError('Different initial model')
    if Path(R.__file__).resolve()!=a.code/'src/wmrl/action_response.py':raise ValueError('Wrong model source')
    files=[Path(__file__).resolve(),a.model,a.protocol,a.reference_probe,a.code/'scripts/wmrl_atomic_json.py',
        a.code/'scripts/wmrl_adapt_action_dynamics.py',*sorted((a.code/'src/wmrl').glob('*.py'))]
    hashes={str(p):sha(p) for p in files}
    result=dict(status='preparing',scope=__doc__,source_sha256=hashes,batches=[],model_updated=False,actor_trained=False,joint_qualified=False)
    save=lambda:write(a.output,result)
    save()
    try:
        rows=[];held=set(protocol['response_held_training_seeds'])
        for source in protocol['sources']['responses']+protocol['sources']['additional_training_responses']:
            pool,manifest=R.load(source,'train',path_progress=True,exit_support=True)
            if manifest!=protocol['response_manifest'][source]:raise ValueError('Original response population changed')
            rows.extend(r for r in pool if r['metadata']['seed'] not in held)
        if len(rows)!=4144:raise ValueError('Complete fitting population required')
        motion=R.motion_effect_normalization(rows,20);sampling=S.training_statistics(rows,20)
        statistics=R.inside_path_effect_statistics(rows,20);path_scale=jnp.asarray(statistics['scale'])
        if motion.tolist()!=protocol['motion_effect_normalization']:raise ValueError('Original scale changed')
        for got,expected in [(sampling,protocol['response_sampling']),(statistics,protocol['inside_path_effect_statistics'])]:
            if {k:np.asarray(v).tolist() for k,v in got.items()}!=expected:raise ValueError('Original sampling changed')
        rng=np.random.default_rng(88433);batches=[]
        for i in range(8):
            ix,importance=S.sample(rng,len(rows),sampling['active_indices'],8)
            if [rows[int(j)]['metadata'] for j in ix]!=proof['batches'][i]['cases']:raise ValueError('Original batch changed')
            b=R.sample(rows,ix);b.update(sampling_importance=importance,loss_denominators=sampling['mean_denominators']);batches.append(b)
        del rows,pool;gc.collect()
        wm=pickle.loads(a.model.read_bytes());C.validate(wm['params']);p=jax.tree.map(jnp.asarray,wm['params'])
        if any(np.any(wm['params'][k][...,[0,1,4]]) for k in ('causal_graph_w','causal_graph_b')):raise ValueError('Original zero ICV/departure corrections required')
        mean=jnp.asarray(wm['mean']);std=jnp.asarray(wm['scale'])
        def objective(p,b,key):
            kwargs=dict(absolute_motion_weight=1.,path_position_weight=1.,path_effect_scale=path_scale,path_common_weight=1.)
            sl,sm=R.response_loss(p,b,mean,std,key,20,True,protocol['motion_recovery'],motion,True,**kwargs)
            ml,mm=R.response_loss(p,b,mean,std,key,20,False,protocol['motion_recovery'],motion,True,**kwargs)
            return .5*sl+.5*ml,{k:.5*sm[k]+.5*mm[k] for k in sm}
        gradient=jax.jit(jax.value_and_grad(objective,has_aux=True));evaluate=jax.jit(lambda p,b,k:objective(p,b,k)[1])
        survival_gradient=jax.jit(jax.grad(lambda p,b,k:.2*objective(p,b,k)[1]['survival']))
        def mask(g,xp,departure):
            value=mask_joint_hdv_graph_gradients(g,T.outcome_readout,xp)
            if departure:
                for name in ('causal_graph_w','causal_graph_b'):
                    value[name]=xp.where(xp.asarray([False,False,True,True,True]),g[name],xp.zeros_like(g[name]))
            return value
        if protocol['lr']!=3e-5:raise ValueError('Original Adam step changed')
        optimizer=optax.chain(optax.clip_by_global_norm(10),optax.adam(protocol['lr']))
        def update(p,g,departure):
            value=mask(g,jnp,departure);change,_=optimizer.update(value,optimizer.init(p),p)
            return optax.apply_updates(p,mask(change,jnp,departure))
        old_update=jax.jit(lambda p,g:update(p,g,False));new_update=jax.jit(lambda p,g:update(p,g,True))
        result['status']='probing';save()
        for i,b in enumerate(batches):
            key=jax.random.key(88433+i);(_,before),g=jax.device_get(gradient(p,b,key))
            for k,v in before.items():np.testing.assert_allclose(v,proof['batches'][i]['before'][k],rtol=2e-6,atol=1e-7)
            survival_g=jax.device_get(survival_gradient(p,b,key))
            for k in ('causal_graph_w','causal_graph_b'):np.testing.assert_allclose(g[k][...,4],survival_g[k][...,4],rtol=2e-6,atol=1e-7)
            old_mask=mask(g,np,False);original=mask_joint_hdv_graph_gradients(g,T.outcome_readout,np)
            for k in old_mask:np.testing.assert_array_equal(old_mask[k],original[k])
            after={};delta_norm={}
            for name,updater,enabled in [('frozen_departure',old_update,False),('train_departure_graph',new_update,True)]:
                q=updater(p,g);delta={k:np.asarray(q[k])-np.asarray(p[k]) for k in p};allowed=mask(delta,np,enabled)
                if any(not np.array_equal(delta[k],allowed[k]) for k in delta):raise ValueError('A still-frozen complete module changed')
                metrics=jax.device_get(evaluate(q,b,key))
                if not enabled:
                    for k,v in metrics.items():np.testing.assert_allclose(v,proof['batches'][i]['after']['difference_and_common'][k],rtol=2e-6,atol=1e-7)
                after[name]={k:float(v) for k,v in metrics.items()}
                delta_norm[name]=float(np.sqrt(sum(np.square(delta[k][...,4],dtype=np.float64).sum() for k in ('causal_graph_w','causal_graph_b'))))
            row=dict(batch=i,before={k:float(v) for k,v in before.items()},after=after,departure_update_l2=delta_norm,
                departure_gradient_is_original_survival_supervision=True,cases=proof['batches'][i]['cases'])
            if not all(np.isfinite(v) for metrics in [row['before'],*after.values()] for v in metrics.values()):raise ValueError('Nonfinite complete objective')
            result['batches'].append(row);save();print(json.dumps({k:v for k,v in row.items() if k!='cases'}),flush=True)
        for row in result['batches']:
            for metrics in [row['before'],*row['after'].values()]:metrics['joint_inside_path']=metrics['inside_path_effect']+metrics['inside_path_common']
        summary={}
        for metric in ('joint_inside_path','inside_path_common','inside_path_effect','inside_path_position','absolute_motion','physical','motion_effect','control','survival'):
            initial=np.array([r['before'][metric] for r in result['batches']]);old=np.array([r['after']['frozen_departure'][metric] for r in result['batches']]);new=np.array([r['after']['train_departure_graph'][metric] for r in result['batches']])
            summary[metric]=dict(before=float(initial.mean()),frozen_departure=float(old.mean()),train_departure_graph=float(new.mean()),
                better_than_original=int((new<old).sum()),better_than_parent=int((new<initial).sum()))
        if any(sha(p)!=h for p,h in hashes.items()):raise ValueError('Frozen input changed')
        result.update(status='complete',summary=summary);save();print(json.dumps(summary),flush=True)
    except BaseException as error:
        result.update(status='failed',error=repr(error));save();raise


if __name__=='__main__':main()
