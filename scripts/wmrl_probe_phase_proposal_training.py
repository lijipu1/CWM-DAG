#!/usr/bin/env python3
"""Compare original full Adam updates with extra wrong-phase proposal supervision.

Preserve the complete model, original exact forecast derivatives, all original
losses, frozen modules, eight fitting batches, p/q and original Adam step. The
new unit-weight excess uses the original physical feature units. No update is
saved and no long training or model qualification is implied by this probe.
"""
from pathlib import Path
import argparse,gc,hashlib,importlib.util,json,os,pickle,sys
import numpy as np


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('code','reference-code','preflight','model','protocol','reference-probe','output'):ap.add_argument('--'+name,type=Path,required=True)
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
    proof=load(a.reference_probe);protocol=load(a.protocol);preflight=load(a.preflight)
    if preflight['status']!='complete' or preflight['tests_passed']!=8 or any(sha(p)!=h for p,h in preflight['source_sha256'].items()):raise ValueError('Frozen complete preflight required')
    if proof['status']!='complete' or len(proof['batches'])!=8:raise ValueError('Complete original eight-batch control required')
    if any(sha(p)!=h for p,h in proof['source_sha256'].items()):raise ValueError('Reference inputs changed')
    if proof['source_sha256'].get(str(a.model))!=sha(a.model):raise ValueError('Different initial model')
    if Path(R.__file__).resolve()!=a.code/'src/wmrl/action_response.py':raise ValueError('Wrong model source')
    files=[Path(__file__).resolve(),a.preflight,a.reference_code/'src/wmrl/action_response.py',a.model,a.protocol,a.reference_probe,a.code/'scripts/wmrl_atomic_json.py',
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
        spec=importlib.util.spec_from_file_location('original_complete_response',a.reference_code/'src/wmrl/action_response.py')
        old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
        def objective(p,b,key,weight,reference=False):
            kwargs=dict(absolute_motion_weight=1.,path_position_weight=1.,path_effect_scale=path_scale,path_common_weight=1.)
            module=old if reference else R
            if not reference:kwargs['phase_proposal_weight']=weight
            sl,sm=module.response_loss(p,b,mean,std,key,20,True,protocol['motion_recovery'],motion,True,**kwargs)
            ml,mm=module.response_loss(p,b,mean,std,key,20,False,protocol['motion_recovery'],motion,True,**kwargs)
            return .5*sl+.5*ml,{k:.5*sm[k]+.5*mm[k] for k in sm}
        gradient=jax.jit(jax.value_and_grad(objective,has_aux=True),static_argnums=(3,4))
        evaluate=jax.jit(lambda p,b,k:objective(p,b,k,1.)[1])
        predict=jax.jit(lambda p,b,k,s,extra:R.response_predictions(p,b,mean,std,k,20,s,
            protocol['motion_recovery'],True,collect_phase_proposal=extra),static_argnums=(3,4))
        if protocol['lr']!=3e-5:raise ValueError('Original Adam step changed')
        optimizer=optax.chain(optax.clip_by_global_norm(10),optax.adam(protocol['lr']))
        def mask(g,xp):return mask_joint_hdv_graph_gradients(g,T.outcome_readout,xp)
        @jax.jit
        def update(p,g):
            value=mask(g,jnp);change,_=optimizer.update(value,optimizer.init(p),p)
            return optax.apply_updates(p,mask(change,jnp))
        result.update(status='probing',legacy_arrays_byte_equal=0,forecast_arrays_byte_equal=0,forecast_arrays_checked=0);save()
        for i,b in enumerate(batches):
            key=jax.random.key(88433+i)
            (reference_loss,reference_metrics),reference_g=jax.device_get(gradient(p,b,key,0.,True))
            (original_loss,original_metrics),original_g=jax.device_get(gradient(p,b,key,0.,False))
            for got,expected in [(original_loss,reference_loss),*[(original_metrics[k],reference_metrics[k]) for k in original_metrics],*[(original_g[k],reference_g[k]) for k in original_g]]:
                np.testing.assert_array_equal(got,expected);result['legacy_arrays_byte_equal']+=1
            for k,v in original_metrics.items():np.testing.assert_allclose(v,proof['batches'][i]['before'][k],rtol=2e-6,atol=1e-7)
            (new_loss,before),new_g=jax.device_get(gradient(p,b,key,1.,False))
            for k,v in original_metrics.items():np.testing.assert_allclose(before[k],v,rtol=2e-6,atol=1e-7)
            np.testing.assert_allclose(new_loss,original_loss+before['phase_proposal_excess'],rtol=2e-6,atol=1e-7)
            for stochastic in (False,True):
                plain=jax.device_get(predict(p,b,key,stochastic,False));extra=jax.device_get(predict(p,b,key,stochastic,True))
                for k,v in plain.items():
                    np.testing.assert_allclose(v,extra[k],rtol=2e-6,atol=1e-7)
                    result['forecast_arrays_checked']+=1;result['forecast_arrays_byte_equal']+=int(np.array_equal(v,extra[k]))
            after={}
            for name,g in [('original',original_g),('phase_proposal',new_g)]:
                q=update(p,g);delta={k:np.asarray(q[k])-np.asarray(p[k]) for k in p};allowed=mask(delta,np)
                if any(not np.array_equal(delta[k],allowed[k]) for k in delta):raise ValueError('Frozen module changed')
                metrics=jax.device_get(evaluate(q,b,key))
                if name=='original':
                    for k,v in proof['batches'][i]['after']['frozen_departure'].items():
                        if k!='joint_inside_path':np.testing.assert_allclose(metrics[k],v,rtol=2e-6,atol=1e-7)
                after[name]={k:float(v) for k,v in metrics.items()}
            g_delta=mask({k:new_g[k]-original_g[k] for k in original_g},np)
            norm=float(np.sqrt(sum(np.square(v,dtype=np.float64).sum() for v in g_delta.values())))
            row=dict(batch=i,before={k:float(v) for k,v in before.items()},after=after,allowed_gradient_difference_l2=norm,cases=proof['batches'][i]['cases'])
            if not all(np.isfinite(v) for metrics in [row['before'],*after.values()] for v in metrics.values()):raise ValueError('Nonfinite original objective')
            result['batches'].append(row);save();print(json.dumps({k:v for k,v in row.items() if k!='cases'}),flush=True)
        for row in result['batches']:
            for metrics in [row['before'],*row['after'].values()]:metrics['joint_inside_path']=metrics['inside_path_effect']+metrics['inside_path_common']
        summary={}
        for metric in ('phase_proposal_excess','joint_inside_path','inside_path_common','inside_path_effect','inside_path_position','absolute_motion','physical','motion_effect','control','survival'):
            initial=np.array([r['before'][metric] for r in result['batches']]);original=np.array([r['after']['original'][metric] for r in result['batches']]);new=np.array([r['after']['phase_proposal'][metric] for r in result['batches']])
            summary[metric]=dict(before=float(initial.mean()),original=float(original.mean()),phase_proposal=float(new.mean()),
                better_than_original=int((new<original).sum()),better_than_parent=int((new<initial).sum()))
        if any(sha(p)!=h for p,h in hashes.items()):raise ValueError('Frozen input changed')
        result.update(status='complete',summary=summary);save();print(json.dumps(summary),flush=True)
    except BaseException as error:
        result.update(status='failed',error=repr(error));save();raise


if __name__=='__main__':main()
