#!/usr/bin/env python3
"""Trace fixed batch5 with matched gradient and metrics-only comparison contracts.

Reproduce the complete model's original one-step update and metrics. Add only
read-only trace outputs to the unchanged forecast recurrence. Distinguish a
necessary-reachability boundary switch from the learned survival threshold;
all real-live targets still contribute and no vehicle is hidden or controlled.
"""
from pathlib import Path
import argparse,gc,hashlib,inspect,json,os,pickle,sys
import numpy as np


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('code','parent','model','probe','protocol','output'):ap.add_argument('--'+name,type=Path,required=True)
    a=ap.parse_args()
    for k,v in vars(a).items():setattr(a,k,v.resolve())
    if a.output.exists():raise FileExistsError(a.output)
    if os.environ.get('JAX_PLATFORMS')!='cpu':raise ValueError('CPU-only diagnostic required')
    sys.path.insert(0,str(a.code))
    from src.wmrl import rssm as M,rssm_training as T,action_response as R,response_sampling as S,exit_support as ES
    from scripts.wmrl_adapt_action_dynamics import mask_joint_hdv_graph_gradients
    from scripts.wmrl_atomic_json import write
    import jax,jax.numpy as jnp,optax
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    load=lambda p:json.loads(Path(p).read_text())
    proof=load(a.probe);protocol=load(a.protocol)
    if proof['status']!='complete' or len(proof['batches'])!=8:raise ValueError('Complete eight-batch proof required')
    if any(sha(p)!=h for p,h in proof['source_sha256'].items()):raise ValueError('Frozen probe changed')
    if proof['source_sha256'].get(str(a.parent))!=sha(a.parent):raise ValueError('Different fixed parent')
    parent=pickle.loads(a.parent.read_bytes());wm=pickle.loads(a.model.read_bytes())
    expected=M.with_continuous_progress(parent['params'])
    if set(expected)!=set(wm['params']) or any(v.tobytes()!=wm['params'][k].tobytes() for k,v in expected.items()):
        raise ValueError('Different fixed continuous model')
    files=[Path(__file__).resolve(),a.parent,a.model,a.probe,a.protocol,a.code/'scripts/wmrl_adapt_action_dynamics.py',
           a.code/'scripts/wmrl_atomic_json.py',*sorted((a.code/'src/wmrl').glob('*.py'))]
    hashes={str(p):sha(p) for p in files}
    result=dict(status='preparing',scope=__doc__,batch=5,source_sha256=hashes,model_updated=False,
        actor_trained=False,joint_qualified=False,selection_reason='Previously completed batch5 has the remaining large post-update presence-associated error; mechanism diagnostic only')
    result['trace_contribution_scope']='Entity-level total; two branch divergences can share it. Do not sum trace rows.'
    save=lambda:write(a.output,result)
    save()
    try:
        rows=[];held=set(protocol['response_held_training_seeds'])
        for path in protocol['sources']['responses']+protocol['sources']['additional_training_responses']:
            pool,manifest=R.load(path,'train',path_progress=True,exit_support=True)
            if manifest!=protocol['response_manifest'][path]:raise ValueError('Original fitting sources changed')
            rows.extend(r for r in pool if r['metadata']['seed'] not in held)
        if len(rows)!=4144:raise ValueError('Complete fitting pool required')
        sampling=S.training_statistics(rows,20);motion=R.motion_effect_normalization(rows,20)
        statistics=R.inside_path_effect_statistics(rows,20);path_scale=statistics['scale']
        if motion.tolist()!=protocol['motion_effect_normalization'] or {k:np.asarray(v).tolist() for k,v in statistics.items()}!=proof['inside_path_effect_statistics']:
            raise ValueError('Original complete normalizations changed')
        if {k:np.asarray(v).tolist() for k,v in sampling.items()}!=protocol['response_sampling']:raise ValueError('Original sampling changed')
        rng=np.random.default_rng(88433)
        for i in range(6):ix,importance=S.sample(rng,len(rows),sampling['active_indices'],8)
        metadata=[rows[int(i)]['metadata'] for i in ix]
        if metadata!=proof['batches'][5]['cases']:raise ValueError('Different fixed batch')
        b=R.sample(rows,ix);b.update(sampling_importance=importance,loss_denominators=sampling['mean_denominators'])
        del rows,pool;gc.collect()
        p=jax.tree.map(jnp.asarray,wm['params']);mean=jnp.asarray(wm['mean']);std=jnp.asarray(wm['scale']);key=jax.random.key(88438)
        def objective(p,b,key):
            kwargs=dict(absolute_motion_weight=1.,path_position_weight=1.,path_effect_scale=path_scale)
            sl,sm=R.response_loss(p,b,mean,std,key,20,True,protocol['motion_recovery'],motion,True,**kwargs)
            ml,mm=R.response_loss(p,b,mean,std,key,20,False,protocol['motion_recovery'],motion,True,**kwargs)
            return .5*sl+.5*ml,{k:.5*sm[k]+.5*mm[k] for k in sm}
        (_,before),g=jax.device_get(jax.jit(jax.value_and_grad(objective,has_aux=True))(p,b,key))
        optimizer=optax.chain(optax.clip_by_global_norm(10),optax.adam(protocol['lr']))
        @jax.jit
        def update(base,g):
            gradient=mask_joint_hdv_graph_gradients(g,T.outcome_readout,jnp)
            change,_=optimizer.update(gradient,optimizer.init(base),base)
            return optax.apply_updates(base,mask_joint_hdv_graph_gradients(change,T.outcome_readout,jnp))
        q=update(p,g);evaluate=jax.jit(lambda p,b,k:objective(p,b,k)[1])
        after=jax.device_get(evaluate(q,b,key));baseline_evaluation=jax.device_get(evaluate(p,b,key))
        for observed,reference in [(before,proof['batches'][5]['continuous_before']),(after,proof['batches'][5]['continuous_after']['inside_path_effect1'])]:
            for k,v in observed.items():np.testing.assert_allclose(v,reference[k],rtol=2e-6,atol=1e-7)
        source=inspect.getsource(R.response_predictions).replace('def response_predictions(','def traced_predictions(',1)
        old='        t,action=inputs\n';assert source.count(old)==1
        source=source.replace(old,old+'''        trace_raw=raw;trace_mask=mask;trace_progress=progress
        trace_allowed=ES.possible(raw,mask,lane,progress,jnp)
        unsupported={k:v for k,v in p.items() if k!=M.EXIT_SUPPORT_KEY}
        trace_logit=M.token_rewards(unsupported,state,action,jnp,raw=raw,mask=mask,ctrl=ctrl,lane=lane,history=history,progress=progress)[1]
''')
        old='        forecast=dict(raw=raw,control_logit=cl,log_alive=log_alive)';assert source.count(old)==1
        source=source.replace(old,old+''' 
        forecast.update(trace_raw=trace_raw,trace_mask=trace_mask,trace_progress=trace_progress,
            trace_allowed=trace_allowed,trace_logit=trace_logit,trace_applied_logit=alive_logit)
''')
        namespace=dict(R.__dict__,ES=ES);exec(compile(source,'<read-only-departure-trace>','exec'),namespace)
        traced=namespace['traced_predictions'];result['instrumented_function_sha256']=hashlib.sha256(source.encode()).hexdigest()
        result['status']='tracing';save()
        result.update(before={k:float(v) for k,v in before.items()},before_metrics_only={k:float(v) for k,v in baseline_evaluation.items()},after={k:float(v) for k,v in after.items()},draws=[])
        truth=np.asarray(R.observed_progress_targets(b,20));actual=b['target_x'][1:21];alive=b['target_alive'][1:21]
        known=b['prefix_progress'][-1,...,1]>.5
        weights=b['prefix_mask'][-1][None]*alive[:,0]*alive[:,1]*known[None]*(actual[:,0,...,18]>.5)*(actual[:,1,...,18]>.5)
        weights=weights*b['sampling_importance'][None,:,None]/(8*b['loss_denominators'][3,:,None,None]*20)
        target=(truth[:,1,...,0].astype(np.float64)-truth[:,0,...,0])/path_scale[:,None,None]
        def error(f):
            effect=(f['progress'][:,1,...,0].astype(np.float64)-f['progress'][:,0,...,0])/path_scale[:,None,None]
            return (effect-target)**2*weights
        for stochastic in (False,True):
            fn=jax.jit(lambda p,b,k:traced(p,b,mean,std,k,20,stochastic,protocol['motion_recovery'],True))
            check=jax.jit(lambda p,b,k:R.response_predictions(p,b,mean,std,k,20,stochastic,protocol['motion_recovery'],True))
            forecasts=[jax.device_get(fn(v,b,key)) for v in (p,q)]
            for parameters,forecast in zip((p,q),forecasts):
                for k,v in jax.device_get(check(parameters,b,key)).items():np.testing.assert_allclose(forecast[k],v,rtol=2e-6,atol=1e-7)
            left,right=forecasts;delta=(error(right)-error(left))/2;changed=(left['progress'][...,1]>.5)!=(right['progress'][...,1]>.5)
            traces=[]
            for branch,case,slot in np.argwhere(changed.any(0)):
                t=int(np.flatnonzero(changed[:,branch,case,slot])[0]);index=(t,int(branch),int(case),int(slot))
                values={}
                for name,f in [('before',left),('after',right)]:
                    values[name]=dict(allowed=bool(f['trace_allowed'][index]),unconstrained_survival_logit=float(f['trace_logit'][index]),
                        applied_survival_logit=float(f['trace_applied_logit'][index]),previous_present=bool(f['trace_mask'][index]),
                        predicted_present=bool(f['progress'][index+(1,)]>.5),previous_position_m=float(f['trace_progress'][index+(0,)])*100,
                        previous_speed_mps=float(f['trace_raw'][index+(16,)])*14)
                reason='support_boundary' if values['before']['allowed']!=values['after']['allowed'] else 'learned_survival_threshold'
                traces.append(dict(step=t+1,branch=int(branch),case=int(case),slot=int(slot),metadata=metadata[case],mechanism=reason,
                    contribution_change=float(delta[:,case,slot].sum()),true_alive=bool(alive[index]),true_position_m=float(truth[index+(0,)])*100,
                    true_pair_alive=alive[t,:,case,slot].astype(bool).tolist(),true_pair_position_m=(truth[t,:,case,slot,0]*100).tolist(),
                    before_pair_alive=(left['progress'][t,:,case,slot,1]>.5).tolist(),after_pair_alive=(right['progress'][t,:,case,slot,1]>.5).tolist(),
                    before_pair_position_m=(left['progress'][t,:,case,slot,0]*100).tolist(),after_pair_position_m=(right['progress'][t,:,case,slot,0]*100).tolist(),
                    origin_is_hdv=bool(b['prefix_x'][-1,case,slot,14]>.5),**values))
            result['draws'].append(dict(stochastic=stochastic,inside_effect_before=float(error(left).sum()),inside_effect_after=float(error(right).sum()),
                first_presence_divergences=sorted(traces,key=lambda row:-abs(row['contribution_change']))));save()
        for key,metrics in [('before',baseline_evaluation),('after',after)]:
            value=sum(r['inside_effect_'+key] for r in result['draws'])/2
            np.testing.assert_allclose(value,metrics['inside_path_effect'],rtol=2e-6,atol=1e-7)
        if any(sha(p)!=h for p,h in hashes.items()):raise ValueError('Frozen trace inputs changed')
        result['status']='complete';save()
    except BaseException as error:
        result.update(status='failed',error=repr(error));save();raise


if __name__=='__main__':main()
