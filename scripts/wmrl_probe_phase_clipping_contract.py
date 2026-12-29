#!/usr/bin/env python3
"""Audit phase clipping on the original complete eight fitting batches.

Keep every original forecast and parameter. An instrumented source copy adds
only pre-clip phase and prior-presence diagnostics. Reproduce original full
metrics and forecasts before counting real-live errors with zero local clip
slope. This checks one output's direct derivative, not all learning routes.
No parameter update, altered projection, new loss or qualification is applied.
"""
from pathlib import Path
import argparse,ast,gc,hashlib,inspect,json,os,pickle,sys
from functools import partial
import numpy as np


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for n in ('code','model','protocol','reference-probe','output'):ap.add_argument('--'+n,type=Path,required=True)
    a=ap.parse_args()
    for k,v in vars(a).items():setattr(a,k,v.resolve())
    if a.output.exists():raise FileExistsError(a.output)
    if os.environ.get('JAX_PLATFORMS')!='cpu':raise ValueError('CPU-only read-only diagnostic required')
    sys.path.insert(0,str(a.code))
    from scripts.wmrl_atomic_json import write
    from src.wmrl import action_response as R,response_sampling as S,causal_rewards as C
    import jax,jax.numpy as jnp
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();load=lambda p:json.loads(Path(p).read_text())
    protocol=load(a.protocol);proof=load(a.reference_probe)
    if proof['status']!='complete' or len(proof['batches'])!=8:raise ValueError('Complete original eight-batch proof required')
    if any(sha(p)!=h for p,h in proof['source_sha256'].items()):raise ValueError('Original proof input changed')
    if proof['source_sha256'].get(str(a.model))!=sha(a.model):raise ValueError('Different parent')
    files=[Path(__file__).resolve(),a.model,a.protocol,a.reference_probe,a.code/'scripts/wmrl_atomic_json.py',*sorted((a.code/'src/wmrl').glob('*.py'))]
    hashes={str(p):sha(p) for p in files}
    result=dict(status='preparing',scope=__doc__,source_sha256=hashes,batches=[],model_updated=False,actor_trained=False,joint_qualified=False)
    save=lambda:write(a.output,result)
    save()
    try:
        rows=[];held=set(protocol['response_held_training_seeds'])
        for source in protocol['sources']['responses']+protocol['sources']['additional_training_responses']:
            pool,manifest=R.load(source,'train',path_progress=True,exit_support=True)
            if manifest!=protocol['response_manifest'][source]:raise ValueError('Original population changed')
            rows.extend(r for r in pool if r['metadata']['seed'] not in held)
        if len(rows)!=4144:raise ValueError('Incomplete fitting population')
        sampling=S.training_statistics(rows,20);motion=R.motion_effect_normalization(rows,20)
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
        mean=jnp.asarray(wm['mean']);scale=jnp.asarray(wm['scale'])
        from src.wmrl import rssm as M
        original_source=inspect.getsource(R.response_predictions)
        added_source=original_source.replace(
            '        raw,_,_,cl,motion_distance=T.predicted_frame',
            '        phase_base=raw[...,18]\n        phase_presence=mask\n        raw,_,_,cl,motion_distance=T.predicted_frame',1)
        added_source=added_source.replace(
            '        forecast=dict(raw=raw,control_logit=cl,log_alive=log_alive)',
            '        phase_unclipped=phase_base+M.decode(p,state,jnp,residual=True)[0][...,18]*scale[18]\n'
            '        forecast=dict(raw=raw,control_logit=cl,log_alive=log_alive,phase_unclipped=phase_unclipped,phase_presence=phase_presence)',1)
        class RemoveDiagnostics(ast.NodeTransformer):
            def visit_Assign(self,node):
                if any(isinstance(t,ast.Name) and t.id in ('phase_base','phase_presence','phase_unclipped') for t in node.targets):return None
                if any(isinstance(t,ast.Name) and t.id=='forecast' for t in node.targets):
                    node.value.keywords=[k for k in node.value.keywords if k.arg not in ('phase_unclipped','phase_presence')]
                return self.generic_visit(node)
        stripped=RemoveDiagnostics().visit(ast.parse(added_source))
        if ast.dump(stripped)!=ast.dump(ast.parse(original_source)):raise ValueError('Original recurrence changed')
        namespace=dict(R.__dict__);exec(compile(added_source,'<read-only phase instrumentation>','exec'),namespace)
        instrumented=namespace['response_predictions']
        result.update(instrumented_source=added_source,original_recurrence_ast_equal=True,
            local_derivative_note='Only the direct clipped phase coordinate slope is checked. Other heads, future latent routes and factual recovery gradients can remain nonzero.')
        def original(params,b,key,stochastic):
            return R.response_loss(params,b,mean,scale,key,20,stochastic,protocol['motion_recovery'],motion,True,
                absolute_motion_weight=1.,path_position_weight=1.,path_effect_scale=path_scale,path_common_weight=1.)
        original_value_grad=jax.jit(jax.value_and_grad(original,has_aux=True),static_argnums=(3,))
        @partial(jax.jit,static_argnums=(3,))
        def predictions(params,b,key,stochastic):
            baseline=R.response_predictions(params,b,mean,scale,key,20,stochastic,protocol['motion_recovery'],True)
            extra=instrumented(params,b,mean,scale,key,20,stochastic,protocol['motion_recovery'],True)
            return baseline,extra
        clip_slope=jax.jit(jax.vmap(jax.grad(lambda x:jnp.clip(x,0,1))))
        result.update(status='probing');save()
        for i,b in enumerate(batches):
            records=[];metrics=[]
            for stochastic in (False,True):
                key=jax.random.key(88433+i)
                (_,metric),_=jax.device_get(original_value_grad(p,b,key,stochastic))
                baseline,extra=jax.device_get(predictions(p,b,key,stochastic))
                if set(extra)!=set(baseline)|{'phase_unclipped','phase_presence'}:raise ValueError('Forecast fields changed')
                for k in baseline:np.testing.assert_allclose(extra[k],baseline[k],rtol=2e-6,atol=1e-7)
                u=extra['phase_unclipped'];presence=extra['phase_presence']>.5
                np.testing.assert_allclose(np.clip(u,0,1)*extra['phase_presence'],baseline['raw'][...,18],rtol=2e-6,atol=1e-7)
                derivative=np.asarray(clip_slope(jnp.asarray(u.reshape(-1)))).reshape(u.shape)
                valid=b['target_alive'][1:21]*b['prefix_mask'][-1][None,None]
                truth=b['target_x'][1:21,...,18]>.5;pred=baseline['raw'][...,18]>.5
                wrong=pred!=truth;outside=(u<0)|(u>1)
                saturated_wrong=wrong&presence&outside
                if np.any(derivative[saturated_wrong]!=0):raise ValueError('Expected exact zero local clip slope')
                totals={}
                for scope,ix in [('all20',np.arange(20)),('H1',[0]),('H5',[4]),('H20',[19])]:
                    w=valid[ix];q=lambda choose:float((w*choose[ix]).sum())
                    totals[scope]=dict(real_live=float(w.sum()),phase_errors=q(wrong),
                        errors_with_predicted_presence=q(wrong&presence),errors_after_predicted_absence=q(wrong&~presence),
                        saturated_wrong_zero_local_slope=q(saturated_wrong),
                        saturated_false_outside=q(saturated_wrong&truth),saturated_false_inside=q(saturated_wrong&~truth),
                        nonsaturated_wrong=q(wrong&presence&~outside))
                    row=totals[scope]
                    if row['phase_errors']!=row['errors_with_predicted_presence']+row['errors_after_predicted_absence']:raise ValueError('Missing phase errors')
                    if row['errors_with_predicted_presence']!=row['saturated_wrong_zero_local_slope']+row['nonsaturated_wrong']:raise ValueError('Missing clip partition')
                records.append(dict(stochastic_prior=stochastic,forecasts_reproduced=True,local_clip_derivative_verified=True,counts=totals));metrics.append(metric)
            averaged={k:float((metrics[0][k]+metrics[1][k])/2) for k in metrics[0]}
            for k,v in averaged.items():np.testing.assert_allclose(v,proof['batches'][i]['before'][k],rtol=2e-6,atol=1e-7)
            result['batches'].append(dict(batch=i,cases=proof['batches'][i]['cases'],original_metrics_reproduced=True,metrics=averaged,priors=records));save()
            print(json.dumps(dict(batch=i,counts=[r['counts']['all20'] for r in records])),flush=True)
        if any(sha(p)!=h for p,h in hashes.items()):raise ValueError('Frozen diagnostic input changed')
        result.update(status='complete',scope_limit='Eight fixed fitting batches, not a full population rate; no model improvement tested.');save()
    except BaseException as error:
        result.update(status='failed',error=repr(error));save();raise


if __name__=='__main__':main()
