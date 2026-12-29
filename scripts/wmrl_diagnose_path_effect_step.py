#!/usr/bin/env python3
"""Diagnose all eight fixed full-model path-effect updates without training.

Reproduce the completed probe, evaluate fixed fractions of each unchanged Adam
step, and attribute error changes to observed prediction switches. These are
local fitting diagnostics, not a learning-rate search or model qualification.
No update or future label is fed into a deployed controller.
"""
from pathlib import Path
import argparse,gc,hashlib,json,os,pickle,sys
import numpy as np


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for n in ('code','probe','model','protocol','output'):ap.add_argument('--'+n,type=Path,required=True)
    a=ap.parse_args()
    for k,v in vars(a).items():setattr(a,k,v.resolve())
    if a.output.exists():raise FileExistsError(a.output)
    if os.environ.get('JAX_PLATFORMS')!='cpu':raise ValueError('CPU-only fixed diagnostic required')
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    load=lambda p:json.loads(Path(p).read_text())
    proof=load(a.probe);protocol=load(a.protocol)
    if proof['status']!='complete' or len(proof['batches'])!=8 or proof['legacy_loss_metric_gradient_arrays_byte_equal']!=904:
        raise ValueError('Completed unchanged eight-batch probe required')
    if any(sha(p)!=h for p,h in proof['source_sha256'].items()):raise ValueError('Original probe inputs changed')
    if proof['source_sha256'].get(str(a.model))!=sha(a.model):raise ValueError('Different fixed parent')
    sys.path.insert(0,str(a.code))
    from src.wmrl import action_response as R,response_sampling as S,rssm_training as T,rssm as M
    from scripts.wmrl_adapt_action_dynamics import mask_joint_hdv_graph_gradients
    from scripts.wmrl_atomic_json import write
    import jax,jax.numpy as jnp,optax
    if Path(R.__file__).resolve()!=a.code/'src/wmrl/action_response.py':raise ValueError('Wrong inference tree')
    files=[Path(__file__).resolve(),a.probe,a.model,a.protocol,a.code/'scripts/wmrl_adapt_action_dynamics.py',
           a.code/'scripts/wmrl_atomic_json.py',*sorted((a.code/'src/wmrl').glob('*.py'))]
    hashes={str(p):sha(p) for p in files};fractions=[0.,.001,.01,.1,.25,.5,1.]
    result=dict(status='preparing',scope=__doc__,source_sha256=hashes,fractions=fractions,
        sampling='same eight batch8 fitting cases and random keys88433 as the completed probe',
        evaluation_contract='Match reference before with value-and-gradient metrics and reference after with metrics-only evaluation; fraction curves and switch partitions use metrics-only evaluation at every fraction including zero',
        total_loss_reporting='Reconstructed from complete metrics in host float64; the diagnostic does not add a scalar loss return to the frozen metrics-only JIT contract',
        interpretation='switch partitions are descriptive associations, not isolated causal effects',
        temporary_updates_discarded=True,checkpoint_selected=False,actor_trained=False,joint_qualified=False,batches=[])
    save=lambda:write(a.output,result)
    save()
    try:
        rows=[];held=set(protocol['response_held_training_seeds'])
        for path in protocol['sources']['responses']+protocol['sources']['additional_training_responses']:
            pool,manifest=R.load(path,'train',path_progress=True,exit_support=True)
            if manifest!=protocol['response_manifest'][path]:raise ValueError('Response population changed')
            rows.extend(r for r in pool if r['metadata']['seed'] not in held)
        if len(rows)!=4144:raise ValueError('Complete fitting pool required')
        sampling=S.training_statistics(rows,20);motion_scale=R.motion_effect_normalization(rows,20)
        path_statistics=R.inside_path_effect_statistics(rows,20);path_scale=path_statistics['scale']
        if {k:np.asarray(v).tolist() for k,v in path_statistics.items()}!=proof['inside_path_effect_statistics']:
            raise ValueError('Fixed path-effect normalization changed')
        if motion_scale.tolist()!=protocol['motion_effect_normalization'] or {k:np.asarray(v).tolist() for k,v in sampling.items()}!=protocol['response_sampling']:
            raise ValueError('Original objective or sampling changed')
        rng=np.random.default_rng(88433);batches=[]
        for i in range(8):
            ix,importance=S.sample(rng,len(rows),sampling['active_indices'],8)
            if [rows[int(k)]['metadata'] for k in ix]!=proof['batches'][i]['cases']:raise ValueError('Fixed batch changed')
            b=R.sample(rows,ix);b.update(sampling_importance=importance,loss_denominators=sampling['mean_denominators']);batches.append(b)
        del rows,pool;gc.collect()
        wm=pickle.loads(a.model.read_bytes());p=jax.tree.map(jnp.asarray,wm['params'])
        mean=jnp.asarray(wm['mean']);std=jnp.asarray(wm['scale'])
        def objective(p,b,key,extra):
            kwargs=dict(absolute_motion_weight=1.,path_position_weight=1.,path_effect_scale=path_scale if extra else None)
            sl,sm=R.response_loss(p,b,mean,std,key,20,True,protocol['motion_recovery'],motion_scale,True,**kwargs)
            ml,mm=R.response_loss(p,b,mean,std,key,20,False,protocol['motion_recovery'],motion_scale,True,**kwargs)
            return .5*sl+.5*ml,{k:.5*sm[k]+.5*mm[k] for k in sm}
        gradients={name:jax.jit(jax.value_and_grad(lambda p,b,k,enabled=enabled:objective(p,b,k,enabled),has_aux=True))
                   for name,enabled in [('original',False),('inside_path_effect1',True)]}
        evaluate=jax.jit(lambda p,b,k:objective(p,b,k,True)[1])
        forecast=jax.jit(lambda p,b,k:(R.response_predictions(p,b,mean,std,k,20,False,protocol['motion_recovery'],True),
                                      R.response_predictions(p,b,mean,std,k,20,True,protocol['motion_recovery'],True)))
        optimizer=optax.chain(optax.clip_by_global_norm(10),optax.adam(protocol['lr']));state=optimizer.init(p)
        @jax.jit
        def update(g):
            g=mask_joint_hdv_graph_gradients(g,T.outcome_readout,jnp);delta,_=optimizer.update(g,state,p)
            return optax.apply_updates(p,mask_joint_hdv_graph_gradients(delta,T.outcome_readout,jnp))
        def indicators(f,b):
            alive=f['progress'][...,1]>.5
            raw=f['raw']*alive[...,None]
            ctrl=np.asarray(T.predicted_control(jnp.asarray(raw),jnp.asarray(alive,dtype=jnp.float32),jnp.asarray(f['control_logit'])))>0
            lane=np.broadcast_to(b['prefix_lane'][-1],alive.shape)
            follow=M.graph_relations(wm['params'],raw,alive.astype(np.float32),ctrl.astype(np.float32),np,lane,f['progress'])[2]>0
            return dict(presence=alive,inside=(raw[...,18]>.5)&alive,control=ctrl,following=follow)
        def contributions(f,b):
            truth=np.asarray(R.observed_progress_targets(b,20));alive=b['target_alive'][1:21]
            known=b['prefix_progress'][-1,...,1]>.5;raw=b['target_x'][1:21]
            inside=b['prefix_mask'][-1][None]*alive[:,0]*alive[:,1]*known[None]*(raw[:,0,...,18]>.5)*(raw[:,1,...,18]>.5)
            target=(truth[:,1,...,0].astype(np.float64)-truth[:,0,...,0])/path_scale[:,None,None]
            pred=(f['progress'][:,1,...,0].astype(np.float64)-f['progress'][:,0,...,0])/path_scale[:,None,None]
            weighted=(pred-target)**2*inside*b['sampling_importance'][None,:,None]
            return weighted/(len(b['sampling_importance'])*b['loss_denominators'][3,:,None,None]*20)
        result['status']='diagnosing';save()
        for i,b in enumerate(batches):
            key=jax.random.key(88433+i);gs={};gradient_metrics={}
            for name,fn in gradients.items():
                (_,metrics),gs[name]=jax.device_get(fn(p,b,key))
                gradient_metrics[name]={k:float(v) for k,v in metrics.items()}
            for k,v in gradient_metrics['inside_path_effect1'].items():
                np.testing.assert_allclose(v,proof['batches'][i]['before'][k],rtol=2e-6,atol=1e-7)
            before={k:float(v) for k,v in jax.device_get(evaluate(p,b,key)).items()}
            initial=jax.device_get(forecast(p,b,key));initial_indicators=[indicators(f,b) for f in initial]
            initial_contribution=[contributions(f,b) for f in initial]
            np.testing.assert_allclose(sum(c.sum() for c in initial_contribution)/2,before['inside_path_effect'],rtol=2e-6,atol=1e-7)
            row=dict(batch=i,before=before,reference_gradient_metrics=gradient_metrics['inside_path_effect1'],arms={})
            for name,g in gs.items():
                q=update(g);direction=jax.tree.map(lambda x,y:np.asarray(x)-np.asarray(y),q,p)
                dot=lambda gradient:float(sum(np.sum(np.asarray(gradient[k],np.float64)*direction[k],dtype=np.float64) for k in direction))
                auxiliary_grad={k:gs['inside_path_effect1'][k]-gs['original'][k] for k in g}
                arm=dict(directional_derivative_total=dot(gs['inside_path_effect1']),directional_derivative_inside_effect=dot(auxiliary_grad),fractions=[])
                for fraction in fractions:
                    parameters=p if fraction==0 else q if fraction==1 else jax.tree.map(lambda x,d:x+fraction*jnp.asarray(d),p,direction)
                    measures={k:float(v) for k,v in jax.device_get(evaluate(parameters,b,key)).items()}
                    loss=(measures['physical']+measures['control']+.2*measures['survival']+5*measures['effect']
                        +measures['control_effect']+measures['motion_effect']+measures['absolute_motion']
                        +measures['inside_path_position']+measures['inside_path_effect'])
                    item=dict(fraction=fraction,total_loss_from_metrics=loss,metrics=measures)
                    if fraction==1:
                        for k,v in item['metrics'].items():np.testing.assert_allclose(v,proof['batches'][i]['after'][name][k],rtol=2e-6,atol=1e-7)
                        final=jax.device_get(forecast(parameters,b,key));partitions={n:0. for n in ('presence_switch','inside_switch','control_or_follow_switch','no_recorded_switch')}
                        changes={n:0 for n in ('presence','inside','control','following')};summed=0.
                        for f,base_flags,base_error in zip(final,initial_indicators,initial_contribution):
                            flags=indicators(f,b);diff={k:flags[k]!=base_flags[k] for k in flags}
                            for k,v in diff.items():changes[k]+=int(v.sum())
                            # Include preceding switches of this entity. Graph
                            # changes elsewhere can still have indirect effects.
                            presence=np.logical_or.accumulate(diff['presence'].any(1),axis=0)
                            phase=np.logical_or.accumulate(diff['inside'].any(1),axis=0)&~presence
                            graph=np.logical_or.accumulate((diff['control']|diff['following'].any(-1)).any(1),axis=0)&~presence&~phase
                            error=contributions(f,b);summed+=error.sum()/2;delta=(error-base_error)/2
                            groups={'presence_switch':presence,'inside_switch':phase,'control_or_follow_switch':graph,'no_recorded_switch':~(presence|phase|graph)}
                            for label,mask in groups.items():partitions[label]+=float(delta[mask].sum())
                        np.testing.assert_allclose(summed,item['metrics']['inside_path_effect'],rtol=2e-6,atol=1e-7)
                        np.testing.assert_allclose(sum(partitions.values()),summed-before['inside_path_effect'],rtol=2e-6,atol=1e-7)
                        arm.update(full_step_effect_change_by_switch=partitions,prediction_switch_counts=changes)
                    arm['fractions'].append(item)
                row['arms'][name]=arm
            result['batches'].append(row);save()
            print(json.dumps(dict(batch=i,inside_effect_before=before['inside_path_effect'],arms={n:dict(
                derivative=v['directional_derivative_inside_effect'],full_step=v['fractions'][-1]['metrics']['inside_path_effect'],
                switches=v['prediction_switch_counts'],partition=v['full_step_effect_change_by_switch']) for n,v in row['arms'].items()})),flush=True)
        if any(sha(p)!=h for p,h in hashes.items()):raise ValueError('Frozen diagnostic inputs changed')
        result['status']='complete';save()
    except BaseException as error:
        result.update(status='failed',error=repr(error));save();raise


if __name__=='__main__':main()
