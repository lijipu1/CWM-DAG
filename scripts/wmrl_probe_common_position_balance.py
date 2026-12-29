#!/usr/bin/env python3
"""Compare complete original and common-position-balanced Adam updates.

Keep all102 parameters, all original plus phase losses, the exact forward model,
eight fitting batches, p/q, physical units and frozen masks. Balance only the
common-position/remaining-response gradient norms before the original Adam.
Temporary updates are discarded; this does not qualify or select a model.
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
    from scripts.wmrl_adapt_action_dynamics import mask_joint_hdv_graph_gradients,common_position_task_values,balance_common_position_gradients
    from src.wmrl import rssm_training as T,action_response as R,response_sampling as S,causal_rewards as C
    import jax,jax.numpy as jnp,optax
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();load=lambda p:json.loads(Path(p).read_text())
    proof=load(a.reference_probe);protocol=load(a.protocol);preflight=load(a.preflight)
    if preflight['status']!='complete' or preflight['tests_passed']!=6 or preflight['unchanged_full_model_modules']!=28:raise ValueError('Complete preflight required')
    if proof['status']!='complete' or len(proof['batches'])!=8:raise ValueError('Complete original eight-batch control required')
    for d in (preflight,proof):
        if any(sha(p)!=h for p,h in d['source_sha256'].items()):raise ValueError('Frozen preceding inputs changed')
    if proof['source_sha256'].get(str(a.model))!=sha(a.model) or protocol['parent_sha256']!=sha(a.model):raise ValueError('Different initial model')
    if protocol['phase_proposal_weight']!=1:raise ValueError('Preserve complete phase-supervision loss')
    if Path(R.__file__).resolve()!=a.code/'src/wmrl/action_response.py':raise ValueError('Wrong model source')
    files=[Path(__file__).resolve(),a.preflight,a.model,a.protocol,a.reference_probe,
           a.reference_code/'src/wmrl/action_response.py',a.code/'scripts/wmrl_atomic_json.py',
           a.code/'scripts/wmrl_adapt_action_dynamics.py',*sorted((a.code/'src/wmrl').glob('*.py'))]
    hashes={str(p):sha(p) for p in files}
    result=dict(status='preparing',scope=__doc__,source_sha256=hashes,batches=[],legacy_arrays_byte_equal=0,
                model_updated=False,actor_trained=False,joint_qualified=False)
    save=lambda:write(a.output,result)
    save()
    try:
        rows=[];held=set(protocol['response_held_training_seeds'])
        for source in protocol['sources']['responses']+protocol['sources']['additional_training_responses']:
            pool,manifest=R.load(source,'train',path_progress=True,exit_support=True)
            if manifest!=protocol['response_manifest'][source]:raise ValueError('Original population changed')
            rows.extend(r for r in pool if r['metadata']['seed'] not in held)
        if len(rows)!=4144:raise ValueError('Complete fitting pool required')
        motion=R.motion_effect_normalization(rows,20);sampling=S.training_statistics(rows,20)
        statistics=R.inside_path_effect_statistics(rows,20);path_scale=jnp.asarray(statistics['scale'])
        if motion.tolist()!=protocol['motion_effect_normalization']:raise ValueError('Motion scale changed')
        for got,expected in [(sampling,protocol['response_sampling']),(statistics,protocol['inside_path_effect_statistics'])]:
            if {k:np.asarray(v).tolist() for k,v in got.items()}!=expected:raise ValueError('Sampling/normalization changed')
        rng=np.random.default_rng(88433);batches=[]
        for i in range(8):
            ix,importance=S.sample(rng,len(rows),sampling['active_indices'],8)
            if [rows[int(j)]['metadata'] for j in ix]!=proof['batches'][i]['cases']:raise ValueError('Original batch changed')
            b=R.sample(rows,ix);b.update(sampling_importance=importance,loss_denominators=sampling['mean_denominators']);batches.append(b)
        del rows,pool;gc.collect()
        wm=pickle.loads(a.model.read_bytes());C.validate(wm['params']);p=jax.tree.map(jnp.asarray,wm['params'])
        if len(p)!=102:raise ValueError('Complete parameter schema required')
        mean=jnp.asarray(wm['mean']);std=jnp.asarray(wm['scale'])
        spec=importlib.util.spec_from_file_location('reference_phase_response',a.reference_code/'src/wmrl/action_response.py')
        old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
        def objective(p,b,key,reference=False):
            module=old if reference else R
            kwargs=dict(absolute_motion_weight=1.,path_position_weight=1.,path_effect_scale=path_scale,path_common_weight=1.,phase_proposal_weight=1.)
            sl,sm=module.response_loss(p,b,mean,std,key,20,True,protocol['motion_recovery'],motion,True,**kwargs)
            ml,mm=module.response_loss(p,b,mean,std,key,20,False,protocol['motion_recovery'],motion,True,**kwargs)
            return .5*sl+.5*ml,{k:.5*sm[k]+.5*mm[k] for k in sm}
        gradient=jax.jit(jax.value_and_grad(objective,has_aux=True),static_argnums=(3,))
        evaluate=jax.jit(lambda p,b,k:objective(p,b,k)[1])
        def tasks(p,b,key):
            loss,metrics=objective(p,b,key)
            return common_position_task_values(loss,metrics,jnp),metrics
        jacobian=jax.jit(jax.jacrev(tasks,has_aux=True))
        balance=jax.jit(lambda jac:balance_common_position_gradients(jac,T.outcome_readout))
        if protocol['lr']!=3e-5:raise ValueError('Original Adam changed')
        optimizer=optax.chain(optax.clip_by_global_norm(10),optax.adam(protocol['lr']))
        mask=lambda g,xp:mask_joint_hdv_graph_gradients(g,T.outcome_readout,xp)
        @jax.jit
        def update(p,g):
            change,_=optimizer.update(mask(g,jnp),optimizer.init(p),p)
            return optax.apply_updates(p,mask(change,jnp))
        norm=lambda g:float(np.sqrt(sum(np.square(np.asarray(v),dtype=np.float64).sum() for v in g.values())))
        result['status']='probing';save()
        for i,b in enumerate(batches):
            key=jax.random.key(88433+i)
            (old_loss,old_metrics),old_g=jax.device_get(gradient(p,b,key,True))
            (loss,before),g=jax.device_get(gradient(p,b,key,False))
            for got,expected in [(loss,old_loss),*[(before[k],old_metrics[k]) for k in before],*[(g[k],old_g[k]) for k in g]]:
                np.testing.assert_array_equal(got,expected);result['legacy_arrays_byte_equal']+=1
            for k,v in before.items():np.testing.assert_allclose(v,proof['batches'][i]['before'][k],rtol=2e-6,atol=1e-7)
            jac,split_metrics=jacobian(p,b,key)
            for k,v in split_metrics.items():np.testing.assert_allclose(v,before[k],rtol=2e-6,atol=1e-7)
            balanced,details=balance(jac);details={k:float(v) for k,v in details.items()}
            summed=mask({k:np.asarray(v).sum(0) for k,v in jac.items()},np);allowed=mask(g,np)
            residual=norm({k:np.asarray(summed[k],np.float64)-allowed[k] for k in allowed})/max(norm(allowed),1e-30)
            np.testing.assert_allclose(norm(balanced),norm(summed),rtol=2e-6,atol=1e-7)
            after={}
            for arm,direction in [('original',g),('balanced_common',balanced)]:
                q=update(p,direction);delta={k:np.asarray(q[k])-np.asarray(p[k]) for k in p};valid=mask(delta,np)
                if any(not np.array_equal(delta[k],valid[k]) for k in delta):raise ValueError('Frozen parameter changed')
                metrics=jax.device_get(evaluate(q,b,key))
                if arm=='original':
                    for k,v in metrics.items():np.testing.assert_allclose(v,proof['batches'][i]['after']['phase_proposal'][k],rtol=2e-6,atol=1e-7)
                after[arm]={k:float(v) for k,v in metrics.items()}
            row=dict(batch=i,before={k:float(v) for k,v in before.items()},after=after,
                gradient_metrics=details,split_sum_relative_l2=float(residual),cases=proof['batches'][i]['cases'])
            if not all(np.isfinite(v) for m in [row['before'],*after.values()] for v in m.values()):raise ValueError('Nonfinite objective')
            result['batches'].append(row);save();print(json.dumps({k:v for k,v in row.items() if k!='cases'}),flush=True)
        for row in result['batches']:
            for metrics in [row['before'],*row['after'].values()]:metrics['joint_inside_path']=metrics['inside_path_effect']+metrics['inside_path_common']
        summary={}
        for metric in ('phase_proposal_excess','joint_inside_path','inside_path_common','inside_path_effect','inside_path_position','absolute_motion','physical','motion_effect','control','control_effect','survival'):
            initial=np.array([r['before'][metric] for r in result['batches']]);original=np.array([r['after']['original'][metric] for r in result['batches']]);new=np.array([r['after']['balanced_common'][metric] for r in result['batches']])
            summary[metric]=dict(before=float(initial.mean()),original=float(original.mean()),balanced_common=float(new.mean()),
                better_than_original=int(np.count_nonzero(new<original)),better_than_parent=int(np.count_nonzero(new<initial)))
        if any(sha(p)!=h for p,h in hashes.items()):raise ValueError('Frozen input changed')
        result.update(status='complete',summary=summary);save();print(json.dumps(summary),flush=True)
    except BaseException as error:
        result.update(status='failed',error=repr(error));save();raise


if __name__=='__main__':main()
