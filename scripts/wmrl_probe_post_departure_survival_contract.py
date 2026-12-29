#!/usr/bin/env python3
"""Attribute survival gradients using the original full-parameter JAX interface.

Use the complete frozen model and the original eight fitting batches. Express
the same cumulative log-survival gradient via per-step increments and partition
its adjoint by already predicted deletion, with an explicit unknown-origin bin.
Compare the reconstructed departure-column gradient to the original full loss.
This describes gradient routing; no model update or causal benefit is claimed.
"""
from pathlib import Path
import argparse,gc,hashlib,json,os,pickle,sys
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
        # Pass every parameter dynamically, as in the original complete gradient.
        # Closing over constant backbone weights can change floating-point
        # fusion and cross hard population thresholds at identical weights.
        head=p
        names=('causal_graph_w','causal_graph_b')
        def original(h,b,key,stochastic):
            return .2*R.response_loss(h,b,mean,scale,key,20,stochastic,protocol['motion_recovery'],motion,True,
                absolute_motion_weight=1.,path_position_weight=1.,path_effect_scale=path_scale,path_common_weight=1.)[1]['survival']
        def loss_from_log_alive(log_alive,b):
            total=jnp.asarray(0.)
            for t in range(20):
                alive=b['target_alive'][t+1];v=log_alive[t]
                error=-alive*v-(1-alive)*jnp.log(jnp.maximum(-jnp.expm1(v),1e-7))
                total+=S.population_mean(error,jnp.broadcast_to(b['prefix_mask'][-1],alive.shape),b['sampling_importance'],b['loss_denominators'][2,t],jnp)
            return .2*(total/20)
        @partial(jax.jit,static_argnums=(3,))
        def diagnose(h,b,key,stochastic):
            def increments(h):
                pred=R.response_predictions(h,b,mean,scale,key,20,stochastic,protocol['motion_recovery'],True)
                log_alive=pred['log_alive']
                inc=log_alive-jnp.concatenate([jnp.zeros_like(log_alive[:1]),log_alive[:-1]])
                return inc,(log_alive,pred['progress'])
            inc,pullback,(log_alive,progress)=jax.vjp(increments,h,has_aux=True)
            value,cotangent=jax.value_and_grad(loss_from_log_alive)(log_alive,b)
            adjoint=jnp.cumsum(cotangent[::-1],axis=0)[::-1]
            initial=b['prefix_mask'][-1];known=b['prefix_progress'][-1,...,1]>.5
            previous=jnp.concatenate([jnp.broadcast_to(known,(1,2,*known.shape)),progress[:-1,...,1]>.5])
            after=known[None,None]&(~previous)
            # Unknown origins are never interpreted as predicted deletion.
            partition=jnp.stack([known[None,None]&previous,after,jnp.broadcast_to(~known,after.shape)]).astype(log_alive.dtype)
            partition=jax.lax.stop_gradient(partition)
            parts=[pullback(adjoint*part)[0] for part in partition]
            reference_value,reference_grad=jax.value_and_grad(original)(h,b,key,stochastic)
            direct=pullback(adjoint)[0]
            valid=jnp.broadcast_to(initial,log_alive.shape);alive=b['target_alive'][1:21]
            counts=jnp.stack([jnp.sum(partition*valid,axis=(1,2,3,4)),jnp.sum(partition*valid*alive,axis=(1,2,3,4))],axis=-1)
            return value,reference_value,direct,reference_grad,parts,counts,jnp.max(jnp.abs(partition.sum(0)-1))
        result.update(status='probing',partition_names=['known_before_predicted_departure','known_after_predicted_departure','unknown_origin']);save()
        for i,b in enumerate(batches):
            outputs=[]
            for stochastic in (False,True):
                value,expected,direct,reference,parts,counts,partition_error=jax.device_get(diagnose(head,b,jax.random.key(88433+i),stochastic))
                np.testing.assert_allclose(value,expected,rtol=2e-6,atol=1e-7)
                if partition_error!=0:raise ValueError('Incomplete gradient partition')
                for k in names:
                    np.testing.assert_allclose(direct[k][...,4],reference[k][...,4],rtol=2e-6,atol=1e-7)
                    np.testing.assert_allclose(sum(g[k][...,4] for g in parts),reference[k][...,4],rtol=2e-6,atol=1e-7)
                outputs.append((float(value),reference,parts,counts))
            survival=sum(o[0] for o in outputs)/.4
            np.testing.assert_allclose(survival,proof['batches'][i]['before']['survival'],rtol=2e-6,atol=1e-7)
            flatten=lambda g:np.concatenate([np.asarray(g[k][...,4],np.float64).ravel() for k in names])
            reference=sum(flatten(o[1]) for o in outputs)/2;den=float(reference@reference)
            gradients=[sum(flatten(o[2][j]) for o in outputs)/2 for j in range(3)]
            row=dict(batch=i,survival=survival,reference_departure_gradient_l2=den**.5,
                partition_gradient_l2=[float(np.linalg.norm(g)) for g in gradients],
                signed_projection_onto_total=[float(g@reference/den) if den else None for g in gradients],
                mean_context_counts_total_and_true_alive=(sum(o[3] for o in outputs)/2).tolist(),
                original_gradient_reconstructed=True,cases=proof['batches'][i]['cases'])
            result['batches'].append(row);save();print(json.dumps({k:v for k,v in row.items() if k!='cases'}),flush=True)
        if any(sha(p)!=h for p,h in hashes.items()):raise ValueError('Frozen diagnostic input changed')
        result.update(status='complete',projection_note='Signed projections sum to1 but can be negative or exceed1; they are not percentages of error or causal effects. Counts are raw eight-batch contexts, not full-population rates.');save()
    except BaseException as error:
        result.update(status='failed',error=repr(error));save();raise


if __name__=='__main__':main()
