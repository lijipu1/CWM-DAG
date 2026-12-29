#!/usr/bin/env python3
"""Test paired absolute-cost auxiliary supervision without native input leakage.

Keep the full349-128-64-4 conditional head, original losses, sampling, all5000
steps and the six original whole-seed folds. Two additional linear outputs on
the complete64-dimensional hidden state predict controlled/native final costs.
Those values are target-only; deployed reward still uses the original outputs.
Auxiliary labels are normalized on fitting30 seeds only, with fixed weight0.25.
This conditional-head test cannot qualify or replace the complete world model.
"""
from pathlib import Path
import argparse, hashlib, json, os, sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from scripts.wmrl_atomic_json import write
from scripts.wmrl_probe_observed_cost_features import extract,initial_parameters
from scripts.wmrl_probe_signed_cost_supervision import decode,objectives


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('measurements','reference','output'):
        ap.add_argument('--'+name,type=Path,required=True)
    a=ap.parse_args()
    for k,v in vars(a).items():setattr(a,k,v.resolve())
    if a.output.exists():raise FileExistsError(a.output)
    if os.environ.get('JAX_PLATFORMS')!='cpu':raise ValueError('CPU-only conditional-head control required')
    load=lambda p:json.loads(Path(p).read_text())
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    measured=load(a.measurements);reference=load(a.reference/'protocol.json')
    prior=load(a.reference/'fold_results.json')
    if (measured['status']!='complete' or measured['development_used'] or measured['blind_used']
            or measured['model_fitted'] or len(measured['results'])!=72):
        raise ValueError('Complete original72 training teachers required')
    seeds=[*range(1001,1025),*range(1049,1061)]
    folds=[seeds[i::6] for i in range(6)]
    if (reference['status']!='complete' or reference['folds']!=folds
            or reference['steps_per_model']!=5000 or reference['seed']!=76141
            or reference['terminal_batch']!=512 or reference['lr']!=.0001
            or reference['development_used'] or reference['blind_used']):
        raise ValueError('Original complete six-fold control required')
    if reference['source_sha256'].get(str(a.measurements))!=sha(a.measurements):
        raise ValueError('Measurement population changed')
    if any(sha(p)!=h for p,h in reference['source_sha256'].items()):
        raise ValueError('Reference inputs changed')
    fold5=load(next(p for p in reference['source_sha256'] if p.endswith('/dense_outcome_supervision_probe_retry1/protocol.json')))
    baseline_paths=[a.reference/f'fold{i}_original.npz' for i in range(5)]+[Path(fold5['baseline_reused_from'])]
    files=[Path(__file__).resolve(),a.measurements,a.reference/'protocol.json',a.reference/'fold_results.json',
           a.reference/'report.json',*baseline_paths,*map(Path,reference['source_sha256']),
           ROOT/'scripts/wmrl_atomic_json.py',ROOT/'scripts/wmrl_probe_observed_cost_features.py',
           ROOT/'scripts/wmrl_probe_signed_cost_supervision.py',ROOT/'src/wmrl/causal_features.py']
    hashes={str(p.resolve()):sha(p) for p in files}
    a.output.mkdir();save=lambda n,v:write(a.output/n,v)
    protocol=dict(status='preparing',scope=__doc__,source_sha256=hashes,folds=folds,steps=5000,
        seed=76141,batch=512,lr=.0001,auxiliary_weight=.25,auxiliary_outputs=['controlled_final_time_loss','native_final_time_loss'],
        architecture='complete349-128-64-4 plus independent64-to2 auxiliary readout; all original layers and outputs trainable',
        native_data_scope='training targets only; no native/future features or online lookup',
        original_losses='four conditional losses plus0.25 role-normalized terminal MSE unchanged',
        sampling='same half uniform/half HDV-positive draws with inverse probability correction and fixed denominators',
        normalization='fitting30 seeds per fold; original349 feature coordinates unchanged; auxiliary targets use fitting means/stds with0.1 floor',
        selection='fixed5000 per fold; no checkpoint or hyperparameter selection',
        baseline_reused=[str(p) for p in baseline_paths],baseline_scores_reproduced=[],completed_folds=[],
        development_used=False,blind_used=False,world_model_changed=False,actor_trained=False,joint_qualified=False)
    save('protocol.json',protocol)
    try:
        parts=[]
        for row in measured['results']:
            d=extract(row);d['x']=d['x'][:,:349]
            # These reconstructed labels are exactly the already verified CSV
            # outcomes, in the same entity order as extract. They never enter x.
            controlled=np.array([v['current_time_loss']+v['remaining_after_observation'] for v in row['rows']],np.float64)
            delta=np.array([v['paired_delta'] for v in row['rows']],np.float64);native=controlled-delta
            if native.min() < -1e-8 or controlled.min() < -1e-8:raise ValueError('Invalid physical cost label')
            d['absolute_costs']=np.stack([np.maximum(controlled,0),np.maximum(native,0)],-1).astype(np.float32)/5
            if not np.allclose(-delta[d['r'][:,0]>0]/5,d['y'][d['r'][:,0]>0,0],rtol=1e-6,atol=1e-7):
                raise ValueError('Paired reward label accounting changed')
            parts.append(d)
        data={k:np.concatenate([d[k] for d in parts]) for k in parts[0]};del parts
        if len(data['x'])!=14399 or set(data['seed'])!=set(seeds):raise ValueError('Complete terminal population changed')
        import jax,jax.numpy as jnp,optax
        if any(d.platform!='cpu' for d in jax.devices()):raise ValueError('Unexpected device')
        optimizer=optax.chain(optax.clip_by_global_norm(10),optax.adam(.0001))
        results={}
        for fold,held_seeds in enumerate(folds):
            fit=~np.isin(data['seed'],held_seeds);held=~fit
            mean=data['x'][fit].mean(0);scale=np.maximum(data['x'][fit].std(0),.1)
            x=np.clip((data['x'][fit]-mean)/scale,-20,20);y=data['y'][fit];r=data['r'][fit]
            target_mean=data['absolute_costs'][fit].mean(0);target_scale=np.maximum(data['absolute_costs'][fit].std(0),.1)
            targets=(data['absolute_costs'][fit]-target_mean)/target_scale
            counts=r.sum(0);positive=np.flatnonzero(y[:,2]>0)
            positive_count=(r[:,2]*(y[:,2]>0)).sum();zero=np.sum(y*y*r,0)/counts
            with np.load(baseline_paths[fold]) as z:
                np.testing.assert_array_equal(mean,z['mean']);np.testing.assert_array_equal(scale,z['scale'])
                baseline={k:jnp.asarray(z[k]) for k in z.files if k not in ('mean','scale')}
            def scores(p,keep):
                xx=np.clip((data['x'][keep]-mean)/scale,-20,20);yy=data['y'][keep];rr=data['r'][keep];ss=data['seed'][keep]
                prediction=np.concatenate([np.asarray(decode(p,xx[i:i+4096])[1]) for i in range(0,len(xx),4096)])
                error=(prediction-yy)**2*rr;zz=yy**2*rr
                return dict(conditional_mse_to_zero=(error.sum(0,dtype=np.float64)/zz.sum(0,dtype=np.float64)).tolist(),
                    per_seed={str(s):dict(error=error[ss==s].sum(0,dtype=np.float64).tolist(),
                        zero=zz[ss==s].sum(0,dtype=np.float64).tolist()) for s in sorted(set(ss.tolist()))})
            # Reproduction cannot select settings: this coefficient and full
            # budget were fixed before reading any new candidate held result.
            original=scores(baseline,held)
            if original!=prior[str(fold)]['models']['original']:
                raise ValueError('Reused original score not exactly reproduced in fold'+str(fold))
            protocol['baseline_scores_reproduced'].append(fold)
            p=jax.tree.map(jnp.asarray,initial_parameters(76141))
            if set(p)!=set(baseline) or any(p[k].shape!=v.shape for k,v in baseline.items()):
                raise ValueError('Complete original head changed')
            initial={k:v for k,v in p.items()}
            p.update(aux_w=jnp.zeros((64,2)),aux_b=jnp.zeros(2));state=optimizer.init(p)
            def auxiliary_prediction(params,inputs):
                h=jax.nn.leaky_relu(inputs@params['w0']+params['b0'],.01)
                h=jax.nn.leaky_relu(h@params['w1']+params['b1'],.01)
                return h@params['aux_w']+params['aux_b']
            def original_loss(params,xb,yb,rb,importance):
                z,amp=decode(params,xb)
                return objectives(z,amp,yb,rb,jnp.zeros(len(xb)),importance,counts,positive_count,zero,len(x))[0]
            xb,yb,rb=x[:512],y[:512],r[:512];weight=np.ones(512,np.float32)
            old_value,old_grad=jax.value_and_grad(original_loss)(initial,xb,yb,rb,weight)
            new_value,new_grad=jax.value_and_grad(original_loss)(p,xb,yb,rb,weight)
            for key in initial:np.testing.assert_array_equal(np.asarray(old_grad[key]),np.asarray(new_grad[key]))
            np.testing.assert_array_equal(np.asarray(old_value),np.asarray(new_value))
            if np.any(np.asarray(new_grad['aux_w'])) or np.any(np.asarray(new_grad['aux_b'])):
                raise ValueError('Auxiliary parameters leaked into original reward objective')
            @jax.jit
            def update(p,state,xb,yb,rb,importance,target):
                def loss(p):
                    original=original_loss(p,xb,yb,rb,importance)
                    penalty=.25*jnp.mean((auxiliary_prediction(p,xb)-target)**2*importance[:,None])
                    return original+penalty,(original,penalty)
                (value,terms),g=jax.value_and_grad(loss,has_aux=True)(p)
                change,state=optimizer.update(g,state,p)
                return optax.apply_updates(p,change),state,value,terms
            protocol.update(status='running',current_fold=fold);save('protocol.json',protocol)
            rng=np.random.default_rng(76141)
            for step in range(1,5001):
                ix=np.r_[rng.integers(len(x),size=256),rng.choice(positive,size=256)]
                probability=.5/len(x)+.5*(y[ix,2]>0)/len(positive)
                importance=(1/(len(x)*probability)).astype(np.float32)
                p,state,value,terms=update(p,state,x[ix],y[ix],r[ix],importance,targets[ix])
                if not np.isfinite(float(value)):raise ValueError('Nonfinite objective')
                if step==1 and not np.any(np.asarray(p['aux_w'])):
                    raise ValueError('Auxiliary head did not receive a learning signal')
                if step%1000==0:print(json.dumps(dict(fold=fold,step=step,original_loss=float(terms[0]),paired_cost_auxiliary=float(terms[1]))),flush=True)
            # Save the predeclared terminal checkpoint before scoring held data.
            np.savez_compressed(a.output/f'fold{fold}_paired_absolute.npz',**jax.device_get(p),mean=mean,scale=scale,target_mean=target_mean,target_scale=target_scale)
            results[str(fold)]=dict(held_seeds=held_seeds,fitting_entities=len(x),held_entities=int(held.sum()),
                models=dict(original=original,paired_absolute=scores(p,held)),fitting_paired_absolute=scores(p,fit),original_value_and_gradients_byte_equal=True,
                target_mean=target_mean.tolist(),target_scale=target_scale.tolist())
            protocol['completed_folds'].append(fold);save('fold_results.json',results);save('protocol.json',protocol)
        combined={name:{s:row for fold in results.values() for s,row in fold['models'][name]['per_seed'].items()} for name in ('original','paired_absolute')}
        if any(set(rows)!=set(map(str,seeds)) for rows in combined.values()):raise ValueError('Incomplete out-of-fold population')
        old=np.array([combined['original'][str(s)]['error'] for s in seeds]);new=np.array([combined['paired_absolute'][str(s)]['error'] for s in seeds])
        zero=np.array([combined['original'][str(s)]['zero'] for s in seeds])
        np.testing.assert_array_equal(zero,np.array([combined['paired_absolute'][str(s)]['zero'] for s in seeds]))
        ix=np.random.default_rng(76141).integers(36,size=(4000,36));delta=new-old
        report=dict(original_ratio=(old.sum(0)/zero.sum(0)).tolist(),candidate_ratio=(new.sum(0)/zero.sum(0)).tolist(),
            paired_ratio_difference=(delta.sum(0)/zero.sum(0)).tolist(),
            paired_ratio_difference_bootstrap95=np.quantile(delta[ix].sum(1)/zero[ix].sum(1),[.025,.975],axis=0).tolist(),
            bootstrap_scope='36 paired training seeds conditional on fixed models; no uncertainty over retraining',
            per_seed=combined,entities=14399,folds=6,world_model_changed=False,actor_trained=False,joint_qualified=False)
        if any(sha(p)!=h for p,h in hashes.items()):raise ValueError('Frozen experiment inputs changed')
        protocol['status']='complete';save('report.json',report);save('protocol.json',protocol)
        print(json.dumps({k:v for k,v in report.items() if k!='per_seed'}),flush=True)
    except BaseException as error:
        protocol.update(status='failed',error=repr(error));save('protocol.json',protocol);raise


if __name__=='__main__':main()
