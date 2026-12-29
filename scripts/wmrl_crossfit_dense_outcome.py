#!/usr/bin/env python3
"""Six-fold seed crossfit of the fixed dense-outcome information experiment.

Each fold holds six of the original36 training seeds, trains on30, and reports
only its held entities. Every entity contributes once out of fold. Retain the
complete349-128-64-4 networks, original terminal loss and the fixed0.25 dense
auxiliary. No hyperparameter or checkpoint selection, development, or blind use.
Reuse completed fold5 only after exact inputs/normalization/population checks.
"""
from pathlib import Path
import argparse,functools,hashlib,json,os,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from scripts.wmrl_atomic_json import write
from scripts.wmrl_probe_observed_cost_features import extract,initial_parameters,HELD
from scripts.wmrl_probe_signed_cost_supervision import decode,objectives
from scripts.wmrl_probe_dense_outcome_supervision import prefix_rows


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('measurements','completed-fold5','output'):ap.add_argument('--'+name,type=Path,required=True)
    a=ap.parse_args();a.measurements=a.measurements.resolve();a.completed_fold5=a.completed_fold5.resolve()
    if a.output.exists():raise FileExistsError(a.output)
    if os.environ.get('JAX_PLATFORMS')!='cpu':raise ValueError('CPU-only information crossfit required')
    measured=json.loads(a.measurements.read_text());completed=json.loads((a.completed_fold5/'protocol.json').read_text())
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    if measured['status']!='complete' or measured['development_used'] or measured['blind_used'] or len(measured['results'])!=72:
        raise ValueError('Original full training-only measurements required')
    if completed['status']!='complete' or completed['steps']!=5000 or completed['auxiliary_weight']!=.25:
        raise ValueError('Completed fixed fold5 required')
    if any(sha(p)!=h for p,h in completed['source_sha256'].items()):raise ValueError('Completed fold5 inputs changed')
    if completed['source_sha256'].get(str(a.measurements))!=sha(a.measurements):raise ValueError('Different measurement population')
    seeds=[*range(1001,1025),*range(1049,1061)];folds=[seeds[i::6] for i in range(6)]
    if set(folds[5])!=HELD:raise ValueError('Original seed-held fold changed')
    files=[Path(__file__).resolve(),a.measurements,a.completed_fold5/'protocol.json',a.completed_fold5/'report.json',
        a.completed_fold5/'dense_prefix_auxiliary.npz',Path(completed['baseline_reused_from']),
        *[ROOT/'scripts'/name for name in ('wmrl_atomic_json.py','wmrl_probe_observed_cost_features.py',
            'wmrl_probe_signed_cost_supervision.py','wmrl_probe_dense_outcome_supervision.py')],ROOT/'src/wmrl/causal_features.py']
    hashes={str(p.resolve()):sha(p) for p in files};a.output.mkdir();save=lambda n,v:write(a.output/n,v)
    protocol=dict(status='preparing',scope=__doc__,source_sha256=hashes,folds=folds,seed=76141,auxiliary_seed=76142,
        steps_per_model=5000,terminal_batch=512,auxiliary_batch=512,auxiliary_weight=.25,lr=.0001,
        normalization='separate fitting terminal entities in each fold; same349 feature coordinates for both arms',
        sampling='paired original terminal draws and separate entity-balanced auxiliary RNG; original RNG never advanced by auxiliary',
        selection='fixed5000 in every fold; no tuning/selection from held labels',fold5_reused=True,
        development_used=False,blind_used=False,world_model_changed=False,actor_trained=False,joint_qualified=False,completed_folds=[])
    save('protocol.json',protocol);parts=[];prefixes=[];offsets=[0]
    for row in measured['results']:
        d=extract(row);d['x']=d['x'][:,:349];xx,ptr=prefix_rows(row,d)
        parts.append(d);prefixes.append(xx);offsets.extend((ptr[1:]+offsets[-1]).tolist())
    data={k:np.concatenate([p[k] for p in parts]) for k in parts[0]};del parts
    dense=np.concatenate(prefixes);del prefixes;offsets=np.asarray(offsets,np.int64)
    if len(data['x'])!=14399 or set(data['seed'])!=set(seeds):raise ValueError('Original complete entity population changed')
    import jax,jax.numpy as jnp,optax
    optimizer=optax.chain(optax.clip_by_global_norm(10),optax.adam(.0001));results={}
    for fold,held_seeds in enumerate(folds):
        fit=~np.isin(data['seed'],held_seeds);held=~fit;fit_indices=np.flatnonzero(fit)
        mean=data['x'][fit].mean(0);scale=np.maximum(data['x'][fit].std(0),.1)
        x=np.clip((data['x'][fit]-mean)/scale,-20,20);y=data['y'][fit];r=data['r'][fit]
        counts=r.sum(0);positive=np.flatnonzero(y[:,2]>0);positive_count=(r[:,2]*(y[:,2]>0)).sum();zero=np.sum(y*y*r,0)/counts
        if fold==5:
            if len(x)!=12032 or held.sum()!=2367:raise ValueError('Fold5 entity partition changed')
            if int((offsets[fit_indices+1]-offsets[fit_indices]).sum())!=completed['fitting_prefixes']:
                raise ValueError('Fold5 complete prefix population changed')
            for path in (a.completed_fold5/'dense_prefix_auxiliary.npz',Path(completed['baseline_reused_from'])):
                with np.load(path) as z:
                    np.testing.assert_array_equal(mean,z['mean']);np.testing.assert_array_equal(scale,z['scale'])
            prior=json.loads((a.completed_fold5/'report.json').read_text())['results']['held_training_seeds']
            results[str(fold)]=dict(held_seeds=held_seeds,fitting_entities=len(x),held_entities=int(held.sum()),
                reused=True,models=prior)
        else:
            initial=jax.tree.map(jnp.asarray,initial_parameters(76141));models={n:jax.tree.map(lambda v:v.copy(),initial) for n in ('original','dense_prefix_auxiliary')}
            states={n:optimizer.init(p) for n,p in models.items()};rng=np.random.default_rng(76141);arng=np.random.default_rng(76142)
            @functools.partial(jax.jit,static_argnames=('auxiliary',))
            def update(p,state,xb,yb,rb,importance,extra_x,extra_y,extra_r,auxiliary):
                def loss(p):
                    z,amp=decode(p,xb)
                    value=objectives(z,amp,yb,rb,jnp.zeros(len(xb)),importance,counts,positive_count,zero,len(x))[0]
                    if auxiliary:
                        _,prediction=decode(p,extra_x)
                        extra=sum(jnp.mean((prediction[:,k]-extra_y[:,k])**2*extra_r[:,k])*(len(x)/counts[k])/zero[k] for k in range(3))/3
                        value+=.25*extra
                    return value
                value,g=jax.value_and_grad(loss)(p);change,state=optimizer.update(g,state,p)
                return optax.apply_updates(p,change),state,value
            protocol.update(status='running',current_fold=fold);save('protocol.json',protocol)
            for step in range(1,5001):
                ix=np.r_[rng.integers(len(x),size=256),rng.choice(positive,size=256)]
                probability=.5/len(x)+.5*(y[ix,2]>0)/len(positive);importance=(1/(len(x)*probability)).astype(np.float32)
                entity=fit_indices[arng.integers(len(x),size=512)];length=offsets[entity+1]-offsets[entity]
                row=offsets[entity]+(arng.random(512)*length).astype(np.int64);extra_x=np.clip((dense[row]-mean)/scale,-20,20)
                losses={}
                for name,p in models.items():
                    models[name],states[name],value=update(p,states[name],x[ix],y[ix],r[ix],importance,
                        extra_x,data['y'][entity],data['r'][entity],name!='original');losses[name]=float(value)
                if not all(np.isfinite(v) for v in losses.values()):raise ValueError('Nonfinite complete network objective')
                if step%1000==0:print(json.dumps(dict(fold=fold,step=step,fitting_loss=losses)),flush=True)
            for name,p in models.items():np.savez_compressed(a.output/f'fold{fold}_{name}.npz',**jax.device_get(p),mean=mean,scale=scale)
            xx=np.clip((data['x'][held]-mean)/scale,-20,20);yy=data['y'][held];rr=data['r'][held];ss=data['seed'][held];scores={}
            for name,p in models.items():
                prediction=np.concatenate([np.asarray(decode(p,xx[i:i+4096])[1]) for i in range(0,len(xx),4096)])
                error=(prediction-yy)**2*rr;zero_sse=yy**2*rr
                scores[name]=dict(conditional_mse_to_zero=(error.sum(0,dtype=np.float64)/zero_sse.sum(0,dtype=np.float64)).tolist(),
                    per_seed={str(s):dict(error=error[ss==s].sum(0,dtype=np.float64).tolist(),zero=zero_sse[ss==s].sum(0,dtype=np.float64).tolist()) for s in held_seeds})
            results[str(fold)]=dict(held_seeds=held_seeds,fitting_entities=len(x),held_entities=int(held.sum()),reused=False,models=scores)
        protocol['completed_folds'].append(fold);save('fold_results.json',results);save('protocol.json',protocol)
    combined={name:{seed:row for fold in results.values() for seed,row in fold['models'][name]['per_seed'].items()} for name in ('original','dense_prefix_auxiliary')}
    if any(set(rows)!=set(map(str,seeds)) for rows in combined.values()):raise ValueError('Out-of-fold seed population incomplete')
    baseline=np.array([combined['original'][str(s)]['error'] for s in seeds]);candidate=np.array([combined['dense_prefix_auxiliary'][str(s)]['error'] for s in seeds]);zero=np.array([combined['original'][str(s)]['zero'] for s in seeds])
    np.testing.assert_array_equal(zero,np.array([combined['dense_prefix_auxiliary'][str(s)]['zero'] for s in seeds]))
    ix=np.random.default_rng(76141).integers(36,size=(4000,36));delta=candidate-baseline
    report=dict(original_ratio=(baseline.sum(0)/zero.sum(0)).tolist(),candidate_ratio=(candidate.sum(0)/zero.sum(0)).tolist(),
        paired_ratio_difference=(delta.sum(0)/zero.sum(0)).tolist(),paired_ratio_difference_bootstrap95=np.quantile(delta[ix].sum(1)/zero[ix].sum(1),[.025,.975],axis=0).tolist(),
        bootstrap_scope='36 paired training seeds conditional on fixed crossfit models; not uncertainty over retraining or world-model qualification',
        per_seed=combined,entities=14399,folds=6,actor_trained=False,joint_qualified=False)
    if any(sha(p)!=h for p,h in hashes.items()):raise ValueError('Frozen crossfit inputs changed')
    protocol['status']='complete';save('report.json',report);save('protocol.json',protocol);print(json.dumps({k:v for k,v in report.items() if k!='per_seed'}))


if __name__=='__main__':main()
