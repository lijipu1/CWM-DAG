#!/usr/bin/env python3
"""Add entity-balanced prefix outcome supervision to the complete cost network.

Keep349 inputs/128-64 hidden layers/four outputs, original terminal objectives,
terminal normalization, RNG and5000 steps. Add0.25 role-normalized outcome MSE
on uniformly sampled fitting entities and one observed prefix per entity. The
future outcome is a target only. Reuse the already completed exact baseline.
CPU information test only; no hazard head, Actor or deployment model changes.
"""
from pathlib import Path
import argparse,csv,hashlib,json,os,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from scripts.wmrl_atomic_json import write
from scripts.wmrl_probe_observed_cost_features import extract,initial_parameters,HELD
from scripts.wmrl_probe_signed_cost_supervision import decode,objectives
from src.wmrl import causal_features as C


def prefix_rows(row,terminal):
    """Every measured fitting entity and observed prefix; no new input fields."""
    runtime=Path(row['pair'])/'controlled/runtime'
    with np.load(runtime/'rl_transitions.npz') as z:
        f=C.signed_trajectory_prefix_features(z['tokens'].astype(np.float32),z['mask'],z['vid'],z['controllable'],.4)
    registry=json.loads((runtime/'rl_vehicle_ids.json').read_text())
    with (Path(row['pair'])/'paired_vehicle_deltas.csv').open() as stream:labels={r['vehicle_id'] for r in csv.DictReader(stream)}
    starts=np.r_[0,np.flatnonzero(np.diff(f['ids']))+1];ends=np.r_[starts[1:],len(f['ids'])]
    known=np.array([registry[int(f['ids'][start])] in labels for start in starts]);starts=starts[known];ends=ends[known]
    if len(starts)!=len(terminal['y']):raise ValueError('Measured entity population changed')
    features=np.concatenate([f['current'],f['history']],-1)
    if not np.array_equal(features[ends-1],terminal['x'][:,:349]):raise ValueError('Terminal feature order changed')
    rows=np.concatenate([np.arange(lo,hi) for lo,hi in zip(starts,ends)])
    offsets=np.r_[0,np.cumsum(ends-starts)]
    return features[rows],offsets


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('measurements','baseline','output'):ap.add_argument('--'+name,type=Path,required=True)
    a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    if os.environ.get('JAX_PLATFORMS')!='cpu':raise ValueError('CPU-only independent information test required')
    measured=json.loads(a.measurements.read_text());prior=json.loads((a.baseline/'protocol.json').read_text())
    if measured['status']!='complete' or measured['development_used'] or measured['blind_used'] or len(measured['results'])!=72:
        raise ValueError('Original complete72 training-teacher measurements required')
    if prior['status']!='complete' or prior['steps']!=5000 or prior['seed']!=76141 or prior['held_training_seeds']!=sorted(HELD):
        raise ValueError('Completed exact original conditional-head baseline required')
    baseline=a.baseline/'original.npz'
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    files=[Path(__file__).resolve(),a.measurements.resolve(),baseline.resolve(),a.baseline/'protocol.json',a.baseline/'report.json',
        ROOT/'scripts/wmrl_atomic_json.py',ROOT/'scripts/wmrl_probe_observed_cost_features.py',
        ROOT/'scripts/wmrl_probe_signed_cost_supervision.py',ROOT/'src/wmrl/causal_features.py']
    hashes={str(p.resolve()):sha(p) for p in files};a.output.mkdir()
    protocol=dict(status='preparing',scope=__doc__,source_sha256=hashes,seed=76141,auxiliary_seed=76142,
        steps=5000,batch=512,auxiliary_batch=512,auxiliary_weight=.25,lr=.0001,held_training_seeds=sorted(HELD),
        baseline_reused_from=str(baseline.resolve()),normalization='unchanged terminal-fitting349 coordinates only',
        original_losses='unchanged four conditional objectives and0.25 role-normalized terminal MSE',
        auxiliary='0.25 role-normalized terminal outcome MSE at observed prefixes; uniform fitting entity then uniform observed frame',
        auxiliary_denominators='original terminal entity role frequencies/zero moments; no long-trajectory overweighting',
        complete_network=True,input_features_added=False,actor_trained=False,world_model_changed=False,
        development_used=False,blind_used=False,joint_qualified=False,complete_teachers=0)
    save=lambda name,value:write(a.output/name,value);save('protocol.json',protocol)
    parts=[];dense=[];offsets=[0];fit_y=[];fit_r=[]
    for row in measured['results']:
        d=extract(row);d['x']=d['x'][:,:349];parts.append(d)
        if row['seed'] not in HELD:
            x,ptr=prefix_rows(row,d);dense.append(x);offsets.extend((ptr[1:]+offsets[-1]).tolist());fit_y.append(d['y']);fit_r.append(d['r'])
        protocol['complete_teachers']+=1;save('protocol.json',protocol)
    data={k:np.concatenate([p[k] for p in parts]) for k in parts[0]};del parts
    dense=np.concatenate(dense);offsets=np.asarray(offsets,np.int64);dense_y=np.concatenate(fit_y);dense_r=np.concatenate(fit_r)
    held=np.isin(data['seed'],list(HELD));fit=~held
    if (int(fit.sum()),int(held.sum()))!=(12032,2367) or len(offsets)!=12033:raise ValueError('Original complete entity split changed')
    np.testing.assert_array_equal(dense_y,data['y'][fit]);np.testing.assert_array_equal(dense_r,data['r'][fit])
    with np.load(baseline) as z:base={k:z[k] for k in z.files};mean=base.pop('mean');scale=base.pop('scale')
    np.testing.assert_array_equal(mean,data['x'][fit].mean(0));np.testing.assert_array_equal(scale,np.maximum(data['x'][fit].std(0),.1))
    x=np.clip((data['x'][fit]-mean)/scale,-20,20);y=data['y'][fit];r=data['r'][fit]
    counts=r.sum(0);positive=np.flatnonzero(y[:,2]>0);positive_count=(r[:,2]*(y[:,2]>0)).sum();zero=np.sum(y*y*r,0)/counts
    import jax,jax.numpy as jnp,optax
    # Reuse the original JAX CPU matrix kernels, including the first layer.
    # A NumPy-loaded first layer would silently mix numerical backends.
    base=jax.tree.map(jnp.asarray,base)
    p=jax.tree.map(jnp.asarray,initial_parameters(76141));optimizer=optax.chain(optax.clip_by_global_norm(10),optax.adam(.0001));state=optimizer.init(p)
    protocol.update(status='running',fitting_entities=len(x),held_entities=int(held.sum()),fitting_prefixes=len(dense),
        devices=[str(d) for d in jax.devices()],fitting_normalization_sha256=hashlib.sha256(mean.tobytes()+scale.tobytes()).hexdigest())
    save('protocol.json',protocol)
    @jax.jit
    def update(p,state,xb,yb,rb,importance,extra_x,extra_y,extra_r):
        def loss(p):
            z,amp=decode(p,xb)
            original=objectives(z,amp,yb,rb,jnp.zeros(len(xb)),importance,counts,positive_count,zero,len(x))[0]
            _,value=decode(p,extra_x)
            auxiliary=sum(jnp.mean((value[:,k]-extra_y[:,k])**2*extra_r[:,k])*(len(x)/counts[k])/zero[k] for k in range(3))/3
            return original+.25*auxiliary
        value,g=jax.value_and_grad(loss)(p);change,state=optimizer.update(g,state,p)
        return optax.apply_updates(p,change),state,value
    rng=np.random.default_rng(76141);aux_rng=np.random.default_rng(76142)
    for step in range(1,5001):
        ix=np.r_[rng.integers(len(x),size=256),rng.choice(positive,size=256)]
        probability=.5/len(x)+.5*(y[ix,2]>0)/len(positive);importance=(1/(len(x)*probability)).astype(np.float32)
        entity=aux_rng.integers(len(x),size=512);length=offsets[entity+1]-offsets[entity]
        rows=offsets[entity]+(aux_rng.random(512)*length).astype(np.int64)
        extra_x=np.clip((dense[rows]-mean)/scale,-20,20)
        p,state,value=update(p,state,x[ix],y[ix],r[ix],importance,extra_x,dense_y[entity],dense_r[entity])
        if not np.isfinite(float(value)):raise ValueError('Nonfinite full-network objective')
        if step%500==0:print(json.dumps(dict(step=step,fitting_loss=float(value))),flush=True)
    np.savez_compressed(a.output/'dense_prefix_auxiliary.npz',**jax.device_get(p),mean=mean,scale=scale)
    results={};original_report=json.loads((a.baseline/'report.json').read_text())['results']
    for split,keep in [('fit',fit),('held_training_seeds',held)]:
        xx=np.clip((data['x'][keep]-mean)/scale,-20,20);yy=data['y'][keep];rr=data['r'][keep];seeds=data['seed'][keep]
        scores={};baseline_zero=np.sum(yy*yy*rr,0,dtype=np.float64)
        for name,params in [('original',base),('dense_prefix_auxiliary',p)]:
            pred=np.concatenate([np.asarray(decode(params,xx[i:i+4096])[1]) for i in range(0,len(xx),4096)])
            error=(pred-yy)**2*rr;ratio=error.sum(0,dtype=np.float64)/baseline_zero
            if name=='original':np.testing.assert_array_equal(ratio,original_report[split]['original']['conditional_mse_to_zero'])
            scores[name]=dict(conditional_mse_to_zero=ratio.tolist(),per_seed={str(s):dict(error=error[seeds==s].sum(0,dtype=np.float64).tolist(),
                zero=np.sum(yy[seeds==s]**2*rr[seeds==s],0,dtype=np.float64).tolist()) for s in sorted(set(seeds.tolist()))})
        results[split]=scores
    if any(sha(p)!=h for p,h in hashes.items()):raise ValueError('Frozen input changed')
    protocol['status']='complete';save('report.json',dict(results=results,joint_qualified=False,actor_trained=False));save('protocol.json',protocol)
    print(json.dumps({s:{n:v['conditional_mse_to_zero'] for n,v in rows.items()} for s,rows in results.items()}),flush=True)


if __name__=='__main__':main()
