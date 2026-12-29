#!/usr/bin/env python3
"""Test signed HDV auxiliary supervision in the complete conditional-cost head.

Keep all 349 inputs, 128/64 hidden units, four outputs, original objectives and
sampling. The existing signed ICV output also learns signed HDV delay as an
auxiliary task; deployment reward masks and all original targets are unchanged.
This fixed terminal-cost information test is not a world-model qualification.
"""
from pathlib import Path
import argparse, hashlib, json, os, sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from scripts.wmrl_atomic_json import write
from scripts.wmrl_probe_observed_cost_features import extract,initial_parameters,HELD


def decode(p,x):
    import jax
    import jax.numpy as jnp
    h=jax.nn.leaky_relu(x@p['w0']+p['b0'],.01)
    h=jax.nn.leaky_relu(h@p['w1']+p['b1'],.01)
    z=h@p['w2']+p['b2']
    amp=jnp.stack([z[:,0],jax.nn.sigmoid(z[:,1]),jax.nn.sigmoid(z[:,2])*jax.nn.softplus(z[:,3])],-1)
    return z,amp


def objectives(z,amp,y,roles,signed,importance,counts,positive_count,zero,rows):
    import jax
    import jax.numpy as jnp
    average=lambda v,w,denom:jnp.mean(v*w*importance)*(rows/denom)
    bce=lambda v,t:jax.nn.softplus(v)-v*t
    positive=(y[:,2]>0).astype(jnp.float32)
    original=(average((amp[:,0]-y[:,0])**2,roles[:,0],counts[0])+
        average(bce(z[:,1],y[:,1]),roles[:,1],counts[1])+
        average(bce(z[:,2],positive),roles[:,2],counts[2])+
        average((jax.nn.softplus(z[:,3])-y[:,2])**2,roles[:,2]*positive,positive_count))/4
    mse=sum(average((amp[:,k]-y[:,k])**2,roles[:,k],counts[k])/zero[k] for k in range(3))/3
    # Same signed delay convention as original ICV output; no label is an input.
    auxiliary=average((z[:,0]-signed)**2,roles[:,2],counts[2])
    return original+.25*mse,auxiliary


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--measurements',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    measured=json.loads(a.measurements.read_text())
    if measured['status']!='complete' or measured['development_used'] or measured['blind_used'] or measured['model_fitted']:
        raise ValueError('Verified training-only measurement labels required')
    if len(measured['results'])!=72:raise ValueError('All72 training teachers required')
    files=[Path(__file__),ROOT/'scripts/wmrl_probe_observed_cost_features.py',ROOT/'scripts/wmrl_atomic_json.py',
           ROOT/'src/wmrl/causal_features.py',a.measurements.resolve()]
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    hashes={str(p):sha(p) for p in files}
    a.output.mkdir();save=lambda name,value:write(a.output/name,value)
    protocol=dict(status='preparing',scope=__doc__,source_sha256=hashes,steps=5000,batch=512,lr=.0001,
        seed=76141,auxiliary_weight=.25,held_training_seeds=sorted(HELD),
        architecture='complete349-128-64-4 conditional cost network in both arms; all layers trainable',
        initialization='identical fresh parameters; no pretrained or development-selected weights',
        input_change=False,target_change=False,
        auxiliary='HDV terminal signed -time_loss_delta/5 supervises existing output0; output0 remains masked from HDV rewards',
        original_losses='all four conditional objectives plus0.25 role-normalized conditional MSE, unchanged',
        sampling='same half uniform/half positive HDV terminal rows, inverse probability correction, fixed denominators',
        normalization='fitting30 training seeds only, original349 coordinates; no new observed/native/future inputs',
        selection='fixed final5000; held labels evaluated only after both final checkpoints saved',
        deployment_model_exported=False,development_used=False,blind_used=False,actor_trained=False,joint_qualified=False)
    save('protocol.json',protocol)
    for p in files:
        if p.is_relative_to(ROOT):
            target=a.output/'code_snapshot'/p.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(p.read_bytes())
    parts=[]
    for row in measured['results']:
        d=extract(row)
        d['x']=d['x'][:,:349]
        d['signed']=np.array([-r['paired_delta']/5 for r in row['rows']],np.float32)
        if not np.array_equal(np.maximum(-d['signed'],0)*d['r'][:,2],d['y'][:,2]):
            # The signed label and clipped target each round once to float32.
            if not np.allclose(np.maximum(-d['signed'],0)*d['r'][:,2],d['y'][:,2],rtol=1e-7,atol=1e-8):
                raise ValueError('Signed label does not reproduce original HDV target')
        parts.append(d)
    data={k:np.concatenate([p[k] for p in parts]) for k in parts[0]};del parts
    held=np.isin(data['seed'],list(HELD));fit=~held
    if (int(fit.sum()),int(held.sum()))!=(12032,2367):raise ValueError('Measured population changed')
    mean=data['x'][fit].mean(0);scale=np.maximum(data['x'][fit].std(0),.1)
    x=np.clip((data['x'][fit]-mean)/scale,-20,20);y=data['y'][fit];roles=data['r'][fit];signed=data['signed'][fit]
    counts=roles.sum(0);positive=np.flatnonzero(y[:,2]>0);positive_count=(roles[:,2]*(y[:,2]>0)).sum()
    zero=np.sum(y*y*roles,0)/counts
    if not np.all(zero>0) or not len(positive):raise ValueError('Undefined original objective')
    import jax,jax.numpy as jnp,optax
    initial=jax.tree.map(jnp.asarray,initial_parameters(76141))
    heads={name:jax.tree.map(lambda v:v.copy(),initial) for name in ('original','signed_hdv_auxiliary')}
    optimizer=optax.chain(optax.clip_by_global_norm(10),optax.adam(.0001));states={k:optimizer.init(p) for k,p in heads.items()}
    protocol.update(status='running',devices=[str(d) for d in jax.devices()],fitting_rows=len(x),held_rows=int(held.sum()),
        fitting_seeds=sorted(set(data['seed'][fit].tolist())),fitting_normalization_sha256=hashlib.sha256(mean.tobytes()+scale.tobytes()).hexdigest(),
        signed_hdv_training_counts=dict(negative=int(((signed>0)&(roles[:,2]>0)).sum()),
            zero=int(((signed==0)&(roles[:,2]>0)).sum()),positive=int(((signed<0)&(roles[:,2]>0)).sum())))
    save('protocol.json',protocol)
    @jax.jit
    def update(p,state,xb,yb,r,s,w,auxiliary_weight):
        def loss(p):
            z,amp=decode(p,xb)
            original,aux=objectives(z,amp,yb,r,s,w,counts,positive_count,zero,len(x))
            return original+auxiliary_weight*aux
        value,g=jax.value_and_grad(loss)(p);changes,state=optimizer.update(g,state,p)
        return optax.apply_updates(p,changes),state,value
    rng=np.random.default_rng(76141)
    for step in range(1,5001):
        ix=np.r_[rng.integers(len(x),size=256),rng.choice(positive,size=256)]
        probability=.5/len(x)+.5*(y[ix,2]>0)/len(positive);importance=(1/(len(x)*probability)).astype(np.float32)
        losses={}
        for name,p in heads.items():
            heads[name],states[name],value=update(p,states[name],x[ix],y[ix],roles[ix],signed[ix],importance,0. if name=='original' else .25)
            losses[name]=float(value)
        if not all(np.isfinite(v) for v in losses.values()):raise ValueError('Nonfinite complete-network objective')
        if step%500==0:print(json.dumps(dict(step=step,fitting_loss=losses)),flush=True)
    for name,p in heads.items():np.savez_compressed(a.output/(name+'.npz'),**jax.device_get(p),mean=mean,scale=scale)
    results={}
    for split,keep in [('fit',fit),('held_training_seeds',held)]:
        xx=np.clip((data['x'][keep]-mean)/scale,-20,20);yy=data['y'][keep];rr=data['r'][keep];seed=data['seed'][keep]
        baseline=np.sum(yy*yy*rr,0,dtype=np.float64);scores={}
        for name,p in heads.items():
            pred=np.concatenate([np.asarray(decode(p,xx[i:i+4096])[1]) for i in range(0,len(xx),4096)])
            error=np.sum((pred-yy)**2*rr,0,dtype=np.float64)
            scores[name]=dict(conditional_mse_to_zero=(error/baseline).tolist(),
                per_seed={str(s):dict(error=np.sum((pred[seed==s]-yy[seed==s])**2*rr[seed==s],0,dtype=np.float64).tolist(),
                    zero=np.sum(yy[seed==s]**2*rr[seed==s],0,dtype=np.float64).tolist()) for s in sorted(set(seed.tolist()))})
        results[split]=scores
    if any(sha(Path(p))!=h for p,h in hashes.items()):raise ValueError('Frozen input changed')
    protocol['status']='complete';save('report.json',dict(results=results,actor_trained=False,joint_qualified=False));save('protocol.json',protocol)
    print(json.dumps({split:{name:r['conditional_mse_to_zero'] for name,r in scores.items()} for split,scores in results.items()}),flush=True)


if __name__=='__main__':main()
