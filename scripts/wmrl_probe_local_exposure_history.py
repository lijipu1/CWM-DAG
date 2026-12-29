#!/usr/bin/env python3
"""Test whether causal local-control history improves complete conditional heads.

All72 training teachers and original30/6 seed partition; original349 inputs and
128/64 hidden layers/four outputs retained. Add36 causal local-history features
with zero initial input weights. Same5000 steps/rows/losses, fixed final models.
This CPU information test cannot qualify a world model or a controller.
"""
from pathlib import Path
import argparse,csv,hashlib,json,os,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from scripts.wmrl_atomic_json import write
from scripts.wmrl_probe_observed_cost_features import extract,initial_parameters,append_zero_inputs,HELD
from scripts.wmrl_probe_signed_cost_supervision import decode,objectives
from src.wmrl import local_exposure_diagnostic as L,arrivals as A,graph as G


def extra_features(row):
    runtime=Path(row['pair'])/'controlled/runtime'
    lookup=A.canonical_lane_lookup(json.loads((runtime/'rl_contract.json').read_text())['lane_ids'])
    with np.load(runtime/'rl_transitions.npz') as z:
        raw=z['tokens'].astype(np.float32);mask=z['mask'];vid=z['vid'];ctrl=z['controllable'];lane=z['lane']
    lane=np.where(lane>=0,lookup[np.maximum(lane,0)],-1)
    values=L.trajectory(raw,mask,vid,ctrl,lane)
    frame,slot=np.nonzero(mask);identity=vid[frame,slot];order=np.argsort(identity,kind='stable')
    identity=identity[order];frame=frame[order];slot=slot[order]
    ends=np.r_[np.flatnonzero(np.diff(identity)),len(identity)-1]
    registry=json.loads((runtime/'rl_vehicle_ids.json').read_text())
    with (Path(row['pair'])/'paired_vehicle_deltas.csv').open() as stream:labels={r['vehicle_id'] for r in csv.DictReader(stream)}
    ends=np.array([i for i in ends if registry[int(identity[i])] in labels])
    return values[frame[ends],slot[ends]]


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--measurements',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    if os.environ.get('JAX_PLATFORMS')!='cpu':raise ValueError('CPU-only independent information test')
    measured=json.loads(a.measurements.read_text())
    if measured['status']!='complete' or measured['development_used'] or measured['blind_used'] or len(measured['results'])!=72:
        raise ValueError('Complete training-only72-teacher measurement proof required')
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    files=[Path(__file__).resolve(),a.measurements.resolve(),ROOT/'scripts/wmrl_atomic_json.py',
        ROOT/'scripts/wmrl_probe_observed_cost_features.py',ROOT/'scripts/wmrl_probe_signed_cost_supervision.py',
        *[ROOT/'src/wmrl'/name for name in ('local_exposure_diagnostic.py','causal_features.py','graph.py','path_progress.py','obs.py','arrivals.py')],
        ROOT/'src/control/conflict_gap_controller.py',*[ROOT/name for name in G.geometry_contract()['sha256']],
        *[Path(row['pair'])/'controlled/runtime/rl_contract.json' for row in measured['results']]]
    hashes={str(p):sha(p) for p in files}
    a.output.mkdir();save=lambda name,value:write(a.output/name,value)
    protocol=dict(status='preparing',scope=__doc__,source_sha256=hashes,steps=5000,batch=512,lr=.0001,seed=76141,
        held_training_seeds=sorted(HELD),selection='fixed final5000, no held evaluation until both checkpoints saved',
        original_inputs=349,additional_inputs=36,hidden_layers=[128,64],outputs=4,
        initialization='shared fresh parameters; added36 input rows zero; all original layers trainable',
        extra_inputs='current/integral/absolute-peak local controlled-ICV conflict and leader exposure; no outcomes/future/IDs as features',
        original_losses='four conditional objectives plus0.25 role-normalized MSE, unchanged',
        sampling='same512 rows, half uniform/half positive HDV with exact inverse-probability correction',
        development_used=False,blind_used=False,actor_trained=False,joint_qualified=False,complete_teachers=0)
    save('protocol.json',protocol);parts=[]
    for row in measured['results']:
        d=extract(row);extra=extra_features(row)
        if len(extra)!=len(d['x']):raise ValueError('Lost or reordered measured population')
        d['x']=np.concatenate([d['x'][:,:349],extra],-1);parts.append(d)
        protocol['complete_teachers']+=1;save('protocol.json',protocol)
    data={k:np.concatenate([p[k] for p in parts]) for k in parts[0]};del parts
    held=np.isin(data['seed'],list(HELD));fit=~held
    if (int(fit.sum()),int(held.sum()))!=(12032,2367):raise ValueError('Original measured population changed')
    mean=data['x'][fit].mean(0);scale=np.maximum(data['x'][fit].std(0),.1)
    x=np.clip((data['x'][fit]-mean)/scale,-20,20);y=data['y'][fit];r=data['r'][fit]
    counts=r.sum(0);positive=np.flatnonzero(y[:,2]>0);positive_count=(r[:,2]*(y[:,2]>0)).sum()
    zero=np.sum(y*y*r,0)/counts
    import jax,jax.numpy as jnp,optax
    initial=initial_parameters(76141)
    heads={name:jax.tree.map(jnp.asarray,p) for name,p in [('original349',initial),('local_history385',append_zero_inputs(initial,36))]}
    optimizer=optax.chain(optax.clip_by_global_norm(10),optax.adam(.0001));states={k:optimizer.init(p) for k,p in heads.items()}
    np.testing.assert_allclose(decode(heads['original349'],x[:512,:349])[1],decode(heads['local_history385'],x[:512])[1],atol=1e-6,rtol=1e-6)
    protocol.update(status='running',devices=[str(d) for d in jax.devices()],fitting_rows=len(x),held_rows=int(held.sum()),
        fitting_normalization_sha256=hashlib.sha256(mean.tobytes()+scale.tobytes()).hexdigest(),
        fitting_extra_nonzero_rows=int(np.any(data['x'][fit,349:]!=0,axis=-1).sum()))
    save('protocol.json',protocol)
    @jax.jit
    def update(p,state,xb,yb,rb,importance):
        def loss(p):
            z,amp=decode(p,xb)
            return objectives(z,amp,yb,rb,jnp.zeros(len(xb)),importance,counts,positive_count,zero,len(x))[0]
        value,g=jax.value_and_grad(loss)(p);change,state=optimizer.update(g,state,p)
        return optax.apply_updates(p,change),state,value
    rng=np.random.default_rng(76141)
    for step in range(1,5001):
        ix=np.r_[rng.integers(len(x),size=256),rng.choice(positive,size=256)]
        probability=.5/len(x)+.5*(y[ix,2]>0)/len(positive);importance=(1/(len(x)*probability)).astype(np.float32)
        losses={}
        for name,p in heads.items():
            heads[name],states[name],value=update(p,states[name],x[ix,:p['w0'].shape[0]],y[ix],r[ix],importance)
            losses[name]=float(value)
        if not all(np.isfinite(v) for v in losses.values()):raise ValueError('Nonfinite full-network fit')
        if step%500==0:print(json.dumps(dict(step=step,fitting_loss=losses)),flush=True)
    for name,p in heads.items():np.savez_compressed(a.output/(name+'.npz'),**jax.device_get(p),mean=mean[:p['w0'].shape[0]],scale=scale[:p['w0'].shape[0]])
    results={}
    for split,keep in [('fit',fit),('held_training_seeds',held)]:
        xx=np.clip((data['x'][keep]-mean)/scale,-20,20);yy=data['y'][keep];rr=data['r'][keep];seeds=data['seed'][keep]
        scores={};baseline=np.sum(yy*yy*rr,0,dtype=np.float64)
        for name,p in heads.items():
            pred=np.concatenate([np.asarray(decode(p,xx[i:i+4096,:p['w0'].shape[0]])[1]) for i in range(0,len(xx),4096)])
            error=(pred-yy)**2*rr
            scores[name]=dict(conditional_mse_to_zero=(error.sum(0,dtype=np.float64)/baseline).tolist(),
                per_seed={str(s):dict(error=error[seeds==s].sum(0,dtype=np.float64).tolist(),
                    zero=np.sum(yy[seeds==s]**2*rr[seeds==s],0,dtype=np.float64).tolist()) for s in sorted(set(seeds.tolist()))})
        results[split]=scores
    if any(sha(p)!=h for p,h in hashes.items()):raise ValueError('Frozen input changed')
    protocol['status']='complete';save('report.json',dict(results=results,joint_qualified=False,actor_trained=False));save('protocol.json',protocol)
    print(json.dumps({s:{n:v['conditional_mse_to_zero'] for n,v in rows.items()} for s,rows in results.items()}),flush=True)


if __name__=='__main__':main()
