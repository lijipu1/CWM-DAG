#!/usr/bin/env python3
"""Controlled information test for full terminal conditional-cost networks.

This is not a world model: no departure timing, rollout, or Actor qualification
is claimed. Both complete 128/64 nonlinear heads start from the same function
and receive the same training rows. Only two currently observable inputs differ.
"""
from pathlib import Path
import argparse,csv,hashlib,json,os,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from scripts.wmrl_atomic_json import write
from src.wmrl import causal_features as C

HELD={1006,1012,1018,1024,1054,1060}


def initial_parameters(seed,features=349):
    rng=np.random.default_rng(seed);p={}
    for i,(n,m) in enumerate(((features,128),(128,64),(64,4))):
        p['w'+str(i)]=(rng.normal(size=(n,m))*np.sqrt(2/n)*(.1 if i==2 else 1)).astype(np.float32)
        p['b'+str(i)]=np.zeros(m,np.float32)
    return p


def append_zero_inputs(p,extra=2):
    result={k:v.copy() for k,v in p.items()}
    result['w0']=np.pad(result['w0'],((0,extra),(0,0)))
    return result


def extract(result):
    pair=Path(result['pair']);runtime=pair/'controlled/runtime'
    for name,digest in result['input_sha256'].items():
        if hashlib.sha256((pair/name).read_bytes()).hexdigest()!=digest:raise ValueError('Measured source changed')
    with np.load(runtime/'rl_transitions.npz') as z:
        f=C.signed_trajectory_prefix_features(z['tokens'].astype(np.float32),z['mask'],z['vid'],z['controllable'],.4)
    registry=json.loads((runtime/'rl_vehicle_ids.json').read_text())
    with (pair/'paired_vehicle_deltas.csv').open() as stream:labels={r['vehicle_id']:r for r in csv.DictReader(stream)}
    ends=np.r_[np.flatnonzero(np.diff(f['ids'])),len(f['ids'])-1]
    features=[];targets=[];roles=[]
    for i in ends:
        label=labels.get(registry[int(f['ids'][i])])
        if label is None:continue
        row=result['rows'][len(features)];icv=label['vehicle_type']=='ICV'
        tl=float(label['time_loss_delta']);waiting=float(label['waiting_time_delta'])
        if row['paired_delta']!=tl or row['role']!=('icv' if icv else 'hdv'):raise ValueError('Measurement order changed')
        features.append(np.r_[f['current'][i],f['history'][i],row['current_time_loss']/5,row['entry_time_loss']/5])
        targets.append([-tl/5,1/(1+np.exp(-np.clip((max(tl,waiting)-2)/.3,-60,60))),0] if icv else [0,0,max(tl,0)/5])
        roles.append([icv,icv,not icv])
    if len(features)!=len(result['rows']):raise ValueError('Missing measured entity')
    return dict(x=np.asarray(features,np.float32),y=np.asarray(targets,np.float32),r=np.asarray(roles,np.float32),
        seed=np.full(len(features),result['seed'],np.int32))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--measurements',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='2':raise ValueError('GPU2 required')
    measured=json.loads(args.measurements.read_text())
    if measured['status']!='complete' or measured['development_used'] or measured['model_fitted']:raise ValueError('Verified training measurements required')
    args.output.mkdir();save=lambda name,value:write(args.output/name,value)
    sources=[Path(__file__),ROOT/'src/wmrl/causal_features.py']
    protocol=dict(status='running',source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        measurements_sha256=hashlib.sha256(args.measurements.read_bytes()).hexdigest(),steps=5000,batch=512,lr=.0001,
        seed=76141,held_training_seeds=sorted(HELD),selection='fixed final5000; no held labels evaluated before completion',
        initialization='fresh shared full349-128-64-4 network; added351 input network has two zero rows; no pretrained weights',
        losses='all original four conditional cost objectives plus0.25 role-normalized conditional MSE; same unbiased row sampling',
        extra_inputs='current controlled time_loss/5 and entry controlled time_loss/5, same-clock CSV measurements',
        normalization='fitting30 training seeds only; clipped to20, minscale0.1; original349 coordinates identical',
        scope='terminal conditional severity information test, all measured vehicles in72 training teachers, uniform entity weighting; not a reward/population audit',
        all_network_layers_trainable=True,development_used=False,blind_used=False,actor_trained=False,joint_qualified=False)
    save('protocol.json',protocol)
    rows=[extract(row) for row in measured['results']]
    data={k:np.concatenate([r[k] for r in rows]) for k in rows[0]};del rows
    held=np.isin(data['seed'],list(HELD));fit=~held
    mean=data['x'][fit].mean(0);scale=np.maximum(data['x'][fit].std(0),.1)
    x=np.clip((data['x'][fit]-mean)/scale,-20,20);y=data['y'][fit];roles=data['r'][fit]
    initial=initial_parameters(76141);positive=np.flatnonzero(y[:,2]>0)
    if not len(positive):raise ValueError('Missing positive HDV fitting events')
    protocol.update(fitting_rows=len(x),held_rows=int(held.sum()),fitting_seeds=sorted(set(data['seed'][fit].tolist())),
                    fitting_normalization_sha256=hashlib.sha256(mean.tobytes()+scale.tobytes()).hexdigest())
    save('protocol.json',protocol)
    import jax,jax.numpy as jnp,optax
    if not any(d.platform=='gpu' for d in jax.devices()):raise RuntimeError('GPU required')
    optimizer=optax.chain(optax.clip_by_global_norm(10),optax.adam(.0001))
    count=roles.sum(0);positive_count=(roles[:,2]*(y[:,2]>0)).sum()
    zero=np.sum(y*y*roles,0)/count
    def predict(p,x):
        h=jax.nn.leaky_relu(x@p['w0']+p['b0'],.01)
        h=jax.nn.leaky_relu(h@p['w1']+p['b1'],.01);z=h@p['w2']+p['b2']
        amp=jnp.stack([z[:,0],jax.nn.sigmoid(z[:,1]),jax.nn.sigmoid(z[:,2])*jax.nn.softplus(z[:,3])],-1)
        return z,amp
    @jax.jit
    def update(p,opt,xb,yb,r,importance):
        def loss(p):
            z,amp=predict(p,xb);pos=(yb[:,2]>0).astype(jnp.float32)
            average=lambda v,w,denom:jnp.mean(v*w*importance)*(len(x)/denom)
            bce=lambda v,t:jax.nn.softplus(v)-v*t
            cost=(average((amp[:,0]-yb[:,0])**2,r[:,0],count[0])+average(bce(z[:,1],yb[:,1]),r[:,1],count[1])+
                  average(bce(z[:,2],pos),r[:,2],count[2])+average((jax.nn.softplus(z[:,3])-yb[:,2])**2,r[:,2]*pos,positive_count))/4
            mse=sum(average((amp[:,k]-yb[:,k])**2,r[:,k],count[k])/zero[k] for k in range(3))/3
            return cost+.25*mse
        value,g=jax.value_and_grad(loss)(p);changes,opt=optimizer.update(g,opt,p)
        return optax.apply_updates(p,changes),opt,value
    heads={'original349':jax.tree.map(jnp.asarray,initial),'observed351':jax.tree.map(jnp.asarray,append_zero_inputs(initial))}
    states={k:optimizer.init(p) for k,p in heads.items()}
    # Same initial function despite the two new normalized observations.
    np.testing.assert_allclose(predict(heads['original349'],x[:512,:349])[1],predict(heads['observed351'],x[:512])[1],atol=1e-6,rtol=1e-6)
    rng=np.random.default_rng(76141)
    for step in range(1,5001):
        ix=np.r_[rng.integers(len(x),size=256),rng.choice(positive,size=256)]
        probability=.5/len(x)+.5*(y[ix,2]>0)/len(positive)
        importance=(1/(len(x)*probability)).astype(np.float32)
        losses={}
        for name,p in heads.items():
            heads[name],states[name],value=update(p,states[name],x[ix,:p['w0'].shape[0]],y[ix],roles[ix],importance)
            losses[name]=float(value)
        if not all(np.isfinite(v) for v in losses.values()):raise ValueError('Nonfinite full-network fit')
        if step%500==0:print(json.dumps(dict(step=step,fitting_loss=losses)),flush=True)
    # Both terminal checkpoints are fixed before any held metrics are computed.
    for name,p in heads.items():np.savez_compressed(args.output/(name+'.npz'),**jax.device_get(p),mean=mean[:p['w0'].shape[0]],scale=scale[:p['w0'].shape[0]])
    results={}
    for split,keep in [('fit',fit),('held_training_seeds',held)]:
        xx=np.clip((data['x'][keep]-mean)/scale,-20,20);yy=data['y'][keep];rr=data['r'][keep];seed=data['seed'][keep]
        baseline=np.sum(yy*yy*rr,0,dtype=np.float64);scores={}
        for name,p in heads.items():
            pred=np.concatenate([np.asarray(predict(p,xx[i:i+4096,:p['w0'].shape[0]])[1]) for i in range(0,len(xx),4096)])
            error=np.sum((pred-yy)**2*rr,0,dtype=np.float64)
            scores[name]=dict(conditional_mse_to_zero=(error/baseline).tolist(),
                per_seed={str(s):dict(error=np.sum((pred[seed==s]-yy[seed==s])**2*rr[seed==s],0,dtype=np.float64).tolist(),
                    zero=np.sum(yy[seed==s]**2*rr[seed==s],0,dtype=np.float64).tolist()) for s in sorted(set(seed.tolist()))})
        results[split]=scores
    if any(hashlib.sha256((ROOT/n).read_bytes()).hexdigest()!=h for n,h in protocol['source_sha256'].items()):raise ValueError('Source changed')
    protocol['status']='complete';save('protocol.json',protocol);save('report.json',dict(results=results,joint_qualified=False,actor_trained=False))
    print(json.dumps({split:{name:r['conditional_mse_to_zero'] for name,r in scores.items()} for split,scores in results.items()}),flush=True)


if __name__=='__main__':main()
