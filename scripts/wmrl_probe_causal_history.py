#!/usr/bin/env python3
"""Terminal conditional-cost feasibility probe; never exports an Actor/model.

Compare identical neural readouts with current observables vs. an observable
full-trajectory prefix. True exit timing is used only to define supervised rows.
These oracle-timing errors cannot be claimed as unconditional reward quality.
"""
from pathlib import Path
import argparse,csv,json,hashlib,os,sys,time
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import numpy as np
from src.wmrl import causal_features as F


def extract(path):
    path=Path(path);runtime=path/'controlled/runtime'
    comp=json.loads((path/'paired_comparison.json').read_text())
    if not comp['eligible_for_aggregate']:raise ValueError('Paired contract failed')
    ids=json.loads((runtime/'rl_vehicle_ids.json').read_text())
    with np.load(runtime/'rl_transitions.npz') as z:
        dt=float(np.median(np.diff(z['time'])))
        if not np.isclose(dt,.4,atol=1e-5):raise ValueError('Clock mismatch')
        features=F.terminal_prefix_features(z['tokens'].astype(np.float32),z['mask'],z['vid'],z['controllable'],.4)
    with (path/'paired_vehicle_deltas.csv').open() as f:rows={r['vehicle_id']:r for r in csv.DictReader(f)}
    keep=np.array([ids[i] in rows for i in features['ids']])
    labels=[rows[ids[i]] for i in features['ids'][keep]]
    tl=np.array([float(r['time_loss_delta']) for r in labels]);wait=np.array([float(r['waiting_time_delta']) for r in labels])
    icv=np.array([r['vehicle_type']=='ICV' for r in labels],np.float32)
    target=np.stack([-tl*icv/5,icv/(1+np.exp(-np.clip((np.maximum(tl,wait)-2)/.3,-60,60))),np.maximum(tl,0)*(1-icv)/5],-1)
    seed=int(path.name.split('_')[1])
    return dict(current=features['current'][keep],history=features['history'][keep],target=target.astype(np.float32),icv=icv,
        seed=np.full(len(labels),seed,np.int32),unobserved=len(rows)-len(labels),records=len(rows),path=str(path))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--workers',type=int,default=4);ap.add_argument('--steps',type=int,default=10000)
    a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    a.output.mkdir(parents=True)
    save=lambda name,value:(a.output/name).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    paths=sorted(a.data.glob('*/f*/penetration_*/seed_*'))
    allowed=set(range(1001,1025))|set(range(1049,1073))
    paths=[p for p in paths if int(p.name.split('_')[1]) in allowed]
    if len(paths)!=2304:raise ValueError('This diagnostic requires the complete 36/12 pool')
    protocol=dict(steps=a.steps,seed=7931,rows='one terminal observation per measured entity per episode',
        actor_trained=False,formal_acceptance=False,oracle_timing=True,
        scope='feature feasibility, not replacement for graph RSSM or reward-quality gate',
        validation='1061..1072 previously used validation seeds, NOT blind',
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),ROOT/'src/wmrl/causal_features.py']})
    save('protocol.json',protocol)
    rows=[];start=time.time()
    with ProcessPoolExecutor(a.workers,mp_context=mp.get_context('spawn')) as pool:
        for i,r in enumerate(pool.map(extract,paths,chunksize=2)):
            rows.append(r)
            if (i+1)%192==0:print(json.dumps(dict(extracted=i+1,seconds=round(time.time()-start,1))),flush=True)
    keys=('current','history','target','icv','seed')
    data={k:np.concatenate([r[k] for r in rows]) for k in keys}
    save('coverage.json',dict(episodes=len(rows),records=sum(r['records'] for r in rows),unobserved=sum(r['unobserved'] for r in rows),features=len(data['target'])))
    np.savez_compressed(a.output/'features.npz',**data)
    del rows
    import jax,jax.numpy as jnp,optax
    if not any(d.platform=='gpu' for d in jax.devices()):raise RuntimeError('GPU required for diagnostic fit')
    protocol['devices']=[d.device_kind for d in jax.devices()];save('protocol.json',protocol)
    train=data['seed']<1061;val=~train
    roles=np.stack([data['icv'],data['icv'],1-data['icv']],-1)
    report={}
    for name,use_history in [('current',False),('history',True)]:
        inputs=np.concatenate([data['current'],data['history']],-1) if use_history else data['current']
        mean=inputs[train].mean(0);scale=np.maximum(inputs[train].std(0),.1)
        inputs=np.clip((inputs-mean)/scale,-20,20)
        tx=inputs[train];ty=data['target'][train];tr=roles[train]
        vx=jnp.asarray(inputs[val]);vy=data['target'][val];vr=roles[val]
        rng=np.random.default_rng(7931)
        sizes=[inputs.shape[-1],128,64,4];p={}
        for i,(ni,no) in enumerate(zip(sizes[:-1],sizes[1:])):
            p[f'w{i}']=jnp.asarray((rng.normal(size=(ni,no))*np.sqrt(2/ni)*(.1 if i==2 else 1)).astype(np.float32))
            p[f'b{i}']=jnp.zeros(no)
        p['b2']=jnp.array([0.,-4.,-2.,-2.]);optim=optax.adam(3e-4);state=optim.init(p)
        def decode(p,x):
            for i in range(2):x=jax.nn.leaky_relu(x@p[f'w{i}']+p[f'b{i}'],.01)
            z=x@p['w2']+p['b2']
            return z,jnp.stack([z[:,0],jax.nn.sigmoid(z[:,1]),jax.nn.sigmoid(z[:,2])*jax.nn.softplus(z[:,3])],-1)
        @jax.jit
        def update(p,state,x,y,roles):
            def loss(p):
                z,amplitude=decode(p,x);avg=lambda v,w:(v*w).sum()/jnp.maximum(w.sum(),1)
                positive=(y[:,2]>0).astype(jnp.float32)
                bce=lambda logits,labels:jax.nn.softplus(logits)-logits*labels
                return (avg((amplitude[:,0]-y[:,0])**2,roles[:,0])+avg(bce(z[:,1],y[:,1]),roles[:,1])+
                    avg(bce(z[:,2],positive),roles[:,2])+avg((jax.nn.softplus(z[:,3])-y[:,2])**2,roles[:,2]*positive))/4
            value,g=jax.value_and_grad(loss)(p);u,state=optim.update(g,state,p)
            return optax.apply_updates(p,u),state,value
        predict=jax.jit(lambda p:decode(p,vx)[1]);best=float('inf')
        for step in range(1,a.steps+1):
            ix=rng.integers(len(tx),size=512);p,state,loss=update(p,state,tx[ix],ty[ix],tr[ix])
            if step%500==0 or step==a.steps:
                pred=np.asarray(predict(p))*vr
                ratios=(((pred-vy)**2)*vr).sum(0)/np.maximum((vy**2*vr).sum(0),1e-12)
                result=dict(step=step,ratios=ratios.tolist(),loss=float(loss))
                print(json.dumps(dict(model=name,**result)),flush=True)
                with (a.output/'fit.jsonl').open('a') as f:f.write(json.dumps(dict(model=name,**result))+'\n')
                if max(ratios)<best:
                    best=max(ratios);report[name]=result
                    np.save(a.output/(name+'_prediction.npy'),pred)
                    np.savez(a.output/(name+'_head.npz'),**jax.device_get(p),mean=mean,scale=scale)
        save('report.json',report)
    print(json.dumps(dict(complete=True,report=report)),flush=True)


if __name__=='__main__':main()
