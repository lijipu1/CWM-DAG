#!/usr/bin/env python3
"""Train causal boundary arrival rates and empirical entry-state distributions.

Full 36/12 replay pool. Observed prefix, no seed/demand/native/future input.
Module diagnostics do not confer population rollout or Actor qualification.
"""
from pathlib import Path
import argparse,json,hashlib,sys,os,multiprocessing as mp,shutil
from concurrent.futures import ProcessPoolExecutor
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('OMP_NUM_THREADS','1')
import numpy as np
from src.wmrl import arrivals as A


def extract(path):
    path=Path(path);seed=int(path.name.split('_')[1])
    with np.load(path/'controlled/runtime/rl_transitions.npz') as z:
        raw=z['tokens'].astype(np.float32);mask=z['mask'];ctrl=z['controllable'];ids=z['vid'];lane=z['lane']
        if not np.allclose(np.diff(z['time']),.4,atol=1e-4):raise ValueError('Policy clock mismatch')
    contract=json.loads((path/'controlled/runtime/rl_contract.json').read_text())
    lookup=A.canonical_lane_lookup(contract['lane_ids'])
    lane=np.where(lane>=0,lookup[np.maximum(lane,0)],-1)
    count,birth,reappearances=A.observed_counts(raw,mask,ids)
    rate=A.prefix_rates(count,.4);features=A.inputs(raw,mask,ctrl,rate)
    # End-exclusive prefix sum of NEW arrivals, never departures/reappearances.
    future=np.cumsum(np.r_[np.zeros((1,24),np.float32),count],axis=0)
    target20=future[21:]-future[1:-20]
    rows=len(raw)-20
    return dict(features=features[:rows],target=count[1:rows+1],target20=target20,
        seed=np.full(rows,seed,np.int32),bank_raw=raw[birth],bank_lane=lane[birth],bank_ctrl=ctrl[birth],
        reappearances=reappearances,source=str(path),maximum_population=int(mask.sum(-1).max()))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--steps',type=int,default=5000);ap.add_argument('--workers',type=int,default=4)
    a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    a.output.mkdir(parents=True)
    save=lambda n,v:(a.output/n).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
    paths=sorted(a.data.glob('*/f*/penetration_*/seed_*'));allowed=set(range(1001,1025))|set(range(1049,1073))
    paths=[p for p in paths if int(p.name.split('_')[1]) in allowed]
    if len(paths)!=2304:raise ValueError('Complete 36/12 pool required')
    protocol=dict(seed=61117,steps=a.steps,batch=2048,feature_dim=A.FEATURE_DIM,
        model='Poisson per movement/type; current pooled state and observed 20s EMA arrivals',
        no_future_or_native_inputs=True,entry_state='training-only empirical full joint state/lane/control bank by movement/type',
        selection='validation one-step Poisson NLL including zero counts; every500 steps and step0',
        validation='all12 development seeds, not blind',population_qualified=False,actor_trained=False,
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),ROOT/'src/wmrl/arrivals.py',ROOT/'src/wmrl/causal_features.py']})
    save('protocol.json',protocol)
    for name in protocol['source_sha256']:
        d=a.output/'code_snapshot'/name;d.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,d)
    rows=[]
    with ProcessPoolExecutor(a.workers,mp_context=mp.get_context('spawn')) as pool:
        for i,r in enumerate(pool.map(extract,map(str,paths),chunksize=2)):
            rows.append(r)
            if (i+1)%192==0:print(json.dumps(dict(extracted=i+1)),flush=True)
    data={k:np.concatenate([r[k] for r in rows]) for k in ('features','target','target20','seed')}
    train=data['seed']<1061;val=~train
    births={}
    for split in ('train','validation'):
        selected=[r for r in rows if (r['seed'][0]<1061)==(split=='train')]
        births[split]={k:np.concatenate([r[k] for r in selected]) for k in ('bank_raw','bank_lane','bank_ctrl')}
    save('coverage.json',dict(episodes=len(rows),training_frames=int(train.sum()),validation_frames=int(val.sum()),
        reappearances=sum(r['reappearances'] for r in rows),max_population=max(r['maximum_population'] for r in rows),
        birth_counts={k:len(v['bank_raw']) for k,v in births.items()}))
    del rows
    rng=np.random.default_rng(61117);p={};ni=A.FEATURE_DIM
    for i,no in enumerate((64,64,24)):
        p[f'w{i}']=(rng.normal(size=(ni,no))*np.sqrt(2/ni)*(.05 if i==2 else 1)).astype(np.float32)
        p[f'b{i}']=np.zeros(no,np.float32);ni=no
    p['mean']=data['features'][train].mean(0);p['scale']=np.maximum(data['features'][train].std(0),.1)
    constant=data['target'][train].mean(0);p['b2']=np.log(np.maximum(constant,1e-6))
    # Include every training entry in the empirical distribution; pad groups only.
    source=births['train'];g=A.groups(source['bank_raw']);count=np.bincount(g,minlength=24)
    if np.any(count==0):raise ValueError('Every movement/type needs empirical support')
    bank={k:np.zeros((24,int(count.max()),*v.shape[1:]),v.dtype) for k,v in source.items()}
    for group in range(24):
        for k,v in source.items():bank[k][group,:count[group]]=v[g==group]
    bank['bank_count']=count.astype(np.int32);bank['lane_schema']=np.array(1,np.int32)
    np.savez_compressed(a.output/'training_birth_bank.npz',**bank)
    birth_report={}
    for split,values in births.items():
        birth_report[split]={}
        for label,t in [('icv',0),('hdv',1)]:
            x=values['bank_raw'][A.groups(values['bank_raw'])%2==t]
            birth_report[split][label]=dict(n=len(x),distance_m=np.quantile(x[:,15]*100,[0,.1,.5,.9,1]).tolist(),
                speed_mps=np.quantile(x[:,16]*14,[0,.1,.5,.9,1]).tolist())
    save('entry_distribution.json',birth_report)
    x=data['features'][train];y=data['target'][train];vx=data['features'][val];vy=data['target'][val];v20=data['target20'][val]
    np.savez_compressed(a.output/'validation_cache.npz',features=vx,target=vy,target20=v20,seed=data['seed'][val])
    del data,births,source
    import jax,jax.numpy as jnp,optax
    if not any(d.platform=='gpu' for d in jax.devices()):raise RuntimeError('GPU required')
    p=jax.tree.map(jnp.asarray,p);frozen={k:p[k] for k in ('mean','scale')};head={k:v for k,v in p.items() if k not in frozen}
    optaxer=optax.chain(optax.clip_by_global_norm(10),optax.adam(3e-4));opt=optaxer.init(head)
    @jax.jit
    def update(h,opt,x,y):
        def objective(h):
            rate=A.rates({**h,**frozen},x,jnp)
            return jnp.mean(rate-y*jnp.log(rate))
        loss,g=jax.value_and_grad(objective)(h);u,opt=optaxer.update(g,opt,h)
        return optax.apply_updates(h,u),opt,loss
    @jax.jit
    def predict(h,x):return A.rates({**h,**frozen},x,jnp)
    def evaluate(h):
        rate=np.concatenate([np.asarray(predict(h,vx[s:s+65536])) for s in range(0,len(vx),65536)])
        nll=float(np.mean(rate-vy*np.log(rate)))
        return dict(nll=nll,constant_nll=float(np.mean(constant-vy*np.log(constant))),
            expected_arrivals=rate.sum(0,dtype=np.float64).tolist(),true_arrivals=vy.sum(0,dtype=np.float64).tolist(),
            count20_mse=float(np.mean((20*rate-v20)**2)),constant20_mse=float(np.mean((20*constant-v20)**2)),
            forecast_scope='20-step constant-current-rate count forecast; full physical rollout still required')
    best=float('inf')
    for step in range(a.steps+1):
        if step:
            ix=rng.integers(len(x),size=2048);head,opt,loss=update(head,opt,x[ix],y[ix])
        if step%500==0 or step==a.steps:
            report=evaluate(head);report.update(step=step)
            print(json.dumps(report),flush=True)
            with (a.output/'fit.jsonl').open('a') as f:f.write(json.dumps(report)+'\n')
            if report['nll']<best:
                best=report['nll'];np.savez_compressed(a.output/'arrival_model.npz',**jax.device_get({**head,**frozen}),**bank)
                save('arrival_report.json',report)
    print(json.dumps(dict(complete=True,population_qualified=False,actor_trained=False)),flush=True)


if __name__=='__main__':main()
