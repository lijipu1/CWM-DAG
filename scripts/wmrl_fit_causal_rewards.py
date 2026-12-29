#!/usr/bin/env python3
"""Fit and audit observable-history reward and departure readouts.

Every terminal and three preceding observations enter the training cache; other
observations are sampled with inverse inclusion weights. Validation reproduces
the existing 96/1024 unweighted window contracts exactly (including zero frames).
This module experiment does not qualify/export a complete world model or Actor.
"""
from pathlib import Path
import argparse,csv,json,hashlib,os,sys,shutil,ast
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('OMP_NUM_THREADS','1')
import numpy as np
from src.wmrl import causal_features as F


def feature_contract(source,rich):
    names={'movement_context','cost_rates','trajectory_prefix_features'}
    if rich:names.add('rich_trajectory_prefix_features')
    constants={'CURRENT_DIM','HISTORY_DIM'}|({'RICH_HISTORY_DIM'} if rich else set())
    tree=ast.parse(source);selected=[]
    for node in tree.body:
        if isinstance(node,ast.FunctionDef) and node.name in names:selected.append(node)
        if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id in constants for t in node.targets):selected.append(node)
    functions={n.name for n in selected if isinstance(n,ast.FunctionDef)}
    if functions!=names:raise ValueError('Missing feature dependency in cache snapshot')
    return hashlib.sha256(ast.dump(ast.Module(body=selected,type_ignores=[]),include_attributes=False).encode()).hexdigest()


def window_counts(total,starts):
    delta=np.zeros(total+1,np.int32)
    for s in starts:
        lo=s+4;hi=min(s+32,total)
        if hi>lo:delta[lo]+=1;delta[hi]-=1
    return np.cumsum(delta)[:-1]


def extract(task):
    path,index,selection,audit,rich,signed,selection_full=task;path=Path(path);runtime=path/'controlled/runtime'
    registry=json.loads((runtime/'rl_vehicle_ids.json').read_text())
    with (path/'paired_vehicle_deltas.csv').open() as f:rows={r['vehicle_id']:r for r in csv.DictReader(f)}
    from src.wmrl.sequence_data import verified_training_contract
    if not verified_training_contract(json.loads((path/'paired_comparison.json').read_text())):
        raise ValueError('Invalid sequence-training evidence')
    with np.load(runtime/'rl_transitions.npz') as z:
        total=len(z['time'])
        if not np.allclose(np.diff(z['time']),.4,atol=1e-4):raise ValueError('Clock changed')
        extract_features=F.signed_trajectory_prefix_features if signed else F.rich_trajectory_prefix_features if rich else F.trajectory_prefix_features
        f=extract_features(z['tokens'].astype(np.float32),z['mask'],z['vid'],z['controllable'],.4)
    ids=f['ids'];frame=f['frame'];n=len(ids)
    continued=np.r_[(np.diff(ids)==0)&(np.diff(frame)==1),False]
    exit_event=(~continued).astype(np.float32)
    ends=np.r_[np.flatnonzero(np.diff(ids)),n-1]
    has=np.array([registry[i] in rows for i in ids],np.float32)
    target=np.zeros((n,3),np.float32)
    for end in ends:
        r=rows.get(registry[ids[end]])
        if r is None:continue
        tl=float(r['time_loss_delta']);wait=float(r['waiting_time_delta'])
        if r['vehicle_type']=='ICV':target[end]=[-tl/5,1/(1+np.exp(-np.clip((max(tl,wait)-2)/.3,-60,60))),0]
        else:target[end]=[0,0,max(tl,0)/5]
    seed=int(path.name.split('_')[1]);train=seed<1061
    weight=np.zeros(n,np.float32);selection_weight=np.zeros(n,np.float32);audit_weight=np.zeros(n,np.float32)
    if train:
        rng=np.random.default_rng(7931+index);starts=np.r_[0,ends[:-1]+1]
        for lo,hi in zip(starts,ends):
            fixed=np.arange(max(lo,hi-3),hi+1)
            fixed=np.union1d(fixed,np.flatnonzero(exit_event[lo:hi+1])+lo)
            weight[fixed]=1
            rest=np.setdiff1d(np.arange(lo,hi+1),fixed)
            if len(rest):
                chosen=rng.choice(rest,size=min(4,len(rest)),replace=False)
                weight[chosen]=len(rest)/len(chosen)
        # Target matches uniform episodes / uniformly selected scored windows.
        low=np.maximum(0,frame-31);high=np.minimum(frame-4,total-31)
        coverage=np.maximum(high-low+1,0)/(total-30)
        weight*=coverage*(1725/28)
        keep=weight>0
    else:
        selection_weight=window_counts(total,selection)[frame].astype(np.float32)
        if selection_full:
            low=np.maximum(0,frame-31);high=np.minimum(frame-4,total-31)
            selection_weight=(np.maximum(high-low+1,0)/(total-30)*(1725/28)).astype(np.float32)
        audit_weight=window_counts(total,audit)[frame].astype(np.float32)
        keep=(selection_weight+audit_weight)>0
    return dict(inputs=np.concatenate([f['current'][keep],f['history'][keep]],-1),target=target[keep],
        has=has[keep],icv=np.clip(f['current'][keep,12]+f['current'][keep,13],0,1),exit=exit_event[keep],
        weight=weight[keep],selection_weight=selection_weight[keep],audit_weight=audit_weight[keep],
        seed=np.full(keep.sum(),seed,np.int32))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--workers',type=int,default=4);ap.add_argument('--steps',type=int,default=10000)
    ap.add_argument('--cache-from',type=Path)
    ap.add_argument('--rich-history',action='store_true')
    ap.add_argument('--signed-history',action='store_true')
    ap.add_argument('--selection-full',action='store_true')
    ap.add_argument('--resume-readout',type=Path)
    ap.add_argument('--freeze-exit',action='store_true')
    ap.add_argument('--prediction-loss-weight',type=float,default=0.)
    ap.add_argument('--seed',type=int,default=7931)
    a=ap.parse_args()
    if a.signed_history:a.rich_history=True
    if a.signed_history and a.cache_from:ap.error('Signed exposure experiment requires a fresh cache')
    if a.freeze_exit and not a.resume_readout:ap.error('A fitted hazard is required before freezing it')
    if a.prediction_loss_weight<0:ap.error('Negative prediction weight')
    if a.output.exists():raise FileExistsError(a.output)
    a.output.mkdir(parents=True)
    save=lambda name,value:(a.output/name).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    paths=sorted(a.data.glob('*/f*/penetration_*/seed_*'))
    allowed=set(range(1001,1025))|set(range(1049,1073))
    paths=[p for p in paths if int(p.name.split('_')[1]) in allowed]
    if len(paths)!=2304:raise ValueError('Complete 36/12 pool required')
    valpaths=[p for p in paths if int(p.name.split('_')[1])>=1061]
    sizes={}
    for p in valpaths:
        with np.load(p/'controlled/runtime/rl_transitions.npz') as z:sizes[p]=len(z['time'])
    def plan(seed,batches):
        rng=np.random.default_rng(seed);result={p:[] for p in valpaths}
        for _ in range(batches*8):
            p=valpaths[int(rng.integers(len(valpaths)))];result[p].append(int(rng.integers(sizes[p]-30)))
        return result
    selection=plan(19021,96);audit=plan(29021,1024)
    protocol=dict(seed=a.seed,steps=a.steps,batch=2048,model='two independent readouts: conditional cost and departure hazard',
        target='same paired terminal costs, all zero-reward observations retained in evaluation',
        features='current raw and movement context; entry context, observed prefix costs, inside elapsed time/distance',
        validation='1061..1072, selection 96 batches seed19021; audit1024 seed29021 once after selection; NOT blind',
        training='inverse-inclusion weighted nonterminals, exact terminal/near-exit rows; uniform-episode window objective',
        selection='minimum worst per-role validation MSE/zero ratio; exact full uniform-window expectation' if a.selection_full else 'minimum worst per-role unweighted validation MSE/zero ratio',
        architecture_integration=False,actor_trained=False,formal_acceptance_evaluated=False,rich_history=a.rich_history,signed_history=a.signed_history,selection_full=a.selection_full,
        prediction_loss_weight=a.prediction_loss_weight,freeze_exit=a.freeze_exit,
        prediction_loss='per-role population MSE divided by training-only zero MSE; stop gradient through hazard',
        resume_readout_sha256=hashlib.sha256(a.resume_readout.read_bytes()).hexdigest() if a.resume_readout else None,
        cache_from=str(a.cache_from) if a.cache_from else None,
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),ROOT/'src/wmrl/causal_features.py']})
    save('protocol.json',protocol)
    for name in protocol['source_sha256']:
        dest=a.output/'code_snapshot'/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,dest)
    rows=[]
    if a.cache_from:
        parent=json.loads((a.cache_from/'protocol.json').read_text())
        if bool(parent.get('selection_full',False))!=a.selection_full:raise ValueError('Selection cache differs')
        if bool(parent.get('rich_history',False))!=a.rich_history:raise ValueError('Rich history cache contract differs')
        if parent['source_sha256']['src/wmrl/causal_features.py']!=protocol['source_sha256']['src/wmrl/causal_features.py']:
            cached=(a.cache_from/'code_snapshot/src/wmrl/causal_features.py').read_text()
            current=(ROOT/'src/wmrl/causal_features.py').read_text()
            if feature_contract(cached,a.rich_history)!=feature_contract(current,a.rich_history):
                raise ValueError('Feature computation differs from cached data')
            protocol['cache_feature_computation_ast_equal']=True
        protocol['cache_sha256']={name:hashlib.sha256((a.cache_from/name).read_bytes()).hexdigest() for name in ('train_cache.npz','validation_cache.npz')}
        save('protocol.json',protocol)
        for split in ('train','validation'):
            with np.load(a.cache_from/(split+'_cache.npz')) as z:rows.append({k:z[k] for k in z.files})
    else:
        with ProcessPoolExecutor(a.workers,mp_context=mp.get_context('spawn')) as pool:
            tasks=[(str(p),i,selection.get(p,[]),audit.get(p,[]),a.rich_history,a.signed_history,a.selection_full) for i,p in enumerate(paths)]
            for i,row in enumerate(pool.map(extract,tasks,chunksize=2)):
                rows.append(row)
                if (i+1)%192==0:print(json.dumps(dict(extracted=i+1)),flush=True)
    data={k:np.concatenate([r[k] for r in rows]) for k in rows[0]};del rows
    train=data['seed']<1061;val=~train
    if not a.cache_from:
        for split,mask in [('train',train),('validation',val)]:np.savez_compressed(a.output/(split+'_cache.npz'),**{k:v[mask] for k,v in data.items()})
    roles=np.stack([data['icv'],data['icv'],1-data['icv']],-1)*data['has'][:,None]
    counts=(roles*data['audit_weight'][:,None]).sum(0,dtype=np.float64)
    population=float(data['audit_weight'].sum(dtype=np.float64))
    if population!=1515675 or not np.array_equal(counts,[676580,676580,702080]):
        raise ValueError(f'Expanded audit windows differ from the existing baseline: {population}, {counts}')
    save('coverage.json',dict(training_cache_rows=int(train.sum()),validation_unique_rows=int(val.sum()),
        audit_population=population,audit_measured_roles=counts.tolist(),original_audit_denominators_matched=True))
    weight=data['weight'][train];raw=data['inputs'][train]
    mean=np.average(raw,axis=0,weights=weight);scale=np.maximum(np.sqrt(np.average((raw-mean)**2,axis=0,weights=weight)),.1)
    if a.resume_readout:
        with np.load(a.resume_readout) as z:
            if not np.allclose(z['mean'],mean,atol=1e-7) or not np.allclose(z['scale'],scale,atol=1e-7):
                raise ValueError('Training normalization changed')
            mean=z['mean'];scale=z['scale']
    inputs=np.clip((data['inputs']-mean)/scale,-20,20)
    tx=inputs[train];ty=data['target'][train];tr=roles[train];te=data['exit'][train]
    reward_scale=(ty**2*tr*weight[:,None]).sum(0,dtype=np.float64)/np.maximum((tr*weight[:,None]).sum(0,dtype=np.float64),1)
    protocol['prediction_loss_training_zero_mse']=reward_scale.tolist();save('protocol.json',protocol)
    vx=inputs[val];vy=data['target'][val];vr=roles[val];ve=data['exit'][val]
    vs=data['seed'][val];vw=data['selection_weight'][val];aw=data['audit_weight'][val]
    del raw,inputs,data
    import jax,jax.numpy as jnp,optax
    if not any(d.platform=='gpu' for d in jax.devices()):raise RuntimeError('GPU required')
    protocol['devices']=[d.device_kind for d in jax.devices()];save('protocol.json',protocol)
    rng=np.random.default_rng(a.seed);p={}
    for prefix,sizes in [('cost',[tx.shape[-1],128,64,4]),('exit',[tx.shape[-1],64,1])]:
        for i,(ni,no) in enumerate(zip(sizes[:-1],sizes[1:])):
            gain=.1 if i==len(sizes)-2 else 1.
            p[f'{prefix}_w{i}']=jnp.asarray((rng.normal(size=(ni,no))*np.sqrt(2/ni)*gain).astype(np.float32))
            p[f'{prefix}_b{i}']=jnp.zeros(no)
    p['cost_b2']=jnp.array([0.,-4.,-2.,-2.]);p['exit_b1']=jnp.array([-4.])
    if a.resume_readout:
        with np.load(a.resume_readout) as z:
            if set(z.files)-{'mean','scale'}!=set(p):raise ValueError('Readout schema mismatch')
            p={k:jnp.asarray(z[k]) for k in p}
    optimizer=optax.chain(optax.clip_by_global_norm(10),optax.adam(3e-4));state=optimizer.init(p)
    def decode(p,x):
        z=x
        for i in range(2):z=jax.nn.leaky_relu(z@p[f'cost_w{i}']+p[f'cost_b{i}'],.01)
        z=z@p['cost_w2']+p['cost_b2']
        hazard=(jax.nn.leaky_relu(x@p['exit_w0']+p['exit_b0'],.01)@p['exit_w1']+p['exit_b1'])[:,0]
        amp=jnp.stack([z[:,0],jax.nn.sigmoid(z[:,1]),jax.nn.sigmoid(z[:,2])*jax.nn.softplus(z[:,3])],-1)
        return z,amp,hazard
    @jax.jit
    def update(p,state,x,y,r,e,w):
        def objective(p):
            z,amp,h=decode(p,x);average=lambda v,w:(v*w).sum()/jnp.maximum(w.sum(),1)
            bce=lambda v,t:jax.nn.softplus(v)-v*t
            positive=(y[:,2]>0).astype(jnp.float32);terminal=r*e[:,None]*w[:,None]
            cost=(average((amp[:,0]-y[:,0])**2,terminal[:,0])+average(bce(z[:,1],y[:,1]),terminal[:,1])+
                average(bce(z[:,2],positive),terminal[:,2])+average((jax.nn.softplus(z[:,3])-y[:,2])**2,terminal[:,2]*positive))/4
            prediction=amp*jax.lax.stop_gradient(jax.nn.sigmoid(h))[:,None]
            prediction_loss=sum(average((prediction[:,k]-y[:,k])**2,r[:,k]*w)/reward_scale[k] for k in range(3))/3
            return cost+.5*average(bce(h,e),w)+a.prediction_loss_weight*prediction_loss
        value,g=jax.value_and_grad(objective)(p);u,state=optimizer.update(g,state,p)
        if a.freeze_exit:u={k:jnp.zeros_like(v) if k.startswith('exit_') else v for k,v in u.items()}
        return optax.apply_updates(p,u),state,value
    @jax.jit
    def predict(p,x):
        _,amp,h=decode(p,x)
        return amp*jax.nn.sigmoid(h)[:,None],jax.nn.sigmoid(h)
    def predictions(p):
        result=[];hazards=[]
        for start in range(0,len(vx),65536):
            pr,h=predict(p,vx[start:start+65536]);result.append(np.asarray(pr));hazards.append(np.asarray(h))
        return np.concatenate(result)*vr,np.concatenate(hazards)
    def evaluate(pred,w):
        error=((pred-vy)**2*vr*w[:,None]).sum(0,dtype=np.float64);zero=(vy**2*vr*w[:,None]).sum(0,dtype=np.float64)
        return dict(ratios=(error/zero).tolist(),squared_error=error.tolist(),zero_squared=zero.tolist())
    best=float('inf');best_report=None
    for step in range(1,a.steps+1):
        ix=rng.integers(len(tx),size=2048)
        p,state,loss=update(p,state,tx[ix],ty[ix],tr[ix],te[ix],weight[ix])
        if step%500==0 or step==a.steps:
            pred,h=predictions(p);result=evaluate(pred,vw);result.update(step=step,loss=float(loss))
            print(json.dumps(result),flush=True)
            with (a.output/'fit.jsonl').open('a') as f:f.write(json.dumps(result)+'\n')
            if a.selection_full:np.savez(a.output/f'readout_step{step:05d}.npz',**jax.device_get(p),mean=mean,scale=scale)
            if max(result['ratios'])<best:
                best=max(result['ratios']);best_report=result
                np.savez(a.output/'readout.npz',**jax.device_get(p),mean=mean,scale=scale)
    with np.load(a.output/'readout.npz') as z:best_params={k:z[k] for k in z.files if k not in ('mean','scale')}
    pred,h=predictions(best_params);report=evaluate(pred,aw)
    es=np.stack([(((pred-vy)**2)*vr*aw[:,None])[vs==s].sum(0,dtype=np.float64) for s in range(1061,1073)])
    zs=np.stack([(vy**2*vr*aw[:,None])[vs==s].sum(0,dtype=np.float64) for s in range(1061,1073)])
    ix=np.random.default_rng(61115).integers(12,size=(4000,12))
    ci=np.quantile(es[ix].sum(1)/zs[ix].sum(1),[.025,.975],axis=0).T
    report.update(selection=best_report,bootstrap95_ratio=ci.tolist(),reward_gate=bool(max(report['ratios'])<=.9 and np.all(ci[:,1]<1)),
        departure_recall=float((aw*ve*(h>=.5)).sum()/max((aw*ve).sum(),1)),false_departures=int((aw*(1-ve)*(h>=.5)).sum()),
        measured_contexts=counts.tolist(),population=population,architecture_integration=False,actor_trained=False)
    save('reward_audit.json',report);np.save(a.output/'validation_prediction.npy',pred)
    print(json.dumps(dict(complete=True,**report)),flush=True)


if __name__=='__main__':main()
