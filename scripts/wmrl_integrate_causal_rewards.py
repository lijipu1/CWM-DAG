#!/usr/bin/env python3
"""Migrate/fine-tune causal event costs inside the complete entity graph RSSM.

Frozen physical backbone, calibrated hazard and auxiliary heads; graph/action
adapter plus conditional cost heads train on full-pool replay. Model selection
includes step zero. All original weights remain, and population gating stays on.
"""
from pathlib import Path
import argparse,hashlib,json,pickle,sys,os,time,shutil
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE','false')
import numpy as np
from src.wmrl import rssm as M,sequence_data as D,causal_features as F,causal_rewards as C


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data',type=Path,nargs='+',required=True)
    ap.add_argument('--model',type=Path,required=True)
    ap.add_argument('--readouts',type=Path,nargs='+',required=True)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--cache-batches',type=int,default=2048)
    ap.add_argument('--steps',type=int,default=5000)
    a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    a.output.mkdir(parents=True)
    save=lambda name,value:(a.output/name).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    with a.model.open('rb') as f:parent=pickle.load(f)
    if parent['policy_kind']!=M.POLICY_KIND:raise ValueError('Complete v4 parent required')
    readouts=[]
    for path in a.readouts:
        with np.load(path) as z:readouts.append({k:z[k] for k in z.files})
    params=C.upgrade(parent['params'],readouts)
    protocol=dict(policy_kind=C.kind(params),seed=8917,steps=a.steps,cache_batches=a.cache_batches,
        preceding_history=32,action_interval_s=.4,train_seeds=[*range(1001,1025),*range(1049,1061)],
        val_seeds=list(range(1061,1073)),validation='96 batches seed19021; 1024 seed29021 after selection; NOT blind',
        training='uniform replay windows; terminal conditional costs; lr3e-5; includes unchanged step zero',
        frozen='complete v4 backbone/auxiliary + causal departure heads + training normalization',
        trainable='causal conditional cost heads and graph/action residual adapter (cost columns only)',
        parent_sha256=hashlib.sha256(a.model.read_bytes()).hexdigest(),
        readout_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in a.readouts},
        population_complete=False,actor_trained=False,
        code_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in [*sorted((ROOT/'src/wmrl').glob('*.py')),Path(__file__)]})
    save('protocol.json',protocol)
    for name in protocol['code_sha256']:
        dest=a.output/'code_snapshot'/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,dest)
    def log(**row):
        print(json.dumps(row),flush=True)
        with (a.output/'fit.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
    def checkpoint(name,p,report):
        model=dict(parent,params=p,policy_kind=C.kind(params),protocol=protocol,report=report)
        with (a.output/name).open('wb') as f:pickle.dump(model,f)
    checkpoint('initial.pkl',params,dict(migration_only=True,population_complete=False))
    import jax,jax.numpy as jnp,optax
    from src.wmrl import rssm_training as T
    if not any(d.platform=='gpu' for d in jax.devices()):raise RuntimeError('GPU required')
    p=jax.tree.map(jnp.asarray,params);mod=parent['modulator']
    @jax.jit
    def encode(b,key):
        state,_=T.posterior(p,b,parent['mean'],parent['scale'],key)
        graph=M.event_reward_inputs(state,b['action'],jnp,raw=b['x'],mask=b['mask'],ctrl=b['ctrl'],lane=b['lane'],modulator=mod)
        graph=jnp.concatenate([graph,M.relu(M.dense(p,'event_reward0',graph),jnp)],-1)
        context=F.movement_context(b['x'],b['mask'],b['ctrl'],jnp)
        context=jnp.broadcast_to(context[...,None,:],b['x'].shape[:-1]+(60,))
        features=jnp.concatenate([b['x'],context,b['reward_history']],-1)
        return features,graph
    def cache(seeds,count,seed,terminal):
        start=time.time();episodes=D.load(a.data,seeds=set(seeds),interval_s=.4)
        expected={(f,round(pen,3),s) for f in (800,1000,1200,1400) for pen in (.1,.2,.4,.6,.8,1.) for s in seeds}
        actual={(e['flow'],round(e['penetration'],3),e['seed']) for e in episodes}
        if expected!=actual:raise ValueError('Incomplete scene pool')
        if len(episodes)!=len(expected)*2:raise ValueError('Two exploration levels required')
        log(event='loaded',training=terminal,episodes=len(episodes),seconds=time.time()-start)
        rng=np.random.default_rng(seed);rows=[]
        for i in range(count):
            b=D.sample(episodes,rng,8,32,history_length=32,include_scene=True,causal_history=C.history_mode(params))
            features,graph=jax.device_get(encode(b,jax.random.key(seed+i)))
            keep=(b['has']*b['mask'])>0;keep[:4]=False
            if terminal:keep&=b['survival']<.5
            x=b['x'][keep];icv=np.clip(x[:,12]+x[:,13],0,1)
            rows.append(dict(features=features[keep],graph=graph[keep],roles=np.stack([icv,icv,x[:,14]],-1),
                target=b['token_reward'][keep]/D.TOKEN_REWARD_SCALE,
                seed=np.broadcast_to(b['scene'][...,2,None],keep.shape)[keep].astype(np.int32)))
            if (i+1)%256==0:log(event='cache',training=terminal,batches=i+1,seconds=time.time()-start)
        return {k:np.concatenate([row[k] for row in rows]) for k in rows[0]}
    train=cache(protocol['train_seeds'],a.cache_batches,8917,True)
    val=cache(protocol['val_seeds'],96,19021,False)
    np.savez_compressed(a.output/'training_cache.npz',**train)
    np.savez_compressed(a.output/'validation_cache.npz',**val)
    log(event='cache_complete',train_events=len(train['target']),validation_contexts=len(val['target']))
    names=[k for k in p if k.startswith('causal_cost_') or k in ('causal_graph_w','causal_graph_b')]
    heads={k:p[k] for k in names};fixed={k:v for k,v in p.items() if k not in names}
    optimizer=optax.chain(optax.clip_by_global_norm(10),optax.adam(3e-5));opt=optimizer.init(heads)
    @jax.jit
    def update(heads,opt,b):
        def loss(h):
            _,_,amp,z,positive=C.from_features({**fixed,**h},b['features'],jnp.ones(len(b['target'])),b['graph'],jnp)
            y=b['target'];r=b['roles'];pos=(y[:,2]>0).astype(jnp.float32)
            avg=lambda v,w:(v*w).sum()/jnp.maximum(w.sum(),1)
            return (avg((amp[:,0]-y[:,0])**2,r[:,0])+avg(T.bce(z[:,1],y[:,1]),r[:,1])+
                avg(T.bce(z[:,2],pos),r[:,2])+avg((positive-y[:,2])**2,r[:,2]*pos))/4
        value,g=jax.value_and_grad(loss)(heads);u,opt=optimizer.update(g,opt,heads)
        # Hazard is independent of cost fitting, including its graph adapter.
        for name in ('causal_graph_w','causal_graph_b'):u[name]=u[name].at[...,4].set(0)
        return optax.apply_updates(heads,u),opt,value
    @jax.jit
    def predict(heads,features,graph):
        return C.from_features({**fixed,**heads},features,jnp.ones(features.shape[0]),graph,jnp)[0]
    def evaluate(heads):
        pred=np.concatenate([np.asarray(predict(heads,val['features'][s:s+65536],val['graph'][s:s+65536]))
                             for s in range(0,len(val['target']),65536)])
        zero=(val['target']**2*val['roles']).sum(0,dtype=np.float64)
        error=((pred-val['target'])**2*val['roles']).sum(0,dtype=np.float64)
        return dict(ratios=(error/zero).tolist()),pred
    best=float('inf');rng=np.random.default_rng(8917)
    for step in range(a.steps+1):
        loss=0.
        if step:
            ix=rng.integers(len(train['target']),size=512)
            heads,opt,loss=update(heads,opt,{k:v[ix] for k,v in train.items() if k!='seed'})
        if step%250==0 or step==a.steps:
            report,pred=evaluate(heads);report.update(step=step,loss=float(loss),population_complete=False,actor_trained=False)
            log(event='validation',**report)
            if max(report['ratios'])<best:
                best=max(report['ratios']);checkpoint('world_model.pkl',jax.device_get({**fixed,**heads}),report)
                save('selection.json',report);np.save(a.output/'validation_prediction.npy',pred)
    with (a.output/'world_model.pkl').open('rb') as f:result=pickle.load(f)
    retained=all(np.array_equal(result['params'][k],v) for k,v in parent['params'].items())
    hazard_fixed=all(np.array_equal(result['params'][k],params[k]) for k in params if k.startswith('causal_exit_'))
    if not retained or not hazard_fixed:raise AssertionError('Frozen model weights changed')
    save('frozen_integrity.json',dict(all_original_parameters_byte_equal=retained,hazard_byte_equal=hazard_fixed))
    log(event='complete',**result['report'])


if __name__=='__main__':main()
