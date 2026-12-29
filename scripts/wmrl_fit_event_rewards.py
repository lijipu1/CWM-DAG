#!/usr/bin/env python3
"""Calibrate v4 terminal event costs with the certified complete v3 backbone frozen.

This is an explicit module experiment, not an Actor/R2 acceptance shortcut.
The original paired targets, unweighted holdout MSE and survival remain intact.
"""
from pathlib import Path
import argparse,hashlib,json,pickle,sys,os,time,shutil
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE','false')
import numpy as np
from src.wmrl import rssm as M,sequence_data as D


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data',type=Path,nargs='+',required=True)
    ap.add_argument('--model',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--train-seeds',type=int,nargs='+',default=[*range(1001,1025),*range(1049,1061)])
    ap.add_argument('--val-seeds',type=int,nargs='+',default=list(range(1061,1073)))
    ap.add_argument('--cache-batches',type=int,default=2048)
    ap.add_argument('--validation-batches',type=int,default=96)
    ap.add_argument('--steps',type=int,default=5000)
    ap.add_argument('--eval-every',type=int,default=250)
    a=ap.parse_args()
    if not set(a.train_seeds)<=set(range(1001,1025))|set(range(1049,1061)) or not set(a.val_seeds)<=set(range(1061,1073)):
        raise ValueError('Only frozen train/validation pools allowed')
    if a.output.exists():raise FileExistsError(a.output)
    a.output.mkdir(parents=True)
    def save(name,obj): (a.output/name).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
    def log(**data):
        print(json.dumps(data),flush=True)
        with (a.output/'train.log').open('a') as f:f.write(json.dumps(data)+'\n')
    with a.model.open('rb') as f:old=pickle.load(f)
    if old['policy_kind']!='entity_graph_residual_rssm_v3':raise ValueError('This explicit migration starts from v3')
    import jax,jax.numpy as jnp,optax
    from src.wmrl import rssm_training as T
    if not any(d.platform=='gpu' for d in jax.devices()):raise RuntimeError('Real GPU required')
    p=jax.tree.map(jnp.asarray,M.upgrade_v3(old['params'],7341));mod=old['modulator']
    protocol=dict(parent=str(a.model),parent_sha256=hashlib.sha256(a.model.read_bytes()).hexdigest(),
        policy_kind=M.POLICY_KIND,training='conditional terminal amplitude with calibrated frozen departure probability',
        frozen='all v3 parameters including survival and complete dynamics; only event_reward* update',
        reward_semantics_unchanged=True,preceding_history=32,sequence=32,batch=8,seed=7341,
        action_interval_s=.4,train_seeds=a.train_seeds,val_seeds=a.val_seeds,
        validation_batches=a.validation_batches,cache_batches=a.cache_batches,steps=a.steps,
        normalization='parent training-only statistics frozen',selection='minimum worst normalized unweighted per-role MSE ratio',
        diagnostic_criterion='all three reward MSE ratios <= .9 and validation-seed bootstrap 95% upper ratio < 1',
        formal_acceptance_evaluated=False,actor_trained=False,
        code_sha256={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in [*sorted((ROOT/'src/wmrl').glob('*.py')),Path(__file__)]})
    save('protocol.json',protocol)
    for name in protocol['code_sha256']:
        dest=a.output/'code_snapshot'/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/name,dest)
    @jax.jit
    def encode(b,key):
        states,_=T.posterior(p,b,old['mean'],old['scale'],key)
        inputs=M.event_reward_inputs(states,b['action'],jnp,raw=b['x'],mask=b['mask'],ctrl=b['ctrl'],lane=b['lane'],modulator=mod)
        _,survival=M.token_rewards(old['params'],states,b['action'],jnp)
        icv=jnp.clip(b['x'][...,12]+b['x'][...,13],0,1)
        roles=jnp.stack([icv,icv,b['x'][...,14]],-1)
        return inputs,1-jax.nn.sigmoid(survival),roles
    manifests=[]
    def cache(seeds,count,seed,terminal_only):
        start=time.time();episodes=D.load(a.data,seeds=set(seeds),interval_s=.4)
        expected={(f,round(pen,3),s) for f in (800,1000,1200,1400) for pen in (.1,.2,.4,.6,.8,1.) for s in seeds}
        actual={(e['flow'],round(e['penetration'],3),e['seed']) for e in episodes}
        if expected-actual:raise ValueError('Missing requested scenes')
        for e in episodes:
            manifests.append(dict(source=e['source'],seed=e['seed'],flow=e['flow'],penetration=e['penetration'],
                transitions_sha256=hashlib.sha256((Path(e['source'])/'controlled/runtime/rl_transitions.npz').read_bytes()).hexdigest()))
        log(event='loaded',split='train' if terminal_only else 'validation',episodes=len(episodes),seconds=time.time()-start)
        rng=np.random.default_rng(seed);parts=[]
        for i in range(count):
            b=D.sample(episodes,rng,8,32,history_length=32,include_scene=True)
            ctx,exit_prob,roles=jax.device_get(encode(b,jax.random.key(19021+i)))
            measured=b['has']*b['mask'];measured[:4]=0
            keep=measured>0
            if terminal_only:keep&=b['survival']<.5
            parts.append(dict(inputs=ctx[keep],exit=exit_prob[keep],roles=roles[keep],target=b['token_reward'][keep]/D.TOKEN_REWARD_SCALE,
                terminal=1-b['survival'][keep],group=np.broadcast_to(b['scene'][...,2,None],keep.shape)[keep].astype(np.int32)))
            if (i+1)%256==0:log(event='cache',split='train' if terminal_only else 'validation',batches=i+1)
        del episodes
        return {k:np.concatenate([r[k] for r in parts]) for k in parts[0]}
    train=cache(a.train_seeds,a.cache_batches,7341,True)
    val=cache(a.val_seeds,a.validation_batches,19021,False)
    save('replay_manifest.json',manifests)
    np.savez_compressed(a.output/'validation_cache.npz',**val)
    log(event='cache_done',train_terminal_events=len(train['target']),validation_contexts=len(val['target']))
    heads={k:v for k,v in p.items() if k.startswith('event_reward')}
    optimizer=optax.adam(3e-4);opt=optimizer.init(heads)
    def decode(heads,inputs):
        z=M.dense(heads,'event_reward1',M.relu(M.dense(heads,'event_reward0',inputs),jnp))
        amplitude=jnp.stack([z[...,0],jax.nn.sigmoid(z[...,1]),jax.nn.sigmoid(z[...,2])*jax.nn.softplus(z[...,3])],-1)
        return z,amplitude
    @jax.jit
    def update(heads,opt,b):
        def objective(h):
            z,amp=decode(h,b['inputs']);target=b['target'];roles=b['roles']
            avg=lambda x,w:jnp.sum(x*w)/jnp.maximum(w.sum(),1)
            positive=(target[:,2]>0).astype(jnp.float32)
            return (avg((amp[:,0]-target[:,0])**2,roles[:,0])+avg(T.bce(z[:,1],target[:,1]),roles[:,1])+
                avg(T.bce(z[:,2],positive),roles[:,2])+avg((jax.nn.softplus(z[:,3])-target[:,2])**2,roles[:,2]*positive))/4
        loss,g=jax.value_and_grad(objective)(heads);u,opt=optimizer.update(g,opt,heads)
        return optax.apply_updates(heads,u),opt,loss
    @jax.jit
    def predict(heads,x):return decode(heads,x)[1]
    def evaluate(heads):
        pred=np.asarray(predict(heads,val['inputs']))*val['exit'][:,None]*val['roles']
        squared=(pred-val['target'])**2*val['roles'];zero=val['target']**2*val['roles']
        counts=val['roles'].sum(0);ratios=squared.sum(0)/np.maximum(zero.sum(0),1e-12)
        return dict(ratios=ratios.tolist(),mse=(squared.sum(0)/counts).tolist(),zero_mse=(zero.sum(0)/counts).tolist()),pred
    rng=np.random.default_rng(7341);best=float('inf');best_report=None
    for step in range(1,a.steps+1):
        idx=rng.integers(len(train['target']),size=512);batch={k:v[idx] for k,v in train.items() if k in ('inputs','target','roles')}
        heads,opt,loss=update(heads,opt,batch)
        if step%a.eval_every==0 or step==a.steps:
            report,pred=evaluate(heads);report.update(step=step,loss=float(loss));log(event='validation',**report)
            score=max(report['ratios'])
            if score<best:
                best=score;best_report=report
                result=dict(old,params={**old['params'],**jax.device_get(heads)},policy_kind=M.POLICY_KIND,protocol=protocol,
                    report=report)
                with (a.output/'world_model.pkl').open('wb') as f:pickle.dump(result,f)
                np.save(a.output/'validation_prediction.npy',pred)
    # Paired bootstrap resamples whole validation seeds, not correlated tokens.
    # It is descriptive validation uncertainty, not an untouched blind-test CI.
    pred=np.load(a.output/'validation_prediction.npy');err=(pred-val['target'])**2*val['roles'];zero=val['target']**2*val['roles']
    groups=np.unique(val['group']);es=np.stack([err[val['group']==g].sum(0) for g in groups]);zs=np.stack([zero[val['group']==g].sum(0) for g in groups])
    rng=np.random.default_rng(61015);index=rng.integers(len(groups),size=(2000,len(groups)))
    boots=es[index].sum(1)/np.maximum(zs[index].sum(1),1e-12)
    ci=np.quantile(boots,[.025,.975],axis=0)
    best_report.update(bootstrap95_ratio=ci.T.tolist(),bootstrap_unit='whole validation seed; selection validation, not blind test',
        reward_gate=bool(max(best_report['ratios'])<=.9 and np.all(ci[1]<1)),actor_trained=False,formal_acceptance_evaluated=False)
    save('reward_report.json',best_report);log(event='complete',**best_report)


if __name__=='__main__':main()
