#!/usr/bin/env python3
"""Train the existing HDV graph hidden layer with unbiased positive replay.

No module is removed or replaced. Only existing event_reward0 and HDV residual
columns train. The event hidden layer has no live connection to ICV/hazard
outputs when those adapter columns are zero. Cached physical features are an
isolated readout experiment, not qualification for an updated dynamics model.
"""
from pathlib import Path
import argparse,hashlib,json,os,pickle,shutil,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE','false')
import numpy as np
from src.wmrl import causal_rewards as C,rssm as M


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--parent',type=Path,required=True);ap.add_argument('--cache',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True);ap.add_argument('--steps',type=int,default=5000);a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    a.output.mkdir(parents=True);save=lambda n,v:(a.output/n).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
    data=a.parent.read_bytes();parent=pickle.loads(data);original=parent['params']
    if np.any(original['causal_graph_w'][:,[0,1,4]]) or np.any(original['causal_graph_b'][[0,1,4]]):
        raise ValueError('This isolated HDV experiment requires zero ICV/hazard graph columns')
    protocol=dict(parent_sha256=hashlib.sha256(data).hexdigest(),cache=str(a.cache.resolve()),steps=a.steps,seed=9711,
        lr=.0001,hidden_lr_scale=.1,regularization=.01,selection='fixed final step; development data never select updates',
        sampling='half uniform rows plus half positive HDV rows, exact p/q correction; global fixed population denominators',
        objective='equal old/new training population HDV MSE divided by each training zero MSE',
        trainable=['event_reward0_w','event_reward0_b','causal_graph_w HDV columns2/3','causal_graph_b HDV columns2/3'],
        frozen='all physical, recurrent, auxiliary, causal readout, survival and ICV output parameters',
        joint_qualified=False,actor_trained=False,formal_acceptance_evaluated=False,
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),ROOT/'src/wmrl/causal_rewards.py',ROOT/'src/wmrl/rssm.py']})
    save('protocol.json',protocol)
    for name in protocol['source_sha256']:
        dest=a.output/'code_snapshot'/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,dest)
    def load(name):
        path=a.cache/(name+'.npz')
        with np.load(path) as z:d={k:z[k] for k in z.files}
        print(json.dumps(dict(loaded=name,rows=len(d['target']))),flush=True);return d
    parts=[load('old_train'),load('new_train')]
    train={k:np.concatenate([d[k] for d in parts]) for k in parts[0]};del parts
    domains={name:load(name+'_audit') for name in ('old_exploration','new_policy')}
    hidden=original['event_reward0_w'].shape[1];dim=original['event_reward0_w'].shape[0]
    if train['graph'].shape[1]!=dim+hidden:raise ValueError('Cached graph shape differs')
    reconstructed=M.relu(train['graph'][:100,:dim]@original['event_reward0_w']+original['event_reward0_b'],np)
    np.testing.assert_allclose(reconstructed,train['graph'][:100,dim:],atol=2e-5,rtol=2e-5)
    w=train['weight'];g=train['graph'];mean=np.average(g,axis=0,weights=w)
    scale=np.maximum(np.sqrt(np.average((g-mean)**2,axis=0,weights=w)),.1)
    n=len(w);denom=np.array([np.sum(w*(train['domain']==d)) for d in (0,1)],np.float64)
    zero=np.array([np.sum(w*train['target']**2*(train['domain']==d))/denom[d] for d in (0,1)])
    save('training_statistics.json',dict(rows=n,weighted_contexts=denom.tolist(),zero_mse=zero.tolist()))
    import jax,jax.numpy as jnp,optax
    if not any(d.platform=='gpu' for d in jax.devices()):raise RuntimeError('GPU required')
    p=jax.tree.map(jnp.asarray,original);mean=jnp.asarray(mean);scale=jnp.asarray(scale)
    initial=dict(hidden_w=p['event_reward0_w']*scale[:dim,None],hidden_b=p['event_reward0_b']+mean[:dim]@p['event_reward0_w'],
        graph_w=p['causal_graph_w'][:,2:4]*scale[:,None],graph_b=p['causal_graph_b'][2:4]+mean@p['causal_graph_w'][:,2:4])
    def combined(head):
        hw=head['hidden_w']/scale[:dim,None];hb=head['hidden_b']-mean[:dim]@hw
        gw=head['graph_w']/scale[:,None];gb=head['graph_b']-mean@gw
        return dict(p,event_reward0_w=hw,event_reward0_b=hb,
            causal_graph_w=p['causal_graph_w'].at[:,2:4].set(gw),causal_graph_b=p['causal_graph_b'].at[2:4].set(gb))
    @jax.jit
    def predict(head,features,graph):
        params=combined(head);raw=graph[:,:dim]
        hidden=M.relu(raw@params['event_reward0_w']+params['event_reward0_b'],jnp)
        return C.from_features(params,features,jnp.ones(len(features)),jnp.concatenate([raw,hidden],-1),jnp)[0][:,2]
    optimizer=optax.chain(optax.clip_by_global_norm(10),optax.adam(.0001));head=initial;state=optimizer.init(head)
    @jax.jit
    def update(head,state,b,importance):
        def loss(head):
            pred=predict(head,b['features'],b['graph']);error=(pred-b['target'])**2*b['weight']*importance
            risk=sum(jnp.mean(error*(b['domain']==d))*n/(denom[d]*zero[d]) for d in (0,1))/2
            regularizer=sum(jnp.mean((head[k]-initial[k])**2) for k in head)
            return risk+.01*regularizer
        value,g=jax.value_and_grad(loss)(head);updates,state=optimizer.update(g,state,head)
        updates={k:v*(.1 if k.startswith('hidden') else 1) for k,v in updates.items()}
        return optax.apply_updates(head,updates),state,value
    def audit(head):
        report={}
        for name,d in domains.items():
            pred=np.concatenate([np.asarray(predict(head,d['features'][i:i+32768],d['graph'][i:i+32768])) for i in range(0,len(d['target']),32768)])
            error=np.array([np.sum((pred[d['seed']==s]-d['target'][d['seed']==s])**2,dtype=np.float64) for s in range(1061,1073)])
            z=np.array([np.sum(d['target'][d['seed']==s]**2,dtype=np.float64) for s in range(1061,1073)])
            ix=np.random.default_rng(61115).integers(12,size=(4000,12));ci=np.quantile(error[ix].sum(1)/z[ix].sum(1),[.025,.975]);ratio=float(error.sum()/z.sum())
            report[name]=dict(hdv_ratio=ratio,bootstrap95=ci.tolist(),hdv_gate=bool(ratio<=.9 and ci[1]<1),contexts=len(pred))
        return report
    save('initial_audit.json',audit(head));positive=np.flatnonzero(train['target']>0);rng=np.random.default_rng(9711)
    if not len(positive):raise ValueError('No positive training cost')
    for step in range(1,a.steps+1):
        ix=np.r_[rng.integers(n,size=1024),rng.choice(positive,size=1024)]
        proposal=.5/n+.5*(train['target'][ix]>0)/len(positive);importance=1/(n*proposal)
        b={k:v[ix] for k,v in train.items() if k!='seed'};head,state,loss=update(head,state,b,importance)
        if not np.isfinite(float(loss)):raise ValueError('Nonfinite reward update')
        if step%500==0:print(json.dumps(dict(step=step,training_loss=float(loss))),flush=True)
    result=audit(head);save('hdv_audit.json',result);trained=jax.device_get(combined(head))
    allowed={'event_reward0_w','event_reward0_b','causal_graph_w','causal_graph_b'}
    for k,v in original.items():
        if k not in allowed and not np.array_equal(v,trained[k]):raise AssertionError('Frozen parameter changed')
    features=train['features'][:256].copy();features[:,12]=1;features[:,13:15]=0
    raw=train['graph'][:256,:dim]
    def invariant(params):
        graph=np.concatenate([raw,M.relu(raw@params['event_reward0_w']+params['event_reward0_b'],np)],-1)
        reward,survival,*_=C.from_features(params,features,np.ones(len(features)),graph,np)
        return reward[:,:2],survival
    before=invariant(original);after=invariant(trained)
    for x,y in zip(before,after):np.testing.assert_array_equal(x,y)
    save('frozen_integrity.json',dict(all_other_parameters_byte_equal=True,
        changed_hidden_layer_has_zero_connection_to_icv_and_hazard=True,icv_and_survival_outputs_byte_equal=True))
    with (a.output/'world_model.pkl').open('wb') as f:pickle.dump(dict(parent,params=trained,protocol=protocol,report=result,joint_qualified=False),f)
    print(json.dumps(dict(event='complete',hdv_domains=result,joint_qualified=False)),flush=True)


if __name__=='__main__':main()
