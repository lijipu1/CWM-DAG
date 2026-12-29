#!/usr/bin/env python3
"""Fit the existing nonlinear typed graph reward branch on verified caches.

No layer is added or removed. Train event_reward0 and the two HDV correction
columns jointly; preserve the complete physical backbone, ICV and exit heads.
This is a fixed-budget research experiment, never automatic qualification.
"""
from pathlib import Path
import argparse,ast,hashlib,json,os,pickle,shutil,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE','false')
import numpy as np


def merged_parameters(base,head,mean,scale):
    import jax.numpy as jnp
    weight=head['w']/jnp.asarray(scale)[:,None]
    bias=head['b']-jnp.asarray(mean)@weight
    return dict(base,event_reward0_w=head['event_w'],event_reward0_b=head['event_b'],
                causal_graph_w=base['causal_graph_w'].at[:,2:4].set(weight),
                causal_graph_b=base['causal_graph_b'].at[2:4].set(bias))


def graph_features(head,graph):
    import jax.numpy as jnp
    raw=graph[...,:head['event_w'].shape[0]]
    hidden=raw@head['event_w']+head['event_b']
    hidden=jnp.maximum(hidden,0)+.01*jnp.minimum(hidden,0)
    return jnp.concatenate([raw,hidden],-1)


def function_signature(path,names):
    nodes=[n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in names]
    if {n.name for n in nodes}!=set(names):raise ValueError('Missing cache dependency')
    return ast.dump(ast.Module(body=nodes,type_ignores=[]),include_attributes=False)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--baseline-experiment',type=Path,required=True)
    ap.add_argument('--parent',type=Path,required=True);ap.add_argument('--readout',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    from scripts.wmrl_assemble_causal_model import assemble_params
    from scripts.wmrl_reward_sampling import event_sample,fixed_average
    from src.wmrl import causal_rewards as C
    prior=json.loads((a.baseline_experiment/'protocol.json').read_text());cache=Path(prior['cache'])
    parent_data=a.parent.read_bytes();readout_data=a.readout.read_bytes()
    if hashlib.sha256(parent_data).hexdigest()!=prior['parent_sha256'] or hashlib.sha256(readout_data).hexdigest()!=prior['readout_sha256']:
        raise ValueError('Cache backbone/readout differs')
    # action_response is never called by the original encode/cache functions.
    # Assembly is checked numerically below; sampler functions are AST checked.
    allowed={'src/wmrl/action_response.py','scripts/wmrl_assemble_causal_model.py','scripts/wmrl_reward_sampling.py'}
    for name,digest in prior['code_sha256'].items():
        if name not in allowed and hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=digest:
            raise ValueError('Cache encoding source changed: '+name)
    sampler=Path('scripts/wmrl_reward_sampling.py')
    if function_signature(ROOT/sampler,['event_sample','fixed_average'])!=function_signature(a.baseline_experiment/'code_snapshot'/sampler,['event_sample','fixed_average']):
        raise ValueError('Sampler formulas changed')
    parent=pickle.loads(parent_data)
    with np.load(a.readout) as z:params,_=assemble_params(parent,{k:z[k] for k in z.files})
    with (a.baseline_experiment/'world_model.pkl').open('rb') as f:previous=pickle.load(f)
    for k,v in params.items():
        if k not in ('causal_graph_w','causal_graph_b') and not np.array_equal(v,previous['params'][k]):
            raise ValueError('Cached assembled model differs: '+k)
    if np.any(params['causal_graph_w']) or np.any(params['causal_graph_b']):raise ValueError('Expected zero parent correction')
    a.output.mkdir(parents=True)
    save=lambda n,v:(a.output/n).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
    sources=[Path(__file__),ROOT/'scripts/wmrl_assemble_causal_model.py',ROOT/sampler,*sorted((ROOT/'src/wmrl').glob('*.py'))]
    protocol=dict(parent_sha256=prior['parent_sha256'],readout_sha256=prior['readout_sha256'],
        cache_baseline=str(a.baseline_experiment.resolve()),cache=str(cache),seed=9131,steps=5000,lr=.0003,
        trainable=['event_reward0_w','event_reward0_b','causal_graph_w[:,2:4]','causal_graph_b[2:4]'],
        objective='same equal-domain HDV population MSE and fixed denominators; .001 mean squared output weights and nonlinear weight displacement',
        selection='predeclared final5000;96 windows diagnostic only; original1024-window seed bootstrap gates unchanged',
        architecture='all existing modules retained; jointly fit the existing nonlinear graph hidden layer and HDV columns',
        actor_trained=False,joint_qualified=False,formal_acceptance_evaluated=False,
        code_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},cache_sha256={})
    save('protocol.json',protocol)
    for name in protocol['code_sha256']:
        target=a.output/'code_snapshot'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,target)
    import jax,jax.numpy as jnp,optax
    if not any(d.platform=='gpu' for d in jax.devices()):raise RuntimeError('GPU required')
    p=jax.tree.map(jnp.asarray,params)
    head=dict(w=jnp.zeros((p['causal_graph_w'].shape[0],2)),b=jnp.zeros(2),
              event_w=p['event_reward0_w'],event_b=p['event_reward0_b'])
    reconstruct=jax.jit(graph_features)
    def load(name,training,expected_domain):
        path=cache/(name+'.npz');protocol['cache_sha256'][str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
        with np.load(path) as z:d={k:z[k] for k in z.files}
        allowed_seeds=set(prior['train_seeds'] if training else prior['validation_seeds'])
        if set(d['seed'])!=allowed_seeds or np.any(d['domain']!=expected_domain):raise ValueError('Cache seed/domain population changed')
        if not all(np.isfinite(v).all() for v in d.values()) or np.any(d['weight']<=0):raise ValueError('Invalid cached rows')
        if not training and not np.all(d['weight']==1):raise ValueError('Audit population was thinned')
        if name.endswith('_audit') and len(d['target'])!=(702080 if expected_domain==0 else 694974):raise ValueError('Audit denominator changed')
        maximum=0.
        for i in range(0,len(d['target']),32768):
            original=d['graph'][i:i+32768];new=np.asarray(reconstruct(head,original))
            np.testing.assert_allclose(new,original,rtol=2e-5,atol=5e-5)
            maximum=max(maximum,float(np.abs(new-original).max()))
        print(json.dumps(dict(event='cache_verified',name=name,rows=len(d['target']),max_reconstruction_error=maximum)),flush=True)
        return d
    parts=[load('old_train',True,0),load('new_train',True,1)]
    train={k:np.concatenate([d[k] for d in parts]) for k in parts[0]};del parts
    domains={n:{kind:load(n+'_'+kind,False,i) for kind in ('selection','audit')}
             for i,n in enumerate(('old_exploration','new_policy'))}
    save('protocol.json',protocol)
    w=train['weight'];graph=train['graph'];mean=np.average(graph,axis=0,weights=w)
    scale=np.maximum(np.sqrt(np.average((graph-mean)**2,axis=0,weights=w)),.1)
    denominator=np.array([np.sum(w*(train['domain']==d),dtype=np.float64) for d in (0,1)])
    zero=np.array([np.average(train['target'][train['domain']==d]**2,weights=w[train['domain']==d]) for d in (0,1)])
    terminals=np.flatnonzero(train['terminal']);positives=np.flatnonzero(train['target']>0)
    @jax.jit
    def predict(head,features,graph):
        graph=graph_features(head,graph)
        return C.from_features(merged_parameters(p,head,mean,scale),features,jnp.ones(len(features)),graph,jnp)[0][:,2]
    def audit(head,kind):
        reports={}
        for name,data in domains.items():
            d=data[kind]
            pred=np.concatenate([np.asarray(predict(head,d['features'][i:i+32768],d['graph'][i:i+32768])) for i in range(0,len(d['target']),32768)])
            se=np.array([np.sum((pred[d['seed']==s]-d['target'][d['seed']==s])**2,dtype=np.float64) for s in prior['validation_seeds']])
            sz=np.array([np.sum(d['target'][d['seed']==s]**2,dtype=np.float64) for s in prior['validation_seeds']])
            ix=np.random.default_rng(61115).integers(12,size=(4000,12));ci=np.quantile(se[ix].sum(1)/sz[ix].sum(1),[.025,.975]);ratio=float(se.sum()/sz.sum())
            reports[name]=dict(hdv_ratio=ratio,bootstrap95=ci.tolist(),contexts=len(pred),hdv_gate=bool(ratio<=.9 and ci[1]<1))
        return reports
    initial=audit(head,'audit');expected=json.loads((a.baseline_experiment/'initial_audit.json').read_text())
    for name in initial:
        np.testing.assert_allclose(initial[name]['hdv_ratio'],expected[name]['hdv_ratio'],rtol=2e-6,atol=1e-7)
    save('initial_audit.json',initial)
    optimizer=optax.chain(optax.clip_by_global_norm(10),optax.adam(.0003));state=optimizer.init(head)
    @jax.jit
    def update(head,state,b,importance):
        def loss(head):
            error=(predict(head,b['features'],b['graph'])-b['target'])**2
            risk=sum(fixed_average(error,b['weight']*importance*(b['domain']==d),denominator[d],len(w),jnp)/zero[d] for d in (0,1))/2
            regularization=jnp.mean(head['w']**2)+jnp.mean((head['event_w']-p['event_reward0_w'])**2)+jnp.mean((head['event_b']-p['event_reward0_b'])**2)
            return risk+.001*regularization
        value,g=jax.value_and_grad(loss)(head);u,state=optimizer.update(g,state,head)
        return optax.apply_updates(head,u),state,value
    rng=np.random.default_rng(9131)
    for step in range(1,5001):
        ix,importance=event_sample(rng,terminals,positives,len(w),2048)
        b={k:v[ix] for k,v in train.items() if k not in ('seed','terminal')}
        head,state,loss=update(head,state,b,importance)
        if not np.isfinite(float(loss)):raise ValueError('Nonfinite update')
        if step%500==0:print(json.dumps(dict(event='fit',step=step,loss=float(loss),diagnostic=audit(head,'selection'))),flush=True)
    result=audit(head,'audit');save('hdv_audit.json',result)
    trained=jax.device_get(merged_parameters(p,head,mean,scale))
    for k,v in params.items():
        if k not in ('event_reward0_w','event_reward0_b','causal_graph_w','causal_graph_b') and not np.array_equal(v,trained[k]):raise AssertionError('Frozen module changed: '+k)
    for k in ('causal_graph_w','causal_graph_b'):
        if not np.array_equal(params[k][...,[0,1,4]],trained[k][...,[0,1,4]]):raise AssertionError('ICV/exit correction changed')
    with (a.output/'world_model.pkl').open('wb') as f:pickle.dump(dict(parent,params=trained,policy_kind=C.kind(trained),protocol=protocol,report=result,joint_qualified=False),f)
    save('frozen_integrity.json',dict(physical_auxiliary_and_causal_modules_byte_equal=True,icv_and_exit_columns_byte_equal=True))
    for name,digest in protocol['code_sha256'].items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=digest:raise ValueError('Source changed during fitting')
    for name,digest in protocol['cache_sha256'].items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=digest:raise ValueError('Cache changed during fitting')
    print(json.dumps(dict(event='complete',hdv_domains=result,joint_qualified=False)),flush=True)


if __name__=='__main__':main()
