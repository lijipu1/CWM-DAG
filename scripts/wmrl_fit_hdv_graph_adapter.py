#!/usr/bin/env python3
"""Fit the existing typed HDV graph residual on old and learned-policy replay.

The complete physical backbone, departure hazard and both ICV reward channels
remain byte-identical. Only the HDV occurrence/amplitude columns of the existing
graph/action residual train. All measured zero frames remain in validation.
"""
from pathlib import Path
import argparse,gc,hashlib,json,os,pickle,shutil,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE','false')
import numpy as np
from src.wmrl import rssm as M,sequence_data as D,causal_features as F,causal_rewards as C
from scripts.wmrl_assemble_causal_model import assemble_params
from scripts.wmrl_reward_sampling import event_sample,fixed_average


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--old-data',type=Path,required=True);ap.add_argument('--new-train',type=Path,required=True)
    ap.add_argument('--new-validation',type=Path,required=True);ap.add_argument('--parent',type=Path,required=True)
    ap.add_argument('--readout',type=Path,required=True);ap.add_argument('--cache',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True);ap.add_argument('--steps',type=int,default=5000);a=ap.parse_args()
    if a.output.exists() or a.cache.exists():raise FileExistsError('Use fresh evidence and cache directories')
    a.output.mkdir(parents=True);a.cache.mkdir(parents=True)
    save=lambda name,value:(a.output/name).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    log=lambda **row:print(json.dumps(row),flush=True)
    parent_bytes=a.parent.read_bytes();parent=pickle.loads(parent_bytes)
    with np.load(a.readout) as z:params,frozen_backbone=assemble_params(parent,{k:z[k] for k in z.files})
    protocol=dict(parent_sha256=hashlib.sha256(parent_bytes).hexdigest(),readout_sha256=hashlib.sha256(a.readout.read_bytes()).hexdigest(),
        seed=9131,steps=a.steps,lr=.0003,regularization=.001,training_batches={'old':2048,'new':1024},
        validation_batches=96,audit_batches=1024,validation_seeds=list(range(1061,1073)),
        train_seeds=[*range(1001,1025),*range(1049,1061)],selection='fixed final step, no selection on noisy96-window minimum',
        sampling='uniform windows; all HDV terminal frames and 1/8 nonterminal frames, inverse inclusion weights; training half uniform, quarter terminal, quarter positive HDV with exact p/q; complete validation population',
        objective='equal old/new domain HDV population MSE, normalized by training-only zero baseline; existing graph logits 2/3 only',
        frozen='all original parameters, causal heads/normalization/hazard, graph correction columns0/1/4',
        normalization='unclipped training graph affine normalization; converted exactly back to existing raw graph adapter',
        cache=str(a.cache.resolve()),old_data=str(a.old_data.resolve()),new_train=str(a.new_train.resolve()),new_validation=str(a.new_validation.resolve()),
        actor_trained=False,formal_acceptance_evaluated=False,
        frozen_backbone_keys=frozen_backbone,
        code_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),ROOT/'scripts/wmrl_assemble_causal_model.py',ROOT/'scripts/wmrl_reward_sampling.py',*sorted((ROOT/'src/wmrl').glob('*.py'))]})
    save('protocol.json',protocol)
    for name in protocol['code_sha256']:
        dest=a.output/'code_snapshot'/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,dest)
    import jax,jax.numpy as jnp,optax
    from src.wmrl import rssm_training as T
    if not any(d.platform=='gpu' for d in jax.devices()):raise RuntimeError('GPU required')
    p=jax.tree.map(jnp.asarray,params)
    @jax.jit
    def encode(b,key):
        states,_=T.posterior(p,b,parent['mean'],parent['scale'],key)
        graph=M.event_reward_inputs(states,b['action'],jnp,raw=b['x'],mask=b['mask'],ctrl=b['ctrl'],lane=b['lane'],modulator=parent['modulator'],lane_geometry=M.uses_lane_geometry(p),noncooperative_obstacles=M.uses_noncooperative_obstacles(p))
        graph=jnp.concatenate([graph,M.relu(M.dense(p,'event_reward0',graph),jnp)],-1)
        context=F.movement_context(b['x'],b['mask'],b['ctrl'],jnp)
        context=jnp.broadcast_to(context[...,None,:],b['x'].shape[:-1]+(60,))
        return jnp.concatenate([b['x'],context,b['reward_history']],-1),graph
    def cache(path,training,count,seed,name,domain):
        seeds=set(protocol['train_seeds'] if training else protocol['validation_seeds'])
        episodes=D.load([path],seeds=seeds,interval_s=.4)
        expected=(1728 if domain==0 else 864) if training else (576 if domain==0 else 288)
        if len(episodes)!=expected or {e['seed'] for e in episodes}!=seeds:raise ValueError('Incomplete graph domain '+name)
        log(event='loaded',domain=name,episodes=len(episodes));rng=np.random.default_rng(seed);subrng=np.random.default_rng(seed+1);rows=[]
        for i in range(count):
            b=D.sample(episodes,rng,8,32,history_length=32,include_scene=True,causal_history='signed',arrival_context=M.uses_lane_geometry(p))
            features,graph=jax.device_get(encode(b,jax.random.key(seed+i)))
            keep=(b['has']>0)&(b['x'][...,14]>.5);keep[:4]=False
            terminal=b['survival']<.5
            if training:keep&=terminal|(subrng.random(keep.shape)<.125)
            weight=np.where(terminal[keep],1.,8.).astype(np.float32) if training else np.ones(keep.sum(),np.float32)
            rows.append(dict(features=features[keep],graph=graph[keep],target=b['token_reward'][keep,2]/5,
                terminal=terminal[keep],
                weight=weight,seed=np.broadcast_to(b['scene'][...,2,None],keep.shape)[keep].astype(np.int32),
                domain=np.full(keep.sum(),domain,np.int32)))
            if (i+1)%128==0:log(event='cache',domain=name,batches=i+1,total=count)
        result={k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
        np.savez(a.cache/(name+'.npz'),**result)
        del rows,episodes;gc.collect();return result
    train_parts=[cache(a.old_data,True,2048,9131,'old_train',0),cache(a.new_train,True,1024,9132,'new_train',1)]
    train={k:np.concatenate([d[k] for d in train_parts]) for k in train_parts[0]};del train_parts
    # Cache selection and audit with their original, independent window RNGs.
    domains={}
    for name,path,domain in [('old_exploration',a.old_data,0),('new_policy',a.new_validation,1)]:
        domains[name]=dict(selection=cache(path,False,96,19021,name+'_selection',domain),audit=cache(path,False,1024,29021,name+'_audit',domain))
        if len(domains[name]['audit']['target'])!=(702080 if domain==0 else 694974):raise ValueError('HDV audit denominator changed')
    graph=train['graph'];w=train['weight'];mean=np.average(graph,axis=0,weights=w)
    scale=np.maximum(np.sqrt(np.average((graph-mean)**2,axis=0,weights=w)),.1)
    zero=np.array([np.average(train['target'][train['domain']==i]**2,weights=w[train['domain']==i]) for i in (0,1)])
    denominator=np.array([np.sum(w*(train['domain']==i),dtype=np.float64) for i in (0,1)])
    terminal_indices=np.flatnonzero(train['terminal']);positive_indices=np.flatnonzero(train['target']>0)
    save('training_statistics.json',dict(domain_zero_mse=zero.tolist(),rows=len(w)))
    dim=graph.shape[-1];head={'w':jnp.zeros((dim,2)),'b':jnp.zeros(2)}
    def combined(head):
        weight=head['w']/jnp.asarray(scale)[:,None];bias=head['b']-jnp.asarray(mean)@weight
        return dict(p,causal_graph_w=p['causal_graph_w'].at[:,2:4].set(weight),causal_graph_b=p['causal_graph_b'].at[2:4].set(bias))
    @jax.jit
    def predict(head,features,graph):
        return C.from_features(combined(head),features,jnp.ones(len(features)),graph,jnp)[0][:,2]
    optimizer=optax.chain(optax.clip_by_global_norm(10),optax.adam(.0003));state=optimizer.init(head)
    @jax.jit
    def update(head,state,b,importance):
        def loss(head):
            pred=predict(head,b['features'],b['graph']);error=(pred-b['target'])**2
            objective=sum(fixed_average(error,b['weight']*importance*(b['domain']==d),denominator[d],len(w),jnp)/zero[d] for d in (0,1))/2
            return objective+.001*jnp.mean(head['w']**2)
        loss,g=jax.value_and_grad(loss)(head);u,state=optimizer.update(g,state,head)
        return optax.apply_updates(head,u),state,loss
    def audit(head,kind):
        result={}
        for name,sets in domains.items():
            d=sets[kind];pred=np.concatenate([np.asarray(predict(head,d['features'][i:i+32768],d['graph'][i:i+32768])) for i in range(0,len(d['target']),32768)])
            se=np.array([np.sum((pred[d['seed']==s]-d['target'][d['seed']==s])**2,dtype=np.float64) for s in range(1061,1073)])
            sz=np.array([np.sum(d['target'][d['seed']==s]**2,dtype=np.float64) for s in range(1061,1073)])
            ix=np.random.default_rng(61115).integers(12,size=(4000,12));ci=np.quantile(se[ix].sum(1)/sz[ix].sum(1),[.025,.975]);ratio=float(se.sum()/sz.sum())
            result[name]=dict(hdv_ratio=ratio,bootstrap95=ci.tolist(),contexts=len(pred),hdv_gate=bool(ratio<=.9 and ci[1]<1))
        return result
    save('initial_audit.json',audit(head,'audit'));rng=np.random.default_rng(9131)
    for step in range(1,a.steps+1):
        ix,importance=event_sample(rng,terminal_indices,positive_indices,len(w),2048)
        batch={k:v[ix] for k,v in train.items() if k not in ('seed','terminal')}
        head,state,loss=update(head,state,batch,importance)
        if not np.isfinite(float(loss)):raise ValueError('Nonfinite HDV graph update')
        if step%500==0:log(event='fit',step=step,loss=float(loss),selection=audit(head,'selection'))
    result=audit(head,'audit');save('hdv_audit.json',result);trained=jax.device_get(combined(head))
    for key,value in params.items():
        if key not in ('causal_graph_w','causal_graph_b') and not np.array_equal(value,trained[key]):raise AssertionError('Frozen weight changed')
    for key in ('causal_graph_w','causal_graph_b'):
        if not np.array_equal(params[key][...,[0,1,4]],trained[key][...,[0,1,4]]):raise AssertionError('ICV/hazard correction changed')
    with (a.output/'world_model.pkl').open('wb') as f:pickle.dump(dict(parent,params=trained,policy_kind=C.kind(trained),protocol=protocol,report=result),f)
    save('frozen_integrity.json',dict(all_non_hdv_parameters_byte_equal=True,icv_rewards_and_survival_unchanged=True))
    if any(hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=digest for name,digest in protocol['code_sha256'].items()):
        raise ValueError('Graph adaptation source changed during the experiment')
    log(event='complete',hdv_domains=result,full_joint_qualification=False)


if __name__=='__main__':main()
