#!/usr/bin/env python3
"""Full factual-loss and HDV gradient reachability test on eight frozen batches.

The original graph/GRU/posterior, all heads and all factual losses are executed.
Private first Adam updates are discarded; no model is exported or qualified.
"""
from pathlib import Path
import argparse,gc,json,os,pickle,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from scripts.wmrl_atomic_json import write
from scripts.wmrl_audit_reward_training_fit import sha


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for n in ('model','protocol','batches','output'):ap.add_argument('--'+n,type=Path,required=True)
    a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    if os.environ.get('JAX_PLATFORMS')!='cpu':raise ValueError('CPU-only diagnostic required')
    import jax,jax.numpy as jnp,optax
    from src.wmrl import sequence_data as D,rssm_training as T,causal_rewards as C,rssm as M
    from scripts.wmrl_adapt_action_dynamics import mask_frozen_gradients,mask_joint_hdv_graph_gradients
    protocol=json.loads(a.protocol.read_text());old=json.loads(a.batches.read_text())
    if old['status']!='complete' or len(old['batches'])!=8:raise ValueError('Eight predeclared factual windows required')
    with a.model.open('rb') as f:model=pickle.load(f)
    if sha(a.model)!=protocol['parent_sha256']:raise ValueError('Actual common parent required')
    C.validate(model['params'])
    if any(np.any(model['params'][k]) for k in ('causal_graph_w','causal_graph_b')):raise ValueError('Zero-correction parent required')
    sources=[Path(__file__),ROOT/'scripts/wmrl_atomic_json.py',ROOT/'scripts/wmrl_adapt_action_dynamics.py',
             ROOT/'scripts/wmrl_audit_reward_training_fit.py',*sorted((ROOT/'src/wmrl').glob('*.py'))]
    hashes={str(q.resolve()):sha(q) for q in [*sources,a.model,a.protocol,a.batches]}
    result=dict(status='preparing',scope=__doc__,source_sha256=hashes,batches=[],
                model_updated=False,formal_acceptance_evaluated=False)
    write(a.output,result);batches=[]
    for row in old['batches']:
        parts=[]
        for detail in row['factual']['windows']:
            path=Path(detail['source'])
            if path.suffix=='.npz':
                manifest=json.loads((path.parent/'manifest.json').read_text())
                record=next(r for r in manifest if r['path']==path.name)
                if record['seed'] in protocol['response_held_training_seeds']:raise ValueError('Held response used in fitting')
                if sha(path)!=record['sha256']:raise ValueError('Intervention window changed')
                hashes[str(path.resolve())]=sha(path)
                with np.load(path) as z:part={k:z[k] for k in z.files}
                if M.uses_path_progress(model['params']):
                    from src.wmrl.path_progress_data import supplement
                    part.update(supplement(path,part))
                    source=Path(record['source'])/'controlled/runtime/rl_transitions.npz'
                    hashes[str(source.resolve())]=sha(source)
                parts.append(part)
            else:
                if int(path.name.split('_')[1]) not in protocol['training_seeds']:raise ValueError('Nontraining fact used')
                for n in ('controlled/runtime/rl_transitions.npz','paired_vehicle_deltas.csv','paired_comparison.json','controlled/runtime/rl_contract.json'):
                    hashes[str((path/n).resolve())]=sha(path/n)
                e=D.episode(path,expected_interval_s=.4)
                part=D.window(e,detail['start'],32,history_length=32,causal_history='signed',arrival_context=True,path_progress=M.uses_path_progress(model['params']))
                parts.append({k:np.array(v,copy=True) for k,v in part.items()});del e
        batches.append({k:np.stack([r[k] for r in parts],axis=1).astype(np.int32 if k.removeprefix('history_') in ('vid','lane') else np.float32) for k in parts[0]})
    gc.collect();p=jax.tree.map(jnp.asarray,model['params']);mean=jnp.asarray(model['mean']);scale=jnp.asarray(model['scale'])
    def factual(p,b,key):
        return T.model_loss(p,b,mean,scale,key,modulator=model['modulator'],prior_control_weight=1.,
            interval_s=.4,motion_recovery=protocol['motion_recovery'],rollout_exact_gradients=True)
    def hdv(p,b,key):
        states,_=T.posterior(p,b,mean,scale,key)
        measured=b['has']*b['mask']*(jnp.arange(32)>=4)[:,None,None]*b['sampling_weight'][...,None]
        _,metrics=T.event_reward_loss(p,states,b,measured,model['modulator'])
        return .25*(metrics['hdv_event']+metrics['hdv_amount'])
    fact_grad=jax.jit(jax.value_and_grad(factual,has_aux=True));evaluate=jax.jit(factual)
    hdv_grad=jax.jit(jax.value_and_grad(hdv))
    optimizer=optax.chain(optax.clip_by_global_norm(10),optax.adam(protocol['lr']));state=optimizer.init(p)
    @jax.jit
    def first_step(g,joint):
        # joint is dynamic here only to compile one common optimizer path.
        ordinary=mask_frozen_gradients(g,T.outcome_readout,jnp)
        opened=mask_joint_hdv_graph_gradients(g,T.outcome_readout,jnp)
        masked=jax.tree.map(lambda x,y:jnp.where(joint,y,x),ordinary,opened)
        changes,_=optimizer.update(masked,state,p)
        ordinary=mask_frozen_gradients(changes,T.outcome_readout,jnp)
        opened=mask_joint_hdv_graph_gradients(changes,T.outcome_readout,jnp)
        return optax.apply_updates(p,jax.tree.map(lambda x,y:jnp.where(joint,y,x),ordinary,opened))
    def norms(g):
        group=lambda prefix:float(np.sqrt(sum(np.sum(np.asarray(v,dtype=np.float64)**2) for k,v in g.items() if k.startswith(prefix))))
        return {k:group(prefix) for k,prefix in [('encoder',('enc',)),('stat',('msg_stat','q_stat','k_stat')),('coop',('msg_coop','q_coop','k_coop')),
            ('follow',('msg_follow','q_follow','k_follow')),('gru',('gates','candidate')),('posterior',('post',)),('graph_head',('causal_graph',)),('event_hidden',('event_reward0',)),('path_progress',('progress_',))]}
    result['status']='probing';write(a.output,result)
    for i,b in enumerate(batches):
        key=jax.random.key(88435+i)
        (_,metrics),gradient=jax.device_get(fact_grad(p,b,key));h0,g0=jax.device_get(hdv_grad(p,b,key))
        before_norm=norms(g0)
        if any(before_norm[k]!=0 for k in ('encoder','stat','coop','follow','gru','posterior','event_hidden')):
            raise ValueError('Zero correction unexpectedly reaches the backbone')
        after={}
        for name,joint in [('original',False),('joint_hdv_graph',True)]:
            q=first_step(gradient,joint);_,m=evaluate(q,b,key);h,g=hdv_grad(q,b,key)
            for k,v in model['params'].items():
                if joint and k in ('event_reward0_w','event_reward0_b'):continue
                if joint and k in ('causal_graph_w','causal_graph_b'):
                    np.testing.assert_array_equal(np.asarray(q[k])[..., [0,1,4]],v[..., [0,1,4]]);continue
                if T.outcome_readout(k):np.testing.assert_array_equal(np.asarray(q[k]),v)
            after[name]=dict(metrics={k:float(v) for k,v in m.items()},hdv_loss=float(h),hdv_gradient_norms=norms(g))
        row=dict(batch=i,factual=old['batches'][i]['factual'],before={k:float(v) for k,v in metrics.items()},
            hdv_loss_before=float(h0),hdv_gradient_norms_before=before_norm,after=after)
        result['batches'].append(row);write(a.output,result)
        print(json.dumps({k:row[k] for k in ('batch','hdv_loss_before','hdv_gradient_norms_before','after')}),flush=True)
    if any(sha(path)!=digest for path,digest in hashes.items()):raise ValueError('Input changed during full probe')
    result.update(status='complete',normalization_and_calibrated_readouts_byte_equal=True,
        frozen_icv_departure_graph_columns_byte_equal=True,temporary_updates_discarded=True)
    write(a.output,result)


if __name__=='__main__':main()
