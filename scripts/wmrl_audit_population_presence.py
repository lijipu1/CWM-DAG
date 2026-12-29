#!/usr/bin/env python3
"""Partition unchanged population forecasts by true/predicted cohort presence.

Future masks only partition the completed prediction's error. They never enter
the rollout, sampling or model selection; all initial entities remain counted.
"""
from pathlib import Path
import argparse, hashlib, json, os, pickle, sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from scripts.wmrl_atomic_json import write


def partition(reference, intervention, truth, alive, initial):
    """Inputs: draw,horizon,batch,entity,(distance,speed,control,presence)."""
    prediction=(intervention[...,:3]-reference[...,:3]).mean(0)
    true_effect=truth[:,1]-truth[:,0]
    present=np.stack([reference[...,3],intervention[...,3]],axis=2)
    true_alive=alive[:,:,None,:] if alive.ndim==3 else alive
    live=np.broadcast_to(initial,true_effect.shape[:-1])
    both=true_alive[:,0]*true_alive[:,1]
    neither=(1-true_alive[:,0])*(1-true_alive[:,1])
    # A miss in any of the fixed draws is a diagnostic grouping only.
    missed=((present<.5)&(true_alive[None]>.5)).any((0,2))
    groups={'both_alive_no_predicted_departure':both*(~missed),
            'both_alive_with_predicted_departure':both*missed,
            'asymmetric_true_departure':1-both-neither,
            'both_truly_departed':neither}
    np.testing.assert_array_equal(sum(groups.values()),np.ones_like(live))
    axes=tuple(range(1,live.ndim));denominator=np.maximum(live.sum(axes),1)
    def mean(value,weight):
        return (value*weight[...,None]).sum(axes)/denominator[...,None]
    error=(prediction-true_effect)**2;zero=true_effect**2
    parts={name:dict(contexts=(weight*live).sum(axes).tolist(),
        effect_mse_contribution=mean(error,weight*live).tolist(),
        zero_mse_contribution=mean(zero,weight*live).tolist()) for name,weight in groups.items()}
    total=mean(error,live);zero_total=mean(zero,live)
    np.testing.assert_allclose(sum(np.asarray(p['effect_mse_contribution']) for p in parts.values()),total,rtol=2e-6,atol=1e-9)
    np.testing.assert_allclose(sum(np.asarray(p['zero_mse_contribution']) for p in parts.values()),zero_total,rtol=2e-6,atol=1e-9)
    brier=((present.mean(0)-true_alive)**2).mean(1)
    miss=(true_alive[None]*(1-present)).mean((0,2))
    extra=((1-true_alive[None])*present).mean((0,2))
    return dict(effect_mse=total.tolist(),zero_effect_mse=zero_total.tolist(),groups=parts,
        presence_brier=mean(brier[...,None],live)[:,0].tolist(),
        false_departure_fraction=mean(miss[...,None],live)[:,0].tolist(),
        false_presence_fraction=mean(extra[...,None],live)[:,0].tolist())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',type=Path,required=True)
    parser.add_argument('--arrival',type=Path,required=True)
    parser.add_argument('--responses',type=Path,nargs='+',required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='2':raise ValueError('Explicit GPU2 required')
    import jax
    import jax.numpy as jnp
    from src.wmrl import action_response as R,arrivals as A,rssm as M,rssm_training as T,population_rollout as P
    model=pickle.loads(args.model.read_bytes());p=jax.tree.map(jnp.asarray,model['params'])
    mean=jnp.asarray(model['mean']);scale=jnp.asarray(model['scale'])
    with np.load(args.arrival) as z:arrival={k:z[k] for k in z.files}
    A.validate_model(arrival);arrival=jax.tree.map(jnp.asarray,arrival)
    hashes={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in
        [Path(__file__),*sorted((ROOT/'src/wmrl').glob('*.py'))]}
    report=dict(status='running',source_sha256=hashes,draws=8,horizons=[1,5,20],
        model_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(),
        arrival_sha256=hashlib.sha256(args.arrival.read_bytes()).hexdigest(),
        scope='Unchanged complete stochastic population forecast; future presence partitions errors only',
        future_labels_used_as_inputs=False,model_updated=False,actor_trained=False,joint_qualified=False,domains={})
    write(args.output,report)
    @jax.jit
    def initial(prefix,key):
        states,_=T.posterior(p,prefix,mean,scale,key)
        return tuple(v[-1:] for v in states)
    @jax.jit
    def forecast(state,b,keys):
        def one(key):
            rows=P.rollout(p,arrival,state,b,mean,scale,key,start=0,horizon=20,stochastic_dynamics=True)
            result=[]
            for k in (1,5,20):
                row=rows[k-1]
                values=jnp.concatenate([row['raw'][...,[15,16]],row['ctrl'][...,None],row['mask'][...,None]],-1)
                result.append(M.align_by_vid(values,row['ids'],b['vid'][0],b['mask'][0],jnp))
            return jnp.stack(result)
        return jax.vmap(one)(keys)
    for root in args.responses:
        rows,manifest=R.load(root,'development',path_progress=M.uses_path_progress(p));groups={};results=[]
        for row in rows:groups.setdefault((row['metadata']['source'],row['metadata']['time']),[]).append(row)
        for group,((source,at),cases) in enumerate(sorted(groups.items())):
            done=json.loads((Path(source).parent/'done.json').read_text())
            with np.load(Path(done['pair'])/'controlled/runtime/rl_transitions.npz') as z:
                end=int(np.flatnonzero(np.isclose(z['time'],at,rtol=0,atol=1e-5))[0])+1
                counts,_,_=A.observed_counts(z['tokens'][:end],z['mask'][:end],z['vid'][:end])
                rate=A.prefix_rates(counts,.4)[-1]
            prefix={k.removeprefix('prefix_'):v[:,None] for k,v in cases[0].items() if k.startswith('prefix_')}
            state=initial(prefix,jax.random.key(29151+group));keys=jax.random.split(jax.random.key(39151+group),8)
            def predict(row,branch):
                batch=dict(x=prefix['x'][-1:],mask=prefix['mask'][-1:],ctrl=prefix['ctrl'][-1:],lane=prefix['lane'][-1:],
                    vid=np.broadcast_to(prefix['vid'][-1:],(21,*prefix['vid'].shape[1:])),action=row['action'][:,branch,None],
                    reward_history=row['reward_history'][None,None],arrival_state=rate[None,None])
                if M.uses_path_progress(p):batch['progress']=prefix['progress'][-1:]
                return np.asarray(forecast(state,batch,keys))
            reference=predict(cases[0],0)
            for row in cases:
                truth=np.concatenate([row['target_x'][[1,5,20]][...,[15,16]],row['target_ctrl'][[1,5,20],...,None]],-1)[:,:,None]
                values=partition(reference,predict(row,1),truth,row['target_alive'][[1,5,20]],prefix['mask'][-1])
                results.append(dict(**row['metadata'],**values))
            print(json.dumps(dict(domain=str(root),group=group+1,total_groups=len(groups),cases=len(results))),flush=True)
        fields=('effect_mse','zero_effect_mse','presence_brier','false_departure_fraction','false_presence_fraction')
        aggregate={name:np.mean([r[name] for r in results],0).tolist() for name in fields}
        aggregate['groups']={name:{field:np.mean([r['groups'][name][field] for r in results],0).tolist()
            for field in results[0]['groups'][name]} for name in results[0]['groups']}
        report['domains'][str(root)]=dict(manifest=manifest,cases=len(results),results=results,aggregate=aggregate)
        write(args.output,report)
    if any(hashlib.sha256((ROOT/n).read_bytes()).hexdigest()!=h for n,h in hashes.items()):raise ValueError('Source changed')
    report['status']='complete';write(args.output,report)


if __name__=='__main__':main()
