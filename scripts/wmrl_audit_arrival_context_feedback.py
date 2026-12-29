#!/usr/bin/env python3
"""Attribute initial-cohort response error to generated-neighbor feedback.

The no-birth path is an ablation only: it cannot qualify population forecasts.
Both paths share initial states, action requests and latent/survival randomness.
"""
from pathlib import Path
import argparse, hashlib, json, os, pickle, sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from src.wmrl import action_response as R, arrivals as A, rssm as M
from scripts.wmrl_atomic_json import write


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',type=Path,required=True)
    parser.add_argument('--arrival',type=Path,required=True)
    parser.add_argument('--responses',type=Path,nargs='+',required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='2':raise ValueError('Explicit GPU2 execution required')
    import jax
    import jax.numpy as jnp
    from src.wmrl import rssm_training as T,population_rollout as P
    model=pickle.loads(args.model.read_bytes());p=jax.tree.map(jnp.asarray,model['params'])
    mean=jnp.asarray(model['mean']);scale=jnp.asarray(model['scale'])
    with np.load(args.arrival) as z:arrival={k:z[k] for k in z.files}
    A.validate_model(arrival);arrival=jax.tree.map(jnp.asarray,arrival)
    report=dict(status='running',model_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(),
        arrival_sha256=hashlib.sha256(args.arrival.read_bytes()).hexdigest(),draws=8,
        scope='Full existing development intervention pools, initial-cohort attribution only; no-birth output is never population qualification',
        future_observations_used_as_inputs=False,models_updated=False,actor_trained=False,joint_qualified=False,
        source_sha256={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in
            [Path(__file__),*sorted((ROOT/'src/wmrl').glob('*.py'))]},domains={})
    write(args.output,report)
    @jax.jit
    def initial(prefix,key):
        states,_=T.posterior(p,prefix,mean,scale,key)
        return tuple(v[-1:] for v in states)
    def compile_forecast(generate):
        @jax.jit
        def forecast(state,b,keys):
            def one(key):
                future=P.rollout(p,arrival,state,b,mean,scale,key,start=0,horizon=20,
                    generate=generate,stochastic_dynamics=True)
                result=[]
                for k in (1,5,20):
                    row=future[k-1]
                    values=jnp.concatenate([row['raw'][...,[15,16]],row['ctrl'][...,None]],-1)
                    result.append(M.align_by_vid(values,row['ids'],b['vid'][0],b['mask'][0],jnp))
                return jnp.stack(result)
            return jax.vmap(one)(keys)
        return forecast
    forecasts={name:compile_forecast(enabled) for name,enabled in [('full_arrivals',True),('no_arrivals_diagnostic',False)]}
    for root in args.responses:
        rows,manifest=R.load(root,'development');groups={}
        for row in rows:groups.setdefault((row['metadata']['source'],row['metadata']['time']),[]).append(row)
        results=[]
        for group,((source,at),cases) in enumerate(sorted(groups.items())):
            done=json.loads((Path(source).parent/'done.json').read_text())
            with np.load(Path(done['pair'])/'controlled/runtime/rl_transitions.npz') as z:
                end=int(np.flatnonzero(np.isclose(z['time'],at,rtol=0,atol=1e-5))[0])+1
                counts,_,_=A.observed_counts(z['tokens'][:end],z['mask'][:end],z['vid'][:end])
                rate=A.prefix_rates(counts,.4)[-1]
            prefix={k.removeprefix('prefix_'):v[:,None] for k,v in cases[0].items() if k.startswith('prefix_')}
            state=initial(prefix,jax.random.key(29151+group));keys=jax.random.split(jax.random.key(39151+group),8)
            def predict(row,branch,forecast):
                batch=dict(x=prefix['x'][-1:],mask=prefix['mask'][-1:],ctrl=prefix['ctrl'][-1:],lane=prefix['lane'][-1:],
                    vid=np.broadcast_to(prefix['vid'][-1:],(21,*prefix['vid'].shape[1:])),action=row['action'][:,branch,None],
                    reward_history=row['reward_history'][None,None],arrival_state=rate[None,None])
                return np.asarray(forecast(state,batch,keys))
            reference={name:predict(cases[0],0,forecast) for name,forecast in forecasts.items()}
            for row in cases:
                truth=np.concatenate([row['target_x'][[1,5,20]][...,[15,16]],row['target_ctrl'][[1,5,20],...,None]],-1)
                truth=(truth[:,1]-truth[:,0])[:,None]
                live=np.broadcast_to(prefix['mask'][-1:],truth.shape[:-1]);denom=np.maximum(live.sum((1,2)),1)
                squared=lambda value:((value**2*live[...,None]).sum((1,2))/denom[...,None]).tolist()
                predictions={name:(predict(row,1,forecast)-reference[name]).mean(0) for name,forecast in forecasts.items()}
                result=dict(**row['metadata'],zero_effect_mse=squared(truth),
                    generated_context_effect_squared=squared(predictions['full_arrivals']-predictions['no_arrivals_diagnostic']),
                    errors={name:squared(value-truth) for name,value in predictions.items()})
                results.append(result)
            print(json.dumps(dict(source=str(root),group=group+1,total_groups=len(groups),cases=len(results))),flush=True)
        aggregate=dict(zero_effect_mse=np.mean([r['zero_effect_mse'] for r in results],0).tolist(),
            generated_context_effect_squared=np.mean([r['generated_context_effect_squared'] for r in results],0).tolist(),
            effect_mse={name:np.mean([r['errors'][name] for r in results],0).tolist() for name in forecasts})
        report['domains'][str(root)]=dict(manifest=manifest,results=results,aggregate=aggregate)
        write(args.output,report)
    if any(hashlib.sha256((ROOT/n).read_bytes()).hexdigest()!=h for n,h in report['source_sha256'].items()):
        raise ValueError('Source changed')
    report['status']='complete';write(args.output,report)


if __name__=='__main__':main()
