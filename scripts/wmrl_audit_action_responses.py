#!/usr/bin/env python3
"""All-option action-response audit including future arrivals and departures.

Both models use identical cases and random keys. Future observations form field
and aligned cohort targets only. No preselection by intervention reward occurs.
"""
from pathlib import Path
import argparse,hashlib,json,os,pickle,shutil,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE','false')
import numpy as np
from src.wmrl import action_response as R,rssm as M,arrivals as A


def population_partition(raw,mask,ids,initial_ids):
    """Partition anonymous fields using identity bookkeeping, never ID features."""
    import jax.numpy as jnp
    from src.wmrl import population_rollout as P
    initial=((ids[..., :,None]==initial_ids[...,None,:])&(ids[..., :,None]>=0)).any(-1)
    return P.field(raw,mask*initial),P.field(raw,mask*(~initial))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--responses',type=Path,required=True);ap.add_argument('--models',type=Path,nargs='+',required=True)
    ap.add_argument('--arrival',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--split',choices=['train','development'],default='development')
    ap.add_argument('--draws',type=int,default=64)
    ap.add_argument('--decompose-population',action='store_true',help='Also attribute anonymous field errors to start entities and future arrivals; do not change forecasts')
    a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    if a.draws<8 or a.draws%8:raise ValueError('Complete groups of eight shared draws required')
    need_progress=any(M.uses_path_progress(pickle.loads(path.read_bytes())['params']) for path in a.models)
    need_exit_support=any(M.uses_exit_support(pickle.loads(path.read_bytes())['params']) for path in a.models)
    rows,manifest=R.load(a.responses,a.split,path_progress=need_progress,exit_support=need_exit_support)
    response_protocol=json.loads((a.responses/'protocol.json').read_text())
    a.output.mkdir(parents=True);save=lambda n,v:(a.output/n).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
    protocol=dict(cases=manifest,models={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in a.models},
        arrival_sha256=hashlib.sha256(a.arrival.read_bytes()).hexdigest(),draws=a.draws,seed=29151,horizons=[1,5,20],
        intervention_hold_s=response_protocol['hold'],
        response_protocol_sha256=hashlib.sha256((a.responses/'protocol.json').read_bytes()).hexdigest(),
        population_error_decomposition=a.decompose_population,
        selection='all interventions at predeclared clocks, including neutral/harmful',validation_is_blind=False,
        future_input='recorded requests aligned to initial entities only; generated entities receive zero requests',
        formal_acceptance_evaluated=False,
        code_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),*sorted((ROOT/'src/wmrl').glob('*.py'))]})
    save('protocol.json',protocol)
    for name in protocol['code_sha256']:
        dest=a.output/'code_snapshot'/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,dest)
    with np.load(a.arrival) as z:arrival={k:z[k] for k in z.files}
    A.validate_model(arrival)
    import jax,jax.numpy as jnp
    from src.wmrl import rssm_training as T,population_rollout as P
    if not any(d.platform=='gpu' for d in jax.devices()):raise RuntimeError('GPU required')
    ar=jax.tree.map(jnp.asarray,arrival)
    @jax.jit
    def initial(p,mean,scale,prefix,key):
        states,_=T.posterior(p,prefix,mean,scale,key)
        return tuple(v[-1:] for v in states)
    @jax.jit
    def forecast(p,mean,scale,state,b,keys):
        def one(key):
            future=P.rollout(p,ar,state,b,mean,scale,key,start=0,horizon=20,stochastic_dynamics=True)
            fields=[];cohorts=[];start_fields=[];arrival_fields=[]
            for k in (1,5,20):
                row=future[k-1];fields.append(P.field(row['raw'],row['mask']))
                v=jnp.concatenate([row['raw'][...,[15,16]],row['ctrl'][...,None]],-1)
                cohorts.append(M.align_by_vid(v,row['ids'],b['vid'][0],b['mask'][0],jnp))
                if a.decompose_population:
                    start_field,arrival_field=population_partition(row['raw'],row['mask'],row['ids'],b['vid'][0])
                    start_fields.append(start_field);arrival_fields.append(arrival_field)
            result=(jnp.stack(fields),jnp.stack(cohorts),sum(row['overflow'].sum() for row in future))
            return result+(jnp.stack(start_fields),jnp.stack(arrival_fields)) if a.decompose_population else result
        return jax.vmap(one)(keys)
    groups={}
    for row in rows:groups.setdefault((row['metadata']['source'],row['metadata']['time']),[]).append(row)
    report={}
    for model_path in a.models:
        model=pickle.loads(model_path.read_bytes());p=jax.tree.map(jnp.asarray,model['params'])
        mean=jnp.asarray(model['mean']);scale=jnp.asarray(model['scale']);results=[]
        for group,((source,at),cases) in enumerate(sorted(groups.items())):
            path=Path(source);done=json.loads((path.parent/'done.json').read_text())
            records=[json.loads(line) for line in path.read_text().splitlines()];record=next(r for r in records if r['fork_time']==at)
            branches={b['name']:b for b in record['branches']};teacher=next(b for b in record['branches'] if b['option']=='teacher')
            with np.load(Path(done['pair'])/'controlled/runtime/rl_transitions.npz') as z:
                end=int(np.flatnonzero(np.isclose(z['time'],at,rtol=0,atol=1e-5))[0])+1
                counts,_,_=A.observed_counts(z['tokens'][:end],z['mask'][:end],z['vid'][:end])
                rate=A.prefix_rates(counts,.4)[-1]
            row=cases[0];prefix={k.removeprefix('prefix_'):v[:,None] for k,v in row.items() if k.startswith('prefix_')}
            state=initial(p,mean,scale,prefix,jax.random.key(29151+group))
            keys=jax.random.split(jax.random.key(39151+group),a.draws)
            def predict(row,branch_index):
                b=dict(x=prefix['x'][-1:],mask=prefix['mask'][-1:],ctrl=prefix['ctrl'][-1:],lane=prefix['lane'][-1:],
                    vid=np.broadcast_to(prefix['vid'][-1:],(21,*prefix['vid'].shape[1:])),
                    action=row['action'][:,branch_index,None],reward_history=row['reward_history'][None,None],arrival_state=rate[None,None])
                if need_progress:b['progress']=prefix['progress'][-1:]
                parts=[jax.device_get(forecast(p,mean,scale,state,b,keys[i:i+8])) for i in range(0,a.draws,8)]
                return tuple(int(sum(r[i].sum() for r in parts)) if i==2 else np.concatenate([r[i] for r in parts])
                             for i in range(len(parts[0])))
            initial_names=set(teacher['policy_forecast_trace'][0]['ids'])
            def true_field(branch,part=None):
                trace=branch['policy_forecast_trace']
                fields=[]
                for k in (1,5,20):
                    mask=np.asarray(trace[k]['mask'],np.float32)
                    if part is not None:
                        member=np.zeros_like(mask);member[:len(trace[k]['ids'])]=[name in initial_names for name in trace[k]['ids']]
                        mask=mask*(member if part=='start' else 1-member)
                    fields.append(np.asarray(P.field(jnp.asarray(trace[k]['x'])[None],jnp.asarray(mask)[None])))
                return np.stack(fields)
            reference=predict(row,0);base_field=true_field(teacher)
            base_parts=[true_field(teacher,part) for part in ('start','arrivals')] if a.decompose_population else None
            for row in cases:
                values=predict(row,1);truth_field=true_field(branches[row['metadata']['name']])-base_field
                truth_cohort=np.concatenate([row['target_x'][[1,5,20]][...,[15,16]],row['target_ctrl'][[1,5,20],...,None]],-1)
                truth_cohort=(truth_cohort[:,1]-truth_cohort[:,0])[:,None]
                result=dict(**row['metadata'],overflow=reference[2]+values[2])
                objectives=[('population',0,truth_field),('initial_cohort',1,truth_cohort)]
                if a.decompose_population:
                    true_parts=[true_field(branches[row['metadata']['name']],part)-base
                                for part,base in zip(('start','arrivals'),base_parts)]
                    for forecast_values in (reference,values):
                        np.testing.assert_allclose(forecast_values[0],forecast_values[3]+forecast_values[4],atol=1e-5,rtol=1e-6)
                    np.testing.assert_allclose(truth_field,true_parts[0]+true_parts[1],atol=1e-5,rtol=1e-6)
                    objectives.extend([('start_population',3,true_parts[0]),('arrival_population',4,true_parts[1])])
                    errors=[(values[i]-reference[i]).mean(0)-truth for i,truth in zip((3,4),true_parts)]
                    result['population_partition_cross_error']=(2*errors[0]*errors[1]).mean(axis=(1,2)).tolist()
                for name,index,truth in objectives:
                    draws=values[index]-reference[index];prediction=draws.mean(0)
                    live=np.broadcast_to(prefix['mask'][-1:],truth.shape[:-1]) if index==1 else np.ones_like(truth[...,0])
                    axes=tuple(range(1,truth.ndim-1));denom=np.maximum(live.sum(axes),1)
                    result[name]=dict(effect_mse=(((prediction-truth)**2*live[...,None]).sum(axes)/denom[...,None]).tolist(),
                        zero_effect_mse=((truth**2*live[...,None]).sum(axes)/denom[...,None]).tolist(),
                        mc_mean_variance=((draws.var(0,ddof=1)*live[...,None]).sum(axes)/denom[...,None]/a.draws).tolist())
                results.append(result)
            save(f'cases_{len(report)}.json',results)
            print(json.dumps(dict(model=str(model_path),group=group+1,total_groups=len(groups),cases=len(results))),flush=True)
        names=('population','initial_cohort','start_population','arrival_population') if a.decompose_population else ('population','initial_cohort')
        aggregate={name:{metric:np.mean([r[name][metric] for r in results],axis=0).tolist()
                        for metric in ('effect_mse','zero_effect_mse','mc_mean_variance')} for name in names}
        if a.decompose_population:
            cross=np.mean([r['population_partition_cross_error'] for r in results],axis=0)
            combined=np.asarray(aggregate['start_population']['effect_mse'])+aggregate['arrival_population']['effect_mse']+cross
            np.testing.assert_allclose(combined,aggregate['population']['effect_mse'],atol=1e-8,rtol=1e-5)
            aggregate['population_partition_cross_error']=cross.tolist()
        report[str(model_path)]=dict(cases=len(results),results=aggregate,overflow=sum(r['overflow'] for r in results))
        save('response_report.json',dict(models=report,formal_acceptance_evaluated=False))


if __name__=='__main__':main()
