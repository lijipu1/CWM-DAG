#!/usr/bin/env python3
"""Compare predicted versus real intervention responses on verified Fork traces.

Use the same pre-action state and common model random numbers for teacher and
intervention. Only recorded actions, never future observed states, drive the
forecast. All future vehicles enter the field target; initial-entity kinematic
responses are reported separately. This is a training-seed causal diagnostic.
"""
from pathlib import Path
import argparse,hashlib,json,os,pickle,shutil,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE','false')
import numpy as np
from src.wmrl import rssm as M,causal_features as C,arrivals as A,fork_credit as F


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--traces',type=Path,required=True);ap.add_argument('--model',type=Path,required=True)
    ap.add_argument('--arrival',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--draws',type=int,default=64);a=ap.parse_args()
    if a.draws<8 or a.draws%8:ap.error('Use complete chunks of eight paired draws')
    if a.output.exists():raise FileExistsError(a.output)
    summary=json.loads((a.traces/'completion_summary.json').read_text())
    if len(summary)!=22 or not all(r['accepted'] and r['all_completed'] and r['all_vehicles_accounted'] for r in summary):
        raise ValueError('All22 preselected full continuations must be verified')
    a.output.mkdir(parents=True);model_bytes=a.model.read_bytes();model=pickle.loads(model_bytes)
    with np.load(a.arrival) as z:arrival={k:z[k] for k in z.files}
    A.validate_model(arrival)
    save=lambda n,v:(a.output/n).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
    protocol=dict(model_sha256=hashlib.sha256(model_bytes).hexdigest(),arrival_sha256=hashlib.sha256(a.arrival.read_bytes()).hexdigest(),
        trace_protocol_sha256=hashlib.sha256((a.traces/'protocol.json').read_bytes()).hexdigest(),draws=a.draws,
        seed=9151,horizons=[1,5,20],history=32,clock=.4,validation_is_blind=False,
        scope='all22 preselected training-seed interventions, including losses/neutral; effect error versus zero-effect baseline',
        targets='all-population count/speed fields; initial-cohort distance/speed/control separately',
        future_input='only recorded action requests for initial entities; generated vehicles use zero requests',
        formal_acceptance_evaluated=False,actor_trained=False,
        code_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),*sorted((ROOT/'src/wmrl').glob('*.py'))]})
    save('protocol.json',protocol)
    for name in protocol['code_sha256']:
        dest=a.output/'code_snapshot'/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,dest)
    import jax,jax.numpy as jnp
    from src.wmrl import rssm_training as T,population_rollout as P
    if not any(d.platform=='gpu' for d in jax.devices()):raise RuntimeError('GPU required')
    p=jax.tree.map(jnp.asarray,model['params']);arr=jax.tree.map(jnp.asarray,arrival)
    mean=jnp.asarray(model['mean']);scale=jnp.asarray(model['scale'])
    @jax.jit
    def initial(prefix,key):
        states,_=T.posterior(p,prefix,mean,scale,key)
        return (states[0][-1:],states[1][-1:])
    @jax.jit
    def forecast(states,b,keys):
        def one(key):
            rows=P.rollout(p,arr,states,b,mean,scale,key,start=0,horizon=20,stochastic_dynamics=True)
            fields=[];cohorts=[]
            for k in (1,5,20):
                row=rows[k-1];fields.append(P.field(row['raw'],row['mask']))
                observed=jnp.concatenate([row['raw'][...,[15,16]],row['ctrl'][...,None]],-1)
                cohorts.append(M.align_by_vid(observed,row['ids'],b['vid'][0],b['mask'][0],jnp))
            return jnp.stack(fields),jnp.stack(cohorts),sum(row['overflow'].sum() for row in rows)
        return jax.vmap(one)(keys)
    results=[]
    for group,path in enumerate(sorted(a.traces.glob('*/completion_report.json'))):
        report=json.loads(path.read_text());record=json.loads((path.parent/'forks.jsonl').read_text())
        teachers=[b for b in record['branches'] if b['option']=='teacher']
        if len(teachers)!=2 or teachers[0]['policy_forecast_trace']!=teachers[1]['policy_forecast_trace']:
            raise ValueError('Forecast teacher repetitions differ')
        card=report['source_cases'][0]
        if card['seed'] not in F.TRAIN:raise ValueError('Unexpected held-out/test seed')
        # Recover the exact teacher source from its original case record.
        source_protocol=json.loads((a.traces/'protocol.json').read_text())
        proposal_path=ROOT/'outputs/causal_reward_20261115/fork_expansion_proposal.json'
        if hashlib.sha256(proposal_path.read_bytes()).hexdigest()!=source_protocol['proposal_sha256']:raise ValueError('Wrong source proposal')
        proposal=json.loads(proposal_path.read_text())
        original=[c for c in F.cases(proposal['fork_sources'],interval_s=.4) if c['card']['case_id']==card['case_id']]
        if len(original)!=1:raise ValueError('Missing original intervention')
        done=json.loads((Path(original[0]['source']).parent/'done.json').read_text());runtime=Path(done['pair'])/'controlled/runtime'
        registry=json.loads((runtime/'rl_vehicle_ids.json').read_text());lookup={name:i for i,name in enumerate(registry)}
        lanes=A.canonical_lane_lookup(json.loads((runtime/'rl_contract.json').read_text())['lane_ids'])
        with np.load(runtime/'rl_transitions.npz') as z:
            at=np.flatnonzero(np.isclose(z['time'],record['fork_time'],rtol=0,atol=1e-5))
            if len(at)!=1 or at[0]<32:raise ValueError('Missing pre-action history')
            end=int(at[0])+1;raw=z['tokens'][:end].astype(np.float32);mask=z['mask'][:end];ctrl=z['controllable'][:end]
            ids=z['vid'][:end];lane=z['lane'][:end];actions=z['action'][:end].astype(np.float32)
        # Prefix features/rates see no observation later than the fork.
        features=C.signed_trajectory_prefix_features(raw,mask,ids,ctrl,.4);history=np.zeros((M.N,259),np.float32)
        take=features['frame']==end-1;history[features['slot'][take]]=features['history'][take]
        counts,_,_=A.observed_counts(raw,mask,ids);rate=A.prefix_rates(counts,.4)[-1]
        canonical=np.where(lane>=0,lanes[np.maximum(lane,0)],-1)
        previous=np.concatenate([np.zeros_like(actions[:1]),actions[:-1]])
        prefix={k:v[-33:,None] for k,v in dict(x=raw,mask=mask,ctrl=ctrl,vid=ids,lane=canonical,previous=previous).items()}
        state=initial(prefix,jax.random.key(9151+group));keys=jax.random.split(jax.random.key(19151+group),a.draws)
        def branch_prediction(branch):
            frames=branch['policy_forecast_trace']
            if len(frames)!=21 or not np.allclose(np.diff([f['time'] for f in frames]),.4,atol=1e-5):raise ValueError('Incomplete20-step trace')
            x=np.asarray([f['x'] for f in frames],np.float32);m=np.asarray([f['mask'] for f in frames],np.float32)
            c=np.asarray([f['ctrl'] for f in frames],np.float32);v=np.full(m.shape,-1,np.int32)
            for t,f in enumerate(frames):
                for slot,name in enumerate(f['ids']):v[t,slot]=lookup.setdefault(name,len(lookup))
            if not np.array_equal(x[0],raw[-1]) or not np.array_equal(v[0],ids[-1]):raise ValueError('Fork starting state changed')
            b=dict(x=x[:,None],mask=m[:,None],ctrl=c[:,None],vid=v[:,None],
                action=np.asarray([f['action'] for f in frames],np.float32)[:,None],lane=canonical[-1:,None],
                reward_history=history[None,None],arrival_state=rate[None,None])
            batches=[jax.device_get(forecast(state,b,keys[i:i+8])) for i in range(0,a.draws,8)]
            fields=np.concatenate([r[0] for r in batches]);cohorts=np.concatenate([r[1] for r in batches]);overflow=int(sum(r[2].sum() for r in batches))
            true_fields=np.stack([np.asarray(P.field(jnp.asarray(x[k:k+1]),jnp.asarray(m[k:k+1]))) for k in (1,5,20)])
            true_cohorts=np.stack([M.align_by_vid(np.concatenate([x[k:k+1,...,[15,16]],c[k:k+1,...,None]],-1),v[k:k+1],ids[-1:],mask[-1:],np) for k in (1,5,20)])
            return fields,cohorts,true_fields,true_cohorts,overflow
        reference=branch_prediction(teachers[0])
        for branch in record['branches']:
            if branch['option']=='teacher':continue
            values=branch_prediction(branch);row=dict(case_id=branch['case_id'],flow=card['flow'],seed=card['seed'],option=branch['option'],overflow=reference[-1]+values[-1])
            for name,index in [('population',0),('initial_cohort',1)]:
                draws=values[index]-reference[index];prediction=draws.mean(0);truth=values[index+2]-reference[index+2]
                live=np.ones_like(truth[...,0]) if index==0 else np.broadcast_to(mask[-1:],truth.shape[:-1])
                axes=tuple(range(1,truth.ndim-1));denom=np.maximum(live.sum(axes),1)
                row[name]=dict(effect_mse=(((prediction-truth)**2*live[...,None]).sum(axes)/denom[...,None]).tolist(),
                    zero_effect_mse=((truth**2*live[...,None]).sum(axes)/denom[...,None]).tolist(),
                    mc_mean_variance=((draws.var(0,ddof=1)*live[...,None]).sum(axes)/denom[...,None]/a.draws).tolist())
            results.append(row);save('case_responses.json',results)
            print(json.dumps(dict(case=branch['case_id'],group=group+1,cases=len(results))),flush=True)
    if len(results)!=22:raise ValueError('Missing preselected intervention')
    aggregate={name:{metric:np.mean([r[name][metric] for r in results],axis=0).tolist() for metric in ('effect_mse','zero_effect_mse','mc_mean_variance')} for name in ('population','initial_cohort')}
    save('response_report.json',dict(cases=22,results=aggregate,overflow=sum(r['overflow'] for r in results),formal_acceptance_evaluated=False))


if __name__=='__main__':main()
