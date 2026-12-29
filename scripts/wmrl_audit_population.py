#!/usr/bin/env python3
"""Full-scene distribution forecast audit, with every future vehicle retained.

Anonymous generated entities cannot be claimed to match true vehicle identities.
Scores compare movement/type/spatial count and speed-sum fields; initial-cohort
conditional feature MSE is a distinct diagnostic. No formal Actor acceptance.
"""
from pathlib import Path
import argparse,pickle,json,hashlib,sys,os,shutil
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE','false')
import numpy as np
from src.wmrl import sequence_data as D,causal_rewards as C,arrivals as A


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data',type=Path,nargs='+',required=True);ap.add_argument('--model',type=Path,required=True)
    ap.add_argument('--arrival',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--batches',type=int,default=96);ap.add_argument('--draws',type=int,default=8)
    ap.add_argument('--draws-per-chunk',type=int,default=8)
    ap.add_argument('--stochastic-dynamics',action='store_true',help='Match Actor latent and Bernoulli survival sampling; also average the no-arrival comparator')
    a=ap.parse_args()
    if a.draws<2 or a.draws%a.draws_per_chunk:ap.error('Use >=2 draws in complete fixed-size chunks')
    if a.output.exists():raise FileExistsError(a.output)
    a.output.mkdir(parents=True)
    save=lambda name,value:(a.output/name).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    with a.model.open('rb') as f:model=pickle.load(f)
    with np.load(a.arrival) as z:arrival={k:z[k] for k in z.files}
    A.validate_model(arrival)
    protocol=dict(batches=a.batches,draws=a.draws,draws_per_chunk=a.draws_per_chunk,seed=19021,horizon_steps=[1,5,20],interval_s=.4,
        population_scope='all future observed entities, including arrivals and unmeasured vehicles',
        metric='mean forecast over fixed stochastic draws; unconditional joint movement/type/distance-bin counts and speed sums',
        comparator='same physical/survival model, no future arrivals; all future targets retained',
        action_condition='recorded actions for starting entities; generated entities receive zero residual requests',
        diagnostic_gate='20-step count/speed field MSE both below fixed-cohort baseline; active-new-count relative bias <=10%; zero overflow',
        validation='all12 already used development seeds; not blind; not formal paired return',
        stochastic_dynamics=a.stochastic_dynamics,
        dynamics='sampled latent and survival, same as Actor imagination' if a.stochastic_dynamics else 'prior mean and thresholded survival',
        actor_trained=False,model_sha256=hashlib.sha256(a.model.read_bytes()).hexdigest(),
        arrival_sha256=hashlib.sha256(a.arrival.read_bytes()).hexdigest(),
        code_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),*sorted((ROOT/'src/wmrl').glob('*.py'))]})
    save('protocol.json',protocol)
    for name in protocol['code_sha256']:
        dest=a.output/'code_snapshot'/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,dest)
    import jax,jax.numpy as jnp
    from src.wmrl import rssm_training as T,population_rollout as P
    if not any(d.platform=='gpu' for d in jax.devices()):raise RuntimeError('GPU required')
    p=jax.tree.map(jnp.asarray,model['params']);arrival=jax.tree.map(jnp.asarray,arrival)
    mean=jnp.asarray(model['mean']);scale=jnp.asarray(model['scale'])
    @jax.jit
    def evaluate(b,key):
        states,_=T.posterior(p,b,mean,scale,key)
        zero=P.rollout(p,arrival,states,b,mean,scale,key,generate=False) if not a.stochastic_dynamics else None
        fixed_baseline=jnp.stack([P.field(zero[k-1]['raw'],zero[k-1]['mask']) for k in (1,5,20)]) if zero is not None else None
        def one(key):
            rows=P.rollout(p,arrival,states,b,mean,scale,key,stochastic_dynamics=a.stochastic_dynamics)
            fields=jnp.stack([P.field(rows[k-1]['raw'],rows[k-1]['mask']) for k in (1,5,20)])
            new=jnp.stack([(rows[k-1]['mask']*(rows[k-1]['ids']>=1_000_000)).sum(-1) for k in (1,5,20)])
            if a.stochastic_dynamics:
                baseline_rows=P.rollout(p,arrival,states,b,mean,scale,key,generate=False,stochastic_dynamics=True)
                baseline=jnp.stack([P.field(baseline_rows[k-1]['raw'],baseline_rows[k-1]['mask']) for k in (1,5,20)])
            else:baseline=fixed_baseline
            return fields,new,sum(row['overflow'].sum() for row in rows),baseline
        keys=jax.random.split(jax.random.fold_in(key,61118),a.draws).reshape((a.draws//a.draws_per_chunk,a.draws_per_chunk))
        initial=(jnp.zeros((3,b['x'].shape[1],144,2)),jnp.zeros((3,b['x'].shape[1],144,2)),
                 jnp.zeros((3,b['x'].shape[1])),jnp.asarray(0,jnp.int32),jnp.zeros((3,b['x'].shape[1],144,2)))
        def chunk(carry,keys):
            samples,news,overflow,base=jax.vmap(one)(keys)
            sums,squares,newsum,overs,basesum=carry
            return (sums+samples.sum(0),squares+(samples**2).sum(0),newsum+news.sum(0),overs+overflow.sum(),basesum+base.sum(0)),None
        (sums,squares,newsum,overflow,basesum),_=jax.lax.scan(chunk,initial,keys)
        truth=jnp.stack([P.field(b['x'][7+k],b['mask'][7+k]) for k in (1,5,20)])
        baseline=basesum/a.draws if a.stochastic_dynamics else fixed_baseline
        pred=sums/a.draws
        mc_variance=jnp.maximum(squares/a.draws-pred**2,0)/(a.draws-1)
        error=jnp.mean((pred-truth)**2,axis=(1,2));constant=jnp.mean((baseline-truth)**2,axis=(1,2))
        predicted_population=pred[...,0].sum((1,2));true_population=truth[...,0].sum((1,2))
        return dict(error=error,baseline=constant,mc_variance=mc_variance.mean((1,2)),new=(newsum/a.draws).sum(-1),overflow=overflow,
                    population=predicted_population,true_population=true_population)
    val=D.load(a.data,seeds=set(range(1061,1073)),interval_s=.4)
    if len(val)!=576:raise ValueError('Complete12-seed validation pool required')
    if any(np.max(e['vid'])>=1_000_000 for e in val):raise ValueError('Virtual ID namespace collision')
    rng=np.random.default_rng(19021);records=[];coverage=[]
    for i in range(a.batches):
        b=D.sample(val,rng,8,32,history_length=32,causal_history=C.history_mode(model['params']),arrival_context=True,path_progress=M.uses_path_progress(model['params']))
        record=jax.device_get(evaluate(b,jax.random.key(19021+i)));records.append(record)
        coverage.append(D.forecast_coverage(b))
        if (i+1)%16==0:print(json.dumps(dict(batches=i+1)),flush=True)
    error=np.mean([r['error'] for r in records],0);baseline=np.mean([r['baseline'] for r in records],0)
    new=np.sum([r['new'] for r in records],0);true_new=np.array([sum(c[str(k)]['new_entities'] for c in coverage) for k in (1,5,20)])
    mc_variance=np.mean([r['mc_variance'] for r in records],0)
    population=np.sum([r['population'] for r in records],0);truth=np.sum([r['true_population'] for r in records],0)
    overflow=int(sum(r['overflow'] for r in records))
    report=dict(horizons={str(k):dict(count_field_mse=float(error[i,0]),speed_sum_field_mse=float(error[i,1]),
        monte_carlo_count_variance=float(mc_variance[i,0]),monte_carlo_speed_variance=float(mc_variance[i,1]),
        fixed_cohort_count_mse=float(baseline[i,0]),fixed_cohort_speed_mse=float(baseline[i,1]),
        generated_active_new=float(new[i]),true_active_new=int(true_new[i]),predicted_population=float(population[i]),true_population=int(truth[i]))
        for i,k in enumerate((1,5,20))},overflow=overflow,
        population_diagnostic_pass=bool(np.all(error[-1]<baseline[-1]) and abs(new[-1]/true_new[-1]-1)<=.1 and overflow==0),
        conditional_feature_mse_not_relabelled=True,actor_trained=False,formal_acceptance_evaluated=False)
    save('population_report.json',report);print(json.dumps(report),flush=True)


if __name__=='__main__':main()
