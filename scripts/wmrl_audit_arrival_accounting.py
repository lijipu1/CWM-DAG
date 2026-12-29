#!/usr/bin/env python3
"""Separate counterfactual birth-rate errors from generated-entity departures.

All requested training-pool interventions are retained. Both branches share
initial posterior and random draws. Real future frames are reporting targets.
"""
from pathlib import Path
import argparse,hashlib,json,os,pickle,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE','false')
import numpy as np


def true_arrivals(branch):
    from src.wmrl import arrivals as A
    trace=branch['policy_forecast_trace'];initial=set(trace[0]['ids']);seen=set(initial);born=np.zeros(24);alive=np.zeros(24)
    for frame in trace[1:]:
        raw=np.asarray(frame['x']);names=frame['ids']
        slots=[i for i,n in enumerate(names) if n not in seen]
        np.add.at(born,A.groups(raw[slots]),1);seen.update(names)
    slots=[i for i,n in enumerate(trace[-1]['ids']) if n not in initial]
    np.add.at(alive,A.groups(np.asarray(trace[-1]['x'])[slots]),1)
    return np.stack([born,born-alive,alive])


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--model',type=Path,required=True)
    ap.add_argument('--responses',nargs='+',type=Path,required=True);ap.add_argument('--arrival',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    from src.wmrl import action_response as R,rssm_training as T,population_rollout as P,arrivals as A,rssm as M
    import jax,jax.numpy as jnp
    rows=[];manifests={}
    for root in a.responses:
        cases,manifests[str(root)]=R.load(root,'train')
        for c in cases:c['metadata']['domain']=str(root)
        rows.extend(cases)
    groups={}
    for row in rows:groups.setdefault((row['metadata']['source'],row['metadata']['time']),[]).append(row)
    files=[Path(__file__),*sorted((ROOT/'src/wmrl').glob('*.py'))]
    hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    data=a.model.read_bytes();wm=pickle.loads(data);p=jax.tree.map(jnp.asarray,wm['params']);mean=wm['mean'];scale=wm['scale']
    with np.load(a.arrival) as z:ar={k:jnp.asarray(z[k]) for k in z.files}
    A.validate_model(ar)
    @jax.jit
    def initial(prefix,key):
        states,_=T.posterior(p,prefix,mean,scale,key);return tuple(v[-1:] for v in states)
    @jax.jit
    def forecast(state,b,keys):
        def one(key):
            future=P.rollout(p,ar,state,b,mean,scale,key,start=0,horizon=20,stochastic_dynamics=True)
            births=sum(r['counts'] for r in future);last=future[-1]
            new=last['mask']*(last['ids']>=1_000_000)
            alive=(jax.nn.one_hot(A.groups(last['raw'],jnp),24)*new[...,None]).sum(-2)
            distance=jnp.min(jnp.stack([jnp.min(jnp.where((r['ids']>=1_000_000)&(r['mask']>0),r['raw'][...,15]*100,jnp.inf)) for r in future]))
            return jnp.stack([births,births-alive,alive]),sum(r['overflow'].sum() for r in future),distance
        return jax.vmap(one)(keys)
    report=dict(status='running',scope='All training-pool cases; eight paired draws; birth/departure accounting only, not qualification',
        source_sha256=hashes,model_sha256=hashlib.sha256(data).hexdigest(),arrival_sha256=hashlib.sha256(a.arrival.read_bytes()).hexdigest(),
        manifests=manifests,components=['cumulative_births','cumulative_departures','end_alive'],cases=[],formal_acceptance_evaluated=False)
    save=lambda:a.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    for g,((source,at),cases) in enumerate(sorted(groups.items())):
        record=next(json.loads(line) for line in Path(source).read_text().splitlines() if json.loads(line)['fork_time']==at)
        teacher=next(v for v in record['branches'] if v['option']=='teacher');branches={v['name']:v for v in record['branches']}
        done=json.loads((Path(source).parent/'done.json').read_text());runtime=Path(done['pair'])/'controlled/runtime'
        with np.load(runtime/'rl_transitions.npz') as z:
            end=int(np.flatnonzero(np.isclose(z['time'],at,rtol=0,atol=1e-5))[0])+1
            count,_,_=A.observed_counts(z['tokens'][:end],z['mask'][:end],z['vid'][:end]);rate=A.prefix_rates(count,.4)[-1]
        row=cases[0];prefix={k.removeprefix('prefix_'):v[:,None] for k,v in row.items() if k.startswith('prefix_')}
        state=initial(prefix,jax.random.key(29151+g));keys=jax.random.split(jax.random.key(39151+g),8)
        def predict(row,branch):
            b=dict(x=prefix['x'][-1:],mask=prefix['mask'][-1:],ctrl=prefix['ctrl'][-1:],lane=prefix['lane'][-1:],
                vid=np.broadcast_to(prefix['vid'][-1:],(21,*prefix['vid'].shape[1:])),action=row['action'][:,branch,None],
                reward_history=row['reward_history'][None,None],arrival_state=rate[None,None])
            return jax.device_get(forecast(state,b,keys))
        reference=predict(row,0);truth0=true_arrivals(teacher)
        for row in cases:
            value=predict(row,1);truth=true_arrivals(branches[row['metadata']['name']]);effect=(value[0]-reference[0]).mean(0)[:,0];target=truth-truth0
            np.testing.assert_allclose(effect[0]-effect[1],effect[2],atol=1e-6,rtol=1e-6)
            finite=np.r_[reference[2],value[2]];finite=finite[np.isfinite(finite)]
            report['cases'].append(dict(**row['metadata'],predicted_effect=effect.tolist(),true_effect=target.tolist(),
                effect_mse=((effect-target)**2).mean(-1).tolist(),zero_mse=(target**2).mean(-1).tolist(),
                predicted_departures_per_branch=[float(v[0][:,1].sum(-1).mean()) for v in (reference,value)],
                true_departures_per_branch=[float(truth0[1].sum()),float(truth[1].sum())],
                minimum_predicted_live_new_distance_m=float(finite.min()) if len(finite) else None,
                overflow=int(reference[1].sum()+value[1].sum())))
        print(json.dumps(dict(groups=g+1,total_groups=len(groups),cases=len(report['cases']))),flush=True)
        if (g+1)%12==0:save()
    if any(hashlib.sha256((ROOT/n).read_bytes()).hexdigest()!=h for n,h in hashes.items()):raise ValueError('Source changed')
    report['status']='complete';save()


if __name__=='__main__':main()
