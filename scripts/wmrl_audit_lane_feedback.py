#!/usr/bin/env python3
"""Offline attribution only: reveal true future lane labels to a fixed model.

This deliberately noncausal diagnostic is neither a predictor nor admission
evidence. It tests whether frozen lane identities explain conditional motion
errors before considering a learned lane transition. No state/action/model
module is removed, no model is optimized, and no controller uses the result.
"""
from pathlib import Path
import argparse,hashlib,json,os,pickle,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE','false')
import numpy as np
from src.wmrl import action_response as R,rssm as M,arrivals as A,causal_features as C


def attach_lanes(rows):
    cache={};sources={}
    for row in rows:
        path=Path(row['metadata']['source'])
        if path not in cache:cache[path]={r['fork_time']:r for r in map(json.loads,path.read_text().splitlines())}
        record=cache[path][row['metadata']['time']]
        teacher=next(b for b in record['branches'] if b['option']=='teacher')
        intervention=next(b for b in record['branches'] if b['name']==row['metadata']['name'])
        initial=teacher['policy_forecast_trace'][0]['ids'];labels=[]
        for branch in (teacher,intervention):
            retained=record['policy_replays'][branch['name']]
            contract=Path(retained['path'])/'rl_contract.json'
            data=contract.read_bytes();digest=hashlib.sha256(data).hexdigest()
            if digest!=retained['sha256']['rl_contract.json']:raise ValueError('Branch lane registry changed')
            sources[str(contract)]=digest
            lookup=A.canonical_lane_lookup(json.loads(data)['lane_ids'])
            future=np.full((21,M.N),-1,np.int32)
            for t,frame in enumerate(branch['policy_forecast_trace']):
                slots={name:i for i,name in enumerate(frame['ids'])}
                for slot,name in enumerate(initial):
                    if name in slots:future[t,slot]=lookup[frame['lane'][slots[name]]]
            np.testing.assert_array_equal(future[0],row['prefix_lane'][-1])
            labels.append(future)
        row['future_lane_oracle']=np.stack(labels,axis=1)
    return sources


def predictions(p,b,mean,scale,key,initial_key,feedback=False,horizon=20):
    import jax,jax.numpy as jnp
    from src.wmrl import rssm_training as T
    prefix={k.removeprefix('prefix_'):v for k,v in b.items() if k.startswith('prefix_')}
    states,_=T.posterior(p,prefix,mean,scale,jax.random.fold_in(initial_key,9311))
    duplicate=lambda v:jnp.stack([v,v])
    state=tuple(duplicate(v[-1]) for v in states);raw=duplicate(prefix['x'][-1])
    mask=duplicate(prefix['mask'][-1]);ctrl=duplicate(prefix['ctrl'][-1]);lane=duplicate(prefix['lane'][-1])
    M.validate_motion_horizon(p,horizon)
    history=duplicate(b['reward_history']);motion_distance=raw[...,15];recorded_clock=jax.lax.stop_gradient(raw[...,27]>0)
    def step(carry,inputs):
        state,raw,mask,ctrl,lane,history,motion_distance,recorded_clock=carry;t,action,known_lane=inputs
        if feedback:lane=jnp.where(known_lane>=0,known_lane,lane)
        h,mu,std=M.prior(p,state,action,jnp,raw=raw,mask=mask,ctrl=ctrl,lane=lane)
        _,logit=M.token_rewards(p,state,action,jnp,raw=raw,mask=mask,ctrl=ctrl,lane=lane,history=history)
        state=(h,mu+std*jax.random.normal(jax.random.fold_in(key,t),mu.shape[1:])[None])
        raw,_,_,cl,motion_distance=T.predicted_frame(p,state,raw,mask,mean,scale,.4,action=action,
            motion_distance=motion_distance,return_motion_distance=True,recorded_clock=recorded_clock)
        output=raw
        mask=mask*T.predicted_presence(logit);ctrl=T.predicted_control(raw,mask,cl)
        raw=raw*mask[...,None];state=tuple(v*mask[...,None] for v in state)
        motion_distance=motion_distance*mask;recorded_clock=recorded_clock&(mask>0)
        history=C.advance(history,raw,mask,ctrl,.4,jnp)
        return (state,raw,mask,ctrl,lane,history,motion_distance,recorded_clock),output
    return jax.lax.scan(step,(state,raw,mask,ctrl,lane,history,motion_distance,recorded_clock),
        (jnp.arange(horizon),b['action'][:horizon],b['future_lane_oracle'][:horizon]))[1]


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model',type=Path,required=True);ap.add_argument('--responses',type=Path,nargs='+',required=True)
    ap.add_argument('--output',type=Path,required=True);ap.add_argument('--draws',type=int,default=8);a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    data=a.model.read_bytes();model=pickle.loads(data)
    if not M.uses_lane_geometry(model['params']):raise ValueError('Physical lane model required')
    held={1006,1012,1018,1024,1054,1060};domains={};manifests={};registries={}
    for root in a.responses:
        rows,manifests[str(root)]=R.load(root,'train');rows=[r for r in rows if r['metadata']['seed'] not in held]
        registries.update(attach_lanes(rows));domains[str(root)]=rows
    import jax,jax.numpy as jnp
    p=jax.tree.map(jnp.asarray,model['params']);mean=jnp.asarray(model['mean']);scale=jnp.asarray(model['scale'])
    functions={mode:jax.jit(lambda b,key,initial,mode=mode:predictions(p,b,mean,scale,key,initial,mode=='oracle')) for mode in ('frozen','oracle')}
    report=dict(model_sha256=hashlib.sha256(data).hexdigest(),scope='NONCAUSAL offline attribution on full fitting pool; NEVER qualification or deployable prediction',
        horizons=[1,5,20],fields=['distance','speed'],draws=a.draws,manifests=manifests,branch_registry_sha256=registries,results={},
        source_sha256={str(q.relative_to(ROOT)):hashlib.sha256(q.read_bytes()).hexdigest() for q in [Path(__file__),*sorted((ROOT/'src/wmrl').glob('*.py'))]})
    for domain,rows in domains.items():
        totals={mode:{name:np.zeros((3,2)) for name in ('mse','zero','mean_variance','contexts')} for mode in functions}
        for i in range(0,len(rows),4):
            chosen=rows[i:i+4]
            # The ordinary sampler never receives future lane labels.
            batch=R.sample([{k:v for k,v in r.items() if k!='future_lane_oracle'} for r in chosen],np.arange(len(chosen)))
            batch['future_lane_oracle']=np.stack([r['future_lane_oracle'] for r in chosen],axis=2)
            at=np.array([1,5,20]);valid=batch['prefix_mask'][-1][None]*batch['target_alive'][at,0]*batch['target_alive'][at,1]
            truth=(batch['target_x'][at,1]-batch['target_x'][at,0])[...,[15,16]]
            for mode,fn in functions.items():
                draws=[]
                for d in range(a.draws):
                    values=np.asarray(fn(batch,jax.random.key(29511+i+10000*d),jax.random.key(19511+i)))[at-1]
                    draws.append((values[:,1]-values[:,0])[...,[15,16]])
                draws=np.stack(draws)
                for name,value in [('mse',(draws.mean(0)-truth)**2),('zero',truth**2),('mean_variance',draws.var(0,ddof=1)/a.draws)]:
                    totals[mode][name]+=(value*valid[...,None]).sum((1,2))
                totals[mode]['contexts']+=valid.sum((1,2))[:,None]
        result={mode:{name:(v/np.maximum(values['contexts'],1)).tolist() for name,v in values.items() if name!='contexts'} for mode,values in totals.items()}
        report['results'][domain]=dict(cases=len(rows),modes=result);a.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        print(json.dumps(dict(domain=domain,results=result)),flush=True)
    if any(hashlib.sha256((ROOT/n).read_bytes()).hexdigest()!=h for n,h in report['source_sha256'].items()):raise ValueError('Source changed')


if __name__=='__main__':main()
