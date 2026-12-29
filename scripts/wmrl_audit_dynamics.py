#!/usr/bin/env python3
"""Attribute outgoing forecast errors without changing the acceptance metric."""
from pathlib import Path
import argparse, hashlib, json, os, pickle, sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE','false')
import numpy as np
from src.wmrl import sequence_data as D, rssm as M, curriculum as U
from src.wmrl.obs import RL_FEATURES


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data',type=Path,nargs='+',required=True)
    ap.add_argument('--model',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--batches',type=int,default=32)
    ap.add_argument('--history',type=int,help='Override context; default is the frozen model protocol')
    args=ap.parse_args()
    if args.output.exists():raise FileExistsError('Preserve existing audit')
    import jax
    import jax.numpy as jnp
    from src.wmrl import rssm_training as T
    with args.model.open('rb') as f:model=pickle.load(f)
    history=args.history if args.history is not None else model.get('protocol',{}).get('preceding_history',0)
    mean=jnp.asarray(model['mean']);scale=jnp.asarray(model['scale'])
    @jax.jit
    def evaluate(p,b,key):
        states,_=T.posterior(p,b,mean,scale,key)
        raw=b['x'][:-1];mask=b['mask'][:-1]
        state=(states[0][:-1],states[1][:-1])
        h,mu,_=M.prior(p,state,b['action'][:-1],jnp,raw=raw,mask=mask,ctrl=b['ctrl'][:-1],lane=b['lane'][:-1])
        pred,xn,_,_=T.predicted_frame(p,(h,mu),raw,mask,mean,scale,.4,action=b['action'][:-1],motion_distance=raw[...,15],recorded_clock=raw[...,27]>0)
        delta,_,_=M.decode(p,(h,mu),jnp,residual=True)
        alive=M.align_by_vid(b['mask'][1:,...,None],b['vid'][1:],b['vid'][:-1],mask,jnp)[...,0]
        target=M.align_by_vid(b['x'][1:],b['vid'][1:],b['vid'][:-1],alive,jnp)
        target_xn=M.normalized(target,alive,mean,scale,jnp)
        act=b['action'][:-1]
        exact_action=jnp.stack([act[...,0],(2.4*jnp.maximum(act[...,1],0)+.8*jnp.minimum(act[...,1],0))/3],-1)
        _,logit=M.token_rewards(p,state,b['action'][:-1],jnp,raw=b['x'][:-1],mask=b['mask'][:-1],ctrl=b['ctrl'][:-1],lane=b['lane'][:-1])
        forecast_alive=(logit>=0).astype(jnp.float32)
        m=mask*(jnp.arange(mask.shape[0])>=4)[:,None,None];live=m*alive
        actual=(xn*forecast_alive[...,None]-target_xn)**2
        dynamics=(xn-target_xn)**2
        persistence=(M.normalized(raw,mask,mean,scale,jnp)-target_xn)**2
        reduce=lambda x:jnp.sum(x,axis=(0,1,2))
        # These are counterfactual diagnostics only: no oracle mask reaches training/control.
        feature=jnp.stack([reduce(actual*live[...,None]),reduce(dynamics*live[...,None]),
                           reduce(persistence*live[...,None])],-1)
        binary=jnp.array([12,18,21,22,23,24,26])
        unclipped=raw[...,binary]+delta[...,binary]*scale[binary]
        changed=(abs(target[...,binary]-raw[...,binary])>.5)*live[...,None]
        blocked=((unclipped<0)|(unclipped>1))*changed
        slow=jnp.array([20,25])
        unreachable=jnp.maximum(abs(target[...,slow]-raw[...,slow])-.5*scale[slow],0)/scale[slow]
        stats=jnp.stack([m.sum(),live.sum(),(m*(1-alive)).sum(),(live*(1-forecast_alive)).sum(),
                         (m*(1-alive)*forecast_alive).sum(),jnp.sum(T.bce(logit,alive)*m),
                         jnp.sum(actual*m[...,None])/M.F])
        return dict(stats=stats,feature=feature,changed=reduce(changed),blocked=reduce(blocked),
                    unreachable=reduce(unreachable**2*live[...,None]),
                    action_max_error=jnp.max(abs(exact_action-target[...,28:30])*live[...,None]))
    results={}
    for split,seeds in [('train',set(range(1001,1009))),('validation',set(range(1061,1065)))]:
        pool=U.stage1_pool(D.load(args.data,seeds=seeds,flows=[800,1000],penetrations=[.6,.8,1.],interval_s=.4))
        rng=np.random.default_rng(19021);total=None
        for i in range(args.batches):
            row=jax.tree.map(np.asarray,evaluate(model['params'],D.sample(pool,rng,8,32,history_length=history),jax.random.key(19021+i)))
            total=row if total is None else {k:(np.maximum(total[k],row[k]) if k=='action_max_error' else total[k]+row[k]) for k in row}
        n,live,depart,fp,fn,bce,full=map(float,total['stats'])
        results[split]=dict(contexts=int(n),survivals=int(live),departures=int(depart),
            false_departures=int(fp),missed_departures=int(fn),survival_bce=bce/n,full_cohort_mse=full/n,
            action_max_error=float(total['action_max_error']),
            feature_mse={name:dict(zip(('actual','diagnostic_forced_alive','persistence'),map(float,row/live)))
                         for name,row in zip(RL_FEATURES,total['feature'])},
            binary_projection_outside_on_changed_state={RL_FEATURES[idx]:dict(changed=int(count),outside=int(blocked))
                for idx,count,blocked in zip([12,18,21,22,23,24,26],total['changed'],total['blocked'])},
            legacy_half_std_bound_floor_mse={RL_FEATURES[idx]:float(x/live) for idx,x in zip([20,25],total['unreachable'])})
    out=dict(model=str(args.model),model_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(),preceding_history=history,
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in [Path(__file__),ROOT/'src/wmrl/rssm.py',ROOT/'src/wmrl/rssm_training.py']},
        scope='All outgoing current entities after burn-in; Stage-1 pool; no performance filtering',results=results)
    args.output.write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({k:{x:v for x,v in r.items() if x!='feature_mse'} for k,r in results.items()}))


if __name__=='__main__':main()
