#!/usr/bin/env python3
"""Isolate hard versus shared sampled survival in fitting-only action forecasts.

All original graph/latent/action/physics modules remain. Initial posterior and
latent draws are shared across modes/branches. Births are disabled in both to
isolate the initial-cohort population transition; this is not qualification.
"""
from pathlib import Path
import argparse,hashlib,json,os,pickle,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE','false')
import numpy as np
from src.wmrl import action_response as R,rssm as M,causal_features as C


def predictions(p,b,mean,scale,key,initial_key=None,sampled_survival=False,horizon=20):
    import jax,jax.numpy as jnp
    from src.wmrl import rssm_training as T
    prefix={k.removeprefix('prefix_'):v for k,v in b.items() if k.startswith('prefix_')}
    states,_=T.posterior(p,prefix,mean,scale,jax.random.fold_in(key if initial_key is None else initial_key,9311))
    duplicate=lambda v:jnp.stack([v,v])
    state=tuple(duplicate(v[-1]) for v in states);raw=duplicate(prefix['x'][-1])
    mask=duplicate(prefix['mask'][-1]);ctrl=duplicate(prefix['ctrl'][-1]);lane=duplicate(prefix['lane'][-1])
    M.validate_motion_horizon(p,horizon)
    history=duplicate(b['reward_history']);motion_distance=raw[...,15];recorded_clock=jax.lax.stop_gradient(raw[...,27]>0)
    def step(carry,inputs):
        state,raw,mask,ctrl,history,motion_distance,recorded_clock=carry;t,action=inputs
        h,mu,std=M.prior(p,state,action,jnp,raw=raw,mask=mask,ctrl=ctrl,lane=lane)
        _,logit=M.token_rewards(p,state,action,jnp,raw=raw,mask=mask,ctrl=ctrl,lane=lane,history=history)
        state=(h,mu+std*jax.random.normal(jax.random.fold_in(key,t),mu.shape[1:])[None])
        raw,_,_,cl,motion_distance=T.predicted_frame(p,state,raw,mask,mean,scale,.4,action=action,
            motion_distance=motion_distance,return_motion_distance=True,recorded_clock=recorded_clock)
        pre_raw=raw
        if sampled_survival:
            uniform=jax.random.uniform(jax.random.fold_in(key,t+5000),mask.shape[1:])[None]
            alive=(uniform<jax.nn.sigmoid(logit)).astype(mask.dtype)
        else:alive=T.predicted_presence(logit)
        mask=mask*alive;ctrl=T.predicted_control(raw,mask,cl)
        raw=raw*mask[...,None];state=tuple(v*mask[...,None] for v in state)
        motion_distance=motion_distance*mask;recorded_clock=recorded_clock&(mask>0)
        history=C.advance(history,raw,mask,ctrl,.4,jnp)
        return (state,raw,mask,ctrl,history,motion_distance,recorded_clock),dict(raw=raw,pre_raw=pre_raw,mask=mask,ctrl=ctrl)
    return jax.lax.scan(step,(state,raw,mask,ctrl,history,motion_distance,recorded_clock),(jnp.arange(horizon),b['action'][:horizon]))[1]


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model',type=Path,required=True);ap.add_argument('--responses',type=Path,nargs='+',required=True)
    ap.add_argument('--output',type=Path,required=True);ap.add_argument('--draws',type=int,default=8);a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    data=a.model.read_bytes();model=pickle.loads(data);held={1006,1012,1018,1024,1054,1060}
    domains={};manifests={}
    for root in a.responses:
        rows,manifests[str(root)]=R.load(root,'train');domains[str(root)]=[r for r in rows if r['metadata']['seed'] not in held]
    import jax,jax.numpy as jnp
    p=jax.tree.map(jnp.asarray,model['params']);mean=jnp.asarray(model['mean']);scale=jnp.asarray(model['scale'])
    compiled={mode:jax.jit(lambda b,key,initial_key,mode=mode:predictions(p,b,mean,scale,key,initial_key,mode=='sampled')) for mode in ('hard','sampled')}
    report=dict(model_sha256=hashlib.sha256(data).hexdigest(),scope='complete fitting pool only; shared posterior/latent draws; no births in either mode; no optimization or qualification',
        draws=a.draws,manifests=manifests,results={},source_sha256={str(q.relative_to(ROOT)):hashlib.sha256(q.read_bytes()).hexdigest() for q in [Path(__file__),*sorted((ROOT/'src/wmrl').glob('*.py'))]})
    for domain,rows in domains.items():
        totals={mode:{name:np.zeros((3,4),np.float64) for name in ('error','zero','mean_variance','contexts')} for mode in compiled}
        for i in range(0,len(rows),4):
            b=R.sample(rows,np.arange(i,min(i+4,len(rows))));at=np.array([1,5,20])
            target=np.concatenate([b['target_x'][at][...,[15,16]],b['target_ctrl'][at,...,None],b['target_alive'][at,...,None]],-1)
            truth=target[:,1]-target[:,0];valid=b['prefix_mask'][-1][None,...,None]
            for mode,fn in compiled.items():
                draws=[]
                for d in range(a.draws):
                    out=jax.device_get(fn(b,jax.random.key(29511+i+10000*d),jax.random.key(19511+i)))
                    values=np.concatenate([out['raw'][at-1][...,[15,16]],out['ctrl'][at-1,...,None],out['mask'][at-1,...,None]],-1)
                    draws.append(values[:,1]-values[:,0])
                draws=np.stack(draws);error=(draws.mean(0)-truth)**2
                totals[mode]['error']+=(error*valid).sum((1,2));totals[mode]['zero']+=(truth**2*valid).sum((1,2))
                totals[mode]['mean_variance']+=(draws.var(0,ddof=1)/a.draws*valid).sum((1,2))
                totals[mode]['contexts']+=np.broadcast_to(valid,truth.shape).sum((1,2))
        result={mode:{name:(v/np.maximum(values['contexts'],1)).tolist() for name,v in values.items() if name!='contexts'} for mode,values in totals.items()}
        report['results'][domain]=result;a.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        print(json.dumps(dict(domain=domain,cases=len(rows),results=result)),flush=True)
    if any(hashlib.sha256((ROOT/n).read_bytes()).hexdigest()!=h for n,h in report['source_sha256'].items()):raise ValueError('Source changed')


if __name__=='__main__':main()
