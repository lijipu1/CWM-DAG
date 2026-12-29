#!/usr/bin/env python3
"""Audit hard departure predictions on the unchanged, unweighted validation pool."""
from pathlib import Path
import argparse,json,pickle,sys,os
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE','false')
import numpy as np
from src.wmrl import sequence_data as D,rssm as M


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data',type=Path,nargs='+',required=True)
    ap.add_argument('--models',type=Path,nargs='+',required=True)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--val-seeds',type=int,nargs='+',default=[1061,1062,1063,1064])
    ap.add_argument('--validation-batches',type=int,default=32)
    ap.add_argument('--history',type=int,help='Override preceding context; otherwise use each frozen model protocol')
    args=ap.parse_args()
    if args.output.exists():raise FileExistsError('Preserve existing audit')
    import jax
    import jax.numpy as jnp
    from src.wmrl import rssm_training as T
    val=D.load(args.data,seeds=set(args.val_seeds),interval_s=.4)
    @jax.jit
    def evaluate(p,b,key,mean,scale,modulator):
        states,_=T.posterior(p,b,mean,scale,key)
        token,logit=M.token_rewards(p,states,b['action'],jnp,raw=b['x'],mask=b['mask'],ctrl=b['ctrl'],lane=b['lane'],modulator=modulator)
        m=b['mask']*(jnp.arange(32)>=4)[:,None,None]
        live=b['survival'];pred=(logit>=0).astype(jnp.float32)
        measured=b['has']*m
        types=jnp.stack([jnp.clip(b['x'][...,12]+b['x'][...,13],0,1)]*2+[b['x'][...,14]],-1)
        weights=measured[...,None]*types
        event_weights=weights*(1-live)[...,None]
        target=b['token_reward']/jnp.asarray(D.TOKEN_REWARD_SCALE)
        errors=(token-target)**2;zero=target**2
        reduce=lambda x:jnp.sum(x,axis=(0,1,2))
        reward=jnp.stack([reduce(weights),reduce(errors*weights),reduce(zero*weights),
                          reduce(event_weights),reduce(errors*event_weights),reduce(zero*event_weights)])
        return jnp.stack([m.sum(),(m*live).sum(),(m*(1-live)).sum(),
            (m*live*(1-pred)).sum(),(m*(1-live)*pred).sum(),(m*T.bce(logit,live)).sum()]),reward
    result=[]
    for path in args.models:
        with path.open('rb') as f:model=pickle.load(f)
        if model['policy_kind'] not in (M.POLICY_KIND,'entity_graph_residual_rssm_v3'):raise ValueError('Use the versioned evaluator for other architectures')
        history=args.history if args.history is not None else model.get('protocol',{}).get('preceding_history',0)
        rng=np.random.default_rng(19021)
        batches=[D.sample(val,rng,8,32,history_length=history) for _ in range(args.validation_batches)]
        total=np.zeros(6);reward_total=np.zeros((6,3))
        for i,b in enumerate(batches):
            survival,reward=evaluate(model['params'],b,jax.random.key(19021+i),model['mean'],model['scale'],model.get('modulator',M.DEFAULT_LLM_MODULATOR))
            total+=np.asarray(survival);reward_total+=np.asarray(reward)
        n,live,depart,false_depart,missed_depart,bce=map(float,total)
        result.append(dict(model=str(path),preceding_history=history,live_contexts=int(n),true_survivals=int(live),true_departures=int(depart),
            false_departures=int(false_depart),missed_departures=int(missed_depart),
            false_departure_rate=false_depart/max(live,1),departure_recall=1-missed_depart/max(depart,1),
            survival_bce=bce/max(n,1),scope='all observed validation entities after burn-in; no confidence/tail weights',
            normalized_reward_mse={name:dict(contexts=int(row[0]),model=row[1]/max(row[0],1),zero=row[2]/max(row[0],1),
                departure_events=int(row[3]),on_true_departures=row[4]/max(row[3],1),zero_on_true_departures=row[5]/max(row[3],1))
                for name,row in zip(('icv_cooperative','icv_tail','hdv_externality'),reward_total.T)}))
    args.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))


if __name__=='__main__':main()
