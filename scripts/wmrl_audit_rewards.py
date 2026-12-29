#!/usr/bin/env python3
"""Unweighted reward/survival audit on independent fixed validation windows.

This is validation (already used for model development), never a blind test.
Bootstrap resamples whole seeds; zero-reward frames and departing vehicles stay.
"""
from pathlib import Path
import argparse,sys,json,pickle,hashlib,os,shutil
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE','false')
import numpy as np
from src.wmrl import sequence_data as D,rssm as M,causal_rewards as C


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data',type=Path,nargs='+',required=True)
    ap.add_argument('--models',type=Path,nargs='+',required=True)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--batches',type=int,default=1024)
    ap.add_argument('--sampling-seed',type=int,default=29021)
    a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    a.output.mkdir(parents=True)
    code_hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in [Path(__file__),*sorted((ROOT/'src/wmrl').glob('*.py'))]}
    for name in code_hashes:
        dest=a.output/'code_snapshot'/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,dest)
    import jax,jax.numpy as jnp
    from src.wmrl import rssm_training as T
    need_exit_support=any(M.uses_exit_support(pickle.loads(path.read_bytes())['params']) for path in a.models)
    val=D.load(a.data,seeds=set(range(1061,1073)),interval_s=.4,exit_support=need_exit_support)
    if {e['seed'] for e in val}!=set(range(1061,1073)):raise ValueError('Full validation seed coverage required')
    def save(name,obj):(a.output/name).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
    protocol=dict(validation_seeds=list(range(1061,1073)),batches=a.batches,sampling_seed=a.sampling_seed,
        data_sources=[str(p.resolve()) for p in a.data],episodes=len(val),
        episodes_per_seed={str(seed):sum(e['seed']==seed for e in val) for seed in range(1061,1073)},
        scope='unweighted measured validation population; independent windows but NOT blind scenes',
        model_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in a.models},
        code_sha256=code_hashes)
    save('protocol.json',protocol)
    @jax.jit
    def evaluate(p,b,key,mean,scale,modulator):
        states,_=T.posterior(p,b,mean,scale,key)
        pred,logit=M.token_rewards(p,states,b['action'],jnp,raw=b['x'],mask=b['mask'],ctrl=b['ctrl'],lane=b['lane'],modulator=modulator,history=b.get('reward_history'),progress=b.get('progress'))
        measured=b['has']*b['mask']*(jnp.arange(32)>=4)[:,None,None]
        target=b['token_reward']/jnp.asarray(D.TOKEN_REWARD_SCALE)
        icv=jnp.clip(b['x'][...,12]+b['x'][...,13],0,1)
        role=jnp.stack([icv,icv,b['x'][...,14]],-1)*measured[...,None]
        term=(1-b['survival'])[...,None]
        error=(pred-target)**2*role;zero=target**2*role
        # Retain seed grouping without allowing it into the network inputs.
        per_seed=[]
        for seed in range(1061,1073):
            m=(b['scene'][...,2]==seed)[...,None,None]
            reduce=lambda x:jnp.sum(x*m,(0,1,2))
            per_seed.append(jnp.stack([reduce(role),reduce(error),reduce(zero),reduce(role*term),reduce(error*term),reduce(zero*term)]))
        alive=b['survival'];hard=(logit>=0).astype(jnp.float32)
        population=b['mask']*(jnp.arange(32)>=4)[:,None,None]
        pop=jnp.stack([population.sum(),(population*alive).sum(),(population*(1-alive)).sum(),
            (population*alive*(1-hard)).sum(),(population*(1-alive)*hard).sum(),(population*T.bce(logit,alive)).sum()])
        return jnp.stack(per_seed),pop
    results=[]
    for path in a.models:
        with path.open('rb') as f:model=pickle.load(f)
        if model['policy_kind'] not in ('entity_graph_residual_rssm_v3',M.POLICY_KIND,*C.KINDS):raise ValueError('Unsupported model schema')
        history=model.get('protocol',{}).get('preceding_history',32)
        rng=np.random.default_rng(a.sampling_seed);totals=np.zeros((12,6,3));pop=np.zeros(6)
        for i in range(a.batches):
            b=D.sample(val,rng,8,32,history_length=history,include_scene=True,causal_history=C.history_mode(model['params']) if 'causal_mean' in model['params'] else False,arrival_context=M.uses_lane_geometry(model['params']),path_progress=M.uses_path_progress(model['params']))
            values,population=evaluate(model['params'],b,jax.random.key(a.sampling_seed+i),model['mean'],model['scale'],model['modulator'])
            totals+=np.asarray(values);pop+=np.asarray(population)
            if (i+1)%256==0:print(json.dumps(dict(model=str(path),batches=i+1)),flush=True)
        c,e,z,nt,et,zt=totals.sum(0)
        rng=np.random.default_rng(61115);ix=rng.integers(12,size=(4000,12))
        ratio=totals[ix,1].sum(1)/np.maximum(totals[ix,2].sum(1),1e-12)
        ci=np.quantile(ratio,[.025,.975],axis=0).T
        roles={name:dict(contexts=int(c[k]),mse=e[k]/max(c[k],1),zero=z[k]/max(c[k],1),ratio=e[k]/max(z[k],1e-12),bootstrap95_ratio=ci[k].tolist(),
            terminal_events=int(nt[k]),terminal_mse=et[k]/max(nt[k],1),terminal_zero=zt[k]/max(nt[k],1),nonterminal_error_fraction=(e[k]-et[k])/max(e[k],1e-12))
            for k,name in enumerate(('icv_cooperative','icv_tail','hdv_externality'))}
        result=dict(model=str(path),roles=roles,per_seed_sums=totals.tolist(),
            reward_gate=all(r['ratio']<=.9 and r['bootstrap95_ratio'][1]<1 for r in roles.values()),
            survival=dict(contexts=int(pop[0]),true_survivals=int(pop[1]),true_departures=int(pop[2]),false_departures=int(pop[3]),missed_departures=int(pop[4]),bce=pop[5]/max(pop[0],1)),
            actor_trained=False,formal_acceptance_evaluated=False)
        results.append(result);save('reward_audit.json',results)
        print(json.dumps({k:v for k,v in result.items() if k!='per_seed_sums'}),flush=True)
    if any(hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=digest for name,digest in code_hashes.items()):
        raise ValueError('Reward audit source changed while running; qualification is invalid')


if __name__=='__main__':main()
