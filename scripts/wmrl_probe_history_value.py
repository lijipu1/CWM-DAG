#!/usr/bin/env python3
"""Matched complete-Critic experiment: with versus without observable history.

Both start from the same fitted Critic, receive identical old/new training rows
and optimizer settings, and retain every original graph/latent value module.
No Actor is trained or promoted by this experiment.
"""
from pathlib import Path
import argparse,hashlib,json,os,pickle,shutil,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE','false')
import numpy as np
from src.wmrl import rssm as M,history_policy as HP


def load(path):
    with np.load(path) as z:return {k:z[k] for k in z.files}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--old-cache',type=Path,required=True);ap.add_argument('--new-cache',type=Path,required=True)
    ap.add_argument('--model',type=Path,required=True);ap.add_argument('--critic',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True);ap.add_argument('--steps',type=int,default=5000)
    ap.add_argument('--select-held',action='store_true',help='Also retain lowest worst-role error on the two training-pool held caches; dev errors never select')
    a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    a.output.mkdir(parents=True);model_bytes=a.model.read_bytes();model=pickle.loads(model_bytes)
    sha=hashlib.sha256(model_bytes).hexdigest()
    for directory in (a.old_cache,a.new_cache):
        if json.loads((directory/'protocol.json').read_text())['model_sha256']!=sha:raise ValueError('Cache model mismatch')
    files={'old_train':a.old_cache/'train_cache.npz','old_held':a.old_cache/'held_cache.npz'}
    files.update({name:a.new_cache/(name+'.npz') for name in ('new_train','new_held','old_validation','new_validation')})
    data={name:load(path) for name,path in files.items()}
    protocol=dict(model_sha256=sha,critic_sha256=hashlib.sha256(a.critic.read_bytes()).hexdigest(),seed=81125,steps=a.steps,
        mixture='uniform original episodes: old exploration probability2/3, new policy1/3',
        selection='two training-pool held caches: minimize worst of six role/domain ratios; includes step0; dev never selects' if a.select_held else 'fixed final step; all four held domains reported; validation never trains',
        actor_trained=False,formal_acceptance_evaluated=False,
        cache_sha256={name:hashlib.sha256(path.read_bytes()).hexdigest() for name,path in files.items()},
        code_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),*sorted((ROOT/'src/wmrl').glob('*.py'))]})
    (a.output/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    for name in protocol['code_sha256']:
        dest=a.output/'code_snapshot'/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,dest)
    import jax,jax.numpy as jnp
    from src.wmrl import rssm_training as T
    if not any(d.platform=='gpu' for d in jax.devices()):raise RuntimeError('GPU required')
    p=jax.tree.map(jnp.asarray,model['params']);old=load(a.critic)
    if M.uses_lane_geometry(old)!=M.uses_lane_geometry(p):raise ValueError('Critic/model graph schema mismatch')
    extra=M.init_critic(81125,history_dim=p['causal_mean'].shape[-1]-90,lane_geometry=M.uses_lane_geometry(p),noncooperative_obstacles=M.uses_noncooperative_obstacles(p))
    extended={k:old[k].copy() if k in old else v for k,v in extra.items()}
    values={'original':jax.tree.map(jnp.asarray,old),'history':jax.tree.map(jnp.asarray,extended)}
    optimizer,warmup,_=T.actor_critic_updaters(p,mean=jnp.asarray(model['mean']),scale=jnp.asarray(model['scale']),modulator=model['modulator'],interval_s=.4)
    states={name:optimizer.init(v) for name,v in values.items()};rng=np.random.default_rng(81125)
    @jax.jit
    def predict(v,b):
        return M.critic_per_token(v,(b['h'],b['z']),b['raw'],b['mask'],b['ctrl'],jnp,model['modulator'],b['lane'],HP.normalize(p,b['reward_history'],jnp))
    def audit(v):
        result={}
        for name,d in data.items():
            if name.endswith('train'):continue
            pred=np.concatenate([np.asarray(predict(v,{k:x[i:i+32] for k,x in d.items() if k!='scene'})) for i in range(0,len(d['h']),32)])
            icv=np.clip(d['raw'][...,12]+d['raw'][...,13],0,1);roles=np.stack([icv,icv,d['raw'][...,14]],-1)*d['has'][...,None]
            squared=((pred-d['returns'])**2*roles).sum((0,1),dtype=np.float64);zero=(d['returns']**2*roles).sum((0,1),dtype=np.float64)
            result[name]=dict(ratios=(squared/zero).tolist(),role_contexts=roles.sum((0,1)).tolist())
            if name.endswith('validation'):
                seeds=d['scene'][:,2];unique=np.unique(seeds)
                if set(unique)!=set(range(1061,1073)):raise ValueError('Missing development seed in value cache')
                se=np.stack([(((pred-d['returns'])**2*roles)[seeds==seed]).sum((0,1),dtype=np.float64) for seed in unique])
                sz=np.stack([((d['returns']**2*roles)[seeds==seed]).sum((0,1),dtype=np.float64) for seed in unique])
                ix=np.random.default_rng(81125).integers(len(unique),size=(4000,len(unique)))
                result[name]['bootstrap95_ratio']=np.quantile(se[ix].sum(1)/sz[ix].sum(1),[.025,.975],axis=0).T.tolist()
        return result
    best={name:float('inf') for name in values};chosen={}
    def record(step):
        row=dict(step=step,models={name:audit(v) for name,v in values.items()});print(json.dumps(row),flush=True)
        with (a.output/'fit.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        (a.output/'value_report.json').write_text(json.dumps(row,indent=2)+'\n')
        if a.select_held:
            for name,reports in row['models'].items():
                score=max(max(reports[domain]['ratios']) for domain in ('old_held','new_held'))
                if score<best[name]:
                    best[name]=score;chosen[name]=dict(step=step,held_selection_score=score,reports=reports)
                    np.savez(a.output/(name+'_selected.npz'),**jax.device_get(values[name]))
            (a.output/'selection.json').write_text(json.dumps(chosen,indent=2)+'\n')
    record(0)
    for step in range(1,a.steps+1):
        # Sample the same complete rows for both architectures.
        domain=rng.random(16)<2/3;indices={name:rng.integers(len(data[name]['h']),size=16) for name in ('old_train','new_train')}
        batch={k:np.stack([data['old_train' if domain[i] else 'new_train'][k][indices['old_train' if domain[i] else 'new_train'][i]]
                          for i in range(16)]) for k in data['old_train']}
        for name in values:
            values[name],states[name],loss=warmup(values[name],states[name],batch)
            if not np.isfinite(float(loss)):raise ValueError('Nonfinite value fit')
        if step%1000==0 or step==a.steps:
            record(step)
            for name,v in values.items():np.savez(a.output/(name+'_critic.npz'),**jax.device_get(v))


if __name__=='__main__':main()
