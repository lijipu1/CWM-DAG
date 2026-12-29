#!/usr/bin/env python3
"""Freeze full-state, full-prefix value replay in disjoint training/dev domains."""
from pathlib import Path
import argparse,gc,hashlib,json,os,pickle,shutil,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE','false')
import numpy as np
from src.wmrl import sequence_data as D,causal_rewards as C


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--new-train',type=Path,required=True);ap.add_argument('--new-validation',type=Path,required=True)
    ap.add_argument('--old-data',type=Path,required=True);ap.add_argument('--model',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    a.output.mkdir(parents=True)
    model_bytes=a.model.read_bytes();model=pickle.loads(model_bytes)
    protocol=dict(model_sha256=hashlib.sha256(model_bytes).hexdigest(),train_seeds=[*range(1001,1025),*range(1049,1061)],
        validation_seeds=list(range(1061,1073)),validation_is_blind=False,model_updates=False,
        new_train=str(a.new_train.resolve()),new_validation=str(a.new_validation.resolve()),old_data=str(a.old_data.resolve()),
        batch=8,window=32,history=32,cache_frame=16,action_interval_s=.4,
        train_batches=512,held_train_batches=128,each_validation_batches=128,
        code_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),*sorted((ROOT/'src/wmrl').glob('*.py'))]})
    (a.output/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    for name in protocol['code_sha256']:
        dest=a.output/'code_snapshot'/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,dest)
    import jax,jax.numpy as jnp
    from src.wmrl import rssm_training as T
    if not any(d.platform=='gpu' for d in jax.devices()):raise RuntimeError('GPU required')
    p=jax.tree.map(jnp.asarray,model['params']);build=T.cache_builder(jnp.asarray(model['mean']),jnp.asarray(model['scale']),model['modulator'])
    for group,path,seeds,expected,jobs in [
        ('new_train',a.new_train,set(protocol['train_seeds']),864,[('new_train',512,81119),('new_held',128,81120)]),
        ('new_validation',a.new_validation,set(protocol['validation_seeds']),288,[('new_validation',128,81121)]),
        ('old_validation',a.old_data,set(protocol['validation_seeds']),576,[('old_validation',128,81121)])]:
        episodes=D.load([path],seeds=seeds,interval_s=.4)
        if len(episodes)!=expected or {e['seed'] for e in episodes}!=seeds:raise ValueError('Incomplete domain '+group)
        print(json.dumps(dict(event='loaded',domain=group,episodes=len(episodes))),flush=True)
        for name,count,seed in jobs:
            rng=np.random.default_rng(seed);rows=[]
            for i in range(count):
                b=D.sample(episodes,rng,8,32,history_length=32,include_scene=True,causal_history=C.history_mode(p),arrival_context=True)
                row=jax.device_get(build(p,b,jax.random.key(seed+i)));row['scene']=b['scene'][16].astype(np.int32);rows.append(row)
                if (i+1)%64==0:print(json.dumps(dict(event='cache',domain=name,batches=i+1,total=count)),flush=True)
            cache={k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
            np.savez_compressed(a.output/(name+'.npz'),**cache)
            del rows,cache
        del episodes;gc.collect()
    print(json.dumps(dict(event='complete')),flush=True)


if __name__=='__main__':main()
