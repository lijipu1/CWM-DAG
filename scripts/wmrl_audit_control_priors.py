#!/usr/bin/env python3
"""Entity-aligned prior control calibration on fixed old/new development windows."""
from pathlib import Path
import argparse,hashlib,json,os,pickle,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE','false')
import numpy as np
from src.wmrl import sequence_data as D


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--old-data',type=Path,required=True);ap.add_argument('--new-data',type=Path,required=True)
    ap.add_argument('--models',type=Path,nargs='+',required=True);ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    a.output.mkdir(parents=True);save=lambda n,v:(a.output/n).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
    save('protocol.json',dict(models={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in a.models},
        windows=96,batch=8,sequence=32,preceding_history=32,seed=19021,prior_draws=8,
        population='current ICVs observed at the next decision, ID-aligned, burnin4; departures supervised separately',
        roles='all, stable, controlled-to-uncontrolled, uncontrolled-to-controlled',validation_is_blind=False,
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),ROOT/'src/wmrl/rssm_training.py',ROOT/'src/wmrl/rssm.py']}))
    import jax,jax.numpy as jnp
    from src.wmrl import rssm_training as T
    if not any(d.platform=='gpu' for d in jax.devices()):raise RuntimeError('GPU required')
    @jax.jit
    def predict(p,mean,scale,b,key):
        states,_=T.posterior(p,b,mean,scale,key)
        mean_logit,target,valid=T.prior_control_predictions(p,states,b)
        keys=jax.random.split(jax.random.fold_in(key,4931),8)
        samples=jax.vmap(lambda k:T.prior_control_predictions(p,states,b,k)[0])(keys)
        return target,valid,jax.nn.sigmoid(mean_logit),jax.nn.sigmoid(samples).mean(0),(samples>=0).mean(0)
    report={}
    for domain,path,count in [('old',a.old_data,576),('new',a.new_data,288)]:
        episodes=D.load([path],seeds=set(range(1061,1073)),interval_s=.4)
        if len(episodes)!=count:raise ValueError('Incomplete domain')
        result={}
        for model_path in a.models:
            model=pickle.loads(model_path.read_bytes());p=jax.tree.map(jnp.asarray,model['params'])
            rng=np.random.default_rng(19021);rows=[]
            for i in range(96):
                b=D.sample(episodes,rng,8,32,history_length=32,include_scene=True)
                target,valid,mean,prob,hard=jax.device_get(predict(p,model['mean'],model['scale'],b,jax.random.key(19021+i)))
                valid[:4]=0;keep=valid>0;previous=b['ctrl'][:-1]
                rows.append(dict(target=target[keep],previous=previous[keep],mean=mean[keep],prob=prob[keep],hard=hard[keep],
                    seed=np.broadcast_to(b['scene'][:-1,...,2,None],keep.shape)[keep]))
            data={k:np.concatenate([r[k] for r in rows]) for k in rows[0]};target=data['target'];previous=data['previous']
            groups=dict(all=np.ones(len(target),bool),stable=target==previous,
                controlled_to_uncontrolled=(previous>.5)&(target<.5),uncontrolled_to_controlled=(previous<.5)&(target>.5))
            result[str(model_path)]={}
            for name,keep in groups.items():
                metric=dict(contexts=int(keep.sum()),persistence_brier=float(np.mean((previous[keep]-target[keep])**2)) if keep.any() else None)
                for pred in ('mean','prob','hard'):
                    metric[pred+'_brier']=float(np.mean((data[pred][keep]-target[keep])**2)) if keep.any() else None
                result[str(model_path)][name]=metric
            print(json.dumps(dict(domain=domain,model=str(model_path),metrics=result[str(model_path)])),flush=True)
        report[domain]=result;save('control_report.json',report)
        del episodes


if __name__=='__main__':main()
