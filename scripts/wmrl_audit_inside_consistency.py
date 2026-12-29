#!/usr/bin/env python3
"""Check learned interior flags against distance and one-step reachability."""
from pathlib import Path
import argparse,hashlib,json,os,pickle,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE','false')
import numpy as np


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model',type=Path,required=True);ap.add_argument('--responses',type=Path,nargs='+',required=True)
    ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    import jax,jax.numpy as jnp
    from src.wmrl import action_response as R
    sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),*sorted((ROOT/'src/wmrl').glob('*.py'))]}
    data=a.model.read_bytes();model=pickle.loads(data);p=jax.tree.map(jnp.asarray,model['params'])
    held={1006,1012,1018,1024,1054,1060};reports={}
    @jax.jit
    def predict(b,key):return R.response_predictions(p,b,model['mean'],model['scale'],key,20,False,False,True)['raw']
    for path in a.responses:
        rows,manifest=R.load(path,'train');rows=[r for r in rows if r['metadata']['seed'] in held]
        total=np.zeros(7,np.int64);by_horizon=np.zeros((20,7),np.int64)
        for i in range(0,len(rows),4):
            b=R.sample(rows,np.arange(i,min(i+4,len(rows))))
            raw=np.asarray(predict(b,jax.random.key(19511+i)))
            previous=np.concatenate([np.stack([b['prefix_x'][-1],b['prefix_x'][-1]])[None],raw[:-1]],axis=0)
            live=b['prefix_mask'][-1][None,None]*b['target_alive'][1:21]
            truth=b['target_x'][1:21];inside=raw[...,18]>.5
            reachable=previous[...,15]*100 <= np.minimum(previous[...,16]*14+3*.4,16.8)*.4+1e-5
            masks=[live>0,(live>0)&inside,(live>0)&inside&(raw[...,15]>1e-5),
                   (live>0)&inside&~reachable,(live>0)&(truth[...,18]>.5)&(truth[...,15]>1e-5),
                   (live>0)&inside&(truth[...,18]<.5),(live>0)&~inside&(truth[...,18]>.5)]
            values=np.stack([m.sum((1,2,3)) for m in masks],-1)
            by_horizon+=values;total+=values.sum(0)
        names=['live','predicted_inside','inside_with_positive_distance','inside_unreachable_from_previous',
               'actual_inside_with_positive_distance','false_inside','missed_inside']
        reports[str(path)]=dict(cases=len(rows),manifest=manifest,counts=dict(zip(names,total.tolist())),
                               horizons={str(k):dict(zip(names,by_horizon[k-1].tolist())) for k in (1,5,20)})
        print(json.dumps({str(path):reports[str(path)]['counts']}),flush=True)
    if any(hashlib.sha256((ROOT/n).read_bytes()).hexdigest()!=h for n,h in sources.items()):raise ValueError('Source changed')
    a.output.write_text(json.dumps(dict(model_sha256=hashlib.sha256(data).hexdigest(),code_sha256=sources,
        scope='all held-training interventions, mean priors, no model change or selection',reports=reports),indent=2)+'\n')


if __name__=='__main__':main()
