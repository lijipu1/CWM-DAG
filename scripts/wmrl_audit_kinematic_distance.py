#!/usr/bin/env python3
"""Check a conservative braking lower bound on observed/predicted travel.

Diagnostic only: no learned transition, optimization, or acceptance is changed.
The lower travel bound v_min*dt also covers SUMO's semi-implicit stepping; 0.2m
slack conservatively covers two float16 distance observations below 260m.
"""
from pathlib import Path
import argparse,json,hashlib,pickle,sys,os
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE','false')
import numpy as np
from src.wmrl import action_response as R


def accumulate(before,after,valid):
    speed=np.clip(before[...,16]*14,0,16.8)
    minimum=np.maximum(speed-9*.4,0)*.4
    measured=(before[...,15]-after[...,15])*100
    eligible=valid*(before[...,18]<.5)*(before[...,15]*100>minimum+.2)*(speed>3.6)
    deficit=np.maximum(minimum-measured-.2,0)*eligible
    return dict(contexts=int(eligible.sum()),violations=int((deficit>0).sum()),
                deficit_m_sum=float(deficit.sum(dtype=np.float64)),max_deficit_m=float(deficit.max(initial=0)),
                near_zero_travel=int(((measured<.2)&(eligible>0)).sum()))


def merge(a,b):
    return {k:max(a.get(k,0),v) if k=='max_deficit_m' else a.get(k,0)+v for k,v in b.items()}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--models',type=Path,nargs='+',required=True);ap.add_argument('--responses',type=Path,nargs='+',required=True)
    ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    domains={};manifests={};held={1006,1012,1018,1024,1054,1060}
    for root in a.responses:
        rows,manifests[str(root)]=R.load(root,'train')
        domains[str(root)]=[r for r in rows if r['metadata']['seed'] not in held]
    result=dict(scope='all fitting interventions; no development or held; physical diagnostic only',
        interval_s=.4,max_braking_mps2=9,observation_slack_m=.2,manifests=manifests,models={},truth={},
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),*sorted((ROOT/'src/wmrl').glob('*.py'))]})
    for domain,rows in domains.items():
        total={}
        for row in rows:
            total=merge(total,accumulate(row['target_x'][:-1],row['target_x'][1:],row['target_alive'][:-1]*row['target_alive'][1:]))
        result['truth'][domain]=total
    import jax,jax.numpy as jnp
    @jax.jit
    def forecast(p,b,mean,scale,key):return R.response_predictions(p,b,mean,scale,key,20,False,exact_projection_gradients=True)
    for model_path in a.models:
        data=model_path.read_bytes();model=pickle.loads(data);reports={}
        for domain,rows in domains.items():
            total={}
            for i in range(0,len(rows),4):
                b=R.sample(rows,np.arange(i,min(i+4,len(rows))))
                out=jax.device_get(forecast(model['params'],b,model['mean'],model['scale'],jax.random.key(19511+i)))
                initial=np.stack([b['prefix_x'][-1]]*2)[None]
                before=np.concatenate([initial,out['raw'][:-1]],axis=0)
                valid=b['prefix_mask'][-1][None,None]*b['target_alive'][:-1]*b['target_alive'][1:]
                total=merge(total,accumulate(before,out['raw'],valid))
            reports[domain]=total;print(json.dumps(dict(model=str(model_path),domain=domain,truth=result['truth'][domain],predicted=total)),flush=True)
        result['models'][str(model_path)]=dict(sha256=hashlib.sha256(data).hexdigest(),domains=reports)
        a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    if any(hashlib.sha256((ROOT/n).read_bytes()).hexdigest()!=h for n,h in result['source_sha256'].items()):raise ValueError('Source changed')


if __name__=='__main__':main()
