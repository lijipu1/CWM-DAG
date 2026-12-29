#!/usr/bin/env python3
"""Measure motion clipping and decoder recovery gradients on causal train inputs."""
from pathlib import Path
import argparse,hashlib,json,os,pickle,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE','false')
import numpy as np


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--responses',type=Path,required=True);ap.add_argument('--model',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    import jax,jax.numpy as jnp
    from src.wmrl import action_response as R,rssm_training as T,rssm as M
    rows,_=R.load(a.responses,'train');data=a.model.read_bytes();model=pickle.loads(data)
    p=jax.tree.map(jnp.asarray,model['params'])
    @jax.jit
    def check(b,key):
        prefix={k.removeprefix('prefix_'):v for k,v in b.items() if k.startswith('prefix_')}
        state,_=T.posterior(p,prefix,model['mean'],model['scale'],key);state=tuple(v[-1] for v in state)
        raw=prefix['x'][-1];mask=prefix['mask'][-1];ctrl=prefix['ctrl'][-1];lane=prefix['lane'][-1];action=b['action'][0,1]
        h,mu,_=M.prior(p,state,action,jnp,raw=raw,mask=mask,ctrl=ctrl,lane=lane)
        future=T.predicted_frame(p,(h,mu),raw,mask,model['mean'],model['scale'],action=action,training=True,motion_distance=raw[...,15],recorded_clock=raw[...,27]>0)[0]
        eligible=mask*(raw[...,18]<.5)*(raw[...,15]>.05)
        def out(bias):
            changed=dict(p,delta1_b=p['delta1_b']+bias)
            f=T.predicted_frame(changed,(h,mu),raw,mask,model['mean'],model['scale'],action=action,training=True,motion_distance=raw[...,15],recorded_clock=raw[...,27]>0)[0]
            return (f[...,15:17]*eligible[...,None]).sum((0,1))
        grad=jax.jacfwd(out)(jnp.zeros(M.F))
        vmax=jnp.minimum(raw[...,16]*14+3*.4,16.8);vmin=jnp.maximum(raw[...,16]*14-9*.4,0)
        lo=jnp.stack([jnp.maximum(raw[...,15]-vmax*.4/100,0),vmin/14],-1);hi=jnp.stack([raw[...,15],vmax/14],-1)
        caps=((abs(future[...,15:17]-lo)<1e-6)|(abs(future[...,15:17]-hi)<1e-6))*eligible[...,None]
        return caps.sum((0,1)),eligible.sum(),grad[:,15:17]
    counts=np.zeros(2);n=0.;grad=np.zeros((2,2))
    for i in range(0,len(rows),8):
        ix=np.arange(i,min(i+8,len(rows)));c,m,g=jax.device_get(check(R.sample(rows,ix),jax.random.key(9911+i)))
        counts+=c;n+=float(m);grad+=g
    result=dict(cases=len(rows),eligible_contexts=n,saturated_fraction=(counts/n).tolist(),sum_bias_jacobian=grad.tolist(),
        scope='current training inputs, mean outgoing prior, outside interior and distance>5m',
        model_sha256=hashlib.sha256(data).hexdigest(),
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),ROOT/'src/wmrl/rssm_training.py']})
    a.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)


if __name__=='__main__':main()
