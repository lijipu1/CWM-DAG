#!/usr/bin/env python3
"""Record full posterior arithmetic and independent GPU repeat differences."""
from pathlib import Path
import argparse,hashlib,json,pickle,sys
import numpy as np


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--code',type=Path,required=True);ap.add_argument('--model',type=Path,required=True)
    ap.add_argument('--window',type=Path,required=True);ap.add_argument('--reference',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    sys.path.insert(0,str(a.code));import jax,jax.numpy as jnp
    from src.wmrl import rssm_training as T
    model=pickle.loads(a.model.read_bytes())
    with np.load(a.window) as z:b={k:z[k].astype(np.int32 if k.endswith(('lane','vid')) else np.float32)[:,None] for k in z.files}
    b['canonical_lane']=np.ones(b['mask'].shape[:2],np.float32)
    p,b=jax.tree.map(jnp.asarray,(model['params'],b));mean=jnp.asarray(model['mean']);scale=jnp.asarray(model['scale'])
    fn=lambda:T.posterior(p,b,mean,scale,jax.random.key(991))
    graph=jax.make_jaxpr(fn)();text=str(graph)
    constants=[dict(dtype=str(np.asarray(x).dtype),shape=np.asarray(x).shape,sha256=hashlib.sha256(np.asarray(x).tobytes()).hexdigest()) for x in graph.consts]
    result=jax.jit(fn)();leaves=jax.tree.leaves(result);differences=[]
    with np.load(a.reference) as z:
        for i,x in enumerate(leaves):
            x=np.asarray(x);before=z[str(464+i)];delta=np.abs(x-before)
            differences.append(dict(array=464+i,bytes_equal=x.tobytes()==before.tobytes(),maximum_abs_difference=float(delta.max()),changed_values=int((delta>0).sum())))
    report=dict(code=str(a.code),backend=jax.default_backend(),jaxpr_sha256=hashlib.sha256(text.encode()).hexdigest(),
        constants=constants,comparison=differences,scope='Numerical reproducibility diagnostic; no change to model admission or experiment selection',
        source_sha256={str(p.relative_to(a.code)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((a.code/'src/wmrl').glob('*.py'))})
    a.output.write_text(json.dumps(report,indent=2)+'\n');a.output.with_suffix('.jaxpr.txt').write_text(text)
    print(json.dumps({k:report[k] for k in ('backend','jaxpr_sha256','comparison')}),flush=True)


if __name__=='__main__':main()
