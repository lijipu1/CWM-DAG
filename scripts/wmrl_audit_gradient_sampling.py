#!/usr/bin/env python3
"""Measure response-gradient dispersion before proposing a batch-size change.

All original H20 response terms, latent modes and exact derivatives are retained.
This fitting-only frozen-parameter diagnostic never updates an optimizer.
"""
from pathlib import Path
import argparse,hashlib,json,os,pickle,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE','false')
import numpy as np


def summarize(gradients):
    g=np.asarray(gradients,np.float64);mean=g.mean(0);signal=np.sum(mean**2)
    result={}
    for accumulation in (1,4,8):
        if len(g)%accumulation:raise ValueError('Complete groups required')
        rows=g.reshape(-1,accumulation,g.shape[1]).mean(1)
        norms=np.linalg.norm(rows,axis=1);clipped=rows*np.minimum(1,10/np.maximum(norms,1e-20))[:,None]
        cm=clipped.mean(0)
        result[str(accumulation)]=dict(groups=len(rows),mean_gradient_norm=float(np.sqrt(signal)),
            rms_dispersion=float(np.sqrt(np.mean(np.sum((rows-mean)**2,axis=1)))),
            dispersion_squared_over_mean_squared=float(np.mean(np.sum((rows-mean)**2,axis=1))/max(signal,1e-20)),
            fraction_clipped=float((norms>10).mean()),gradient_norm_quantiles=np.quantile(norms,[0,.5,.95,1]).tolist(),
            cosine_mean_clipped_to_mean_raw=float(cm@mean/max(np.linalg.norm(cm)*np.sqrt(signal),1e-20)))
    return result


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model',type=Path,required=True);ap.add_argument('--responses',type=Path,nargs='+',required=True)
    ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    paths=[Path(__file__),*sorted((ROOT/'src/wmrl').glob('*.py'))]
    hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    import jax,jax.numpy as jnp
    from src.wmrl import action_response as R,response_sampling as S,rssm_training as T
    held={1006,1012,1018,1024,1054,1060};rows=[];manifests={}
    for path in a.responses:
        cases,manifests[str(path)]=R.load(path,'train');rows.extend(r for r in cases if r['metadata']['seed'] not in held)
    scale=R.motion_effect_normalization(rows,20);sampling=S.training_statistics(rows,20)
    data=a.model.read_bytes();model=pickle.loads(data);p=jax.tree.map(jnp.asarray,model['params'])
    def objective(p,b,key):
        return sum(.5*R.response_loss(p,b,model['mean'],model['scale'],key,20,stochastic,False,scale,True)[0]
                   for stochastic in (False,True))
    derivative=jax.jit(jax.value_and_grad(objective));rng=np.random.default_rng(9841);vectors=[];batches=[]
    for i in range(32):
        ix,w=S.sample(rng,len(rows),sampling['active_indices'],2);b=R.sample(rows,ix)
        b.update(sampling_importance=w,loss_denominators=sampling['mean_denominators'])
        value,gradient=jax.device_get(derivative(p,b,jax.random.key(9841+i)))
        v=np.concatenate([gradient[k].ravel() for k in sorted(gradient) if not T.outcome_readout(k)])
        if not np.isfinite(v).all():raise ValueError('Nonfinite gradient')
        vectors.append(v);batches.append(dict(batch=i,loss=float(value),gradient_norm=float(np.linalg.norm(v)),
            cases=[rows[int(j)]['metadata'] for j in ix]))
        if (i+1)%8==0:print(json.dumps(dict(batches=i+1)),flush=True)
    result=dict(scope='32 predeclared batch2 fitting-only gradients at frozen parameters; grouping is arithmetic accumulation, not a training result',
        model_sha256=hashlib.sha256(data).hexdigest(),source_sha256=hashes,manifests=manifests,
        sampling_seed=9841,all_response_objectives_retained=True,frozen_outcome_gradients_excluded=True,
        model_updated=False,formal_acceptance_evaluated=False,groups=summarize(vectors),batches=batches)
    if any(hashlib.sha256((ROOT/n).read_bytes()).hexdigest()!=h for n,h in hashes.items()):raise ValueError('Source changed')
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    np.savez_compressed(a.output.with_suffix('.npz'),gradients=np.stack(vectors))
    print(json.dumps(result['groups']),flush=True)


if __name__=='__main__':main()
