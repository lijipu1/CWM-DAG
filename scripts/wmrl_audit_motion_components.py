#!/usr/bin/env python3
"""Training-pool diagnostic of mean effect error, latent variance and support.

Uses the unchanged complete Graph-RSSM forward pass. Future targets are only
scored after prediction. No parameters, selection thresholds or gates change.
"""
from pathlib import Path
import argparse, hashlib, json, os, pickle, sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE','false')
import numpy as np


def summarize(predictions, truth, valid):
    # draw, time, case, entity, feature; physical units are metres and m/s.
    mean=predictions.mean(0)
    variance=predictions.var(0)
    error=(mean-truth)**2
    expected=((predictions-truth[None])**2).mean(0)
    np.testing.assert_allclose(error+variance,expected,rtol=2e-5,atol=1e-6)
    result={}
    active=(np.abs(truth)>np.array([.1,.1])).any(-1)
    for name,take in [('all',valid),('changed',valid*active),('unchanged',valid*(~active))]:
        denominator=np.maximum(take.sum((1,2)),1)
        avg=lambda v:(v*take[...,None]).sum((1,2))/denominator[:,None]
        result[name]=dict(contexts=take.sum((1,2)).tolist(),mse=avg(error).tolist(),
            zero_mse=avg(truth**2).tolist(),latent_variance=avg(variance).tolist(),
            predicted_energy=avg(mean**2).tolist(),covariance=avg(mean*truth).tolist())
    return result


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model',type=Path,required=True)
    ap.add_argument('--responses',type=Path,nargs='+',required=True)
    ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    a.output.mkdir(parents=True)
    import jax,jax.numpy as jnp
    from src.wmrl import action_response as R
    sources=[Path(__file__),*sorted((ROOT/'src/wmrl').glob('*.py'))]
    hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    data=a.model.read_bytes();model=pickle.loads(data)
    p=jax.tree.map(jnp.asarray,model['params'])
    @jax.jit
    def forecast(b,key):
        output=R.response_predictions(p,b,model['mean'],model['scale'],key,20,True,
                                      exact_projection_gradients=True)
        raw=output['raw'][...,[15,16]]
        return (raw[:,1]-raw[:,0])*jnp.array([100.,14.])
    report=dict(model_sha256=hashlib.sha256(data).hexdigest(),source_sha256=hashes,
                scope='all fitting intervention cases; diagnostic only; no development or parameter updates',
                draws=8,horizons=list(range(1,21)),units=['metres','metres/second'],domains={})
    for domain,root in enumerate(a.responses):
        rows,manifest=R.load(root,'train')
        rows=[r for r in rows if r['metadata']['seed'] not in {1006,1012,1018,1024,1054,1060}]
        forecasts=[];truths=[];valid=[]
        for i in range(0,len(rows),4):
            batch=R.sample(rows,np.arange(i,min(i+4,len(rows))))
            draws=[np.asarray(forecast(batch,jax.random.key(39511+i+10000*d))) for d in range(8)]
            forecasts.append(np.stack(draws))
            target=batch['target_x'][1:21,...,[15,16]]
            truths.append((target[:,1]-target[:,0])*np.array([100.,14.]))
            valid.append(batch['prefix_mask'][-1][None]*batch['target_alive'][1:21,0]*batch['target_alive'][1:21,1])
        predictions=np.concatenate(forecasts,2);truth=np.concatenate(truths,1);valid=np.concatenate(valid,1)
        np.savez_compressed(a.output/f'predictions_{domain}.npz',predictions=predictions,truth=truth,valid=valid)
        grouped={'all':summarize(predictions,truth,valid)}
        for option in sorted({r['metadata']['option'] for r in rows}):
            ix=np.array([i for i,r in enumerate(rows) if r['metadata']['option']==option])
            grouped[option]=summarize(predictions[:,:,ix],truth[:,ix],valid[:,ix])
        report['domains'][str(root)]=dict(cases=len(rows),manifest=manifest,metrics=grouped,
                                         metadata=[r['metadata'] for r in rows])
        (a.output/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        print(json.dumps(dict(domain=str(root),cases=len(rows),h20=grouped['all']['all']['mse'][-1],
                              zero=grouped['all']['all']['zero_mse'][-1],
                              variance=grouped['all']['all']['latent_variance'][-1])),flush=True)
    if any(hashlib.sha256((ROOT/n).read_bytes()).hexdigest()!=h for n,h in hashes.items()):
        raise ValueError('Source changed during diagnosis')


if __name__=='__main__':main()
