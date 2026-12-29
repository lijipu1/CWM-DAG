#!/usr/bin/env python3
"""Compare complete fitting/held response risk after an experiment, without selection."""
from pathlib import Path
import argparse,hashlib,json,os,pickle,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE','false')
import numpy as np


def population_scoring_batch(batch,denominators):
    """Exact scoring-population ratios, independent of minibatch partition.

    Denominators affect only offline loss aggregation. The model forward path
    never reads them. Keep the established batch-mean selection as the default.
    """
    return dict(batch,sampling_importance=np.ones(batch['prefix_mask'].shape[1],np.float32),
                loss_denominators=denominators)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--models',type=Path,nargs='+',required=True);ap.add_argument('--responses',type=Path,nargs='+',required=True)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--splits',choices=('fit','held'),nargs='+',default=['fit','held'],
                    help='Offline diagnostic populations; fitting data still define every normalization scale')
    ap.add_argument('--population-aggregation',action='store_true',help='Additional exact pooled-context diagnostic; never changes checkpoint selection or admission')
    a=ap.parse_args()
    if len(set(a.splits))!=len(a.splits):ap.error('Duplicate diagnostic split')
    if a.output.exists():raise FileExistsError(a.output)
    import jax,jax.numpy as jnp
    from src.wmrl import action_response as R,response_sampling as S
    paths=[Path(__file__),*sorted((ROOT/'src/wmrl').glob('*.py'))]
    hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    held_seeds={1006,1012,1018,1024,1054,1060};domains={};manifests={};fitting=[]
    for path in a.responses:
        rows,manifests[str(path)]=R.load(path,'train')
        domains[str(path)]={name:[r for r in rows if (r['metadata']['seed'] in held_seeds)==is_held]
                            for name,is_held in [('fit',False),('held',True)]}
        fitting.extend(domains[str(path)]['fit'])
    scale=jnp.asarray(R.motion_effect_normalization(fitting,20))
    @jax.jit
    def evaluate(p,b,mean,std,key):
        mean_metrics=R.response_loss(p,b,mean,std,key,20,False,motion_effect_scale=scale,exact_projection_gradients=True)[1]
        return mean_metrics
    @jax.jit
    def sampled(p,b,mean,std,key):
        return R.response_loss(p,b,mean,std,key,20,True,motion_effect_scale=scale,exact_projection_gradients=True)[1]
    result=dict(scope='post-training complete fit/held risks; no development, checkpoint selection, or parameter updates',
                evaluated_splits=a.splits,
                aggregation='exact pooled-context ratios per horizon' if a.population_aggregation else 'established case-weighted batch4 ratios',
                acceptance_or_selection_changed=False,
                source_sha256=hashes,manifests=manifests,models={})
    for path in a.models:
        data=path.read_bytes();model=pickle.loads(data);p=jax.tree.map(jnp.asarray,model['params']);report={}
        for domain,splits in domains.items():
            report[domain]={}
            for split,rows in splits.items():
                if split not in a.splits:continue
                # Targets define evaluation denominators only, never fitting
                # scales, model inputs, sampling or optimizer updates.
                denominators=S.training_statistics(rows,20)['mean_denominators'] if a.population_aggregation else None
                totals={}
                for i in range(0,len(rows),4):
                    ix=np.arange(i,min(i+4,len(rows)));b=R.sample(rows,ix)
                    if denominators is not None:b=population_scoring_batch(b,denominators)
                    metrics=jax.device_get(evaluate(p,b,model['mean'],model['scale'],jax.random.key(19511+i)))
                    draws=[jax.device_get(sampled(p,b,model['mean'],model['scale'],jax.random.key(29511+i+10000*d))) for d in range(4)]
                    metrics={k:.5*v+.5*sum(x[k] for x in draws)/4 for k,v in metrics.items()}
                    for key,value in metrics.items():totals[key]=totals.get(key,0.)+len(ix)*float(value)
                report[domain][split]={k:v/len(rows) for k,v in totals.items()}
                print(json.dumps(dict(model=str(path),domain=domain,split=split,cases=len(rows),metrics=report[domain][split])),flush=True)
        result['models'][str(path)]=dict(sha256=hashlib.sha256(data).hexdigest(),domains=report)
        a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    if any(hashlib.sha256((ROOT/n).read_bytes()).hexdigest()!=h for n,h in hashes.items()):raise ValueError('Source changed')


if __name__=='__main__':main()
