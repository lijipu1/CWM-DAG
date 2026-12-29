#!/usr/bin/env python3
"""Compare learned distance/speed/acceleration consistency with real replay."""
from pathlib import Path
import argparse,hashlib,json,os,pickle,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE','false')
import numpy as np
from src.wmrl import action_response as R
from scripts.wmrl_audit_motion_consistency import residuals


def summarize(chunks):
    v=np.concatenate(chunks);ab=np.abs(v)
    return dict(contexts=len(v),mean=float(v.mean()),mae=float(ab.mean()),mse=float((v*v).mean()),
        abs_quantiles=dict(zip(['median','p95','p99','max'],map(float,np.quantile(ab,[.5,.95,.99,1])))),
        abs_over_point2_m=int((ab>.2).sum()),abs_over_point5_m=int((ab>.5).sum()))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model',type=Path,required=True);ap.add_argument('--responses',type=Path,nargs='+',required=True)
    ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    data=a.model.read_bytes();model=pickle.loads(data);held={1006,1012,1018,1024,1054,1060}
    domains={};manifests={}
    for root in a.responses:
        rows,manifests[str(root)]=R.load(root,'train');domains[str(root)]=[r for r in rows if r['metadata']['seed'] not in held]
    import jax,jax.numpy as jnp
    @jax.jit
    def predict(batch,key):return R.response_predictions(model['params'],batch,model['mean'],model['scale'],key,20,False,exact_projection_gradients=True)['raw']
    report=dict(scope='All fitting cases, deterministic prior; no parameter update or qualification',model_sha256=hashlib.sha256(data).hexdigest(),
        manifests=manifests,results={},source_sha256={str(q.relative_to(ROOT)):hashlib.sha256(q.read_bytes()).hexdigest()
            for q in [Path(__file__),ROOT/'scripts/wmrl_audit_motion_consistency.py',*sorted((ROOT/'src/wmrl').glob('*.py'))]})
    for domain,rows in domains.items():
        truth=[];predicted=[];missing=0;eligible=0
        for i in range(0,len(rows),4):
            batch=R.sample(rows,np.arange(i,min(i+4,len(rows))))
            after=np.asarray(predict(batch,jax.random.key(19511+i)))
            before=np.concatenate([np.stack([batch['prefix_x'][-1]]*2)[None],after[:-1]])
            valid=(batch['target_alive'][:-1]*batch['target_alive'][1:]>0)&(batch['target_x'][:-1,...,18]<.5)&(batch['target_x'][:-1,...,15]>0)
            known=(before[...,12:15].sum(-1)>.5)&(after[...,12:15].sum(-1)>.5)
            eligible+=int(valid.sum());missing+=int((valid&~known).sum())
            truth.append(residuals(batch['target_x'][:-1],batch['target_x'][1:])['endpoint_acceleration'][valid])
            # Premature disappeared entities are counted separately, never
            # treated as physically consistent zero-valued predictions.
            predicted.append(residuals(before,after)['endpoint_acceleration'][valid&known])
        report['results'][domain]=dict(cases=len(rows),eligible_contexts=eligible,premature_disappearance_contexts=missing,
            truth=summarize(truth),predicted=summarize(predicted))
        a.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');print(json.dumps(report['results'][domain]),flush=True)
    if any(hashlib.sha256((ROOT/n).read_bytes()).hexdigest()!=h for n,h in report['source_sha256'].items()):raise ValueError('Source changed')


if __name__=='__main__':main()
