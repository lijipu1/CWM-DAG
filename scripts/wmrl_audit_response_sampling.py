#!/usr/bin/env python3
"""Exact training-population variance of the zero-effect loss estimator.

This is a sampling diagnostic, not a claim about neural-gradient variance or
validation improvement. Both estimators have the same full-population mean.
"""
from pathlib import Path
import argparse,hashlib,json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from src.wmrl import action_response as R
from src.wmrl.response_sampling import training_statistics


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--responses',type=Path,nargs='+',required=True)
    ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    rows=[];manifests={};held={1006,1012,1018,1024,1054,1060}
    for path in a.responses:
        cases,manifests[str(path)]=R.load(path,'train')
        rows.extend(r for r in cases if r['metadata']['seed'] not in held)
    stats=training_statistics(rows,20);scale=R.motion_effect_normalization(rows,20)
    risks=[]
    for row in rows:
        common=row['prefix_mask'][-1]*row['target_alive'][1:21,0]*row['target_alive'][1:21,1]
        delta=(row['target_x'][1:21,1]-row['target_x'][1:21,0])[...,[15,16]]/scale[:,None,:]
        risks.append(np.mean(((delta**2).mean(-1)*common).sum(-1)/stats['mean_denominators'][3]))
    risks=np.asarray(risks,np.float64);n=len(risks);active=stats['active_indices']
    if not len(active):raise ValueError('No physical response events')
    q=.5/n+.5*np.isin(np.arange(n),active)/len(active)
    weighted=risks/(n*q)
    mean=.5*weighted.mean()+.5*weighted[active].mean()
    np.testing.assert_allclose(mean,risks.mean(),rtol=1e-12)
    result=dict(manifests=manifests,cases=n,active_motion_cases=len(active),held_training_seeds_excluded=sorted(held),
                mean_zero_effect_loss=float(risks.mean()),corrected_estimator_mean=float(mean),
                uniform_batch2_variance=float(risks.var()/2),
                stratified_batch2_variance=float((weighted.var()+weighted[active].var())/4),
                diagnostic_only=True,neural_gradient_variance_measured=False,
                source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in
                               [Path(__file__),ROOT/'src/wmrl/response_sampling.py',ROOT/'src/wmrl/action_response.py']})
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('manifests','source_sha256')}),flush=True)


if __name__=='__main__':main()
