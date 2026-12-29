#!/usr/bin/env python3
"""Offline diagnostic: can true future endpoint motion explain distance effects?

Future velocities/accelerations are oracle inputs for attribution only. This
script never trains a model, supplies control inputs, or qualifies a policy.
"""
from pathlib import Path
import argparse,hashlib,json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np


def integrated_distance(x):
    """Reconstruct distances from initial position and future measured motion."""
    distance=x[0,...,15].astype(np.float64)*100
    values=[]
    for after in x[1:]:
        travel=np.maximum(.4*after[...,16]*14-.04*after[...,17]*3,0)
        distance=np.maximum(distance-travel,0)
        values.append(distance.copy())
    return np.stack(values)


def aggregate(rows):
    # Counts, zero-effect SSE, reconstructed effect SSE, absolute distance SSE,
    # effect absolute error, and actual effect absolute magnitude per horizon.
    totals=np.zeros((3,6),np.float64);nonzero=np.zeros(3,np.int64)
    for row in rows:
        x=row['target_x'];prediction=integrated_distance(x)
        for k,t in enumerate((1,5,20)):
            valid=row['prefix_mask'][-1]*row['target_alive'][t,0]*row['target_alive'][t,1]
            true_effect=(x[t,1,:,15].astype(np.float64)-x[t,0,:,15])*100
            estimate=prediction[t-1,1]-prediction[t-1,0]
            err=estimate-true_effect
            absolute=prediction[t-1]-x[t,...,15].astype(np.float64)*100
            totals[k]+=np.array([valid.sum(),(true_effect**2*valid).sum(),(err**2*valid).sum(),
                ((absolute**2).mean(0)*valid).sum(),(np.abs(err)*valid).sum(),(np.abs(true_effect)*valid).sum()])
            nonzero[k]+=int(((np.abs(true_effect)>.1)&(valid>0)).sum())
    result={}
    for t,v,nz in zip((1,5,20),totals,nonzero):
        if not v[0]:raise ValueError('Missing paired live contexts')
        result[str(t)]=dict(contexts=int(v[0]),effects_over_point1_m=int(nz),zero_effect_mse_m2=v[1]/v[0],
            reconstructed_effect_mse_m2=v[2]/v[0],reconstructed_to_zero_ratio=v[2]/v[1] if v[1] else None,
            absolute_distance_mse_m2=v[3]/v[0],effect_mae_m=v[4]/v[0],actual_effect_mean_abs_m=v[5]/v[0])
    return dict(cases=len(rows),seeds=sorted({r['metadata']['seed'] for r in rows}),horizons=result)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--responses',type=Path,nargs='+',required=True);ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    from src.wmrl import action_response as R
    held={1006,1012,1018,1024,1054,1060}
    sources=[Path(__file__),*sorted((ROOT/'src/wmrl').glob('*.py'))]
    hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    report=dict(scope='Offline future-motion oracle attribution; training pool only, no fitting or qualification',
        formula='travel_m = max(0, 0.4 * v_next_mps - 0.04 * a_next_mps2); distance = max(distance - travel_m, 0)',
        source_sha256=hashes,results={},manifests={})
    for root in a.responses:
        rows,manifest=R.load(root,'train');report['manifests'][str(root)]=manifest
        report['results'][str(root)]={name:aggregate([r for r in rows if (r['metadata']['seed'] in held)==is_held])
            for name,is_held in [('fitting',False),('intervention_held',True)]}
        a.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        print(json.dumps({str(root):report['results'][str(root)]}),flush=True)
    if any(hashlib.sha256((ROOT/n).read_bytes()).hexdigest()!=h for n,h in hashes.items()):raise ValueError('Source changed')


if __name__=='__main__':main()
