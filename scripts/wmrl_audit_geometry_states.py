#!/usr/bin/env python3
"""Measure observable geometric contradictions without repairing predictions.

The controller represents every interior/outgoing-clearance vehicle with zero
stop-line distance and inside=True. These measurements use future labels only
for auditing; the full model advances from its own predicted observations.
"""
from pathlib import Path
import argparse,hashlib,json,os,pickle,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE','false')
import numpy as np
from src.wmrl import action_response as R


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--responses',type=Path,required=True);ap.add_argument('--model',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    rows,manifest=R.load(a.responses,'development');data=a.model.read_bytes();m=pickle.loads(data)
    import jax,jax.numpy as jnp
    p=jax.tree.map(jnp.asarray,m['params'])
    @jax.jit
    def forecast(b,key):return R.response_predictions(p,b,m['mean'],m['scale'],key,20,False)
    sums=np.zeros((3,9),np.float64)
    for start in range(0,len(rows),8):
        b=R.sample(rows,np.arange(start,min(start+8,len(rows))));f=jax.device_get(forecast(b,jax.random.key(91191+start)))
        for n,k in enumerate((1,5,20)):
            raw=f['raw'][k-1];truth=b['target_x'][k];valid=b['prefix_mask'][-1][None]*b['target_alive'][k]
            # Movement one-hot sum confirms a still represented predicted entity;
            # a predicted departure is not misreported as an inside-state switch.
            represented=raw[...,:12].sum(-1)>.5
            bad=(raw[...,18]>.5)&(raw[...,15]>.005)&represented
            true_bad=(truth[...,18]>.5)&(truth[...,15]>.005)
            back=(b['prefix_x'][-1,...,18][None]>.5)&(raw[...,18]<.5)&represented
            true_back=(b['prefix_x'][-1,...,18][None]>.5)&(truth[...,18]<.5)
            common=valid[0]*valid[1]
            error=((raw[1,...,15]-raw[0,...,15])-(truth[1,...,15]-truth[0,...,15]))**2
            hit=bad.any(0)|back.any(0)
            sums[n]+=np.array([valid.sum(),(bad*valid).sum(),(true_bad*valid).sum(),(back*valid).sum(),
                (true_back*valid).sum(),common.sum(),(error*common).sum(),(error*common*hit).sum(),(hit*common).sum()])
    report={str(k):dict(contexts=int(v[0]),predicted_inside_with_distance_over_half_m=int(v[1]),
        actual_inside_with_distance_over_half_m=int(v[2]),predicted_interior_back_to_approach=int(v[3]),
        actual_interior_back_to_approach=int(v[4]),paired_contexts=int(v[5]),distance_effect_mse=float(v[6]/max(v[5],1)),
        distance_error_at_contradictory_states_fraction=float(v[7]/max(v[6],1e-12)),paired_contradiction_contexts=int(v[8]))
        for k,v in zip((1,5,20),sums)}
    result=dict(horizons=report,cases=manifest,model_sha256=hashlib.sha256(data).hexdigest(),seed=91191,
        scope='mean-prior initial-cohort geometry diagnostic; no prediction projection or qualification',formal_acceptance_evaluated=False,
        code_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in
            [Path(__file__),ROOT/'src/wmrl/rssm_training.py',ROOT/'src/wmrl/action_response.py']})
    a.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(report),flush=True)


if __name__=='__main__':main()
