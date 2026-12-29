#!/usr/bin/env python3
"""Attribute departure probability on complete, fixed development populations.

This diagnostic does not change any model, reward, label, or acceptance gate.
The conservative reachability bound permits every vehicle within 16.8*.4m of
the stop line and every interior vehicle to depart; actual exit is farther on.
"""
from pathlib import Path
import argparse,hashlib,json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np


def audit(readout,cache):
    with np.load(readout) as z:p={k:z[k] for k in z.files}
    with np.load(cache) as z:d={k:z[k] for k in ('inputs','exit','audit_weight')}
    totals=np.zeros(9,np.float64)
    for i in range(0,len(d['exit']),32768):
        raw=d['inputs'][i:i+32768];y=d['exit'][i:i+32768];w=d['audit_weight'][i:i+32768]
        x=np.clip((raw-p['mean'])/p['scale'],-20,20)
        h=x@p['exit_w0']+p['exit_b0'];h=np.maximum(h,0)+.01*np.minimum(h,0)
        logits=(h@p['exit_w1']+p['exit_b1'])[:,0]
        probability=.5*(np.tanh(logits*.5)+1)
        outside=(raw[:,18]<.5)&(raw[:,15]>.0672)
        rows=[np.ones_like(y),y,outside,y*outside,(1-y)*probability,
              (1-y)*probability*outside,(1-y)*(probability>=.5),
              (1-y)*(probability>=.5)*outside,y*(probability<.5)]
        totals+=np.array([np.sum(v*w,dtype=np.float64) for v in rows])
    keys=('contexts','departures','outside_contexts','outside_true_departures',
          'false_departure_probability_mass','outside_false_probability_mass',
          'hard_false_departures','outside_hard_false_departures','hard_missed_departures')
    result=dict(zip(keys,totals.tolist()))
    result['outside_false_probability_fraction']=float(totals[5]/max(totals[4],1e-12))
    return result


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--readouts',type=Path,nargs='+',required=True)
    ap.add_argument('--old-cache',type=Path,required=True);ap.add_argument('--new-cache',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    paths=[Path(__file__),*a.readouts,a.old_cache,a.new_cache]
    hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    result=dict(code_and_input_sha256=hashes,scope='fixed1024 development windows; not blind; no model mutation',
                bound_m=16.8*.4,readouts={})
    for path in a.readouts:
        result['readouts'][str(path)]={name:audit(path,cache) for name,cache in
                                     [('old',a.old_cache),('policy',a.new_cache)]}
    if any(hashlib.sha256(p.read_bytes()).hexdigest()!=hashes[str(p)] for p in paths):
        raise ValueError('Diagnostic source/input changed while running')
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
