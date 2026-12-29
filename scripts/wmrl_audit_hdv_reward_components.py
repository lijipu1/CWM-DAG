#!/usr/bin/env python3
"""Diagnose HDV event/occurrence/amplitude errors; label substitutions are offline only."""
from pathlib import Path
import argparse,hashlib,json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np


def diagnose(readout,cache):
    with np.load(readout) as z:p={k:z[k] for k in z.files}
    with np.load(cache) as z:d={k:z[k] for k in ('inputs','target','exit','audit_weight','seed','has','icv')}
    sums=np.zeros((12,8),np.float64)
    for i in range(0,len(d['exit']),32768):
        sl=slice(i,i+32768);raw=d['inputs'][sl];y=d['target'][sl,2];event=d['exit'][sl]
        w=d['audit_weight'][sl]*d['has'][sl]*(1-d['icv'][sl]);seed=d['seed'][sl]
        x=np.clip((raw-p['mean'])/p['scale'],-20,20)
        relu=lambda v:np.maximum(v,0)+.01*np.minimum(v,0)
        z=relu(relu(x@p['cost_w0']+p['cost_b0'])@p['cost_w1']+p['cost_b1'])@p['cost_w2']+p['cost_b2']
        h=(relu(x@p['exit_w0']+p['exit_b0'])@p['exit_w1']+p['exit_b1'])[:,0]
        sigmoid=lambda v:.5*(np.tanh(v*.5)+1)
        departure=sigmoid(h);occurrence=sigmoid(z[:,2]);amount=np.maximum(z[:,3],0)+np.log1p(np.exp(-np.abs(z[:,3])))
        pred=departure*occurrence*amount
        # These label substitutions quantify error sources; never model inputs.
        rows=[np.ones_like(y),y*y,(pred-y)**2,((pred-y)**2)*event,((pred-y)**2)*(1-event),
              (event*occurrence*amount-y)**2,(event*(y>0)*amount-y)**2,event*(y>0)]
        for k,s in enumerate(range(1061,1073)):
            sums[k]+=np.array([np.sum(v*w*(seed==s),dtype=np.float64) for v in rows])
    keys=('contexts','zero_error','actual_error','terminal_error','nonterminal_error',
          'oracle_departure_error','oracle_departure_and_occurrence_error','positive_events')
    def record(row):
        r=dict(zip(keys,row.tolist()))
        for key in keys[2:7]:r[key+'_ratio']=float(r[key]/max(r['zero_error'],1e-12))
        return r
    return dict(total=record(sums.sum(0)),per_seed={str(s):record(row) for s,row in zip(range(1061,1073),sums)})


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--readout',type=Path,required=True);ap.add_argument('--old-cache',type=Path,required=True)
    ap.add_argument('--new-cache',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    paths=[Path(__file__),a.readout,a.old_cache,a.new_cache]
    hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    result=dict(hashes=hashes,scope='fixed1024 development windows, no fitting; oracle substitutions for diagnosis only',
                domains={name:diagnose(a.readout,path) for name,path in [('old',a.old_cache),('policy',a.new_cache)]})
    if any(hashlib.sha256(p.read_bytes()).hexdigest()!=hashes[str(p)] for p in paths):raise ValueError('Inputs changed')
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({name:d['total'] for name,d in result['domains'].items()}),flush=True)


if __name__=='__main__':main()
