#!/usr/bin/env python3
"""Audit whether an observed approach entity can disappear before reaching the junction.

Every real observation loss remains counted, including capacity and censoring.
The bound is conservative: 16.8 m/s for the full 0.4-second decision plus a
float16 position-rounding allowance. No forecasting or filtering is performed.
"""
from pathlib import Path
import argparse,hashlib,json
import numpy as np


def summarize(x,mask,vid):
    frame,slot=np.nonzero(mask);ids=vid[frame,slot];order=np.argsort(ids,kind='stable')
    frame=frame[order];ids=ids[order];raw=x[frame,slot[order]]
    continues=np.r_[(ids[1:]==ids[:-1])&(np.diff(frame)==1),False]
    eligible=frame<len(x)-1;lost=eligible&~continues
    distance=raw[:,15].astype(np.float64)*100
    rounding=np.spacing(raw[:,15].astype(np.float16)).astype(np.float64)*50
    unreachable=(raw[:,18]<.5)&(distance>16.8*.4+rounding)
    occupancy=np.asarray(mask).sum(-1)
    return dict(transitions=int(eligible.sum()),end_censored=int((~eligible).sum()),departures=int(lost.sum()),
        approach_departures=int((lost&(raw[:,18]<.5)).sum()),max_departure_distance_m=float(distance[lost].max(initial=0)),
        unreachable_contexts=int((eligible&unreachable).sum()),unreachable_departures=int((lost&unreachable).sum()),
        full_capacity_frames=int((occupancy==mask.shape[-1]).sum()),max_observed_population=int(occupancy.max(initial=0)))


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--certificate',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    evidence=json.loads(a.certificate.read_text())
    if evidence['episodes']!=2592:raise ValueError('Full factual training pool required')
    sources=[];totals={}
    for row in evidence['sources']:
        p=Path(row['path']);h=hashlib.sha256(p.read_bytes()).hexdigest()
        if h!=row['sha256']:raise ValueError('Replay changed')
        with np.load(p) as z:r=summarize(z['tokens'],z['mask'],z['vid'])
        for k,v in r.items():totals[k]=max(totals.get(k,0),v) if k.startswith('max_') else totals.get(k,0)+v
        sources.append(dict(path=str(p),sha256=h,**r))
        if len(sources)%288==0:print(json.dumps(dict(episodes=len(sources),totals=totals)),flush=True)
    result=dict(scope='All factual training observations; lost entities and final-frame censoring retained; no model repair or qualification',
        episodes=len(sources),totals=totals,sources=sources,decision_interval_s=.4,speed_bound_mps=16.8,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    a.output.write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()
