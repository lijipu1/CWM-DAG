#!/usr/bin/env python3
"""Measure planner/type invariants across every factual training replay."""
from pathlib import Path
import argparse,hashlib,json
import numpy as np


def accumulate(out,x,mask):
    live=np.asarray(mask,bool);hdv=live&(x[...,14]>.5);managed=live&(x[...,12]>.5)
    out['live']+=int(live.sum());out['hdv']+=int(hdv.sum())
    for f in range(20,28):
        v=np.abs(x[...,f][hdv].astype(np.float64));r=out['hdv_fields'].setdefault(str(f),dict(nonzero=0,max_abs=0.))
        r['nonzero']+=int((v>0).sum());r['max_abs']=max(r['max_abs'],float(v.max(initial=0)))
    rules=dict(plan_delay_without_plan=(x[...,20]!=0)&(x[...,21]<.5),
        overdue_without_known=(x[...,25]!=0)&(x[...,26]<.5),known_without_plan=(x[...,26]>.5)&(x[...,21]<.5),
        committed_without_managed=(x[...,23]>.5)&~managed)
    for k,v in rules.items():out['violations'][k]=out['violations'].get(k,0)+int((v&live).sum())


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--certificate',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    before=json.loads(a.certificate.read_text())
    if before['episodes']!=2592:raise ValueError('Complete factual pool required')
    totals=dict(live=0,hdv=0,hdv_fields={},violations={});sources=[]
    for row in before['sources']:
        p=Path(row['path']);digest=hashlib.sha256(p.read_bytes()).hexdigest()
        if digest!=row['sha256']:raise ValueError('Factual replay changed')
        with np.load(p) as z:accumulate(totals,z['tokens'],z['mask'])
        sources.append(dict(path=str(p),sha256=digest))
        if len(sources)%288==0:print(json.dumps(dict(episodes=len(sources),live=totals['live'])),flush=True)
    result=dict(scope='Full2592 factual training replays; type/schema support only, not prediction qualification',
        episodes=len(sources),totals=totals,sources=sources,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    a.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(totals),flush=True)


if __name__=='__main__':main()
