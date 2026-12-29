#!/usr/bin/env python3
"""Check deterministic clock progression after a boundary timestamp was observed."""
from pathlib import Path
import argparse,hashlib,json
import numpy as np


def summarize(x,mask,vid):
    frame,slot=np.nonzero(mask);ids=vid[frame,slot];order=np.argsort(ids,kind='stable')
    ids=ids[order];frame=frame[order];slot=slot[order];raw=x[frame,slot]
    same=(ids[1:]==ids[:-1])&(np.diff(frame)==1)
    known=raw[:-1,27]>0;use=same&known
    before=raw[:-1,27].astype(np.float64);after=raw[1:,27].astype(np.float64)
    errors=np.abs(after-np.minimum(before+.4/60,2))*60
    # Saved tokens are float16: each endpoint rounds by half its ULP.
    spacing=np.spacing(raw[:,27].astype(np.float16)).astype(np.float64)
    bound=(spacing[:-1]+spacing[1:])*30+1e-5
    return dict(contexts=int(use.sum()),reset_to_zero=int((use&(after==0)).sum()),
        max_abs_seconds=float(errors[use].max(initial=0)),sum_abs_seconds=float(errors[use].sum()),
        beyond_float16_rounding=int((use&(errors>bound)).sum()))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--certificate',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    evidence=json.loads(a.certificate.read_text())
    if evidence['episodes']!=2592:raise ValueError('Full factual certificate required')
    totals=dict(contexts=0,reset_to_zero=0,max_abs_seconds=0.,sum_abs_seconds=0.,beyond_float16_rounding=0);sources=[]
    for row in evidence['sources']:
        p=Path(row['path']);h=hashlib.sha256(p.read_bytes()).hexdigest()
        if h!=row['sha256']:raise ValueError('Factual source changed')
        with np.load(p) as z:r=summarize(z['tokens'],z['mask'],z['vid'])
        for k,v in r.items():totals[k]=max(totals[k],v) if k=='max_abs_seconds' else totals[k]+v
        sources.append(dict(path=str(p),sha256=h,**r))
        if len(sources)%288==0:print(json.dumps(dict(episodes=len(sources),**totals)),flush=True)
    report=dict(scope='Every continuously observed transition with previously positive boundary clock; actual labels only, no fitting/qualification',
        episodes=len(sources),totals=totals,sources=sources,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    a.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(totals),flush=True)


if __name__=='__main__':main()
