#!/usr/bin/env python3
"""Certify every intermediate horizon 1..20 using all factual training episodes."""
from pathlib import Path
import argparse,hashlib,json
import numpy as np


def summarize(x,mask,vid):
    frame,slot=np.nonzero(mask);ids=vid[frame,slot]
    order=np.argsort(ids,kind='stable');ids=ids[order];frame=frame[order];slot=slot[order]
    raw=x[frame,slot].astype(np.float64)
    integral=np.cumsum(np.maximum(.4*raw[:,16]*14-.04*raw[:,17]*3,0),dtype=np.float64)
    out={}
    for h in range(1,21):
        possible=(frame<len(x)-h)&(raw[:,18]<.5)&(raw[:,15]>0)
        same=(ids[h:]==ids[:-h])&(frame[h:]-frame[:-h]==h)
        valid=same&possible[:-h]
        predicted=np.maximum(raw[:-h,15]*100-(integral[h:]-integral[:-h]),0)
        errors=np.abs(predicted-raw[h:,15]*100)[valid]
        out[str(h)]=dict(eligible=int(possible.sum()),continuous=int(valid.sum()),
            max_abs_m=float(errors.max(initial=0)),over_point4=int((errors>.4).sum()))
    return out


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--certificate',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    old=json.loads(a.certificate.read_text())
    if old['episodes']!=2592 or sorted(old['episode_counts'].values())!=[864,1728]:raise ValueError('Full factual certificate required')
    totals={};sources=[]
    for row in old['sources']:
        p=Path(row['path']);digest=hashlib.sha256(p.read_bytes()).hexdigest()
        if digest!=row['sha256']:raise ValueError('Factual source changed')
        with np.load(p) as z:values=summarize(z['tokens'],z['mask'],z['vid'])
        sources.append(dict(path=str(p),sha256=digest))
        for h,v in values.items():
            t=totals.setdefault(h,dict(eligible=0,continuous=0,max_abs_m=0.,over_point4=0))
            for k in ('eligible','continuous','over_point4'):t[k]+=v[k]
            t['max_abs_m']=max(t['max_abs_m'],v['max_abs_m'])
        if len(sources)%288==0:print(json.dumps(dict(episodes=len(sources),maximum=max(v['max_abs_m'] for v in totals.values()))),flush=True)
    for v in totals.values():v['not_continuously_observed']=v['eligible']-v['continuous']
    if totals['20']['continuous']!=old['continuous_endpoint_contexts']:raise ValueError('H20 coverage changed')
    result=dict(scope='All training-pool approach starts; real motion only. Every horizon 1..20; missing future entities counted separately. No qualification or model fitting.',
        episodes=len(sources),horizons=totals,sources=sources,certificate_sha256=hashlib.sha256(a.certificate.read_bytes()).hexdigest(),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps(totals),flush=True)


if __name__=='__main__':main()
