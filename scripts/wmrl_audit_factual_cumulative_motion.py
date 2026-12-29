#!/usr/bin/env python3
"""Measure H20 integrated-motion bounds on every factual training trajectory."""
from pathlib import Path
import argparse,hashlib,json
import numpy as np


def residuals(x,mask,vid,horizon=20):
    frame,slot=np.nonzero(mask);ids=vid[frame,slot]
    order=np.argsort(ids,kind='stable');ids=ids[order];frame=frame[order];slot=slot[order]
    raw=x[frame,slot].astype(np.float64)
    possible=(frame<len(x)-horizon)&(raw[:,18]<.5)&(raw[:,15]>0)
    if len(ids)<=horizon:
        return dict(errors=np.empty(0),frames=np.empty(0,int),ids=np.empty(0,int),eligible=int(possible.sum()))
    travelled=np.maximum(.4*raw[:,16]*14-.04*raw[:,17]*3,0)
    integral=np.cumsum(travelled,dtype=np.float64)
    same=(ids[horizon:]==ids[:-horizon])&(frame[horizon:]-frame[:-horizon]==horizon)
    valid=same&possible[:-horizon]
    predicted=np.maximum(raw[:-horizon,15]*100-(integral[horizon:]-integral[:-horizon]),0)
    errors=predicted-raw[horizon:,15]*100
    return dict(errors=errors[valid],frames=frame[:-horizon][valid],ids=ids[:-horizon][valid],eligible=int(possible.sum()))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data',type=Path,nargs='+',required=True);ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    train=set(range(1001,1025))|set(range(1049,1061));values=[];records=[];worst=[];eligible=0;counts={}
    for root in a.data:
        pairs=sorted({p for pattern in ('*/f*/penetration_*/seed_*','f*/penetration_*/seed_*')
            for p in root.glob(pattern) if p.is_dir() and int(p.name.split('_')[1]) in train})
        counts[str(root)]=len(pairs)
        if {int(p.name.split('_')[1]) for p in pairs}!=train:raise ValueError('Full 36 training seeds required')
        for pair in pairs:
            path=pair/'controlled/runtime/rl_transitions.npz';data=path.read_bytes()
            with np.load(path) as z:
                if not np.allclose(np.diff(z['time']),.4,atol=1e-4):raise ValueError('Decision clock changed')
                d=residuals(z['tokens'],z['mask'],z['vid'])
            error=d['errors'];values.append(error);eligible+=d['eligible']
            records.append(dict(path=str(path),sha256=hashlib.sha256(data).hexdigest(),contexts=len(error),eligible_starts=d['eligible']))
            if len(error):
                ix=int(np.argmax(np.abs(error)));worst.append(dict(path=str(path),frame=int(d['frames'][ix]),entity_registry_index=int(d['ids'][ix]),residual_m=float(error[ix])))
            if len(records)%288==0:print(json.dumps(dict(episodes=len(records),contexts=sum(len(v) for v in values))),flush=True)
    if sorted(counts.values())!=[864,1728]:raise ValueError('Expected complete original1728 and policy864 training pools')
    x=np.concatenate(values);v=np.abs(x)
    result=dict(scope='All factual training-pool approach starts with a continuously observed endpoint20 steps later; real motion only, no fitting/qualification',
        episodes=len(records),episode_counts=counts,eligible_approach_starts=eligible,continuous_endpoint_contexts=len(x),
        not_continuously_observed_at_horizon=eligible-len(x),mean=float(x.mean()),mae=float(v.mean()),
        abs_quantiles=dict(zip(('median','p95','p99','max'),np.quantile(v,[.5,.95,.99,1]).tolist())),
        exceedances={str(t):int((v>t).sum()) for t in (.1,.2,.25,.3,.4)},
        largest_episode_residuals=sorted(worst,key=lambda r:abs(r['residual_m']),reverse=True)[:20],
        sources=records,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps({k:v for k,v in result.items() if k not in ('sources','largest_episode_residuals')}),flush=True)


if __name__=='__main__':main()
