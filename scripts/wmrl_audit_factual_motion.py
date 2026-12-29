#!/usr/bin/env python3
"""Verify a motion consistency bound against every factual training frame."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse,hashlib,io,json
import numpy as np
from wmrl_audit_motion_consistency import residuals


def one(path):
    path=Path(path);data=path.read_bytes();contract=json.loads((path.parent/'rl_contract.json').read_text())
    if not np.isclose(contract['interval_s'],.4,atol=1e-6):raise ValueError('Clock mismatch')
    with np.load(io.BytesIO(data)) as z:
        x=z['tokens'].astype(np.float32);ids=z['vid'];mask=z['mask'];time=z['time']
    position=np.full((len(ids),int(ids.max())+1),-1,np.int32)
    t,s=np.nonzero(mask);position[t,ids[t,s]]=s
    take=position[np.arange(len(ids)-1)[:,None],np.maximum(ids[1:],0)]
    before=np.take_along_axis(x[:-1],np.maximum(take,0)[...,None],axis=1)
    valid=(take>=0)&mask[1:]&(before[...,18]<.5)&(before[...,15]>0)
    error=residuals(before,x[1:])['endpoint_acceleration'];v=error[valid].astype(np.float64);ab=np.abs(v)
    index=np.argwhere(valid&(np.abs(error)>.2))[:8]
    return dict(path=str(path),sha256=hashlib.sha256(data).hexdigest(),contexts=len(v),sum=float(v.sum()),abs_sum=float(ab.sum()),
        square_sum=float((v*v).sum()),maximum=float(ab.max(initial=0)),over_point2=int((ab>.2).sum()),over_point5=int((ab>.5).sum()),
        examples=[dict(time=float(time[t+1]),slot=int(s),residual_m=float(error[t,s]),
                       before=before[t,s,[15,16,17,18]].tolist(),after=x[t+1,s,[15,16,17,18]].tolist()) for t,s in index])


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--roots',type=Path,nargs='+',required=True);ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--workers',type=int,default=4);a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    train=set(range(1001,1025))|set(range(1049,1061));paths=[]
    for root in a.roots:
        for path in sorted(root.rglob('rl_transitions.npz')):
            if int(path.parents[2].name.split('_')[1]) in train:paths.append(path)
    records=[]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for result in pool.map(one,paths,chunksize=1):
            records.append(result)
            if len(records)%100==0:print(json.dumps(dict(episodes=len(records),total=len(paths))),flush=True)
    total={k:sum(r[k] for r in records) for k in ('contexts','sum','abs_sum','square_sum','over_point2','over_point5')}
    total.update(maximum=max(r['maximum'] for r in records),episodes=len(records))
    total.update(mean=total['sum']/total['contexts'],mae=total['abs_sum']/total['contexts'],mse=total['square_sum']/total['contexts'])
    report=dict(scope='Complete original and policy factual training pools; all 36 training seeds, no development or blind data',
        summary=total,episodes=records,source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__),Path(__file__).with_name('wmrl_audit_motion_consistency.py'))})
    a.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');print(json.dumps(total),flush=True)


if __name__=='__main__':main()
