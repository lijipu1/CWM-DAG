#!/usr/bin/env python3
"""Read-only distance/speed consistency on every fitting intervention window."""
from pathlib import Path
import argparse,hashlib,json
import numpy as np


def residuals(before,after,dt=.4):
    old=before[...,15]*100;truth=after[...,15]*100
    v0=before[...,16]*14;v1=after[...,16]*14;a1=after[...,17]*3
    travel={'trapezoid':dt*(v0+v1)/2,'endpoint_speed':dt*v1,
            'two_substep_constant_acceleration':dt*(v0+3*v1)/4,
            'endpoint_acceleration':dt*v1-(dt/2)**2*a1}
    return {name:np.maximum(old-value,0)-truth for name,value in travel.items()}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--windows',type=Path,nargs='+',required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    held={1006,1012,1018,1024,1054,1060};values={};contexts=cases=0;manifests={}
    for root in a.windows:
        data=(root/'manifest.json').read_bytes();manifests[str(root)]=hashlib.sha256(data).hexdigest()
        for row in json.loads(data):
            if row['seed'] in held:continue
            data=(root/row['path']).read_bytes()
            if hashlib.sha256(data).hexdigest()!=row['sha256']:raise ValueError('Window changed')
            with np.load(root/row['path']) as z:
                start=row['intervention_frame']-row['start'];ix=slice(start,start+21)
                x=z['x'][ix].astype(np.float32);ids=z['vid'][ix];mask=z['mask'][ix];lane=z['lane'][ix]
            matches=(ids[1:,:,None]==ids[:-1,None,:])&(ids[1:,:,None]>=0)&(mask[:-1,None,:]>0)
            take=matches.argmax(-1);before=np.take_along_axis(x[:-1],take[...,None],axis=1)
            previous_lane=np.take_along_axis(lane[:-1],take,axis=1)
            valid=matches.any(-1)&(mask[1:]>0)&(before[...,18]<.5)&(before[...,15]>0)
            groups={'all_approach':valid,'same_lane':valid&(previous_lane==lane[1:]),
                    'changed_lane':valid&(previous_lane!=lane[1:]),
                    'unclipped_acceleration':valid&(np.abs(x[1:,...,17]+1.5)>.001)&(x[1:,...,17]<.999)}
            errors=residuals(before,x[1:]);contexts+=int(valid.sum());cases+=1
            for group,select in groups.items():
                for name,error in errors.items():values.setdefault(group,{}).setdefault(name,[]).append(error[select])
    results={}
    for group,methods in values.items():
        results[group]={}
        for name,chunks in methods.items():
            v=np.concatenate(chunks);ab=np.abs(v)
            results[group][name]=dict(contexts=len(v),mean=float(v.mean()),mae=float(ab.mean()),mse=float((v*v).mean()),
                abs_quantiles=dict(zip(['median','p95','p99','max'],map(float,np.quantile(ab,[.5,.95,.99,1])))),
                abs_over_point2_m=int((ab>.2).sum()),abs_over_point5_m=int((ab>.5).sum()))
    report=dict(scope='All fitting-pool forecast transitions only; actual data, no model changes or qualification',
        cases=cases,contexts=contexts,manifest_sha256=manifests,results=results,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    a.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');print(json.dumps(report['results']['all_approach'],indent=2))


if __name__=='__main__':main()
