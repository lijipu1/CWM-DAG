#!/usr/bin/env python3
"""Check observed ownership persistence against every actual controller config.

Read-only training-pool evidence. Vehicle IDs align observations only; neither
future ownership nor ID values are prediction features or filtering criteria.
"""
from pathlib import Path
import argparse,hashlib,json
import numpy as np


def summarize(x,mask,vid):
    frame,slot=np.nonzero(mask);ids=vid[frame,slot];order=np.argsort(ids,kind='stable')
    ids=ids[order];frame=frame[order];raw=x[frame,slot[order]]
    same=(ids[1:]==ids[:-1]);adjacent=same&(np.diff(frame)==1)
    native=raw[:,13]>.5;managed=raw[:,12]>.5;identity=managed|native
    return dict(observed_pairs=int(same.sum()),continuous_pairs=int(adjacent.sum()),
        native_followups=int((same&native[:-1]).sum()),
        native_to_managed=int((same&native[:-1]&managed[1:]).sum()),
        identity_changes=int((same&(identity[1:]!=identity[:-1])).sum()),
        managed_to_native=int((same&managed[:-1]&native[1:]).sum()))


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--certificate',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    before=json.loads(a.certificate.read_text())
    if before['episodes']!=2592:raise ValueError('Full factual training pool required')
    sources=[];totals={};configs={}
    for row in before['sources']:
        p=Path(row['path']);digest=hashlib.sha256(p.read_bytes()).hexdigest()
        if digest!=row['sha256']:raise ValueError('Replay changed')
        cfg=p.parent/'conflict_gap_audit.json';data=cfg.read_bytes();record=json.loads(data)
        if record['config']['reversible_handback'] is not False:raise ValueError('Irreversible ownership unsupported by actual controller config')
        configs[str(cfg)]=hashlib.sha256(data).hexdigest()
        with np.load(p) as z:r=summarize(z['tokens'],z['mask'],z['vid'])
        for k,v in r.items():totals[k]=totals.get(k,0)+v
        sources.append(dict(path=str(p),sha256=digest,**r))
        if len(sources)%288==0:print(json.dumps(dict(episodes=len(sources),totals=totals)),flush=True)
    result=dict(scope='Complete factual training pool, including same-entity returns after observation gaps; actual configs checked. No model changed or qualified.',
        episodes=len(sources),totals=totals,actual_configs=configs,sources=sources,
        source_sha256={str(Path(__file__).name):hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
    a.output.write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()
