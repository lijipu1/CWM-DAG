#!/usr/bin/env python3
"""Account for every previous-substep plan context without a logged plan row.

Observation types and current controllability are reported, without imputing
unrecorded plans or claiming a timing reconstruction for these contexts.
"""
from pathlib import Path
import argparse,hashlib,json,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.wmrl_atomic_json import write


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--proof',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    proof=json.loads(a.proof.read_text())
    if proof['status']!='complete' or proof['completed_teachers']!=72:raise ValueError('Complete72-teacher timing evidence required')
    hashes=dict(proof['source_sha256'])
    for p in [a.proof,Path(__file__),ROOT/'scripts/wmrl_atomic_json.py']:hashes[str(p.resolve())]=sha(p)
    if any(sha(p)!=h for p,h in hashes.items()):raise ValueError('Frozen timing evidence changed')
    rows=[];totals={}
    for item in proof['results']:
        runtime=Path(item['pair'])/'controlled/runtime';registry=json.loads((runtime/'rl_vehicle_ids.json').read_text())
        with np.load(runtime/'rl_transitions.npz') as z:d={k:z[k] for k in ('time','tokens','mask','vid','controllable')}
        keys=set()
        with (runtime/'plan_log.jsonl').open() as stream:
            for line in stream:
                r=json.loads(line);keys.add((int(round(r['simulation_time']*5)),r['vehicle_id']))
        counts={}
        for frame,slot in zip(*np.nonzero(d['mask']&(d['tokens'][...,21]>.5))):
            if (int(round(float(d['time'][frame])*5))-1,registry[int(d['vid'][frame,slot])]) in keys:continue
            x=d['tokens'][frame,slot]
            flags=x[12:15]>.5
            if flags.sum()!=1:raise ValueError('Ambiguous observed vehicle type')
            name=('icv','native_icv','hdv')[int(np.argmax(flags))]
            name+='__controllable' if d['controllable'][frame,slot] else '__not_controllable'
            counts[name]=counts.get(name,0)+1;totals[name]=totals.get(name,0)+1
        if sum(counts.values())!=item['counts']['missing_labels']:raise ValueError('Missing-context count did not reproduce')
        rows.append(dict(pair=item['pair'],counts=counts))
    if sum(totals.values())!=proof['totals']['missing_labels']:raise ValueError('Incomplete missing-context accounting')
    if any(sha(p)!=h for p,h in hashes.items()):raise ValueError('Evidence changed during read')
    report=dict(status='complete',scope=__doc__,source_sha256=hashes,counts=totals,results=rows,
        completed_teachers=72,missing_contexts=sum(totals.values()),model_updated=False,labels_imputed=False)
    write(a.output,report);print(json.dumps(dict(status='complete',counts=totals)))


if __name__=='__main__':main()
