#!/usr/bin/env python3
"""Check whether existing causal observations recover internal path progress.

SUMO lane-position traces are reference labels only. The candidate ledger reads
only current/past original tokens and identity bookkeeping; it is not installed
in any model or controller. All72 existing training teachers are retained.
"""
from pathlib import Path
from types import SimpleNamespace
import argparse,csv,json,sys
from concurrent.futures import ProcessPoolExecutor
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from scripts.wmrl_atomic_json import write
from scripts.wmrl_audit_reward_training_fit import sha
from scripts.wmrl_audit_observed_time_loss import same_quantized_speed
from scripts.wmrl_audit_lane_geometry import lane_contract
from src.wmrl import arrivals as A


def recover_progress(raw,mask,vid):
    progress=np.zeros(mask.shape,np.float64);known=np.zeros(mask.shape,bool);previous={}
    for frame in range(len(raw)):
        for slot in np.flatnonzero(mask[frame]):
            identity=int(vid[frame,slot]);x=raw[frame,slot];old=previous.get(identity)
            if x[18]<=.5:
                position=-float(x[15])*100;valid=True
            elif old is not None and old[0]==frame-1:
                # Same two-substep endpoint integration as the complete model.
                travel=np.clip(.4*float(x[16])*14-.04*float(x[17])*3,0,16.8*.4)
                position=old[1]+travel;valid=old[2]
            else:
                position=0.;valid=False
            progress[frame,slot]=position;known[frame,slot]=valid
            previous[identity]=(frame,position,valid)
    return progress,known


def stats(errors):
    errors=np.asarray(errors,np.float64)
    return dict(contexts=len(errors),bias_m=float(errors.mean()) if len(errors) else None,
        rmse_m=float(np.sqrt(np.mean(errors**2))) if len(errors) else None,
        absolute_error_quantiles_m=np.quantile(np.abs(errors),[.5,.9,.99,1]).tolist() if len(errors) else [],
        over_point2=int((np.abs(errors)>.2).sum()),over_one=int((np.abs(errors)>1).sum()))


def audit(entry):
    pair=Path(entry['pair']);runtime=pair/'controlled/runtime'
    for name,digest in entry['input_sha256'].items():
        if sha(pair/name)!=digest:raise ValueError('Changed teacher evidence: '+name)
    names,geometry,_,_=lane_contract()
    with np.load(runtime/'rl_transitions.npz') as z:d={k:z[k] for k in ('time','tokens','mask','vid','lane')}
    registry=json.loads((runtime/'rl_vehicle_ids.json').read_text())
    lookup=A.canonical_lane_lookup(json.loads((runtime/'rl_contract.json').read_text())['lane_ids'])
    progress,known=recover_progress(d['tokens'],d['mask'],d['vid'])
    times={int(round(float(t)*5)):i for i,t in enumerate(d['time'])}
    slots=[{registry[int(d['vid'][t,s])]:int(s) for s in np.flatnonzero(d['mask'][t])} for t in range(len(d['time']))]
    groups={k:[] for k in ('all_inside','internal_lane','outgoing_lane','icv','hdv')};matched=np.zeros(d['mask'].shape,bool)
    unknown=inside_count=0;actual_progress=[]
    with (pair/'controlled/vehicle_trajectory.csv').open() as stream:
        for row in csv.DictReader(stream):
            frame=times.get(int(round(float(row['simulation_time'])*5)))
            if frame is None:continue
            slot=slots[frame].get(row['vehicle_id'])
            if slot is None:continue
            if matched[frame,slot]:raise ValueError('Duplicate current observation')
            matched[frame,slot]=True;x=d['tokens'][frame,slot]
            if not same_quantized_speed(x[16],float(row['speed'])):raise ValueError('Mismatched observation clock')
            connection=geometry.connection_for(SimpleNamespace(lane_id=row['lane_id'],movement_id=row['movement_id']))
            if connection.from_lane!=names[lookup[d['lane'][frame,slot]]]:raise ValueError('Different controller lane contract')
            if x[18]<=.5:continue
            inside_count+=1
            if not known[frame,slot]:unknown+=1;continue
            if row['lane_id'] in geometry.by_internal:
                conn=geometry.by_internal[row['lane_id']]
                position=conn.offsets[conn.internal.index(row['lane_id'])]+float(row['lane_position']);phase='internal_lane'
            elif row['edge_id']==connection.outgoing_edge:
                position=connection.path_length+float(row['lane_position']);phase='outgoing_lane'
            else:raise ValueError('Inside observation has no actual path position')
            error=float(progress[frame,slot]-position);actual_progress.append(position)
            for key in ('all_inside',phase,'hdv' if x[14]>.5 else 'icv'):groups[key].append(error)
    if not np.array_equal(matched,d['mask']):raise ValueError('Not every policy observation was matched')
    paths=[pair/name for name in entry['input_sha256']]+[runtime/'rl_contract.json']
    return dict(pair=str(pair),contexts=int(d['mask'].sum()),inside_contexts=inside_count,
        unknown_inside_contexts=unknown,groups=groups,actual_progress=actual_progress,
        input_sha256={str(p):sha(p) for p in paths})


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--measurements',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--workers',type=int,default=2);a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    measurements=json.loads(a.measurements.read_text());entries=measurements['results']
    allowed=set(range(1001,1025))|set(range(1049,1061))
    if measurements['status']!='complete' or len(entries)!=72 or {r['seed'] for r in entries}!=allowed:
        raise ValueError('Complete original72 training teachers required')
    files=[Path(__file__),a.measurements,ROOT/'scripts/wmrl_atomic_json.py',ROOT/'scripts/wmrl_audit_reward_training_fit.py',
        ROOT/'scripts/wmrl_audit_observed_time_loss.py',ROOT/'scripts/wmrl_audit_lane_geometry.py',
        ROOT/'src/control/conflict_gap_controller.py',ROOT/'src/wmrl/arrivals.py',ROOT/'data/metadata/movement_map.json',
        ROOT/'data/metadata/junction_82_conflict_zones.json',ROOT/'data/sumo/chongqing_full.net.xml']
    hashes={str(p.resolve()):sha(p) for p in files}
    report=dict(status='running',scope=__doc__,source_sha256=hashes,development_used=False,blind_used=False,
        model_updated=False,formal_acceptance_evaluated=False,completed_teachers=0)
    write(a.output,report);results=[]
    try:
        with ProcessPoolExecutor(a.workers) as pool:
            for row in pool.map(audit,entries):
                results.append(row);report['completed_teachers']=len(results);write(a.output,report)
                print(json.dumps(dict(teachers=len(results),last_pair=row['pair'],inside=stats(row['groups']['all_inside']))),flush=True)
        combined={k:stats([e for r in results for e in r['groups'][k]]) for k in results[0]['groups']}
        positions=np.concatenate([r['actual_progress'] for r in results])
        report.update(status='complete',contexts=sum(r['contexts'] for r in results),inside_contexts=sum(r['inside_contexts'] for r in results),
            unknown_inside_contexts=sum(r['unknown_inside_contexts'] for r in results),groups=combined,
            actual_inside_progress_quantiles_m=np.quantile(positions,[0,.25,.5,.75,1]).tolist(),
            teachers=[{k:v for k,v in r.items() if k not in ('groups','actual_progress')}|{'groups':{k:stats(v) for k,v in r['groups'].items()}} for r in results])
        if any(sha(path)!=h for path,h in hashes.items()):raise ValueError('Diagnostic source changed')
        write(a.output,report)
    except BaseException as error:
        report.update(status='failed',error=repr(error));write(a.output,report);raise


if __name__=='__main__':main()
