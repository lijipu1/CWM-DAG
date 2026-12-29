#!/usr/bin/env python3
"""Audit whether existing causal tokens recover the previous CGC plan time.

All72 training teachers are included. Planner log times are reference labels
only; reconstruction uses the preceding observed speed/path position, current
plan_delay and static geometry/configuration. No model, features or controller
are changed. This checks reservation timing, not the complete executed command
or sufficiency of the latent state. Missing log labels remain counted.
"""
from pathlib import Path
import argparse, hashlib, json, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.wmrl_audit_lane_geometry import lane_contract
from scripts.wmrl_atomic_json import write
from src.wmrl import arrivals as A,path_progress as PP
from src.control.conflict_gap_controller import _travel_time


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def statistics(values):
    values=np.asarray(values,np.float64)
    return dict(count=len(values),bias_s=float(values.mean()) if len(values) else None,
        rmse_s=float(np.sqrt(np.mean(values**2))) if len(values) else None,
        absolute_error_quantiles_s=np.quantile(np.abs(values),[.5,.9,.99,1]).tolist() if len(values) else [],
        over_point01_s=int((np.abs(values)>.01).sum()),over_point1_s=int((np.abs(values)>.1).sum()))


def audit(entry):
    pair=Path(entry['pair']);runtime=pair/'controlled/runtime'
    for name,digest in entry['input_sha256'].items():
        if sha(pair/name)!=digest:raise ValueError('Changed source teacher: '+name)
    files=[runtime/n for n in ('rl_transitions.npz','rl_vehicle_ids.json','rl_contract.json','plan_log.jsonl','conflict_gap_audit.json')]
    hashes={str(p):sha(p) for p in files}
    cfg=json.loads(files[-1].read_text())['config']
    names,geometry,_,_=lane_contract()
    with np.load(files[0]) as z:d={k:z[k] for k in ('time','tokens','mask','vid','lane')}
    registry=json.loads(files[1].read_text());contract=json.loads(files[2].read_text())
    lookup=A.canonical_lane_lookup(contract['lane_ids'])
    if not np.allclose(np.diff(d['time']),.4,rtol=0,atol=1e-4):raise ValueError('Different policy clock')
    progress=PP.trajectory(d['tokens'],d['mask'],d['vid'])
    logs={}
    with files[3].open() as f:
        for line in f:
            row=json.loads(line);key=(int(round(row['simulation_time']*5)),row['vehicle_id'])
            if key in logs:raise ValueError('Duplicate planner label')
            logs[key]=row
    groups={k:[] for k in ('free_flow','entry','approach_entry','inside_entry','clipped_negative_entry','clipped_upper_entry','unclipped_entry')}
    counts=dict(observations=int(d['mask'].sum()),planned_contexts=0,matched_labels=0,missing_labels=0,
        missing_previous_observation=0,unknown_path_origin=0,negative_delay_clipped=0,upper_delay_clipped=0)
    previous={}
    for t in range(len(d['time'])):
        slots=np.flatnonzero(d['mask'][t]);current={int(d['vid'][t,s]):int(s) for s in slots}
        for slot in slots:
            raw=d['tokens'][t,slot]
            if raw[21]<=.5:continue
            counts['planned_contexts']+=1;identity=int(d['vid'][t,slot])
            if not t or identity not in previous:counts['missing_previous_observation']+=1;continue
            old=previous[identity];position=progress[t-1,old]
            if position[1]<=.5:counts['unknown_path_origin']+=1;continue
            label=logs.get((int(round(float(d['time'][t-1])*5)),registry[identity]))
            if label is None:counts['missing_labels']+=1;continue
            counts['matched_labels']+=1
            prior=d['tokens'][t-1,old];recorded_lane=int(d['lane'][t-1,old])
            if recorded_lane<0 or recorded_lane>=len(lookup):raise ValueError('Missing recorded previous lane')
            lane=int(lookup[recorded_lane])
            if lane<0 or lane>=len(names):raise ValueError('Missing canonical previous lane')
            conn=geometry.connections[names[lane]]
            free=float(d['time'][t-1])+_travel_time(max(0.,conn.hold_point-float(position[0])*100),
                float(prior[16])*14,cfg['icv_plan_acceleration_mps2'],cfg['maximum_speed_mps'])
            predicted_entry=free+float(raw[20])*10
            error=predicted_entry-label['planned_entry_time'];gap=label['planned_entry_time']-label['free_flow_entry_time']
            groups['free_flow'].append(free-label['free_flow_entry_time']);groups['entry'].append(error)
            groups['inside_entry' if prior[18]>.5 else 'approach_entry'].append(error)
            if gap<-.001:
                counts['negative_delay_clipped']+=1;group='clipped_negative_entry'
            elif gap>30.001:
                counts['upper_delay_clipped']+=1;group='clipped_upper_entry'
            else:group='unclipped_entry'
            groups[group].append(error)
        previous=current
    if sum(counts[k] for k in ('matched_labels','missing_labels','missing_previous_observation','unknown_path_origin'))!=counts['planned_contexts']:
        raise ValueError('Incomplete planned-context accounting')
    if any(sha(p)!=h for p,h in hashes.items()):raise ValueError('Teacher changed during read')
    return dict(pair=str(pair),seed=entry['seed'],counts=counts,groups=groups,input_sha256=hashes)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--measurements',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--workers',type=int,default=2);a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    measurements=json.loads(a.measurements.read_text());entries=measurements['results']
    allowed=set(range(1001,1025))|set(range(1049,1061))
    if measurements['status']!='complete' or len(entries)!=72 or {r['seed'] for r in entries}!=allowed:
        raise ValueError('Complete original72 training teachers required')
    files=[Path(__file__),a.measurements,ROOT/'scripts/wmrl_audit_lane_geometry.py',ROOT/'scripts/wmrl_atomic_json.py',
        ROOT/'src/wmrl/arrivals.py',ROOT/'src/wmrl/path_progress.py',ROOT/'src/wmrl/graph.py',ROOT/'src/wmrl/obs.py',
        ROOT/'src/control/conflict_gap_controller.py',ROOT/'data/metadata/movement_map.json',
        ROOT/'data/metadata/junction_82_conflict_zones.json',ROOT/'data/sumo/chongqing_full.net.xml']
    hashes={str(p.resolve()):sha(p) for p in files}
    result=dict(status='running',scope=__doc__,source_sha256=hashes,completed_teachers=0,development_used=False,
        blind_used=False,model_updated=False,actor_trained=False,joint_qualified=False,
        target_precision='Planner log entry/free-flow times are rounded to0.001s; causal tokens are float32.',results=[])
    write(a.output,result);groups={};totals={}
    try:
        with ProcessPoolExecutor(a.workers) as pool:
            for row in pool.map(audit,entries):
                for k,v in row['counts'].items():totals[k]=totals.get(k,0)+v
                for k,v in row['groups'].items():groups.setdefault(k,[]).extend(v)
                hashes.update(row['input_sha256']);row['groups']={k:statistics(v) for k,v in row['groups'].items()}
                result['results'].append(row);result['completed_teachers']+=1;write(a.output,result)
                print(json.dumps(dict(teachers=result['completed_teachers'],pair=row['pair'],entry=row['groups']['entry'])),flush=True)
        if any(sha(p)!=h for p,h in hashes.items()):raise ValueError('Frozen source changed')
        result.update(status='complete',totals=totals,groups={k:statistics(v) for k,v in groups.items()},
            frozen_files_verified=len(hashes));write(a.output,result)
    except BaseException as exc:
        result.update(status='failed',error=repr(exc));write(a.output,result);raise


if __name__=='__main__':main()
