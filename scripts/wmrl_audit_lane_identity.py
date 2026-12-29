#!/usr/bin/env python3
"""Join recorded controller lane labels with actual SUMO physical lane traces."""
from pathlib import Path
from types import SimpleNamespace
import argparse,collections,csv,hashlib,json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from scripts.wmrl_audit_lane_geometry import lane_contract
from src.wmrl import arrivals as A


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--teachers',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    names,geometry,_,_=lane_contract();summary=collections.Counter();pairs=collections.Counter();examples={};sources={};seeds=set()
    topology_counts=collections.Counter();topology_pairs=collections.Counter()
    for path in sorted(a.teachers.glob('f*/penetration_*/seed_*/controlled/vehicle_trajectory.csv')):
        seed=int(path.parents[1].name.split('_')[1])
        if seed in {1006,1012,1018,1024,1054,1060}:continue
        runtime=path.parent/'runtime';seeds.add(seed)
        sources[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
        with path.open() as f:observed={(round(float(r['simulation_time']),1),r['vehicle_id']):r for r in csv.DictReader(f)}
        registry=json.loads((runtime/'rl_vehicle_ids.json').read_text());lookup=A.canonical_lane_lookup(json.loads((runtime/'rl_contract.json').read_text())['lane_ids'])
        with np.load(runtime/'rl_transitions.npz') as z:replay={k:z[k] for k in ('time','vid','mask','lane','tokens')}
        previous={}
        for t,time in enumerate(replay['time']):
            for slot in np.flatnonzero(replay['mask'][t]):
                name=registry[replay['vid'][t,slot]];row=observed.get((round(float(time),1),name))
                if row is None:raise ValueError('Missing physical trajectory observation')
                connection=names[lookup[replay['lane'][t,slot]]]
                direct=geometry.connection_for(SimpleNamespace(lane_id=row['lane_id'],movement_id=row['movement_id']))
                if direct.from_lane!=connection:raise ValueError('Recorded lane label differs from live controller mapping')
                resolved=geometry.topology_connection_for(SimpleNamespace(lane_id=row['lane_id'],movement_id=row['movement_id'])).from_lane
                choices=geometry._topology.candidates(row['movement_id'],row['lane_id']) if geometry._topology else ()
                certainty='internal' if row['lane_id'] in geometry.by_internal else 'unique' if len(choices)==1 else 'ambiguous' if choices else 'unresolved'
                topology_counts[certainty]+=1
                if resolved!=connection:
                    topology_counts['changed_contexts']+=1
                    topology_pairs[row['movement_id']+'/'+row['lane_id']+': '+connection+' -> '+resolved]+=1
                state=dict(time=float(time),physical_lane=row['lane_id'],edge=row['edge_id'],connection=connection,
                    resolved_connection=resolved,inside=bool(replay['tokens'][t,slot,18]>.5),distance_m=float(replay['tokens'][t,slot,15])*100)
                old=previous.get(name);previous[name]=state;summary['contexts']+=1
                if old is None or abs(state['time']-old['time']-.4)>1e-4:continue
                category=('inside' if old['inside'] else 'approach')+' -> '+('inside' if state['inside'] else 'approach')
                kind='same_physical_lane' if old['physical_lane']==state['physical_lane'] else 'same_edge_lane_change' if old['edge']==state['edge'] else 'edge_transition'
                if old['resolved_connection']!=resolved:topology_counts[category+'/'+kind]+=1
                if old['connection']==connection:continue
                summary[category+'/'+kind]+=1;pairs[old['physical_lane']+' -> '+state['physical_lane']]+=1
                if len(examples.setdefault(category+'/'+kind,[]))<12:
                    examples[category+'/'+kind].append(dict(source=str(path),vehicle_id=name,before=old,after=state))
        summary['episodes']+=1
        print(json.dumps(dict(episodes=summary['episodes'],contexts=summary['contexts'])),flush=True)
    report=dict(scope='all 60 fitting-seed teacher episodes; every live policy observation matched to SUMO trace; no optimization',
        seeds=sorted(seeds),counts=dict(summary),physical_transition_pairs=dict(pairs),examples=examples,source_trajectories_sha256=sources,
        topology_counts=dict(topology_counts),topology_changed_contexts=dict(topology_pairs),
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),ROOT/'src/control/conflict_gap_controller.py',ROOT/'src/control/lane_topology.py',ROOT/'src/wmrl/arrivals.py']})
    a.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');print(json.dumps(report['counts']),flush=True)


if __name__=='__main__':main()
