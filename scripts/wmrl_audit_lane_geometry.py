#!/usr/bin/env python3
"""Compare movement aggregation with the full CGC physical-lane geometry.

Read-only: no graph, model, controller or acceptance gate is changed. Legal
yielding edges are compared separately from geometric conflict edges.
"""
from pathlib import Path
from types import SimpleNamespace
import argparse,hashlib,json,sys,xml.etree.ElementTree as ET
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from src.wmrl import graph as G,arrivals as A
from src.wmrl.obs import MOVES
from src.control.conflict_gap_controller import _JunctionGeometry


def lane_contract():
    net=ROOT/'data/sumo/chongqing_full.net.xml'
    lanes={l.get('id'):l for e in ET.parse(net).getroot().findall('edge') for l in e.findall('lane')}
    api=SimpleNamespace(getLength=lambda k:float(lanes[k].get('length')),
        getMaxSpeed=lambda k:float(lanes[k].get('speed')),
        getShape=lambda k:[tuple(map(float,p.split(','))) for p in lanes[k].get('shape').split()],
        getWidth=lambda k:float(lanes[k].get('width','3.2')))
    movements=json.loads((ROOT/'data/metadata/movement_map.json').read_text());movements['source']=str(net)
    geometry=_JunctionGeometry(project_root=ROOT,movement_map=movements,libsumo=SimpleNamespace(lane=api),junction_id='82')
    names=A.physical_lanes();conflict=np.zeros((len(names),len(names)),np.float32);yielding=np.zeros_like(conflict)
    for i,a in enumerate(names):
        for j,b in enumerate(names):
            if i==j:continue
            ca,cb=geometry.connections[a],geometry.connections[b]
            conflict[i,j]=float((a,b) in geometry.conflicts)
            yielding[i,j]=float(geometry.yields(ca,cb) and not geometry.yields(cb,ca))
    return names,geometry,conflict,yielding


def exact_relations(raw,mask,ctrl,lane,conflict,yielding):
    if np.any((mask>0)&((lane<0)|(lane>=len(conflict)))):raise ValueError('Canonical lane required for every observed entity')
    ix=np.maximum(lane,0);valid=mask[:,None]*mask[None,:]*(1-np.eye(len(mask)))
    c=conflict[ix[:,None],ix[None,:]]*valid;y=yielding[ix[:,None],ix[None,:]]*valid
    return c*ctrl[:,None]*ctrl[None,:],np.maximum(y,c*(1-ctrl[None,:])),c,y


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--windows',type=Path,nargs='+',required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    names,geometry,conflict,yielding=lane_contract();old=G.geometry_contract()
    movement=np.array([MOVES.index(geometry.connections[n].movement) for n in names])
    oldc=old['conflict'][movement[:,None],movement[None,:]];oldy=old['yields'][movement[:,None],movement[None,:]]
    differences=[dict(a=names[i],b=names[j],old_conflict=int(oldc[i,j]),exact_conflict=int(conflict[i,j]),
                      old_yield=int(oldy[i,j]),exact_yield=int(yielding[i,j]))
                 for i,j in zip(*np.nonzero((oldc!=conflict)|(oldy!=yielding)))]
    held={1006,1012,1018,1024,1054,1060};opportunities={};manifests={};fit_cases=0
    for root in a.windows:
        manifest=root/'manifest.json';manifests[str(manifest)]=hashlib.sha256(manifest.read_bytes()).hexdigest()
        for row in json.loads(manifest.read_text()):
            if row['seed'] in held:continue
            fit_cases+=1;path=root/row['path']
            if hashlib.sha256(path.read_bytes()).hexdigest()!=row['sha256']:raise ValueError('Window bytes changed')
            with np.load(path) as z:frame={k:z[k][row['intervention_frame']-row['start']] for k in ('x','mask','ctrl','lane')}
            key=(row['seed'],row['flow'],row['penetration'],row['intervention_frame'])
            if key in opportunities:
                for k,v in frame.items():
                    if not np.array_equal(v,opportunities[key][k]):raise ValueError('Same initial opportunity has different observations')
            else:opportunities[key]=frame
    records=[];total={k:dict(old=0,exact=0,removed=0,added=0,affected_opportunities=0) for k in ('cooperative','statutory','conflict','yield')}
    for key,frame in sorted(opportunities.items()):
        raw,mask,ctrl,lane=[frame[k].astype(np.int32 if k=='lane' else np.float32) for k in ('x','mask','ctrl','lane')]
        legacy=G.relations(raw,mask,ctrl,np,lane);actual=exact_relations(raw,mask,ctrl,lane,conflict,yielding)
        rows={}
        for name,before,after in zip(total,[legacy[0],legacy[1],legacy[3],legacy[4]],actual):
            counts=dict(old=int(before.sum()),exact=int(after.sum()),removed=int(((before>0)&(after==0)).sum()),added=int(((before==0)&(after>0)).sum()))
            rows[name]=counts
            for k,v in counts.items():total[name][k]+=v
            total[name]['affected_opportunities']+=int(counts['removed']+counts['added']>0)
        records.append(dict(seed=key[0],flow=key[1],penetration=key[2],intervention_frame=key[3],edges=rows))
    sources=[Path(__file__),ROOT/'src/wmrl/graph.py',ROOT/'src/wmrl/arrivals.py',ROOT/'src/control/conflict_gap_controller.py',
             ROOT/'data/metadata/movement_map.json',ROOT/'data/metadata/junction_82_conflict_zones.json',ROOT/'data/sumo/chongqing_full.net.xml']
    report=dict(scope='unique fitting-pool initial opportunities; no outcome selection; no model or graph mutation',
                fitting_cases=fit_cases,unique_opportunities=len(opportunities),physical_lane_names=names,
                static_differences=differences,totals=total,opportunities=records,manifest_sha256=manifests,
                source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
                performance_improvement_evaluated=False,legal_yield_edges_removed=total['yield']['removed'])
    a.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:report[k] for k in ('fitting_cases','unique_opportunities','totals')}),flush=True)


if __name__=='__main__':main()
