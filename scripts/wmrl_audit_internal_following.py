#!/usr/bin/env python3
"""Measure censored-distance following edges against independent SUMO positions.

Retain every observation in the original72 training teachers. Full causal
progress is the proposed input; CSV lane positions are reference labels only.
No model, controller, reward definition, or acceptance gate is changed.
"""
from pathlib import Path
from types import SimpleNamespace
import argparse,csv,hashlib,json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from scripts.wmrl_atomic_json import write
from scripts.wmrl_audit_lane_geometry import lane_contract
from scripts.wmrl_audit_observed_time_loss import same_quantized_speed
from src.wmrl import arrivals as A,path_progress as P,graph as G


def audit(teacher):
    pair=Path(teacher['pair']);runtime=pair/'controlled/runtime'
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    for name,digest in teacher['input_sha256'].items():
        if sha(Path(name))!=digest:raise ValueError('Independent position evidence changed')
    with np.load(runtime/'rl_transitions.npz') as z:
        d={k:z[k] for k in ('time','tokens','mask','vid','lane','controllable')}
    raw=d['tokens'].astype(np.float32);mask=d['mask'];ctrl=d['controllable']
    registry=json.loads((runtime/'rl_vehicle_ids.json').read_text())
    lookup=A.canonical_lane_lookup(json.loads((runtime/'rl_contract.json').read_text())['lane_ids'])
    lane=np.where(d['lane']>=0,lookup[np.maximum(d['lane'],0)],-1)
    progress=P.trajectory(raw,mask,d['vid']);names,geometry,_,_=lane_contract()
    measured=np.zeros(mask.shape,np.float64);matched=np.zeros(mask.shape,bool)
    times={int(round(float(t)*5)):i for i,t in enumerate(d['time'])}
    slots=[{registry[int(d['vid'][t,s])]:int(s) for s in np.flatnonzero(mask[t])} for t in range(len(raw))]
    with (pair/'controlled/vehicle_trajectory.csv').open() as stream:
        for row in csv.DictReader(stream):
            t=times.get(int(round(float(row['simulation_time'])*5)))
            if t is None:continue
            s=slots[t].get(row['vehicle_id'])
            if s is None:continue
            if matched[t,s] or not same_quantized_speed(raw[t,s,16],float(row['speed'])):
                raise ValueError('Duplicate or misaligned current observation')
            matched[t,s]=True
            connection=geometry.connection_for(SimpleNamespace(lane_id=row['lane_id'],movement_id=row['movement_id']))
            if connection.from_lane!=names[lane[t,s]]:raise ValueError('Physical path identity changed')
            if raw[t,s,18]<=.5:measured[t,s]=-float(row['distance_to_stop_line'])
            elif row['lane_id'] in geometry.by_internal:
                c=geometry.by_internal[row['lane_id']]
                measured[t,s]=c.offsets[c.internal.index(row['lane_id'])]+float(row['lane_position'])
            elif row['edge_id']==connection.outgoing_edge:measured[t,s]=connection.path_length+float(row['lane_position'])
            else:raise ValueError('Missing independent path coordinate')
    if not np.array_equal(matched,mask):raise ValueError('An observation was omitted')
    totals=dict(observations=int(mask.sum()),known_pair_edges=0,reference_follow_edges=0,
        old_missing_edges=0,old_false_edges=0,proposed_missing_edges=0,proposed_false_edges=0,
        changed_edges=0,changed_frames=0,hdv_receiver_edges=0,controlled_icv_to_hdv_edges=0,
        both_inside_changed_edges=0,unknown_edges_changed=0)
    for lo in range(0,len(raw),32):
        hi=lo+32;x=raw[lo:hi];m=mask[lo:hi];l=lane[lo:hi];p=progress[lo:hi];c=ctrl[lo:hi]
        old=G.relations(x,m,c,np,l,lane_geometry=True,noncooperative_obstacles=True)[2]>0
        valid=m[:,:,None]&m[:,None,:]&(l[:,:,None]==l[:,None,:])&~np.eye(m.shape[-1],dtype=bool)
        known=(p[...,1]>.5);pairs=valid&known[:,:,None]&known[:,None,:]
        future=valid&P.following_order(p,x)
        truth=(measured[lo:hi,None,:]>measured[lo:hi,:,None])&pairs
        delta=(future!=old)&valid
        totals['known_pair_edges']+=int(pairs.sum());totals['reference_follow_edges']+=int(truth.sum())
        for name,value in [('old',old),('proposed',future)]:
            totals[name+'_missing_edges']+=int((truth&~value).sum())
            totals[name+'_false_edges']+=int((value&~truth&pairs).sum())
        totals['changed_edges']+=int(delta.sum());totals['changed_frames']+=int(delta.any((1,2)).sum())
        totals['hdv_receiver_edges']+=int((delta&(x[:,:,None,14]>.5)).sum())
        totals['controlled_icv_to_hdv_edges']+=int((delta&(x[:,:,None,14]>.5)&(c[:,None,:]>0)).sum())
        totals['both_inside_changed_edges']+=int((delta&(x[:,:,None,18]>.5)&(x[:,None,:,18]>.5)).sum())
        totals['unknown_edges_changed']+=int((delta&~pairs).sum())
    return dict(pair=str(pair),totals=totals)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--position-proof',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    proof=json.loads(a.position_proof.read_text())
    if proof['status']!='complete' or len(proof['teachers'])!=72 or proof['unknown_inside_contexts']!=0:
        raise ValueError('Complete original independent position audit required')
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    sources=[Path(__file__),a.position_proof,ROOT/'scripts/wmrl_atomic_json.py',ROOT/'scripts/wmrl_audit_lane_geometry.py',
        ROOT/'scripts/wmrl_audit_observed_time_loss.py',*sorted((ROOT/'src/wmrl').glob('*.py')),
        ROOT/'src/control/conflict_gap_controller.py',*[ROOT/p for p in G.geometry_contract()['sha256']]]
    hashes={str(p.resolve()):sha(p) for p in sources}
    report=dict(status='running',scope=__doc__,source_sha256=hashes,teachers=[],model_changed=False,
        development_used=False,blind_used=False,formal_acceptance_evaluated=False)
    write(a.output,report)
    try:
        for teacher in proof['teachers']:
            row=audit(teacher);report['teachers'].append(row);write(a.output,report)
            print(json.dumps(dict(teachers=len(report['teachers']),**row['totals'])),flush=True)
        report['totals']={k:sum(r['totals'][k] for r in report['teachers']) for k in report['teachers'][0]['totals']}
        if any(sha(p)!=h for p,h in hashes.items()):raise ValueError('Diagnostic sources changed')
        report['status']='complete';write(a.output,report)
    except BaseException as error:
        report.update(status='failed',error=repr(error));write(a.output,report);raise


if __name__=='__main__':main()
