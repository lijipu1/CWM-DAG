#!/usr/bin/env python3
"""Check physical support for observed departures in all original72 teachers.

Use the independently validated causal position estimate and real controller
exit geometry. End-of-recording frames are right censored, not departures.
This is a measurement audit; no survival probability or controller is changed.
"""
from pathlib import Path
import argparse,json,sys
import xml.etree.ElementTree as ET
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from scripts.wmrl_atomic_json import write
from scripts.wmrl_audit_reward_training_fit import sha
from scripts.wmrl_audit_lane_geometry import lane_contract
from scripts.wmrl_audit_internal_progress import recover_progress
from src.wmrl import arrivals as A


def measure(raw,mask,vid,lane,position,known,lengths,extra,outgoing_lengths=None):
    current=mask[:-1]>0
    continues=((vid[:-1,:,None]==vid[1:,None,:])&(mask[1:,None,:]>0)).any(-1)
    departed=current&~continues
    # Observations also end when the first outgoing edge ends. It may be
    # shorter than CGC's rear-clearance extension (e.g. edge30 is only5.61m).
    # The shortest compatible outgoing lane is a conservative support bound;
    # do not use future lane choice to refine it.
    extension=extra if outgoing_lengths is None else np.minimum(extra,np.asarray(outgoing_lengths))[np.maximum(lane[:-1],0)]
    remaining=np.asarray(lengths)[np.maximum(lane[:-1],0)]+extension-position[:-1]
    # Conservative upper travel bound: final capped speed over the whole step.
    # Original raw speed quantization and validated path error get 0.03m slack.
    upper=.4*np.minimum(raw[:-1,:,16].astype(float)*14+3*.4,16.8)
    possible=(remaining<=upper+.03)&known[:-1]
    impossible=(remaining>upper+.03)&known[:-1]&current
    return dict(contexts=int(current.sum()),departures=int(departed.sum()),
        unknown_departures=int((departed&~known[:-1]).sum()),
        physically_impossible_departures=int((departed&impossible).sum()),
        physically_impossible_contexts=int(impossible.sum()),
        physically_possible_contexts=int((possible&current).sum()),
        outside_departures=int((departed&(raw[:-1,:,18]<=.5)).sum()),
        violation_margin_m=(remaining-upper)[departed&impossible].tolist(),
        right_censored_entities=int(mask[-1].sum()))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--position-proof',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    proof=json.loads(a.position_proof.read_text())
    if proof['status']!='complete' or len(proof['teachers'])!=72 or proof['unknown_inside_contexts']!=0:
        raise ValueError('Complete independently validated positions required')
    names,geometry,_,_=lane_contract();lengths=np.array([geometry.connections[n].path_length for n in names])
    edges={e.get('id'):e for e in ET.parse(ROOT/'data/sumo/chongqing_full.net.xml').getroot().findall('edge')}
    outgoing=np.array([min(float(l.get('length')) for l in edges[geometry.connections[n].outgoing_edge].findall('lane')) for n in names])
    files=[Path(__file__),a.position_proof,ROOT/'scripts/wmrl_audit_lane_geometry.py',
        ROOT/'scripts/wmrl_audit_internal_progress.py',ROOT/'scripts/wmrl_atomic_json.py',ROOT/'scripts/wmrl_audit_reward_training_fit.py',
        ROOT/'src/control/conflict_gap_controller.py',ROOT/'src/wmrl/arrivals.py',
        ROOT/'data/metadata/movement_map.json',ROOT/'data/metadata/junction_82_conflict_zones.json',ROOT/'data/sumo/chongqing_full.net.xml']
    hashes={str(p.resolve()):sha(p) for p in files}
    result=dict(status='running',scope=__doc__,source_sha256=hashes,teachers=[],
        interval_s=.4,maximum_acceleration_mps2=3.,maximum_speed_mps=16.8,position_slack_m=.03,
        exit_support='path length + min(rear clearance extension, shortest compatible outgoing edge lane)',
        physical_lanes=list(names),internal_lengths_m=lengths.tolist(),outgoing_lengths_m=outgoing.tolist(),
        model_updated=False,formal_acceptance_evaluated=False)
    write(a.output,result)
    try:
        for teacher in proof['teachers']:
            pair=Path(teacher['pair']);runtime=pair/'controlled/runtime'
            paths=[runtime/'rl_transitions.npz',runtime/'rl_contract.json']
            for p in paths:
                if sha(p)!=teacher['input_sha256'][str(p)]:raise ValueError('Observed evidence changed')
            audit=runtime/'conflict_gap_audit.json';config=json.loads(audit.read_text())['config']
            extra=config['vehicle_length_m']+config['conflict_buffer_m']
            hashes[str(audit)]=sha(audit)
            lookup=A.canonical_lane_lookup(json.loads(paths[1].read_text())['lane_ids'])
            with np.load(paths[0]) as z:d={k:z[k] for k in ('time','tokens','mask','vid','lane')}
            if not np.allclose(np.diff(d['time']),.4,rtol=0,atol=1e-4):raise ValueError('Different observation clock')
            lane=np.where(d['lane']>=0,lookup[np.maximum(d['lane'],0)],-1)
            pos,known=recover_progress(d['tokens'],d['mask'],d['vid'])
            row=measure(d['tokens'],d['mask'],d['vid'],lane,pos,known,lengths,extra,outgoing)
            row.update(pair=str(pair),exit_clearance_m=extra);result['teachers'].append(row)
            write(a.output,result);print(json.dumps(dict(teachers=len(result['teachers']),**row)),flush=True)
        totals={k:sum(r[k] for r in result['teachers']) for k in result['teachers'][0]
            if k not in ('pair','violation_margin_m','exit_clearance_m')}
        margins=[v for r in result['teachers'] for v in r['violation_margin_m']]
        if any(sha(p)!=h for p,h in hashes.items()):raise ValueError('Diagnostic source changed')
        result.update(status='complete',totals=totals,maximum_violation_margin_m=max(margins,default=0))
        write(a.output,result)
    except BaseException as error:
        result.update(status='failed',error=repr(error));write(a.output,result);raise


if __name__=='__main__':main()
