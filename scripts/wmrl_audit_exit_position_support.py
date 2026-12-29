#!/usr/bin/env python3
"""Measure frozen departure-head errors against validated causal exit geometry.

Evaluate every transition of the original72 complete teacher episodes. Only
observed-prefix position supplies the geometric bound; next identity is a
label. This read-only diagnostic neither changes probabilities nor forecasts.
"""
from pathlib import Path
import argparse,hashlib,json,pickle,sys,time
import numpy as np


def measure(probability,departure,possible,inside):
    hard=probability>=.5
    result=dict(contexts=len(probability),departures=int(departure.sum()),
        false_departures=int((hard&~departure).sum()),missed_departures=int((~hard&departure).sum()),
        impossible_true_departures=int((departure&~possible).sum()),
        impossible_false_departures=int((hard&~departure&~possible).sum()),
        inside_impossible_false_departures=int((hard&~departure&~possible&inside).sum()),
        false_departure_probability_mass=float(probability[~departure].sum(dtype=np.float64)),
        impossible_false_probability_mass=float(probability[~departure&~possible].sum(dtype=np.float64)))
    return result


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('code','model','position-proof','support-proof','output'):
        ap.add_argument('--'+name,type=Path,required=True)
    a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    sys.path.insert(0,str(a.code.resolve()))
    from src.wmrl import causal_features as CF,causal_rewards as C,arrivals as A,path_progress as PP
    model=pickle.loads(a.model.read_bytes());params=model['params']
    if np.any(params['causal_graph_w'][...,4]) or np.any(params['causal_graph_b'][...,4]):
        raise ValueError('Nonzero graph hazard requires actual recurrent state; cannot omit it')
    proof=json.loads(a.position_proof.read_text());support=json.loads(a.support_proof.read_text())
    if proof['status']!='complete' or support['status']!='complete' or len(proof['teachers'])!=72:
        raise ValueError('Complete independently validated position/support proofs required')
    if support['totals']['physically_impossible_departures']!=0:raise ValueError('Invalid observed support')
    if [r['pair'] for r in proof['teachers']]!=[r['pair'] for r in support['teachers']]:
        raise ValueError('Different full teacher populations')
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    paths=[Path(__file__).resolve(),a.model,a.position_proof,a.support_proof,
        *sorted((a.code/'src/wmrl').glob('*.py'))]
    hashes={str(p.resolve()):sha(p) for p in paths}
    result=dict(status='running',scope=__doc__,source_sha256=hashes,teachers=[],
        hazard_graph_correction_exactly_zero=True,model_updated=False,
        formal_acceptance_evaluated=False)
    def save():
        tmp=a.output.with_suffix('.tmp');tmp.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');tmp.replace(a.output)
    save()
    try:
        lengths=np.asarray(support['internal_lengths_m']);outgoing=np.asarray(support['outgoing_lengths_m'])
        for teacher,verified in zip(proof['teachers'],support['teachers']):
            pair=Path(teacher['pair']);directory=pair/'controlled/runtime'
            replay=directory/'rl_transitions.npz';contract=directory/'rl_contract.json'
            for p in (replay,contract):
                if teacher['input_sha256'][str(p)]!=sha(p):raise ValueError('Verified episode changed')
            lookup=A.canonical_lane_lookup(json.loads(contract.read_text())['lane_ids'])
            with np.load(replay) as z:
                raw=z['tokens'].astype(np.float32);mask=z['mask'];vid=z['vid'];ctrl=z['controllable']
                lane=np.where(z['lane']>=0,lookup[np.maximum(z['lane'],0)],-1);times=z['time']
            if not np.allclose(np.diff(times),.4,rtol=0,atol=1e-4):raise ValueError('Different physical clock')
            memory=PP.trajectory(raw,mask,vid,.4)
            # Match sequence_data.episode's saved float32-clock convention.
            interval=float(np.median(np.diff(times)))
            f=CF.signed_trajectory_prefix_features(raw,mask,vid,ctrl,interval)
            measured=f['frame']<len(raw)-1;frame=f['frame'][measured];slot=f['slot'][measured]
            features=np.concatenate([f['current'][measured],f['history'][measured]],-1)
            probability=[]
            for start in range(0,len(features),2048):
                batch=features[start:start+2048]
                # Exact original complete readout. Recurrent graph contribution
                # to hazard is identically zero, asserted above; cost is unused.
                value=C.from_features(params,batch,np.ones(len(batch),np.float32),
                    np.zeros((len(batch),params['causal_graph_w'].shape[0]),np.float32),np)
                probability.extend((.5*(np.tanh(-value[1]*.5)+1)).tolist())
            probability=np.asarray(probability)
            departed=~((vid[frame+1]==vid[frame,slot,None])&mask[frame+1]).any(-1)
            known=memory[frame,slot,1]>.5;index=lane[frame,slot]
            if np.any(index<0) or not known.all():raise ValueError('Unknown measured origin/lane in validated pool')
            remaining=lengths[index]+np.minimum(verified['exit_clearance_m'],outgoing[index])-memory[frame,slot,0]*100
            maximum=.4*np.minimum(raw[frame,slot,16].astype(float)*14+3*.4,16.8)
            possible=remaining<=maximum+.03
            row=measure(probability,departed,possible,raw[frame,slot,18]>.5)
            if row['contexts']!=verified['contexts'] or row['departures']!=verified['departures'] or row['impossible_true_departures']:
                raise ValueError('Original full departure population/support not reconstructed')
            row['pair']=str(pair);result['teachers'].append(row);save()
            print(json.dumps(dict(teachers=len(result['teachers']),**row)),flush=True)
        totals={k:sum(r[k] for r in result['teachers']) for k in result['teachers'][0] if k!='pair'}
        if any(sha(p)!=h for p,h in hashes.items()):raise ValueError('Frozen diagnostic inputs changed')
        result.update(status='complete',totals=totals,finished_at=time.time());save()
    except BaseException as error:
        result.update(status='failed',error=repr(error));save();raise


if __name__=='__main__':main()
