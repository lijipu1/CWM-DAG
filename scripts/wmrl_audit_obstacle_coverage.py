#!/usr/bin/env python3
"""Measure missing physical graph links in verified training interventions.

This counts direct input visibility, not total causal influence: another vehicle
can relay information indirectly. Future endpoint motion is descriptive only.
"""
from pathlib import Path
import argparse,hashlib,json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from scripts.wmrl_atomic_json import write
from src.wmrl import graph as G,arrivals as A
from src.wmrl.fork_credit import TRAIN
HELD={1006,1012,1018,1024,1054,1060}


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--responses',type=Path,nargs='+',required=True);ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    origins={};results=[];hashes={};input_hashes={}
    for p in [Path(__file__),ROOT/'src/wmrl/graph.py',ROOT/'src/wmrl/arrivals.py']:
        hashes[str(p.relative_to(ROOT))]=digest(p)
    report=dict(status='running',source_sha256=hashes,input_sha256=input_hashes,development_used=False,blind_used=False,
        model_fitted=False,actor_trained=False,joint_qualified=False,
        scope='Direct initial HDV visibility to first-step changed managed ICV actions; all training cases retained; endpoint motion is descriptive only')
    write(a.output,report)
    for root in a.responses:
        protocol=json.loads((root/'protocol.json').read_text());summary=json.loads((root/'summary.json').read_text())
        if summary['failures'] or summary['submitted']!=summary['completed']:raise ValueError('Incomplete source')
        for done_path in sorted((root/'train').rglob('done.json')):
            done=json.loads(done_path.read_text());pair=Path(done['pair']);seed=int(pair.name.split('_')[1])
            if seed not in TRAIN or not all(done['validation'].values()):raise ValueError('Require verified training input')
            contract=pair/'controlled/runtime/rl_contract.json'
            lanes=A.canonical_lane_lookup(json.loads(contract.read_text())['lane_ids'])
            source=done_path.parent/'forks.jsonl'
            for path in (done_path,contract,source):input_hashes[str(path)]=digest(path)
            with source.open() as stream:
                for line in stream:
                    record=json.loads(line);teacher=next(r for r in record['branches'] if r['option']=='teacher')
                    initial=teacher['policy_forecast_trace'][0]
                    raw=np.asarray(initial['x'],np.float32);mask=np.asarray(initial['mask'],np.float32)
                    ctrl=np.asarray(initial['ctrl'],np.float32);lane=np.asarray(initial['lane'],np.int32)
                    lane=np.where(lane>=0,lanes[np.maximum(lane,0)],-1);G.validate_canonical_lanes(raw,mask,lane)
                    old=G.relations(raw,mask,ctrl,np,lane,lane_geometry=True)
                    new=G.relations(raw,mask,ctrl,np,lane,lane_geometry=True,noncooperative_obstacles=True)
                    missing=(new[1]>old[1])&(raw[:,14,None]>0)&(ctrl[None,:]>0)
                    if np.any(missing&((old[0]>0)|(old[2]>0))):raise ValueError('Expected absent original direct visibility')
                    key=str(pair.resolve())+'@'+str(record['fork_time'])
                    count=dict(hdv_receivers=int(np.sum((raw[:,14]>0)&(mask>0))),missing_pairs=int(missing.sum()),
                        missing_receivers=int(missing.any(1).sum()),near100m_missing_pairs=int(np.sum(missing&(raw[:,15,None]<=1)&(raw[None,:,15]<=1))))
                    if key in origins and origins[key]!=count:raise ValueError('Repeated origin graph changed')
                    origins[key]=count
                    ids=initial['ids']
                    if len(ids)!=int(mask.sum()) or not np.all(mask[:len(ids)]==1):raise ValueError('Unexpected identity layout')
                    ref=teacher['policy_forecast_trace'][20];reference={name:ref['x'][i] for i,name in enumerate(ref['ids'])}
                    for branch in record['branches']:
                        if branch['option']=='teacher':continue
                        if branch['option'] not in protocol['options']:raise ValueError('Unknown option')
                        start=branch['policy_forecast_trace'][0]
                        if start['ids']!=ids or start['x']!=initial['x']:raise ValueError('Branch origin differs')
                        changed=np.any(np.asarray(start['action'])!=np.asarray(initial['action']),axis=-1)&(ctrl>0)
                        affected=missing[:,changed].any(1)
                        end=branch['policy_forecast_trace'][20];target={name:end['x'][i] for i,name in enumerate(end['ids'])}
                        motion=common=asymmetric=departed=0;distance_sq=speed_sq=0.
                        for i in np.flatnonzero(affected):
                            name=ids[i];both=name in reference and name in target
                            if both:
                                common+=1;d=(target[name][15]-reference[name][15])*100;v=(target[name][16]-reference[name][16])*14
                                motion+=int(abs(d)>.1 or abs(v)>.1);distance_sq+=d*d;speed_sq+=v*v
                            elif (name in reference)!=(name in target):asymmetric+=1
                            else:departed+=1
                        results.append(dict(source=str(root),origin=key,seed=seed,held_training_seed=seed in HELD,option=branch['option'],
                            changed_controlled_senders=int(changed.sum()),directly_unseen_hdv_receivers=int(affected.sum()),
                            endpoint_common=common,endpoint_motion_over_resolution=motion,endpoint_asymmetric_presence=asymmetric,
                            endpoint_both_departed=departed,endpoint_distance_effect_squared_m2=distance_sq,endpoint_speed_effect_squared_m2ps2=speed_sq))
            print(json.dumps(dict(source=str(root),files=len(input_hashes)//3,cases=len(results),origins=len(origins))),flush=True)
    totals={}
    for split,rows in [('all',results),('fit',[r for r in results if not r['held_training_seed']]),('held_training',[r for r in results if r['held_training_seed']])]:
        totals[split]=dict(cases=len(rows),cases_with_changed_sender=sum(r['changed_controlled_senders']>0 for r in rows),
            cases_with_unseen_hdv=sum(r['directly_unseen_hdv_receivers']>0 for r in rows),
            **{name:sum(r[name] for r in rows) for name in ('directly_unseen_hdv_receivers','endpoint_common','endpoint_motion_over_resolution',
                'endpoint_asymmetric_presence','endpoint_both_departed','endpoint_distance_effect_squared_m2','endpoint_speed_effect_squared_m2ps2')})
    if any(digest(ROOT/n)!=h for n,h in hashes.items()):raise ValueError('Audit source changed')
    report.update(status='complete',origins=origins,results=results,totals=totals,
        unique_origins=len(origins),origins_with_missing_hdv=sum(v['missing_receivers']>0 for v in origins.values()))
    write(a.output,report);print(json.dumps(dict(totals=totals,origins=len(origins),origins_with_missing_hdv=report['origins_with_missing_hdv'])),flush=True)


if __name__=='__main__':main()
