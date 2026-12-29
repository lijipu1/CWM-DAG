#!/usr/bin/env python3
"""Extract reward histories from every verified fitting-pool full intervention.

Retains neutral/harmful outcomes and unfinished vehicles. Six response-held
training seeds are excluded. No finite-window return becomes a reward label.
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse,hashlib,json,multiprocessing as mp,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from scripts.wmrl_fit_causal_rewards import extract
from src.wmrl.sequence_data import verified_training_contract

TRAIN=set(range(1001,1025))|set(range(1049,1061))
HELD={1006,1012,1018,1024,1054,1060}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--sources',type=Path,nargs='+',required=True)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--workers',type=int,default=4)
    a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    a.output.mkdir(parents=True)
    selected=[];manifests={};inputs={};excluded=0
    for root in a.sources:
        path=root/'manifest.json';data=path.read_bytes();rows=json.loads(data)
        manifests[str(root)]=dict(sha256=hashlib.sha256(data).hexdigest(),cases=len(rows))
        if len({r['case_id'] for r in rows})!=len(rows):raise ValueError('Duplicate source cases')
        for row in rows:
            if row['seed'] not in TRAIN or row['unobserved']!=0:raise ValueError('Unverified fitting population')
            pair=Path(row['path'])
            if not pair.resolve().is_relative_to(root.resolve()):raise ValueError('Manifest escapes its source')
            comp=json.loads((pair/'paired_comparison.json').read_text())
            if comp.get('artifact_kind')!='counterfactual_supervised_replay_v1' or not verified_training_contract(comp):
                raise ValueError('Only verified complete intervention replays are accepted')
            if row['seed'] in HELD:excluded+=1;continue
            selected.append(pair)
            for name in ('paired_comparison.json','paired_vehicle_deltas.csv','controlled/runtime/rl_transitions.npz',
                         'controlled/runtime/rl_vehicle_ids.json','controlled/runtime/rl_contract.json'):
                p=pair/name;inputs[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
    if not selected or len(set(selected))!=len(selected):raise ValueError('Missing/duplicate source paths')
    sources=[Path(__file__),ROOT/'scripts/wmrl_fit_causal_rewards.py',ROOT/'src/wmrl/causal_features.py',ROOT/'src/wmrl/sequence_data.py']
    hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    protocol=dict(kind='verified_full_intervention_reward_cache_v1',manifests=manifests,cases=len(selected),
        excluded_response_held_cases=excluded,seeds=sorted({int(p.name.split('_')[1]) for p in selected}),
        all_fitting_cases_retained=True,outcome_filtering=False,formal_acceptance_evaluated=False,
        source_sha256=hashes,input_sha256=inputs,rows=None)
    (a.output/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    tasks=[(str(p),5000+i,[],[],True,True,False) for i,p in enumerate(selected)]
    rows=[]
    with ProcessPoolExecutor(a.workers,mp_context=mp.get_context('spawn')) as pool:
        for i,row in enumerate(pool.map(extract,tasks,chunksize=2)):
            rows.append(row)
            if (i+1)%96==0:print(json.dumps(dict(extracted=i+1,total=len(tasks))),flush=True)
    cache={k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
    if np.any(cache['selection_weight']) or np.any(cache['audit_weight']):raise ValueError('Evaluation labels in training cache')
    np.savez_compressed(a.output/'train_cache.npz',**cache)
    protocol['rows']=len(cache['weight'])
    protocol['cache_sha256']=hashlib.sha256((a.output/'train_cache.npz').read_bytes()).hexdigest()
    if any(hashlib.sha256((ROOT/n).read_bytes()).hexdigest()!=h for n,h in hashes.items()):raise ValueError('Source changed')
    (a.output/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    print(json.dumps(dict(cases=len(selected),excluded=excluded,rows=protocol['rows'])),flush=True)


if __name__=='__main__':main()
