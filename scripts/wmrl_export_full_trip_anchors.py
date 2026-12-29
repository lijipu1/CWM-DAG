#!/usr/bin/env python3
"""Export full-trip-qualified0.4s anchors through the complete existing extractor.

Only causal17-frame observations, executed actions, canonical lanes, signed
history and path memory enter the arrays. Complete future returns determine
offline eligibility only. Preserve the original bank and all failed cases in
the inventory. No Actor training, world-model bypass or LLM call occurs.
"""
from pathlib import Path
import argparse,hashlib,json,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.wmrl_atomic_json import write
from src.wmrl import fork_credit as F,obs as O


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_bank(folder):
    """Return the existing anchor_sequences list schema, without a model update."""
    folder=Path(folder);manifest=json.loads((folder/'manifest.json').read_text())
    if manifest['status']!='complete' or manifest['schema']!='verified_full_trip_single_decision_anchors_v1':
        raise ValueError('Complete versioned anchor bank required')
    if manifest['action_interval_s']!=.4 or manifest['history_dimension']!=259 or manifest['frames']!=17:
        raise ValueError('Full original causal anchor contract required')
    path=folder/'anchors.npz'
    if sha(path)!=manifest['data_sha256']:raise ValueError('Anchor arrays changed')
    if any(sha(p)!=h for p,h in manifest['source_sha256'].items()):raise ValueError('Frozen anchor evidence changed')
    with np.load(path,allow_pickle=False) as z:arrays={k:z[k] for k in z.files}
    keys={'sequence_'+k for k in ('x','mask','ctrl','lane','vid','previous','canonical_lane','reward_history','progress')}|{'action','weight'}
    if set(arrays)!=keys:raise ValueError('Missing or unexpected anchor fields')
    count=manifest['anchors'];n=O.MAX_TOKENS
    if arrays['sequence_x'].shape!=(count,17,n,O.N_FEATURES) or arrays['action'].shape!=(count,n,3) or arrays['weight'].shape!=(count,n):
        raise ValueError('Incomplete token/action shapes')
    if arrays['sequence_reward_history'].shape!=(count,17,n,259) or arrays['sequence_progress'].shape!=(count,17,n,2):
        raise ValueError('Incomplete history or path memory')
    if any(not np.isfinite(v).all() or v.shape[0]!=count for v in arrays.values()):raise ValueError('Invalid anchor arrays')
    active=arrays['weight']>0;last=arrays['sequence_x'][:,-1]
    if not np.all(active.sum(-1)==1) or np.any(active&((last[...,12]<=.5)|(last[...,13]>.5)|(last[...,14]>.5)|(arrays['sequence_ctrl'][:,-1]<=.5))):
        raise ValueError('Anchor weight is not confined to its controllable ICV')
    if np.any(arrays['weight']<0) or np.any(arrays['weight']>2):raise ValueError('Invalid existing confidence range')
    if len(set(manifest['case_ids']))!=count or len(manifest['case_ids'])!=count:raise ValueError('Changed case population')
    return [dict(sequence={k.removeprefix('sequence_'):v[i] for k,v in arrays.items() if k.startswith('sequence_')},
        action=arrays['action'][i],weight=arrays['weight'][i],case_id=cid) for i,cid in enumerate(manifest['case_ids'])]


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--inventory',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    inventory=json.loads(a.inventory.read_text())
    if inventory['status']!='complete' or inventory['total_cases']!=4968:raise ValueError('Complete unfiltered training inventory required')
    hashes=dict(inventory['source_sha256'])
    files=[a.inventory,Path(__file__),ROOT/'src/wmrl/fork_credit.py',ROOT/'src/wmrl/causal_features.py',
        ROOT/'src/wmrl/path_progress.py',ROOT/'src/wmrl/arrivals.py',ROOT/'src/wmrl/graph.py',ROOT/'src/wmrl/obs.py',ROOT/'scripts/wmrl_atomic_json.py']
    for p in files:hashes[str(p.resolve())]=sha(p)
    if any(sha(p)!=h for p,h in hashes.items()):raise ValueError('Frozen complete inventory changed')
    selected=[r for r in inventory['cases'] if r['single_decision_eligible']]
    if not selected or len(selected)!=inventory['single_decision_cases']:raise ValueError('Incorrect eligible population')
    a.output.mkdir(parents=True)
    manifest=dict(status='extracting',schema='verified_full_trip_single_decision_anchors_v1',scope=__doc__,
        source_sha256=hashes,anchors=len(selected),frames=17,action_interval_s=.4,history_dimension=259,
        case_ids=[r['case_id'] for r in selected],case_records=selected,completed=0,actor_trained=False,
        model_updated=False,formal_acceptance_evaluated=False,default_bank_replaced=False,llm_used=False,
        selection='Every full-trip-qualified0.4s training case in the fixed inventory; no development or blind labels; all original negative cases retained there',
        model_input_scope='Causal observations/action/history only; no final outcomes or native answers included in arrays')
    write(a.output/'manifest.json',manifest);anchors=[]
    try:
        for row in selected:
            if row['seed'] not in F.TRAIN or row['intervention_s']!=.4 or not row['full_trip_eligible']:
                raise ValueError('Ineligible single-action anchor')
            source=Path(row['source']);record=json.loads(source.read_text());done=json.loads((source.parent/'done.json').read_text())
            branch=next(b for b in record['branches'] if b.get('case_id')==row['case_id'])
            if branch['name']!=row['branch_name'] or branch['intervention_s']!=.4:raise ValueError('Changed action lineage')
            slot=record['observation']['ids'].index(branch['cand']);raw=np.asarray(record['observation']['x'])
            if raw[slot,12]<=.5 or record['observation']['ctrl'][slot]<=.5:raise ValueError('Candidate is not a controllable ICV')
            # Existing extractor's legacy win flag refers here to the complete
            # verified continuation window, explicitly labeled as such.
            card=dict(case_id=row['case_id'],seed=row['seed'],intervention_s=.4,verified_window_win=True,
                full_episode_win=True,label_scope='verified_entire_original_demand_continuation')
            case=dict(card=card,record=record,branch=branch,slot=slot,contract=done['action_contract'],source=str(source))
            runtime=Path(done['pair'])/'controlled/runtime'
            for name in ('rl_transitions.npz','rl_vehicle_ids.json','rl_contract.json'):
                p=runtime/name;hashes[str(p)]=sha(p)
            result=F.anchor_sequences([case],{row['case_id']:1.},.4,causal_history='signed',canonical_lanes=True,path_progress=True)
            if len(result)!=1:raise ValueError('Missing full causal extraction')
            anchors.extend(result);manifest['completed']=len(anchors);write(a.output/'manifest.json',manifest)
            print(json.dumps(dict(extracted=len(anchors),total=len(selected),case_id=row['case_id'],seed=row['seed'])),flush=True)
        arrays={'sequence_'+key:np.stack([r['sequence'][key] for r in anchors]) for key in anchors[0]['sequence']}
        arrays.update(action=np.stack([r['action'] for r in anchors]),weight=np.stack([r['weight'] for r in anchors]))
        np.savez_compressed(a.output/'anchors.npz',**arrays)
        signatures=[]
        for row in anchors:
            digest=hashlib.sha256()
            for key,value in sorted(row['sequence'].items()):
                digest.update(key.encode());digest.update(str(value.shape).encode());digest.update(value.dtype.str.encode());digest.update(value.tobytes())
            digest.update(row['action'].tobytes());signatures.append(digest.hexdigest())
        if any(sha(p)!=h for p,h in hashes.items()):raise ValueError('Frozen input changed during extraction')
        manifest.update(status='complete',data_sha256=sha(a.output/'anchors.npz'),
            sequence_action_sha256=signatures,distinct_sequence_actions=len(set(signatures)),
            seeds=sorted({r['seed'] for r in selected}),frozen_files_verified=len(hashes))
        write(a.output/'manifest.json',manifest)
        loaded=load_bank(a.output);checks=0
        for original,reloaded in zip(anchors,loaded):
            if original['case_id']!=reloaded['case_id']:raise ValueError('Round-trip case identity changed')
            for key in original['sequence']:
                np.testing.assert_array_equal(original['sequence'][key],reloaded['sequence'][key]);checks+=1
            for key in ('action','weight'):np.testing.assert_array_equal(original[key],reloaded[key]);checks+=1
        manifest['roundtrip_arrays_byte_equal']=checks;write(a.output/'manifest.json',manifest)
        print(json.dumps({k:manifest[k] for k in ['status','anchors','seeds','distinct_sequence_actions','roundtrip_arrays_byte_equal']}))
    except BaseException as exc:
        manifest.update(status='failed',error=repr(exc));write(a.output/'manifest.json',manifest);raise


if __name__=='__main__':main()
