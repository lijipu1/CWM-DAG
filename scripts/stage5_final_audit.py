#!/usr/bin/env python3
"""Independent replay, source-freeze and end-to-end parameter audit."""
from pathlib import Path
import hashlib
import json
import pickle
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
GPU=ROOT/'outputs/stage5_gpu_dreamer'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    read=lambda p:json.loads(p.read_text())
    frozen=read(GPU/'training_frozen_inputs.json')
    changes=[p for p,h in frozen['files'].items() if sha(p)!=h]
    assert not changes
    specs=read(GPU/'protocol.json');parent=Path(specs['parent_checkpoint'])
    assert sha(parent)==specs['parent_sha256']
    before=pickle.loads(parent.read_bytes());after=pickle.loads((GPU/'finetuned_checkpoint.pkl').read_bytes())
    assert after['counters']['updates']-before['counters']['updates']==4096
    groups={}
    for g in ('enc','dyn','dec','rew','con','pol','val','slowval','availability'):
        keys=[k for k in before['params'] if k.startswith(g+'/')]
        delta=sum(np.square(after['params'][k].astype(np.float64)-before['params'][k].astype(np.float64)).sum() for k in keys)**.5
        assert np.isfinite(delta) and delta>0
        groups[g]=dict(arrays=len(keys),changed=sum(not np.array_equal(before['params'][k],after['params'][k]) for k in keys),delta_l2=float(delta))
    records=[]
    names=('collision_noninferiority','teleport_noninferiority','critical_conflict_noninferiority','control_relevant_overlap_free','emergency_braking_noninferiority','trajectory_emergency_deceleration_noninferiority')
    for seed in range(1001,1009):
        folder=GPU/f'collect_s{seed}';meta=read(folder/'replay.json');comparison=read(folder/'comparison.json')
        with np.load(folder/'replay.npz') as z:
            assert not np.any(z['gate']) and not np.any(z['executed_gate'])
            np.testing.assert_array_equal(z['residual'],z['executed_residual'])
            assert not np.any(z['residual'][z['control']==0])
            p=z['residual'][...,0];delay=z['residual'][...,1]
            np.testing.assert_array_equal((p>0).sum(-1),(p<0).sum(-1))
            assert np.all(delay[p>0]<0) and np.all(delay[p<0]>0)
            expected=-.02*(z['costs']@np.array([1,.25,1],np.float32))
            error=float(np.max(np.abs(z['reward']-expected)));assert error<=1e-6
            records.append(dict(seed=seed,frames=len(p),six_safety_gates={k:comparison['supervision_gates'][k] for k in names},
                all_arrived=meta['terminal'],interaction_valid=meta['interaction_valid'],hdv_action_slots=meta['hdv_action_slots'],
                exploration_pair_count=int((p>0).sum()),paired_request_balance=True,opposite_rush_yield=True,
                reward_max_error=error,replay_sha256=sha(folder/'replay.npz')))
    report=dict(source_freeze_verified=True,source_changes=changes,source_freeze_time=frozen['time'],
        before=before['counters'],after=after['counters'],additional_updates=4096,total_group_deltas=groups,
        collection=records,pretrain_real_inference=read(GPU/'pretrain_real_smoke.json'),
        finetuned_real_inference=read(GPU/'finetuned_real_smoke.json'),parent_unchanged=True)
    (GPU/'independent_final_audit.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(additional_updates=4096,all_arrived=all(r['all_arrived'] for r in records),all_collection_safety_passed=all(all(r['six_safety_gates'].values()) for r in records))))
if __name__=='__main__':main()
