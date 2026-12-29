#!/usr/bin/env python3
"""Independent saved-artifact audit of the joint learner and real CGC requests."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import pickle
import subprocess
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def audit(run, output_name='independent_audit.json'):
    spec = read(run/'protocol.json'); status = read(run/'status.json')
    assert status['status'] == 'complete'
    manifest = read(run/'source_manifest.json')
    # Documentation or subsequent research can advance after a completed run.
    # A differing worktree file must still match the exact saved Git revision;
    # record the difference instead of mislabeling it as the code that ran.
    worktree_differences=[]
    for p,v in manifest.items():
        if (ROOT/p).is_file() and sha(ROOT/p)==v:
            continue
        frozen=subprocess.check_output(['git','show',spec['source_commit']+':'+p],cwd=ROOT)
        assert hashlib.sha256(frozen).hexdigest()==v, 'Frozen source cannot be reproduced: '+p
        worktree_differences.append(p)
    assert all(sha(ROOT/p) == v for p,v in spec['historical_weights_sha256'].items())
    checkpoint = run/'initial/checkpoint.pkl'; phases = []; replay_paths = []
    for i,seed in enumerate(spec['train_seeds']):
        collection=run/f'collect_{i:02d}_s{seed}'; meta=read(collection/'replay.json')
        assert meta['behavior_checkpoint_sha256'] == sha(checkpoint)
        assert meta['seed'] == seed and meta['mode'] == 'train'
        replay_paths.append(str(collection/'replay.npz'))
        update=run/f'update_{i:02d}'; record=read(update/'update_audit.json')
        assert [x['path'] for x in record['replay']] == replay_paths
        assert all(sha(x['path']) == x['sha256'] for x in record['replay'])
        with checkpoint.open('rb') as f: before=pickle.load(f)
        checkpoint=update/'checkpoint.pkl'
        with checkpoint.open('rb') as f: after=pickle.load(f)
        assert after['counters']['updates'] - before['counters']['updates'] == spec['updates_per_iteration']
        changed={}
        for prefix in ['enc/','dyn/','dec/','rew/','con/','pol/','val/','slowval/',
                       'enc/stat','enc/coop','enc/follow','enc/film']:
            keys=[k for k in before['params'] if k.startswith(prefix)]
            count=sum(not np.array_equal(before['params'][k],after['params'][k]) for k in keys)
            assert count > 0, prefix
            changed[prefix]=dict(arrays=len(keys),changed=count)
        logs=[json.loads(x) for x in (update/'updates.jsonl').read_text().splitlines()]
        metrics=[x['metrics'] for x in logs if x['metrics']]
        assert all(np.isfinite(list(x.values())).all() for x in metrics)
        phases.append(dict(updates=after['counters']['updates'],changed=changed,
            metrics_records=len(metrics), wrapper_metrics_delay_steps=1,
            zero_policy_loss_records=sum(x['loss/policy']==0 for x in metrics),
            last_logged_policy_loss=metrics[-1]['loss/policy'],
            last_logged_advantage_magnitude=metrics[-1]['adv_mag'],
            last_logged_residual_entropy=metrics[-1]['ent/residual']))
    execution=[]
    for directory in sorted(run.glob('collect_*'))+[run/'dev_zero',run/'dev_actor']:
        meta=read(directory/'replay.json')
        with np.load(directory/'replay.npz') as z: data={k:z[k] for k in z.files}
        assert not data['executed_residual'][data['control']==0].any()
        assert not data['executed_gate'][data['control']==0].any()
        np.testing.assert_allclose(data['reward'], -.02*(data['costs']@np.array([1,.25,1])),atol=1e-6)
        if meta['terminal']:
            assert data['is_terminal'][-1] and not data['mask'][-1].any()
            np.testing.assert_allclose(data['costs'].sum(0,dtype=np.float64),meta['completed_trip_costs'],atol=1e-4)
        else:
            assert not data['is_terminal'].any()
        assert data['is_last'].sum()==1 and data['is_last'][-1]
        # Reconstruct persistent slots independently from original CGC entity
        # logs, then compare actual requests at the simulator boundary exactly.
        with np.load(directory/'pair/controlled/runtime/rl_transitions.npz') as z:
            original={k:z[k] for k in ['vid','mask','action']}
        slots=np.full(96,-1,np.int64); checked=0
        assert len(data['reward'])==len(original['mask'])+int(meta['terminal'])
        for t,(ids,mask,actions) in enumerate(zip(original['vid'],original['mask'],original['action'])):
            live=np.flatnonzero(mask); slots[~np.isin(slots,ids[live])]=-1
            for identity in ids[live]:
                if identity not in slots: slots[np.flatnonzero(slots<0)[0]]=identity
            destination=np.array([np.flatnonzero(slots==identity)[0] for identity in ids[live]],dtype=int)
            np.testing.assert_array_equal(data['executed_residual'][t,destination].astype(np.float16),actions[live,:2])
            np.testing.assert_array_equal(np.array([0,-1,1])[data['executed_gate'][t,destination]],actions[live,2])
            checked+=len(live)
        commands=[json.loads(x) for x in (directory/'sumo_commands.jsonl').read_text().splitlines()]
        assert len(commands)==2
        assert all(cmd[cmd.index('--collision.check-junctions')+1]=='true' for cmd in commands)
        execution.append(dict(phase=directory.name,checked_vehicle_frames=checked,
            actual_uncontrollable_actions=0, natural_terminal=meta['terminal'],
            vehicles_observed=meta['vehicles_observed']))
    evaluation={}; native={}
    for label in ['dev_zero','dev_actor']:
        pair=run/label/'pair'; c=read(run/label/'comparison.json')
        e=read(pair/'controlled/episode_summary.json')
        with (pair/'paired_vehicle_deltas.csv').open() as f: rows=list(csv.DictReader(f))
        native[label]={r['vehicle_id']:(r['native_waiting_time'],r['native_time_loss']) for r in rows}
        icv=[r for r in rows if r['vehicle_type']=='ICV']; hdv=[r for r in rows if r['vehicle_type']=='HDV']
        mean=lambda rs,k:sum(float(r[k]) for r in rs)/len(rs)
        evaluation[label]=dict(vehicles=len(rows),icv=len(icv),hdv=len(hdv),
            icv_time_loss_delta_s=mean(icv,'time_loss_delta'),icv_wait_delta_s=mean(icv,'waiting_time_delta'),
            hdv_time_loss_delta_s=mean(hdv,'time_loss_delta'),
            icv_tail_count=sum(float(r['waiting_time_delta'])>2 or float(r['time_loss_delta'])>6.5 for r in icv),
            all_arrived=e['all_arrived'],departed=e['departed_count'],arrived=e['arrived_count'],pending=e['pending_depart_count'],
            collisions=c['controlled']['collision_count'],teleports=c['controlled']['teleport_count'],
            eligible_for_aggregate=c['eligible_for_aggregate'],
            terminated_early=e['training_terminated_early'],
            supervision_failure=e.get('supervision_failure'),
            failed_gates=[k for k,v in c['supervision_gates'].items() if not v])
    assert native['dev_zero']==native['dev_actor'], 'Development native pairs differ'
    result=dict(run=str(run),training_commit=spec['source_commit'],joint_updates=status['joint_updates'],
        frozen_files_verified=len(manifest),historical_weights_unchanged=True,
        current_worktree_differs_from_training_snapshot=worktree_differences,
        training_phases=phases,execution=execution,development=evaluation,
        native_pairs_equal=True,blind_test_used=False,promoted=False,
        auditor_sha256=sha(__file__))
    destination=run/output_name
    if destination.parent!=run or destination.suffix!='.json':
        raise ValueError('Audit output must be a JSON filename within the run')
    destination.write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path)
    p.add_argument('--output-name',default='independent_audit.json')
    args=p.parse_args();result=audit(args.run.resolve(),args.output_name)
    print(json.dumps({k:result[k] for k in ['joint_updates','frozen_files_verified','development']},indent=2))
