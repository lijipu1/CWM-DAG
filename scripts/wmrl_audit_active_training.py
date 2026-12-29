#!/usr/bin/env python3
"""Read-only diagnosis of joint training; performance failures are not code errors."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


def read(path):return json.loads(Path(path).read_text())


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024**2),b''):h.update(chunk)
    return h.hexdigest()


def diagnose(run):
    run=Path(run).resolve();spec=read(run/'protocol.json');rows=read(run/'training_progress.json')
    hard=[];review=[];items=[];safety=[]
    previous=spec['parent_checkpoint_sha256'];expected=spec['parent_joint_updates']
    from src.wmrl.replay_storage_contract import replay_identity_inputs
    location = Path.resolve if replay_identity_inputs(spec) is None else Path.absolute
    inherited={location(Path(e['path'])):e['sha256'] for e in spec.get('initial_replay',[])}
    for path,sha in inherited.items():
        meta=read(path.with_suffix('.json'))
        if digest(path)!=sha or meta['mode']!='train' or meta['seed'] not in spec['train_seeds']:
            hard.append(dict(iteration=0,code='invalid_inherited_replay',path=str(path)))
    expected_replay=set(inherited)
    critical=('enc','dyn','rew','con','pol','val')
    zero_streak={k:0 for k in critical}
    prefix=list(spec.get('initial_progress',[]))
    for row in rows:
        col=Path(row['collection']);update=Path(row['update'])
        meta=read(col/'replay.json');audit=read(update/'update_audit.json');index=row['iteration']
        def check(ok,code):
            if not ok:hard.append(dict(iteration=index,code=code))
        check(meta['behavior_checkpoint_sha256']==previous,'stale_or_wrong_behavior_checkpoint')
        check(meta['mode']=='train' and meta['seed'] in spec['train_seeds'],'replay_split_violation')
        from src.wmrl.policy_streams import LEGACY, valid_training_record
        check(valid_training_record(meta,spec.get('policy_rng_contract',LEGACY),row.get('global_episode')),
            'training_exploration_stream_mismatch')
        if spec.get('seed_selection_contract')=='variant_families_v1':
            from src.wmrl.mastery_resume import select_training_seed
            selected,reason=select_training_seed(spec['train_seeds'],row['stage'],
                row['scenario_variant'],prefix,row['global_episode'])
            check(row['seed']==meta['seed']==selected and row.get('seed_selection')==reason,
                'curriculum_seed_selection_mismatch')
        check(meta['interaction_valid'] and meta['hdv_action_slots']==0,'invalid_interaction_or_hdv_authority')
        gap_path = col / 'gap_config.json'
        for key, default in (('rl_priority_order', 'legacy_v2'), ('native_hold_handback_guard', False),
                             ('native_service_delay_s', 0.0)):
            expected_contract = spec.get(key, default)
            check(meta.get(key, default) == expected_contract, 'behavior_' + key + '_mismatch')
            if gap_path.is_file() or expected_contract != default:
                check(gap_path.is_file() and read(gap_path).get(key, default) == expected_contract,
                      key + '_not_applied_at_collection')
        from src.wmrl.safety_pause import safety_findings
        if (col/'comparison.json').exists():
            found=safety_findings(col)
            if found:safety.append(dict(iteration=index,collection=str(col),findings=found))
        check(meta.get('swept_footprint_guard',False)==spec.get('swept_footprint_guard',False),
            'behavior_swept_footprint_contract_mismatch')
        if spec.get('swept_footprint_guard',False):
            check(read(col/'gap_config.json').get('swept_footprint_guard') is True,
                'swept_footprint_guard_not_applied_at_collection')
        preconflict_hold=spec.get('preconflict_hold_guard',False)
        check(meta.get('preconflict_hold_guard',False)==preconflict_hold,
            'behavior_preconflict_hold_contract_mismatch')
        if preconflict_hold:
            check(read(col/'gap_config.json').get('preconflict_hold_guard') is True,
                'preconflict_hold_guard_not_applied_at_collection')
        moving_lock=spec.get('moving_handback_dependency_lock',False)
        check(meta.get('moving_handback_dependency_lock',False)==moving_lock,
            'behavior_handback_dependency_contract_mismatch')
        if moving_lock:
            gap=read(col/'gap_config.json')
            check(gap.get('handback_dependency_lock') is True and gap.get('handback_dependency_lock_stopped_exempt') is True,
                'moving_handback_dependency_lock_not_applied_at_collection')
        check(meta.get('observed_occupancy_guard',False)==spec.get('observed_occupancy_guard',False),
            'behavior_occupancy_contract_mismatch')
        if spec.get('observed_occupancy_guard',False):
            check(read(col/'gap_config.json').get('observed_occupancy_guard') is True,
                'occupancy_guard_not_applied_at_collection')
        check(audit['before']['updates']==expected,'optimizer_counter_discontinuity')
        expected+=spec['updates_per_iteration']
        check(audit['after']['updates']==expected,'joint_update_count_mismatch')
        check(audit['context_records_refreshed']==spec['updates_per_iteration']*spec['batch_size']*spec['batch_length'],
            'posterior_replay_not_refreshed')
        admitted={location(Path(v['path'])):v['sha256'] for v in audit['replay']}
        expected_replay.add(col/'replay.npz')
        check(set(admitted)==expected_replay,'valid_replay_dropped_or_unexpected_replay_added')
        check(all(admitted.get(path)==sha for path,sha in inherited.items()),'inherited_replay_identity_changed')
        if inherited:
            check(audit.get('context_episodes_restored')==len(expected_replay)-1,
                'inherited_posterior_context_not_restored')
        check(col/'replay.npz' in admitted,'new_interaction_not_admitted')
        check(admitted.get(col/'replay.npz')==digest(col/'replay.npz'),'replay_digest_mismatch')
        check(digest(update/'checkpoint.pkl')==audit['checkpoint_sha256']==row['checkpoint_sha256'],
            'checkpoint_digest_mismatch')
        metrics=[json.loads(s) for s in (update/'updates.jsonl').read_text().splitlines()]
        check([m['update'] for m in metrics]==list(range(audit['before']['updates']+1,expected+1)),
            'missing_or_mislabeled_updates')
        check(all(np.isfinite(v) for m in metrics for v in m['metrics'].values()),'nonfinite_metrics')
        for key in critical:
            group=audit['groups'][key]
            check(group['arrays']>0 and np.isfinite(group['delta_l2']),'missing_or_nonfinite_'+key)
            zero_streak[key]=zero_streak[key]+1 if group['changed']==0 else 0
            if zero_streak[key]==2:
                review.append(dict(iteration=index,code='two_blocks_no_'+key+'_parameter_change',
                    meaning='Investigate optimizer/loss routing; do not equate a single zero gradient with broken learning'))
        with np.load(col/'replay.npz') as z:
            control=z['control'].astype(bool);executed=z['executed_residual'];gate=z['executed_gate']
            check(np.all(executed[~control]==0) and np.all(gate[~control]==0),'physical_authority_violation')
            check(np.max(np.abs(executed))<=1,'physical_action_bounds_violation')
            check(np.allclose(executed[control],np.clip(z['residual'][control],-1,1),atol=1e-6,rtol=0),
                'request_projection_mismatch')
            check(np.isfinite(z['reward']).all() and np.isfinite(z['costs']).all(),'nonfinite_reward')
            calculated=-.02*(z['costs'][:,0]+.25*z['costs'][:,1]+z['costs'][:,2])
            check(np.allclose(z['reward'],calculated,atol=1e-6,rtol=1e-5),'online_reward_contract_mismatch')
            check(len(z['reward'])==meta['frames'] and z['is_first'][0] and z['is_last'][-1],
                'trajectory_boundary_mismatch')
            check(bool(z['is_terminal'][-1])==meta['terminal'] and not z['is_terminal'][:-1].any(),
                'termination_semantics_mismatch')
            check(not (meta['truncation'] and z['is_terminal'][-1]),'truncation_mislabeled_terminal')
            active=int(control.sum());nonzero=int(np.any(executed[control]!=0,axis=-1).sum())
            # Zero residual can be optimal in free flow: this is diagnostic only.
            effect=dict(controllable_slots=active,nonzero_requested_slots=nonzero,
                mean_abs_projected_action=float(np.abs(executed[control]).mean()) if active else None,
                projection_clip_fraction=float((np.abs(z['residual'][control])>1).mean()) if active else None)
        items.append(dict(iteration=index,seed=meta['seed'],frames=meta['frames'],updates=expected,
            pair_passed=meta['pair_supervision_passed'],termination_reason=meta['termination_reason'],
            action_diagnostics=effect,parameter_deltas={k:audit['groups'][k]['delta_l2'] for k in critical}))
        previous=audit['checkpoint_sha256']
        prefix.append(row)
    history_path=run/'development_curve.json'
    history=read(history_path) if history_path.is_file() else spec.get('initial_history', [])
    from src.wmrl.mastery_resume import qualification_history
    compatible_history=qualification_history(history,
        spec.get('observed_occupancy_guard',False),
        spec.get('swept_footprint_guard',False),spec.get('qualification_since_episode',0),
        moving_handback_dependency_lock=spec.get('moving_handback_dependency_lock',False),
        preconflict_hold_guard=spec.get('preconflict_hold_guard',False),
        rl_priority_order=spec.get('rl_priority_order', 'legacy_v2'),
        native_hold_handback_guard=spec.get('native_hold_handback_guard', False),
        native_service_delay_s=spec.get('native_service_delay_s', 0.0),
        approach_profile=spec.get('approach_profile', 'legacy_v1'))
    # Preserve every historical failure, but compare learning under one physical
    # contract. The curriculum runner already uses this same repair boundary.
    if len(compatible_history)>=2:
        a,b=compatible_history[-2:]
        if a['stage']==b['stage'] and not a['passed'] and not b['passed']:
            review.append(dict(code='consecutive_development_failures',
                checkpoints=[a['training_episodes'],b['training_episodes']],
                gains=[a['mean_icv_gain_vs_zero'],b['mean_icv_gain_vs_zero']],
                meaning='Inspect action effectiveness, shielding, credit and value learning before extending budget; not proof of a code defect'))
    return dict(time=time.strftime('%Y-%m-%d %H:%M:%S %z'),run=str(run),
        snapshot_episodes=len(items),joint_updates=expected,hard_findings=hard,review_findings=review,
        integrity_passed=not hard,safety_findings=safety,observed_training_safety_passed=not safety,
        items=items,development_nodes=len(history),
        compatible_development_nodes=len(compatible_history),
        audit_is_readonly=True,performance_success_claimed=False)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    result=diagnose(a.run)
    with a.output.open('x') as f:json.dump(result,f,indent=2,ensure_ascii=False,allow_nan=False)
    print(json.dumps({k:result[k] for k in ('snapshot_episodes','joint_updates','integrity_passed','hard_findings','safety_findings','review_findings')},ensure_ascii=False))
    raise SystemExit(2 if result['hard_findings'] or result['safety_findings'] else 0)


if __name__=='__main__':main()
