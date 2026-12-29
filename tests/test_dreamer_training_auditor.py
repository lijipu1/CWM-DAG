"""Fault injection for the read-only training auditor."""
import importlib.util
import json
from pathlib import Path
import numpy as np
import pytest

spec=importlib.util.spec_from_file_location('auditor',Path(__file__).parents[1]/'scripts/wmrl_audit_active_training.py')
auditor=importlib.util.module_from_spec(spec);spec.loader.exec_module(auditor)


def dump(p,value):p.write_text(json.dumps(value))


@pytest.fixture
def run(tmp_path):
    col=tmp_path/'collect';upd=tmp_path/'update';col.mkdir();upd.mkdir()
    dump(tmp_path/'protocol.json',dict(parent_checkpoint_sha256='parent',parent_joint_updates=512,
        updates_per_iteration=2,batch_size=1,batch_length=1,train_seeds=[1001]))
    np.savez(col/'replay.npz',control=np.array([[1,0],[1,0]]),
        executed_residual=np.zeros((2,2,2)),executed_gate=np.zeros((2,2)),residual=np.zeros((2,2,2)),
        costs=np.array([[0,0,0],[1,0,0]]),reward=np.array([0,-.02]),
        is_first=[True,False],is_last=[False,True],is_terminal=[False,True])
    dump(col/'replay.json',dict(behavior_checkpoint_sha256='parent',mode='train',seed=1001,
        interaction_valid=True,hdv_action_slots=0,frames=2,terminal=True,truncation=False,
        pair_supervision_passed=False,termination_reason='all_arrived'))
    (upd/'checkpoint.pkl').write_bytes(b'fixed fixture checkpoint')
    sha=auditor.digest(upd/'checkpoint.pkl')
    groups={k:dict(arrays=1,changed=1,delta_l2=.1) for k in ('enc','dyn','rew','con','pol','val')}
    dump(upd/'update_audit.json',dict(before={'updates':512},after={'updates':514},
        context_records_refreshed=2,replay=[dict(path=str(col/'replay.npz'),sha256=auditor.digest(col/'replay.npz'))],
        checkpoint_sha256=sha,groups=groups))
    (upd/'updates.jsonl').write_text('\n'.join(json.dumps(dict(update=i,metrics={'loss':1})) for i in (513,514)))
    dump(tmp_path/'training_progress.json',[dict(iteration=1,collection=str(col),update=str(upd),checkpoint_sha256=sha)])
    return tmp_path


def test_zero_action_and_failed_performance_are_not_structural_errors(run):
    result=auditor.diagnose(run)
    assert result['integrity_passed'] and not result['review_findings']
    assert result['items'][0]['action_diagnostics']['nonzero_requested_slots']==0


def test_archived_bytes_can_be_audited_with_metadata_at_the_original_path(run):
    from src.wmrl.replay_storage_contract import RECORDED_REPLAY_PATH
    parent = run/'inherited'
    parent.mkdir()
    path = parent/'replay.npz'
    path.write_bytes(b'archived training episode')
    dump(parent/'replay.json', dict(mode='train', seed=1001))
    entry = dict(path=str(path), sha256=auditor.digest(path))
    spec = auditor.read(run/'protocol.json')
    dump(run/'protocol.json', dict(spec, initial_replay=[entry], replay_identity_contract=RECORDED_REPLAY_PATH))
    audit_path = run/'update/update_audit.json'
    audit = auditor.read(audit_path)
    audit['replay'].insert(0,entry)
    audit['context_episodes_restored'] = 1
    dump(audit_path,audit)
    assert auditor.diagnose(run)['integrity_passed']
    target = run/'archived-bytes'
    path.rename(target)
    path.symlink_to(target)
    assert auditor.diagnose(run)['integrity_passed']
    target.write_bytes(b'wrong episode')
    issues = {record['code'] for record in auditor.diagnose(run)['hard_findings']}
    assert 'invalid_inherited_replay' in issues


def test_complete_learning_does_not_hide_physical_safety_failure(run):
    dump(run/'collect/comparison.json',dict(controlled=dict(collision_count=2,teleport_count=1)))
    result=auditor.diagnose(run)
    assert result['integrity_passed']  # Real failed experience remains usable.
    assert not result['observed_training_safety_passed']
    assert result['safety_findings'][0]['findings']==dict(collision_count=2,teleport_count=1)


def test_auditor_checks_teacher_variant_reaches_actual_training_seed(run):
    path=run/'protocol.json';config=auditor.read(path)
    config.update(train_seeds=list(range(1001,1025))+list(range(1049,1061)),
                  seed_selection_contract='variant_families_v1')
    dump(path,config)
    path=run/'training_progress.json';rows=auditor.read(path)
    rows[0].update(stage=3,scenario_variant=0,global_episode=109,seed=1001,
                   seed_selection='mixed_stage_variant_seed_family')
    dump(path,rows)
    assert auditor.diagnose(run)['integrity_passed']
    rows[0]['scenario_variant']=1;dump(path,rows)
    codes={x['code'] for x in auditor.diagnose(run)['hard_findings']}
    assert 'curriculum_seed_selection_mismatch' in codes


def test_stale_policy_and_eval_leakage_are_detected(run):
    p=run/'collect/replay.json';meta=auditor.read(p)
    meta.update(behavior_checkpoint_sha256='old',mode='eval',seed=1070);dump(p,meta)
    result=auditor.diagnose(run)
    codes={f['code'] for f in result['hard_findings']}
    assert {'stale_or_wrong_behavior_checkpoint','replay_split_violation'}<=codes


def test_dropped_update_is_detected(run):
    p=run/'update/updates.jsonl';p.write_text(json.dumps(dict(update=514,metrics={'loss':1})))
    assert any(f['code']=='missing_or_mislabeled_updates' for f in auditor.diagnose(run)['hard_findings'])


def test_plateau_calls_for_diagnosis_without_fabricated_implementation_failure(run):
    row=dict(stage=0,passed=False,training_episodes=12,mean_icv_gain_vs_zero=-.1)
    dump(run/'development_curve.json',[row,dict(row,training_episodes=24)])
    result=auditor.diagnose(run)
    assert result['integrity_passed']
    assert result['review_findings'][0]['code']=='consecutive_development_failures'


def test_continuation_cannot_drop_inherited_experience_or_posterior(run):
    old=run/'inherited';old.mkdir()
    (old/'replay.npz').write_bytes(b'inherited experience')
    dump(old/'replay.json',dict(mode='train',seed=1001))
    spec=auditor.read(run/'protocol.json')
    inherited=dict(path=str(old/'replay.npz'),sha256=auditor.digest(old/'replay.npz'))
    dump(run/'protocol.json',dict(spec,initial_replay=[inherited]))
    codes={x['code'] for x in auditor.diagnose(run)['hard_findings']}
    assert 'valid_replay_dropped_or_unexpected_replay_added' in codes
    assert 'inherited_posterior_context_not_restored' in codes
    path=run/'update/update_audit.json';audit=auditor.read(path)
    audit['replay'].insert(0,inherited);audit['context_episodes_restored']=1
    dump(path,audit)
    assert auditor.diagnose(run)['integrity_passed']


def test_development_review_respects_current_shield_and_repair_boundary(run):
    path=run/'protocol.json';config=auditor.read(path)
    config.update(observed_occupancy_guard=True,swept_footprint_guard=True,
                  qualification_since_episode=170)
    dump(path,config)
    path=run/'collect/replay.json';meta=auditor.read(path)
    meta.update(observed_occupancy_guard=True,swept_footprint_guard=True)
    dump(path,meta)
    dump(run/'collect/gap_config.json',dict(observed_occupancy_guard=True,swept_footprint_guard=True))
    row=dict(stage=2,passed=False,training_episodes=159,mean_icv_gain_vs_zero=-.1,
             observed_occupancy_guard=True,swept_footprint_guard=False)
    history=[row,dict(row,training_episodes=170,swept_footprint_guard=True),
             dict(row,training_episodes=182,swept_footprint_guard=True)]
    dump(run/'development_curve.json',history)
    result=auditor.diagnose(run)
    assert result['integrity_passed'] and not result['review_findings']
    assert result['development_nodes']==3 and result['compatible_development_nodes']==1
    history.append(dict(row,training_episodes=194,swept_footprint_guard=True))
    dump(run/'development_curve.json',history)
    result=auditor.diagnose(run)
    assert result['integrity_passed']
    assert result['development_nodes']==4 and result['compatible_development_nodes']==2
    assert result['review_findings'][0]['checkpoints']==[182,194]
    assert auditor.read(run/'development_curve.json')==history


def test_moving_handback_lock_checks_collector_and_applied_shield_independently(run):
    p=run/'protocol.json'
    dump(p,dict(auditor.read(p),moving_handback_dependency_lock=True))
    gap=run/'collect/gap_config.json'
    dump(gap,dict(handback_dependency_lock=True,handback_dependency_lock_stopped_exempt=False))
    codes={v['code'] for v in auditor.diagnose(run)['hard_findings']}
    assert 'behavior_handback_dependency_contract_mismatch' in codes
    assert 'moving_handback_dependency_lock_not_applied_at_collection' in codes
    p=run/'collect/replay.json'
    dump(p,dict(auditor.read(p),moving_handback_dependency_lock=True))
    dump(gap,dict(handback_dependency_lock=True,handback_dependency_lock_stopped_exempt=True))
    assert auditor.diagnose(run)['integrity_passed']


@pytest.mark.parametrize('has_local_history', [True, False])
def test_development_review_uses_the_runs_approach_profile(run, has_local_history):
    config_path = run / 'protocol.json'
    config = auditor.read(config_path)
    row = dict(stage=2, passed=False, mean_icv_gain_vs_zero=-.03,
               approach_profile='capped_speed_v2')
    history = [dict(row, training_episodes=356), dict(row, training_episodes=368),
               dict(row, training_episodes=380),
               dict(row, training_episodes=392, approach_profile='legacy_v1', passed=True)]
    config.update(approach_profile='capped_speed_v2', qualification_since_episode=356,
                  initial_history=history[:1] if has_local_history else history)
    dump(config_path, config)
    if has_local_history:
        dump(run / 'development_curve.json', history)
    result = auditor.diagnose(run)
    assert result['integrity_passed']
    assert result['development_nodes'] == 4
    assert result['compatible_development_nodes'] == 2
    assert result['review_findings'][0]['checkpoints'] == [368, 380]


def test_preconflict_hold_traces_are_verified_against_runner_and_physical_config(run):
    p=run/'protocol.json'
    dump(p,dict(auditor.read(p),preconflict_hold_guard=True))
    dump(run/'collect/gap_config.json',dict(preconflict_hold_guard=False))
    codes={v['code'] for v in auditor.diagnose(run)['hard_findings']}
    assert {'behavior_preconflict_hold_contract_mismatch','preconflict_hold_guard_not_applied_at_collection'} <= codes
    p=run/'collect/replay.json'
    dump(p,dict(auditor.read(p),preconflict_hold_guard=True))
    dump(run/'collect/gap_config.json',dict(preconflict_hold_guard=True))
    assert auditor.diagnose(run)['integrity_passed']
