import hashlib
import json
from pathlib import Path

import pytest

from src.wmrl.mastery_curriculum import STAGES, advance
from src.wmrl.mastery_resume import (continuation, digest, select_variant, teacher_evidence,
    restore_teacher, select_training_seed, training_seed_families, qualification_history)


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


@pytest.fixture
def parent(tmp_path):
    rows = []
    replay = []
    for i in range(2):
        col = tmp_path / f'collect_{i}'
        col.mkdir()
        path = col / 'replay.npz'
        path.write_bytes(bytes([i]))
        meta = dict(mode='train', seed=1001+i, interaction_valid=True,
            hdv_action_slots=0, rl_delay_reference='admission_v3', difficulty_stage=1,
            vehicles_observed=10, recorded_costs=[2., 0., 1.],
            pair_supervision_passed=False, termination_reason='supervisor_stop')
        write(col/'replay.json', meta)
        replay.append(dict(path=str(path), sha256=digest(path)))
        rows.append(dict(iteration=i+1, stage=1, scenario_variant=i,
                         collection=str(col), checkpoint_sha256='unused'))
    checkpoint = tmp_path / 'update/checkpoint.pkl'
    checkpoint.parent.mkdir()
    checkpoint.write_bytes(b'preserved optimizer and parameters')
    rows[-1]['checkpoint_sha256'] = digest(checkpoint)
    cache = checkpoint.parent / 'context_cache'
    cache.mkdir()
    for e in replay:
        name = hashlib.sha256((e['path']+':'+e['sha256']).encode()).digest()[:12].hex()+'.npz'
        (cache/name).write_bytes(b'posterior')
    write(checkpoint.parent/'update_audit.json', dict(checkpoint_sha256=digest(checkpoint),
        after={'updates':25088}, replay=replay))
    write(tmp_path/'protocol.json', dict(curriculum=list(STAGES),train_seeds=[1001,1002],
        rl_delay_reference='admission_v3',evaluation_action='sample',mean_stress_evaluation=True,
        eval_interval=2))
    write(tmp_path/'status.json', dict(status='budget_complete',completed_training_episodes=2,
        latest_checkpoint=str(checkpoint),joint_updates=25088,stage=1,stage_training_episodes=24))
    write(tmp_path/'training_progress.json',rows)
    write(tmp_path/'development_curve.json',[dict(stage=1,passed=True,training_episodes=2,
        mean_icv_gain_vs_zero=0,mean_all_gain_vs_zero=0)])
    return tmp_path


def load(parent):
    return continuation(parent,delay_reference='admission_v3',
                        evaluation_action='sample',mean_stress=True)


def test_resume_uses_historical_metadata_and_cache_after_archive_relocation(parent):
    from src.wmrl.replay_storage_contract import RECORDED_REPLAY_PATH
    before = load(parent)
    src = Path(before['initial_replay'][0]['path'])
    blob = parent/'verified-bytes'
    src.rename(blob)
    src.symlink_to(blob)
    assert not blob.with_suffix('.json').exists()
    after = load(parent)
    assert after['replay_identity_contract'] == RECORDED_REPLAY_PATH
    assert before == after
    cache = Path(after['initial_context_cache'])
    (cache/next(iter(after['initial_context_hashes']))).unlink()
    with pytest.raises(ValueError, match='posterior cache is incomplete'):
        load(parent)


def test_continuation_preserves_failures_context_optimizer_stage_and_mastery(parent):
    before={str(p):digest(p) for p in parent.rglob('*') if p.is_file()}
    c=load(parent)
    assert c['parent_joint_updates']==25088
    assert len(c['initial_replay'])==len(c['initial_context_hashes'])==2
    assert c['initial_stage']==1 and c['initial_stage_episodes']==24
    assert c['initial_total_training_episodes']==2
    old=c['initial_history'][0]
    assert advance(1,36,c['initial_history']+[dict(old,training_episodes=14)])==2
    assert {str(p):digest(p) for p in parent.rglob('*') if p.is_file()}==before


def test_contract_or_replay_corruption_blocks_inheritance(parent):
    with pytest.raises(ValueError,match='contract'):
        continuation(parent,delay_reference='receding_v2',evaluation_action='sample',mean_stress=True)
    (parent/'collect_0/replay.npz').write_bytes(b'corrupt')
    with pytest.raises(ValueError,match='replay hash'):
        load(parent)


def test_explicit_occupancy_repair_keeps_learning_state_but_requires_new_qualification(parent):
    before={str(p):digest(p) for p in parent.rglob('*') if p.is_file()}
    args=dict(delay_reference='admission_v3',evaluation_action='sample',mean_stress=True,
              observed_occupancy_guard=True)
    with pytest.raises(ValueError,match='explicit safety repair'):
        continuation(parent,**args)
    c=continuation(parent,**args,occupancy_repair_note='Verified stationary footprint regression')
    assert c['parent_joint_updates']==25088 and c['initial_total_training_episodes']==2
    assert c['initial_stage_episodes']==0 and c['execution_repair']['previous_stage_episodes']==24
    assert len(c['initial_replay'])==len(c['initial_context_hashes'])==2
    assert all(not e['observed_occupancy_guard'] for e in c['initial_replay'])
    assert c['initial_history'][0]['passed']  # Original result remains visible.
    assert qualification_history(c['initial_history'],True)==[]
    new=dict(c['initial_history'][0],observed_occupancy_guard=True,training_episodes=14)
    assert advance(1,36,qualification_history(c['initial_history']+[new],True))==1
    assert {str(p):digest(p) for p in parent.rglob('*') if p.is_file()}==before


def test_guarded_parent_cannot_silently_disable_internal_protection(parent):
    spec=json.loads((parent/'protocol.json').read_text())
    write(parent/'protocol.json',dict(spec,observed_occupancy_guard=True))
    assert load(parent)['observed_occupancy_guard'] is True
    with pytest.raises(ValueError,match='disabling is prohibited'):
        continuation(parent,delay_reference='admission_v3',evaluation_action='sample',mean_stress=True,
                     observed_occupancy_guard=False,occupancy_repair_note='not allowed')


def test_safety_pause_preserves_failure_and_requires_verified_repair(parent):
    from src.wmrl.safety_pause import record_pause, validate_pause
    state=json.loads((parent/'status.json').read_text())
    write(parent/'status.json',dict(state,status='execution_error',error='intentional safety barrier'))
    write(parent/'collect_0/comparison.json',dict(controlled=dict(collision_count=2,teleport_count=1)))
    record_pause(parent,parent/'collect_0','Confirmed physical overlap; complete learner saved')
    validate_pause(parent)
    with pytest.raises(ValueError,match='explicit safety repair'):load(parent)
    old_status=(parent/'status.json').read_bytes()
    result=continuation(parent,delay_reference='admission_v3',evaluation_action='sample',mean_stress=True,
        observed_occupancy_guard=True,swept_footprint_guard=True,occupancy_repair_note='Verified full body geometry')
    assert result['initial_stage_episodes']==0 and result['parent_joint_updates']==25088
    assert len(result['initial_replay'])==2 and len(result['initial_context_hashes'])==2
    assert (parent/'status.json').read_bytes()==old_status
    assert result['swept_footprint_guard']
    write(parent/'collect_0/comparison.json',dict(controlled=dict(collision_count=0,teleport_count=0)))
    with pytest.raises(ValueError,match='evidence'):validate_pause(parent)


def test_swept_repair_is_separate_qualification_version(parent):
    spec=json.loads((parent/'protocol.json').read_text())
    write(parent/'protocol.json',dict(spec,observed_occupancy_guard=True))
    kwargs=dict(delay_reference='admission_v3',evaluation_action='sample',mean_stress=True,
        observed_occupancy_guard=True,swept_footprint_guard=True)
    with pytest.raises(ValueError,match='explicit safety repair'):continuation(parent,**kwargs)
    result=continuation(parent,**kwargs,occupancy_repair_note='Continuous curved footprint')
    assert result['initial_stage_episodes']==0
    rows=[dict(stage=1,observed_occupancy_guard=True,passed=True)]
    assert qualification_history(rows,True,True)==[]
    rows.append(dict(rows[0],swept_footprint_guard=True))
    assert qualification_history(rows,True,True)==rows[1:]
    write(parent/'protocol.json',dict(spec,observed_occupancy_guard=True,swept_footprint_guard=True))
    assert load(parent)['swept_footprint_guard']
    kwargs['swept_footprint_guard']=False
    with pytest.raises(ValueError,match='disabling'):continuation(parent,**kwargs,occupancy_repair_note='no')


def test_development_replay_and_missing_context_cannot_be_inherited(parent):
    meta=json.loads((parent/'collect_0/replay.json').read_text())
    write(parent/'collect_0/replay.json',dict(meta,mode='eval'))
    with pytest.raises(ValueError):load(parent)
    write(parent/'collect_0/replay.json',meta)
    next((parent/'update/context_cache').glob('*.npz')).unlink()
    with pytest.raises(ValueError,match='cache'):load(parent)


def test_moving_handback_repair_marks_new_experience_and_requires_fresh_qualification(parent):
    spec=json.loads((parent/'protocol.json').read_text())
    write(parent/'protocol.json',dict(spec,observed_occupancy_guard=True,swept_footprint_guard=True))
    kwargs=dict(delay_reference='admission_v3',evaluation_action='sample',mean_stress=True,
                moving_handback_dependency_lock=True)
    with pytest.raises(ValueError,match='explicit safety repair'):
        continuation(parent,**kwargs)
    new=continuation(parent,**kwargs,occupancy_repair_note='Verified unsafe moving native hand-back')
    assert new['moving_handback_dependency_lock'] and new['initial_stage_episodes']==0
    assert not any(e['moving_handback_dependency_lock'] for e in new['initial_replay'])
    rows=[dict(training_episodes=12,observed_occupancy_guard=True,swept_footprint_guard=True),
          dict(training_episodes=24,observed_occupancy_guard=True,swept_footprint_guard=True,
               moving_handback_dependency_lock=True)]
    assert qualification_history(rows,True,True,moving_handback_dependency_lock=True)==rows[1:]
    write(parent/'protocol.json',dict(spec,observed_occupancy_guard=True,swept_footprint_guard=True,
                                      moving_handback_dependency_lock=True))
    assert load(parent)['moving_handback_dependency_lock']
    with pytest.raises(ValueError,match='Disabling'):
        continuation(parent,**dict(kwargs,moving_handback_dependency_lock=False),occupancy_repair_note='downgrade')


def test_coverage_recovers_from_teacher_frequency_bias_without_dev_input():
    rows=[dict(stage=0,scenario_variant=v) for v,n in enumerate([11,5,4,4]) for _ in range(n)]
    initial=len(rows)
    for episode in range(25,49):
        variant,_=select_variant(0,rows,0,episode)
        rows.append(dict(stage=0,scenario_variant=variant))
    counts=[sum(r['scenario_variant']==v for r in rows) for v in range(4)]
    assert max(counts)-min(counts)<=2
    assert {r['scenario_variant'] for r in rows[initial:]}==set(range(4))
    assert select_variant(1,rows,0,25)[0] in range(4)


def test_teacher_gets_actual_training_costs_and_failure_evidence(parent):
    rows=json.loads((parent/'training_progress.json').read_text())
    evidence=teacher_evidence(1,rows)
    assert evidence[0]['observed_cost_per_vehicle']==[.2,0.,.1]
    assert not evidence[0]['original_supervision_passed']
    assert teacher_evidence(0,rows)==[]


def test_storage_pause_retains_inherited_history_before_next_evaluation(parent):
    spec=json.loads((parent/'protocol.json').read_text())
    history=json.loads((parent/'development_curve.json').read_text())
    write(parent/'protocol.json',dict(spec,initial_history=history))
    (parent/'development_curve.json').unlink()
    state=json.loads((parent/'status.json').read_text())
    write(parent/'status.json',dict(state,status='paused_for_storage_upgrade',
        unfitted_collection='preserved but not in training'))
    inherited=load(parent)
    assert inherited['initial_history']==history
    assert len(inherited['initial_replay'])==2
    assert inherited['initial_total_training_episodes']==2


def test_partial_teacher_block_survives_repeated_restart_byte_for_byte(parent,tmp_path):
    spec=json.loads((parent/'protocol.json').read_text())
    write(parent/'protocol.json',dict(spec,eval_interval=12))
    teacher=parent/'teacher_000.json'
    teacher.write_text('{\n "focus_variant": 2, "used_llm": true, "reason": "observed delay"\n}\n')
    saved=teacher.read_bytes()
    inherited=load(parent)
    snapshot=inherited['initial_teacher_record']
    assert snapshot['focus_variant']==2 and snapshot['stage']==1
    assert inherited['continuation_artifacts'][str(teacher)]==digest(teacher)
    out=tmp_path/'continuation';out.mkdir()
    restore_teacher(out,snapshot)
    restore_teacher(out,snapshot)
    assert (out/'teacher_000.json').read_bytes()==saved
    assert teacher.read_bytes()==saved
    write(out/'teacher_000.json',dict(focus_variant=1))
    with pytest.raises(ValueError,match='Conflicting teacher'):
        restore_teacher(out,snapshot)
    assert read_focus(out/'teacher_000.json')==1  # Preserve conflicting evidence.


def read_focus(path):
    return json.loads(path.read_text())['focus_variant']


def test_partial_teacher_record_missing_wrong_stage_or_mutated_is_not_recomputed(parent,tmp_path):
    spec=json.loads((parent/'protocol.json').read_text())
    write(parent/'protocol.json',dict(spec,eval_interval=12))
    with pytest.raises(ValueError,match='Missing teacher'):
        load(parent)
    teacher=parent/'teacher_000.json'
    write(teacher,dict(focus_variant=2,stage=0,block=0))
    with pytest.raises(ValueError,match='another curriculum block'):
        load(parent)
    write(teacher,dict(focus_variant=2,stage=1,block=0))
    snapshot=load(parent)['initial_teacher_record']
    write(teacher,dict(focus_variant=3,stage=1,block=0))
    out=tmp_path/'continuation';out.mkdir()
    with pytest.raises(ValueError,match='record changed'):
        restore_teacher(out,snapshot)
    assert not list(out.iterdir())


def test_complete_block_does_not_leak_old_teacher_into_next_block(parent):
    write(parent/'teacher_000.json',dict(focus_variant=3))
    assert load(parent)['initial_teacher_record'] is None


def test_promotion_inside_global_teacher_block_does_not_reuse_previous_skill(parent):
    spec=json.loads((parent/'protocol.json').read_text())
    write(parent/'protocol.json',dict(spec,eval_interval=12))
    state=json.loads((parent/'status.json').read_text())
    write(parent/'status.json',dict(state,stage=2,stage_training_episodes=0))
    write(parent/'teacher_000.json',dict(stage=1,block=0,focus_variant=3))
    assert load(parent)['initial_teacher_record'] is None
    from src.wmrl.mastery_resume import teacher_record_path
    new=teacher_record_path(parent,2,0)
    assert new.name=='teacher_l2_000.json' and not new.exists()
    write(new,dict(stage=2,block=0,focus_variant=1))
    assert teacher_record_path(parent,2,0)==new
    assert read_focus(parent/'teacher_000.json')==3


def test_scoped_teacher_is_inherited_byte_exact_after_restart(parent,tmp_path):
    from src.wmrl.mastery_resume import teacher_record_path
    spec=json.loads((parent/'protocol.json').read_text())
    write(parent/'protocol.json',dict(spec,eval_interval=12))
    write(parent/'teacher_000.json',dict(stage=0,block=0,focus_variant=0))
    new=teacher_record_path(parent,1,0)
    write(new,dict(stage=1,block=0,focus_variant=2))
    inherited=load(parent)['initial_teacher_record']
    assert inherited['target_name']=='teacher_l1_000.json'
    out=tmp_path/'scoped_restart';out.mkdir()
    restore_teacher(out,inherited)
    assert (out/new.name).read_bytes()==new.read_bytes()
    assert teacher_record_path(out,1,0)==out/new.name


def test_mixed_teacher_choice_changes_actual_seed_without_changing_early_seed_cursor():
    from src.wmrl.mastery_curriculum import domain
    seeds=list(range(1001,1025))+list(range(1049,1061))
    assert domain(3,0)['movement_probabilities']==domain(3,1)['movement_probabilities']
    selected=[select_training_seed(seeds,3,v,[],109)[0] for v in range(4)]
    assert len(set(selected))==4
    for stage in range(3):
        for episode in (1,36,37,60,108):
            assert {select_training_seed(seeds,stage,v,[],episode)[0] for v in range(4)}=={
                seeds[(episode-1)%36]}


def test_mixed_stage_seed_coverage_survives_restart_and_adversarial_teacher_focus():
    seeds=list(range(1001,1025))+list(range(1049,1061));progress=[]
    for episode in range(109,181):
        variant,_=select_variant(3,progress,0,episode)
        seed,reason=select_training_seed(seeds,3,variant,progress,episode)
        assert reason=='mixed_stage_variant_seed_family'
        # Failed experiences count for coverage too; do not silently retry only easy seeds.
        progress.append(dict(stage=3,scenario_variant=variant,seed=seed,pair_passed=False))
        if episode==144:progress=json.loads(json.dumps(progress))
    assert {r['seed'] for r in progress}==set(seeds)
    for family in training_seed_families(seeds):
        counts=[sum(r['seed']==s for r in progress) for s in family]
        assert max(counts)-min(counts)<=1
    for variant in range(4):
        # New difficulty starts its own coverage; earlier-stage failure is retained but not erased.
        assert select_training_seed(seeds,4,variant,progress,181)[0]==seeds[variant]


def test_seed_family_cannot_admit_dev_blind_or_duplicate_training_seeds():
    seeds=list(range(1001,1025))+list(range(1049,1061))
    for replacement in (1069,2001,1002):
        invalid=seeds.copy();invalid[0]=replacement
        with pytest.raises(ValueError,match='36-seed training pool'):
            training_seed_families(invalid)


def test_capped_profile_requalifies_with_original_replay_and_seed_cursor(parent):
    spec = json.loads((parent/'protocol.json').read_text())
    write(parent/'protocol.json', dict(spec, observed_occupancy_guard=True))
    kwargs = dict(delay_reference='admission_v3', evaluation_action='sample', mean_stress=True)
    new = continuation(parent, **kwargs, approach_profile='capped_speed_v2',
                       occupancy_repair_note='Verified speed-cap distance error')
    assert new['initial_total_training_episodes'] == new['qualification_since_episode'] == 2
    assert new['initial_stage_episodes'] == 0 and new['parent_joint_updates'] == 25088
    assert new['approach_profile'] == 'capped_speed_v2'
    assert [r['approach_profile'] for r in new['initial_replay']] == ['legacy_v1'] * 2
    assert len(new['initial_context_hashes']) == 2
    records = [dict(observed_occupancy_guard=True, training_episodes=12),
               dict(observed_occupancy_guard=True, training_episodes=24, approach_profile='capped_speed_v2')]
    assert qualification_history(records, True, approach_profile='capped_speed_v2') == records[1:]


def test_native_service_delay_retains_historical_replay_and_requalifies(parent):
    spec = json.loads((parent/'protocol.json').read_text())
    write(parent/'protocol.json', dict(spec, observed_occupancy_guard=True))
    options = dict(delay_reference='admission_v3', evaluation_action='sample', mean_stress=True)
    original = continuation(parent, **options, native_service_delay_s=0.0)
    assert original['execution_repair'] is None
    calibrated = continuation(parent, **options, native_service_delay_s=2.0,
                              occupancy_repair_note='Measured elective hand-back delay')
    assert calibrated['native_service_delay_s'] == 2.0
    assert calibrated['initial_stage_episodes'] == 0 and calibrated['qualification_since_episode'] == 2
    assert calibrated['initial_replay'] == original['initial_replay']
    assert all(row['native_service_delay_s'] == 0.0 for row in calibrated['initial_replay'])
    assert calibrated['initial_context_hashes'] == original['initial_context_hashes']
    assert calibrated['parent_checkpoint_sha256'] == original['parent_checkpoint_sha256']
    records = [dict(observed_occupancy_guard=True, training_episodes=12),
               dict(observed_occupancy_guard=True, training_episodes=24, native_service_delay_s=2.0)]
    assert qualification_history(records, True) == records[:1]
    assert qualification_history(records, True, native_service_delay_s=2.0) == records[1:]


def test_preconflict_hold_requalifies_without_relabeling_historical_replay(parent):
    spec=json.loads((parent/'protocol.json').read_text())
    spec.update(observed_occupancy_guard=True,swept_footprint_guard=True,moving_handback_dependency_lock=True)
    write(parent/'protocol.json',spec)
    kwargs=dict(delay_reference='admission_v3',evaluation_action='sample',mean_stress=True)
    with pytest.raises(ValueError,match='explicit safety repair'):
        continuation(parent,**kwargs,preconflict_hold_guard=True)
    new=continuation(parent,**kwargs,preconflict_hold_guard=True,occupancy_repair_note='Verified pre-hold collision')
    assert new['preconflict_hold_guard'] and new['initial_stage_episodes']==0
    assert not any(e['preconflict_hold_guard'] for e in new['initial_replay'])
    presence=dict(observed_occupancy_guard=True,swept_footprint_guard=True,moving_handback_dependency_lock=True)
    rows=[dict(presence,training_episodes=12),dict(presence,training_episodes=24,preconflict_hold_guard=True)]
    assert qualification_history(rows,True,True,moving_handback_dependency_lock=True,preconflict_hold_guard=True)==rows[1:]
    write(parent/'protocol.json',dict(spec,preconflict_hold_guard=True))
    assert continuation(parent,**kwargs)['preconflict_hold_guard']
    with pytest.raises(ValueError,match='Disabling'):
        continuation(parent,**kwargs,preconflict_hold_guard=False,occupancy_repair_note='downgrade')


def test_priority_and_native_wait_qualification_preserve_original_behavior(parent):
    spec = json.loads((parent / 'protocol.json').read_text())
    guards = dict(observed_occupancy_guard=True, swept_footprint_guard=True,
                  moving_handback_dependency_lock=True, preconflict_hold_guard=True)
    write(parent / 'protocol.json', dict(spec, **guards))
    kwargs = dict(delay_reference='admission_v3', evaluation_action='sample', mean_stress=True)
    physical = dict(rl_priority_order='arrival_bounded_v1', native_hold_handback_guard=True)
    for change in (physical, {'rl_priority_order':'arrival_bounded_v1'}, {'native_hold_handback_guard':True}):
        with pytest.raises(ValueError, match='explicit safety repair'):
            continuation(parent, **kwargs, **change)
        inherited = continuation(parent, **kwargs, **change, occupancy_repair_note='Matched SUMO cases')
        assert inherited['initial_stage_episodes'] == 0 and inherited['qualification_since_episode'] == 2
        assert inherited['initial_stage'] == 1 and inherited['parent_joint_updates'] == 25088
        assert len(inherited['initial_replay']) == len(inherited['initial_context_hashes']) == 2
        assert all(r['rl_priority_order'] == 'legacy_v2' and not r['native_hold_handback_guard']
                   for r in inherited['initial_replay'])
    write(parent / 'protocol.json', dict(spec, **guards, **physical))
    unchanged = continuation(parent, **kwargs)
    assert unchanged['rl_priority_order'] == 'arrival_bounded_v1' and unchanged['native_hold_handback_guard']
    assert unchanged['initial_stage_episodes'] == 24 and not unchanged['execution_repair']
    with pytest.raises(ValueError, match='Disabling'):
        continuation(parent, **kwargs, native_hold_handback_guard=False, occupancy_repair_note='downgrade')
    rows = [dict(guards, training_episodes=12), dict(guards, training_episodes=24, **physical),
            dict(guards, training_episodes=36, native_hold_handback_guard=True)]
    assert qualification_history(rows, **guards, **physical) == [rows[1]]
    assert qualification_history(rows, **guards) == [rows[0]]
    assert qualification_history(rows, **guards, since_episode=24, **physical) == []
