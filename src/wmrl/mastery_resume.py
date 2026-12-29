"""Audited continuation of a completed curriculum segment without resetting it."""
import hashlib
import json
import shutil
from pathlib import Path

from src.wmrl.mastery_curriculum import STAGES
from src.wmrl.dreamer_traffic import validate_training_replay
from src.wmrl.replay_storage_contract import RECORDED_REPLAY_PATH, replay_identity_inputs


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def posterior_filename(address, checksum):
    return hashlib.sha256(f'{address}:{checksum}'.encode()).digest()[:12].hex() + '.npz'


def pending_teacher(parent, spec, state, total, rows):
    """Carry the already chosen teacher through an unfinished global block."""
    interval = int(spec.get('eval_interval', 12))
    if interval <= 0:
        raise ValueError('Invalid teacher block interval')
    if total % interval == 0 or state['stage'] == len(STAGES):
        return None
    if rows[-1]['stage'] != state['stage']:
        if rows[-1]['stage'] + 1 == state['stage']:
            # The prior evaluation promoted at a stage-based boundary that
            # need not coincide with a global teacher block. New skill, new teacher.
            return None
        raise ValueError('Partial teacher block crossed inconsistent curriculum stages')
    block = total // interval
    path = teacher_record_path(parent,state['stage'],block)
    if not path.is_file():
        legacy=Path(parent)/f'teacher_{block:03d}.json'
        if legacy.exists() and read(legacy).get('stage',state['stage'])!=state['stage']:
            raise ValueError('Teacher record belongs to another curriculum block')
        raise ValueError('Missing teacher record for unfinished curriculum block')
    record = read(path)
    focus = record.get('focus_variant')
    if type(focus) is not int or not 0 <= focus < 4:
        raise ValueError('Invalid teacher focus in parent block')
    if (record.get('stage', state['stage']) != state['stage'] or
            record.get('block', block) != block):
        raise ValueError('Teacher record belongs to another curriculum block')
    return dict(source=str(path), target_name=path.name, sha256=digest(path), block=block,
                stage=state['stage'], focus_variant=focus)


def teacher_record_path(out, stage, block):
    """Retain old records and scope a new skill within the same global block."""
    out=Path(out)
    scoped=out/f'teacher_l{stage}_{block:03d}.json'
    legacy=out/f'teacher_{block:03d}.json'
    if scoped.exists():return scoped
    if legacy.exists() and read(legacy).get('stage',stage)!=stage:return scoped
    return legacy


def restore_teacher(out, snapshot):
    """Copy bytes once; never query the LLM again or overwrite conflicting state."""
    if snapshot is None:
        return
    source = Path(snapshot['source'])
    if digest(source) != snapshot['sha256']:
        raise ValueError('Inherited teacher record changed')
    name=snapshot.get('target_name',f"teacher_{snapshot['block']:03d}.json")
    if name not in (f"teacher_{snapshot['block']:03d}.json",
                     f"teacher_l{snapshot['stage']}_{snapshot['block']:03d}.json"):
        raise ValueError('Invalid inherited teacher filename')
    target = Path(out) / name
    if target.exists():
        if digest(target) != snapshot['sha256']:
            raise ValueError('Conflicting teacher record in continuation')
    else:
        # Exclusive creation also protects a concurrent or resumed writer.
        with source.open('rb') as src, target.open('xb') as dst:
            shutil.copyfileobj(src, dst)
        if digest(target) != snapshot['sha256']:
            raise ValueError('Teacher record copy mismatch')


def qualification_history(history, observed_occupancy_guard, swept_footprint_guard=False,
                          since_episode=0, *, moving_handback_dependency_lock=False, preconflict_hold_guard=False,
                          rl_priority_order='legacy_v2', native_hold_handback_guard=False,
                          approach_profile='legacy_v1', native_service_delay_s=0.0):
    """Keep all evidence, but qualify only under the currently executed shield."""
    return [r for r in history if bool(r.get('observed_occupancy_guard', False))
            == observed_occupancy_guard and bool(r.get('swept_footprint_guard',False))
            == swept_footprint_guard and bool(r.get('moving_handback_dependency_lock', False))
            == moving_handback_dependency_lock and bool(r.get('preconflict_hold_guard', False))
            == preconflict_hold_guard and r.get('rl_priority_order', 'legacy_v2') == rl_priority_order
            and bool(r.get('native_hold_handback_guard', False)) == native_hold_handback_guard
            and r.get('native_service_delay_s', 0.0) == native_service_delay_s
            and r.get('approach_profile', 'legacy_v1') == approach_profile and
            (not since_episode or r['training_episodes'] > since_episode)]


def curriculum_cadence(global_episode, stage_episode, interval=12):
    """Stage-based evaluation, restart-invariant retention, and matching cache lifetime."""
    if min(global_episode, stage_episode, interval) < 1:
        raise ValueError('Positive curriculum clocks required')
    return dict(evaluate=stage_episode % interval == 0,
                retention_variant=(global_episode // interval) % 4,
                keep_previous_context=(stage_episode - 1) % interval == 0)


def continuation(parent, *, delay_reference, evaluation_action, mean_stress,
                 observed_occupancy_guard=None, occupancy_repair_note=None,
                 swept_footprint_guard=None, moving_handback_dependency_lock=None, preconflict_hold_guard=None,
                 rl_priority_order=None, native_hold_handback_guard=None, approach_profile=None,
                 native_service_delay_s=None):
    """Validate immutable parent artifacts; never modify a parent cache or run."""
    parent = Path(parent).resolve()
    spec = read(parent / 'protocol.json')
    state = read(parent / 'status.json')
    previous_guard = bool(spec.get('observed_occupancy_guard', False))
    requested_guard = previous_guard if observed_occupancy_guard is None else observed_occupancy_guard
    previous_swept = bool(spec.get('swept_footprint_guard',False))
    requested_swept = previous_swept if swept_footprint_guard is None else swept_footprint_guard
    previous_lock = bool(spec.get('moving_handback_dependency_lock', False))
    requested_lock = previous_lock if moving_handback_dependency_lock is None else moving_handback_dependency_lock
    previous_hold = bool(spec.get('preconflict_hold_guard', False))
    requested_hold = previous_hold if preconflict_hold_guard is None else preconflict_hold_guard
    previous_native = bool(spec.get('native_hold_handback_guard', False))
    requested_native = previous_native if native_hold_handback_guard is None else native_hold_handback_guard
    previous_delay = spec.get('native_service_delay_s', 0.0)
    requested_delay = previous_delay if native_service_delay_s is None else native_service_delay_s
    if not 0 <= requested_delay < float('inf'):
        raise ValueError('Native service delay must be finite and nonnegative')
    previous_order = spec.get('rl_priority_order', 'legacy_v2')
    previous_profile = spec.get('approach_profile', 'legacy_v1')
    requested_profile = previous_profile if approach_profile is None else approach_profile
    requested_order = previous_order if rl_priority_order is None else rl_priority_order
    if requested_order not in ('legacy_v2', 'arrival_bounded_v1', 'neutral_regret_v2'):
        raise ValueError('Unknown residual priority order')
    if previous_native and not requested_native:
        raise ValueError('Disabling native wait-position hand-back protection is prohibited')
    if requested_native and not requested_hold:
        raise ValueError('Native wait-position hand-back protection requires the preconflict hold')
    safety_pause = state['status'] in ('execution_error','paused_for_safety_repair')
    repair = (requested_guard != previous_guard or requested_swept != previous_swept
              or requested_lock != previous_lock or requested_hold != previous_hold
              or requested_native != previous_native or requested_order != previous_order
              or requested_profile != previous_profile or requested_delay != previous_delay or safety_pause)
    if repair and (not requested_guard or (previous_swept and not requested_swept) or not occupancy_repair_note):
        raise ValueError('Occupancy contract change requires an explicit safety repair; disabling is prohibited')
    if requested_swept and not requested_guard:
        raise ValueError('Swept footprint requires observed occupancy protection')
    if previous_lock and not requested_lock:
        raise ValueError('Disabling the moving hand-back dependency lock is prohibited')
    if requested_lock and not requested_swept:
        raise ValueError('The moving hand-back repair requires the verified swept footprint')
    if previous_hold and not requested_hold:
        raise ValueError('Disabling the swept preconflict hold is prohibited')
    if requested_hold and not requested_swept:
        raise ValueError('A preconflict hold requires swept footprint protection')
    if safety_pause:
        from src.wmrl.safety_pause import validate_pause
        validate_pause(parent)
    elif state['status'] not in ('budget_complete', 'paused_for_storage_upgrade'):
        raise ValueError('Curriculum continuation requires a completed segment')
    if (spec['rl_delay_reference'] != delay_reference or
            spec['evaluation_action'] != evaluation_action or
            spec.get('mean_stress_evaluation', False) != mean_stress):
        raise ValueError('Continuation cannot silently change the execution/evaluation contract')
    if spec['curriculum'] != list(STAGES):
        raise ValueError('Curriculum changed; explicit migration is required')
    rows = read(parent / 'training_progress.json')
    if not rows or len(rows) != state['completed_training_episodes']:
        raise ValueError('Incomplete parent progress')
    checkpoint = Path(state['latest_checkpoint'])
    audit = read(checkpoint.parent / 'update_audit.json')
    if (digest(checkpoint) != audit['checkpoint_sha256'] or
            rows[-1]['checkpoint_sha256'] != audit['checkpoint_sha256'] or
            audit['after']['updates'] != state['joint_updates']):
        raise ValueError('Parent checkpoint or optimizer counter is inconsistent')
    # The final learner's input list is the authoritative set of experiences it
    # consumed, including inherited experiences from earlier segments.
    complete_progress = spec.get('initial_progress', []) + rows
    history_paths = {Path(r['collection']) / 'replay.npz' for r in complete_progress}
    cache = checkpoint.parent / 'context_cache'
    cache_files = {p.name for p in cache.glob('*.npz')}
    previous_inputs = replay_identity_inputs(spec)
    expected_cache = set()
    replay = []
    for entry in audit['replay']:
        recorded = Path(entry['path']).absolute()
        path = recorded if recorded in history_paths else recorded.resolve()
        if path not in history_paths:
            raise ValueError('Parent training history and replay membership disagree')
        if digest(path) != entry['sha256']:
            raise ValueError('Parent replay hash mismatch')
        if previous_inputs is None:
            # Legacy jobs used the resolved path. A retained historical filename can still
            # identify that posterior after its bytes have been moved to verified storage.
            candidates = {path, recorded.resolve()}
            matching = [a for a in candidates if posterior_filename(a, entry['sha256']) in cache_files]
            if len(matching) != 1:
                raise ValueError('Parent posterior cache is incomplete or its legacy address is ambiguous')
            address = matching[0]
        else:
            address, expected_sha = previous_inputs.get(recorded, (recorded, entry['sha256']))
            if entry['sha256'] != expected_sha:
                raise ValueError('Inherited replay hash mismatch in parent audit')
        expected_cache.add(posterior_filename(address, entry['sha256']))
        meta = read(path.with_suffix('.json'))
        validate_training_replay(meta, set(spec['train_seeds']), delay_reference)
        stage = meta['difficulty_stage']
        if stage is None or not 0 <= stage <= state['stage']:
            raise ValueError('Parent replay has invalid curriculum difficulty')
        replay.append(dict(path=str(path), sha256=entry['sha256'], stage=stage,
                           observed_occupancy_guard=bool(meta.get('observed_occupancy_guard', False)),
                           swept_footprint_guard=bool(meta.get('swept_footprint_guard',False)),
                           preconflict_hold_guard=bool(meta.get('preconflict_hold_guard',False)),
                           rl_priority_order=meta.get('rl_priority_order', 'legacy_v2'),
                           approach_profile=meta.get('approach_profile', 'legacy_v1'),
                           native_hold_handback_guard=bool(meta.get('native_hold_handback_guard', False)),
                           native_service_delay_s=meta.get('native_service_delay_s', 0.0),
                           moving_handback_dependency_lock=bool(meta.get('moving_handback_dependency_lock',False))))
        if address != path:
            replay[-1]['identity_path'] = str(address)
    if len({x['path'] for x in replay}) != len(replay):
        raise ValueError('Duplicate replay in parent')
    if history_paths != {Path(r['path']) for r in replay}:
        raise ValueError('Parent training history and replay membership disagree')
    total = state.get('total_training_episodes', len(complete_progress))
    if total != len(complete_progress):
        raise ValueError('Parent global episode count is inconsistent')
    if not cache.is_dir() or len(expected_cache) != len(replay) or cache_files != expected_cache:
        raise ValueError('Parent posterior cache is incomplete')
    history_path = parent / 'development_curve.json'
    history = read(history_path) if history_path.exists() else spec.get('initial_history', [])
    teacher = pending_teacher(parent, spec, state, total, rows)
    artifacts = {str(parent / name): digest(parent / name) for name in
        ('protocol.json', 'status.json', 'training_progress.json', 'development_curve.json')
        if (parent / name).exists()}
    if teacher:
        artifacts[teacher['source']] = teacher['sha256']
    if safety_pause:
        artifacts[str(parent/'safety_pause.json')] = digest(parent/'safety_pause.json')
    return dict(
        parent_run=str(parent), parent_checkpoint=str(checkpoint),
        parent_checkpoint_sha256=audit['checkpoint_sha256'],
        parent_joint_updates=state['joint_updates'],
        initial_replay=replay, initial_progress=complete_progress, replay_identity_contract=RECORDED_REPLAY_PATH,
        initial_history=history, initial_stage=state['stage'],
        initial_stage_episodes=0 if repair else state['stage_training_episodes'],
        qualification_since_episode=total if repair else spec.get('qualification_since_episode',0),
        initial_total_training_episodes=total,
        initial_teacher_record=teacher,
        initial_context_cache=str(cache),
        initial_context_hashes={p.name: digest(p) for p in cache.glob('*.npz')},
        continuation_artifacts=artifacts,
        observed_occupancy_guard=requested_guard,
        swept_footprint_guard=requested_swept,
        preconflict_hold_guard=requested_hold,
        rl_priority_order=requested_order,
        approach_profile=requested_profile,
        native_hold_handback_guard=requested_native,
        native_service_delay_s=requested_delay,
        moving_handback_dependency_lock=requested_lock,
        execution_repair=(dict(note=occupancy_repair_note,
            previous_stage_episodes=state['stage_training_episodes'],
            reset='Current-stage qualification count only; parameters, optimizer, replay, posterior, global seed cursor and teacher retained',
            replay='Historical physical trajectories retained without relabeling. Older shield behavior is explicitly marked; fresh guarded interaction must requalify the stage.')
            if repair else None),
        initial_replay_reason=('Safety execution repair with explicitly mixed historical behavior versions; retain actual trajectories, failures and posterior state, never relabel old outcomes. Requalify using fresh guarded interaction.' if repair else
            'Continue the declared execution contract with all retained historical trajectories and their behavior versions; preserve failures, posterior cache, curriculum, seed cursor and full optimizer state.'))


def select_variant(stage, progress, focus, global_episode):
    """Breadth covers underrepresented directions; language focus is bounded."""
    counts = [sum(r['stage'] == stage and r['scenario_variant'] == v for r in progress)
              for v in range(4)]
    least = min(counts)
    if global_episode % 4 == 0 and counts[focus] <= least + 1:
        return focus, 'bounded_language_focus'
    order = [(global_episode - 1 + j) % 4 for j in range(4)]
    return next(v for v in order if counts[v] == least), 'underrepresented_direction'


def training_seed_families(train_seeds):
    """Four fixed, disjoint arrival-randomness families inside the training pool."""
    seeds = list(train_seeds)
    expected = set(range(1001, 1025)) | set(range(1049, 1061))
    if len(seeds) != len(expected) or set(seeds) != expected or seeds != sorted(seeds):
        raise ValueError('The complete ordered 36-seed training pool is required')
    return [seeds[variant::4] for variant in range(4)]


def select_training_seed(train_seeds, stage, variant, progress, global_episode):
    """Make late-stage variant selection affect real arrivals, with coverage.

Early variants already change physical movements, so their original global
seed cursor is unchanged. Mixed stages share all twelve movements; the chosen
variant now selects a fixed family, with the least-used seed in that stage.
The teacher cannot choose individual seeds or remove difficult observations.
"""
    families = training_seed_families(train_seeds)
    if not 0 <= stage < len(STAGES) or not 0 <= variant < 4 or global_episode < 1:
        raise ValueError('Invalid seed-selection state')
    if stage < 3:
        return train_seeds[(global_episode - 1) % len(train_seeds)], 'global_training_seed_cursor'
    counts = {seed: sum(r['stage'] == stage and r['seed'] == seed for r in progress)
              for seed in families[variant]}
    seed = min(families[variant], key=lambda s: (counts[s], s))
    return seed, 'mixed_stage_variant_seed_family'


def teacher_evidence(stage, progress):
    """Measured controlled-trajectory training feedback; no dev/native futures."""
    evidence = []
    for row in [r for r in progress if r['stage'] == stage][-36:]:
        meta = read(Path(row['collection']) / 'replay.json')
        count = max(meta['vehicles_observed'], 1)
        evidence.append(dict(variant=row['scenario_variant'],
            vehicles=meta['vehicles_observed'],
            observed_cost_per_vehicle=[float(x) / count for x in meta['recorded_costs']],
            termination_reason=meta['termination_reason'],
            original_supervision_passed=meta['pair_supervision_passed']))
    return evidence
