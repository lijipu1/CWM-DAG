#!/usr/bin/env python3
"""Joint Dreamer learning with measured curriculum advancement and bounded LLM teaching."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import urllib.error

from wmrl_train_dreamer_joint import ROOT, TRAIN, DEV, digest
from wmrl_continue_dreamer_joint import read, write
from src.control.conflict_gap_controller import APPROACH_PROFILE_VERSION
from src.wmrl.mastery_curriculum import (STAGES, domain, replay_weights, read_case,
    assess_case, advance, validate_teacher, LEGACY_COMPARISON, NATIVE_COMPARISONS, native_cgc_round)
from src.wmrl.mastery_resume import (continuation, select_variant, teacher_evidence, restore_teacher,
    select_training_seed, training_seed_families, qualification_history, curriculum_cadence, teacher_record_path)
from src.wmrl.replay_storage_contract import (
    RECORDED_REPLAY_PATH, resolve_context_write_workers, resolve_history_storage, resolve_replay_read_workers)
from src.wmrl.dreamer_traffic import replay_execution_signature


TEACHER_PROMPT_CONTRACT = 'shared_scenario_evidence_v2'


class UnsafeEvaluation(RuntimeError):
    def __init__(self, collection):
        self.collection=collection
        super().__init__('Physical safety incident in evaluation: '+str(collection))


def comparable_grades(history, spec):
    return qualification_history(history,spec.get('observed_occupancy_guard',False),
        spec.get('swept_footprint_guard',False),spec.get('qualification_since_episode',0),
        moving_handback_dependency_lock=spec.get('moving_handback_dependency_lock',False),
        preconflict_hold_guard=spec.get('preconflict_hold_guard',False),
        rl_priority_order=spec.get('rl_priority_order','legacy_v2'),
        native_hold_handback_guard=spec.get('native_hold_handback_guard',False),
        native_service_delay_s=spec.get('native_service_delay_s',0.),approach_profile=APPROACH_PROFILE_VERSION)


def apply_course_comparison(spec, prior, selection, inherit):
    previous=prior.get('course_comparison',LEGACY_COMPARISON)
    rule=selection or previous
    spec['course_comparison']=rule
    if rule!=LEGACY_COMPARISON:
        spec['progression']=('Two complete paired development rounds and at least 24 stage episodes. '
            'Require lower ICV time loss than native SUMO and noninferiority to CGC under '+rule+
            '. Score sample and mean policies separately, with all per-direction safety, tail, HDV and retention checks.')
    spec.pop('initial_course_reassessment',None)
    if not inherit or previous==rule or rule==LEGACY_COMPARISON or spec['initial_stage']==len(STAGES):
        return
    history=comparable_grades(spec['initial_history'],spec)
    stage=spec['initial_stage']
    recent=[r for r in history if r['stage']==stage][-spec['consecutive_passes']:]
    new_stage=advance(stage,spec['initial_stage_episodes'],recent,spec['minimum_stage_episodes'],spec['consecutive_passes'],rule)
    spec['initial_course_reassessment']=dict(previous_comparison=previous,comparison=rule,
        previous_stage=stage,next_stage=new_stage,training_episodes_before=spec['initial_stage_episodes'],
        rounds=[dict(episode=r['training_episodes'],checkpoint=r['checkpoint_sha256'],result=native_cgc_round(r,rule)) for r in recent])
    if new_stage!=stage:
        spec['initial_stage']=new_stage
        spec['initial_stage_episodes']=0
        spec['initial_teacher_record']=None


def shared_fields(records, columns):
    if not records:
        return {}
    first = records[0]
    return {key: first[key] for key in columns if all(row[key] == first[key] for row in records[1:])}


def columnar_records(records, columns):
    """Retain every observation and put values common to all rows in the table header."""
    shared = shared_fields(records, columns)
    varying = [key for key in columns if key not in shared]
    return dict(shared=shared, columns=varying, rows=[[row[key] for key in varying] for row in records])


def parent_rollout_inputs(path, weight, checkpoint_hash, train_seeds, dev_seeds):
    """Freeze observed training returns whose starting posteriors belong to the restored agent."""
    if path is None and weight is None:
        return None
    if path is None or weight is None or not 0 < weight < float('inf'):
        raise ValueError('A return comparison requires a plan and a finite positive weight')
    path = path.resolve()
    plan = read(path)
    seeds = [case['seed'] for case in plan['cases']]
    if (plan['behavior_checkpoint_sha256'] != checkpoint_hash or not seeds or len(seeds) != len(set(seeds))
            or not set(seeds) <= set(train_seeds) or set(seeds) & set(dev_seeds)):
        raise ValueError('Return comparisons must come from this parent and distinct training seeds')
    return dict(paired_rollout_plan=str(path), paired_rollout_plan_sha256=digest(path), paired_rollout_weight=weight)


def teacher_prompt(stage, progress):
    recent=[r for r in progress if r['stage']==stage][-12:]
    evidence=teacher_evidence(stage,progress)
    variants = [domain(stage, v) for v in range(4)]
    for variant in variants:
        movements = {}
        for movement, probability in variant.pop('movement_probabilities').items():
            movements.setdefault(probability, []).append(movement)
        variant['movement_groups'] = [dict(probability=p, movements=group) for p, group in movements.items()]
    if stage >= 3:
        for variant, seeds in zip(variants, training_seed_families(sorted(TRAIN)), strict=True):
            variant['training_seed_family'] = seeds
    shared = shared_fields(variants, variants[0])
    return ('You are a traffic training curriculum teacher. Select one of four allowed '
        'scenario variants at the CURRENT difficulty. Do not change difficulty, reward, '
        'safety, training budget, or any vehicle action. Return ONLY a JSON object with '
        'exact keys focus_variant (integer 0..3), reason (string), observable_skill (string). '
        'Improve transferable driving coordination, never memorize vehicle identifiers. '
        'If training evidence is absent, state that this is a hypothesis. Context:\n'+
        json.dumps(dict(stage=stage,skill=STAGES[stage]['skill'],
            shared_variant_settings=shared,
            variants=[{k:v for k,v in variant.items() if k not in shared} for variant in variants],
            completed_training=columnar_records(recent,('scenario_variant','pair_passed',
                'termination_reason','interaction_frames')),
            observed_training_costs=columnar_records(evidence,('variant','vehicles',
                'observed_cost_per_vehicle','termination_reason','original_supervision_passed')),
            selection_rule=('Focus is used at most one in four episodes and only within the direction coverage bound; prioritise observed cost/failure, not past frequency.'+
                (' Mixed variants select arrival-randomness families; the scheduler uses the least-used seed within that family, not an individual seed chosen by you.' if stage>=3 else ''))),ensure_ascii=False,separators=(',',':')))


def teacher(out, stage, block, progress, endpoint):
    """Only training observations; the language model has no execution authority."""
    path=teacher_record_path(out,stage,block)
    if path.exists():
        saved=read(path)
        if saved.get('stage',stage)!=stage or saved.get('block',block)!=block:
            raise ValueError('Teacher record belongs to another curriculum block')
        return saved['focus_variant']
    prompt=teacher_prompt(stage,progress)
    record=dict(stage=stage,block=block,prompt=prompt,endpoint=endpoint,model='qwen3-14b-gptq',
        prompt_contract=TEACHER_PROMPT_CONTRACT,
        permitted_effect='one in four training episodes focuses the selected variant',
        focus_variant=block%4,used_llm=False)
    try:
        from src.control.llm_client import chat_json
        response=chat_json(endpoint=endpoint,model=record['model'],prompt=prompt,
            timeout_s=90,seed=17+block,max_tokens=400,
            extra_body={'chat_template_kwargs':{'enable_thinking':False}})
        record['response']=response
        content={k:v for k,v in response.items() if k not in ('model_latency_s','completion_tokens','raw')}
        suggestion=validate_teacher(content)
        record.update(suggestion,used_llm=True)
    except Exception as error:
        record.update(error=repr(error),fallback='predeclared rotating variant; language benefit not claimed')
        if isinstance(error,urllib.error.HTTPError):
            record['http_error_body']=error.read().decode('utf-8',errors='replace')[:2000]
    write(path,record)
    return record['focus_variant']


def shared_output_root(project, output):
    local = (project / 'outputs').resolve()
    if output != local and output.is_relative_to(local):
        return None
    common = subprocess.check_output(
        ['git', 'rev-parse', '--path-format=absolute', '--git-common-dir'], cwd=project, text=True).strip()
    shared = (Path(common).parent / 'outputs').resolve()
    if output == shared or not output.is_relative_to(shared):
        raise ValueError('Output must be under project outputs')
    return str(shared)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--parent',type=Path,required=True)
    p.add_argument('--gpu',type=int,default=0)
    p.add_argument('--episodes',type=int,default=48)
    p.add_argument('--updates',type=int,default=512)
    p.add_argument('--llm-endpoint',default='http://127.0.0.1:8851/v1/chat/completions')
    p.add_argument('--parent-checkpoint',type=Path)
    p.add_argument('--revision-note')
    p.add_argument('--delay-reference',choices=['receding_v2','admission_v3'],default='receding_v2')
    p.add_argument('--evaluation-action',choices=['sample','mean_stress'],default='sample')
    p.add_argument('--course-comparison',choices=(LEGACY_COMPARISON,*NATIVE_COMPARISONS),
                   help='Course advancement only. New continuations inherit their parent rule unless explicitly changed.')
    p.add_argument('--mean-stress',action='store_true')
    p.add_argument('--fresh-exploration-streams',action='store_true',
        help='Give each training episode a disjoint reproducible actor RNG range; preserve evaluation and learner RNG')
    p.add_argument('--compact-history-replay',action=argparse.BooleanOptionalAction,default=None,
        help='Use lossless CPU history storage with complete float32 reconstruction; inherit the parent setting when omitted')
    p.add_argument('--replay-read-workers',type=int,
        help='Number of CPU readers for loading complete training episodes in order. A continuation inherits the parent count.')
    p.add_argument('--context-write-workers',type=int,
        help='Number of CPU workers compressing recurrent replay states. Files are written in episode order.')
    p.add_argument('--observed-occupancy-guard',action='store_true',
        help='Retain internal SUMO right of way and current-footprint constraints; changing a parent requires a revision note and fresh stage qualification')
    p.add_argument('--swept-footprint-guard',action='store_true',
        help='Add continuous curved-path full-body occupancy; requires observed occupancy protection')
    p.add_argument('--moving-handback-dependency-lock',action='store_true',default=None,
        help='Keep moving ICVs under CGC while a certified conflicting ICV depends on their yielding')
    p.add_argument('--preconflict-hold-guard',action='store_true',default=None,
        help='Place managed ICV approach holds before full-body intersections upstream of a SUMO wait position')
    p.add_argument('--rl-priority-order', choices=('legacy_v2', 'arrival_bounded_v1', 'neutral_regret_v2'),
        help='Residual priority ordering used during both interaction and evaluation')
    p.add_argument('--native-hold-handback-guard', action=argparse.BooleanOptionalAction, default=None,
        help='Retain ICV control if an observed crossing vehicle conflicts with its native wait position')
    p.add_argument('--native-service-delay-s', type=float,
        help='Calibrated extra native service time for elective hand-back, in seconds')
    p.add_argument('--visible-timing-weight',type=float,
        help='Actor loss weight for positive delay requests with no visible conflicting vehicle')
    p.add_argument('--conflict-rush-weight',type=float,
        help='Actor loss weight for squared negative mean timing requests on approaches with a visible conflicting vehicle')
    p.add_argument('--delayed-rush-contrast-weight', type=float,
        help='Actor loss weight comparing advance requests with and without observable prior CGC delay on conflicting approaches')
    p.add_argument('--measured-return-sampling', choices=('joint_window', 'separate_states_v1'),
        help='Sample empirical Critic targets in the main window or from a separate recent real-state draw')
    p.add_argument('--replay-sampling', choices=('stage_only_v1','current_physics_v1'),
        help='Optionally give matching controller physics three quarters of the current-stage replay mass')
    p.add_argument('--measured-return-weight', type=float,
        help='Value loss weight for naturally completed recent training interactions under the current execution contract')
    p.add_argument('--paired-timing-weight', type=float,
        help='Add a fresh real timing policy loss using an independent neutral rollout on the same training demand')
    p.add_argument('--parent-rollout-plan', type=Path,
        help='Paired physical return windows from the restored policy for its first joint update batch')
    p.add_argument('--parent-rollout-weight', type=float)
    p.add_argument('--inherit-curriculum',action='store_true',
        help='Continue a completed mastery segment, retaining replay, posterior cache, curriculum and seed progress')
    p.add_argument('--update-storage-root',type=Path,
        help='New dedicated directory for learner checkpoints/caches (for example a local SSD); collection stays in project outputs')
    p.add_argument('--resume',action='store_true')
    a=p.parse_args();out=a.output.resolve();parent=a.parent.resolve()
    if (a.episodes<1 or a.updates<1 or
            (a.episodes<24 and not (a.inherit_curriculum or a.resume))):
        raise ValueError('Positive segment budget required; new curricula need at least 24 episodes')
    shared_outputs = shared_output_root(ROOT, out)
    if out.exists() and not a.resume:raise FileExistsError(out)
    out.mkdir(exist_ok=a.resume)
    lock=(out/'runner.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if a.resume and (out/'safety_pause.json').exists():
        raise ValueError('Safety repair requires a new inherited run, explicit revision and fresh qualification')
    if not a.resume:
        prior=read(parent/'protocol.json');status=read(parent/'status.json')
        inherited={}
        if a.inherit_curriculum:
            if a.parent_checkpoint:raise ValueError('Full continuation uses the audited final parent checkpoint')
            inherited=continuation(parent,delay_reference=a.delay_reference,
                evaluation_action=a.evaluation_action,mean_stress=a.mean_stress,
                observed_occupancy_guard=a.observed_occupancy_guard,occupancy_repair_note=a.revision_note,
                swept_footprint_guard=a.swept_footprint_guard,
                moving_handback_dependency_lock=a.moving_handback_dependency_lock,
                preconflict_hold_guard=a.preconflict_hold_guard, rl_priority_order=a.rl_priority_order,
                native_hold_handback_guard=a.native_hold_handback_guard, approach_profile=APPROACH_PROFILE_VERSION,
                native_service_delay_s=a.native_service_delay_s)
            checkpoint=Path(inherited['parent_checkpoint']);parent_updates=inherited['parent_joint_updates']
        elif a.parent_checkpoint:
            if not a.revision_note:raise ValueError('Explicit compatibility/repair note required')
            checkpoint=a.parent_checkpoint.resolve()
            if not checkpoint.is_relative_to(parent):raise ValueError('Checkpoint must belong to parent run')
            audit=read(checkpoint.parent/'update_audit.json')
            if digest(checkpoint)!=audit['checkpoint_sha256']:raise ValueError('Parent checkpoint hash mismatch')
            parent_updates=audit['after']['updates']
        else:
            if status['status']!='complete':raise ValueError('Completed parent run or explicit audited checkpoint required')
            checkpoint=Path(status['checkpoint']);parent_updates=status['joint_updates']
        timing_weight=prior.get('visible_timing_weight') if a.visible_timing_weight is None else a.visible_timing_weight
        if timing_weight is not None and not (0 <= timing_weight < float('inf')):
            raise ValueError('The visible timing weight must be finite and nonnegative')
        rush_weight = prior.get('conflict_rush_weight') if a.conflict_rush_weight is None else a.conflict_rush_weight
        if rush_weight is not None and not (0 <= rush_weight < float('inf')):
            raise ValueError('The conflict rush weight must be finite and nonnegative')
        contrast_weight = (prior.get('delayed_rush_contrast_weight') if a.delayed_rush_contrast_weight is None
                           else a.delayed_rush_contrast_weight)
        if contrast_weight is not None and not (0 <= contrast_weight < float('inf')):
            raise ValueError('The delayed rush contrast weight must be finite and nonnegative')
        return_weight = prior.get('measured_return_weight') if a.measured_return_weight is None else a.measured_return_weight
        value_sampling = a.measured_return_sampling or prior.get('measured_return_sampling', 'joint_window')
        if value_sampling == 'separate_states_v1' and not return_weight:
            raise ValueError('Separate value samples require a positive measured-return weight')
        if return_weight is not None and not (0 <= return_weight < float('inf')):
            raise ValueError('The measured return weight must be finite and nonnegative')
        native_delay = prior.get('native_service_delay_s', 0.0) if a.native_service_delay_s is None else a.native_service_delay_s
        if not 0 <= native_delay < float('inf'):
            raise ValueError('Native service delay must be finite and nonnegative')
        spec={**prior,'purpose':'measured_mastery_joint_rl_with_bounded_language_curriculum',
            'updates_per_iteration':a.updates,'episode_budget':a.episodes,'gpu_index':a.gpu,
            'replay_identity_contract':RECORDED_REPLAY_PATH,
            'parent_checkpoint':str(checkpoint),'parent_checkpoint_sha256':digest(checkpoint),
            'parent_joint_updates':parent_updates,
            'revision_note':a.revision_note,'rl_delay_reference':a.delay_reference,'approach_profile':APPROACH_PROFILE_VERSION,
            'evaluation_action':a.evaluation_action,'mean_stress_evaluation':a.mean_stress,
            'observed_occupancy_guard':a.observed_occupancy_guard,
            'swept_footprint_guard':a.swept_footprint_guard,
            'moving_handback_dependency_lock':bool(a.moving_handback_dependency_lock),
            'preconflict_hold_guard':bool(a.preconflict_hold_guard),
            'rl_priority_order':prior.get('rl_priority_order', 'legacy_v2') if a.rl_priority_order is None else a.rl_priority_order,
            'native_hold_handback_guard':prior.get('native_hold_handback_guard', False) if a.native_hold_handback_guard is None else a.native_hold_handback_guard,
            'native_service_delay_s':native_delay,
            'visible_timing_weight':timing_weight,
            'conflict_rush_weight':rush_weight,
            'delayed_rush_contrast_weight':contrast_weight,
            'measured_return_weight':return_weight,
            'measured_return_sampling':value_sampling,
            'initial_replay':[], 'initial_replay_reason':'Collect fresh simple-domain experience under this execution contract; transfer parent parameters and optimizer state, but do not mix replay from a different control contract.',
            'train_seeds':sorted(TRAIN),'dev_seeds':[1069,1070,1071,1072],
            'curriculum':list(STAGES),'minimum_stage_episodes':24,'eval_interval':12,
            'cadence_contract':'stage_evaluations_global_retention_v1',
            'consecutive_passes':2,'llm_endpoint':a.llm_endpoint,
            'teacher_control':'Bounded scenario variant selection only. No online language control or extra benefit claimed.',
            'teacher_prompt_contract':TEACHER_PROMPT_CONTRACT,
            'progression':'All four development variants pass twice, minimum 24 train episodes; conflict stages additionally require >=0.10 s mean ICV benefit and no fleet harm versus zero residual CGC. No time-based advance.',
            'rehearsal':'80% current-stage episodes, 20% previous-stage episodes; failures retained',
            'source_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
            'performance_failure_stops_training':False,'blind_test_used':False,'promoted':False,
            'initial_progress':[],'initial_history':[],'initial_stage':0,'initial_stage_episodes':0,
            'initial_total_training_episodes':0,'initial_context_cache':None,
            'initial_teacher_record':None,
            'initial_context_hashes':{},'continuation_artifacts':{},
            'update_storage_root':str(a.update_storage_root.resolve()) if a.update_storage_root else None,
            'variant_selection':'three breadth episodes prioritise underrepresented directions; at most one in four language focus within minimum coverage plus one',
            'seed_selection_contract':'variant_families_v1',
            'seed_selection':'Stages 0-2 retain the global seed cursor; stages 3-5 use the selected variant\'s disjoint training-seed family, choosing its least-used seed within the stage. No dev or blind seed is eligible.',
            'budget_boundary':'Review and continue toward final acceptance; segment completion is not whole-task completion',
            **inherited}
        from src.wmrl.policy_streams import resolve_contract
        spec['policy_rng_contract']=resolve_contract(prior.get('policy_rng_contract'),
            a.fresh_exploration_streams,a.revision_note)
        spec.update(resolve_history_storage(a.compact_history_replay,prior))
        spec['replay_read_workers'] = resolve_replay_read_workers(a.replay_read_workers, prior)
        spec['context_write_workers'] = resolve_context_write_workers(a.context_write_workers, prior)
        spec['shared_output_root'] = shared_outputs
        spec['replay_sampling']=a.replay_sampling or prior.get('replay_sampling','stage_only_v1')
        paired_weight = prior.get('paired_timing_weight') if a.paired_timing_weight is None else a.paired_timing_weight
        if paired_weight is not None:
            import math
            if not math.isfinite(paired_weight) or paired_weight < 0:
                raise ValueError('Expected a nonnegative finite paired timing weight')
            if paired_weight and spec['policy_rng_contract'] != 'global_episode_counter_v1':
                raise ValueError('Fresh paired credit requires the per-episode exploration stream')
            spec['paired_timing_weight'] = paired_weight
        spec['parent_rollout_inputs'] = parent_rollout_inputs(a.parent_rollout_plan, a.parent_rollout_weight,
            spec['parent_checkpoint_sha256'], spec['train_seeds'], spec['dev_seeds'])
        apply_course_comparison(spec,prior,a.course_comparison,a.inherit_curriculum)
        tracked=subprocess.check_output(['git','ls-files','-z'],cwd=ROOT).decode().split('\0')
        paths=[v for v in tracked if v and v.startswith(('src/','scripts/','configs/','third_party/')) and (ROOT/v).is_file()]
        frozen={v:digest(ROOT/v) for v in paths};spec['code_sha256']=frozen
        if spec['update_storage_root']:
            storage=Path(spec['update_storage_root'])
            storage.mkdir(parents=True,exist_ok=False)
            write(storage/'storage_owner.json',dict(project_run=str(out),source_commit=spec['source_commit']))
        write(out/'protocol.json',spec);write(out/'source_manifest.json',frozen)
        write(out/'development_curve.json',spec['initial_history'])
        write(out/'environment.json',dict(python=sys.executable,version=sys.version,gpu=a.gpu))
        (out/'pip_freeze.txt').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True))
        (out/'gpu.txt').write_text(subprocess.check_output(['nvidia-smi'],text=True))
    spec=read(out/'protocol.json')
    if spec.get('shared_output_root') != shared_outputs:
        raise ValueError('Run storage differs from the frozen project output location')
    if spec.get('approach_profile', 'legacy_v1') != APPROACH_PROFILE_VERSION:
        raise ValueError('Resuming under different approach physics requires a new inherited run')
    if a.resume:
        if a.course_comparison is not None and a.course_comparison!=spec.get('course_comparison',LEGACY_COMPARISON):
            raise ValueError('Changing the course comparison requires a new continuation')
        if a.parent_rollout_plan is not None or a.parent_rollout_weight is not None:
            requested_inputs = parent_rollout_inputs(a.parent_rollout_plan, a.parent_rollout_weight,
                spec['parent_checkpoint_sha256'], spec['train_seeds'], spec['dev_seeds'])
            if requested_inputs != spec.get('parent_rollout_inputs'):
                raise ValueError('Return comparison changed from the frozen run')
        for key, default in (('rl_priority_order', 'legacy_v2'), ('native_hold_handback_guard', False),
                             ('native_service_delay_s', 0.0)):
            requested = getattr(a, key)
            if requested is not None and requested != spec.get(key, default):
                raise ValueError(f'Changing {key} requires a new inherited run')
    if a.resume and a.visible_timing_weight is not None and a.visible_timing_weight != spec.get('visible_timing_weight'):
        raise ValueError('Changing the timing objective requires a new run')
    if a.resume and a.conflict_rush_weight is not None and a.conflict_rush_weight != spec.get('conflict_rush_weight'):
        raise ValueError('Changing the conflict rush objective requires a new run')
    if a.resume and a.delayed_rush_contrast_weight is not None and a.delayed_rush_contrast_weight != spec.get('delayed_rush_contrast_weight'):
        raise ValueError('Changing the delayed rush contrast objective requires a new run')
    if a.resume and a.measured_return_weight is not None and a.measured_return_weight != spec.get('measured_return_weight'):
        raise ValueError('Changing the measured return objective requires a new run')
    if a.resume and a.paired_timing_weight is not None and a.paired_timing_weight != spec.get('paired_timing_weight'):
        raise ValueError('Changing the paired timing objective requires a new inherited run')
    if a.resume and a.measured_return_sampling is not None and a.measured_return_sampling != spec.get('measured_return_sampling', 'joint_window'):
        raise ValueError('Changing target sampling requires a new inherited run')
    sampling=spec.get('replay_sampling','stage_only_v1')
    if sampling not in ('stage_only_v1','current_physics_v1') or (a.resume and a.replay_sampling and a.replay_sampling!=sampling):
        raise ValueError('Replay sampling must match the frozen run or use a new inherited run')
    resolve_history_storage(a.compact_history_replay,spec,resume=a.resume)
    resolve_replay_read_workers(a.replay_read_workers,spec,resume=a.resume)
    resolve_context_write_workers(a.context_write_workers,spec,resume=a.resume)
    if a.resume and a.fresh_exploration_streams and spec.get('policy_rng_contract') != 'global_episode_counter_v1':
        raise ValueError('Changing exploration streams requires a new inherited run, not in-place resume')
    storage=Path(spec['update_storage_root']) if spec.get('update_storage_root') else out
    def verify():
        for v,h in {**spec['code_sha256'],**spec['historical_weights_sha256']}.items():
            if digest(ROOT/v)!=h:raise RuntimeError('Frozen input changed: '+v)
        for v,h in spec.get('continuation_artifacts',{}).items():
            if digest(v)!=h:raise RuntimeError('Continuation parent evidence changed: '+v)
        if storage!=out and read(storage/'storage_owner.json')['project_run']!=str(out):
            raise RuntimeError('Learner storage belongs to another run')
    verify()
    restore_teacher(out,spec.get('initial_teacher_record'))
    checkpoint=Path(spec['parent_checkpoint'])
    if digest(checkpoint)!=spec['parent_checkpoint_sha256']:raise RuntimeError('Parent checkpoint changed')
    progress=[];history=list(spec.get('initial_history',[]))
    replay=[Path(e['path']) for e in spec['initial_replay']]
    replay_stages=[e['stage'] for e in spec['initial_replay']]
    execution_signatures=([replay_execution_signature(read(p.with_suffix('.json'))) for p in replay]
                          if sampling=='current_physics_v1' else None)
    if any(digest(e['path'])!=e['sha256'] for e in spec['initial_replay']):
        raise RuntimeError('Inherited replay changed')
    cache=Path(spec['initial_context_cache']) if spec.get('initial_context_cache') else None
    if cache and any(digest(cache/name)!=h for name,h in spec['initial_context_hashes'].items()):
        raise RuntimeError('Inherited posterior cache changed')
    initial_progress=spec.get('initial_progress',[])
    initial_total=spec.get('initial_total_training_episodes',0)
    stage=spec.get('initial_stage',0);stage_count=spec.get('initial_stage_episodes',0)
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=str(spec['gpu_index']),JAX_PLATFORMS='cuda',
        XLA_PYTHON_CLIENT_PREALLOCATE='false',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
        JAX_COMPILATION_CACHE_DIR=str(Path.home()/'.cache/traffic_dreamer_joint'))
    def state(**extra):
        return dict(status='running',pid=os.getpid(),stage=stage,
            stage_name=STAGES[stage]['name'] if stage<len(STAGES) else 'curriculum_complete',
            stage_training_episodes=stage_count,completed_training_episodes=len(progress),
            total_training_episodes=initial_total+len(progress),
            joint_updates=spec['parent_joint_updates']+len(progress)*spec['updates_per_iteration'],
            latest_checkpoint=str(checkpoint),episode_budget=spec['episode_budget'],
            promoted=False,blind_test_used=False,**extra)
    def phase(name,operation,config,*args):
        directory=out/name;directory.mkdir(parents=True,exist_ok=True)
        done=directory/'done.json'
        if done.exists():
            saved=read(done);result=Path(saved['directory'])
            if any(digest(result/k)!=v for k,v in saved['artifacts'].items()):raise RuntimeError('Completed phase changed')
            if operation=='collect' and '--mode' in args and args[args.index('--mode')+1]=='eval':
                from src.wmrl.safety_pause import safety_findings
                if safety_findings(result):raise UnsafeEvaluation(result)
            return result
        if any(shutil.disk_usage(path).free<3*1024**3 for path in {out,storage}):
            raise RuntimeError('Less than 3 GiB project or learner storage available')
        verify()
        physical=storage/name if operation=='train' else directory
        physical.mkdir(parents=True,exist_ok=True)
        attempt=physical/f'attempt_{len(list(physical.glob("attempt_*"))):03d}';attempt.mkdir()
        write(attempt/'protocol.json',{**spec,**config})
        cmd=[sys.executable,'-u',str(ROOT/'scripts/wmrl_train_dreamer_joint.py'),'--worker',operation,
            '--output',str(attempt),'--protocol',str(attempt/'protocol.json'),*map(str,args)]
        write(attempt/'command.json',cmd);write(out/'status.json',state(phase=name))
        print('START',name,flush=True)
        with (attempt/'stdout.log').open('w') as log:
            code=subprocess.run(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT).returncode
        if code:raise RuntimeError(f'Worker {name} failed with {code}; preserved {attempt}')
        keys=['checkpoint.pkl','update_audit.json','updates.jsonl'] if operation=='train' else ['replay.npz','replay.json','comparison.json']
        write(done,dict(directory=str(attempt),artifacts={k:digest(attempt/k) for k in keys}))
        if operation=='collect' and '--mode' in args and args[args.index('--mode')+1]=='eval':
            from src.wmrl.safety_pause import safety_findings
            if safety_findings(attempt):raise UnsafeEvaluation(attempt)
        print('COMPLETE',name,flush=True);return attempt
    def evaluate(count):
        path=out/f'evaluation_{count:03d}.json'
        if path.exists():return read(path)
        cases=[];stress=[]
        for variant,seed in enumerate(spec['dev_seeds']):
            cfg=domain(stage,variant)
            zero=phase(f'dev_zero_l{stage}_v{variant}_s{seed}','collect',cfg,
                '--checkpoint',spec['parent_checkpoint'],'--seed',seed,'--mode','eval','--zero')
            actor=phase(f'eval_{count:03d}_l{stage}_v{variant}_s{seed}','collect',cfg,
                '--checkpoint',checkpoint,'--seed',seed,'--mode','eval')
            z=read_case(zero);c=read_case(actor)
            cases.append(dict(seed=seed,variant=variant,zero_directory=str(zero),actor_directory=str(actor),
                assessment=assess_case(z,c,stage),zero=z,actor=c))
            if spec.get('mean_stress_evaluation'):
                mean=phase(f'eval_{count:03d}_mean_l{stage}_v{variant}_s{seed}','collect',
                    {**cfg,'evaluation_action':'mean_stress'},'--checkpoint',checkpoint,'--seed',seed,'--mode','eval')
                m=read_case(mean)
                stress.append(dict(seed=seed,variant=variant,actor_directory=str(mean),
                    assessment=assess_case(z,m,stage),actor=m))
        # A held-out prior-stage case protects against forgetting after promotion.
        retention=[];retention_cases=[]
        for old in range(stage):
            variant=curriculum_cadence(initial_total+count,stage_count,spec['eval_interval'])['retention_variant']
            seed=spec['dev_seeds'][variant];cfg=domain(old,variant)
            zero=phase(f'dev_zero_l{old}_v{variant}_s{seed}','collect',cfg,
                '--checkpoint',spec['parent_checkpoint'],'--seed',seed,'--mode','eval','--zero')
            actor=phase(f'retention_{count:03d}_l{old}_v{variant}_s{seed}','collect',
                {**cfg,'gate_enabled':STAGES[stage]['gate_enabled']},'--checkpoint',checkpoint,'--seed',seed,'--mode','eval')
            retention.append(assess_case(read_case(zero),read_case(actor),old))
            retention_cases.append(dict(stage=old,variant=variant,seed=seed,
                zero_directory=str(zero),actor_directory=str(actor)))
        import numpy as np
        row=dict(training_episodes=initial_total+count,segment_training_episodes=count,
            observed_occupancy_guard=spec.get('observed_occupancy_guard',False),
            swept_footprint_guard=spec.get('swept_footprint_guard',False),
            moving_handback_dependency_lock=spec.get('moving_handback_dependency_lock',False),
            preconflict_hold_guard=spec.get('preconflict_hold_guard',False),
            rl_priority_order=spec.get('rl_priority_order', 'legacy_v2'),
            native_hold_handback_guard=spec.get('native_hold_handback_guard', False),approach_profile=APPROACH_PROFILE_VERSION,
            native_service_delay_s=spec.get('native_service_delay_s', 0.0),
            stage=stage,stage_episodes=stage_count,
            checkpoint_sha256=digest(checkpoint),cases=cases,retention=retention,
            retention_cases=retention_cases,mean_stress_cases=stress,
            passed=all(c['assessment']['passed'] for c in cases+stress) and all(c['passed'] for c in retention),
            mean_icv_gain_vs_zero=float(np.mean([-c['assessment']['icv_time_loss_vs_zero'] for c in cases]))
                if all(c['assessment']['icv_time_loss_vs_zero'] is not None for c in cases) else 0.,
            mean_all_gain_vs_zero=float(np.mean([-c['assessment']['all_time_loss_vs_zero'] for c in cases]))
                if all(c['assessment']['all_time_loss_vs_zero'] is not None for c in cases) else 0.)
        if stress:
            for role in ('icv','all'):
                values=[c['assessment'][role+'_time_loss_vs_zero'] for c in stress]
                row['mean_stress_mean_'+role+'_gain_vs_zero']=float(np.mean([-x for x in values])) if all(x is not None for x in values) else 0.
        rule=spec.get('course_comparison',LEGACY_COMPARISON)
        if rule!=LEGACY_COMPARISON:
            row['legacy_case_checks_passed']=row['passed']
            row['course_assessment']=native_cgc_round(row,rule)
            row['passed']=row['course_assessment']['passed']
        write(path,row);return row
    try:
        for index in range(1,spec['episode_budget']+1):
            if stage==len(STAGES):break
            global_episode=initial_total+index
            block=(global_episode-1)//spec['eval_interval']
            complete_progress=initial_progress+progress
            focus=teacher(out,stage,block,complete_progress,spec['llm_endpoint'])
            variant,selection=select_variant(stage,complete_progress,focus,global_episode)
            cfg=domain(stage,variant)
            seed,seed_selection=select_training_seed(spec['train_seeds'],stage,variant,
                complete_progress,global_episode)
            collected=phase(f'iteration_{index:03d}/collect_s{seed}','collect',
                {**cfg,'global_training_episode':global_episode},
                '--checkpoint',checkpoint,'--seed',seed,'--mode','train')
            meta=read(collected/'replay.json');replay.append(collected/'replay.npz');replay_stages.append(stage)
            if execution_signatures is not None:
                execution_signatures.append(replay_execution_signature(meta))
            args=['--checkpoint',checkpoint]
            if cache:args+=['--context-cache',cache]
            update_cfg = dict(cfg,episode_weights=replay_weights(replay_stages,stage,execution_signatures=execution_signatures))
            # A subsequent collection has a different encoder. It needs its own measured roots.
            if index == 1 and spec.get('parent_rollout_inputs'):
                update_cfg.update(spec['parent_rollout_inputs'])
            if spec.get('paired_timing_weight'):
                reference = phase(f'iteration_{index:03d}/training_neutral_s{seed}','collect',
                    {**cfg,'global_training_episode':global_episode},'--checkpoint',checkpoint,
                    '--seed',seed,'--mode','eval','--zero')
                update_cfg['paired_timing_reference'] = str(reference)
            update=phase(f'iteration_{index:03d}/update','train',
                update_cfg,
                *args,'--replay',*replay)
            audit=read(update/'update_audit.json')
            if audit['after']['updates']-audit['before']['updates']!=spec['updates_per_iteration']:
                raise RuntimeError('Joint update count differs from protocol')
            if audit['context_records_refreshed']!=spec['updates_per_iteration']*spec['batch_size']*spec['batch_length']:
                raise RuntimeError('Posterior replay refresh count differs from protocol')
            checkpoint=update/'checkpoint.pkl';previous_cache=cache;cache=update/'context_cache';stage_count+=1
            progress.append(dict(iteration=index,global_episode=global_episode,
                stage=stage,stage_episode=stage_count,scenario_variant=variant,
                variant_selection=selection,teacher_focus=focus,
                seed=seed,seed_selection=seed_selection,collection=str(collected),update=str(update),checkpoint_sha256=digest(checkpoint),
                interaction_frames=meta['frames'],pair_passed=meta['pair_supervision_passed'],
                termination_reason=meta['termination_reason'],hdv_action_slots=meta['hdv_action_slots']))
            write(out/'training_progress.json',progress)
            from src.wmrl.safety_pause import safety_findings, record_pause
            if safety_findings(collected):
                result=state();result.update(status='paused_for_safety_repair',
                    unsafe_collection=str(collected),method_failure_concluded=False)
                write(out/'status.json',result)
                record_pause(out,collected,'New physical safety failure; complete interaction and joint update preserved. Diagnose, repair and resume with full learning state.')
                return
            cadence=curriculum_cadence(global_episode,stage_count,spec['eval_interval'])
            if (previous_cache and previous_cache.is_relative_to(storage) and
                    not cadence['keep_previous_context'] and previous_cache.exists()):shutil.rmtree(previous_cache)
            if cadence['evaluate']:
                history.append(evaluate(index));write(out/'development_curve.json',history)
                next_stage=advance(stage,stage_count,comparable_grades(history,spec),
                    spec['minimum_stage_episodes'],spec['consecutive_passes'],spec.get('course_comparison',LEGACY_COMPARISON))
                if next_stage!=stage:stage=next_stage;stage_count=0
            write(out/'status.json',state(phase='next_interaction'))
        verify();result=state();result.update(status='budget_complete',budget_exhausted=len(progress)==spec['episode_budget'],
            curriculum_mastered=stage==len(STAGES),method_failure_concluded=False,
            next_action='final_acceptance' if stage==len(STAGES) else 'review_and_continue',
            new_observed_frames=sum(x['interaction_frames'] for x in progress))
        write(out/'status.json',result)
    except UnsafeEvaluation as error:
        from src.wmrl.safety_pause import record_pause
        result=state();result.update(status='paused_for_safety_repair',
            unsafe_collection=str(error.collection),method_failure_concluded=False)
        write(out/'status.json',result)
        record_pause(out,error.collection,'Evaluation safety failure; previous complete learner and all evaluation evidence retained. Diagnose and repair before continuing.')
    except Exception as error:
        result=state();result.update(status='execution_error',error=repr(error),method_failure_concluded=False)
        write(out/'status.json',result);raise


if __name__=='__main__':main()
