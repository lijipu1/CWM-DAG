#!/usr/bin/env python3
"""Bounded, auditable joint Dreamer/SUMO research loop; never promotes defaults.

Each subprocess owns one SUMO pair or one joint update block. New policy data
feeds the next update. The official loss trains WM, policy and value together;
the old prediction-only qualification script is neither edited nor bypassed
under its old name. Real paired acceptance retains all original thresholds.
"""
from __future__ import annotations
import argparse
import hashlib
import io
import importlib.util
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
TRAIN = set(range(1001, 1025)) | set(range(1049, 1061))
DEV = set(range(1061, 1073))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def agent_config(spec, out, platform='cuda'):
    from src.wmrl.dreamer_joint import configuration
    return configuration(out, platform=platform, seed=spec['model_seed'], batch_size=spec['batch_size'],
                      batch_length=spec['batch_length'], gate_enabled=spec['gate_enabled'],
                      evaluation_action=spec.get('evaluation_action','mean_stress'),
                      visible_timing_weight=spec.get('visible_timing_weight'),
                      conflict_rush_weight=spec.get('conflict_rush_weight'),
                      delayed_rush_contrast_weight=spec.get('delayed_rush_contrast_weight'),
                      measured_return_weight=spec.get('measured_return_weight'),
                      measured_return_sampling=spec.get('measured_return_sampling', 'joint_window'),
                      paired_timing_weight=spec.get('paired_timing_weight'),
                      paired_rollout_weight=spec.get('paired_rollout_weight'),
                      isolated_timing_weight=spec.get('isolated_timing_weight'),
                      isolated_timing_objective=spec.get('isolated_timing_objective', 'direction'))


def make(spec, out):
    from src.wmrl.dreamer_joint import make_agent
    c = agent_config(spec,out)
    c.save(str(out / 'effective_agent.yaml'))
    agent = make_agent(c)
    import jax
    if jax.default_backend() != 'gpu':
        raise RuntimeError('This research run requires the verified GPU environment')
    return agent


def save_checkpoint(agent, path):
    state = agent.save()
    with path.open('wb') as f:
        pickle.dump(state, f, protocol=pickle.HIGHEST_PROTOCOL)
    # Exact parameter/optimizer/counter round trip, including normalization.
    with path.open('rb') as f:
        loaded = pickle.load(f)
    if loaded['counters'] != state['counters']:
        raise AssertionError('Counter round trip differs')
    for key in state['params']:
        np.testing.assert_array_equal(state['params'][key], loaded['params'][key])
    return digest(path)


def load_checkpoint(agent, path):
    # Only this locally generated, manifest-identified research checkpoint.
    with Path(path).open('rb') as f:
        agent.load(pickle.load(f))


def _ordered_replay_map(function, items, workers):
    if type(workers) is not int or workers < 1:
        raise ValueError('Replay reader count must be a positive integer')
    if workers == 1:
        yield from map(function, items)
        return
    remaining = iter(items)
    with ThreadPoolExecutor(max_workers=workers) as readers:
        # Bound simultaneous decoded episodes and keep original replay order.
        while batch := tuple(islice(remaining, workers)):
            yield from readers.map(function, batch)


def training_replay_records(paths, expected, compact_history, delay_reference, workers=1, *, identity_inputs=None):
    """Decode and identify each episode from the same bytes."""
    from src.wmrl.dreamer_traffic import validate_training_replay
    from src.wmrl.replay_storage import LosslessHistory
    from src.wmrl.replay_storage_contract import replay_identity

    def read_episode(path):
        path = Path(path)
        meta = json.loads(path.with_suffix('.json').read_text())
        validate_training_replay(meta, TRAIN, delay_reference)
        raw = path.read_bytes()
        identity = replay_identity(path, hashlib.sha256(raw).hexdigest(), identity_inputs)
        with io.BytesIO(raw) as stream, np.load(stream) as archive:
            if set(archive.files) != expected | {'executed_residual', 'executed_gate'}:
                raise ValueError('Replay request/execution contract differs from the joint agent')
            control = archive['control']
            inactive = control == 0
            if np.any(archive['executed_residual'][inactive]) or np.any(archive['executed_gate'][inactive]):
                raise ValueError('Recorded physical request crossed the actual authority mask')
            episode = {}
            for field in expected:
                value = control if field == 'control' else archive[field]
                episode[field] = LosslessHistory(value) if compact_history and field == 'history' else value
        return episode, meta, identity

    yield from _ordered_replay_map(read_episode, paths, workers)


def verified_training_replays(paths, identities, workers=1, *, identity_inputs=None):
    """Reopen every source and compare its final digest with the data used to train."""
    from src.wmrl.replay_storage_contract import replay_identity
    def verify(item):
        path, expected_identity = item
        path = Path(path)
        checksum = digest(path)
        if replay_identity(path, checksum, identity_inputs) != expected_identity:
            raise ValueError(f'Replay changed during joint training: {path}')
        return dict(path=str(path), sha256=checksum)

    return list(_ordered_replay_map(verify, zip(paths, identities, strict=True), workers))


def train(spec, out, checkpoint, replay, context_cache=None):
    from src.wmrl.dreamer_traffic import (
        MEASURED_RETURN_FIELDS, VALUE_SAMPLE_FEATURE, MeasuredValueSampler, ReplayContext,
        add_measured_returns)
    from src.wmrl.replay_storage import storage_summary
    from src.wmrl.replay_storage_contract import replay_identity_inputs
    compact_history = spec.get('compact_history_replay', False)
    if not isinstance(compact_history, bool):
        raise ValueError('compact_history_replay must be an explicit boolean')
    agent = make(spec, out); load_checkpoint(agent, checkpoint)
    import embodied
    before = agent.save()
    episodes = []; identities=[]; metadata=[]
    with_returns = bool(spec.get('measured_return_weight'))
    expected = set(agent.spaces)
    if with_returns:
        expected -= set(MEASURED_RETURN_FIELDS)
    expected.discard(VALUE_SAMPLE_FEATURE)
    preference_sampler = None
    if spec.get('isolated_timing_weight'):
        from src.wmrl import isolated_timing_preference as pref
        expected.difference_update(pref.FIELDS)
    rollout_sampler = None
    if spec.get('paired_rollout_weight'):
        from src.wmrl import paired_rollout
        expected.difference_update(paired_rollout.FIELDS)
    timing_sampler = None
    if spec.get('paired_timing_weight'):
        from src.wmrl import paired_timing
        expected.difference_update(paired_timing.FIELDS)
    read_started = time.monotonic()
    identity_inputs = replay_identity_inputs(spec)
    records = training_replay_records(replay, expected, compact_history, spec.get('rl_delay_reference','receding_v2'),
                                      spec.get('replay_read_workers',1), identity_inputs=identity_inputs)
    for episode, meta, identity in records:
        episodes.append(episode)
        if with_returns:
            metadata.append(meta)
        identities.append(identity)
    replay_read_seconds = time.monotonic() - read_started
    replay_storage = dict(compact_history_replay=compact_history, **storage_summary(episodes))
    if with_returns:
        replay_storage['measured_return'] = add_measured_returns(
            episodes, metadata, agent.config.horizon, spec['eval_interval'])
    value_sampler = None
    if spec.get('measured_return_sampling') == 'separate_states_v1':
        value_rng = np.random.default_rng([spec['model_seed'], int(before['counters']['updates']), 1])
        value_sampler = MeasuredValueSampler(episodes, value_rng)
        replay_storage['measured_return_sampling'] = dict(
            mode='separate_states_v1', samples_per_update=spec['batch_size'],
            eligible_episodes=len(value_sampler.eligible), selection='uniform episode, then uniform eligible state')
    if spec.get('paired_timing_weight'):
        timing_sampler, replay_storage['paired_timing'] = paired_timing.prepare(
            spec,agent_config(spec,out),before['params'],checkpoint,replay[-1],episodes[-1])
    if spec.get('paired_rollout_weight'):
        rollout_sampler, replay_storage['paired_rollout'] = paired_rollout.prepare(
            spec, agent.config, before['counters']['updates'])
    if spec.get('isolated_timing_weight'):
        preference_sampler, replay_storage['isolated_timing'] = pref.prepare(spec, checkpoint, before['counters']['updates'])
    write(out / 'replay_storage.json', replay_storage)
    contexts=ReplayContext(episodes,identities,context_cache,spec.get('episode_weights'))
    rng = np.random.default_rng(spec['model_seed'] + int(before['counters']['updates']))
    def next_batch():
        batch = contexts.sample(spec['batch_size'], spec['batch_length'], rng, value_sampler)
        if timing_sampler is not None:
            batch = timing_sampler.attach(batch)
        if rollout_sampler is not None:
            batch = rollout_sampler.attach(batch)
        return preference_sampler.attach(batch) if preference_sampler is not None else batch
    stream = embodied.streams.Stateless(next_batch)
    stream = iter(agent.stream(stream))
    carry = agent.init_train(spec['batch_size']); start = time.monotonic()
    log = out / 'updates.jsonl'
    def record(update, metrics):
        scalars = {k: float(v) for k, v in metrics.items() if np.asarray(v).shape == ()}
        if not all(np.isfinite(v) for v in scalars.values()):
            raise RuntimeError('Nonfinite joint training metrics')
        with log.open('a') as f:
            f.write(json.dumps(dict(update=update, metrics=scalars)) + '\n')
    for step in range(spec['updates_per_iteration']):
        carry, outputs, metrics = agent.train(carry, next(stream))
        contexts.update(outputs)
        if metrics:
            record(int(agent.n_updates)-1,metrics)
        if (step + 1) % 8 == 0:
            print('joint_update', int(agent.n_updates), 'seconds', round(time.monotonic()-start, 1), flush=True)
    # The official wrapper pipelines one result. Flush the final actual update
    # instead of dropping it or labeling the previous loss with the next step.
    if agent.pending_outs:
        contexts.update(agent._take_outs(agent.pending_outs)); agent.pending_outs=None
    if agent.pending_mets:
        record(int(agent.n_updates),agent._take_outs(agent.pending_mets)); agent.pending_mets=None
    timing=dict(learning_and_flush_seconds=time.monotonic()-start, replay_read_seconds=replay_read_seconds)
    part=time.monotonic();contexts.save(out/'context_cache', workers=spec.get('context_write_workers', 1))
    timing['posterior_cache_save_seconds']=time.monotonic()-part
    part=time.monotonic()
    after = agent.save()
    groups = {}
    for group in ('enc', 'dyn', 'dec', 'rew', 'con', 'pol', 'val', 'slowval', 'availability'):
        keys = [k for k in before['params'] if k.startswith(group + '/')]
        changed = [k for k in keys if not np.array_equal(before['params'][k], after['params'][k])]
        groups[group] = dict(arrays=len(keys), changed=len(changed),
            delta_l2=float(np.sqrt(sum(np.square(after['params'][k].astype(np.float64) -
                before['params'][k].astype(np.float64)).sum() for k in keys))))
    timing['parameter_audit_seconds']=time.monotonic()-part
    part=time.monotonic()
    verified_replay = verified_training_replays(replay, identities, spec.get('replay_read_workers', 1),
                                                identity_inputs=identity_inputs)
    timing['replay_verification_seconds'] = time.monotonic() - part
    part=time.monotonic();sha = save_checkpoint(agent, out / 'checkpoint.pkl')
    timing['checkpoint_save_roundtrip_hash_seconds']=time.monotonic()-part
    write(out / 'update_audit.json', dict(groups=groups, before=before['counters'],
        after=after['counters'], checkpoint_sha256=sha,
        replay=verified_replay,
        context_records_refreshed=contexts.refreshed,context_episodes_restored=contexts.restored,
        context_cache_input=None if context_cache is None else str(context_cache),
        modules_with_no_parameter_change=[k for k,v in groups.items() if not v['changed']],
        replay_storage=replay_storage,
        metrics_delay_accounted=True,
        seconds=time.monotonic()-start, timing=timing, original_acceptance_changed=False))


def collect(spec, out, checkpoint, seed, mode, zero):
    from src.wmrl.dreamer_traffic import TrafficPolicy, interaction_validity
    from src.control.conflict_gap_controller import APPROACH_PROFILE_VERSION, ConflictGapController, ConflictGapConfig
    from src.evaluation.paired_penetration import run_paired_penetration_episode
    from src.wmrl.obs import MAX_TOKENS
    from src.baselines import rule_episode_runner as runner
    from src.env.sumo_env import SumoEnv

    if spec.get('approach_profile', APPROACH_PROFILE_VERSION) != APPROACH_PROFILE_VERSION:
        raise ValueError('Approach profile does not match the collector physics')
    agent = make(spec, out); load_checkpoint(agent, checkpoint)
    from src.wmrl.policy_streams import prepare as prepare_rng, finish as finish_rng
    policy_rng = prepare_rng(agent, spec, mode)
    policy = TrafficPolicy(agent, mode=mode, zero=zero)
    matrix = module(ROOT / 'scripts/163_run_v39_fixed_penetration_paired_matrix.py', 'joint_matrix')
    curriculum = matrix._load_curriculum(ROOT / 'configs/historical_v348.yaml')
    curriculum['episode']['target_vehicles_per_hour'] = spec['flow']
    curriculum['episode']['traffic_level'] = 'joint_dreamer_research'
    if 'movement_probabilities' in spec:
        from src.wmrl.mastery_curriculum import validate_movements
        curriculum['episode']['movement_probabilities'] = validate_movements(spec['movement_probabilities'])
    base = matrix._write_base(curriculum, out / 'base.yaml', penetration=spec['penetration'])
    gap_raw = yaml.safe_load((ROOT / 'configs/wmrl/entity_graph_zero.yaml').read_text())
    gap_raw.update(rl_policy_path=None, rl_explore_std=0., rl_explore_gate=0.,
                   plan_log=True, rl_transition_log=True)
    gap_raw['rl_delay_reference'] = spec.get('rl_delay_reference','receding_v2')
    gap_raw['rl_priority_order'] = spec.get('rl_priority_order', 'legacy_v2')
    gap_raw['observed_occupancy_guard'] = spec.get('observed_occupancy_guard',False)
    gap_raw['swept_footprint_guard'] = spec.get('swept_footprint_guard',False)
    if gap_raw['swept_footprint_guard'] and not gap_raw['observed_occupancy_guard']:
        raise ValueError('Swept geometry requires observed occupancy and internal SUMO protection')
    gap_raw['preconflict_hold_guard'] = spec.get('preconflict_hold_guard', False)
    gap_raw['replan_committed_crossing_pair'] = gap_raw['swept_footprint_guard'] and gap_raw['preconflict_hold_guard']
    gap_raw['native_hold_handback_guard'] = spec.get('native_hold_handback_guard', False)
    gap_raw['native_service_delay_s'] = spec.get('native_service_delay_s', 0.0)
    moving_lock = spec.get('moving_handback_dependency_lock', False)
    if not isinstance(moving_lock, bool):
        raise ValueError('Expected a boolean moving hand-back dependency lock')
    if moving_lock:
        gap_raw.update(handback_dependency_lock=True, handback_dependency_lock_stopped_exempt=True)
    gap = ConflictGapConfig.from_mapping(gap_raw)
    write(out / 'gap_config.json', vars(gap))

    class JointController(ConflictGapController):
        def __init__(self, **kwargs):
            super().__init__(project_root=ROOT, gap_config=gap, **kwargs)
            self.rl_policy = policy

        def decide_vehicles(self, simulation_time, *, libsumo=None):
            if not np.isclose(libsumo.simulation.getDeltaT(), .2):
                raise ValueError('Required simulator clock changed')
            policy.costs.observe(libsumo, float(simulation_time))
            super().decide_vehicles(simulation_time, libsumo=libsumo)

        def _rl_act(self, vehicles, now):
            if len(vehicles) > MAX_TOKENS:
                raise ValueError('Observation overflow: preserve failed run, do not hide vehicles')
            super()._rl_act(vehicles, now)

    def provider(runtime_dir, penetration, pair_seed, config):
        return lambda **kw: JointController(audit_dir=runtime_dir, **kw)

    # Explicit research-only additional detection, applied equally to both arms.
    # Historical command builders and configuration bytes remain unchanged.
    original = runner._libsumo_command
    def checked(config, directory):
        cmd = original(config, directory) + ['--collision.check-junctions', 'true']
        with (out / 'sumo_commands.jsonl').open('a') as f:
            f.write(json.dumps(cmd) + '\n')
        return cmd
    runner._libsumo_command = checked
    original_native = SumoEnv._libsumo_command
    def checked_native(env, *args, **kw):
        cmd = original_native(env, *args, **kw) + ['--collision.check-junctions', 'true']
        with (out / 'sumo_commands.jsonl').open('a') as f:
            f.write(json.dumps(cmd) + '\n')
        return cmd
    SumoEnv._libsumo_command = checked_native
    try:
        storage = spec.get('shared_output_root')
        options = {'output_root': Path(storage)} if storage and out.resolve().is_relative_to(Path(storage)) else {}
        comparison = run_paired_penetration_episode(project_root=ROOT,
            base_config_path=base, output_dir=out / 'pair', seed=seed,
            controller_factory_provider=provider, **options)
    finally:
        runner._libsumo_command = original
        SumoEnv._libsumo_command = original_native
    episode = json.loads((out/'pair/controlled/episode_summary.json').read_text())
    terminal_costs = None
    if episode['all_arrived'] and not episode['pending_depart_count']:
        terminal_costs = np.zeros(3,np.float64)
        trips = ET.parse(out/'pair/controlled/tripinfo.xml').getroot().findall('tripinfo')
        if {r.get('id') for r in trips} != set(policy.costs.previous):
            raise ValueError('Terminal reward settlement must cover every observed vehicle')
        for r in trips:
            if float(r.get('arrival')) < 0:
                raise ValueError('Unfinished trip cannot create an absorbing terminal')
            is_icv = r.get('vType').split('@')[0] == 'ICV'
            terminal_costs[0 if is_icv else 2] += float(r.get('timeLoss'))
            if is_icv:
                terminal_costs[1] += max(float(r.get('waitingTime'))-2.,0.)
    info = policy.finish(out / 'replay.npz', terminal_costs=terminal_costs)
    info['policy_rng'] = finish_rng(agent, policy_rng, info['frames'])
    failure = episode.get('supervision_failure')
    info.update(seed=seed, mode=mode, zero_residual=zero,
        difficulty_stage=spec.get('difficulty_stage'),scenario_variant=spec.get('scenario_variant'),
        rl_delay_reference=gap.rl_delay_reference,
        rl_priority_order=gap.rl_priority_order, approach_profile=APPROACH_PROFILE_VERSION,
        observed_occupancy_guard=gap.observed_occupancy_guard,
        swept_footprint_guard=gap.swept_footprint_guard,
        preconflict_hold_guard=gap.preconflict_hold_guard,
        native_hold_handback_guard=gap.native_hold_handback_guard,
        native_service_delay_s=gap.native_service_delay_s,
        moving_handback_dependency_lock=bool(gap.handback_dependency_lock and gap.handback_dependency_lock_stopped_exempt),
        evaluation_action=spec.get('evaluation_action','mean_stress'),
        flow=spec['flow'],penetration=spec['penetration'],
        behavior_checkpoint_sha256=digest(checkpoint),
        complete_pair=bool(comparison.get('eligible_for_aggregate', False)),
        interaction_valid=interaction_validity(comparison, episode),
        termination_reason=(failure['code'] if failure else
            'all_arrived' if info['terminal'] else 'time_limit'),
        supervision_failure=failure,
        pair_supervision_passed=bool(comparison.get('no_regression_passed', False)),
        formal_acceptance_evaluated=False)
    write(out / 'replay.json', info)
    write(out / 'comparison.json', comparison)
    print(json.dumps(info), flush=True)
    if mode == 'train' and not info['interaction_valid']:
        raise RuntimeError('Interaction integrity failed; retain all outputs, do not enroll replay')


def orchestrate(a):
    if a.output.exists():
        raise FileExistsError('Use a fresh run directory; existing evidence is immutable')
    if not a.output.resolve().is_relative_to(ROOT / 'outputs'):
        raise ValueError('Research output must stay within project outputs')
    if not set(a.train_seeds) <= TRAIN or a.dev_seed not in DEV:
        raise ValueError('Respect the frozen training/development split; blind seeds unused')
    if len(a.train_seeds) < 2 or len(set(a.train_seeds)) != len(a.train_seeds):
        raise ValueError('At least two distinct training episodes are required to test policy feedback')
    if a.updates < 1 or a.batch_size < 1 or a.batch_length < 2:
        raise ValueError('Invalid joint training budget')
    if a.flow not in (800,1000,1200,1400) or a.penetration not in (.1,.2,.4,.6,.8,1.):
        raise ValueError('Unsupported research demand')
    a.output.mkdir(parents=True)
    spec = dict(model_seed=17, batch_size=a.batch_size, batch_length=a.batch_length,
        gate_enabled=a.enable_gate, curriculum_stage='4C_gate_open' if a.enable_gate else '4A_continuous',
        updates_per_iteration=a.updates, train_seeds=a.train_seeds, dev_seed=a.dev_seed,
        flow=a.flow, penetration=a.penetration,
        purpose='joint_learning_closed_loop_canary_not_promotion',
        observation='96 persistent slots; full 30 features, 259 prefix features, signed path, physical graph',
        reward='-0.02*(ICV time-loss increment +0.25*ICV waiting-over-2s increment + HDV time-loss increment)',
        reward_boundary='online increments; natural termination settles final substeps from controlled tripinfo only at true end; unfinished time limits remain truncations; paired acceptance unchanged',
        auxiliary_scaling='mean per target dimension for traffic reconstruction; official reward, KL, continuation, actor and value scales retained',
        official_core='bundled dreamerv3.agent.Agent train/loss; complete RSSM actor value updates',
        arrival_model='joint latent population dynamics, decoder births/mask supervision; no external arrival generator',
        control='Fixed-space actor requests are model actions; exact real authority mask then CGC only actuates controllable ICV. Requests and projected actions saved separately; no learned hard action mask.',
        replay_admission='Valid train-seed failure/truncation trajectories are retained, with original failure gates unchanged; corrupt, unauthorized, development and blind data rejected',
        entropy_scale='official actent coefficient divided by 96 fixed slots',
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        code_sha256={str(p.relative_to(ROOT)):digest(p) for p in
            [ROOT/'src/wmrl/dreamer_joint.py',ROOT/'src/wmrl/dreamer_traffic.py',Path(__file__),
             ROOT/'third_party/dreamerv3/dreamerv3/agent.py',ROOT/'third_party/dreamerv3/dreamerv3/rssm.py']},
        historical_weights_sha256={str(p.relative_to(ROOT)):digest(p) for p in
            [ROOT/'weights/world_model/checkpoint.pkl',ROOT/'weights/actor/checkpoint.pkl']})
    write(a.output / 'protocol.json', spec)
    paths = subprocess.check_output(['git','ls-files','-z'],cwd=ROOT).decode().split('\0')
    frozen = {p:digest(ROOT/p) for p in paths if p and (ROOT/p).is_file()}
    write(a.output/'source_manifest.json', frozen)
    (a.output/'pip_freeze.txt').write_text(subprocess.check_output(
        [sys.executable,'-m','pip','freeze'],text=True))
    (a.output/'gpu.txt').write_text(subprocess.check_output(['nvidia-smi'],text=True))
    write(a.output/'environment.json',dict(python=sys.executable,version=sys.version,gpu_index=a.gpu))
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=str(a.gpu), JAX_PLATFORMS='cuda',
        XLA_PYTHON_CLIENT_PREALLOCATE='false', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
        JAX_COMPILATION_CACHE_DIR=str(Path.home()/'.cache/traffic_dreamer_joint'))
    def run(name, operation, *extra):
        out = a.output / name; out.mkdir()
        command = [sys.executable, '-u', str(Path(__file__).resolve()), '--worker', operation,
                   '--output', str(out), '--protocol', str(a.output/'protocol.json'), *map(str, extra)]
        write(out/'command.json', command)
        write(a.output/'status.json', dict(status='running', phase=name))
        print('START', name, flush=True)
        with (out/'stdout.log').open('w') as log:
            result = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            write(a.output/'status.json', dict(status='failed', phase=name, returncode=result.returncode))
            raise RuntimeError('Worker failed: '+name+'; inspect '+str(out/'stdout.log'))
        print('COMPLETE', name, flush=True)
        return out
    checkpoint = run('initial', 'initialize') / 'checkpoint.pkl'
    replay = []; context_cache=None
    for i, seed in enumerate(a.train_seeds):
        extra = ['--zero'] if i == 0 else []
        out = run(f'collect_{i:02d}_s{seed}', 'collect', '--checkpoint', checkpoint,
                  '--seed', seed, '--mode', 'train', *extra)
        replay.append(out/'replay.npz')
        cache_args=['--context-cache',context_cache] if context_cache else []
        out = run(f'update_{i:02d}', 'train', '--checkpoint', checkpoint,
                  *cache_args, '--replay', *replay)
        checkpoint = out/'checkpoint.pkl'
        context_cache=out/'context_cache'
    run('dev_zero', 'collect', '--checkpoint', checkpoint, '--seed', a.dev_seed, '--mode', 'eval', '--zero')
    run('dev_actor', 'collect', '--checkpoint', checkpoint, '--seed', a.dev_seed, '--mode', 'eval')
    for relative, sha in spec['historical_weights_sha256'].items():
        if digest(ROOT/relative) != sha:
            raise RuntimeError('Historical weight changed')
    if any(digest(ROOT/p) != sha for p,sha in frozen.items()):
        raise RuntimeError('A frozen source changed during the run')
    write(a.output/'status.json', dict(status='complete', checkpoint=str(checkpoint),
        joint_updates=len(a.train_seeds)*a.updates, policy_feedback_iterations=len(a.train_seeds)-1,
        development_only=True, promoted=False, blind_test_used=False))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--gpu', type=int, default=2)
    p.add_argument('--train-seeds', type=int, nargs='+', default=[1001,1002])
    p.add_argument('--dev-seed', type=int, default=1061)
    p.add_argument('--flow', type=int, default=800)
    p.add_argument('--penetration', type=float, default=.4)
    p.add_argument('--updates', type=int, default=32)
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--batch-length', type=int, default=32)
    p.add_argument('--enable-gate', action='store_true', help='Explicit later curriculum; default 4A holds gate neutral in real and imagined actions')
    p.add_argument('--worker', choices=['initialize','train','collect'])
    p.add_argument('--protocol', type=Path)
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--replay', type=Path, nargs='+')
    p.add_argument('--context-cache', type=Path)
    p.add_argument('--seed', type=int)
    p.add_argument('--mode', choices=['train','eval'], default='train')
    p.add_argument('--zero', action='store_true')
    a = p.parse_args(); a.output = a.output.resolve()
    if a.worker:
        spec = json.loads(a.protocol.read_text())
        if a.worker == 'initialize':
            agent = make(spec, a.output)
            write(a.output/'checkpoint.json', dict(sha256=save_checkpoint(agent, a.output/'checkpoint.pkl')))
        elif a.worker == 'train':
            train(spec, a.output, a.checkpoint, a.replay, a.context_cache)
        else:
            collect(spec, a.output, a.checkpoint, a.seed, a.mode, a.zero)
    else:
        orchestrate(a)


if __name__ == '__main__':
    main()
