#!/usr/bin/env python3
"""On-manifold CP-DAG replay, four CUDA blocks, training-only checkpoint selection."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage6_ablation_benchmark import (OUT as EXPERIMENT,EVIDENCE,TRAIN,COLLECTION,DENSE,ARMS,
    CHECKPOINT,environment,run_pair,case_dir,aggregate_training,selection_key,write,digest,require_capacity)
from scripts.wmrl_train_dreamer_joint import (make,load_checkpoint,training_replay_records,
    verified_training_replays,save_checkpoint,agent_config)
import numpy as np
OUT=ROOT/'outputs/stage6_gpu_dreamer'
ANCHORS=((1000,.8,1002),(1200,1.,1003),(1400,.6,1004),(1400,1.,1008))
EPISODES=[('explore',c,.35) for c in COLLECTION]+[('greedy',c,0.) for c in ANCHORS]
GROUPS=('enc','dyn','dec','rew','con','pol','val','slowval','availability')

class DiscreteCollector:
    """Passive TrafficPolicy observer; never installed as controller.rl_policy."""
    def __init__(self,case,operator,explore_prob):
        from src.wmrl.dreamer_traffic import TrafficPolicy
        self.policy=TrafficPolicy(None,zero=True,observer_step=lambda carry,obs:carry)
        self.identities={};self.last_time=-float('inf');self.case=case
        self.operator=operator;self.explore_prob=explore_prob;self.action_frames=0
    def attach(self,controller):
        assert not controller.gap_config.rl_enabled and controller.rl_policy is None
        self.controller=controller
    def observe(self,controller,vehicles,now):
        if now-self.last_time<.4-1e-6:return
        from src.wmrl.obs import build_tokens,MAX_TOKENS
        from src.wmrl.arrivals import physical_lanes
        from src.wmrl.counterfactual_passby_scorer import plan_residual,active_plans
        if len(vehicles)>MAX_TOKENS:raise ValueError('Observation overflow; retain failed episode')
        x,mask,ids,_=build_tokens(controller,vehicles,now)
        control=np.zeros(len(mask),bool);vid=np.full(len(mask),-1,np.int32);lane=vid.copy();names=physical_lanes()
        for i,k in enumerate(ids):
            vid[i]=self.identities.setdefault(k,len(self.identities));lane[i]=names.index(vehicles[k].connection.from_lane)
            control[i]=vehicles[k].vehicle_type=='ICV' and k in controller.managed_ids
        self.policy.mean(x,mask,None,None,controllable=control,vid=vid,lane=lane)
        inverse={v:k for k,v in self.identities.items()};row=self.policy.rows[-1]
        residual=plan_residual([inverse.get(int(v)) for v in self.policy.observations.slots],row['control'].astype(bool),active_plans(controller),controller.reciprocal_pairs)
        row.update(residual=residual,executed_residual=residual.copy(),executed_gate=row['gate'].copy())
        self.last_time=now;self.action_frames+=int(np.any(residual))
    def finish(self,directory,comparison):
        from src.wmrl.dreamer_traffic import interaction_validity
        from src.control.conflict_gap_controller import APPROACH_PROFILE_VERSION
        episode=json.loads((directory/'pair/controlled/episode_summary.json').read_text());terminal=None
        if episode['all_arrived'] and not episode['pending_depart_count']:
            trips=ET.parse(directory/'pair/controlled/tripinfo.xml').getroot().findall('tripinfo')
            assert {r.get('id') for r in trips}==set(self.policy.costs.previous)
            terminal=np.zeros(3,np.float64)
            for r in trips:
                assert float(r.get('arrival'))>=0
                icv=r.get('vType').split('@')[0]=='ICV';terminal[0 if icv else 2]+=float(r.get('timeLoss'))
                if icv:terminal[1]+=max(float(r.get('waitingTime'))-2,0)
        info=self.policy.finish(directory/'replay.npz',terminal_costs=terminal)
        cfg=self.controller.gap_config
        info.update(seed=self.case[2],flow=self.case[0],penetration=self.case[1],mode='train',zero_residual=False,
            interaction_valid=interaction_validity(comparison,episode),complete_pair=comparison['eligible_for_aggregate'],
            action_semantics='realized discrete CP-DAG active edges and clipped plan delay in persistent slots',
            rl_enabled=False,rl_delay_reference='receding_v2',rl_priority_order=cfg.rl_priority_order,
            observed_occupancy_guard=cfg.observed_occupancy_guard,swept_footprint_guard=cfg.swept_footprint_guard,
            preconflict_hold_guard=cfg.preconflict_hold_guard,native_hold_handback_guard=cfg.native_hold_handback_guard,
            moving_handback_dependency_lock=True,approach_profile=APPROACH_PROFILE_VERSION,
            reciprocal_explore_prob=self.explore_prob,reciprocal_explore_seed=self.case[2],
            operator_sha256=digest(self.operator),nonzero_action_frames=self.action_frames,
            termination_reason='all_arrived' if terminal is not None else 'time_limit',
            original_acceptance_changed=False,reciprocal_audit=dict(self.controller.reciprocal_stats))
        write(directory/'replay.json',info);write(directory/'comparison.json',comparison)
        assert info['interaction_valid'] and info['hdv_action_slots']==0


def raw_replay_paths():
    return [case_dir(OUT/'collection',c)/f'{mode}_s{c[2]}'/'replay.npz' for mode,c,_ in EPISODES]

def replay_paths():
    return [OUT/'enrolled'/f'{mode}_s{c[2]}'/'replay.npz' for mode,c,_ in EPISODES]


def enroll_context():
    """Derive parent posterior entries causally; preserve every collected array."""
    import jax
    import jax.numpy as jnp
    from src.wmrl.counterfactual_passby_scorer import LiveDreamerRanker
    from src.wmrl.dreamer_joint import spaces
    ranker=LiveDreamerRanker(CHECKPOINT,ROOT,platform='cuda')
    obs_keys=tuple(spaces()[0]);chunk=128
    @jax.jit
    def scan(carry,obs,previous):
        def step(carry,item):
            observation,prev=item
            carry=ranker._observe(carry,{k:v[None] for k,v in observation.items()},prev[None])
            return carry,carry[1]
        return jax.lax.scan(step,carry,(obs,previous))
    records=[]
    for source,destination in zip(raw_replay_paths(),replay_paths(),strict=True):
        if destination.exists():
            records.append(json.loads(destination.with_suffix('.json').read_text())['context_enrollment'])
            continue
        with np.load(source) as z:raw={k:z[k] for k in z.files}
        n=len(raw['reward']);previous=np.concatenate([np.zeros_like(raw['residual'][:1]),raw['residual'][:-1]])
        carry=(ranker.agent.enc.initial(1),ranker.agent.dyn.initial(1));parts=[]
        for start in range(0,n,chunk):
            length=min(chunk,n-start)
            def padded(x):
                block=np.zeros((chunk,*x.shape[1:]),x.dtype);block[:length]=x[start:start+length];return jnp.asarray(block)
            carry,entries=scan(carry,{k:padded(raw[k]) for k in obs_keys},padded(previous))
            parts.append(jax.tree.map(lambda x:np.asarray(x)[:length,0],entries))
        context={f'dyn/{key}':np.concatenate([part[key] for part in parts]) for key in ('deter','stoch')}
        assert all(np.isfinite(v).all() for v in context.values())
        destination.parent.mkdir(exist_ok=True,parents=True)
        np.savez_compressed(destination,**raw,**context)
        with np.load(destination) as z:
            for key,value in raw.items():np.testing.assert_array_equal(z[key],value)
        record=dict(source=str(source),source_sha256=digest(source),enrolled_sha256=digest(destination),
            parent_sha256=digest(CHECKPOINT),frames=n,observed_arrays_byte_values_unchanged=True,
            causal_previous_realized_action=True,posterior_only_no_gradient_updates=True)
        meta=json.loads(source.with_suffix('.json').read_text());meta['context_enrollment']=record
        write(destination.with_suffix('.json'),meta);records.append(record)
    write(OUT/'context_enrollment.json',records)


def verify_replays():
    from src.wmrl.dreamer_traffic import scalar_reward
    records=[]
    for path in raw_replay_paths():
        meta=json.loads(path.with_suffix('.json').read_text())
        with np.load(path) as z:
            assert all(np.isfinite(z[k]).all() for k in z.files)
            assert not np.any(z['gate']) and not np.any(z['executed_gate'])
            np.testing.assert_array_equal(z['residual'],z['executed_residual'])
            assert not np.any(z['residual'][z['control']==0])
            assert not np.any(z['residual'][z['tokens'][...,14]>.5])
            assert np.max(np.abs(z['residual']))<=1
            # Preserve the collector's per-frame float32 reduction order exactly.
            expected=np.stack([scalar_reward(cost) for cost in z['costs']])
            np.testing.assert_array_equal(z['reward'],expected)
            records.append(dict(path=str(path),sha256=digest(path),frames=len(z['reward']),seed=meta['seed'],
                exploration_probability=meta['reciprocal_explore_prob'],finite=True,hdv_nonzero_actions=0,
                reward_exact=True,all_arrived=meta['terminal'],interaction_valid=meta['interaction_valid']))
    write(OUT/'replay_audit.json',records);return records


def parameter_deltas(before,after):
    result={}
    for group in GROUPS:
        keys=[k for k in before if k.startswith(group+'/')]
        result[group]=float(np.sqrt(sum(np.square(after[k].astype(np.float64)-before[k].astype(np.float64)).sum() for k in keys)))
    if not all(np.isfinite(v) for v in result.values()):raise ValueError('Nonfinite parameter delta')
    return result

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
    parent_params=pickle.loads(CHECKPOINT.read_bytes())["params"]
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
        # Audit every completed update against the original parent, not just block endpoints.
        snapshot=agent.save()['params']
        with (out/'parameter_deltas.jsonl').open('a') as stream_log:
            stream_log.write(json.dumps(dict(update=int(agent.n_updates),
                delta_l2=parameter_deltas(parent_params,snapshot)))+'\n')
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


def main():
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=['collect','context','train','select','all'],default='all')
    p.add_argument('--episode',type=int);p.add_argument('--block',type=int);a=p.parse_args()
    environment(a.phase in ('train','context'));os.sched_setaffinity(0,set(range(112,124)))
    if os.getpriority(os.PRIO_PROCESS,0)<15:os.nice(15-os.getpriority(os.PRIO_PROCESS,0))
    OUT.mkdir(exist_ok=True);require_capacity()
    frozen=json.loads((EVIDENCE/'frozen_before_heldout.json').read_text());operator=Path(frozen['operators'][ARMS[4]]['path'])
    assert digest(operator)==frozen['operators'][ARMS[4]]['sha256']
    assert digest(CHECKPOINT)=='a5c73c76095ff884fce8d294119d50a8c18f98a3839fcfb929f62176b3ce82ee'
    spec=dict(model_seed=17,batch_size=4,batch_length=32,gate_enabled=False,updates_per_iteration=256,
        evaluation_action='mean_stress',compact_history_replay=True,eval_interval=8,
        operator=str(operator),operator_sha256=digest(operator),rl_delay_reference='receding_v2',
        parent_checkpoint=str(CHECKPOINT),parent_sha256=digest(CHECKPOINT),gpu=2,updates=1024,blocks=4,
        collection=EPISODES,selection_cases=DENSE,reward='-0.02*(ICV_tl+.25*ICV_wait_over2s+HDV_tl)',
        action_semantics='realized discrete CP-DAG residual; legacy continuous RL disabled')
    if a.phase=='context':enroll_context();return
    if a.phase=='collect':
        mode,case,prob=EPISODES[a.episode];arm=f'{mode}_s{case[2]}'
        collector=DiscreteCollector(case,operator,prob)
        run_pair(OUT/'collection',case[0],case[2],arm,operator,case[1],collector=collector,explore_prob=prob);return
    if a.phase=='train':
        folder=OUT/f'step_{a.block*256}';folder.mkdir()
        parent=CHECKPOINT if a.block==1 else OUT/f'step_{(a.block-1)*256}/checkpoint.pkl'
        context=None if a.block==1 else OUT/f'step_{(a.block-1)*256}/context_cache'
        train(spec,folder,parent,replay_paths(),context)
        audit=json.loads((folder/'update_audit.json').read_text())
        assert audit['after']['updates']-audit['before']['updates']==256
        assert all(v['changed']>0 and v['delta_l2']>0 for v in audit['groups'].values());return
    def child(args,log):
        with (OUT/log).open('x') as f:subprocess.run([sys.executable,__file__,*args],stdout=f,stderr=subprocess.STDOUT,check=True)
    if a.phase=='all':
        if not (OUT/'protocol.json').exists():write(OUT/'protocol.json',spec)
        def collect_one(i):
            if raw_replay_paths()[i].exists():return
            child(['--phase','collect','--episode',str(i)],f'collect_{i:02}.log')
        with ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(collect_one,range(12)))
        verify_replays()
        if not (OUT/'context_enrollment.json').exists():child(['--phase','context'],'context_enrollment.log')
        files=[*ROOT.glob('src/**/*.py'),*ROOT.glob('configs/**/*.yaml'),*ROOT.glob('scripts/stage6*.py'),*raw_replay_paths(),*replay_paths(),CHECKPOINT,operator,EVIDENCE/'environment.json']
        if not (OUT/'training_frozen_inputs.json').exists():write(OUT/'training_frozen_inputs.json',dict(time=time.time(),files={str(p):digest(p) for p in files}))
        for block in range(1,5):
            if (OUT/f'step_{block*256}/update_audit.json').exists():continue
            write(OUT/'status.json',dict(stage='training',block=block,completed_updates=(block-1)*256))
            child(['--phase','train','--block',str(block)],f'train_{block}.log')
    # All checkpoint decisions use two dense TRAIN cases, prior to any DEV run.
    r=aggregate_training(EXPERIMENT/'train',ARMS[2],DENSE)['rolling_passby_rate'];board={}
    for step in (256,512,768,1024):
        arm=ARMS[6];root=OUT/'selection'/f'step_{step}';cp=OUT/f'step_{step}/checkpoint.pkl'
        for case in DENSE:
            if (case_dir(root,case)/arm/'metrics.json').exists():continue
            with (OUT/f'select_{step}_s{case[2]}.log').open('x') as f:
                subprocess.run([sys.executable,str(ROOT/'scripts/stage6_ablation_benchmark.py'),'--wm-worker','--output',str(root),
                    '--arm',arm,'--operator',str(operator),'--checkpoint',str(cp),'--case',*map(str,case)],stdout=f,stderr=subprocess.STDOUT,check=True)
        board[step]=aggregate_training(root,arm,DENSE,baseline_root=EXPERIMENT/'train')
        write(OUT/'checkpoint_leaderboard.json',board)
    winner=min(board,key=lambda k:selection_key(board[k],r));cp=OUT/f'step_{winner}/checkpoint.pkl'
    selection=dict(step=winner,path=str(cp),sha256=digest(cp),cases=DENSE,r_G1=r,
        keys={k:selection_key(m,r) for k,m in board.items()},timestamp=time.time())
    write(OUT/'checkpoint_selection.json',selection)
    frozen['checkpoint']=selection
    frozen['checkpoint_frozen_at']=time.time()
    frozen['files']={str(p):digest(p) for p in [*ROOT.glob('src/**/*.py'),*ROOT.glob('configs/**/*.yaml'),*ROOT.glob('scripts/stage6*.py'),cp,CHECKPOINT,operator,EVIDENCE/'environment.json']}
    write(EVIDENCE/'frozen_before_heldout.json',frozen)
    write(OUT/'status.json',dict(stage='complete',updates=1024,selected_step=winner))
if __name__=='__main__':main()
