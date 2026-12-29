#!/usr/bin/env python3
"""Real Multi-Scale CP-DAG replay and eight 512-update CUDA joint blocks."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import pickle
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.stage5_ablation_benchmark import environment,CHECKPOINT,GPU
from scripts.stage1_reciprocal_benchmark import require_capacity,write
# Restore CUDA AFTER importing legacy benchmark helpers, which force CPU.
environment(True)
import numpy as np
import yaml
from scripts.wmrl_train_dreamer_joint import make,load_checkpoint,module,digest,train
from src.wmrl.dreamer_traffic import TrafficPolicy

COLLECTION=((800,.6,1001),(1000,.8,1002),(1200,1.,1003),(1400,.6,1004),
            (800,.8,1005),(1000,1.,1006),(1200,.6,1007),(1400,1.,1008))
OUT=ROOT/'outputs/stage5_gpu_dreamer'

class ExplorationPolicy(TrafficPolicy):
    def __init__(self,agent,seed):
        super().__init__(agent,mode='train',zero=True)
        self.seed=seed;self.edge_ids=[];self.controller=None
        self.exploration_frames=0;self.exploration_pair_count=0

    def mean(self,x,mask,conflict_tokens,cond,*,controllable,vid,lane):
        from src.wmrl.counterfactual_passby_scorer import bilateral_exploration
        output=super().mean(x,mask,conflict_tokens,cond,controllable=controllable,vid=vid,lane=lane)
        indices={int(identity):i for i,identity in enumerate(vid) if identity>=0}
        mapping={} if self.controller is None else self.controller._rl_entity_ids
        edges=[(indices[mapping[u]],indices[mapping[v]]) for u,v in self.edge_ids
               if mapping.get(u) in indices and mapping.get(v) in indices
               and controllable[indices[mapping[u]]] and controllable[indices[mapping[v]]]]
        p,t=bilateral_exploration(edges,controllable,seed=self.seed*100000+len(self.rows))
        output[:,0]=p;output[:,1]=np.where(t<0,t/.8,t/2.4)
        residual=np.zeros_like(self.rows[-1]['residual'])
        residual[self.destination]=output[self.live,:2]
        self.rows[-1]['residual']=residual
        self.carry=(*self.carry[:3],dict(residual=[self.put_action(residual)],
                                       gate=[self.put_action(self.rows[-1]['gate'])]))
        active=int(np.count_nonzero(p))//2
        self.exploration_frames+=int(active>0);self.exploration_pair_count+=active
        return output

def collect(spec, out, checkpoint, seed, mode, zero, agent):
    from src.wmrl.dreamer_traffic import TrafficPolicy, interaction_validity
    from src.control.conflict_gap_controller import APPROACH_PROFILE_VERSION, ConflictGapController, ConflictGapConfig
    from src.evaluation.paired_penetration import run_paired_penetration_episode
    from src.wmrl.obs import MAX_TOKENS
    from src.baselines import rule_episode_runner as runner
    from src.env.sumo_env import SumoEnv

    if spec.get('approach_profile', APPROACH_PROFILE_VERSION) != APPROACH_PROFILE_VERSION:
        raise ValueError('Approach profile does not match the collector physics')
    load_checkpoint(agent, checkpoint)
    from src.wmrl.policy_streams import prepare as prepare_rng, finish as finish_rng
    policy_rng = prepare_rng(agent, spec, mode)
    policy = ExplorationPolicy(agent, seed=seed)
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
    gap_raw.update(courtesy_enabled=False, reciprocal_passby_enabled=True, reciprocal_courtesy_fallback=True,
        dynamic_row_operator_path=spec['operator'], native_proxy_adopted_only=True,
        handback_dependency_lock=True,handback_dependency_lock_stopped_exempt=True)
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
            from src.control.reciprocal_passby import conflict_clusters
            policy.controller=self
            policy.edge_ids=[edge for _,edges in conflict_clusters(self,list(vehicles.values()),now) for edge in edges]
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
        behavior='G3_ParetoLLMEvo6 plus safety-projected coherent bilateral exploration',
        operator_sha256=digest(Path(spec['operator'])),exploration_frames=policy.exploration_frames,
        exploration_pair_count=policy.exploration_pair_count,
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


def smoke(checkpoint,destination):
    from src.wmrl.counterfactual_passby_scorer import LiveDreamerRanker
    from src.wmrl.dreamer_traffic import N,F
    import jax
    start=time.monotonic();ranker=LiveDreamerRanker(checkpoint,ROOT,platform='cuda',expected_sha256=digest(checkpoint))
    for _ in range(2):
        ranker.policy.mean(np.zeros((N,F)),np.zeros(N,bool),None,None,
            controllable=np.zeros(N,bool),vid=np.full(N,-1),lane=np.full(N,-1))
    posterior=ranker.policy.carry[1]
    control=np.zeros(N,bool);control[:2]=True
    priority=np.zeros((2,N));timing=priority.copy();priority[1,:2]=[.5,-.5];timing[1,:2]=[-.35,.5]
    base=ranker.scorer.score(posterior,priority,timing,control,seed=17)
    times=[];deterministic=True
    for _ in range(20):
        t=time.monotonic();actual=ranker.scorer.score(posterior,priority,timing,control,seed=17)
        times.append((time.monotonic()-t)*1000);deterministic &= np.array_equal(base,actual)
    record=dict(checkpoint_sha256=digest(checkpoint),backend=jax.default_backend(),device=str(jax.devices()),
        deterministic=bool(deterministic),finite=bool(np.isfinite(base).all()),warmed_mean_ms=float(np.mean(times)),
        warmed_p95_ms=float(np.quantile(times,.95)),scores=base.tolist(),wall_seconds=time.monotonic()-start,
        synthetic_observation_only=True)
    write(destination,record)
    assert record['backend']=='gpu' and deterministic and record['finite']

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--operator',type=Path)
    parser.add_argument('--phase',choices=['collect','train','smoke']);parser.add_argument('--iteration',type=int)
    parser.add_argument('--checkpoint',type=Path);a=parser.parse_args()
    os.sched_setaffinity(0,set(range(112,124)))
    if os.getpriority(os.PRIO_PROCESS,0)<15:os.nice(15-os.getpriority(os.PRIO_PROCESS,0))
    require_capacity();OUT.mkdir(exist_ok=True)
    if a.phase=='smoke':smoke(a.checkpoint,OUT/('finetuned_smoke.json' if a.checkpoint.name=='finetuned_checkpoint.pkl' else 'pretrain_smoke.json'));return
    if a.phase:
        spec=json.loads((OUT/'protocol.json').read_text())
        if a.phase=='collect':
            agent=make(spec,OUT/'agent')
            for flow,p,seed in COLLECTION:
                folder=OUT/f'collect_s{seed}';folder.mkdir()
                require_capacity();collect({**spec,'flow':flow,'penetration':p},folder,CHECKPOINT,seed,'train',False,agent)
            return
        iteration=a.iteration;folder=OUT/f'iteration_{iteration:02}';folder.mkdir()
        parent=CHECKPOINT if iteration==1 else OUT/f'iteration_{iteration-1:02}/checkpoint.pkl'
        replay=[OUT/f'collect_s{s}/replay.npz' for _,_,s in COLLECTION]
        context=None if iteration==1 else OUT/f'iteration_{iteration-1:02}/context_cache'
        require_capacity();train(spec,folder,parent,replay,context)
        audit=json.loads((folder/'update_audit.json').read_text())
        assert audit['after']['updates']-audit['before']['updates']==512
        assert all(audit['groups'][g]['changed']>0 and audit['groups'][g]['delta_l2']>0 for g in ('enc','dyn','dec','rew','con','pol','val','slowval'))
        return
    if (OUT/'protocol.json').exists():raise ValueError('GPU run already registered')
    spec=dict(model_seed=17,batch_size=4,batch_length=32,gate_enabled=False,updates_per_iteration=512,
        evaluation_action='mean_stress',compact_history_replay=True,eval_interval=8,
        operator=str(a.operator.resolve()),operator_sha256=digest(a.operator),rl_delay_reference='receding_v2',
        observed_occupancy_guard=True,swept_footprint_guard=True,preconflict_hold_guard=True,
        native_hold_handback_guard=True,moving_handback_dependency_lock=True,shared_output_root=str(OUT),
        collection=COLLECTION,parent_checkpoint=str(CHECKPOINT),parent_sha256=digest(CHECKPOINT),
        reward='-0.02*(ICV_tl+.25*ICV_wait_over2s+HDV_tl)',gpu=GPU,updates=4096,iterations=8,
        replay_source='real G3 Multi-Scale CP-DAG + coherent bilateral requests on active ICV conflict pairs',
        selection_uses_no_heldout=True)
    write(OUT/'protocol.json',spec);(OUT/'agent').mkdir()
    started=time.monotonic()
    def child(args,name):
        with (OUT/(name+'.log')).open('w') as stream:
            subprocess.run([sys.executable,__file__,*args],stdout=stream,stderr=subprocess.STDOUT,check=True)
    child(['--phase','smoke','--checkpoint',str(CHECKPOINT)],'pretrain_smoke')
    child(['--phase','collect'],'collection')
    for iteration in range(1,9):
        write(OUT/'status.json',dict(stage='joint_training',iteration=iteration,completed_updates=(iteration-1)*512))
        child(['--phase','train','--iteration',str(iteration)],f'train_{iteration:02}')
    shutil.copyfile(OUT/'iteration_08/checkpoint.pkl',OUT/'finetuned_checkpoint.pkl')
    child(['--phase','smoke','--checkpoint',str(OUT/'finetuned_checkpoint.pkl')],'finetuned_smoke')
    audits=[json.loads((OUT/f'iteration_{i:02}/update_audit.json').read_text()) for i in range(1,9)]
    write(OUT/'audit.json',dict(updates=sum(x['after']['updates']-x['before']['updates'] for x in audits),
        iterations=audits,checkpoint_sha256=digest(OUT/'finetuned_checkpoint.pkl'),wall_seconds=time.monotonic()-started,
        collection=[json.loads((OUT/f'collect_s{s}/replay.json').read_text()) for _,_,s in COLLECTION]))
    write(OUT/'status.json',dict(stage='complete',updates=4096))
if __name__=='__main__':main()
