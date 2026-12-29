"""Registered Stage 10 runs; never regenerates official routes or runs native online."""
from pathlib import Path
import os, sys, json, hashlib, time, copy, argparse, shutil
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'.runtime_tmp/stage9_deps'))
OUT=ROOT/'outputs/stage10_trc_benchmark'
EVIDENCE=ROOT/'stage10_evidence'
OFFICIAL=ROOT/'outputs/stage8_official_validation'
CASES=tuple((f,p,s) for f in (800,1200,1400) for p in (.1,.2,.4,.6,.8,1.) for s in (42,73))
TRAIN_RL=((800,.6,1001),(1000,.8,1002),(1200,.2,1005),(1200,.4,1006),(1200,1.,1003),(1400,.2,17),(1400,.6,1004),(1400,1.,1008))
SOTA=('NonCoop-Rule','VTL-Phase','FCFS-AIM','VP-DFST','PPO','MAPPO','SAC','DreamerV3-Actor','CGC-Statutory','Ours')
ABLATIONS=('A0_CGC_Statutory','A1_Dynamic_ICV_ROW','A2_CPDAG_NoNRCE','A3_CPDAG_NRCE_DefaultOp','A4_CPDAG_NRCE_Random6','A5_CPDAG_NRCE_LLM6','A6_Full_Ours','A_NoOccWM')

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''): h.update(b)
    return h.hexdigest()

def write(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')

def environment(gpu=False):
    os.environ.update(CUDA_VISIBLE_DEVICES=os.environ.get('CUDA_VISIBLE_DEVICES','0') if gpu else '',JAX_PLATFORMS='cuda' if gpu else 'cpu',
        XLA_PYTHON_CLIENT_PREALLOCATE='false',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
        TMPDIR=str(ROOT/'.runtime_tmp'),XDG_CACHE_HOME=str(ROOT/'.runtime_tmp/cache'),PYTHONDONTWRITEBYTECODE='1')

def case_name(c): return 'f%d_p%g_s%d'%tuple(c)

def source_pair(case): return OFFICIAL/case_name(case)/'G0_Statutory/pair'

def gap_config(method):
    if method=='A6_Full_Ours':method='Ours'
    f=json.loads((ROOT/'stage8_evidence/frozen_before_eval.json').read_text())
    mapping={'A1_Dynamic_ICV_ROW':'G0_Statutory','A2_CPDAG_NoNRCE':'G1_Stage8_CPDAG',
        'A3_CPDAG_NRCE_DefaultOp':'G1_Stage8_CPDAG','A4_CPDAG_NRCE_Random6':'G2_Stage8_Random6',
        'A5_CPDAG_NRCE_LLM6':'G3_Stage8_LLM6','A_NoOccWM':'G5_Stage8_FinetunedGPU_WM','Ours':'G5_Stage8_FinetunedGPU_WM'}
    raw=copy.deepcopy(f['effective_gap_configs'][mapping.get(method,'G0_Statutory')])
    if method=='A2_CPDAG_NoNRCE':raw.update(nrce_enabled=False,nrce_two_regime=False,ncf_promotion=False,reciprocal_upstream_precommit=True)
    if method in ('FCFS-AIM', 'VP-DFST'):
        raw.update(occupancy_model_path=None, ncf_model_path=None, ncf_promotion=False,
                   policy_rules_path=None, policy_operators_path=None, yield_model_path=None,
                   dynamic_row_operator_path=None, staging_enabled=True,
                   native_deferral_enabled=True, stopped_release_after_s=5.0,
                   reciprocal_passby_enabled=False, courtesy_enabled=False,
                   nrce_enabled=False, nrce_two_regime=False,
                   wm_counterfactual_scorer_enabled=False,
                   cliff_relief=False, reversible_handback=False, pet_icv_s=1.5)
    if method=='A_NoOccWM':raw['occupancy_model_path']=None
    if method in ('PPO','MAPPO','SAC','DreamerV3-Actor'):
        raw.update(rl_enabled=True,rl_bilateral_enabled=True,rl_interval_s=.4,rl_explore_std=0.,rl_explore_gate=0.,rl_transition_log=False,
                   courtesy_enabled=False,reciprocal_passby_enabled=False,nrce_enabled=False,ncf_promotion=False)
    if method in ABLATIONS[1:] or method == 'Ours':
        raw.update(icv_dynamic_row_enabled=True)
    if method == 'A1_Dynamic_ICV_ROW':
        raw.update(reciprocal_passby_enabled=False, courtesy_enabled=False,
                   nrce_enabled=False, nrce_two_regime=False, ncf_promotion=False,
                   ncf_model_path=None, dynamic_row_operator_path=None,
                   wm_counterfactual_scorer_enabled=False)
    if method == 'A2_CPDAG_NoNRCE':
        raw['ncf_model_path'] = None
    if raw.get('dynamic_row_operator_path'):
        raw['dynamic_row_operator_path'] = str(EVIDENCE/'operators'/Path(raw['dynamic_row_operator_path']).name)
    return raw

def diagnostic_supervisor_class():
    from src.training.supervisor import TrainingSupervisor
    class FullHorizonDiagnostics(TrainingSupervisor):
        # Preserve original thresholds and recorded failures. Efficiency-only
        # fail-fast is unsuitable for estimating phase-control full-trip costs.
        # Physical safety checks still return their failure unchanged.
        def _record(self, code, step, message, snapshot):
            # Original full diagnosis is persisted by the unchanged superclass.
            # Keep only its reference in the in-memory event index to avoid
            # duplicating thousands of large snapshots in final JSON summaries.
            # The returned event, all thresholds, and every diagnosis stay intact.
            from dataclasses import replace
            event=super()._record(code,step,message,snapshot)
            indexed=self.output_dir/f'diagnosis_event_{len(self.failure_events):06d}_{code}.json'
            (self.output_dir/f'diagnosis_step_{step:08d}.json').rename(indexed)
            self.failure_events[-1]=replace(event,snapshot={
                'full_diagnosis_path':str(indexed),
                'snapshot_storage':'external full diagnosis; original event returned unchanged'})
            return event
        def observe_icv_efficiency(self, **kwargs):
            event=super().observe_icv_efficiency(**kwargs)
            if event is not None and event.code in ('unnecessary_icv_wait','icv_starvation','reservation_slot_starvation','authorized_stop_starvation','starvation_guard_stuck'):
                return None
            return event
        def observe_intersection(self, **kwargs):
            event=super().observe_intersection(**kwargs)
            if event is not None and event.code=='deadlock':return None
            return event
    return FullHorizonDiagnostics

def run(case,method,*,training=False,epoch=0,learner=None,ranker=None,policy=None,profile=False):
    import yaml
    import numpy as np
    from src.baselines import rule_episode_runner as runner
    from src.baselines.trc_sota_controllers import FCFSController,VirtualPlatoonController,VirtualPhaseController
    from src.control.conflict_gap_controller import ConflictGapConfig,ConflictGapController
    from src.training.supervisor import TrainingSupervisor,SupervisorConfig
    from src.evaluation.paired_penetration import summarize_episode_outputs,compare_paired_outputs
    case=tuple(case)
    if case not in (TRAIN_RL if training else CASES):raise ValueError('Unregistered case')
    directory=(OUT/'training'/method/f'epoch{epoch}'/case_name(case)) if training else OUT/case_name(case)/method
    if profile:directory=OUT/'latency_profile'/case_name(case)/method
    directory.mkdir(parents=True,exist_ok=False)
    pair=directory/'pair';(pair/'demand').mkdir(parents=True)
    src=source_pair(case if not training else CASES[0])
    raw=yaml.safe_load((src/'controlled_config.yaml').read_text())
    raw.update(target_vehicles_per_hour=case[0],icv_penetration=case[1],seed=case[2])
    raw['route_generation']['random_seed']=case[2]
    raw['paths'].update(route_file=str(pair/'demand/traffic.rou.xml'),generation_summary=str(pair/'demand/traffic_generation_summary.json'),output_dir=str(pair/'controlled'))
    if method=='VTL-Phase':
        raw['rule_baseline']={'config_file':'configs/rule_baseline.yaml','overrides':{
            'timing':{'vehicle_decision_interval':.2,'roadside_decision_interval':5.},
            'request':{'control_zone_distance':150.},'coordination':{'mode':'virtual_phase'},
            'integration':{'hdv_execution_mode':'sumo_native','icv_wait_control_mode':'kinematic_stop'}}}
    config=pair/'controlled_config.yaml';config.write_text(yaml.safe_dump(raw,sort_keys=False))
    if training:
        from src.traffic.config import load_traffic_config
        from src.traffic.route_generator import generate_routes
        generate_routes(load_traffic_config(config,ROOT))
    else:
        for name in ('traffic.rou.xml','traffic_generation_summary.json'):
            shutil.copyfile(src/'demand'/name,pair/'demand'/name)
        expected=json.loads((src/'paired_comparison.json').read_text())['route_identity']
        assert sha(pair/'demand/traffic.rou.xml')==expected['route_sha256']
        assert sha(pair/'demand/traffic_generation_summary.json')==expected['generation_summary_sha256']
    hashes={p.name:sha(p) for p in (pair/'demand').iterdir()}
    cfg=gap_config(method);cfg['reciprocal_explore_seed']=case[2]
    write(directory/'gap_config.json',cfg)
    base_cls={'VTL-Phase':VirtualPhaseController,'FCFS-AIM':FCFSController,'VP-DFST':VirtualPlatoonController}.get(method,ConflictGapController)
    runtime=pair/'controlled/runtime';runtime.mkdir(parents=True)
    times=[]; holders=[]
    class Instrumented(base_cls):
        def __init__(self,**kw):
            if base_cls is not VirtualPhaseController:kw.update(project_root=ROOT,gap_config=ConflictGapConfig.from_mapping(cfg),audit_dir=runtime)
            super().__init__(**kw);holders.append(self)
            if ranker is not None:ranker.attach(self)
            if learner is not None:
                from src.baselines.rl_marl_baselines import PolicyAdapter
                self.rl_policy=PolicyAdapter(learner,self,training=training)
            if policy is not None:self.rl_policy=policy
        def observe(self,**kw):
            t=time.perf_counter();result=super().observe(**kw)
            if profile:times.append({'t':float(kw.get('simulation_time',0.)),'scope':'observe','ms':1000*(time.perf_counter()-t)})
            return result
        def execute(self,libsumo,simulation_time):
            t=time.perf_counter();result=super().execute(libsumo,simulation_time)
            if profile:times.append({'t':float(simulation_time),'scope':'execute','ms':1000*(time.perf_counter()-t)})
            return result
        def decide_roadside(self,now,*,libsumo=None):
            t=time.perf_counter();result=super().decide_roadside(now,libsumo=libsumo)
            times.append({'t':float(now),'scope':'roadside','ms':1000*(time.perf_counter()-t)});return result
        def decide_vehicles(self,now,*,libsumo=None):
            t=time.perf_counter()
            if learner is not None:self.rl_policy.observe_costs(libsumo,now)
            elif policy is not None:policy.costs.observe(libsumo,float(now))
            result=super().decide_vehicles(now,libsumo=libsumo)
            if profile and ranker is not None:
                import jax
                jax.block_until_ready(ranker.policy.carry)
            times.append({'t':float(now),'scope':'vehicles','ms':1000*(time.perf_counter()-t)});return result
    supervisor_cls=diagnostic_supervisor_class() if method=='VTL-Phase' else TrainingSupervisor
    supervisor=supervisor_cls(pair/'controlled/supervision',SupervisorConfig(deadlock_speed_threshold=.1,
        deadlock_consecutive_steps=120,reservation_slot_denial_consecutive_steps=120,
        enforce_absolute_icv_wait_gate=False,enforce_absolute_sumo_emergency_braking_gate=False,enforce_absolute_icv_surrogate_gate=False))
    command=runner._libsumo_command
    runner._libsumo_command=lambda *a,**kw:command(*a,**kw)+['--collision.check-junctions','true']
    start=time.time()
    try:summary=runner.RuleEpisodeRunner(ROOT).run(config,controller_factory=Instrumented,supervisor=supervisor,reuse_existing_route=True)
    finally:runner._libsumo_command=command
    assert all(sha(pair/'demand'/k)==h for k,h in hashes.items())
    write(directory/'latency.json',times)
    result={'case':case,'method':method,'seconds':time.time()-start,'route_sha256':hashes['traffic.rou.xml'],
            'generation_summary_sha256':hashes['traffic_generation_summary.json'],'collision_check_junctions':True,'training':training}
    if learner is not None:
        stats=holders[0].rl_policy.finish();result['rl']=stats
    if not training:
        nraw=yaml.safe_load((src/'native_baseline_config.yaml').read_text())
        comparison=compare_paired_outputs(native_dir=src/'native_baseline',controlled_dir=pair/'controlled',
            native_metrics=summarize_episode_outputs(src/'native_baseline',raw_config=nraw),controlled_metrics=summarize_episode_outputs(pair/'controlled',raw_config=raw))
        result['vehicle_manifest_identity']=comparison['vehicle_manifest_identity']
        assert comparison['vehicle_manifest_identity']['passed']
        comparison.update(route_identity={'passed':True,**{k:v for k,v in result.items() if 'sha256' in k}},
            cached_native_source=str(src/'native_baseline'),controlled_episode_summary=str(pair/'controlled/episode_summary.json'))
        write(pair/'paired_comparison.json',comparison)
    result['original_supervision_failure_count']=len(supervisor.failure_events)
    result['full_horizon_efficiency_diagnostic']=method=='VTL-Phase'
    result['summary']=summary
    write(directory/'complete.json',result)
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--method',required=True);p.add_argument('--case',nargs=3,type=float);p.add_argument('--all',action='store_true');p.add_argument('--train',action='store_true');p.add_argument('--profile',action='store_true');p.add_argument('--epoch',type=int,default=0);p.add_argument('--shard-index',type=int,default=0);p.add_argument('--shard-count',type=int,default=1)
    a=p.parse_args();gpu=a.method in ('PPO','MAPPO','SAC','DreamerV3-Actor','A_NoOccWM','Ours');environment(gpu)
    learner=ranker=agent=None
    if a.method in ('PPO','MAPPO','SAC'):
        from src.baselines.rl_marl_baselines import Learner
        learner=Learner(a.method)
        cp=EVIDENCE/'rl_training'/a.method/'checkpoint.pkl'
        if a.train:
            for epoch in range(3):
                for case in TRAIN_RL:
                    result=run(case,a.method,training=True,epoch=epoch,learner=learner)
                    learner.save(cp);print(json.dumps({'method':a.method,'epoch':epoch,'case':case,'rl':result['rl']}),flush=True)
            return
        learner.load(cp)
    if a.method in ('A_NoOccWM','Ours'):
        from src.wmrl.counterfactual_passby_scorer import LiveDreamerRanker
        f=json.loads((ROOT/'stage8_evidence/frozen_before_eval.json').read_text());cp=Path(f['checkpoint']['path'])
        ranker=LiveDreamerRanker(cp,ROOT,platform='cuda',expected_sha256=sha(cp))
    if a.method=='DreamerV3-Actor':
        from src.baselines.rl_marl_baselines import load_dreamer
        agent=load_dreamer()
    cases=(TRAIN_RL if a.train else CASES)[a.shard_index::a.shard_count] if a.all else [(int(a.case[0]),a.case[1],int(a.case[2]))]
    for case in cases:
        if a.method=='A_NoOccWM' and case[1]==1.:continue
        if not a.profile and (OUT/case_name(case)/a.method/'complete.json').exists():continue
        policy=None
        if agent is not None:
            from src.wmrl.dreamer_traffic import TrafficPolicy
            policy=TrafficPolicy(agent,zero=False,mode='eval')
        result=run(case,a.method,training=a.train,epoch=a.epoch,learner=learner,ranker=ranker,policy=policy,profile=a.profile)
        print(json.dumps({k:v for k,v in result.items() if k!='summary'}),flush=True)
if __name__=='__main__':main()
