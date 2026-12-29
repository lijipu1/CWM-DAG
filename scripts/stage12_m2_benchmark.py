"""Stage 12 curriculum and frozen viable-domain episodes; no historical writes."""
from pathlib import Path
import argparse,csv,json,os,shutil,sys,time,gc,xml.etree.ElementTree as ET
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.stage12_benchmark import (OUT,EVIDENCE,sha,write,case_name,gap_config,demand,
    config_for,safety_command,VehicleCommandAudit,stage11_supervisor_class,
    compact_controller_rows,remove_transient_outputs,memory_component_audit,environment)
from scripts.stage11_resources import protect_worker,wait_for_memory
from scripts.stage12_resources import episode_scratch
LOADED_BENCHMARK_SHA256=sha(Path(__file__))
METHODS=('NonCoop-Rule','Signal-Control','Max-Pressure','VTL-Phase','FCFS-AIM','VP-DFST','PPO','MAPPO','SAC',
    'DreamerV3-Actor','CGC-Statutory','CWM-DAG','A1_Dynamic_ICV_ROW','A2_CPDAG_NoNRCE',
    'A3_CPDAG_NRCE_DefaultOp','A4_CPDAG_NRCE_Random6','A5_CPDAG_NRCE_LLM6','A_NoOccWM')


def registered_cases(group):
    if group in ('m2_development','m2_development_v5'):
        return tuple(tuple(c) for c in json.loads((EVIDENCE/'development_plan.json').read_text())['cases'])
    if group=='m2_training':
        return tuple(tuple(c) for c in json.loads((EVIDENCE/'training_plan.json').read_text())['curriculum'])
    if group=='m2_calibration':
        return tuple(tuple(c) for c in json.loads((EVIDENCE/'audit_plan.json').read_text())['calibration'])
    if group=='m2_latency':
        return tuple(tuple(c) for c in json.loads((EVIDENCE/'latency_plan.json').read_text())['latency'])
    plan=json.loads((EVIDENCE/'m2_plan.json').read_text())
    key={'m2_training':'curriculum','m2_calibration':'calibration','m2_sota':'evaluation','m2_latency':'latency'}[group]
    return tuple(tuple(c) for c in plan[key])


def run(case,method,ranker=None,group='m2_sota',learner=None,policy=None,training=False,profile=False):
    assert group and '/' not in group and group not in ('.','..')
    # A losing claim must never clean the winning process's scratch directory.
    directory=Path('/tmp/stage12_work')/f'{group}_{case_name(case)}_{method}_{os.getpid()}'
    with episode_scratch(directory):
        try:
            return _run_episode(case,method,ranker,group,directory,learner,policy,training,profile)
        except BaseException as exc:
            from scripts.stage12_resources import archive_failure
            archive_failure(directory,OUT/group/case_name(case)/method,exc)
            raise


def _run_episode(case,method,ranker,group,directory,learner,policy,training,profile):
    from scripts.stage11_accelerators import install_verified
    accelerators=install_verified(method)
    import yaml
    case=tuple(case)
    assert method in METHODS
    assert case in registered_cases(group), 'Unregistered Stage 12 case'
    if group in ('m2_sota','m2_latency'):
        frozen=json.loads((EVIDENCE/'frozen_before_eval.json').read_text())
        assert all(sha(ROOT/name)==digest for name,digest in frozen['files'].items())
    final_directory=OUT/group/case_name(case)/method
    if (final_directory/'complete.json').exists():
        result=json.loads((final_directory/'complete.json').read_text())
        if method=='CWM-DAG':assert result['controller_sha256']==sha(ROOT/'src/control/conflict_gap_controller.py')
        return result
    try:
        final_directory.mkdir(parents=True,exist_ok=False)
    except FileExistsError:
        return None
    directory.mkdir(parents=True,exist_ok=False)
    loaded_controller_hash=sha(ROOT/'src/control/conflict_gap_controller.py')
    started=dict(case=case,method=method,controller_sha256=loaded_controller_hash,time=time.time(),scratch_path=str(directory),
                 benchmark_sha256=LOADED_BENCHMARK_SHA256,worker_pid=os.getpid(),compact_diagnostics=True,
                 equivalent_accelerators=accelerators)
    write(directory/'started.json',started)
    write(final_directory/'started.json',started)
    pair=directory/'pair';(pair/'demand').mkdir(parents=True)
    manifest=json.loads((demand(case)/'manifest.json').read_text())
    for name,h in manifest['sha256'].items():
        shutil.copyfile(demand(case)/'demand'/name,pair/'demand'/name)
        assert sha(pair/'demand'/name)==h
    raw=config_for(case,pair,method in ('Signal-Control','Max-Pressure'))
    if method=='VTL-Phase':
        raw['rule_baseline']={'config_file':'configs/rule_baseline.yaml','overrides':{
            'timing':{'vehicle_decision_interval':.2,'roadside_decision_interval':5.},
            'request':{'control_zone_distance':150.},'coordination':{'mode':'virtual_phase'},
            'integration':{'hdv_execution_mode':'sumo_native','icv_wait_control_mode':'kinematic_stop'}}}
    config=pair/'controlled_config.yaml';config.write_text(yaml.safe_dump(raw,sort_keys=False))
    counter={'ICV':0,'HDV':0}
    import libsumo
    from scripts.stage11_native_ssm import counter as native_cache_counter
    native_cache_start=native_cache_counter()
    original_vehicle=libsumo.vehicle
    libsumo.vehicle=VehicleCommandAudit(original_vehicle,counter)
    start=time.time();holders=[];latencies=[]
    try:
        if method in ('NonCoop-Rule','Signal-Control','Max-Pressure'):
            from scripts.stage12_signal_runtime import run_passive
            latencies=run_passive(ROOT,config,method,case,directory,safety_command,profile=profile)
        else:
            from src.baselines import rule_episode_runner as runner
            from src.baselines.trc_sota_controllers import VirtualPhaseController,FCFSController,VirtualPlatoonController
            from src.control.conflict_gap_controller import ConflictGapConfig,ConflictGapController
            from src.training.supervisor import SupervisorConfig
            if group.startswith(('m2_development','operator_dev_')):
                cfg=gap_config('Ours' if method=='CWM-DAG' else method)
            else:
                from scripts.stage12_config import calibrated_gap_config
                cfg=calibrated_gap_config(method)
            cfg['reciprocal_explore_seed']=case[2]
            cfg.update(icv_compatible_burst_enabled=True,icv_upstream_hold_certificate_enabled=True,
                       reciprocal_active_limit=16,reciprocal_cluster_limit=2)
            if group in ('m2_calibration','m2_development','m2_development_v5'):cfg['hdv_interval_log']=True
            write(directory/'gap_config.json',cfg)
            runtime=pair/'controlled/runtime';runtime.mkdir(parents=True)
            base={'VTL-Phase':VirtualPhaseController,'FCFS-AIM':FCFSController,'VP-DFST':VirtualPlatoonController}.get(method,ConflictGapController)
            holders=[];latencies=[]
            class Controller(base):
                def __init__(self,**kw):
                    if base is not VirtualPhaseController:kw.update(project_root=ROOT,gap_config=ConflictGapConfig.from_mapping(cfg),audit_dir=runtime)
                    super().__init__(**kw)
                    self.stage11_guard_events=[];holders.append(self)
                    if ranker is not None:ranker.attach(self)
                    if learner is not None:
                        from src.baselines.rl_marl_baselines import PolicyAdapter
                        self.rl_policy=PolicyAdapter(learner,self,training=training)
                    if policy is not None:self.rl_policy=policy
                def observe(self,**kw):
                    tick=time.perf_counter()
                    result=super().observe(**kw)
                    now=float(kw['simulation_time'])
                    if profile:latencies.append(dict(t=now,scope='observe',ms=1000*(time.perf_counter()-tick)))
                    if int(round(now*5))%300==0:
                        write(directory/'progress.json',dict(simulation_time=now,
                            vehicles=[s.to_row() for s in kw['vehicle_states']]))
                        if method=='VTL-Phase' and os.environ.get('STAGE11_MEMORY_PROFILE')=='1':
                            memory_component_audit(self,directory,now)
                    return result
                def execute(self,api,now):
                    tick=time.perf_counter()
                    result=super().execute(api,now)
                    if profile:latencies.append(dict(t=float(now),scope='execute',ms=1000*(time.perf_counter()-tick)))
                    compact_controller_rows(self)
                    for row in self._current_control_rows:
                        if 'in_junction_hdv_cap' in row:
                            self.stage11_guard_events.append(dict(time=now,vehicle_id=row['vehicle_id'],
                                cap=row['in_junction_hdv_cap'],commanded_speed=row.get('commanded_speed')))
                    return result
                def decide_roadside(self,now,*,libsumo=None):
                    start=time.perf_counter()
                    result=super().decide_roadside(now,libsumo=libsumo)
                    if profile:latencies.append(dict(t=float(now),scope='roadside',ms=1000*(time.perf_counter()-start)))
                    return result
                def decide_vehicles(self,now,*,libsumo=None):
                    start=time.perf_counter()
                    if learner is not None:self.rl_policy.observe_costs(libsumo,now)
                    elif policy is not None:policy.costs.observe(libsumo,float(now))
                    result=super().decide_vehicles(now,libsumo=libsumo)
                    if profile and ranker is not None:
                        import jax
                        jax.block_until_ready(ranker.policy.carry)
                    if profile:latencies.append(dict(t=float(now),scope='vehicles',ms=1000*(time.perf_counter()-start)))
                    return result
                def close(self):
                    super().close()
                    write(directory/'hdv_guard_events.json',self.stage11_guard_events)
            supervisor=stage11_supervisor_class()(pair/'controlled/supervision',SupervisorConfig(
                deadlock_speed_threshold=.1,deadlock_consecutive_steps=120,reservation_slot_denial_consecutive_steps=120,
                enforce_absolute_icv_wait_gate=False,enforce_absolute_sumo_emergency_braking_gate=False,enforce_absolute_icv_surrogate_gate=False))
            # Same diagnostic thresholds as Stage 10; safety termination stays active.
            original=runner._libsumo_command
            runner._libsumo_command=lambda config,output:safety_command(original(config,output),output)
            try:
                runner.RuleEpisodeRunner(ROOT).run(config,controller_factory=Controller,supervisor=supervisor,reuse_existing_route=True)
            finally:
                runner._libsumo_command=original
                write(pair/'controlled/supervision/efficiency_warning_counts.json',
                    dict(first_occurrences=sorted(supervisor._efficiency_codes_seen),
                         suppressed_repeats=supervisor.suppressed_efficiency_counts))
    finally:
        libsumo.vehicle=original_vehicle
        write(directory/'command_audit.json',counter)
        if native_cache_start is not None:
            write(directory/'native_cache_audit.json',dict(original_sumo_binary_unchanged=True,
                  compacted_encounter_updates=native_cache_counter()-native_cache_start))
    rl=holders[0].rl_policy.finish() if learner is not None else None
    if profile:write(directory/'latency.json',latencies)
    assert counter['HDV']==0,counter
    if method in ('NonCoop-Rule','Signal-Control','Max-Pressure'):assert counter['ICV']==0,counter
    assert all(sha(pair/'demand'/name)==h for name,h in manifest['sha256'].items())
    with (pair/'controlled/vehicle_summary.csv').open() as f:rows=list(csv.DictReader(f))
    assert len(rows)==manifest['generated_population']
    collision=list(ET.parse(pair/'controlled/collisions.xml').getroot().iter('collision'))
    types={r['vehicle_id']:r['vehicle_type'] for r in rows}
    icv=sum(any(types.get(c.get(k))=='ICV' for k in ('collider','victim')) for c in collision)
    ep=json.loads((pair/'controlled/episode_summary.json').read_text())
    result=dict(case=case,method=method,training=training,rl=rl,seconds=time.time()-start,generated_population=len(rows),
        completed=sum(r['completed']=='True' for r in rows),icv_collisions=icv,total_collisions=len(collision),
        command_audit=counter,route_sha256=manifest['sha256']['traffic.rou.xml'],
        controller_sha256=loaded_controller_hash,
        terminated_early=ep.get('training_terminated_early',False),
        hdv_control_commands=counter['HDV'],icv_control_commands=counter['ICV'])
    for kind in ('ICV','All'):
        selected=[r for r in rows if kind=='All' or r['vehicle_type']==kind]
        result[kind]={metric:sum(float(r[metric] or 0) for r in selected)/len(selected)
                      for metric in ('waiting_time','time_loss')}
    # Copy only closed files, verify the bytes, and publish completion last.
    # Interrupted copies remain visibly incomplete and cannot enter statistics.
    remove_transient_outputs(directory)
    # These append-only debug traces are not metric inputs. Preserve their
    # complete bytes losslessly while avoiding large persistent text dumps.
    import gzip
    for trace in (pair/'controlled/runtime').glob('*.jsonl'):
        with trace.open('rb') as source,gzip.open(str(trace)+'.gz','wb',compresslevel=1) as dest:
            shutil.copyfileobj(source,dest,1024*1024)
        trace.unlink()
    files={str(p.relative_to(directory)):sha(p) for p in directory.rglob('*') if p.is_file()}
    shutil.copytree(directory,final_directory,dirs_exist_ok=True)
    assert all(sha(final_directory/name)==digest for name,digest in files.items())
    write(final_directory/'copy_verification.json',dict(verified=True,sha256=files,scratch_path=str(directory)))
    write(final_directory/'complete.json',result)
    print(json.dumps(result),flush=True)
    return result


def training_state(learner,path,load=False):
    """Atomic resumable optimizer, RNG and SAC replay state; no seed reset."""
    import gzip,pickle
    if load:
        with gzip.open(path,'rb') as f:state=pickle.load(f)
        assert state.pop('algorithm')==learner.algorithm
        learner.rng.bit_generator.state=state.pop('numpy_rng')
        for key,value in state.items():setattr(learner,key,value)
        return
    import jax
    keys=('algorithm','ap','astate','vp','vstate','qp','qstate','target','logalpha',
          'alpha_state','key','count','episodes','scale','return_count','return_sum',
          'return_sq','replay','logs')
    state=jax.device_get({k:getattr(learner,k) for k in keys})
    state['numpy_rng']=learner.rng.bit_generator.state
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    with gzip.open(temporary,'wb',compresslevel=1) as f:pickle.dump(state,f,protocol=5)
    temporary.replace(path)


def main():
    protect_worker()
    ap=argparse.ArgumentParser()
    ap.add_argument('--method',required=True,choices=METHODS)
    ap.add_argument('--case',nargs=3,type=float)
    ap.add_argument('--train',action='store_true')
    ap.add_argument('--group',default='m2_sota',choices=('m2_sota','m2_calibration','m2_latency','m2_development','m2_development_v5'))
    args=ap.parse_args()
    gpu=args.method in ('PPO','MAPPO','SAC','DreamerV3-Actor','CWM-DAG','A_NoOccWM')
    environment(gpu);wait_for_memory()
    learner=ranker=policy=None
    if args.method in ('PPO','MAPPO','SAC'):
        from src.baselines.rl_marl_baselines import Learner
        directory=EVIDENCE/'rl_training'/args.method
        learner=Learner(args.method,seed=2101,diagnostic_dir=directory)
        if args.train:
            state=directory/'resume.pkl.gz'
            if state.exists():training_state(learner,state,load=True)
            curriculum=registered_cases('m2_training')
            from scripts.stage12_m2_support import individual, archive_trajectory
            for index,case in enumerate(curriculum):
                frozen=json.loads((EVIDENCE/'training_frozen_inputs.json').read_text())
                assert all(sha(ROOT/p)==h for p,h in frozen['files'].items()), 'Training dependencies changed'
                if index<learner.episodes:
                    # The learner checkpoint commits the episode; finish any
                    # interrupted metrics/archive work without training twice.
                    individual((case,args.method,'m2_training'))
                    archive_trajectory(OUT/'m2_training'/case_name(case)/args.method/'pair/controlled')
                    continue
                target=OUT/'m2_training'/case_name(case)/args.method
                # The learner state is the commit point. A crash after episode
                # output but before its state checkpoint requires exact replay.
                if target.exists():
                    interrupted=OUT/'training_interrupted'/args.method/(case_name(case)+'_'+str(time.time_ns()))
                    interrupted.parent.mkdir(parents=True,exist_ok=True)
                    target.rename(interrupted)
                wait_for_memory()
                result=run(case,args.method,group='m2_training',learner=learner,training=True)
                assert learner.episodes==index+1
                training_state(learner,state)
                write(directory/'progress.json',dict(episodes=learner.episodes,case=case,state_sha256=sha(state)))
                gc.collect()
                individual((case,args.method,'m2_training'))
                archive_trajectory(target/'pair/controlled')
            assert learner.episodes==24
            checkpoint=directory/'checkpoint.pkl'
            learner.save(checkpoint)
            write(directory/'complete.json',dict(algorithm=args.method,episodes=24,
                  curriculum=curriculum,checkpoint_sha256=sha(checkpoint),
                  controller_sha256=sha(ROOT/'src/control/conflict_gap_controller.py')))
            return
        learner.load(directory/'checkpoint.pkl')
    if args.train:ap.error('--train requires PPO, MAPPO or SAC')
    if args.method in ('CWM-DAG','A_NoOccWM'):
        from src.wmrl.counterfactual_passby_scorer import LiveDreamerRanker
        frozen=json.loads((ROOT/'stage8_evidence/frozen_before_eval.json').read_text())
        cp=Path(frozen['checkpoint']['path'])
        ranker=LiveDreamerRanker(cp,ROOT,platform='cuda',expected_sha256=frozen['checkpoint']['sha256'])
    if args.method=='DreamerV3-Actor':
        from src.baselines.rl_marl_baselines import load_dreamer
        from src.wmrl.dreamer_traffic import TrafficPolicy
        policy=TrafficPolicy(load_dreamer(EVIDENCE/'rl_training/DreamerV3-Actor'),zero=False,mode='eval')
    if args.case is None:ap.error('--case is required for evaluation')
    case=(int(args.case[0]),args.case[1],int(args.case[2]))
    run(case,args.method,ranker=ranker,group=args.group,learner=learner,policy=policy,
        profile=args.group=='m2_latency')


if __name__=='__main__':main()
