"""Stage 13 episode runner derived from the frozen Stage 12 runner.
The control loop, supervision, and VehicleCommandAudit remain unchanged.
"""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage13_common import *
import argparse,csv,gzip,xml.etree.ElementTree as ET
from scripts.stage12_benchmark import (VehicleCommandAudit,stage11_supervisor_class,
    compact_controller_rows,remove_transient_outputs,memory_component_audit)
from scripts.stage13_stress_runtime import demand,config_for,safety_command,prepare_routes,runtime_root,install_metric_geometry
LOADED_BENCHMARK_SHA256=sha(Path(__file__))
def _run_episode(case,method,ranker,group,directory,learner,policy,training,profile,job):
    from scripts.stage11_accelerators import install_verified
    from scripts import stage11_benchmark
    stage11_benchmark.ROOT=SOURCE
    accelerators=install_verified(method)
    import yaml
    case=tuple(case)
    assert case == tuple(job["case"])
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
    manifest=json.loads((demand(job)/'manifest.json').read_text())
    for name,h in manifest['sha256'].items():
        shutil.copyfile(demand(job)/'demand'/name,pair/'demand'/name)
        assert sha(pair/'demand'/name)==h
    raw=config_for(case,pair,method in ('Signal-Control','Max-Pressure'),job)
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
            from scripts.stage13_stress_runtime import run_passive
            latencies=run_passive(ROOT,config,method,case,directory,safety_command,profile=profile,job=job)
        else:
            from src.baselines import rule_episode_runner as runner
            from src.baselines.trc_sota_controllers import VirtualPhaseController,FCFSController,VirtualPlatoonController
            from src.control.conflict_gap_controller import ConflictGapConfig,ConflictGapController
            from src.training.supervisor import SupervisorConfig
            from scripts.stage13_protocol import config as module_config
            cfg=module_config('V5' if job.get('topology') and method=='V6' else method,job.get('setting'))
            if job.get('topology'):
                write(directory/'transfer_protocol.json',dict(model='CWM-DAG' if method=='V6' else method,
                    exact_crn_enabled=False,reason='Frozen latent checkpoint uses original physical-lane geometry; structural and symbolic transfer only',
                    conformal_recalibration=False))
            cfg['reciprocal_explore_seed']=case[2]
            if group in ('m2_calibration','m2_development','m2_development_v5'):cfg['hdv_interval_log']=True
            write(directory/'gap_config.json',cfg)
            runtime=pair/'controlled/runtime';runtime.mkdir(parents=True)
            base={'VTL-Phase':VirtualPhaseController,'FCFS-AIM':FCFSController,'VP-DFST':VirtualPlatoonController}.get(method,ConflictGapController)
            holders=[];latencies=[]
            class Controller(base):
                def __init__(self,**kw):
                    if base is not VirtualPhaseController:kw.update(project_root=runtime_root(job),gap_config=ConflictGapConfig.from_mapping(cfg),audit_dir=runtime)
                    super().__init__(**kw)
                    self.stage11_guard_events=[];holders.append(self)
                    self.fallbacks=0;self.control_rows=0
                    if job.get('severity') and not job.get('bypass_channel',False):
                        from scripts.stage13_perception import Channel
                        import libsumo
                        self.channel=Channel(libsumo,job)
                    if ranker is not None and not job.get('topology'):ranker.attach(self)
                    if learner is not None:
                        from src.baselines.rl_marl_baselines import PolicyAdapter
                        self.rl_policy=PolicyAdapter(learner,self,training=training)
                    if policy is not None:self.rl_policy=policy
                def observe(self,**kw):
                    tick=time.perf_counter()
                    if job.get('severity') and not job.get('bypass_channel',False):kw=self.channel.observe(kw)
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
                    if job.get('severity') and not job.get('bypass_channel',False):api=self.channel.proxy
                    result=super().execute(api,now)
                    for row in self._current_control_rows:
                        self.control_rows+=1
                        self.fallbacks+=bool(row.get('physical_guard_revoked_entry') or row.get('in_junction_hdv_cap') is not None)

                    if profile:latencies.append(dict(t=float(now),scope='execute',ms=1000*(time.perf_counter()-tick)))
                    compact_controller_rows(self)
                    for row in self._current_control_rows:
                        if 'in_junction_hdv_cap' in row:
                            self.stage11_guard_events.append(dict(time=now,vehicle_id=row['vehicle_id'],
                                cap=row['in_junction_hdv_cap'],commanded_speed=row.get('commanded_speed')))
                    return result
                def decide_roadside(self,now,*,libsumo=None):
                    start=time.perf_counter()
                    result=super().decide_roadside(now,libsumo=self.channel.proxy if job.get('severity') and not job.get('bypass_channel',False) else libsumo)
                    if profile:latencies.append(dict(t=float(now),scope='roadside',ms=1000*(time.perf_counter()-start)))
                    return result
                def decide_vehicles(self,now,*,libsumo=None):
                    start=time.perf_counter()
                    if learner is not None:self.rl_policy.observe_costs(libsumo,now)
                    elif policy is not None:policy.costs.observe(libsumo,float(now))
                    result=super().decide_vehicles(now,libsumo=self.channel.proxy if job.get('severity') and not job.get('bypass_channel',False) else libsumo)
                    if profile and ranker is not None:
                        import jax
                        jax.block_until_ready(ranker.policy.carry)
                    if profile:latencies.append(dict(t=float(now),scope='vehicles',ms=1000*(time.perf_counter()-start)))
                    return result
                def close(self):
                    if job.get('severity') and not job.get('bypass_channel',False):self.channel.close(directory/'perception_channel.json')
                    super().close()
                    write(directory/'hdv_guard_events.json',self.stage11_guard_events)
            supervisor=stage11_supervisor_class()(pair/'controlled/supervision',SupervisorConfig(
                deadlock_speed_threshold=.1,deadlock_consecutive_steps=120,reservation_slot_denial_consecutive_steps=120,
                enforce_absolute_icv_wait_gate=False,enforce_absolute_sumo_emergency_braking_gate=False,enforce_absolute_icv_surrogate_gate=False))
            # Same diagnostic thresholds as Stage 10; safety termination stays active.
            original=runner._libsumo_command
            runner._libsumo_command=lambda config,output:safety_command(original(config,output),output,job)
            try:
                runner.RuleEpisodeRunner(runtime_root(job)).run(config,controller_factory=Controller,supervisor=supervisor,reuse_existing_route=True)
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
    from scripts.stage13_stress_measurements import extract,compress_raw
    metrics=extract(directory,job,result,holders)
    if holders and hasattr(holders[0],'channel'):
        channel=holders[0].channel
        metrics['perception']=dict(channel.stats)
        metrics['shield_fallback_rate_pct']=100*holders[0].fallbacks/max(1,holders[0].control_rows)
        write(directory/'metrics.json',metrics)
    result['metrics_sha256']=sha(directory/'metrics.json')
    remove_transient_outputs(directory)
    compress_raw(directory)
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


def run_unlocked(job,ranker=None,learner=None,policy=None):
    from scripts.stage13_measurements import emissions
    case=tuple(job['case']);method=job['method'];group=job['group']
    final=OUT/group/case_name(case)/method
    if (final/'complete.json').exists():return json.loads((final/'complete.json').read_text())
    if group=='representative':
        canonical=OUT/'canonical'/case_name(case)/method
        if (canonical/'complete.json').exists():
            metrics=json.loads((canonical/'metrics.json').read_text())
            if metrics.get('stage12_equivalence',{}).get('passed'):
                metrics.update(group=group,reused_from=str(canonical.relative_to(ROOT)))
                write(final/'metrics.json',metrics)
                result=json.loads((canonical/'complete.json').read_text())
                result.update(reused_from=str(canonical.relative_to(ROOT)),metrics_sha256=sha(final/'metrics.json'))
                write(final/'complete.json',result);return result
    prepare_routes(job)
    if final.exists():
        failed=OUT/'interrupted'/f'{group}_{case_name(case)}_{method}_{time.time_ns()}'
        failed.parent.mkdir(exist_ok=True);final.rename(failed)
    directory=SCRATCH/f'{group}_{case_name(case)}_{method}_{os.getpid()}'
    with episode_scratch(directory),emissions(job.get('emissions',True)):
        try:return _run_episode(case,method,ranker,group,directory,learner,policy,False,False,job)
        except BaseException as e:
            if directory.exists():shutil.copytree(directory,final,dirs_exist_ok=True)
            write(final/'failed.json',dict(error=repr(e),job=job))
            raise

def run(job,**kwargs):
    from scripts.stage13_equivalence import guarded_run
    return guarded_run(run_unlocked,job,**kwargs)

def main():
    p=argparse.ArgumentParser();p.add_argument('--jobs',required=True);p.add_argument('--device',type=int)
    a=p.parse_args();environment(a.device);protect_inputs()
    jobs=json.loads(Path(a.jobs).read_text())
    if isinstance(jobs,dict) and 'shared_queue' in jobs:
        from scripts.stage13_shared_queue import shared_jobs
        from itertools import chain
        jobs=chain(jobs.get('priority_jobs',[]),shared_jobs(jobs['shared_queue']))
    else:jobs=jobs if isinstance(jobs,list) else [jobs]
    ranker=None;learners={};policy=None;dreamer_agent=None;dreamer_action_counter=None
    with admission(a.device):
        for job in jobs:
            memory_gate();method=job['method']
            try:
                learner=None;current_ranker=None;current_policy=None
                if method in ('CWM-DAG','V6','V6-noOcc','V6-noNCF') and not job.get('topology'):
                    if ranker is None:
                        from src.wmrl.counterfactual_passby_scorer import LiveDreamerRanker
                        frozen=json.loads((ROOT/'stage8_evidence/frozen_before_eval.json').read_text())['checkpoint']
                        ranker=LiveDreamerRanker(Path(frozen['path']),OUT/'model_runtime',platform='cuda',expected_sha256=frozen['sha256'])
                    current_ranker=ranker
                if method in ('PPO','MAPPO','SAC'):
                    import jax
                    jax.config.update('jax_transfer_guard','allow')
                    from src.baselines.rl_marl_baselines import Learner
                    if method not in learners:
                        item=Learner(method,seed=2101,require_gpu=a.device is not None,diagnostic_dir=OUT/'policy_runtime'/method)
                        item.load(SOURCE/'stage12_evidence/rl_training'/method/'checkpoint.pkl');learners[method]=item
                    learner=learners[method]
                if method=='DreamerV3-Actor':
                    from src.baselines.rl_marl_baselines import load_dreamer
                    from src.wmrl.dreamer_traffic import TrafficPolicy
                    if dreamer_agent is None:
                        dreamer_agent=load_dreamer(OUT/'policy_runtime/DreamerV3-Actor')
                        dreamer_action_counter=int(dreamer_agent.n_actions)
                    # A fresh episode starts from the checkpoint PRNG counter
                    # and a fresh recurrent state, just like the frozen runner.
                    with dreamer_agent.n_actions.lock:dreamer_agent.n_actions.value=dreamer_action_counter
                    policy=TrafficPolicy(dreamer_agent,zero=False,mode='eval')
                    current_policy=policy
                run(job,ranker=current_ranker,learner=learner,policy=current_policy)
            except Exception as e:
                import traceback
                traceback.print_exc()
                write(OUT/job['group']/case_name(job['case'])/method/'worker_error.json',dict(error=repr(e),job=job))
                if job.get('stop_on_failure',False):raise
            gc.collect()
            import ctypes
            ctypes.CDLL(None).malloc_trim(0)
if __name__=='__main__':main()
