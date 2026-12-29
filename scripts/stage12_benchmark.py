"""Stage 12 isolated simulation workers; historical evidence is read-only."""
from pathlib import Path
import argparse
import csv
import json
import os
import shutil
import sys
import time
import gc
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'.runtime_tmp/stage9_deps'))
from scripts.stage10_benchmark import sha, write, case_name, gap_config, diagnostic_supervisor_class
from scripts.stage11_resources import protect_worker, worker_environment, wait_for_memory
from scripts.stage12_resources import episode_scratch
OUT = ROOT/'outputs/stage12_trc_final'
EVIDENCE = ROOT/'stage12_evidence'
PENS = (.1,.2,.4,.6,.8,1.)
FLOWS = tuple(range(800,3001,200))
CASES = tuple((f,p,s) for f in FLOWS for p in PENS for s in (42,73))
REGRESSION = tuple((1400,p,s) for p in PENS for s in (42,73))
SATURATION = tuple((3000,p,42) for p in PENS)
METHODS = ('NonCoop-Rule','Signal-Control','Max-Pressure','VTL-Phase','CWM-DAG')
TEMPLATE = ROOT/'outputs/stage8_official_validation/f800_p0.1_s42/G0_Statutory/pair/controlled_config.yaml'
LOADED_BENCHMARK_SHA256 = sha(Path(__file__))
EFFICIENCY_WARNINGS = frozenset(('deadlock','unnecessary_icv_wait','icv_starvation',
    'reservation_slot_starvation','authorized_stop_starvation','starvation_guard_stuck'))
TRANSIENT_OUTPUTS = ('candidate_phases.csv','tactical_decisions.csv','hdv_rule_decisions.csv',
    'safety_decisions.csv','control_modes.csv','tripinfo.xml','vehroute.xml')


def compact_controller_rows(controller):
    """Compact historical diagnostics only; retain live safety/control rows."""
    rows=controller.rows
    rows['candidate_phases'].clear()
    rows['tactical_decisions'].clear()
    hdv=rows['hdv_rule_decisions']
    begin=getattr(controller,'_stage11_compact_hdv_count',0)
    for i in range(begin,len(hdv)):
        r=hdv[i]
        hdv[i]={'simulation_time':r['simulation_time'],'current_action':r['current_action']}
    controller._stage11_compact_hdv_count=len(hdv)
    safety=rows['safety_decisions']
    end=max(0,len(safety)-len(controller._current_control_rows))
    begin=getattr(controller,'_stage11_compact_safety_count',0)
    kept=[{k:r[k] for k in ('simulation_time','vehicle_id','failed_checks')}
          for r in safety[begin:end] if r.get('failed_checks') not in (None,'','[]',[],())]
    safety[begin:end]=kept
    controller._stage11_compact_safety_count=begin+len(kept)


def remove_transient_outputs(directory):
    for name in TRANSIENT_OUTPUTS:
        (Path(directory)/'pair/controlled'/name).unlink(missing_ok=True)


def memory_component_audit(controller,directory,now):
    """Optional diagnostic sampling, never a decision or vehicle feature."""
    def rss():
        return next(int(l.split()[1]) for l in Path('/proc/self/status').read_text().splitlines() if l.startswith('VmRSS:'))
    def size(value,seen):
        if id(value) in seen:return 0
        seen.add(id(value));total=sys.getsizeof(value)
        if isinstance(value,dict):total+=sum(size(v,seen) for v in value.values())
        elif isinstance(value,(list,tuple,set)):total+=sum(size(v,seen) for v in value)
        return total
    tables={}
    for name,rows in controller.rows.items():
        n=len(rows)
        sample=[rows[i] for i in range(0,n,max(1,n//32))][:32] if n else []
        tables[name]=dict(rows=n,estimated_bytes=sum(size(r,set()) for r in sample)*n/max(1,len(sample)))
    before=rss();gc.collect()
    import ctypes
    ctypes.CDLL(None).malloc_trim(0)
    import tracemalloc
    traced=tracemalloc.get_traced_memory() if tracemalloc.is_tracing() else None
    stats=[dict(location=str(s.traceback),bytes=s.size,count=s.count)
           for s in tracemalloc.take_snapshot().statistics('filename')[:12]] if traced else None
    write(directory/'memory_components.json',dict(simulation_time=now,rss_before_kb=before,
        rss_after_gc_trim_kb=rss(),allocated_python_blocks=sys.getallocatedblocks(),tables=tables,
        traced_python_current_and_peak_bytes=traced,top_python_allocations=stats))


def write(path, value):
    """Publish completion/progress atomically, including across interrupted runs."""
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+f'.tmp.{os.getpid()}')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    temporary.replace(path)


def environment(gpu=False):
    device=int(os.environ.get('CUDA_VISIBLE_DEVICES') or '1') if gpu else None
    os.environ.update(worker_environment(device))
    os.environ.update(JAX_PLATFORMS='cuda' if gpu else 'cpu',
        TMPDIR=str(OUT/'tmp'), XDG_CACHE_HOME=str(OUT/'cache'), PYTHONDONTWRITEBYTECODE='1')
    (OUT/'tmp').mkdir(parents=True,exist_ok=True)
    (OUT/'cache').mkdir(parents=True,exist_ok=True)


def demand(case):
    return OUT/'frozen_routes'/case_name(case)


def config_for(case, directory, signal=False):
    import yaml
    raw = yaml.safe_load(TEMPLATE.read_text())
    raw.update(target_vehicles_per_hour=case[0],icv_penetration=case[1],seed=case[2])
    raw['route_generation']['random_seed'] = case[2]
    raw['paths'].update(route_file=str(directory/'demand/traffic.rou.xml'),
        generation_summary=str(directory/'demand/traffic_generation_summary.json'),
        output_dir=str(directory/'controlled'), net_file='data/sumo/chongqing_full_signal82.net.xml' if signal else 'data/sumo/chongqing_full.net.xml')
    return raw


def freeze_routes():
    import yaml
    from src.traffic.config import load_traffic_config
    from src.traffic.route_generator import generate_routes
    records = {}
    for case in CASES + REGRESSION + SATURATION:
        dest = demand(case)
        if (dest/'manifest.json').exists():
            m = json.loads((dest/'manifest.json').read_text())
            assert all(sha(dest/'demand'/n)==h for n,h in m['sha256'].items())
            records[case_name(case)] = m
            continue
        (dest/'demand').mkdir(parents=True,exist_ok=False)
        raw = config_for(case,dest)
        config = dest/'config.yaml'; config.write_text(yaml.safe_dump(raw,sort_keys=False))
        source = None
        if case[0] in (800,1200,1400):
            source = ROOT/'outputs/stage8_official_validation'/case_name(case)/'G0_Statutory/pair'
            identity = json.loads((source/'paired_comparison.json').read_text())['route_identity']
            for name,key in [('traffic.rou.xml','route_sha256'),('traffic_generation_summary.json','generation_summary_sha256')]:
                shutil.copyfile(source/'demand'/name,dest/'demand'/name)
                assert sha(dest/'demand'/name)==identity[key]
        else:
            generate_routes(load_traffic_config(config,ROOT))
        m = dict(case=case, source=str(source) if source else 'Stage 8 TrafficConfig/generate_routes contract',
                 sha256={p.name:sha(p) for p in (dest/'demand').iterdir()},
                 generated_population=len(ET.parse(dest/'demand/traffic.rou.xml').getroot().findall('vehicle')))
        write(dest/'manifest.json',m);records[case_name(case)]=m
    write(EVIDENCE/'frozen_routes.json',records)


def safety_command(command, output):
    from scripts.stage11_native_ssm import validate_command
    validate_command(command)
    assert command[command.index('--time-to-teleport')+1] == '-1'
    command += ['--collision.check-junctions','true']
    write(output/'simulation_command.json',command)
    return command


def stage11_supervisor_class():
    """Full physical diagnoses, first efficiency snapshot plus repeat counts."""
    from dataclasses import asdict, replace
    import gzip
    from src.training.supervisor import FailureEvent, _reward_component_diagnosis
    class JournalDiagnostics(diagnostic_supervisor_class()):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            self.suppressed_efficiency_counts={}
            self._efficiency_codes_seen=set()
        def _record(self,code,step,message,snapshot):
            if code in EFFICIENCY_WARNINGS:
                if code in self._efficiency_codes_seen:
                    self.suppressed_efficiency_counts[code]=self.suppressed_efficiency_counts.get(code,0)+1
                    return FailureEvent(code,step,message,{})
                self._efficiency_codes_seen.add(code)
            event=FailureEvent(code,step,message,dict(snapshot))
            values,shares=_reward_component_diagnosis(snapshot)
            payload=dict(failure=asdict(event),abnormal_frame_trajectory=list(snapshot.get('abnormal_frame_trajectory',())),
                failed_action=snapshot.get('action'),reward_component_values=values,
                reward_component_absolute_shares=shares,recovery=self.recovery_action(event),
                policy='diagnose_rollback_and_registered_episode_boundary_presets_only')
            path=self.output_dir/'diagnoses.jsonl.gz'
            with gzip.open(path,'at',encoding='utf-8') as f:f.write(json.dumps(payload,sort_keys=True)+'\n')
            self.failure_events.append(replace(event,snapshot={'full_diagnosis_path':str(path),'record_index':len(self.failure_events)}))
            return event
    return JournalDiagnostics


class VehicleCommandAudit:
    """Delegate TraCI calls while counting every vehicle mutation by real type."""
    def __init__(self, api, counter):
        self.api, self.counter = api, counter
    def __getattr__(self, name):
        fn = getattr(self.api,name)
        if not name.startswith(('set','change','slowDown','resume','moveTo')):
            return fn
        def call(vehicle_id,*args,**kwargs):
            kind = self.api.getTypeID(vehicle_id)
            self.counter['ICV' if kind=='ICV' else 'HDV'] += 1
            return fn(vehicle_id,*args,**kwargs)
        return call


def run(case,method,ranker=None,group='scan'):
    assert group and '/' not in group and group not in ('.','..')
    # A losing claim must never clean the winning process's scratch directory.
    directory=Path('/tmp/stage12_work')/f'{group}_{case_name(case)}_{method}_{os.getpid()}'
    with episode_scratch(directory):
        try:
            return _run_episode(case,method,ranker,group,directory)
        except BaseException as exc:
            from scripts.stage12_resources import archive_failure
            archive_failure(directory,OUT/group/case_name(case)/method,exc)
            raise


def _run_episode(case,method,ranker,group,directory):
    from scripts.stage11_accelerators import install_verified
    accelerators=install_verified(method)
    import yaml
    case=tuple(case)
    assert case in CASES+REGRESSION+SATURATION and method in METHODS
    if group=='scan':
        frozen=json.loads((EVIDENCE/'frozen_before_eval.json').read_text())
        assert all(sha(ROOT/p)==h for p,h in frozen['files'].items()), 'Official inputs changed'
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
                 reciprocal_sha256=sha(ROOT/'src/control/reciprocal_passby.py'),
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
    start=time.time()
    try:
        if method in ('NonCoop-Rule','Signal-Control','Max-Pressure'):
            from scripts.stage12_signal_runtime import run_passive
            run_passive(ROOT,config,method,case,directory,safety_command)
        else:
            from src.baselines import rule_episode_runner as runner
            from src.baselines.trc_sota_controllers import VirtualPhaseController
            from src.control.conflict_gap_controller import ConflictGapConfig,ConflictGapController
            from src.training.supervisor import SupervisorConfig
            from scripts.stage12_config import calibrated_gap_config
            cfg=calibrated_gap_config('CWM-DAG');cfg['reciprocal_explore_seed']=case[2]
            cfg.update(icv_compatible_burst_enabled=True, icv_upstream_hold_certificate_enabled=True,
                       reciprocal_active_limit=16, reciprocal_cluster_limit=2)
            write(directory/'gap_config.json',cfg)
            runtime=pair/'controlled/runtime';runtime.mkdir(parents=True)
            base=ConflictGapController if method=='CWM-DAG' else VirtualPhaseController
            class Controller(base):
                def __init__(self,**kw):
                    if method=='CWM-DAG':kw.update(project_root=ROOT,gap_config=ConflictGapConfig.from_mapping(cfg),audit_dir=runtime)
                    super().__init__(**kw)
                    self.stage11_guard_events=[]
                    if ranker is not None:ranker.attach(self)
                def observe(self,**kw):
                    result=super().observe(**kw)
                    now=float(kw['simulation_time'])
                    if int(round(now*5))%300==0:
                        write(directory/'progress.json',dict(simulation_time=now,
                            vehicles=[s.to_row() for s in kw['vehicle_states']]))
                        if method=='VTL-Phase' and os.environ.get('STAGE11_MEMORY_PROFILE')=='1':
                            memory_component_audit(self,directory,now)
                    return result
                def execute(self,api,now):
                    result=super().execute(api,now)
                    compact_controller_rows(self)
                    for row in self._current_control_rows:
                        if 'in_junction_hdv_cap' in row:
                            self.stage11_guard_events.append(dict(time=now,vehicle_id=row['vehicle_id'],
                                cap=row['in_junction_hdv_cap'],commanded_speed=row.get('commanded_speed')))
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
            write(directory/'native_cache_audit.json',dict(
                original_sumo_binary_unchanged=True,
                compacted_encounter_updates=native_cache_counter()-native_cache_start))
    assert counter['HDV']==0,counter
    if method in ('NonCoop-Rule','Signal-Control','Max-Pressure'):assert counter['ICV']==0,counter
    assert all(sha(pair/'demand'/name)==h for name,h in manifest['sha256'].items())
    with (pair/'controlled/vehicle_summary.csv').open() as f:rows=list(csv.DictReader(f))
    assert len(rows)==manifest['generated_population']
    collision=list(ET.parse(pair/'controlled/collisions.xml').getroot().iter('collision'))
    types={r['vehicle_id']:r['vehicle_type'] for r in rows}
    icv=sum(any(types.get(c.get(k))=='ICV' for k in ('collider','victim')) for c in collision)
    ep=json.loads((pair/'controlled/episode_summary.json').read_text())
    result=dict(case=case,method=method,seconds=time.time()-start,generated_population=len(rows),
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
    files={str(p.relative_to(directory)):sha(p) for p in directory.rglob('*') if p.is_file()}
    shutil.copytree(directory,final_directory,dirs_exist_ok=True)
    assert all(sha(final_directory/name)==digest for name,digest in files.items())
    write(final_directory/'copy_verification.json',dict(verified=True,sha256=files,scratch_path=str(directory)))
    write(final_directory/'complete.json',result)
    print(json.dumps(result),flush=True)
    return result


def main():
    protect_worker()
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true')
    p.add_argument('--method',choices=METHODS);p.add_argument('--case',nargs=3,type=float)
    p.add_argument('--group',default='scan');p.add_argument('--shard',type=int);p.add_argument('--shards',type=int,default=3)
    p.add_argument('--regression',action='store_true')
    a=p.parse_args();wait_for_memory();environment(a.method=='CWM-DAG')
    if a.prepare:
        freeze_routes();return
    ranker=None
    if a.method=='CWM-DAG':
        from src.wmrl.counterfactual_passby_scorer import LiveDreamerRanker
        frozen=json.loads((ROOT/'stage8_evidence/frozen_before_eval.json').read_text())
        cp=Path(frozen['checkpoint']['path'])
        assert sha(cp)==frozen['checkpoint']['sha256']
        ranker=LiveDreamerRanker(cp,ROOT,platform='cuda',expected_sha256=frozen['checkpoint']['sha256'])
    matrix=tuple(c for c in CASES+REGRESSION if c[0] in (800,1200,1400)) if a.regression else CASES+REGRESSION+SATURATION
    cases=matrix[a.shard::a.shards] if a.shard is not None else [(int(a.case[0]),a.case[1],int(a.case[2]))]
    for case in cases:
        wait_for_memory()
        try:
            run(case,a.method,ranker,a.group)
        finally:
            gc.collect()


if __name__=='__main__':main()
