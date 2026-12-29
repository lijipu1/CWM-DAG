#!/usr/bin/env python3
"""Paired development benchmark with scoped storage protection.

No blind seeds, GPU allocation, service management, disk cleanup or shortened
horizons. Each arm uses the historical paired evaluator and its unchanged gates.
Only one SUMO episode runs at a time. A blocked run records null metrics.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import subprocess

ROOT=Path(__file__).resolve().parents[1]
RUNTIME_TMP = ROOT / '.runtime_tmp'
RUNTIME_TMP.mkdir(exist_ok=True)
os.environ.update(TMPDIR=str(RUNTIME_TMP), TMP=str(RUNTIME_TMP), TEMP=str(RUNTIME_TMP),
                  XDG_CACHE_HOME=str(RUNTIME_TMP/'cache'), CUDA_VISIBLE_DEVICES='', JAX_PLATFORMS='cpu',
                  OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
SAFETY=('collision_noninferiority','teleport_noninferiority','critical_conflict_noninferiority',
        'control_relevant_overlap_free','emergency_braking_noninferiority',
        'trajectory_emergency_deceleration_noninferiority')
DEVELOPMENT=frozenset((1001,1002,1003,1004,1069,1070,1071,1072,7,13))


def write(path,value):
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n')


def capacity():
    return {str(p):shutil.disk_usage(p).free for p in (Path('/'),Path('/data'),ROOT)}


def require_capacity():
    free=capacity()
    if free[str(ROOT)] < 50*2**30 or free['/'] < 5*2**30:
        raise RuntimeError('Worktree 50 GiB / root 5 GiB floor: '+json.dumps(free))
    return free


def rows(path):
    with path.open() as f: return list(csv.DictReader(f))


def group_deltas(records):
    result={}
    for kind in ('ICV','HDV'):
        group=[r for r in records if r['vehicle_type']==kind]
        result[kind]={'count':len(group)}
        for metric in ('waiting_time','time_loss'):
            values=[float(r[metric+'_delta']) for r in group]
            result[kind].update({metric+'_mean_delta_s':sum(values)/len(values) if values else None,
                                metric+'_max_delta_s':max(values) if values else None})
        result[kind]['individual_over_2s_count']=sum(max(float(r['waiting_time_delta']),float(r['time_loss_delta']))>2. for r in group)
    return result


def metrics(pair,comparison):
    episode=json.loads((pair/'controlled/episode_summary.json').read_text())
    audit=json.loads((pair/'controlled/runtime/conflict_gap_audit.json').read_text())
    deltas=rows(pair/'paired_vehicle_deltas.csv')
    return dict(completion={k:episode.get(k) for k in ('all_arrived','generated_vehicle_count','departed_vehicle_count','arrived_vehicle_count','pending_depart_count',
        'active_vehicle_count','termination_reason','hdv_control_command_count')},
        safety_gates={k:comparison['supervision_gates'][k] for k in SAFETY},
        all_original_gates=comparison['supervision_gates'],eligible_for_aggregate=comparison['eligible_for_aggregate'],
        paired_deltas=group_deltas(deltas),rolling=None,
        reciprocal_audit=audit.get('reciprocal_passby',{}))


def run_pair(out,flow,seed,arm,operator=None,penetration=.6,*,clean_head_to_head=False):
    if seed not in DEVELOPMENT: raise ValueError("Unregistered seed")
    require_capacity()
    import yaml
    from scripts.run_conflict_gap_matrix import _matrix_module
    from src.control.conflict_gap_controller import ConflictGapConfig,ConflictGapController
    from src.evaluation.paired_penetration import run_paired_penetration_episode
    from src.baselines import rule_episode_runner as runner
    from src.env.sumo_env import SumoEnv
    matrix=_matrix_module();curriculum=matrix._load_curriculum(ROOT/'configs/historical_v348.yaml')
    curriculum['episode']['target_vehicles_per_hour']=flow
    raw=yaml.safe_load((ROOT/'configs/wmrl/entity_graph_zero.yaml').read_text())
    raw.update(courtesy_enabled=arm not in ('G0','G0_Statutory'),rl_enabled=False,rl_transition_log=False,plan_log=True,
               observed_occupancy_guard=True,swept_footprint_guard=True,preconflict_hold_guard=True,
               native_hold_handback_guard=True,replan_committed_crossing_pair=True,
               native_proxy_adopted_only=True,handback_dependency_lock=True,
               handback_dependency_lock_stopped_exempt=True,
               reciprocal_passby_enabled=arm not in ('G0','G0_Statutory','G0c_Courtesy'),dynamic_row_operator_path=str(operator) if operator else None)
    if clean_head_to_head:
        raw.update(courtesy_enabled=arm == 'G0c_Courtesy', courtesy_max_delay_s=1.0)
    gap=ConflictGapConfig.from_mapping(raw)
    directory=out/f'f{flow}_p{penetration:g}_s{seed}'/arm;directory.mkdir(parents=True)
    write(directory/'gap_config.json',raw)
    base=matrix._write_base(curriculum,directory/'base.yaml',penetration=penetration)
    def provider(runtime_dir,*unused):
        class GuardedController(ConflictGapController):
            def __init__(self, **kwargs):
                from src.evaluation.reciprocal_passby_metrics import PassbyLedger
                super().__init__(**kwargs)
                self.passby_ledger=PassbyLedger()

            def finalize(self, simulation_time):
                super().finalize(simulation_time)
                write(runtime_dir/'passby_passages.json',self.passby_ledger.dump())

            def decide_vehicles(self,simulation_time,*,libsumo=None):
                if int(round(simulation_time*5))%100==0: require_capacity()
                super().decide_vehicles(simulation_time,libsumo=libsumo)
                self.passby_ledger.observe(self,simulation_time)
        return lambda **kwargs:GuardedController(project_root=ROOT,gap_config=gap,audit_dir=runtime_dir,**kwargs)
    original=runner._libsumo_command; native=SumoEnv._libsumo_command
    runner._libsumo_command=lambda *a,**kw:original(*a,**kw)+['--collision.check-junctions','true']
    SumoEnv._libsumo_command=lambda *a,**kw:native(*a,**kw)+['--collision.check-junctions','true']
    try:
        comparison=run_paired_penetration_episode(project_root=ROOT,base_config_path=base,output_dir=directory/'pair',
            output_root=out,seed=seed,controller_factory_provider=provider)
    finally:
        runner._libsumo_command=original;SumoEnv._libsumo_command=native
    result=metrics(directory/'pair',comparison);write(directory/'metrics.json',result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--seeds',nargs='+',type=int,default=[1069,1070,1071])
    parser.add_argument('--flows',nargs='+',type=int,default=[800,1200,1400])
    parser.add_argument('--llm-endpoint');parser.add_argument('--llm-model')
    a=parser.parse_args()
    if not set(a.seeds)<=DEVELOPMENT: parser.error('Only explicit development seeds allowed')
    if len(a.flows)!=len(a.seeds): parser.error('Pair one flow with each seed')
    if not set(a.flows)<={800,1200,1400}: parser.error('Unregistered flow')
    out=a.output.resolve()
    if out.exists(): parser.error('Use a new output directory')
    out.mkdir(parents=True)
    registration=dict(schema='stage1_paired_dev_v1',cases=list(zip(a.flows,a.seeds)),penetration=.6,
        safety_gates=SAFETY,original_gates_modified=False,blind_seeds_used=False,gpu_used=False,
        llm_round_budget=1,random_operator_budget=1,protected_capacity_bytes={'worktree':50*2**30,'root':5*2**30},minimum_rolling_speed_mps=3.,
        rolling_metric='sampled swept-zone speed over fixed G0 conflict opportunities',
        commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    write(out/'registration.json',registration)
    try: require_capacity()
    except RuntimeError as exc:
        write(out/'status.json',dict(status='blocked_disk_protection',reason=str(exc),free_bytes=capacity(),metrics=None))
        print(str(exc));return 3
    os.environ.update(CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    os.nice(15)
    results=[]
    try:
        for flow,seed in zip(a.flows,a.seeds):
            case=dict(flow=flow,seed=seed,arms={})
            for arm in ('G0','G1'): case['arms'][arm]=run_pair(out,flow,seed,arm)
            routes=[out/f'f{flow}_p0.6_s{seed}'/arm/'pair/demand/traffic.rou.xml' for arm in ('G0','G1')]
            if routes[0].read_bytes()!=routes[1].read_bytes(): raise ValueError('Demand identity mismatch')
            from src.evaluation.reciprocal_passby_metrics import paired_rolling_rate
            paths={arm:out/f'f{flow}_p0.6_s{seed}'/arm/'pair/controlled/runtime/passby_passages.json' for arm in ('G0','G1')}
            reference=json.loads(paths['G0'].read_text())
            for arm,path in paths.items():
                case['arms'][arm]['rolling']=paired_rolling_rate(reference,json.loads(path.read_text()))
            baseline={r['vehicle_id']:r for r in rows(out/f'f{flow}_p0.6_s{seed}'/'G0/pair/controlled/vehicle_summary.csv')}
            candidate={r['vehicle_id']:r for r in rows(out/f'f{flow}_p0.6_s{seed}'/'G1/pair/controlled/vehicle_summary.csv')}
            if baseline.keys()!=candidate.keys(): raise ValueError('Do not drop missing/unfinished vehicles')
            direct=[dict(vehicle_type=baseline[k]['vehicle_type'],**{
                m+'_delta':float(candidate[k][m])-float(baseline[k][m]) for m in ('waiting_time','time_loss')}) for k in baseline]
            case['G1_minus_G0']=group_deltas(direct)
            results.append(case);write(out/'results.json',results)
        if a.llm_endpoint and a.llm_model:
            from src.control.llm_dynamic_row_synthesizer import conflict_cards,random_operators,synthesize
            source=out/f'f{a.flows[0]}_p0.6_s{a.seeds[0]}'/'G1/pair'
            cards=conflict_cards(source/'controlled/runtime',source/'paired_vehicle_deltas.csv')
            operator,usage=synthesize(cards,endpoint=a.llm_endpoint,model=a.llm_model)
            write(out/'llm_usage.json',usage)
            for arm,op in (('G2',operator),('G3',random_operators(1,0)[0])):
                path=out/(arm+'_operator.json');write(path,{'expressions':op.expressions})
                for case in results:
                    case['arms'][arm]=run_pair(out,case['flow'],case['seed'],arm,path)
                    directory=out/f"f{case['flow']}_p0.6_s{case['seed']}"
                    ref=json.loads((directory/'G0/pair/controlled/runtime/passby_passages.json').read_text())
                    cand=json.loads((directory/arm/'pair/controlled/runtime/passby_passages.json').read_text())
                    case['arms'][arm]['rolling']=paired_rolling_rate(ref,cand)
        write(out/'results.json',results)
        write(out/'status.json',dict(status='completed_development_only',metrics=results,
            llm_performed=bool(a.llm_endpoint and a.llm_model),formal_acceptance_claimed=False))
    except Exception as exc:
        write(out/'status.json',dict(status='failed_preserved',error=repr(exc),completed=results))
        raise
    return 0

if __name__=='__main__': raise SystemExit(main())
