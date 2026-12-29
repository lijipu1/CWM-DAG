"""Stage 8 registered training experiments; official seeds are never accepted here."""
from pathlib import Path
import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.stage1_reciprocal_benchmark import write,require_capacity,SAFETY
from scripts.stage6_ablation_benchmark import environment,ARMS
from scripts.stage7_tail_diagnosis import sha
TRAIN=((800,.6,1001),(1000,.8,1002),(1200,1.,1003),(1400,.6,1004),(1400,1.,1008),
       (1200,.2,1005),(1200,.4,1006),(1400,.2,17),(1400,.8,21),(1200,.1,1007))

def exact_acceptance(comparisons, curriculum):
    from src.evaluation.paired_penetration import aggregate_paired_matrix
    from src.training.v39_supervision import aggregate_v39_evaluation,stage_acceptance
    import copy
    curriculum=copy.deepcopy(curriculum)
    if curriculum['episode']['target_vehicles_per_hour']==800:
        curriculum['acceptance']['paired_acceptance_mode']='lowflow_safety_pareto'
        curriculum['acceptance']['maximum_mean_icv_wait_regression_seconds']=0.0
    aggregate=aggregate_paired_matrix(comparisons)
    summaries=[json.loads(Path(c['controlled_episode_summary']).read_text()) for c in comparisons]
    accepted,checks=stage_acceptance(int(curriculum['stage_id']),aggregate_v39_evaluation(summaries),
        curriculum['acceptance'],paired_aggregate=aggregate)
    return dict(stage_acceptance=accepted,stage_acceptance_checks=checks,
        no_regression_passed=all(c['no_regression_passed'] for c in comparisons),
        formal_acceptance_passed=aggregate['formal_acceptance_passed'],paired_aggregate=aggregate)

def run_pair(out,flow,seed,arm,operator=None,penetration=.6,*,live_ranker=None,collector=None,explore_prob=0., overrides=None):
    case=(flow,penetration,seed)
    if case not in TRAIN: raise ValueError("Training-only runner refuses unregistered or evaluation seeds")
    out=Path(out).resolve()
    if not out.is_relative_to(ROOT/"outputs"): raise ValueError("Output outside workspace outputs")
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
    raw.update(courtesy_enabled=arm == 'G0c_Courtesy', courtesy_max_delay_s=1.0,
        reciprocal_courtesy_fallback=arm not in ('G0_Statutory','G0c_Courtesy'),
        wm_counterfactual_scorer_enabled=arm in ARMS[5:])
    raw.update(reciprocal_explore_prob=explore_prob,reciprocal_explore_seed=seed)
    raw.update(overrides or {})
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
                if live_ranker is not None: live_ranker.attach(self)
                if collector is not None: collector.attach(self)

            def finalize(self, simulation_time):
                super().finalize(simulation_time)
                write(runtime_dir/'passby_passages.json',self.passby_ledger.dump())

            def decide_vehicles(self,simulation_time,*,libsumo=None):
                if int(round(simulation_time*5))%100==0: require_capacity()
                if collector is not None: collector.policy.costs.observe(libsumo,float(simulation_time))
                super().decide_vehicles(simulation_time,libsumo=libsumo)
                if collector is not None: collector.observe(self,self.gap_vehicles,float(simulation_time))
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
    from scripts.stage1_reciprocal_benchmark import metrics
    if collector is not None: collector.finish(directory,comparison)
    result=metrics(directory/'pair',comparison)
    result.update(exact_acceptance([comparison], curriculum))
    episode=json.loads((directory/'pair/controlled/episode_summary.json').read_text())
    result['absolute_safety']={k:episode[k] for k in ('collision_count','teleport_count')}
    write(directory/'metrics.json',result)
    return result

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--config',type=Path,required=True)
    ap.add_argument('--operator',type=Path)
    ap.add_argument('--case',nargs=3,type=float)
    ap.add_argument('--count',type=int,default=5)
    ap.add_argument('--workers',type=int,default=5)
    args=ap.parse_args();environment()
    config=json.loads(args.config.read_text())
    if args.case:
        flow,pen,seed=args.case
        run_pair(args.output,int(flow),int(seed),'G1_NRCE_CPDAG',args.operator,pen,overrides=config)
        return
    args.output.mkdir(parents=True,exist_ok=False)
    sources=[*list((ROOT/'src').rglob('*.py')),Path(__file__),args.config]
    write(args.output/'frozen_trial_inputs.json',{str(p.resolve()):sha(p) for p in sources})
    def one(case):
        cmd=[sys.executable,__file__,'--output',str(args.output),'--config',str(args.config),'--case',*map(str,case)]
        if args.operator:cmd+=['--operator',str(args.operator)]
        with (args.output/('f%d_p%g_s%d.log'%case)).open('x') as f:
            r=subprocess.run(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
        record=dict(case=case,returncode=r.returncode)
        print(json.dumps(record),flush=True);return record
    with ThreadPoolExecutor(max_workers=args.workers) as pool: results=list(pool.map(one,TRAIN[:args.count]))
    write(args.output/'workers.json',results)
    assert all(r['returncode']==0 for r in results)
    frozen=json.loads((args.output/'frozen_trial_inputs.json').read_text())
    assert all(sha(p)==h for p,h in frozen.items()), 'Source changed during experiment'
    metrics=[json.loads(p.read_text()) for p in sorted(args.output.glob('*/*/metrics.json'))]
    write(args.output/'summary.json',dict(cases=len(metrics),six_safety=sum(all(m['safety_gates'].values()) for m in metrics),
        stage_acceptance=sum(m['stage_acceptance'] for m in metrics),
        no_regression=sum(m['no_regression_passed'] for m in metrics),
        metrics=metrics))
if __name__=='__main__':main()
