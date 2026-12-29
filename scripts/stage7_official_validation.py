"""One-shot official Stage 7 matrix. The atomic journal is never reset or retried."""
import json
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.stage7_frozen_eval import verify_freeze,inputs,flow_reports,ARMS,FROZEN
from scripts.stage7_train_benchmark import environment,exact_acceptance
from scripts.stage7_tail_diagnosis import sha,write
from scripts.stage1_reciprocal_benchmark import require_capacity,SAFETY
CASES=tuple((f,p,s) for f in (800,1200,1400) for p in (.1,.2,.4,.6,.8,1.) for s in (42,73))
OUT=ROOT/'outputs/stage7_official_once'
JOURNAL=ROOT/'stage7_evidence/official_one_shot_started.json'

def prerequisites():
    verify_freeze()
    dev=ROOT/'outputs/stage7_frozen_dev'
    ablation=json.loads((dev/'ablation/ablation_report.json').read_text())
    flagship=ablation[ARMS[6]]
    assert flagship['six_safety_pass_cases']==6, 'Flagship ablation safety regression'
    assert flagship['stage_acceptance_pass_cases']==6 and flagship['no_regression_pass_cases']==6, 'Flagship DEV acceptance failed'
    matrix=json.loads((dev/'matrix/flow_reports.json').read_text())
    assert set(matrix)=={'800','1200','1400'}
    for m in matrix.values():
        assert m['stage_acceptance'] and m['formal_acceptance_passed'] and m['no_regression_passed'], 'DEV matrix acceptance failed'
        assert m['paired_aggregate']['all_penetrations_safety_noninferior']
    return dict(frozen_sha256=sha(FROZEN),dev_ablation_sha256=sha(dev/'ablation/ablation_report.json'),dev_matrix_sha256=sha(dev/'matrix/flow_reports.json'))

def claim_official_case(case):
    if case not in CASES:raise ValueError('Only the registered official matrix is allowed')
    permit=prerequisites();journal=json.loads(JOURNAL.read_text())
    assert all(journal[k]==v for k,v in permit.items())
    claims=OUT/'claims';claims.mkdir(exist_ok=True)
    with (claims/('f%d_p%g_s%d.json'%case)).open('x') as f:
        json.dump(dict(case=case,started_at=time.time(),frozen_sha256=permit['frozen_sha256']),f)

def run_official_pair(out,flow,seed,arm,operator=None,penetration=.6,*,live_ranker=None,collector=None,explore_prob=0., overrides=None):
    case=(flow,penetration,seed)
    claim_official_case(case)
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
    expected=dict(verify_freeze()['effective_gap_configs'][arm],reciprocal_explore_seed=seed)
    assert raw==expected, 'Effective evaluation config differs from freeze'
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
    write(directory/'metrics.json',result)
    return result

def main():
    permit=prerequisites()
    with JOURNAL.open('x') as f:json.dump(dict(**permit,started_at=time.time(),expected_pairs=36,attempts=1),f,indent=2)
    OUT.mkdir(exist_ok=False);environment(True)
    raw,operator,checkpoint=inputs(ARMS[6])
    from src.wmrl.counterfactual_passby_scorer import LiveDreamerRanker
    ranker=LiveDreamerRanker(checkpoint,ROOT,platform='cuda',expected_sha256=sha(checkpoint))
    for flow,pen,seed in CASES:
        run_official_pair(OUT,flow,seed,ARMS[6],operator,pen,overrides=raw,live_ranker=ranker)
    result=flow_reports(OUT,ARMS[6],CASES)
    verify_freeze();write(OUT/'complete.json',dict(completed_pairs=36,formal_acceptance_passed=all(r['formal_acceptance_passed'] for r in result.values()),stage_acceptance=all(r['stage_acceptance'] for r in result.values()),finished_at=time.time()))

if __name__=='__main__':main()
