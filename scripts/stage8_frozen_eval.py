"""Frozen Stage 8 DEV ablations and development matrix; no official seeds accepted."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.stage8_train_benchmark import environment,exact_acceptance
from scripts.stage7_tail_diagnosis import sha,write
from scripts.stage1_reciprocal_benchmark import require_capacity,SAFETY
from scripts.stage2_report import rows,differences,summarize
from src.evaluation.reciprocal_passby_metrics import paired_rolling_rate
DEV=((800,.6,1069),(1200,.6,1070),(1400,.6,1071),(1200,.8,1072),(1200,1.,7),(1400,1.,13))
MATRIX=tuple((f,p,s) for f in (1400,) for p in (.1,.2,.4,.6,.8,1.) for s in (1069,1070))
ARMS=('G0_Statutory','G0c_Courtesy','G1_Stage8_CPDAG','G2_Stage8_Random6','G3_Stage8_LLM6','G4_Stage8_PretrainWM','G5_Stage8_FinetunedGPU_WM')
FROZEN=ROOT/'stage8_evidence/frozen_before_eval.json'
OUT=ROOT/'outputs/stage8_dev_ablation'
MATRIX_OUT=ROOT/'outputs/stage8_dev_matrix_f1400'

def verify_freeze():
    frozen=json.loads(FROZEN.read_text())
    assert all(sha(p)==h for p,h in frozen['files'].items()), 'Frozen inputs changed; evaluation prohibited'
    return frozen

def inputs(arm):
    frozen=verify_freeze()
    raw={} if arm in ARMS[:2] else dict(frozen['gap_config'])
    op=None if arm in ARMS[:3] else Path(frozen['random_operator' if arm==ARMS[3] else 'llm_operator']['path'])
    cp=None if arm not in ARMS[5:] else Path(frozen['parent_checkpoint' if arm==ARMS[5] else 'checkpoint']['path'])
    return raw,op,cp

def directory(root,case,arm):return root/('f%d_p%g_s%d'%case)/arm

def run_pair(out,flow,seed,arm,operator=None,penetration=.6,*,live_ranker=None,collector=None,explore_prob=0., overrides=None):
    case=(flow,penetration,seed)
    if case not in DEV+MATRIX:
        from scripts.stage8_official_validation import claim_official_case, OUT as official_out
        assert Path(out).resolve()==official_out
        claim_official_case(case,arm)
    verify_freeze()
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
    from scripts.stage8_statistics import comparison_details
    result.update(comparison_details(directory/'pair'))
    write(directory/'metrics.json',result)
    return result

def flow_reports(root,arm,cases):
    import yaml
    curriculum=yaml.safe_load((ROOT/'configs/historical_v348.yaml').read_text())
    records={}
    for flow in sorted({c[0] for c in cases}):
        selected=[c for c in cases if c[0]==flow]
        comparisons=[json.loads((directory(root,c,arm)/'pair/paired_comparison.json').read_text()) for c in selected]
        curriculum['episode']['target_vehicles_per_hour']=flow
        result=exact_acceptance(comparisons,curriculum)
        d=root/arm/f'flow_{flow}';d.mkdir(exist_ok=True,parents=True)
        write(d/'paired_matrix_report.json',dict(expected_pair_count=len(selected),completed_pair_count=len(comparisons),aggregate=result['paired_aggregate']))
        write(d/'stage_acceptance.json',dict(accepted=result['stage_acceptance'],checks=result['stage_acceptance_checks']))
        records[flow]=result
    write(root/(arm+'_flow_reports.json'),records)
    return records

def ablation_report(root):
    result={a:dict(six_safety_pass_cases=0,stage_acceptance_pass_cases=0,no_regression_pass_cases=0,rolling_count=0,rolling_denominator=0,cases=[]) for a in ARMS}
    pooled={a:[] for a in ARMS}
    for case in DEV:
        base=directory(root,case,ARMS[0])/'pair'
        for arm in ARMS:
            d=directory(root,case,arm);pair=d/'pair';m=json.loads((d/'metrics.json').read_text());a=result[arm]
            assert (base/'native_baseline/vehicle_summary.csv').read_bytes()==(pair/'native_baseline/vehicle_summary.csv').read_bytes()
            full=differences(rows(pair/'controlled/vehicle_summary.csv'),rows(pair/'native_baseline/vehicle_summary.csv'))
            pooled[arm].extend(full);m['all_vehicle_native_deltas']=summarize(full)
            m['rolling']=paired_rolling_rate(json.loads((base/'controlled/runtime/passby_passages.json').read_text()),json.loads((pair/'controlled/runtime/passby_passages.json').read_text()))
            m['native_and_controlled_summaries']={kind:json.loads((pair/kind/'episode_summary.json').read_text()) for kind in ('native_baseline','controlled')}
            a['six_safety_pass_cases']+=all(m['safety_gates'].values());a['stage_acceptance_pass_cases']+=m['stage_acceptance'];a['no_regression_pass_cases']+=m['no_regression_passed']
            a['rolling_count']+=m['rolling']['rolling_count'];a['rolling_denominator']+=m['rolling']['denominator'];a['cases'].append(dict(case=case,metrics=m))
    for arm,a in result.items():
        a['all_vehicle_native_deltas']=summarize(pooled[arm]);a['rolling_passby_rate']=a['rolling_count']/a['rolling_denominator'] if a['rolling_denominator'] else 0.
    write(root/'ablation_report.json',result)
    return result

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--worker',action='store_true');ap.add_argument('--case',nargs=3,type=float)
    ap.add_argument('--cases-json');ap.add_argument('--arm');ap.add_argument('--output',type=Path);ap.add_argument('--phase',choices=('ablation','matrix','all'),default='all')
    a=ap.parse_args();environment(a.worker and a.arm in ARMS[5:]);verify_freeze()
    if a.worker:
        raw,op,cp=inputs(a.arm);ranker=None
        if cp:
            from src.wmrl.counterfactual_passby_scorer import LiveDreamerRanker
            ranker=LiveDreamerRanker(cp,ROOT,platform='cuda',expected_sha256=sha(cp))
        cases=json.loads(a.cases_json) if a.cases_json else [a.case]
        for flow,pen,seed in cases:
            run_pair(a.output,int(flow),int(seed),a.arm,op,pen,overrides=raw,live_ranker=ranker)
        return
    OUT.mkdir(exist_ok=True)
    if not (OUT/'started.json').exists():write(OUT/'started.json',dict(time=time.time(),frozen_sha256=sha(FROZEN)))
    def worker(root,case,arm):
        if (directory(root,case,arm)/'metrics.json').exists():return
        root.mkdir(exist_ok=True,parents=True)
        with (root/('f%d_p%g_s%d_'%case+arm+'.log')).open('x') as f:
            subprocess.run([sys.executable,__file__,'--worker','--output',str(root),'--arm',arm,'--case',*map(str,case)],stdout=f,stderr=subprocess.STDOUT,check=True)
    def wm_batches(root,cases,arm):
        root.mkdir(exist_ok=True,parents=True)
        pending=[c for c in cases if not (directory(root,c,arm)/'metrics.json').exists()]
        def batch(i):
            subset=pending[i::3]
            if not subset:return
            with (root/(arm+f'_batch{i}.log')).open('x') as f:
                subprocess.run([sys.executable,__file__,'--worker','--output',str(root),'--arm',arm,
                    '--cases-json',json.dumps(subset)],stdout=f,stderr=subprocess.STDOUT,check=True)
        with ThreadPoolExecutor(max_workers=3) as pool:list(pool.map(batch,range(3)))
    if a.phase in ('all','ablation'):
        with ThreadPoolExecutor(max_workers=6) as pool:list(pool.map(lambda job:worker(OUT,*job),[(c,arm) for c in DEV for arm in ARMS[:5]]))
        for arm in ARMS[5:]:
            wm_batches(OUT,DEV,arm)
        ablation_report(OUT)
    if a.phase in ('all','matrix'):
        wm_batches(MATRIX_OUT,MATRIX,ARMS[6])
        flow_reports(MATRIX_OUT,ARMS[6],MATRIX)
    verify_freeze()

if __name__=='__main__':main()
