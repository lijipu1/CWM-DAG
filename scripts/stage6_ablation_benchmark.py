#!/usr/bin/env python3
"""Stage 6 registered training-only active Pareto selection and frozen DEV."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import stage5_ablation_benchmark as previous
from scripts.stage1_reciprocal_benchmark import write,require_capacity,SAFETY
from scripts.stage3_ablation_benchmark import case_dir,digest,summarize
from src.control.llm_dynamic_row_synthesizer import DynamicRowOperator,FUNCTIONS,FEATURES
TRAIN_EVO=TRAIN=((800,.6,1001),(1000,.8,1002),(1200,1.,1003),(1400,.6,1004),(1400,1.,1008))
DEV=previous.DEV
BLIND=frozenset((8001,8102,8203,8304,*range(2001,2013),42,73))
COLLECTION=((800,.6,1001),(1000,.8,1002),(1200,1.,1003),(1400,.6,1004),(800,.8,1005),(1000,1.,1006),(1200,.6,1007),(1400,1.,1008))
DENSE=((1200,1.,1003),(1400,1.,1008))
ARMS=('G0_Statutory','G0c_Courtesy','G1_MultiScaleCPDAG','G2_RandomBounded6','G3_ActiveParetoLLM6','G4_PretrainWM_CRN_LLM','G5_FinetunedGPU_WM_CRN_LLM')
BOUNDS=dict(zip(FUNCTIONS,((.5,6.),(.35,.85),(-.20,.55),(.08,.35))))
CHECKPOINT=previous.CHECKPOINT
OUT=ROOT/'outputs/stage6_paired_v1'
EVIDENCE=ROOT/'stage6_evidence'
GPU=2
environment=previous.environment

def validate_splits():
    train={c[2] for c in TRAIN}; dev={c[2] for c in DEV}
    assert not train & (dev|BLIND) and not dev & BLIND
    assert train <= set(range(1001,1009))
    assert not {c[2] for c in COLLECTION} & (dev|BLIND)
    return dict(train=TRAIN,dev=DEV,excluded_blind=sorted(BLIND),zero_overlap=True,
        note='All 18 explicitly listed excluded seeds are protected; the request calls them 12.')

# Same evaluator, SUMO flags and original gates as Stage 5; only registration expands.
def run_pair(out,flow,seed,arm,operator=None,penetration=.6,*,live_ranker=None,collector=None,explore_prob=0.):
    if (flow,penetration,seed) not in TRAIN+DEV+COLLECTION: raise ValueError('Unregistered scenario')
    if seed in BLIND: raise ValueError('Blind seed forbidden')
    if (flow,penetration,seed) in DEV and explore_prob: raise ValueError('No DEV exploration')
    return _run_pair(out,flow,seed,arm,operator,penetration,live_ranker=live_ranker,
                     collector=collector,explore_prob=explore_prob)

def _run_pair(out,flow,seed,arm,operator=None,penetration=.6,*,live_ranker=None,collector=None,explore_prob=0.):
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
    result=metrics(directory/'pair',comparison);write(directory/'metrics.json',result)
    return result


def workers(root,cases,arms,operators,n=6):
    root.mkdir(parents=True,exist_ok=True)
    def one(job):
        case,arm=job
        target=case_dir(root,case)/arm/'metrics.json'
        if target.exists():return dict(case=case,arm=arm,exitcode=0,resumed=True)
        cmd=[sys.executable,__file__,'--worker','--output',str(root),'--case',*map(str,case),'--arm',arm]
        if arm in operators:cmd+=['--operator',str(operators[arm])]
        log=root/(case_dir(root,case).name+'_'+arm+'.log')
        with log.open('x') as stream:r=subprocess.run(cmd,stdout=stream,stderr=subprocess.STDOUT)
        record=dict(case=case,arm=arm,exitcode=r.returncode);print(json.dumps(record),flush=True)
        return record
    with ThreadPoolExecutor(max_workers=n) as pool:records=list(pool.map(one,[(c,a) for c in cases for a in arms]))
    write(root/('workers_'+arms[0]+'.json'),records)
    if any(r['exitcode'] for r in records):raise RuntimeError('Worker failed; evidence retained')

def aggregate_training(root,arm,cases=TRAIN,baseline_root=None):
    from scripts.stage2_report import rows,differences,summarize as summary
    from src.evaluation.reciprocal_passby_metrics import paired_rolling_rate
    icv=[];hdv=[];g0=[];rolling=denominator=safety=0
    for case in cases:
        folder=case_dir(root,case);base=case_dir(baseline_root or root,case)/ARMS[0]/'pair'
        pair=folder/arm/'pair';m=json.loads((folder/arm/'metrics.json').read_text())
        candidate=rows(pair/'controlled/vehicle_summary.csv');native=rows(pair/'native_baseline/vehicle_summary.csv')
        delta=differences(candidate,native)
        icv.extend(r for r in delta if r['vehicle_type']=='ICV');hdv.extend(r for r in delta if r['vehicle_type']=='HDV')
        g0.extend(differences(candidate,rows(base/'controlled/vehicle_summary.csv')))
        rate=paired_rolling_rate(json.loads((base/'controlled/runtime/passby_passages.json').read_text()),
                                json.loads((pair/'controlled/runtime/passby_passages.json').read_text()))
        rolling+=rate['rolling_count'];denominator+=rate['denominator'];safety+=all(m['safety_gates'].values())
        for f in ('demand/traffic.rou.xml','native_baseline/vehicle_summary.csv'):
            assert (pair/f).read_bytes()==(base/f).read_bytes()
    native_summary=summary(icv+hdv);g0_summary=summary(g0)
    return dict(six_safety_pass_cases=int(safety),scenarios=len(cases),rolling_count=rolling,rolling_denominator=denominator,
        rolling_passby_rate=rolling/denominator if denominator else 0.,
        icv_tl_mean_delta_s=native_summary['ICV']['time_loss']['mean_delta_s'],
        icv_either_over_2s_count=native_summary['ICV']['either_metric_over_2s_count'],
        hdv_tl_mean_delta_vs_G0_s=g0_summary['HDV']['time_loss']['mean_delta_s'] or 0.,
        all_vehicle_native_deltas=native_summary,all_vehicle_vs_G0=g0_summary)

def selection_key(m,r_G1):
    loss=m['icv_tl_mean_delta_s']+.035*m['icv_either_over_2s_count']+2*max(0.,m['hdv_tl_mean_delta_vs_G0_s'])-.35*m['rolling_passby_rate']
    return (-m['six_safety_pass_cases'],int(m['rolling_passby_rate']<r_G1+.015),loss)

TEMPLATES=[dict(vehicle_interference_weight='1 + 0.3 * features["icv_followers"] + 1.2 * features["hdv_followers"]',pair_split_preference='0.72',cooperative_priority_bonus='0.3 * tanh(u_feat["starvation_s"] - v_feat["starvation_s"]) - 0.08',net_benefit_threshold_s='0.18'),
 dict(vehicle_interference_weight='1 + 0.2 * features["icv_followers"] + 0.5 * features["speed_drop"]',pair_split_preference='0.68',cooperative_priority_bonus='0.35 * tanh(u_feat["starvation_s"] - v_feat["starvation_s"])',net_benefit_threshold_s='0.12 + 0.08 * max(0, gap_deficit_s)')]

def synthesis_request(generation,feedback):
    _,schema=previous.synthesis_request(generation,dict(cards=dict(clusters=[],near_tail_cards=[])))
    prompt=(f'Generation {generation}/3. Return exactly TWO distinct symbolic traffic operators in the JSON schema. '
        'No tools, files, external data, identities or evaluation data. Only registered training aggregates follow. '
        'Four expression keys: '+', '.join(FUNCTIONS)+'. vehicle_interference_weight uses features["name"], others use '
        'u_feat["name"], v_feat["name"], gap_deficit_s. Allowed features: '+', '.join(sorted(FEATURES))+'. '
        'Only + - * /, min/max (2-4 arguments), clip (3), abs/exp/tanh/sqrt (1). No statements, powers, comparisons or IO. '
        'At most 100 AST nodes per expression, aim below 40. Outputs are symmetrically clamped for both arms to '+json.dumps(BOUNDS)+'. '
        'Weight multiplies squared entry delay and .1 squared speed loss. Split .5 is analytical rush, above .5 favors leader rush. '
        'Directional bonus is subtracted SYMMETRICALLY from active incumbent and candidate edges. Threshold is net seconds saved. '
        'Physical safety, swept PET, regret and HDV guards are fixed. Selection minimizes (-safety_pass_cases, '
        '0 if rolling_rate>=G1_rate+.015 else 1, ICV_tl_delta+.035*ICV_either_over2_count+2*max(0,HDV_tl_vs_G0)-.35*rolling_rate). '
        'Avoid cooperation collapse and excessive follower braking. All deltas cover the full vehicle population. '
        'Domain structural references (no empirical evaluation claims): '+json.dumps(TEMPLATES)+'. Training feedback: '+json.dumps(feedback,allow_nan=False))
    return prompt,schema

def validate_answer(answer,schema):
    ops=previous.validate_answer(answer,schema)
    return [DynamicRowOperator(o.expressions,bounds=BOUNDS) for o in ops]

def random_operators():
    rng=random.Random(2026112606)
    for _ in range(6):
        a,b,c,d,e=[rng.uniform(-1,1) for _ in range(5)]
        expressions=dict(vehicle_interference_weight=f'{rng.uniform(.5,6):.6f} + {a:.6f} * features["icv_followers"] + {b:.6f} * features["hdv_followers"] + {c:.6f} * tanh(features["starvation_s"]) + {d:.6f} * features["speed_drop"]',
            pair_split_preference=f'{rng.uniform(.35,.85):.6f} + {rng.uniform(-.15,.15):.6f} * tanh(u_feat["starvation_s"] - v_feat["starvation_s"])',
            cooperative_priority_bonus=f'{rng.uniform(-.2,.55):.6f} + {rng.uniform(-.3,.3):.6f} * tanh(u_feat["starvation_s"] - v_feat["starvation_s"]) + {e*.1:.6f} * tanh(gap_deficit_s)',
            net_benefit_threshold_s=f'{rng.uniform(.08,.35):.6f} + {rng.uniform(-.08,.08):.6f} * tanh(gap_deficit_s)')
        yield DynamicRowOperator(expressions,bounds=BOUNDS)

def mock_preflight():
    import ast
    records=[]
    for gen in range(1,4):
        prompt,schema=synthesis_request(gen,dict(leaderboard=[]))
        ops=validate_answer(dict(candidates=[dict(expressions=x) for x in TEMPLATES]),schema)
        records.append(dict(generation=gen,prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),schema=schema))
    for op in [*ops,*random_operators()]:
        assert all(len(list(ast.walk(ast.parse(v,mode='eval'))))<=100 for v in op.expressions.values())
        for magnitude in (-100.,0.,100.):
            f={k:magnitude for k in FEATURES}
            values=[op.vehicle_interference_weight(f),op.pair_split_preference(f,f,magnitude),op.cooperative_priority_bonus(f,f,magnitude),op.net_benefit_threshold_s(f,f,magnitude)]
            assert all(lo<=v<=hi for v,(lo,hi) in zip(values,BOUNDS.values()))
    return dict(passed=True,cli_calls=0,generations=records,splits=validate_splits())

def evolve(out,generation,feedback):
    from src.control.llm_dynamic_row_synthesizer import _codex_synthesize
    directory=out/f'generation_{generation}'
    prompt,schema=synthesis_request(generation,feedback)
    if (directory/'raw_answer.json').exists():return validate_answer(json.loads((directory/'raw_answer.json').read_text()),schema)
    if directory.exists():raise RuntimeError('Existing CLI attempt cannot be retried')
    directory.mkdir();write(directory/'feedback.json',feedback);write(directory/'schema.json',schema)
    (directory/'prompt.txt').write_text(prompt)
    write(directory/'started.json',dict(cli_attempts=1,model='gpt-6-astra',timestamp=time.time()))
    answer,usage=_codex_synthesize(prompt,'gpt-6-astra',schema)
    write(directory/'raw_answer.json',answer);write(directory/'usage.json',usage)
    return validate_answer(answer,schema)

def freeze_operators(selected,selection):
    frozen=dict(operator_frozen_at=time.time(),selection=selection,
        environment=dict(python=sys.executable,pip_freeze=subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True)),
        operators={a:dict(path=str(p),sha256=digest(p),operator=json.loads(p.read_text())) for a,p in selected.items()})
    write(EVIDENCE/'frozen_before_heldout.json',frozen)
    return frozen

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=OUT)
    p.add_argument('--worker',action='store_true');p.add_argument('--wm-worker',action='store_true')
    p.add_argument('--case',nargs=3);p.add_argument('--arm');p.add_argument('--operator',type=Path);p.add_argument('--checkpoint',type=Path)
    p.add_argument('--phase',choices=['evolve','heldout'],default='evolve');a=p.parse_args()
    environment(a.wm_worker);os.sched_setaffinity(0,set(range(112,124)))
    if os.getpriority(os.PRIO_PROCESS,0)<15:os.nice(15-os.getpriority(os.PRIO_PROCESS,0))
    validate_splits();out=a.output.resolve();require_capacity()
    if not out.is_relative_to(ROOT/'outputs'):raise ValueError('Output outside worktree')
    if a.worker:
        case=(int(a.case[0]),float(a.case[1]),int(a.case[2]));run_pair(out,case[0],case[2],a.arm,a.operator,case[1]);return
    if a.wm_worker:
        from src.wmrl.counterfactual_passby_scorer import LiveDreamerRanker
        ranker=LiveDreamerRanker(a.checkpoint,ROOT,platform='cuda',expected_sha256=digest(a.checkpoint))
        cases=[(int(a.case[0]),float(a.case[1]),int(a.case[2]))] if a.case else DEV
        for case in cases:
            run_pair(out,case[0],case[2],a.arm,a.operator,case[1],live_ranker=ranker)
            print(json.dumps(dict(completed=case,arm=a.arm)),flush=True)
        return
    out.mkdir(exist_ok=True,parents=True)
    if a.phase=='heldout':
        frozen=json.loads((EVIDENCE/'frozen_before_heldout.json').read_text())
        assert 'checkpoint' in frozen
        assert all(digest(Path(p))==h for p,h in frozen['files'].items())
        selected={a:Path(v['path']) for a,v in frozen['operators'].items()}
        start=dict(stage='heldout',timestamp=time.time())
        write(out/'status.json',start)
        if not (out/'status_heldout_started.json').exists():write(out/'status_heldout_started.json',start)
        workers(out/'heldout',DEV,ARMS[:5],selected,n=5)
        for arm,cp in ((ARMS[5],CHECKPOINT),(ARMS[6],Path(frozen['checkpoint']['path']))):
            if all((case_dir(out/'heldout',c)/arm/'metrics.json').exists() for c in DEV):continue
            with (out/'heldout'/(arm+'.log')).open('x') as f:subprocess.run([sys.executable,__file__,'--wm-worker','--output',str(out/'heldout'),'--arm',arm,'--operator',str(selected[arm]),'--checkpoint',str(cp)],stdout=f,stderr=subprocess.STDOUT,check=True)
        summarize(out/'heldout',DEV,ARMS)
        write(out/'status.json',dict(stage='complete',heldout_pairs=42,formal_acceptance_claimed=False));return
    if not (out/'registration.json').exists():
        write(out/'mock_preflight.json',mock_preflight())
        write(out/'registration.json',dict(splits=validate_splits(),random_seed=2026112606,bounds=BOUNDS,
            source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),llm_calls=3,llm_candidates=6,random_candidates=6,safety=SAFETY,timestamp=time.time()))
    train=out/'train';workers(train,TRAIN,(ARMS[0],ARMS[2]),{})
    baselines={a:aggregate_training(train,a) for a in (ARMS[0],ARMS[2])};r_G1=baselines[ARMS[2]]['rolling_passby_rate']
    feedback=dict(leaderboard=[dict(candidate=a,metrics=m) for a,m in baselines.items()],r_G1=r_G1)
    leaderboard={};paths={}
    for gen in range(1,4):
        write(out/'status.json',dict(stage='llm_generation',generation=gen))
        ops=evolve(out,gen,feedback);names=[]
        for i,op in enumerate(ops):
            name=f'L6_g{gen}_{i}';names.append(name);paths[name]=out/(name+'.json');write(paths[name],dict(expressions=op.expressions,bounds=BOUNDS))
        workers(train,TRAIN,tuple(names),paths)
        for name in names:leaderboard[name]=aggregate_training(train,name)
        write(out/'llm_leaderboard.json',leaderboard)
        feedback=dict(r_G1=r_G1,leaderboard=[dict(candidate=k,expressions=json.loads(paths[k].read_text())['expressions'],metrics=v,selection_key=selection_key(v,r_G1)) for k,v in leaderboard.items()])
    names=[]
    for i,op in enumerate(random_operators()):
        name=f'R6_{i}';names.append(name);paths[name]=out/(name+'.json');write(paths[name],dict(expressions=op.expressions,bounds=BOUNDS))
    write(out/'status.json',dict(stage='random_training'));workers(train,TRAIN,tuple(names),paths)
    random_board={n:aggregate_training(train,n) for n in names};write(out/'random_leaderboard.json',random_board)
    lw=min(leaderboard,key=lambda k:selection_key(leaderboard[k],r_G1));rw=min(random_board,key=lambda k:selection_key(random_board[k],r_G1))
    selected={ARMS[3]:paths[rw],**{a:paths[lw] for a in ARMS[4:]}}
    selection=dict(llm=lw,random=rw,r_G1=r_G1,llm_key=selection_key(leaderboard[lw],r_G1),random_key=selection_key(random_board[rw],r_G1),timestamp=time.time())
    write(out/'selection.json',selection);freeze_operators(selected,selection)
    write(out/'status.json',dict(stage='operators_frozen',training_pairs=70))
if __name__=='__main__':main()
