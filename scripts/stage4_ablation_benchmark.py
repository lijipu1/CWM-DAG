#!/usr/bin/env python3
"""Pre-registered, training-only six-candidate evolution and six-arm development."""
from __future__ import annotations
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.stage1_reciprocal_benchmark import (require_capacity, capacity, write, rows,
    group_deltas, metrics, SAFETY, DEVELOPMENT)
from scripts.stage3_ablation_benchmark import case_dir, digest, summarize
os.environ['JAX_COMPILATION_CACHE_DIR']=str(ROOT/'.runtime_tmp/jax_cache')
TRAIN=((1000,.6,1002),(1200,.8,1003),(1400,1.,1004))
DEV=((800,.6,1069),(1200,.6,1070),(1400,.6,1071),(1200,.8,1072),(1200,1.,7),(1400,1.,13))
ARMS=('G0_Statutory','G0c_Courtesy','G1_MultiScaleCPDAG','G2_RandomEvo6','G3_LLMEvo6','G4_WM_LLMEvo6')
CHECKPOINT=ROOT/'outputs/stage2_scorer/production_checkpoint.pkl'


def run_pair(out,flow,seed,arm,operator=None,penetration=.6,*,live_ranker=None):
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
    raw.update(courtesy_enabled=arm == 'G0c_Courtesy', courtesy_max_delay_s=1.0,
        reciprocal_courtesy_fallback=arm not in ('G0_Statutory','G0c_Courtesy'),
        wm_counterfactual_scorer_enabled=arm == 'G4_WM_LLMEvo6')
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



def workers(root, cases, arms, operators, n=6):
    root.mkdir(parents=True,exist_ok=True)
    def one(job):
        case,arm=job
        require_capacity()
        command=[sys.executable,str(Path(__file__).resolve()),'--worker','--output',str(root),
                 '--case',str(case[0]),str(case[1]),str(case[2]),'--arm',arm]
        if arm in operators: command+=['--operator',str(operators[arm])]
        log=root/(case_dir(root,case).name+'_'+arm+'.log')
        with log.open('w') as stream: proc=subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT)
        record=dict(case=case,arm=arm,exitcode=proc.returncode,log=str(log))
        print(json.dumps(record),flush=True)
        return record
    with ThreadPoolExecutor(max_workers=n) as pool:
        results=list(pool.map(one,[(c,a) for c in cases for a in arms]))
    write(root/('workers_'+arms[0]+'.json'),results)
    if any(r['exitcode'] for r in results): raise RuntimeError('Workers failed; logs retained')


def aggregate_training(root, arm):
    icv=[];hdv=[];hdv_g0=[];gates=[];rolling=0;icv_tails=hdv_tails=0
    for case in TRAIN:
        directory=case_dir(root,case);m=json.loads((directory/arm/'metrics.json').read_text())
        base={r['vehicle_id']:r for r in rows(directory/ARMS[0]/'pair/controlled/vehicle_summary.csv')}
        candidate={r['vehicle_id']:r for r in rows(directory/arm/'pair/controlled/vehicle_summary.csv')}
        assert base.keys()==candidate.keys()
        for r in rows(directory/arm/'pair/paired_vehicle_deltas.csv'):
            (icv if r['vehicle_type']=='ICV' else hdv).append(float(r['time_loss_delta']))
            tail=max(float(r['time_loss_delta']),float(r['waiting_time_delta']))>2.
            if r['vehicle_type']=='ICV': icv_tails+=tail
            else: hdv_tails+=tail
        hdv_g0.extend(float(candidate[k]['time_loss'])-float(base[k]['time_loss']) for k in base if base[k]['vehicle_type']=='HDV')
        gates.append(all(m['safety_gates'].values()))
        from src.evaluation.reciprocal_passby_metrics import paired_rolling_rate
        read=lambda a:json.loads((directory/a/'pair/controlled/runtime/passby_passages.json').read_text())
        rolling+=paired_rolling_rate(read(ARMS[0]),read(arm))['rolling_count']
        for name in ('demand/traffic.rou.xml','native_baseline/vehicle_summary.csv'):
            if (directory/ARMS[0]/'pair'/name).read_bytes()!=(directory/arm/'pair'/name).read_bytes():
                raise ValueError('Native/demand mismatch')
    mean=lambda values:sum(values)/len(values) if values else 0.
    return dict(ICV_tl_delta=mean(icv),HDV_tl_delta=mean(hdv),HDV_tl_delta_vs_G0=mean(hdv_g0),
        ICV_over2s_tails=int(icv_tails),HDV_over2s_tails=int(hdv_tails),rolling_count=rolling,
        safety_pass_count=sum(gates),all_train_safety_gates_passed=all(gates))


def selection_key(metrics):
    return (not metrics['all_train_safety_gates_passed'],
            metrics['ICV_over2s_tails']+2*metrics['HDV_over2s_tails'],
            metrics['ICV_tl_delta']+2*max(0.,metrics['HDV_tl_delta_vs_G0']))


def training_cards(root, arms):
    from src.control.llm_dynamic_row_synthesizer import conflict_cards
    cards=[];audit=Counter()
    for case in TRAIN:
        for arm in arms:
            pair=case_dir(root,case)/arm/'pair'
            cards.extend(conflict_cards(pair/'controlled/runtime',pair/'paired_vehicle_deltas.csv'))
            raw=json.loads((pair/'controlled/runtime/conflict_gap_audit.json').read_text())
            audit.update(raw.get('reciprocal_passby',{}))
    def tail(c):
        return max([0.]+[max(m['paired_outcome'].values(),default=0.) for m in c['members']])
    tails=sorted((c for c in cards if tail(c)>1.5),key=lambda c:-tail(c))[:24]
    cards.sort(key=lambda c:(-c['cluster_size'],json.dumps(c,sort_keys=True)))
    selected=[cards[i*(len(cards)-1)//min(31,len(cards)-1)] for i in range(min(32,len(cards)))] if len(cards)>1 else cards
    return dict(clusters=selected,near_tail_cards=tails,reciprocal_audit=dict(audit))


def feedback_metrics(metrics):
    return {k:metrics[k] for k in ('ICV_tl_delta','HDV_tl_delta','ICV_over2s_tails',
                                  'HDV_over2s_tails','rolling_count','safety_pass_count')}


def evolve(out,generation,feedback):
    from src.control.llm_dynamic_row_synthesizer import (_codex_synthesize,DynamicRowOperator,
        FEATURES,FUNCTIONS,_validate_cards)
    _validate_cards(feedback['cards']['clusters']);_validate_cards(feedback['cards']['near_tail_cards'])
    directory=out/f'generation_{generation}';directory.mkdir()
    expression_schema=dict(type='object',additionalProperties=False,required=list(FUNCTIONS),
                           properties={k:dict(type='string') for k in FUNCTIONS})
    candidate_schema=dict(type='object',additionalProperties=False,required=['expressions'],
                          properties=dict(expressions=expression_schema))
    schema=dict(type='object',additionalProperties=False,required=['candidates'],properties=dict(
        candidates=dict(type='array',minItems=2,maxItems=2,items=candidate_schema)))
    prompt=(
        'Eureka generation '+str(generation)+' of 3. Propose exactly TWO distinct refined bounded symbolic traffic operators. '
        'Only TRAIN aggregate outcomes and anonymized physical conflict and >1.5s tail cards are provided. '
        'Diagnose remaining bottlenecks, then return the required JSON candidates without prose. No tools/files/external data. '
        'Each expressions object has four keys: '+', '.join(FUNCTIONS)+'. '
        'vehicle_interference_weight uses features["name"]; other functions use u_feat["name"], v_feat["name"], gap_deficit_s. '
        'Allowed features: '+', '.join(sorted(FEATURES))+'. Only + - * /, min/max (2-4 arguments), '
        'clip(x,lo,hi), abs/exp/tanh/sqrt (1 argument). No comparisons, conditions, attributes, statements, IO. '
        'Each expression <=100 AST nodes including operator/context nodes; aim for <40 nodes. '
        'weight [0.1,20] multiplies squared free-flow delay plus .1 squared entry-speed loss. '
        'pair_split_preference [0,1]: .5 keeps analytical quadratic rush, 0 suppresses, 1 doubles before clipping. '
        'cooperative_priority_bonus [-1,1] is subtracted from physical objective. '
        'net_benefit_threshold_s [0.1,1.5] (default .25) controls required net seconds saved for a new reversed pair. '
        'starvation_s is statutory shadow delay; regret_slack is remaining permitted delay; ncf_slack deadline slack. '
        'distance meters, speed m/s, gap_deficit_s whole-car occupancy+PET minus follower arrival. '
        'All vehicle safety certificates, strict true-HDV no-delay, bounded handed-back ICV delay, swept separation and '
        'global regret remain enforced. Reciprocal first then bounded courtesy fallback. Optimize tails then mean ICV delay '
        'with HDV externality penalty. You may revise thresholds and interference weights but never safety gates. '
        'Training selection: all safety passed first, ICV tails + 2*HDV tails second, '
        'ICV mean time-loss delta + 2*max(0, HDV time-loss delta vs G0) third. '
        'Prior candidates and metrics: '+json.dumps(feedback,allow_nan=False))
    write(directory/'feedback.json',feedback);(directory/'prompt.txt').write_text(prompt)
    write(directory/'started.json',dict(cli_attempts=1,model='gpt-6-astra'))
    answer,usage=_codex_synthesize(prompt,'gpt-6-astra',schema)
    write(directory/'raw_answer.json',answer);write(directory/'usage.json',usage)
    if len(answer['candidates'])!=2: raise ValueError('Exactly two proposals required')
    operators=[DynamicRowOperator(c['expressions']) for c in answer['candidates']]
    if operators[0].expressions==operators[1].expressions: raise ValueError('Distinct operators required')
    return operators


def freeze(out,operators):
    files=list((ROOT/'src').rglob('*.py'))+list((ROOT/'configs').rglob('*.yaml'))
    files+=list((ROOT/'scripts').glob('stage[134]*.py'))+list((ROOT/'weights').rglob('*.pkl'))
    files+=[ROOT/'data/sumo/chongqing_full.net.xml',CHECKPOINT,*operators.values()]
    for folder in ('data/movements','data/conflicts'):
        files.extend(p for p in (ROOT/folder).rglob('*') if p.is_file())
    record=dict(files={str(p):digest(p) for p in files},
                winners={k:json.loads(v.read_text()) for k,v in operators.items()},
                environment=subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True),
                checkpoint_sha256=digest(CHECKPOINT))
    write(out/'frozen_before_heldout.json',record)
    return record


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--worker',action='store_true');p.add_argument('--wm-worker',action='store_true')
    p.add_argument('--case',nargs=3);p.add_argument('--arm');p.add_argument('--operator',type=Path)
    a=p.parse_args();os.sched_setaffinity(0,set(range(116,124)))
    if os.getpriority(os.PRIO_PROCESS,0)<15:os.nice(15-os.getpriority(os.PRIO_PROCESS,0))
    out=a.output.resolve()
    if not out.is_relative_to(ROOT): raise ValueError('Output outside worktree')
    require_capacity()
    if a.worker:
        case=(int(a.case[0]),float(a.case[1]),int(a.case[2]))
        if case not in TRAIN+DEV: raise ValueError('Unregistered scenario')
        run_pair(out,case[0],case[2],a.arm,a.operator,case[1]);return
    if a.wm_worker:
        from src.wmrl.counterfactual_passby_scorer import LiveDreamerRanker
        ranker=LiveDreamerRanker(CHECKPOINT,ROOT)
        for case in DEV:
            run_pair(out,case[0],case[2],ARMS[5],a.operator,case[1],live_ranker=ranker)
            print(json.dumps(dict(wm_completed=case)),flush=True)
        return
    if (out/'registration.json').exists():raise ValueError('Existing registered run; do not silently repeat budget')
    out.mkdir(parents=True,exist_ok=True);before=require_capacity()
    write(out/'registration.json',dict(train=TRAIN,dev=DEV,arms=ARMS,random_seed=2026112504,
        llm_generations=3,candidates_per_generation=2,random_candidates=6,safety=SAFETY,
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        source_sha256={str(p):digest(p) for p in list((ROOT/'src').rglob('*.py'))+[Path(__file__).resolve()]},
        cpu_affinity=sorted(os.sched_getaffinity(0)),nice=os.getpriority(os.PRIO_PROCESS,0),
        cuda_visible=os.environ['CUDA_VISIBLE_DEVICES'],jax_platform=os.environ['JAX_PLATFORMS'],
        blind_seeds_used=False,capacity=before,selection_rule='safety desc; ICV+2HDV tails asc; ICV delta+2max(0,HDV vs G0) asc'))
    try:
        train=out/'train'
        write(out/'status.json',dict(stage='training_baselines'))
        workers(train,TRAIN,(ARMS[0],ARMS[2]),{})
        summarize(train,TRAIN,(ARMS[0],ARMS[2]))
        feedback=dict(cards=training_cards(train,(ARMS[0],ARMS[2])),leaderboard=[
            dict(candidate=a,metrics=feedback_metrics(aggregate_training(train,a))) for a in (ARMS[0],ARMS[2])])
        leaderboard={};paths={}
        for gen in range(1,4):
            write(out/'status.json',dict(stage='llm_generation',generation=gen))
            operators=evolve(out,gen,feedback);names=[]
            for i,operator in enumerate(operators):
                name=f'L_g{gen}_{i}';names.append(name);path=out/(name+'.json')
                write(path,dict(expressions=operator.expressions));paths[name]=path
            workers(train,TRAIN,tuple(names),paths)
            for name in names:leaderboard[name]=aggregate_training(train,name)
            write(out/'llm_leaderboard.json',leaderboard)
            feedback=dict(cards=training_cards(train,tuple(names)),leaderboard=[dict(candidate=k,
                expressions=json.loads(paths[k].read_text())['expressions'],metrics=feedback_metrics(v)) for k,v in leaderboard.items()])
        from src.control.llm_dynamic_row_synthesizer import random_operators
        random_names=[]
        for i,operator in enumerate(random_operators(6,seed=2026112504)):
            name=f'R_{i}';random_names.append(name);path=out/(name+'.json')
            write(path,dict(expressions=operator.expressions));paths[name]=path
        write(out/'status.json',dict(stage='random_training'))
        workers(train,TRAIN,tuple(random_names),paths)
        random_board={name:aggregate_training(train,name) for name in random_names}
        write(out/'random_leaderboard.json',random_board)
        llm_winner=min(leaderboard,key=lambda k:selection_key(leaderboard[k]))
        random_winner=min(random_board,key=lambda k:selection_key(random_board[k]))
        selected={ARMS[3]:paths[random_winner],ARMS[4]:paths[llm_winner],ARMS[5]:paths[llm_winner]}
        write(out/'selection.json',dict(llm=llm_winner,random=random_winner,
            llm_key=selection_key(leaderboard[llm_winner]),random_key=selection_key(random_board[random_winner])))
        frozen=freeze(out,selected)
        write(out/'status.json',dict(stage='heldout'))
        dev=out/'heldout';dev.mkdir()
        # A single persistent WM worker owns all six episodes and compiled functions.
        with (dev/'wm_worker.log').open('w') as stream:
            wm=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'--wm-worker','--output',str(dev),
                '--operator',str(paths[llm_winner])],stdout=stream,stderr=subprocess.STDOUT)
            workers(dev,DEV,ARMS[:5],selected,n=4)
            if wm.wait():raise RuntimeError('Persistent world-model worker failed')
        summarize(dev,DEV,ARMS)
        changes=[p for p,h in frozen['files'].items() if digest(Path(p))!=h]
        if changes:raise ValueError('Frozen inputs changed: '+str(changes))
        write(out/'status.json',dict(stage='complete',training_pairs=42,heldout_pairs=36,
            llm_candidates=6,random_candidates=6,formal_acceptance_claimed=False))
    except Exception as exc:
        write(out/'failure.json',dict(error=repr(exc)));raise
    finally:
        write(out/'storage_audit.json',dict(before=before,after=capacity(),data_read_only_mount=True))

if __name__=='__main__':main()
