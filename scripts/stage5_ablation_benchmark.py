#!/usr/bin/env python3
"""Stage 5: fixed-budget training selection, CUDA adaptation, seven-arm DEV."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import stage4_ablation_benchmark as prior
from scripts.stage1_reciprocal_benchmark import write,require_capacity,capacity,SAFETY
from scripts.stage3_ablation_benchmark import case_dir,digest,summarize
TRAIN=prior.TRAIN
DEV=prior.DEV
ARMS=('G0_Statutory','G0c_Courtesy','G1_MultiScaleCPDAG','G2_RandomEvo6','G3_ParetoLLMEvo6','G4_PretrainWM_LLM','G5_FinetunedGPU_WM_LLM')
CHECKPOINT=prior.CHECKPOINT
GPU=2

def environment(gpu=False):
    os.environ.update(CUDA_VISIBLE_DEVICES=str(GPU) if gpu else '',JAX_PLATFORMS='cuda' if gpu else 'cpu',
        XLA_PYTHON_CLIENT_PREALLOCATE='false',TMPDIR=str(ROOT/'.runtime_tmp'),
        XDG_CACHE_HOME=str(ROOT/'.runtime_tmp/cache'),JAX_COMPILATION_CACHE_DIR=str(ROOT/'.runtime_tmp/jax_cache'),
        OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')

from scripts.stage1_reciprocal_benchmark import DEVELOPMENT,metrics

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
        wm_counterfactual_scorer_enabled=arm in ARMS[5:])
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



def workers(root,cases,arms,operators,n=6):
    root.mkdir(parents=True,exist_ok=True)
    def one(job):
        case,arm=job;require_capacity()
        cmd=[sys.executable,__file__,'--worker','--output',str(root),'--case',*map(str,case),'--arm',arm]
        if arm in operators:cmd+=['--operator',str(operators[arm])]
        log=root/(case_dir(root,case).name+'_'+arm+'.log')
        with log.open('w') as stream:r=subprocess.run(cmd,stdout=stream,stderr=subprocess.STDOUT)
        record=dict(case=case,arm=arm,exitcode=r.returncode,log=str(log));print(json.dumps(record),flush=True)
        return record
    with ThreadPoolExecutor(max_workers=n) as pool:results=list(pool.map(one,[(c,a) for c in cases for a in arms]))
    write(root/('workers_'+arms[0]+'.json'),results)
    if any(r['exitcode'] for r in results):raise RuntimeError('Paired worker failure')

def aggregate_training(root,arm):
    m=prior.aggregate_training(root,arm)
    from src.evaluation.reciprocal_passby_metrics import paired_rolling_rate
    denominator=0
    for case in TRAIN:
        folder=case_dir(root,case)
        read=lambda a:json.loads((folder/a/'pair/controlled/runtime/passby_passages.json').read_text())
        denominator+=paired_rolling_rate(read(ARMS[0]),read(arm))['denominator']
    m['rolling_denominator']=denominator
    m['rolling_rate']=m['rolling_count']/denominator if denominator else 0.
    return m

def selection_key(m):
    return (not m['all_train_safety_gates_passed'],m['ICV_over2s_tails']+2*m['HDV_over2s_tails'],
            m['ICV_tl_delta']-.15*m['rolling_rate']+2*max(0.,m['HDV_tl_delta_vs_G0']))

def synthesis_request(generation,feedback):
    from src.control.llm_dynamic_row_synthesizer import FUNCTIONS,FEATURES,_validate_cards
    _validate_cards(feedback['cards']['clusters']);_validate_cards(feedback['cards']['near_tail_cards'])
    expression=dict(type='object',additionalProperties=False,required=list(FUNCTIONS),properties={k:dict(type='string') for k in FUNCTIONS})
    candidate=dict(type='object',additionalProperties=False,required=['expressions'],properties=dict(expressions=expression))
    schema=dict(type='object',additionalProperties=False,required=['candidates'],properties=dict(candidates=dict(type='array',minItems=2,maxItems=2,items=candidate)))
    prompt=(f'Eureka generation {generation} of 3. Return exactly TWO distinct bounded symbolic traffic operators as JSON, no prose. '
        'No tools, files, external data or vehicle identities. Only TRAIN aggregates and anonymous physical cards follow. '
        'Required expression keys: '+', '.join(FUNCTIONS)+'. vehicle_interference_weight uses features["name"]; '
        'other functions use u_feat["name"], v_feat["name"], gap_deficit_s. Allowed features: '+', '.join(sorted(FEATURES))+'. '
        'Only + - * /, min/max with 2-4 arguments, clip(x,lo,hi), abs/exp/tanh/sqrt with 1 argument. '
        'No comparisons, conditions, attributes, statements, IO or power. Each expression MUST have <=100 total AST nodes '
        'including operator and context nodes. Aim below 40 nodes per expression. Numeric constants allowed. '
        'Weights [0.1,20] multiply squared free-flow entry delay plus .1 squared entry-speed loss. '
        'cooperative_priority_bonus [-1,1] is subtracted from objective and is DIRECTIONAL advantage of u before v. '
        'Reward asymmetric starvation relief (u_feat["starvation_s"] - v_feat["starvation_s"]), not their sum. '
        'Use small negative sparsity offset about -0.08 to -0.15 near zero starvation difference to avoid needless cruise slowdowns. '
        'pair_split_preference [0,1]: .5 analytical rush, 0 suppresses, 1 doubles before clipping. Values >.5 favor leader u '
        'acceleration over follower v braking when u has distance runway and v has tight regret_slack or hdv_followers. '
        'net_benefit_threshold_s [0.1,1.5] (default .25) is required net seconds saved for a new reversed pair. '
        'starvation_s is statutory shadow delay, regret_slack remaining permitted delay, ncf_slack deadline slack, '
        'distance meters, speed m/s, gap_deficit_s occupancy+PET minus follower arrival. '
        'All original physical safety certificates, strict true-HDV protection, swept separation and global regret stay enforced. '
        'Selection lexicographic: all training safety gates passed first; ICV any-metric >2s tails + 2*HDV tails second; '
        'mean ICV timeLoss delta vs native - .15*rolling_rate + 2*max(0,mean HDV timeLoss delta vs G0) third. '
        'Revise previous candidates using their training results. Feedback: '+json.dumps(feedback,allow_nan=False))
    return prompt,schema

def validate_answer(answer,schema):
    from src.control.llm_dynamic_row_synthesizer import DynamicRowOperator
    if not isinstance(answer,dict) or set(answer) != {'candidates'} or not isinstance(answer['candidates'],list) or len(answer['candidates']) != 2:
        raise ValueError('Exactly two candidate objects required')
    keys=set(schema['properties']['candidates']['items']['properties']['expressions']['required'])
    for candidate in answer['candidates']:
        if not isinstance(candidate,dict) or set(candidate) != {'expressions'} or not isinstance(candidate['expressions'],dict) or set(candidate['expressions']) != keys:
            raise ValueError('Exact expression schema required')
        if not all(isinstance(x,str) for x in candidate['expressions'].values()):raise ValueError('Expressions must be strings')
    ops=[DynamicRowOperator(c['expressions']) for c in answer['candidates']]
    if ops[0].expressions==ops[1].expressions:raise ValueError('Duplicate candidates')
    return ops

def mock_preflight():
    from src.control.llm_dynamic_row_synthesizer import DEFAULT
    f=dict(cards=dict(clusters=[],near_tail_cards=[]),leaderboard=[])
    prompt,schema=synthesis_request(1,f)
    answer={'candidates':[{'expressions':{**DEFAULT,'pair_split_preference':'0.74',
        'cooperative_priority_bonus':'0.15 * tanh(u_feat["starvation_s"] - v_feat["starvation_s"]) - 0.1'}},
        {'expressions':{**DEFAULT,'pair_split_preference':'0.78','cooperative_priority_bonus':
            '0.2 * tanh(u_feat["starvation_s"] - v_feat["starvation_s"]) - 0.12'}}]}
    ops=validate_answer(answer,schema)
    import ast
    return dict(passed=True,cli_calls=0,prompt_sha256=__import__('hashlib').sha256(prompt.encode()).hexdigest(),
        schema=schema,mock_ast_nodes=[{k:len(list(ast.walk(ast.parse(v,mode='eval')))) for k,v in op.expressions.items()} for op in ops])

def evolve(out,generation,feedback):
    from src.control.llm_dynamic_row_synthesizer import _codex_synthesize
    prompt,schema=synthesis_request(generation,feedback)
    directory=out/f'generation_{generation}';directory.mkdir()
    write(directory/'feedback.json',feedback);write(directory/'schema.json',schema);(directory/'prompt.txt').write_text(prompt)
    write(directory/'started.json',dict(cli_attempts=1,model='gpt-6-astra'))
    answer,usage=_codex_synthesize(prompt,'gpt-6-astra',schema)
    write(directory/'raw_answer.json',answer);write(directory/'usage.json',usage)
    return validate_answer(answer,schema)

def freeze(out,operators):
    files=list((ROOT/'src').rglob('*.py'))+list((ROOT/'configs').rglob('*.yaml'))
    files+=list((ROOT/'scripts').glob('stage*.py'))+list((ROOT/'weights').rglob('*.pkl'))
    files += [CHECKPOINT,ROOT/'outputs/stage5_gpu_dreamer/finetuned_checkpoint.pkl',*operators.values()]
    record=dict(files={str(p):digest(p) for p in files},winners={k:json.loads(v.read_text()) for k,v in operators.items()},
        environment=subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True))
    write(out/'frozen_before_heldout.json',record);return record

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--worker',action='store_true');p.add_argument('--wm-worker',action='store_true')
    p.add_argument('--case',nargs=3);p.add_argument('--arm');p.add_argument('--operator',type=Path);p.add_argument('--checkpoint',type=Path)
    a=p.parse_args();environment(a.wm_worker)
    os.sched_setaffinity(0,set(range(112,124)))
    if os.getpriority(os.PRIO_PROCESS,0)<15:os.nice(15-os.getpriority(os.PRIO_PROCESS,0))
    out=a.output.resolve();require_capacity()
    if not out.is_relative_to(ROOT/'outputs'):raise ValueError('Output outside worktree')
    if a.worker:
        case=(int(a.case[0]),float(a.case[1]),int(a.case[2]))
        if case not in TRAIN+DEV:raise ValueError('Unregistered case')
        run_pair(out,case[0],case[2],a.arm,a.operator,case[1]);return
    if a.wm_worker:
        from src.wmrl.counterfactual_passby_scorer import LiveDreamerRanker
        ranker=LiveDreamerRanker(a.checkpoint,ROOT,platform='cuda',expected_sha256=digest(a.checkpoint))
        for case in DEV:
            run_pair(out,case[0],case[2],a.arm,a.operator,case[1],live_ranker=ranker)
            print(json.dumps(dict(wm_completed=case,arm=a.arm)),flush=True)
        return
    if (out/'registration.json').exists():raise ValueError('Existing attempt: budget cannot be repeated')
    out.mkdir(exist_ok=True,parents=True);before=require_capacity()
    write(out/'mock_preflight.json',mock_preflight())
    write(out/'registration.json',dict(train=TRAIN,dev=DEV,arms=ARMS,random_seed=2026112605,
        llm_generations=3,candidates_per_generation=2,random_candidates=6,safety=SAFETY,
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        source_sha256={str(p):digest(p) for p in [*list((ROOT/'src').rglob('*.py')),Path(__file__)]},
        selection_rule='safety desc; ICV+2HDV tails asc; ICV delta-.15 rolling rate+2max(0,HDV vs G0) asc',
        gpu=GPU,blind_seeds_used=False,capacity=before))
    write(out/'runtime_isolation.json',dict(pid=os.getpid(),mountinfo=Path('/proc/self/mountinfo').read_text()))
    try:
        train=out/'train';write(out/'status.json',dict(stage='training_baselines'))
        workers(train,TRAIN,(ARMS[0],ARMS[2]),{})
        feedback=dict(cards=prior.training_cards(train,(ARMS[0],ARMS[2])),leaderboard=[dict(candidate=a,metrics=aggregate_training(train,a)) for a in (ARMS[0],ARMS[2])])
        leaderboard={};paths={}
        for gen in range(1,4):
            write(out/'status.json',dict(stage='llm_generation',generation=gen))
            ops=evolve(out,gen,feedback);names=[]
            for i,op in enumerate(ops):
                name=f'L5_g{gen}_{i}';names.append(name);path=out/(name+'.json')
                write(path,dict(expressions=op.expressions));paths[name]=path
            workers(train,TRAIN,tuple(names),paths)
            for name in names:leaderboard[name]=aggregate_training(train,name)
            write(out/'llm_leaderboard.json',leaderboard)
            feedback=dict(cards=prior.training_cards(train,tuple(names)),leaderboard=[dict(candidate=k,expressions=json.loads(paths[k].read_text())['expressions'],metrics=v) for k,v in leaderboard.items()])
        from src.control.llm_dynamic_row_synthesizer import random_operators
        random_names=[]
        for i,op in enumerate(random_operators(6,seed=2026112605)):
            name=f'R5_{i}';random_names.append(name);paths[name]=out/(name+'.json');write(paths[name],dict(expressions=op.expressions))
        write(out/'status.json',dict(stage='random_training'));workers(train,TRAIN,tuple(random_names),paths)
        random_board={n:aggregate_training(train,n) for n in random_names};write(out/'random_leaderboard.json',random_board)
        lw=min(leaderboard,key=lambda k:selection_key(leaderboard[k]));rw=min(random_board,key=lambda k:selection_key(random_board[k]))
        selected={ARMS[3]:paths[rw],**{a:paths[lw] for a in ARMS[4:]}}
        write(out/'selection.json',dict(llm=lw,random=rw,llm_key=selection_key(leaderboard[lw]),random_key=selection_key(random_board[rw]),
            frozen_operator_sha256={a:digest(p) for a,p in selected.items()},frozen_at=time.time()))
        write(out/'status.json',dict(stage='gpu_finetuning'))
        with (out/'gpu_finetuning.log').open('w') as stream:
            subprocess.run([sys.executable,str(ROOT/'scripts/stage5_gpu_finetune.py'),'--operator',str(paths[lw])],stdout=stream,stderr=subprocess.STDOUT,check=True)
        frozen=freeze(out,selected);write(out/'status.json',dict(stage='heldout'))
        dev=out/'heldout';dev.mkdir()
        workers(dev,DEV,ARMS[:5],selected,n=5)
        for arm,checkpoint in ((ARMS[5],CHECKPOINT),(ARMS[6],ROOT/'outputs/stage5_gpu_dreamer/finetuned_checkpoint.pkl')):
            with (dev/(arm+'.log')).open('w') as stream:
                subprocess.run([sys.executable,__file__,'--wm-worker','--output',str(dev),'--operator',str(paths[lw]),'--arm',arm,'--checkpoint',str(checkpoint)],stdout=stream,stderr=subprocess.STDOUT,check=True)
        summarize(dev,DEV,ARMS)
        changes=[p for p,h in frozen['files'].items() if digest(Path(p))!=h]
        if changes:raise ValueError('Frozen inputs changed: '+str(changes))
        write(out/'status.json',dict(stage='complete',training_pairs=42,heldout_pairs=42,llm_candidates=6,random_candidates=6,formal_acceptance_claimed=False))
    except Exception as exc:
        write(out/'failure.json',dict(error=repr(exc)));raise
    finally:write(out/'storage_audit.json',dict(before=before,after=capacity()))
if __name__=='__main__':main()
