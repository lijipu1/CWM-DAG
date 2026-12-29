"""Exactly three Astra calls, six operators per arm, registered training only."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.stage8_train_benchmark import TRAIN,run_pair,environment
from scripts.stage7_tail_diagnosis import sha,write
from scripts.stage2_report import rows,differences,summarize
from scripts.stage6_ablation_benchmark import BOUNDS,random_operators,validate_answer,synthesis_request
from src.control.llm_dynamic_row_synthesizer import _codex_synthesize,FUNCTIONS,FEATURES
from src.evaluation.reciprocal_passby_metrics import paired_rolling_rate
from scripts.tail_causal_tracer import chains_for_pair


def folder(root,case,arm):
    return root/('f%d_p%g_s%d'%case)/arm


def selection_key(m):
    return (not m['absolute_safety_qualified'], -m['design_flow_pass_cases'],
        -m['no_regression_pass_cases'], not m['active_rolling_all_high_pen'],
        .15*m['max_unjustified_tl_regression_s']+.08*m['icv_over_2s_count']
        +m['icv_tl_mean_delta_s']-.35*m['rolling_passby_rate'])


def aggregate(root,arm,baseline_root=None,cases_spec=TRAIN):
    all_deltas=[];strict=stage=safety=rolling=denominator=design=zero=negative=0
    max_tl=0.;cards=[];cases=[];active=True
    for case in cases_spec:
        d=folder(root,case,arm);pair=d/'pair';base=folder(baseline_root or root,case,'G0_Statutory')/'pair'
        m=json.loads((d/'metrics.json').read_text());c=json.loads((pair/'paired_comparison.json').read_text())
        episode=json.loads((pair/'controlled/episode_summary.json').read_text())
        abs_ok=episode['collision_count']==0 and episode['teleport_count']==0
        zero+=abs_ok;strict+=bool(c['no_regression_passed']);stage+=bool(m['stage_acceptance'])
        safety+=all(m['safety_gates'].values())
        q=c['paired_delta']['icv']
        bounds=(q['maximum_waiting_time_regression_seconds']<=2. and q['maximum_time_loss_regression_seconds']<=6.5)
        efficiency=(q['mean_waiting_time_delta_seconds']<=-.25 and q['mean_time_loss_delta_seconds']<=-.25)
        design+=case[0]==1400 and bounds and efficiency
        negative+=q['mean_waiting_time_delta_seconds']<0 and q['mean_time_loss_delta_seconds']<0
        max_tl=max(max_tl,c['paired_delta']['icv_unjustified']['maximum_time_loss_regression_seconds'])
        all_deltas.extend(differences(rows(pair/'controlled/vehicle_summary.csv'),rows(pair/'native_baseline/vehicle_summary.csv')))
        for file in ('native_baseline/vehicle_summary.csv','demand/traffic.rou.xml'):
            assert (pair/file).read_bytes()==(base/file).read_bytes()
        r=paired_rolling_rate(json.loads((base/'controlled/runtime/passby_passages.json').read_text()),
            json.loads((pair/'controlled/runtime/passby_passages.json').read_text()))
        rolling+=r['rolling_count'];denominator+=r['denominator']
        rate=r['rolling_count']/r['denominator'] if r['denominator'] else 0.
        if case[1]>=.6:active=active and rate>=.35
        for card in chains_for_pair(pair,2):
            cards.append(dict(case=case,**{k:v for k,v in card.items() if k not in ('_ids','pair')}))
        cases.append(dict(case=case,safety=m['safety_gates'],supervision=m['all_original_gates'],
            absolute_safety={k:episode[k] for k in ('collision_count','teleport_count')},
            icv=q,stage_tail_gate=bounds,design_flow_bounds_passed=bounds and efficiency,rolling_passby_rate=rate,
            stage_acceptance=m['stage_acceptance'],stage_checks=m['stage_acceptance_checks']))
    full=summarize(all_deltas)
    return dict(absolute_safety_qualified=zero==safety==len(cases_spec),zero_collision_teleport_cases=zero,
        design_flow_pass_cases=design,negative_mean_cases=negative,active_rolling_all_high_pen=active,
        no_regression_pass_cases=strict,stage_acceptance_pass_cases=stage,six_safety_pass_cases=safety,
        max_unjustified_tl_regression_s=max_tl,icv_over_2s_count=full['ICV']['either_metric_over_2s_count'],
        icv_tl_mean_delta_s=full['ICV']['time_loss']['mean_delta_s'],
        rolling_passby_rate=rolling/denominator if denominator else 0.,
        full_population=full,causal_cards=cards,per_case=cases)


def workers(root,arms,config,operators,n):
    root.mkdir(exist_ok=True,parents=True)
    def one(job):
        case,arm=job;d=folder(root,case,arm)
        if (d/'metrics.json').exists():return
        cmd=[sys.executable,__file__,'--worker','--output',str(root),'--config',str(config),
            '--case',*map(str,case),'--arm',arm]
        if arm in operators:cmd+=['--operator',str(operators[arm])]
        log=root/('f%d_p%g_s%d_'%case+arm+'.log')
        with log.open('x') as f:r=subprocess.run(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
        print(json.dumps(dict(case=case,arm=arm,returncode=r.returncode)),flush=True)
        if r.returncode:raise RuntimeError('Training worker failed; no evidence overwritten')
    with ThreadPoolExecutor(max_workers=n) as pool:list(pool.map(one,[(c,a) for c in TRAIN for a in arms]))


def evolve(root,generation,feedback):
    _,schema=synthesis_request(generation,{})
    d=root/f'generation_{generation}'
    if (d/'raw_answer.json').exists():return validate_answer(json.loads((d/'raw_answer.json').read_text()),schema)
    if d.exists():raise RuntimeError('Existing CLI attempt is never retried')
    d.mkdir()
    prompt=('Return exactly TWO symbolic traffic operators, no tools, files, identities or external data. '
        'Generation '+str(generation)+'/3. Expressions keys: '+', '.join(FUNCTIONS)+'. '
        'vehicle_interference_weight uses features["name"]; other expressions use u_feat["name"], '
        'v_feat["name"] and gap_deficit_s. Feature names: '+', '.join(sorted(FEATURES))+'. '
        'Allowed: + - * /, min/max (2-4 arguments), clip(3), abs/exp/tanh/sqrt(1). '
        'No statements, powers, comparisons, calls outside this list or IO. At most 100 AST nodes per expression. '
        'Both arms use identical clamps '+json.dumps(BOUNDS)+'. '
        'Weight multiplies squared entry delay and .1 squared speed loss. Split >.5 favors leader rush. '
        'Directional priority bonus is subtracted symmetrically for incumbent and candidate active edges. '
        'Threshold is net seconds saved. Physical safety, regret and HDV guards remain fixed. '
        'Selection first requires ALL ten scenarios zero collisions/teleports and six paired safety gates. '
        'Then MAXIMIZE 1400 flow cases passing wait<=2s TL<=6.5s mean gains>=.25s each, '
        'then count passing all fourteen strict supervision gates, then require rolling>=.35 on every p>=.6 case, '
        'finally MINIMIZE .15*max_unjustified_TL+.08*full_population_ICV_over2_count+mean_TL_delta-.35*rolling. '
        'Stage8 retains upstream ICV cohorts, uses near-line HDV-scoped release, and NCF deadline protected promotion. '
        'Only registered training aggregates and anonymous causal cards follow: '+json.dumps(feedback,allow_nan=False))
    (d/'prompt.txt').write_text(prompt);write(d/'schema.json',schema)
    write(d/'started.json',dict(cli_attempts=1,model='gpt-6-astra',timestamp=time.time()))
    answer,usage=_codex_synthesize(prompt,'gpt-6-astra',schema)
    write(d/'raw_answer.json',answer);write(d/'usage.json',usage)
    return validate_answer(answer,schema)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--config',type=Path,required=True);ap.add_argument('--workers',type=int,default=8)
    ap.add_argument('--worker',action='store_true');ap.add_argument('--case',nargs=3,type=float)
    ap.add_argument('--arm');ap.add_argument('--operator',type=Path);a=ap.parse_args();environment()
    if a.worker:
        f,p,s=a.case
        run_pair(a.output,int(f),int(s),a.arm,a.operator,p,
            overrides={} if a.arm=='G0_Statutory' else json.loads(a.config.read_text()))
        return
    out=a.output.resolve();assert out.is_relative_to(ROOT/'outputs')
    out.mkdir(parents=True,exist_ok=True)
    frozen=out/'frozen_training_inputs.json'
    if not frozen.exists():
        files=[*list((ROOT/'src').rglob('*.py')),Path(__file__),ROOT/'scripts/stage8_train_benchmark.py',a.config]
        write(frozen,{str(p.resolve()):sha(p) for p in files})
        write(out/'registration.json',dict(train=TRAIN,calls=3,candidates_each=6,bounds=BOUNDS,
            random_seed=2026112606,selection='absolute safety, design flow gates, strict supervision, active rolling, weighted tail/mean/rolling loss',
            official_and_dev_allowed=False,config=str(a.config.resolve()),started_at=time.time()))
    def verify():
        assert all(sha(p)==h for p,h in json.loads(frozen.read_text()).items()), 'Training source changed'
    verify();train=out/'train'
    workers(train,('G0_Statutory','G1_Stage8_CPDAG'),a.config,{},a.workers)
    baselines={arm:aggregate(train,arm) for arm in ('G0_Statutory','G1_Stage8_CPDAG')}
    write(out/'baselines.json',baselines)
    feedback=baselines;board={};operators={}
    for gen in range(1,4):
        verify();ops=evolve(out,gen,feedback);names=[]
        for i,op in enumerate(ops):
            name=f'L8_g{gen}_{i}';names.append(name);operators[name]=out/(name+'.json')
            write(operators[name],dict(expressions=op.expressions,bounds=BOUNDS))
        workers(train,names,a.config,operators,a.workers)
        for name in names:board[name]=aggregate(train,name)
        write(out/'llm_leaderboard.json',board)
        feedback={name:dict(metrics=m,expressions=json.loads(operators[name].read_text())['expressions'],
            selection_key=selection_key(m)) for name,m in board.items()}
    names=[]
    for i,op in enumerate(random_operators()):
        name=f'R8_{i}';names.append(name);operators[name]=out/(name+'.json')
        write(operators[name],dict(expressions=op.expressions,bounds=BOUNDS))
    workers(train,names,a.config,operators,a.workers)
    random_board={name:aggregate(train,name) for name in names};write(out/'random_leaderboard.json',random_board)
    lw=min(board,key=lambda k:selection_key(board[k]));rw=min(random_board,key=lambda k:selection_key(random_board[k]))
    verify();write(out/'selection.json',dict(llm=lw,random=rw,llm_key=selection_key(board[lw]),
        random_key=selection_key(random_board[rw]),operators={k:dict(path=str(v),sha256=sha(v)) for k,v in operators.items()},
        timestamp=time.time(),training_only=True,formal_freeze=False))

if __name__=='__main__':main()
