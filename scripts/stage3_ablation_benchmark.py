#!/usr/bin/env python3
"""Registered train-attribution -> frozen operator -> paired held-out development."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.stage1_reciprocal_benchmark import capacity, require_capacity, run_pair, rows, group_deltas, write, SAFETY

TRAIN = ((1200, .6, 1001), (1400, .8, 1002))
DEV = ((800, .6, 1069), (1200, .6, 1070), (1400, .6, 1071),
       (1200, .8, 1072), (1200, 1., 7), (1400, 1., 13))
ARMS = ('G0_Statutory', 'G0c_Courtesy', 'G1_Reciprocal', 'G2_RandomOp', 'G3_LLMSynth')


def case_dir(root, case):
    flow, penetration, seed = case
    return root / f'f{flow}_p{penetration:g}_s{seed}'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def workers(root, jobs, operators, n=3):
    def one(job):
        case, arm = job
        log = root / (case_dir(root, case).name + '_' + arm + '.log')
        command = [sys.executable, str(Path(__file__).resolve()), '--worker', '--output', str(root),
                   '--flow', str(case[0]), '--penetration', str(case[1]), '--seed', str(case[2]), '--arm', arm]
        if arm in operators: command += ['--operator', str(operators[arm])]
        with log.open('w') as f:
            result = subprocess.run(command, stdout=f, stderr=subprocess.STDOUT)
        print(json.dumps(dict(case=case, arm=arm, exitcode=result.returncode)), flush=True)
        return dict(case=case, arm=arm, exitcode=result.returncode, log=str(log))
    with ThreadPoolExecutor(max_workers=n) as pool:
        results = list(pool.map(one, jobs))
    write(root/'worker_results.json', results)
    if any(x['exitcode'] for x in results): raise RuntimeError('Worker failure; all logs preserved')


def summarize(root, cases, arms):
    from src.evaluation.reciprocal_passby_metrics import paired_rolling_rate
    results = []
    for case in cases:
        directory = case_dir(root, case)
        reference = directory/arms[0]/'pair'
        demand = (reference/'demand/traffic.rou.xml').read_bytes()
        passages = json.loads((reference/'controlled/runtime/passby_passages.json').read_text())
        baseline = {r['vehicle_id']:r for r in rows(reference/'controlled/vehicle_summary.csv')}
        item = dict(flow=case[0], penetration=case[1], seed=case[2], arms={})
        for arm in arms:
            pair = directory/arm/'pair'
            if (pair/'demand/traffic.rou.xml').read_bytes() != demand:
                raise ValueError('Paired demand byte mismatch')
            metric = json.loads((directory/arm/'metrics.json').read_text())
            metric['rolling'] = paired_rolling_rate(passages, json.loads((pair/'controlled/runtime/passby_passages.json').read_text()))
            candidate = {r['vehicle_id']:r for r in rows(pair/'controlled/vehicle_summary.csv')}
            if baseline.keys() != candidate.keys(): raise ValueError('All-vehicle population mismatch')
            metric['versus_G0'] = group_deltas([dict(vehicle_type=baseline[k]['vehicle_type'], **{
                m+'_delta':float(candidate[k][m])-float(baseline[k][m]) for m in ('waiting_time','time_loss')}) for k in baseline])
            metric['paired_vehicle_count'] = len(candidate)
            metric['demand_sha256'] = hashlib.sha256(demand).hexdigest()
            item['arms'][arm] = metric
            write(directory/arm/'metrics.json', metric)
        results.append(item)
    write(root/'results.json', results)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--resume-at-synthesis', action='store_true')
    parser.add_argument('--flow', type=int); parser.add_argument('--penetration', type=float)
    parser.add_argument('--seed', type=int); parser.add_argument('--arm', choices=ARMS)
    parser.add_argument('--operator', type=Path)
    args = parser.parse_args()
    os.sched_setaffinity(0, {120,121,122,123})
    if os.getpriority(os.PRIO_PROCESS, 0) < 15: os.nice(15-os.getpriority(os.PRIO_PROCESS,0))
    out = args.output.resolve()
    if not out.is_relative_to(ROOT): raise ValueError('Output must stay on worktree volume')
    if args.worker:
        case = (args.flow,args.penetration,args.seed)
        if case not in TRAIN + DEV: raise ValueError('Unregistered scenario')
        run_pair(out,args.flow,args.seed,args.arm,args.operator,args.penetration,clean_head_to_head=True)
        return
    if args.resume_at_synthesis:
        if (not (out/'train/results.json').exists() or (out/'frozen_before_heldout.json').exists()
                or (out/'synthesis_started.json').exists()):
            raise ValueError('Resume requires complete training and no held-out evaluation')
    else:
        out.mkdir(parents=True, exist_ok=False)
    before = require_capacity()
    write(out/('resume_registration.json' if args.resume_at_synthesis else 'registration.json'),dict(train=TRAIN,held_out_dev=DEV,arms=ARMS,safety=SAFETY,
        random_seed=2026112503,strict_equal_call_budget=True,llm_budget=1,random_budget=1,source_commit=subprocess.check_output(
        ['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),capacity_before=before,
        cpu_affinity=sorted(os.sched_getaffinity(0)),nice=os.getpriority(os.PRIO_PROCESS,0),
        gpu_visible=os.environ['CUDA_VISIBLE_DEVICES'],jax_platform=os.environ['JAX_PLATFORMS'],
        blind_seeds_used=False,formal_acceptance_claimed=False))
    try:
        train = out/'train'; train.mkdir(exist_ok=args.resume_at_synthesis)
        write(out/'status.json',dict(stage='A_training_attribution'))
        if not args.resume_at_synthesis:
            workers(train, [(c,a) for c in TRAIN for a in ('G0_Statutory','G0c_Courtesy','G1_Reciprocal')], {}, 2)
        summarize(train, TRAIN, ('G0_Statutory','G0c_Courtesy','G1_Reciprocal'))
        training_results = json.loads((train/'results.json').read_text())
        write(out/'training_safety.json', {str(c['seed']): {a: m['safety_gates'] for a,m in c['arms'].items()} for c in training_results})
        # A benchmark must retain baseline failures, not censor scenarios.
        # Safety gates above remain unchanged and are reported for every arm.
        write(out/'training_safety_assessment.json', dict(
            all_six_clean=all(all(m['safety_gates'].values()) for c in training_results for m in c['arms'].values()),
            newly_failed_G1_gates={str(c['seed']): [k for k,v in c['arms']['G1_Reciprocal']['safety_gates'].items()
                if not v and c['arms']['G0_Statutory']['safety_gates'][k]] for c in training_results},
            baseline_failures_retained=True,formal_acceptance_claimed=False))
        from src.control.llm_dynamic_row_synthesizer import conflict_cards, random_operators, synthesize, AUDIT_KEYS
        cards=[]; audit=Counter()
        for case in TRAIN:
            for arm in ('G0_Statutory','G0c_Courtesy','G1_Reciprocal'):
                pair=case_dir(train,case)/arm/'pair'
                cards.extend(conflict_cards(pair/'controlled/runtime',pair/'paired_vehicle_deltas.csv'))
                raw=json.loads((pair/'controlled/runtime/conflict_gap_audit.json').read_text())
                audit.update({k:v for k,v in raw.get('reciprocal_passby',{}).items() if k in AUDIT_KEYS})
        # Deterministic stratification by physical cluster size/outcome, no held-out selection.
        cards.sort(key=lambda c:(-c['cluster_size'],json.dumps(c,sort_keys=True)))
        selected=[cards[i*(len(cards)-1)//min(63,len(cards)-1)] for i in range(min(64,len(cards)))] if len(cards)>1 else cards
        write(out/'training_cards.json', selected)
        write(out/'training_audit.json',dict(audit))
        write(out/'status.json',dict(stage='B_operator_synthesis'))
        write(out/'synthesis_started.json',dict(cli_attempts=1,model='gpt-6-astra'))
        llm,usage=synthesize(selected,backend='codex_cli',model='gpt-6-astra',audit_summary=dict(audit),artifact_dir=out/'synthesis_artifact')
        assert usage['cli_attempts'] == usage['valid_responses'] == 1
        usage['strict_equal_call_budget'] = True
        write(out/'llm_usage.json',usage)
        operators={}
        for arm,operator in (('G2_RandomOp',random_operators(1,seed=2026112503)[0]),('G3_LLMSynth',llm)):
            path=out/(arm+'.json');write(path,dict(expressions=operator.expressions));operators[arm]=path
        files=list((ROOT/'src').rglob('*.py'))+[Path(__file__).resolve(),ROOT/'scripts/stage1_reciprocal_benchmark.py']
        files+=list((ROOT/'configs').rglob('*.yaml'))+list(operators.values())
        files += list((ROOT/'weights').rglob('*.pkl'))
        files += [ROOT/'data/sumo/chongqing_full.net.xml']
        files += [p for p in train.rglob('gap_config.json')]
        supplemental=out/'supplementary_configs_assets_environment.json'
        if supplemental.exists(): files.append(supplemental)
        frozen={str(p):digest(p) for p in files}
        write(out/'frozen_before_heldout.json',frozen)
        write(out/'status.json',dict(stage='C_held_out_dev'))
        dev=out/'heldout';dev.mkdir()
        workers(dev,[(c,a) for c in DEV for a in ARMS],operators)
        results=summarize(dev,DEV,ARMS)
        if any(digest(Path(p))!=sha for p,sha in frozen.items()): raise ValueError('Frozen input changed during evaluation')
        write(out/'status.json',dict(stage='complete',paired_scenarios=30,results=results,formal_acceptance_claimed=False))
    except Exception as exc:
        write(out/'failure.json',dict(error=repr(exc)))
        raise
    finally:
        after=capacity()
        write(out/'storage_audit.json',dict(before=before,after=after,
            data_free_bytes_unchanged=before['/data']==after['/data'],
            note='Free-space equality is an observation, not process-level write attribution; all outputs/temp/cache are worktree-local.'))

if __name__=='__main__': main()
