#!/usr/bin/env python3
"""Paired research comparison without changing formal acceptance thresholds."""
from __future__ import annotations
import argparse,csv,json,sys
from pathlib import Path
import numpy as np
from scipy.stats import binomtest
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.llm_rule_search import SAFETY


def read(root):
    rows={};formal={}
    for matrix in sorted(root.glob('f*/paired_matrix_report.json')):
        data=json.loads(matrix.read_text())
        if not data['pair_count_complete'] or data['failures']:
            raise ValueError(f'Incomplete matrix: {matrix}')
        formal[matrix.parent.name]=data['aggregate']['formal_acceptance_passed']
    for pair in sorted(root.glob('f*/penetration_*/seed_*')):
        comparison=json.loads((pair/'paired_comparison.json').read_text())
        if not comparison['eligible_for_aggregate']:raise ValueError(f'Invalid paired contract: {pair}')
        vehicle=list(csv.DictReader((pair/'paired_vehicle_deltas.csv').open()))
        if len(vehicle)!=comparison['controlled']['measurement_cohort_count'] or len({r['vehicle_id'] for r in vehicle})!=len(vehicle):
            raise ValueError(f'Incomplete or duplicated measured vehicle outcomes: {pair}')
        icv=[r for r in vehicle if r['vehicle_type']=='ICV']
        gains=np.array([-float(r['time_loss_delta']) for r in icv])
        worst=np.array([max(float(r['time_loss_delta']),float(r['waiting_time_delta'])) for r in icv])
        soft=float(np.sum(1/(1+np.exp(-np.clip((worst-2)/.3,-60,60)))))
        gates=comparison['supervision_gates']
        key=str(pair.relative_to(root))
        rows[key]=dict(seed=int(pair.name.split('_')[1]),flow=int(pair.parents[1].name[1:]),
            gain_sum=float(gains.sum()),icv=len(icv),soft=soft,fitness2=float(gains.mean()-soft),
            passed=all(gates.values()),safety_fail=any(not gates[k] for k in SAFETY),
            over2=int((worst>2).sum()),route_sha256=comparison['route_identity']['route_sha256'],
            manifest_sha256=comparison['vehicle_manifest_identity']['controlled_sha256'],
            complete=comparison['controlled']['completion_rate'])
    if not rows or not formal:raise ValueError(f'Missing evaluation evidence: {root}')
    return rows,formal


def aggregate(rows):
    return dict(pairs=len(rows),fitness2=sum(r['gain_sum'] for r in rows)/sum(r['icv'] for r in rows)
                 -sum(r['soft'] for r in rows)/len(rows),
                passed=sum(r['passed'] for r in rows),safety_fail=sum(r['safety_fail'] for r in rows),
                over2=sum(r['over2'] for r in rows),minimum_completion=min(r['complete'] for r in rows))


def compare(teacher,candidate):
    ref,rf=read(teacher);new,nf=read(candidate)
    if ref.keys()!=new.keys():raise ValueError('Teacher/candidate pair sets differ; no partial comparison')
    changes=[]
    for key in ref:
        for field in ('route_sha256','manifest_sha256'):
            if ref[key][field]!=new[key][field]:raise ValueError(f'Population mismatch: {key}')
        changes.append(dict(pair=key,seed=ref[key]['seed'],flow=ref[key]['flow'],
            fitness2_delta=new[key]['fitness2']-ref[key]['fitness2'],
            pass_delta=int(new[key]['passed'])-int(ref[key]['passed']),over2_delta=new[key]['over2']-ref[key]['over2']))
    per_flow={};noninferior=True;improves=False
    for flow in sorted({r['flow'] for r in ref.values()}):
        a=aggregate([r for r in ref.values() if r['flow']==flow]);b=aggregate([r for r in new.values() if r['flow']==flow])
        ok=(b['fitness2']>=a['fitness2']-1e-9 and b['passed']>=a['passed'] and b['over2']<=a['over2']
            and b['safety_fail']<=a['safety_fail'] and b['minimum_completion']>=a['minimum_completion'])
        noninferior &= ok
        improves |= b['fitness2']>a['fitness2']+1e-6 or b['passed']>a['passed'] or b['over2']<a['over2']
        per_flow[str(flow)]=dict(teacher=a,candidate=b,noninferior=bool(ok))
    # Flow pairs from the same demand seed are not independent replicates.
    delta=np.array([np.mean([r['fitness2_delta'] for r in changes if r['seed']==s])
                    for s in sorted({r['seed'] for r in changes})])
    wins=int((delta>1e-6).sum());losses=int((delta< -1e-6).sum())
    p=float(binomtest(wins,wins+losses,.5,alternative='greater').pvalue) if wins+losses else 1.
    rng=np.random.default_rng(7341)
    means=delta[rng.integers(len(delta),size=(10000,len(delta)))].mean(1)
    return dict(teacher=str(teacher),candidate=str(candidate),per_flow=per_flow,
        curriculum_noninferior=bool(noninferior),strict_improvement=bool(improves),
        seed_cluster_test=dict(n=len(delta),wins=wins,losses=losses,ties=len(delta)-wins-losses,
            one_sided_sign_p=p,mean_fitness2_delta=float(delta.mean()),bootstrap95=np.quantile(means,[.025,.975]).tolist()),
        formal_teacher=rf,formal_candidate=nf,
        full_project_acceptance_evaluated=False,pairs=changes)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--teacher',type=Path,required=True)
    ap.add_argument('--candidate',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args();d=compare(a.teacher,a.candidate)
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(d,indent=2)+'\n')
    print(json.dumps({k:v for k,v in d.items() if k!='pairs'},indent=2))


if __name__=='__main__':main()
