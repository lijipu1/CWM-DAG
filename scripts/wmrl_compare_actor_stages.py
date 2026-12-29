#!/usr/bin/env python3
"""Compare saved Actor stages on the predeclared four-scene failure diagnostic."""
from pathlib import Path
import argparse,csv,hashlib,json
import numpy as np


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('stages','teacher','original-final','output'):ap.add_argument('--'+name,type=Path,required=True)
    ap.add_argument('--gate-ablation',type=Path,help='Optional final Actor matrix with only the gate actuator disabled')
    a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    read=lambda path:{r['vehicle_id']:r for r in csv.DictReader(path.open())}
    result={};repeat_errors=[]
    stages=[(str(step),a.stages/f'step_{step:05d}/f1400') for step in (500,1000,2000)]
    if a.gate_ablation:stages.append(('final_gate_disabled',a.gate_ablation))
    for step,root in stages:
        matrix=json.loads((root/'paired_matrix_report.json').read_text())
        if not matrix['pair_count_complete'] or matrix['completed_pair_count']!=4:raise ValueError('Incomplete diagnostic rectangle')
        roles={'ICV':[],'HDV':[]};scenes=[];gate_count=controlled_count=0
        for pen in (40,60):
            for seed in (1063,1066):
                relative=Path(f'f1400/penetration_{pen:03d}/seed_{seed}');pair=root/relative.relative_to('f1400')
                current=read(pair/'paired_vehicle_deltas.csv');teacher=read(a.teacher/relative/'paired_vehicle_deltas.csv')
                original=read(a.original_final/relative/'paired_vehicle_deltas.csv')
                if current.keys()!=teacher.keys() or current.keys()!=original.keys():raise ValueError('Measured populations differ')
                for vid,c in current.items():
                    t=teacher[vid];o=original[vid]
                    if c['vehicle_type']!=t['vehicle_type']:raise ValueError('Vehicle type differs')
                    for key in ('native_time_loss','native_waiting_time','native_duration'):
                        if abs(float(c[key])-float(t[key]))>1e-8 or abs(float(c[key])-float(o[key]))>1e-8:
                            raise ValueError('Native reference differs')
                    if step=='2000':
                        for key in ('controlled_time_loss','controlled_waiting_time','controlled_duration'):
                            if abs(float(c[key])-float(o[key]))>1e-8:repeat_errors.append(dict(scene=str(relative),vehicle_id=vid,field=key))
                    role='ICV' if c['vehicle_type']=='ICV' else 'HDV'
                    roles[role].append([float(c['time_loss_delta']),float(c['waiting_time_delta']),
                        float(c['controlled_time_loss'])-float(t['controlled_time_loss']),
                        float(c['controlled_waiting_time'])-float(t['controlled_waiting_time'])])
                comp=json.loads((pair/'paired_comparison.json').read_text());controlled=comp['controlled']
                scenes.append(dict(penetration=pen,seed=seed,all_accounted=comp['eligible_for_aggregate'],
                    collision_count=controlled['collision_count'],teleport_count=controlled['teleport_count'],
                    completion_rate=controlled['completion_rate'],no_regression_passed=comp['no_regression_passed']))
                with np.load(pair/'controlled/runtime/rl_transitions.npz') as z:
                    ctrl=z['controllable'];gate_count+=int(((abs(z['action'][...,2])>.5)*ctrl).sum());controlled_count+=int(ctrl.sum())
        summary={}
        for role,rows in roles.items():
            x=np.asarray(rows)
            summary[role]=dict(vehicles=len(x),mean_native_time_loss_delta=float(x[:,0].mean()),
                mean_teacher_time_loss_effect=float(x[:,2].mean()),mean_teacher_wait_effect=float(x[:,3].mean()),
                max_native_time_loss_delta=float(x[:,0].max()),max_added_time_loss_vs_teacher=float(x[:,2].max()),
                original_tail_count=int(((x[:,0]>6.5)|(x[:,1]>2)).sum()))
        result[str(step)]=dict(roles=summary,scenes=scenes,gate_requests=gate_count,controllable_decisions=controlled_count,
            fixed_evaluator_pass=matrix['aggregate']['formal_acceptance_passed'])
    report=dict(stages=result,native_references_identical=True,repeated_final_checkpoint_matches_original=not repeat_errors,
        repeat_errors=repeat_errors,selection='outcome-selected development rectangle; diagnostic only',
        complete_288_scene_acceptance_evaluated=False,default_policy_replaced=False,
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    a.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='stages'}))
    for step,r in result.items():print(json.dumps(dict(step=step,roles=r['roles'],gate_requests=r['gate_requests'],fixed_evaluator_pass=r['fixed_evaluator_pass'])))


if __name__=='__main__':main()
