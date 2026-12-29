#!/usr/bin/env python3
"""Compare complete Actor and zero-residual matrices using identical native rows."""
from pathlib import Path
import argparse,csv,json,hashlib
import numpy as np


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--candidate',type=Path,required=True);ap.add_argument('--teacher',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    flows=(800,1000,1200,1400);penetrations=(10,20,40,60,80,100);seeds=tuple(range(1061,1073))
    totals={role:[] for role in ('ICV','HDV','all')};reports={};hashes={};worst=[]
    for kind,root in [('candidate',a.candidate),('teacher',a.teacher)]:
        reports[kind]={}
        for flow in flows:
            path=root/f'f{flow}/paired_matrix_report.json';data=json.loads(path.read_text())
            if not data['pair_count_complete'] or data['completed_pair_count']!=72:raise ValueError('Incomplete full matrix')
            reports[kind][str(flow)]=dict(summary=data['summary'],aggregate=data['aggregate'])
            hashes[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
    for flow in flows:
        for pen in penetrations:
            for seed in seeds:
                relative=Path(f'f{flow}/penetration_{pen:03d}/seed_{seed}/paired_vehicle_deltas.csv')
                def read(root):
                    rows=list(csv.DictReader((root/relative).open()));by_id={r['vehicle_id']:r for r in rows}
                    if len(rows)!=len(by_id):raise ValueError('Duplicate entity')
                    return by_id
                candidate=read(a.candidate);teacher=read(a.teacher)
                if candidate.keys()!=teacher.keys():raise ValueError('Population mismatch')
                for vid,c in candidate.items():
                    t=teacher[vid]
                    if c['vehicle_type']!=t['vehicle_type']:raise ValueError('Type changed')
                    for name in ('native_waiting_time','native_time_loss','native_duration'):
                        if abs(float(c[name])-float(t[name]))>1e-8:raise ValueError('Native reference changed')
                    effects=[float(c['controlled_time_loss'])-float(t['controlled_time_loss']),
                             float(c['controlled_waiting_time'])-float(t['controlled_waiting_time'])]
                    values=[seed,*effects,float(c['time_loss_delta']),float(t['time_loss_delta']),
                            float(c['waiting_time_delta']),float(t['waiting_time_delta'])]
                    role='ICV' if c['vehicle_type']=='ICV' else 'HDV'
                    totals[role].append(values);totals['all'].append(values)
                    if role=='ICV' and max(effects)>2:
                        worst.append(dict(scene=str(relative.parent),vehicle_id=vid,movement=c['movement_id'],
                            actor_time_loss_delta=float(c['time_loss_delta']),teacher_time_loss_delta=float(t['time_loss_delta']),
                            actor_minus_teacher_time_loss=effects[0],actor_minus_teacher_wait=effects[1]))
    rng=np.random.default_rng(63001);indices=rng.integers(0,len(seeds),size=(2000,len(seeds)));summary={}
    for role,rows in totals.items():
        x=np.asarray(rows);sums=np.array([x[x[:,0]==seed,1:3].sum(0) for seed in seeds]);counts=np.array([(x[:,0]==seed).sum() for seed in seeds])
        bootstrap=sums[indices].sum(1)/np.maximum(counts[indices].sum(1)[:,None],1)
        summary[role]=dict(vehicles=len(x),actor_minus_teacher_time_loss=float(x[:,1].mean()),actor_minus_teacher_wait=float(x[:,2].mean()),
            effect_bootstrap95=np.quantile(bootstrap,[.025,.975],axis=0).tolist(),
            actor_vs_native_time_loss=float(x[:,3].mean()),teacher_vs_native_time_loss=float(x[:,4].mean()),
            actor_original_tail_count=int(((x[:,3]>6.5)|(x[:,5]>2)).sum()),
            teacher_original_tail_count=int(((x[:,4]>6.5)|(x[:,6]>2)).sum()))
    result=dict(complete_paired_scenes=288,native_rows_identical=True,validation='12 development seeds, not blind',
        effect_sign='positive means Actor increases delay versus zero-residual CGC',summary=summary,flow_reports=reports,
        worst_added_icv_losses=sorted(worst,key=lambda r:-r['actor_minus_teacher_time_loss'])[:100],source_sha256=hashes,
        formal_acceptance_passed=all(v['aggregate']['formal_acceptance_passed'] for v in reports['candidate'].values()))
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(summary=summary,formal_acceptance_passed=result['formal_acceptance_passed'])),flush=True)


if __name__=='__main__':main()
