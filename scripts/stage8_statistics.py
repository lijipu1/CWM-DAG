"""Full population absolutes, deltas and original scoring-window gates."""
import csv
import json
from pathlib import Path

def read_rows(p):
    with p.open() as f:return {r['vehicle_id']:r for r in csv.DictReader(f)}

def comparison_details(pair):
    pair=Path(pair)
    data={k:read_rows(pair/k/'vehicle_summary.csv') for k in ('native_baseline','controlled')}
    assert data['native_baseline'].keys()==data['controlled'].keys()
    population={}
    for group in ('ICV','HDV','All'):
        ids=[k for k,v in data['native_baseline'].items() if group=='All' or v['vehicle_type']==group]
        item=dict(count=len(ids))
        for metric in ('waiting_time','time_loss'):
            means={label:sum(float(data[label][k][metric]) for k in ids)/len(ids) if ids else None for label in data}
            n,c=means['native_baseline'],means['controlled']
            item[metric]=dict(native=n,controlled=c,delta=c-n if ids else None,
                reduction_percent=100*(n-c)/n if ids and n else None)
        population[group]=item
    episodes={k:json.loads((pair/k/'episode_summary.json').read_text()) for k in data}
    comparison=json.loads((pair/'paired_comparison.json').read_text())
    q=comparison['paired_delta']['icv']
    safety={}
    for metric,path in {'collision_count':('collision_count',),'teleport_count':('teleport_count',),
                        'critical_encounter_count':('surrogate_safety','critical_encounter_count'),
                        'emergency_braking':('emergency_braking','event_count')}.items():
        values={}
        for kind in ('native','controlled'):
            value=comparison[kind]
            for key in path:value=value[key]
            values[kind]=value
        n,c=values['native'],values['controlled']
        safety[metric]=dict(**values,delta=c-n,reduction_percent=100*(n-c)/n if n else None)
    return dict(safety_vs_native=safety,full_population_vs_native=population,native_and_controlled_summaries=episodes,
        safety_counts={label:{k:v for k,v in e.items() if ('count' in k and any(x in k for x in ('collision','teleport','braking','critical','encounter','overlap','deceleration')))} for label,e in episodes.items()},
        native_and_controlled_evaluator_safety={k:comparison[k] for k in ('native','controlled','safety_delta')},
        stage_tail_gate=q['maximum_waiting_time_regression_seconds']<=2. and q['maximum_time_loss_regression_seconds']<=6.5)

def matrix_table(root,cases,arms):
    records=[]
    for case in cases:
        paths=[Path(root)/('f%d_p%g_s%d'%case)/a/'pair' for a in arms]
        for p in paths[1:]:
            for file in ('demand/traffic.rou.xml','native_baseline/vehicle_summary.csv'):
                assert (paths[0]/file).read_bytes()==(p/file).read_bytes()
        records.append(dict(case=case,arms={a:comparison_details(p) for a,p in zip(arms,paths)}))
    return records
