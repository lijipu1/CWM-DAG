"""Offline full-population metrics and explicitly grid-limited crossovers."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse
import csv
import json
import os
import sys
import xml.etree.ElementTree as ET
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage11_benchmark import OUT,EVIDENCE,CASES,REGRESSION,SATURATION,METHODS,FLOWS,PENS,case_name,sha,write,demand
from scripts.stage11_resources import protect_worker, metric_worker_init, METRIC_WORKERS, wait_for_memory


def individual(job):
    case,method,*extra=job
    group=extra[0] if extra else 'scan'
    d=OUT/group/case_name(case)/method
    if not (d/'complete.json').exists():return None
    cache_root=EVIDENCE/'metrics' if group=='scan' else EVIDENCE/'metrics_groups'/group
    cache=cache_root/case_name(case)/(method+'.json')
    completion_hash=sha(d/'complete.json')
    if cache.exists():
        cached=json.loads(cache.read_text())
        if cached.get('completion_sha256')==completion_hash:return cached
    complete=json.loads((d/'complete.json').read_text());out=d/'pair/controlled'
    with (out/'vehicle_summary.csv').open() as f:rows=list(csv.DictReader(f))
    with (out/'global_state.csv').open() as f:global_rows=list(csv.DictReader(f))
    generated=ET.parse(demand(case)/'demand/traffic.rou.xml').getroot().findall('vehicle')
    assert {r['vehicle_id'] for r in rows}=={v.get('id') for v in generated}
    assert {r['vehicle_id']:r['vehicle_type'] for r in rows}=={v.get('id'):v.get('type') for v in generated}
    cmd=json.loads((out/'simulation_command.json').read_text())
    assert cmd[cmd.index('--collision.check-junctions')+1]=='true'
    assert cmd[cmd.index('--time-to-teleport')+1]=='-1'
    groups={}
    for g in ('ICV','HDV','All'):
        rs=[r for r in rows if g=='All' or r['vehicle_type']==g]
        groups[g]=dict(n=len(rs),completed=sum(r['completed']=='True' for r in rs),
                       unspawned=sum(not r['depart'] for r in rs),
                       throughput_vph=6*sum(60<=float(r['arrival'] or -1)<660 for r in rs))
        for m in ('waiting_time','time_loss'):
            groups[g][m+'_sum']=sum(float(r[m] or 0) for r in rs)
            groups[g][m]=groups[g][m+'_sum']/len(rs) if rs else None
    from src.evaluation.surrogate_safety import summarize_geometry_validated_ssm
    safety=summarize_geometry_validated_ssm(out/'ssm.xml',trajectory_path=out/'vehicle_trajectory.csv',
        movement_map_path=ROOT/'data/metadata/movement_map.json',
        conflict_matrix_path=ROOT/'data/metadata/junction_82_conflict_matrix.json',
        net_path=ROOT/('data/sumo/chongqing_full_signal82.net.xml' if method=='Signal-Control' else 'data/sumo/chongqing_full.net.xml'),
        vehicle_types={r['vehicle_id']:r['vehicle_type'] for r in rows},begin_time=0.,end_time=840.)
    critical=sum((e['minimum_ttc_seconds'] is not None and e['minimum_ttc_seconds']<1.5) or
                 (e['minimum_pet_seconds'] is not None and e['minimum_pet_seconds']<1.) for e in safety['encounters'])
    result={**complete,'completion_sha256':completion_hash,'groups':groups,'critical_conflicts':critical,
            'throughput_vph':groups['All']['throughput_vph'],
            'completion_pct':100*groups['All']['completed']/groups['All']['n'],
            'teleports':sum(r['teleport']=='True' for r in rows),
            'max_queue_vehicles':max(sum(int(float(r[a+'_queue_length'])) for a in 'ESWN') for r in global_rows),
            'final_network_vehicles':int(global_rows[-1]['network_vehicle_count']),
            'departure_delay_sum_s':sum(max(0,float(r['depart'])-float(r['scheduled_depart'])) for r in rows if r['depart']),
            'source_sha256':{name:sha(out/name) for name in ('vehicle_summary.csv','collisions.xml','ssm.xml','vehicle_trajectory.csv')}}
    write(cache,result);return result


def aggregate(rs):
    value={'scenarios':len(rs)}
    for g in ('ICV','HDV','All'):
        n=sum(r['groups'][g]['n'] for r in rs)
        done=sum(r['groups'][g]['completed'] for r in rs)
        value[g]=dict(n=n,completed=done,completion_pct=100*done/n if n else None,
                      unspawned=sum(r['groups'][g]['unspawned'] for r in rs))
        for m in ('waiting_time','time_loss'):
            value[g][m]=sum(r['groups'][g][m+'_sum'] for r in rs)/n if n else None
    for key in ('critical_conflicts','icv_collisions','total_collisions','hdv_control_commands','icv_control_commands','teleports'):
        value[key]=sum(r[key] for r in rs)
    value['throughput_vph']=sum(r['throughput_vph'] for r in rs)/len(rs)
    value['completion_pct']=value['All']['completion_pct']
    value['max_queue_vehicles']=max(r['max_queue_vehicles'] for r in rs)
    value['final_network_vehicles']=sum(r['final_network_vehicles'] for r in rs)
    value['terminated_early_scenarios']=sum(r['terminated_early'] for r in rs)
    return value


def dominates(ours,other,metrics):
    # Censored delay can look artificially small. Never count it as a win.
    if any(v['completion_pct']<100 or v['terminated_early_scenarios'] for v in (ours,other)):
        return False
    return all(ours[g][m]<other[g][m] for g,m in metrics)


def crossings(tables):
    metrics=[('ICV','time_loss'),('All','time_loss'),('All','waiting_time')]
    by_flow={};universals=[]
    for flow in FLOWS:
        rows=tables[str(flow)]
        wins=[];dual=[]
        for p in PENS:
            row=rows[str(p)]
            wins.append(dominates(row['Ours'],row['Signal-Control'],metrics))
            dual.append(wins[-1] and dominates(row['Ours'],row['NonCoop-Rule'],metrics))
        persistent=[p for i,p in enumerate(PENS) if all(wins[i:])]
        independent={}
        for g,m in metrics:
            winning=[dominates(rows[str(p)]['Ours'],rows[str(p)]['Signal-Control'],[(g,m)]) for p in PENS]
            independent[g+'_'+m]=next((p for i,p in enumerate(PENS) if all(winning[i:])),None)
        by_flow[str(flow)]=dict(p_star_joint=persistent[0] if persistent else None,
            first_winning_p=next((p for p,w in zip(PENS,wins) if w),None),
            signal_win_at_each_p=dict(zip(map(str,PENS),wins)),
            p_star_by_metric=independent,universal_dominance_over_both=all(dual))
        if all(dual):universals.append(flow)
    prefix=[]
    for flow in FLOWS:
        if flow not in universals:break
        prefix.append(flow)
    qcrit=prefix[-1] if prefix else None
    return dict(Q_crit_grid=qcrit,universal_dominance_flows=universals,by_flow=by_flow,
        definition='Vehicle-weighted two-seed strict means for ICV time loss, all time loss and all waiting, restricted to 100% completed, non-terminated cells; p* requires victory at every tested p at or above it. Qcrit is the upper end of the contiguous tested low-demand universal region.',
        continuous_threshold_identified=False,
        limitation='Only tested demand and penetration points are exact. No interpolation or population-wide causal claim from two seeds.')


def report(result):
    """Readable tables accompany the complete machine-readable cell results."""
    regression_status=result['regression_36_passed'] if result['regression_case_count']==36 else 'pending'
    lines=['# Stage 11 milestone 1', '',
           f"Completed runs: {len(result['scenarios'])}/324. Regression gate (zero ICV collisions, 100% completion, mean ICV loss <= 1.56 s): {regression_status}.",
           'All delay means retain the full generated population. Incomplete cells are censored and cannot establish dominance.', '']
    cross=result['crossovers']
    if cross:
        lines.extend([f"Qcrit on the tested grid: {cross['Q_crit_grid']}. Continuous thresholds are not identified.", '',
                      '| Q (veh/h) | Joint p* | ICV time loss p* | All time loss p* | All waiting p* | Universal over both baselines |',
                      '|---:|---:|---:|---:|---:|:---:|'])
        for q,v in cross['by_flow'].items():
            xs=[q,v['p_star_joint'],v['p_star_by_metric']['ICV_time_loss'],v['p_star_by_metric']['All_time_loss'],
                v['p_star_by_metric']['All_waiting_time'],v['universal_dominance_over_both']]
            lines.append('| '+' | '.join('not established' if x is None else str(x) for x in xs)+' |')
    lines.extend(['','Flow summaries pool all six penetrations. The following full table preserves individual penetration results.','',
                  '| Q | Method | ICV wait (s) | All wait (s) | ICV loss (s) | All loss (s) | Throughput (veh/h) | Completion % | Critical conflicts | ICV / total collisions |',
                  '|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|'])
    for q in FLOWS+(3000,):
        for method in METHODS:
            selected=[r for r in result['scenarios'] if r['case'][0]==q and r['method']==method]
            if not selected:continue
            v=aggregate(selected)
            lines.append(f"| {q} | {method} | {v['ICV']['waiting_time']:.3f} | {v['All']['waiting_time']:.3f} | {v['ICV']['time_loss']:.3f} | {v['All']['time_loss']:.3f} | {v['throughput_vph']:.1f} | {v['completion_pct']:.2f} | {v['critical_conflicts']} | {v['icv_collisions']} / {v['total_collisions']} |")
    concise='\n'.join(lines)
    lines.extend(['', '| Q | p | Method | ICV wait (s) | All wait (s) | ICV loss (s) | All loss (s) | Throughput (veh/h) | Completion % | Critical conflicts | ICV / total collisions |',
                  '|---:|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|'])
    for q,ps in result['tables'].items():
        for pen,ms in ps.items():
            for method,v in ms.items():
                lines.append(f"| {q} | {pen} | {method} | {v['ICV']['waiting_time']:.3f} | {v['All']['waiting_time']:.3f} | {v['ICV']['time_loss']:.3f} | {v['All']['time_loss']:.3f} | {v['throughput_vph']:.1f} | {v['completion_pct']:.2f} | {v['critical_conflicts']} | {v['icv_collisions']} / {v['total_collisions']} |")
    (EVIDENCE/'m1_summary.md').write_text('\n'.join(lines)+'\n')
    print(concise,flush=True)


def main():
    protect_worker()
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=METRIC_WORKERS);a=p.parse_args()
    if not 1<=a.workers<=METRIC_WORKERS:p.error('Stage 11 permits at most four metric workers')
    os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    jobs=[(c,m) for c in CASES+SATURATION for m in METHODS]+[(c,'Ours') for c in REGRESSION]
    wait_for_memory()
    with ProcessPoolExecutor(max_workers=a.workers,initializer=metric_worker_init) as pool:records=list(pool.map(individual,jobs))
    missing=[(c,m) for (c,m),r in zip(jobs,records) if r is None]
    rs=[r for r in records if r]
    tables={}
    for flow in FLOWS+(3000,):
        tables[str(flow)]={}
        for pen in PENS:
            tables[str(flow)][str(pen)]={}
            for method in METHODS:
                selected=[r for r in rs if r['case'][:2]==[flow,pen] and r['method']==method]
                if selected:tables[str(flow)][str(pen)][method]=aggregate(selected)
    old=[r for r in rs if r['method']=='Ours' and r['case'][0] in (800,1200,1400)]
    old_agg=aggregate(old) if old else None
    all_ours=[r for r in rs if r['method']=='Ours']
    complete=not missing
    viable=[]
    for flow in FLOWS:
        for pen in PENS:
            selected=[r for r in all_ours if r['case'][:2]==[flow,pen]]
            # Define viability independently of collision outcomes.
            if len(selected)==2 and all(r['completion_pct']==100 and not r['terminated_early'] for r in selected):
                viable.append(dict(flow=flow,penetration=pen,icv_collisions=sum(r['icv_collisions'] for r in selected),
                                   total_collisions=sum(r['total_collisions'] for r in selected)))
    result=dict(schema='stage11_m1_v1',complete=complete,missing=missing,tables=tables,
        expected_runs=len(jobs),completed_runs=len(rs),
        regression_36=old_agg,regression_case_count=len(old),
        regression_zero_icv_collisions=bool(len(old)==36 and old_agg['icv_collisions']==0),
        regression_full_completion=bool(len(old)==36 and old_agg['completion_pct']==100),
        regression_36_passed=bool(len(old)==36 and old_agg['icv_collisions']==0 and old_agg['completion_pct']==100 and old_agg['ICV']['time_loss']<=1.56),
        regression_per_case_time_loss_le_1_56=all(r['ICV']['time_loss']<=1.56 for r in old) if len(old)==36 else None,
        ours_collision_failures=[{k:r[k] for k in ('case','icv_collisions','total_collisions','completion_pct')} for r in all_ours if r['icv_collisions']],
        ours_zero_icv_collisions=bool(complete and all(r['icv_collisions']==0 for r in all_ours)),
        viable_domain_definition='Main-grid flow/penetration cells in which both seeds complete 100% of the population without early termination; collision outcomes do not determine inclusion.',
        viable_domain=viable,
        ours_zero_icv_collisions_in_viable_domain=bool(complete and viable and all(v['icv_collisions']==0 for v in viable)),
        signal_collision_failures=[{k:r[k] for k in ('case','icv_collisions','total_collisions')} for r in rs if r['method']=='Signal-Control' and r['total_collisions']],
        crossovers=crossings(tables) if complete else None,
        saturation_3000_seed42=[{k:r[k] for k in ('case','method','generated_population','completed','throughput_vph','completion_pct','max_queue_vehicles','final_network_vehicles','departure_delay_sum_s','ICV','All')} for r in rs if r['case'][0]==3000],
        definitions={'denominator':'Every generated vehicle, including unspawned and unfinished. Observed waiting/time loss are right-censored lower bounds when completion <100%; no performance claim for incomplete cells.',
                     'throughput':'Arrivals in [60,660) seconds times six.',
                     'critical_conflicts':'Geometry-validated TTC <1.5 s or PET <1 s, full [0,840) episode.',
                     'aggregation':'Vehicle-weighted means over seeds 42 and 73; safety counts summed; throughput averaged.',
                     'saturation':'3000 veh/h, seed 42, all six penetrations; saturation requires observed throughput/queue/completion evidence, never assumed from lane count.'},
        scenarios=rs)
    write(EVIDENCE/'m1_summary.json',result)
    lines=['Q,p,method,ICV_wait,All_wait,ICV_time_loss,All_time_loss,throughput_vph,completion_pct,critical_conflicts,ICV_collisions,total_collisions']
    for q,ps in tables.items():
        for pen,ms in ps.items():
            for m,v in ms.items():
                values=[q,pen,m,v['ICV']['waiting_time'],v['All']['waiting_time'],v['ICV']['time_loss'],v['All']['time_loss'],v['throughput_vph'],v['completion_pct'],v['critical_conflicts'],v['icv_collisions'],v['total_collisions']]
                lines.append(','.join(str(v) for v in values))
    (EVIDENCE/'m1_table.csv').write_text('\n'.join(lines)+'\n')
    report(result)


if __name__=='__main__':main()
