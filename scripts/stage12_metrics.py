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
from scripts.stage12_benchmark import OUT,EVIDENCE,CASES,REGRESSION,SATURATION,METHODS,FLOWS,PENS,case_name,sha,write,demand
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
        net_path=ROOT/('data/sumo/chongqing_full_signal82.net.xml' if method in ('Signal-Control','Max-Pressure') else 'data/sumo/chongqing_full.net.xml'),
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



BLOCK1_METHODS=('NonCoop-Rule','Signal-Control','Max-Pressure','VTL-Phase','CWM-DAG')


def main():
    protect_worker();wait_for_memory()
    parser=argparse.ArgumentParser();parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    if not 1<=args.workers<=4:parser.error('At most four metric workers')
    jobs=[(case,method) for case in CASES for method in BLOCK1_METHODS]
    os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    from scripts.stage12_metric_pool import MemoryGuardedPool
    with MemoryGuardedPool(max_workers=args.workers) as pool:
        records=list(pool.map(individual,jobs))
    missing=[job for job,result in zip(jobs,records) if result is None]
    rows=[r for r in records if r is not None]
    from scripts.stage12_regime import summarize
    regime=summarize(rows)
    write(EVIDENCE/'m1_regime_summary.json',regime)
    tables={str(q):{str(p):{method:aggregate(selected)
        for method in BLOCK1_METHODS
        if (selected:=[r for r in rows if r['case'][:2]==[q,p] and r['method']==method])}
        for p in PENS} for q in FLOWS}
    own=[r for r in rows if r['method']=='CWM-DAG']
    report=dict(schema='stage12_m1_v1',complete=not missing,expected_runs=len(jobs),
        completed_runs=len(rows),missing=missing,tables=tables,scenarios=rows,regime=regime,
        ours_zero_icv_collisions=len(own)==144 and all(r['icv_collisions']==0 for r in own),
        ours_full_completion=len(own)==144 and all(r['completed']==r['generated_population'] for r in own),
        definitions=dict(denominator='Every generated vehicle, including unfinished and unspawned vehicles.',
            incomplete_delays='Right-censored observed lower bounds; never eligible for dominance.',
            aggregation='Vehicle-weighted cell means across the two frozen evaluation seeds.',
            thresholds='Exact on the tested 200 veh/h grid only; compare all three primary baselines.'))
    write(EVIDENCE/'m1_summary.json',report)
    lines=['# Stage 12 运行区间','',f"完成 {len(rows)}/{len(jobs)} 次正式试验。",'',
        '所有指标保留完整生成车辆分母。未完成场景不能建立优势。','']
    if regime['complete']:
        lines += [f"全渗透率共同优势区间上界 Qcrit = {regime['Q_crit']} veh/h。",'',
            '| Q (veh/h) | 等待时间阈值 p* | 联合阈值 p* |','|---:|---:|---:|']
        for q in FLOWS:
            lines.append(f"| {q} | {regime['p_W_star'][str(q)]} | {regime['p_joint_star'][str(q)]} |")
    else:lines.append('正式矩阵尚未齐全，不报告区间阈值。')
    (EVIDENCE/'m1_regime_summary.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(complete=report['complete'],completed_runs=len(rows),Q_crit=regime['Q_crit'])))


if __name__=='__main__':main()
