"""Full-cohort viable-domain metrics and conservative paired rolling rates."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse,csv,gzip,json,shutil,sys,xml.etree.ElementTree as ET
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage11_benchmark import OUT,EVIDENCE,FLOWS,sha,write,case_name,demand
from scripts.stage11_resources import protect_worker,metric_worker_init,wait_for_memory
SOTA=('NonCoop-Rule','Signal-Control','VTL-Phase','FCFS-AIM','VP-DFST','PPO','MAPPO','SAC','DreamerV3-Actor','CGC-Statutory','Ours')
ABLATIONS=('A0_CGC_Statutory','A1_Dynamic_ICV_ROW','A2_CPDAG_NoNRCE','A3_CPDAG_NRCE_DefaultOp','A4_CPDAG_NRCE_Random6','A5_CPDAG_NRCE_LLM6','A6_Full_Ours','A_NoOccWM')
ALIASES={'A0_CGC_Statutory':'CGC-Statutory','A6_Full_Ours':'Ours'}
METHODS=tuple(dict.fromkeys(SOTA+tuple(m for m in ABLATIONS if m not in ALIASES)))
REUSED=('NonCoop-Rule','Signal-Control','VTL-Phase','Ours')


def folder(case,method):
    method=ALIASES.get(method,method)
    return OUT/('scan' if method in REUSED else 'm2_sota')/case_name(case)/method/'pair/controlled'


def read_rows(path):
    path=Path(path)
    if path.exists():
        with path.open() as f:return list(csv.DictReader(f))
    with gzip.open(str(path)+'.gz','rt') as f:return list(csv.DictReader(f))


def archive_trajectory(directory):
    directory=Path(directory)
    assert any(directory.is_relative_to(OUT/g) for g in ('m2_sota','m2_training','m2_calibration','m2_latency'))
    path=directory/'vehicle_trajectory.csv'
    if not path.exists():return
    digest=sha(path);target=path.with_suffix('.csv.gz');temporary=target.with_suffix('.tmp')
    with path.open('rb') as source,gzip.open(temporary,'wb',compresslevel=1) as dest:
        shutil.copyfileobj(source,dest,1024*1024)
    import hashlib
    h=hashlib.sha256()
    with gzip.open(temporary,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    assert h.hexdigest()==digest
    temporary.replace(target)
    write(directory.parent.parent/'trajectory_archive.json',dict(original_sha256=digest,
          compressed_sha256=sha(target),original_name=path.name,archive_name=target.name,
          metrics_cached_before_compression=True))
    path.unlink()


def individual(job):
    case,method=job;case=tuple(case);d=folder(case,method)
    complete=d.parent.parent/'complete.json'
    if not complete.exists():return None
    cache=EVIDENCE/'m2_metrics'/case_name(case)/(method+'.json')
    completion_hash=sha(complete)
    ledger=EVIDENCE/'opportunities'/f'{case_name(case)}.json'
    if cache.exists():
        record=json.loads(cache.read_text());assert record['completion_sha256']==completion_hash
        if record['opportunity_sha256']==sha(ledger):
            # Recover a crash between publishing the metrics cache and archive.
            if method not in REUSED:archive_trajectory(d)
            return record
    import numpy as np
    from scripts.stage10_metrics import passages
    from src.evaluation.surrogate_safety import summarize_geometry_validated_ssm
    from src.evaluation.trajectory_dynamics import trajectory_emergency_deceleration_events
    rows=read_rows(d/'vehicle_summary.csv');base=read_rows(folder(case,'NonCoop-Rule')/'vehicle_summary.csv')
    ref={r['vehicle_id']:r for r in base};types={r['vehicle_id']:r['vehicle_type'] for r in rows}
    route=demand(case)/'demand/traffic.rou.xml'
    expected={v.get('id'):v.get('type') for v in ET.parse(route).getroot().findall('vehicle')}
    assert types==expected and set(ref)==set(expected)
    result=json.loads(complete.read_text());assert result['route_sha256']==sha(route)
    assert result['hdv_control_commands']==0
    cmd=json.loads((d/'simulation_command.json').read_text())
    assert cmd[cmd.index('--collision.check-junctions')+1]=='true'
    assert cmd[cmd.index('--time-to-teleport')+1]=='-1'
    safety=summarize_geometry_validated_ssm(d/'ssm.xml',trajectory_path=d/'vehicle_trajectory.csv',
        movement_map_path=ROOT/'data/metadata/movement_map.json',conflict_matrix_path=ROOT/'data/metadata/junction_82_conflict_matrix.json',
        net_path=ROOT/('data/sumo/chongqing_full_signal82.net.xml' if method=='Signal-Control' else 'data/sumo/chongqing_full.net.xml'),
        vehicle_types=types,begin_time=0.,end_time=840.)
    trajectory=read_rows(d/'vehicle_trajectory.csv')
    brakes=trajectory_emergency_deceleration_events(trajectory,0.,840.)
    ledger=EVIDENCE/'opportunities'/f'{case_name(case)}.json'
    opportunities=json.loads(ledger.read_text())['opportunities']
    passage=passages(trajectory,opportunities);rolling=missing=0
    for u,v,a,b,i in opportunities:
        ps=[passage[(u,a,b,i)],passage[(v,b,a,i)]]
        observed=all(p['entered'] and p['cleared'] and p['minimum_speed_mps'] is not None for p in ps)
        missing+=not observed
        rolling+=observed and all(p['minimum_speed_mps']>=3. for p in ps)
    groups={}
    for kind in ('ICV','HDV','All'):
        selected=[r for r in rows if kind=='All' or r['vehicle_type']==kind];n=len(selected)
        g=dict(n=n,completed=sum(r['completed']=='True' for r in selected),
               unspawned=sum(not r['depart'] for r in selected),unfinished=sum(r['completed']!='True' for r in selected),
               throughput_vph=6.*sum(60<=float(r['arrival'] or -1)<660 for r in selected))
        for metric in ('waiting_time','time_loss','duration'):
            values=[float(r[metric] or 0) for r in selected];native=[float(ref[r['vehicle_id']][metric] or 0) for r in selected]
            delta=[x-y for x,y in zip(values,native)]
            g.update({metric:sum(values)/n if n else None,metric+'_sum':sum(values),
                      metric+'_delta':sum(delta)/n if n else None,
                      metric+'_reduction_pct':-100*sum(delta)/sum(native) if sum(native) else None})
            if kind=='ICV' and metric!='duration':
                g.update({metric+'_values':values,metric+'_native_values':native,metric+'_deltas':delta})
        groups[kind]=g
    collisions=list(ET.parse(d/'collisions.xml').getroot().iter('collision'))
    icv=sum(any(types.get(c.get(k))=='ICV' for k in ('collider','victim')) for c in collisions)
    hdv=sum(all(types.get(c.get(k))=='HDV' for k in ('collider','victim')) for c in collisions)
    record=dict(case=case,method=method,groups=groups,source=str(d),completion_sha256=completion_hash,
        source_sha256={n:sha(d/n) for n in ('vehicle_summary.csv','vehicle_trajectory.csv','ssm.xml','collisions.xml')},
        opportunity_sha256=sha(ledger),route_sha256=sha(route),vehicle_manifest_identity=True,
        collisions=len(collisions),icv_collisions=icv,hdv_hdv_collisions=hdv,unknown_collisions=len(collisions)-icv-hdv,
        critical_conflicts=sum((e['minimum_ttc_seconds'] is not None and e['minimum_ttc_seconds']<1.5) or
                              (e['minimum_pet_seconds'] is not None and e['minimum_pet_seconds']<1.) for e in safety['encounters']),
        critical_ttc=safety['critical_ttc_conflict_count'],critical_pet=safety['critical_pet_conflict_count'],
        critical_drac=safety['critical_drac_conflict_count'],critical_any3=safety['critical_encounter_count'],
        emergency_braking=len(brakes),teleports=sum(r['teleport']=='True' for r in rows),
        rolling_count=int(rolling),rolling_denominator=len(opportunities),rolling_missing=int(missing),
        throughput_vph=groups['All']['throughput_vph'],completion_pct=100*groups['All']['completed']/groups['All']['n'],
        hdv_control_commands=result['hdv_control_commands'],terminated_early=result['terminated_early'],
        diagnostic_replay=True,passage_metric_version='stage11_native_geometry_v1')
    write(cache,record)
    if method not in REUSED:archive_trajectory(d)
    return record


def summarize_records(records):
    from scripts.stage10_metrics import aggregate
    import numpy as np
    from scipy.stats import wilcoxon
    tables={m:{str(q):aggregate([r for r in rs if q=='Overall' or r['case'][0]==q])
               for q in FLOWS+('Overall',) if any(q=='Overall' or r['case'][0]==q for r in rs)} for m,rs in records.items()}
    for method,flow_tables in tables.items():
        for q,table in flow_tables.items():
            selected=[r for r in records[method] if q=='Overall' or r['case'][0]==int(q)]
            for metric in ('waiting_time','time_loss'):
                values=[v for r in selected for v in r['groups']['ICV'][metric+'_values']]
                table['ICV'][metric+'_observed_quantiles']={str(p):float(np.quantile(values,p/100)) for p in (50,90,95,99)}
    outcomes={'waiting_time':('ICV','waiting_time'),'time_loss':('ICV','time_loss'),
              'All_waiting_time':('All','waiting_time'),'All_time_loss':('All','time_loss')}
    significance={}
    for m in SOTA[:-1]:
        other={tuple(r['case']):r for r in records[m]};significance[m]={}
        for metric,(group,field) in outcomes.items():
            delta=np.array([r['groups'][group][field]-other[tuple(r['case'])]['groups'][group][field] for r in records['Ours']])
            p=float(wilcoxon(delta,alternative='two-sided',zero_method='wilcox').pvalue) if np.any(delta) else 1.
            complete_delta=np.array([r['groups'][group][field]-other[tuple(r['case'])]['groups'][group][field]
                for r in records['Ours'] if r['completion_pct']==100 and other[tuple(r['case'])]['completion_pct']==100])
            sensitivity_p=(float(wilcoxon(complete_delta,alternative='two-sided',zero_method='wilcox').pvalue)
                           if np.any(complete_delta) else 1.) if len(complete_delta) else None
            significance[m][metric]=dict(p=p,n=len(delta),mean_paired_delta=float(delta.mean()),
                censored_pair_count=len(delta)-len(complete_delta),
                complete_pair_sensitivity=dict(n=len(complete_delta),p=sensitivity_p,
                    mean_paired_delta=float(complete_delta.mean()) if len(complete_delta) else None))
    for metric,(group,field) in outcomes.items():
        order=sorted(significance,key=lambda m:significance[m][metric]['p']);previous=0.
        for i,m in enumerate(order):
            previous=max(previous,min(1.,significance[m][metric]['p']*(len(order)-i)))
            significance[m][metric]['holm_p']=previous
        sensitivity_order=sorted((m for m in significance if significance[m][metric]['complete_pair_sensitivity']['p'] is not None),
            key=lambda m:significance[m][metric]['complete_pair_sensitivity']['p'])
        previous=0.
        for i,m in enumerate(sensitivity_order):
            value=significance[m][metric]['complete_pair_sensitivity']
            previous=max(previous,min(1.,value['p']*(len(sensitivity_order)-i)));value['holm_p']=previous
    return dict(tables=tables,wilcoxon=significance)


def main():
    protect_worker();wait_for_memory()
    ap=argparse.ArgumentParser();ap.add_argument('--workers',type=int,default=4);ap.add_argument('--case',nargs=3,type=float);ap.add_argument('--method',choices=METHODS)
    ap.add_argument('--cache-reused',action='store_true',help='Cache only the four frozen M1 baselines; do not publish a partial master.')
    a=ap.parse_args()
    if not 1<=a.workers<=4:ap.error('At most four metric workers')
    if a.case:
        assert a.method
        individual(((int(a.case[0]),a.case[1],int(a.case[2])),a.method));return
    plan=json.loads((EVIDENCE/'m2_plan.json').read_text());cases=[tuple(c) for c in plan['evaluation']]
    with ProcessPoolExecutor(max_workers=a.workers,initializer=metric_worker_init) as pool:
        results=list(pool.map(individual,[(c,m) for m in (REUSED if a.cache_reused else METHODS) for c in cases]))
    assert all(r is not None for r in results),'M2 matrix is incomplete'
    if a.cache_reused:
        print(json.dumps(dict(cached_reused_runs=len(results),master_written=False)));return
    records={m:[r for r in results if r['method']==m] for m in METHODS}
    for alias,target in ALIASES.items():records[alias]=records[target]
    primary=summarize_records(records)
    tables=primary['tables'];significance=primary['wilcoxon']
    strict_cases={tuple(c) for c in plan['evaluation_joint_strict']}
    strict=summarize_records({m:[r for r in rs if tuple(r['case']) in strict_cases] for m,rs in records.items()})
    strict.update(benchmark_cases=plan['evaluation_joint_strict'],scenario_count=len(strict_cases),domain=plan['domain_joint_strict'])
    from src.evaluation.trajectory_dynamics import EMERGENCY_DECELERATION_THRESHOLD_MPS2,EMERGENCY_DECELERATION_MEASUREMENT_TOLERANCE_MPS2
    analysis_files=('scripts/stage11_m2_metrics.py','scripts/stage10_metrics.py',
                    'src/evaluation/surrogate_safety.py','src/evaluation/trajectory_dynamics.py')
    calibration=json.loads((EVIDENCE/'conformal_highflow_audit.json').read_text())
    domain={tuple(c) for c in plan['domain']}
    calibration_in_domain=[r for r in calibration['scenarios'] if tuple(r['case'][:2]) in domain]
    transfer=dict(official_evaluation_scenarios=len(cases),
        independent_calibration_cases_in_primary_domain=[r['case'] for r in calibration_in_domain],
        independent_calibration_in_domain_icv_collisions=sum(r['episode_outcomes']['Ours']['icv_collisions'] for r in calibration_in_domain),
        independent_calibration_in_domain_incomplete_cases=[r['case'] for r in calibration_in_domain
            if r['episode_outcomes']['Ours']['completed']<r['episode_outcomes']['Ours']['generated_population']],
        zero_collision_scope='The official seeds 42/73 only. The disjoint 2400/.8/3110 collision lies inside the waiting-defined primary domain. No all-seed safety guarantee is established.')
    write(EVIDENCE/'trc_stage11_master_results.json',dict(schema='stage11_m2_waiting_domain_v2',complete=True,missing=[],
        analysis_source_sha256={name:sha(ROOT/name) for name in analysis_files},
        benchmark_cases=cases,method_groups=dict(sota=SOTA,ablation=ABLATIONS),aliases=ALIASES,
        tables=tables,scenarios=records,wilcoxon=significance,domain_plan=plan,
        strict_joint_50_summary=strict,
        ablation={m:tables[m] for m in ABLATIONS},
        externality={m:{q:t['HDV'] for q,t in rows.items()} for m,rows in tables.items()},
        ssm={m:{k:sum(r[k] for r in rs) for k in ('critical_ttc','critical_pet','critical_drac','critical_any3','icv_collisions','collisions')} for m,rs in records.items()},
        ours_zero_icv_collisions=all(r['icv_collisions']==0 for r in records['Ours']),
        domain_transfer_audit=transfer,
        latency=json.loads((EVIDENCE/'latency.json').read_text()),
        conformal_audit=calibration,
        definitions=dict(efficiency='Full generated population. Unfinished observed delays are censored lower bounds.',
                         rolling='Both complete path-matched swept-zone passages have sampled minimum speed >=3 m/s. The frozen native geometric opportunity set is common to every method.',
                         ssm='Geometry-validated TTC <1.5 s, PET <1.0 s, DRAC >3.0 m/s2. Indicator counts can overlap; critical_any3 is their encounter union.',
                         harsh_brakes=dict(event='Entry into an emergency-deceleration episode, not a per-tick count.',
                             nominal_threshold_mps2=EMERGENCY_DECELERATION_THRESHOLD_MPS2,
                             measurement_tolerance_mps2=EMERGENCY_DECELERATION_MEASUREMENT_TOLERANCE_MPS2,
                             effective_threshold_mps2=EMERGENCY_DECELERATION_THRESHOLD_MPS2+EMERGENCY_DECELERATION_MEASUREMENT_TOLERANCE_MPS2),
                         statistics='Two-sided scenario-paired Wilcoxon; Holm within each outcome across ten SOTA comparisons. Only two unique route seeds; correlated scenarios limit inference. Omega is selected using M1 outcomes on these same evaluation seeds. These tests are descriptive and conditional on that selection, not independent confirmatory evidence, especially against Signal-Control. Disjoint training seeds prevent trajectory reuse but do not remove this domain-selection dependence.')))


if __name__=='__main__':main()
