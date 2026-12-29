"""Full-cohort viable-domain metrics and conservative paired rolling rates."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse,csv,gzip,json,shutil,sys,xml.etree.ElementTree as ET
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage12_benchmark import OUT,EVIDENCE,FLOWS,sha,write,case_name,demand
from scripts.stage11_resources import protect_worker,metric_worker_init,wait_for_memory
SOTA=('NonCoop-Rule','Signal-Control','Max-Pressure','VTL-Phase','FCFS-AIM','VP-DFST','PPO','MAPPO','SAC','DreamerV3-Actor','CGC-Statutory','CWM-DAG')
ABLATIONS=('A0_CGC_Statutory','A1_Dynamic_ICV_ROW','A2_CPDAG_NoNRCE','A3_CPDAG_NRCE_DefaultOp','A4_CPDAG_NRCE_Random6','A5_CPDAG_NRCE_LLM6','A6_Full_Ours','A_NoOccWM')
ALIASES={'A0_CGC_Statutory':'CGC-Statutory','A6_Full_Ours':'CWM-DAG'}
METHODS=tuple(dict.fromkeys(SOTA+tuple(m for m in ABLATIONS if m not in ALIASES)))
REUSED=('NonCoop-Rule','Signal-Control','Max-Pressure','VTL-Phase','CWM-DAG')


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
    assert any(directory.is_relative_to(OUT/g) for g in ('m2_sota','m2_training','m2_calibration','m2_latency','m2_development'))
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
        net_path=ROOT/('data/sumo/chongqing_full_signal82.net.xml' if method in ('Signal-Control','Max-Pressure') else 'data/sumo/chongqing_full.net.xml'),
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
        controller_sha256=result['controller_sha256'],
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
    if not records.get('CWM-DAG'):
        return dict(tables={},wilcoxon={},empty=True)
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
            delta=np.array([r['groups'][group][field]-other[tuple(r['case'])]['groups'][group][field] for r in records['CWM-DAG']])
            p=float(wilcoxon(delta,alternative='two-sided',zero_method='wilcox').pvalue) if np.any(delta) else 1.
            complete_delta=np.array([r['groups'][group][field]-other[tuple(r['case'])]['groups'][group][field]
                for r in records['CWM-DAG'] if r['completion_pct']==100 and other[tuple(r['case'])]['completion_pct']==100])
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
    parser=argparse.ArgumentParser();parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--case',nargs=3,type=float);parser.add_argument('--method',choices=METHODS)
    parser.add_argument('--cache-reused',action='store_true')
    args=parser.parse_args()
    if not 1<=args.workers<=4:parser.error('At most four metric workers')
    if args.case:
        assert args.method
        individual(((int(args.case[0]),args.case[1],int(args.case[2])),args.method));return
    plan=json.loads((EVIDENCE/'m2_plan.json').read_text());cases=[tuple(c) for c in plan['evaluation']]
    selected_methods=REUSED if args.cache_reused else METHODS
    from scripts.stage12_metric_pool import MemoryGuardedPool
    with MemoryGuardedPool(max_workers=args.workers) as pool:
        results=list(pool.map(individual,[(case,method) for method in selected_methods for case in cases]))
    assert all(r is not None for r in results),'The benchmark matrix is incomplete'
    if args.cache_reused:
        print(json.dumps(dict(cached_reused_runs=len(results),master_written=False)));return
    frozen=json.loads((EVIDENCE/'frozen_before_eval.json').read_text())
    assert {r['controller_sha256'] for r in results}=={frozen['controller_sha256']}
    records={method:[r for r in results if r['method']==method] for method in METHODS}
    for alias,target in ALIASES.items():records[alias]=records[target]
    primary=summarize_records(records)
    summaries={}
    for name,registered in [('full_viable_domain',plan['evaluation']),
                            ('all_penetration_viable_domain',plan['evaluation_all_p']),
                            ('high_demand_crossover',plan['evaluation_high_demand'])]:
        selected={tuple(c) for c in registered}
        summary=summarize_records({m:[r for r in rs if tuple(r['case']) in selected] for m,rs in records.items()})
        summary.update(benchmark_cases=registered,scenario_count=len(selected))
        summaries[name]=summary
        write(EVIDENCE/(name+'_summary.json'),summary)
    calibration=json.loads((EVIDENCE/'conformal_audit_s12.json').read_text())
    latency=json.loads((EVIDENCE/'latency_s12.json').read_text())
    analysis_files=('scripts/stage12_m2_metrics.py','scripts/stage12_metrics.py','scripts/stage12_regime.py','scripts/stage12_metric_pool.py','scripts/stage12_conformal.py',
                    'scripts/stage10_metrics.py','src/evaluation/surrogate_safety.py','src/evaluation/trajectory_dynamics.py')
    transfer=dict(audit_cases=[r['case'] for r in calibration['scenarios']],
        icv_collisions=sum(r['episode_outcomes']['CWM-DAG']['icv_collisions'] for r in calibration['scenarios']),
        incomplete_cases=[r['case'] for r in calibration['scenarios'] if
            r['episode_outcomes']['CWM-DAG']['completed']<r['episode_outcomes']['CWM-DAG']['generated_population']],
        scope='Observed disjoint audit cases only; no all-seed safety guarantee is inferred.')
    from src.evaluation.trajectory_dynamics import EMERGENCY_DECELERATION_THRESHOLD_MPS2,EMERGENCY_DECELERATION_MEASUREMENT_TOLERANCE_MPS2
    tables=primary['tables']
    training={m:[{k:r[k] for k in ('episode','reward','decision_steps','updates')}
                 for r in [json.loads((EVIDENCE/'rl_training'/m/f'episode_{i:02d}.json').read_text()) for i in range(1,25)]]
              for m in ('PPO','MAPPO','SAC')}
    searches=[json.loads((EVIDENCE/name).read_text()) for name in
              ('operator_search_results.json','operator_evolution_results.json','operator_pressure_results.json') if (EVIDENCE/name).exists()]
    from dataclasses import asdict
    from inspect import signature
    from src.control.conflict_gap_controller import ConflictGapConfig
    from src.control.compatible_platoon import promote
    from scripts.stage12_config import calibrated_gap_config
    effective=asdict(ConflictGapConfig.from_mapping(calibrated_gap_config('CWM-DAG')))
    protocol=dict(demand_grid=list(FLOWS),penetrations=[.1,.2,.4,.6,.8,1.],evaluation_seeds=[42,73],
        nominal_coverage=dict(occupancy=1-effective['occupancy_enter_quantile'],ncf=1-effective['ncf_quantile']),
        compatible_burst_defaults={name:signature(promote).parameters[name].default for name in ('max_size','queue_threshold','overdue_s')},
        selected_full_model=json.loads((EVIDENCE/'full_model_config.json').read_text()))
    block1=json.loads((EVIDENCE/'m1_summary.json').read_text())
    domain_safe=all(r['icv_collisions']==0 for r in records['CWM-DAG'])
    result=dict(schema='stage12_master_v1',complete=True,missing=[],training=training,operator_search=searches,protocol=protocol,
        runtime_revision=json.loads((EVIDENCE/'guard_authority_revision.json').read_text()) if (EVIDENCE/'guard_authority_revision.json').exists() else None,
        revision_development=json.loads((EVIDENCE/'guard_authority_development_gate.json').read_text()) if (EVIDENCE/'guard_authority_development_gate.json').exists() else None,
        calibration_fit=json.loads((EVIDENCE/'recalibration_fit.json').read_text()),
        analysis_source_sha256={name:sha(ROOT/name) for name in analysis_files},
        frozen_before_eval_sha256=sha(EVIDENCE/'frozen_before_eval.json'),
        controller_sha256=frozen['controller_sha256'],benchmark_cases=cases,
        method_groups=dict(sota=SOTA,ablation=ABLATIONS),aliases=ALIASES,
        display_labels={'A0_CGC_Statutory':'A0','A1_Dynamic_ICV_ROW':'A1','A2_CPDAG_NoNRCE':'A2',
            'A3_CPDAG_NRCE_DefaultOp':'A3','A4_CPDAG_NRCE_Random6':'A4','A5_CPDAG_NRCE_LLM6':'A5',
            'A6_Full_Ours':'A6 CWM-DAG','A_NoOccWM':'NoOcc'},
        tables=tables,scenarios=records,wilcoxon=primary['wilcoxon'],domain_plan=plan,
        domain_summaries=summaries,regime=json.loads((EVIDENCE/'m1_regime_summary.json').read_text()),
        block1=block1,
        ablation={m:tables[m] for m in ABLATIONS},
        externality={m:{q:t['HDV'] for q,t in rows.items()} for m,rows in tables.items()},
        ssm={m:{k:sum(r[k] for r in rs) for k in ('critical_ttc','critical_pet','critical_drac','critical_any3','icv_collisions','collisions')}
             for m,rs in records.items()},
        ours_zero_icv_collisions=domain_safe and block1['ours_zero_icv_collisions'] and transfer['icv_collisions']==0,
        viable_domain_ours_zero_icv_collisions=domain_safe,
        ours_zero_icv_collisions_scope='Full 144-scenario operational grid, viable-domain benchmark and disjoint audit; observed cases only.',
        domain_transfer_audit=transfer,latency=latency,conformal_audit=calibration,
        definitions=dict(efficiency='Full generated population; unfinished observed delays are right-censored lower bounds.',
            rolling='Both path-matched swept-zone passages clear with sampled minimum speed at least 3 m/s. The offline native geometric opportunity denominator is identical for every method.',
            ssm='Geometry-validated TTC <1.5 s, PET <1 s and DRAC >3 m/s2; union counts avoid double-counting indicators.',
            harsh_brakes=dict(event='Entry into an emergency-deceleration episode, not a per-tick count.',
                nominal_threshold_mps2=EMERGENCY_DECELERATION_THRESHOLD_MPS2,
                measurement_tolerance_mps2=EMERGENCY_DECELERATION_MEASUREMENT_TOLERANCE_MPS2),
            statistics='Scenario-paired two-sided Wilcoxon, with Holm correction across eleven SOTA comparisons per outcome. Two shared route seeds and selection of the viable domain on those same seeds limit inference; these are descriptive conditional comparisons. Censored pairs are reported explicitly with complete-pair sensitivity results.'))
    write(EVIDENCE/'trc_stage12_master_results.json',result)


if __name__=='__main__':main()
