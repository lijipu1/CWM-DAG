"""Complete-case registration checks and seed-level statistics, never vehicle pseudo-replication."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage13_common import *
from scripts.stage13_protocol import DEV_GRID,VARIANTS,SOTA,REP_METHODS
import math,csv,statistics

FIELDS={'mean_waiting_s':('All','mean_waiting_s'),'mean_time_loss_s':('All','mean_time_loss_s'),
    'icv_mean_waiting_s':('ICV','mean_waiting_s'),'icv_p95_s':('ICV','p95_waiting_s'),'icv_p99_s':('ICV','p99_waiting_s'),
    'icv_p95_time_loss_s':('ICV','p95_time_loss_s'),'icv_p99_time_loss_s':('ICV','p99_time_loss_s'),
    'mean_abs_jerk_mps3':('All','mean_abs_jerk_mps3'),
    'icv_mean_abs_jerk_mps3':('ICV','mean_abs_jerk_mps3'),'hdv_mean_abs_jerk_mps3':('HDV','mean_abs_jerk_mps3'),
    'rolling_interweaving_rate_pct':('rolling_interweaving','rate_pct'),
    **{k:(k,) for k in ('hourly_throughput_vph','completion_rate_pct','any3_conflicts','harsh_brakes_lt_3_0',
        'emergency_brakes_le_4_4','icv_collisions','hdv_only_collisions','total_collisions','mean_fuel_ml_per_vehicle','fuel_l_per_100km',
        'left_turn_mean_waiting_s','minor_approach_mean_waiting_s','shield_fallback_rate_pct')}}

def value(row,path):
    for part in path:
        if not isinstance(row,dict) or part not in row:return None
        row=row[part]
    return row

def stats(values):
    from scipy.stats import t
    values=[float(v) for v in values if v is not None]
    assert all(math.isfinite(v) for v in values)
    if not values:return dict(n=0,mean=None,std=None,ci95=None)
    n=len(values);mean=statistics.mean(values);std=statistics.stdev(values) if n>1 else None
    half=float(t.ppf(.975,n-1))*std/math.sqrt(n) if n>1 else None
    return dict(n=n,mean=mean,std=std,ci95=[mean-half,mean+half] if half is not None else None,values=values)

def load_jobs(jobs,require=True):
    rows=[];missing=[]
    for job in jobs:
        d=OUT/job['group']/case_name(job['case'])/job['method']
        if not (d/'complete.json').exists() or not (d/'metrics.json').exists():missing.append(job);continue
        complete=json.loads((d/'complete.json').read_text());assert sha(d/'metrics.json')==complete['metrics_sha256']
        row=json.loads((d/'metrics.json').read_text());assert row['physical_audit']['hdv_commands_zero']
        if job['group']=='canonical':
            required=('vehicle_outcomes_exact','total_collisions_exact','icv_collisions_exact','any3_exact')
            row['canonical_required_equivalence']=all(row['stage12_equivalence'][k] for k in required)
            assert row['canonical_required_equivalence']
        row['hdv_only_collisions']=row['total_collisions']-row['icv_collisions']
        assert row['hdv_only_collisions']>=0
        from scripts.stage13_measurements import read_rows
        import numpy as np
        source=ROOT/complete['reused_from'] if complete.get('reused_from') else d
        vehicle_rows=read_rows(source/'pair/controlled/vehicle_summary.csv')
        for kind in ('All','ICV','HDV'):
            values=[float(r['time_loss'] or 0) for r in vehicle_rows if kind=='All' or r['vehicle_type']==kind]
            row[kind].update(p95_time_loss_s=float(np.quantile(values,.95)) if values else None,
                p99_time_loss_s=float(np.quantile(values,.99)) if values else None)
        row['tail_definition']='ICV P95/P99 refer to waiting time unless explicitly named time_loss; both are retained.'
        if (source/'transfer_protocol.json').exists():row['topology_transfer']=json.loads((source/'transfer_protocol.json').read_text())
        if job['group'] in ('representative','ablation'):
            derived=EVIDENCE/'rolling_interweaving.json'
            if derived.exists():row['rolling_interweaving']=json.loads(derived.read_text())['episodes'][job['id']]
        assert row['physical_audit']['full_generated_denominator'] and row['physical_audit']['time_to_teleport']==-1
        assert row['physical_audit']['collision_check_junctions']
        row['metrics_path']=str((d/'metrics.json').relative_to(ROOT));row['metrics_sha256']=complete['metrics_sha256']
        rows.append(row)
    if require and missing:raise RuntimeError(f'{len(missing)} registered episodes missing')
    return rows,missing

def summarize(rows):
    methods={}
    for method in dict.fromkeys(r['method'] for r in rows):
        selected=[r for r in rows if r['method']==method];by_regime={};by_seed={}
        for r in selected:
            key=tuple(r['case'][:2]);condition=r['group'];by_regime.setdefault((condition,*key),[]).append(r)
            by_seed.setdefault(r['case'][2],[]).append(r)
        per_regime=[]
        for regime,records in by_regime.items():
            assert len({r['case'][2] for r in records})==len(records)
            per_regime.append(dict(condition=regime[0],flow=regime[1],penetration=regime[2],seeds=[r['case'][2] for r in records],
                metrics={k:stats(value(r,path) for r in records) for k,path in FIELDS.items()}))
        seed_stats={k:stats(statistics.mean(values) for records in by_seed.values()
            if (values:=[value(r,path) for r in records if value(r,path) is not None])) for k,path in FIELDS.items()}
        n=sum(r['generated_population'] for r in selected);jerk_n=sum(r['All']['jerk_samples'] for r in selected)
        mass=sum(r.get('total_fuel_mg',0) for r in selected);distance=sum(r.get('total_distance_m',0) for r in selected)
        methods[method]=dict(episodes=len(selected),seeds=sorted(by_seed),generated_population=n,
            completed=sum(r['completed'] for r in selected),incomplete_episodes=sum(r['completed']<r['generated_population'] for r in selected),
            sum_counts={k:sum(r[k] for r in selected) for k in ('icv_collisions','hdv_only_collisions','total_collisions','any3_conflicts','harsh_brakes_lt_3_0','emergency_brakes_le_4_4')},
            any3_per_1000_generated_vehicles=1000*sum(r['any3_conflicts'] for r in selected)/n,
            pooled_all_waiting_s=sum(r['All']['mean_waiting_s']*r['generated_population'] for r in selected)/n,
            pooled_all_time_loss_s=sum(r['All']['mean_time_loss_s']*r['generated_population'] for r in selected)/n,
            pooled_mean_abs_jerk_mps3=sum(r['All']['jerk_sum'] for r in selected)/jerk_n if jerk_n else None,
            smoothness_by_vehicle_type={kind:dict(jerk_samples=sum(r[kind]['jerk_samples'] for r in selected),
                mean_abs_jerk_mps3=sum(r[kind]['jerk_sum'] for r in selected)/count if (count:=sum(r[kind]['jerk_samples'] for r in selected)) else None)
                for kind in ('All','ICV','HDV')},
            pooled_mean_fuel_ml_per_vehicle=mass/740/n,pooled_fuel_l_per_100km=100*mass/740000/(distance/1000) if distance else None,
            seed_level_equal_regime_means=seed_stats,per_regime=per_regime,
            exact_crn={k:sum(r['exact_crn'][k] for r in selected) for k in selected[0]['exact_crn']})
        telemetry=methods[method]['exact_crn'];denominator=telemetry['wm_ranked_clusters']
        methods[method]['exact_crn_rates']={label:100*telemetry[key]/denominator if denominator else None
            for label,key in [('wm_changed_choice_rate_pct','wm_changed_choice_count'),
                ('wm_veto_rate_pct','wm_vetoed_count'),('wm_rerank_rate_pct','wm_reranked_count')]}
        methods[method]['exact_crn_rate_definition']='Observed event count divided by wm_ranked_clusters, multiplied by 100. Undefined when no clusters were ranked.'
    return methods

def paired(rows,reference):
    from scipy.stats import wilcoxon
    methods=sorted({r['method'] for r in rows}-{reference});ref={(r['group'],*r['case']):r for r in rows if r['method']==reference}
    comparisons={}
    for method in methods:
        candidates=[r for r in rows if r['method']==method and (r['group'],*r['case']) in ref]
        outcomes={}
        for name,path in FIELDS.items():
            seed_deltas={}
            for r in candidates:
                a=value(r,path);b=value(ref[(r['group'],*r['case'])],path)
                if a is not None and b is not None:seed_deltas.setdefault(r['case'][2],[]).append(a-b)
            delta=[statistics.mean(v) for v in seed_deltas.values()]
            if not delta:continue
            p=float(wilcoxon(delta,alternative='two-sided',zero_method='wilcox').pvalue) if any(delta) else 1.
            outcomes[name]=dict(reference=reference,delta_direction='method minus reference',
                seed_paired_difference=stats(delta),paired_seed_count=len(delta),two_sided_wilcoxon_p=p)
        comparisons[method]=outcomes
    for name in FIELDS:
        ordered=sorted((m for m in methods if name in comparisons[m]),key=lambda m:comparisons[m][name]['two_sided_wilcoxon_p']);previous=0.
        for i,m in enumerate(ordered):
            previous=max(previous,min(1.,comparisons[m][name]['two_sided_wilcoxon_p']*(len(ordered)-i)))
            comparisons[m][name]['holm_p']=previous
    return comparisons

def select_dev():
    plan=json.loads((EVIDENCE/'protocol.json').read_text());jobs=plan['jobs']
    reference,_=load_jobs([j for j in jobs if j['group']=='dev_reference'])
    ref={tuple(r['case']):r for r in reference};candidates=[]
    required=('mean_waiting_s','mean_time_loss_s','icv_p99_s','any3_conflicts','harsh_brakes_lt_3_0','mean_abs_jerk_mps3')
    for i,cfg in enumerate(DEV_GRID):
        rows,_=load_jobs([j for j in jobs if j['group']==f'dev_{i}'])
        delta={k:statistics.mean(value(r,FIELDS[k])-value(ref[tuple(r['case'])],FIELDS[k]) for r in rows) for k in required}
        changes=sum(r['exact_crn']['wm_changed_choice_count'] for r in rows)
        safety=all(r['icv_collisions']==0 and r['completed']==r['generated_population'] for r in rows)
        # Tiny tolerance accommodates arithmetic summation only, not rounded outcomes.
        eligible=safety and changes>0 and all(v<=1e-10 for v in delta.values())
        candidates.append(dict(index=i,configuration=cfg,eligible=eligible,zero_icv_collision_and_full_completion=safety,
            changed_choices=changes,paired_mean_deltas=delta,episode_metrics=[dict(path=r['metrics_path'],sha256=r['metrics_sha256']) for r in rows]))
    eligible=[c for c in candidates if c['eligible']]
    best=min(eligible,key=lambda c:(c['paired_mean_deltas']['mean_time_loss_s'],c['paired_mean_deltas']['icv_p99_s'],c['index'])) if eligible else None
    selected=best['configuration'] if best else plan['no_eligible_dev_candidate_policy']['configuration']
    result=dict(complete=True,eligible=bool(best),selected_index=best['index'] if best else None,configuration=selected,
        selected_non_degenerate=bool(best),fallback_to_frozen_incumbent=best is None,dev_seeds=[2201,2202],
        protocol_sha256=sha(EVIDENCE/'protocol.json'),candidates=candidates,
        reference_metrics=[dict(path=r['metrics_path'],sha256=r['metrics_sha256']) for r in reference],
        test_results_used_for_selection=False,hard_physical_certificates_changed=False)
    write(EVIDENCE/'exact_crn_dev_selection.json',result);return result

def publish(name,jobs,reference=None):
    rows,missing=load_jobs(jobs)
    result=dict(complete=True,expected_episodes=len(jobs),observed_episodes=len(rows),missing=missing,
        methods=summarize(rows),statistics='Sample std and Student-t CI across route seeds. Overall values first average regimes within seed. No vehicle-level pseudo-replication.',
        censored_outcomes='All generated vehicles retained. Unfinished cumulative delay and fuel are observed lower bounds. Fuel per distance is an observed ratio, not a lower bound on completed-trip fuel intensity.',
        safety_exposure_note='Safety counts and per-1000-generated-vehicle rates are observed totals. Unfinished trips have incomplete trip exposure; these rates do not establish equal-exposure causal safety superiority.',
        perception_delay_definition='For robustness experiments, the stated latency is applied separately to observation delivery and command actuation. Physics uses 0.1 s steps at every severity; roadside decisions remain at 0.2 s. Native NonCoop-Rule is a negative control with no V2X-dependent controller.',
        signal_control_definition='On the original junction, Stage 12 demand-level timing parameters are frozen and reused without directional or turn-mix retuning. The inherited SUMO program is actuated within frozen min/max green bounds. New-topology Signal-Control uses its separately frozen Webster phase durations.',
        subgroup_definitions=dict(left_turn_mean_waiting_s='All generated vehicles with movement suffix _L.',
            minor_approach_mean_waiting_s='The fixed N/S approach cohort. It is the lower-demand approach pair only in tidal70/tidal80, and is the South stem in Topo-B. Balanced demand has no designated minor approach; interpret that value only as the N/S cohort mean.'),
        episodes=rows,
        by_condition={g:dict(methods=summarize([r for r in rows if r['group']==g]),
            paired_statistics=paired([r for r in rows if r['group']==g],reference) if reference else {})
            for g in sorted({r['group'] for r in rows})})
    if {r['group'] for r in rows}=={'canonical','representative'}:
        result.pop('methods')
        result['canonical_exact_equivalence']=all(r['canonical_required_equivalence'] for r in rows if r['group']=='canonical')
        result['canonical_equivalence_scope']='Exact per-vehicle waiting, time loss, completion, collision counts and Any-3. Trajectory byte comparison is reported separately, without rounding or alteration of retained raw observations.'
        result['canonical_trajectory_byte_differences']=[r['metrics_path'] for r in rows if r['group']=='canonical' and not r['stage12_equivalence']['trajectory_bytes_exact']]
        assert result['canonical_exact_equivalence']
        result['by_condition']['representative']['paired_statistics']=paired([r for r in rows if r['group']=='representative'],'CWM-DAG')
    if reference:result['paired_statistics']=paired(rows,reference)
    if reference:
        result['small_sample_inference_note']='With five nonzero paired seed differences, the minimum attainable exact two-sided Wilcoxon p-value is 2/32 = 0.0625. Confidence intervals and effect sizes do not establish p < 0.05.'
    if name=='ct_eureka_strategy_comparison.json':
        result.pop('methods',None)
        result.pop('paired_statistics',None)
        result['by_domain']={domain:dict(methods=summarize(selected),paired_statistics=paired(selected,reference))
            for domain,selected in [('balanced',[r for r in rows if r['group']=='ablation']),
                ('directional_and_turning_stress',[r for r in rows if r['group'].startswith('stress_')])]}
        result['primary_inference_scope']='Balanced and stress domains are reported separately, each with five independent seeds. No pooled ten-seed inferential comparison is published.'
    write(EVIDENCE/name,result);return result

def export_csv(name,result):
    records=[]
    for condition,item in result['by_condition'].items():
        for method,summary in item['methods'].items():
            for regime in summary['per_regime']:
                for metric,stat in regime['metrics'].items():
                    records.append(dict(condition=condition,method=method,flow=regime['flow'],penetration=regime['penetration'],
                        metric=metric,n_seeds=stat['n'],mean=stat['mean'],sample_std=stat['std'],
                        ci95_low=stat['ci95'][0] if stat['ci95'] else None,ci95_high=stat['ci95'][1] if stat['ci95'] else None))
    path=EVIDENCE/Path(name).with_suffix('.csv')
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)

def coordinator_table(results):
    records=[]
    for filename,result in results:
        for condition,item in result['by_condition'].items():
            for method,summary in item['methods'].items():
                row=dict(experiment=filename.removesuffix('.json'),condition=condition,method=method,
                    episodes=summary['episodes'],independent_seeds=len(summary['seeds']),
                    generated_vehicles=summary['generated_population'],completed_vehicles=summary['completed'],
                    incomplete_episodes=summary['incomplete_episodes'],**summary['sum_counts'],
                    any3_per_1000_generated_vehicles=summary['any3_per_1000_generated_vehicles'],
                    pooled_all_waiting_s=summary['pooled_all_waiting_s'],
                    pooled_all_time_loss_s=summary['pooled_all_time_loss_s'],
                    pooled_mean_abs_jerk_mps3=summary['pooled_mean_abs_jerk_mps3'],
                    pooled_mean_fuel_ml_per_vehicle=summary['pooled_mean_fuel_ml_per_vehicle'],
                    pooled_fuel_l_per_100km=summary['pooled_fuel_l_per_100km'],
                    pooled_completion_rate_pct=100*summary['completed']/summary['generated_population'],
                    **summary['exact_crn'],**summary['exact_crn_rates'])
                for metric,stat in summary['seed_level_equal_regime_means'].items():
                    row.update({metric+'_mean':stat['mean'],metric+'_sample_std':stat['std'],
                        metric+'_ci95_low':stat['ci95'][0] if stat['ci95'] else None,
                        metric+'_ci95_high':stat['ci95'][1] if stat['ci95'] else None})
                records.append(row)
    with (EVIDENCE/'coordinator_summary_table.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    write(EVIDENCE/'coordinator_summary_table.json',dict(complete=True,rows=records,
        definition='Each overall value averages regimes within an independent route seed before mean, sample std and Student-t CI. Safety columns are full episode sums. Canonical continuity has two seeds; all new test matrices have five.',
        sources={name:sha(EVIDENCE/name) for name,_ in results}))

def frozen_ranker_equivalence(jobs):
    pairs=[]
    for job in jobs:
        if job['method']!='V6' or not (job['group']=='ablation' or job.get('stress')):continue
        rows={};proof={}
        for method in ('V5','V6'):
            directory=OUT/job['group']/case_name(job['case'])/method
            completed=json.loads((directory/'complete.json').read_text())
            assert sha(directory/'metrics.json')==completed['metrics_sha256']
            rows[method]=json.loads((directory/'metrics.json').read_text())
            proof[method]=dict(path=str((directory/'metrics.json').relative_to(ROOT)),sha256=completed['metrics_sha256'])
        assert rows['V5']['route_sha256']==rows['V6']['route_sha256']
        differences={name:value(rows['V6'],path)-value(rows['V5'],path) for name,path in FIELDS.items()
            if name!='rolling_interweaving_rate_pct' and value(rows['V6'],path) is not None and value(rows['V5'],path) is not None}
        pairs.append(dict(condition=job['group'],case=job['case'],sources=proof,
            trajectory_sha256={m:rows[m]['source_sha256']['vehicle_trajectory.csv'] for m in rows},
            trajectory_bytes_identical=rows['V5']['source_sha256']['vehicle_trajectory.csv']==rows['V6']['source_sha256']['vehicle_trajectory.csv'],
            metric_difference_v6_minus_v5=differences,exact_crn=rows['V6']['exact_crn']))
    assert len(pairs)==60
    write(EVIDENCE/'exact_crn_frozen_incumbent_equivalence.json',dict(complete=True,paired_episodes=60,
        identical_trajectory_pairs=sum(r['trajectory_bytes_identical'] for r in pairs),
        interpretation='Direct test-set diagnostic only; not used for configuration selection. Identical trajectories imply no extra control outcome benefit in those pairs.',
        pairs=pairs,source_sha256=sha(__file__)))

def execution_timing(jobs):
    from datetime import datetime,timezone
    unique={}
    for job in jobs:
        directory=OUT/job['group']/case_name(job['case'])/job['method']
        complete=json.loads((directory/'complete.json').read_text())
        source=ROOT/complete['reused_from'] if complete.get('reused_from') else directory
        if str(source) in unique:continue
        actual=json.loads((source/'complete.json').read_text())
        started=json.loads((source/'started.json').read_text())
        unique[str(source)]=dict(started=started['time'],published=(source/'complete.json').stat().st_mtime,
            simulation_seconds=actual['seconds'])
    first=min(r['started'] for r in unique.values());last=max(r['published'] for r in unique.values());span=last-first
    write(EVIDENCE/'execution_timing.json',dict(complete=True,registered_comparisons=len(jobs),
        unique_registered_simulation_observations=len(unique),verified_reused_comparisons=len(jobs)-len(unique),
        first_registered_episode_start_utc=datetime.fromtimestamp(first,timezone.utc).isoformat(),
        last_registered_episode_publication_utc=datetime.fromtimestamp(last,timezone.utc).isoformat(),
        registered_episode_publication_span_s=span,registered_episode_publication_span_hours=span/3600,
        summed_unique_episode_simulation_seconds=sum(r['simulation_seconds'] for r in unique.values()),
        original_approximate_budget_minutes=[90,120],exceeded_120_minute_estimate=span>7200,
        scope='Elapsed span from the first retained registered episode start to the last completion publication. Excludes earlier setup and discarded trials before that start; final figure, verification and commit time follows this span.',
        source_sha256=sha(__file__)))

def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--select-dev',action='store_true');p.add_argument('--canonical',action='store_true');a=p.parse_args()
    environment();memory_gate();jobs=json.loads((EVIDENCE/'protocol.json').read_text())['jobs']
    if a.select_dev:print(json.dumps(select_dev()));return
    name='canonical_smoothness_fuel.json';selected=[j for j in jobs if j['group']=='canonical']
    export_csv(name,publish(name,selected))
    if a.canonical:return
    plans=[('sota_smoothness_fuel_5seed.json',[j for j in jobs if j['group'] in ('canonical','representative')],None),
        ('ablation_v0_v6_results.json',[j for j in jobs if j['group']=='ablation'],'V6'),
        ('stress_asymmetric_leftturn.json',[j for j in jobs if j.get('stress')],'V6'),
        ('stress_perception_v2x_delay.json',[j for j in jobs if j.get('severity')],None),
        ('cross_topology_generalization.json',[j for j in jobs if j.get('topology')],None),
        ('ct_eureka_strategy_comparison.json',[j for j in jobs if j['method'] in ('V4','Random-18','V5') and (j['group']=='ablation' or j.get('stress'))],'V5')]
    results=[]
    for name,selected,reference in plans:
        result=publish(name,selected,reference);export_csv(name,result);results.append((name,result))
    coordinator_table(results)
    frozen_ranker_equivalence(jobs)
    execution_timing(jobs)

if __name__=='__main__':main()
