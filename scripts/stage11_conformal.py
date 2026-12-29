"""Offline coverage checks on twelve disjoint cases, without model fitting."""
from pathlib import Path
from collections import defaultdict
import bisect,csv,gzip,hashlib,json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage11_benchmark import OUT,EVIDENCE,case_name,gap_config,sha,write
from scripts.stage11_resources import protect_worker,wait_for_memory


def rows(path):
    path=Path(path)
    source=path if path.exists() else Path(str(path)+'.gz')
    opener=gzip.open if source.suffix=='.gz' else open
    with opener(source,'rt') as f:yield from csv.DictReader(f)


def source_sha(path):
    """Hash the original CSV bytes even after verified lossless archival."""
    path=Path(path)
    if path.exists():return sha(path)
    archive=Path(str(path)+'.gz')
    manifest=json.loads((path.parent.parent.parent/'trajectory_archive.json').read_text())
    assert manifest['metrics_cached_before_compression']
    assert sha(archive)==manifest['compressed_sha256']
    digest=hashlib.sha256()
    with gzip.open(archive,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):digest.update(chunk)
    assert digest.hexdigest()==manifest['original_sha256']
    return digest.hexdigest()


def counts(values,censored=0,excluded=0):
    denominator=len(values)+censored
    return dict(observed_predictions=len(values),covered=sum(values),
                empirical_coverage=sum(values)/len(values) if values else None,
                censored_predictions=censored,excluded_predictions=excluded,
                coverage_lower_with_censoring=sum(values)/denominator if denominator else None,
                coverage_upper_with_censoring=(sum(values)+censored)/denominator if denominator else None)


def summarize_coverage(results):
    """Pool prediction counts without treating censored outcomes as successes."""
    summary={}
    keys=('occupancy','ncf')+(('ncf_online_trace',) if all('ncf_online_trace' in r for r in results) else ())
    for key in keys:
        summary[key]={}
        for flow in ['Overall']+sorted({r['case'][0] for r in results}):
            rows=[r[key] for r in results if flow=='Overall' or r['case'][0]==flow]
            n=sum(r['observed_predictions'] for r in rows)
            covered=sum(r['covered'] for r in rows)
            censored=sum(r['censored_predictions'] for r in rows)
            excluded=sum(r['excluded_predictions'] for r in rows)
            nominal={r['nominal_lower_bound_coverage'] for r in rows};assert len(nominal)==1
            target=next(iter(nominal));total=n+censored
            summary[key][str(flow)]=dict(observed_predictions=n,covered=covered,
                empirical_coverage=covered/n if n else None,censored_predictions=censored,
                excluded_predictions=excluded,nominal_lower_bound_coverage=target,
                observed_coverage_below_nominal=covered/n<target if n else None,
                coverage_lower_with_censoring=covered/total if total else None,
                coverage_upper_with_censoring=(covered+censored)/total if total else None)
            reasons=defaultdict(int)
            for row in rows:
                for reason,count in row.get('excluded_by_reason',{}).items():reasons[reason]+=count
            if reasons:summary[key][str(flow)]['excluded_by_reason']=dict(reasons)
    return summary


def boundary_records(directory,boundary_m):
    records={};entry={}
    for r in rows(Path(directory)/'vehicle_trajectory.csv'):
        vid=r['vehicle_id'];t=float(r['simulation_time']);distance=r['distance_to_stop_line']
        if vid not in records and r['inside_target_junction']!='True' and distance and 0<=float(distance)<=boundary_m:
            idx=int(r['lane_id'].rsplit('_',1)[1])
            records[vid]=(t,r['movement_id'],r['vehicle_type']=='ICV',float(r['speed']),idx,r['approach']+str(idx))
        if vid in records and r['lane_id'].startswith(':82_'):entry.setdefault(vid,t)
    return records,entry


def boundary_alignment(native,controlled):
    common=sorted(set(native)&set(controlled))
    delta=[controlled[v][0]-native[v][0] for v in common]
    speed=[controlled[v][3]-native[v][3] for v in common]
    assert all(native[v][1:3]==controlled[v][1:3] for v in common)
    return dict(native_observed=len(native),controlled_observed=len(controlled),matched=len(common),
        native_only=len(set(native)-set(controlled)),controlled_only=len(set(controlled)-set(native)),
        changed_boundary_time_count=sum(abs(d)>1.e-6 for d in delta),
        mean_controlled_minus_native_time_s=sum(delta)/len(delta) if delta else None,
        maximum_absolute_boundary_time_delta_s=max(map(abs,delta),default=None),
        changed_boundary_speed_count=sum(abs(d)>1.e-6 for d in speed),
        maximum_absolute_boundary_speed_delta_mps=max(map(abs,speed),default=None),
        changed_lane_count=sum(native[v][4:]!=controlled[v][4:] for v in common),
        purpose='Offline check of boundary-feature invariance. No native records are supplied to an online controller.')


def audit(case):
    from dataclasses import asdict
    import numpy as np
    from src.control.conflict_gap_controller import ConflictGapConfig
    from src.control.hdv_occupancy_model import OccupancyQuantileModel,FEATURE_NAMES
    from src.control.ncf_model import NCFModel,Context
    # The runner applies dataclass defaults as well as explicit overrides.
    # Audit the same effective configuration (ncf_quantile defaults to 0.05).
    cfg=asdict(ConflictGapConfig.from_mapping(gap_config('Ours')))
    directory=OUT/'m2_calibration'/case_name(case)
    own=directory/'Ours/pair/controlled';native=directory/'NonCoop-Rule/pair/controlled'
    assert all((directory/m/'complete.json').exists() for m in ('Ours','NonCoop-Rule'))
    runtime=own/'runtime';tracks=defaultdict(list)
    true_types={r['vehicle_id']:r['vehicle_type'] for r in rows(own/'vehicle_summary.csv')}
    for r in rows(runtime/'hdv_tracks.csv'):
        tracks[r['vehicle_id']].append((float(r['t']),float(r['s'])))
    model=OccupancyQuantileModel(ROOT/cfg['occupancy_model_path'])
    q=cfg['occupancy_enter_quantile'];covered=[];censored=excluded=0;excluded_reasons=defaultdict(int)
    for r in rows(runtime/'hdv_intervals.csv'):
        if true_types[r['vehicle_id']]!='HDV':
            excluded+=1;excluded_reasons['not_an_hdv']+=1;continue
        feature=np.array([float(r['f_'+k]) for k in FEATURE_NAMES])
        if feature[0]<=0:
            excluded+=1;excluded_reasons['entry_boundary_already_reached']+=1;continue
        if not model.in_support(feature):
            excluded+=1;excluded_reasons['outside_model_support']+=1;continue
        now=float(r['t']);target=float(r['s_point'])-float(r['buffer'])
        series=tracks[r['vehicle_id']]
        i=bisect.bisect_left(series,(now,-float('inf')))
        actual=next((t for t,s in series[i:] if s>=target),None)
        if actual is None:censored+=1;continue
        # Exact frozen model bound; one logging-step tolerance is reported
        # separately, never silently absorbed into the nominal coverage.
        bound=now+model.bound(feature,'enter',q)
        covered.append((actual>=bound,actual+.2>=bound))
    occ=counts([v[0] for v in covered],censored,excluded)
    occ.update(quantile=q,nominal_lower_bound_coverage=1-q,
               excluded_by_reason=dict(excluded_reasons),
               coverage_with_one_step_tolerance=sum(v[1] for v in covered)/len(covered) if covered else None)
    # NCF's estimand is native entry time. Construct boundary records and
    # labels only offline from the native calibration run; never feed these
    # trajectories to any online controller.
    records,entry=boundary_records(native,cfg['ncf_boundary_m'])
    controlled_records,_=boundary_records(own,cfg['ncf_boundary_m'])
    alignment=boundary_alignment(records,controlled_records)
    alignment['generated_population']=len(true_types)
    model=NCFModel(ROOT/cfg['ncf_model_path']);ctx=Context(records,version=model.version);q=cfg['ncf_quantile']
    horizon=max(float(r['simulation_time']) for r in rows(native/'global_state.csv'))
    values=[];censored=0
    for vid,record in records.items():
        if not record[2]:continue
        for tau in range(0,61,2):
            now=record[0]+tau
            if now>horizon or (vid in entry and now>=entry[vid]):break
            if vid not in entry:censored+=1;continue
            bound=record[0]+float(model.deadline_bound(ctx.features(vid,now)[None,:],q)[0])
            values.append(entry[vid]>=bound)
    ncf=counts(values,censored)
    ncf.update(quantile=q,nominal_lower_bound_coverage=1-q,
               native_boundary_records=len(records),native_observed_entries=len(entry),
               unobserved_icv_entries=sum(record[2] and vid not in entry for vid,record in records.items()),
               native_observation_horizon_s=horizon)
    trace=json.loads((runtime/'ncf_records.json').read_text())
    online=[];online_censored=ambiguous=overdue=0;pre_entry=[]
    for now,vid,deadline in trace['deadlines']:
        assert true_types[vid]=='ICV'
        if vid not in entry:online_censored+=1;continue
        bound=float(deadline)-cfg['ncf_delta_s']
        covered=entry[vid]>=bound;online.append(covered)
        ambiguous+=abs(entry[vid]-bound)<=.005+1.e-9
        overdue+=float(now)>=entry[vid]
        if float(now)<entry[vid]:pre_entry.append(covered)
    online_ncf=counts(online,online_censored)
    online_ncf.update(quantile=q,nominal_lower_bound_coverage=1-q,
        deadline_budget_delta_removed_s=cfg['ncf_delta_s'],
        ambiguous_at_two_decimal_rounding=ambiguous,
        predictions_at_or_after_native_entry=overdue,
        pre_native_entry_subgroup=counts(pre_entry),
        interpretation='Actual controlled-run logged NCF deadlines, with the budget delta removed, evaluated OFFLINE against the paired native entry labels. The trace is rounded to 0.01 s; this is an operational transfer check, not a new conformal guarantee.')
    return dict(case=case,occupancy=occ,ncf=ncf,ncf_online_trace=online_ncf,boundary_alignment=alignment,
                episode_outcomes={m:{k:v for k,v in json.loads((directory/m/'complete.json').read_text()).items()
                    if k in ('generated_population','completed','icv_collisions','total_collisions','terminated_early','hdv_control_commands')}
                    for m in ('Ours','NonCoop-Rule')},
                input_sha256={str(p.relative_to(ROOT)):source_sha(p) for p in
                    (runtime/'hdv_tracks.csv',runtime/'hdv_intervals.csv',runtime/'ncf_records.json',native/'vehicle_trajectory.csv',own/'vehicle_trajectory.csv',native/'global_state.csv',
                     directory/'Ours/complete.json',directory/'NonCoop-Rule/complete.json')})


def main():
    protect_worker();wait_for_memory()
    if (EVIDENCE/'m2_plan.json').exists():plan=json.loads((EVIDENCE/'m2_plan.json').read_text())
    else:
        from scripts.stage11_calibration import registered_calibration
        plan=registered_calibration()
    results=[audit(tuple(c)) for c in plan['calibration']]
    assert len(results)==12 and {r['case'][2] for r in results}==set(range(3101,3113))
    write(EVIDENCE/'conformal_highflow_audit.json',dict(complete=True,model_refitted=False,
        model_inputs=json.loads((EVIDENCE/'model_inputs.json').read_text()),scenarios=results,
        pooled_coverage=summarize_coverage(results),
        limitations=['Prediction-level empirical coverage is descriptive; repeated predictions share vehicles and seeds.',
                    'Occupancy bounds are recomputed from the archived three-decimal features; this is not a bit-exact audit of the clipped online physical certificate.',
                    'Crossing labels use the first observed 0.2 s sample at or beyond the entry boundary, not a continuous-time guarantee.',
                    'Unobserved crossing labels are explicitly censored, not counted as successes.',
                    'NCF coverage uses causal boundary features from separate native calibration runs. No native trajectories enter online control.',
                    'Native-run NCF coverage does not establish invariance of controlled boundary features under spillback; the separate boundary-alignment counts audit that assumption.']))
    # Preserve the audit and evaluation metrics before lossless compression.
    # A resumed audit reads the same uncompressed bytes through rows().
    from scripts.stage11_metrics import individual
    from scripts.stage11_m2_metrics import archive_trajectory
    for case in plan['calibration']:
        for method in ('NonCoop-Rule','Ours'):
            individual((tuple(case),method,'m2_calibration'))
            archive_trajectory(OUT/'m2_calibration'/case_name(case)/method/'pair/controlled')


if __name__=='__main__':main()
