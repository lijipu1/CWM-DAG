"""Offline-only audit and aggregation. All methods use the frozen G0 opportunities.

NonCoop-Rule = Uncontrolled Statutory Rule-Following even for 100% ICVs.
Vehicle IDs join paired measurements; they are never inputs to online policy.
"""
from pathlib import Path
import sys,json,csv,xml.etree.ElementTree as ET
from types import SimpleNamespace as NS
from functools import lru_cache
import numpy as np
from scipy.stats import wilcoxon
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage9_benchmark import OUT,EVIDENCE,OFFICIAL,CASES,SOTA,ABLATIONS,case_name,source_pair,sha,write
ALIASES={'A0_CGC_Statutory':'CGC-Statutory','A6_Full_Ours':'Ours'}
ALL_METHODS=tuple(dict.fromkeys(SOTA+tuple(a for a in ABLATIONS if a not in ALIASES)))

def folder(case,method):
    method=ALIASES.get(method,method)
    if method=='A_NoOccWM' and case[1]==1.:method='Ours'
    if method in ('NonCoop-Rule','CGC-Statutory','Ours'):
        arm='G5_Stage8_FinetunedGPU_WM' if method=='Ours' else 'G0_Statutory'
        kind='native_baseline' if method=='NonCoop-Rule' else 'controlled'
        return OFFICIAL/case_name(case)/arm/'pair'/kind
    return OUT/case_name(case)/method/'pair/controlled'

def read_rows(path):
    with Path(path).open() as f:return list(csv.DictReader(f))

@lru_cache(None)
def geometry():
    from src.network.runtime_geometry import load_runtime_movement_map
    from src.control.conflict_gap_controller import _JunctionGeometry
    net=ROOT/'data/sumo/chongqing_full.net.xml';nodes={n.attrib['id']:n.attrib for n in ET.parse(net).iter('lane')}
    api=NS(lane=NS(getLength=lambda n:float(nodes[n]['length']),getMaxSpeed=lambda n:float(nodes[n]['speed']),getWidth=lambda n:float(nodes[n].get('width',3.2)),
        getShape=lambda n:[tuple(map(float,v.split(','))) for v in nodes[n]['shape'].split()]),
        vehicletype=NS(getLength=lambda _:5.,getWidth=lambda _:1.8))
    mmap=load_runtime_movement_map(ROOT/'data/metadata/movement_map.json',net,'82')
    return _JunctionGeometry(project_root=ROOT,movement_map=mmap,libsumo=api,junction_id='82',swept_footprint_guard=True,preconflict_clearance=.5)

def passages(trajectory,opportunities):
    """Sampled swept-zone speed including interpolated crossing brackets, >=3 m/s."""
    geom=geometry();wanted={}
    for u,v,a,b,i in opportunities:
        for vid,lane,other in ((u,a,b),(v,b,a)):
            sv,_,_,half,_=geom.conflicts[(lane,other)][i]
            wanted.setdefault(vid,{})[(vid,lane,other,i)]=(sv-half,sv+half+5.)
    samples={v:[] for v in wanted}
    for r in trajectory:
        vid=r['vehicle_id']
        if vid not in wanted:continue
        samples[vid].append(r)
    result={}
    for vid,keys in wanted.items():
        for key,(lo,hi) in keys.items():
            conn=geom.connections[key[1]];series=[]
            for r in samples[vid]:
                lane=r['lane_id'];pos=float(r['lane_position'])
                if lane in conn.internal:s=conn.offsets[conn.internal.index(lane)]+pos
                elif r['edge_id']==conn.outgoing_edge:s=conn.path_length+pos
                elif r['distance_to_stop_line']:s=-float(r['distance_to_stop_line'])
                else:continue
                series.append((float(r['simulation_time']),s,float(r['speed'])))
            # A frozen geometric opportunity is counted only when its actual
            # internal path matches and the entire swept-zone passage is observed.
            junction_prefix=conn.internal[0].rsplit('_',2)[0]+'_'
            path_changed=any(r['lane_id'].startswith(junction_prefix) and r['lane_id'] not in conn.internal for r in samples[vid])
            minimum=None;entered=False;cleared=False;first=last=None;broken=False
            for previous,current in zip(series,series[1:]):
                t,s,v=current;pt,ps,pv=previous
                continuous=t-pt<=.2001 and s>=ps and s-ps<=max(v,pv)*.2+1.
                if not continuous:
                    if entered and not cleared:broken=True
                    continue
                if not entered and ps<=lo<=s:
                    entered=True;first=pt;minimum=min(v,pv)
                if entered and not cleared:
                    minimum=min(minimum,v,pv);last=t
                    if ps<=hi<s:cleared=True
            valid=not(path_changed or broken)
            result[key]=dict(minimum_speed_mps=minimum,entered=entered and valid,cleared=cleared and valid,begin=first,end=last,path_changed=path_changed,discontinuous=broken)
    return result

def enrich(record,d):
    # Offline vehicle-level metrics, including group throughput and both meanings
    # of a tail delta: quantile of paired deltas and difference of quantiles.
    rows=read_rows(d/'vehicle_summary.csv')
    base=read_rows(folder(tuple(record['case']),'NonCoop-Rule')/'vehicle_summary.csv')
    for group in ('ICV','HDV','All'):
        rs=[r for r in rows if group=='All' or r['vehicle_type']==group]
        assert len(rs)==record['groups'][group]['n']
        for metric in ('waiting_time','time_loss','duration'):
            observed=sum(float(r[metric] or 0) for r in rs)
            assert abs(observed-record['groups'][group][metric+'_sum'])<1e-7,(record['case'],record['method'],group,metric,'stale metric cache')
        record['groups'][group]['throughput_vph']=6.*sum(60.<=float(r['arrival'] or -1)<660. for r in rs)
        if group=='ICV':
            for metric in ('waiting_time','time_loss'):
                record['groups'][group][metric+'_values']=[float(r[metric] or 0) for r in rs]
                record['groups'][group][metric+'_native_values']=[float(r[metric] or 0) for r in base if r['vehicle_type']=='ICV']
    return record

def individual(case,method):
    d=folder(case,method);cache=EVIDENCE/'metrics'/case_name(case)/(method+'.json')
    if cache.exists():
        record=json.loads(cache.read_text())
        assert record.get('passage_metric_version')==3, 'Refresh rolling caches with stage9_refresh_passages.py'
        ep=json.loads((d/'episode_summary.json').read_text())
        record['terminated_early']=bool(ep.get('training_terminated_early',False))
        record['diagnostic_replay']=method=='VTL-Phase'
        return enrich(record,d)
    if not (d/'episode_summary.json').exists():return None
    if 'stage9_trc_benchmark' in str(d) and not (d.parent.parent/'complete.json').exists():return None
    rows=read_rows(d/'vehicle_summary.csv');native=read_rows(folder(case,'NonCoop-Rule')/'vehicle_summary.csv')
    ref={r['vehicle_id']:r for r in native};assert set(ref)=={r['vehicle_id'] for r in rows}
    from src.evaluation.paired_penetration import _vehicle_manifest
    assert _vehicle_manifest(rows)==_vehicle_manifest(native)
    pair=d.parent;route=pair/'demand/traffic.rou.xml';expected=json.loads((source_pair(case)/'paired_comparison.json').read_text())['route_identity']
    assert sha(route)==expected['route_sha256']
    own_expected=json.loads((pair/'paired_comparison.json').read_text())['route_identity']
    assert sha(pair/'demand/traffic_generation_summary.json')==own_expected['generation_summary_sha256']
    assert '<collision.check-junctions value="true"/>' in (d/'collisions.xml').read_text()
    ep=json.loads((d/'episode_summary.json').read_text());types={r['vehicle_id']:r['vehicle_type'] for r in rows}
    trajectory=read_rows(d/'vehicle_trajectory.csv')
    from src.evaluation.surrogate_safety import summarize_geometry_validated_ssm
    safety=summarize_geometry_validated_ssm(d/'ssm.xml',trajectory_path=d/'vehicle_trajectory.csv',
        movement_map_path=ROOT/'data/metadata/movement_map.json',conflict_matrix_path=ROOT/'data/metadata/junction_82_conflict_matrix.json',
        net_path=ROOT/'data/sumo/chongqing_full.net.xml',vehicle_types=types,begin_time=0.,end_time=840.)
    encounters=safety['encounters']
    crit=lambda e:((e['minimum_ttc_seconds'] is not None and e['minimum_ttc_seconds']<1.5) or
                   (e['minimum_pet_seconds'] is not None and e['minimum_pet_seconds']<1.))
    collisions=list(ET.parse(d/'collisions.xml').getroot().iter('collision'))
    icv=sum(any(types.get(c.attrib.get(k))=='ICV' for k in ('collider','victim')) for c in collisions)
    hdv=sum(all(types.get(c.attrib.get(k))=='HDV' for k in ('collider','victim')) for c in collisions)
    from src.evaluation.trajectory_dynamics import trajectory_emergency_deceleration_events
    brakes=trajectory_emergency_deceleration_events(trajectory,0.,840.)
    ledger=json.loads((source_pair(case)/'controlled/runtime/passby_passages.json').read_text());opp=ledger['opportunities']
    passage=passages(trajectory,opp);roll=0;missing=0
    for u,v,a,b,i in opp:
        ps=[passage[(u,a,b,i)],passage[(v,b,a,i)]]
        complete=all(p['entered'] and p['cleared'] and p['minimum_speed_mps'] is not None for p in ps)
        missing+=not complete
        roll+=complete and all(p['minimum_speed_mps']>=3. for p in ps)
    groups={}
    for group in ('ICV','HDV','All'):
        selected=[r for r in rows if group=='All' or r['vehicle_type']==group];n=len(selected)
        metrics=dict(n=n,unspawned=sum(not r['depart'] for r in selected),unfinished=sum(r['completed']!='True' for r in selected),completed=sum(r['completed']=='True' for r in selected))
        for metric in ('waiting_time','time_loss','duration'):
            values=[float(r[metric] or 0.) for r in selected];base=[float(ref[r['vehicle_id']][metric] or 0.) for r in selected]
            metrics[metric]=float(np.mean(values)) if n else None
            metrics[metric+'_sum']=sum(values)
            metrics[metric+'_delta']=float(np.mean(np.array(values)-base)) if n else None
            metrics[metric+'_reduction_pct']=100*(sum(base)-sum(values))/sum(base) if sum(base) else None
            if group=='ICV' and metric in ('waiting_time','time_loss'):metrics[metric+'_deltas']=[x-y for x,y in zip(values,base)]
        groups[group]=metrics
    record=dict(source_sha256={name:sha(d/name) for name in ('vehicle_summary.csv','vehicle_trajectory.csv','ssm.xml','collisions.xml')},case=case,method=method,groups=groups,source=str(d),route_sha256=expected['route_sha256'],vehicle_manifest_identity=True,
        collisions=len(collisions),icv_collisions=icv,hdv_hdv_collisions=hdv,unknown_collisions=len(collisions)-icv-hdv,
        critical_conflicts=sum(crit(e) for e in encounters),critical_ttc=safety['critical_ttc_conflict_count'],
        critical_pet=safety['critical_pet_conflict_count'],critical_drac=safety['critical_drac_conflict_count'],
        critical_any3=safety['critical_encounter_count'],emergency_braking=len(brakes),teleports=ep['teleport_count'],
        passage_metric_version=3,rolling_count=int(roll),rolling_denominator=len(opp),rolling_missing=missing,
        throughput_vph=6.*sum(60.<=float(r['arrival'] or -1)<660. for r in rows),completion_pct=100*groups['All']['completed']/groups['All']['n'],
        hdv_control_commands=ep.get('hdv_control_command_count',0),terminated_early=bool(ep.get('training_terminated_early',False)),diagnostic_replay=method=='VTL-Phase',
        passages=[dict(key=list(k),**v) for k,v in passage.items()],
        original_evaluator_safety=safety)
    write(cache,record);return enrich(record,d)

def aggregate(records):
    out={'scenarios':len(records),'terminated_early_scenarios':sum(r.get('terminated_early',False) for r in records),'diagnostic_scenarios':sum(r.get('diagnostic_replay',False) for r in records)}
    for group in ('ICV','HDV','All'):
        n=sum(r['groups'][group]['n'] for r in records);completed=sum(r['groups'][group]['completed'] for r in records)
        g=dict(throughput_vph=float(np.mean([r['groups'][group]['throughput_vph'] for r in records])),n=n,unspawned=sum(r['groups'][group].get('unspawned',0) for r in records),unfinished=n-completed,completed=completed,completion_pct=100*completed/n if n else None)
        for metric in ('waiting_time','time_loss','duration'):
            total=sum(r['groups'][group][metric+'_sum'] for r in records)
            diff=sum((r['groups'][group][metric+'_delta'] or 0)*r['groups'][group]['n'] for r in records)
            g[metric]=total/n if n else None;g[metric+'_delta']=diff/n if n else None
            g[metric+'_reduction_pct']=-100*diff/(total-diff) if total-diff else None
            if group=='ICV' and metric!='duration':
                values=[v for r in records for v in r['groups'][group][metric+'_deltas']]
                g[metric+'_delta_quantiles']={str(q):float(np.quantile(values,q/100)) for q in (50,90,95,99)}
                observed=[v for r in records for v in r['groups'][group][metric+'_values']]
                native=[v for r in records for v in r['groups'][group][metric+'_native_values']]
                g[metric+'_quantile_differences']={str(q):float(np.quantile(observed,q/100)-np.quantile(native,q/100)) for q in (50,90,95,99)}
        out[group]=g
    for k in ('collisions','icv_collisions','hdv_hdv_collisions','unknown_collisions','critical_conflicts','critical_ttc','critical_pet','critical_drac','critical_any3','emergency_braking','teleports','rolling_count','rolling_denominator','rolling_missing','hdv_control_commands'):
        out[k]=sum(r[k] for r in records)
    out['rolling_pct']=100*out['rolling_count']/out['rolling_denominator'] if out['rolling_denominator'] else None
    out['throughput_vph']=float(np.mean([r['throughput_vph'] for r in records]))
    out['completion_pct']=out['All']['completion_pct']
    return out

def main():
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--worker',nargs=2);ap.add_argument('--allow-partial',action='store_true');a=ap.parse_args()
    if a.worker:
        case=CASES[int(a.worker[0])];individual(case,a.worker[1]);return
    records={};missing=[]
    for method in ALL_METHODS:
        records[method]=[]
        for case in CASES:
            r=individual(case,method)
            if r is None:missing.append([method,case])
            else:records[method].append(r)
    if missing and not a.allow_partial:raise RuntimeError(f'{len(missing)} missing scenarios')
    for alias,target in ALIASES.items():records[alias]=records[target]
    tables={}
    for method,rs in records.items():
        if not rs:continue
        tables[method]={str(flow):aggregate([r for r in rs if flow=='Overall' or r['case'][0]==flow]) for flow in (800,1200,1400,'Overall') if any(flow=='Overall' or r['case'][0]==flow for r in rs)}
    significance={}
    for method in SOTA[:-1]:
        bycase={tuple(r['case']):r for r in records[method]};pairs=[(r,bycase[tuple(r['case'])]) for r in records['Ours'] if tuple(r['case']) in bycase]
        significance[method]={}
        for metric in ('waiting_time','time_loss'):
            d=np.array([x['groups']['ICV'][metric]-y['groups']['ICV'][metric] for x,y in pairs])
            p=float(wilcoxon(d,zero_method='wilcox',alternative='two-sided').pvalue) if np.any(d) else 1.
            significance[method][metric]=dict(p=p,n=len(d),mean_paired_delta=float(d.mean()) if len(d) else None,zero_count=int(sum(d==0)))
    for metric in ('waiting_time','time_loss'):
        ordered=sorted(significance,key=lambda m:significance[m][metric]['p']);previous=0.
        for i,m in enumerate(ordered):
            v=significance[m][metric];previous=max(previous,min(1.,v['p']*(len(ordered)-i)));v['holm_p']=previous
    for method,flows in tables.items():
        for flow,g in flows.items():
            native=tables['NonCoop-Rule'][flow]
            g['critical_reduction_pct']=100*(native['critical_conflicts']-g['critical_conflicts'])/native['critical_conflicts'] if native['critical_conflicts'] else None
    supplementary_tests={}
    for flow in (800,1200,1400,'Overall'):
        supplementary_tests[str(flow)]={}
        ours={tuple(r['case']):r for r in records['Ours'] if flow=='Overall' or r['case'][0]==flow}
        for method,rs in records.items():
            if method=='Ours':continue
            other={tuple(r['case']):r for r in rs};pairs=[(r,other[c]) for c,r in ours.items() if c in other]
            supplementary_tests[str(flow)][method]={}
            for metric in ('waiting_time','time_loss'):
                delta=np.array([x['groups']['ICV'][metric]-y['groups']['ICV'][metric] for x,y in pairs])
                p=float(wilcoxon(delta,zero_method='wilcox',alternative='two-sided').pvalue) if np.any(delta) else 1.
                supplementary_tests[str(flow)][method][metric]=dict(p=p,n=len(delta),mean_paired_delta=float(delta.mean()) if len(delta) else None,adjustment='none; exploratory stratified/ablation comparison')
    compact={m:[{k:v for k,v in r.items() if k not in ('passages','original_evaluator_safety')} for r in rs] for m,rs in records.items()}
    write(EVIDENCE/'trc_master_results.json',dict(schema='stage9_trc_v1',method_groups={'sota':SOTA,'ablation':ABLATIONS},aliases=ALIASES,no_occ_all_icv_copy_of='Ours',benchmark_cases=CASES,complete=not missing,missing=missing,latency=json.loads((EVIDENCE/'latency.json').read_text()) if (EVIDENCE/'latency.json').exists() else None,tables=tables,scenarios=compact,wilcoxon=significance,exploratory_wilcoxon_by_flow=supplementary_tests,
        definitions={'NonCoop-Rule':'Uncontrolled Statutory Rule-Following; independent onboard driving without V2V/V2I negotiation, including at p=1.0',
        'efficiency':'full generated vehicle population, vehicle-weighted; unfinished retained; SUMO observed waiting/time-loss may be right-censored, blank durations stored as zero lower bounds; counts explicitly retained',
        'throughput':'measurement arrivals per hour from unchanged evaluator; full-cohort completion reported separately',
        'safety':'full episode [0,840) s; TTC <1.5 or geometry-validated PET <1.0; DRAC >3 separately and union also retained',
        'rolling':'both sampled swept-zone minimum speeds >=3.0 m/s; common frozen G0 geometric opportunity denominator; changed internal paths, incomplete or discontinuous passages counted as failure; conservative path-matched rate, not continuous proof',
        'collision_attribution':'participant types only; HDV-HDV is not a causal proof of exogeneity',
        'statistics':'36 scenario-paired two-sided Wilcoxon; Holm correction separately per outcome; only two unique route seeds, descriptive dependence limitation'}))
if __name__=='__main__':main()
