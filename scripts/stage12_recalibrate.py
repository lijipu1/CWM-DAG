"""Disjoint, vehicle-grouped lower-bound conformal offset recalibration."""
from pathlib import Path
from collections import defaultdict
import argparse
import bisect
import json
import math
import shutil
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage12_benchmark import OUT,EVIDENCE,case_name,gap_config,sha,write
from scripts.stage11_conformal import rows,boundary_records
from scripts.stage11_resources import protect_worker,wait_for_memory


def finite_sample_offset(scores,alpha):
    """Subtract the upper nonconformity order statistic from a lower bound."""
    if not 0<alpha<1 or not scores or not all(math.isfinite(x) for x in scores):
        raise ValueError('Finite residuals and a probability in (0,1) required')
    rank=math.ceil((len(scores)+1)*(1-alpha))
    if rank>len(scores):
        raise ValueError('Too few independent calibration units for a finite bound')
    return -sorted(scores)[rank-1],rank


def residuals(case):
    import numpy as np
    from src.control.hdv_occupancy_model import OccupancyQuantileModel,FEATURE_NAMES
    from src.control.ncf_model import NCFModel,Context
    from src.control.conflict_gap_controller import ConflictGapConfig
    from dataclasses import asdict
    cfg=asdict(ConflictGapConfig.from_mapping(gap_config('Ours')))
    folder=OUT/'m2_development_v5'/case_name(case)
    own=folder/'CWM-DAG/pair/controlled'
    native=OUT/'m2_development'/case_name(case)/'NonCoop-Rule/pair/controlled'
    own_result=folder/'CWM-DAG/complete.json'
    native_result=native.parent.parent/'complete.json'
    assert own_result.exists() and native_result.exists(), f'Missing development run: {case}'
    assert json.loads(own_result.read_text())['controller_sha256']==sha(ROOT/'src/control/conflict_gap_controller.py')
    model=OccupancyQuantileModel(ROOT/cfg['occupancy_model_path'])
    tracks=defaultdict(list)
    for row in rows(own/'runtime/hdv_tracks.csv'):
        tracks[row['vehicle_id']].append((float(row['t']),float(row['s'])))
    types={r['vehicle_id']:r['vehicle_type'] for r in rows(own/'vehicle_summary.csv')}
    labels={};scores=defaultdict(list);excluded=censored=0
    for r in rows(own/'runtime/hdv_intervals.csv'):
        vid=r['vehicle_id']
        feature=np.asarray([float(r['f_'+name]) for name in FEATURE_NAMES],np.float32)
        if types.get(vid)!='HDV' or feature[0]<=0 or not model.in_support(feature):
            excluded+=1;continue
        target=float(r['s_point'])-float(r['buffer']);key=(vid,target)
        if key not in labels:
            labels[key]=next((t for t,s in tracks[vid] if s>=target),None)
        actual=labels[key]
        if actual is None:
            censored+=1;continue
        now=float(r['t'])
        if actual<now:
            excluded+=1;continue
        scores[vid].append(now+model.bound(feature,'enter',cfg['occupancy_enter_quantile'])-actual)
    occupancy=dict(vehicle_scores={k:max(v) for k,v in scores.items()},
        predictions=sum(map(len,scores.values())),censored=censored,excluded=excluded)
    model=NCFModel(ROOT/cfg['ncf_model_path'])
    records,entries=boundary_records(native,cfg['ncf_boundary_m'])
    context=Context(records,version=model.version);scores=defaultdict(list);censored=0
    for vid,record in records.items():
        if not record[2]:continue
        if vid not in entries:
            censored+=1;continue
        times=[record[0]+tau for tau in range(0,61,2) if record[0]+tau<entries[vid]]
        if not times:continue
        features=np.stack([context.features(vid,t) for t in times])
        predicted=record[0]+model.deadline_bound(features,cfg['ncf_quantile'])
        scores[vid]=[float(x)-entries[vid] for x in predicted]
    native_predictions=sum(map(len,scores.values()))
    # Spillback can alter the boundary observations available online. Calibrate
    # their causal feature context too, joining native outcome labels OFFLINE.
    # No native entry time, identity lookup or trajectory is exported to control.
    controlled_records=json.loads((own/'runtime/ncf_records.json').read_text())['records']
    controlled_context=Context(controlled_records,version=model.version)
    transferred=late_boundary=missing_native=0
    for vid,record in controlled_records.items():
        if not record[2]:continue
        if vid not in entries:
            missing_native+=1;continue
        times=[record[0]+tau for tau in range(0,61,2) if record[0]+tau<entries[vid]]
        if not times:
            late_boundary+=1;continue
        features=np.stack([controlled_context.features(vid,t) for t in times])
        predicted=record[0]+model.deadline_bound(features,cfg['ncf_quantile'])
        scores[vid].extend(float(x)-entries[vid] for x in predicted)
        transferred+=len(times)
    ncf=dict(vehicle_scores={k:max(v) for k,v in scores.items()},
        predictions=sum(map(len,scores.values())),censored=censored,
        native_predictions=native_predictions,controlled_context_predictions=transferred,
        controlled_boundary_after_native_entry=late_boundary,controlled_missing_native_label=missing_native,
        native_labels_used_offline_only=True)
    return dict(case=case,scheme='vehicle_max_native_and_controlled_context_v2',occupancy=occupancy,ncf=ncf,
        input_sha256={str(p.relative_to(ROOT)):sha(p) for p in
            (own/'runtime/hdv_tracks.csv',own/'runtime/hdv_intervals.csv',own/'vehicle_summary.csv',
             own/'runtime/ncf_records.json',native/'vehicle_trajectory.csv',own_result,native_result)})


def fit(records):
    from src.control.conflict_gap_controller import ConflictGapConfig
    cfg=ConflictGapConfig.from_mapping(gap_config('Ours'))
    assert len(records)==12 and {r['case'][2] for r in records}==set(range(2201,2213))
    model_dir=EVIDENCE/'models';model_dir.mkdir(exist_ok=True)
    results={}
    for name,path,q,stem in [('occupancy',cfg.occupancy_model_path,cfg.occupancy_enter_quantile,'occ_wm_s12'),
                            ('ncf',cfg.ncf_model_path,cfg.ncf_quantile,'ncf_s12')]:
        scores=[v for r in records for v in r[name]['vehicle_scores'].values()]
        delta,rank=finite_sample_offset(scores,q)
        original=ROOT/path;meta=json.loads(original.with_suffix('.json').read_text())
        target=model_dir/(stem+'.npz')
        if target.exists():raise FileExistsError('Refuse to replace fitted model')
        qkey=str(q)
        if name=='occupancy':
            meta.setdefault('conformal',{}).setdefault('enter',{})[qkey]=meta.get('conformal',{}).get('enter',{}).get(qkey,0)+delta
            for group in meta.get('conformal_groups',{}).values():
                if qkey in group.get('enter',{}):group['enter'][qkey]+=delta
        else:
            meta.setdefault('conformal',{})[qkey]=meta.get('conformal',{}).get(qkey,0)+delta
            # NCF group tables use quantile keys inside each named regime.
            def adjust(table):
                for key,value in table.items():
                    if isinstance(value,dict):adjust(value)
                    elif key==qkey and isinstance(value,(int,float)):table[key]=value+delta
            adjust(meta.get('conformal_groups',{}))
        meta['stage12_recalibration']=dict(quantile=q,additive_delta_s=delta,rank=rank,n_vehicles=len(scores),
            unit='Maximum observed lower-bound residual per vehicle; pooled across twelve development episodes',
            limitations=['Vehicle residuals within the same seed are dependent; no new-seed finite-sample guarantee is asserted.',
                        'Censored outcomes and unsupported occupancy features are retained in the residual ledger and excluded from fitting.',
                        'NCF calibration joins native labels offline to both native and controlled causal boundary contexts before native entry; post-entry operational coverage is reported separately.',
                        'Trajectory labels have 0.2 s resolution; occupancy features follow the archived rounding contract.'])
        shutil.copyfile(original,target);assert sha(original)==sha(target)
        write(target.with_suffix('.json'),meta)
        results[name]=dict(path=str(target.relative_to(ROOT)),weight_sha256=sha(target),
            metadata_sha256=sha(target.with_suffix('.json')),offset_delta_s=delta,rank=rank,n_vehicles=len(scores),
            original_path=str(original.relative_to(ROOT)),original_weight_sha256=sha(original),
            original_metadata_sha256=sha(original.with_suffix('.json')),
            calibration_vehicle_coverage=sum(s+delta<=0 for s in scores)/len(scores))
    write(EVIDENCE/'recalibration_fit.json',dict(models=results,calibration_seeds=list(range(2201,2213)),
        audit_seeds=list(range(3101,3113)),audit_passed=None,official_evaluation_frozen=False,
        controller_sha256=sha(ROOT/'src/control/conflict_gap_controller.py'),
        recalibration_source_sha256=sha(Path(__file__)),
        residual_sha256={str((EVIDENCE/'recalibration_residuals_v2'/f'{case_name(r["case"])}.json').relative_to(ROOT)):
            sha(EVIDENCE/'recalibration_residuals_v2'/f'{case_name(r["case"])}.json') for r in records}))


def main():
    protect_worker();wait_for_memory()
    parser=argparse.ArgumentParser();parser.add_argument('--collect-only',action='store_true')
    args=parser.parse_args()
    cases=json.loads((EVIDENCE/'development_plan.json').read_text())['cases']
    assert {c[2] for c in cases}==set(range(2201,2213))
    records=[]
    for case in cases:
        if args.collect_only and not (OUT/'m2_development_v5'/case_name(case)/'CWM-DAG/complete.json').exists():
            continue
        path=EVIDENCE/'recalibration_residuals_v2'/f'{case_name(case)}.json'
        if path.exists():r=json.loads(path.read_text())
        else:r=residuals(tuple(case));write(path,r)
        assert all(sha(ROOT/p)==h for p,h in r['input_sha256'].items())
        records.append(r)
    if args.collect_only:
        print(json.dumps(dict(collected_cases=len(records),required_cases=len(cases),fitted=False)),flush=True)
    else:
        fit(records)


if __name__=='__main__':main()
