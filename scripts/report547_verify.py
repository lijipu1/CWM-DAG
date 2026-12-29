"""Independently check chapter tables against frozen paired input files."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_parallel_historical_matrix import fingerprint


def read_csv(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def same(a,b):
    assert math.isclose(a,b,abs_tol=1e-10,rel_tol=1e-12),(a,b)


def verify(matrix,artifacts):
    m=json.loads((artifacts/'data/metrics.json').read_text(encoding='utf8'))
    manifest=json.loads((matrix/'input_manifest.json').read_text(encoding='utf8'))
    unchanged=json.loads((matrix/'input_unchanged_check.json').read_text(encoding='utf8'))
    reproduction=json.loads((matrix/'historical_reproduction_check.json').read_text(encoding='utf8'))
    assert reproduction['passed'] and reproduction['pair_count']==12 and unchanged['passed']
    assert manifest['fingerprint_schema']=='runtime_inputs_v2_all_configs'
    assert fingerprint(ROOT)==manifest['files']
    old=json.loads((ROOT/'environment/windows-geometry-validation-20261019.json').read_text(encoding='utf8'))['runtime_input_sha256']
    for name,h in old.items():assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==h,name
    subprocess.run(['git','diff','--exit-code','control-geometry-baseline-20261019','--','src','configs','weights','data','run_evaluation.py','scripts/163_run_v39_fixed_penetration_paired_matrix.py'],cwd=ROOT,check=True,stdout=subprocess.DEVNULL)
    pair_count=icv_count=left_count=tail_count=0
    checks=0
    for p in (10,20,40,60,80,100):
        agg=next(r for r in m['penetrations'] if r['penetration']==p)
        per=[]
        for seed in (42,73):
            scene=matrix/f'penetration_{p:03d}/seed_{seed}'
            raw=read_csv(scene/'paired_vehicle_deltas.csv')
            j=json.loads((scene/'paired_comparison.json').read_text(encoding='utf8'))
            result=next(r for r in m['seeds'] if r['penetration']==p and r['seed']==seed)
            assert len(raw)==233
            pair_count+=len(raw)
            for kind in ('all','icv','hdv','left_icv'):
                subset=[r for r in raw if kind=='all' or kind=='hdv' and r['vehicle_type']=='HDV' or r['vehicle_type']=='ICV' and (kind=='icv' or kind=='left_icv' and r['movement_id'].endswith('_L'))]
                assert result[f'{kind}_n']==len(subset)
                for met in ('waiting_time','time_loss','duration'):
                    if not subset:continue
                    vals=[]
                    for a in ('native','controlled'):
                        v=sum(float(r[f'{a}_{met}']) for r in subset)/len(subset)
                        same(v,result[f'{kind}_{met}_{a}']);checks+=1;vals.append(v)
                    if vals[0]:same((1-vals[1]/vals[0])*100,result[f'{kind}_{met}_improvement_pct']);checks+=1
                if kind=='icv':
                    icv_count+=len(subset)
                    tails=sum(float(r['waiting_time_delta'])>2+1e-9 or float(r['time_loss_delta'])>6.5+1e-9 for r in subset)
                    assert tails==result['icv_tail_count'];tail_count+=tails
                if kind=='left_icv':left_count+=len(subset)
            for a,arm in [('native','native_baseline'),('controlled','controlled')]:
                summary=read_csv(scene/arm/'vehicle_summary.csv')
                cohort=[r for r in summary if 60<=float(r['scheduled_depart'])<660]
                assert {r['vehicle_id'] for r in cohort}=={r['vehicle_id'] for r in raw}
                assert all(r['completed']=='True' for r in cohort)
                rate=sum(60<=float(r['arrival'])<660 for r in summary)*6
                same(rate,result[f'measurement_arrival_throughput_vph_{a}']);checks+=1
                for key in ['critical_encounter_count','critical_ttc_conflict_count','critical_pet_conflict_count','critical_drac_conflict_count']:
                    assert result[f'{key}_{a}']==j[a]['surrogate_safety'][key];checks+=1
                active={}; counts={-3.0:0,-4.4:0}
                with (scene/arm/'vehicle_trajectory.csv').open(encoding='utf-8-sig',newline='') as f:
                    for r in csv.DictReader(f):
                        if not 60<=float(r['simulation_time'])<660:continue
                        for boundary in counts:
                            key=(r['vehicle_id'],boundary);now=float(r['acceleration'])<=boundary
                            counts[boundary]+=int(now and not active.get(key,False));active[key]=now
                assert counts[-3.0]==result[f'harsh_braking_event_count_{a}'];checks+=1
                assert counts[-4.4]==result[f'emergency_deceleration_event_count_{a}'];checks+=1
            per.append(result)
        for key in ['icv_waiting_time_native','icv_waiting_time_controlled','icv_waiting_time_improvement_pct',
                    'icv_time_loss_native','icv_time_loss_controlled','icv_time_loss_improvement_pct',
                    'left_icv_time_loss_native','left_icv_time_loss_controlled','left_icv_time_loss_improvement_pct',
                    'icv_stop_rate_native_pct','icv_stop_rate_controlled_pct','icv_speed_improvement_pct']:
            same(agg[key],statistics.mean(r[key] for r in per));checks+=1
        for key in ['icv_n','left_icv_n','icv_tail_count','critical_encounter_count_native','critical_encounter_count_controlled',
                    'critical_ttc_conflict_count_native','critical_ttc_conflict_count_controlled','critical_pet_conflict_count_native',
                    'critical_pet_conflict_count_controlled','emergency_deceleration_event_count_native','emergency_deceleration_event_count_controlled',
                    'harsh_braking_event_count_native','harsh_braking_event_count_controlled']:
            assert agg[key]==sum(r[key] for r in per);checks+=1
    assert (pair_count,icv_count,left_count,tail_count)==(2796,1453,491,51)
    flows=json.loads((artifacts/'data/flow_details.json').read_text(encoding='utf8'))
    for a,expected in [('native_baseline',(360,2384.2,545.6)),('controlled',(175,995.4,392.0))]:
        summaries=[r[a]['summary']['ICV'] for r in flows.values()]
        assert all(r['missing_approach_vehicles']==0 for r in summaries)
        for key,value in zip(['coordination_stopped_vehicle_count','coordination_stopped_seconds','coordination_creeping_seconds'],expected):
            same(sum(r[key] for r in summaries),value);checks+=1
    e=json.loads((artifacts/'figures/left_turn_example.json').read_text(encoding='utf8'))
    same(e['geometry_pet_seconds'],3.1585028328169074)
    exrows=read_csv(artifacts/'figures/left_turn_example.csv')
    for vid,value in zip(e['vehicle_ids'],e['minimum_zone_speeds_mps']):
        same(min(float(r['speed']) for r in exrows if r['vehicle_id']==vid and r['arm']=='controlled'),value)
    result={'passed':True,'numeric_cross_checks':checks,'matrix_pairs':12,'paired_vehicles':pair_count,'paired_icvs':icv_count,
            'paired_left_turn_icvs':left_count,'raw_tail_icvs':tail_count,'historical_reproduction_passed':True,
            'original_baseline_runtime_files_unchanged':len(old),'frozen_runtime_files_before_after_unchanged':len(manifest['files']),
            'fingerprint_schema':manifest['fingerprint_schema'],'formal_acceptance_passed':m['formal_acceptance_passed'],
            'script_commit_at_run':manifest['git_commit'],'control_baseline_tag':'control-geometry-baseline-20261019',
            'source_doc_preserved':json.loads((artifacts/'document_edit_audit.json').read_text(encoding='utf8')),
            'metrics_sha256':hashlib.sha256((artifacts/'data/metrics.json').read_bytes()).hexdigest()}
    (artifacts/'numeric_validation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps({k:v for k,v in result.items() if k!='source_doc_preserved'},ensure_ascii=False,indent=2))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('matrix',type=Path);p.add_argument('--artifacts',required=True,type=Path)
    a=p.parse_args();verify(a.matrix,a.artifacts)
