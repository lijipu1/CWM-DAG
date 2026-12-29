"""Offline, fully paired chapter 5.4.7 statistics. Never used by control."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.audit_cooperative_flow import flow_metrics


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def mean(values):
    values = list(values)
    return statistics.mean(values) if values else None


def improve(n, c):
    return 100 * (n-c)/n if n and n > 0 else None


def dump_csv(path, data):
    keys = list(dict.fromkeys(k for r in data for k in r))
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader(); w.writerows(data)


def analyze(matrix, output):
    output.mkdir(parents=True, exist_ok=True)
    report = json.loads((matrix/"paired_matrix_report.json").read_text(encoding="utf8"))
    assert report["pair_count_complete"] and report["pair_count"] == 12
    seed_rows, hashes, allpairs, flows = [], {}, [], {}
    for p in (10, 20, 40, 60, 80, 100):
        for seed in (42, 73):
            rel = f"penetration_{p:03}/seed_{seed}"
            scene = matrix/rel
            paired = rows(scene/"paired_vehicle_deltas.csv")
            allpairs += [{**r, "penetration":p, "seed":seed} for r in paired]
            comparison = json.loads((scene/"paired_comparison.json").read_text(encoding="utf8"))
            assert comparison["route_identity"]["route_unchanged"] if "route_unchanged" in comparison["route_identity"] else comparison["pair_contract"]["same_route_file"]
            summaries = {a: {r['vehicle_id']: r for r in rows(scene/b/"vehicle_summary.csv")}
                         for a,b in (("native","native_baseline"),("controlled","controlled"))}
            flow = flow_metrics(scene)
            flows[rel] = flow
            sr = {"penetration":p, "seed":seed, "paired_count":len(paired)}
            for group in ("all", "icv", "hdv", "left_icv", "straight_icv", "right_icv"):
                chosen = [r for r in paired if group == "all" or
                          (group == "hdv" and r['vehicle_type'] == 'HDV') or
                          (r['vehicle_type'] == 'ICV' and (group == 'icv' or
                           r['movement_id'].endswith({'left_icv':'_L', 'straight_icv':'_S', 'right_icv':'_R'}.get(group, 'INVALID'))))]
                sr[f'{group}_n'] = len(chosen)
                for metric in ("waiting_time","time_loss","duration"):
                    n,c = (mean(float(r[f'{a}_{metric}']) for r in chosen) for a in ('native','controlled'))
                    sr[f'{group}_{metric}_native'] = n
                    sr[f'{group}_{metric}_controlled'] = c
                    sr[f'{group}_{metric}_improvement_s'] = n-c if n is not None else None
                    sr[f'{group}_{metric}_improvement_pct'] = improve(n,c)
                for a,b in (("native","native_baseline"),("controlled","controlled")):
                    items = [summaries[a][r['vehicle_id']] for r in chosen]
                    sr[f'{group}_speed_{a}_kmh'] = (3.6 * sum(float(r['route_length']) for r in items) /
                        sum(float(r['duration']) for r in items)) if items else None
                    fitems = [flow[b]['vehicles'][r['vehicle_id']] for r in chosen]
                    sr[f'{group}_stopped_{a}'] = sum(r['coordination_stop_episodes'] > 0 for r in fitems)
                    sr[f'{group}_stop_rate_{a}_pct'] = 100*sr[f'{group}_stopped_{a}']/len(chosen) if chosen else None
                    sr[f'{group}_stop_seconds_{a}'] = sum(r['coordination_stopped_seconds'] for r in fitems)
                    sr[f'{group}_creep_seconds_{a}'] = sum(r['coordination_creeping_seconds'] for r in fitems)
                if chosen:
                    sr[f'{group}_speed_improvement_pct'] = 100*(sr[f'{group}_speed_controlled_kmh']/sr[f'{group}_speed_native_kmh']-1)
                sr[f'{group}_tail_count'] = sum(float(r['waiting_time_delta'])>2+1e-9 or float(r['time_loss_delta'])>6.5+1e-9 for r in chosen)
                sr[f'{group}_max_wait_delta'] = max((float(r['waiting_time_delta']) for r in chosen), default=None)
                sr[f'{group}_max_loss_delta'] = max((float(r['time_loss_delta']) for r in chosen), default=None)
            for a in ('native','controlled'):
                m=comparison[a]; s=m['surrogate_safety']
                assert s['thresholds']=={'critical_drac_mps2':3.0,'critical_pet_seconds':2.0,'critical_ttc_seconds':3.0}
                for k in ('critical_encounter_count','critical_ttc_conflict_count','critical_pet_conflict_count',
                          'critical_drac_conflict_count','minimum_ttc_seconds','minimum_pet_seconds',
                          'icv_involved_critical_encounter_count'):
                    sr[f'{k}_{a}']=s[k]
                sr[f'raw_ssm_critical_encounter_count_{a}']=s['raw_sumo_ssm']['critical_encounter_count']
                for k in ('emergency_deceleration_event_count','harsh_braking_event_count','icv_emergency_deceleration_event_count'):
                    sr[f'{k}_{a}']=m['dynamics'][k]
                sr[f'sumo_emergency_warning_{a}']=m['emergency_braking']['event_count']
                for k in ('completion_rate','measurement_arrival_throughput_vph','cohort_completion_vph','collision_count','teleport_count'):
                    sr[f'{k}_{a}']=m[k]
            seed_rows.append(sr)
            for name in ('paired_vehicle_deltas.csv','paired_comparison.json','demand/traffic.rou.xml',
                         'controlled/vehicle_trajectory.csv','native_baseline/vehicle_trajectory.csv',
                         'controlled/vehicle_summary.csv','native_baseline/vehicle_summary.csv',
                         'controlled/ssm.xml','native_baseline/ssm.xml'):
                with (scene/name).open('rb') as f:hashes[f'{rel}/{name}']=hashlib.file_digest(f,'sha256').hexdigest()
            print(f'Analyzed {rel}',flush=True)
    grouped=[]
    count_tokens=('_n','_count','_stopped_native','_stopped_controlled','_stop_seconds_native','_stop_seconds_controlled',
                  '_creep_seconds_native','_creep_seconds_controlled')
    for p in (10,20,40,60,80,100):
        selected=[r for r in seed_rows if r['penetration']==p]
        row={'penetration':p,'seed_count':2}
        for k in seed_rows[0]:
            if k in ('penetration','seed'):continue
            vals=[r[k] for r in selected if r.get(k) is not None]
            if not vals:row[k]=None
            elif ('max_wait_delta' in k or 'max_loss_delta' in k):row[k]=max(vals)
            elif k.startswith('minimum_'):row[k]=min(vals)
            elif k.endswith(count_tokens) or '_count_' in k or 'warning_' in k:row[k]=sum(vals)
            else:row[k]=mean(vals)
        grouped.append(row)
    overall={}
    for kind in ('all','ICV','HDV'):
        chosen=[r for r in allpairs if kind=='all' or r['vehicle_type']==kind]
        g={'n':len(chosen)}
        for met in ('waiting_time','time_loss','duration'):
            for a in ('native','controlled'):g[f'{met}_{a}']=mean(float(r[f'{a}_{met}']) for r in chosen)
            g[f'{met}_improvement_pct']=improve(g[f'{met}_native'],g[f'{met}_controlled'])
        overall[kind]=g
    result={'matrix':str(matrix.resolve()),'aggregation':'per penetration: equal seed means and mean of paired percentage improvements; counts sum; maxima maximum; minima minimum',
            'seeds':seed_rows,'penetrations':grouped,'overall_vehicle_weighted':overall,
            'formal_acceptance_passed':report['aggregate']['formal_acceptance_passed'],'evidence_sha256':hashes}
    (output/'metrics.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    (output/'flow_details.json').write_text(json.dumps(flows,ensure_ascii=False),encoding='utf8')
    dump_csv(output/'seed_metrics.csv',seed_rows)
    dump_csv(output/'penetration_metrics.csv',grouped)
    dump_csv(output/'all_paired_vehicles.csv',allpairs)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('matrix',type=Path);p.add_argument('--output',required=True,type=Path)
    a=p.parse_args();analyze(a.matrix,a.output)
