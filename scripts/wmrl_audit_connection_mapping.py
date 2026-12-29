#!/usr/bin/env python3
"""Compare every matched trip after the topology control experiment."""
from pathlib import Path
import argparse,csv,hashlib,json
import numpy as np


def measured_values(value):
    """Output locations vary; no numeric measurement is removed or rounded."""
    if isinstance(value,dict):return {k:measured_values(v) for k,v in value.items() if k!='source_file'}
    if isinstance(value,list):return [measured_values(v) for v in value]
    return value


def audit(root,teachers):
    state=json.loads((root/'state.json').read_text())
    if state['status']!='complete':raise ValueError('Complete all predeclared episodes first')
    records=[];totals={k:[] for k in ('all','icv','hdv')};sources={};historical=[]
    def read(path):
        sources[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
        return json.loads(path.read_text())
    for flow in state['flows']:
        for seed in state['seeds']:
            old=root/f'f{flow}_legacy_index_v1/penetration_040/seed_{seed}'
            new=root/f'f{flow}_topology_v1/penetration_040/seed_{seed}'
            previous=teachers/f'f{flow}/penetration_040/seed_{seed}'
            a,b=[read(p/'paired_comparison.json') for p in (old,new)]
            historical_spec=read(teachers/f'f{flow}/run_spec.json')
            if .4 in historical_spec['penetrations']:
                c=read(previous/'paired_comparison.json')
                if measured_values(a['controlled'])!=measured_values(c['controlled']) or a['paired_delta']!=c['paired_delta']:
                    raise ValueError('Historical teacher measurements changed')
                with np.load(old/'controlled/runtime/rl_transitions.npz') as x,np.load(previous/'controlled/runtime/rl_transitions.npz') as y:
                    if x.files!=y.files or not all(x[k].dtype==y[k].dtype and x[k].shape==y[k].shape and x[k].tobytes()==y[k].tobytes() for k in x.files):
                        raise ValueError('Historical teacher replay changed')
                historical.append(dict(flow=flow,seed=seed,all_measurements_and_replay_bytes_equal=True))
            else:
                historical.append(dict(flow=flow,seed=seed,all_measurements_and_replay_bytes_equal=None,
                    reason='Historical teacher pool has a different penetration; current legacy/new modes still share all native demand and outcomes'))
            if (not a['route_identity']['passed'] or not b['route_identity']['passed'] or
                a['route_identity']['route_sha256']!=b['route_identity']['route_sha256'] or
                measured_values(a['native'])!=measured_values(b['native'])):
                raise ValueError('Native demand or observations differ')
            generation=[]
            for pair,result in ((old,a),(new,b)):
                path=pair/'demand/traffic_generation_summary.json';data=read(path)
                if sources[str(path)]!=result['route_identity']['generation_summary_sha256']:
                    raise ValueError('Generation summary checksum changed')
                route=Path(data.pop('route_file'))
                if route.resolve()!=(pair/'demand/traffic.rou.xml').resolve() or hashlib.sha256(route.read_bytes()).hexdigest()!=result['route_identity']['route_sha256']:
                    raise ValueError('Actual route bytes or location mismatch')
                generation.append(data)
            if generation[0]!=generation[1]:raise ValueError('Demand generation inputs differ')
            def load(path):
                path=path/'paired_vehicle_deltas.csv';sources[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
                with path.open() as f:rows=list(csv.DictReader(f))
                result={r['vehicle_id']:r for r in rows}
                if len(result)!=len(rows):raise ValueError('Duplicate vehicle')
                return result
            left,right=load(old),load(new)
            if left.keys()!=right.keys():raise ValueError('Missing paired vehicles')
            diff=[]
            for vid,r in left.items():
                s=right[vid]
                if any(r[k]!=s[k] for k in ('vehicle_type','movement_id','native_waiting_time','native_time_loss','native_duration')):
                    raise ValueError('Vehicle identity or native outcome changed')
                value=float(s['controlled_time_loss'])-float(r['controlled_time_loss'])
                totals['all'].append(value);totals['icv' if r['vehicle_type']=='ICV' else 'hdv'].append(value);diff.append(value)
            records.append(dict(flow=flow,seed=seed,vehicles=len(left),mean_time_loss_change=float(np.mean(diff)),
                sum_time_loss_change=float(sum(diff)),old_gates=a['supervision_gates'],new_gates=b['supervision_gates'],
                old_paired=a['paired_delta'],new_paired=b['paired_delta'],collisions=b['controlled']['collision_count'],
                teleports=b['controlled']['teleport_count'],completion=b['controlled']['completion_rate'],
                overlaps=b['safety_delta']['controlled_control_relevant_overlap_count']))
    return dict(scope='Complete predeclared training diagnostic; no blind validation or Actor promotion',
        historical_teacher_verification=historical,
        ignored_metadata_fields=['source_file (output location only)','generation route_file location (route bytes separately verified)'],
        all_native_routes_and_vehicle_outcomes_equal=True,full_population_accounted=True,
        summary={k:dict(count=len(v),mean_time_loss_change=float(np.mean(v)),total_time_loss_change=float(sum(v)),
                       max_time_loss_change=float(max(v))) for k,v in totals.items()},
        episodes=records,evidence_sha256=sources,state_sha256=hashlib.sha256((root/'state.json').read_bytes()).hexdigest(),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--experiment',type=Path,required=True);ap.add_argument('--teachers',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    report=audit(a.experiment,a.teachers);a.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(report['summary'],indent=2))


if __name__=='__main__':main()
