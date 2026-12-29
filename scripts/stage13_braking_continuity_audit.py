"""Reconcile event-entry counts across missing trajectory samples and teleports."""
from pathlib import Path
import sys,collections
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.stage13_common import *
from scripts.stage13_measurements import read_rows

def reconcile_window(result):
    import csv,gzip
    master=ROOT/'stage12_evidence/trc_stage12_master_results.json'
    historical=json.loads(master.read_text())['scenarios']
    gaps={(tuple(r['case']),r['method']):r['legacy_entries']-r['contiguous_entries'] for r in result['differences']}
    records=[]
    for method in result['methods']:
        rows=historical[method]
        result['methods'][method]['stage12_recorded_entries']=sum(r['emergency_braking'] for r in rows)
        for old in rows:
            directory=OUT/'canonical'/case_name(old['case'])/method
            metrics=json.loads((directory/'metrics.json').read_text())
            legacy=metrics['emergency_brakes_le_4_4']+gaps.get((tuple(old['case']),method),0)
            if legacy==old['emergency_braking']:continue
            path=directory/'pair/controlled/vehicle_trajectory.csv';state={};events=[]
            with (path.open() if path.exists() else gzip.open(str(path)+'.gz','rt')) as stream:
                for row in csv.DictReader(stream):
                    vehicle=row['vehicle_id'];active=float(row['acceleration'])<=-4.4
                    if active and not state.get(vehicle,False):events.append(dict(time=float(row['simulation_time']),vehicle=vehicle,acceleration=float(row['acceleration'])))
                    state[vehicle]=active
            assert len(events)==legacy and sum(0<=r['time']<840 for r in events)==old['emergency_braking']
            records.append(dict(case=old['case'],method=method,stage12_entries=old['emergency_braking'],
                all_recorded_legacy_entries=legacy,events_outside_stage12_window=[r for r in events if not 0<=r['time']<840],
                source_trajectory_sha256=metrics['source_sha256']['vehicle_trajectory.csv']))
    result.update(stage12_master_sha256=sha(master),stage12_window='0 <= time < 840 s',
        stage13_window='All retained physics-step records, including the final 840 s observation when present.',
        window_reconciliation=records,all_historical_counts_reconciled=True,source_sha256=sha(__file__))
    return result

def main():
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--reconcile-window',action='store_true');args=parser.parse_args()
    environment();memory_gate();methods={};differences=[];count=0
    if args.reconcile_window:
        path=EVIDENCE/'braking_continuity_audit.json';result=json.loads(path.read_text());assert result['complete'] and result['episodes']==552
        write(path,reconcile_window(result));print('Historical braking windows reconciled');return
    for path in (OUT/'canonical').glob('*/*/metrics.json'):
        if not path.with_name('complete.json').exists():continue
        m=json.loads(path.read_text());rows=read_rows(path.parent/'pair/controlled/vehicle_trajectory.csv');previous={};legacy=contiguous=0;examples=[]
        for r in rows:
            vid=r['vehicle_id'];t=float(r['simulation_time']);active=float(r['acceleration'])<=-4.4;old=previous.get(vid)
            legacy+=active and not (old and old[1])
            continuous=bool(old and abs(t-old[0]-.2)<1e-6)
            contiguous+=active and not (continuous and old[1])
            if active and old and old[1] and not continuous:examples.append(dict(vehicle=vid,previous_time=old[0],current_time=t))
            previous[vid]=(t,active)
        assert contiguous==m['emergency_brakes_le_4_4']
        method=methods.setdefault(m['method'],dict(episodes=0,legacy_entries=0,contiguous_entries=0))
        method['episodes']+=1;method['legacy_entries']+=legacy;method['contiguous_entries']+=contiguous;count+=1
        if legacy!=contiguous:differences.append(dict(case=m['case'],method=m['method'],legacy_entries=legacy,contiguous_entries=contiguous,gap_entries=examples))
    result=dict(complete=count==552,episodes=count,methods=methods,differences=differences,
        explanation='Stage 12 retains braking state across gaps in recorded vehicle presence. Stage 13 counts a new event when braking resumes after a missing physics sample, including collision teleports. Both use acceleration <= -4.4 m/s². The strict -3.0 threshold and per-step sample counts are separate metrics. No trajectory is changed.',source_sha256=sha(__file__))
    write(EVIDENCE/'braking_continuity_audit.json',reconcile_window(result))
    print('Canonical episodes audited:',count)

if __name__=='__main__':main()
