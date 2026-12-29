"""Offline illustration of a resolved tail that stays above 80% of 13.89 m/s."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from compare_control_candidates import read_scene, is_tail


def trajectories(path, ids):
    rows = {v:[] for v in ids}
    with path.open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            vid = row['vehicle_id']
            if vid not in ids:
                continue
            distance = row['distance_to_stop_line']
            if row['inside_target_junction'].lower() == 'true' or distance and 0 <= float(distance) <= 150:
                rows[vid].append((float(row['simulation_time']), float(row['speed'])))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('baseline',type=Path)
    p.add_argument('candidate',type=Path)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    before,after=read_scene(a.baseline),read_scene(a.candidate)
    ids={v for v in before if is_tail(before[v]) and not is_tail(after[v])}
    candidate_path=a.candidate/'controlled/vehicle_trajectory.csv'
    candidate=trajectories(candidate_path,ids)
    eligible=[v for v in ids if candidate[v] and min(s for _,s in candidate[v])>=.8*13.89]
    if not eligible:
        raise RuntimeError('No resolved tail meets the fixed rolling illustration criteria')
    vid=max(eligible,key=lambda v:float(before[v]['time_loss_delta'])-float(after[v]['time_loss_delta']))
    paths=[a.baseline/'controlled/vehicle_trajectory.csv',candidate_path,
           a.baseline/'native_baseline/vehicle_trajectory.csv']
    labels=['Historical controller','Execution recovery candidate','Native reference']
    colors=['#bd593b','#007f8b','#797979']
    fig,ax=plt.subplots(figsize=(9,4.1),layout='constrained')
    for path,label,color in zip(paths,labels,colors):
        rows=trajectories(path,{vid})[vid]
        ax.plot([t for t,_ in rows],[s for _,s in rows],label=label,color=color,lw=2)
    ax.axhline(.8*13.89,color='#bbbbbb',ls=':',lw=1)
    ax.set(xlabel='Simulation time (s)',ylabel='Speed (m/s)',ylim=(0,15),
        title='Observed example: a previous stop becomes a rolling passage\n'
              f"Time-loss increment: {float(before[vid]['time_loss_delta']):.2f} s → {float(after[vid]['time_loss_delta']):.2f} s")
    ax.grid(alpha=.2);ax.legend()
    a.output.mkdir(parents=True,exist_ok=False)
    for ext in ('png','svg'):
        fig.savefig(a.output/f'recovered_rolling_case.{ext}',dpi=170)
    sources=[*paths,a.baseline/'paired_vehicle_deltas.csv',a.candidate/'paired_vehicle_deltas.csv']
    evidence=dict(vehicle_id=vid,offline_selection_only=True,
        selection='Largest loss reduction among resolved ICV tails with candidate minimum zone speed >= 80% of 13.89 m/s',
        minimum_candidate_speed_mps=min(s for _,s in candidate[vid]),baseline=before[vid],candidate=after[vid],
        source_sha256={str(path.resolve()):hashlib.sha256(path.read_bytes()).hexdigest() for path in sources},
        limitation='One selected example, not evidence that the candidate passed safety or full acceptance. No IDs/native outcomes are used by online control.')
    (a.output/'evidence.json').write_text(json.dumps(evidence,ensure_ascii=False,indent=2),encoding='utf-8')
    print(vid,evidence['minimum_candidate_speed_mps'])


if __name__=='__main__':
    main()
