"""Plot the worst paired ICV offline; never selects an online control action."""
import argparse
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scene',type=Path)
    parser.add_argument('probe',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    paired=[r for r in rows(args.scene/'paired_vehicle_deltas.csv') if r['vehicle_type']=='ICV']
    worst=max(paired,key=lambda r:float(r['time_loss_delta']))
    vehicle=worst['vehicle_id']
    arms={name:[r for r in rows(args.scene/name/'vehicle_trajectory.csv') if r['vehicle_id']==vehicle]
          for name in ('controlled','native_baseline')}
    controls=[r for r in rows(args.scene/'controlled/control_modes.csv') if r['vehicle_id']==vehicle]
    events=[]
    for line in args.probe.open(encoding='utf-8'):
        r=json.loads(line)
        if r['event']=='drop_passage' and any(p['vehicle_id']==vehicle for p in r['removed_passages']):
            events.append(r)
    start=min(float(r['simulation_time']) for r in controls)-0.4
    entered={arm: min(float(r['simulation_time']) for r in data if r['inside_target_junction'].lower()=='true')
             for arm,data in arms.items()}
    end=entered['controlled']+1
    fig, axes=plt.subplots(3,1,sharex=True,figsize=(12,8),layout='constrained')
    colors={'controlled':'#b94b35','native_baseline':'#357ca5'}
    for arm,data in arms.items():
        data=[r for r in data if start<=float(r['simulation_time'])<=end]
        axes[0].plot([float(r['simulation_time']) for r in data],[float(r['speed']) for r in data],label=arm,color=colors[arm])
        approaching=[r for r in data if r['distance_to_stop_line']]
        axes[1].plot([float(r['simulation_time']) for r in approaching],
                     [float(r['distance_to_stop_line']) for r in approaching],color=colors[arm])
    reserved=[r for r in controls if r['grant_reserved_entry_time']
              and start <= float(r['simulation_time']) <= end]
    axes[2].plot([float(r['simulation_time']) for r in reserved],
                 [float(r['grant_reserved_entry_time'])-float(r['simulation_time']) for r in reserved],
                 color='#795ca6',label='Reserved entry time minus current time')
    for i,event in enumerate(events):
        for ax in axes:
            ax.axvline(event['simulation_time'],color='#bc3939',alpha=.4,linewidth=.7)
        axes[2].scatter(event['simulation_time'],0,color='#bc3939',marker='x',
                        label='Reservation removed (including cascade)' if i==0 else None)
    for arm,t in entered.items():
        for ax in axes:
            ax.axvline(t,color=colors[arm],linestyle='--',alpha=.8)
    axes[0].axhspan(0,2,color='#e8cd83',alpha=.22,label='Low speed: below 2 m/s')
    axes[0].set_ylabel('Speed (m/s)');axes[0].legend(loc='upper right')
    axes[1].set_ylabel('Distance to stop line (m)')
    axes[2].set_ylabel('Time to reserved entry (s)');axes[2].set_xlabel('Simulation time (s)')
    axes[2].legend(loc='upper right');axes[2].axhline(0,color='grey',linewidth=.7)
    for ax in axes:
        ax.grid(alpha=.2);ax.set_xlim(start,end)
    fig.suptitle(f"Offline tail example: {vehicle}; paired time loss +{float(worst['time_loss_delta']):.2f}s\n"
                 "Vertical red lines: revoked reservations. Dashed lines: actual junction entry.")
    args.output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(args.output.with_suffix('.png'),dpi=170)
    fig.savefig(args.output.with_suffix('.svg'))
    args.output.with_suffix('.json').write_text(json.dumps({'selected_vehicle':worst,
        'actual_entry_times':entered,'reservation_drop_times':[r['simulation_time'] for r in events],
        'interpretation':'Offline diagnosis, not proof that an alternative service order was safe.'},indent=2),encoding='utf-8')
    print(args.output.with_suffix('.png'))


if __name__=='__main__':
    main()
