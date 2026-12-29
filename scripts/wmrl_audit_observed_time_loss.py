#!/usr/bin/env python3
"""Compare the observable prefix speed-deficit proxy with recorded current TL.

Only training teachers are read. Current/entry controlled measurements are
joined at the same clock; paired outcomes are labels for accounting only.
No native or future trajectory is an input, and no predictor is fitted here.
"""
from pathlib import Path
import argparse,csv,hashlib,json,sys
from concurrent.futures import ProcessPoolExecutor
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from src.wmrl import causal_features as C
from scripts.wmrl_atomic_json import write


def same_quantized_speed(token,recorded):
    """Overlap float16 normalized and three-decimal physical rounding cells."""
    q=np.float16(token)
    lower=(float(np.nextafter(q,np.float16(-np.inf)))+float(q))*7
    upper=(float(np.nextafter(q,np.float16(np.inf)))+float(q))*7
    return lower<=recorded+.0005+1e-7 and upper>=recorded-.0005-1e-7


def audit_pair(pair):
    pair=Path(pair);runtime=pair/'controlled/runtime'
    with np.load(runtime/'rl_transitions.npz') as z:
        x=z['tokens'].astype(np.float32);mask=z['mask'];ids=z['vid'];ctrl=z['controllable'];times=z['time']
    registry=json.loads((runtime/'rl_vehicle_ids.json').read_text())
    f=C.trajectory_prefix_features(x,mask,ids,ctrl,.4,terminal_only=True)
    first={};last={}
    for frame,slot in zip(*np.nonzero(mask)):
        vid=int(ids[frame,slot]);first.setdefault(vid,(frame,slot));last[vid]=(frame,slot)
    wanted={(registry[vid],int(round(float(times[frame])*5))):(vid,which)
        for which,frames in [('entry',first),('terminal',last)] for vid,(frame,_) in frames.items()}
    measured={}
    with (pair/'controlled/vehicle_trajectory.csv').open() as stream:
        for row in csv.DictReader(stream):
            key=(row['vehicle_id'],int(round(float(row['simulation_time'])*5)))
            if key not in wanted:continue
            vid,which=wanted[key];frame,slot=(first if which=='entry' else last)[vid]
            if abs(float(row['simulation_time'])-float(times[frame]))>1e-4:raise ValueError('Clock mismatch')
            # The replay stores normalized float16 speed; tolerate only its
            # known representation precision, not a different physical frame.
            if not same_quantized_speed(x[frame,slot,16],float(row['speed'])):
                raise ValueError('Different observation at matched clock')
            if (vid,which) in measured:raise ValueError('Duplicate observed clock')
            measured[vid,which]=float(row['time_loss'])
    with (pair/'paired_vehicle_deltas.csv').open() as stream:labels={r['vehicle_id']:r for r in csv.DictReader(stream)}
    rows=[]
    for vid,history in zip(f['ids'],f['history']):
        vid=int(vid);label=labels.get(registry[vid])
        if label is None:continue
        if first[vid]==last[vid]:
            # The same observation is both endpoints, never a future fill.
            measured[vid,'entry']=measured[vid,'terminal']
        observed=measured[vid,'terminal'];entry=measured[vid,'entry'];proxy=float(history[92]*10)
        rows.append(dict(role='icv' if label['vehicle_type']=='ICV' else 'hdv',
            current_time_loss=observed,entry_time_loss=entry,observed_increment=observed-entry,proxy_increment=proxy,
            proxy_error=proxy-(observed-entry),remaining_after_observation=float(label['controlled_time_loss'])-observed,
            paired_delta=float(label['time_loss_delta'])))
    names=('controlled/vehicle_trajectory.csv','controlled/runtime/rl_transitions.npz',
           'controlled/runtime/rl_vehicle_ids.json','paired_vehicle_deltas.csv')
    return dict(pair=str(pair),seed=int(pair.name.split('_')[1]),rows=rows,
        input_sha256={name:hashlib.sha256((pair/name).read_bytes()).hexdigest() for name in names})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--teachers',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=4);args=parser.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    allowed=set(range(1001,1025))|set(range(1049,1061))
    pairs=sorted(p for p in args.teachers.glob('f*/penetration_*/seed_*') if int(p.name.split('_')[1]) in allowed)
    if len(pairs)!=72 or {int(p.name.split('_')[1]) for p in pairs}!=allowed:raise ValueError('Complete 72 training teachers required')
    sources=[Path(__file__),ROOT/'src/wmrl/causal_features.py',ROOT/'src/env/state_reader.py',ROOT/'src/env/metric_collector.py']
    report=dict(status='running',source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        scope='72 existing training teachers, same-clock controlled measurements only; terminal/outcome accounting is not a predictor',
        observed_precision='CSV rounds current time_loss/speed to three decimals; normalized replay speed is float16; same-clock speed rounding intervals must overlap',
        development_used=False,blind_used=False,model_fitted=False,actor_trained=False,formal_acceptance_evaluated=False)
    write(args.output,report)
    try:
        with ProcessPoolExecutor(args.workers) as pool:results=list(pool.map(audit_pair,pairs))
    except BaseException as error:
        report.update(status='failed',error=repr(error));write(args.output,report);raise
    aggregate={}
    for role in ('icv','hdv'):
        rows=[r for p in results for r in p['rows'] if r['role']==role]
        errors=np.array([r['proxy_error'] for r in rows]);remaining=np.array([r['remaining_after_observation'] for r in rows])
        aggregate[role]=dict(vehicles=len(rows),proxy_increment_mae_s=float(np.abs(errors).mean()),
            proxy_increment_rmse_s=float(np.sqrt((errors**2).mean())),
            absolute_proxy_error_quantiles_s=np.quantile(np.abs(errors),[.5,.9,.99,1]).tolist(),
            entry_time_loss_quantiles_s=np.quantile([r['entry_time_loss'] for r in rows],[.5,.9,.99,1]).tolist(),
            remaining_time_loss_quantiles_s=np.quantile(remaining,[0,.5,.9,.99,1]).tolist())
    report.update(status='complete',aggregate=aggregate,results=results)
    if any(hashlib.sha256((ROOT/n).read_bytes()).hexdigest()!=h for n,h in report['source_sha256'].items()):raise ValueError('Source changed')
    write(args.output,report);print(json.dumps(aggregate),flush=True)


if __name__=='__main__':main()
