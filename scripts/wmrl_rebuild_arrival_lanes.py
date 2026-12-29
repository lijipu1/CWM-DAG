#!/usr/bin/env python3
"""Rebuild only empirical entry lanes from physical replay registries.

Assert every entry raw state/control/count and every learned rate weight is
unchanged. Episode-local lane integers must never enter cross-episode births.
"""
from pathlib import Path
import argparse,json,hashlib,sys,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from src.wmrl import arrivals as A


def entries(path):
    path=Path(path);runtime=path/'controlled/runtime'
    contract=json.loads((runtime/'rl_contract.json').read_text());lookup=A.canonical_lane_lookup(contract['lane_ids'])
    with np.load(runtime/'rl_transitions.npz') as z:
        frame,slot=np.nonzero(z['mask']);ids=z['vid'][frame,slot]
        _,first=np.unique(ids,return_index=True);first=np.sort(first);keep=frame[first]>0
        frame=frame[first][keep];slot=slot[first][keep]
        return dict(bank_raw=z['tokens'][frame,slot].astype(np.float32),bank_ctrl=z['controllable'][frame,slot],
                    bank_lane=lookup[z['lane'][frame,slot]])


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--data',type=Path,required=True)
    ap.add_argument('--model',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    a.output.mkdir(parents=True)
    with np.load(a.model) as z:old={k:z[k] for k in z.files}
    paths=sorted(p for p in a.data.glob('*/f*/penetration_*/seed_*') if int(p.name.split('_')[1]) in set(range(1001,1025))|set(range(1049,1061)))
    if len(paths)!=1728:raise ValueError('Full training pool required')
    with ProcessPoolExecutor(4,mp_context=mp.get_context('spawn')) as pool:rows=list(pool.map(entries,map(str,paths),chunksize=4))
    data={k:np.concatenate([r[k] for r in rows]) for k in rows[0]};groups=A.groups(data['bank_raw'])
    bank={k:np.zeros_like(old[k]) for k in data}
    for group,count in enumerate(old['bank_count']):
        ix=groups==group
        if int(ix.sum())!=count:raise AssertionError('Entry count changed')
        for k,v in data.items():bank[k][group,:count]=v[ix]
    for name in ('bank_raw','bank_ctrl'):
        if not np.array_equal(bank[name],old[name]):raise AssertionError('Non-lane entry data changed')
    result={**old,**bank,'lane_schema':np.array(1,np.int32)};A.validate_model(result)
    np.savez_compressed(a.output/'arrival_model.npz',**result)
    report=dict(parent_sha256=hashlib.sha256(a.model.read_bytes()).hexdigest(),physical_lanes=A.physical_lanes(),
        episodes=len(paths),entries=len(groups),raw_control_counts_unchanged=True,rate_parameters_unchanged=True,
        lane_schema=1,revalidation_required=True)
    (a.output/'lane_repair.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)


if __name__=='__main__':main()
