#!/usr/bin/env python3
"""Finish the predeclared deployment check after a report-path-only mismatch.

Retain the failed original report. Normalize only the four independently
validated SSM artifact paths; every measured outcome and replay byte stays exact.
"""
from pathlib import Path
import argparse,copy,hashlib,json,os,subprocess,sys,time
import numpy as np


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def comparable_outcomes(report,pair):
    result=copy.deepcopy(report)
    for role,directory in (('controlled','controlled'),('native','native_baseline')):
        expected=pair/directory/'ssm.xml'
        if not expected.is_file():raise ValueError('Missing full SSM artifact')
        safety=result[role]['surrogate_safety']
        for holder in (safety,safety['raw_sumo_ssm']):
            if Path(holder['source_file']).resolve()!=expected.resolve():
                raise ValueError('Unexpected SSM artifact path')
            holder['source_file']=str(expected.relative_to(pair))
    return result


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--failed',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    original=json.loads(a.failed.read_text());root=a.failed.parent
    if original['status']!='failed' or original['error']!="ValueError('Complete paired outcome differs: controlled')":
        raise ValueError('Not the supported report-path failure')
    for path,digest in original['source_sha256'].items():
        if sha(path)!=digest:raise ValueError('Original runtime input changed: '+path)
    scenes=original['scenes']
    if [(s['flow'],s['penetration'],s['seed']) for s in scenes]!=[(1000,.4,1001),(1400,.6,1001)]:
        raise ValueError('Original complete scene plan changed')
    runner=next(Path(p) for p in original['source_sha256'] if p.endswith('/scripts/run_conflict_gap_matrix.py'))
    code=runner.parents[1]
    report=dict(status='running',scope=__doc__,failed_report=str(a.failed.resolve()),
        failed_report_sha256=sha(a.failed),source_sha256={str(Path(__file__).resolve()):sha(__file__),
        **original['source_sha256']},results=[],actor_trained=False,formal_acceptance_evaluated=False)
    def save():
        temporary=a.output.with_suffix('.tmp');temporary.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        temporary.replace(a.output)
    save();env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    try:
        for index,scene in enumerate(scenes):
            flow=scene['flow'];destination=root/f'f{flow}'
            if index==1:
                if destination.exists():raise FileExistsError(destination)
                if Path(scene['command'][1]).resolve()!=runner.resolve():raise ValueError('Unexpected original runner')
                with (root/f'f{flow}.log').open('w') as log:
                    subprocess.run(scene['command'],cwd=code,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
            matrix=json.loads((destination/'paired_matrix_report.json').read_text())
            if matrix['failures'] or not matrix['pair_count_complete'] or matrix['completed_pair_count']!=1:
                raise ValueError('Incomplete paired episode')
            relative=Path(f"penetration_{round(100*scene['penetration']):03d}")/f"seed_{scene['seed']}"
            old=Path(scene['reference'])/relative;new=destination/relative
            files=[]
            for name in ('paired_vehicle_deltas.csv','native_baseline/vehicle_summary.csv',
                         'controlled/vehicle_summary.csv','native_baseline/vehicle_trajectory.csv',
                         'controlled/vehicle_trajectory.csv','controlled/runtime/rl_vehicle_ids.json'):
                if (old/name).read_bytes()!=(new/name).read_bytes():raise ValueError('Full episode bytes differ: '+name)
                files.append(dict(file=name,sha256=sha(old/name),byte_equal=True))
                report['source_sha256'][str((old/name).resolve())]=sha(old/name)
            arrays=[]
            with np.load(old/'controlled/runtime/rl_transitions.npz') as left,np.load(new/'controlled/runtime/rl_transitions.npz') as right:
                if set(left.files)!=set(right.files):raise ValueError('Replay schema changed')
                for name in left.files:
                    x,y=left[name],right[name]
                    if x.shape!=y.shape or x.dtype!=y.dtype or x.tobytes()!=y.tobytes():raise ValueError('Full replay differs: '+name)
                    arrays.append(dict(name=name,shape=x.shape,dtype=str(x.dtype),byte_equal=True))
                if np.any(right['action']) or np.any(right['action_mean']):raise ValueError('Nonzero request')
                frames=len(left['time']);observations=int(left['mask'].sum())
            before=comparable_outcomes(json.loads((old/'paired_comparison.json').read_text()),old)
            after=comparable_outcomes(json.loads((new/'paired_comparison.json').read_text()),new)
            fields=('controlled','native','efficiency_delta','safety_delta','paired_delta',
                    'no_regression_passed','paired_supervision_passed','eligible_for_aggregate')
            for name in fields:
                if before[name]!=after[name]:raise ValueError('Complete numerical outcome differs: '+name)
            report['results'].append(dict(flow=flow,penetration=scene['penetration'],seed=scene['seed'],
                frames=frames,observations=observations,files=files,arrays=arrays,compared_outcomes=list(fields),
                all_equal=True,learned_performance_claimed=False,completed_episode_reused=index==0))
            save();print(json.dumps(dict(flow=flow,frames=frames,observations=observations,all_equal=True)),flush=True)
        for path,digest in report['source_sha256'].items():
            if sha(path)!=digest:raise ValueError('Runtime verification input changed: '+path)
        if sha(a.failed)!=report['failed_report_sha256']:raise ValueError('Original failure overwritten')
        report.update(status='complete',finished_at=time.time());save()
    except BaseException as error:
        report.update(status='failed',error=repr(error),finished_at=time.time());save();raise


if __name__=='__main__':main()
