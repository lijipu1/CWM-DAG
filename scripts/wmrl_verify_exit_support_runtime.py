#!/usr/bin/env python3
"""Run complete original teacher episodes through the fixed exit-support model.

This checks deployment compatibility, not model quality or learned control gain.
Use predeclared training scenes, complete paired episodes and every replay array.
The world model is not trained and historical/default artifacts are untouched.
"""
from pathlib import Path
import copy
import argparse,hashlib,json,os,pickle,subprocess,sys,time
import numpy as np
import yaml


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
    ap.add_argument('--code',type=Path,required=True)
    ap.add_argument('--model',type=Path,required=True)
    ap.add_argument('--teachers',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    a.output.mkdir(parents=True)
    sys.path.insert(0,str(a.code.resolve()))
    from src.wmrl import rssm as M,causal_rewards as C
    model=pickle.loads(a.model.read_bytes());C.validate(model['params'])
    if not M.uses_path_progress(model['params']):raise ValueError('Complete path-memory model required')
    if not M.uses_exit_support(model['params']):raise ValueError('Explicit complete v14 exit-support model required')
    actor=M.init_actor(61119,lane_geometry=True,noncooperative_obstacles=True)
    if np.any(actor['a_mu_w']) or np.any(actor['a_mu_b']):raise ValueError('Zero residual mean required')
    policy=a.output/'zero_residual_v14.npz'
    M.export(policy,model,actor,dict(scope='deployment migration check only',model_qualified=False,
                                  formal_acceptance_evaluated=False,actor_trained=False))
    if 'jax' in sys.modules:raise RuntimeError('NumPy deployment unexpectedly imported JAX')
    sources=[Path(__file__).resolve(),a.code/'scripts/run_conflict_gap_matrix.py',
             *sorted((a.code/'src/wmrl').glob('*.py')),
             a.code/'src/control/conflict_gap_controller.py',a.code/'src/evaluation/paired_penetration.py',
             a.code/'configs/historical_v348.yaml',a.model,policy,policy.with_suffix('.json')]
    protocol=dict(status='running',scope=__doc__,started_at=time.time(),
        source_sha256={str(p.resolve()):sha(p) for p in sources},scenes=[],results=[],
        actor_trained=False,formal_acceptance_evaluated=False,default_policy_replaced=False)
    def save():
        target=a.output/'runtime_verification.json';temporary=target.with_suffix('.tmp')
        temporary.write_text(json.dumps(protocol,indent=2,allow_nan=False)+'\n');temporary.replace(target)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    for flow,penetration in ((1000,.4),(1400,.6)):
        original=a.teachers/f'f{flow}';spec_path=original/'run_spec.json'
        spec=json.loads(spec_path.read_text());seed=1001
        if seed not in spec['seeds'] or penetration not in spec['penetrations']:
            raise ValueError('Missing predeclared original teacher scene')
        cfg=dict(spec['gap_config'])
        if cfg['rl_policy_path'] is not None or cfg['rl_explore_std'] or cfg['rl_explore_gate']:
            raise ValueError('Reference teacher is not the zero-residual control')
        cfg['rl_policy_path']=str(policy.resolve())
        config=a.output/f'gap_f{flow}.yaml';config.write_text(yaml.safe_dump(cfg,sort_keys=True))
        destination=a.output/f'f{flow}'
        command=[sys.executable,str(a.code/'scripts/run_conflict_gap_matrix.py'),
                 '--output',str(destination.resolve()),'--output-root',str(a.output.resolve()),
                 '--curriculum-config',spec['curriculum_config'],'--gap-config',str(config.resolve()),
                 '--target-flow',str(flow),'--penetrations',str(penetration),'--seeds',str(seed),
                 '--workers','1','--isolate-episodes']
        protocol['source_sha256'].update({str(spec_path.resolve()):sha(spec_path),str(config.resolve()):sha(config)})
        protocol['scenes'].append(dict(flow=flow,penetration=penetration,seed=seed,command=command,
                                      reference=str(original.resolve())))
    save()
    try:
        for scene in protocol['scenes']:
            flow=scene['flow'];pen=round(100*scene['penetration']);seed=scene['seed']
            with (a.output/f'f{flow}.log').open('w') as log:
                subprocess.run(scene['command'],cwd=a.code,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
            relative=Path(f'penetration_{pen:03d}')/f'seed_{seed}'
            old=Path(scene['reference'])/relative;new=a.output/f'f{flow}'/relative
            compared=[]
            for name in ('paired_vehicle_deltas.csv','native_baseline/vehicle_summary.csv',
                         'controlled/vehicle_summary.csv','native_baseline/vehicle_trajectory.csv',
                         'controlled/vehicle_trajectory.csv','controlled/runtime/rl_vehicle_ids.json'):
                left,right=old/name,new/name
                if left.read_bytes()!=right.read_bytes():raise ValueError('Full episode bytes differ: '+str(right))
                compared.append(dict(file=name,sha256=sha(left),byte_equal=True))
                protocol['source_sha256'][str(left.resolve())]=sha(left)
            left_path=old/'controlled/runtime/rl_transitions.npz';right_path=new/'controlled/runtime/rl_transitions.npz'
            arrays=[]
            with np.load(left_path) as left,np.load(right_path) as right:
                if set(left.files)!=set(right.files):raise ValueError('Replay schema changed')
                for name in left.files:
                    x,y=left[name],right[name]
                    if x.shape!=y.shape or x.dtype!=y.dtype or x.tobytes()!=y.tobytes():
                        raise ValueError('Full replay differs: '+name)
                    arrays.append(dict(name=name,shape=x.shape,dtype=str(x.dtype),byte_equal=True))
                if np.any(right['action']) or np.any(right['action_mean']):raise ValueError('Nonzero action in migration test')
                frames=len(left['time']);observations=int(left['mask'].sum())
            protocol['source_sha256'][str(left_path.resolve())]=sha(left_path)
            before=comparable_outcomes(json.loads((old/'paired_comparison.json').read_text()),old)
            after=comparable_outcomes(json.loads((new/'paired_comparison.json').read_text()),new)
            fields=('controlled','native','efficiency_delta','safety_delta','paired_delta',
                    'no_regression_passed','paired_supervision_passed','eligible_for_aggregate')
            for name in fields:
                if before[name]!=after[name]:raise ValueError('Complete paired outcome differs: '+name)
            protocol['results'].append(dict(flow=flow,penetration=scene['penetration'],seed=seed,
                frames=frames,observations=observations,files=compared,arrays=arrays,
                compared_outcomes=list(fields),all_equal=True,learned_performance_claimed=False))
            save();print(json.dumps(dict(flow=flow,frames=frames,observations=observations,all_equal=True)),flush=True)
        for path,digest in protocol['source_sha256'].items():
            if sha(path)!=digest:raise ValueError('Verification source changed: '+path)
        protocol.update(status='complete',finished_at=time.time());save()
    except BaseException as error:
        protocol.update(status='failed',error=repr(error),finished_at=time.time());save();raise


if __name__=='__main__':main()
