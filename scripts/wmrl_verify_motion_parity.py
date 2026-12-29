#!/usr/bin/env python3
"""Check unchanged v7 through v11 complete forecasts in isolated source trees."""
from pathlib import Path
import argparse,hashlib,json,os,pickle,subprocess,sys
import numpy as np


def collect(code,model,window,arrival,output):
    sys.path.insert(0,str(code.resolve()))
    import jax,jax.numpy as jnp
    from src.wmrl import rssm as M,rssm_training as T,population_rollout as P
    wm=pickle.loads(model.read_bytes());p=wm['params']
    if 'noncooperative_obstacles_v1' in p:raise ValueError('Parity requires unchanged v7 through v11 weights')
    with np.load(window) as z:
        b={k:z[k].astype(np.int32 if k.endswith(('lane','vid')) else np.float32)[:,None] for k in z.files}
    with np.load(arrival) as z:ar={k:z[k] for k in z.files}
    b['canonical_lane']=np.ones(b['mask'].shape[:2],np.float32)
    p,b,ar=jax.tree.map(jnp.asarray,(p,b,ar));mean=jnp.asarray(wm['mean']);scale=jnp.asarray(wm['scale'])
    states,stats=jax.jit(lambda:T.posterior(p,b,mean,scale,jax.random.key(991)))()
    values={'states':states,'stats':stats}
    one_kwargs={'motion_distance':b['x'][7,...,15]} if 'cumulative_motion_v1' in p else {}
    if 'recorded_clock_v1' in p:one_kwargs['recorded_clock']=b['x'][7,...,27]>0
    values['one']=jax.jit(lambda:T.predicted_frame(p,(states[0][7],states[1][7]),b['x'][7],b['mask'][7],mean,scale,.4,action=b['action'][7],**one_kwargs))()
    values['cohort']=jax.jit(lambda:T.fixed_cohort_rollout(p,states,b,mean,scale,7,20,.4,exact_projection_gradients=True))()
    for sampled in (False,True):
        values['population_'+str(sampled)]=jax.jit(lambda:P.rollout(p,ar,states,b,mean,scale,jax.random.key(992),start=7,horizon=20,stochastic_dynamics=sampled))()
    output_values={str(i):np.asarray(x) for i,x in enumerate(jax.tree.leaves(values))}
    if not all(np.isfinite(x).all() for x in output_values.values()):raise ValueError('Nonfinite parity output')
    np.savez_compressed(output,**output_values)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--baseline-code',type=Path);ap.add_argument('--models',type=Path,nargs='+',required=True)
    ap.add_argument('--window',type=Path,required=True);ap.add_argument('--arrival',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True);ap.add_argument('--child-code',type=Path);a=ap.parse_args()
    if a.child_code:collect(a.child_code,a.models[0],a.window,a.arrival,a.output);return
    if a.output.exists():raise FileExistsError(a.output)
    a.output.mkdir(parents=True);root=Path(__file__).resolve().parents[1];reports=[]
    for index,model in enumerate(a.models):
        for label,code in [('baseline',a.baseline_code),('candidate',root)]:
            subprocess.run([sys.executable,str(Path(__file__).resolve()),'--child-code',str(code),'--models',str(model),
                '--window',str(a.window),'--arrival',str(a.arrival),'--output',str(a.output/f'{index}_{label}.npz')],check=True,env=os.environ)
        with np.load(a.output/f'{index}_baseline.npz') as x,np.load(a.output/f'{index}_candidate.npz') as y:
            if set(x.files)!=set(y.files):raise ValueError('Forecast schema mismatch')
            mismatch=[k for k in x.files if x[k].dtype!=y[k].dtype or x[k].shape!=y[k].shape or x[k].tobytes()!=y[k].tobytes()]
            reports.append(dict(model=str(model),sha256=hashlib.sha256(model.read_bytes()).hexdigest(),arrays=len(x.files),mismatches=mismatch))
        if mismatch:raise ValueError('Legacy forecast values changed')
    report=dict(all_arrays_byte_equal=True,models=reports,scope='Complete posterior, one-step physical projection, H20 fixed-cohort and deterministic/stochastic arrival forecasts',
        source_sha256={label:{str(p.relative_to(code)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((code/'src/wmrl').glob('*.py'))}
                       for label,code in [('baseline',a.baseline_code),('candidate',root)]})
    (a.output/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(reports),flush=True)


if __name__=='__main__':main()
