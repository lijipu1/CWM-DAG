#!/usr/bin/env python3
"""Measure whether wrongly absent origins receive a path-position gradient.

Use the exact eight fitting batches, full H20 model, common random keys and
half deterministic/half sampled prior. Decompose the new joint position loss
into present and deleted branch contributions. Group membership is descriptive
and stopped. No labels enter forecasts, no gradient surrogate or update is used.
An exact zero derivative here concerns this position objective only, never the
separate survival likelihood or all training objectives.
"""
from pathlib import Path
import argparse,gc,hashlib,json,os,pickle,sys
import numpy as np


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('code','model','protocol','reference-probe','output'):ap.add_argument('--'+name,type=Path,required=True)
    a=ap.parse_args()
    for k,v in vars(a).items():setattr(a,k,v.resolve())
    if a.output.exists():raise FileExistsError(a.output)
    if os.environ.get('JAX_PLATFORMS')!='cpu':raise ValueError('CPU-only diagnostic required')
    sys.path.insert(0,str(a.code))
    from scripts.wmrl_atomic_json import write
    from src.wmrl import action_response as R,response_sampling as S,causal_rewards as C
    import jax,jax.numpy as jnp
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();load=lambda p:json.loads(Path(p).read_text())
    proof=load(a.reference_probe);protocol=load(a.protocol)
    if proof['status']!='complete' or len(proof['batches'])!=8:raise ValueError('Complete original eight-batch proof required')
    if any(sha(p)!=h for p,h in proof['source_sha256'].items()):raise ValueError('Reference inputs changed')
    if proof['source_sha256'].get(str(a.model))!=sha(a.model):raise ValueError('Different initial model')
    if Path(R.__file__).resolve()!=a.code/'src/wmrl/action_response.py':raise ValueError('Wrong inference tree')
    files=[Path(__file__).resolve(),a.model,a.protocol,a.reference_probe,a.code/'scripts/wmrl_atomic_json.py',*sorted((a.code/'src/wmrl').glob('*.py'))]
    hashes={str(p):sha(p) for p in files}
    result=dict(status='preparing',scope=__doc__,source_sha256=hashes,batches=[],model_updated=False,actor_trained=False,joint_qualified=False)
    save=lambda:write(a.output,result)
    save()
    try:
        rows=[];held=set(protocol['response_held_training_seeds'])
        for source in protocol['sources']['responses']+protocol['sources']['additional_training_responses']:
            pool,manifest=R.load(source,'train',path_progress=True,exit_support=True)
            if manifest!=protocol['response_manifest'][source]:raise ValueError('Complete response population changed')
            rows.extend(r for r in pool if r['metadata']['seed'] not in held)
        if len(rows)!=4144:raise ValueError('Complete fitting pool required')
        sampling=S.training_statistics(rows,20);motion=R.motion_effect_normalization(rows,20)
        statistics=R.inside_path_effect_statistics(rows,20);path_scale=jnp.asarray(statistics['scale'])
        for got,expected in [(sampling,protocol['response_sampling']),(statistics,protocol['inside_path_effect_statistics'])]:
            if {k:np.asarray(v).tolist() for k,v in got.items()}!=expected:raise ValueError('Original statistics changed')
        if motion.tolist()!=protocol['motion_effect_normalization']:raise ValueError('Original motion scale changed')
        rng=np.random.default_rng(88433);batches=[]
        for i in range(8):
            ix,importance=S.sample(rng,len(rows),sampling['active_indices'],8)
            if [rows[int(j)]['metadata'] for j in ix]!=proof['batches'][i]['cases']:raise ValueError('Original batch changed')
            b=R.sample(rows,ix);b.update(sampling_importance=importance,loss_denominators=sampling['mean_denominators']);batches.append(b)
        del rows,pool;gc.collect()
        wm=pickle.loads(a.model.read_bytes());C.validate(wm['params'])
        p=jax.tree.map(jnp.asarray,wm['params']);mean=jnp.asarray(wm['mean']);scale=jnp.asarray(wm['scale'])
        def partitions(p,b,key):
            truth=R.observed_progress_targets(b,20)[...,0]
            actual=b['target_x'][1:21];alive=b['target_alive'][1:21]
            known=b['prefix_progress'][-1,...,1]>.5
            inside=b['prefix_mask'][-1][None]*alive[:,0]*alive[:,1]*known[None]*(actual[:,0,...,18]>.5)*(actual[:,1,...,18]>.5)
            totals=jnp.zeros(4)
            for stochastic in (False,True):
                forecast=R.response_predictions(p,b,mean,scale,key,20,stochastic,protocol['motion_recovery'],True)
                progress=forecast['progress'];error=2*((progress[...,0]-truth)/path_scale[:,None,None,None])**2
                deleted=jax.lax.stop_gradient(progress[...,1]<=.5)
                both=deleted[:,0]&deleted[:,1]
                values=jnp.stack([error.sum(1),(error*deleted).sum(1),(error*(~deleted)).sum(1),error.sum(1)*both],-1)
                for t in range(20):
                    for group in range(4):
                        totals=totals.at[group].add(.5/20*S.population_mean(values[t,...,group],inside[t],b['sampling_importance'],b['loss_denominators'][3,t],jnp))
            return totals
        def scalar(p,b,key):
            terms=partitions(p,b,key)
            return terms[1],terms
        probe=jax.jit(jax.value_and_grad(scalar,has_aux=True))
        def reference(p,b,key):
            metrics=[]
            for stochastic in (False,True):
                _,m=R.response_loss(p,b,mean,scale,key,20,stochastic,protocol['motion_recovery'],motion,True,
                    absolute_motion_weight=1.,path_position_weight=1.,path_effect_scale=path_scale,path_common_weight=1.)
                metrics.append(m['inside_path_effect']+m['inside_path_common'])
            return .5*(metrics[0]+metrics[1])
        evaluate=jax.jit(reference)
        result['status']='probing';save()
        for i,b in enumerate(batches):
            key=jax.random.key(88433+i);((_,values),gradient)=jax.device_get(probe(p,b,key));ref=float(evaluate(p,b,key))
            np.testing.assert_allclose(values[0],ref,rtol=2e-6,atol=1e-7)
            np.testing.assert_allclose(values[1]+values[2],values[0],rtol=2e-6,atol=1e-7)
            nonzero={k:int(np.count_nonzero(v)) for k,v in gradient.items() if np.any(v!=0)}
            if nonzero:raise ValueError('Deleted branch has a nonzero position gradient; report requires reassessment: '+str(nonzero))
            row=dict(batch=i,joint_position=float(values[0]),deleted_branch_loss=float(values[1]),present_branch_loss=float(values[2]),
                both_branches_deleted_loss=float(values[3]),deleted_gradient_arrays=len(gradient),deleted_gradient_nonzero_elements=0,
                original_joint_metric_reproduced=True,cases=proof['batches'][i]['cases'])
            result['batches'].append(row);save();print(json.dumps({k:v for k,v in row.items() if k!='cases'}),flush=True)
        totals={k:float(np.mean([r[k] for r in result['batches']])) for k in ('joint_position','deleted_branch_loss','present_branch_loss','both_branches_deleted_loss')}
        totals['deleted_loss_fraction']=totals['deleted_branch_loss']/totals['joint_position']
        totals['both_deleted_loss_fraction']=totals['both_branches_deleted_loss']/totals['joint_position']
        if any(sha(p)!=h for p,h in hashes.items()):raise ValueError('Frozen input changed')
        result.update(status='complete',summary=totals);save();print(json.dumps(totals),flush=True)
    except BaseException as error:
        result.update(status='failed',error=repr(error));save();raise


if __name__=='__main__':main()
