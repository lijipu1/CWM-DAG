#!/usr/bin/env python3
"""Separate integrated predicted motion from cumulative distance-head effects."""
from pathlib import Path
import argparse,hashlib,json,os,pickle,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE','false')
import numpy as np
from scripts.wmrl_audit_integrated_response import integrated_distance


def distribution(values):
    x=np.concatenate(values);v=np.abs(x)
    return dict(contexts=len(x),mean=float(x.mean()),mae=float(v.mean()),
        absolute_quantiles=np.quantile(v,[.5,.95,.99,1]).tolist(),
        fraction_abs_at_least_0_3999_m=float((v>=.3999).mean()))


def error_decomposition(predicted,integrated,truth,valid):
    original=predicted-truth;physical=integrated-truth;residual=predicted-integrated
    result=np.array([valid.sum(),(original**2*valid).sum(),(physical**2*valid).sum(),
        (residual**2*valid).sum(),(2*physical*residual*valid).sum(),(truth**2*valid).sum()],np.float64)
    np.testing.assert_allclose(result[1],result[2]+result[3]+result[4],atol=1e-8,rtol=1e-8)
    return result


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model',type=Path,required=True);ap.add_argument('--responses',type=Path,nargs='+',required=True)
    ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    from src.wmrl import action_response as R
    import jax
    data=a.model.read_bytes();model=pickle.loads(data);held={1006,1012,1018,1024,1054,1060}
    sources=[Path(__file__),ROOT/'scripts/wmrl_audit_integrated_response.py',*sorted((ROOT/'src/wmrl').glob('*.py'))]
    hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    @jax.jit
    def predict(b,key):
        v=R.response_predictions(model['params'],b,model['mean'],model['scale'],key,20,False,exact_projection_gradients=True)
        return {k:v[k] for k in ('raw','motion_distance') if k in v}
    report=dict(model_sha256=hashlib.sha256(data).hexdigest(),source_sha256=hashes,manifests={},results={},
        scope='Full fitting and intervention-held pools; deterministic prior; offline accounting only. Integrated prediction is not a causal rerollout or qualified alternative model.',
        actor_trained=False,formal_acceptance_evaluated=False)
    for root in a.responses:
        rows,report['manifests'][str(root)]=R.load(root,'train')
        for label,is_held in [('fitting',False),('intervention_held',True)]:
            cases=[r for r in rows if (r['metadata']['seed'] in held)==is_held]
            totals=np.zeros(6);missing=0;missing_error=0.;real=[];predicted=[];projected=[];explicit=[];cap_differences=[]
            for i in range(0,len(cases),4):
                b=R.sample(cases,np.arange(i,min(i+4,len(cases))))
                forecast=jax.device_get(predict(b,jax.random.key(19511+i)))
                p=np.asarray(forecast['raw']);x=b['target_x'].astype(np.float64)
                # Initial observations are common; future labels only diagnose.
                joined=np.concatenate([x[:1],p.astype(np.float64)])
                integral=integrated_distance(joined);true_integral=integrated_distance(x)
                # The executed transition also caps per-step travel by reachable
                # speed. Keep that projection separate from the distance head.
                vmax=np.minimum(np.clip(joined[:-1,...,16]*14,0,16.8)+1.2,16.8)
                travel=np.clip(.4*joined[1:,...,16]*14-.04*joined[1:,...,17]*3,0,vmax*.4)
                executed=np.maximum(joined[0,...,15]*100-np.cumsum(travel,axis=0),0)
                valid=b['prefix_mask'][-1]*b['target_alive'][20,0]*b['target_alive'][20,1]
                known=(p[...,12:15].sum(-1)>.5).all((0,1));kept=valid*known
                truth=(x[20,1,:, :,15]-x[20,0,:, :,15])*100
                output=(p[19,1,...,15].astype(np.float64)-p[19,0,...,15])*100
                integrated=integral[19,1]-integral[19,0]
                totals+=error_decomposition(output,integrated,truth,kept)
                missing+=int((valid*(1-known)).sum());missing_error+=float(((output-truth)**2*valid*(1-known)).sum())
                all_valid=np.broadcast_to(valid[None]>0,x[20,...,15].shape)
                real.append((x[20,...,15]*100-true_integral[19])[all_valid])
                known_valid=np.broadcast_to(kept[None]>0,p[19,...,15].shape)
                predicted.append((p[19,...,15].astype(np.float64)*100-integral[19])[known_valid])
                projected.append((p[19,...,15].astype(np.float64)*100-executed[19])[known_valid])
                cap_differences.append((executed[19]-integral[19])[known_valid])
                if 'motion_distance' in forecast:
                    explicit.append((p[19,...,15].astype(np.float64)*100-np.asarray(forecast['motion_distance'])[19].astype(np.float64)*100)[known_valid])
            keys=('known_prediction_contexts','original_effect_squared_error','integrated_motion_effect_squared_error',
                  'distance_residual_effect_squared','cross_error','zero_effect_squared_error')
            result=dict(zip(keys,totals.tolist()));result.update(cases=len(cases),premature_disappearance_contexts=missing,
                premature_disappearance_squared_error=missing_error,true_cumulative_residual_m=distribution(real),
                predicted_cumulative_residual_m=distribution(predicted),
                residual_relative_to_projected_motion_m=distribution(projected),
                travel_cap_displacement_m=distribution(cap_differences),
                explicit_memory_residual_m=distribution(explicit) if explicit else None)
            report['results'][str(root)+'/'+label]=result
            a.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');print(json.dumps({label:result}),flush=True)
    if any(hashlib.sha256((ROOT/n).read_bytes()).hexdigest()!=h for n,h in hashes.items()):raise ValueError('Source changed')


if __name__=='__main__':main()
