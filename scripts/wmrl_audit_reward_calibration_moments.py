#!/usr/bin/env python3
"""Separate reward magnitude calibration from predictive association.

Execute the complete frozen decoder on every original row and reproduce its
audited MSE. Validation-optimal scalar factors are labeled diagnostic oracles;
they are never saved as model parameters or used for acceptance. Independently
report factors computed on fitting data and their unchanged validation risk.
"""
from pathlib import Path
import argparse,ast,gc,json,os,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from scripts.wmrl_atomic_json import write
from scripts.wmrl_audit_reward_training_fit import sha


def summarize(sums):
    n,y,p,yy,pp,yp=np.asarray(sums,np.float64)
    scale=np.maximum(yp/np.maximum(pp,1e-30),0)
    risk=lambda factor:(yy-2*factor*yp+factor**2*pp)/np.maximum(yy,1e-30)
    covariance=yp-y*p/np.maximum(n,1)
    var_y=np.maximum(yy-y*y/np.maximum(n,1),0)
    var_p=np.maximum(pp-p*p/np.maximum(n,1),0)
    return dict(moments=np.asarray(sums).tolist(),ratio=risk(1).tolist(),
        mean_target=(y/np.maximum(n,1)).tolist(),mean_prediction=(p/np.maximum(n,1)).tolist(),
        prediction_std=np.sqrt(var_p/np.maximum(n,1)).tolist(),target_std=np.sqrt(var_y/np.maximum(n,1)).tolist(),
        correlation=(covariance/np.sqrt(np.maximum(var_y*var_p,1e-30))).tolist(),
        same_population_oracle_nonnegative_scale=scale.tolist(),
        same_population_oracle_scaled_ratio=risk(scale).tolist())


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--fit-audit',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    if os.environ.get('JAX_PLATFORMS')!='cpu':raise ValueError('CPU diagnostic required')
    fit=json.loads(a.fit_audit.read_text())
    if fit['status']!='complete':raise ValueError('Complete original fit/validation audit required')
    for path,h in fit['input_sha256'].items():
        if sha(path)!=h:raise ValueError('Changed verified input: '+path)
    model=Path(fit['models']['expanded']['path']);protocol=json.loads((model.parent/'protocol.json').read_text())
    source=next(Path(p) for p in fit['input_sha256'] if p.endswith('/scripts/wmrl_adapt_policy_readout.py'))
    functions=[n for n in ast.walk(ast.parse(source.read_text())) if isinstance(n,ast.FunctionDef) and n.name=='decode']
    if len(functions)!=1:raise ValueError('One complete original decoder required')
    import jax,jax.numpy as jnp
    namespace=dict(jax=jax,jnp=jnp);exec(compile(ast.Module(body=functions,type_ignores=[]),str(source),'exec'),namespace)
    with np.load(model) as z:
        params={k:jnp.asarray(z[k]) for k in z.files if k not in ('mean','scale')};mean=z['mean'];scale=z['scale']
    @jax.jit
    def predict(x):
        _,amplitude,hazard=namespace['decode'](params,x)
        return amplitude*jax.nn.sigmoid(hazard)[:,None]
    old=Path(protocol['old_cache']);policy=Path(protocol['cache_from']);intervention=Path(protocol['intervention_cache'])
    pools=[('current_training/old_exploration',old/'train_cache.npz','weight'),
           ('current_training/new_policy',policy/'train_new_cache.npz','weight'),
           ('current_training/expanded_interventions',intervention/'train_cache.npz','weight'),
           ('validation/old_exploration',old/'validation_cache.npz','audit_weight'),
           ('validation/new_policy',policy/'validation_new_cache.npz','audit_weight')]
    hashes={str(p.resolve()):sha(p) for p in (Path(__file__),a.fit_audit)}
    result=dict(status='running',scope=__doc__,input_sha256=hashes,domains={},
        model_updated=False,formal_acceptance_evaluated=False,
        warning='Same-population oracle uses evaluation labels only for error attribution, never an admissible calibrated model')
    write(a.output,result)
    for name,path,wkey in pools:
        if str(path.resolve()) not in fit['input_sha256']:raise ValueError('Unverified cache')
        with np.load(path) as z:d={k:z[k] for k in ('inputs','target','has','icv',wkey)}
        sums=np.zeros((6,3),np.float64);rows=len(d['inputs'])
        for start in range(0,rows,32768):
            sl=slice(start,min(start+32768,rows))
            x=np.clip((d['inputs'][sl]-mean)/scale,-20,20)
            prediction=np.asarray(predict(x),np.float64);target=d['target'][sl].astype(np.float64)
            roles=np.stack([d['icv'][sl],d['icv'][sl],1-d['icv'][sl]],-1)*d['has'][sl,None]
            weights=roles.astype(np.float64)*d[wkey][sl,None]
            for i,value in enumerate((np.ones_like(target),target,prediction,target**2,prediction**2,target*prediction)):
                sums[i]+=(value*weights).sum(0)
        summary=summarize(sums);summary['rows']=rows
        expected=fit['domains'][name]['models']['expanded']
        np.testing.assert_allclose(summary['ratio'],expected['ratios'],rtol=5e-6,atol=1e-7)
        np.testing.assert_allclose(sums[0],expected['weighted_contexts'],rtol=1e-12)
        if name.startswith('validation/'):
            training=result['domains'][name.replace('validation/','current_training/')]
            factor=np.asarray(training['same_population_oracle_nonnegative_scale'])
            summary['fitting_population_scale_applied_to_validation']=factor.tolist()
            summary['fitting_population_scaled_validation_ratio']=((sums[3]-2*factor*sums[5]+factor**2*sums[4])/sums[3]).tolist()
        result['domains'][name]=summary;write(a.output,result)
        print(json.dumps(dict(domain=name,**{k:v for k,v in summary.items() if k not in ('moments',)})),flush=True)
        del d;gc.collect()
    if any(sha(path)!=h for path,h in {**fit['input_sha256'],**hashes}.items()):raise ValueError('Frozen input changed')
    result['status']='complete';write(a.output,result)


if __name__=='__main__':main()
