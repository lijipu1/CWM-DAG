#!/usr/bin/env python3
"""Attribute full reward terminal errors to the existing input clip operation.

No weights, inputs, targets, or original predictions are changed. All terminal
rows are scored, with original population weights; this is attribution only.
"""
from pathlib import Path
import argparse,ast,gc,json,os,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from scripts.wmrl_atomic_json import write
from scripts.wmrl_audit_reward_training_fit import sha


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--fit-audit',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    if os.environ.get('JAX_PLATFORMS')!='cpu':raise ValueError('CPU diagnostic required')
    fit=json.loads(a.fit_audit.read_text())
    if fit['status']!='complete':raise ValueError('Complete original population audit required')
    for path,digest in fit['input_sha256'].items():
        if sha(path)!=digest:raise ValueError('Changed verified input: '+path)
    model=Path(fit['models']['expanded']['path'])
    protocol=json.loads((model.parent/'protocol.json').read_text())
    source=next(Path(p) for p in fit['input_sha256'] if p.endswith('/scripts/wmrl_adapt_policy_readout.py'))
    functions=[n for n in ast.walk(ast.parse(source.read_text())) if isinstance(n,ast.FunctionDef) and n.name=='decode']
    if len(functions)!=1:raise ValueError('One original decoder required')
    import jax,jax.numpy as jnp
    ns=dict(jax=jax,jnp=jnp);exec(compile(ast.Module(body=functions,type_ignores=[]),str(source),'exec'),ns)
    with np.load(model) as z:p={k:jnp.asarray(z[k]) for k in z.files if k not in ('mean','scale')};mean=z['mean'];scale=z['scale']
    @jax.jit
    def predict(x):
        _,amp,hazard=ns['decode'](p,x)
        return amp*jax.nn.sigmoid(hazard)[:,None]
    old=Path(protocol['old_cache']);policy=Path(protocol['cache_from']);intervention=Path(protocol['intervention_cache'])
    pools=[('validation/old_exploration',old/'validation_cache.npz','audit_weight'),
           ('validation/new_policy',policy/'validation_new_cache.npz','audit_weight'),
           ('current_training/old_exploration',old/'train_cache.npz','weight'),
           ('current_training/new_policy',policy/'train_new_cache.npz','weight'),
           ('current_training/expanded_interventions',intervention/'train_cache.npz','weight')]
    hashes={str(q.resolve()):sha(q) for q in (Path(__file__),a.fit_audit)}
    result=dict(status='running',scope=__doc__,input_sha256=hashes,domains={},model_updated=False)
    write(a.output,result)
    for name,path,wkey in pools:
        if str(path.resolve()) not in fit['input_sha256']:raise ValueError('Unverified population')
        with np.load(path) as z:d={k:z[k] for k in ('inputs','target','has','icv','exit',wkey)}
        rows=len(d['inputs']);error=np.zeros((2,3));zero=np.zeros((2,3));contexts=np.zeros((2,3))
        feature_error=np.zeros((349,3));feature_zero=np.zeros((349,3));feature_contexts=np.zeros((349,3));terminal_rows=0
        for start in range(0,rows,32768):
            sl=slice(start,min(start+32768,rows));take=d['exit'][sl]>0
            raw=d['inputs'][sl][take];terminal_rows+=len(raw)
            if not len(raw):continue
            x=(raw-mean)/scale;clipped=np.abs(x)>20;any_clip=clipped.any(-1)
            roles=np.stack([d['icv'][sl][take],d['icv'][sl][take],1-d['icv'][sl][take]],-1)*d['has'][sl][take,None]
            weights=roles*d[wkey][sl][take,None];target=d['target'][sl][take]
            pred=np.asarray(predict(np.clip(x,-20,20)));e=(pred-target)**2*weights;z=target**2*weights
            for group in (0,1):
                chosen=any_clip==group
                error[group]+=e[chosen].sum(0,dtype=np.float64);zero[group]+=z[chosen].sum(0,dtype=np.float64)
                contexts[group]+=weights[chosen].sum(0,dtype=np.float64)
            feature_error+=clipped.astype(np.float64).T@e
            feature_zero+=clipped.astype(np.float64).T@z
            feature_contexts+=clipped.astype(np.float64).T@weights
        previous=fit['domains'][name]['models']['expanded']
        expected=np.asarray(previous['zero_mse'])*previous['weighted_contexts']*previous['ratios']*previous['terminal_error_fraction']
        np.testing.assert_allclose(error.sum(0),expected,rtol=5e-6,atol=1e-7)
        order=np.argsort(feature_error[:,2])[::-1][:20]
        result['domains'][name]=dict(rows=rows,terminal_rows=terminal_rows,
            group_labels=['no_clipped_input','at_least_one_clipped_input'],terminal_error=error.tolist(),
            terminal_zero=zero.tolist(),terminal_contexts=contexts.tolist(),
            clipped_terminal_error_fraction=(error[1]/error.sum(0)).tolist(),
            clipped_terminal_zero_fraction=(zero[1]/zero.sum(0)).tolist(),
            hdv_features_by_clipped_error=[dict(index=int(i),error=feature_error[i].tolist(),
                zero=feature_zero[i].tolist(),contexts=feature_contexts[i].tolist()) for i in order],
            original_terminal_error_reproduced=True)
        print(json.dumps(dict(domain=name,clipped_terminal_error_fraction=result['domains'][name]['clipped_terminal_error_fraction'])),flush=True)
        write(a.output,result);del d;gc.collect()
    for path,digest in {**fit['input_sha256'],**hashes}.items():
        if sha(path)!=digest:raise ValueError('Input changed: '+path)
    result['status']='complete';write(a.output,result)


if __name__=='__main__':main()
