#!/usr/bin/env python3
"""Verify zero-adapter migration on the complete 824-case held training pool.

Both full models use the same observed prefixes and five original prior draws.
Report exact bytes as well as the existing float32 tolerance; do not relax it.
"""
from pathlib import Path
import argparse,gc,json,os,pickle,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from scripts.wmrl_atomic_json import write
from scripts.wmrl_audit_reward_training_fit import sha


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('parent','migrated','protocol','output'):ap.add_argument('--'+name,type=Path,required=True)
    a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='2':raise ValueError('GPU2 required')
    import jax,jax.numpy as jnp
    from src.wmrl import action_response as R,rssm as M,causal_rewards as C
    before=pickle.loads(a.parent.read_bytes());after=pickle.loads(a.migrated.read_bytes())
    C.validate(before['params']);C.validate(after['params'])
    if C.kind(before['params'])!=C.OBSTACLE_POLICY_KIND or C.kind(after['params'])!=C.PROGRESS_POLICY_KIND:
        raise ValueError('Exact v12/v13 migration required')
    for k,v in before['params'].items():
        if v.tobytes()!=after['params'][k].tobytes():raise ValueError('Inherited parameter changed')
    for k in set(after['params'])-set(before['params'])-{M.PATH_PROGRESS_KEY}:
        if np.any(after['params'][k]):raise ValueError('Initial path adapter is not zero')
    for k in ('mean','scale'):np.testing.assert_array_equal(before[k],after[k])
    protocol=json.loads(a.protocol.read_text())
    files=[Path(__file__),a.parent,a.migrated,a.protocol,*sorted((ROOT/'src/wmrl').glob('*.py'))]
    hashes={str(p.resolve()):sha(p) for p in files}
    result=dict(status='running',scope=__doc__,source_sha256=hashes,domains={},
        rtol=5e-6,atol=1e-7,arrays=0,elements=0,arrays_byte_equal=0,max_absolute_difference=0.,
        model_updated=False,formal_acceptance_evaluated=False)
    write(a.output,result)
    # Match the production trainer/auditor: parameters and normalization are
    # runtime JIT arguments. Capturing complete checkpoints as constants lets
    # XLA fold a different graph for each checkpoint (including zero adapters),
    # which is not the numerical execution being qualified here.
    functions={stochastic:jax.jit(lambda p,b,mean,scale,key,stochastic=stochastic:
        R.response_predictions(p,b,mean,scale,key,20,stochastic,protocol['motion_recovery'],True))
        for stochastic in (False,True)}
    arguments={label:(jax.tree.map(jnp.asarray,model['params']),jnp.asarray(model['mean']),jnp.asarray(model['scale']))
        for label,model in [('parent',before),('migrated',after)]}
    result['parameter_binding']='runtime arguments, identical to the complete production trainer/auditor'
    total=0
    for root in protocol['sources']['responses']+protocol['sources']['additional_training_responses']:
        rows,manifest=R.load(root,'train',path_progress=True)
        if manifest!=protocol['response_manifest'][root]:raise ValueError('Original response manifest changed')
        rows=[r for r in rows if r['metadata']['seed'] in protocol['response_held_training_seeds']];total+=len(rows)
        for i in range(0,len(rows),4):
            batch=R.sample(rows,range(i,min(i+4,len(rows))))
            for stochastic,key in [(False,19511+i)]+[(True,29511+i+10000*d) for d in range(4)]:
                def run(label):
                    p,mean,scale=arguments[label]
                    return jax.device_get(functions[stochastic](p,batch,mean,scale,jax.random.key(key)))
                left=run('parent');right=run('migrated')
                if set(right)!=set(left)|{'progress'}:raise ValueError('Original forecast fields changed')
                for name,x in left.items():
                    y=right[name]
                    if x.dtype!=y.dtype or x.shape!=y.shape:raise ValueError('Forecast schema changed')
                    try:
                        np.testing.assert_allclose(x,y,rtol=5e-6,atol=1e-7,err_msg=name)
                    except AssertionError as error:
                        result.update(status='failed',error=str(error),failed_at=dict(domain=root,batch_start=i,
                            stochastic=stochastic,key=key,field=name))
                        write(a.output,result);raise
                    result['arrays']+=1;result['elements']+=x.size
                    result['arrays_byte_equal']+=int(x.tobytes()==y.tobytes())
                    result['max_absolute_difference']=max(result['max_absolute_difference'],float(np.max(np.abs(x.astype(float)-y.astype(float)))))
        result['domains'][root]=dict(cases=len(rows),complete=True);write(a.output,result)
        print(json.dumps(dict(domain=root,cases=len(rows),arrays=result['arrays'],exact=result['arrays_byte_equal'])),flush=True)
        del rows;gc.collect()
    if total!=824:raise ValueError('Incomplete held training pool')
    if any(sha(p)!=h for p,h in hashes.items()):raise ValueError('Source changed')
    result.update(status='complete',held_cases=total);write(a.output,result)


if __name__=='__main__':main()
