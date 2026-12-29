#!/usr/bin/env python3
"""Count conditional-moment attenuation on every verified terminal reward row.

The full original readout is evaluated unchanged. For one member, conditional
moments must not depend on departure probability. Attribution is not a new fit.
"""
from pathlib import Path
import argparse,ast,gc,json,os,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from scripts.wmrl_atomic_json import write
from scripts.wmrl_audit_reward_training_fit import sha


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--fit-audit',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    if os.environ.get('JAX_PLATFORMS')!='cpu':raise ValueError('CPU diagnostic required')
    fit=json.loads(a.fit_audit.read_text())
    if fit['status']!='complete':raise ValueError('Full verified cache audit required')
    for path,digest in fit['input_sha256'].items():
        if sha(path)!=digest:raise ValueError('Changed verified input')
    model=Path(fit['models']['expanded']['path']);protocol=json.loads((model.parent/'protocol.json').read_text())
    import jax,jax.numpy as jnp
    source=ROOT/'src/wmrl/causal_rewards.py'
    decoder=next(n for n in ast.parse(source.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='from_features')
    # Expose local denominators from the exact original full forward program.
    # Comparing a separately evaluated matmul network confounds roundoff with
    # the actual floor operation, particularly for tiny sigmoid tail values.
    returns=[n for n in decoder.body if isinstance(n,ast.Return)]
    if len(returns)!=1:raise ValueError('Unexpected original decoder structure')
    returns[0].value=ast.Tuple(elts=[ast.Name(id=n,ctx=ast.Load()) for n in ('departure','prob','positive','amplitude','conditional','cond_prob','cond_amount')],ctx=ast.Load())
    tree=ast.fix_missing_locations(ast.Module(body=[decoder],type_ignores=[]))
    ns=dict(np=np);exec(compile(tree,str(source),'exec'),ns)
    with np.load(model) as z:readout={k:z[k] for k in z.files}
    cp={'causal_'+k:jnp.asarray(v[None]) for k,v in readout.items()}
    cp.update(causal_graph_w=jnp.zeros((1,5)),causal_graph_b=jnp.zeros(5))
    @jax.jit
    def evaluate(raw):
        departure,prob,positive,amplitude,conditional,cond_prob,amount=ns['from_features'](cp,raw,jnp.ones(len(raw)),jnp.zeros((len(raw),1)),jnp)
        affected=jnp.broadcast_to((departure.sum(-1)<1e-7)[:,None],conditional.shape)
        amount_affected=(departure*prob).sum(-1)<1e-7
        logit_affected=(cond_prob<1e-7)|(cond_prob>1-1e-7)
        return affected,amount_affected,logit_affected
    old=Path(protocol['old_cache']);policy=Path(protocol['cache_from']);extra=Path(protocol['intervention_cache'])
    pools=[('validation/old_exploration',old/'validation_cache.npz','audit_weight'),('validation/new_policy',policy/'validation_new_cache.npz','audit_weight'),
           ('current_training/old_exploration',old/'train_cache.npz','weight'),('current_training/new_policy',policy/'train_new_cache.npz','weight'),
           ('current_training/expanded_interventions',extra/'train_cache.npz','weight')]
    hashes={str(q.resolve()):sha(q) for q in [Path(__file__),ROOT/'src/wmrl/causal_rewards.py',a.fit_audit]}
    result=dict(status='running',scope=__doc__,source_sha256=hashes,domains={},model_updated=False)
    write(a.output,result)
    for name,path,wkey in pools:
        if str(path.resolve()) not in fit['input_sha256']:raise ValueError('Unverified population')
        with np.load(path) as z:d={k:z[k] for k in ('inputs','target','has','icv','exit',wkey)}
        counts=np.zeros(3);zero=np.zeros(3);conditional_count=np.zeros(3);conditional_zero=np.zeros(3)
        positive_count=positive_zero=positive_affected_count=positive_affected_zero=classification_count=classification_zero=0.
        for start in range(0,len(d['inputs']),32768):
            sl=slice(start,start+32768);take=d['exit'][sl]>0
            if not take.any():continue
            raw=d['inputs'][sl][take];target=d['target'][sl][take]
            role=np.stack([d['icv'][sl][take],d['icv'][sl][take],1-d['icv'][sl][take]],-1)*d['has'][sl][take,None]
            w=role*d[wkey][sl][take,None];z=target**2*w
            affected,amount,binary=jax.device_get(evaluate(raw))
            counts+=w.sum(0,dtype=np.float64);zero+=z.sum(0,dtype=np.float64)
            conditional_count+=(w*affected).sum(0,dtype=np.float64);conditional_zero+=(z*affected).sum(0,dtype=np.float64)
            positive=(target[:,2]>0);pw=w[:,2]*positive
            positive_count+=pw.sum(dtype=np.float64);positive_zero+=z[:,2].sum(dtype=np.float64)
            positive_affected_count+=(pw*amount).sum(dtype=np.float64);positive_affected_zero+=(z[:,2]*amount).sum(dtype=np.float64)
            classification_count+=(w[:,2]*binary).sum(dtype=np.float64);classification_zero+=(z[:,2]*binary).sum(dtype=np.float64)
        row=dict(terminal_contexts=counts.tolist(),conditional_affected_contexts=conditional_count.tolist(),
            conditional_affected_zero_sse_fraction=(conditional_zero/zero).tolist(),hdv_positive_contexts=float(positive_count),
            hdv_positive_amount_affected_contexts=float(positive_affected_count),hdv_positive_amount_affected_zero_sse_fraction=float(positive_affected_zero/positive_zero),
            hdv_classification_affected_contexts=float(classification_count),hdv_classification_affected_zero_sse_fraction=float(classification_zero/positive_zero))
        result['domains'][name]=row;write(a.output,result);print(json.dumps(dict(domain=name,**row)),flush=True)
        del d;gc.collect()
    for path,digest in {**fit['input_sha256'],**hashes}.items():
        if sha(path)!=digest:raise ValueError('Input changed during audit')
    result['status']='complete';write(a.output,result)


if __name__=='__main__':main()
