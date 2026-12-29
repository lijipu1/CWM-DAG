#!/usr/bin/env python3
"""Compare endpoint surrogate and exact feature gradients in an isolated process.

No model or production source is changed. Both compiled objectives retain the
complete graph/GRU/latent trajectory; only the binary-feature clipping tangent
differs. Motion uses its exact projection derivative in both alternatives.
"""
from pathlib import Path
import argparse,hashlib,json,os,pickle,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE','false')
import numpy as np


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model',type=Path,required=True);ap.add_argument('--responses',type=Path,nargs='+',required=True)
    ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    import jax,jax.numpy as jnp,optax
    from src.wmrl import action_response as R,rssm_training as T
    data=a.model.read_bytes();m=pickle.loads(data);p=jax.tree.map(jnp.asarray,m['params']);rows=[]
    held={1006,1012,1018,1024,1054,1060}
    for path in a.responses:
        pool,_=R.load(path,'train');rows.extend(r for r in pool if r['metadata']['seed'] not in held)
    scale=R.motion_effect_normalization(rows,20)
    def objective(params,b,key):
        left,_=R.response_loss(params,b,m['mean'],m['scale'],key,20,True,False,scale)
        right,_=R.response_loss(params,b,m['mean'],m['scale'],key,20,False,False,scale)
        return .5*(left+right)
    surrogate=jax.jit(jax.value_and_grad(objective))
    rng=np.random.default_rng(9621);batches=[]
    for i in range(8):
        indices=rng.integers(len(rows),size=2);batches.append((R.sample(rows,indices),jax.random.key(9621+i),indices))
    # Materialize the original graph before locally replacing the helper. JIT
    # then keeps that traced objective for all batches of the same shape.
    surrogate(p,batches[0][0],batches[0][1])[0].block_until_ready()
    original=T.projected_feature
    T.projected_feature=lambda value,lo,hi,training=False:jnp.clip(value,lo,hi)
    exact=jax.jit(jax.value_and_grad(lambda params,b,key:objective(params,b,key)))
    evaluate=jax.jit(objective)
    optimizer=optax.chain(optax.clip_by_global_norm(10),optax.adam(3e-5));state=optimizer.init(p)
    @jax.jit
    def update(g):
        updates,_=optimizer.update(g,state,p)
        updates={k:jnp.zeros_like(v) if T.outcome_readout(k) else v for k,v in updates.items()}
        return optax.apply_updates(p,updates)
    report=[]
    try:
        for i,(b,key,indices) in enumerate(batches):
            sl,sg=surrogate(p,b,key);el,eg=exact(p,b,key)
            sd=jax.device_get(sg);ed=jax.device_get(eg)
            sv=np.concatenate([v.ravel() for k,v in sd.items() if not T.outcome_readout(k)])
            ev=np.concatenate([ed[k].ravel() for k in sd if not T.outcome_readout(k)])
            item=dict(batch=i,loss_surrogate=float(sl),loss_exact=float(el),
                surrogate_gradient_norm=float(np.linalg.norm(sv)),exact_gradient_norm=float(np.linalg.norm(ev)),
                cosine=float(sv@ev/max(np.linalg.norm(sv)*np.linalg.norm(ev),1e-20)),
                loss_after_surrogate_first_adam=float(evaluate(update(sg),b,key)),
                loss_after_exact_first_adam=float(evaluate(update(eg),b,key)),
                cases=[rows[int(j)]['metadata'] for j in indices])
            report.append(item);print(json.dumps({k:v for k,v in item.items() if k!='cases'}),flush=True)
    finally:T.projected_feature=original
    result=dict(batches=report,training_only=True,full_network_preserved=True,model_parameters_unchanged=True,
        model_sha256=hashlib.sha256(data).hexdigest(),formal_acceptance_evaluated=False,
        code_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in
            [Path(__file__),ROOT/'src/wmrl/action_response.py',ROOT/'src/wmrl/rssm_training.py']})
    a.output.write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()
