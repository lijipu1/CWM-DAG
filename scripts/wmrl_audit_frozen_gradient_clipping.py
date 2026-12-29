#!/usr/bin/env python3
"""Measure whether frozen reward parameters consume factual gradient clipping.

Eight predeclared training-only flow/domain batches; no checkpoint changes and
no claim about validation improvement. Every factual model-loss term is kept.
"""
from pathlib import Path
import argparse,hashlib,json,os,pickle,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE','false')
import numpy as np


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model',type=Path,required=True);ap.add_argument('--old-data',type=Path,required=True)
    ap.add_argument('--new-data',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    paths=[Path(__file__),*sorted((ROOT/'src/wmrl').glob('*.py'))]
    hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    data=a.model.read_bytes();model=pickle.loads(data)
    import jax,jax.numpy as jnp
    from src.wmrl import rssm_training as T,sequence_data as D
    p=jax.tree.map(jnp.asarray,model['params'])
    @jax.jit
    def gradients(b,key):
        return jax.value_and_grad(T.model_loss,has_aux=True)(p,b,model['mean'],model['scale'],key,
            modulator=model['modulator'],prior_control_weight=1.,interval_s=.4,
            motion_recovery=True,rollout_exact_gradients=True)
    rows=[];rng=np.random.default_rng(9731)
    for domain,root in [('old',a.old_data/'s0.15_f0.5_r41_g0.08'),('policy',a.new_data)]:
        for flow in (800,1000,1200,1400):
            pair=root/f'f{flow}/penetration_060/seed_1001'
            if not pair.is_dir():
                choices=list((root/f'f{flow}').glob('penetration_*/seed_1001'))
                pair=next(p for p in choices if int(p.parent.name.removeprefix('penetration_'))==60)
            episode=D.episode(pair,expected_interval_s=.4)
            b=D.sample([episode],rng,2,32,history_length=32,causal_history='signed',arrival_context=True)
            (loss,_),g=jax.device_get(gradients(b,jax.random.key(9731+len(rows))))
            squares={k:float(np.sum(v.astype(np.float64)**2)) for k,v in g.items()}
            frozen=sum(v for k,v in squares.items() if T.outcome_readout(k));active=sum(v for k,v in squares.items() if not T.outcome_readout(k))
            total=np.sqrt(frozen+active);live=np.sqrt(active)
            row=dict(domain=domain,flow=flow,pair=str(pair),loss=float(loss),frozen_norm=np.sqrt(frozen),
                     trainable_norm=live,total_norm=total,original_clip_scale=min(1,10/max(total,1e-20)),
                     trainable_only_clip_scale=min(1,10/max(live,1e-20)),
                     largest_gradient_terms=sorted(squares.items(),key=lambda item:item[1],reverse=True)[:6])
            rows.append(row);print(json.dumps(row),flush=True)
    if any(hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=digest for name,digest in hashes.items()):
        raise ValueError('Diagnostic source changed')
    a.output.write_text(json.dumps(dict(model_sha256=hashlib.sha256(data).hexdigest(),code_sha256=hashes,
        training_only=True,model_unchanged=True,seed=9731,batches=rows),indent=2,allow_nan=False)+'\n')


if __name__=='__main__':main()
