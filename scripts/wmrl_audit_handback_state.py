#!/usr/bin/env python3
"""Separate hand-back type errors from control-head errors in causal forecasts."""
from pathlib import Path
import argparse,hashlib,json,os,pickle,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE','false')
import numpy as np
from src.wmrl import action_response as R


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--responses',type=Path,required=True);ap.add_argument('--models',type=Path,nargs='+',required=True)
    ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    a.output.mkdir(parents=True)
    rows,manifest=R.load(a.responses,'development')
    import jax,jax.numpy as jnp
    from src.wmrl import rssm_training as T
    @jax.jit
    def evaluate(p,mean,scale,b,key):
        pred=R.response_predictions(p,b,mean,scale,key,20,False);values=[]
        initial=b['prefix_mask'][-1];icv=jnp.clip(b['prefix_x'][-1,...,12]+b['prefix_x'][-1,...,13],0,1)
        native=(b['prefix_x'][-1,...,13]>.5)*initial
        for i in (0,4,19):
            raw=pred['raw'][i];truth=b['target_x'][i+1];valid=b['target_alive'][i+1]*initial[None]*icv[None]
            error=((raw[...,12]-truth[...,12])**2*valid).sum();common=valid[0]*valid[1]
            effect=raw[1,...,12]-raw[0,...,12];target=truth[1,...,12]-truth[0,...,12]
            nlive=native[None]*valid
            values.append(jnp.array([error,valid.sum(),(((effect-target)**2)*common).sum(),(target**2*common).sum(),common.sum(),
                ((raw[...,12]>.5)*nlive).sum(),((truth[...,12]>.5)*nlive).sum(),nlive.sum(),
                ((pred['control_logit'][i]>=0)*(raw[...,13]>.5)*valid).sum()]))
        return jnp.stack(values)
    report={}
    for path in a.models:
        data=path.read_bytes();m=pickle.loads(data);p=jax.tree.map(jnp.asarray,m['params']);counts=np.zeros((3,9))
        for i in range(0,len(rows),8):
            b=R.sample(rows,np.arange(i,min(i+8,len(rows))));counts+=np.asarray(evaluate(p,m['mean'],m['scale'],b,jax.random.key(91191+i)))
        values={str(k):dict(managed_state_mse=float(r[0]/max(r[1],1)),contexts=int(r[1]),
            managed_effect_mse=float(r[2]/max(r[4],1)),zero_managed_effect_mse=float(r[3]/max(r[4],1)),
            predicted_native_to_managed=int(r[5]),true_native_to_managed=int(r[6]),initial_native_contexts=int(r[7]),
            positive_control_logit_despite_predicted_native=int(r[8])) for k,r in zip((1,5,20),counts)}
        report[str(path)]=dict(model_sha256=hashlib.sha256(data).hexdigest(),horizons=values)
        print(json.dumps(dict(model=str(path),**values)),flush=True)
    (a.output/'report.json').write_text(json.dumps(dict(models=report,cases=manifest,seed=91191,
        scope='conditional initial entities, deterministic mean prior, same keys; no qualification claim',
        code_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),ROOT/'src/wmrl/action_response.py',ROOT/'src/wmrl/rssm_training.py']},formal_acceptance_evaluated=False),indent=2)+'\n')


if __name__=='__main__':main()
