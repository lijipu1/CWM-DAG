#!/usr/bin/env python3
"""Predeclared equal average of late causal readouts; no audit-fitted weights."""
from pathlib import Path
import argparse,hashlib,json,pickle,sys,os,shutil
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE','false')
import numpy as np
from src.wmrl import causal_rewards as C


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model',type=Path,required=True);ap.add_argument('--readouts',type=Path,nargs='+',required=True)
    ap.add_argument('--cache',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    a.output.mkdir(parents=True)
    with a.model.open('rb') as f:parent=pickle.load(f)
    members=[]
    for path in a.readouts:
        with np.load(path) as z:members.append({k:z[k] for k in z.files})
    p=C.upgrade(parent['params'],members)
    protocol=dict(parent_sha256=hashlib.sha256(a.model.read_bytes()).hexdigest(),
        readout_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in a.readouts},
        cache_sha256=hashlib.sha256(a.cache.read_bytes()).hexdigest(),weights=[1/len(members)]*len(members),
        policy_kind=C.kind(p),preceding_history=32,action_interval_s=.4,causal_history=C.history_mode(p),
        hypothesis='reduce late-update variability with fixed equal prediction average, no fitted weights',
        actor_trained=False,population_complete=False,
        code_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),*sorted((ROOT/'src/wmrl').glob('*.py'))]})
    save=lambda n,v:(a.output/n).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
    save('protocol.json',protocol)
    for name in protocol['code_sha256']:
        d=a.output/'code_snapshot'/name;d.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,d)
    with np.load(a.cache) as z:data={k:z[k] for k in ('inputs','target','has','icv','exit','audit_weight','seed')}
    keep=data['audit_weight']>0;data={k:v[keep] for k,v in data.items()}
    import jax,jax.numpy as jnp
    if not any(d.platform=='gpu' for d in jax.devices()):raise RuntimeError('GPU required')
    jp=jax.tree.map(jnp.asarray,p)
    @jax.jit
    def predict(x):
        reward,survival,_,_,_=C.from_features(jp,x,jnp.ones(len(x)),jnp.zeros((len(x),p['causal_graph_w'].shape[0])),jnp)
        return reward,jax.nn.sigmoid(-survival)
    pairs=[jax.device_get(predict(data['inputs'][i:i+32768])) for i in range(0,len(data['inputs']),32768)]
    pred=np.concatenate([r[0] for r in pairs]);hazard=np.concatenate([r[1] for r in pairs])
    y=data['target'];w=data['audit_weight'];roles=np.stack([data['icv'],data['icv'],1-data['icv']],-1)*data['has'][:,None]
    error=(pred-y)**2*roles*w[:,None];zero=y*y*roles*w[:,None]
    es=np.stack([error[data['seed']==s].sum(0,dtype=np.float64) for s in range(1061,1073)])
    zs=np.stack([zero[data['seed']==s].sum(0,dtype=np.float64) for s in range(1061,1073)])
    ix=np.random.default_rng(61115).integers(12,size=(4000,12));ci=np.quantile(es[ix].sum(1)/zs[ix].sum(1),[.025,.975],axis=0).T
    ratios=es.sum(0)/zs.sum(0)
    report=dict(ratios=ratios.tolist(),bootstrap95_ratio=ci.tolist(),reward_gate=bool(np.all(ratios<=.9) and np.all(ci[:,1]<1)),
        measured_contexts=(roles*w[:,None]).sum(0,dtype=np.float64).tolist(),population=float(w.sum(dtype=np.float64)),
        departure_recall=float((w*data['exit']*(hazard>=.5)).sum()/max((w*data['exit']).sum(),1)),
        false_departures=int((w*(1-data['exit'])*(hazard>=.5)).sum()),architecture_assembled=True,
        joint_qualified=False,actor_trained=False,formal_acceptance_evaluated=False)
    save('reward_audit.json',report)
    with (a.output/'world_model.pkl').open('wb') as f:pickle.dump(dict(parent,params=p,policy_kind=C.kind(p),protocol=protocol,report=report),f)
    print(json.dumps(report),flush=True)


if __name__=='__main__':main()
