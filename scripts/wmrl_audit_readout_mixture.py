#!/usr/bin/env python3
"""Audit a fixed equal readout mixture separately in old/new policy domains."""
from pathlib import Path
import argparse,hashlib,json,os,pickle,shutil,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE','false')
import numpy as np
from src.wmrl import causal_rewards as C
from scripts.wmrl_assemble_causal_model import assemble_params


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--parent',type=Path,required=True);ap.add_argument('--readouts',type=Path,nargs='+',required=True)
    ap.add_argument('--old-cache',type=Path,required=True);ap.add_argument('--new-cache',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    a.output.mkdir(parents=True);parent_bytes=a.parent.read_bytes();parent=pickle.loads(parent_bytes)
    save=lambda n,v:(a.output/n).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
    members=[]
    for path in a.readouts:
        with np.load(path) as z:members.append({k:z[k] for k in z.files})
    params,frozen=assemble_params(parent,members)
    protocol=dict(parent_sha256=hashlib.sha256(parent_bytes).hexdigest(),
        readout_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in a.readouts},
        cache_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (a.old_cache,a.new_cache)},
        weights=[1/len(members)]*len(members),selection='fixed supplied members, equal predictive moments; no fitted validation weights',
        policy_kind=C.kind(params),causal_history=C.history_mode(params),action_interval_s=.4,preceding_history=32,
        frozen_backbone_keys=frozen,original_weights_byte_equal=all(np.array_equal(params[k],parent['params'][k]) for k in frozen),
        joint_qualified=False,actor_trained=False,formal_acceptance_evaluated=False,
        code_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),ROOT/'scripts/wmrl_assemble_causal_model.py',*sorted((ROOT/'src/wmrl').glob('*.py'))]})
    save('protocol.json',protocol)
    for name in protocol['code_sha256']:
        dest=a.output/'code_snapshot'/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,dest)
    import jax,jax.numpy as jnp
    if not any(d.platform=='gpu' for d in jax.devices()):raise RuntimeError('GPU required')
    p=jax.tree.map(jnp.asarray,params)
    @jax.jit
    def predict(x):
        reward,survival,_,_,_=C.from_features(p,x,jnp.ones(len(x)),jnp.zeros((len(x),params['causal_graph_w'].shape[0])),jnp)
        return reward,jax.nn.sigmoid(-survival)
    reports={}
    for name,path,population,counts in [('old_exploration',a.old_cache,1515675,[676580,676580,702080]),
                                      ('new_policy',a.new_cache,1484418,[659090,659090,694974])]:
        with np.load(path) as z:data={k:z[k] for k in ('inputs','target','has','icv','exit','audit_weight','seed')}
        keep=data['audit_weight']>0;data={k:v[keep] for k,v in data.items()}
        pairs=[jax.device_get(predict(data['inputs'][i:i+32768])) for i in range(0,len(data['inputs']),32768)]
        pred=np.concatenate([r[0] for r in pairs]);hazard=np.concatenate([r[1] for r in pairs])
        y=data['target'];w=data['audit_weight'];roles=np.stack([data['icv'],data['icv'],1-data['icv']],-1)*data['has'][:,None]
        if w.sum(dtype=np.float64)!=population or not np.array_equal((roles*w[:,None]).sum(0,dtype=np.float64),counts):
            raise ValueError('Fixed audit population changed')
        error=(pred-y)**2*roles*w[:,None];zero=y*y*roles*w[:,None]
        es=np.stack([error[data['seed']==s].sum(0,dtype=np.float64) for s in range(1061,1073)])
        zs=np.stack([zero[data['seed']==s].sum(0,dtype=np.float64) for s in range(1061,1073)])
        ix=np.random.default_rng(61115).integers(12,size=(4000,12));ci=np.quantile(es[ix].sum(1)/zs[ix].sum(1),[.025,.975],axis=0).T
        ratios=es.sum(0)/zs.sum(0)
        report=dict(ratios=ratios.tolist(),bootstrap95_ratio=ci.tolist(),reward_gate=bool(np.all(ratios<=.9) and np.all(ci[:,1]<1)),
            departure_recall=float((w*data['exit']*(hazard>=.5)).sum()/max((w*data['exit']).sum(),1)),
            nonterminal_error_fraction=error[data['exit']==0].sum(0,dtype=np.float64).tolist(),
            per_seed={str(s):dict(error=e.tolist(),zero=z.tolist(),ratios=(e/np.maximum(z,1e-12)).tolist()) for s,e,z in zip(range(1061,1073),es,zs)})
        report['nonterminal_error_fraction']=(np.array(report['nonterminal_error_fraction'])/es.sum(0)).tolist()
        reports[name]=report;print(json.dumps(dict(domain=name,**{k:v for k,v in report.items() if k!='per_seed'})),flush=True)
        del data,pairs,pred,hazard,error,zero
    report=dict(domains=reports,reward_gate=all(r['reward_gate'] for r in reports.values()),architecture_assembled=True,joint_qualified=False,actor_trained=False)
    save('reward_audit.json',report)
    with (a.output/'world_model.pkl').open('wb') as f:pickle.dump(dict(parent,params=params,policy_kind=C.kind(params),protocol=protocol,report=report),f)


if __name__=='__main__':main()
