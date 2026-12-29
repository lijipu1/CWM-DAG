#!/usr/bin/env python3
"""Byte-compare legacy complete-model computations in two source trees."""
from pathlib import Path
import argparse,hashlib,json,os,pickle,subprocess,sys
import numpy as np


def collect(code,model,window,output):
    sys.path.insert(0,str(code.resolve()))
    from src.wmrl import rssm as M,graph as G,causal_features as C
    wm=pickle.loads(model.read_bytes());p=wm['params']
    if 'lane_geometry_v1' in p:raise ValueError('Parity check needs unchanged legacy weights')
    with np.load(window) as z:b={k:z[k].astype(np.int32 if k in ('lane','vid') else np.float32) for k in z.files}
    n=b['x'].shape[-2];state=(np.zeros((n,M.H),np.float32),np.zeros((n,M.Z),np.float32))
    prev=(np.full(n,-1,np.int32),np.zeros_like(b['x'][0]),np.zeros_like(b['mask'][0]),np.zeros_like(b['ctrl'][0]),np.full(n,-1,np.int32))
    rng=np.random.default_rng(831912);out={}
    for t in range(len(b['x'])):
        raw,mask,ctrl,lane,ids=[b[k][t] for k in ('x','mask','ctrl','lane','vid')]
        state,stats=M.observe(p,state,b['previous'][t],raw,mask,ctrl,wm['mean'],wm['scale'],
            rng.normal(size=(n,M.Z)).astype(np.float32),np,
            prev_vid=prev[0],curr_vid=ids,prev_x=prev[1],prev_mask=prev[2],prev_ctrl=prev[3],prev_lane=prev[4])
        prev=(ids,raw,mask,ctrl,lane)
        for i,v in enumerate((*state,*stats)):out[f'posterior_{t}_{i}']=v
    action=b['action'][-1];history=b.get('reward_history')
    history=history[-1] if history is not None else C.initialize(raw,mask,ctrl,signed=True)
    for i,v in enumerate(M.prior(p,state,action,np,raw=raw,mask=mask,ctrl=ctrl,lane=lane)):out[f'prior_{i}']=v
    for i,v in enumerate(M.decode(p,state,np,residual=True)):out[f'decode_{i}']=v
    for i,v in enumerate(M.token_rewards(p,state,action,np,raw=raw,mask=mask,ctrl=ctrl,lane=lane,history=history)):out[f'token_reward_{i}']=v
    out['auxiliary']=M.auxiliary(p,state,M.normalized(raw,mask,wm['mean'],wm['scale'],np),np,mask=mask,raw=raw,ctrl=ctrl,lane=lane)
    actor=M.init_actor(162);critic=M.init_critic(163)
    for prefix,params in [('actor',actor),('critic',critic)]:
        for k,v in params.items():out[prefix+'_init_'+k]=v
    for i,v in enumerate(M.actor_dist(actor,state,raw,ctrl,np,raw=raw,mask=mask,lane=lane)):out[f'actor_{i}']=v
    out['critic']=M.critic_per_token(critic,state,raw,mask,ctrl,np,lane=lane)
    for i,v in enumerate(G.relations(raw,mask,ctrl,np,lane)):out[f'relations_{i}']=v
    out['conditioning']=G.conditioning(raw,mask,ctrl,np,lane=lane)
    out['potential']=G.potential(raw,mask,ctrl,np)
    for k in ('conflict','yields','points'):out['geometry_'+k]=G.geometry_contract()[k]
    if not all(np.isfinite(v).all() for v in out.values()):raise ValueError('Nonfinite parity outputs')
    np.savez_compressed(output,**out)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--baseline-code',type=Path);ap.add_argument('--model',type=Path,required=True)
    ap.add_argument('--window',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--child-code',type=Path);a=ap.parse_args()
    if a.child_code:
        collect(a.child_code,a.model,a.window,a.output);return
    if not a.baseline_code:raise ValueError('A frozen baseline tree is required')
    if a.output.exists():raise FileExistsError(a.output)
    a.output.mkdir(parents=True);root=Path(__file__).resolve().parents[1]
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1');sources={}
    for label,code in [('baseline',a.baseline_code),('candidate',root)]:
        sources[label]={str(p.relative_to(code)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((code/'src/wmrl').glob('*.py'))}
        subprocess.run([sys.executable,str(Path(__file__).resolve()),'--child-code',str(code),
            '--model',str(a.model),'--window',str(a.window),'--output',str(a.output/(label+'.npz'))],check=True,env=env)
    with np.load(a.output/'baseline.npz') as x,np.load(a.output/'candidate.npz') as y:
        if set(x.files)!=set(y.files):raise ValueError('Legacy output schema changed')
        mismatch=[k for k in x.files if x[k].dtype!=y[k].dtype or x[k].shape!=y[k].shape or x[k].tobytes()!=y[k].tobytes()]
        report=dict(arrays=len(x.files),all_arrays_byte_equal=not mismatch,mismatches=mismatch,
            model_sha256=hashlib.sha256(a.model.read_bytes()).hexdigest(),window_sha256=hashlib.sha256(a.window.read_bytes()).hexdigest(),
            source_sha256=sources,scope='legacy geometry, full recurrent posterior/prior, residual decoder, reward, auxiliary, Actor/Critic and shaping; no training')
    (a.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='source_sha256'}),flush=True)
    if mismatch:raise AssertionError(mismatch)


if __name__=='__main__':main()
