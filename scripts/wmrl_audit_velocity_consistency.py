#!/usr/bin/env python3
"""Audit two-substep velocity/acceleration feasibility on eight fixed batches.

Complete original H20 graph/RSSM predictions are retained. This local physical
diagnostic does not fit weights, filter training cases, or replace full audits.
"""
from pathlib import Path
import argparse,gc,json,os,pickle,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from scripts.wmrl_atomic_json import write
from scripts.wmrl_audit_reward_training_fit import sha


def midpoint_gap(previous_speed,next_speed,observed_acceleration):
    """Minimum inconsistency in m/s, allowing censored acceleration readings.

    Conservative existing model bounds are [-9,+3]m/s² and [0,16.8]m/s.
    Tokens censor deceleration at -4.5m/s²; do not mistake this for true -4.5.
    Float16 speed/acceleration quantization is covered by 0.02m/s tolerance.
    """
    low_a=np.where(observed_acceleration<=-4.5+.003,-9,observed_acceleration-.003)
    high_a=np.minimum(observed_acceleration+.003,3)
    low=np.maximum(np.maximum(next_speed-.2*high_a,previous_speed-9*.2),0)
    high=np.minimum(np.minimum(next_speed-.2*low_a,previous_speed+3*.2),16.8)
    return np.maximum(low-high-.02,0)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--protocol',type=Path,required=True);ap.add_argument('--probe',type=Path,required=True)
    ap.add_argument('--models',type=Path,nargs='+',required=True);ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    if os.environ.get('JAX_PLATFORMS')!='cpu':raise ValueError('CPU diagnostic required')
    from src.wmrl import action_response as R
    import jax,jax.numpy as jnp
    protocol=json.loads(a.protocol.read_text());probe=json.loads(a.probe.read_text())
    if probe['status']!='complete' or len(probe['batches'])!=8:raise ValueError('Eight predeclared fitting batches required')
    key=lambda r:tuple(r[k] for k in ('seed','flow','time','option','source','name'))
    wanted={key(r) for b in probe['batches'] for r in b['cases']};found={}
    sources=[Path(__file__),ROOT/'scripts/wmrl_atomic_json.py',ROOT/'scripts/wmrl_audit_reward_training_fit.py',
             *sorted((ROOT/'src/wmrl').glob('*.py')),a.protocol,a.probe,*a.models]
    hashes={str(p.resolve()):sha(p) for p in sources}
    result=dict(status='preparing',scope=__doc__,source_sha256=hashes,
        sampling='Same64 fitting-case exposures as the fixed absolute-motion gradient probe; local raw context counts, not a population estimate',
        models={},model_updated=False,formal_acceptance_evaluated=False)
    write(a.output,result)
    for path in protocol['sources']['responses']+protocol['sources']['additional_training_responses']:
        rows,manifest=R.load(path,'train')
        if manifest!=protocol['response_manifest'][path]:raise ValueError('Complete response manifest changed')
        for r in rows:
            k=key(r['metadata'])
            if k in wanted:
                if r['metadata']['seed'] in protocol['response_held_training_seeds']:raise ValueError('Held case in fitting probe')
                found[k]=r
        del rows;gc.collect()
    if set(found)!=wanted:raise ValueError('Missing frozen response case')
    batches=[R.sample([found[key(r)] for r in b['cases']],range(8)) for b in probe['batches']]
    del found;gc.collect()
    @jax.jit
    def predict(p,b,mean,scale,key):return R.response_predictions(p,b,mean,scale,key,20,False,protocol['motion_recovery'],True)
    for path in a.models:
        with path.open('rb') as f:model=pickle.load(f)
        p=jax.tree.map(jnp.asarray,model['params']);records=[]
        for i,b in enumerate(batches):
            pred=jax.device_get(predict(p,b,jnp.asarray(model['mean']),jnp.asarray(model['scale']),jax.random.key(88433+i)))
            raw=pred['raw'];initial=b['prefix_mask'][-1];truth=b['target_x'][1:21];oldtruth=b['target_x'][:20]
            valid=initial[None,None]*b['target_alive'][1:21]*b['target_alive'][:20]
            prior=np.concatenate([np.broadcast_to(b['prefix_x'][-1],raw[:1].shape),raw[:-1]],0)
            increments=np.diff(np.concatenate([np.zeros_like(pred['log_alive'][:1]),pred['log_alive']],0),axis=0)
            live=np.concatenate([np.ones_like(increments[:1]),np.cumprod(increments>=-np.log(2),axis=0)[:-1]],0)
            kept=valid*live
            observed_gap=midpoint_gap(oldtruth[...,16]*14,truth[...,16]*14,truth[...,17]*3)
            gap=midpoint_gap(prior[...,16]*14,raw[...,16]*14,raw[...,17]*3)
            squared=(raw[...,16]*14-truth[...,16]*14)**2
            record=dict(batch=i,real_live_contexts=int(valid.sum()),excluded_after_predicted_departure=int((valid-kept).sum()),
                observed_infeasible_contexts=int(((observed_gap>0)*valid).sum()),
                predicted_infeasible_contexts=int(((gap>0)*kept).sum()),
                predicted_infeasible_fraction=float(((gap>0)*kept).sum()/max(kept.sum(),1)),
                predicted_max_gap_mps=float((gap*kept).max()),
                speed_sse=float((squared*kept).sum(dtype=np.float64)),
                infeasible_speed_sse=float((squared*kept*(gap>0)).sum(dtype=np.float64)))
            records.append(record)
        summary={k:sum(r[k] for r in records) for k in ('real_live_contexts','excluded_after_predicted_departure','observed_infeasible_contexts','predicted_infeasible_contexts','speed_sse','infeasible_speed_sse')}
        summary['predicted_infeasible_fraction']=summary['predicted_infeasible_contexts']/max(summary['real_live_contexts']-summary['excluded_after_predicted_departure'],1)
        summary['infeasible_speed_sse_fraction']=summary['infeasible_speed_sse']/max(summary['speed_sse'],1e-12)
        result['models'][str(path.resolve())]=dict(batches=records,summary=summary);write(a.output,result)
        print(json.dumps(dict(model=str(path),**summary)),flush=True)
    if any(sha(path)!=h for path,h in hashes.items()):raise ValueError('Input changed during full-model diagnostic')
    result['status']='complete';write(a.output,result)


if __name__=='__main__':main()
