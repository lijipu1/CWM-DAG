#!/usr/bin/env python3
"""Calibrate the complete arrival MLP using factual and paired intervention data.

Every original input, hidden layer, rate channel and empirical entry remains.
Training pairs have equal observed next-arrival counts; their Poisson-rate
consistency is an additional supervised objective, never an inference shortcut.
"""
from pathlib import Path
import argparse,hashlib,json,os,shutil,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from src.wmrl import arrivals as A
from scripts.wmrl_atomic_json import write as atomic_json
HEAD=tuple(f'{name}{i}' for i in range(3) for name in ('w','b'))


def poisson_nll(rate,target,xp=np):return xp.mean(rate-target*xp.log(rate))


def consistency(rate,xp=np):
    left,right=rate[...,0,:],rate[...,1,:]
    return .5*xp.mean((left-right)*(xp.log(left)-xp.log(right)))


def validate_pairs(target):
    if not np.array_equal(target[:,:,0],target[:,:,1]):
        raise ValueError('The predeclared zero-arrival-effect protocol does not cover this dataset; retain and redesign, never drop differing cases')


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--facts',type=Path,required=True)
    ap.add_argument('--pairs',type=Path,required=True);ap.add_argument('--parent',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True);ap.add_argument('--steps',type=int,default=5000)
    ap.add_argument('--paired-nll-weight',type=float,default=1.,help='Explicit control for repeated intervention-time likelihood; factual NLL and consistency remain active')
    a=ap.parse_args()
    if a.steps<1:raise ValueError('Positive training step budget required')
    if a.paired_nll_weight<0:raise ValueError('Paired likelihood weight must be nonnegative')
    if a.output.exists():raise FileExistsError(a.output)
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='2':raise ValueError('Explicit GPU2 execution required')
    fm=json.loads((a.facts/'manifest.json').read_text());pm=json.loads((a.pairs/'manifest.json').read_text())
    if fm['status']!='complete' or pm['status']!='complete':raise ValueError('Data extraction unfinished')
    if fm['episodes']!={'old_train':1728,'new_train':864,'old_development':576,'new_development':288}:
        raise ValueError('Complete old/new36/12 pools required')
    if (pm['cases'],pm['fitting'],pm['held'])!=(2528,2128,400):raise ValueError('Complete causal training pool required')
    facts={}
    for name,row in fm['caches'].items():
        p=Path(row['path'])
        if hashlib.sha256(p.read_bytes()).hexdigest()!=row['sha256']:raise ValueError('Factual cache changed')
        with np.load(p) as z:facts[name]={k:z[k] for k in ('features','target','target20')}
    path=a.pairs/'paired_arrivals.npz'
    if hashlib.sha256(path.read_bytes()).hexdigest()!=pm['cache_sha256']:raise ValueError('Paired cache changed')
    with np.load(path) as z:px=z['features'];py=z['target'];held=z['held']
    validate_pairs(py);fit=np.flatnonzero(~held)
    domains={d:np.array([i for i,r in enumerate(pm['metadata']) if held[i] and r['domain']==d]) for d in sorted({r['domain'] for r in pm['metadata']})}
    with np.load(a.parent) as z:parent={k:z[k] for k in z.files}
    A.validate_model(parent)
    if any(parent[k].dtype!=np.float32 for k in HEAD):raise ValueError('Unexpected parent rate-head dtype')
    files=[Path(__file__),ROOT/'scripts/wmrl_atomic_json.py',*sorted((ROOT/'src/wmrl').glob('*.py'))]
    hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    protocol=dict(steps=a.steps,seed=71219,learning_rate=.0001,factual_batch_per_domain=1024,paired_case_batch=32,
        loss=f'0.5 old factual NLL + 0.5 new factual NLL + {a.paired_nll_weight:g} paired NLL + 10 symmetric Poisson-rate KL',
        paired_nll_weight=a.paired_nll_weight,
        consistency_weight=10.,selection='Worst old/new complete reused-development NLL and each intervention-held domain NLL/consistency relative to parent; every500 steps plus0; fixed final also saved',
        input_features=A.FEATURE_DIM,all_layers_and_inputs_retained=True,empirical_bank_frozen=True,
        development_is_blind=False,blind_used=False,scope='Arrival head only; independent population and joint model gates still required',
        parent_sha256=hashlib.sha256(a.parent.read_bytes()).hexdigest(),source_sha256=hashes,
        factual_manifest_sha256=hashlib.sha256((a.facts/'manifest.json').read_bytes()).hexdigest(),paired_manifest_sha256=hashlib.sha256((a.pairs/'manifest.json').read_bytes()).hexdigest(),
        actor_trained=False,population_qualified=False,joint_qualified=False)
    a.output.mkdir(parents=True);save=lambda name,value:atomic_json(a.output/name,value);save('protocol.json',protocol)
    for n in hashes:
        dest=a.output/'code_snapshot'/n;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/n,dest)
    import jax,jax.numpy as jnp,optax
    if not any(d.platform=='gpu' for d in jax.devices()) or len(jax.devices())!=1:raise ValueError('One explicit GPU required')
    head={k:jnp.asarray(parent[k]) for k in HEAD};normal={k:jnp.asarray(parent[k]) for k in ('mean','scale')}
    optimizer=optax.chain(optax.clip_by_global_norm(10),optax.adam(.0001));state=optimizer.init(head)
    @jax.jit
    def step(h,state,ox,oy,nx,ny,x,y):
        def loss(h):
            p={**h,**normal};old=poisson_nll(A.rates(p,ox,jnp),oy,jnp);new=poisson_nll(A.rates(p,nx,jnp),ny,jnp)
            rates=A.rates(p,x,jnp);paired=poisson_nll(rates,y,jnp);effect=consistency(rates,jnp)
            return .5*(old+new)+a.paired_nll_weight*paired+10*effect,dict(old_nll=old,new_nll=new,paired_nll=paired,consistency=effect)
        (_,metrics),gradient=jax.value_and_grad(loss,has_aux=True)(h);update,state=optimizer.update(gradient,state,h)
        return optax.apply_updates(h,update),state,metrics
    @jax.jit
    def predict(h,x):return A.rates({**h,**normal},x,jnp)
    def evaluate(h):
        result={}
        for domain in ('old','new'):
            data=facts[domain+'_development'];sums=np.zeros(4);expected=np.zeros(24);n=0
            for i in range(0,len(data['features']),65536):
                rate=np.asarray(predict(h,data['features'][i:i+65536])).astype(np.float64);y=data['target'][i:i+65536]
                twenty=data['target20'][i:i+65536];sums[:2]+=[np.sum(rate-y*np.log(rate)),np.sum((20*rate-twenty)**2)]
                expected+=rate.sum(0);n+=len(rate)
            result[domain]=dict(nll=float(sums[0]/(24*n)),constant_current_rate_h20_mse=float(sums[1]/(24*n)),
                expected_arrivals=expected.tolist(),actual_arrivals=data['target'].sum(0,dtype=np.float64).tolist(),frames=n)
        result['paired']={}
        for name,indices in domains.items():
            losses=[]
            for start in range(0,len(indices),128):
                ix=indices[start:start+128];rate=np.asarray(predict(h,px[ix])).astype(np.float64)
                losses.append((len(ix),float(consistency(rate)),float(poisson_nll(rate,py[ix]))))
            result['paired'][name]=dict(cases=len(indices),consistency=sum(n*v for n,v,_ in losses)/len(indices),nll=sum(n*v for n,_,v in losses)/len(indices))
        return result
    def export(name,h):
        merged=dict(parent,**jax.device_get(h));path=a.output/name;np.savez_compressed(path,**merged)
        with np.load(path) as z:
            for k in parent:
                if k in HEAD:continue
                value=z[k]
                if value.dtype!=parent[k].dtype or value.shape!=parent[k].shape or value.tobytes()!=parent[k].tobytes():raise ValueError('Frozen arrival parameter changed: '+k)
        return hashlib.sha256(path.read_bytes()).hexdigest()
    baseline=evaluate(head);save('initial_metrics.json',baseline)
    selected=dict(step=0,score=1.,metrics=baseline,sha256=export('selected_arrival_model.npz',head));save('selection.json',selected)
    rng=np.random.default_rng(71219)
    for t in range(1,a.steps+1):
        old=facts['old_train'];new=facts['new_train'];oi=rng.integers(len(old['features']),size=1024);ni=rng.integers(len(new['features']),size=1024)
        pi=rng.choice(fit,size=32)
        head,state,metrics=step(head,state,old['features'][oi],old['target'][oi],new['features'][ni],new['target'][ni],px[pi],py[pi])
        metrics={k:float(v) for k,v in metrics.items()}
        if not all(np.isfinite(v) for v in metrics.values()):raise ValueError('Nonfinite arrival update')
        if t%100==0:print(json.dumps(dict(event='fit',step=t,metrics=metrics)),flush=True)
        if t%500==0 or t==a.steps:
            report=evaluate(head)
            score=max([report[d]['nll']/baseline[d]['nll'] for d in ('old','new')]+[
                r[k]/max(baseline['paired'][d][k],1e-12) for d,r in report['paired'].items() for k in ('nll','consistency')])
            sha=export(f'step_{t:05d}.npz',head)
            if score<selected['score']:
                selected=dict(step=t,score=score,metrics=report,sha256=export('selected_arrival_model.npz',head));save('selection.json',selected)
            save(f'audit_{t:05d}.json',dict(step=t,score=score,metrics=report,sha256=sha))
            print(json.dumps(dict(event='audit',step=t,score=score,metrics=report,selected_step=selected['step'])),flush=True)
    final_sha=export('final_arrival_model.npz',head)
    if any(hashlib.sha256((ROOT/n).read_bytes()).hexdigest()!=h for n,h in hashes.items()):raise ValueError('Source changed')
    save('report.json',dict(status='complete',selection=selected,final_sha256=final_sha,final_metrics=report,
        frozen_arrays_byte_equal=[k for k in parent if k not in HEAD],population_qualified=False,joint_qualified=False,actor_trained=False))
    print(json.dumps(dict(event='complete',selected_step=selected['step'],population_qualified=False)),flush=True)


if __name__=='__main__':main()
