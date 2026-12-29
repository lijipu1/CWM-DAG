#!/usr/bin/env python3
"""Refit only the existing outgoing-prior control head on factual and paired data.

Retain the entire Graph-RSSM and every other parameter byte. Cache frozen prior
features, then optimize the original linear control projection. No new Actor.
"""
from pathlib import Path
import argparse,hashlib,json,os,pickle,shutil,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE','false')
import numpy as np
from src.wmrl import rssm as M,sequence_data as D,action_response as R,causal_rewards as C
TRAIN=set(range(1001,1025))|set(range(1049,1061));HELD={1006,1012,1018,1024,1054,1060}


def flatten_pairs(x,y,v):
    """sample,branch,batch,entity,feature -> example,branch,feature."""
    draws=x.shape[0]
    x=x.transpose(0,2,3,1,4).reshape(-1,2,x.shape[-1])
    y=np.tile(y.transpose(1,2,0).reshape(-1,2),(draws,1))
    v=np.tile(v.transpose(1,2,0).reshape(-1,2),(draws,1))
    keep=v.any(-1)
    return x[keep],y[keep],v[keep]


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for n in ('old-data','new-data','responses','parent','output'):ap.add_argument('--'+n,type=Path,required=True)
    ap.add_argument('--batches',type=int,default=768);ap.add_argument('--steps',type=int,default=5000);a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    a.output.mkdir(parents=True);save=lambda n,v:(a.output/n).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
    log=lambda **r:print(json.dumps(r),flush=True)
    data=a.parent.read_bytes();model=pickle.loads(data)
    pairs,manifest=R.load(a.responses,'train');fit=[r for r in pairs if r['metadata']['seed'] not in HELD];held=[r for r in pairs if r['metadata']['seed'] in HELD]
    dev,dev_manifest=R.load(a.responses,'development')
    protocol=dict(parent_sha256=hashlib.sha256(data).hexdigest(),seed=87191,factual_batches=a.batches,steps=a.steps,
        factual='original/new complete 36-seed pools sampled 2:1; outgoing mean and sampled prior at all scored frames; first four frames excluded',
        response='all verified fitting-pool interventions; common initial posterior and noise; next-control labels aligned by entity',
        objective='0.5 factual BCE + 0.5 paired BCE + paired probability-effect MSE; no class reweighting',
        selection='worst relative factual-held BCE, response-held BCE and response-held probability-effect MSE; include parent',
        normalization='factual fitting features only; every eighth factual batch held out',
        trainable=['ctrl_w','ctrl_b'],validation_is_blind=False,joint_qualified=False,actor_trained=False,
        response_manifest=manifest,development_manifest=dev_manifest,
        code_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),*sorted((ROOT/'src/wmrl').glob('*.py'))]})
    save('protocol.json',protocol)
    for name in protocol['code_sha256']:
        dst=a.output/'code_snapshot'/name;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,dst)
    old=D.load([a.old_data],seeds=TRAIN,interval_s=.4);log(event='loaded',domain='old',episodes=len(old))
    new=D.load([a.new_data],seeds=TRAIN,interval_s=.4);log(event='loaded',domain='new',episodes=len(new))
    if len(old)!=1728 or len(new)!=864:raise ValueError('Complete factual pools required')
    import jax,jax.numpy as jnp,optax
    from src.wmrl import rssm_training as T
    if not any(d.platform=='gpu' for d in jax.devices()):raise RuntimeError('GPU required')
    p=jax.tree.map(jnp.asarray,model['params']);mean=jnp.asarray(model['mean']);scale=jnp.asarray(model['scale'])
    @jax.jit
    def factual_features(b,key):
        states,_=T.posterior(p,b,mean,scale,key)
        h,mu,std=M.prior(p,tuple(v[:-1] for v in states),b['action'][:-1],jnp,raw=b['x'][:-1],mask=b['mask'][:-1],ctrl=b['ctrl'][:-1],lane=b['lane'][:-1])
        noise=jax.random.normal(jax.random.fold_in(key,41),mu.shape)
        _,target,valid=T.prior_control_predictions(p,states,b)
        valid=valid*(jnp.arange(valid.shape[0])>=4)[:,None,None]
        return jnp.stack([M.latent((h,mu),jnp),M.latent((h,mu+std*noise),jnp)]),target,valid
    caches={'fit':[],'held':[]};rng=np.random.default_rng(87191)
    for i in range(a.batches):
        b=D.sample(new if i%3==2 else old,rng,8,32,history_length=32,causal_history=C.history_mode(p))
        x,y,v=jax.device_get(factual_features(b,jax.random.key(87191+i)));keep=v>0
        caches['held' if i%8==7 else 'fit'].append((x[:,keep].reshape(-1,x.shape[-1]),np.tile(y[keep],2)))
        if (i+1)%128==0:log(event='features',batches=i+1,total=a.batches)
    for name,rows in caches.items():
        caches[name]=(np.concatenate([r[0] for r in rows]),np.concatenate([r[1] for r in rows]))
        np.savez_compressed(a.output/(name+'_factual.npz'),x=caches[name][0],y=caches[name][1])
    del old,new
    @jax.jit
    def pair_features(b,key):
        prefix={k.removeprefix('prefix_'):v for k,v in b.items() if k.startswith('prefix_')}
        states,_=T.posterior(p,prefix,mean,scale,key);dup=lambda v:jnp.stack([v,v])
        h,mu,std=M.prior(p,tuple(dup(v[-1]) for v in states),b['action'][0],jnp,
            raw=dup(prefix['x'][-1]),mask=dup(prefix['mask'][-1]),ctrl=dup(prefix['ctrl'][-1]),lane=dup(prefix['lane'][-1]))
        noise=jax.random.normal(jax.random.fold_in(key,42),mu.shape[1:])
        x=jnp.stack([M.latent((h,mu),jnp),M.latent((h,mu+std*noise[None]),jnp)])
        valid=prefix['mask'][-1]*b['target_alive'][1]*jnp.clip(prefix['x'][-1,...,12]+prefix['x'][-1,...,13],0,1)
        return x,b['target_ctrl'][1],valid
    paired={}
    for name,rows in [('fit',fit),('held',held),('development',dev)]:
        parts=[]
        for i in range(0,len(rows),8):
            x,y,v=jax.device_get(pair_features(R.sample(rows,np.arange(i,min(i+8,len(rows)))),jax.random.key(88191+i)))
            # Preserve teacher/intervention axis; mean/sample become examples.
            parts.append(flatten_pairs(x,y,v))
        paired[name]=tuple(np.concatenate([r[k] for r in parts]) for k in range(3))
        np.savez_compressed(a.output/(name+'_pairs.npz'),x=paired[name][0],y=paired[name][1],valid=paired[name][2])
    x,y=caches['fit'];norm=x.mean(0);norm_scale=np.maximum(x.std(0),.1)
    normalize=lambda z:(z-norm)/norm_scale
    caches={k:(normalize(x),y) for k,(x,y) in caches.items()};paired={k:(normalize(x),y,v) for k,(x,y,v) in paired.items()}
    w=np.asarray(p['ctrl_w'])[:,0];bias=np.asarray(p['ctrl_b'])[0]
    theta=dict(w=jnp.asarray(w*norm_scale),b=jnp.asarray(bias+norm@w));original=jax.tree.map(lambda v:v.copy(),theta)
    opt=optax.chain(optax.clip_by_global_norm(10),optax.adam(1e-3));state=opt.init(theta)
    @jax.jit
    def statistics(theta,x,y,px,py,pv):
        z=x@theta['w']+theta['b'];pz=px@theta['w']+theta['b'];prob=jax.nn.sigmoid(pz)
        factual=T.bce(z,y).mean();pair=(T.bce(pz,py)*pv).sum()/jnp.maximum(pv.sum(),1)
        common=pv[:,0]*pv[:,1];error=(prob[:,1]-prob[:,0]-(py[:,1]-py[:,0]))**2
        effect=(error*common).sum()/jnp.maximum(common.sum(),1)
        return factual,pair,effect
    @jax.jit
    def update(theta,state,x,y,px,py,pv):
        def objective(theta):
            f,b,e=statistics(theta,x,y,px,py,pv)
            return .5*(f+b)+e
        loss,g=jax.value_and_grad(objective)(theta);u,state=opt.update(g,state,theta)
        return optax.apply_updates(theta,u),state,loss
    def audit(theta,split):
        fx,fy=caches['held'];px,py,pv=paired[split]
        r=jax.device_get(statistics(theta,fx,fy,px,py,pv))
        return dict(zip(('factual_bce','pair_bce','pair_effect_mse'),map(float,r)))
    initial=audit(theta,'held');save('initial_held.json',initial);best=jax.device_get(theta);selected=dict(step=0,score=1.,metrics=initial)
    for step in range(1,a.steps+1):
        fx,fy=caches['fit'];px,py,pv=paired['fit'];i=rng.integers(len(fx),size=4096);j=rng.integers(len(px),size=2048)
        theta,state,loss=update(theta,state,fx[i],fy[i],px[j],py[j],pv[j])
        if step%250==0 or step==a.steps:
            if not np.isfinite(float(loss)):raise ValueError('Nonfinite control fit')
            metrics=audit(theta,'held');score=max(metrics[k]/max(initial[k],1e-9) for k in initial)
            if score<selected['score']:selected=dict(step=step,score=score,metrics=metrics);best=jax.device_get(theta)
            log(event='held',step=step,score=score,selected_step=selected['step'],metrics=metrics)
    params={k:np.array(v,copy=True) for k,v in model['params'].items()}
    params['ctrl_w']=(np.asarray(best['w'])/norm_scale)[:,None].astype(params['ctrl_w'].dtype)
    params['ctrl_b']=np.asarray([np.asarray(best['b'])-norm@(np.asarray(best['w'])/norm_scale)],dtype=params['ctrl_b'].dtype)
    if selected['step']==0:
        params['ctrl_w']=model['params']['ctrl_w'].copy();params['ctrl_b']=model['params']['ctrl_b'].copy()
    for k,v in params.items():
        if k not in ('ctrl_w','ctrl_b') and not np.array_equal(v,model['params'][k]):raise AssertionError('Frozen parameter changed')
    result=dict(selection=selected,development_parent=audit(original,'development'),development_selected=audit(best,'development'),
        all_other_parameters_byte_equal=True,joint_qualified=False,formal_acceptance_evaluated=False)
    with (a.output/'world_model.pkl').open('wb') as f:pickle.dump(dict(model,params=params,control_prior_refit=protocol,joint_qualified=False),f)
    save('fit_report.json',result);log(event='complete',**result)


if __name__=='__main__':main()
