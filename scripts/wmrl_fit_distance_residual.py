#!/usr/bin/env python3
"""Fit an original motion output column to uncensored factual residual labels.

All graph/recurrent/decoder modules remain; only one selected output column fits.
Next observations are labels, never inputs. Forward physical bounds stay exact.
"""
from pathlib import Path
import argparse,hashlib,json,os,pickle,shutil,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE','false')
import numpy as np
from src.wmrl import sequence_data as D,rssm as M
TRAIN=set(range(1001,1025))|set(range(1049,1061))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--old-data',type=Path,required=True);ap.add_argument('--new-data',type=Path,required=True)
    ap.add_argument('--parent',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--batches',type=int,default=1536)
    ap.add_argument('--feature',choices=['distance','speed'],default='distance');a=ap.parse_args()
    feature=15 if a.feature=='distance' else 16
    if a.output.exists():raise FileExistsError(a.output)
    if a.batches<3 or a.batches%3:raise ValueError('Complete old/new 2:1 cycles required')
    a.output.mkdir(parents=True);save=lambda n,v:(a.output/n).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
    data=a.parent.read_bytes();parent=pickle.loads(data)
    protocol=dict(parent_sha256=hashlib.sha256(data).hexdigest(),seed=10151,batches=a.batches,batch=8,
        training_seeds=sorted(TRAIN),domains='original1728 and new864 full training replay, uniform windows2:1',
        objective='weighted linear ridge on inverse-tanh next-'+a.feature+' residual, shared frozen decoder hidden features',
        feature=a.feature,feature_index=feature,
        latent='equal mean-prior and sampled-prior features, common factual targets',ridge=.001,
        selection='fixed training-only ridge; no development labels select coefficients',
        trainable=f'existing delta1_w[:,{feature}] and delta1_b[{feature}] only; all other parameters byte-identical',
        bounds='unchanged original physical forward projection; no true target omitted from physical audits',
        joint_qualified=False,actor_trained=False,formal_acceptance_evaluated=False,
        sources=dict(old=str(a.old_data.resolve()),new=str(a.new_data.resolve())),
        code_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),*sorted((ROOT/'src/wmrl').glob('*.py'))]})
    save('protocol.json',protocol)
    for name in protocol['code_sha256']:
        dest=a.output/'code_snapshot'/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,dest)
    old=D.load([a.old_data],seeds=TRAIN,interval_s=.4);print(json.dumps(dict(loaded='old',episodes=len(old))),flush=True)
    new=D.load([a.new_data],seeds=TRAIN,interval_s=.4);print(json.dumps(dict(loaded='new',episodes=len(new))),flush=True)
    if len(old)!=1728 or len(new)!=864:raise ValueError('Complete factual pools required')
    import jax,jax.numpy as jnp
    from src.wmrl import rssm_training as T
    if not any(d.platform=='gpu' for d in jax.devices()):raise RuntimeError('GPU required')
    p=jax.tree.map(jnp.asarray,parent['params']);mean=jnp.asarray(parent['mean']);scale=jnp.asarray(parent['scale'])
    @jax.jit
    def features(b,key):
        states,_=T.posterior(p,b,mean,scale,key);state=tuple(v[:-1] for v in states)
        raw=b['x'][:-1];mask=b['mask'][:-1]
        h,mu,std=M.prior(p,state,b['action'][:-1],jnp,raw=raw,mask=mask,ctrl=b['ctrl'][:-1],lane=b['lane'][:-1])
        noise=jax.random.normal(jax.random.fold_in(key,1721),mu.shape)
        hidden=jnp.stack([M.relu(M.dense(p,'dec0',M.latent((h,z),jnp)),jnp) for z in (mu,mu+std*noise)])
        alive=M.align_by_vid(b['mask'][1:,...,None],b['vid'][1:],b['vid'][:-1],mask,jnp)[...,0]
        target=M.align_by_vid(b['x'][1:],b['vid'][1:],b['vid'][:-1],mask,jnp)[...,feature]
        speed=jnp.clip(raw[...,16]*14,0,16.8);acceleration=raw[...,17]*3;dt=.4
        next_speed=jnp.clip(speed+acceleration*dt,0,16.8)
        event_time=jnp.where(acceleration<0,speed/jnp.maximum(-acceleration,1e-6),(16.8-speed)/jnp.maximum(acceleration,1e-6))
        duration=jnp.clip(event_time,0,dt)
        travel=speed*duration+.5*acceleration*duration**2+next_speed*(dt-duration)
        base=jnp.maximum(raw[...,15]-travel/100,0) if feature==15 else next_speed/14
        correction=2*(target-base)/scale[feature]
        label=jnp.arctanh(jnp.clip(correction,-.999,.999))
        current=mask*(jnp.arange(mask.shape[0])>=4)[:,None,None]
        weight=current*alive/jnp.maximum(current.sum(),1)
        return hidden,label,weight,jnp.sum((jnp.abs(correction)>=.999)*current*alive),jnp.sum(current*alive)
    dim=parent['params']['delta1_w'].shape[0]+1
    xx=np.zeros((dim,dim),np.float64);xy=np.zeros(dim,np.float64);yy=total=0.;outside=contexts=0.
    rng=np.random.default_rng(10151)
    for i in range(a.batches):
        domain=new if i%3==2 else old
        b=D.sample(domain,rng,8,32,history_length=32,arrival_context=True)
        hidden,label,weight,clipped,count=jax.device_get(features(b,jax.random.key(10151+i)))
        take=weight>0;labels=label[take].astype(np.float64);weights=weight[take].astype(np.float64)*.5
        for values in hidden:
            x=np.c_[values[take].astype(np.float64),np.ones(len(labels))]
            xx+=x.T@(x*weights[:,None]);xy+=x.T@(labels*weights);yy+=np.sum(labels**2*weights);total+=weights.sum()
        outside+=float(clipped);contexts+=float(count)
        if (i+1)%128==0:print(json.dumps(dict(batches=i+1,total=a.batches,contexts=contexts)),flush=True)
    xmean=xx[:-1,-1]/total;cov=xx[:-1,:-1]/total-np.outer(xmean,xmean)
    xscale=np.maximum(np.sqrt(np.maximum(np.diag(cov),0)),.01)
    target_mean=xy[-1]/total;cross=(xy[:-1]/total-xmean*target_mean)/xscale
    normalized=cov/(xscale[:,None]*xscale[None,:])
    theta=np.linalg.solve(normalized+.001*np.eye(dim-1),cross)/xscale
    theta=np.r_[theta,target_mean-xmean@theta]
    prior=np.r_[parent['params']['delta1_w'][:,feature],parent['params']['delta1_b'][feature]]
    objective=lambda w:float((w@xx@w-2*w@xy+yy)/total)
    trained={k:np.array(v,copy=True) for k,v in parent['params'].items()}
    trained['delta1_w'][:,feature]=theta[:-1];trained['delta1_b'][feature]=theta[-1]
    for k,v in parent['params'].items():
        if k not in ('delta1_w','delta1_b'):np.testing.assert_array_equal(v,trained[k])
        else:np.testing.assert_array_equal(np.delete(v,feature,axis=-1),np.delete(trained[k],feature,axis=-1))
    report=dict(feature=a.feature,contexts=contexts,outside_inverse_tanh_range=outside,weighted_training_residual_mse_before=objective(prior),
        weighted_training_residual_mse_after=objective(theta),all_other_parameters_byte_equal=True,joint_qualified=False)
    save('fit_report.json',report);np.savez(a.output/'sufficient_statistics.npz',xx=xx,xy=xy,yy=yy,total=total,coefficients=theta)
    with (a.output/'world_model.pkl').open('wb') as f:pickle.dump(dict(parent,params=trained,protocol=protocol,report=report,joint_qualified=False),f)
    print(json.dumps(dict(event='complete',**report)),flush=True)


if __name__=='__main__':main()
