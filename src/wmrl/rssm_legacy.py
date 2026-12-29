"""Small Gaussian recurrent state-space model for typed vehicle observations.

Shared NumPy/JAX equations make exported recurrent policy inference testable.
This is a new research model, independent of the frozen V235 checkpoint.
"""
from __future__ import annotations
import numpy as np
from src.wmrl.obs import MAX_TOKENS as N, N_FEATURES as F

H, Z, E = 128, 32, 128
ACTIONS = np.array([[0,0,0], [0.5,0,0], [-0.5,0,0], [0,0.25,0], [0,0,1], [0,0,-1]], np.float32)
K = len(ACTIONS)


def dense(p, name, x):
    return x @ p[name+'_w'] + p[name+'_b']


def relu(x, xp):
    return xp.maximum(x, 0) + 0.01*xp.minimum(x, 0)


def sigmoid(x, xp):
    return 0.5*(xp.tanh(x*0.5)+1)


def std(raw, xp):
    x = xp.clip(raw, -5, 2)
    return 0.1 + xp.maximum(x, 0) + xp.log1p(xp.exp(-xp.abs(x)))


def init(seed=0):
    rng = np.random.default_rng(seed); p = {}
    def layer(name, ni, no, gain=1):
        p[name+'_w'] = (rng.normal(size=(ni,no))*np.sqrt(2/ni)*gain).astype(np.float32)
        p[name+'_b'] = np.zeros(no, np.float32)
    layer('enc0', N*(F+2), 256); layer('enc1',256,E)
    layer('action',N*3,64)
    layer('gates',Z+64+H,2*H,0.5)
    layer('candidate',Z+64+H,H,0.5)
    layer('prior0',H,128);layer('prior1',128,2*Z,0.1)
    layer('post0',H+E,128);layer('post1',128,2*Z,0.1)
    layer('dec0',H+Z,256);layer('dec1',256,N*F,0.1)
    layer('mask',H+Z,N,0.1);layer('ctrl',H+Z,N,0.1)
    layer('reward0',H+Z,128);layer('reward1',128,3,0.1)
    layer('done',H+Z,1,0.1)
    layer('aux0',F+H+Z,64);layer('aux1',64,3,0.1)
    return p


def latent(state, xp):
    return xp.concatenate(state, -1)


def normalized(x, mask, mean, scale, xp):
    return xp.clip((x-mean)/scale, -10, 10)*mask[...,None]


def prior(p, state, action, xp):
    h,z=state
    a=relu(dense(p,'action',action.reshape(action.shape[:-2]+(N*3,))),xp)
    inputs=xp.concatenate([z,a],-1)
    gates=sigmoid(dense(p,'gates',xp.concatenate([inputs,h],-1)),xp)
    reset,update=xp.split(gates,2,-1)
    candidate=xp.tanh(dense(p,'candidate',xp.concatenate([inputs,reset*h],-1)))
    h=update*h+(1-update)*candidate
    mu,raw=xp.split(dense(p,'prior1',relu(dense(p,'prior0',h),xp)),2,-1)
    return h,mu,std(raw,xp)


def observe(p,state,previous,x,mask,ctrl,mean,scale,noise,xp):
    h,pm,ps=prior(p,state,previous,xp)
    xn=normalized(x,mask,mean,scale,xp)
    flat=xp.concatenate([xn.reshape(xn.shape[:-2]+(N*F,)),mask,ctrl],-1)
    emb=relu(dense(p,'enc1',relu(dense(p,'enc0',flat),xp)),xp)
    mu,raw=xp.split(dense(p,'post1',relu(dense(p,'post0',xp.concatenate([h,emb],-1)),xp)),2,-1)
    scale_post=std(raw,xp)
    return (h,mu+scale_post*noise),(mu,scale_post,pm,ps)


def decode(p,state,xp):
    s=latent(state,xp)
    x=dense(p,'dec1',relu(dense(p,'dec0',s),xp)).reshape(s.shape[:-1]+(N,F))
    return x,dense(p,'mask',s),dense(p,'ctrl',s)


def rewards(p,state,xp):
    s=latent(state,xp)
    return dense(p,'reward1',relu(dense(p,'reward0',s),xp)),dense(p,'done',s)[...,0]


def auxiliary(p,state,xn,xp):
    s=xp.broadcast_to(latent(state,xp)[...,None,:],xn.shape[:-1]+(H+Z,))
    return dense(p,'aux1',relu(dense(p,'aux0',xp.concatenate([xn,s],-1)),xp))


def init_actor(seed=0, teacher_bias=5.0):
    rng=np.random.default_rng(seed);p={}
    for name,ni,no,gain in [('a0',F+H+Z,64,1),('a1',64,K,0)]:
        p[name+'_w']=(rng.normal(size=(ni,no))*np.sqrt(2/ni)*gain).astype(np.float32)
        p[name+'_b']=np.zeros(no,np.float32)
    p['a1_b'][0]=teacher_bias
    return p


def actor(p,state,xn,ctrl,xp):
    s=xp.broadcast_to(latent(state,xp)[...,None,:],xn.shape[:-1]+(H+Z,))
    logits=dense(p,'a1',relu(dense(p,'a0',xp.concatenate([xn,s],-1)),xp))
    fallback=xp.concatenate([xp.zeros_like(logits[...,:1]),xp.full_like(logits[...,1:],-1e9)],-1)
    return xp.where(ctrl[...,None]>0.5,logits,fallback)


def init_critic(seed=0):
    rng=np.random.default_rng(seed);p={}
    for kind in ('coop','tail','hdv'):
        for name,ni,no,gain in [(kind+'0',H+Z,128,1),(kind+'1',128,1,0.1)]:
            p[name+'_w']=(rng.normal(size=(ni,no))*np.sqrt(2/ni)*gain).astype(np.float32)
            p[name+'_b']=np.zeros(no,np.float32)
    return p


def critic(p,state,xp):
    return xp.concatenate([dense(p,k+'1',relu(dense(p,k+'0',latent(state,xp)),xp))
                           for k in ('coop','tail','hdv')],-1)


class RecurrentPolicy:
    """Deterministic posterior-mean policy, with one state advance per 1 s call."""
    def __init__(self,params,meta):
        self.wm={k[3:]:v for k,v in params.items() if k.startswith('wm_')}
        self.policy={k[6:]:v for k,v in params.items() if k.startswith('actor_')}
        self.mean=params['x_mean'];self.scale=params['x_scale']
        self.state=(np.zeros((1,H),np.float32),np.zeros((1,Z),np.float32))
        self.previous=np.zeros((1,N,3),np.float32)
        self.meta=meta

    def act(self,x,mask,ctrl):
        self.state,_=observe(self.wm,self.state,self.previous,x[None],mask[None].astype(np.float32),
                              ctrl[None].astype(np.float32),self.mean,self.scale,np.zeros((1,Z),np.float32),np)
        xn=normalized(x[None],mask[None],self.mean,self.scale,np)
        logits=actor(self.policy,self.state,xn,ctrl[None],np)
        action=ACTIONS[np.argmax(logits,axis=-1)]
        self.previous=action.astype(np.float32)
        return action[0]


def export(path,wm,actor_params,meta):
    import json
    from pathlib import Path
    params={'wm_'+k:np.asarray(v) for k,v in wm['params'].items()}
    params.update({'actor_'+k:np.asarray(v) for k,v in actor_params.items()})
    params.update(x_mean=wm['mean'],x_scale=wm['scale'])
    np.savez(path,**params)
    Path(path).with_suffix('.json').write_text(json.dumps(dict(meta,policy_kind='rssm_actor_critic_v1',n_features=F,action_interval_s=1.0),indent=2)+'\n')
