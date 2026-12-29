"""JAX/Flax PPO, local-actor MAPPO, and twin-Q automatic-temperature SAC.

All observations and rewards are causal. NonCoop-Rule/native output is never
available to this module. Two-layer 128-wide four-head relational attention.
"""
from pathlib import Path
import json, pickle, os
import numpy as np
import jax
import jax.numpy as jnp
import flax.linen as nn
import optax
from src.wmrl.obs import MAX_TOKENS as N, N_FEATURES as D


def masked_mean(x,m,axis=-1):
    return (x*m).sum(axis)/jnp.maximum(m.sum(axis),1)


class Encoder(nn.Module):
    local: bool=False
    @nn.compact
    def __call__(self,x,mask,conflict,local):
        raw=nn.Dense(128,name='input')(x);h=raw
        allowed=(local if self.local else jnp.ones_like(local,dtype=bool)) & mask[...,None,:]
        for k in range(2):
            # Local keys/values NEVER contain other agents' neighborhood messages.
            # Thus two layers cannot leak a hidden two-hop vehicle into ego i.
            source=raw if self.local else h
            q=nn.Dense(128,name=f'q{k}')(h).reshape(*h.shape[:-1],4,32)
            key=nn.Dense(128,name=f'k{k}')(source).reshape(*h.shape[:-1],4,32)
            value=nn.Dense(128,name=f'v{k}')(source).reshape(*h.shape[:-1],4,32)
            score=jnp.einsum('...ihd,...jhd->...hij',q,key)/np.sqrt(32)
            bias=self.param(f'conflict_bias{k}',nn.initializers.zeros,(4,))
            score=score+bias[:,None,None]*conflict[...,None,:,:]
            weight=jax.nn.softmax(jnp.where(allowed[...,None,:,:],score,-1e9),axis=-1)
            message=jnp.einsum('...hij,...jhd->...ihd',weight,value).reshape(h.shape)
            h=nn.LayerNorm(name=f'norm{k}')(h+nn.Dense(128,name=f'o{k}')(message))
            h=nn.LayerNorm(name=f'ffnorm{k}')(h+nn.Dense(128,name=f'ffout{k}')(nn.gelu(nn.Dense(256,name=f'ff{k}')(h))))
            h=h*mask[...,None]
        return h


class Actor(nn.Module):
    local:bool=False
    @nn.compact
    def __call__(self,o):
        h=Encoder(self.local)(o['x'],o['mask'],o['conflict'],o['local'])
        mu=nn.Dense(2,kernel_init=nn.initializers.orthogonal(.01))(h)
        logstd=jnp.clip(self.param('logstd',nn.initializers.constant(-.5),(2,)),-5.,2.)
        return mu,jnp.broadcast_to(logstd,mu.shape)


class Value(nn.Module):
    per_agent:bool=False
    @nn.compact
    def __call__(self,o):
        h=Encoder()(o['x'],o['mask'],o['conflict'],o['local'])
        g=masked_mean(h,o['mask'][...,None],axis=-2)
        if self.per_agent:
            h=jnp.concatenate([h,jnp.broadcast_to(g[...,None,:],h.shape)],axis=-1)
        else:h=g
        return nn.Dense(1)(nn.tanh(nn.Dense(128)(h)))[...,0]


class QNetwork(nn.Module):
    @nn.compact
    def __call__(self,o,a):
        x=jnp.concatenate([o['x'],a*o['control'][...,None]],axis=-1)
        h=Encoder()(x,o['mask'],o['conflict'],o['local'])
        g=masked_mean(h,o['mask'][...,None],axis=-2)
        return nn.Dense(1)(nn.relu(nn.Dense(128)(g)))[...,0]


def gaussian_logprob(mu,logstd,u):
    return (-.5*((u-mu)*jnp.exp(-logstd))**2-logstd-.5*np.log(2*np.pi)).sum(-1)


def squash_logprob(mu,logstd,u):
    # Stable exact tanh change-of-variables correction (no epsilon bias).
    correction=(2*(np.log(2)-u-jax.nn.softplus(-2*u))).sum(-1)
    return gaussian_logprob(mu,logstd,u)-correction


def sample(actor,params,o,key,deterministic=False):
    mu,ls=actor.apply({'params':params},o)
    u=mu if deterministic else mu+jnp.exp(ls)*jax.random.normal(key,mu.shape)
    action=jnp.tanh(u)*o['control'][...,None]
    lp=squash_logprob(mu,ls,u)*o['control']
    return action,u,lp


def empty_obs(batch=None):
    shape=() if batch is None else (batch,)
    return dict(x=np.zeros((*shape,N,D),np.float32),mask=np.zeros((*shape,N),bool),
        control=np.zeros((*shape,N),bool),conflict=np.zeros((*shape,N,N),np.float32),local=np.zeros((*shape,N,N),bool))


class Learner:
    def __init__(self,algorithm,seed=1001,require_gpu=True,diagnostic_dir=None):
        if algorithm not in ('PPO','MAPPO','SAC'):raise ValueError(algorithm)
        if require_gpu and jax.default_backend()!='gpu':raise RuntimeError('CUDA GPU 2 required')
        self.algorithm=algorithm;self.key=jax.random.PRNGKey(seed);self.rng=np.random.default_rng(seed)
        self.diagnostic_dir=Path(diagnostic_dir) if diagnostic_dir is not None else Path(__file__).resolve().parents[2]/'stage9_evidence/rl_training'/algorithm
        self.actor=Actor(algorithm=='MAPPO');self.value=Value(algorithm=='MAPPO');self.q=QNetwork()
        self.opt=optax.chain(optax.clip_by_global_norm(.5),optax.adam(3e-4))
        self.alpha_opt=optax.adam(3e-4);self.logalpha=jnp.array(0.,jnp.float32);self.alpha_state=self.alpha_opt.init(self.logalpha)
        o=empty_obs(1);self.key,k1,k2,k3=jax.random.split(self.key,4)
        self.ap=self.actor.init(k1,o)['params'];self.astate=self.opt.init(self.ap)
        self.vp=self.value.init(k2,o)['params'];self.vstate=self.opt.init(self.vp)
        self.qp=(self.q.init(k2,o,np.zeros((1,N,2),np.float32))['params'],self.q.init(k3,o,np.zeros((1,N,2),np.float32))['params'])
        self.qstate=self.opt.init(self.qp);self.target=self.qp
        self.count=0;self.episodes=0;self.replay=[];self.logs=[]
        self.return_count=0.;self.return_sum=0.;self.return_sq=0.;self.scale=1.
        self.act_jit=jax.jit(lambda p,v,o,k: (*sample(self.actor,p,o,k),self.value.apply({'params':v},o)))
        self.eval_jit=jax.jit(lambda p,o,k: sample(self.actor,p,o,k,True)[0])
        self.ppo_jit=jax.jit(self._ppo_step);self.sac_jit=jax.jit(self._sac_step)

    def _ppo_step(self,ap,ast,vp,vst,b,scale):
        o=b['obs'];active=o['control'].astype(jnp.float32)
        def aloss(p):
            mu,ls=self.actor.apply({'params':p},o);lp=squash_logprob(mu,ls,b['u'])*active
            if self.algorithm=='PPO':
                logratio=(lp-b['logp']).sum(-1);weight=(active.sum(-1)>0).astype(jnp.float32)
            else:logratio=lp-b['logp'];weight=active
            ratio=jnp.exp(jnp.clip(logratio,-20.,20.));adv=b['adv']
            objective=jnp.minimum(ratio*adv,jnp.clip(ratio,.8,1.2)*adv)
            # Gaussian entropy proxy; exact action density is used for ratios.
            entropy=masked_mean((ls+.5*np.log(2*np.pi*np.e)).sum(-1),active).mean()
            loss=-masked_mean(objective.reshape(-1),weight.reshape(-1))-.01*entropy
            return loss,entropy
        (al,ent),ag=jax.value_and_grad(aloss,has_aux=True)(ap)
        au,ast=self.opt.update(ag,ast,ap);ap=optax.apply_updates(ap,au)
        def vloss(p):
            value=self.value.apply({'params':p},o)
            old=b['value'];target=b['return'];clipped=old+jnp.clip(value-old,-.2*scale,.2*scale)
            loss=jnp.maximum(((value-target)/scale)**2,((clipped-target)/scale)**2)
            if self.algorithm=='MAPPO':return .5*masked_mean(loss.reshape(-1),active.reshape(-1))
            return .5*loss.mean()
        vl,vg=jax.value_and_grad(vloss)(vp);vu,vst=self.opt.update(vg,vst,vp);vp=optax.apply_updates(vp,vu)
        return ap,ast,vp,vst,jnp.array([al,vl,ent,optax.global_norm(ap),optax.global_norm(vp)])

    def _sac_step(self,ap,ast,qp,qst,target,la,last,b,key):
        key,k1,k2=jax.random.split(key,3);alpha=jnp.exp(la)
        nxt=b['next'];o=b['obs'];na,_,nlp=sample(self.actor,ap,nxt,k1)
        nq=jnp.minimum(*[self.q.apply({'params':p},nxt,na) for p in target])
        y=jax.lax.stop_gradient(b['reward']+.99*(1-b['done'])*(nq-alpha*nlp.sum(-1)))
        def qloss(p):return sum(jnp.mean((self.q.apply({'params':q},o,b['action'])-y)**2) for q in p)
        ql,qg=jax.value_and_grad(qloss)(qp);qu,qst=self.opt.update(qg,qst,qp);qp=optax.apply_updates(qp,qu)
        def aloss(p):
            a,_,lp=sample(self.actor,p,o,k2)
            q=jnp.minimum(*[self.q.apply({'params':q},o,a) for q in qp])
            active=o['control'].sum(-1)>0
            return masked_mean(alpha*lp.sum(-1)-q,active),lp.sum(-1)
        (al,lp),ag=jax.value_and_grad(aloss,has_aux=True)(ap)
        au,ast=self.opt.update(ag,ast,ap);ap=optax.apply_updates(ap,au)
        target_entropy=-2.*o['control'].sum(-1)
        def temperature(v):return -jnp.mean(v*jax.lax.stop_gradient(lp+target_entropy))
        tl,tg=jax.value_and_grad(temperature)(la);tu,last=self.alpha_opt.update(tg,last,la);la=optax.apply_updates(la,tu)
        target=jax.tree.map(lambda t,q:.995*t+.005*q,target,qp)
        return ap,ast,qp,qst,target,la,last,key,jnp.array([al,ql,-lp.mean(),optax.global_norm(ap),optax.global_norm(qp),jnp.exp(la),tl])

    def train_episode(self,rows):
        if not rows:raise ValueError('No real SUMO transitions')
        logs=[]
        if self.algorithm=='SAC':
            self.replay.extend(rows)
            for _ in range(64):
                inds=self.rng.integers(len(self.replay),size=32)
                batch=stack([self.replay[i] for i in inds],keys=('obs','next','action','reward','done'))
                result=self.sac_jit(self.ap,self.astate,self.qp,self.qstate,self.target,self.logalpha,self.alpha_state,batch,self.key)
                self.ap,self.astate,self.qp,self.qstate,self.target,self.logalpha,self.alpha_state,self.key,metrics=result
                logs.append(np.asarray(metrics).tolist());self.count+=1
        else:
            carry=None
            for t in reversed(range(len(rows))):
                r=rows[t];value=r['value']
                if self.algorithm=='MAPPO':
                    nextvalue=np.zeros(N,np.float32);advnext=nextvalue.copy()
                    if t+1<len(rows):
                        nxt=rows[t+1];lookup={v:k for k,v in enumerate(nxt['ids']) if v>=0}
                        for k,vid in enumerate(r['ids']):
                            j=lookup.get(vid)
                            if j is not None and nxt['obs']['control'][j]:nextvalue[k]=nxt['value'][j];advnext[k]=nxt['adv'][j]
                    adv=(r['reward']+.99*nextvalue-value+.99*.95*advnext)*r['obs']['control']
                else:
                    nextvalue=rows[t+1]['value'] if t+1<len(rows) else 0.
                    adv=r['reward']+.99*nextvalue-value+.99*.95*(carry if carry is not None else 0.)
                r['adv']=adv;r['return']=adv+value;carry=adv
            valid=np.concatenate([np.atleast_1d(r['return'][r['obs']['control']] if self.algorithm=='MAPPO' else r['return']) for r in rows])
            self.return_count+=len(valid);self.return_sum+=float(valid.sum());self.return_sq+=float((valid**2).sum())
            self.scale=max(1.,np.sqrt(max(0.,self.return_sq/max(1,self.return_count)-(self.return_sum/max(1,self.return_count))**2)))
            advs=np.concatenate([np.atleast_1d(r['adv'][r['obs']['control']] if self.algorithm=='MAPPO' else r['adv']) for r in rows])
            avg,std=float(advs.mean()),max(float(advs.std()),1e-8)
            for r in rows:r['adv']=(r['adv']-avg)/std
            for epoch in range(4):
                indices=self.rng.permutation(len(rows))
                for start in range(0,len(rows),32):
                    idx=indices[start:start+32]
                    if len(idx)<32:idx=np.resize(idx,32)
                    batch=stack([rows[i] for i in idx],keys=('obs','u','logp','value','adv','return'))
                    self.ap,self.astate,self.vp,self.vstate,metrics=self.ppo_jit(self.ap,self.astate,self.vp,self.vstate,batch,np.float32(self.scale))
                    logs.append(np.asarray(metrics).tolist());self.count+=1
        self.episodes+=1
        arr=np.asarray(logs)
        if not np.isfinite(arr).all():raise FloatingPointError('Nonfinite RL training metrics')
        record=dict(episode=self.episodes,reward=sum(float(r['reward']) for r in rows),decision_steps=len(rows),
            updates=self.count,episode_updates=len(logs),actor_loss=float(arr[:,0].mean()),critic_loss=float(arr[:,1].mean()),
            entropy=float(arr[:,2].mean()),actor_l2=float(arr[-1,3]),critic_l2=float(arr[-1,4]),
            return_scale=self.scale,device=str(jax.devices()[0]),cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
            gradient_metrics=logs,metric_columns=['actor_loss','critic_loss','entropy','actor_l2','critic_l2']+(['alpha','alpha_loss'] if self.algorithm=='SAC' else []))
        self.logs.append(record)
        p=self.diagnostic_dir;p.mkdir(parents=True,exist_ok=True)
        (p/f'episode_{self.episodes:02}.json').write_text(json.dumps(record,indent=2)+'\n')
        return {k:v for k,v in record.items() if k not in ('gradient_metrics','metric_columns')}

    def save(self,path):
        path.parent.mkdir(parents=True,exist_ok=True)
        keys=('algorithm','ap','astate','vp','vstate','qp','qstate','target','logalpha','alpha_state','key','count','episodes','scale','return_count','return_sum','return_sq')
        with path.open('wb') as f:pickle.dump(jax.device_get({k:getattr(self,k) for k in keys}),f)
    def load(self,path):
        with path.open('rb') as f:state=pickle.load(f)
        assert state['algorithm']==self.algorithm and state['episodes']==24
        for k,v in state.items():setattr(self,k,v)


def stack(rows,keys):return {k:jax.tree.map(lambda *x:np.stack(x),*[r[k] for r in rows]) for k in keys}


class PolicyAdapter:
    bilateral=True;delta_max_s=2.4;rush_max_s=.8;recurrent=None;meta={}
    def __init__(self,learner,controller,training=False):
        self.learner=learner;self.controller=controller;self.training=training
        self.rows=[];self.pending=0.;self.previous={};self.last_time=None;self.total=0.
    def observe_costs(self,api,now):
        dt=0. if self.last_time is None else now-self.last_time;self.last_time=now
        if dt>.20001:raise ValueError('Reward requires all 0.2 s steps')
        for vid in api.vehicle.getIDList():
            kind=api.vehicle.getTypeID(vid).split('@')[0];tl=float(api.vehicle.getTimeLoss(vid))
            old=self.previous.get(vid,0.);self.previous[vid]=tl
            harsh=float(api.vehicle.getAcceleration(vid)<-4.5)
            cost=-.02*((tl-old)*(1.5 if kind=='HDV' else 1.)+5.*harsh)
            self.pending+=cost;self.total+=cost
    def mean(self,x,mask,conflict_tokens,cond,*,controllable,vid,lane):
        # Obtain metric Euclidean neighborhoods from current observed positions.
        ids={v:k for k,v in self.controller._rl_entity_ids.items()}
        xy=np.full((N,2),1e6,np.float32)
        for i,v in enumerate(vid):
            if v>=0:
                state=self.controller.state_by_vehicle.get(ids[v])
                if state is not None:xy[i]=(state.x,state.y)
        local=((np.linalg.norm(xy[:,None]-xy[None,:],axis=-1)<=60.) | (conflict_tokens>0) |
               ((lane[:,None]==lane[None,:])&(lane[:,None]>=0)) | np.eye(N,dtype=bool))
        local &= mask[:,None]&mask[None,:]
        obs=dict(x=x.copy(),mask=mask.copy(),control=controllable.copy(),conflict=conflict_tokens.copy(),local=local)
        if self.rows:
            self.rows[-1].update(reward=np.float32(self.pending),next=obs,done=np.float32(0))
        self.pending=0.;l=self.learner;l.key,key=jax.random.split(l.key)
        if self.training:
            action,u,lp,value=jax.device_get(l.act_jit(l.ap,l.vp,obs,key))
            self.rows.append(dict(obs=obs,action=action,u=u,logp=lp,value=value,ids=np.array(vid),reward=np.float32(0),next=obs,done=np.float32(1)))
        else:action=np.asarray(l.eval_jit(l.ap,obs,key))
        return np.pad(action,((0,0),(0,1)))
    def executed(self,a):
        a=np.clip(np.array(a,np.float32),-1,1);a[...,2]=0;return a
    def record_action(self,a):
        if self.training:np.testing.assert_allclose(a[:,:2],self.rows[-1]['action'],rtol=0,atol=1e-6)
    def to_actions(self,a):return a[:,0],2.4*np.maximum(a[:,1],0)+.8*np.minimum(a[:,1],0),a[:,2]
    def from_actions(self,p,d,g):return np.array([p,d/(.8 if d<0 else 2.4),0],np.float32)
    def finish(self):
        if self.training:
            self.rows[-1].update(reward=np.float32(self.pending),next=empty_obs(),done=np.float32(1))
            return self.learner.train_episode(self.rows)
        return dict(training=False,reward=self.total)


def load_dreamer(output_dir=None):
    from scripts.wmrl_train_dreamer_joint import make,load_checkpoint
    root=Path(__file__).resolve().parents[2];out=Path(output_dir) if output_dir is not None else root/'stage9_evidence/rl_training/DreamerV3-Actor';out.mkdir(parents=True,exist_ok=True)
    agent=make(dict(model_seed=1001,batch_size=4,batch_length=32,gate_enabled=False,evaluation_action='sample'),out)
    load_checkpoint(agent,root/'outputs/stage2_scorer/production_checkpoint.pkl')
    return agent
