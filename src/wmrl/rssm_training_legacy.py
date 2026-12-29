"""Sequence learning and twenty-step imagined actor-critic for research RSSM.

The world model is frozen during actor updates. Discrete actions use a score
function gradient, never a fictitious derivative through a gate threshold.
Three value outputs are in scaled cooperative/tail/HDV units. Real replay
returns anchor value learning beyond the finite imagination horizon.
"""
from __future__ import annotations
import numpy as np
import jax
import jax.numpy as jnp
import optax
from src.wmrl import rssm_legacy as M
from src.wmrl.sequence_data import REWARD_SCALE

sg = jax.lax.stop_gradient


def bce(logit, target):
    return jax.nn.softplus(logit)-target*logit


def huber(error, delta=2.):
    a=jnp.abs(error)
    return jnp.where(a<delta,0.5*error**2,delta*(a-0.5*delta))


def lambda_returns(reward, discount, value_next, bootstrap, lam=0.95):
    """All inputs are time-major; value_next[t] is V(s[t+1])."""
    def step(carry, inputs):
        r,d,v=inputs
        ret=r+d[...,None]*((1-lam)*v+lam*carry)
        return ret,ret
    _,result=jax.lax.scan(step,bootstrap,(reward,discount,value_next),reverse=True)
    return result


def posterior(p,b,mean,scale,key):
    batch=b['x'].shape[1]
    state=(jnp.zeros((batch,M.H)),jnp.zeros((batch,M.Z)))
    noise=jax.random.normal(key,(b['x'].shape[0],batch,M.Z))
    def step(state,inputs):
        prev,x,mask,ctrl,eps=inputs
        state,stats=M.observe(p,state,prev,x,mask,ctrl,mean,scale,eps,jnp)
        return state,(state,stats)
    _,(states,stats)=jax.lax.scan(step,state,(b['previous'],b['x'],b['mask'],b['ctrl'],noise))
    return states,stats


def model_loss(p,b,mean,scale,key,burnin=4,credit=None,overshoot_weight=0.):
    states,stats=posterior(p,b,mean,scale,key)
    xhat,ml,cl=M.decode(p,states,jnp)
    xn=M.normalized(b['x'],b['mask'],mean,scale,jnp)
    reward,done=M.rewards(p,states,jnp)
    auxiliary=M.auxiliary(p,states,xn,jnp)
    select=(jnp.arange(b['x'].shape[0])>=burnin)[:,None]
    m=b['mask']*select[...,None]
    valid=b['has']*m*((b['x'][...,12]+b['x'][...,13])>0.5)
    # Design-time credit weights depend only on current observable features.
    # They change training emphasis; paired rewards and acceptance stay fixed.
    if credit is not None:
        weight=1+credit[0]*(b['x'][...,15]<0.35)+credit[1]*jnp.clip(b['x'][...,25],0,1)
        valid=valid*jnp.clip(weight,1,3)
    recon=jnp.sum(huber(xhat-xn)*m[...,None])/jnp.maximum(m.sum()*M.F,1)
    masks=jnp.mean((bce(ml,b['mask'])+bce(cl,b['ctrl']))*select[...,None])
    rloss=jnp.mean(huber(reward-b['reward']/jnp.asarray(REWARD_SCALE))*select[...,None])
    dloss=jnp.mean(bce(done,b['done'])*select)
    targets=b['y']/5
    reg=jnp.sum(huber(auxiliary[...,:2]-targets)*valid[...,None])/jnp.maximum(2*valid.sum(),1)
    label=(jnp.max(b['y'],axis=-1)>2).astype(jnp.float32)
    pos=jnp.sum(bce(auxiliary[...,2],label)*valid*label)/jnp.maximum((valid*label).sum(),1)
    neg=jnp.sum(bce(auxiliary[...,2],label)*valid*(1-label))/jnp.maximum((valid*(1-label)).sum(),1)
    mu,st,pm,ps=stats
    def kl(a,b,c,d):
        return jnp.sum(jnp.log(d/b)+(b*b+(a-c)**2)/(2*d*d)-0.5,axis=-1)
    dynamics=kl(sg(mu),sg(st),pm,ps)
    representation=kl(mu,st,sg(pm),sg(ps))
    kl_loss=jnp.mean(jnp.maximum(0.8*dynamics+0.2*representation,1)*select)
    total=recon+0.2*masks+rloss+0.1*dloss+reg+0.5*(pos+neg)+0.1*kl_loss
    overshoot=jnp.asarray(0.)
    if overshoot_weight:
        # Train the actual imagination transition, without a future posterior
        # correction. The five-step target uses only the recorded actions.
        prior_state=(states[0],pm)
        prior_x,_,_=M.decode(p,prior_state,jnp)
        prior_reward,_=M.rewards(p,prior_state,jnp)
        one=jnp.sum(huber(prior_x-xn)*m[...,None])/jnp.maximum(m.sum()*M.F,1)
        reward_prior=jnp.mean(huber(prior_reward-b['reward']/jnp.asarray(REWARD_SCALE))*select[...,None])
        state5=(states[0][burnin:-5],states[1][burnin:-5])
        length=b['x'].shape[0]
        for offset in range(1,6):
            h,mu,_=M.prior(p,state5,b['previous'][burnin+offset:length-5+offset],jnp)
            state5=(h,mu)
        five_x,_,_=M.decode(p,state5,jnp)
        five_mask=b['mask'][burnin+5:]
        five=jnp.sum(huber(five_x-xn[burnin+5:])*five_mask[...,None])/jnp.maximum(five_mask.sum()*M.F,1)
        overshoot=one+0.5*five+reward_prior
        total=total+overshoot_weight*overshoot
    return total,dict(loss=total,recon=recon,reward=rloss,aux_reg=reg,aux_class=(pos+neg)/2,kl=kl_loss,overshoot=overshoot)


def model_updater(mean,scale,lr=3e-4,credit=(0.,0.),overshoot_weight=0.):
    optimizer=optax.chain(optax.clip_by_global_norm(10),optax.adam(lr))
    @jax.jit
    def update(p,opt,b,key):
        (_,metrics),grad=jax.value_and_grad(model_loss,has_aux=True)(p,b,mean,scale,key,
            credit=jnp.asarray(credit),overshoot_weight=overshoot_weight)
        updates,opt=optimizer.update(grad,opt,p)
        return optax.apply_updates(p,updates),opt,metrics
    return optimizer,update


def auc(score,label):
    """Mann-Whitney AUC with correct average ranks for tied scores."""
    from scipy.stats import rankdata
    score=np.asarray(score);label=np.asarray(label,bool)
    n=int(label.sum());m=len(label)-n
    return float((rankdata(score)[label].sum()-n*(n+1)/2)/(n*m)) if n*m else float('nan')


def evaluator(mean,scale):
    @jax.jit
    def evaluate(p,b,key):
        states,_=posterior(p,b,mean,scale,key)
        xn=M.normalized(b['x'],b['mask'],mean,scale,jnp)
        aux=M.auxiliary(p,states,xn,jnp)
        # Open-loop starts at observed t=7. No future posterior corrections.
        start=7; state=(states[0][start],states[1][start]); outcomes=[]
        for k in range(1,21):
            h,mu,_=M.prior(p,state,b['previous'][start+k],jnp)
            state=(h,mu)
            if k in (1,5,20):
                pred,_,_=M.decode(p,state,jnp)
                mask=b['mask'][start+k]
                err=jnp.sum((pred-xn[start+k])**2*mask[...,None])/jnp.maximum(mask.sum()*M.F,1)
                persistence=jnp.sum((xn[start]-xn[start+k])**2*mask[...,None])/jnp.maximum(mask.sum()*M.F,1)
                zero=jnp.sum(xn[start+k]**2*mask[...,None])/jnp.maximum(mask.sum()*M.F,1)
                outcomes.append(jnp.stack([err,persistence,zero]))
        return aux,jnp.stack(outcomes)
    return evaluate


def cache_builder(mean,scale):
    @jax.jit
    def build(p,b,key):
        states,_=posterior(p,b,mean,scale,key)
        index=16
        return dict(h=states[0][index],z=states[1][index],
                    x=M.normalized(b['x'][index],b['mask'][index],mean,scale,jnp),
                    ctrl=b['ctrl'][index],returns=b['returns'][index]/jnp.asarray(REWARD_SCALE))
    return build


def actor_critic_updaters(model,horizon=20,lr=8e-5,teacher_weight=0.02,tail_weight=1.,hdv_weight=1.,teacher_bias=5.):
    optimizer=optax.chain(optax.clip_by_global_norm(10),optax.adam(lr))
    @jax.jit
    def warmup(v,opt,b):
        def loss(v):
            return jnp.mean(huber(M.critic(v,(b['h'],b['z']),jnp)-b['returns']))
        loss_value,g=jax.value_and_grad(loss)(v)
        upd,opt=optimizer.update(g,opt,v)
        return optax.apply_updates(v,upd),opt,loss_value

    def imagine(actor,starts,key):
        def step(carry,k):
            state,x,ctrl=carry
            key_a,key_z=jax.random.split(k)
            logits=M.actor(actor,state,sg(x),sg(ctrl),jnp)
            choices=jax.random.categorical(key_a,logits,axis=-1)
            actions=jnp.asarray(M.ACTIONS)[choices]
            logp=jnp.take_along_axis(jax.nn.log_softmax(logits),choices[...,None],axis=-1)[...,0]
            prob=jax.nn.softmax(logits)
            entropy=-jnp.sum(prob*jax.nn.log_softmax(logits),axis=-1)
            # KL(pi || teacher prior), the teacher prior assigns nonzero mass
            # to exploration so the policy is able to leave the teacher.
            teacher_logits=jnp.asarray([teacher_bias,0.,0.,0.,0.,0.])
            kl=jnp.sum(prob*(jax.nn.log_softmax(logits)-jax.nn.log_softmax(teacher_logits)),-1)
            h,mu,std=M.prior(model,state,actions,jnp)
            future=sg((h,mu+std*jax.random.normal(key_z,mu.shape)))
            xnext,masklogit,ctrllogit=M.decode(model,future,jnp)
            cnext=((masklogit>0)&(ctrllogit>0)).astype(ctrl.dtype)
            reward,done=M.rewards(model,future,jnp)
            # Nonnegative costs and valid discount; rewards remain un-clipped.
            reward=reward.at[...,1:].set(jnp.maximum(reward[...,1:],0))
            discount=0.99*(1-jax.nn.sigmoid(done))
            count=jnp.maximum(ctrl.sum(-1),1)
            return (future,sg(xnext),sg(cnext)),(state,future,reward,discount,
                    jnp.sum(logp*ctrl,-1),jnp.sum(entropy*ctrl,-1)/count,jnp.sum(kl*ctrl,-1)/count)
        _,trajectory=jax.lax.scan(step,((starts['h'],starts['z']),starts['x'],starts['ctrl']),jax.random.split(key,horizon))
        return trajectory

    @jax.jit
    def update(a,ao,v,vo,target,b,key,duals):
        def aloss(a):
            states,next_states,reward,discount,logp,entropy,kl=imagine(a,b,key)
            next_v=M.critic(target,next_states,jnp)
            ret=sg(lambda_returns(reward,discount,next_v,next_v[-1]))
            baseline=sg(M.critic(v,states,jnp))
            w=jnp.asarray(REWARD_SCALE)*jnp.stack([jnp.asarray(1.),-duals[0],-duals[1]])
            advantage=jnp.sum((ret-baseline)*w,-1)
            advantage=sg((advantage-jnp.mean(advantage))/(jnp.std(advantage)+0.1))
            loss=jnp.mean(-logp*advantage+teacher_weight*kl-0.001*entropy)
            return loss,(sg(states),ret,jnp.mean(kl),jnp.mean(entropy))
        (actor_loss,(states,ret,kl,entropy)),ag=jax.value_and_grad(aloss,has_aux=True)(a)
        def vloss(v):
            imagined=jnp.mean(huber(M.critic(v,states,jnp)-ret))
            anchored=jnp.mean(huber(M.critic(v,(b['h'],b['z']),jnp)-b['returns']))
            return imagined+anchored
        value_loss,vg=jax.value_and_grad(vloss)(v)
        au,ao=optimizer.update(ag,ao,a);vu,vo=optimizer.update(vg,vo,v)
        a=optax.apply_updates(a,au);v=optax.apply_updates(v,vu)
        target=jax.tree.map(lambda t,x:0.99*t+0.01*x,target,v)
        costs=jnp.mean(ret[0],axis=0)*jnp.asarray(REWARD_SCALE)
        return a,ao,v,vo,target,dict(actor=actor_loss,value=value_loss,teacher_kl=kl,entropy=entropy,
                                     imagined_tail=costs[1],imagined_hdv=costs[2])
    return optimizer,warmup,update
