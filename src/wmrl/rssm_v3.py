"""Entity-persistent heterogeneous graph RSSM with LLM FiLM conditioning.

Replaces the flattened MLP RSSM with a per-vehicle recurrent state space model
that aligns latent states by vehicle ID across frames, propagates messages
separately along statutory (ICV-HDV) and cooperative (ICV-ICV) conflict graphs,
and modulates the continuous actor via an LLM-designed 4D latent tensor.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
from src.wmrl.obs import MAX_TOKENS as N, N_FEATURES as F
from src.wmrl import graph as G
POLICY_KIND = "entity_graph_residual_rssm_v3"

H_TOK = 48
Z_TOK = 16
E_TOK = 48
H = H_TOK
Z = Z_TOK
E = E_TOK
COND_DIM = 4
ACTION_DIM = 3

DEFAULT_LLM_MODULATOR = G.DEFAULT_MODULATOR


def dense(p, name, x):
    return x @ p[name + "_w"] + p[name + "_b"]


def relu(x, xp):
    return xp.maximum(x, 0.0) + 0.01 * xp.minimum(x, 0.0)


def sigmoid(x, xp):
    return 0.5 * (xp.tanh(x * 0.5) + 1.0)


def std(raw, xp):
    x = xp.clip(raw, -5.0, 2.0)
    return 0.08 + xp.maximum(x, 0.0) + xp.log1p(xp.exp(-xp.abs(x)))


def init(seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    p: dict[str, np.ndarray] = {}

    def layer(name: str, ni: int, no: int, gain: float = 1.0):
        p[name + "_w"] = (rng.normal(size=(ni, no)) * np.sqrt(2.0 / max(1, ni)) * gain).astype(np.float32)
        p[name + "_b"] = np.zeros(no, dtype=np.float32)

    # Per-token observation encoder
    layer("enc0", F + 2, 64)
    layer("enc1", 64, E_TOK)
    # Per-token action encoder
    layer("action", ACTION_DIM, 24)
    # Heterogeneous graph message projections (statutory HDV stream & cooperative ICV stream)
    layer("msg_stat", H_TOK + Z_TOK + 24 + 4, 32, 0.5)
    layer("msg_coop", H_TOK + Z_TOK + 24 + 4, 32, 0.5)
    for kind in ("stat", "coop", "follow"):
        layer("q_"+kind, H_TOK+Z_TOK+4, 16, 0.5)
        layer("k_"+kind, H_TOK+Z_TOK+4, 16, 0.5)
    layer("msg_follow", H_TOK+Z_TOK+24+4, 32, 0.5)
    # Entity GRU gates and candidate (per token)
    layer("prior_ego", F + COND_DIM, 24, 0.5)
    gru_in = Z_TOK + 24 + 24 + 32 + 32 + 32
    layer("gates", gru_in + H_TOK, 2 * H_TOK, 0.5)
    layer("candidate", gru_in + H_TOK, H_TOK, 0.5)
    # Prior & Posterior per token
    layer("prior0", H_TOK, 64)
    layer("prior1", 64, 2 * Z_TOK, 0.1)
    layer("post0", H_TOK + E_TOK, 64)
    layer("post1", 64, 2 * Z_TOK, 0.1)
    # Per-token state decoders
    s_dim = H_TOK + Z_TOK
    layer("dec0", s_dim, 64)
    layer("dec1", 64, F, 0.1)
    # A separate birth/reconstruction head prevents new entities from teaching
    # the transition head incompatible absolute targets. Zero initial residual.
    layer("delta1", 64, F, 0.0)
    layer("mask", s_dim, 1, 0.1)
    layer("ctrl", s_dim, 1, 0.1)
    # Episode-level pooled reward & done heads (pooled over valid tokens + max tail token)
    layer("reward0", 2 * s_dim, 64)
    layer("reward1", 64, 3, 0.1)
    layer("done", 2 * s_dim, 1, 0.1)
    layer("token_reward0", s_dim + ACTION_DIM, 64)
    layer("token_reward1", 64, 3, 0.1)
    layer("survival", s_dim + ACTION_DIM, 1, 0.1)
    p["survival_b"][:]=2.0  # Short-horizon entities normally persist; supervised thereafter.
    # Per-token paired-native outcome head: [time_loss_delta/5, wait_delta/5, over2_logit]
    layer("aux0", F + s_dim + COND_DIM + H_TOK + 2, 64)
    layer("aux1", 64, 3, 0.1)
    return p


def latent(state, xp):
    return xp.concatenate(state, axis=-1)


def normalized(x, mask, mean, scale, xp):
    return xp.clip((x - mean) / scale, -10.0, 10.0) * mask[..., None]


def align_by_vid(values, prev_vid, curr_vid, mask, xp):
    """Gather any entity tensor, including actions, with missing entities zeroed."""
    match = ((curr_vid[..., :, None] == prev_vid[..., None, :])
             & (curr_vid[..., :, None] >= 0) & (prev_vid[..., None, :] >= 0))
    return (match.astype(values.dtype) @ values) * mask[..., None]


def align_state_by_vid(state, prev_vid, curr_vid, mask, xp):
    if prev_vid is None or curr_vid is None:
        raise ValueError("Entity RSSM requires persistent IDs, not slot indices")
    return tuple(align_by_vid(v, prev_vid, curr_vid, mask, xp) for v in state)


def compute_llm_conditioning(raw, mask, xp, mod_weights=None, ctrl=None, lane=None):
    if ctrl is None:
        ctrl = mask * xp.clip(raw[..., 12], 0, 1)
    return G.conditioning(raw, mask, ctrl, xp, mod_weights, lane)


def _graph_messages(p, h, z, a_emb, raw, mask, ctrl, xp, lane=None):
    """Separate learned attention for statutory, cooperative and following edges."""
    state = latent((h,z),xp)
    kin = xp.stack([raw[...,12],raw[...,14],raw[...,15],raw[...,16]],-1)
    node = xp.concatenate([state,kin],-1)
    coop,stat,follow,_,_ = G.relations(raw,mask,ctrl,xp,lane)
    messages=[]
    for kind,edges in (("stat",stat),("coop",coop),("follow",follow)):
        q=dense(p,'q_'+kind,node);k=dense(p,'k_'+kind,node)
        logits=(q @ xp.swapaxes(k,-1,-2))/4
        logits=xp.where(edges>0,logits,-1e4)
        weights=xp.exp(logits-xp.max(logits,-1,keepdims=True))*edges
        weights=weights/xp.maximum(weights.sum(-1,keepdims=True),1e-8)
        features=xp.concatenate([state,a_emb,kin],-1)
        messages.append((weights @ relu(dense(p,'msg_'+kind,features),xp))*mask[...,None])
    return tuple(messages)


def prior(p, state, action, xp, *, raw, mask, ctrl, lane=None):
    """Predict from PREVIOUS observations/actions; no future observations enter."""
    h,z=state;m=mask[...,None]
    a_emb=relu(dense(p,'action',action*ctrl[...,None]),xp)*m
    messages=_graph_messages(p,h,z,a_emb,raw,mask,ctrl,xp,lane)
    cond=G.conditioning(raw,mask,ctrl,xp,lane=lane)
    ego=relu(dense(p,'prior_ego',xp.concatenate([raw,cond],-1)),xp)*m
    inputs=xp.concatenate([z,a_emb,ego,*messages],-1)
    reset,update=xp.split(sigmoid(dense(p,'gates',xp.concatenate([inputs,h],-1)),xp),2,-1)
    candidate=xp.tanh(dense(p,'candidate',xp.concatenate([inputs,reset*h],-1)))
    h=(update*h+(1-update)*candidate)*m
    mu,raw_std=xp.split(dense(p,'prior1',relu(dense(p,'prior0',h),xp)),2,-1)
    return h,mu*m,std(raw_std,xp)*m+(1-m)


def observe(p,state,previous,x,mask,ctrl,mean,scale,noise,xp,*,
            prev_vid,curr_vid,prev_x,prev_mask,prev_ctrl,prev_lane=None):
    # Actions and history are both in prev_vid order. Predict first, then gather.
    h,pm,ps=prior(p,state,previous,xp,raw=prev_x,mask=prev_mask,ctrl=prev_ctrl,lane=prev_lane)
    h=align_by_vid(h,prev_vid,curr_vid,mask,xp)
    pm=align_by_vid(pm,prev_vid,curr_vid,mask,xp)
    ps=align_by_vid(ps,prev_vid,curr_vid,mask,xp)
    continued=((curr_vid[..., :,None]==prev_vid[...,None,:])
               & (curr_vid[..., :,None]>=0) & (prev_vid[...,None,:]>=0)).any(-1)
    ps=xp.where(continued[...,None],ps,xp.ones_like(ps))
    xn=normalized(x,mask,mean,scale,xp)
    emb=relu(dense(p,'enc1',relu(dense(p,'enc0',xp.concatenate([xn,mask[...,None],ctrl[...,None]],-1)),xp)),xp)
    mu,raw_std=xp.split(dense(p,'post1',relu(dense(p,'post0',xp.concatenate([h,emb],-1)),xp)),2,-1)
    st=std(raw_std,xp);m=mask[...,None]
    return (h*m,(mu+st*noise)*m),(mu*m,st,pm,ps)


def decode(p, state, xp, *, residual=False):
    s = latent(state, xp)
    x = dense(p, "delta1" if residual else "dec1", relu(dense(p, "dec0", s), xp))
    mask_logit = dense(p, "mask", s)[..., 0]
    ctrl_logit = dense(p, "ctrl", s)[..., 0]
    return x, mask_logit, ctrl_logit


def _pool_state(state, mask, xp):
    s=latent(state,xp)
    if mask is None: raise ValueError('Explicit population mask is required')
    mean=(s*mask[...,None]).sum(-2)/xp.maximum(mask.sum(-1,keepdims=True),1)
    maximum=xp.max(xp.where(mask[...,None]>0,s,-1e9),-2)
    maximum=xp.where(mask.sum(-1,keepdims=True)>0,maximum,0)
    return xp.concatenate([mean,maximum],-1)


def rewards(p, state, xp, mask=None):
    pooled = _pool_state(state, mask, xp)
    r = dense(p, "reward1", relu(dense(p, "reward0", pooled), xp))
    d = dense(p, "done", pooled)[..., 0]
    return r, d


def auxiliary(p,state,xn,xp,*,mask,raw,ctrl,cond=None,modulator=None,lane=None):
    if cond is None: cond=G.conditioning(raw,mask,ctrl,xp,modulator,lane)
    coop,stat,follow,_,_=G.relations(raw,mask,ctrl,xp,lane)
    edges=xp.maximum(xp.maximum(coop,stat),follow)
    # Pool past recurrent memories over the current local conflict/following
    # cluster. Only online history and previously applied action magnitudes enter.
    edges=xp.maximum(edges,xp.eye(mask.shape[-1],dtype=raw.dtype)*mask[...,None])
    history=(edges @ state[0])/xp.maximum(edges.sum(-1,keepdims=True),1)
    action_context=xp.stack([xp.abs(raw[...,28]),xp.abs(raw[...,29])],-1)
    inp=xp.concatenate([xn,latent(state,xp),cond,history,action_context],-1)
    return dense(p,'aux1',relu(dense(p,'aux0',inp),xp))*mask[...,None]


def token_rewards(p,state,action,xp):
    """Outgoing per-entity reward and survival, conditioned on executed action."""
    s=xp.concatenate([latent(state,xp),action],-1)
    r=dense(p,'token_reward1',relu(dense(p,'token_reward0',s),xp))
    return r,dense(p,'survival',s)[...,0]


def grazing_potential(raw,ctrl,mask,xp,mod_weights=None):
    return G.grazing_potential(raw,ctrl,mask,xp,mod_weights)


def init_actor(seed: int = 0, teacher_bias: float = 0.5) -> dict[str, np.ndarray]:
    """Initialize continuous FiLM-modulated actor with unlocked teacher prior."""
    rng = np.random.default_rng(seed)
    p: dict[str, np.ndarray] = {}
    in_dim = F + H_TOK + Z_TOK
    hid = 64
    p["a0_w"] = (rng.normal(size=(in_dim, hid)) * np.sqrt(2.0 / in_dim)).astype(np.float32)
    p["a0_b"] = np.zeros(hid, dtype=np.float32)
    # FiLM conditioning projections from 4D LLM tensor
    p["film_gw"] = (rng.normal(size=(COND_DIM, hid)) * 0.05).astype(np.float32)
    p["film_gb"] = np.zeros(hid, dtype=np.float32)
    p["film_bw"] = (rng.normal(size=(COND_DIM, hid)) * 0.05).astype(np.float32)
    p["film_bb"] = np.zeros(hid, dtype=np.float32)
    # Continuous mean & log_std heads for 3D action: (priority, delay_shift, gate)
    p["a_mu_w"] = np.zeros((hid, ACTION_DIM), dtype=np.float32)
    p["a_mu_b"] = np.zeros(ACTION_DIM, dtype=np.float32)
    p["a_std_w"] = np.zeros((hid, ACTION_DIM), dtype=np.float32)
    # Initial exploration std damped moderately by teacher_bias in [0.5, 5]
    init_log_std = -0.35 - 0.12 * min(max(float(teacher_bias), 0.5), 5.0)
    p["a_std_b"] = np.full(ACTION_DIM, init_log_std, dtype=np.float32)
    return p


def actor_dist(p,state,xn,ctrl,xp,*,raw,mask,cond=None,modulator=None,lane=None):
    if cond is None: cond=G.conditioning(raw,mask,ctrl,xp,modulator,lane)
    h=relu(dense(p,'a0',xp.concatenate([xn,latent(state,xp)],-1)),xp)
    gamma=1+xp.tanh(cond @ p['film_gw']+p['film_gb'])
    h=relu(gamma*h+cond @ p['film_bw']+p['film_bb'],xp)
    mu=dense(p,'a_mu',h)
    sigma=.05+.65*sigmoid(dense(p,'a_std',h),xp)
    return mu*ctrl[...,None],sigma*ctrl[...,None]+(1-ctrl[...,None])*1e-4


def actor(p,state,xn,ctrl,xp,**context):
    mu,_=actor_dist(p,state,xn,ctrl,xp,**context)
    return xp.tanh(mu)*ctrl[...,None]


def init_critic(seed=0):
    rng=np.random.default_rng(seed);p={}
    in_dim=3*(H_TOK+Z_TOK)+F+COND_DIM
    for kind in ('coop','tail','hdv'):
        for name,ni,no,gain in [(kind+'0',in_dim,128,1),(kind+'1',128,1,.1)]:
            p[name+'_w']=(rng.normal(size=(ni,no))*np.sqrt(2/ni)*gain).astype(np.float32)
            p[name+'_b']=np.zeros(no,np.float32)
    return p


def critic_per_token(p,state,raw,mask,ctrl,xp,modulator=None,lane=None):
    s=latent(state,xp)
    coop,stat,follow,_,_=G.relations(raw,mask,ctrl,xp,lane)
    def aggregate(edges):
        return (edges @ s)/xp.maximum(edges.sum(-1,keepdims=True),1)
    cond=G.conditioning(raw,mask,ctrl,xp,modulator,lane)
    inp=xp.concatenate([s,aggregate(coop),aggregate(xp.maximum(stat,follow)),raw,cond],-1)
    return xp.concatenate([dense(p,k+'1',relu(dense(p,k+'0',inp),xp)) for k in ('coop','tail','hdv')],-1)*mask[...,None]


def critic(p,state,xp,*,raw,mask,ctrl,modulator=None,lane=None):
    values=critic_per_token(p,state,raw,mask,ctrl,xp,modulator,lane)
    icv=mask*xp.clip(raw[...,12]+raw[...,13],0,1)
    hdv=mask*xp.clip(raw[...,14],0,1)
    return xp.stack([(values[...,0]*icv).sum(-1)/xp.maximum(icv.sum(-1),1),
                     (values[...,1]*icv).sum(-1),
                     (values[...,2]*hdv).sum(-1)/xp.maximum(hdv.sum(-1),1)],-1)


class RecurrentPolicy:
    """Versioned entity policy; exact online/training physical feature contract."""
    def __init__(self,params,meta):
        if meta.get('policy_kind')!=POLICY_KIND: raise ValueError('Not an entity graph checkpoint')
        if meta.get('execution_schema')!='cgc_bilateral_v2': raise ValueError('Unsupported timing execution schema')
        if meta.get('geometry_sha256')!=G.geometry_contract()['sha256']:
            raise ValueError('Checkpoint road geometry differs from the current map')
        self.wm={k[3:]:v for k,v in params.items() if k.startswith('wm_')}
        self.policy={k[6:]:v for k,v in params.items() if k.startswith('actor_')}
        expected=init(0)
        if set(self.wm)!=set(expected) or any(self.wm[k].shape!=v.shape for k,v in expected.items()):
            raise ValueError('Residual v3 parameter schema mismatch; v2 weights cannot be relabeled')
        if float(meta.get('action_interval_s',0)) not in (.2,.4):
            raise ValueError('Residual v3 requires its trained .2/.4 second clock')
        self.mean=params['x_mean'];self.scale=params['x_scale'];self.meta=meta
        self.mod_weights=G.validate_modulator(meta['modulator_weights'])
        self.state=(np.zeros((1,N,H_TOK),np.float32),np.zeros((1,N,Z_TOK),np.float32))
        self.previous=np.zeros((1,N,3),np.float32)
        self.prev_vid=np.full((1,N),-1,np.int32)
        self.prev_x=np.zeros((1,N,F),np.float32)
        self.prev_mask=np.zeros((1,N),np.float32);self.prev_ctrl=self.prev_mask.copy()
        self.prev_lane=np.full((1,N),-1,np.int32)
        self.last_cond=None

    def act(self,x,mask,ctrl,vid=None,cond=None,lane=None):
        if vid is None: raise ValueError('Entity policy requires vehicle IDs')
        ids=np.asarray(vid,np.int32)
        live=ids[np.asarray(mask,bool)]
        if (live<0).any() or len(np.unique(live))!=len(live): raise ValueError('Invalid entity IDs')
        if lane is None: raise ValueError('Entity policy requires lane identities')
        m=mask[None].astype(np.float32);c=ctrl[None].astype(np.float32)
        self.state,_=observe(self.wm,self.state,self.previous,x[None],m,c,self.mean,self.scale,
            np.zeros((1,N,Z_TOK),np.float32),np,prev_vid=self.prev_vid,curr_vid=ids[None],
            prev_x=self.prev_x,prev_mask=self.prev_mask,prev_ctrl=self.prev_ctrl,prev_lane=self.prev_lane)
        xn=normalized(x[None],m,self.mean,self.scale,np)
        expected=G.conditioning(x[None],m,c,np,self.mod_weights,np.asarray(lane)[None])
        if cond is not None and not np.allclose(cond,expected[0],atol=1e-5):
            raise ValueError('Runtime FiLM condition differs from the training contract')
        out=actor(self.policy,self.state,xn,c,np,raw=x[None],mask=m,cond=expected)
        self.last_cond=expected[0]
        self.prev_vid=ids[None].copy();self.prev_x=x[None].copy()
        self.prev_mask=m;self.prev_ctrl=c;self.prev_lane=np.asarray(lane,np.int32)[None].copy()
        self.previous=out.copy()
        return out[0]


def export(path,wm,actor_params,meta):
    path=Path(path)
    protocol=meta.get('protocol',{})
    interval=float(protocol.get('action_interval_s',.4))
    if interval not in (.2,.4): raise ValueError('Unsupported residual policy clock')
    modulator=G.validate_modulator(protocol.get('credit',{}).get('modulator_weights'))
    params={'wm_'+k:np.asarray(v) for k,v in wm['params'].items()}
    params.update({'actor_'+k:np.asarray(v) for k,v in actor_params.items()})
    params.update(x_mean=wm['mean'],x_scale=wm['scale'])
    np.savez(path,**params)
    payload=dict(meta,policy_kind=POLICY_KIND,n_features=F,action_interval_s=interval,
                 delay_max_s=float(protocol.get('delay_max_s',2.4)),rush_max_s=float(protocol.get('rush_max_s',.8)),
                 modulator_weights=modulator,geometry_sha256=G.geometry_contract()['sha256'],
                 gate_gradient='straight_through_threshold',entity_state=True,execution_schema='cgc_bilateral_v2')
    path.with_suffix('.json').write_text(json.dumps(payload,indent=2,allow_nan=False)+'\n')
