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
from src.wmrl.obs import CONTROL_ZONE_M, PREDICTION_ZONE_M, validate_model_zones
from src.wmrl import graph as G
POLICY_KIND = "entity_graph_event_rssm_v4"

H_TOK = 48
Z_TOK = 16
E_TOK = 48
H = H_TOK
Z = Z_TOK
E = E_TOK
COND_DIM = 4
ACTION_DIM = 3
LANE_GEOMETRY_KEY='lane_geometry_v1'
KINEMATIC_KEY='coupled_distance_v1'
CUMULATIVE_MOTION_KEY='cumulative_motion_v1'
RECORDED_CLOCK_KEY='recorded_clock_v1'
NONCOOPERATIVE_KEY='noncooperative_obstacles_v1'
PATH_PROGRESS_KEY='signed_path_progress_v1'
EXIT_SUPPORT_KEY='path_exit_support_v1'
PATH_PROGRESS_LAYERS={'enc0':64,'prior_ego':24,
    **{'q_'+k:16 for k in ('stat','coop','follow')},
    **{'k_'+k:16 for k in ('stat','coop','follow')},
    **{'msg_'+k:32 for k in ('stat','coop','follow')}}
CUMULATIVE_DISTANCE_BOUND_M=.4
CUMULATIVE_MOTION_HORIZON=20

DEFAULT_LLM_MODULATOR = G.DEFAULT_MODULATOR


def uses_lane_geometry(params):
    # Schema membership is static under JIT. The scalar is a frozen version
    # marker, never a learned gate or an action-controllable graph switch.
    return LANE_GEOMETRY_KEY in params


def uses_kinematic_coupling(params):
    return KINEMATIC_KEY in params


def uses_cumulative_motion(params):
    return CUMULATIVE_MOTION_KEY in params


def uses_recorded_clock(params):
    return RECORDED_CLOCK_KEY in params


def uses_noncooperative_obstacles(params):
    return NONCOOPERATIVE_KEY in params


def uses_path_progress(params):
    return PATH_PROGRESS_KEY in params


def uses_exit_support(params):
    return EXIT_SUPPORT_KEY in params


def with_exit_support(params):
    validate_lane_geometry(params)
    if not uses_path_progress(params):raise ValueError('Exit support requires the complete v13 model')
    if uses_exit_support(params):raise ValueError('Exit support already present')
    result={k:np.array(v,copy=True) for k,v in params.items()}
    result[EXIT_SUPPORT_KEY]=np.asarray(1.,np.float32)
    return result


def with_path_progress(params):
    """Retain every network and add zero-initialized causal position inputs."""
    validate_lane_geometry(params)
    if not uses_recorded_clock(params) or not uses_noncooperative_obstacles(params):
        raise ValueError('Path progress requires the complete v12 physical model')
    if uses_path_progress(params):raise ValueError('Path progress already present')
    result={k:np.array(v,copy=True) for k,v in params.items()}
    result[PATH_PROGRESS_KEY]=np.asarray(1.,np.float32)
    for name,size in PATH_PROGRESS_LAYERS.items():
        result['progress_'+name+'_w']=np.zeros((2,size),np.float32)
    return result


def progress_dense(p,name,x,progress,raw,mask,xp):
    value=dense(p,name,x)
    if uses_path_progress(p):
        from src.wmrl import path_progress as P
        value=P.identity_add(value,P.features(progress,raw,mask,xp) @ p['progress_'+name+'_w'],xp)
    return value


def encode(p,x,mask,ctrl,mean,scale,xp,progress=None):
    xn=normalized(x,mask,mean,scale,xp)
    first=progress_dense(p,'enc0',xp.concatenate([xn,mask[...,None],ctrl[...,None]],-1),progress,x,mask,xp)
    return relu(dense(p,'enc1',relu(first,xp)),xp)


def same_graph_schema(a,b):
    return (uses_lane_geometry(a),uses_noncooperative_obstacles(a))==(uses_lane_geometry(b),uses_noncooperative_obstacles(b))


def validate_motion_horizon(params,horizon):
    if uses_cumulative_motion(params) and not 1<=horizon<=CUMULATIVE_MOTION_HORIZON:
        raise ValueError('Cumulative motion requires a horizon within the validated 20 steps')


def validate_lane_geometry(params):
    if uses_lane_geometry(params):
        marker=np.asarray(params[LANE_GEOMETRY_KEY])
        if marker.shape!=() or float(marker)!=1.:
            raise ValueError('Invalid physical-lane graph schema marker')
    if uses_kinematic_coupling(params):
        marker=np.asarray(params[KINEMATIC_KEY])
        if not uses_lane_geometry(params) or marker.shape!=() or float(marker)!=1.:
            raise ValueError('Invalid coupled-distance schema marker')
    if uses_cumulative_motion(params):
        marker=np.asarray(params[CUMULATIVE_MOTION_KEY])
        if not uses_kinematic_coupling(params) or marker.shape!=() or float(marker)!=1.:
            raise ValueError('Invalid cumulative-motion schema marker')
    if uses_recorded_clock(params):
        marker=np.asarray(params[RECORDED_CLOCK_KEY])
        if not uses_cumulative_motion(params) or marker.shape!=() or float(marker)!=1.:
            raise ValueError('Invalid recorded-clock schema marker')
    if uses_noncooperative_obstacles(params):
        marker=np.asarray(params[NONCOOPERATIVE_KEY])
        if not uses_lane_geometry(params) or marker.shape!=() or float(marker)!=1.:
            raise ValueError('Invalid noncooperative-obstacle schema marker')
    if uses_path_progress(params):
        marker=np.asarray(params[PATH_PROGRESS_KEY])
        if not uses_noncooperative_obstacles(params) or not uses_recorded_clock(params) or marker.shape!=() or float(marker)!=1.:
            raise ValueError('Invalid signed path-progress schema marker')
        for name,size in PATH_PROGRESS_LAYERS.items():
            value=params.get('progress_'+name+'_w')
            if value is None or value.shape!=(2,size) or not np.isfinite(value).all():
                raise ValueError('Missing or invalid complete path-progress adapter')
    if uses_exit_support(params):
        marker=np.asarray(params[EXIT_SUPPORT_KEY])
        if not uses_path_progress(params) or marker.shape!=() or float(marker)!=1.:
            raise ValueError('Invalid causal exit-support schema marker')


def with_lane_geometry(params):
    validate_lane_geometry(params)
    result={k:np.array(v,copy=True) for k,v in params.items()}
    result[LANE_GEOMETRY_KEY]=np.asarray(1.,np.float32)
    return result


def with_kinematic_coupling(params):
    validate_lane_geometry(params)
    if not uses_lane_geometry(params):raise ValueError('Coupled distance requires the complete physical-lane model')
    result={k:np.array(v,copy=True) for k,v in params.items()}
    result[KINEMATIC_KEY]=np.asarray(1.,np.float32)
    return result


def with_cumulative_motion(params):
    validate_lane_geometry(params)
    if not uses_kinematic_coupling(params):raise ValueError('Cumulative motion requires the complete coupled-distance model')
    result={k:np.array(v,copy=True) for k,v in params.items()}
    result[CUMULATIVE_MOTION_KEY]=np.asarray(1.,np.float32)
    return result


def with_recorded_clock(params):
    validate_lane_geometry(params)
    if not uses_cumulative_motion(params):raise ValueError('Recorded clock requires the complete bounded-motion model')
    result={k:np.array(v,copy=True) for k,v in params.items()}
    result[RECORDED_CLOCK_KEY]=np.asarray(1.,np.float32)
    return result


def with_noncooperative_obstacles(params):
    validate_lane_geometry(params)
    if not uses_lane_geometry(params):raise ValueError('Noncooperative obstacles require physical-lane parameters')
    result={k:np.array(v,copy=True) for k,v in params.items()}
    result[NONCOOPERATIVE_KEY]=np.asarray(1.,np.float32)
    return result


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
    # v4: preserve the complete v3 backbone/heads and add a typed graph event
    # decoder. Reward = P(exit) * E[paired terminal cost | exit, history, action].
    layer("event_reward0", 3*s_dim + F + ACTION_DIM + COND_DIM, 96)
    layer("event_reward1", 96, 4, .1)
    p["event_reward1_b"][1:] = np.array([-4.,-2.,-2.],np.float32)
    return p


def upgrade_v3(params,seed=0):
    """Explicit architecture migration, retaining every original parameter byte."""
    from src.wmrl import rssm_v3
    expected=rssm_v3.init(0)
    if set(params)!=set(expected) or any(params[k].shape!=v.shape for k,v in expected.items()):
        raise ValueError('Expected an exact v3 parameter schema')
    result=init(seed)
    result.update({k:np.array(v,copy=True) for k,v in params.items()})
    return result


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


def compute_llm_conditioning(raw, mask, xp, mod_weights=None, ctrl=None, lane=None, *, lane_geometry=False):
    if ctrl is None:
        ctrl = mask * xp.clip(raw[..., 12], 0, 1)
    return G.conditioning(raw, mask, ctrl, xp, mod_weights, lane,lane_geometry=lane_geometry)


def _graph_messages(p, h, z, a_emb, raw, mask, ctrl, xp, lane=None,progress=None):
    """Separate learned attention for statutory, cooperative and following edges."""
    state = latent((h,z),xp)
    kin = xp.stack([raw[...,12],raw[...,14],raw[...,15],raw[...,16]],-1)
    node = xp.concatenate([state,kin],-1)
    coop,stat,follow,_,_ = G.relations(raw,mask,ctrl,xp,lane,lane_geometry=uses_lane_geometry(p),noncooperative_obstacles=uses_noncooperative_obstacles(p))
    messages=[]
    for kind,edges in (("stat",stat),("coop",coop),("follow",follow)):
        q=progress_dense(p,'q_'+kind,node,progress,raw,mask,xp)
        k=progress_dense(p,'k_'+kind,node,progress,raw,mask,xp)
        logits=(q @ xp.swapaxes(k,-1,-2))/4
        logits=xp.where(edges>0,logits,-1e4)
        weights=xp.exp(logits-xp.max(logits,-1,keepdims=True))*edges
        weights=weights/xp.maximum(weights.sum(-1,keepdims=True),1e-8)
        features=xp.concatenate([state,a_emb,kin],-1)
        messages.append((weights @ relu(progress_dense(p,'msg_'+kind,features,progress,raw,mask,xp),xp))*mask[...,None])
    return tuple(messages)


def prior(p, state, action, xp, *, raw, mask, ctrl, lane=None,progress=None):
    """Predict from PREVIOUS observations/actions; no future observations enter."""
    h,z=state;m=mask[...,None]
    a_emb=relu(dense(p,'action',action*ctrl[...,None]),xp)*m
    messages=_graph_messages(p,h,z,a_emb,raw,mask,ctrl,xp,lane,progress)
    cond=G.conditioning(raw,mask,ctrl,xp,lane=lane,lane_geometry=uses_lane_geometry(p))
    ego=relu(progress_dense(p,'prior_ego',xp.concatenate([raw,cond],-1),progress,raw,mask,xp),xp)*m
    inputs=xp.concatenate([z,a_emb,ego,*messages],-1)
    reset,update=xp.split(sigmoid(dense(p,'gates',xp.concatenate([inputs,h],-1)),xp),2,-1)
    candidate=xp.tanh(dense(p,'candidate',xp.concatenate([inputs,reset*h],-1)))
    h=(update*h+(1-update)*candidate)*m
    mu,raw_std=xp.split(dense(p,'prior1',relu(dense(p,'prior0',h),xp)),2,-1)
    return h,mu*m,std(raw_std,xp)*m+(1-m)


def observe(p,state,previous,x,mask,ctrl,mean,scale,noise,xp,*,
            prev_vid,curr_vid,prev_x,prev_mask,prev_ctrl,prev_lane=None,prev_progress=None,progress=None):
    # Actions and history are both in prev_vid order. Predict first, then gather.
    h,pm,ps=prior(p,state,previous,xp,raw=prev_x,mask=prev_mask,ctrl=prev_ctrl,lane=prev_lane,progress=prev_progress)
    h=align_by_vid(h,prev_vid,curr_vid,mask,xp)
    pm=align_by_vid(pm,prev_vid,curr_vid,mask,xp)
    ps=align_by_vid(ps,prev_vid,curr_vid,mask,xp)
    continued=((curr_vid[..., :,None]==prev_vid[...,None,:])
               & (curr_vid[..., :,None]>=0) & (prev_vid[...,None,:]>=0)).any(-1)
    ps=xp.where(continued[...,None],ps,xp.ones_like(ps))
    emb=encode(p,x,mask,ctrl,mean,scale,xp,progress)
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
    if cond is None: cond=G.conditioning(raw,mask,ctrl,xp,modulator,lane,lane_geometry=uses_lane_geometry(p))
    coop,stat,follow,_,_=G.relations(raw,mask,ctrl,xp,lane,lane_geometry=uses_lane_geometry(p),noncooperative_obstacles=uses_noncooperative_obstacles(p))
    edges=xp.maximum(xp.maximum(coop,stat),follow)
    # Pool past recurrent memories over the current local conflict/following
    # cluster. Only online history and previously applied action magnitudes enter.
    edges=xp.maximum(edges,xp.eye(mask.shape[-1],dtype=raw.dtype)*mask[...,None])
    history=(edges @ state[0])/xp.maximum(edges.sum(-1,keepdims=True),1)
    action_context=xp.stack([xp.abs(raw[...,28]),xp.abs(raw[...,29])],-1)
    inp=xp.concatenate([xn,latent(state,xp),cond,history,action_context],-1)
    return dense(p,'aux1',relu(dense(p,'aux0',inp),xp))*mask[...,None]


def event_reward_inputs(state,action,xp,*,raw,mask,ctrl,lane=None,modulator=None,lane_geometry=False,noncooperative_obstacles=False):
    """Exact original reward meanings; only inputs available at the current step.

    The tail channel remains the expectation of the original smooth sigmoid
    penalty, NOT a relabeled binary over-2 event. HDV cost is zero-inflated.
    Separate statutory/cooperative and bidirectional following context exposes
    both the leader and the trailing queue without changing graph dynamics.
    """
    s=latent(state,xp)
    coop,stat,follow,_,_=G.relations(raw,mask,ctrl,xp,lane,lane_geometry=lane_geometry,noncooperative_obstacles=noncooperative_obstacles)
    aggregate=lambda edges:(edges @ s)/xp.maximum(edges.sum(-1,keepdims=True),1)
    neighbors=aggregate(xp.maximum(coop,stat))
    queue=aggregate(xp.maximum(follow,xp.swapaxes(follow,-1,-2)))
    cond=G.conditioning(raw,mask,ctrl,xp,modulator,lane,lane_geometry=lane_geometry)
    inp=xp.concatenate([s,neighbors,queue,raw,action,cond],-1)
    return inp


def causal_outputs(p,state,action,xp,*,raw,mask,ctrl,lane=None,modulator=None,history=None,progress=None):
    from src.wmrl import causal_rewards as C
    inp=event_reward_inputs(state,action,xp,raw=raw,mask=mask,ctrl=ctrl,lane=lane,modulator=modulator,lane_geometry=uses_lane_geometry(p),noncooperative_obstacles=uses_noncooperative_obstacles(p))
    hidden=relu(dense(p,'event_reward0',inp),xp)
    output=C.components(p,raw,mask,ctrl,history,xp.concatenate([inp,hidden],-1),xp)
    if uses_exit_support(p):
        from src.wmrl import exit_support as ES
        output=ES.apply(output,raw,mask,lane,progress,xp)
    return output


def event_reward_components(p,state,action,xp,*,raw,mask,ctrl,lane=None,modulator=None,history=None,progress=None):
    if 'causal_mean' in p:
        return causal_outputs(p,state,action,xp,raw=raw,mask=mask,ctrl=ctrl,lane=lane,
                              modulator=modulator,history=history,progress=progress)[2:]
    inp=event_reward_inputs(state,action,xp,raw=raw,mask=mask,ctrl=ctrl,lane=lane,modulator=modulator,lane_geometry=uses_lane_geometry(p),noncooperative_obstacles=uses_noncooperative_obstacles(p))
    out=dense(p,'event_reward1',relu(dense(p,'event_reward0',inp),xp))
    positive=xp.maximum(out[...,3],0)+xp.log1p(xp.exp(-xp.abs(out[...,3])))
    icv=xp.clip(raw[...,12]+raw[...,13],0,1);hdv=xp.clip(raw[...,14],0,1)
    amplitude=xp.stack([out[...,0]*icv,sigmoid(out[...,1],xp)*icv,
                       sigmoid(out[...,2],xp)*positive*hdv],-1)*mask[...,None]
    return amplitude,out,positive


def token_rewards(p,state,action,xp,*,raw=None,mask=None,ctrl=None,lane=None,modulator=None,history=None,progress=None):
    """Outgoing expectation; old v3 parameters retain their exact original path."""
    if 'causal_mean' in p:
        return causal_outputs(p,state,action,xp,raw=raw,mask=mask,ctrl=ctrl,lane=lane,
                              modulator=modulator,history=history,progress=progress)[:2]
    s=xp.concatenate([latent(state,xp),action],-1)
    survival=dense(p,'survival',s)[...,0]
    if 'event_reward0_w' not in p:
        r=dense(p,'token_reward1',relu(dense(p,'token_reward0',s),xp))
    else:
        if raw is None or mask is None or ctrl is None:raise ValueError('v4 reward requires typed current graph context')
        amplitude,_,_=event_reward_components(p,state,action,xp,raw=raw,mask=mask,ctrl=ctrl,lane=lane,modulator=modulator)
        r=(1-sigmoid(survival,xp))[...,None]*amplitude
    return r,survival


def grazing_potential(raw,ctrl,mask,xp,mod_weights=None):
    return G.grazing_potential(raw,ctrl,mask,xp,mod_weights)


def init_actor(seed: int = 0, teacher_bias: float = 0.5, history_dim: int = 0, initial_std=None, *, lane_geometry=False,noncooperative_obstacles=False) -> dict[str, np.ndarray]:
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
    if initial_std is not None:
        deviations=np.asarray(initial_std,np.float32)
        if deviations.shape!=(ACTION_DIM,) or not np.isfinite(deviations).all() or np.any((deviations<=.05)|(deviations>=.70)):
            raise ValueError('Actor initial deviations must be three values strictly inside (.05,.70)')
        probability=(deviations-.05)/.65
        p['a_std_b']=np.log(probability/(1-probability)).astype(np.float32)
    if history_dim:
        from src.wmrl import history_policy as HP
        p.update(HP.initialize('actor',history_dim,hid,rng))
    p=with_lane_geometry(p) if lane_geometry else p
    return with_noncooperative_obstacles(p) if noncooperative_obstacles else p


def actor_dist(p,state,xn,ctrl,xp,*,raw,mask,cond=None,modulator=None,lane=None,history=None):
    from src.wmrl import history_policy as HP
    if cond is None: cond=G.conditioning(raw,mask,ctrl,xp,modulator,lane,lane_geometry=uses_lane_geometry(p))
    h=relu(dense(p,'a0',xp.concatenate([xn,latent(state,xp)],-1))+HP.residual(p,'actor',history,xp),xp)
    gamma=1+xp.tanh(cond @ p['film_gw']+p['film_gb'])
    h=relu(gamma*h+cond @ p['film_bw']+p['film_bb'],xp)
    mu=dense(p,'a_mu',h)
    sigma=.05+.65*sigmoid(dense(p,'a_std',h),xp)
    return mu*ctrl[...,None],sigma*ctrl[...,None]+(1-ctrl[...,None])*1e-4


def actor(p,state,xn,ctrl,xp,**context):
    mu,_=actor_dist(p,state,xn,ctrl,xp,**context)
    return xp.tanh(mu)*ctrl[...,None]


def init_critic(seed=0,history_dim=0,*,lane_geometry=False,noncooperative_obstacles=False):
    rng=np.random.default_rng(seed);p={}
    in_dim=3*(H_TOK+Z_TOK)+F+COND_DIM
    for kind in ('coop','tail','hdv'):
        for name,ni,no,gain in [(kind+'0',in_dim,128,1),(kind+'1',128,1,.1)]:
            p[name+'_w']=(rng.normal(size=(ni,no))*np.sqrt(2/ni)*gain).astype(np.float32)
            p[name+'_b']=np.zeros(no,np.float32)
    # Draw after all original parameters so same-seed migration preserves them.
    if history_dim:
        from src.wmrl import history_policy as HP
        for kind in ('coop','tail','hdv'):p.update(HP.initialize(kind,history_dim,128,rng))
    p=with_lane_geometry(p) if lane_geometry else p
    return with_noncooperative_obstacles(p) if noncooperative_obstacles else p


def critic_per_token(p,state,raw,mask,ctrl,xp,modulator=None,lane=None,history=None):
    from src.wmrl import history_policy as HP
    s=latent(state,xp)
    coop,stat,follow,_,_=G.relations(raw,mask,ctrl,xp,lane,lane_geometry=uses_lane_geometry(p),noncooperative_obstacles=uses_noncooperative_obstacles(p))
    def aggregate(edges):
        return (edges @ s)/xp.maximum(edges.sum(-1,keepdims=True),1)
    cond=G.conditioning(raw,mask,ctrl,xp,modulator,lane,lane_geometry=uses_lane_geometry(p))
    inp=xp.concatenate([s,aggregate(coop),aggregate(xp.maximum(stat,follow)),raw,cond],-1)
    return xp.concatenate([dense(p,k+'1',relu(dense(p,k+'0',inp)+HP.residual(p,k,history,xp),xp))
                           for k in ('coop','tail','hdv')],-1)*mask[...,None]


def critic(p,state,xp,*,raw,mask,ctrl,modulator=None,lane=None,history=None):
    values=critic_per_token(p,state,raw,mask,ctrl,xp,modulator,lane,history)
    icv=mask*xp.clip(raw[...,12]+raw[...,13],0,1)
    hdv=mask*xp.clip(raw[...,14],0,1)
    return xp.stack([(values[...,0]*icv).sum(-1)/xp.maximum(icv.sum(-1),1),
                     (values[...,1]*icv).sum(-1),
                     (values[...,2]*hdv).sum(-1)/xp.maximum(hdv.sum(-1),1)],-1)


class RecurrentPolicy:
    """Versioned entity policy; exact online/training physical feature contract."""
    def __init__(self,params,meta):
        from src.wmrl import causal_rewards as C, causal_features as CF
        validate_model_zones(meta)
        if meta.get('policy_kind') not in (POLICY_KIND,*C.KINDS): raise ValueError('Not an entity graph checkpoint')
        if meta.get('execution_schema')!='cgc_bilateral_v2': raise ValueError('Unsupported timing execution schema')
        if meta.get('geometry_sha256')!=G.geometry_contract()['sha256']:
            raise ValueError('Checkpoint road geometry differs from the current map')
        self.wm={k[3:]:v for k,v in params.items() if k.startswith('wm_')}
        self.policy={k[6:]:v for k,v in params.items() if k.startswith('actor_')}
        if meta['policy_kind'] in C.KINDS:
            C.validate(self.wm)
            if meta['policy_kind']!=C.kind(self.wm):raise ValueError('Causal feature version mismatch')
        else:
            expected=init(0)
            if set(self.wm)!=set(expected) or any(self.wm[k].shape!=v.shape for k,v in expected.items()):
                raise ValueError('Event v4 parameter schema mismatch; old weights require explicit migration')
        if float(meta.get('action_interval_s',0)) not in (.2,.4):
            raise ValueError('Event v4 requires its trained .2/.4 second clock')
        self.mean=params['x_mean'];self.scale=params['x_scale'];self.meta=meta
        history_dim=int(meta.get('actor_history_dim',0))
        exact=uses_lane_geometry(self.wm)
        motion_schema='coupled_distance_bounded_v2' if uses_cumulative_motion(self.wm) else 'coupled_distance_v1'
        if uses_kinematic_coupling(self.wm) and (meta.get('motion_schema')!=motion_schema or float(meta['action_interval_s'])!=.4):
            raise ValueError('Coupled distance requires explicit motion metadata and the trained 0.4s clock')
        if uses_cumulative_motion(self.wm) and (meta.get('distance_cumulative_bound_m')!=CUMULATIVE_DISTANCE_BOUND_M
                or meta.get('motion_horizon_steps')!=CUMULATIVE_MOTION_HORIZON):
            raise ValueError('Cumulative motion requires its validated bound and horizon metadata')
        if uses_recorded_clock(self.wm) and meta.get('boundary_clock_schema')!='observed_positive_prefix_v1':
            raise ValueError('Recorded clock requires explicit observed-prefix metadata')
        if uses_path_progress(self.wm) and meta.get('path_progress_schema')!='signed_observed_prefix_two_substeps_v1':
            raise ValueError('Path progress requires explicit causal provenance metadata')
        if uses_exit_support(self.wm):
            from src.wmrl import exit_support as ES
            if meta.get('exit_support_schema')!=ES.SCHEMA or meta.get('exit_clearance_m')!=ES.CLEARANCE_M:
                raise ValueError('Exit support requires explicit physical boundary metadata')
        if uses_kinematic_coupling(self.wm) and meta.get('simulator_substep_s')!=.2:
            raise ValueError('Coupled distance requires its trained 0.2s simulator substep')
        if exact and meta.get('lane_identity_schema')!='canonical_physical_v1':
            raise ValueError('Physical-lane model requires canonical lane metadata')
        obstacles=uses_noncooperative_obstacles(self.wm)
        if obstacles and meta.get('obstacle_graph_schema')!='noncooperative_endpoints_v1':
            raise ValueError('Noncooperative obstacle graph requires explicit metadata')
        expected_actor=init_actor(0,history_dim=history_dim,lane_geometry=exact,noncooperative_obstacles=obstacles)
        if set(self.policy)!=set(expected_actor) or any(self.policy[k].shape!=v.shape for k,v in expected_actor.items()):
            raise ValueError('Actor observable-history schema differs from export metadata')
        validate_lane_geometry(self.policy)
        if history_dim and ('causal_mean' not in self.wm or history_dim!=self.wm['causal_mean'].shape[-1]-90):
            raise ValueError('Actor and world model history dimensions differ')
        self.mod_weights=G.validate_modulator(meta['modulator_weights'])
        self.state=(np.zeros((1,N,H_TOK),np.float32),np.zeros((1,N,Z_TOK),np.float32))
        self.previous=np.zeros((1,N,3),np.float32)
        self.prev_vid=np.full((1,N),-1,np.int32)
        self.prev_x=np.zeros((1,N,F),np.float32)
        self.prev_mask=np.zeros((1,N),np.float32);self.prev_ctrl=self.prev_mask.copy()
        self.prev_lane=np.full((1,N),-1,np.int32)
        self.last_cond=None
        self.prefix=CF.PrefixTracker(meta['action_interval_s'],rich=C.history_mode(self.wm) in ('rich','signed'),signed=C.history_mode(self.wm)=='signed') if 'causal_mean' in self.wm else None
        self.reward_history=None
        from src.wmrl import path_progress as PP
        self.progress_prefix=PP.PrefixTracker(meta['action_interval_s']) if uses_path_progress(self.wm) else None
        self.prev_progress=np.zeros((1,N,PP.DIM),np.float32) if self.progress_prefix is not None else None

    def act(self,x,mask,ctrl,vid=None,cond=None,lane=None):
        from src.wmrl import history_policy as HP
        if vid is None: raise ValueError('Entity policy requires vehicle IDs')
        ids=np.asarray(vid,np.int32)
        live=ids[np.asarray(mask,bool)]
        if (live<0).any() or len(np.unique(live))!=len(live): raise ValueError('Invalid entity IDs')
        if lane is None: raise ValueError('Entity policy requires lane identities')
        if uses_lane_geometry(self.wm):G.validate_canonical_lanes(x,mask,lane)
        m=mask[None].astype(np.float32);c=ctrl[None].astype(np.float32)
        if self.prefix is not None:self.reward_history=self.prefix.update(x,mask,ids,ctrl)[None]
        progress=self.progress_prefix.update(x,mask,ids)[None] if self.progress_prefix is not None else None
        self.state,_=observe(self.wm,self.state,self.previous,x[None],m,c,self.mean,self.scale,
            np.zeros((1,N,Z_TOK),np.float32),np,prev_vid=self.prev_vid,curr_vid=ids[None],
            prev_x=self.prev_x,prev_mask=self.prev_mask,prev_ctrl=self.prev_ctrl,prev_lane=self.prev_lane,
            prev_progress=self.prev_progress,progress=progress)
        xn=normalized(x[None],m,self.mean,self.scale,np)
        expected=G.conditioning(x[None],m,c,np,self.mod_weights,np.asarray(lane)[None],lane_geometry=uses_lane_geometry(self.wm))
        if cond is not None and not np.allclose(cond,expected[0],atol=1e-5):
            raise ValueError('Runtime FiLM condition differs from the training contract')
        out=actor(self.policy,self.state,xn,c,np,raw=x[None],mask=m,cond=expected,
                  history=HP.normalize(self.wm,self.reward_history,np))
        self.last_cond=expected[0]
        self.prev_vid=ids[None].copy();self.prev_x=x[None].copy()
        self.prev_mask=m;self.prev_ctrl=c;self.prev_lane=np.asarray(lane,np.int32)[None].copy()
        self.previous=out.copy()
        self.prev_progress=progress
        return out[0]


def export(path,wm,actor_params,meta):
    path=Path(path)
    exact=uses_lane_geometry(wm['params'])
    if exact and 'causal_mean' not in wm['params']:raise ValueError('Physical-lane exports require the complete v8 causal model')
    validate_lane_geometry(wm['params']);validate_lane_geometry(actor_params)
    if not same_graph_schema(wm['params'],actor_params):raise ValueError('Actor and world-model graph schemas differ')
    protocol=meta.get('protocol',{})
    validate_model_zones(meta)
    validate_model_zones(protocol)
    interval=float(protocol.get('action_interval_s',.4))
    if interval not in (.2,.4): raise ValueError('Unsupported residual policy clock')
    if uses_kinematic_coupling(wm['params']) and interval!=.4:
        raise ValueError('Coupled distance requires its trained 0.4s clock')
    if uses_kinematic_coupling(wm['params']) and any(
        source.get('simulator_substep_s',.2)!=.2 for source in (meta,protocol)
    ):
        raise ValueError('Coupled distance requires its trained 0.2s simulator substep')
    if uses_cumulative_motion(wm['params']) and any(
        source.get('distance_cumulative_bound_m',CUMULATIVE_DISTANCE_BOUND_M)!=CUMULATIVE_DISTANCE_BOUND_M
        or source.get('motion_horizon_steps',CUMULATIVE_MOTION_HORIZON)!=CUMULATIVE_MOTION_HORIZON
        for source in (meta,protocol)
    ):
        raise ValueError('Cumulative motion requires its validated bound and horizon metadata')
    if uses_recorded_clock(wm['params']) and any(source.get('boundary_clock_schema','observed_positive_prefix_v1')!='observed_positive_prefix_v1' for source in (meta,protocol)):
        raise ValueError('Recorded clock requires explicit observed-prefix metadata')
    if uses_noncooperative_obstacles(wm['params']) and any(source.get('obstacle_graph_schema','noncooperative_endpoints_v1')!='noncooperative_endpoints_v1' for source in (meta,protocol)):
        raise ValueError('Noncooperative obstacle graph requires explicit metadata')
    if uses_path_progress(wm['params']) and any(source.get('path_progress_schema','signed_observed_prefix_two_substeps_v1')!='signed_observed_prefix_two_substeps_v1' for source in (meta,protocol)):
        raise ValueError('Path progress requires explicit causal provenance metadata')
    recorded=protocol.get('credit',{}).get('modulator_weights')
    modulator=G.validate_modulator(wm.get('modulator',recorded))
    if recorded is not None and G.validate_modulator(recorded)!=modulator:
        raise ValueError('Export FiLM modulator differs from the trained world model')
    params={'wm_'+k:np.asarray(v) for k,v in wm['params'].items()}
    params.update({'actor_'+k:np.asarray(v) for k,v in actor_params.items()})
    params.update(x_mean=wm['mean'],x_scale=wm['scale'])
    np.savez(path,**params)
    from src.wmrl import causal_rewards as C
    kind=C.kind(wm['params']) if 'causal_mean' in wm['params'] else POLICY_KIND
    payload=dict(meta,policy_kind=kind,n_features=F,action_interval_s=interval,
                 control_zone_m=CONTROL_ZONE_M,prediction_zone_m=PREDICTION_ZONE_M,
                 delay_max_s=float(protocol.get('delay_max_s',2.4)),rush_max_s=float(protocol.get('rush_max_s',.8)),
                 modulator_weights=modulator,geometry_sha256=G.geometry_contract()['sha256'],
                 gate_gradient='straight_through_threshold',entity_state=True,execution_schema='cgc_bilateral_v2')
    payload['actor_history_dim']=int(actor_params['actor_history0_w'].shape[0]) if 'actor_history0_w' in actor_params else 0
    if exact:payload['lane_identity_schema']='canonical_physical_v1'
    if uses_kinematic_coupling(wm['params']):
        payload['motion_schema']='coupled_distance_v1'
        payload['simulator_substep_s']=.2
    if uses_cumulative_motion(wm['params']):
        payload.update(motion_schema='coupled_distance_bounded_v2',distance_cumulative_bound_m=CUMULATIVE_DISTANCE_BOUND_M,
                       motion_horizon_steps=CUMULATIVE_MOTION_HORIZON)
    if uses_recorded_clock(wm['params']):payload['boundary_clock_schema']='observed_positive_prefix_v1'
    if uses_noncooperative_obstacles(wm['params']):payload['obstacle_graph_schema']='noncooperative_endpoints_v1'
    if uses_path_progress(wm['params']):payload['path_progress_schema']='signed_observed_prefix_two_substeps_v1'
    if uses_exit_support(wm['params']):
        from src.wmrl import exit_support as ES
        for source in (meta,protocol):
            if source.get('exit_support_schema',ES.SCHEMA)!=ES.SCHEMA or source.get('exit_clearance_m',ES.CLEARANCE_M)!=ES.CLEARANCE_M:
                raise ValueError('Incompatible exit support metadata')
        payload.update(exit_support_schema=ES.SCHEMA,exit_clearance_m=ES.CLEARANCE_M)
    path.with_suffix('.json').write_text(json.dumps(payload,indent=2,allow_nan=False)+'\n')
