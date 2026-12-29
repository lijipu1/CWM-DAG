"""Entity-aligned graph model learning and per-vehicle pathwise Dreamer updates.

The world model and target critic parameters are frozen during actor updates;
state/action derivatives remain live. Threshold hand-back uses a documented
straight-through estimator, while the two timing/priority channels use exact
reparameterized derivatives. Physical and standardized observations are separate.
"""
from __future__ import annotations
import numpy as np
import jax
import jax.numpy as jnp
import optax
from src.wmrl import rssm as M, graph as G, causal_features as CF
from src.wmrl import path_progress as PP
from src.wmrl.sequence_data import REWARD_SCALE, TOKEN_REWARD_SCALE
from src.wmrl.obs import CONTROL_ZONE_M

sg=jax.lax.stop_gradient


def bce(logit,target):
    return jax.nn.softplus(logit)-target*logit


def huber(error,delta=2.):
    a=jnp.abs(error)
    return jnp.where(a<delta,.5*error**2,delta*(a-.5*delta))


def lambda_returns(reward,discount,value_next,bootstrap,lam=.95):
    def step(carry,inputs):
        r,d,v=inputs
        ret=r+d[...,None]*((1-lam)*v+lam*carry)
        return ret,ret
    return jax.lax.scan(step,bootstrap,(reward,discount,value_next),reverse=True)[1]


def posterior(p,b,mean,scale,key):
    if M.uses_lane_geometry(p) and not ('canonical_lane' in b or 'arrival_state' in b):
        raise ValueError('Physical-lane posterior requires explicitly canonical replay context')
    steps,batch,n=b['x'].shape[:3]
    if M.uses_path_progress(p) and ('progress' not in b or ('history_x' in b and 'history_progress' not in b)):
        raise ValueError('Path-progress posterior requires complete observed-prefix memory')
    state=(jnp.zeros((batch,n,M.H)),jnp.zeros((batch,n,M.Z)))
    carry=(state,jnp.full((batch,n),-1,jnp.int32),jnp.zeros_like(b['x'][0]),
           jnp.zeros_like(b['mask'][0]),jnp.zeros_like(b['ctrl'][0]),jnp.full((batch,n),-1,jnp.int32),jnp.zeros((batch,n,PP.DIM)))
    noise=jax.random.normal(key,(steps,batch,n,M.Z))
    def step(carry,inputs):
        state,pvid,px,pm,pc,pl,pp=carry
        previous,x,mask,ctrl,vid,lane,progress,eps=inputs
        state,stats=M.observe(p,state,previous,x,mask,ctrl,mean,scale,eps,jnp,
            prev_vid=pvid,curr_vid=vid,prev_x=px,prev_mask=pm,prev_ctrl=pc,prev_lane=pl,prev_progress=pp,progress=progress)
        return (state,vid,x,mask,ctrl,lane,progress),(state,stats)
    def observed_progress(prefix=''):
        return b[prefix+'progress'] if M.uses_path_progress(p) else jnp.zeros(b[prefix+'mask'].shape+(PP.DIM,))
    if 'history_x' in b:
        # Reconstruct the online recurrent memory from strictly preceding frames.
        # The scored window and its noise are unchanged; no future labels enter.
        hn=jax.random.normal(jax.random.fold_in(key,8317),(b['history_x'].shape[0],batch,n,M.Z))
        carry,_=jax.lax.scan(step,carry,tuple(b['history_'+k] for k in ('previous','x','mask','ctrl','vid','lane'))+(observed_progress('history_'),hn))
    _,result=jax.lax.scan(step,carry,(b['previous'],b['x'],b['mask'],b['ctrl'],b['vid'],b['lane'],observed_progress(),noise))
    return result


def projected_feature(value,lo,hi,training=False):
    """Bounded forward value with a recovery gradient for model fitting only.

    A residual can overshoot a binary endpoint. Ordinary clipping then gives
    zero gradient even when the next true flag changes to the other endpoint.
    Actor imagination and evaluation retain the exact projection derivative.
    """
    bounded=jnp.clip(value,lo,hi)
    return value+sg(bounded-value) if training else bounded


@jax.custom_jvp
def recovery_clip(value,lo,hi):
    """Exact clipped primal, identity tangent for fitting a saturated decoder."""
    return jnp.clip(value,lo,hi)


@recovery_clip.defjvp
def _recovery_clip_jvp(primals,tangents):
    value,lo,hi=primals
    return jnp.clip(value,lo,hi),tangents[0]


def predicted_frame(p,state,raw,mask,mean,scale,interval_s=.4,*,action=None,training=False,motion_recovery=False,
                    motion_distance=None,return_motion_distance=False,recorded_clock=None):
    """One shared residual transition for posterior, prior and imagination.

    The legacy transition corrects a constant-acceleration baseline with a
    standardized residual. Explicit v9 couples distance to the learned endpoint
    speed/acceleration and retains a bounded metric distance residual. Only
    movement, HDV identity and lane geometry are constant; control can change.
    Explicit v10 also carries pure integrated distance in normalized metres/100.
    Learned position residuals cannot feed back into that physical accumulator.
    Single-step teacher forcing initializes it from the previous real position;
    autonomous rollouts must retain the returned accumulator across transitions.
    """
    bounded=M.uses_cumulative_motion(p)
    if bounded and (motion_distance is None or motion_distance.shape!=mask.shape):
        raise ValueError('Cumulative motion requires explicit per-entity integrated distance memory')
    clocked=M.uses_recorded_clock(p)
    if clocked and (recorded_clock is None or recorded_clock.shape!=mask.shape):
        raise ValueError('Recorded clock requires explicit observed-prefix provenance')
    delta,ml,cl=M.decode(p,state,jnp,residual=True)
    base=raw
    speed=jnp.clip(raw[...,16]*14,0,16.8)
    acceleration=raw[...,17]*3
    next_speed=jnp.clip(speed+acceleration*interval_s,0,16.8)
    # Integrate only until a stop or speed cap, then travel at the capped speed.
    event_time=jnp.where(acceleration<0,speed/jnp.maximum(-acceleration,1e-6),
                         (16.8-speed)/jnp.maximum(acceleration,1e-6))
    duration=jnp.clip(event_time,0,interval_s)
    travel=speed*duration+.5*acceleration*duration**2+next_speed*(interval_s-duration)
    base=base.at[...,15].set(jnp.maximum(raw[...,15]-travel/100,0))
    base=base.at[...,16].set(next_speed/14)
    # NCF rec[0] can be absent even when an entity is observed.
    base=base.at[...,27].set(jnp.where(raw[...,27]>0,jnp.minimum(raw[...,27]+interval_s/60,2),raw[...,27]))
    # Planner delay/deadline fields jump when a plan is created/replaced; they
    # are not kinematic increments and must span their full physical range.
    slow=jnp.zeros(M.F).at[jnp.array([15,16,27])].set(1)
    correction=slow*.5*jnp.tanh(delta)+(1-slow)*delta
    x=base+correction*scale
    x=x.at[...,:12].set(raw[...,:12])
    x=x.at[...,14].set(raw[...,14])
    x=x.at[...,19].set(raw[...,19])
    # The sum ICV + handed-back ICV is identity; the two components are state.
    icv=jnp.clip(raw[...,12]+raw[...,13],0,1)
    managed=projected_feature(x[...,12],0,1,training)*icv
    x=x.at[...,12].set(managed).at[...,13].set(icv-managed)
    motion_clip=recovery_clip if training and motion_recovery else jnp.clip
    for idx,lo,hi in ((15,0,2.6),(16,0,1.2),(17,-1.5,1),(20,0,3),(25,-3,3),(27,0,2),
                      (28,-1,1),(29,-.8/3,2.4/3)):
        clip=motion_clip if idx in (15,16) else jnp.clip
        x=x.at[...,idx].set(clip(x[...,idx],lo,hi))
    for idx in (18,21,22,23,24,26):
        x=x.at[...,idx].set(projected_feature(x[...,idx],0,1,training))
    if action is not None:
        # build_tokens reads the last executed request, before the next decision.
        # The signed timing action maps to +2.4/-0.8 seconds, then obs divides by 3.
        x=x.at[...,28].set(action[...,0])
        x=x.at[...,29].set((2.4*jnp.maximum(action[...,1],0)+.8*jnp.minimum(action[...,1],0))/3)
    # A normalized residual is not a physical motion bound: .5 standard
    # deviations can otherwise move a car tens of metres in one .4s decision.
    # Keep every residual head, but project motion into a conservative reachable
    # interval (including SUMO emergency braking up to 9 m/s²).
    maximum_speed=jnp.minimum(speed+3*interval_s,16.8)
    minimum_speed=jnp.maximum(speed-9*interval_s,0)
    # Preserve the exact bounded forward trajectory. During explicitly enabled
    # WM fitting, a saturated residual can move back into its reachable interval
    # instead of receiving zero decoder gradient forever. Actor derivatives and
    # all evaluation/runtime projections keep the original hard derivative.
    x=x.at[...,16].set(motion_clip(x[...,16],minimum_speed/14,maximum_speed/14))
    if M.uses_kinematic_coupling(p):
        if interval_s!=.4:raise ValueError('Coupled distance requires the trained two-substep 0.4s clock')
        # Two 0.2s SUMO substeps: v_mid = v_next - 0.2*a_next,
        # travel = 0.2*(v_mid+v_next). Use the learned endpoint speed and
        # acceleration, so a causal speed change also advances distance now.
        # Keep the complete learned distance head as a residual in metres.
        # Its 0.2m range covers every one of 23,147,228 observed factual
        # approach transitions, including float16 position quantization.
        travel=jnp.clip(interval_s*x[...,16]*14-(interval_s/2)**2*x[...,17]*3,
                        0,maximum_speed*interval_s)
        centre=jnp.maximum((motion_distance if bounded else raw[...,15])-travel/100,0)
        correction=.002*jnp.tanh(delta[...,15])
        if bounded:
            # Keep the original learned increment, but bound its cumulative
            # displacement relative to pure motion. Carry centre separately:
            # clipping an adjacent-offset difference alone would allow ratchets.
            limit=M.CUMULATIVE_DISTANCE_BOUND_M/100
            correction=jnp.clip(raw[...,15]-motion_distance+correction,-limit,limit)
        x=x.at[...,15].set(centre+correction)
    x=x.at[...,15].set(motion_clip(x[...,15],jnp.maximum(raw[...,15]-maximum_speed*interval_s/100,0),raw[...,15]))
    if clocked:
        # Only clocks already observed at the rollout origin are deterministic.
        # Keep the complete learned head for unknown/new clocks. A generated
        # positive value never upgrades itself into observed provenance.
        x=x.at[...,27].set(jnp.where(recorded_clock,base[...,27],x[...,27]))
    x=x*mask[...,None]
    result=(x,M.normalized(x,mask,mean,scale,jnp),ml,cl)
    return (*result,centre*mask if bounded else x[...,15]) if return_motion_distance else result


def predicted_presence(logits,training=False):
    """Binary forward population; straight-through gradients only for WM fitting.

    Evaluation remains a hard prediction. Actor imagination keeps its separate
    stopped categorical samples, so the actor cannot remove cars via gradients.
    """
    hard=(logits>=0).astype(logits.dtype)
    probability=jax.nn.sigmoid(logits)
    return probability+sg(hard-probability) if training else sg(hard)


def predicted_control(raw,mask,logits):
    """Control is possible only for a currently managed-type ICV.

    Match the real controller's vehicle_type == ICV requirement. A handed-back
    NATIVE_ICV retains its ICV identity for reward accounting, but cannot receive
    residual control merely because the independent control logit is positive.
    Any supported readmission must first predict a change back to managed type.
    """
    # managed_ids is rebuilt by the real CGC from this same physical condition.
    # Keep the learned control projection, but forbid control outside its scope.
    inside_zone=(raw[...,18]>.5)|(raw[...,15]<=CONTROL_ZONE_M/100)
    return sg(mask*(logits>=0).astype(mask.dtype)*(raw[...,12]>.5).astype(mask.dtype)*inside_zone.astype(mask.dtype))


def fixed_cohort_rollout(p,states,b,mean,scale,start,horizon,interval_s=.4,training_survival=False,
                         factorized_survival=False,motion_recovery=False,exact_projection_gradients=False):
    """Open-loop test: fixed start entities, true actions reindexed by entity ID.

    Future observed features never enter the transition. Newly arriving entities
    are excluded from this conditional forecast and separately counted by coverage.
    """
    M.validate_motion_horizon(p,horizon)
    state=(states[0][start],states[1][start]);ids=b['vid'][start]
    raw=b['x'][start];mask=b['mask'][start];ctrl=b['ctrl'][start];lane=b['lane'][start]
    cohort_mask=mask
    progress=b['progress'][start] if M.uses_path_progress(p) else None
    motion_distance=raw[...,15];recorded_clock=sg(raw[...,27]>0)
    history=b['reward_history'][start] if 'causal_mean' in p else None
    log_survival=jnp.zeros_like(mask)
    predictions=[]
    for offset in range(horizon):
        t=start+offset
        act=M.align_by_vid(b['action'][t],b['vid'][t],ids,mask,jnp)
        h,mu,_=M.prior(p,state,act,jnp,raw=raw,mask=mask,ctrl=ctrl,lane=lane,progress=progress)
        _,survival=M.token_rewards(p,state,act,jnp,raw=raw,mask=mask,ctrl=ctrl,lane=lane,history=history,progress=progress)
        state=(h,mu)
        raw,xn,_,control_logit,motion_distance=predicted_frame(p,state,raw,mask,mean,scale,interval_s,
                                             action=act,training=training_survival and not exact_projection_gradients,
                                             motion_recovery=motion_recovery,motion_distance=motion_distance,return_motion_distance=True,recorded_clock=recorded_clock)
        log_survival=log_survival+jax.nn.log_sigmoid(survival)
        # Physical losses must not optimize a straight-through deletion path.
        # All forward population decisions remain predicted, including training;
        # target population is used only in the likelihood below.
        next_mask=mask*predicted_presence(survival,training_survival and not factorized_survival)
        ctrl=predicted_control(raw,next_mask,control_logit)
        mask=next_mask;state=tuple(v*mask[...,None] for v in state)
        motion_distance=motion_distance*mask;recorded_clock=recorded_clock&(mask>0)
        raw=raw*mask[...,None];xn=M.normalized(raw,mask,mean,scale,jnp)
        if progress is not None:progress=PP.advance(progress,raw,mask,interval_s,jnp)
        if history is not None:history=CF.advance(history,raw,mask,ctrl,interval_s,jnp)
        # A wrong predicted departure must still incur error for a live true target.
        target_mask=M.align_by_vid(b['mask'][t+1][...,None],b['vid'][t+1],ids,cohort_mask,jnp)[...,0]
        target=M.align_by_vid(b['x'][t+1],b['vid'][t+1],ids,target_mask,jnp)
        # Fit the entire initial cohort, including entities that really left.
        # The original conditional evaluation denominator remains unchanged.
        if factorized_survival:
            exit_logprob=jnp.log(jnp.maximum(-jnp.expm1(log_survival),1e-7))
            population_nll=-target_mask*log_survival-(1-target_mask)*exit_logprob
            predictions.append((xn,M.normalized(target,target_mask,mean,scale,jnp),target_mask,
                                population_nll,cohort_mask))
        else:
            loss_mask=cohort_mask if training_survival else target_mask
            predictions.append((xn,M.normalized(target,target_mask,mean,scale,jnp),loss_mask))
    return predictions


def one_step_predictions(p,states,b,mean,scale,interval_s=.4,training=True,apply_presence=True,motion_recovery=False):
    """Outgoing prior forecast for every current entity, including departures.

    Predict before reindexing to the next observation. Reusing the next frame's
    aligned latent would discard departed entities and bias survival supervision.
    """
    state=(states[0][:-1],states[1][:-1]);raw=b['x'][:-1];mask=b['mask'][:-1]
    h,mu,_=M.prior(p,state,b['action'][:-1],jnp,raw=raw,mask=mask,ctrl=b['ctrl'][:-1],lane=b['lane'][:-1],
        progress=b['progress'][:-1] if M.uses_path_progress(p) else None)
    _,forecast,_,_=predicted_frame(p,(h,mu),raw,mask,mean,scale,interval_s,
                                  action=b['action'][:-1],training=training,motion_recovery=motion_recovery,motion_distance=raw[...,15],recorded_clock=raw[...,27]>0)
    _,logits=M.token_rewards(p,state,b['action'][:-1],jnp,raw=raw,mask=mask,ctrl=b['ctrl'][:-1],lane=b['lane'][:-1],
        history=b['reward_history'][:-1] if 'causal_mean' in p else None,progress=b['progress'][:-1] if M.uses_path_progress(p) else None)
    if apply_presence:forecast=forecast*predicted_presence(logits,training)[...,None]
    target_mask=M.align_by_vid(b['mask'][1:,...,None],b['vid'][1:],b['vid'][:-1],mask,jnp)[...,0]
    target=M.align_by_vid(b['x'][1:],b['vid'][1:],b['vid'][:-1],target_mask,jnp)
    return forecast,M.normalized(target,target_mask,mean,scale,jnp),mask


def prior_control_predictions(p,states,b,key=None):
    """Next-decision control from the outgoing prior, aligned by real entity ID.

    The posterior reconstruction head alone does not teach the transition's
    control switch. Future observations are labels only. A departed entity has
    no next control label; its disappearance is supervised by survival instead.
    With a key, use the same stochastic prior family as Actor imagination.
    """
    raw=b['x'][:-1];mask=b['mask'][:-1]
    state=tuple(v[:-1] for v in states)
    h,mu,std=M.prior(p,state,b['action'][:-1],jnp,raw=raw,mask=mask,
        ctrl=b['ctrl'][:-1],lane=b['lane'][:-1],progress=b['progress'][:-1] if M.uses_path_progress(p) else None)
    z=mu if key is None else mu+std*jax.random.normal(key,mu.shape)
    logits=M.decode(p,(h,z),jnp)[2]
    alive=M.align_by_vid(b['mask'][1:,...,None],b['vid'][1:],b['vid'][:-1],mask,jnp)[...,0]
    target=M.align_by_vid(b['ctrl'][1:,...,None],b['vid'][1:],b['vid'][:-1],mask,jnp)[...,0]
    valid=mask*alive*jnp.clip(raw[...,12]+raw[...,13],0,1)
    return logits,target,valid


def prior_control_loss(p,states,b,select,key):
    mean_logits,target,valid=prior_control_predictions(p,states,b)
    sampled_logits,_,_=prior_control_predictions(p,states,b,key)
    weight=valid*select[:-1,...,None]
    average=lambda error:jnp.sum(error*weight)/jnp.maximum(weight.sum(),1)
    loss=average(.5*(bce(mean_logits,target)+bce(sampled_logits,target)))
    return loss,dict(prior_control_brier=average((jax.nn.sigmoid(mean_logits)-target)**2),
        prior_control_persistence_brier=average((b['ctrl'][:-1]-target)**2),
        prior_control_switch_rate=average(jnp.abs(b['ctrl'][:-1]-target)))


def event_reward_loss(p,states,b,measured,modulator=None):
    """Factor conditional terminal labels from unweighted calibrated survival.

    No event oversampling changes P(exit), no binary relabel changes tail cost,
    and no native outcome enters the forward path. Each role has its own mean.
    """
    amp,logits,hdv_positive=M.event_reward_components(p,states,b['action'],jnp,
        raw=b['x'],mask=b['mask'],ctrl=b['ctrl'],lane=b['lane'],modulator=modulator,history=b.get('reward_history'),progress=b.get('progress'))
    terminal=(1-b['survival'])*measured
    target=b['token_reward']/jnp.asarray(TOKEN_REWARD_SCALE)
    icv=jnp.clip(b['x'][...,12]+b['x'][...,13],0,1);hdv=jnp.clip(b['x'][...,14],0,1)
    mean=lambda err,w:jnp.sum(err*w)/jnp.maximum(w.sum(),1)
    coop=mean((amp[...,0]-target[...,0])**2,terminal*icv)
    tail=mean(bce(logits[...,1],target[...,1]),terminal*icv)
    positive=(target[...,2]>0).astype(jnp.float32)
    hdv_event=mean(bce(logits[...,2],positive),terminal*hdv)
    hdv_amount=mean((hdv_positive-target[...,2])**2,terminal*hdv*positive)
    return (coop+tail+hdv_event+hdv_amount)/4,dict(coop=coop,tail=tail,hdv_event=hdv_event,hdv_amount=hdv_amount)


def model_loss(p,b,mean,scale,key,burnin=4,credit=None,overshoot_weight=.25,modulator=None,
               aux_weight=1.,aux_backbone_grad=.15,reward_weight=1.,one_step_weight=1.,
               multi_step_weight=None,causal_horizon_weight=True,interval_s=.4,
               transition_objective='factorized',aux_regression='population_mae',prior_control_weight=0.,motion_recovery=False,
               rollout_exact_gradients=False):
    if transition_objective not in ('factorized','joint_st'):raise ValueError('Unknown transition objective')
    states,stats=posterior(p,b,mean,scale,key)
    xn=M.normalized(b['x'],b['mask'],mean,scale,jnp)
    prior_ids=jnp.concatenate([jnp.full_like(b['vid'][:1],-1),b['vid'][:-1]],0)
    prev_raw=jnp.concatenate([jnp.zeros_like(b['x'][:1]),b['x'][:-1]],0)
    continued=((b['vid'][..., :,None]==prior_ids[...,None,:]) & (b['vid'][..., :,None]>=0)).any(-1)
    prev=M.align_by_vid(prev_raw,prior_ids,b['vid'],b['mask'],jnp)
    prev_action=M.align_by_vid(b['previous'],prior_ids,b['vid'],b['mask'],jnp)
    absolute,ml,cl=M.decode(p,states,jnp)
    _,residual,_,_=predicted_frame(p,states,prev,b['mask'],mean,scale,interval_s,
                                  action=prev_action,training=True,motion_recovery=motion_recovery,motion_distance=prev[...,15],recorded_clock=prev[...,27]>0)
    xhat=jnp.where(continued[...,None],residual,absolute)
    aux_states=tuple(sg(v)+aux_backbone_grad*(v-sg(v)) for v in states)
    aux=M.auxiliary(p,aux_states,xn,jnp,mask=b['mask'],raw=b['x'],ctrl=b['ctrl'],modulator=modulator,lane=b['lane'])
    reward,done=M.rewards(p,states,jnp,mask=b['mask'])
    token_reward,survival=M.token_rewards(p,states,b['action'],jnp,raw=b['x'],mask=b['mask'],ctrl=b['ctrl'],lane=b['lane'],modulator=modulator,history=b.get('reward_history'),progress=b.get('progress'))
    sampling=b.get('sampling_weight',jnp.ones(b['mask'].shape[:2]))
    select=(jnp.arange(b['x'].shape[0])>=burnin)[:,None]*sampling
    m=b['mask']*select[...,None]
    measured=b['has']*m
    # Confidence weighting affects auxiliary supervision only, never R2 metrics,
    # conserved reward targets, survival, or population accounting.
    confidence=jnp.clip(1.2-b['x'][...,15]*100/150,.2,1.) if causal_horizon_weight else 1.
    valid=measured*confidence
    if credit is not None:
        w=1+credit[0]*(b['x'][...,15]<.45)+credit[1]*jnp.clip(b['x'][...,25],0,1.5)
        valid=valid*jnp.clip(w,1,4)
    icv=jnp.clip(b['x'][...,12]+b['x'][...,13],0,1)
    def weighted(error,weight):
        return jnp.sum(error*weight)/jnp.maximum(weight.sum(),1)
    recon=jnp.sum(huber(xhat-xn)*m[...,None])/jnp.maximum(m.sum()*M.F,1)
    masks=jnp.sum((bce(ml,b['mask'])+bce(cl,b['ctrl']))*select[...,None])/jnp.maximum(b['mask'].shape[-1]*sampling.sum(),1)
    reward_loss=jnp.sum(huber(reward-b['reward']/jnp.asarray(REWARD_SCALE))*select[...,None])/jnp.maximum(3*sampling.sum(),1)
    token_loss=jnp.sum(huber(token_reward-b['token_reward']/jnp.asarray(TOKEN_REWARD_SCALE))*measured[...,None])/jnp.maximum(3*measured.sum(),1)
    if 'event_reward0_w' in p:
        token_loss,event_metrics=event_reward_loss(p,states,b,measured,modulator)
    survival_loss=weighted(bce(survival,b['survival']),m)
    done_loss=jnp.sum(bce(done,b['done'])*select)/jnp.maximum(sampling.sum(),1)
    if aux_regression=='population_mae':
        # R2 evaluates the population MAE, whose optimum is a conditional median.
        # Tail replay, proximity credit and class balancing must not tilt this
        # regression target toward costly vehicles. Both vehicle roles remain.
        error=jnp.mean(jnp.abs(aux[...,:2]-b['y']/5),-1)
        reg=.5*(weighted(error,measured*icv)+weighted(error,measured*b['x'][...,14]))
    elif aux_regression=='legacy_huber':
        reg=jnp.sum(huber(aux[...,:2]-b['y']/5)*valid[...,None])/jnp.maximum(2*valid.sum(),1)
    else:raise ValueError('Unknown auxiliary regression contract')
    label=(jnp.max(b['y'],-1)>2).astype(jnp.float32)
    pos=weighted(bce(aux[...,2],label),valid*icv*label)
    neg=weighted(bce(aux[...,2],label),valid*icv*(1-label))
    mu,st,pm,ps=stats
    def kl(a,bs,c,d):
        return jnp.sum(jnp.log(d/bs)+(bs**2+(a-c)**2)/(2*d**2)-.5,-1)
    balanced=.8*kl(sg(mu),sg(st),pm,ps)+.2*kl(mu,st,sg(pm),sg(ps))
    kl_loss=weighted(jnp.maximum(balanced,.5),m)
    total=(recon+.2*masks+reward_weight*(reward_loss+token_loss+.1*done_loss)
           +.2*survival_loss+aux_weight*(1.5*reg+.75*(pos+neg))+.1*kl_loss)
    prior_x,target_x,om=one_step_predictions(p,states,b,mean,scale,interval_s,
                                           apply_presence=transition_objective=='joint_st',motion_recovery=motion_recovery)
    om=om*(jnp.arange(om.shape[0])>=burnin)[:,None,None]*sampling[:-1,...,None]
    denominator=jnp.maximum(om.sum()*M.F,1)
    if transition_objective=='factorized':
        # p(alive,x_next | history,action) = Bernoulli(alive) *
        # p(x_next | alive,history,action). All current entities retain the
        # survival BCE above. Departures have no physical x_next to regress.
        # This prevents continuous prediction errors from rewarding deletion,
        # and prevents true departures from pulling speed/flags toward padding.
        om=om*b['survival'][:-1]
    one=jnp.sum((prior_x-target_x)**2*om[...,None])/denominator
    multi_step_weight=overshoot_weight if multi_step_weight is None else multi_step_weight
    five=jnp.asarray(0.)
    five_survival=jnp.asarray(0.)
    if multi_step_weight:
        for start in (burnin,burnin+5,burnin+10):
            if transition_objective=='factorized':
                rollout=fixed_cohort_rollout(p,states,b,mean,scale,start,5,interval_s,True,True,motion_recovery,
                                            exact_projection_gradients=rollout_exact_gradients)
                pred,target,valid5,_,cohort=rollout[-1]
                valid5=valid5*sampling[start,...,None];cohort=cohort*sampling[start,...,None]
                five+=jnp.sum((pred-target)**2*valid5[...,None])/jnp.maximum(cohort.sum()*M.F,1)
                five_survival+=sum(jnp.sum(row[3]*cohort)/jnp.maximum(cohort.sum(),1) for row in rollout)/5
            else:
                pred,target,valid5=fixed_cohort_rollout(p,states,b,mean,scale,start,5,interval_s,True,motion_recovery=motion_recovery,
                                                     exact_projection_gradients=rollout_exact_gradients)[-1]
                valid5=valid5*sampling[start,...,None]
                five+=jnp.sum((pred-target)**2*valid5[...,None])/jnp.maximum(valid5.sum()*M.F,1)
        five=five/3
        five_survival=five_survival/3
    control=jnp.asarray(0.);control_metrics={}
    if prior_control_weight:
        control,control_metrics=prior_control_loss(p,states,b,select,jax.random.fold_in(key,4931))
    total+=one_step_weight*one+multi_step_weight*(five+.2*five_survival)+prior_control_weight*control
    return total,dict(loss=total,recon=recon,reward=reward_loss,token_reward=token_loss,
        survival=survival_loss,aux_reg=reg,aux_class=(pos+neg)/2,kl=kl_loss,
        one_step=one,five_step=five,five_step_survival=five_survival,overshoot=one+five,
        prior_control=control,**control_metrics)


def outcome_readout(name):
    """Outcome heads adapt at their own rate; dynamics retain their slow rate."""
    return name in (M.LANE_GEOMETRY_KEY,M.KINEMATIC_KEY,M.CUMULATIVE_MOTION_KEY,M.RECORDED_CLOCK_KEY,M.NONCOOPERATIVE_KEY,M.PATH_PROGRESS_KEY,M.EXIT_SUPPORT_KEY) or name.startswith(('aux','event_reward','token_reward','reward','done','causal_'))


def model_updater(mean,scale,lr=3e-4,credit=(.5,.8),overshoot_weight=.25,modulator=None,
                  backbone_lr_scale=1.,outcome_lr_scale=1.,**loss_options):
    # Scale Adam's actual updates, not its input gradients (Adam would cancel
    # a constant gradient multiplier). Keep moments across curriculum stages.
    optimizer=optax.chain(optax.clip_by_global_norm(10),optax.adam(lr))
    @jax.jit
    def update(p,opt,b,key):
        (_,metrics),g=jax.value_and_grad(model_loss,has_aux=True)(p,b,mean,scale,key,
            credit=jnp.asarray(credit),overshoot_weight=overshoot_weight,modulator=modulator,**loss_options)
        changes,opt=optimizer.update(g,opt,p)
        changes={k:v*(outcome_lr_scale if outcome_readout(k) else backbone_lr_scale) for k,v in changes.items()}
        changes={k:jnp.zeros_like(v) if k in ('causal_mean','causal_scale') else v for k,v in changes.items()}
        return optax.apply_updates(p,changes),opt,metrics
    return optimizer,update


def auc(score,label):
    from scipy.stats import rankdata
    score=np.asarray(score);label=np.asarray(label,bool);n=int(label.sum());m=len(label)-n
    return float((rankdata(score)[label].sum()-n*(n+1)/2)/(n*m)) if n*m else float('nan')


def evaluator(mean,scale,modulator=None,interval_s=.4,diagnostics=False):
    @jax.jit
    def evaluate(p,b,key):
        states,_=posterior(p,b,mean,scale,key)
        xn=M.normalized(b['x'],b['mask'],mean,scale,jnp)
        aux=M.auxiliary(p,states,xn,jnp,mask=b['mask'],raw=b['x'],ctrl=b['ctrl'],modulator=modulator,lane=b['lane'])
        start=7;forecasts=fixed_cohort_rollout(p,states,b,mean,scale,start,20,interval_s);outcomes=[];features=[]
        for k in (1,5,20):
            pred,target,mask=forecasts[k-1]
            denom=jnp.maximum(mask.sum()*M.F,1)
            error=jnp.sum((pred-target)**2*mask[...,None])/denom
            persistence=jnp.sum((xn[start]-target)**2*mask[...,None])/denom
            zero=jnp.sum(target**2*mask[...,None])/denom
            outcomes.append(jnp.stack([error,persistence,zero]))
            features.append(jnp.stack([jnp.sum((pred-target)**2*mask[...,None],axis=(0,1)),
                jnp.sum((xn[start]-target)**2*mask[...,None],axis=(0,1))],-1)/jnp.maximum(mask.sum(),1))
        if diagnostics:
            token,survival=M.token_rewards(p,states,b['action'],jnp,raw=b['x'],mask=b['mask'],ctrl=b['ctrl'],lane=b['lane'],modulator=modulator,history=b.get('reward_history'),progress=b.get('progress'))
            valid=b['has']*(jnp.arange(b['x'].shape[0])>=4)[:,None,None]
            target=b['token_reward']/jnp.asarray(TOKEN_REWARD_SCALE)
            denominator=jnp.maximum(3*valid.sum(),1)
            icv=jnp.clip(b['x'][...,12]+b['x'][...,13],0,1)
            roles=jnp.stack([icv,icv,b['x'][...,14]],-1)*valid[...,None]
            role_error=jnp.stack([roles.sum((0,1,2)),(((token-target)**2)*roles).sum((0,1,2)),(target**2*roles).sum((0,1,2))])
            population=b['mask']*(jnp.arange(b['x'].shape[0])>=4)[:,None,None]
            alive=b['survival'];hard=(survival>=0).astype(population.dtype)
            pred,truth,whole=one_step_predictions(p,states,b,mean,scale,interval_s,False)
            whole=whole*(jnp.arange(whole.shape[0])>=4)[:,None,None]
            return aux,jnp.stack(outcomes),dict(features=jnp.stack(features),reward=jnp.stack([
                jnp.sum((token-target)**2*valid[...,None])/denominator,jnp.sum(target**2*valid[...,None])/denominator]),
                reward_roles=role_error,population=jnp.stack([population.sum(),(population*alive).sum(),(population*(1-alive)).sum(),
                    (population*alive*(1-hard)).sum(),(population*(1-alive)*hard).sum(),
                    (population*bce(survival,alive)).sum(),whole.sum(),jnp.sum((pred-truth)**2*whole[...,None])/M.F]))
        return aux,jnp.stack(outcomes)
    return evaluate


def cache_builder(mean,scale,modulator=None):
    @jax.jit
    def build(p,b,key):
        states,_=posterior(p,b,mean,scale,key);i=16
        phi=G.potential(b['x'][i],b['mask'][i],b['ctrl'][i],jnp,modulator,lane=b['lane'][i],lane_geometry=M.uses_lane_geometry(p))
        returns=b['token_returns'][i].at[...,0].add(-phi)
        result=dict(h=states[0][i],z=states[1][i],raw=b['x'][i],
            x=M.normalized(b['x'][i],b['mask'][i],mean,scale,jnp),mask=b['mask'][i],
            ctrl=b['ctrl'][i],lane=b['lane'][i],has=b['has'][i],
            returns=returns/jnp.asarray(TOKEN_REWARD_SCALE))
        if 'causal_mean' in p:result['reward_history']=b['reward_history'][i]
        if 'arrival_state' in b:result['arrival_state']=b['arrival_state'][i]
        if M.uses_path_progress(p):result['progress']=b['progress'][i]
        return result
    return build


def action_for_model(raw_action):
    gate=jnp.where(raw_action[...,2]>.5,1.,jnp.where(raw_action[...,2]<-.5,-1.,0.))
    return raw_action.at[...,2].set(raw_action[...,2]+sg(gate-raw_action[...,2]))


def teacher_prior_kl(mu,sigma,active_dims,reference_std):
    """KL to an explicit zero-residual reference, in pre-tanh coordinates."""
    reference=jnp.asarray(reference_std)
    return jnp.sum((jnp.log(reference/sigma)+(sigma**2+mu**2)/(2*reference**2)-.5)*active_dims,-1)


def actor_critic_updaters(model,horizon=20,lr=1.5e-4,teacher_weight=.01,tail_weight=1.5,
                         hdv_weight=1.2,teacher_bias=.5,*,mean,scale,interval_s=1.,modulator=None,anchor_weight=.02,gate_enabled=True,arrival=None,
                         teacher_reference_std=(1.,1.,1.)):
    from src.wmrl import history_policy as HP
    reference=np.asarray(teacher_reference_std)
    if reference.shape!=(3,) or not np.isfinite(reference).all() or np.any(reference<=0):
        raise ValueError('Three positive finite teacher reference deviations required')
    active_dims=jnp.array([1.,1.,float(gate_enabled)])
    gamma=.99**interval_s
    optimizer=optax.chain(optax.clip_by_global_norm(8),optax.adam(lr))
    model=jax.tree.map(sg,model)
    exact=M.uses_lane_geometry(model)
    arrival=jax.tree.map(sg,arrival) if arrival is not None else None
    def normalized_history(history):
        return HP.normalize(model,history,jnp) if 'causal_mean' in model else None
    def values(v,state,raw,mask,ctrl,lane,history=None):
        if not M.same_graph_schema(v,model):raise ValueError('Critic and world-model graph schemas differ')
        return M.critic_per_token(v,state,raw,mask,ctrl,jnp,modulator,lane,normalized_history(history))
    @jax.jit
    def warmup(v,opt,b):
        def loss(v):
            error=huber(values(v,(b['h'],b['z']),b['raw'],b['mask'],b['ctrl'],b['lane'],b.get('reward_history'))-b['returns'])
            return jnp.sum(error*b['has'][...,None])/jnp.maximum(3*b['has'].sum(),1)
        loss_value,g=jax.value_and_grad(loss)(v)
        changes,opt=optimizer.update(g,opt,v)
        return optax.apply_updates(v,changes),opt,loss_value

    def imagine(a,b,key):
        M.validate_motion_horizon(model,horizon)
        if not M.same_graph_schema(a,model):raise ValueError('Actor and world-model graph schemas differ')
        def step(carry,k):
            state,raw,x,mask,ctrl,history,lane,arrival_state,motion_distance,recorded_clock,progress=carry
            ka,kz,ks=jax.random.split(k,3);kbirth=jax.random.fold_in(k,1927)
            cond=G.conditioning(raw,mask,ctrl,jnp,modulator,lane,lane_geometry=exact)
            mu,sigma=M.actor_dist(a,state,x,ctrl,jnp,raw=raw,mask=mask,cond=cond,history=normalized_history(history))
            pre=mu+sigma*jax.random.normal(ka,mu.shape)
            actions=action_for_model(jnp.tanh(pre)*ctrl[...,None]*active_dims)
            h,zm,zs=M.prior(model,state,actions,jnp,raw=raw,mask=mask,ctrl=ctrl,lane=lane,progress=progress)
            future=(h,zm+zs*jax.random.normal(kz,zm.shape))
            next_raw,next_x,_,next_cl,next_motion_distance=predicted_frame(model,future,raw,mask,mean,scale,interval_s,action=actions,
                motion_distance=motion_distance,return_motion_distance=True,recorded_clock=recorded_clock)
            tok,alive=M.token_rewards(model,state,actions,jnp,raw=raw,mask=mask,ctrl=ctrl,lane=lane,modulator=modulator,history=history,progress=progress)
            # Sample binary presence, never multiply physical distance/speed by
            # survival probability. Stop this categorical path so actor gradients
            # cannot erase vehicles to escape tail costs. Returns use the same
            # sampled terminal event once (not probability squared).
            alive=sg((jax.random.uniform(ks,mask.shape)<jax.nn.sigmoid(alive)).astype(mask.dtype))
            next_mask=sg(mask*alive)
            next_motion_distance=next_motion_distance*next_mask
            next_recorded_clock=recorded_clock&(next_mask>0)
            # The gate is a shielded request; the supervised control head predicts acceptance.
            next_ctrl=predicted_control(next_raw,next_mask,next_cl)
            survivors=next_mask
            future=tuple(v*next_mask[...,None] for v in future)
            next_raw=next_raw*next_mask[...,None]
            next_progress=PP.advance(progress,next_raw,next_mask,interval_s,jnp) if M.uses_path_progress(model) else progress
            next_lane=lane;next_arrival_state=arrival_state;overflow=jnp.zeros(mask.shape[0])
            if arrival is not None:
                from src.wmrl import arrivals as A,population_rollout as P
                source=A.inputs(raw,mask,ctrl,arrival_state,jnp)
                future,next_history,born=P.insert(model,arrival,future,next_raw,next_mask,next_ctrl,lane,
                    history,arrival_state,source,kbirth,mean,scale,interval_s)
                next_raw=born['raw'];next_mask=born['mask'];next_ctrl=born['ctrl'];next_lane=born['lane']
                next_motion_distance=jnp.where(born['birth'],sg(next_raw[...,15]),next_motion_distance)
                next_recorded_clock=next_recorded_clock&~born['birth']
                if M.uses_path_progress(model):
                    next_progress=jnp.where(born['birth'][...,None],sg(PP.initialize(next_raw,next_mask,jnp)),next_progress)
                next_arrival_state=born['rate_state'];overflow=born['overflow']
            else:
                next_history=CF.advance(history,next_raw,next_mask,next_ctrl,interval_s,jnp) if 'causal_mean' in model else history
            next_x=M.normalized(next_raw,next_mask,mean,scale,jnp)
            phi=G.potential(raw,mask,ctrl,jnp,modulator,lane=lane,lane_geometry=exact)
            next_phi=G.potential(next_raw,next_mask,next_ctrl,jnp,modulator,lane=next_lane,lane_geometry=exact)
            physical=tok*jnp.asarray(TOKEN_REWARD_SCALE)*mask[...,None]
            physical=physical.at[...,1:].set(jnp.maximum(physical[...,1:],0))
            physical=physical.at[...,0].add(gamma*next_phi*(survivors if arrival is not None else 1)-phi)
            reward=physical/jnp.asarray(TOKEN_REWARD_SCALE)
            aux=M.auxiliary(model,future,next_x,jnp,mask=next_mask if arrival is not None else mask,raw=next_raw,
                            ctrl=next_ctrl if arrival is not None else ctrl,modulator=modulator,lane=next_lane)
            # Explicit outcome regularizer, kept distinct from conserved paired reward.
            loss_delta=aux[...,:2]*5
            regret=jax.nn.softplus(jnp.max(loss_delta,-1)-1.3)+.8*jax.nn.sigmoid(aux[...,2])
            bonus=(-.08*loss_delta[...,0]-.12*regret)*(survivors if arrival is not None else mask)
            normal_logp=-.5*((pre-mu)/sigma)**2-jnp.log(sigma)-.5*jnp.log(2*jnp.pi)
            logp=((normal_logp-jnp.log(jnp.maximum(1-jnp.tanh(pre)**2,1e-6)))*active_dims).sum(-1)
            entropy=-logp
            kl=teacher_prior_kl(mu,sigma,active_dims,teacher_reference_std)
            return (future,next_raw,next_x,next_mask,next_ctrl,next_history,next_lane,next_arrival_state,next_motion_distance,next_recorded_clock,next_progress),(state,future,raw,next_raw,mask,next_mask,
                ctrl,next_ctrl,reward,gamma*survivors,entropy,kl,bonus,lane,next_lane,overflow,history,next_history)
        return jax.lax.scan(jax.checkpoint(step),((b['h'],b['z']),b['raw'],b['x'],b['mask'],b['ctrl'],
                            b['reward_history'] if 'causal_mean' in model else jnp.zeros(b['mask'].shape+(CF.HISTORY_DIM,)),b['lane'],
                            b['arrival_state'] if arrival is not None else jnp.zeros((b['mask'].shape[0],24)),b['raw'][...,15],sg(b['raw'][...,27]>0),
                            b['progress'] if M.uses_path_progress(model) else jnp.zeros(b['mask'].shape+(PP.DIM,))),
                            jax.random.split(key,horizon))[1]

    def actor_loss(a,target,b,key,duals):
        trajectory=imagine(a,b,key)
        states,future,raw,nraw,mask,nmask,ctrl,nctrl,r,d,entropy,kl,bonus,lane,nlane,overflow,history,nhistory=trajectory
        nv=values(target,future,nraw,nmask,nctrl,nlane,nhistory)
        ret=lambda_returns(r,d,nv,nv[-1])
        physical=ret*jnp.asarray(TOKEN_REWARD_SCALE)
        icv=b['mask']*jnp.clip(b['raw'][...,12]+b['raw'][...,13],0,1)
        hdv=b['mask']*jnp.clip(b['raw'][...,14],0,1)
        if arrival is not None:
            icv=mask*jnp.clip(raw[...,12]+raw[...,13],0,1);hdv=mask*jnp.clip(raw[...,14],0,1)
        # Conflict-cluster cooperative value, not a joint log-probability sum.
        coop,_,_,_,_=G.relations(raw,mask,ctrl,jnp,lane,lane_geometry=exact)
        neighbor=(coop @ physical[...,0,None])[...,0]/jnp.maximum(coop.sum(-1),1)
        local=physical[...,0]+.5*neighbor+bonus
        coop_obj=(local*icv).sum(-1)/jnp.maximum(icv.sum(-1),1)
        tail=jnp.maximum(physical[...,1],0)*icv
        tail_obj=.5*(tail.sum(-1)/jnp.maximum(icv.sum(-1),1)+jnp.max(tail,-1))
        hdv_obj=(jnp.maximum(physical[...,2],0)*hdv).sum(-1)/jnp.maximum(hdv.sum(-1),1)
        reg=((teacher_weight*kl-.003*entropy)*ctrl).sum(-1)/jnp.maximum(ctrl.sum(-1),1)
        anchor_loss=jnp.asarray(0.)
        if anchor_weight and 'anchor_weight' in b:
            amu,asd=M.actor_dist(a,(b['anchor_h'],b['anchor_z']),b['anchor_x'],b['anchor_ctrl'],jnp,
                raw=b['anchor_raw'],mask=b['anchor_mask'],modulator=modulator,lane=b['anchor_lane'],
                history=normalized_history(b.get('anchor_reward_history')))
            reference=jnp.arctanh(jnp.clip(b['anchor_action'],-.98,.98))
            # KL(N(actor) || N(verified action,.25^2)); tanh is bijective.
            akl=jnp.sum((jnp.log(.25/asd)+(asd**2+(amu-reference)**2)/(.125)-.5)*active_dims,-1)
            anchor_loss=jnp.sum(akl*b['anchor_weight'])/jnp.maximum(b['anchor_weight'].sum(),1)
        loss=jnp.mean(-coop_obj+duals[0]*tail_obj+duals[1]*hdv_obj+reg)+anchor_weight*anchor_loss
        # Diagnostics use the same controlled population as the regularizer.
        # Padding/HDV dummy sigma=1e-4 is not real policy exploration.
        controlled_count=jnp.maximum(ctrl.sum(),1)
        return loss,(trajectory,ret,jnp.sum(kl*ctrl)/controlled_count,jnp.sum(entropy*ctrl)/controlled_count,
                     jnp.mean(tail_obj),jnp.mean(hdv_obj),anchor_loss)

    @jax.jit
    def update(a,ao,v,vo,target,b,key,duals):
        (aloss,(trajectory,ret,kl,entropy,tail,hdv,anchor)),ag=jax.value_and_grad(actor_loss,has_aux=True)(a,target,b,key,duals)
        states,_,raw,_,mask,_,ctrl,_,_,_,_,_,_,lane,_,overflow,history,_=jax.tree.map(sg,trajectory)
        ret=sg(ret)
        def loss(v):
            imagined=huber(values(v,states,raw,mask,ctrl,lane,history)-ret)
            anchored=huber(values(v,(b['h'],b['z']),b['raw'],b['mask'],b['ctrl'],b['lane'],b.get('reward_history'))-b['returns'])
            return (jnp.sum(imagined*mask[...,None])/jnp.maximum(3*mask.sum(),1)
                    +jnp.sum(anchored*b['has'][...,None])/jnp.maximum(3*b['has'].sum(),1))
        vloss,vg=jax.value_and_grad(loss)(v)
        au,ao=optimizer.update(ag,ao,a);vu,vo=optimizer.update(vg,vo,v)
        a=optax.apply_updates(a,au);v=optax.apply_updates(v,vu)
        target=jax.tree.map(lambda t,x:.98*t+.02*x,target,v)
        return a,ao,v,vo,target,dict(actor=aloss,value=vloss,teacher_kl=kl,entropy=entropy,
            imagined_tail=tail,imagined_hdv=hdv,fork_anchor_kl=anchor,actor_grad_norm=optax.global_norm(ag),
            critic_grad_norm=optax.global_norm(vg),imagined_arrival_overflow=jnp.sum(overflow))
    update.actor_loss=actor_loss
    update.imagine=lambda a,b,key:imagine(a,b,key)[:16 if arrival is not None else 13]
    update.imagine_with_history=imagine
    return optimizer,warmup,update
