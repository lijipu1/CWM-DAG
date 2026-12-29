"""Batched RSSM candidate evaluation, separate from certification and LLM IO.

Call ``official_rollout`` within a ninjax pure context using frozen Dreamer
parameters. ``CounterfactualPassbyScorer`` accepts that jitted function and a
current posterior; it never loads offline native results or certifies actions.
The slow value is unnormalized with the checkpoint's value normalization stats.
"""
from __future__ import annotations
import numpy as np


def lambda_scores(reward, value, continuation, *, discount=.99, lambda_=.95,
                  tail_weight=.1, tail_threshold=2.):
    reward,value,continuation=map(np.asarray,(reward,value,continuation))
    if reward.ndim!=2 or value.shape!=reward.shape or continuation.shape!=reward.shape:
        raise ValueError('Expected aligned [K,H] reward, next-state value, continuation')
    if not 1<=reward.shape[0]<=5 or reward.shape[1]<1: raise ValueError('Invalid K or H')
    if not all(np.isfinite(x).all() for x in (reward,value,continuation)): raise ValueError('Nonfinite rollout')
    if np.any((continuation<0)|(continuation>1)) or not 0<=discount<=1 or not 0<=lambda_<=1:
        raise ValueError('Invalid discount/continuation')
    if not np.isfinite(tail_weight) or tail_weight<0 or not np.isfinite(tail_threshold) or tail_threshold<0:
        raise ValueError('Invalid tail penalty')
    ret=value[:,-1].copy()
    # Reward-tail risk is a proxy, not a prediction of measured single-car tails.
    reward=reward-tail_weight*np.maximum(-reward-tail_threshold,0.)**2
    for t in range(reward.shape[1]-1,-1,-1):
        ret=reward[:,t]+discount*continuation[:,t]*((1-lambda_)*value[:,t]+lambda_*ret)
    return ret


def official_rollout(agent, posterior, actions):
    """Single-candidate official RSSM rollout inside one ninjax context.

    The caller vmaps this batch-one computation with an identical PRNG key.
    Latent noise is thus shared even between nonadjacent candidate slots.
    """
    if actions['residual'].shape[0] != 1:
        raise ValueError('CRN rollout requires one observed posterior and candidate')
    h=actions['residual'].shape[1]
    _,features,_=agent.dyn.imagine(posterior,actions,h,training=False)
    inp=agent.feat2tensor(features)
    reward=agent.rew(inp,2).pred()
    offset,scale=agent.valnorm.stats()
    value=agent.slowval(inp,2).pred()*scale+offset
    continuation=agent.con(inp,2).prob(1)
    return reward,value,continuation


def encode_proposals(priority, timing_s, control, *, horizon=8, rush_s=.8, yield_s=2.4):
    priority=np.asarray(priority,np.float32); timing=np.asarray(timing_s,np.float32)
    control=np.asarray(control,bool)
    if priority.ndim!=2 or timing.shape!=priority.shape or control.shape!=priority.shape[1:]:
        raise ValueError('Expected [K,N] proposals and [N] controllable mask')
    if not 1<=len(priority)<=5 or not 1<=horizon<=64 or rush_s<=0 or yield_s<=0:
        raise ValueError('Invalid candidate count, horizon or action scale')
    if not np.isfinite(priority).all() or not np.isfinite(timing).all(): raise ValueError('Nonfinite action')
    if np.any(np.abs(priority)>1) or np.any(timing < -rush_s) or np.any(timing > yield_s):
        raise ValueError('Action outside trained semantics')
    if np.any(priority[:,~control]) or np.any(timing[:,~control]): raise ValueError('Uncontrollable/HDV action')
    residual=np.stack((priority,np.where(timing<0,timing/rush_s,timing/yield_s)),axis=-1)
    return dict(residual=np.repeat(residual[:,None],horizon,axis=1),
                gate=np.zeros((len(priority),horizon,len(control)),np.int32))


class CounterfactualPassbyScorer:
    def __init__(self, rollout, *, horizon=8, discount=.99, lambda_=.95, tail_weight=.1):
        self.rollout=rollout; self.horizon=horizon
        self.options=dict(discount=discount,lambda_=lambda_,tail_weight=tail_weight)

    def score(self, posterior, priority, timing_s, control, *, seed=0):
        actions=encode_proposals(priority,timing_s,control,horizon=self.horizon)
        if not posterior or any(np.asarray(x).shape[0]!=1 for x in posterior.values()):
            raise ValueError('Supply one current observed posterior, not a replay batch')
        # The adapter owns parameters and PRNG; a fixed seed repeats a ranking.
        reward,value,continuation=self.rollout(posterior,actions,seed)
        return lambda_scores(reward,value,continuation,**self.options)


def bilateral_exploration(edges, control, *, seed=0, rush_s=.7, yield_s=1.):
    """Coherent pair exploration on a matching; never independently fight an edge.

    Returns one legal request in physical seconds. The normal CGC projection is
    still required before execution. No training loss or replay contract changes.
    """
    control=np.asarray(control,bool); priority=np.zeros(len(control),np.float32); timing=priority.copy()
    if not 0<=rush_s<=.8 or not 0<=yield_s<=2.4: raise ValueError('Invalid exploration bounds')
    rng=np.random.default_rng(seed); used=set()
    for u,v in edges:
        if u==v or not (0<=u<len(control) and 0<=v<len(control)): raise ValueError('Invalid edge')
        if not control[u] or not control[v]: raise ValueError('HDV/padding edge')
        if u in used or v in used: continue
        if rng.random()<.5: u,v=v,u
        fraction=rng.uniform(.1,1.)
        priority[u],priority[v]=fraction,-fraction
        timing[u],timing[v]=-rush_s*fraction,yield_s*fraction
        used.update((u,v))
    return priority,timing


def make_official_scorer(agent, parameters, **options):
    """Bind a frozen ninjax parameter tree. Warm up before attaching to control.

    ``agent`` is the TrafficAgent core, not the distributed policy wrapper.
    Parameter ownership stays with the caller; this function never trains it.
    """
    import jax
    import ninjax as nj
    pure=nj.pure(lambda p,a:official_rollout(agent,p,a))
    @jax.jit
    def compiled(weights, posterior, actions, key):
        result=jax.vmap(lambda res, gt: pure(weights, posterior,
            {'residual':res[None], 'gate':gt[None]}, seed=key, create=False)[1],
            in_axes=(0,0))(actions['residual'], actions['gate'])
        return jax.tree.map(lambda x:x[:,0],result)
    def rollout(posterior,actions,seed):
        return compiled(parameters,posterior,actions,jax.random.PRNGKey(seed))
    return CounterfactualPassbyScorer(rollout,**options)


def bind_counterfactual_ranker(controller, scorer, snapshot_provider, *, seed=0, max_age_s=0., clip_timing=False, joint_beta=None, seconds_weight=None):
    """Bind the current online posterior and the persistent controllable slots.

    snapshot_provider() must return time, posterior, vehicle_ids, and control.
    A stale posterior or absent controllable participant rejects the proposal.
    IDs are used only to map observed vehicles to existing policy slots.
    """
    def rank(candidates, *, now):
        snapshot=snapshot_provider()
        if not -1e-6 <= now-float(snapshot['time']) <= max_age_s+1e-6: raise ValueError('Stale counterfactual posterior')
        ids=list(snapshot['vehicle_ids']);control=np.asarray(snapshot['control'],bool)
        if len(ids)!=len(control): raise ValueError('Mismatched policy slots')
        live=[v for v in ids if v is not None]
        if len(live)!=len(set(live)): raise ValueError('Duplicate live slot identity')
        slots={v:i for i,v in enumerate(ids) if v is not None}
        priority=np.zeros((len(candidates),len(ids)),np.float32);timing=priority.copy()
        participants={v for candidate in candidates for edge in candidate['edges'] for v in edge}
        if any(v not in slots or not control[slots[v]] for v in participants):
            raise ValueError('Uncontrollable candidate participant')
        for k,candidate in enumerate(candidates):
            residual=plan_residual(ids,control,
                {identity:r[0] for identity,r in candidate['result'].items()},candidate['edges'])
            priority[k]=residual[:,0]
            timing[k]=np.where(residual[:,1]<0,residual[:,1]*.8,residual[:,1]*2.4)
        scores = scorer.score(snapshot['posterior'],priority,timing,control,seed=seed)
        if seconds_weight is not None:
            return -seconds_joint_cost([c['score'] for c in candidates], scores, weight=seconds_weight)
        if joint_beta is not None:
            physical = np.asarray([c['score'] for c in candidates], float)
            scores = -standardize(physical) + joint_beta * standardize(scores)
        return scores
    controller.counterfactual_ranker=rank
    return rank


def active_plans(controller):
    """Current plans, or the saved preceding tick while CGC rebuilds its plans."""
    return (getattr(controller,'plans',None) or getattr(controller,'_last_plans',None)
            or getattr(controller,'last_plans',None) or {})


def plan_residual(vehicle_ids, control, plans, edges):
    """Shared slot/action contract for collection, posterior and imagination."""
    residual=np.zeros((len(vehicle_ids),2),np.float32)
    for s,(vid,allowed) in enumerate(zip(vehicle_ids,control)):
        if vid is None or not allowed: continue
        signs=[1. if u==vid else -1. for u,v in edges if u==vid or v==vid]
        residual[s,0]=np.clip(np.mean(signs) if signs else 0.,-1.,1.)
        plan=plans.get(vid)
        if plan is not None:
            timing=np.clip(float(plan.entry_time)-float(plan.free_flow_entry_time),-.8,2.4)
            residual[s,1]=timing/(.8 if timing<0 else 2.4)
    return residual


def seconds_joint_cost(physical, imagined, *, weight=.5):
    """Incumbent-relative physical objective plus bounded return in seconds."""
    physical, imagined = np.asarray(physical, float), np.asarray(imagined, float)
    if physical.ndim != 1 or imagined.shape != physical.shape or not 1 <= len(physical) <= 5:
        raise ValueError('Expected aligned candidate scores')
    if not np.isfinite(physical).all() or not np.isfinite(imagined).all() or not np.isfinite(weight) or weight < 0:
        raise ValueError('Invalid fusion input')
    return physical-physical[0] + weight*np.clip(-(imagined-imagined[0])/.02, -3., 3.)


def standardize(values):
    values = np.asarray(values, float)
    if not np.isfinite(values).all(): raise ValueError('Nonfinite score')
    return (values-values.mean()) / max(float(values.std()), 1e-8)


class LiveDreamerRanker:
    """Frozen production RSSM with the previous realized CP-DAG action.

    Reuse one instance across episodes. Observation and five-slot imagined batch
    shapes remain fixed, so each compiled function is reused across scenarios.
    """
    CHECKPOINT_SHA256 = 'a5c73c76095ff884fce8d294119d50a8c18f98a3839fcfb929f62176b3ce82ee'

    def __init__(self, checkpoint, root, *, platform="cpu", expected_sha256=None):
        import hashlib
        import pickle
        from pathlib import Path
        from src.wmrl.dreamer_joint import TrafficAgent, configuration, spaces
        import jax
        import jax.numpy as jnp
        import ninjax as nj
        import embodied.jax.nets as nn
        root = Path(root)
        jax.config.update('jax_compilation_cache_dir', str(root/'.runtime_tmp/jax_cache'))
        nn.COMPUTE_DTYPE = jnp.float32
        payload = Path(checkpoint).read_bytes()
        self.checkpoint_sha256 = hashlib.sha256(payload).hexdigest()
        if self.checkpoint_sha256 != (expected_sha256 or self.CHECKPOINT_SHA256): raise ValueError('Unverified production checkpoint')
        if platform == 'cuda' and jax.default_backend() != 'gpu': raise RuntimeError('CUDA required')
        state = pickle.loads(payload)
        config = configuration(root/'.runtime_tmp/live_dreamer', platform=platform, gate_enabled=False,
                               evaluation_action='mean_stress')
        agent = object.__new__(TrafficAgent); agent.__init__(*spaces(), config)
        parameters = jax.tree.map(jnp.asarray, state['params'])
        self.agent = agent
        def observe(carry, obs, prev_residual):
            enc, dyn = carry
            enc, _, token = agent.enc(enc, obs, obs['is_first'], False, True)
            actions = dict(residual=prev_residual,gate=jnp.zeros((1,96),jnp.int32))
            dyn, _, _ = agent.dyn.observe(dyn,token,actions,obs['is_first'],False,True)
            return enc, dyn
        pure = nj.pure(observe)
        self._observe = jax.jit(lambda carry,obs,prev:pure(parameters,carry,obs,prev,seed=17,create=False)[1])
        base = make_official_scorer(agent, parameters, horizon=8)
        # Pad to five candidates so varying admissible counts do not recompile.
        class FixedBatch:
            def score(self, posterior, priority, timing, control, seed=0):
                n = len(priority)
                p = np.concatenate([priority,np.repeat(priority[:1],5-n,axis=0)])
                t = np.concatenate([timing,np.repeat(timing[:1],5-n,axis=0)])
                return base.score(posterior,p,t,control,seed=seed)[:n]
        self.scorer = FixedBatch()
        self.reset()

    def reset(self):
        from src.wmrl.dreamer_traffic import TrafficPolicy
        self.policy = TrafficPolicy(None, zero=True, observer_step=self._observer_step)
        self.identities = {}; self.snapshot = None; self.last_time = -float('inf')
        self.current_control = set()
        self.prev_residual = np.zeros((96,2), np.float32)

    def _observer_step(self, carry, obs):
        import jax
        if carry is None: carry = (self.agent.enc.initial(1),self.agent.dyn.initial(1))
        import jax.numpy as jnp
        result = self._observe(carry,{k:v[None] for k,v in obs.items()},
                               jnp.asarray(self.prev_residual[None],jnp.float32))
        jax.block_until_ready(result)
        return result

    def attach(self, controller):
        self.reset()
        controller.live_dreamer_ranker = self
        bind_counterfactual_ranker(controller,self.scorer,self._snapshot,
                                   seed=17,max_age_s=.4,clip_timing=True,
                                   seconds_weight=controller.gap_config.wm_seconds_weight)

    def _snapshot(self):
        if self.snapshot is None: raise ValueError('No observed posterior')
        # A newly spawned or handed-back vehicle between ticks is a mismatch.
        observed = {v for v,c in zip(self.snapshot['vehicle_ids'],self.snapshot['control']) if c}
        if observed != self.current_control: raise ValueError('Controllable slots changed between posterior ticks')
        return self.snapshot

    def observe(self, controller, vehicles, now, api):
        from src.wmrl.obs import build_tokens
        from src.wmrl.arrivals import physical_lanes
        self.policy.costs.observe(api,now)
        self.current_control = {k for k,v in vehicles.items() if v.vehicle_type == 'ICV' and k in controller.managed_ids}
        if now-self.last_time < .4-1e-6: return
        x,mask,ids,_ = build_tokens(controller,vehicles,now)
        control = np.zeros(len(mask),bool)
        vid = np.full(len(mask),-1,np.int32); lane = vid.copy(); names = physical_lanes()
        for i,k in enumerate(ids):
            vid[i] = self.identities.setdefault(k,len(self.identities))
            lane[i] = names.index(vehicles[k].connection.from_lane)
            control[i] = k in self.current_control
        self.policy.mean(x,mask,None,None,controllable=control,vid=vid,lane=lane)
        inverse = {v:k for k,v in self.identities.items()}
        self.snapshot = dict(time=now,posterior=self.policy.carry[1],
            vehicle_ids=[inverse.get(int(k)) for k in self.policy.observations.slots],
            control=self.policy.rows[-1]['control'].astype(bool))
        self.prev_residual=plan_residual(self.snapshot['vehicle_ids'], self.snapshot['control'],
            active_plans(controller), controller.reciprocal_pairs)
        self.last_time = now
        controller.reciprocal_stats['wm_observation_ticks'] += 1
