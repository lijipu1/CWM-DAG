"""Fresh on-policy timing credit from a separately completed same-demand neutral CGC rollout."""
from pathlib import Path
import hashlib
import json

import numpy as np

from src.wmrl.dreamer_traffic import REWARD_FACTOR, replay_execution_signature
from src.wmrl.policy_streams import FRESH, valid_training_record

FEATURE = 'paired_timing_feature'
ACTION = 'paired_timing_action'
CONTROL = 'paired_timing_control'
SCORE = 'paired_timing_logp'
ADVANTAGE = 'paired_timing_advantage'
PRESENT = 'paired_timing_present'
FIELDS = (FEATURE, ACTION, CONTROL, SCORE, ADVANTAGE, PRESENT)
ACTIVE_UPDATES = 32


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def paired_returns(actor, neutral, discount):
    """At action t, use the next reward and both natural tails on the common simulator clock."""
    aa, zz = (np.asarray(x, np.float64) for x in (actor, neutral))
    if not 0 < discount < 1 or any(x.ndim != 1 or len(x) < 2 or x[0] != 0 or not np.isfinite(x).all() for x in (aa,zz)):
        raise ValueError('Expected two finite naturally completed trajectories with a common start')
    delta = np.zeros(max(len(aa),len(zz)),np.float64)
    delta[:len(aa)] += aa
    delta[:len(zz)] -= zz
    target = np.zeros(len(aa)-1,np.float32)
    future = 0.
    for t in range(len(delta)-2,-1,-1):
        future = delta[t+1] + discount*future
        if t < len(target):
            target[t] = future/REWARD_FACTOR
    return target


def timing_score(element, action, control, xp):
    joint_action = xp.stack((xp.zeros_like(action),action),axis=-1)
    return (element.logp(joint_action)[...,1]*control).sum(-1)


def surrogate(element, action, control, old_score, advantage, present, xp):
    score = timing_score(element,action,control,xp)
    ratio = xp.exp(xp.clip(score-old_score,-20.,20.))
    bounded = xp.clip(ratio,.8,1.2)
    gain = xp.minimum(ratio*advantage,bounded*advantage)-advantage
    return -(present*gain).mean(), ratio


def behavior_scores(config, params, features, actions, control):
    import embodied.jax
    import jax
    import jax.numpy as jnp
    import ninjax as nj
    from src.wmrl.dreamer_joint import spaces

    _, action_space = spaces()
    distributions = {k:config.policy_dist_disc if space.discrete else config.policy_dist_cont for k,space in action_space.items()}
    policy = embodied.jax.MLPHead(action_space,distributions,**config.policy,name='pol')

    @nj.pure
    def score(x,a,c):
        return timing_score(policy(x,1)['residual'].output,a,c,jnp)

    @jax.jit
    def evaluate(weights,x,a,c):
        return score(weights,x,a,c,seed=0,create=False,modify=False)[1]

    weights = jax.device_put({k:v for k,v in params.items() if k.startswith('pol/')})
    result = []
    for start in range(0,len(actions),128):
        indices = np.minimum(np.arange(start,start+128),len(actions)-1)
        block = [jax.device_put(x[indices]) for x in (features,actions,control)]
        result.append(jax.device_get(evaluate(weights,*block))[:min(128,len(actions)-start)])
    return np.concatenate(result)


class TimingBatches:
    def __init__(self, fields, seed, episode):
        self.fields = fields
        if set(fields) != set(FIELDS)-{PRESENT} or any(not np.isfinite(v).all() for v in fields.values()):
            raise ValueError('Invalid paired timing credit')
        self.size = len(fields[ADVANTAGE])
        if self.size < 1 or any(len(v) != self.size for v in fields.values()):
            raise ValueError('Misaligned paired timing credit')
        self.rng = np.random.default_rng([seed,episode,132717])
        self.permutation = self.rng.permutation(self.size)
        self.offset = 0
        self.batches = 0

    def attach(self,batch):
        shape = batch['reward'].shape
        count = int(np.prod(shape))
        active = self.batches < ACTIVE_UPDATES
        self.batches += 1
        # Each shuffled pass covers all eligible frames before reusing them.
        indices = []
        while active and len(indices)<count:
            take = min(count-len(indices),self.size-self.offset)
            indices.extend(self.permutation[self.offset:self.offset+take])
            self.offset += take
            if self.offset == self.size:
                self.permutation = self.rng.permutation(self.size)
                self.offset = 0
        fields = {}
        for k,v in self.fields.items():
            dims = (*shape,*v.shape[1:])
            fields[k] = v[indices].reshape(dims) if active else np.zeros(dims,v.dtype)
        # A truncation or empty-authority episode has one inert placeholder row.
        fields[PRESENT] = (fields[CONTROL].any(-1) & active).astype(np.float32)
        return {**batch,**fields}


def prepare(spec, config, weights, checkpoint, replay, episode):
    actor = Path(replay).parent
    zero = Path(spec['paired_timing_reference'])
    m, z = [read(p/'replay.json') for p in (actor,zero)]
    index = m['policy_rng']['global_training_episode']
    if (m['mode']!='train' or m['zero_residual'] or z['mode']!='eval' or not z['zero_residual']
            or not m.get('interaction_valid') or not z.get('interaction_valid')
            or m['hdv_action_slots'] or z['hdv_action_slots'] or not valid_training_record(m,FRESH,index)
            or m['policy_rng']['model_seed']!=spec['model_seed']
            or m['seed'] not in spec['train_seeds'] or m['seed'] in spec['dev_seeds']
            or m['behavior_checkpoint_sha256']!=sha(checkpoint) or m['behavior_checkpoint_sha256']!=z['behavior_checkpoint_sha256']
            or replay_execution_signature(m)!=replay_execution_signature(z)
            or any(m[k]!=z[k] for k in ('seed','difficulty_stage','scenario_variant'))
            or read(actor/'gap_config.json')!=read(zero/'gap_config.json')):
        raise ValueError('Timing credit requires a fresh behavior trajectory and its protected training-demand neutral')
    for key in ('pair/demand/traffic.rou.xml','pair/native_baseline/vehicle_trajectory.csv'):
        if sha(actor/key)!=sha(zero/key):
            raise ValueError('Paired SUMO demand or native outcome differs')
    with np.load(zero/'replay.npz',allow_pickle=False) as other:
        zr = other['reward']
        zterm = other['is_terminal']
        if other['executed_residual'].any() or other['executed_gate'].any():
            raise ValueError('Reference executed a nonneutral action')
    ar = episode['reward']
    for p,r,t,meta in [(actor,ar,episode['is_terminal'],m),(zero,zr,zterm,z)]:
        with np.load(p/'pair/controlled/runtime/rl_transitions.npz',allow_pickle=False) as data:
            clock = data['time'].astype(np.float64)
        if (len(clock)+int(meta['terminal'])!=len(r) or not len(clock)
                or not np.allclose(clock,.4*np.arange(len(clock)),rtol=0,atol=1e-4)
                or t[:-1].any() or bool(t[-1])!=meta['terminal']):
            raise ValueError('Simulator clock or natural termination disagrees with paired replay')
    usable = all(x['terminal'] and not x['truncation'] and x['termination_reason']=='all_arrived' for x in (m,z))
    control = episode['control'][:-1].astype(bool)
    valid = np.flatnonzero(control.any(-1) & ~episode['is_first'][:-1]) if usable else np.array([],int)
    width = config.dyn.rssm.deter+config.dyn.rssm.stoch*config.dyn.rssm.classes
    if len(valid):
        features = np.concatenate([episode['dyn/deter'][valid],episode['dyn/stoch'][valid].reshape(len(valid),-1)],-1).astype(np.float32)
        timing = episode['residual'][valid,:,1]
        authority = control[valid]
        scores = behavior_scores(config,weights,features,timing,authority)
        adv = paired_returns(ar,zr,1-1/config.horizon)[valid]
    else:
        features = np.zeros((1,width),np.float32)
        timing = np.zeros((1,control.shape[-1]),np.float32)
        authority = np.zeros_like(timing,dtype=bool)
        scores = adv = np.zeros(1,np.float32)
    data = dict(zip((FEATURE,ACTION,CONTROL,SCORE,ADVANTAGE),(features,timing,authority,scores,adv),strict=True))
    return TimingBatches(data,spec['model_seed'],index),dict(
        episode=index,eligible_states=len(valid),actor_replay_sha256=sha(Path(replay)),zero_replay_sha256=sha(zero/'replay.npz'),
        checkpoint_sha256=m['behavior_checkpoint_sha256'],neutral=str(zero),complete_pair=usable,
        difference_scale=REWARD_FACTOR,active_updates=ACTIVE_UPDATES,mean_absolute_advantage=float(np.mean(abs(adv))))
