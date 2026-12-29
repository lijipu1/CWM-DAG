"""Optional observable-history adapters for the complete Actor and Critic.

Keep every existing graph/state/FiLM parameter. Zero output projection gives an
exact migration; learned adapters expose the same causal ledger as the reward
model. Normalization uses only the frozen world model's training statistics.
"""
import numpy as np


def initialize(prefix,dimension,width,rng):
    if dimension not in (103,187,259):raise ValueError('Unsupported observable history')
    return {prefix+'_history0_w':(rng.normal(size=(dimension,64))*np.sqrt(2/dimension)).astype(np.float32),
            prefix+'_history0_b':np.zeros(64,np.float32),
            prefix+'_history1_w':np.zeros((64,width),np.float32),
            prefix+'_history1_b':np.zeros(width,np.float32)}


def normalize(model,history,xp):
    if history is None:return None
    if 'causal_mean' not in model:raise ValueError('History normalization needs a causal world model')
    mean=xp.asarray(model['causal_mean']).mean(0)[90:]
    scale=xp.asarray(model['causal_scale']).mean(0)[90:]
    if history.shape[-1]!=mean.shape[-1]:raise ValueError('Observable history dimension changed')
    return xp.clip((history-mean)/scale,-20,20)


def residual(params,prefix,history,xp):
    name=prefix+'_history'
    if name+'0_w' not in params:return 0.
    if history is None:raise ValueError('History-aware policy/value requires its full observable prefix')
    if history.shape[-1]!=params[name+'0_w'].shape[0]:raise ValueError('Observable history dimension changed')
    hidden=history@params[name+'0_w']+params[name+'0_b']
    hidden=xp.maximum(hidden,0)+.01*xp.minimum(hidden,0)
    return hidden@params[name+'1_w']+params[name+'1_b']
