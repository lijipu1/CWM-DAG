from pathlib import Path
import sys,time,json
root=Path.cwd();sys.path.insert(0,str(root))
from scripts.stage6_ablation_benchmark import environment,digest
# Legacy helper imports must finish before choosing CUDA.
environment(True)
import os
os.sched_setaffinity(0,set(range(112,124)))
import numpy as np
import jax
import jax.numpy as jnp
import ninjax as nj
from src.wmrl.counterfactual_passby_scorer import LiveDreamerRanker
from src.wmrl.dreamer_joint import spaces
checkpoint=Path(sys.argv[1]);destination=Path(sys.argv[2]);start=time.monotonic()
ranker=LiveDreamerRanker(checkpoint,root,platform='cuda',expected_sha256=digest(checkpoint))
replay=root/'outputs/stage6_gpu_dreamer/collection/f1200_p1_s1003/explore_s1003/replay.npz'
obs_space,_=spaces()
with np.load(replay) as z:
    obs={k:jnp.asarray(z[k][:1024]) for k in obs_space}
    controls=z['control'][[255,511,1023]]>0
    previous=np.concatenate([np.zeros_like(z['residual'][:1]),z['residual'][:1023]],axis=0)
    obs['previous_residual']=jnp.asarray(previous)
# Causal action-conditioned posterior: action at t-1 explains observation t.
def scan(carry,o):
    enc,dyn=carry
    enc,_,token=ranker.agent.enc(enc,{k:v[None] for k,v in o.items()},o['is_first'][None],False,True)
    act=dict(residual=o['previous_residual'][None],gate=jnp.zeros((1,96),jnp.int32))
    dyn,_,_=ranker.agent.dyn.observe(dyn,token,act,o['is_first'][None],False,True)
    return (enc,dyn),dyn
import pickle
params=jax.tree.map(jnp.asarray,pickle.loads(checkpoint.read_bytes())['params'])
pure=nj.pure(lambda o:jax.lax.scan(scan,(ranker.agent.enc.initial(1),ranker.agent.dyn.initial(1)),o)[1])
post=jax.jit(lambda p,o:pure(p,o,seed=17,create=False)[1])(params,obs)
jax.block_until_ready(post)
results=[]
for index,control in zip((255,511,1023),controls):
    posterior=jax.tree.map(lambda x:x[index],post)
    priority=np.zeros((4,96));timing=priority.copy();ids=np.flatnonzero(control)
    if len(ids):priority[1,ids]=np.linspace(-.5,.5,len(ids));timing[1,ids]=np.linspace(-.35,.7,len(ids))
    priority[2]=-priority[1];timing[2]=-timing[1]*.5
    scores=ranker.scorer.score(posterior,priority,timing,control,seed=17);times=[]
    assert float(scores[0]-scores[3])==0.
    for _ in range(5):
        t=time.perf_counter();actual=ranker.scorer.score(posterior,priority,timing,control,seed=17);times.append(1000*(time.perf_counter()-t));np.testing.assert_array_equal(scores,actual)
    results.append(dict(frame=index,controllable=int(control.sum()),scores=scores.tolist(),identical_action_gap=float(scores[0]-scores[3]),mean_ms=float(np.mean(times)),p95_ms=float(np.quantile(times,.95))))
destination.write_text(json.dumps(dict(checkpoint_sha256=digest(checkpoint),replay_sha256=digest(replay),seed=1003,backend=jax.default_backend(),deterministic=True,exact_crn=True,action_conditioned=True,frames=results,wall_seconds=time.monotonic()-start),indent=2))
