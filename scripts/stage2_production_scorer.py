#!/usr/bin/env python3
"""Read-only production checkpoint CPU scorer timing on recorded observations."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import pickle
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.stage1_reciprocal_benchmark import write, require_capacity


def main():
    os.sched_setaffinity(0,{120,121,122,123})
    if os.getpriority(os.PRIO_PROCESS,0)<15: os.nice(15-os.getpriority(os.PRIO_PROCESS,0))
    require_capacity()
    out=ROOT/'outputs/stage2_scorer';out.mkdir(exist_ok=True)
    checkpoint=out/'production_checkpoint.pkl'
    archive=Path('/data/traffic-dreamer-v348-abc/readonly_joint_checkpoint_bundles_20261118')
    manifest=json.loads((archive/'checkpoints_000.json').read_text())['files'][0]
    sha=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    assert sha==manifest['sha256']
    record=Path('/data/traffic-dreamer-v348-abc/dreamer_priority_handoff_repair_20261118/fixed1019')
    assert json.loads((record/'request.json').read_text())['seed']==1019
    report=dict(checkpoint_sha256=sha,manifest=manifest,recorded_observations=str(record/'replay.npz'),
        model_updates=None,success=False,gpu_used=False,cpu_affinity=sorted(os.sched_getaffinity(0)))
    try:
        import numpy as np
        from src.wmrl.dreamer_joint import TrafficAgent,configuration,spaces
        from src.wmrl.counterfactual_passby_scorer import make_official_scorer
        import jax
        import jax.numpy as jnp
        import ninjax as nj
        import embodied.jax.nets as nn
        nn.COMPUTE_DTYPE = jnp.float32
        assert jax.default_backend()=='cpu'
        state=pickle.loads(checkpoint.read_bytes())
        report['model_updates']=state['counters']['updates'];report['parameter_arrays']=len(state['params'])
        config=configuration(out,platform='cpu',gate_enabled=False,evaluation_action='mean_stress')
        # Construct the complete production module without random initialization
        # or optimizer setup; all parameter access below uses create=False.
        agent=object.__new__(TrafficAgent)
        agent.__init__(*spaces(),config)
        params=jax.tree.map(jnp.asarray,state['params'])
        obs_space,act_space=spaces()
        with np.load(record/'replay.npz') as replay:
            observations={k:jnp.asarray(replay[k][:96]) for k in obs_space}
            previous_actions={k:jnp.asarray(np.concatenate([np.zeros_like(replay[k][:1]),replay[k][:95]])) for k in act_space}
        def observe(obs,actions):
            carry=(agent.enc.initial(1),agent.dyn.initial(1))
            def step(carry,inputs):
                enc,dyn=carry;o,a=inputs
                o=jax.tree.map(lambda x:x[None],o);a=jax.tree.map(lambda x:x[None],a)
                enc,_,token=agent.enc(enc,o,o['is_first'],False,True)
                dyn,_,_=agent.dyn.observe(dyn,token,a,o['is_first'],False,True)
                return (enc,dyn),dyn
            return jax.lax.scan(step,carry,(obs,actions))[1]
        pure=nj.pure(observe)
        observed=jax.jit(lambda p,o,a:pure(p,o,a,seed=17,create=False)[1])(params,observations,previous_actions)
        jax.block_until_ready(observed)
        scorer=make_official_scorer(agent,params,horizon=8)
        # Four distinct requests, only the currently observed controllable slots.
        timings=[];deterministic=True;scores=[]
        for index in (31,63,95):
            posterior=jax.tree.map(lambda x:x[index],observed)
            control=np.asarray(observations['control'][index])>0
            priority=np.tile(np.array([-.5,0.,.5,1.],np.float32)[:,None],(1,len(control)))
            timing=np.tile(np.array([-.7,0.,.5,1.],np.float32)[:,None],(1,len(control)))
            priority[:,~control]=0;timing[:,~control]=0
            start=time.perf_counter();baseline=scorer.score(posterior,priority,timing,control,seed=17)
            cold_ms=(time.perf_counter()-start)*1000
            local=[]
            for _ in range(20):
                start=time.perf_counter();actual=scorer.score(posterior,priority,timing,control,seed=17)
                local.append((time.perf_counter()-start)*1000)
                deterministic &= bool(np.array_equal(actual,baseline))
            timings.extend(local)
            scores.append(dict(recorded_frame=index,controllable_slots=int(control.sum()),scores=baseline.tolist(),
                               first_call_ms=cold_ms,mean_warmed_ms=float(np.mean(local))))
        report.update(success=True,deterministic=deterministic,batch_candidates=4,horizon=8,
            warmed_batch_count=len(timings),warmed_mean_ms=float(np.mean(timings)),
            warmed_median_ms=float(np.median(timings)),warmed_p95_ms=float(np.quantile(timings,.95)),
            observations=scores,checkpoint_unchanged=hashlib.sha256(checkpoint.read_bytes()).hexdigest()==sha,
            timing_scope='scorer including action encoding, device synchronization and lambda scores; excludes posterior encoder',
            limitation='Timing and repeatability only; no prediction accuracy or online ranking benefit established.')
    except Exception as exc:
        report.update(error=repr(exc))
        raise
    finally:
        write(out/'verification.json',report)

if __name__=='__main__':main()
