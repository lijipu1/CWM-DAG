#!/usr/bin/env python3
"""Replay complete recorded teacher observations through history-enabled runtime.

Use a fixed nonzero synthetic Actor to expose missing history/normalization.
Actions are never sent to SUMO. This proves input/deployment consistency, not
learning, qualification, or traffic improvement. Keep every recorded frame.
"""
from pathlib import Path
import argparse,hashlib,json,pickle,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from scripts.wmrl_atomic_json import write
from scripts.wmrl_train_verified_actor import initialize_control_parameters
from src.wmrl import rssm as M,causal_features as C,history_policy as HP,arrivals as A,graph as G


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('model','state','pair','output'):ap.add_argument('--'+name,type=Path,required=True)
    a=ap.parse_args();a.model=a.model.resolve();a.pair=a.pair.resolve()
    if a.output.exists():raise FileExistsError(a.output)
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    state=json.loads(a.state.read_text())
    if state['status']!='complete' or state['models_sha256'].get(str(a.model))!=sha(a.model):
        raise ValueError('Complete audited fixed model required')
    wm=pickle.loads(a.model.read_bytes());runtime=a.pair/'controlled/runtime'
    if not M.uses_exit_support(wm['params']):raise ValueError('Full v14 production architecture required')
    files=[Path(__file__).resolve(),a.model,a.state.resolve(),runtime/'rl_transitions.npz',runtime/'rl_contract.json',
        ROOT/'scripts/wmrl_train_verified_actor.py',ROOT/'scripts/wmrl_atomic_json.py',
        ROOT/'src/control/conflict_gap_controller.py',*sorted((ROOT/'src/wmrl').glob('*.py')),
        *[ROOT/name for name in G.geometry_contract()['sha256']]]
    hashes={str(p):sha(p) for p in files};a.output.mkdir(parents=True)
    result=dict(status='running',scope=__doc__,source_sha256=hashes,actor_trained=False,actions_executed=False,
        formal_acceptance_evaluated=False,frames_completed=0,observations=0,synthetic_seed=87301,
        history_tolerance=dict(atol=1e-7,rtol=1e-7),action_tolerance=dict(atol=1e-6,rtol=1e-7),
        max_history_difference=0.,max_action_difference=0.,max_history_effect=0.)
    save=lambda:write(a.output/'runtime_verification.json',result)
    save()
    actor,_=initialize_control_parameters(wm['params'],87301)
    # Fixed before reading outputs; all original layers remain active.
    actor['actor_history1_w'][:]=.01;actor['a_mu_w'][:]=.01
    legacy={k:v for k,v in actor.items() if not k.startswith('actor_history')}
    policy=a.output/'synthetic_diagnostic_policy.npz'
    M.export(policy,wm,actor,dict(diagnostic_only=True,actor_trained=False,model_qualified=False,protocol=dict(action_interval_s=.4)))
    with np.load(policy) as z:engine=M.RecurrentPolicy({k:z[k] for k in z.files},json.loads(policy.with_suffix('.json').read_text()))
    with np.load(runtime/'rl_transitions.npz') as z:d={k:z[k] for k in ('tokens','mask','vid','controllable','lane','time')}
    if not np.allclose(np.diff(d['time']),.4,rtol=0,atol=1e-4):raise ValueError('Recorded decision clock changed')
    raw=d['tokens'].astype(np.float32);mask=d['mask'];ctrl=d['controllable'];ids=d['vid']
    lookup=A.canonical_lane_lookup(json.loads((runtime/'rl_contract.json').read_text())['lane_ids'])
    lane=np.where(d['lane']>=0,lookup[np.maximum(d['lane'],0)],-1)
    offline=C.signed_trajectory_prefix_features(raw,mask,ids,ctrl,.4)
    try:
        for t in range(len(raw)):
            actual=engine.act(raw[t],mask[t],ctrl[t],ids[t],lane=lane[t])
            history=np.zeros((M.N,259),np.float32);rows=offline['frame']==t
            history[offline['slot'][rows]]=offline['history'][rows]
            np.testing.assert_allclose(engine.reward_history[0],history,atol=1e-7,rtol=1e-7)
            normalized=HP.normalize(wm['params'],history[None],np)
            context=dict(raw=raw[t:t+1],mask=mask[t:t+1],lane=lane[t:t+1],cond=engine.last_cond[None])
            xn=M.normalized(raw[t:t+1],mask[t:t+1],wm['mean'],wm['scale'],np)
            expected=M.actor(actor,engine.state,xn,ctrl[t:t+1],np,history=normalized,**context)[0]
            old=M.actor(legacy,engine.state,xn,ctrl[t:t+1],np,**context)[0]
            np.testing.assert_allclose(actual,expected,atol=1e-6,rtol=1e-7)
            if np.any(np.asarray(ctrl[t],bool) & (raw[t,:,12]<.5)):raise ValueError('Recorded control authority includes a non-ICV')
            np.testing.assert_array_equal(actual[~np.asarray(ctrl[t],bool)],0)
            if not np.isfinite(actual).all():raise ValueError('Nonfinite runtime action')
            result.update(frames_completed=t+1,observations=result['observations']+int(mask[t].sum()),
                max_history_difference=max(result['max_history_difference'],float(np.max(np.abs(engine.reward_history[0]-history)))),
                max_action_difference=max(result['max_action_difference'],float(np.max(np.abs(actual-expected)))),
                max_history_effect=max(result['max_history_effect'],float(np.max(np.abs(actual-old)))))
            if (t+1)%200==0:save()
        if result['max_history_effect']<=1e-6:raise ValueError('Synthetic history adapter did not affect any controlled action')
        if any(sha(p)!=h for p,h in hashes.items()):raise ValueError('Frozen replay inputs changed')
        result.update(status='complete',synthetic_policy_sha256=sha(policy));save();print(json.dumps({k:v for k,v in result.items() if k!='source_sha256'}))
    except BaseException as error:
        result.update(status='failed',error=repr(error));save();raise


if __name__=='__main__':main()
