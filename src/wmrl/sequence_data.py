"""Complete paired returns and entity-tracked sequential replay for Graph-RSSM.

Tracks vehicle entity IDs (`vid`) across sequence steps to eliminate slot-jumping,
and loads both mixed-traffic (HDV + ICV) and full-ICV episodes across flows while
preserving exact episode paired reward conservation.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
import numpy as np

from src.wmrl.obs import MAX_TOKENS, N_FEATURES, validate_model_zones

REWARD_SCALE = np.array([0.02, 0.25, 0.02], np.float32)
# Entity losses are seconds per vehicle, not population-averaged seconds.
TOKEN_REWARD_SCALE = np.array([5.0, 1.0, 5.0], np.float32)


def verified_training_contract(comparison):
    """Full intervention replay is supervised evidence, not formal acceptance."""
    if comparison.get('artifact_kind')=='counterfactual_supervised_replay_v1':
        return (comparison.get('eligible_for_aggregate') is False and
                comparison.get('formal_acceptance_evaluated') is False and
                all(comparison.get(k) is True for k in ('eligible_for_sequence_training',
                    'all_vehicles_accounted','teacher_continuation_verified','replay_join_verified')))
    return bool(comparison.get('eligible_for_aggregate',False))


def episode(pair: Path, expected_interval_s=None) -> dict:
    directory = pair / "controlled/runtime"
    spec_path=pair.parents[1]/'run_spec.json'
    spec=json.loads(spec_path.read_text()) if spec_path.exists() else {}
    exploration=spec.get('gap_config',{})
    validate_model_zones(exploration)
    contract_path=directory/'rl_contract.json'
    if contract_path.exists():validate_model_zones(json.loads(contract_path.read_text()))
    with np.load(directory / "rl_transitions.npz") as z:
        d = {k: z[k] for k in ("time", "tokens", "mask", "vid", "action", "controllable")}
        d["lane"] = z["lane"].copy() if "lane" in z else np.full(d["vid"].shape,-1,np.int32)
    delta=np.diff(d['time'])
    if not len(delta) or (delta<=0).any() or not np.allclose(delta,delta[0],atol=1e-4):
        raise ValueError(f'Invalid policy clock in {pair}')
    interval=float(np.median(delta))
    if expected_interval_s is not None and not np.isclose(interval,expected_interval_s,atol=1e-4):
        raise ValueError(f'Policy clock mismatch in {pair}: {interval} != {expected_interval_s}')
    gamma=float(0.99**interval)
    ids = json.loads((directory / "rl_vehicle_ids.json").read_text())
    if len(set(ids))!=len(ids): raise ValueError('Replay entity registry contains duplicates')
    with (pair / "paired_vehicle_deltas.csv").open() as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"Empty paired population: {pair}")
    comp = json.loads((pair / "paired_comparison.json").read_text())
    if not verified_training_contract(comp):
        raise ValueError(f"Invalid paired contract (not a performance filter): {pair}")
    if len({r["vehicle_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate paired vehicle labels")
    for side in ("controlled", "native"):
        expected_count = comp.get(side, {}).get("measurement_cohort_count", len(rows))
        if expected_count != len(rows):
            raise ValueError(f"Missing measured vehicles, including unfinished outcomes: {pair}")
    t, n = d["vid"].shape
    if d['tokens'].shape!=(t,n,N_FEATURES): raise ValueError('Feature contract changed')
    if not all(np.isfinite(d[k]).all() for k in ('tokens','action','time')):
        raise ValueError('Nonfinite replay input')
    for vi,ma,co in zip(d['vid'],d['mask'],d['controllable']):
        live=vi[ma]
        if (live<0).any() or (live>=len(ids)).any() or len(set(live))!=len(live):
            raise ValueError('Invalid or duplicate entity IDs')
        if (co & ~ma).any(): raise ValueError('Controllable padding token')
    if n != MAX_TOKENS:
        raise ValueError("Token contract changed")
    ids_idx = {v: i for i, v in enumerate(ids)}
    last = np.full(len(ids), -1, np.int32)
    ok = d["vid"] >= 0
    np.maximum.at(last, d["vid"][ok], np.broadcast_to(np.arange(t)[:, None], (t, n))[ok])
    rewards = np.zeros((t + 1, 3), np.float32)
    table = np.zeros((len(ids), 2), np.float32)
    known = np.zeros(len(ids), bool)
    entity_contribution=np.zeros((len(ids),3),np.float32)
    entity_is_icv=np.zeros(len(ids),bool)
    ni = max(1, sum(r["vehicle_type"] == "ICV" for r in rows))
    nh = max(1, sum(r["vehicle_type"] != "ICV" for r in rows))
    expected = np.zeros(3, np.float64)
    unobserved = 0
    for row in rows:
        vid = row["vehicle_id"]
        tl, waiting = float(row["time_loss_delta"]), float(row["waiting_time_delta"])
        index = ids_idx.get(vid)
        if index is not None:
            table[index] = tl, waiting
            known[index] = True
        when = t if index is None or last[index] < 0 else min(int(last[index]) + 1, t)
        unobserved += int(index is None or last[index] < 0)
        if row["vehicle_type"] == "ICV":
            contribution = np.array(
                [-tl / ni, 1.0 / (1.0 + np.exp(-np.clip((max(tl, waiting) - 2.0) / 0.3, -60.0, 60.0))), 0.0]
            )
        else:
            contribution = np.array([0.0, 0.0, max(0.0, tl) / nh])
        if index is not None:
            entity_is_icv[index]=row['vehicle_type']=='ICV'
            entity_contribution[index]=contribution*np.array([ni,1,nh])
        expected += contribution
        rewards[when] += contribution
    if not np.allclose(rewards.sum(0), expected, atol=1e-4):
        raise ValueError("Paired reward conservation failed")
    safe = np.maximum(d["vid"], 0)
    y = table[safe] if len(table) else np.zeros((t,n,2),np.float32)
    token_reward=np.zeros((t+1,n,3),np.float32)
    token_returns=np.zeros_like(token_reward)
    survival=np.zeros((t+1,n),np.float32)
    for frame in range(t):
        live=d['mask'][frame] & (d['vid'][frame]>=0)
        idx=d['vid'][frame,live]
        measured=known[idx]
        remainder=np.maximum(last[idx]-frame,0)
        token_reward[frame,live]=entity_contribution[idx]*(remainder==0)[:,None]*measured[:,None]
        token_returns[frame,live]=entity_contribution[idx]*(gamma**remainder)[:,None]*measured[:,None]
        if frame+1<t:
            next_ids=set(d['vid'][frame+1,d['mask'][frame+1]])
            survival[frame,live]=np.array([i in next_ids for i in idx],np.float32)
    has = ok & (known[safe] if len(known) else np.zeros_like(ok)) & d["mask"]
    action = d["action"].astype(np.float32)
    if action.shape[-1] == 2:
        action = np.pad(action, ((0, 0), (0, 0), (0, 1)))
    previous = np.concatenate([np.zeros_like(action[:1]), action], 0)

    def terminal(a):
        return np.concatenate([a, np.zeros_like(a[:1])], 0)

    def terminal_vid(v):
        return np.concatenate([v, np.full_like(v[:1], -1)], 0)

    done = np.zeros(t + 1, bool)
    done[-1] = True
    returns = np.zeros_like(rewards)
    for k in range(t - 1, -1, -1):
        returns[k] = rewards[k + 1] + gamma * returns[k + 1]
    return dict(
        x=terminal(d["tokens"]),
        mask=terminal(d["mask"]),
        ctrl=terminal(d["controllable"]),
        vid=terminal_vid(d["vid"]).astype(np.int32),
        previous=previous.astype(np.float16),
        action=terminal(action).astype(np.float16),
        lane=terminal_vid(d['lane']).astype(np.int32),
        token_reward=token_reward,
        token_returns=token_returns,
        survival=survival,
        interval_s=interval,
        exploration_std=exploration.get('rl_explore_std'),
        exploration_gate=exploration.get('rl_explore_gate'),
        behavior_policy_path=exploration.get('rl_policy_path'),
        behavior_intervention=spec.get('counterfactual_intervention'),
        gamma=gamma,
        penetration=int(pair.parent.name.split('_')[1])/100.,
        hdv_count=sum(r['vehicle_type']!='ICV' for r in rows),
        lane_identity_available=bool(np.any(d['lane']>=0)),
        reward=rewards,
        done=done,
        returns=returns,
        y=terminal(y).astype(np.float16),
        has=terminal(has),
        seed=int(pair.name.split("_")[1]),
        flow=int(pair.parents[1].name[1:]),
        source=str(pair),
        paired_sum=expected,
        vehicles=len(rows),
        unobserved=unobserved,
    )


def load(directories, flows=None, seeds=None, penetrations=None, interval_s=None,exit_support=False):
    """Explicit scene filters; never infer independent samples from directory repeats."""
    result=[];seen=set()
    for root in directories:
        root=Path(root)
        for pattern in ('*/f*/penetration_*/seed_*','f*/penetration_*/seed_*'):
            for pair in sorted(root.glob(pattern)):
                if pair.resolve() in seen: continue
                seen.add(pair.resolve())
                if not (pair/'controlled/runtime/rl_transitions.npz').is_file(): continue
                if flows is not None and int(pair.parents[1].name[1:]) not in flows: continue
                if seeds is not None and int(pair.name.split('_')[1]) not in seeds: continue
                pen=int(pair.parent.name.split('_')[1])/100.
                if penetrations is not None and not any(np.isclose(pen,p) for p in penetrations): continue
                if exit_support:
                    from src.wmrl.exit_support import validate_config
                    audit=pair/'controlled/runtime/conflict_gap_audit.json'
                    if not audit.is_file():raise ValueError('Exit support requires the actual replay observation config')
                    validate_config(json.loads(audit.read_text())['config'])
                result.append(episode(pair,interval_s))
    if not result: raise ValueError('No complete sequential replay in the requested split/scenes')
    clocks={round(e['interval_s'],4) for e in result}
    if len(clocks)!=1: raise ValueError(f'Mixed policy clocks are not interchangeable: {clocks}')
    return result


def normalization(episodes):
    count, s, ss = 0, np.zeros(N_FEATURES), np.zeros(N_FEATURES)
    for e in episodes:
        a = e["x"][e["mask"]].astype(np.float64)
        count += len(a)
        s += a.sum(0)
        ss += (a * a).sum(0)
    mean = s / max(count, 1)
    scale = np.maximum(np.sqrt(np.maximum(ss / max(count, 1) - mean**2, 0.0)), 0.1)
    return mean.astype(np.float32), scale.astype(np.float32)


def dense_targets(e,modulator=None,*,lane_geometry=False):
    """Materialize the same exact potential shaping used lazily by critic replay.

    Keep the conserved native-paired base reward separate. Terminal Phi is zero;
    the discounted shaped return for each entity is base_return - Phi(current).
    Reindex next potential by ID, never by the current token slot.
    """
    from src.wmrl import graph as G, rssm as M
    lane=e['lane']
    if lane_geometry:
        from src.wmrl import arrivals as A
        contract=json.loads((Path(e['source'])/'controlled/runtime/rl_contract.json').read_text())
        lookup=A.canonical_lane_lookup(contract['lane_ids'])
        lane=np.where(lane>=0,lookup[np.maximum(lane,0)],-1)
    phi=G.potential(e['x'].astype(np.float32),e['mask'].astype(np.float32),
        e['ctrl'].astype(np.float32),np,modulator,lane=lane,lane_geometry=lane_geometry)
    next_phi=np.zeros_like(phi)
    next_phi[:-1]=M.align_by_vid(phi[1:,...,None],e['vid'][1:],e['vid'][:-1],e['mask'][:-1],np)[...,0]
    reward=e['token_reward'].astype(np.float32).copy()
    reward[...,0]+=e['gamma']*next_phi-phi
    returns=e['token_returns'].astype(np.float32).copy();returns[...,0]-=phi
    return dict(reward=reward,returns=returns,potential=phi)


def tail_window_distribution(total,length,frames,burnin=4):
    """Exact start-window proposal induced by uniform eligible tail frames.

    Used only to correct training losses. No sampling labels enter model inputs.
    A range-add avoids a quadratic loop over all frames/windows.
    """
    starts=total-length+1
    if starts<1:raise ValueError('Sequence longer than episode')
    frames=np.asarray(frames,np.int64)
    lo=np.maximum(0,frames-length+1);hi=np.minimum(frames-burnin,starts-1)
    valid=hi>=lo;lo=lo[valid];hi=hi[valid]
    probability=np.zeros(starts+1,np.float64)
    if len(lo):
        mass=1./(len(lo)*(hi-lo+1))
        np.add.at(probability,lo,mass);np.add.at(probability,hi+1,-mass)
    return np.maximum(np.cumsum(probability)[:-1],0),frames[valid]


def window(e,start,length,*,history_length=0,include_scene=False,causal_history=False,arrival_context=False,weight=1.,path_progress=False):
    """One explicit replay window, preserving full causal and recurrent prefixes.

    An intervention clock is a known experimental input, not an outcome filter.
    This is also the implementation used by ordinary randomized sampling.
    """
    if start<0 or length<1 or start+length>len(e['x']):raise ValueError('Invalid replay window')
    if not 0<=history_length<=128:raise ValueError('History must contain 0..128 preceding frames')
    keys=('x','mask','ctrl','vid','lane','previous','action','reward','done','y','has',
          'returns','token_reward','token_returns','survival')
    part={k:e[k][start:start+length] for k in keys}
    if path_progress:
        from src.wmrl import path_progress as P
        part['progress']=P.replay_window(e,start,length)
    if causal_history:
        from src.wmrl.causal_features import replay_window
        part['reward_history']=replay_window(e,start,length,rich=causal_history in ('rich','signed'),signed=causal_history=='signed')
    if arrival_context:
        from src.wmrl import arrivals as A
        if '_canonical_lane_lookup' not in e:
            contract=json.loads((Path(e['source'])/'controlled/runtime/rl_contract.json').read_text())
            e['_canonical_lane_lookup']=A.canonical_lane_lookup(contract['lane_ids'])
        lookup=e['_canonical_lane_lookup']
        part['lane']=np.where(part['lane']>=0,lookup[np.maximum(part['lane'],0)],-1)
        if '_arrival_rate' not in e:
            counts,_,_=A.observed_counts(e['x'],e['mask'],e['vid'])
            e['_arrival_rate']=A.prefix_rates(counts,e['interval_s'])
        part['arrival_state']=e['_arrival_rate'][start:start+length]
    part['sampling_weight']=np.full(length,weight,np.float32)
    if include_scene:
        part['scene']=np.broadcast_to(np.array([e['flow'],round(e['penetration']*100),e['seed']],np.int32),(length,3))
    if history_length:
        if path_progress:
            prefix=P.replay_window(e,max(0,start-history_length),min(history_length,start))
            pad=np.zeros((history_length-len(prefix),*part['progress'].shape[1:]),np.float32)
            part['history_progress']=np.concatenate([pad,prefix])
        for k in ('x','mask','ctrl','vid','lane','previous'):
            prefix=e[k][max(0,start-history_length):start]
            fill=-1 if k in ('vid','lane') else 0
            pad=np.full((history_length-len(prefix),*e[k].shape[1:]),fill,dtype=e[k].dtype)
            part['history_'+k]=np.concatenate([pad,prefix],axis=0)
        if arrival_context:
            lanes=part['history_lane']
            part['history_lane']=np.where(lanes>=0,lookup[np.maximum(lanes,0)],-1)
    return part


def sample(episodes,rng,batch,length,tail_fraction=0.,critical_only=False,history_length=0,include_scene=False,
           importance_correct=True,causal_history=False,arrival_context=False,path_progress=False):
    eligible=[e for e in episodes if len(e['x'])>=length]
    if not eligible: raise ValueError(f'No replay episode has {length} frames')
    if not 0<=tail_fraction<=1: raise ValueError('Invalid stratified replay fraction')
    if not 0<=history_length<=128:raise ValueError('History must contain 0..128 preceding frames')
    tails=[]
    if tail_fraction:
        for e in eligible:
            cache_key='_critical_tail_frames' if critical_only else '_tail_frames'
            if cache_key not in e:
                lost=(e['has'] & ((e['x'][...,12]+e['x'][...,13])>.5) & (e['y'].max(-1)>2)).any(-1)
                if critical_only:
                    from src.wmrl import graph as G
                    moves=e['x'][...,:12].astype(np.float32)*e['mask'][...,None]
                    counts=moves.sum(-2)
                    neighbors=np.einsum('tni,ij,tj->tn',moves,G.geometry_contract()['conflict'],counts)
                    critical=(e['x'][...,15]<.8)&(neighbors>0)&e['has']&(e['y'].max(-1)>2)&((e['x'][...,12]+e['x'][...,13])>.5)
                    lost=critical.any(-1)
                e[cache_key]=np.flatnonzero(lost & (np.arange(len(lost))>=4))
            proposal_key=(cache_key,length)
            if proposal_key not in e:
                e[proposal_key]=tail_window_distribution(len(e['x']),length,e[cache_key])
            if len(e[proposal_key][1]):tails.append(e)
    tail_count=int(round(batch*tail_fraction)) if tails else 0
    if importance_correct and tail_count==batch:
        raise ValueError('Importance-corrected replay requires some uniform windows for full support')
    fraction=tail_count/batch
    parts=[]
    for sample_index in range(batch):
        if sample_index<tail_count:
            e=tails[int(rng.integers(len(tails)))];frame=int(rng.choice(e[proposal_key][1]))
            lo=max(0,frame-length+1);hi=min(frame-4,len(e['x'])-length)
            start=int(rng.integers(lo,hi+1))
        else:
            e=eligible[int(rng.integers(len(eligible)))];start=int(rng.integers(len(e['x'])-length+1))
        weight=1.
        if importance_correct and tail_count:
            uniform=1./(len(eligible)*(len(e['x'])-length+1))
            tail=e[proposal_key][0][start]/len(tails)
            weight=uniform/((1-fraction)*uniform+fraction*tail)
        part=window(e,start,length,history_length=history_length,include_scene=include_scene,
                    causal_history=causal_history,arrival_context=arrival_context,weight=weight,path_progress=path_progress)
        parts.append(part)
    return {k:np.stack([p[k] for p in parts],axis=1).astype(np.int32 if k.removeprefix('history_') in ('vid','lane') else np.float32)
            for k in parts[0]}


def forecast_coverage(batch,start=7,horizons=(1,5,20)):
    """Explicit denominator for conditional entity forecasts, including new arrivals."""
    original=batch['vid'][start]
    result={}
    for k in horizons:
        current=batch['vid'][start+k]
        valid=batch['mask'][start+k]>0
        continued=((current[..., :,None]==original[...,None,:]) & (current[..., :,None]>=0)).any(-1) & valid
        result[str(k)]=dict(forecast_entities=int(continued.sum()),all_future_entities=int(valid.sum()),
                           new_entities=int((valid & ~continued).sum()))
    return result
