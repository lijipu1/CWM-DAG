"""Verified finite-window causal cards and actor anchors with strict split checks.

LLM output can weight measured comparisons; it cannot invent actions, rewards,
vehicle IDs, or evidence. A winning fork is not a final paired-return guarantee.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np
from src.wmrl import graph as G
from src.wmrl.obs import MAX_TOKENS as N, N_FEATURES as F, MOVES

TRAIN=frozenset(range(1001,1025))|frozenset(range(1049,1061))
VALIDATION=frozenset(range(1061,1073))


def cases(roots,seeds=TRAIN,interval_s=None):
    if not set(seeds)<=TRAIN|VALIDATION: raise ValueError('Fork evidence outside frozen training/validation pools')
    result=[];seen=set()
    for root in roots:
        root=Path(root)
        for path in sorted(root.rglob('done.json')):
            if path.resolve() in seen: continue
            seen.add(path.resolve());done=json.loads(path.read_text())
            pair=Path(done['pair']);seed=int(pair.name.split('_')[1])
            if seed not in seeds: continue
            if done.get('backend')!='isolated_restart_v1' or not all(done.get('validation',{}).get(k) for k in
                ('teacher_replays_equal','main_tripinfo_equal','complete_vehicle_outcomes','action_observation_aligned')):
                raise ValueError(f'Unverified fork evidence: {path}')
            contract=done.get('action_contract')
            if interval_s is not None and (not contract or contract.get('execution_schema')!='cgc_bilateral_v2' or not contract['bilateral'] or
                not np.isclose(contract['interval_s'],interval_s)):
                raise ValueError('Fork clock/action schema differs from training')
            source=path.parent/'forks.jsonl';source_hash=hashlib.sha256(source.read_bytes()).hexdigest()
            for line in source.read_text().splitlines():
                record=json.loads(line);obs=record['observation']
                baseline=[b for b in record['branches'] if b['option']=='teacher']
                if len(baseline)!=2 or {k:v for k,v in baseline[0].items() if k!='name'}!={k:v for k,v in baseline[1].items() if k!='name'}:
                    raise ValueError('Teacher repetitions no longer agree')
                teacher=baseline[0];out0=teacher['final_outcomes']
                for branch in record['branches']:
                    if branch['option']=='teacher': continue
                    outcomes=branch['final_outcomes']
                    if set(outcomes)!=set(out0):
                        # Do not score intersections of unequal full populations.
                        continue
                    keys=sorted(out0)
                    effects={vid:[outcomes[vid]['time_loss']-out0[vid]['time_loss'],
                        outcomes[vid]['waiting_time']-out0[vid]['waiting_time']] for vid in keys}
                    effect=np.array(list(effects.values()),np.float64)
                    if not np.isfinite(effect).all(): raise ValueError('Nonfinite fork outcome')
                    candidate=branch['cand']
                    if candidate not in obs['ids']: raise ValueError('Candidate is absent from aligned observation')
                    k=obs['ids'].index(candidate);raw=np.asarray(obs['x'],np.float32)
                    mask=np.asarray(obs['mask'],np.float32);ctrl=np.asarray(obs['ctrl'],np.float32)
                    lanes=np.asarray(obs.get('lane',[-1]*N),np.int32)
                    # Scope includes every returned vehicle, including arrivals and unfinished vehicles.
                    new_collisions=sorted(set(branch['collisions'])-set(teacher['collisions']))
                    worst=float(effect.max())
                    winner=bool(effect[:,0].sum()<-.001 and worst<=2 and not branch['collisions'] and not teacher['collisions'])
                    case_id=hashlib.sha256(f'{source_hash}/{record["fork_time"]}/{branch["name"]}'.encode()).hexdigest()[:20]
                    relations=G.relations(raw,mask,ctrl,np,lanes)
                    neighbors=np.flatnonzero((relations[3][k]+relations[4][k]+relations[2][k]+relations[2][:,k])>0)
                    local=set(neighbors.tolist()+[k])
                    cards=[]
                    for slot in sorted(local):
                        vid=obs['ids'][slot]
                        cards.append(dict(slot=int(slot),candidate=slot==k,movement=MOVES[int(raw[slot,:12].argmax())],
                            type='HDV' if raw[slot,14]>.5 else 'ICV',distance_m=float(raw[slot,15]*100),
                            speed_mps=float(raw[slot,16]*14),plan_delay_s=float(raw[slot,20]*10),
                            ncf_known=bool(raw[slot,26]),ncf_overdue_s=float(raw[slot,25]*10),
                            same_lane=bool(lanes[k]>=0 and lanes[slot]==lanes[k]),
                            effect=effects.get(vid),teacher_window=out0.get(vid),branch_window=outcomes.get(vid)))
                    affected=sorted(effects.values(),key=lambda d:max(abs(d[0]),abs(d[1])),reverse=True)
                    card=dict(case_id=case_id,flow=int(pair.parents[1].name[1:]),seed=seed,
                        penetration=int(pair.parent.name.split('_')[1])/100,option=branch['option'],
                        time_s=record['fork_time'],horizon_s=done.get('horizon_s',branch['end_time']-record['fork_time']),
                        intervention_s=branch.get('intervention_s',done.get('intervention_s')),
                        label_scope='finite_window_effect_not_final_paired_return',verified_window_win=winner,
                        total_time_loss_effect=float(effect[:,0].sum()),total_wait_effect=float(effect[:,1].sum()),
                        worst_vehicle_effect=worst,total_vehicles=len(keys),new_collisions=new_collisions,
                        unfinished_teacher=sum(v['unfinished'] for v in out0.values()),
                        unfinished_branch=sum(v['unfinished'] for v in outcomes.values()),
                        local_conflict_cluster=cards,largest_effects=affected[:8],
                        omitted_from_local_card=len(keys)-len(cards),source_sha256=source_hash)
                    result.append(dict(card=card,record=record,branch=branch,slot=k,contract=contract,source=str(source)))
    return result


def select_cards(all_cases,per_option=3):
    cards=[]
    for option in sorted({c['card']['option'] for c in all_cases}):
        group=[c['card'] for c in all_cases if c['card']['option']==option]
        wins=sorted((c for c in group if c['verified_window_win']),key=lambda c:c['total_time_loss_effect'])[:per_option]
        losses=sorted((c for c in group if c['worst_vehicle_effect']>2 or c['new_collisions']),
                      key=lambda c:-c['worst_vehicle_effect'])[:per_option]
        cards.extend({c['case_id']:c for c in wins+losses}.values())
    neutral=sorted((c['card'] for c in all_cases if abs(c['card']['total_time_loss_effect'])<=.001),
                   key=lambda c:(c['time_s'],c['option']))[:1]
    return list({c['case_id']:c for c in cards+neutral}.values())


def validate_anchor_weights(weights,cards):
    eligible={c['case_id'] for c in cards if c['verified_window_win']}
    if not isinstance(weights,dict) or set(weights)!=eligible:
        raise ValueError('Anchor weights must cover exactly the verified winning case IDs')
    for key,v in weights.items():
        if isinstance(v,bool) or not isinstance(v,(int,float)) or not np.isfinite(v) or not 0<=v<=2:
            raise ValueError('Anchor confidence must be finite in [0,2]')
    return {k:float(v) for k,v in weights.items()}


def full_episode_weights(weights,root,require_role_nonworsening=False):
    """Veto finite-window anchors that fail an audited full continuation.

    Preserve the original LLM proposal and every failed case. This only removes
    positive imitation weight; it never invents a replacement action or reward.
    """
    roots=[Path(r) for r in root] if isinstance(root,(list,tuple)) else [Path(root)]
    rows={};source_hashes={}
    for path in sorted({p for r in roots for p in r.glob('*/completion_report.json')}):
        data=json.loads(path.read_text());source_hashes[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
        valid=(data.get('teacher_continuation_matches_full_original') is True and
               all(data.get('validation',{}).get(k) is True for k in
                   ('teacher_replays_equal','main_tripinfo_equal','complete_vehicle_outcomes','action_observation_aligned')))
        for row in data['results']:
            cid=row['case_id']
            if cid in rows:raise ValueError('Duplicate completion case')
            rows[cid]=(valid,row)
    if set(weights)-set(rows):raise ValueError('Missing full-episode evidence for weighted fork cases')
    adjusted={};audit=[]
    for cid,weight in weights.items():
        valid,row=rows[cid];full=row.get('full_episode',{})
        complete=valid and row.get('accepted') is True and row.get('all_vehicles_accounted') is True and row.get('all_completed') is True
        win=(complete and not row.get('collisions') and full['time_loss_effect']<-.001 and
             max(full['maximum_time_loss_effect'],full['maximum_waiting_effect'])<=2)
        if require_role_nonworsening:
            win=win and all(row.get(role,{}).get('time_loss_effect',float('inf'))<=0 for role in ('icv','hdv'))
        adjusted[cid]=float(weight) if win else 0.
        audit.append(dict(case_id=cid,original_weight=float(weight),effective_weight=adjusted[cid],
            full_continuation_verified=bool(complete),full_episode_win=bool(win),
            full_time_loss_effect=full.get('time_loss_effect'),hdv_time_loss_effect=row.get('hdv',{}).get('time_loss_effect')))
    return adjusted,dict(cases=audit,source_sha256=source_hashes,require_role_nonworsening=require_role_nonworsening,formal_acceptance_evaluated=False)


def anchor_sequences(all_cases,weights,interval_s,causal_history=False,*,canonical_lanes=False,path_progress=False):
    """17-frame burn-in input ending at the actual, pre-action fork observation."""
    by_id={c['card']['case_id']:c for c in all_cases};result=[]
    if set(weights)-set(by_id): raise ValueError('Anchors refer to missing/changed evidence')
    for cid,weight in weights.items():
        if weight<=0: continue
        c=by_id[cid];record=c['record'];contract=c['contract']
        if c['card']['seed'] not in TRAIN or not c['card']['verified_window_win']:
            raise ValueError('Only verified training wins may supervise the actor')
        if not contract or contract.get('execution_schema')!='cgc_bilateral_v2' or not contract['bilateral'] or not np.isclose(contract['interval_s'],interval_s):
            raise ValueError('Anchor contract is not the trained continuous policy contract')
        if not np.isclose(c['card'].get('intervention_s',-1),interval_s):
            raise ValueError('A multi-decision intervention cannot supervise a single-action anchor')
        obs=record['observation'];history=record.get('policy_context',[])
        if len(history)<16: raise ValueError('Anchor needs its full 16-frame recurrent context')
        frames=history[-16:]+[obs]
        if not np.allclose(np.diff([f['time'] for f in frames]),interval_s,atol=1e-4):
            raise ValueError('Anchor history has a discontinuous clock')
        ids=sorted({v for f in frames for v in f['ids']});index={v:i for i,v in enumerate(ids)}
        vi=np.full((17,N),-1,np.int32)
        for t,f in enumerate(frames): vi[t,:len(f['ids'])]=[index[v] for v in f['ids']]
        act=np.stack([f['action'] for f in history[-16:]])
        sample=dict(x=np.array([f['x'] for f in frames],np.float32),mask=np.array([f['mask'] for f in frames],np.float32),
            ctrl=np.array([f['ctrl'] for f in frames],np.float32),lane=np.array([f['lane'] for f in frames],np.int32),vid=vi,
            previous=np.concatenate([np.zeros_like(act[:1]),act],0).astype(np.float32))
        if canonical_lanes:
            sample['lane']=canonical_anchor_lanes(c,frames)
            sample['canonical_lane']=np.ones(17,np.float32)
            G.validate_canonical_lanes(sample['x'],sample['mask'],sample['lane'])
        if causal_history:
            sample['reward_history']=anchor_prefix(c,frames,interval_s,causal_history)
        if path_progress:sample['progress']=anchor_prefix(c,frames,interval_s,'path_progress')
        if (sample['lane'][sample['mask']>0]<0).any(): raise ValueError('Missing physical lane identity in anchor')
        executed=np.asarray(c['branch']['executed_first_action'],np.float32)
        teacher=next(b for b in record['branches'] if b['option']=='teacher')
        teacher_action=np.asarray(teacher['executed_first_action'],np.float32)
        others=np.arange(N)!=c['slot']
        if not np.array_equal(executed[others],teacher_action[others]):
            raise ValueError('Fork changed more than its declared candidate action')
        w=np.zeros(N,np.float32);w[c['slot']]=weight
        result.append(dict(sequence=sample,action=executed,weight=w,case_id=cid))
    return result


def canonical_anchor_lanes(case,frames):
    """Resolve recorded lanes through their actual teacher replay registry.

    The fork action contract contains timing bounds, not lane identities. Check
    every observed frame against its source, including parallel lanes that share
    a movement and would evade a movement-only consistency check.
    """
    from src.wmrl import arrivals as A
    done=json.loads((Path(case['source']).parent/'done.json').read_text())
    runtime=Path(done['pair'])/'controlled/runtime'
    contract=json.loads((runtime/'rl_contract.json').read_text())
    registry=json.loads((runtime/'rl_vehicle_ids.json').read_text());identities={name:i for i,name in enumerate(registry)}
    lookup=A.canonical_lane_lookup(contract['lane_ids'])
    with np.load(runtime/'rl_transitions.npz') as z:
        time=z['time'];lanes=z['lane'];vid=z['vid'];mask=z['mask']
    encoded=np.asarray([f['lane'] for f in frames],np.int32)
    for i,frame in enumerate(frames):
        at=np.flatnonzero(np.isclose(time,frame['time'],atol=1e-5,rtol=0))
        if len(at)!=1:raise ValueError('Fork lane frame missing from teacher replay')
        t=int(at[0]);slots={int(v):j for j,v in enumerate(vid[t]) if mask[t,j]}
        if len(slots)!=len(frame['ids']):raise ValueError('Fork lane population differs from teacher replay')
        for j,name in enumerate(frame['ids']):
            identity=identities.get(name);slot=slots.get(identity)
            if slot is None or encoded[i,j]!=lanes[t,slot]:
                raise ValueError('Fork lane identity differs from teacher replay')
    return np.where(encoded>=0,lookup[np.maximum(encoded,0)],-1)


def anchor_prefix(case,frames,interval_s,mode):
    """Recover the observed teacher prefix; never reset a long trip at burn-in.

    Every requested frame is matched by time/entity and checked against the
    independently replayed fork observation. The feature extractor receives no
    observation later than the intervention, nor any paired outcome label.
    """
    from src.wmrl import causal_features as C
    done=json.loads((Path(case['source']).parent/'done.json').read_text())
    runtime=Path(done['pair'])/'controlled/runtime'
    registry=json.loads((runtime/'rl_vehicle_ids.json').read_text());lookup={name:i for i,name in enumerate(registry)}
    with np.load(runtime/'rl_transitions.npz') as z:
        cut=np.flatnonzero(np.isclose(z['time'],frames[-1]['time'],atol=1e-5,rtol=0))
        if len(cut)!=1:raise ValueError('Fork intervention missing from full teacher prefix')
        cut=int(cut[0])+1
        time=z['time'][:cut];raw=z['tokens'][:cut].astype(np.float32);mask=z['mask'][:cut]
        vid=z['vid'][:cut];ctrl=z['controllable'][:cut]
    if not np.allclose(np.diff(time),interval_s,atol=1e-4):raise ValueError('Fork prefix clock differs')
    if mode=='path_progress':
        from src.wmrl import path_progress as PP
        progress=PP.trajectory(raw,mask,vid,interval_s);frame,slot=np.nonzero(mask)
        f=dict(frame=frame,ids=vid[frame,slot],history=progress[frame,slot])
    else:
        extract=C.signed_trajectory_prefix_features if mode=='signed' else C.rich_trajectory_prefix_features if mode=='rich' else C.trajectory_prefix_features
        f=extract(raw,mask,vid,ctrl,interval_s)
    sparse={(int(t),int(v)):h for t,v,h in zip(f['frame'],f['ids'],f['history'])}
    result=np.zeros((len(frames),N,f['history'].shape[-1]),np.float32)
    for i,frame in enumerate(frames):
        index=np.flatnonzero(np.isclose(time,frame['time'],atol=1e-5,rtol=0))
        if len(index)!=1:raise ValueError('Fork burn-in frame missing from teacher prefix')
        t=int(index[0]);slots={int(v):j for j,v in enumerate(vid[t]) if mask[t,j]}
        if len(frame['ids'])!=len(slots):raise ValueError('Fork and teacher prefix populations differ')
        for j,name in enumerate(frame['ids']):
            identity=lookup[name];k=slots[identity]
            if not np.allclose(raw[t,k],frame['x'][j],atol=1e-6) or ctrl[t,k]!=frame['ctrl'][j]:
                raise ValueError('Fork observation differs from full teacher prefix')
            result[i,j]=sparse[(t,identity)]
    return result
