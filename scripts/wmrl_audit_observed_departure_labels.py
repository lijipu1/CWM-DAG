#!/usr/bin/env python3
"""Inspect all recorded initial-cohort disappearances without loading model data.

Stream the exact4968 intervention cases and one teacher per verified origin.
Check reappearance, full token capacity, last observed phase, collisions and
final outcome availability before considering any censored exit supervision.
No disappearance is converted to a new label; a later completed trip alone
cannot prove why a vehicle was absent at an earlier instant. Counts describe
repeated windows/branches, not independent vehicles. No model or gate changes.
"""
from pathlib import Path
import argparse,hashlib,json
import numpy as np


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def inspect(branch):
    frames=branch['policy_forecast_trace']
    if len(frames)!=21 or not np.allclose(np.diff([f['time'] for f in frames]),.4,rtol=0,atol=1e-5):raise ValueError('Incomplete horizon')
    sets=[]
    for f in frames:
        mask=np.asarray(f['mask']);ids=f['ids']
        if len(mask)!=96 or len(ids)!=int(mask.sum()) or len(set(ids))!=len(ids) or not np.array_equal(np.flatnonzero(mask),np.arange(len(ids))):raise ValueError('Invalid token mapping')
        sets.append(set(ids))
    total=dict(branches=1,frames=21,full_capacity_frames=sum(len(s)==96 for s in sets),
        initial_entities=len(sets[0]),first_disappearances=0,reappearing_entities=0,
        last_observed_outside=0,absent_frame_at_capacity=0,collision_affected_branch_events=0,
        missing_final_outcomes=0,unfinished_final_outcomes=0,arrival_by_first_absence=0)
    examples=[]
    for name in frames[0]['ids']:
        missing=next((t for t in range(1,21) if name not in sets[t]),None)
        if missing is None:continue
        total['first_disappearances']+=1
        previous=frames[missing-1];slot=previous['ids'].index(name)
        flags=dict(reappearing_entities=any(name in s for s in sets[missing+1:]),
            last_observed_outside=previous['x'][slot][18]<=.5,
            absent_frame_at_capacity=len(sets[missing])==96,
            collision_affected_branch_events=bool(branch['collisions']),
            missing_final_outcomes=name not in branch['final_outcomes'],
            unfinished_final_outcomes=bool(branch['final_outcomes'].get(name,{}).get('unfinished',False)))
        outcome=branch['final_outcomes'].get(name,{})
        flags['arrival_by_first_absence']=outcome.get('arrival',float('inf'))<=frames[missing]['time']+1e-5
        for k,v in flags.items():total[k]+=int(v)
        # Store every ambiguity, not favorable examples or chosen vehicle IDs.
        if any(flags[k] for k in flags if k!='arrival_by_first_absence'):
            examples.append(dict(entity_index=slot,first_absent_step=missing,flags=flags))
    return total,examples,max(map(len,sets))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--protocol',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args();a.protocol=a.protocol.resolve()
    if a.output.exists():raise FileExistsError(a.output)
    protocol=json.loads(a.protocol.read_text());held=set(protocol['response_held_training_seeds'])
    hashes={str(p.resolve()):sha(p) for p in [Path(__file__),a.protocol]}
    result=dict(status='running',scope=__doc__,source_sha256=hashes,domains={},cases=0,origins=0,
        model_updated=False,new_supervision_added=False,development_used=False,blind_used=False)
    def save():
        tmp=a.output.with_suffix('.tmp');tmp.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');tmp.replace(a.output)
    save()
    try:
        for source,manifest in protocol['response_manifest'].items():
            cases=0
            for path,digest in manifest['source_sha256'].items():
                if sha(path)!=digest:raise ValueError('Verified intervention source changed')
                hashes[path]=digest;done_path=Path(path).parent/'done.json';hashes[str(done_path)]=sha(done_path)
                done=json.loads(done_path.read_text());seed=int(Path(done['pair']).name.split('_')[1])
                if not all(done['validation'].values()):raise ValueError('Unverified full intervention')
                domain=source+('/intervention_held' if seed in held else '/fitting')
                d=result['domains'].setdefault(domain,dict(origins=0,cases=0,unique_branches={},paired_case_branches={},max_occupancy=0,ambiguities=[]))
                with Path(path).open() as f:
                    for line in f:
                        record=json.loads(line);teachers=[r for r in record['branches'] if r['option']=='teacher']
                        if len(teachers)!=2 or {k:v for k,v in teachers[0].items() if k!='name'}!={k:v for k,v in teachers[1].items() if k!='name'}:raise ValueError('Teacher continuation differs')
                        branches=[r for r in record['branches'] if r['option']!='teacher']
                        cases+=len(branches);d['cases']+=len(branches);d['origins']+=1;result['origins']+=1
                        for index,branch in enumerate([teachers[0],*branches]):
                            counts,ambiguities,occupancy=inspect(branch);d['max_occupancy']=max(d['max_occupancy'],occupancy)
                            for k,v in counts.items():
                                d['unique_branches'][k]=d['unique_branches'].get(k,0)+v
                                d['paired_case_branches'][k]=d['paired_case_branches'].get(k,0)+v*(len(branches) if index==0 else 1)
                            if ambiguities:d['ambiguities'].append(dict(source=path,time=record['fork_time'],branch=branch['name'],events=ambiguities))
            if cases!=manifest['cases']:raise ValueError('Incomplete all-option case population')
            result['cases']+=cases;save();print(json.dumps(dict(source=source,cases=cases)),flush=True)
        if result['cases']!=4968:raise ValueError('Complete original4968 cases required')
        if any(sha(p)!=v for p,v in hashes.items()):raise ValueError('Frozen input changed')
        result['status']='complete';save()
        print(json.dumps(dict(cases=result['cases'],origins=result['origins'],domains=len(result['domains']))),flush=True)
    except BaseException as error:
        result.update(status='failed',error=repr(error));save();raise


if __name__=='__main__':main()
