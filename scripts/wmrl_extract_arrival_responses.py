#!/usr/bin/env python3
"""Extract causally indexed paired boundary-arrival supervision from verified forks.

Every training intervention remains included. At t, features contain only the
observed branch state and arrival history through t; next arrivals are targets.
The empirical entry-state bank and all model parameters remain untouched.
"""
from pathlib import Path
import argparse,hashlib,json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from src.wmrl import arrivals as A


def branch_examples(branch,initial_rate,observed_ids):
    frames=branch['policy_forecast_trace'];rate=np.array(initial_rate,np.float32,copy=True);seen=set(observed_ids)
    features=[];targets=[]
    if len(frames)!=21:raise ValueError('Complete H20 branch required')
    if not set(frames[0]['ids'])<=seen:raise ValueError('Incomplete observed origin identity ledger')
    for t in range(20):
        f=frames[t];raw=np.asarray(f['x'],np.float32);mask=np.asarray(f['mask'],np.float32);ctrl=np.asarray(f['ctrl'],np.float32)
        features.append(A.inputs(raw,mask,ctrl,rate).astype(np.float32))
        following=frames[t+1];names=following['ids']
        if len(names)!=len(set(names)):raise ValueError('Repeated live identity')
        slots=[i for i,name in enumerate(names) if name not in seen]
        count=np.zeros(24,np.float32)
        np.add.at(count,A.groups(np.asarray(following['x'],np.float32)[slots]),1)
        targets.append(count);seen.update(names)
        rate=A.update_rate(rate,count,.4).astype(np.float32)
    return np.stack(features),np.stack(targets)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--responses',nargs='+',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    a.output.mkdir(parents=True)
    from src.wmrl import action_response as R
    rows=[];manifests={}
    for root in a.responses:
        cases,manifests[str(root)]=R.load(root,'train')
        for c in cases:c['metadata']['domain']=str(root)
        rows.extend(cases)
    groups={}
    for row in rows:groups.setdefault((row['metadata']['source'],row['metadata']['time']),[]).append(row)
    files=[Path(__file__),*sorted((ROOT/'src/wmrl').glob('*.py'))]
    hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    x=[];y=[];metadata=[];prefix_sources={};held={1006,1012,1018,1024,1054,1060}
    for g,((source,at),cases) in enumerate(sorted(groups.items())):
        record=next(v for v in map(json.loads,Path(source).read_text().splitlines()) if v['fork_time']==at)
        done=json.loads((Path(source).parent/'done.json').read_text());runtime=Path(done['pair'])/'controlled/runtime'
        replay=runtime/'rl_transitions.npz';registry_path=runtime/'rl_vehicle_ids.json'
        registry=json.loads(registry_path.read_text())
        prefix_sources[str(replay)]=hashlib.sha256(replay.read_bytes()).hexdigest()
        prefix_sources[str(registry_path)]=hashlib.sha256(registry_path.read_bytes()).hexdigest()
        with np.load(replay) as z:
            end=int(np.flatnonzero(np.isclose(z['time'],at,rtol=0,atol=1e-5))[0])+1
            raw=z['tokens'][:end];mask=z['mask'][:end];ids=z['vid'][:end]
            counts,_,_=A.observed_counts(raw,mask,ids);rate=A.prefix_rates(counts,.4)[-1]
            seen={registry[int(i)] for i in np.unique(ids[mask>0])}
        teacher=next(v for v in record['branches'] if v['option']=='teacher');branches={v['name']:v for v in record['branches']}
        tx,ty=branch_examples(teacher,rate,seen)
        for row in cases:
            bx,by=branch_examples(branches[row['metadata']['name']],rate,seen)
            x.append(np.stack([tx,bx],axis=1));y.append(np.stack([ty,by],axis=1));metadata.append(row['metadata'])
        if (g+1)%24==0:print(json.dumps(dict(groups=g+1,total=len(groups),cases=len(x))),flush=True)
    features=np.stack(x);target=np.stack(y);is_held=np.array([r['seed'] in held for r in metadata])
    cache=a.output/'paired_arrivals.npz'
    with cache.open('wb') as f:np.savez_compressed(f,features=features,target=target,held=is_held)
    if any(hashlib.sha256((ROOT/n).read_bytes()).hexdigest()!=h for n,h in hashes.items()):raise ValueError('Source changed')
    report=dict(status='complete',scope='All verified training forks, causal branch-state and observed-prefix rate features; future counts only targets',
        cases=len(x),fitting=int((~is_held).sum()),held=int(is_held.sum()),features=list(features.shape),targets=list(target.shape),
        changed_one_step_case_times=int(np.any(target[:,:,0]!=target[:,:,1],axis=-1).sum()),
        changed_cumulative_cases=int(np.any(target[:,:,0].sum(1)!=target[:,:,1].sum(1),axis=-1).sum()),
        manifests=manifests,metadata=metadata,prefix_sources_sha256=prefix_sources,source_sha256=hashes,
        cache_sha256=hashlib.sha256(cache.read_bytes()).hexdigest(),model_updated=False,formal_acceptance_evaluated=False)
    (a.output/'manifest.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:report[k] for k in ('cases','fitting','held','features','changed_one_step_case_times','changed_cumulative_cases')}),flush=True)


if __name__=='__main__':main()
