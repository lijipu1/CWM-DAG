#!/usr/bin/env python3
"""Cache full old/new factual arrival supervision with explicit 36/12 splits."""
from pathlib import Path
import argparse,hashlib,json,sys,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from src.wmrl import arrivals as A
from src.wmrl.obs import validate_model_zones


def arrays(raw,mask,ids,ctrl):
    count,_,reappear=A.observed_counts(raw,mask,ids);rate=A.prefix_rates(count,.4)
    features=A.inputs(raw,mask,ctrl,rate).astype(np.float32);future=np.cumsum(np.r_[np.zeros((1,24),np.float32),count],axis=0)
    return dict(features=features[:-20],target=count[1:len(raw)-19],target20=future[21:]-future[1:-20],reappearances=reappear)


def extract(row):
    path=Path(row['path']);data=path.read_bytes();digest=hashlib.sha256(data).hexdigest()
    if row.get('sha256') and digest!=row['sha256']:raise ValueError('Frozen factual source changed')
    contract_path=path.parent/'rl_contract.json';contract=contract_path.read_bytes();validate_model_zones(json.loads(contract))
    with np.load(path) as z:
        if not np.allclose(np.diff(z['time']),.4,atol=1e-4):raise ValueError('Different observation clock')
        result=arrays(z['tokens'].astype(np.float32),z['mask'],z['vid'],z['controllable'])
    return dict(row,sha256=digest,contract_sha256=hashlib.sha256(contract).hexdigest(),**result)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--certificate',type=Path,required=True)
    ap.add_argument('--old-data',type=Path,required=True);ap.add_argument('--new-development',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True);ap.add_argument('--workers',type=int,default=2);a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    a.output.mkdir(parents=True);facts=json.loads(a.certificate.read_text());rows=[]
    train=set(range(1001,1025))|set(range(1049,1061));development=set(range(1061,1073))
    for row in facts['sources']:
        p=Path(row['path']);seed=int(p.parents[2].name.split('_')[1])
        if seed not in train:raise ValueError('Nontraining factual source')
        domain='old' if p.is_relative_to(a.old_data) else 'new'
        rows.append(dict(path=str(p),seed=seed,domain=domain,split='train',sha256=row['sha256']))
    for domain,root in [('old',a.old_data),('new',a.new_development)]:
        for p in sorted(root.rglob('rl_transitions.npz')):
            seed=int(p.parents[2].name.split('_')[1])
            if seed in development:rows.append(dict(path=str(p),seed=seed,domain=domain,split='development'))
    expected={'old_train':1728,'new_train':864,'old_development':576,'new_development':288}
    count={k:sum(r['domain']+'_'+r['split']==k for r in rows) for k in expected}
    if count!=expected or len({r['path'] for r in rows})!=len(rows):raise ValueError('Incomplete or duplicated full factual pool: '+str(count))
    files=[Path(__file__),*sorted((ROOT/'src/wmrl').glob('*.py'))]
    hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    values={k:[] for k in expected};sources=[]
    with ProcessPoolExecutor(a.workers,mp_context=mp.get_context('spawn')) as pool:
        for i,result in enumerate(pool.map(extract,rows,chunksize=2)):
            key=result['domain']+'_'+result['split'];values[key].append({n:result[n] for n in ('features','target','target20')})
            sources.append({n:v for n,v in result.items() if n not in ('features','target','target20')})
            if (i+1)%288==0:print(json.dumps(dict(episodes=i+1,total=len(rows))),flush=True)
    caches={}
    for key,data in values.items():
        path=a.output/(key+'.npz');combined={n:np.concatenate([r[n] for r in data]) for n in ('features','target','target20')}
        np.savez_compressed(path,**combined);caches[key]=dict(path=str(path),frames=len(combined['features']),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        data.clear();del combined
    if any(hashlib.sha256((ROOT/n).read_bytes()).hexdigest()!=h for n,h in hashes.items()):raise ValueError('Source changed')
    result=dict(status='complete',scope='All36 training/all12 reused development seeds, old and policy domains; development never enters gradient fitting',
        episodes=count,caches=caches,sources=sources,source_sha256=hashes,model_updated=False,formal_acceptance_evaluated=False)
    (a.output/'manifest.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(caches),flush=True)


if __name__=='__main__':main()
