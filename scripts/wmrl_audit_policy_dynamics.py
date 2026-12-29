#!/usr/bin/env python3
"""Audit dynamics on a complete learned-policy validation domain.

This is a separate domain audit, never a replacement for the original R2 gate.
The constant comparator is fit only to the specified training replay. All
measured ICV frames, including failed trips, contribute to that median.
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse,csv,hashlib,json,multiprocessing as mp,os,pickle,shutil,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE','false')
import numpy as np
from src.wmrl import sequence_data as D,causal_rewards as C,rssm as M
from src.wmrl.obs import RL_FEATURES

TRAIN=set(range(1001,1025))|set(range(1049,1061));VAL=set(range(1061,1073))


def training_label_counts(path):
    path=Path(path);runtime=path/'controlled/runtime'
    if not json.loads((path/'paired_comparison.json').read_text())['eligible_for_aggregate']:
        raise ValueError('Invalid training pair')
    registry=json.loads((runtime/'rl_vehicle_ids.json').read_text())
    with np.load(runtime/'rl_transitions.npz') as z:
        ids=z['vid'][z['mask']];counts=np.bincount(ids,minlength=len(registry))
    with (path/'paired_vehicle_deltas.csv').open() as f:
        labels={r['vehicle_id']:np.float16(float(r['time_loss_delta'])) for r in csv.DictReader(f) if r['vehicle_type']=='ICV'}
    return [(float(labels[name]),int(counts[i])) for i,name in enumerate(registry) if name in labels and counts[i]]


def weighted_median(rows):
    x,w=np.asarray(rows).T;order=np.argsort(x);x=x[order];counts=np.cumsum(w[order],dtype=np.int64)
    # Match np.median on the expanded float16 sequence targets, including even N.
    n=int(counts[-1]);return float((x[np.searchsorted(counts,(n-1)//2+1)]+x[np.searchsorted(counts,n//2+1)])/2)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data',type=Path,required=True);ap.add_argument('--constant-replay',type=Path,required=True)
    ap.add_argument('--model',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    paths=sorted({p for pattern in ('*/f*/penetration_*/seed_*','f*/penetration_*/seed_*')
                  for p in a.constant_replay.glob(pattern) if int(p.name.split('_')[1]) in TRAIN})
    if len(paths) not in (864,1728) or {int(p.name.split('_')[1]) for p in paths}!=TRAIN:
        raise ValueError('Full 36-seed training comparator pool required')
    a.output.mkdir(parents=True)
    save=lambda n,v:(a.output/n).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
    model_bytes=a.model.read_bytes();model=pickle.loads(model_bytes)
    protocol=dict(model_sha256=hashlib.sha256(model_bytes).hexdigest(),data=str(a.data.resolve()),
        constant_replay=str(a.constant_replay.resolve()),training_episodes=len(paths),validation_episodes=288,
        validation_seeds=sorted(VAL),batches=96,seed=19021,validation_is_blind=False,
        scope='new-policy R2 diagnostic and original conditional fixed-start-entity physical metrics; not formal acceptance',
        code_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in [Path(__file__),*sorted((ROOT/'src/wmrl').glob('*.py'))]})
    save('protocol.json',protocol)
    for name in protocol['code_sha256']:
        dest=a.output/'code_snapshot'/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,dest)
    with ProcessPoolExecutor(6,mp_context=mp.get_context('spawn')) as pool:
        rows=[item for result in pool.map(training_label_counts,paths,chunksize=4) for item in result]
    constant=weighted_median(rows);save('training_constant.json',dict(value=constant,frames=sum(r[1] for r in rows)))
    print(json.dumps(dict(event='training_constant',value=constant)),flush=True)
    import jax,jax.numpy as jnp
    from src.wmrl import rssm_training as T
    if not any(d.platform=='gpu' for d in jax.devices()):raise RuntimeError('GPU required')
    val=D.load([a.data],seeds=VAL,interval_s=.4)
    if len(val)!=288 or {e['seed'] for e in val}!=VAL:raise ValueError('Complete policy validation required')
    p=jax.tree.map(jnp.asarray,model['params'])
    evaluate=T.evaluator(jnp.asarray(model['mean']),jnp.asarray(model['scale']),model['modulator'],.4,diagnostics=True)
    rng=np.random.default_rng(19021);preds=[];truths=[];scores=[];errors=[];features=[];population=[]
    for i in range(96):
        b=D.sample(val,rng,8,32,history_length=32,causal_history=C.history_mode(p),arrival_context=M.uses_lane_geometry(p),path_progress=M.uses_path_progress(p))
        aux,err,diag=jax.device_get(evaluate(p,b,jax.random.key(19021+i)))
        keep=(b['has']>0)&((b['x'][...,12]+b['x'][...,13])>.5);keep[:4]=False
        preds.append(aux[...,:2][keep]*5);truths.append(b['y'][keep]);scores.append(aux[...,2][keep])
        errors.append(err);features.append(diag['features']);population.append(diag['population'])
        if (i+1)%24==0:print(json.dumps(dict(event='audit',batches=i+1)),flush=True)
    target=np.concatenate(truths);prediction=np.concatenate(preds);score=np.concatenate(scores);label=target.max(-1)>2
    report=dict(auc_over2_icv=T.auc(score,label),mae_tl_icv=float(np.abs(prediction[:,0]-target[:,0]).mean()),
        mae_tl_train_constant=float(np.abs(constant-target[:,0]).mean()),tokens=len(score),loser_tokens=int(label.sum()),
        open_loop_mse={str(k):dict(zip(('model','persistence','zero'),map(float,v))) for k,v in zip((1,5,20),np.mean(errors,0))},
        feature_mse={str(k):{name:dict(zip(('model','persistence'),map(float,v))) for name,v in zip(RL_FEATURES,values)}
                     for k,values in zip((1,5,20),np.mean(features,0))},
        population_sums=np.sum(population,0).tolist(),formal_acceptance_evaluated=False)
    report['domain_r2_pass']=report['auc_over2_icv']>=.75 and report['mae_tl_icv']<report['mae_tl_train_constant']
    report['one_and_five_step_below_persistence']=all(report['open_loop_mse'][str(k)]['model']<report['open_loop_mse'][str(k)]['persistence'] for k in (1,5))
    save('model_report.json',report);print(json.dumps({k:v for k,v in report.items() if k!='feature_mse'}),flush=True)


if __name__=='__main__':main()
