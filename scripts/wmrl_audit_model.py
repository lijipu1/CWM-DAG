#!/usr/bin/env python3
"""Recheck unchanged R2 and physical curriculum metrics for an assembled model."""
from pathlib import Path
import argparse,json,pickle,hashlib,sys,os,shutil
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE','false')
import numpy as np
from src.wmrl import sequence_data as D,causal_rewards as C,curriculum as U,rssm as M


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data',type=Path,nargs='+',required=True);ap.add_argument('--model',type=Path,required=True)
    ap.add_argument('--reference',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    a.output.mkdir(parents=True)
    save=lambda n,v:(a.output/n).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
    with a.model.open('rb') as f:model=pickle.load(f)
    reference=json.loads(a.reference.read_text())
    protocol=dict(model_sha256=hashlib.sha256(a.model.read_bytes()).hexdigest(),reference_sha256=hashlib.sha256(a.reference.read_bytes()).hexdigest(),
        batches=96,seed=19021,scope='original measured R2 and conditional fixed-start-entity physical forecasts',
        train_constant_mae='unchanged baseline from identical fixed validation windows; targets/counts must match',
        actor_trained=False,formal_acceptance_evaluated=False,
        code_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),*sorted((ROOT/'src/wmrl').glob('*.py'))]})
    save('protocol.json',protocol)
    for name in protocol['code_sha256']:
        path=a.output/'code_snapshot'/name;path.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,path)
    import jax,jax.numpy as jnp
    from src.wmrl import rssm_training as T
    if not any(d.platform=='gpu' for d in jax.devices()):raise RuntimeError('GPU required')
    evaluate=T.evaluator(jnp.asarray(model['mean']),jnp.asarray(model['scale']),model['modulator'],.4,diagnostics=True)
    val=D.load(a.data,seeds=set(range(1061,1073)),interval_s=.4)
    if len(val)!=576:raise ValueError('Complete validation pool required')
    p=jax.tree.map(jnp.asarray,model['params'])
    def audit(pool):
        rng=np.random.default_rng(19021);preds=[];truths=[];scores=[];errors=[];role=[]
        for i in range(96):
            b=D.sample(pool,rng,8,32,history_length=32,causal_history=C.history_mode(p),arrival_context=M.uses_lane_geometry(p),path_progress=M.uses_path_progress(p))
            aux,err,diag=jax.device_get(evaluate(p,b,jax.random.key(19021+i)))
            keep=(b['has']>0)&((b['x'][...,12]+b['x'][...,13])>.5);keep[:4]=False
            preds.append(aux[...,:2][keep]*5);truths.append(b['y'][keep]);scores.append(aux[...,2][keep]);errors.append(err);role.append(diag['reward_roles'])
        target=np.concatenate(truths);prediction=np.concatenate(preds);score=np.concatenate(scores);label=target.max(-1)>2
        counts,squared,zero=np.sum(role,axis=0)
        return dict(auc_over2_icv=T.auc(score,label),mae_tl_icv=float(np.abs(prediction[:,0]-target[:,0]).mean()),
            tokens=len(score),loser_tokens=int(label.sum()),reward_ratios=(squared/zero).tolist(),
            open_loop_mse={str(k):dict(zip(('model','persistence','zero'),map(float,v))) for k,v in zip((1,5,20),np.mean(errors,0))})
    report=audit(val)
    if (report['tokens'],report['loser_tokens'])!=(reference['tokens'],reference['loser_tokens']):raise ValueError('R2 validation cohort differs')
    report['mae_tl_train_constant']=reference['mae_tl_train_constant'];report['r2_pass']=U.r2_pass(report)
    easy=audit(U.stage1_pool(val));stage1,detail=U.gate(1,easy,[])
    report.update(stage1_pass=stage1,stage1_details=detail,stage1_report=easy,
        one_and_five_step_below_persistence=all(report['open_loop_mse'][str(k)]['model']<report['open_loop_mse'][str(k)]['persistence'] for k in (1,5)),
        actor_trained=False,formal_acceptance_evaluated=False)
    save('model_report.json',report);print(json.dumps(report),flush=True)


if __name__=='__main__':main()
