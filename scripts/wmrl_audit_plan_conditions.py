#!/usr/bin/env python3
"""Diagnose conditional planner fields without feeding target flags to a model."""
from pathlib import Path
import argparse,hashlib,json,os,pickle,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE','false')
import numpy as np


def accumulate(totals,pred,b,scale):
    truth=b['target_x'][1:21].astype(np.float64);pred=pred.astype(np.float64)
    valid=b['prefix_mask'][-1][None,None]*b['target_alive'][1:21]
    for name,field,flag in [('plan_delay',20,21),('ncf_overdue',25,26)]:
        y=truth[...,field];estimate=pred[...,field];prob=pred[...,flag]
        if np.max(np.abs(y[truth[...,flag]<.5]),initial=0)>1e-6:raise ValueError('Actual conditional field contract violated')
        for role,w in [('actual_absent',valid*(truth[...,flag]<.5)),('actual_present',valid*(truth[...,flag]>=.5))]:
            key=name+'/'+role
            values=np.array([w.sum(),(((estimate-y)/scale[field])**2*w).sum(),
                (((estimate*prob-y)/scale[field])**2*w).sum(),
                (((estimate*(prob>=.5)-y)/scale[field])**2*w).sum(),
                ((prob-truth[...,flag])**2*w).sum(),((np.abs(estimate)>1e-3)*(prob<.5)*w).sum()],np.float64)
            totals[key]=totals.get(key,np.zeros_like(values))+values
    totals['predicted_known_above_planned']=totals.get('predicted_known_above_planned',np.zeros(2))+[
        valid.sum(),(((pred[...,26]-pred[...,21])>1e-3)*valid).sum()]


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--models',type=Path,nargs='+',required=True);ap.add_argument('--responses',type=Path,nargs='+',required=True)
    ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    from src.wmrl import action_response as R
    import jax
    held={1006,1012,1018,1024,1054,1060};domains={};manifests={}
    for root in a.responses:
        rows,manifests[str(root)]=R.load(root,'train')
        for label,is_held in [('fitting',False),('intervention_held',True)]:
            domains[str(root)+'/'+label]=[r for r in rows if (r['metadata']['seed'] in held)==is_held]
    paths=[Path(__file__),*sorted((ROOT/'src/wmrl').glob('*.py'))]
    hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    report=dict(scope='All training-pool interventions, deterministic prior/shared posterior. Target flags only stratify metrics. Soft/hard masks use own predicted flags; offline output attribution, NOT rerolled forecasts or qualification.',
        source_sha256=hashes,manifests=manifests,models={},model_updated=False,formal_acceptance_evaluated=False,
        statistic_order=['contexts','original_standardized_sse','own_probability_mask_sse','own_binary_mask_sse','flag_brier_sum','nonzero_value_with_own_flag_below_half'])
    @jax.jit
    def predict(p,b,mean,scale,key):return R.response_predictions(p,b,mean,scale,key,20,False,exact_projection_gradients=True)['raw']
    for path in a.models:
        data=path.read_bytes();wm=pickle.loads(data);result=dict(sha256=hashlib.sha256(data).hexdigest(),domains={})
        for domain,rows in domains.items():
            totals={}
            for i in range(0,len(rows),4):
                b=R.sample(rows,np.arange(i,min(i+4,len(rows))))
                pred=np.asarray(predict(wm['params'],b,wm['mean'],wm['scale'],jax.random.key(19511+i)))
                accumulate(totals,pred,b,wm['scale'])
            result['domains'][domain]=dict(cases=len(rows),groups={k:v.tolist() for k,v in totals.items()})
            print(json.dumps(dict(model=str(path),domain=domain,cases=len(rows))),flush=True)
        report['models'][str(path)]=result;a.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    if any(hashlib.sha256((ROOT/n).read_bytes()).hexdigest()!=h for n,h in hashes.items()):raise ValueError('Source changed')


if __name__=='__main__':main()
