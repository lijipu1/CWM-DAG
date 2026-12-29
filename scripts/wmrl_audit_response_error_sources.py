#!/usr/bin/env python3
"""Attribute complete-cohort motion errors to true and spurious responses.

Groups use future labels exclusively for offline reporting. Neither grouping
nor seed/ID values enter the complete graph-RSSM prediction or model selection.
This deterministic-prior diagnostic does not replace population admission.
"""
from pathlib import Path
import argparse,hashlib,json,os,pickle,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE','false')
import numpy as np


def accumulate(totals,prediction,batch):
    for h in (1,5,20):
        truth=(batch['target_x'][h,1]-batch['target_x'][h,0])[...,[15,16]].astype(np.float64)*[100,14]
        pred=(prediction[h-1,1]-prediction[h-1,0])[...,[15,16]].astype(np.float64)*[100,14]
        initial=batch['prefix_mask'][-1]
        valid=initial*batch['target_alive'][h,0]*batch['target_alive'][h,1]
        raw=batch['prefix_x'][-1]
        roles={'icv':np.clip(raw[...,12]+raw[...,13],0,1),'hdv':raw[...,14]}
        if not np.allclose((roles['icv']+roles['hdv'])*initial,initial):raise ValueError('Unaccounted initial vehicle type')
        for role,members in roles.items():
            for f,field in enumerate(('distance_m','speed_mps')):
                delta=truth[...,f];estimate=pred[...,f];error=estimate-delta
                bins={'exact_zero':delta==0,'small_nonzero':(np.abs(delta)>0)&(np.abs(delta)<=.1),'over_point1':np.abs(delta)>.1}
                for name,group in bins.items():
                    key=f'H{h}/{role}/{field}/{name}';w=valid*members*group
                    sums=np.array([w.sum(),(error**2*w).sum(),(delta**2*w).sum(),(estimate**2*w).sum(),
                        (estimate*delta*w).sum(),(np.abs(error)*w).sum(),(delta*w).sum(),(estimate*w).sum()],np.float64)
                    totals[key]=totals.get(key,np.zeros_like(sums))+sums


def finalize(totals):
    names=('contexts','squared_error','zero_squared_error','prediction_squared','prediction_truth_cross',
           'absolute_error','truth_sum','prediction_sum')
    result={}
    for key,v in sorted(totals.items()):
        row=dict(zip(names,v.tolist()));row['contexts']=int(v[0])
        row['mse']=v[1]/v[0] if v[0] else None
        row['ratio_to_zero']=v[1]/v[2] if v[2] else None
        np.testing.assert_allclose(v[1],v[2]+v[3]-2*v[4],rtol=1e-8,atol=1e-8)
        result[key]=row
    return result


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--models',type=Path,nargs='+',required=True)
    ap.add_argument('--responses',type=Path,nargs='+',required=True)
    ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    from src.wmrl import action_response as R
    import jax
    sources=[Path(__file__),*sorted((ROOT/'src/wmrl').glob('*.py'))]
    hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    held={1006,1012,1018,1024,1054,1060};domains={};manifests={}
    for root in a.responses:
        rows,manifests[str(root)]=R.load(root,'train')
        for name,is_held in [('fitting',False),('intervention_held',True)]:
            domains[str(root)+'/'+name]=[r for r in rows if (r['metadata']['seed'] in held)==is_held]
    report=dict(scope='All training-pool interventions; deterministic prior with shared stochastic posterior; pooled live-context attribution only',
        future_labels_used_only_for_reporting=True,formal_acceptance_evaluated=False,actor_trained=False,
        source_sha256=hashes,manifests=manifests,models={})
    @jax.jit
    def predict(p,b,mean,scale,key):return R.response_predictions(p,b,mean,scale,key,20,False,exact_projection_gradients=True)['raw']
    for path in a.models:
        data=path.read_bytes();model=pickle.loads(data)
        result=dict(sha256=hashlib.sha256(data).hexdigest(),domains={})
        for domain,rows in domains.items():
            totals={}
            for i in range(0,len(rows),4):
                b=R.sample(rows,np.arange(i,min(i+4,len(rows))))
                prediction=np.asarray(predict(model['params'],b,model['mean'],model['scale'],jax.random.key(19511+i)))
                accumulate(totals,prediction,b)
            result['domains'][domain]=dict(cases=len(rows),groups=finalize(totals))
            print(json.dumps(dict(model=str(path),domain=domain,cases=len(rows))),flush=True)
        report['models'][str(path)]=result
        a.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    if any(hashlib.sha256((ROOT/n).read_bytes()).hexdigest()!=h for n,h in hashes.items()):raise ValueError('Source changed')


if __name__=='__main__':main()
