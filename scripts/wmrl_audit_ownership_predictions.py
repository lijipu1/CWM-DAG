#!/usr/bin/env python3
"""Attribute ownership errors to entities observed handed back before rollout.

No output correction and no controller change. Future labels verify/report
irreversibility only; neither future flags nor vehicle IDs enter predictions.
"""
from pathlib import Path
import argparse,hashlib,json,os,pickle,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE','false')
import numpy as np


def accumulate(out,pred,b,scale):
    initial=b['prefix_mask'][-1];raw=b['prefix_x'][-1]
    for h in (1,5,20):
        truth=b['target_x'][h];prediction=pred[h-1]
        live=initial[None]*b['target_alive'][h]
        for name,role in [('all_icv',(raw[...,12]+raw[...,13])>.5),('observed_native',raw[...,13]>.5),('observed_managed',raw[...,12]>.5)]:
            w=live*role[None];key=f'H{h}/{name}'
            r=out.setdefault(key,dict(contexts=0,predicted_managed_over_half=0,truth_native_to_managed=0,
                state_sse=np.zeros(30),managed_prediction_sum=0.,managed_max=0.))
            r['contexts']+=int(w.sum());r['predicted_managed_over_half']+=int(((prediction[...,12]>.5)*w).sum())
            if name=='observed_native':r['truth_native_to_managed']+=int(((truth[...,12]>.5)*w).sum())
            r['state_sse']+=((((prediction-truth)/scale)**2)*w[...,None]).sum((0,1,2))
            r['managed_prediction_sum']+=float((prediction[...,12]*w).sum())
            r['managed_max']=max(r['managed_max'],float((prediction[...,12]*w).max(initial=0)))


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--models',nargs='+',type=Path,required=True)
    ap.add_argument('--responses',nargs='+',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    from src.wmrl import action_response as R
    import jax
    held={1006,1012,1018,1024,1054,1060};domains={};manifests={}
    for root in a.responses:
        rows,manifests[str(root)]=R.load(root,'train')
        for name,value in [('fitting',False),('intervention_held',True)]:domains[str(root)+'/'+name]=[r for r in rows if (r['metadata']['seed'] in held)==value]
    paths=[Path(__file__),*sorted((ROOT/'src/wmrl').glob('*.py'))]
    hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    report=dict(status='running',scope='All training-pool cases; observed-prefix ownership attribution, deterministic prior/shared posterior; no altered forecasts or qualification',
        models={},manifests=manifests,source_sha256=hashes,model_updated=False,formal_acceptance_evaluated=False)
    @jax.jit
    def predict(p,b,mean,scale,key):return R.response_predictions(p,b,mean,scale,key,20,False,exact_projection_gradients=True)['raw']
    for path in a.models:
        data=path.read_bytes();wm=pickle.loads(data);result=dict(sha256=hashlib.sha256(data).hexdigest(),domains={})
        for domain,rows in domains.items():
            out={}
            for i in range(0,len(rows),4):
                b=R.sample(rows,np.arange(i,min(i+4,len(rows))))
                pred=np.asarray(predict(wm['params'],b,wm['mean'],wm['scale'],jax.random.key(19511+i))).astype(np.float64)
                accumulate(out,pred,b,wm['scale'].astype(np.float64))
            result['domains'][domain]=dict(cases=len(rows),groups={k:{f:v.tolist() if isinstance(v,np.ndarray) else v for f,v in row.items()} for k,row in out.items()})
            print(json.dumps(dict(model=str(path),domain=domain,cases=len(rows))),flush=True)
        report['models'][str(path)]=result;a.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    if any(hashlib.sha256((ROOT/n).read_bytes()).hexdigest()!=h for n,h in hashes.items()):raise ValueError('Source changed')
    report['status']='complete';a.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':main()
