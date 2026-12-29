#!/usr/bin/env python3
"""Offline joint planner projection attribution; never a qualified rollout."""
from pathlib import Path
import argparse,hashlib,json,os,pickle,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE','false')
import numpy as np
from scripts.wmrl_planner_projection import project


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
        for label,is_held in [('fitting',False),('intervention_held',True)]:domains[str(root)+'/'+label]=[r for r in rows if (r['metadata']['seed'] in held)==is_held]
    paths=[Path(__file__),ROOT/'scripts/wmrl_planner_projection.py',*sorted((ROOT/'src/wmrl').glob('*.py'))]
    hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    report=dict(scope='All training-pool interventions; deterministic prior/shared posterior; joint projection of outputs only, NOT feedback rerollout or qualification',
        status='running',source_sha256=hashes,manifests=manifests,models={},model_updated=False,
        identity_source='Observed origin only; already model-departed output rows unchanged',
        requested_models=[str(p) for p in a.models],projection_connected_to_model=False,formal_acceptance_evaluated=False)
    @jax.jit
    def predict(p,b,mean,scale,key):return R.response_predictions(p,b,mean,scale,key,20,False,exact_projection_gradients=True)['raw']
    for path in a.models:
        data=path.read_bytes();wm=pickle.loads(data);result=dict(sha256=hashlib.sha256(data).hexdigest(),domains={})
        for domain,rows in domains.items():
            totals=dict(contexts=0,paired_contexts=0,original_state_sse=np.zeros(30),projected_state_sse=np.zeros(30),
                original_effect_sse=np.zeros(30),projected_effect_sse=np.zeros(30),max_state_error_increase=0.,changed_managed_threshold=0)
            for i in range(0,len(rows),4):
                b=R.sample(rows,np.arange(i,min(i+4,len(rows))))
                pred=np.asarray(predict(wm['params'],b,wm['mean'],wm['scale'],jax.random.key(19511+i))).astype(np.float64)
                scale=wm['scale'].astype(np.float64)
                icv=np.clip(b['prefix_x'][-1,...,12]+b['prefix_x'][-1,...,13],0,1)[None,None]
                fixed=project(pred,scale,icv,present=pred[...,12:15].sum(-1)>.5)
                truth=b['target_x'][1:21].astype(np.float64);alive=b['target_alive'][1:21]
                valid=b['prefix_mask'][-1][None,None]*alive;paired=b['prefix_mask'][-1][None]*alive[:,0]*alive[:,1]
                original=((pred-truth)/scale)**2;corrected=((fixed-truth)/scale)**2
                increase=((corrected-original).sum(-1)*valid).max(initial=0)
                if increase>1e-7:
                    ix=np.unravel_index(np.argmax((corrected-original).sum(-1)*valid),valid.shape)
                    failure=dict(model=str(path),domain=domain,batch_start=i,index=[int(j) for j in ix],increase=float(increase),
                        prediction=pred[ix].tolist(),projection=fixed[ix].tolist(),truth=truth[ix].tolist(),scale=scale.tolist(),
                        source_sha256=hashes)
                    a.output.with_suffix('.failure.json').write_text(json.dumps(failure,indent=2)+'\n')
                    raise ValueError('Projection increased weighted state error; evidence saved for target feasibility inspection')
                totals['max_state_error_increase']=max(totals['max_state_error_increase'],float(increase))
                totals['contexts']+=int(valid.sum());totals['paired_contexts']+=int(paired.sum())
                totals['changed_managed_threshold']+=int((((pred[...,12]>.5)!=(fixed[...,12]>.5))*valid).sum())
                for name,value in [('original_state_sse',original),('projected_state_sse',corrected)]:totals[name]+=(value*valid[...,None]).sum((0,1,2,3))
                delta=(truth[:,1]-truth[:,0])/scale
                for name,value in [('original_effect_sse',pred),('projected_effect_sse',fixed)]:
                    error=((value[:,1]-value[:,0])/scale-delta)**2
                    totals[name]+=(error*paired[...,None]).sum((0,1,2))
            result['domains'][domain]=dict(cases=len(rows),**{k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in totals.items()})
            print(json.dumps(dict(model=str(path),domain=domain,cases=len(rows))),flush=True)
        report['models'][str(path)]=result;a.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    if any(hashlib.sha256((ROOT/n).read_bytes()).hexdigest()!=h for n,h in hashes.items()):raise ValueError('Source changed')
    report['status']='complete';a.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':main()
