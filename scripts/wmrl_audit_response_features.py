#!/usr/bin/env python3
"""Attribute unchanged full-state intervention errors to all observed features.

All initial entities with real live targets are scored, including wrongly
predicted departures. This is a training-pool diagnostic, never qualification.
"""
from pathlib import Path
import argparse,hashlib,json,os,pickle,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE','false')
import numpy as np
from src.wmrl.obs import RL_FEATURES


def accumulate(totals,prediction,b,scale):
    truth=b['target_x'][1:21].astype(np.float64);pred=prediction.astype(np.float64)
    initial=b['prefix_mask'][-1];alive=b['target_alive'][1:21]
    roles={'all':initial,'icv':initial*np.clip(b['prefix_x'][-1,...,12]+b['prefix_x'][-1,...,13],0,1),
           'hdv':initial*b['prefix_x'][-1,...,14]}
    for scope,ix in [('all20',np.arange(20)),('H1',[0]),('H5',[4]),('H20',[19])]:
        for role,mask in roles.items():
            valid=mask[None,None]*alive[ix];paired=mask[None]*alive[ix,0]*alive[ix,1]
            absolute=(pred[ix]-truth[ix])/scale
            actual=(truth[ix,1]-truth[ix,0])/scale;effect=(pred[ix,1]-pred[ix,0])/scale
            item=totals.setdefault(scope+'/'+role,dict(contexts=0,paired_contexts=0,
                state_sse=np.zeros(30),effect_sse=np.zeros(30),zero_effect_sse=np.zeros(30),
                common_mode_sse=np.zeros(30),differential_sse=np.zeros(30),paired_state_sse=np.zeros(30)))
            item['contexts']+=float(valid.sum());item['paired_contexts']+=float(paired.sum())
            item['state_sse']+=(absolute**2*valid[...,None]).sum((0,1,2,3))
            item['effect_sse']+=((effect-actual)**2*paired[...,None]).sum((0,1,2))
            item['zero_effect_sse']+=(actual**2*paired[...,None]).sum((0,1,2))
            # Compare both branches on exactly the same real-alive population.
            # An error shared by the two predictions cancels in their difference.
            common=(absolute[:,0]+absolute[:,1])/2
            differential=(absolute[:,1]-absolute[:,0])/2
            item['common_mode_sse']+=(common**2*paired[...,None]).sum((0,1,2))
            item['differential_sse']+=(differential**2*paired[...,None]).sum((0,1,2))
            item['paired_state_sse']+=((absolute[:,0]**2+absolute[:,1]**2)/2*paired[...,None]).sum((0,1,2))


def finalize(totals):
    result={}
    for k,v in totals.items():
        result[k]=dict(contexts=int(v['contexts']),paired_contexts=int(v['paired_contexts']),
            state_mse=(v['state_sse']/max(v['contexts'],1)).tolist(),
            effect_mse=(v['effect_sse']/max(v['paired_contexts'],1)).tolist(),
            zero_effect_mse=(v['zero_effect_sse']/max(v['paired_contexts'],1)).tolist(),
            common_mode_mse=(v['common_mode_sse']/max(v['paired_contexts'],1)).tolist(),
            differential_mse=(v['differential_sse']/max(v['paired_contexts'],1)).tolist(),
            paired_state_mse=(v['paired_state_sse']/max(v['paired_contexts'],1)).tolist())
        np.testing.assert_allclose(v['paired_state_sse'],v['common_mode_sse']+v['differential_sse'],rtol=2e-12,atol=1e-12)
        np.testing.assert_allclose(v['effect_sse'],4*v['differential_sse'],rtol=2e-12,atol=1e-12)
    return result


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
    report=dict(scope='All training-pool interventions, deterministic prior/shared stochastic posterior, pooled observed context averages; not original per-case selection or qualification',
        features=RL_FEATURES,source_sha256=hashes,manifests=manifests,models={},model_updated=False,formal_acceptance_evaluated=False)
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
            result['domains'][domain]=dict(cases=len(rows),groups=finalize(totals))
            print(json.dumps(dict(model=str(path),domain=domain,cases=len(rows))),flush=True)
        report['models'][str(path)]=result;a.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    if any(hashlib.sha256((ROOT/n).read_bytes()).hexdigest()!=h for n,h in hashes.items()):raise ValueError('Source changed')


if __name__=='__main__':main()
