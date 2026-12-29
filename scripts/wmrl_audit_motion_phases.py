#!/usr/bin/env python3
"""Partition unchanged complete motion errors by observed approach/inside phase.

All4968 original response cases are retained and fitting/held are separate.
Wrong predicted departures still incur error for every truly live entity.
Partitions exactly reconstruct the original full-feature audit statistics.
"""
from pathlib import Path
import argparse,gc,json,os,pickle,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from src.wmrl import action_response as R
from scripts.wmrl_atomic_json import write
from scripts.wmrl_audit_reward_training_fit import sha
from scripts.wmrl_audit_response_features import accumulate


def phase_accumulate(totals,prediction,b,scale):
    truth=b['target_x'][1:21].astype(np.float64);pred=prediction.astype(np.float64)
    alive=b['target_alive'][1:21];inside=truth[...,18]>.5;initial=b['prefix_mask'][-1]
    roles={'all':initial,'icv':initial*np.clip(b['prefix_x'][-1,...,12]+b['prefix_x'][-1,...,13],0,1),
           'hdv':initial*b['prefix_x'][-1,...,14]}
    for scope,ix in [('all20',np.arange(20)),('H1',[0]),('H5',[4]),('H20',[19])]:
        absolute=((pred[ix]-truth[ix])/scale)[...,[15,16]]
        effect=(((pred[ix,1]-pred[ix,0])-(truth[ix,1]-truth[ix,0]))/scale)[...,[15,16]]
        zero=((truth[ix,1]-truth[ix,0])/scale)[...,[15,16]]
        for role,mask in roles.items():
            valid=mask[None,None]*alive[ix];paired=mask[None]*alive[ix,0]*alive[ix,1]
            for phase,choose in [('approach',~inside[ix]),('inside',inside[ix])]:
                item=totals.setdefault(scope+'/'+role+'/state/'+phase,dict(contexts=0,sse=np.zeros(2)))
                weight=valid*choose;item['contexts']+=float(weight.sum())
                item['sse']+=(absolute**2*weight[...,None]).sum((0,1,2,3))
            phases={'both_approach':~inside[ix,0]&~inside[ix,1],
                    'both_inside':inside[ix,0]&inside[ix,1],'mixed':inside[ix,0]!=inside[ix,1]}
            for phase,choose in phases.items():
                item=totals.setdefault(scope+'/'+role+'/effect/'+phase,dict(contexts=0,sse=np.zeros(2),zero_sse=np.zeros(2)))
                weight=paired*choose;item['contexts']+=float(weight.sum())
                item['sse']+=(effect**2*weight[...,None]).sum((0,1,2))
                item['zero_sse']+=(zero**2*weight[...,None]).sum((0,1,2))


def finalize(totals,original):
    for key,value in original.items():
        for kind,phases,field,count in [('state',('approach','inside'),'state_sse','contexts'),
                                      ('effect',('both_approach','both_inside','mixed'),'effect_sse','paired_contexts')]:
            items=[totals[key+'/'+kind+'/'+phase] for phase in phases]
            np.testing.assert_allclose(sum(r['sse'] for r in items),value[field][[15,16]],rtol=2e-12,atol=1e-12)
            if sum(r['contexts'] for r in items)!=value[count]:raise ValueError('Phase population incomplete')
            if kind=='effect':np.testing.assert_allclose(sum(r['zero_sse'] for r in items),value['zero_effect_sse'][[15,16]],rtol=2e-12,atol=1e-12)
    return {key:{field:v.tolist() if isinstance(v,np.ndarray) else v for field,v in value.items()} for key,value in totals.items()}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--protocol',type=Path,required=True);ap.add_argument('--models',type=Path,nargs='+',required=True)
    ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    if os.environ.get('JAX_PLATFORMS')!='cpu':raise ValueError('CPU diagnostic required')
    protocol=json.loads(a.protocol.read_text());held=set(protocol['response_held_training_seeds'])
    files=[Path(__file__),a.protocol,ROOT/'scripts/wmrl_atomic_json.py',ROOT/'scripts/wmrl_audit_reward_training_fit.py',
           ROOT/'scripts/wmrl_audit_response_features.py',*sorted((ROOT/'src/wmrl').glob('*.py')),*a.models]
    hashes={str(p.resolve()):sha(p) for p in files}
    result=dict(status='running',scope=__doc__,source_sha256=hashes,domains={},
        prediction='Complete deterministic prior/shared stochastic posterior, original per-domain key19511+i; no phase supplied to predictor',
        units='Squared error in original fixed normalized distance/speed coordinates; context-weighted diagnostic, not admission score',
        model_updated=False,formal_acceptance_evaluated=False)
    write(a.output,result)
    import jax
    @jax.jit
    def predict(p,b,mean,scale,key):return R.response_predictions(p,b,mean,scale,key,20,False,exact_projection_gradients=True)['raw']
    models={}
    for path in a.models:
        with path.open('rb') as f:models[str(path.resolve())]=pickle.load(f)
    cases=0
    for path in protocol['sources']['responses']+protocol['sources']['additional_training_responses']:
        rows,manifest=R.load(path,'train')
        if manifest!=protocol['response_manifest'][path]:raise ValueError('Original response population changed')
        cases+=len(rows)
        for label,is_held in [('fitting',False),('intervention_held',True)]:
            subset=[r for r in rows if (r['metadata']['seed'] in held)==is_held];domain=path+'/'+label
            result['domains'][domain]=dict(cases=len(subset),models={})
            for name,model in models.items():
                totals={};original={}
                for i in range(0,len(subset),4):
                    b=R.sample(subset,np.arange(i,min(i+4,len(subset))))
                    pred=np.asarray(predict(model['params'],b,model['mean'],model['scale'],jax.random.key(19511+i)))
                    phase_accumulate(totals,pred,b,model['scale']);accumulate(original,pred,b,model['scale'])
                result['domains'][domain]['models'][name]=dict(groups=finalize(totals,original),
                    original_full_population_statistics_reconstructed=True,scale=model['scale'][[15,16]].tolist())
                write(a.output,result);print(json.dumps(dict(domain=domain,model=name,cases=len(subset))),flush=True)
        del rows,subset;gc.collect()
    if cases!=4968:raise ValueError('Incomplete original response population')
    if any(sha(path)!=h for path,h in hashes.items()):raise ValueError('Frozen source/model changed')
    result.update(status='complete',cases=cases);write(a.output,result)


if __name__=='__main__':main()
