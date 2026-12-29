#!/usr/bin/env python3
"""Audit all4968 positions of the complete paired-position training experiment.

Evaluate the predeclared final/selected/parent models after the full4000 steps.
Keep the original deterministic-prior/shared-posterior coordinate protocol,
every real-live origin including false predicted departures, and all fitting
and held seed domains. Observed reconstructed targets never enter forecasts.
No checkpoint selection, target filtering, model update or qualification.
"""
from pathlib import Path
import argparse,gc,hashlib,json,os,pickle,sys,time
import numpy as np


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def observed_targets(batch,advance):
    memory=np.stack([batch['prefix_progress'][-1]]*2)
    rows=[]
    for raw,alive in zip(batch['target_x'][1:21],batch['target_alive'][1:21]):
        memory=advance(memory,raw,alive,.4,np)
        rows.append(memory)
    return np.stack(rows)


def accumulate(totals,prediction,truth,batch):
    actual=batch['target_x'][1:21];alive=batch['target_alive'][1:21]
    initial=batch['prefix_mask'][-1];known=batch['prefix_progress'][-1,...,1]
    origin=batch['prefix_x'][-1]
    roles={'all':initial,'icv':initial*np.clip(origin[...,12]+origin[...,13],0,1),
           'hdv':initial*origin[...,14]}
    # The prediction's known flag must not exclude an erroneously deleted car.
    error=(prediction['progress'][...,0].astype(np.float64)-truth[...,0])*100
    censored=(prediction['raw'][...,15].astype(np.float64)-actual[...,15])*100
    difference=error[:,1]-error[:,0]
    zero=(truth[:,1,...,0].astype(np.float64)-truth[:,0,...,0])*100
    inside=actual[...,18]>.5
    for scope,ix in [('all20',np.arange(20)),('H1',[0]),('H5',[4]),('H20',[19])]:
        for role,present in roles.items():
            valid=present[None,None]*alive[ix];measured=valid*known[None,None]
            base=totals.setdefault(scope+'/'+role,dict(contexts=0,unknown_contexts=0,groups={}))
            base['contexts']+=float(valid.sum());base['unknown_contexts']+=float((valid-measured).sum())
            for phase,choose in [('approach',~inside[ix]),('inside',inside[ix])]:
                weight=measured*choose;item=base['groups'].setdefault(phase,
                    dict(contexts=0,position_sse_m2=0,position_error_sum_m=0,censored_distance_sse_m2=0))
                item['contexts']+=float(weight.sum())
                item['position_sse_m2']+=float((error[ix]**2*weight).sum())
                item['position_error_sum_m']+=float((error[ix]*weight).sum())
                item['censored_distance_sse_m2']+=float((censored[ix]**2*weight).sum())
            pair=present[None]*alive[ix,0]*alive[ix,1]*known[None]
            for phase,choose in [('both_approach',~inside[ix,0]&~inside[ix,1]),
                                 ('both_inside',inside[ix,0]&inside[ix,1]),('mixed',inside[ix,0]!=inside[ix,1])]:
                weight=pair*choose;item=base['groups'].setdefault('effect_'+phase,
                    dict(contexts=0,position_effect_sse_m2=0,zero_effect_sse_m2=0))
                item['contexts']+=float(weight.sum())
                item['position_effect_sse_m2']+=float((difference[ix]**2*weight).sum())
                item['zero_effect_sse_m2']+=float((zero[ix]**2*weight).sum())


def finalize(totals):
    for row in totals.values():
        if sum(row['groups'][name]['contexts'] for name in ('approach','inside'))+row['unknown_contexts']!=row['contexts']:
            raise ValueError('Missing observed population in coordinate partition')
        for group in row['groups'].values():
            if 'position_sse_m2' in group:
                n=group['contexts'];group['position_rmse_m']=(group['position_sse_m2']/n)**.5 if n else None
                group['position_bias_m']=group['position_error_sum_m']/n if n else None
            else:
                z=group['zero_effect_sse_m2'];group['effect_to_zero']=group['position_effect_sse_m2']/z if z else None
    return totals


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--code',type=Path,required=True);ap.add_argument('--state',type=Path,required=True)
    ap.add_argument('--protocol',type=Path,required=True);ap.add_argument('--models',type=Path,nargs='+',required=True)
    ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    if os.environ.get('JAX_PLATFORMS')!='cpu':raise ValueError('CPU-only diagnostic required')
    protocol=json.loads(a.protocol.read_text());held=set(protocol['response_held_training_seeds'])
    files=[Path(__file__).resolve(),a.protocol,*sorted((a.code/'src/wmrl').glob('*.py'))]
    hashes={str(p.resolve()):sha(p) for p in files}
    execution=json.loads(a.state.read_text())
    if not execution.get('equal_total_budget_complete_model_comparison') or execution['steps']!=4000:
        raise ValueError('Predeclared full paired-position training required')
    for path in sorted((a.code/'src/wmrl').glob('*.py')):
        if execution['source_sha256'].get(str(path.resolve()))!=sha(path):raise ValueError('Frozen training inference source differs')
    result=dict(status='waiting_for_complete_training',scope=__doc__,source_sha256=hashes,domains={},
        state_file=str(a.state.resolve()),models=[str(p.resolve()) for p in a.models],
        forecast='complete deterministic prior/shared stochastic posterior; original per-domain key19511+i',
        coordinate_target='observed-frame two-substep reconstruction, not an independently measured future coordinate',
        model_updated=False,formal_acceptance_evaluated=False)
    def save():
        tmp=a.output.with_suffix('.tmp');tmp.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');tmp.replace(a.output)
    save()
    try:
        deadline=time.monotonic()+10*3600
        while True:
            state=json.loads(a.state.read_text())
            if state['status']=='failed':raise RuntimeError('Preceding training or audit failed')
            if state.get('stage') in ('independent_audits','complete'):break
            if time.monotonic()>deadline:raise TimeoutError('Full training has not completed')
            time.sleep(5)
        execution=json.loads(a.state.read_text())
        expected={execution['model_roles'][name] for name in ('final','selected','parent')}
        if set(map(lambda p:str(p.resolve()),a.models))!=expected:
            raise ValueError('All predeclared final/selected/parent models must be evaluated')
        result['training_models_sha256']=execution['models_sha256']
        result['model_roles']={k:execution['model_roles'][k] for k in ('final','selected','parent')}
        sys.path.insert(0,str(a.code.resolve()))
        from src.wmrl import rssm as M,action_response as R,path_progress as PP
        import jax
        models={}
        for path in a.models:
            model=pickle.loads(path.read_bytes())
            if not M.uses_path_progress(model['params']):raise ValueError('Complete v13 checkpoint required')
            if execution['models_sha256'].get(str(path.resolve()))!=sha(path):raise ValueError('Model is not a predeclared complete training comparison member')
            models[str(path.resolve())]=model;hashes[str(path.resolve())]=sha(path)
        @jax.jit
        def predict(p,b,mean,scale,key):
            value=R.response_predictions(p,b,mean,scale,key,20,False,exact_projection_gradients=True)
            return {name:value[name] for name in ('raw','progress')}
        result['status']='running';save();cases=0
        for source in protocol['sources']['responses']+protocol['sources']['additional_training_responses']:
            rows,manifest=R.load(source,'train',path_progress=True,exit_support=True)
            if manifest!=protocol['response_manifest'][source]:raise ValueError('Full response manifest changed')
            cases+=len(rows)
            for label,is_held in [('fitting',False),('intervention_held',True)]:
                subset=[r for r in rows if (r['metadata']['seed'] in held)==is_held]
                domain=source+'/'+label;result['domains'][domain]=dict(cases=len(subset),models={})
                for name,model in models.items():
                    totals={}
                    for i in range(0,len(subset),4):
                        b=R.sample(subset,np.arange(i,min(i+4,len(subset))))
                        prediction=jax.device_get(predict(model['params'],b,model['mean'],model['scale'],jax.random.key(19511+i)))
                        target=observed_targets(b,PP.advance);accumulate(totals,prediction,target,b)
                    result['domains'][domain]['models'][name]=finalize(totals);save()
                    print(json.dumps(dict(domain=domain,model=name,cases=len(subset))),flush=True)
            del rows,subset;gc.collect()
        if cases!=4968:raise ValueError('Incomplete original case pool')
        if any(sha(p)!=h for p,h in hashes.items()):raise ValueError('Fixed diagnostic input changed')
        result.update(status='complete',cases=cases,finished_at=time.time());save()
    except BaseException as error:
        result.update(status='failed',error=repr(error));save();raise


if __name__=='__main__':main()
