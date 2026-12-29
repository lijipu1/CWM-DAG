#!/usr/bin/env python3
"""Measure phase/continuous-position disagreement on all4968 fixed responses.

Reproduce the completed coordinate audit exactly, then classify existing raw
forecasts without changing or rerolling them. A hypothetical sign-based phase
uses only predicted known position outside the fixed0.4m cumulative motion-residual band.
All real-live origins remain in scoring, including false predicted departures.
No forecast input, model, gate or controller changes; not qualification.
"""
from pathlib import Path
import argparse,ast,gc,hashlib,json,os,pickle,sys,time
import numpy as np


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


def phase_counts(totals,prediction,truth,batch,band_m):
    initial=batch['prefix_mask'][-1];origin=batch['prefix_x'][-1]
    known=batch['prefix_progress'][-1,...,1]>.5
    alive=batch['target_alive'][1:21];inside=batch['target_x'][1:21,...,18]>.5
    phase=prediction['raw'][...,18]>.5;position=prediction['progress'][...,0]
    predicted_known=prediction['progress'][...,1]>.5
    # A fixed existing physical residual bound, not a data-selected threshold.
    eligible=known[None,None]&predicted_known&(np.abs(position)>band_m/100)
    implied=position>0
    hypothetical=np.where(eligible,implied,phase)
    measured_position=truth[...,0]
    measured_eligible=known[None,None]&(np.abs(measured_position)>band_m/100)
    roles={'all':initial,'icv':initial*np.clip(origin[...,12]+origin[...,13],0,1),'hdv':initial*origin[...,14]}
    quantities=dict(real_live=np.ones_like(alive),unknown_origin=np.broadcast_to(~known,alive.shape),
        known_predicted_deleted=known[None,None]&(~predicted_known),eligible=eligible,
        predicted_downstream_outside=eligible&implied&(~phase),predicted_upstream_inside=eligible&(~implied)&phase,
        original_phase_error=phase!=inside,hypothetical_phase_error=hypothetical!=inside,
        errors_corrected=eligible&(phase!=inside)&(hypothetical==inside),
        errors_introduced=eligible&(phase==inside)&(hypothetical!=inside),
        observed_coordinate_phase_disagreement=measured_eligible&((measured_position>0)!=inside),
        observed_coordinate_eligible=measured_eligible)
    for scope,ix in [('all20',np.arange(20)),('H1',[0]),('H5',[4]),('H20',[19])]:
        for role,mask in roles.items():
            valid=mask[None,None]*alive
            row=totals.setdefault(scope+'/'+role,{k:0. for k in quantities})
            for key,value in quantities.items():row[key]+=float((value[ix]*valid[ix]).sum())


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for n in ('code','reference','protocol','output'):ap.add_argument('--'+n,type=Path,required=True)
    a=ap.parse_args()
    for k,v in vars(a).items():setattr(a,k,v.resolve())
    if a.output.exists():raise FileExistsError(a.output)
    if os.environ.get('JAX_PLATFORMS')!='cpu':raise ValueError('CPU-only read-only diagnostic required')
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();load=lambda p:json.loads(Path(p).read_text())
    prior=load(a.reference);protocol=load(a.protocol)
    if prior['status']!='complete' or prior['cases']!=4968:raise ValueError('Completed full position audit required')
    if any(sha(p)!=h for p,h in prior['source_sha256'].items()):raise ValueError('Original completed input changed')
    original=Path(__file__).with_name('wmrl_audit_trained_paired_positions.py')
    functions=lambda p:{n.name:ast.dump(n) for n in ast.parse(p.read_text()).body if isinstance(n,ast.FunctionDef)}
    old,new=functions(original),functions(Path(__file__))
    if any(old[k]!=new[k] for k in ('observed_targets','accumulate','finalize')):raise ValueError('Original coordinate audit computation changed')
    files=[Path(__file__).resolve(),original,a.reference,a.protocol,*sorted((a.code/'src/wmrl').glob('*.py'))]
    hashes={str(p):sha(p) for p in files};result=dict(status='preparing',scope=__doc__,source_sha256=hashes,domains={},
        model_roles={r:prior['model_roles'][r] for r in ('parent','final')},coordinate_computation_ast_equal=True,
        fixed_band_m=.4,population_scope='all original real-live origins; known, predicted-deleted and unknown separately counted',
        hypothetical_scope='offline classification only, no rerollout or parameter update',model_updated=False,actor_trained=False,joint_qualified=False)
    def save():
        tmp=a.output.with_suffix('.tmp');tmp.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');tmp.replace(a.output)
    save()
    try:
        sys.path.insert(0,str(a.code))
        from src.wmrl import rssm as M,action_response as R,path_progress as PP
        import jax
        if not np.isclose(M.CUMULATIVE_DISTANCE_BOUND_M,.4,rtol=0,atol=0):raise ValueError('Original physical residual bound changed')
        models={}
        for p in result['model_roles'].values():
            model=pickle.loads(Path(p).read_bytes())
            if not M.uses_continuous_progress(model['params']):raise ValueError('Complete continuous-position model required')
            if prior['source_sha256'].get(p)!=sha(p):raise ValueError('Wrong fixed model')
            models[p]=model;hashes[p]=sha(p)
        @jax.jit
        def predict(p,b,mean,scale,key):
            value=R.response_predictions(p,b,mean,scale,key,20,False,exact_projection_gradients=True)
            return {name:value[name] for name in ('raw','progress')}
        held=set(protocol['response_held_training_seeds']);cases=0;result['status']='running';save()
        for source in protocol['sources']['responses']+protocol['sources']['additional_training_responses']:
            rows,manifest=R.load(source,'train',path_progress=True,exit_support=True)
            if manifest!=protocol['response_manifest'][source]:raise ValueError('Original case population changed')
            cases+=len(rows)
            for label,is_held in [('fitting',False),('intervention_held',True)]:
                subset=[r for r in rows if (r['metadata']['seed'] in held)==is_held]
                domain=source+'/'+label;expected=prior['domains'][domain]
                if len(subset)!=expected['cases']:raise ValueError('Original split changed')
                result['domains'][domain]=dict(cases=len(subset),models={})
                for name,model in models.items():
                    coordinates={};phases={}
                    for i in range(0,len(subset),4):
                        b=R.sample(subset,np.arange(i,min(i+4,len(subset))))
                        prediction=jax.device_get(predict(model['params'],b,model['mean'],model['scale'],jax.random.key(19511+i)))
                        truth=observed_targets(b,PP.advance)
                        accumulate(coordinates,prediction,truth,b);phase_counts(phases,prediction,truth,b,result['fixed_band_m'])
                    coordinates=finalize(coordinates)
                    def verify(got,reference):
                        if isinstance(got,dict):
                            if got.keys()!=reference.keys():raise ValueError('Coordinate accounting changed')
                            for k,v in got.items():verify(v,reference[k])
                        elif got is None:
                            if reference is not None:raise ValueError('Undefined coordinate changed')
                        else:np.testing.assert_allclose(got,reference,rtol=2e-6,atol=1e-7)
                    verify(coordinates,expected['models'][name])
                    for key,row in phases.items():
                        if row['original_phase_error']-row['errors_corrected']+row['errors_introduced']!=row['hypothetical_phase_error']:
                            raise ValueError('Missing phase-error accounting')
                        if row['real_live']!=coordinates[key]['contexts']:raise ValueError('Missing real-live population')
                    result['domains'][domain]['models'][name]=dict(original_coordinate_audit_reproduced=True,phase_counts=phases);save()
                    print(json.dumps(dict(domain=domain,model=name,cases=len(subset))),flush=True)
            del rows,subset;gc.collect()
        if cases!=4968 or any(sha(p)!=h for p,h in hashes.items()):raise ValueError('Incomplete population or frozen input changed')
        result.update(status='complete',cases=cases,finished_at=time.time());save()
    except BaseException as error:
        result.update(status='failed',error=repr(error));save();raise


if __name__=='__main__':main()
