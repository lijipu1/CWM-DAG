#!/usr/bin/env python3
"""Check survival-floor gradients at recorded completed-trip departures.

Replay the same eight complete fitting batches/102-array parent with the original full-gradient interface. A source-only
loader guard avoids materializing unused cases; the untouched loader body,
complete selected cases and all original metrics are checked. Fitting scales
and p/q are reused from the frozen, fully verified4144-case proof. Future
arrival times identify diagnostic targets only and never enter forecasts.
No model update or new loss. Zero local derivatives do not mean every model
objective/earlier transition has zero gradient. This is not a population rate.
"""
from pathlib import Path
import argparse,ast,copy,gc,hashlib,json,os,pickle,sys
from functools import partial
import numpy as np


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for n in ('code','model','protocol','reference-probe','label-audit','output'):ap.add_argument('--'+n,type=Path,required=True)
    a=ap.parse_args()
    for k,v in vars(a).items():setattr(a,k,v.resolve())
    if a.output.exists():raise FileExistsError(a.output)
    if os.environ.get('JAX_PLATFORMS')!='cpu':raise ValueError('CPU-only diagnostic required')
    mem={l.split(':')[0]:int(l.split()[1]) for l in Path('/proc/meminfo').read_text().splitlines()}
    if mem['MemAvailable']/2**20<32:raise RuntimeError('Preserve32GiB starting host-memory margin')
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();load=lambda p:json.loads(Path(p).read_text())
    protocol=load(a.protocol);proof=load(a.reference_probe);labels=load(a.label_audit)
    if proof['status']!='complete' or len(proof['batches'])!=8 or proof['legacy_arrays_byte_equal']!=944:raise ValueError('Complete original8-batch proof required')
    if labels['status']!='complete' or labels['cases']!=4968:raise ValueError('Full original departure-label audit required')
    reference_protocols=[Path(p) for p in proof['source_sha256'] if p.endswith('/training/protocol.json')]
    if len(reference_protocols)!=1:raise ValueError('Unambiguous original full-pool protocol required')
    old_protocol=load(reference_protocols[0])
    changes={k for k in old_protocol.keys()|protocol.keys() if old_protocol.get(k)!=protocol.get(k)}
    if changes!={'code_sha256','common_position_balance_scope','common_position_gradient_balance','response_optimizer'}:raise ValueError('Full fitting statistics or original protocol changed')
    for d in (proof,labels):
        if any(sha(p)!=v for p,v in d['source_sha256'].items()):raise ValueError('Frozen preceding input changed')
    if protocol['parent_sha256']!=sha(a.model) or proof['source_sha256'].get(str(a.model))!=sha(a.model):raise ValueError('Same complete parent required')
    files=[Path(__file__).resolve(),a.model,a.protocol,a.reference_probe,a.label_audit,*sorted((a.code/'src/wmrl').glob('*.py'))]
    hashes={str(p):sha(p) for p in files};hashes.update(labels['source_sha256'])
    result=dict(status='loading',scope=__doc__,case_metadata_contract='Unmodified R.load metadata, exactly as the completed eight-batch reference; no trainer-only domain augmentation',source_sha256=hashes,batches=[],model_updated=False,new_loss_added=False,actor_trained=False,joint_qualified=False)
    def save():
        tmp=a.output.with_suffix('.tmp');tmp.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');tmp.replace(a.output)
    save()
    try:
        sys.path.insert(0,str(a.code))
        from src.wmrl import action_response as R,response_sampling as S,causal_rewards as C,exit_support as ES
        if Path(R.__file__).resolve()!=a.code/'src/wmrl/action_response.py':raise ValueError('Wrong frozen model source')
        # Select source files solely from the pre-existing eight batch identities.
        selected_sources={c['source'] for batch in proof['batches'] for c in batch['cases']}
        function=next(n for n in ast.parse(Path(R.__file__).read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='load')
        original=ast.dump(function,include_attributes=False)
        outer=next(n for n in function.body if isinstance(n,ast.For) and isinstance(n.target,ast.Name) and n.target.id=='path')
        guard=ast.parse("if str(path.parent/'forks.jsonl') not in _selected_source_paths: continue").body[0]
        outer.body.insert(0,guard);instrumented=copy.deepcopy(function);outer.body.pop(0)
        if ast.dump(function,include_attributes=False)!=original:raise ValueError('Original loader body changed')
        ns=dict(R.__dict__,_selected_source_paths=selected_sources)
        module=ast.fix_missing_locations(ast.Module(body=[instrumented],type_ignores=[]));exec(compile(module,str(Path(__file__))+'::selected_loader','exec'),ns)
        result.update(original_loader_ast_preserved_except_source_guard=True,selected_source_count=len(selected_sources),
            selected_loader_ast_sha256=hashlib.sha256(ast.dump(module,include_attributes=False).encode()).hexdigest())
        rows=[]
        for source,manifest in protocol['response_manifest'].items():
            pool,subset=ns['load'](source,'train',path_progress=True,exit_support=True)
            if any(manifest['source_sha256'].get(p)!=h for p,h in subset['source_sha256'].items()):raise ValueError('Selected source changed')
            rows.extend(pool)
        key=lambda meta:json.dumps(meta,sort_keys=True)
        mapping={key(r['metadata']):r for r in rows}
        if len(mapping)!=len(rows):raise ValueError('Nonunique complete case identity')
        import jax,jax.numpy as jnp
        sampling=protocol['response_sampling'];rng=np.random.default_rng(88433);batches=[];confirmed=[]
        records={}
        for path in selected_sources:
            for line in Path(path).read_text().splitlines():
                record=json.loads(line);records[(path,record['fork_time'])]=record
        for i,old in enumerate(proof['batches']):
            _,importance=S.sample(rng,4144,np.asarray(sampling['active_indices'],np.int32),8)
            chosen=[mapping[key(meta)] for meta in old['cases']]
            if [r['metadata'] for r in chosen]!=old['cases']:raise ValueError('Complete selected batch changed')
            b=R.sample(chosen,np.arange(8));b.update(sampling_importance=importance,loss_denominators=np.asarray(sampling['mean_denominators'],np.float32));batches.append(b)
            flags=np.zeros((20,2,8,96),np.float32)
            for bi,row in enumerate(chosen):
                meta=row['metadata'];record=records[(meta['source'],meta['time'])]
                branches=[next(v for v in record['branches'] if v['option']=='teacher'),next(v for v in record['branches'] if v['name']==meta['name'])]
                for arm,branch in enumerate(branches):
                    frames=branch['policy_forecast_trace'];sets=[set(f['ids']) for f in frames]
                    for slot,name in enumerate(frames[0]['ids']):
                        first=next((t for t in range(1,21) if name not in sets[t]),None)
                        if first is None:continue
                        outcome=branch['final_outcomes'].get(name,{})
                        arrival=outcome.get('arrival')
                        if arrival is not None and not outcome.get('unfinished',True) and arrival<=frames[first]['time']+1e-5:
                            if row['target_alive'][first,arm,slot]!=0:raise ValueError('Terminal mapping differs from complete loader')
                            flags[first-1,arm,bi,slot]=1
            confirmed.append(flags)
        del rows,pool,mapping,records,chosen;gc.collect()
        wm=pickle.loads(a.model.read_bytes());C.validate(wm['params']);p=jax.tree.map(jnp.asarray,wm['params'])
        if len(p)!=102:raise ValueError('Complete102-array model required')
        mean=jnp.asarray(wm['mean']);scale=jnp.asarray(wm['scale']);motion=np.asarray(protocol['motion_effect_normalization'],np.float32)
        path_scale=jnp.asarray(protocol['inside_path_effect_statistics']['scale'])
        # Expose the already-computed forecasts only as auxiliary return data;
        # preserve every original full-loss and full-gradient computation.
        fn=next(n for n in ast.parse(Path(R.__file__).read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='response_loss')
        original_loss_ast=ast.dump(fn,include_attributes=False);ret=fn.body[-1]
        if not isinstance(ret,ast.Return) or not isinstance(ret.value,ast.Tuple) or [n.id for n in ret.value.elts]!=['loss','metrics']:raise ValueError('Original response return contract changed')
        original_return=copy.deepcopy(ret.value)
        ret.value=ast.Tuple(elts=[ast.Name(id='loss',ctx=ast.Load()),ast.Tuple(elts=[ast.Name(id='metrics',ctx=ast.Load()),ast.Name(id='predictions',ctx=ast.Load())],ctx=ast.Load())],ctx=ast.Load())
        diag_fn=copy.deepcopy(fn);ret.value=original_return
        if ast.dump(fn,include_attributes=False)!=original_loss_ast:raise ValueError('Original loss computation changed')
        loss_ns=dict(R.__dict__);loss_module=ast.fix_missing_locations(ast.Module(body=[diag_fn],type_ignores=[]));exec(compile(loss_module,str(Path(__file__))+'::full_auxiliary_loss','exec'),loss_ns)
        def objective(p,b,key,diagnostic):
            module_loss=loss_ns['response_loss'] if diagnostic else R.response_loss
            kw=dict(absolute_motion_weight=1.,path_position_weight=1.,path_effect_scale=path_scale,path_common_weight=1.,phase_proposal_weight=1.)
            sl,sm=module_loss(p,b,mean,scale,key,20,True,protocol['motion_recovery'],motion,True,**kw)
            ml,mm=module_loss(p,b,mean,scale,key,20,False,protocol['motion_recovery'],motion,True,**kw)
            if diagnostic:
                sm,sp=sm;mm,mp=mm
                return .5*sl+.5*ml,({k:.5*sm[k]+.5*mm[k] for k in sm},mp,sp)
            return .5*sl+.5*ml,{k:.5*sm[k]+.5*mm[k] for k in sm}
        gradient=jax.jit(jax.value_and_grad(objective,has_aux=True),static_argnums=(3,))
        result.update(full_loss_ast_preserved_except_auxiliary_return=True,
            auxiliary_loss_ast_sha256=hashlib.sha256(ast.dump(loss_module,include_attributes=False).encode()).hexdigest(),legacy_arrays_byte_equal=0)
        derivative=jax.jit(jax.vmap(jax.grad(lambda log:-jnp.log(jnp.maximum(-jnp.expm1(log),1e-7)))))
        result['status']='probing';save()
        for i,(b,event) in enumerate(zip(batches,confirmed)):
            k=jax.random.key(88433+i)
            (loss,metrics),g=jax.device_get(gradient(p,b,k,False))
            for name,v in metrics.items():np.testing.assert_allclose(v,proof['batches'][i]['before'][name],rtol=2e-6,atol=1e-7)
            (dl,(dm,mean_forecast,sampled_forecast)),dg=jax.device_get(gradient(p,b,k,True))
            for got,expected in [(dl,loss),*[(dm[n],metrics[n]) for n in metrics],*[(dg[n],g[n]) for n in p]]:
                np.testing.assert_array_equal(got,expected);result['legacy_arrays_byte_equal']+=1
            draws={}
            for stochastic,pred in [(False,mean_forecast),(True,sampled_forecast)]:
                presence=pred['phase_presence'];logs=pred['log_alive'];lane=np.stack([b['prefix_lane'][-1]]*2)
                previous_raw=np.concatenate([np.stack([b['prefix_x'][-1]]*2)[None],pred['raw'][:-1]*presence[1:,...,None]])
                previous_progress=np.concatenate([np.stack([b['prefix_progress'][-1]]*2)[None],pred['progress'][:-1]])
                allowed=ES.possible(previous_raw,presence,np.broadcast_to(lane,presence.shape),previous_progress,np)
                increments=logs-np.concatenate([np.zeros_like(logs[:1]),logs[:-1]])
                np.testing.assert_allclose(increments[~allowed],0,rtol=0,atol=1e-10)
                ds=np.asarray(derivative(jnp.asarray(logs).reshape(-1))).reshape(logs.shape)
                whole=np.broadcast_to(b['prefix_mask'][-1],event.shape)
                confirmed_absent=np.cumsum(event,axis=0)>0
                actual_absent=whole*(1-b['target_alive'][1:21])
                if np.any(confirmed_absent & (b['target_alive'][1:21]>0)):raise ValueError('Confirmed arrival reappears')
                groups={'first_confirmed_arrival':event,'all_confirmed_absent':whole*confirmed_absent,'all_actual_absent':actual_absent}
                out={}
                for label,valid in groups.items():
                    measured=valid>0;closed=measured&(presence>0)&(~allowed);floor=measured&(ds==0)
                    out[label]=dict(contexts=int(measured.sum()),predicted_present_before=int((measured&(presence>0)).sum()),
                        exit_support_closed=int(closed.sum()),survival_floor_zero_derivative=int(floor.sum()),
                        support_closed_and_floor=int((closed&floor).sum()))
                draws['sampled' if stochastic else 'mean']=out
            row=dict(batch=i,original_metrics_reproduced=True,cases=proof['batches'][i]['cases'],draws=draws)
            result['batches'].append(row);save();print(json.dumps({k:v for k,v in row.items() if k!='cases'}),flush=True)
        result['summary']={label:{name:float(sum(r['draws'][mode][label][name] for r in result['batches'] for mode in ('mean','sampled'))/2) for name in result['batches'][0]['draws']['mean'][label]} for label in result['batches'][0]['draws']['mean']}
        if any(sha(p)!=v for p,v in hashes.items()):raise ValueError('Frozen diagnostic input changed')
        result['status']='complete';save();print(json.dumps(result['summary']),flush=True)
    except BaseException as error:
        result.update(status='failed',error=repr(error));save();raise


if __name__=='__main__':main()
