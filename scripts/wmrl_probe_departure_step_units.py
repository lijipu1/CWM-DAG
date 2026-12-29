#!/usr/bin/env python3
"""Test complete departure supervision with fixed physical-step units.

Preserve the original eight batches, full-pool p/q and scales, all102 model
arrays, exact recurrence, both prior modes, masks and common-position-balanced
Adam. Compare default-off against the frozen implementation byte for byte.
No candidate weights are saved; local updates do not establish generalization.
"""
from pathlib import Path
import argparse,ast,copy,gc,hashlib,importlib.util,json,os,pickle,sys,time
import numpy as np


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for n in ('code','reference-code','model','protocol','reference-probe','preflight','label-audit','wait-state','output'):
        ap.add_argument('--'+n,type=Path,required=True)
    a=ap.parse_args()
    for k,v in vars(a).items():setattr(a,k,v.resolve())
    if a.output.exists():raise FileExistsError(a.output)
    if os.environ.get('JAX_PLATFORMS')!='cpu':raise ValueError('CPU-only diagnostic required')
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();load=lambda p:json.loads(Path(p).read_text())
    protocol=load(a.protocol);proof=load(a.reference_probe);preflight=load(a.preflight);labels=load(a.label_audit)
    if proof['status']!='complete' or len(proof['batches'])!=8 or proof['legacy_arrays_byte_equal']!=944:raise ValueError('Complete original8-batch proof required')
    if preflight['status']!='complete' or preflight['tests_passed']!=7:raise ValueError('Complete preservation preflight required')
    if labels['status']!='complete' or labels['cases']!=4968:raise ValueError('Full observed-label audit required')
    previous=[Path(p) for p in proof['source_sha256'] if p.endswith('/training/protocol.json')]
    if len(previous)!=1:raise ValueError('Unambiguous full-pool reference protocol required')
    reference=load(previous[0])
    changes={k for k in reference.keys()|protocol.keys() if reference.get(k)!=protocol.get(k)}
    if changes!={'code_sha256','common_position_balance_scope','common_position_gradient_balance','response_optimizer'}:raise ValueError('Original data/protocol changed')
    for d in (proof,preflight,labels):
        if any(sha(p)!=v for p,v in d['source_sha256'].items()):raise ValueError('Frozen preceding input changed')
    if protocol['parent_sha256']!=sha(a.model) or proof['source_sha256'].get(str(a.model))!=sha(a.model):raise ValueError('Same complete parent required')
    files=[Path(__file__).resolve(),a.model,a.protocol,a.reference_probe,a.preflight,a.label_audit,
           a.reference_code/'src/wmrl/action_response.py',a.code/'scripts/wmrl_adapt_action_dynamics.py',
           *sorted((a.code/'src/wmrl').glob('*.py'))]
    hashes={str(p):sha(p) for p in files};hashes.update(labels['source_sha256'])
    result=dict(status='waiting_for_finite_update_probe_and_memory',scope=__doc__,source_sha256=hashes,
        wait_state=str(a.wait_state),batches=[],legacy_arrays_byte_equal=0,forecast_arrays_checked=0,
        forecast_arrays_byte_equal=0,model_updated=False,weights_exported=False,actor_trained=False,joint_qualified=False,departure_weight=.2,departure_distance_unit_m=6.72)
    def save():
        tmp=a.output.with_suffix('.tmp');tmp.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');tmp.replace(a.output)
    save()
    try:
        deadline=time.monotonic()+10*3600
        while True:
            state=load(a.wait_state)
            if state['status']=='failed':raise RuntimeError('Preceding diagnostic failed; review before starting another')
            mem={l.split(':')[0]:int(l.split()[1]) for l in Path('/proc/meminfo').read_text().splitlines()}
            if state['status']=='complete' and mem['MemAvailable']/2**20>=45:break
            if time.monotonic()>deadline:raise TimeoutError('Resource/diagnostic wait exceeded')
            time.sleep(10)
        if any(sha(p)!=v for p,v in hashes.items()):raise ValueError('Frozen input changed while waiting')
        hashes[str(a.wait_state)]=sha(a.wait_state)
        sys.path.insert(0,str(a.code))
        from src.wmrl import action_response as R,response_sampling as S,causal_rewards as C,rssm_training as T,confirmed_departure as CD
        from scripts.wmrl_adapt_action_dynamics import mask_joint_hdv_graph_gradients,common_position_task_values,balance_common_position_gradients
        if Path(R.__file__).resolve()!=a.code/'src/wmrl/action_response.py':raise ValueError('Wrong model source')
        # Load complete cases only from already selected source files. The full
        # population statistics remain fixed to the verified4144-case proof.
        selected_sources={c['source'] for batch in proof['batches'] for c in batch['cases']}
        function=next(n for n in ast.parse(Path(R.__file__).read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='load')
        original=ast.dump(function,include_attributes=False)
        outer=next(n for n in function.body if isinstance(n,ast.For) and isinstance(n.target,ast.Name) and n.target.id=='path')
        outer.body.insert(0,ast.parse("if str(path.parent/'forks.jsonl') not in _selected_source_paths: continue").body[0])
        instrumented=copy.deepcopy(function);outer.body.pop(0)
        if ast.dump(function,include_attributes=False)!=original:raise ValueError('Original loader changed')
        ns=dict(R.__dict__,_selected_source_paths=selected_sources)
        module=ast.fix_missing_locations(ast.Module(body=[instrumented],type_ignores=[]))
        exec(compile(module,str(Path(__file__))+'::selected_loader','exec'),ns)
        result.update(status='loading',original_loader_ast_preserved_except_source_guard=True,
            selected_source_count=len(selected_sources),selected_loader_ast_sha256=hashlib.sha256(ast.dump(module,include_attributes=False).encode()).hexdigest());save()
        rows=[]
        for source,manifest in protocol['response_manifest'].items():
            pool,subset=ns['load'](source,'train',path_progress=True,exit_support=True)
            if any(manifest['source_sha256'].get(p)!=h for p,h in subset['source_sha256'].items()):raise ValueError('Source changed')
            rows.extend(pool)
        key=lambda meta:json.dumps(meta,sort_keys=True)
        mapping={key(r['metadata']):r for r in rows}
        if len(mapping)!=len(rows):raise ValueError('Nonunique case identity')
        target_report=CD.attach(rows);result['selected_source_target_report']=target_report
        sampling=protocol['response_sampling'];rng=np.random.default_rng(88433);batches=[]
        for old in proof['batches']:
            _,importance=S.sample(rng,4144,np.asarray(sampling['active_indices'],np.int32),8)
            chosen=[mapping[key(meta)] for meta in old['cases']]
            if [r['metadata'] for r in chosen]!=old['cases']:raise ValueError('Batch identity changed')
            b=R.sample(chosen,np.arange(8));b.update(sampling_importance=importance,loss_denominators=np.asarray(sampling['mean_denominators'],np.float32));batches.append(b)
        del rows,pool,mapping,chosen;gc.collect()
        import jax,jax.numpy as jnp,optax
        wm=pickle.loads(a.model.read_bytes());C.validate(wm['params']);p=jax.tree.map(jnp.asarray,wm['params'])
        if len(p)!=102:raise ValueError('Complete102-array model required')
        mean=jnp.asarray(wm['mean']);scale=jnp.asarray(wm['scale']);motion=np.asarray(protocol['motion_effect_normalization'],np.float32)
        path_scale=jnp.asarray(protocol['inside_path_effect_statistics']['scale'])
        spec=importlib.util.spec_from_file_location('reference_departure_response',a.reference_code/'src/wmrl/action_response.py')
        old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
        def objective(p,b,key,reference=False,weight=0.):
            mod=old if reference else R
            kw=dict(absolute_motion_weight=1.,path_position_weight=1.,path_effect_scale=path_scale,path_common_weight=1.,phase_proposal_weight=1.)
            if not reference:kw['departure_reachability_weight']=weight
            sl,sm=mod.response_loss(p,b,mean,scale,key,20,True,protocol['motion_recovery'],motion,True,**kw)
            ml,mm=mod.response_loss(p,b,mean,scale,key,20,False,protocol['motion_recovery'],motion,True,**kw)
            return .5*sl+.5*ml,{k:.5*sm[k]+.5*mm[k] for k in sm}
        gradient=jax.jit(jax.value_and_grad(objective,has_aux=True),static_argnums=(3,4))
        evaluate=jax.jit(lambda p,b,key:objective(p,b,key,False,.2)[1])
        def tasks(p,b,key,weight):
            loss,metrics=objective(p,b,key,False,weight)
            return common_position_task_values(loss,metrics,jnp),metrics
        jacobian=jax.jit(jax.jacrev(tasks,has_aux=True),static_argnums=(3,))
        balance=jax.jit(lambda jac:balance_common_position_gradients(jac,T.outcome_readout))
        predict=jax.jit(lambda p,b,k,stochastic,extra:R.response_predictions(p,b,mean,scale,k,20,stochastic,protocol['motion_recovery'],True,True,extra),static_argnums=(3,4))
        if protocol['lr']!=3e-5:raise ValueError('Original Adam changed')
        optimizer=optax.chain(optax.clip_by_global_norm(10),optax.adam(protocol['lr']))
        mask=lambda g,xp:mask_joint_hdv_graph_gradients(g,T.outcome_readout,xp)
        @jax.jit
        def update(p,g):
            change,_=optimizer.update(mask(g,jnp),optimizer.init(p),p)
            return optax.apply_updates(p,mask(change,jnp))
        norm=lambda g:float(np.sqrt(sum(np.square(np.asarray(v),dtype=np.float64).sum() for v in g.values())))
        result['status']='probing';save()
        for i,b in enumerate(batches):
            k=jax.random.key(88433+i)
            (ol,om),og=jax.device_get(gradient(p,b,k,True,0.))
            (loss,baseline),g=jax.device_get(gradient(p,b,k,False,0.))
            for got,expected in [(loss,ol),*[(baseline[n],om[n]) for n in baseline],*[(g[n],og[n]) for n in p]]:
                np.testing.assert_array_equal(got,expected);result['legacy_arrays_byte_equal']+=1
            for n,v in baseline.items():np.testing.assert_allclose(v,proof['batches'][i]['before'][n],rtol=2e-6,atol=1e-7)
            (new_loss,before),new_g=jax.device_get(gradient(p,b,k,False,.2))
            for n,v in baseline.items():np.testing.assert_allclose(before[n],v,rtol=2e-6,atol=1e-7)
            np.testing.assert_allclose(new_loss,loss+.2*before['departure_reachability'],rtol=2e-6,atol=1e-7)
            for stochastic in (False,True):
                plain=jax.device_get(predict(p,b,k,stochastic,False));extra=jax.device_get(predict(p,b,k,stochastic,True))
                for n,v in plain.items():
                    np.testing.assert_allclose(v,extra[n],rtol=2e-6,atol=1e-7)
                    result['forecast_arrays_checked']+=1;result['forecast_arrays_byte_equal']+=int(np.array_equal(v,extra[n]))
            after={};details={}
            for arm,weight,full_g in [('balanced_common',0.,g),('confirmed_departure',.2,new_g)]:
                jac,split_metrics=jacobian(p,b,k,weight)
                target=baseline if weight==0 else before
                for n,v in split_metrics.items():np.testing.assert_allclose(v,target[n],rtol=2e-6,atol=1e-7)
                balanced,detail=balance(jac)
                summed=mask({n:np.asarray(v).sum(0) for n,v in jac.items()},np);allowed=mask(full_g,np)
                residual=norm({n:np.asarray(summed[n],np.float64)-allowed[n] for n in p})/max(norm(allowed),1e-30)
                np.testing.assert_allclose(norm(balanced),norm(summed),rtol=2e-6,atol=1e-7)
                q=update(p,balanced);delta={n:np.asarray(q[n])-np.asarray(p[n]) for n in p};valid=mask(delta,np)
                if any(not np.array_equal(delta[n],valid[n]) for n in p):raise ValueError('Frozen parameter changed')
                metrics=jax.device_get(evaluate(q,b,k))
                if weight==0:
                    for n,v in proof['batches'][i]['after'][arm].items():
                        if n!='joint_inside_path':np.testing.assert_allclose(metrics[n],v,rtol=2e-6,atol=1e-7)
                after[arm]={n:float(v) for n,v in metrics.items()}
                details[arm]=dict(metrics={n:float(v) for n,v in detail.items()},split_sum_relative_l2=residual)
            delta=mask({n:new_g[n]-g[n] for n in p},np)
            row=dict(batch=i,before={n:float(v) for n,v in before.items()},after=after,gradient_metrics=details,
                allowed_gradient_difference_l2=norm(delta),cases=proof['batches'][i]['cases'])
            if not all(np.isfinite(v) for m in [row['before'],*after.values()] for v in m.values()):raise ValueError('Nonfinite objective')
            result['batches'].append(row);save();print(json.dumps({n:v for n,v in row.items() if n!='cases'}),flush=True)
        for row in result['batches']:
            for m in [row['before'],*row['after'].values()]:m['joint_inside_path']=m['inside_path_common']+m['inside_path_effect']
        summary={}
        for n in ('departure_reachability','phase_proposal_excess','joint_inside_path','inside_path_common','inside_path_effect','inside_path_position','absolute_motion','physical','motion_effect','control','control_effect','survival'):
            initial=np.array([r['before'][n] for r in result['batches']]);base=np.array([r['after']['balanced_common'][n] for r in result['batches']]);new=np.array([r['after']['confirmed_departure'][n] for r in result['batches']])
            summary[n]=dict(before=float(initial.mean()),balanced_common=float(base.mean()),confirmed_departure=float(new.mean()),
                better_than_original=int(np.count_nonzero(new<base)),better_than_parent=int(np.count_nonzero(new<initial)))
        if any(sha(p)!=h for p,h in hashes.items()):raise ValueError('Frozen input changed')
        result.update(status='complete',summary=summary);save();print(json.dumps(summary),flush=True)
    except BaseException as error:
        result.update(status='failed',error=repr(error));save();raise


if __name__=='__main__':main()
