#!/usr/bin/env python3
"""Test complete balanced response updates under sampled population trajectories.

Earlier hard-versus-sampled forward diagnostics had mixed effects; they did not
measure training gradients. Compare the original complete objective with only
its stochastic-prior branch using shared stopped Bernoulli presence, matching
the population runtime's categorical mechanism. Mean-prior training and every
model/loss/frozen mask remain. This is a local diagnostic, not full population
training or an unbiased score-function estimator. No model is exported.
"""
from pathlib import Path
import argparse,ast,copy,gc,hashlib,json,os,pickle,sys,time
import numpy as np


def presence_clone(R):
    import importlib.util
    path=Path(__file__).resolve().with_name('wmrl_audit_presence_sampling_contract.py')
    spec=importlib.util.spec_from_file_location('_fixed_presence_diagnostic',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    clone_prediction=module.clone_prediction
    prediction,_,prediction_hash=clone_prediction(R)
    original=next(n for n in ast.parse(Path(R.__file__).read_text()).body
        if isinstance(n,ast.FunctionDef) and n.name=='response_loss')
    function=copy.deepcopy(original)
    function.args.args.append(ast.arg(arg='sample_presence'));function.args.defaults.append(ast.Constant(False))
    calls=[n for n in ast.walk(function) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name)
        and n.func.id=='response_predictions']
    if len(calls)!=1:raise ValueError('Unexpected complete response loss')
    calls[0].keywords.append(ast.keyword(arg='sample_presence',value=ast.Name(id='sample_presence',ctx=ast.Load())))
    restored=copy.deepcopy(function);restored.args.args.pop();restored.args.defaults.pop()
    call=next(n for n in ast.walk(restored) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='response_predictions')
    call.keywords.pop()
    if ast.dump(restored,include_attributes=False)!=ast.dump(original,include_attributes=False):
        raise ValueError('Other loss AST changed')
    tree=ast.fix_missing_locations(ast.Module(body=[function],type_ignores=[]))
    namespace=dict(R.__dict__,response_predictions=prediction)
    exec(compile(tree,str(__file__)+'::loss_population_option','exec'),namespace)
    return namespace,dict(prediction=prediction_hash,loss=hashlib.sha256(ast.dump(tree).encode()).hexdigest())


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for n in ('code','model','protocol','reference-probe','sampling-proof','output'):
        ap.add_argument('--'+n,type=Path,required=True)
    a=ap.parse_args()
    for k,v in vars(a).items():setattr(a,k,v.resolve())
    if a.output.exists():raise FileExistsError(a.output)
    if os.environ.get('JAX_PLATFORMS')!='cpu':raise ValueError('CPU-only diagnostic required')
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();load=lambda p:json.loads(Path(p).read_text())
    protocol=load(a.protocol);proof=load(a.reference_probe);sampling_proof=load(a.sampling_proof)
    if proof['status']!='complete' or len(proof['batches'])!=8 or proof['legacy_arrays_byte_equal']!=944:
        raise ValueError('Complete physical-step supervision reference required')
    if sampling_proof['status']!='complete' or len(sampling_proof['batches'])!=8 or sampling_proof['draws']!=8 or sampling_proof['forecast_arrays_byte_equal']!=384:
        raise ValueError('Complete earlier mixed forward sampling evidence required')
    for prior in (proof,sampling_proof):
        if prior['source_sha256'].get(str(a.model))!=sha(a.model):raise ValueError('Different full parent')
        if any(sha(p)!=h for p,h in prior['source_sha256'].items()):raise ValueError('Preceding evidence changed')
    if protocol['parent_sha256']!=sha(a.model) or not protocol['common_position_gradient_balance']:
        raise ValueError('Complete original balanced control required')
    files=[Path(__file__).resolve(),a.model,a.protocol,a.reference_probe,a.sampling_proof,Path(__file__).resolve().with_name('wmrl_audit_presence_sampling_contract.py'),
        a.code/'scripts/wmrl_adapt_action_dynamics.py',*sorted((a.code/'src/wmrl').glob('*.py'))]
    hashes={str(p):sha(p) for p in files}
    hashes.update(proof['source_sha256']);hashes.update(sampling_proof['source_sha256'])
    result=dict(status='waiting_for_memory',scope=__doc__,source_sha256=hashes,batches=[],
        previous_mixed_forward_summary=sampling_proof['summary'],held_noise_draws=8,held_noise_offsets=list(range(10000,80001,10000)),default_arrays_byte_equal=0,
        default_forecast_arrays_byte_equal=0,model_updated=False,weights_exported=False,actor_trained=False,joint_qualified=False)
    def save():
        temp=a.output.with_suffix('.tmp');temp.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');temp.replace(a.output)
    save()
    try:
        deadline=time.monotonic()+10*3600
        while True:
            mem={s.split(':')[0]:int(s.split()[1]) for s in Path('/proc/meminfo').read_text().splitlines()}
            if mem['MemAvailable']/2**20>=45:break
            if time.monotonic()>deadline:raise TimeoutError('Insufficient memory')
            time.sleep(10)
        sys.path.insert(0,str(a.code))
        from src.wmrl import action_response as R,response_sampling as S,causal_rewards as C,rssm_training as T,confirmed_departure as CD
        from scripts.wmrl_adapt_action_dynamics import mask_joint_hdv_graph_gradients,common_position_task_values,balance_common_position_gradients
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
            hashes.update(subset['source_sha256'])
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
        clone,clone_hash=presence_clone(R)
        result.update(complete_ast_preserved_except_presence=True,clone_ast_sha256=clone_hash)
        def objective(p,b,key,mode):
            module=R.response_loss if mode==0 else clone['response_loss']
            kw=dict(absolute_motion_weight=1.,path_position_weight=1.,path_effect_scale=path_scale,
                path_common_weight=1.,phase_proposal_weight=1.,departure_reachability_weight=.2)
            if mode:kw['sample_presence']=mode==2
            sl,sm=module(p,b,mean,scale,key,20,True,protocol['motion_recovery'],motion,True,**kw)
            ml,mm=module(p,b,mean,scale,key,20,False,protocol['motion_recovery'],motion,True,**kw)
            return .5*sl+.5*ml,{k:.5*sm[k]+.5*mm[k] for k in sm}
        gradient=jax.jit(jax.value_and_grad(objective,has_aux=True),static_argnums=3)
        def tasks(p,b,key,mode):
            loss,metrics=objective(p,b,key,mode)
            return common_position_task_values(loss,metrics,jnp),metrics
        jacobian=jax.jit(jax.jacrev(tasks,has_aux=True),static_argnums=3)
        balance=jax.jit(lambda jac:balance_common_position_gradients(jac,T.outcome_readout))
        evaluate=jax.jit(lambda p,b,k,mode:objective(p,b,k,mode)[1],static_argnums=3)
        predict=jax.jit(lambda p,b,k,training,stochastic:clone['response_predictions'](p,b,mean,scale,k,20,stochastic,
            exact_projection_gradients=True,collect_phase_proposal=True,collect_departure_gap=True,sample_presence=training),static_argnums=(3,4))
        plain_predict=jax.jit(lambda p,b,k,stochastic:R.response_predictions(p,b,mean,scale,k,20,stochastic,exact_projection_gradients=True,collect_phase_proposal=True,collect_departure_gap=True),static_argnums=3)
        mask=lambda g,xp:mask_joint_hdv_graph_gradients(g,T.outcome_readout,xp)
        optimizer=optax.chain(optax.clip_by_global_norm(10),optax.adam(protocol['lr']))
        @jax.jit
        def update(p,g):
            change,_=optimizer.update(mask(g,jnp),optimizer.init(p),p)
            return optax.apply_updates(p,mask(change,jnp))
        norm=lambda g:float(np.sqrt(sum(np.square(np.asarray(v),dtype=np.float64).sum() for v in g.values())))
        result['status']='probing';save()
        for i,b in enumerate(batches):
            key=jax.random.key(88433+i)
            (ol,om),og=jax.device_get(gradient(p,b,key,0))
            (dl,dm),dg=jax.device_get(gradient(p,b,key,1))
            for actual,expected in [(dl,ol),*[(dm[k],om[k]) for k in om],*[(dg[k],og[k]) for k in p]]:
                np.testing.assert_array_equal(actual,expected);result['default_arrays_byte_equal']+=1
            (loss,before),g=jax.device_get(gradient(p,b,key,2))
            for k,v in om.items():
                np.testing.assert_allclose(v,proof['batches'][i]['before'][k],rtol=2e-6,atol=1e-7)
            for stochastic in (False,True):
                plain=jax.device_get(plain_predict(p,b,key,stochastic))
                default=jax.device_get(predict(p,b,key,False,stochastic))
                for name,value in plain.items():
                    np.testing.assert_array_equal(value,default[name]);result['default_forecast_arrays_byte_equal']+=1
                if not stochastic:
                    sampled_mean=jax.device_get(predict(p,b,key,True,False))
                    for name,value in plain.items():np.testing.assert_array_equal(value,sampled_mean[name])
            after={};details={};updated={}
            for arm,mode,full_gradient in [('original_hard',0,og),('sampled_stochastic',2,g)]:
                jac,metrics=jacobian(p,b,key,mode);balanced,detail=balance(jac)
                for k,v in metrics.items():np.testing.assert_allclose(v,(om if mode==0 else before)[k],rtol=2e-6,atol=1e-7)
                summed=mask({k:np.asarray(v).sum(0) for k,v in jac.items()},np)
                residual=norm({k:summed[k]-np.asarray(mask(full_gradient,np)[k]) for k in p})/max(norm(summed),1e-30)
                np.testing.assert_allclose(norm(balanced),norm(summed),rtol=2e-6,atol=1e-7)
                q=update(p,balanced);delta={k:np.asarray(q[k])-np.asarray(p[k]) for k in p};allowed=mask(delta,np)
                if any(not np.array_equal(delta[k],allowed[k]) for k in p):raise ValueError('Frozen model array changed')
                updated[arm]=q;values=jax.device_get(evaluate(q,b,key,0))
                if mode==0:
                    for k,v in proof['batches'][i]['after']['confirmed_departure'].items():
                        if k!='joint_inside_path':np.testing.assert_allclose(values[k],v,rtol=2e-6,atol=1e-7)
                after[arm]={k:float(v) for k,v in values.items()}
                details[arm]=dict(**{k:float(v) for k,v in detail.items()},jacobian_sum_relative_residual=residual)
            held={}
            for contract,eval_mode in [('original_hard',0),('sampled_stochastic',2)]:
                held[contract]={}
                for arm,parameters in dict(parent=p,**updated).items():
                    values=[jax.device_get(evaluate(parameters,b,jax.random.key(88433+i+offset),eval_mode))
                        for offset in result['held_noise_offsets']]
                    held[contract][arm]={name:float(np.mean([v[name] for v in values],dtype=np.float64)) for name in values[0]}
            result['batches'].append(dict(index=i,cases=proof['batches'][i]['cases'],before={k:float(v) for k,v in om.items()},
                sampled_before={k:float(v) for k,v in before.items()},after=after,held_noise=held,
                gradient_details=details,allowed_gradient_difference_l2=norm(mask({k:g[k]-og[k] for k in p},np))))
            save();print(json.dumps(dict(batch=i+1,after=after)),flush=True)
        for row in result['batches']:
            for metrics in [row['before'],*row['after'].values()]:metrics['joint_inside_path']=metrics['inside_path_common']+metrics['inside_path_effect']
        result['summary']={k:{arm:float(np.mean([r['after'][arm][k] for r in result['batches']])) for arm in ('original_hard','sampled_stochastic')}
            for k in result['batches'][0]['before']}
        result['held_noise_summary']={contract:{arm:{name:float(np.mean([row['held_noise'][contract][arm][name] for row in result['batches']]))
            for name in result['batches'][0]['held_noise'][contract][arm]} for arm in ('parent','original_hard','sampled_stochastic')}
            for contract in ('original_hard','sampled_stochastic')}
        for path,digest in hashes.items():
            if sha(path)!=digest:raise ValueError('Frozen diagnostic input changed')
        result.update(status='complete',frozen_files_verified=len(hashes));save()
        print(json.dumps(dict(status='complete',summary=result['summary'])),flush=True)
    except BaseException as exc:
        result.update(status='failed',error=repr(exc));save();raise


if __name__=='__main__':main()
