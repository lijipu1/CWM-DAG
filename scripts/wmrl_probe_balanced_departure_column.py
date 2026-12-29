#!/usr/bin/env python3
"""Test the existing departure graph column under complete gradient balancing.

The previous departure-column long fit lacked the later common-position
balancing. This local comparison retains the full102-array model, every
physical/event/phase/position target, hard stopped population and original
Adam. Only the existing departure correction column4 is additionally allowed
through the same masks, before task balancing and before/after Adam. Eight
original fitting batches and eight held noise draws; no exported weights,
new inference mechanism, long training, future input or relaxed gate.
"""
from pathlib import Path
import argparse,ast,copy,gc,hashlib,json,os,pickle,sys,time
import numpy as np


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for n in ('code','model','protocol','reference-probe','output'):
        ap.add_argument('--'+n,type=Path,required=True)
    a=ap.parse_args()
    for k,v in vars(a).items():setattr(a,k,v.resolve())
    if a.output.exists():raise FileExistsError(a.output)
    if os.environ.get('JAX_PLATFORMS')!='cpu':raise ValueError('CPU-only diagnostic required')
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();load=lambda p:json.loads(Path(p).read_text())
    protocol=load(a.protocol);proof=load(a.reference_probe)
    if proof['status']!='complete' or len(proof['batches'])!=8 or proof['legacy_arrays_byte_equal']!=944:
        raise ValueError('Complete physical-step supervision reference required')
    if proof['source_sha256'].get(str(a.model))!=sha(a.model):raise ValueError('Different full parent')
    for prior in (proof,):
        if any(sha(p)!=h for p,h in prior['source_sha256'].items()):raise ValueError('Preceding evidence changed')
    if protocol['parent_sha256']!=sha(a.model) or not protocol['common_position_gradient_balance']:
        raise ValueError('Complete original balanced control required')
    files=[Path(__file__).resolve(),a.model,a.protocol,a.reference_probe,
        a.code/'scripts/wmrl_adapt_action_dynamics.py',*sorted((a.code/'src/wmrl').glob('*.py'))]
    hashes={str(p):sha(p) for p in files}
    hashes.update(proof['source_sha256'])
    result=dict(status='waiting_for_memory',scope=__doc__,source_sha256=hashes,batches=[],
        held_noise_draws=8,held_noise_offsets=list(range(10000,80001,10000)),default_mask_arrays_byte_equal=0,default_balanced_arrays_byte_equal=0,
        forecast_code_unchanged=True,model_updated=False,weights_exported=False,actor_trained=False,joint_qualified=False)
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
        from src.wmrl import action_response as R,response_sampling as S,causal_rewards as C,rssm_training as T,confirmed_departure as CD,response_optimization as RO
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
        if any(np.any(wm['params'][name][...,[0,1,4]]) for name in ('causal_graph_w','causal_graph_b')):
            raise ValueError('Original ICV and departure correction columns must be zero')
        def objective(p,b,key):
            kw=dict(absolute_motion_weight=1.,path_position_weight=1.,path_effect_scale=path_scale,
                path_common_weight=1.,phase_proposal_weight=1.,departure_reachability_weight=.2)
            sl,sm=R.response_loss(p,b,mean,scale,key,20,True,protocol['motion_recovery'],motion,True,**kw)
            ml,mm=R.response_loss(p,b,mean,scale,key,20,False,protocol['motion_recovery'],motion,True,**kw)
            return .5*sl+.5*ml,{k:.5*sm[k]+.5*mm[k] for k in sm}
        gradient=jax.jit(jax.value_and_grad(objective,has_aux=True))
        def tasks(p,b,key):
            loss,metrics=objective(p,b,key)
            return common_position_task_values(loss,metrics,jnp),metrics
        jacobian=jax.jit(jax.jacrev(tasks,has_aux=True))
        original_balance=jax.jit(lambda jac:balance_common_position_gradients(jac,T.outcome_readout))
        evaluate=jax.jit(lambda p,b,k:objective(p,b,k)[1])
        def mask(g,xp,opened):
            values=mask_joint_hdv_graph_gradients(g,T.outcome_readout,xp)
            if opened:
                for name in ('causal_graph_w','causal_graph_b'):
                    values[name]=xp.where(xp.asarray([False,False,True,True,True]),g[name],xp.zeros_like(g[name]))
            return values
        def balanced(jac,opened):
            g,metrics=RO.balance_gradients(mask(jac,jnp,opened),lambda _:False)
            return g,metrics
        balance=jax.jit(balanced,static_argnums=1)
        optimizer=optax.chain(optax.clip_by_global_norm(10),optax.adam(protocol['lr']))
        def update_impl(p,g,opened):
            change,_=optimizer.update(mask(g,jnp,opened),optimizer.init(p),p)
            return optax.apply_updates(p,mask(change,jnp,opened))
        update=jax.jit(update_impl,static_argnums=2)
        norm=lambda g:float(np.sqrt(sum(np.square(np.asarray(v),dtype=np.float64).sum() for v in g.values())))
        result['status']='probing';save()
        for i,b in enumerate(batches):
            key=jax.random.key(88433+i)
            (loss,before),full=jax.device_get(gradient(p,b,key))
            for name,value in before.items():
                np.testing.assert_allclose(value,proof['batches'][i]['before'][name],rtol=2e-6,atol=1e-7)
            jac,metrics=jacobian(p,b,key)
            for name,value in metrics.items():np.testing.assert_allclose(value,before[name],rtol=2e-6,atol=1e-7)
            original_mask=mask_joint_hdv_graph_gradients(jac,T.outcome_readout,jnp);closed=mask(jac,jnp,False)
            for name in p:
                np.testing.assert_array_equal(closed[name],original_mask[name]);result['default_mask_arrays_byte_equal']+=1
            original,_=original_balance(jac);default,_=balance(jac,False)
            for name in p:
                np.testing.assert_array_equal(default[name],original[name]);result['default_balanced_arrays_byte_equal']+=1
            after={};details={};updated={}
            for arm,opened in [('frozen_departure',False),('train_departure',True)]:
                balanced_gradient,detail=balance(jac,opened)
                summed=mask({name:np.asarray(v).sum(0) for name,v in jac.items()},np,opened)
                residual=norm({name:summed[name]-np.asarray(mask(full,np,opened)[name]) for name in p})/max(norm(summed),1e-30)
                np.testing.assert_allclose(norm(balanced_gradient),norm(summed),rtol=2e-6,atol=1e-7)
                q=update(p,balanced_gradient,opened);delta={name:np.asarray(q[name])-np.asarray(p[name]) for name in p}
                allowed=mask(delta,np,opened)
                if any(not np.array_equal(delta[name],allowed[name]) for name in p):raise ValueError('Still-frozen model array changed')
                updated[arm]=q;values=jax.device_get(evaluate(q,b,key))
                if not opened:
                    for name,value in proof['batches'][i]['after']['confirmed_departure'].items():
                        if name!='joint_inside_path':np.testing.assert_allclose(values[name],value,rtol=2e-6,atol=1e-7)
                after[arm]={name:float(v) for name,v in values.items()}
                details[arm]=dict(**{name:float(v) for name,v in detail.items()},jacobian_sum_relative_residual=residual,
                    departure_update_l2=norm({name:delta[name][...,4] for name in ('causal_graph_w','causal_graph_b')}))
            held={}
            for arm,parameters in dict(parent=p,**updated).items():
                values=[jax.device_get(evaluate(parameters,b,jax.random.key(88433+i+offset))) for offset in result['held_noise_offsets']]
                held[arm]={name:float(np.mean([v[name] for v in values],dtype=np.float64)) for name in values[0]}
            if not all(np.isfinite(v) for group in [*after.values(),*held.values()] for v in group.values()):
                raise ValueError('Nonfinite full objective')
            result['batches'].append(dict(index=i,cases=proof['batches'][i]['cases'],before={name:float(v) for name,v in before.items()},
                after=after,held_noise=held,gradient_details=details))
            save();print(json.dumps(dict(batch=i+1,after=after)),flush=True)
        for row in result['batches']:
            for metrics in [row['before'],*row['after'].values(),*row['held_noise'].values()]:
                metrics['joint_inside_path']=metrics['inside_path_common']+metrics['inside_path_effect']
        result['summary']={name:{arm:float(np.mean([row['after'][arm][name] for row in result['batches']]))
            for arm in ('frozen_departure','train_departure')} for name in result['batches'][0]['before']}
        result['held_noise_summary']={arm:{name:float(np.mean([row['held_noise'][arm][name] for row in result['batches']]))
            for name in result['batches'][0]['held_noise'][arm]} for arm in ('parent','frozen_departure','train_departure')}
        for path,digest in hashes.items():
            if sha(path)!=digest:raise ValueError('Frozen diagnostic input changed')
        result.update(status='complete',frozen_files_verified=len(hashes));save()
        print(json.dumps(dict(status='complete',summary=result['summary'])),flush=True)
    except BaseException as exc:
        result.update(status='failed',error=repr(exc));save();raise


if __name__=='__main__':main()
