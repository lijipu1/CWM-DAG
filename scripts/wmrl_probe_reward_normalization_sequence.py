#!/usr/bin/env python3
"""Compare fixed factual event means through16 complete alternating updates.

Retain both original full objectives, all102 parameters, frozen masks, exact
parent/data, complete common-position gradient balance, and persistent Adam
state. Use the predeclared8 factual and8 response batches once in order.
This measures cross-batch weighting; no long training, model selection,
held-population qualification or actual traffic benefit is established.
"""
from pathlib import Path
import argparse,gc,hashlib,importlib.util,json,os,pickle,subprocess,sys,time
import numpy as np


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for n in ('code','reference-code','model','protocol','batches','audit','preflight','response-proof','single-step-proof','output'):
        ap.add_argument('--'+n,type=Path,required=True)
    ap.add_argument('--batch-source-commit',required=True,help='Verified historical Git commit for relative paths in the original batch evidence')
    a=ap.parse_args()
    for k,v in vars(a).items():
        if isinstance(v,Path):setattr(a,k,v.resolve())
    if a.output.exists():raise FileExistsError(a.output)
    if os.environ.get('JAX_PLATFORMS')!='cpu':raise ValueError('CPU-only diagnostic required')
    load=lambda p:json.loads(Path(p).read_text())
    protocol=load(a.protocol);proof=load(a.batches);preflight=load(a.preflight)
    if proof['status']!='complete' or len(proof['batches'])!=8:raise ValueError('Original eight factual batches required')
    if preflight['status']!='complete' or preflight['tests_passed']!=4:raise ValueError('Complete isolated normalization preflight required')
    root=Path(__file__).resolve().parents[1]
    commit=subprocess.check_output(['git','-C',str(root),'rev-parse',a.batch_source_commit+'^{commit}'],text=True).strip()
    for path,digest in proof['source_sha256'].items():
        content=(Path(path).read_bytes() if Path(path).is_absolute() else
                 subprocess.check_output(['git','-C',str(root),'show',commit+':'+path]))
        if hashlib.sha256(content).hexdigest()!=digest:raise ValueError('Historical batch source changed: '+path)
    if any(sha(p)!=h for p,h in preflight['source_sha256'].items()):raise ValueError('Frozen current preflight changed')
    if sha(a.model)!=protocol['parent_sha256']:raise ValueError('Original full parent required')
    paths=[Path(__file__).resolve(),a.model,a.protocol,a.batches,a.audit,a.preflight,a.response_proof,a.single_step_proof,
        a.reference_code/'src/wmrl/rssm_training.py',a.code/'scripts/wmrl_adapt_action_dynamics.py',
        *sorted((a.code/'src/wmrl').glob('*.py'))]
    hashes={str(p):sha(p) for p in paths}
    result=dict(status='waiting_for_memory',scope=__doc__,source_sha256=hashes,batches=[],
        historical_batch_source_commit=commit,historical_batch_files_verified=len(proof['source_sha256']),
        updates=[],predeclared_optimizer_steps=16,model_updated=False,weights_exported=False,actor_trained=False,joint_qualified=False)
    def save():
        temp=a.output.with_suffix('.tmp');temp.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');temp.replace(a.output)
    save()
    try:
        deadline=time.monotonic()+10*3600
        while True:
            mem={s.split(':')[0]:int(s.split()[1]) for s in Path('/proc/meminfo').read_text().splitlines()}
            if mem['MemAvailable']/2**20>=45:break
            if time.monotonic()>deadline:raise TimeoutError('Insufficient memory for complete-model diagnostic')
            time.sleep(10)
        sys.path.insert(0,str(a.code))
        from src.wmrl import sequence_data as D,rssm as M,rssm_training as T,causal_rewards as C,reward_normalization as N
        from scripts.wmrl_adapt_action_dynamics import mask_joint_hdv_graph_gradients
        if Path(T.__file__).resolve()!=a.code/'src/wmrl/rssm_training.py':raise ValueError('Wrong model source')
        single=load(a.single_step_proof);response_proof=load(a.response_proof)
        if single['status']!='complete' or len(single['batches'])!=8 or single['default_arrays_byte_equal']!=952:
            raise ValueError('Complete prior single-step evidence, including adverse results, required')
        if response_proof['status']!='complete' or len(response_proof['batches'])!=8 or response_proof['legacy_arrays_byte_equal']!=944:
            raise ValueError('Complete original response batch evidence required')
        for prior in (single,response_proof):
            if prior['source_sha256'].get(str(a.model))!=sha(a.model):raise ValueError('Same full parent required')
            if any(sha(p)!=h for p,h in prior['source_sha256'].items()):raise ValueError('Frozen full-gradient proof changed')
        normalizers,normalizer_proof=N.load(a.audit,protocol)
        result.update(status='preparing',normalizer_proof=normalizer_proof);save()
        wm=pickle.loads(a.model.read_bytes());C.validate(wm['params'])
        if len(wm['params'])!=102:raise ValueError('Complete102-array parent required')
        batches=[];strata=[]
        for i,row in enumerate(proof['batches']):
            stratum=('old','old','new','intervention')[i%4];parts=[]
            for detail in row['factual']['windows']:
                path=Path(detail['source'])
                if path.suffix=='.npz':
                    if stratum!='intervention':raise ValueError('Factual schedule changed')
                    roots=[protocol['sources']['intervention_windows'],*protocol['sources']['additional_intervention_windows']]
                    if str(path.parent) not in roots:raise ValueError('Intervention outside original pool')
                    manifest_path=path.parent/'manifest.json';manifest=load(manifest_path)
                    record=next(r for r in manifest if r['path']==path.name)
                    if record['seed'] in protocol['response_held_training_seeds'] or record['seed'] not in protocol['training_seeds']:
                        raise ValueError('Nonfitting intervention')
                    if sha(path)!=record['sha256']:raise ValueError('Intervention bytes changed')
                    hashes[str(path)]=sha(path);hashes[str(manifest_path)]=sha(manifest_path)
                    with np.load(path) as z:part={k:z[k] for k in z.files}
                    from src.wmrl.path_progress_data import supplement
                    part.update(supplement(path,part))
                    source=Path(record['source'])/'controlled/runtime/rl_transitions.npz';hashes[str(source)]=sha(source)
                else:
                    if not path.is_relative_to(protocol['sources'][stratum]):raise ValueError('Factual source stratum changed')
                    if int(path.name.split('_')[1]) not in protocol['training_seeds']:raise ValueError('Nontraining episode')
                    for n in ('controlled/runtime/rl_transitions.npz','controlled/runtime/rl_vehicle_ids.json',
                              'paired_vehicle_deltas.csv','paired_comparison.json','controlled/runtime/rl_contract.json'):
                        hashes[str(path/n)]=sha(path/n)
                    spec=path.parents[1]/'run_spec.json'
                    if spec.exists():hashes[str(spec)]=sha(spec)
                    e=D.episode(path,expected_interval_s=.4)
                    part=D.window(e,detail['start'],32,history_length=32,causal_history='signed',arrival_context=True,path_progress=True)
                    del e
                parts.append({k:np.array(v,copy=True) for k,v in part.items()})
            if len(parts)!=2:raise ValueError('Original two-window factual batch required')
            b={k:np.stack([r[k] for r in parts],axis=1).astype(np.int32 if k.removeprefix('history_') in ('vid','lane') else np.float32) for k in parts[0]}
            if not np.array_equal(b['sampling_weight'],np.ones_like(b['sampling_weight'])):raise ValueError('Nonuniform factual sampler')
            batches.append(b);strata.append(stratum)
        del parts,part;gc.collect()
        import ast,copy
        from src.wmrl import action_response as R,response_sampling as S,confirmed_departure as CD
        from scripts.wmrl_adapt_action_dynamics import common_position_task_values,balance_common_position_gradients
        selected={m['source'] for row in response_proof['batches'] for m in row['cases']}
        function=next(n for n in ast.parse(Path(R.__file__).read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='load')
        original_ast=ast.dump(function,include_attributes=False)
        outer=next(n for n in function.body if isinstance(n,ast.For) and isinstance(n.target,ast.Name) and n.target.id=='path')
        outer.body.insert(0,ast.parse("if str(path.parent/'forks.jsonl') not in _selected_source_paths: continue").body[0])
        instrumented=copy.deepcopy(function);outer.body.pop(0)
        if ast.dump(function,include_attributes=False)!=original_ast:raise ValueError('Original full loader changed')
        namespace=dict(R.__dict__,_selected_source_paths=selected)
        exec(compile(ast.fix_missing_locations(ast.Module(body=[instrumented],type_ignores=[])),str(__file__)+'::source_guard','exec'),namespace)
        rows=[]
        for source,manifest in protocol['response_manifest'].items():
            pool,subset=namespace['load'](source,'train',path_progress=True,exit_support=True)
            if any(manifest['source_sha256'].get(p)!=h for p,h in subset['source_sha256'].items()):raise ValueError('Original source changed')
            hashes.update(subset['source_sha256']);rows.extend(pool)
        CD.attach(rows);identity=lambda m:json.dumps(m,sort_keys=True)
        mapping={identity(r['metadata']):r for r in rows}
        if len(mapping)!=len(rows):raise ValueError('Nonunique response identity')
        response_batches=[];rng=np.random.default_rng(88433);sampling=protocol['response_sampling']
        for record in response_proof['batches']:
            _,importance=S.sample(rng,4144,np.asarray(sampling['active_indices'],np.int32),8)
            chosen=[mapping[identity(m)] for m in record['cases']]
            rb=R.sample(chosen,np.arange(8));rb.update(sampling_importance=importance,loss_denominators=np.asarray(sampling['mean_denominators'],np.float32))
            response_batches.append(rb)
        del rows,pool,mapping,chosen;gc.collect()
        import jax,jax.numpy as jnp,optax
        p=jax.tree.map(jnp.asarray,wm['params']);mean=jnp.asarray(wm['mean']);scale=jnp.asarray(wm['scale'])
        motion=jnp.asarray(protocol['motion_effect_normalization']);path_scale=jnp.asarray(protocol['inside_path_effect_statistics']['scale'])
        def factual(p,b,key):
            return T.model_loss(p,b,mean,scale,key,modulator=wm['modulator'],prior_control_weight=1.,interval_s=.4,
                motion_recovery=protocol['motion_recovery'],rollout_exact_gradients=True)
        fact_gradient=jax.jit(jax.value_and_grad(factual,has_aux=True))
        def response(p,b,key):
            kw=dict(absolute_motion_weight=1.,path_position_weight=1.,path_effect_scale=path_scale,
                path_common_weight=1.,phase_proposal_weight=1.,departure_reachability_weight=.2)
            sl,sm=R.response_loss(p,b,mean,scale,key,20,True,protocol['motion_recovery'],motion,True,**kw)
            ml,mm=R.response_loss(p,b,mean,scale,key,20,False,protocol['motion_recovery'],motion,True,**kw)
            return .5*sl+.5*ml,{k:.5*sm[k]+.5*mm[k] for k in sm}
        def tasks(p,b,key):
            loss,metrics=response(p,b,key)
            return common_position_task_values(loss,metrics,jnp),metrics
        @jax.jit
        def response_gradient(p,b,key):
            jac,metrics=jax.jacrev(tasks,has_aux=True)(p,b,key)
            gradient,detail=balance_common_position_gradients(jac,T.outcome_readout)
            return gradient,metrics,detail
        @jax.jit
        def event_metrics(p,b,key):
            states,_=T.posterior(p,b,mean,scale,key)
            measured=b['has']*b['mask']*(jnp.arange(32)>=4)[:,None,None]*b['sampling_weight'][...,None]
            return T.event_reward_loss(p,states,b,measured,wm['modulator'])[1]
        mask=lambda g,xp:mask_joint_hdv_graph_gradients(g,T.outcome_readout,xp)
        optimizer=optax.chain(optax.clip_by_global_norm(10),optax.adam(protocol['lr']))
        @jax.jit
        def update(p,state,g):
            delta,state=optimizer.update(mask(g,jnp),state,p)
            return optax.apply_updates(p,mask(delta,jnp)),state
        def frozen(q):
            delta={k:np.asarray(q[k])-np.asarray(p[k]) for k in p};allowed=mask(delta,np)
            if any(not np.array_equal(delta[k],allowed[k]) for k in p):raise ValueError('Frozen module changed')
        numbers=lambda metrics:{k:float(v) for k,v in metrics.items()}
        def evaluate(q,label):
            records=[]
            for i,(b,stratum,rb) in enumerate(zip(batches,strata,response_batches)):
                fk=jax.random.key(88431+i);rk=jax.random.key(88433+i)
                nb=dict(b,event_reward_denominators=normalizers[stratum]*2)
                (_,fm),_=fact_gradient(q,b,fk);(_,nm),_=fact_gradient(q,nb,fk)
                _,rm,_=response_gradient(q,rb,rk);ev=event_metrics(q,nb,fk)
                if label=='initial':
                    for name,v in fm.items():np.testing.assert_allclose(v,single['batches'][i]['original_before'][name],rtol=2e-6,atol=1e-7)
                    for name,v in nm.items():np.testing.assert_allclose(v,single['batches'][i]['population_before'][name],rtol=2e-6,atol=1e-7)
                    for name,v in rm.items():np.testing.assert_allclose(v,response_proof['batches'][i]['before'][name],rtol=2e-6,atol=1e-7)
                records.append(dict(index=i,stratum=stratum,original=numbers(fm),population=numbers(nm),events=numbers(ev),response=numbers(rm)))
                print(json.dumps(dict(evaluation=label,batch=i+1)),flush=True)
            return records
        result.update(status='initial_evaluation',factual_windows=[r['factual']['windows'] for r in proof['batches']],
            response_cases=[r['cases'] for r in response_proof['batches']],evaluations={});save()
        result['evaluations']['initial']=evaluate(p,'initial');save()
        arms={name:(p,optimizer.init(p)) for name in ('original','population')}
        result['status']='sequential_updates';save()
        for i,(b,stratum,rb) in enumerate(zip(batches,strata,response_batches)):
            for kind in ('factual','response'):
                records={}
                for name,(q,state) in arms.items():
                    if kind=='factual':
                        batch=dict(b,event_reward_denominators=normalizers[stratum]*2) if name=='population' else b
                        (_,metrics),g=fact_gradient(q,batch,jax.random.key(88431+i));details={}
                    else:
                        g,metrics,details=response_gradient(q,rb,jax.random.key(88433+i))
                    q,state=update(q,state,g);frozen(q);arms[name]=(q,state)
                    records[name]=dict(metrics=numbers(metrics),gradient_details=numbers(details))
                result['updates'].append(dict(step=len(result['updates'])+1,batch=i,kind=kind,arms=records));save()
                print(json.dumps(dict(step=len(result['updates']),kind=kind)),flush=True)
        result['status']='final_evaluation';save()
        for name,(q,_) in arms.items():
            result['evaluations'][name]=evaluate(q,name);save()
        result['summary']={scope:{k:{arm:float(np.mean([r[scope][k] for r in rows])) for arm,rows in result['evaluations'].items()}
            for k in result['evaluations']['initial'][0][scope]} for scope in ('original','population','events','response')}
        for path,digest in hashes.items():
            if sha(path)!=digest:raise ValueError('Frozen input changed')
        result.update(status='complete',frozen_files_verified=len(hashes));save()
        print(json.dumps(dict(status='complete',steps=len(result['updates']),summary=result['summary'])),flush=True)
    except BaseException as exc:
        result.update(status='failed',error=repr(exc));save();raise


if __name__=='__main__':main()
