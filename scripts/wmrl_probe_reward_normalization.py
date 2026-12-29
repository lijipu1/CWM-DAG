#!/usr/bin/env python3
"""Compare full factual model gradients with fixed population event means.

Reuse all eight predeclared two-window factual batches, the complete102-array
parent, all original objectives, freeze masks, clip10 and reset Adam3e-5.
Default-off values and gradients must match the original code byte for byte.
Private one-step weights are discarded; local fitting is not qualification.
"""
from pathlib import Path
import argparse,gc,hashlib,importlib.util,json,os,pickle,subprocess,sys,time
import numpy as np


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for n in ('code','reference-code','model','protocol','batches','audit','preflight','output'):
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
    paths=[Path(__file__).resolve(),a.model,a.protocol,a.batches,a.audit,a.preflight,
        a.reference_code/'src/wmrl/rssm_training.py',a.code/'scripts/wmrl_adapt_action_dynamics.py',
        *sorted((a.code/'src/wmrl').glob('*.py'))]
    hashes={str(p):sha(p) for p in paths}
    result=dict(status='waiting_for_memory',scope=__doc__,source_sha256=hashes,batches=[],
        historical_batch_source_commit=commit,historical_batch_files_verified=len(proof['source_sha256']),
        default_arrays_byte_equal=0,model_updated=False,weights_exported=False,actor_trained=False,joint_qualified=False)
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
        import jax,jax.numpy as jnp,optax
        spec=importlib.util.spec_from_file_location('original_complete_factual_training',a.reference_code/'src/wmrl/rssm_training.py')
        original=importlib.util.module_from_spec(spec);spec.loader.exec_module(original)
        p=jax.tree.map(jnp.asarray,wm['params']);mean=jnp.asarray(wm['mean']);scale=jnp.asarray(wm['scale'])
        def objective(p,b,key,reference=False):
            module=original if reference else T
            return module.model_loss(p,b,mean,scale,key,modulator=wm['modulator'],prior_control_weight=1.,
                interval_s=.4,motion_recovery=protocol['motion_recovery'],rollout_exact_gradients=True)
        gradient=jax.jit(jax.value_and_grad(objective,has_aux=True),static_argnums=3)
        evaluate=jax.jit(objective,static_argnums=3)
        @jax.jit
        def event_metrics(p,b,key):
            states,_=T.posterior(p,b,mean,scale,key)
            measured=b['has']*b['mask']*(jnp.arange(32)>=4)[:,None,None]*b['sampling_weight'][...,None]
            return T.event_reward_loss(p,states,b,measured,wm['modulator'])[1]
        mask=lambda g,xp:mask_joint_hdv_graph_gradients(g,T.outcome_readout,xp)
        optimizer=optax.chain(optax.clip_by_global_norm(10),optax.adam(protocol['lr']))
        @jax.jit
        def update(p,g):
            delta,_=optimizer.update(mask(g,jnp),optimizer.init(p),p)
            return optax.apply_updates(p,mask(delta,jnp))
        norm=lambda g:float(np.sqrt(sum(np.square(np.asarray(v),dtype=np.float64).sum() for v in g.values())))
        result['status']='probing';save()
        for i,(b,stratum) in enumerate(zip(batches,strata)):
            key=jax.random.key(88431+i)
            (old_loss,old_metrics),old_gradient=jax.device_get(gradient(p,b,key,True))
            (loss,metrics),g=jax.device_get(gradient(p,b,key,False))
            for actual,expected in [(loss,old_loss),*[(metrics[k],old_metrics[k]) for k in metrics],*[(g[k],old_gradient[k]) for k in p]]:
                np.testing.assert_array_equal(actual,expected);result['default_arrays_byte_equal']+=1
            nb=dict(b,event_reward_denominators=normalizers[stratum]*2)
            (new_loss,new_metrics),ng=jax.device_get(gradient(p,nb,key,False))
            for name,value in metrics.items():
                if name not in ('loss','token_reward'):np.testing.assert_allclose(new_metrics[name],value,rtol=2e-6,atol=1e-7)
            np.testing.assert_allclose(new_loss,loss+new_metrics['token_reward']-metrics['token_reward'],rtol=2e-6,atol=1e-7)
            before_event=jax.device_get(event_metrics(p,nb,key));after={}
            for arm,grad in [('original',g),('population',ng)]:
                q=update(p,grad);delta={k:np.asarray(q[k])-np.asarray(p[k]) for k in p};allowed=mask(delta,np)
                if any(not np.array_equal(delta[k],allowed[k]) for k in p):raise ValueError('Frozen parameter changed')
                original_after=jax.device_get(evaluate(q,b,key,False)[1])
                population_after=jax.device_get(evaluate(q,nb,key,False)[1])
                details=jax.device_get(event_metrics(q,nb,key))
                after[arm]=dict(original={k:float(v) for k,v in original_after.items()},
                    population={k:float(v) for k,v in population_after.items()},events={k:float(v) for k,v in details.items()})
            record=dict(index=i,stratum=stratum,windows=proof['batches'][i]['factual']['windows'],
                fixed_batch_denominators=nb['event_reward_denominators'].tolist(),
                original_before={k:float(v) for k,v in metrics.items()},population_before={k:float(v) for k,v in new_metrics.items()},
                events_before={k:float(v) for k,v in before_event.items()},after=after,
                allowed_gradient_difference_l2=norm(mask({k:ng[k]-g[k] for k in p},np)))
            result['batches'].append(record);save();print(json.dumps(dict(batch=i+1,stratum=stratum)),flush=True)
        result['summary']={scope:{k:{arm:float(np.mean([b['after'][arm][scope][k] for b in result['batches']])) for arm in ('original','population')}
            for k in result['batches'][0]['after']['original'][scope]} for scope in ('original','population','events')}
        for path,digest in hashes.items():
            if sha(path)!=digest:raise ValueError('Frozen input changed')
        result.update(status='complete',frozen_files_verified=len(hashes));save()
        print(json.dumps(dict(status='complete',summary=result['summary'])),flush=True)
    except BaseException as exc:
        result.update(status='failed',error=repr(exc));save();raise


if __name__=='__main__':main()
