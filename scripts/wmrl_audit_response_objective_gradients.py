#!/usr/bin/env python3
"""Attribute complete response gradients without changing any model or objective.

Use the existing eight fitting batches and original parent, both prior modes,
full102 parameters, all original losses, frozen masks and original Adam. Check
before/after metrics against the completed phase-supervision probe. Component
VJPs describe local competition only, not causal generalization or a new weight
selection. Wait for the running full GPU training to release host memory.
"""
from pathlib import Path
import argparse,gc,hashlib,json,os,pickle,sys,time
import numpy as np


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('code','model','protocol','reference-probe','wait-state','output'):
        ap.add_argument('--'+name,type=Path,required=True)
    a=ap.parse_args()
    for k,v in vars(a).items():setattr(a,k,v.resolve())
    if a.output.exists():raise FileExistsError(a.output)
    if os.environ.get('JAX_PLATFORMS')!='cpu':raise ValueError('CPU-only diagnostic required')
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    load=lambda p:json.loads(Path(p).read_text())
    proof=load(a.reference_probe);protocol=load(a.protocol)
    if proof['status']!='complete' or len(proof['batches'])!=8:
        raise ValueError('Complete original eight-batch control required')
    if proof['source_sha256'].get(str(a.model))!=sha(a.model):raise ValueError('Different initial model')
    if any(sha(p)!=h for p,h in proof['source_sha256'].items()):raise ValueError('Frozen reference inputs changed')
    files=[Path(__file__).resolve(),a.model,a.protocol,a.reference_probe,
           a.code/'scripts/wmrl_adapt_action_dynamics.py',a.code/'scripts/wmrl_atomic_json.py',
           *sorted((a.code/'src/wmrl').glob('*.py'))]
    hashes={str(p.resolve()):sha(p) for p in files}
    result=dict(status='waiting_for_full_training',scope=__doc__,source_sha256=hashes,
        wait_state=str(a.wait_state),batches=[],model_updated=False,actor_trained=False,
        joint_qualified=False,weight_selected=False,
        interpretation='Response objective only. Local gradients and one reset-Adam step; not all training steps or a cause of held performance.')
    def save():
        tmp=a.output.with_suffix('.tmp');tmp.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');tmp.replace(a.output)
    save()
    try:
        deadline=time.monotonic()+10*3600
        while True:
            state=load(a.wait_state)
            if state['status']=='failed':raise RuntimeError('Full training failed')
            if state.get('stage') in ('independent_audits','complete'):
                mem={l.split(':')[0]:int(l.split()[1]) for l in Path('/proc/meminfo').read_text().splitlines()}
                if mem['MemAvailable']/2**20>=65:break
            if time.monotonic()>deadline:raise TimeoutError('Full training/resource wait exceeded')
            time.sleep(10)
        if any(sha(p)!=h for p,h in hashes.items()):raise ValueError('Frozen input changed while waiting')
        sys.path.insert(0,str(a.code))
        from scripts.wmrl_adapt_action_dynamics import mask_joint_hdv_graph_gradients
        from src.wmrl import rssm_training as T,action_response as R,response_sampling as S,causal_rewards as C
        import jax,jax.numpy as jnp,optax
        if Path(R.__file__).resolve()!=a.code/'src/wmrl/action_response.py':raise ValueError('Wrong model source')
        result['status']='loading';save()
        rows=[];held=set(protocol['response_held_training_seeds'])
        for source in protocol['sources']['responses']+protocol['sources']['additional_training_responses']:
            pool,manifest=R.load(source,'train',path_progress=True,exit_support=True)
            if manifest!=protocol['response_manifest'][source]:raise ValueError('Response population changed')
            rows.extend(r for r in pool if r['metadata']['seed'] not in held)
        if len(rows)!=4144:raise ValueError('Complete fitting pool required')
        motion=R.motion_effect_normalization(rows,20);sampling=S.training_statistics(rows,20)
        statistics=R.inside_path_effect_statistics(rows,20);path_scale=jnp.asarray(statistics['scale'])
        if motion.tolist()!=protocol['motion_effect_normalization']:raise ValueError('Motion scale changed')
        for got,expected in [(sampling,protocol['response_sampling']),(statistics,protocol['inside_path_effect_statistics'])]:
            if {k:np.asarray(v).tolist() for k,v in got.items()}!=expected:raise ValueError('Sampling/normalization changed')
        rng=np.random.default_rng(88433);batches=[]
        for i in range(8):
            ix,importance=S.sample(rng,len(rows),sampling['active_indices'],8)
            if [rows[int(j)]['metadata'] for j in ix]!=proof['batches'][i]['cases']:raise ValueError('Original batch changed')
            b=R.sample(rows,ix);b.update(sampling_importance=importance,loss_denominators=sampling['mean_denominators']);batches.append(b)
        del rows,pool;gc.collect()
        wm=pickle.loads(a.model.read_bytes());C.validate(wm['params']);p=jax.tree.map(jnp.asarray,wm['params'])
        mean=jnp.asarray(wm['mean']);std=jnp.asarray(wm['scale'])
        def objective(p,b,key,weight):
            kwargs=dict(absolute_motion_weight=1.,path_position_weight=1.,path_effect_scale=path_scale,path_common_weight=1.,phase_proposal_weight=weight)
            sl,sm=R.response_loss(p,b,mean,std,key,20,True,protocol['motion_recovery'],motion,True,**kwargs)
            ml,mm=R.response_loss(p,b,mean,std,key,20,False,protocol['motion_recovery'],motion,True,**kwargs)
            return .5*sl+.5*ml,{k:.5*sm[k]+.5*mm[k] for k in sm}
        gradient=jax.jit(jax.value_and_grad(objective,has_aux=True),static_argnums=(3,))
        evaluate=jax.jit(lambda p,b,k:objective(p,b,k,1.)[1])
        names=['common_position','control','phase_excess','remaining_original']
        def tasks(p,b,key):
            _,m=objective(p,b,key,1.)
            rest=m['physical']+.2*m['survival']+5*m['effect']+m['motion_effect']+m['absolute_motion']+m['inside_path_position']+m['inside_path_effect']
            return jnp.stack([m['inside_path_common'],m['control']+m['control_effect'],m['phase_proposal_excess'],rest])
        # Dynamic cotangents share one complete forward/transpose program.
        @jax.jit
        def component(p,b,key,cotangent):
            values,pullback=jax.vjp(lambda q:tasks(q,b,key),p)
            return values,pullback(cotangent)[0]
        if protocol['lr']!=3e-5:raise ValueError('Original Adam step changed')
        optimizer=optax.chain(optax.clip_by_global_norm(10),optax.adam(protocol['lr']))
        mask=lambda g,xp:mask_joint_hdv_graph_gradients(g,T.outcome_readout,xp)
        @jax.jit
        def update(p,g):
            change,_=optimizer.update(mask(g,jnp),optimizer.init(p),p)
            return optax.apply_updates(p,mask(change,jnp))
        dot=lambda x,y:float(sum(np.sum(np.asarray(x[k],np.float64)*np.asarray(y[k],np.float64)) for k in x))
        norm=lambda g:np.sqrt(dot(g,g))
        result['status']='probing';save()
        for i,b in enumerate(batches):
            key=jax.random.key(88433+i);grads={};updates={};before=None
            for arm,weight in [('original',0.),('phase_proposal',1.)]:
                (loss,metrics),g=jax.device_get(gradient(p,b,key,weight))
                for k,v in metrics.items():np.testing.assert_allclose(v,proof['batches'][i]['before'][k],rtol=2e-6,atol=1e-7)
                q=update(p,g);delta={k:np.asarray(q[k])-np.asarray(p[k]) for k in p};allowed=mask(delta,np)
                if any(not np.array_equal(delta[k],allowed[k]) for k in p):raise ValueError('Frozen parameter changed')
                after=jax.device_get(evaluate(q,b,key))
                for k,v in after.items():np.testing.assert_allclose(v,proof['batches'][i]['after'][arm][k],rtol=2e-6,atol=1e-7)
                updates[arm]=delta;grads[arm]=mask(g,np)
                if arm=='phase_proposal':before=metrics;full_loss=float(loss)
            components={};values=None
            for j,name in enumerate(names):
                values,g=jax.device_get(component(p,b,key,jnp.eye(4)[j]));components[name]=mask(g,np)
            expected=np.asarray([before['inside_path_common'],before['control']+before['control_effect'],before['phase_proposal_excess'],
                before['physical']+.2*before['survival']+5*before['effect']+before['motion_effect']+before['absolute_motion']+before['inside_path_position']+before['inside_path_effect']])
            np.testing.assert_allclose(values,expected,rtol=2e-6,atol=1e-7)
            np.testing.assert_allclose(values.sum(),full_loss,rtol=2e-6,atol=1e-7)
            # Float32 transposes can accumulate in a different order. Record
            # residuals, never silently widen the reference metric tolerances.
            residual={k:sum(np.asarray(g[k],np.float64) for g in components.values())-grads['phase_proposal'][k] for k in p}
            fullnorm=norm(grads['phase_proposal'])
            item=dict(batch=i,loss_components=dict(zip(names,map(float,values))),full_gradient_l2={k:norm(g) for k,g in grads.items()},
                component_gradient_l2={k:norm(g) for k,g in components.items()},
                component_sum_relative_l2=float(norm(residual)/max(fullnorm,1e-30)),
                pairwise_cosine={x:{y:dot(g,components[y])/max(norm(g)*norm(components[y]),1e-30) for y in names} for x,g in components.items()},
                directional_derivative={arm:{name:dot(g,u) for name,g in components.items()} for arm,u in updates.items()},
                original_metrics_reproduced=True,cases=proof['batches'][i]['cases'])
            if not all(np.isfinite(v) for v in item['component_gradient_l2'].values()):raise ValueError('Nonfinite gradient')
            result['batches'].append(item);save();print(json.dumps({k:v for k,v in item.items() if k!='cases'}),flush=True)
        result['summary']=dict(batches=8,
            mean_gradient_l2={k:float(np.mean([r['component_gradient_l2'][k] for r in result['batches']])) for k in names},
            common_control_negative_cosines=sum(r['pairwise_cosine']['common_position']['control']<0 for r in result['batches']),
            common_remaining_negative_cosines=sum(r['pairwise_cosine']['common_position']['remaining_original']<0 for r in result['batches']),
            control_positive_directional_derivatives={arm:sum(r['directional_derivative'][arm]['control']>0 for r in result['batches']) for arm in updates},
            max_component_sum_relative_l2=max(r['component_sum_relative_l2'] for r in result['batches']))
        if any(sha(p)!=h for p,h in hashes.items()):raise ValueError('Frozen input changed')
        result['status']='complete';save();print(json.dumps(result['summary']),flush=True)
    except BaseException as error:
        result.update(status='failed',error=repr(error));save();raise


if __name__=='__main__':main()
