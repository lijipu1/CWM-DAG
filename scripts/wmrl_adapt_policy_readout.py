#!/usr/bin/env python3
"""Adapt complete causal reward heads to old exploration and new policy replay.

Old and new validation populations have independent, unchanged audits. Selection
minimizes the worst of all six role/domain errors, never a pooled easy average.
Validation trajectories are never training inputs. The full model still needs
separate integration, dynamics, population and real policy acceptance tests.
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse,ast,hashlib,json,multiprocessing as mp,os,sys,shutil
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE','false')
import numpy as np
from scripts.wmrl_fit_causal_rewards import extract
from scripts.wmrl_reward_sampling import denominators,event_sample,fixed_average,seed_risk_weights

TRAIN=set(range(1001,1025))|set(range(1049,1061));VALIDATION=set(range(1061,1073))


def dropout_hidden(hidden,rate,key):
    """Inverted training dropout; complete deterministic inference is unchanged."""
    if rate==0 or key is None:return hidden
    import jax
    import jax.numpy as jnp
    keep=1-rate
    return jnp.where(jax.random.bernoulli(key,keep,hidden.shape),hidden/keep,0)


def load(path):
    with np.load(path) as z:return {k:z[k] for k in z.files}


def feature_signature(path):
    names={'movement_context','cost_rates','trajectory_prefix_features','rich_trajectory_prefix_features','signed_trajectory_prefix_features'}
    # The extractor's signed function uses RICH_HISTORY_DIM+72; the newer
    # SIGNED_HISTORY_DIM constant only serves online tracking/shape dispatch.
    constants={'CURRENT_DIM','HISTORY_DIM','RICH_HISTORY_DIM'}
    nodes=[]
    for node in ast.parse(path.read_text()).body:
        if isinstance(node,ast.FunctionDef) and node.name in names:nodes.append(node)
        if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id in constants for t in node.targets):nodes.append(node)
    if {n.name for n in nodes if isinstance(n,ast.FunctionDef)}!=names:raise ValueError('Missing causal dependency')
    return ast.dump(ast.Module(body=nodes,type_ignores=[]),include_attributes=False)


def rebase_normalization(old,mean,scale):
    parameters={k:v.copy() for k,v in old.items() if k not in ('mean','scale')}
    for head in ('cost','exit'):
        weight=parameters[head+'_w0'].copy()
        parameters[head+'_w0']=weight*(scale/old['scale'])[:,None]
        parameters[head+'_b0']+=((mean-old['mean'])/old['scale'])@weight
    return parameters


def prepare_parameters(old,mean,scale,freeze_cost=False,preserve_normalization=False):
    if freeze_cost or preserve_normalization:
        # An affine first-layer rebase cannot compensate changes in clipping.
        # Preserve both initial head functions; trainability is set separately.
        return ({k:v.copy() for k,v in old.items() if k not in ('mean','scale')},
                old['mean'].copy(),old['scale'].copy())
    return rebase_normalization(old,mean,scale),mean,scale


def validate_extractor_cache(snapshot,current,paths):
    """Permit only the known eligibility-guard migration on still-eligible pairs.

    Feature/target/weight extraction must remain identical. This does not allow
    intervention-only evidence to inherit a formal-pair cache's provenance.
    """
    before=snapshot.read_text();after=current.read_text()
    if before==after:return 'byte-identical extraction source'
    old="    if not json.loads((path/'paired_comparison.json').read_text())['eligible_for_aggregate']:raise ValueError('Invalid pair')\n"
    new=("    from src.wmrl.sequence_data import verified_training_contract\n"
         "    if not verified_training_contract(json.loads((path/'paired_comparison.json').read_text())):\n"
         "        raise ValueError('Invalid sequence-training evidence')\n")
    if before.count(old)!=1 or before.replace(old,new)!=after:
        raise ValueError('Cached extraction changed beyond the verified eligibility guard')
    from src.wmrl.sequence_data import verified_training_contract
    for path in paths:
        pair=json.loads((path/'paired_comparison.json').read_text())
        if not pair['eligible_for_aggregate'] or not verified_training_contract(pair):
            raise ValueError('Replay does not satisfy both original and current eligibility guards')
    return 'only eligibility guard changed; all original replay pairs satisfy both guards; numerical extraction source identical'


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--old-cache',type=Path,required=True);ap.add_argument('--readout',type=Path,required=True)
    ap.add_argument('--train-data',type=Path,required=True);ap.add_argument('--validation-data',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True);ap.add_argument('--workers',type=int,default=6)
    ap.add_argument('--steps',type=int,default=10000);ap.add_argument('--cache-from',type=Path)
    ap.add_argument('--intervention-cache',type=Path,help='Additional complete fitting intervention histories; never finite-window reward labels')
    ap.add_argument('--prediction-loss-weight',type=float,default=0.);ap.add_argument('--lr',type=float,default=.0003)
    ap.add_argument('--cost-dropout',type=float,default=0.,help='Training-only inverted dropout on both complete conditional-cost hidden layers; deterministic audits')
    ap.add_argument('--unbiased-event-sampling',action='store_true',help='Oversample terminal and positive HDV rows with exact p/q correction and fixed training denominators')
    ap.add_argument('--seed-balanced-weight',type=float,default=0.,help='Additional equal-domain/seed/role risk, with training-only quarter-domain zero-MSE floors; no seed feature')
    ap.add_argument('--freeze-cost',action='store_true',help='Adapt only departure head; preserve all conditional cost parameters and parent normalization exactly')
    ap.add_argument('--preserve-normalization',action='store_true',help='Keep parent clipping coordinates and exact initial functions while adapting both complete heads')
    ap.add_argument('--seed',type=int,default=7931);a=ap.parse_args()
    if a.steps<=0 or a.lr<=0 or min(a.prediction_loss_weight,a.seed_balanced_weight)<0:ap.error('Invalid fitting budget/loss scale')
    if not 0<=a.cost_dropout<1 or (a.freeze_cost and a.cost_dropout):ap.error('Cost dropout requires trainable costs and probability in [0,1)')
    if a.seed_balanced_weight and not a.unbiased_event_sampling:ap.error('Seed-balanced comparison requires corrected event sampling')
    if a.freeze_cost and (a.seed_balanced_weight or a.prediction_loss_weight):ap.error('Departure-only fit uses event BCE; reward gradients into departure remain stopped')
    if a.output.exists():raise FileExistsError(a.output)
    source=ROOT/'src/wmrl/causal_features.py'
    if feature_signature(source)!=feature_signature(a.old_cache/'code_snapshot/src/wmrl/causal_features.py'):
        raise ValueError('Old cache features differ')
    old_protocol=json.loads((a.old_cache/'protocol.json').read_text())
    if not old_protocol.get('signed_history') or old_protocol.get('selection_full'):raise ValueError('Original signed 96/1024 cache required')
    paths={}
    for name,root,seeds,count in [('train',a.train_data,TRAIN,864),('validation',a.validation_data,VALIDATION,288)]:
        paths[name]=sorted(root.glob('f*/penetration_*/seed_*'))
        if len(paths[name])!=count or {int(p.name.split('_')[1]) for p in paths[name]}!=seeds:raise ValueError('Complete frozen seed pools required')
        for flow in (800,1000,1200,1400):
            report=json.loads((root/f'f{flow}/paired_matrix_report.json').read_text())
            if not report['pair_count_complete'] or report['completed_pair_count']!=count//4:raise ValueError('Incomplete policy replay')
    sizes={}
    for path in paths['validation']:
        with np.load(path/'controlled/runtime/rl_transitions.npz') as z:sizes[path]=len(z['time'])
    def plan(seed,batches):
        rng=np.random.default_rng(seed);out={p:[] for p in paths['validation']}
        for _ in range(batches*8):
            p=paths['validation'][int(rng.integers(len(paths['validation'])))];out[p].append(int(rng.integers(sizes[p]-30)))
        return out
    selection=plan(19021,96);audit=plan(29021,1024)
    a.output.mkdir(parents=True)
    save=lambda name,value:(a.output/name).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    protocol=dict(seed=a.seed,cache_seed=7931,steps=a.steps,batch=2048,lr=a.lr,
        old_cache=str(a.old_cache),train_data=str(a.train_data),validation_data=str(a.validation_data),
        train_seeds=sorted(TRAIN),validation_seeds=sorted(VALIDATION),validation_is_blind=False,
        training='old exploration plus all36 new-policy training seeds; original inverse inclusion/window correction',
        selection='minimum worst of 6 domain/role ratios on fixed96 windows; includes step0',
        audit='independent fixed1024 windows in each domain; every role<=.90 and whole-seed bootstrap95 upper<1 separately',
        normalization=('frozen parent mean/scale and exact cost-head bytes' if a.freeze_cost else 'frozen parent mean/scale; both complete heads train from exact parent functions' if a.preserve_normalization else 'weighted training mixture only; compensate both first layers for affine change; clipping change measured at step0'),
        preserve_normalization=a.preserve_normalization,
        freeze_conditional_cost=a.freeze_cost,
        cache_from=str(a.cache_from) if a.cache_from else None,prediction_loss_weight=a.prediction_loss_weight,
        intervention_cache=str(a.intervention_cache) if a.intervention_cache else None,
        unbiased_event_sampling=a.unbiased_event_sampling,
        seed_balanced_weight=a.seed_balanced_weight,seed_risk_floor_fraction=.25,
        seed_balanced_scope='auxiliary loss only, in addition to every original term; training seeds do not enter features; fixed96-window selection and1024 audit unchanged',
        estimator=('half uniform/quarter terminal/quarter positive HDV; p/q plus original replay weights; fixed training denominators' if a.unbiased_event_sampling else 'uniform rows; legacy within-batch ratio denominators'),
        prediction_loss='equal-domain role-normalized population MSE, training-only scale; no reward gradient into departure hazard',
        old_cache_sha256={n:hashlib.sha256((a.old_cache/n).read_bytes()).hexdigest() for n in ('train_cache.npz','validation_cache.npz')},
        parent_readout_sha256=hashlib.sha256(a.readout.read_bytes()).hexdigest(),
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),ROOT/'scripts/wmrl_fit_causal_rewards.py',ROOT/'scripts/wmrl_reward_sampling.py',source]},
        architecture_integration=False,actor_trained=False,formal_acceptance_evaluated=False)
    if a.cost_dropout:
        protocol.update(cost_dropout=a.cost_dropout,cost_dropout_scope='both128/64 conditional-cost hidden layers during training only; full deterministic inference and departure head unchanged; separate JAX RNG leaves row sampling identical')
    save('protocol.json',protocol)
    for name in protocol['source_sha256']:
        dest=a.output/'code_snapshot'/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,dest)
    new={}
    for split in ('train','validation'):
        if a.cache_from:
            cache_protocol=json.loads((a.cache_from/'protocol.json').read_text())
            for k in ('train_data','validation_data','old_cache_sha256'):
                if cache_protocol[k]!=protocol[k]:raise ValueError('Different cached replay contract: '+k)
            for name in ('src/wmrl/causal_features.py','scripts/wmrl_fit_causal_rewards.py'):
                if cache_protocol['source_sha256'][name]!=protocol['source_sha256'][name]:
                    if name!='scripts/wmrl_fit_causal_rewards.py':raise ValueError('Cached extraction changed')
                    snapshot=a.cache_from/'code_snapshot'/name
                    if hashlib.sha256(snapshot.read_bytes()).hexdigest()!=cache_protocol['source_sha256'][name]:
                        raise ValueError('Extraction snapshot hash differs')
                    protocol['cache_extractor_compatibility']=validate_extractor_cache(snapshot,ROOT/name,paths['train']+paths['validation'])
            path=a.cache_from/(split+'_new_cache.npz');new[split]=load(path)
            protocol[split+'_cache_sha256']=hashlib.sha256(path.read_bytes()).hexdigest();save('protocol.json',protocol)
        else:
            tasks=[(str(p),2304+i,selection.get(p,[]),audit.get(p,[]),True,True,False) for i,p in enumerate(paths[split])]
            with ProcessPoolExecutor(a.workers,mp_context=mp.get_context('spawn')) as pool:
                rows=[]
                for i,row in enumerate(pool.map(extract,tasks,chunksize=2)):
                    rows.append(row)
                    if (i+1)%144==0:print(json.dumps(dict(extract=split,episodes=i+1)),flush=True)
            new[split]={k:np.concatenate([r[k] for r in rows]) for k in rows[0]};del rows
            np.savez_compressed(a.output/(split+'_new_cache.npz'),**new[split])
    old_train=load(a.old_cache/'train_cache.npz');old_val=load(a.old_cache/'validation_cache.npz')
    domain=np.r_[np.zeros(len(old_train['weight']),np.int32),np.ones(len(new['train']['weight']),np.int32)]
    train={k:np.concatenate([old_train[k],new['train'][k]]) for k in old_train};del old_train
    domains={'old_exploration':old_val,'new_policy':new['validation']};del new
    if a.intervention_cache:
        from scripts.wmrl_intervention_reward_cache import load_verified
        extra,extra_protocol=load_verified(a.intervention_cache)
        if set(extra)!=set(train):raise ValueError('Additional cache schema differs')
        train={k:np.concatenate([v,extra[k]]) for k,v in train.items()}
        domain=np.r_[domain,np.full(len(extra['weight']),2,np.int32)]
        protocol['intervention_cache_verification']=extra_protocol
        protocol['training']+='; all complete fitting interventions as a third training domain; response-held seeds excluded'
        protocol['source_sha256']['scripts/wmrl_intervention_reward_cache.py']=hashlib.sha256((ROOT/'scripts/wmrl_intervention_reward_cache.py').read_bytes()).hexdigest()
        shutil.copyfile(ROOT/'scripts/wmrl_intervention_reward_cache.py',a.output/'code_snapshot/scripts/wmrl_intervention_reward_cache.py')
        del extra
    domain_count=len(np.unique(domain))
    role=lambda d:np.stack([d['icv'],d['icv'],1-d['icv']],-1)*d['has'][:,None]
    for name,d in domains.items():
        counts=(role(d)*d['audit_weight'][:,None]).sum(0,dtype=np.float64);population=float(d['audit_weight'].sum(dtype=np.float64))
        expected=([676580,676580,702080],1515675) if name=='old_exploration' else ([659090,659090,694974],1484418)
        if not np.array_equal(counts,expected[0]) or population!=expected[1]:raise ValueError('Fixed domain audit denominator changed')
    w=train['weight'];raw=train['inputs']
    mean=np.average(raw,axis=0,weights=w);scale=np.maximum(np.sqrt(np.average((raw-mean)**2,axis=0,weights=w)),.1)
    old=load(a.readout);parameters,mean,scale=prepare_parameters(old,mean,scale,a.freeze_cost,a.preserve_normalization)
    tx=np.clip((raw-mean)/scale,-20,20);ty=train['target'];tr=role(train);te=train['exit']
    if a.seed_balanced_weight:
        seed_coeff,seed_statistics=seed_risk_weights(w,tr,ty,domain,train['seed'])
        save('seed_risk_training_statistics.json',seed_statistics)
    else:seed_coeff=None
    del raw,train
    reward_scale=np.stack([(ty**2*tr*(w*(domain==d))[:,None]).sum(0,dtype=np.float64)/
        np.maximum((tr*(w*(domain==d))[:,None]).sum(0,dtype=np.float64),1) for d in range(domain_count)])
    fixed=denominators(w,tr,te,ty,domain)
    terminal_indices=np.flatnonzero(te>0);positive_indices=np.flatnonzero(ty[:,2]>0)
    protocol['training_denominators']={k:np.asarray(v).tolist() for k,v in fixed.items()}
    protocol['domain_training_zero_mse']=reward_scale.tolist();save('protocol.json',protocol)
    for d in domains.values():d['x']=np.clip((d['inputs']-mean)/scale,-20,20);d['roles']=role(d);del d['inputs']
    import jax,jax.numpy as jnp,optax
    if not any(d.platform=='gpu' for d in jax.devices()):raise RuntimeError('GPU required')
    p=jax.tree.map(jnp.asarray,parameters);optimizer=optax.chain(optax.clip_by_global_norm(10),optax.adam(a.lr));state=optimizer.init(p)
    def decode(p,x,key=None):
        z=x
        for i in range(2):
            z=jax.nn.leaky_relu(z@p[f'cost_w{i}']+p[f'cost_b{i}'],.01)
            z=dropout_hidden(z,a.cost_dropout,jax.random.fold_in(key,i) if key is not None else None)
        z=z@p['cost_w2']+p['cost_b2']
        h=(jax.nn.leaky_relu(x@p['exit_w0']+p['exit_b0'],.01)@p['exit_w1']+p['exit_b1'])[:,0]
        amp=jnp.stack([z[:,0],jax.nn.sigmoid(z[:,1]),jax.nn.sigmoid(z[:,2])*jax.nn.softplus(z[:,3])],-1)
        return z,amp,h
    @jax.jit
    def update(p,state,x,y,r,e,w,domain,seed_coefficient,key):
        def objective(p):
            z,amp,h=decode(p,x,key);average=lambda v,w:(v*w).sum()/jnp.maximum(w.sum(),1)
            bce=lambda v,t:jax.nn.softplus(v)-v*t
            positive=(y[:,2]>0).astype(jnp.float32);terminal=r*e[:,None]*w[:,None]
            cost=(average((amp[:,0]-y[:,0])**2,terminal[:,0])+average(bce(z[:,1],y[:,1]),terminal[:,1])+
                average(bce(z[:,2],positive),terminal[:,2])+average((jax.nn.softplus(z[:,3])-y[:,2])**2,terminal[:,2]*positive))/4
            prediction=amp*jax.lax.stop_gradient(jax.nn.sigmoid(h))[:,None]
            population_loss=sum(average((prediction[:,k]-y[:,k])**2,r[:,k]*w*(domain==d))/reward_scale[d,k]
                                for d in range(domain_count) for k in range(3))/(3*domain_count)
            hazard=average(bce(h,e),w)
            if a.unbiased_event_sampling:
                avg=lambda v,weights,denom:fixed_average(v,weights,denom,fixed['rows'],jnp)
                cost=(avg((amp[:,0]-y[:,0])**2,terminal[:,0],fixed['cost'][0])+
                      avg(bce(z[:,1],y[:,1]),terminal[:,1],fixed['cost'][1])+
                      avg(bce(z[:,2],positive),terminal[:,2],fixed['cost'][2])+
                      avg((jax.nn.softplus(z[:,3])-y[:,2])**2,terminal[:,2]*positive,fixed['cost'][3]))/4
                hazard=avg(bce(h,e),w,fixed['hazard'])
                population_loss=sum(avg((prediction[:,k]-y[:,k])**2,r[:,k]*w*(domain==d),fixed['population'][d,k])/reward_scale[d,k]
                                    for d in range(domain_count) for k in range(3))/(3*domain_count)
            seed_risk=jnp.mean(jnp.sum((prediction-y)**2*r*w[:,None]*seed_coefficient,-1)) if a.seed_balanced_weight else 0.
            return cost+.5*hazard+a.prediction_loss_weight*population_loss+a.seed_balanced_weight*seed_risk
        loss,g=jax.value_and_grad(objective)(p)
        if a.freeze_cost:g={k:jnp.zeros_like(v) if k.startswith('cost_') else v for k,v in g.items()}
        u,state=optimizer.update(g,state,p)
        return optax.apply_updates(p,u),state,loss
    @jax.jit
    def predict(p,x):
        _,amp,h=decode(p,x);return amp*jax.nn.sigmoid(h)[:,None],jax.nn.sigmoid(h)
    def predictions(p,d):
        parts=[tuple(map(np.asarray,predict(p,d['x'][i:i+65536]))) for i in range(0,len(d['x']),65536)]
        return tuple(np.concatenate([r[k] for r in parts]) for k in (0,1))
    def evaluate(pred,d,key):
        role=d['roles'];weight=d[key];error=((pred-d['target'])**2*role*weight[:,None]).sum(0,dtype=np.float64)
        zero=(d['target']**2*role*weight[:,None]).sum(0,dtype=np.float64)
        return dict(ratios=(error/zero).tolist())
    best=float('inf');chosen=None;rng=np.random.default_rng(a.seed)
    for step in range(a.steps+1):
        if step:
            if a.unbiased_event_sampling:
                ix,importance=event_sample(rng,terminal_indices,positive_indices,len(tx),2048)
            else:ix=rng.integers(len(tx),size=2048);importance=1.
            coefficient=seed_coeff[ix] if seed_coeff is not None else np.zeros((len(ix),3),np.float32)
            p,state,loss=update(p,state,tx[ix],ty[ix],tr[ix],te[ix],w[ix]*importance,domain[ix],coefficient,jax.random.key(a.seed+step))
            if not np.isfinite(float(loss)):raise ValueError('Nonfinite adaptation')
        if step%500==0 or step==a.steps:
            scores={name:evaluate(predictions(p,d)[0],d,'selection_weight') for name,d in domains.items()}
            record=dict(step=step,domains=scores,loss=float(loss) if step else None);print(json.dumps(record),flush=True)
            with (a.output/'fit.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
            score=max(max(v['ratios']) for v in scores.values())
            if score<best:
                best=score;chosen=record;np.savez(a.output/'readout.npz',**jax.device_get(p),mean=mean,scale=scale)
            if step>=a.steps-1000:np.savez(a.output/f'step_{step:05d}.npz',**jax.device_get(p),mean=mean,scale=scale)
    saved=load(a.output/'readout.npz');p={k:v for k,v in saved.items() if k not in ('mean','scale')};reports={}
    for name,d in domains.items():
        pred,h=predictions(p,d);report=evaluate(pred,d,'audit_weight');weights=d['roles']*d['audit_weight'][:,None]
        es=np.stack([((pred-d['target'])**2*weights)[d['seed']==s].sum(0,dtype=np.float64) for s in sorted(VALIDATION)])
        zs=np.stack([(d['target']**2*weights)[d['seed']==s].sum(0,dtype=np.float64) for s in sorted(VALIDATION)])
        ix=np.random.default_rng(61115).integers(12,size=(4000,12));ci=np.quantile(es[ix].sum(1)/zs[ix].sum(1),[.025,.975],axis=0).T
        report.update(bootstrap95_ratio=ci.tolist(),reward_gate=bool(max(report['ratios'])<=.9 and np.all(ci[:,1]<1)),
            departure_recall=float((d['audit_weight']*d['exit']*(h>=.5)).sum()/np.maximum((d['audit_weight']*d['exit']).sum(),1)))
        reports[name]=report
    if a.freeze_cost:
        for name in [k for k in old if k.startswith('cost_') or k in ('mean','scale')]:
            if not np.array_equal(saved[name],old[name]):raise AssertionError('Frozen conditional-cost function changed')
        save('frozen_integrity.json',dict(all_conditional_cost_parameters_byte_equal=True,parent_normalization_byte_equal=True))
    elif a.preserve_normalization:
        for name in ('mean','scale'):
            if not np.array_equal(saved[name],old[name]):raise AssertionError('Frozen parent normalization changed')
        save('frozen_integrity.json',dict(parent_normalization_byte_equal=True,conditional_cost_heads_trainable=True))
    result=dict(selection=chosen,domains=reports,reward_gate=all(r['reward_gate'] for r in reports.values()),architecture_integration=False,actor_trained=False)
    save('reward_audit.json',result);print(json.dumps(result),flush=True)


if __name__=='__main__':main()
