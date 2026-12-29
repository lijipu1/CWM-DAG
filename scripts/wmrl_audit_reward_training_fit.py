#!/usr/bin/env python3
"""Score complete current reward training populations without updating weights.

The original frozen trainer's complete decoder is executed directly. Comparing
fit and fixed validation errors distinguishes optimization from generalization;
no sample, vehicle outcome, network layer or original reward is discarded.
"""
from pathlib import Path
import argparse,ast,gc,hashlib,json,os,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from scripts.wmrl_atomic_json import write


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for n in ('source-root','baseline','candidate','old-cache','policy-cache','intervention-cache','output'):
        ap.add_argument('--'+n,type=Path,required=True)
    a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    if os.environ.get('JAX_PLATFORMS')!='cpu':raise ValueError('CPU-only diagnostic required')
    load=lambda p:json.loads(p.read_text())
    protocol=load(a.candidate/'protocol.json')
    for n,h in protocol['source_sha256'].items():
        if sha(a.source_root/n)!=h:raise ValueError('Actual frozen numeric source required: '+n)
    source=a.source_root/'scripts/wmrl_adapt_policy_readout.py'
    tree=ast.parse(source.read_text());functions=[n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='decode']
    if len(functions)!=1:raise ValueError('One complete original decoder required')
    import jax,jax.numpy as jnp
    namespace=dict(jax=jax,jnp=jnp)
    exec(compile(ast.Module(body=functions,type_ignores=[]),str(source),'exec'),namespace)
    decode=namespace['decode']
    @jax.jit
    def predict(p,x):
        _,amplitude,hazard=decode(p,x)
        probability=jax.nn.sigmoid(hazard)
        return amplitude*probability[:,None],amplitude,probability
    readouts={};models={};expect={}
    for name,directory in [('baseline',a.baseline),('expanded',a.candidate)]:
        path=directory/'readout.npz'
        with np.load(path) as z:readouts[name]={k:z[k] for k in z.files}
        models[name]=dict(path=str(path.resolve()),sha256=sha(path))
        expect[name]=load(directory/'reward_audit.json')['domains']
    for key in ('mean','scale'):
        left,right=[r[key] for r in readouts.values()]
        if left.dtype!=right.dtype or left.shape!=right.shape or left.tobytes()!=right.tobytes():
            raise ValueError('This control requires the same frozen normalization')
    parameters={n:{k:jnp.asarray(v) for k,v in r.items() if k not in ('mean','scale')} for n,r in readouts.items()}
    mean,scale=readouts['expanded']['mean'],readouts['expanded']['scale']
    pools=[('old_exploration','validation',a.old_cache/'validation_cache.npz','audit_weight'),
           ('new_policy','validation',a.policy_cache/'validation_new_cache.npz','audit_weight'),
           ('old_exploration','current_training',a.old_cache/'train_cache.npz','weight'),
           ('new_policy','current_training',a.policy_cache/'train_new_cache.npz','weight'),
           ('expanded_interventions','current_training',a.intervention_cache/'train_cache.npz','weight')]
    files=[Path(__file__),ROOT/'scripts/wmrl_atomic_json.py',*[a.source_root/n for n in protocol['source_sha256']],
           *[directory/n for directory in (a.baseline,a.candidate) for n in ('protocol.json','reward_audit.json')],
           *[Path(v['path']) for v in models.values()],*[p for _,_,p,_ in pools]]
    hashes={str(p.resolve()):sha(p) for p in files}
    expected_cache_hashes=[protocol['old_cache_sha256']['validation_cache.npz'],protocol['validation_cache_sha256'],
                          protocol['old_cache_sha256']['train_cache.npz'],protocol['train_cache_sha256'],
                          protocol['intervention_cache_verification']['cache_sha256']]
    for (_,_,path,_),expected in zip(pools,expected_cache_hashes):
        if hashes[str(path.resolve())]!=expected:raise ValueError('Different original data: '+str(path))
    result=dict(status='running',scope=__doc__,models=models,input_sha256=hashes,
        caveat='The expanded model trained on every current_training row; the older baseline did not see the added intervention suffix. Validation is the existing development population, not blind.',
        original_decoder_ast_sha256=hashlib.sha256(ast.dump(functions[0],include_attributes=False).encode()).hexdigest(),
        domains={},model_updated=False,formal_acceptance_evaluated=False)
    save=lambda:write(a.output,result)
    save();training_rows=0
    for domain,split,path,weight_key in pools:
        with np.load(path) as z:d={k:z[k] for k in ('inputs','target','has','icv','exit','seed',weight_key)}
        rows=len(d['inputs']);training_rows+=rows if split=='current_training' else 0
        totals={n:dict(error=np.zeros(3),zero=np.zeros(3),contexts=np.zeros(3),terminal_error=np.zeros(3),
            conditional_error=np.zeros(3),conditional_zero=np.zeros(3),seed_error={}) for n in models}
        for start in range(0,rows,32768):
            sl=slice(start,min(start+32768,rows));y=d['target'][sl];w=d[weight_key][sl];event=d['exit'][sl]
            roles=np.stack([d['icv'][sl],d['icv'][sl],1-d['icv'][sl]],-1)*d['has'][sl,None]
            zero=y*y*roles*w[:,None];context=roles*w[:,None];x=np.clip((d['inputs'][sl]-mean)/scale,-20,20)
            for name,p in parameters.items():
                pred,amplitude,_=jax.device_get(predict(p,x));error=(pred-y)**2*roles*w[:,None]
                t=totals[name];t['error']+=error.sum(0,dtype=np.float64);t['zero']+=zero.sum(0,dtype=np.float64)
                t['contexts']+=context.sum(0,dtype=np.float64);t['terminal_error']+=(error*event[:,None]).sum(0,dtype=np.float64)
                t['conditional_error']+=((amplitude-y)**2*roles*(w*event)[:,None]).sum(0,dtype=np.float64)
                t['conditional_zero']+=(zero*event[:,None]).sum(0,dtype=np.float64)
                for seed in np.unique(d['seed'][sl]):
                    e=t['seed_error'].setdefault(int(seed),np.zeros((2,3)))
                    take=d['seed'][sl]==seed;e[0]+=error[take].sum(0,dtype=np.float64);e[1]+=zero[take].sum(0,dtype=np.float64)
        results={}
        for name,t in totals.items():
            ratios=t['error']/t['zero']
            if not np.isfinite(ratios).all():raise ValueError('Missing or invalid reward population')
            row=dict(ratios=ratios.tolist(),weighted_contexts=t['contexts'].tolist(),zero_mse=(t['zero']/t['contexts']).tolist(),
                terminal_error_fraction=(t['terminal_error']/t['error']).tolist(),
                terminal_conditional_mse_to_zero=(t['conditional_error']/t['conditional_zero']).tolist(),
                per_seed={str(s):dict(error=v[0].tolist(),zero=v[1].tolist()) for s,v in sorted(t['seed_error'].items())})
            if split=='validation':
                np.testing.assert_allclose(ratios,expect[name][domain]['ratios'],rtol=5e-6,atol=1e-7)
                expected=[676580,676580,702080] if domain=='old_exploration' else [659090,659090,694974]
                np.testing.assert_array_equal(t['contexts'],expected)
                row['original_gpu_ratios_reproduced_within_float32_tolerance']=True
            else:
                index=['old_exploration','new_policy','expanded_interventions'].index(domain)
                np.testing.assert_allclose(row['weighted_contexts'],protocol['training_denominators']['population'][index],rtol=1e-12)
                np.testing.assert_allclose(row['zero_mse'],protocol['domain_training_zero_mse'][index],rtol=1e-12)
            results[name]=row
        result['domains'][split+'/'+domain]=dict(rows=rows,models=results);save()
        print(json.dumps(dict(domain=domain,split=split,rows=rows,ratios={n:r['ratios'] for n,r in results.items()})),flush=True)
        del d,totals;gc.collect()
    if training_rows!=protocol['training_denominators']['rows']:raise ValueError('Incomplete training population')
    if any(sha(Path(p))!=h for p,h in hashes.items()):raise ValueError('Input changed during diagnostic')
    result.update(status='complete',complete_training_rows=training_rows);save()


if __name__=='__main__':main()
