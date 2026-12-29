#!/usr/bin/env python3
"""Verify full held-pool GPU forecast bytes across a loss-only extension.

Additional returned scalar losses can change fused floating-point reductions.
This verifies every original forward tensor independently, with all four held
domains, mean priors and four original shared sampled-prior draws. No gate,
weight, outcome, input or training result is modified.
"""
from pathlib import Path
import argparse,gc,importlib.util,json,os,pickle,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from scripts.wmrl_atomic_json import write
from scripts.wmrl_audit_reward_training_fit import sha
from scripts.wmrl_compare_absolute_motion import verify_inference_change,verify_protocols,verify_training_change
from scripts.wmrl_verify_optimizer_control import compare_numeric


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for n in ('baseline','candidate','old-root','new-root','model','output'):ap.add_argument('--'+n,type=Path,required=True)
    a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='2':raise ValueError('GPU2 required')
    load=lambda p:json.loads(p.read_text())
    before=load(a.baseline/'protocol.json');after=load(a.candidate/'protocol.json')
    verify_protocols(before,after)
    verify_training_change((a.old_root/'scripts/wmrl_adapt_action_dynamics.py').read_text(),(a.new_root/'scripts/wmrl_adapt_action_dynamics.py').read_text())
    verify_inference_change((a.old_root/'src/wmrl/action_response.py').read_text(),(a.new_root/'src/wmrl/action_response.py').read_text())
    for n,h in before['code_sha256'].items():
        if sha(a.old_root/n)!=h:raise ValueError('Original source changed')
        if sha(a.new_root/n)!=after['code_sha256'][n]:raise ValueError('Actual extended source changed')
        if n.startswith('src/wmrl/') and n!='src/wmrl/action_response.py' and sha(ROOT/n)!=h:raise ValueError('Shared inference dependency changed')
    with a.model.open('rb') as f:model=pickle.load(f)
    with (a.candidate/'selected_model.pkl').open('rb') as f:selected=pickle.load(f)
    if selected['dynamics_adaptation']['step']!=0 or sha(a.model)!=before['parent_sha256']:raise ValueError('Actual unchanged selected parent required')
    checked=0
    for k,v in model['params'].items():
        w=selected['params'][k]
        if v.dtype!=w.dtype or v.shape!=w.shape or v.tobytes()!=w.tobytes():raise ValueError('Initial weights changed: '+k)
        checked+=1
    modules=[]
    for name,root in [('old_forward',a.old_root),('extended_forward',a.new_root)]:
        spec=importlib.util.spec_from_file_location(name,root/'src/wmrl/action_response.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);modules.append(module)
    files=[Path(__file__),ROOT/'scripts/wmrl_atomic_json.py',ROOT/'scripts/wmrl_audit_reward_training_fit.py',
        ROOT/'scripts/wmrl_compare_absolute_motion.py',ROOT/'scripts/wmrl_verify_optimizer_control.py',a.model,
        a.candidate/'selected_model.pkl',a.baseline/'protocol.json',a.candidate/'protocol.json',
        *[root/n for root in (a.old_root,a.new_root) for n in before['code_sha256']]]
    hashes={str(p.resolve()):sha(p) for p in files}
    scalar=[]
    def original_metrics(value):
        return {k:original_metrics(v) for k,v in value.items() if k not in ('absolute_motion','survival')} if isinstance(value,dict) else value
    for name in ('initial_held.json','initial_held_domains.json'):
        scalar.append(compare_numeric(original_metrics(load(a.baseline/name)),original_metrics(load(a.candidate/name)),rtol=5e-6))
    result=dict(status='preparing',scope=__doc__,source_sha256=hashes,parent_parameter_arrays_byte_equal=checked,
        original_non_survival_initial_metrics_verified=scalar,
        original_scalar_survival_guard='failed and retained; no threshold changed',
        domains={},forward_arrays_byte_equal=0,forward_elements_byte_equal=0,model_updated=False,formal_acceptance_evaluated=False)
    write(a.output,result)
    import jax,jax.numpy as jnp
    if not any(d.platform=='gpu' for d in jax.devices()):raise ValueError('GPU required')
    p=jax.tree.map(jnp.asarray,model['params']);mean=jnp.asarray(model['mean']);scale=jnp.asarray(model['scale'])
    functions={}
    for name,module in zip(('original','extended'),modules):
        for stochastic in (False,True):
            functions[name,stochastic]=jax.jit(lambda b,key,module=module,stochastic=stochastic:
                module.response_predictions(p,b,mean,scale,key,20,stochastic,before['motion_recovery'],True))
    held=set(before['response_held_training_seeds']);total=0
    for path in before['sources']['responses']+before['sources']['additional_training_responses']:
        rows,manifest=modules[0].load(path,'train')
        if manifest!=before['response_manifest'][path]:raise ValueError('Original complete data changed')
        rows=[r for r in rows if r['metadata']['seed'] in held];total+=len(rows);count=elements=0
        for i in range(0,len(rows),4):
            batch=modules[0].sample(rows,range(i,min(i+4,len(rows))))
            keys=[(False,19511+i)]+[(True,29511+i+10000*d) for d in range(4)]
            for stochastic,key in keys:
                old=jax.device_get(functions['original',stochastic](batch,jax.random.key(key)))
                new=jax.device_get(functions['extended',stochastic](batch,jax.random.key(key)))
                if old.keys()!=new.keys():raise ValueError('Forecast structure changed')
                for k,v in old.items():
                    w=new[k]
                    if v.dtype!=w.dtype or v.shape!=w.shape or v.tobytes()!=w.tobytes():raise ValueError('Forecast bytes differ: '+k)
                    count+=1;elements+=v.size
        result['domains'][path]=dict(cases=len(rows),arrays_byte_equal=count,elements_byte_equal=elements)
        result['forward_arrays_byte_equal']+=count;result['forward_elements_byte_equal']+=elements
        write(a.output,result);print(json.dumps(dict(domain=path,**result['domains'][path])),flush=True)
        del rows;gc.collect()
    if total!=824:raise ValueError('Incomplete held population')
    if any(sha(path)!=digest for path,digest in hashes.items()):raise ValueError('Source changed')
    result.update(status='complete',held_cases=total,all_original_forward_tensors_byte_equal=True);write(a.output,result)


if __name__=='__main__':main()
