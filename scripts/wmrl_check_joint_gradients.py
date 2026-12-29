#!/usr/bin/env python3
"""Read-only real-batch derivative audit of the complete Dreamer loss."""
import argparse
import hashlib
import json
from pathlib import Path
import pickle
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--replay',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True)
    from src.wmrl.dreamer_joint import make_agent,configuration
    from src.wmrl.dreamer_traffic import sample_batch
    import jax
    import jax.numpy as jnp
    import ninjax as nj
    agent=make_agent(configuration(a.output,batch_size=1,batch_length=8,gate_enabled=False))
    with a.checkpoint.open('rb') as f: snapshot=pickle.load(f)
    agent.load(snapshot)
    with np.load(a.replay) as z: episode={k:z[k] for k in agent.spaces}
    batch=sample_batch([episode],1,8,np.random.default_rng(73))
    terms=['policy','rew','value','repval','dyn','rep']
    groups=['enc','dyn','dec','rew','con','pol','val','availability']
    model=agent.model
    def losses(data):
        carry=model.init_train(1)
        carry,obs,prevact,_=model._apply_replay_context(carry,data)
        _,(_,_,outs,_)=model.loss(carry,obs,prevact,False)
        return jnp.stack([outs['losses'][k].mean() for k in terms]),prevact
    pure=nj.pure(losses)
    with jax.transfer_guard('allow'):
        state=jax.device_put(snapshot['params'])
        data=jax.device_put(batch)
        variables={k:v for k,v in state.items() if k.split('/')[0] in groups}
        constants={k:v for k,v in state.items() if k not in variables}
        def target(params,data):
            return pure({**constants,**params},data,seed=73)[1][0]
        def norms(params,data):
            jac=jax.jacrev(target)(params,data)
            result={}
            for g in groups:
                arrays=[v.reshape(len(terms),-1) for k,v in jac.items() if k.startswith(g+'/')]
                result[g]=jnp.sqrt(sum(jnp.square(v).sum(-1) for v in arrays))
            return result
        values=jax.device_get(jax.jit(norms)(variables,data))
        _,(loss_values,prevact)=jax.jit(pure)(state,data,seed=73)
        prevact=jax.device_get(prevact);loss_values=jax.device_get(loss_values)
    for key in agent.act_space:
        np.testing.assert_array_equal(prevact[key],batch[key][:,:-1])
    table={t:{g:float(values[g][i]) for g in groups} for i,t in enumerate(terms)}
    assert all(np.isfinite(list(v.values())).all() for v in table.values())
    assert table['policy']['pol']>0
    assert all(table['policy'][g]==0 for g in groups if g!='pol')
    assert table['value']['val']>0
    assert all(table['value'][g]==0 for g in groups if g!='val')
    assert all(table['rew'][g]>0 for g in ['enc','dyn','rew'])
    assert table['rew']['pol']==0 and table['rew']['val']==0
    assert table['repval']['val']>0
    result=dict(passed=True,terms=table,loss_values=np.asarray(loss_values).tolist(),
        checkpoint_sha256=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),
        replay_sha256=hashlib.sha256(a.replay.read_bytes()).hexdigest(),
        previous_action_alignment=True,read_only=True,
        interpretation='Policy REINFORCE updates policy only; reward teaches representation/dynamics; value targets are stopped; replay-value representation gradients are intentional. Local gradient existence does not establish traffic improvement.')
    (a.output/'gradient_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
