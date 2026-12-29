import numpy as np
import jax
import jax.numpy as jnp
from src.wmrl import rssm as M,causal_rewards as C
from scripts.wmrl_fit_cached_nonlinear_graph_reward import graph_features,merged_parameters


def test_full_graph_hidden_training_keeps_icv_hazard_and_backbone_intact():
    rng=np.random.default_rng(91);readout={}
    for name,sizes in [('cost',[349,128,64,4]),('exit',[349,64,1])]:
        for i,(a,b) in enumerate(zip(sizes[:-1],sizes[1:])):
            readout[f'{name}_w{i}']=(rng.normal(size=(a,b))*.03).astype(np.float32)
            readout[f'{name}_b{i}']=np.full(b,.1,np.float32)
    readout.update(mean=np.zeros(349,np.float32),scale=np.ones(349,np.float32))
    p=jax.tree.map(jnp.asarray,C.upgrade(M.init(91),[readout]));dim=p['causal_graph_w'].shape[0]
    head=dict(w=jnp.zeros((dim,2)),b=jnp.zeros(2),event_w=p['event_reward0_w'],event_b=p['event_reward0_b'])
    graph=jnp.asarray(rng.normal(size=(3,dim)),jnp.float32)
    features=np.zeros((3,349),np.float32);features[:2,12]=1;features[2,14]=1
    features=jnp.asarray(features);mask=jnp.ones(3)
    mean=jnp.asarray(rng.normal(size=dim),jnp.float32);scale=jnp.ones(dim)*2
    decode=lambda head:C.from_features(merged_parameters(p,head,mean,scale),features,mask,graph_features(head,graph),jnp)
    original=decode(head)
    changed=dict(head,w=jnp.full((dim,2),.003),event_w=head['event_w']+.01)
    result=decode(changed)
    np.testing.assert_array_equal(result[0][...,:2],original[0][...,:2])
    np.testing.assert_array_equal(result[1],original[1])
    assert not np.array_equal(result[0][2,2],original[0][2,2])
    gradients=jax.grad(lambda head:decode(head)[0][2,2])(changed)
    assert np.linalg.norm(gradients['event_w'])>0
    assert np.linalg.norm(gradients['event_b'])>0
    merged=merged_parameters(p,changed,mean,scale);C.validate(merged)
    for key,value in p.items():
        if key not in ('event_reward0_w','event_reward0_b','causal_graph_w','causal_graph_b'):
            np.testing.assert_array_equal(merged[key],value)
    # Unclipped affine normalization folds back into the deployed graph head.
    new_graph=graph_features(changed,graph)
    np.testing.assert_allclose(new_graph@merged['causal_graph_w'][:,2:4]+merged['causal_graph_b'][2:4],
                               ((new_graph-mean)/scale)@changed['w']+changed['b'],rtol=2e-5,atol=1e-6)
