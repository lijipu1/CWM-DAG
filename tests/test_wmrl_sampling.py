"""Tail mining preserves the original population objective through proposal weights."""
import numpy as np
from src.wmrl import sequence_data as D


def test_exact_window_proposal_recovers_uniform_population_expectation():
    lengths=[17,25];frames=[np.array([4,8,9,15]),np.array([],int)]
    proposals=[];uniforms=[];values=[]
    for total,tail in zip(lengths,frames):
        q,valid=D.tail_window_distribution(total,8,tail)
        brute=np.zeros(total-8+1)
        for frame in valid:
            lo=max(0,frame-7);hi=min(frame-4,total-8)
            brute[lo:hi+1]+=1/(len(valid)*(hi-lo+1))
        np.testing.assert_allclose(q,brute,atol=1e-14)
        proposals.append(q);uniforms.append(np.ones_like(q)/(2*len(q)))
        values.append(np.arange(len(q))**2+3*total)
    u=np.concatenate(uniforms);q=np.concatenate(proposals);v=np.concatenate(values)
    for tail_fraction in (.25,.5,.75):
        mixture=(1-tail_fraction)*u+tail_fraction*q
        weight=u/mixture
        np.testing.assert_allclose(np.sum(mixture*weight*v),np.sum(u*v),rtol=1e-13)
        # Without correction the deliberately difficult windows change the target.
        assert abs(np.sum(mixture*v)-np.sum(u*v))>1


def test_sampling_weight_changes_loss_only_not_forward_inputs():
    # Small episodes carry their start position in a feature for an exact audit.
    def episode(total,critical):
        x=np.zeros((total,1,30),np.float32);x[...,12]=1;x[:,0,15]=np.arange(total)
        mask=np.ones((total,1),bool);y=np.zeros((total,1,2),np.float32);y[critical]=4
        return dict(x=x,mask=mask,ctrl=mask,vid=np.zeros((total,1),np.int32),lane=np.zeros((total,1),np.int32),
            previous=np.zeros((total,1,3)),action=np.zeros((total,1,3)),reward=np.zeros((total,3)),done=np.zeros(total),
            y=y,has=mask,returns=np.zeros((total,3)),token_reward=np.zeros((total,1,3)),
            token_returns=np.zeros((total,1,3)),survival=mask)
    episodes=[episode(24,[7,8,15]),episode(30,[])]
    a=D.sample(episodes,np.random.default_rng(35),8,8,tail_fraction=.5)
    b=D.sample(episodes,np.random.default_rng(35),8,8,tail_fraction=.5,importance_correct=False)
    for k in a:
        if k!='sampling_weight':np.testing.assert_array_equal(a[k],b[k])
    assert not np.allclose(a['sampling_weight'],1)
    np.testing.assert_array_equal(b['sampling_weight'],1)


def test_population_regression_prefers_median_despite_tail_mining():
    import jax
    import jax.numpy as jnp
    from src.wmrl import rssm as M,rssm_training as T
    steps=6;n=1
    x=np.zeros((steps,2,n,M.F),np.float32);x[...,0]=1;x[...,12]=1;x[...,15]=.4;x[...,16]=.5
    mask=np.ones(x.shape[:-1],np.float32)
    y=np.zeros((steps,2,n,2),np.float32);y[:,1]=10
    b=dict(x=x,mask=mask,ctrl=mask,vid=np.zeros(mask.shape,np.int32),lane=np.zeros(mask.shape,np.int32),
        previous=np.zeros((*mask.shape,3)),action=np.zeros((*mask.shape,3)),reward=np.zeros((steps,2,3)),
        done=np.zeros((steps,2)),token_reward=np.zeros((*mask.shape,3)),survival=mask,has=mask,y=y,
        sampling_weight=np.broadcast_to(np.array([1.8,.2]),(steps,2)))
    b=jax.tree.map(jnp.asarray,b);p=jax.tree.map(jnp.asarray,M.init(4));p['aux1_w']=jnp.zeros_like(p['aux1_w'])
    def loss(value,contract):
        params=dict(p,aux1_b=jnp.array([value,value,0.]))
        return T.model_loss(params,b,jnp.zeros(M.F),jnp.ones(M.F),jax.random.key(1),
            multi_step_weight=0.,aux_regression=contract)[1]['aux_reg']
    # 90% zero delay, 10% 10 s: median=0, mean=1 s (=.2 normalized).
    assert float(loss(0.,'population_mae'))<float(loss(.2,'population_mae'))
    assert float(loss(.2,'legacy_huber'))<float(loss(0.,'legacy_huber'))
