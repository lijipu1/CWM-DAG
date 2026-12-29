import numpy as np
from src.wmrl import rssm as M,action_response as R


def small_batch():
    raw=np.zeros((4,1,4,M.F),np.float32);raw[...,0]=1;raw[...,12]=1;raw[...,15]=.7;raw[...,16]=.5
    return dict(prefix_x=raw,prefix_mask=np.ones((4,1,4),np.float32),prefix_ctrl=np.ones((4,1,4),np.float32),
        prefix_vid=np.broadcast_to(np.arange(4,dtype=np.int32),(4,1,4)),prefix_lane=np.zeros((4,1,4),np.int32),
        prefix_previous=np.zeros((4,1,4,3),np.float32),reward_history=np.zeros((1,4,259),np.float32),
        action=np.zeros((3,2,1,4,3),np.float32),target_x=np.broadcast_to(raw[-1],(3,2,1,4,M.F)),
        target_alive=np.ones((3,2,1,4),np.float32),target_ctrl=np.ones((3,2,1,4),np.float32))


def test_shared_noise_and_target_nonleak():
    import jax,jax.numpy as jnp
    p=jax.tree.map(jnp.asarray,M.init(9411));b=jax.tree.map(jnp.asarray,small_batch())
    predict=jax.jit(lambda b:R.response_predictions(p,b,jnp.zeros(M.F),jnp.ones(M.F),jax.random.key(9412),2))
    first=predict(b)
    for value in first.values():np.testing.assert_array_equal(value[:,0],value[:,1])
    other=predict(dict(b,target_x=b['target_x']+100,target_alive=b['target_alive']*0,target_ctrl=b['target_ctrl']*0))
    for k in first:np.testing.assert_array_equal(first[k],other[k])
    changed=predict(dict(b,action=b['action'].at[0,1,0,0].set(jnp.array([.6,-.75,-1.]))))
    assert np.max(abs(np.asarray(changed['control_logit'][0,1]-first['control_logit'][0,1])))>1e-6
    loss,metrics=R.response_loss(p,b,jnp.zeros(M.F),jnp.ones(M.F),jax.random.key(9412),2)
    assert np.isfinite(loss) and float(metrics['effect'])==0 and float(metrics['control_effect'])==0


def test_branch_batch_axes_preserve_shared_initial_state():
    b=small_batch();row={k:(v[:,0] if k.startswith('prefix_') else v[0] if k=='reward_history' else v[:,:,0]) for k,v in b.items()}
    row['metadata']={'seed':1001}
    out=R.sample([row],[0,0])
    assert out['prefix_x'].shape==(4,2,4,M.F)
    assert out['action'].shape==(3,2,2,4,3)
    assert out['reward_history'].shape==(2,4,259)


def test_motion_effect_normalization_uses_only_common_observed_survivors():
    b=small_batch();row={k:(v[:,0].copy() if k.startswith('prefix_') else v[0].copy() if k=='reward_history' else v[:,:,0].copy()) for k,v in b.items()}
    row['metadata']={'seed':1001}
    row['target_x'][1:,1,0,15]+=.02
    row['target_x'][1:,1,0,16]+=.1
    scale=R.motion_effect_normalization([row],2)
    np.testing.assert_allclose(scale,np.broadcast_to([.01,.05],(2,2)),rtol=1e-5)
    row['target_alive'][1:,1,0]=0
    np.testing.assert_allclose(R.motion_effect_normalization([row],2),np.broadcast_to([.001,.1/14],(2,2)),rtol=1e-5)


def test_scanned_response_retains_action_gradient_and_twenty_steps():
    import jax,jax.numpy as jnp
    p=jax.tree.map(jnp.asarray,M.init(9411));b=jax.tree.map(jnp.asarray,small_batch())
    b=dict(b,action=jnp.zeros((20,2,1,4,3),jnp.float32))
    def prediction(action):
        return R.response_predictions(p,dict(b,action=action),jnp.zeros(M.F),jnp.ones(M.F),
                                      jax.random.key(9412),20,False)
    result=jax.jit(prediction)(b['action'])
    assert result['raw'].shape==(20,2,1,4,M.F)
    for value in result.values():np.testing.assert_array_equal(value[:,0],value[:,1])
    gradient=jax.jit(jax.grad(lambda a:prediction(a)['control_logit'][0,1].sum()))(b['action'])
    assert np.isfinite(gradient).all() and np.max(abs(np.asarray(gradient[0,1])))>1e-6
    np.testing.assert_array_equal(gradient[1:],0)


def test_full_population_corrected_loss_preserves_all_terms_and_gradients():
    import jax,jax.numpy as jnp
    from src.wmrl.response_sampling import training_statistics
    base=small_batch()
    row={k:(v[:,0].copy() if k.startswith('prefix_') else v[0].copy() if k=='reward_history' else v[:,:,0].copy()) for k,v in base.items()}
    other={k:v.copy() for k,v in row.items()}
    other['prefix_mask'][:,-1]=0;other['target_alive'][:,:,-1]=0
    other['prefix_x'][:,1,12]=0;other['prefix_x'][:,1,14]=1
    other['target_x'][1:,1,0,15]+=.01;other['target_ctrl'][1:,1,0]=0
    rows=[row,other];stats=training_statistics(rows,2)
    b=jax.tree.map(jnp.asarray,R.sample(rows,[0,1]))
    weighted=dict(b,sampling_importance=jnp.ones(2),loss_denominators=jnp.asarray(stats['mean_denominators']))
    p=jax.tree.map(jnp.asarray,M.init(9411));scale=jnp.asarray(R.motion_effect_normalization(rows,2))
    def objective(v,batch):
        return R.response_loss(dict(p,delta1_b=v),batch,jnp.zeros(M.F),jnp.ones(M.F),jax.random.key(9412),
                               2,False,motion_effect_scale=scale,exact_projection_gradients=True)
    evaluate=jax.jit(jax.value_and_grad(objective,has_aux=True))
    (old,old_metrics),old_gradient=evaluate(p['delta1_b'],b)
    (new,new_metrics),new_gradient=evaluate(p['delta1_b'],weighted)
    np.testing.assert_allclose(old,new,rtol=2e-6,atol=2e-6)
    assert set(old_metrics)==set(new_metrics)
    for name in old_metrics:np.testing.assert_allclose(old_metrics[name],new_metrics[name],rtol=2e-6,atol=2e-6)
    np.testing.assert_allclose(old_gradient,new_gradient,rtol=2e-5,atol=2e-5)
