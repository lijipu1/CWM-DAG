"""Reward semantics, calibrated event factorization and version migration."""
import numpy as np
from src.wmrl import rssm as M, rssm_v3


def test_v3_migration_retains_all_weights_and_original_runtime(tmp_path):
    from src.wmrl.policy_runtime import ResidualPolicy
    old=rssm_v3.init(14);new=M.upgrade_v3(old,15)
    for k in old:np.testing.assert_array_equal(new[k],old[k])
    path=tmp_path/'old.npz'
    rssm_v3.export(path,dict(params=old,mean=np.zeros(M.F),scale=np.ones(M.F)),rssm_v3.init_actor(16),{})
    assert isinstance(ResidualPolicy(path,M.F,2.4,bilateral=True).recurrent,rssm_v3.RecurrentPolicy)


def inputs():
    raw=np.zeros((1,3,M.F),np.float32);raw[...,0]=1;raw[0,:2,12]=1;raw[0,2,14]=1
    raw[0,:,15]=[.2,.5,.8];mask=np.ones((1,3),np.float32);ctrl=raw[...,12]
    state=(np.zeros((1,3,M.H),np.float32),np.zeros((1,3,M.Z),np.float32))
    return state,np.zeros((1,3,3),np.float32),dict(raw=raw,mask=mask,ctrl=ctrl,lane=np.zeros((1,3),np.int32))


def test_event_expectation_preserves_smooth_tail_and_type_semantics():
    p=M.init(17);state,action,c=inputs()
    p['survival_w'][:]=0;p['survival_b'][:]=0
    p['event_reward1_w'][:]=0;p['event_reward1_b'][:]=[2,0,0,0]
    r,alive=M.token_rewards(p,state,action,np,**c)
    np.testing.assert_allclose(r[0,:2,0],1)
    np.testing.assert_allclose(r[0,:2,1],.25) # P(exit)=.5, smooth tail=.5
    np.testing.assert_allclose(r[0,2,2],.25*np.log(2),rtol=1e-6)
    assert np.all(r[0,:2,2]==0) and np.all(r[0,2,:2]==0)


def test_trailing_hdv_state_reaches_reward_head_directly():
    p=M.init(18);state,action,c=inputs()
    before=M.token_rewards(p,state,action,np,**c)[0]
    changed=(state[0].copy(),state[1].copy());changed[0][0,2]=.9
    after=M.token_rewards(p,changed,action,np,**c)[0]
    assert np.linalg.norm(after[0,0]-before[0,0])>1e-7


def test_terminal_amplitude_supervision_is_not_diluted_by_zero_frames():
    import jax
    import jax.numpy as jnp
    from src.wmrl import rssm_training as T
    state,action,c=inputs();p=jax.tree.map(jnp.asarray,M.init(19))
    base={**c,'x':c['raw'],'action':action,'survival':np.zeros((1,3)),
          'token_reward':np.array([[[2,.1,0],[1,.8,0],[0,0,3]]],np.float32)}
    for repeat in (1,8):
        b={k:jnp.asarray(np.repeat(v[None],repeat,axis=0)) for k,v in base.items() if k!='raw'}
        b['survival']=b['survival'].at[1:].set(1)
        b['token_reward']=b['token_reward'].at[1:].set(0)
        states=tuple(jnp.asarray(np.repeat(v[None],repeat,axis=0)) for v in state)
        g=jax.grad(lambda params:T.event_reward_loss(params,states,b,b['mask'])[0])(p)
        if repeat==1:first=g
        else:
            for k in p:np.testing.assert_allclose(g[k],first[k],atol=2e-7)
    assert np.linalg.norm(np.asarray(first['event_reward1_w']))>0


def test_gate_freeze_has_zero_action_and_regularizer_gradients():
    import jax
    import jax.numpy as jnp
    from src.wmrl import rssm_training as T,curriculum as U
    state,action,c=inputs();n=3
    model=jax.tree.map(jnp.asarray,M.init(20));actor=jax.tree.map(jnp.asarray,M.init_actor(21));critic=jax.tree.map(jnp.asarray,M.init_critic(22))
    b=jax.tree.map(jnp.asarray,dict(h=state[0],z=state[1],raw=c['raw'],x=c['raw'],mask=c['mask'],ctrl=c['ctrl'],lane=c['lane'],has=c['mask'],returns=np.zeros((1,n,3))))
    _,_,update=T.actor_critic_updaters(model,horizon=2,mean=jnp.zeros(M.F),scale=jnp.ones(M.F),gate_enabled=False)
    g=jax.jit(jax.grad(lambda a:update.actor_loss(a,critic,b,jax.random.key(23),jnp.ones(2))[0]))(actor)
    for name in ('a_mu_w','a_mu_b','a_std_w','a_std_b'):assert np.all(np.asarray(g[name])[...,2]==0)
    assert np.linalg.norm(np.asarray(g['a_mu_w'])[...,:2])>0
    assert [U.actor_stage(i,12)['gate_enabled'] for i in (1,4,7)]==[False,False,True]
    assert [U.actor_stage(i,12)['anchor_weight'] for i in (1,4,7)]==[.05,0,0]
