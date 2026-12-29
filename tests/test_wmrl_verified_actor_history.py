import numpy as np
import pytest
from src.wmrl import rssm as M,causal_rewards as C,history_policy as HP
from scripts.wmrl_train_verified_actor import initialize_control_parameters,policy_history_dimension,critic_audit_prediction
from test_wmrl_causal_integration import readout,inputs


def test_verified_entry_preserves_original_weights_and_enables_full_history():
    model=C.upgrade(M.init(801),[readout(802,349)])
    actor,value=initialize_control_parameters(model,803)
    old_actor,old_value=initialize_control_parameters(model,803,False)
    assert policy_history_dimension(model)==259
    for before,after in ((old_actor,actor),(old_value,value)):
        for k in before:np.testing.assert_array_equal(before[k],after[k])
    assert actor['actor_history0_w'].shape==(259,64)
    for role in ('coop','tail','hdv'):
        assert value[role+'_history0_w'].shape==(259,64)
        np.testing.assert_array_equal(value[role+'_history1_w'],0)
    assert policy_history_dimension(M.init(804))==0
    with pytest.raises(ValueError,match='Unsupported'):
        policy_history_dimension({'causal_mean':np.zeros((1,91))})


def test_critic_audit_consumes_same_normalized_history_as_warmup():
    model=C.upgrade(M.init(805),[readout(806,349)])
    _,value=initialize_control_parameters(model,807)
    for role in ('coop','tail','hdv'):value[role+'_history1_w'][:]=.03
    state,_,context=inputs(signed=True)
    b=dict(h=state[0],z=state[1],raw=context['raw'],mask=context['mask'],ctrl=context['ctrl'],
        lane=context['lane'],reward_history=context['history'])
    actual=critic_audit_prediction(model,value,b,np)
    expected=M.critic_per_token(value,state,b['raw'],b['mask'],b['ctrl'],np,lane=b['lane'],
        history=HP.normalize(model,b['reward_history'],np))
    np.testing.assert_array_equal(actual,expected)
    changed=dict(b,reward_history=b['reward_history']+1)
    assert not np.allclose(actual,critic_audit_prediction(model,value,changed,np))
    with pytest.raises(ValueError,match='full observable prefix'):
        critic_audit_prediction(model,value,{k:v for k,v in b.items() if k!='reward_history'},np)
