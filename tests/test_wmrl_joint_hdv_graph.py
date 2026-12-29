import numpy as np
import pytest
from scripts.wmrl_adapt_action_dynamics import mask_joint_hdv_graph_gradients
from scripts.wmrl_joint_hdv_contract import verify_training_change,verify_protocols


def test_frozen_momentum_and_nonfinite_protected_columns_cannot_leak():
    values={
        'physical':np.array([3.,4.]),'causal_mean':np.array([1e9]),
        'event_reward0_w':np.array([[2.,3.]]),'event_reward0_b':np.array([4.,5.]),
        'causal_graph_w':np.array([[np.nan,np.inf,2.,3.,np.nan]]),
        'causal_graph_b':np.array([np.nan,np.inf,4.,5.,np.nan]),
        'causal_cost_w0':np.array([[100.]])}
    result=mask_joint_hdv_graph_gradients(values,lambda name:name!='physical',np)
    np.testing.assert_array_equal(result['physical'],[3.,4.])
    np.testing.assert_array_equal(result['causal_graph_w'],[[0,0,2,3,0]])
    np.testing.assert_array_equal(result['causal_graph_b'],[0,0,4,5,0])
    np.testing.assert_array_equal(result['event_reward0_w'],values['event_reward0_w'])
    np.testing.assert_array_equal(result['event_reward0_b'],values['event_reward0_b'])
    assert not result['causal_mean'].any() and not result['causal_cost_w0'].any()
    assert np.isnan(values['causal_graph_w'][0,0])


def test_joint_contract_rejects_budget_or_inference_changes():
    old={'steps':4000,'frozen':'all outcomes','code_sha256':{'scripts/wmrl_adapt_action_dynamics.py':'a','src/wmrl/rssm.py':'x'}}
    new=dict(old,joint_hdv_graph=True,frozen='HDV graph opened',code_sha256=dict(old['code_sha256'],**{'scripts/wmrl_adapt_action_dynamics.py':'b'}))
    verify_protocols(old,new)
    with pytest.raises(ValueError):verify_protocols(old,dict(new,steps=2000))
    with pytest.raises(ValueError):verify_protocols(old,dict(new,code_sha256=dict(new['code_sha256'],**{'src/wmrl/rssm.py':'new'})))
    before='def main():\n    for step in range(4000):\n        g=original(g)\n        update(g)\n'
    after="def main():\n    ap.add_argument('--joint-hdv-graph',action='store_true')\n    if a.joint_hdv_graph:validate()\n    for step in range(4000):\n        g=joint(g) if a.joint_hdv_graph else original(g)\n        update(g)\n"
    verify_training_change(before,after)
    with pytest.raises(ValueError):verify_training_change(before,after.replace('4000','2000'))
    with pytest.raises(ValueError):verify_training_change(before,after.replace('update(g)','update(g*.1)'))
