import pytest
from scripts.wmrl_compare_lane_geometry import verify_protocols
from scripts.wmrl_verify_optimizer_control import compare_numeric


def test_equal_budget_lane_comparison_rejects_changed_data_objectives_and_budget():
    old=dict(parent_sha256='original',code_sha256={'model':'old'},steps=4000,
             response_horizon=20,response_mean_weight=.5,sources={'factual':'full'},audit_draws=4)
    new=dict(old,parent_sha256='migrated',code_sha256={'model':'new'})
    assert verify_protocols(old,new)==['code_sha256','parent_sha256']
    for k,v in [('steps',100),('response_horizon',5),('response_mean_weight',0),('sources',{}),('audit_draws',1)]:
        with pytest.raises(ValueError,match='Uncontrolled'):verify_protocols(old,dict(new,**{k:v}))


def test_numerical_repeat_verification_keeps_differences_and_rejects_real_changes():
    result=compare_numeric({'domain':{'x':.09}},{'domain':{'x':.0900013}})
    assert not result['bit_identical'] and len(result['differences'])==1
    for bad in ({'domain':{'x':.091}},{'domain':{'x':float('nan')}},{'domain':{'other':.09}}):
        with pytest.raises(ValueError):compare_numeric({'domain':{'x':.09}},bad)
