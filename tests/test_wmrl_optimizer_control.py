import pytest
from scripts.wmrl_compare_response_optimizer import control_command,compare_protocols


def test_only_optimizer_flag_and_output_change():
    before=['python','train.py','--steps','4000','--output','a','--balance-response-gradients','--horizon','20']
    after=control_command(before,'b')
    assert after==['python','train.py','--steps','4000','--output','b','--horizon','20']
    assert '--balance-response-gradients' in before
    with pytest.raises(ValueError):control_command(after,'c')


def test_hidden_budget_or_source_change_is_rejected():
    baseline=dict(steps=4000,code_sha256={'model':'same'},balance_response_gradients=True,response_optimizer='balanced')
    control=dict(baseline,balance_response_gradients=False,response_optimizer='original')
    assert len(compare_protocols(baseline,control))==2
    for change in (dict(steps=2000),dict(code_sha256={'model':'changed'})):
        with pytest.raises(ValueError):compare_protocols(baseline,dict(control,**change))
