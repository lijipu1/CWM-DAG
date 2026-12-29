import pytest
from scripts.wmrl_compare_response_batch import verify_protocols


def test_larger_response_batch_cannot_silently_change_parent_or_budget():
    original=dict(response_batch=2,code_sha256={'code':'old'},steps=4000,parent_sha256='same')
    larger=dict(original,response_batch=8,response_rng_reference_batch=2,code_sha256={'code':'new'})
    assert verify_protocols(original,larger,8)==['code_sha256','response_batch','response_rng_reference_batch']
    for field,value in [('steps',8000),('parent_sha256','different'),('response_rng_reference_batch',8)]:
        with pytest.raises(ValueError):verify_protocols(original,dict(larger,**{field:value}),8)
