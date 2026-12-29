import pytest
from scripts.wmrl_verify_reward_cache_extension import digest,verify_extraction_sources


def fixture(tmp_path,body):
    name='src/wmrl/sequence_data.py';old=tmp_path/'old.py';current=tmp_path/'current'/name
    current.parent.mkdir(parents=True);old.write_text(body);current.write_text(body+'\nUNUSED=1\n')
    before={name:digest(old),'features.py':'frozen'};after={name:digest(current),'features.py':'frozen'}
    plan=dict(source_root=str(tmp_path/'current'),source_sha256=after.copy())
    return name,old,current,before,after,plan


def test_only_unused_sequence_module_changes_can_reuse_verified_extraction(tmp_path):
    name,old,current,before,after,plan=fixture(tmp_path,"def verified_training_contract(comparison):\n    return bool(comparison.get('eligible_for_aggregate',False))\n")
    assert verify_extraction_sources(before,after,plan,old)['only_used_eligibility_guard_ast_equal']
    current.write_text(current.read_text().replace('eligible_for_aggregate','different'))
    after[name]=digest(current);plan['source_sha256']=after.copy()
    with pytest.raises(ValueError,match='Eligibility function changed'):verify_extraction_sources(before,after,plan,old)


def test_guard_external_dependencies_and_feature_changes_are_rejected(tmp_path):
    _,old,_,before,after,plan=fixture(tmp_path,"def verified_training_contract(comparison):\n    return policy_rule(comparison)\n")
    with pytest.raises(ValueError,match='external dependencies'):verify_extraction_sources(before,after,plan,old)
    after['features.py']='changed';plan['source_sha256']=after.copy()
    with pytest.raises(ValueError,match='Numerical extraction'):verify_extraction_sources(before,after,plan,old)
