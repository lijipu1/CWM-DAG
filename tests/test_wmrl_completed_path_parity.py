import copy,json
import pytest
from scripts.wmrl_continue_path_progress import verify_completed_parity
from scripts.wmrl_audit_reward_training_fit import sha


def test_reuse_checks_full_coverage_original_tolerance_and_every_required_input(tmp_path):
    model=tmp_path/'model';model.write_bytes(b'fixed complete checkpoint')
    protocol=tmp_path/'protocol.json';original=dict(steps=4000,code_sha256={'old':'source'},parent_sha256=sha(model))
    protocol.write_text(json.dumps(original));planned=dict(original,code_sha256={'new':'source'})
    proof=dict(status='complete',held_cases=824,rtol=5e-6,atol=1e-7,arrays=5150,arrays_byte_equal=5150,
        max_absolute_difference=0.,source_sha256={str(p.resolve()):sha(p) for p in [model,protocol]})
    path=tmp_path/'proof.json';path.write_text(json.dumps(proof))
    verify_completed_parity(path,protocol,planned,[model])
    with pytest.raises(ValueError,match='settings'):
        verify_completed_parity(path,protocol,dict(planned,steps=2000),[model])
    for key,value in [('held_cases',72),('atol',1e-5),('arrays_byte_equal',5149)]:
        bad=copy.deepcopy(proof);bad[key]=value;path.write_text(json.dumps(bad))
        with pytest.raises(ValueError,match='parity'):verify_completed_parity(path,protocol,planned,[model])
    path.write_text(json.dumps(proof));model.write_bytes(b'changed')
    with pytest.raises(ValueError,match='changed'):verify_completed_parity(path,protocol,planned,[model])
