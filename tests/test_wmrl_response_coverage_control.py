import copy
import pytest
from scripts.wmrl_compare_response_coverage import append_value, verify_protocols


def test_coverage_control_keeps_original_sources_and_architecture():
    old = dict(sources=dict(additional_training_responses=['old_response'],additional_intervention_windows=['old_window']),
        response_manifest={'old_response': {'cases':2}},additional_intervention_window_manifests={'old_window': {'cases':2}},
        code_sha256={'rssm':'fixed'},steps=4000)
    new = copy.deepcopy(old)
    new['sources']['additional_training_responses'].append('new_response')
    new['sources']['additional_intervention_windows'].append('new_window')
    new['response_manifest']['new_response'] = {'cases':3}
    new['additional_intervention_window_manifests']['new_window'] = {'cases':3}
    verify_protocols(old,new,'new_response','new_window')
    new['code_sha256']['rssm'] = 'changed'
    with pytest.raises(ValueError,match='Uncontrolled'):
        verify_protocols(old,new,'new_response','new_window')
    command = ['python','train.py','--sources','one','two','--steps','4000']
    assert append_value(command,'--sources','three') == ['python','train.py','--sources','one','two','three','--steps','4000']
    with pytest.raises(ValueError,match='Duplicate'):
        append_value(command,'--sources','two')
