import json
import pytest
from scripts.wmrl_adapt_policy_readout import validate_extractor_cache


def sources(tmp_path):
    old="    if not json.loads((path/'paired_comparison.json').read_text())['eligible_for_aggregate']:raise ValueError('Invalid pair')\n"
    new=("    from src.wmrl.sequence_data import verified_training_contract\n"
         "    if not verified_training_contract(json.loads((path/'paired_comparison.json').read_text())):\n"
         "        raise ValueError('Invalid sequence-training evidence')\n")
    before=tmp_path/'before.py';after=tmp_path/'after.py'
    before.write_text(old+'    target = 1\n');after.write_text(new+'    target = 1\n')
    pair=tmp_path/'pair';pair.mkdir()
    (pair/'paired_comparison.json').write_text(json.dumps(dict(eligible_for_aggregate=True)))
    return before,after,pair


def test_only_known_guard_change_on_still_eligible_pairs_is_allowed(tmp_path):
    before,after,pair=sources(tmp_path)
    assert 'numerical extraction source identical' in validate_extractor_cache(before,after,[pair])


def test_numeric_extraction_change_is_rejected(tmp_path):
    before,after,pair=sources(tmp_path)
    after.write_text(after.read_text().replace('target = 1','target = 2'))
    with pytest.raises(ValueError,match='beyond'):validate_extractor_cache(before,after,[pair])


def test_training_only_interventions_cannot_inherit_formal_pair_cache(tmp_path):
    before,after,pair=sources(tmp_path)
    comparison=dict(artifact_kind='counterfactual_supervised_replay_v1',eligible_for_aggregate=False,
                    formal_acceptance_evaluated=False,eligible_for_sequence_training=True,
                    all_vehicles_accounted=True,teacher_continuation_verified=True,replay_join_verified=True)
    (pair/'paired_comparison.json').write_text(json.dumps(comparison))
    with pytest.raises(ValueError,match='both'):validate_extractor_cache(before,after,[pair])
