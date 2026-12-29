import copy
import numpy as np
import pytest
from scripts.wmrl_compare_arrival_accounting import summarize


def report():
    rows = []
    for seed in (1001, 1002, 1006, 1012):
        for action in range(3):
            value = np.ones((3, 24)); value[1] = 0
            rows.append(dict(domain='test', source=str(seed), time=150, name=str(action),
                seed=seed, flow=1000, option=str(action), predicted_effect=value.tolist(),
                true_effect=np.zeros((3, 24)).tolist(), effect_mse=[1., 0., 1.], zero_mse=[0., 0., 0.],
                predicted_departures_per_branch=[0., 0.], true_departures_per_branch=[0., 0.], overflow=0))
    return dict(status='complete', model_sha256='fixed', source_sha256={}, manifests={},
                components=['birth', 'departure', 'alive'], cases=rows)


def test_pairs_are_matched_and_bootstrap_retains_whole_seeds():
    parent = report(); child = copy.deepcopy(parent)
    child['cases'].reverse()
    for row in child['cases']:
        row['predicted_effect'] = (np.asarray(row['predicted_effect'])*.5).tolist()
        row['effect_mse'] = [.25, 0., .25]
    results = summarize(parent, child)['test']
    for split in results.values():
        assert split['cases'] == 6
        assert len(split['seeds']) == 2
        np.testing.assert_array_equal(split['candidate_minus_reference'], [-.75, 0., -.75])
        np.testing.assert_array_equal(split['whole_seed_paired_difference_interval95'], [[-.75, 0., -.75]]*2)
    child['cases'].pop()
    with pytest.raises(ValueError, match='Incomplete'):
        summarize(parent, child)


def test_different_worlds_and_unfinished_audits_cannot_be_combined():
    parent = report(); child = copy.deepcopy(parent); child['model_sha256'] = 'other'
    with pytest.raises(ValueError, match='model_sha256'):
        summarize(parent, child)
    child = copy.deepcopy(parent); child['status'] = 'running'
    with pytest.raises(ValueError, match='complete'):
        summarize(parent, child)
