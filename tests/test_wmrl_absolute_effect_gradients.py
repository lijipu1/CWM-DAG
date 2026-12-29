import numpy as np
from scripts.wmrl_audit_absolute_effect_gradients import summarize


def test_raw_gradient_conflict_does_not_imply_both_tasks_increase():
    report = summarize(np.tile([[[-4., 0.], [1., 0.]]], (32, 1, 1)))
    assert report['mean_gradient_cosine'] == -1
    assert report['fraction_conflicting_batches'] == 1
    assert report['fraction_combined_raw_descent_increases_effect'] == 1
    assert report['fraction_combined_raw_descent_increases_absolute'] == 0
    report = summarize(np.zeros((32, 2, 4)))
    assert report['fraction_combined_raw_descent_increases_effect'] == 0
    assert report['mean_gradient_cosine'] == 0
