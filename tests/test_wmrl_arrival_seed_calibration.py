import numpy as np
from scripts.wmrl_audit_arrival_seed_calibration import paired_interval


def test_paired_seed_interval_preserves_counts_and_identical_predictions():
    counts = np.array([100., 300., 200.]); baseline = np.array([10., 40., 20.])
    assert paired_interval(baseline, baseline, counts) == [0., 0.]
    np.testing.assert_allclose(paired_interval(baseline, baseline+.01*counts, counts), [.01, .01])
