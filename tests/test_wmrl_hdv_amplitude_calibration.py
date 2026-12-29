import numpy as np
import pytest
from scripts.wmrl_probe_hdv_amplitude_calibration import training_gain, risks


def test_training_only_gain_uses_normalized_domain_moments_and_nonnegative_bounds():
    # Same overprediction in differently sized domains has the same optimum.
    stats = np.array([[2., 8., 4.], [300., 1200., 600.]])
    assert training_gain(stats) == .5
    np.testing.assert_allclose(risks(stats, .5), 0)
    assert training_gain([[8., 2., 4.]]) == 1.
    assert training_gain([[1., 0., 0.]]) == 1.
    with pytest.raises(ValueError):
        training_gain([[0., 1., 0.]])
