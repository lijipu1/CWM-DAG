import numpy as np

from src.wmrl.isolated_timing_preference import measured_action_error


def test_measured_delay_has_its_minimum_at_the_factual_amplitude():
    target = 1.0 / 3.0  # 0.8 seconds of the 2.4-second available delay.
    middle = np.arctanh(target)
    grid = np.array([-5.0, middle - 0.2, middle, middle + 0.2, 5.0])
    losses = measured_action_error(grid, target, np)
    assert losses[0] > losses[1] > losses[2] == 0.0
    assert losses[4] > losses[3] > losses[2]


def test_already_executing_a_measured_endpoint_needs_no_larger_logit():
    logits = np.array([-20.0, -5.0, 0.0, 5.0, 20.0])
    lower = measured_action_error(logits, -1.0, np)
    upper = measured_action_error(logits, 1.0, np)
    np.testing.assert_allclose(lower, upper[::-1])
    assert lower[0] == lower[1] == 0.0 < lower[2] < lower[3] < lower[4]


def test_slot_augmentation_does_not_change_the_draws_of_physical_encounters():
    from src.wmrl.isolated_timing_preference import PreferenceSamples, FEATURE, WEIGHT
    def sample(index, encoding):
        a = np.array([encoding], np.float32)
        return a, a, a, np.float32(index), a
    originals = {1: [sample(1, 0), sample(2, 0)], -1: [sample(3, 0)]}
    variants = {1: [[sample(1, 0)], [sample(2, i) for i in range(4)]], -1: [[sample(3, i) for i in range(2)]]}
    ordinary = PreferenceSamples(originals, np.random.default_rng(13))
    augmented = PreferenceSamples(originals, np.random.default_rng(13), variants, np.random.default_rng(24))
    batch = {'reward': np.zeros((16, 2), np.float32)}
    observed_augmented = []
    for _ in range(8):
        base, changed = ordinary.attach(batch), augmented.attach(batch)
        np.testing.assert_array_equal(base[WEIGHT], changed[WEIGHT])
        observed_augmented.extend(changed[FEATURE][:, -1, 0])
    assert max(observed_augmented) == 3
