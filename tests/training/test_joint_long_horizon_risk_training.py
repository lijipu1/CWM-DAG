from __future__ import annotations

import numpy as np

from src.training.joint_long_horizon_risk_training import (
    binary_metrics,
    build_same_state_pet_pairs,
    select_recall_constrained_threshold,
)


def test_same_state_pet_pairs_make_lower_pet_riskier() -> None:
    features = np.arange(15, dtype=np.float32).reshape(5, 3)
    pairs = build_same_state_pet_pairs(
        features=features,
        pet_seconds=np.asarray([1.0, 1.4, 1.42, 2.0, 1.0]),
        group_id=np.asarray(["a", "a", "a", "b", "b"]),
        selected=np.ones(5, bool),
        minimum_difference_seconds=0.05,
    )

    assert len(pairs["weights"]) == 3
    np.testing.assert_array_equal(pairs["riskier"][0], features[0])
    np.testing.assert_array_equal(pairs["safer"][0], features[1])
    assert set(pairs["group_id"].tolist()) == {"a", "b"}
    np.testing.assert_allclose(pairs["sampling_probability"].sum(), 1.0)
    np.random.default_rng(7).choice(
        len(pairs["weights"]), 32, replace=True, p=pairs["sampling_probability"]
    )


def test_recall_constrained_threshold_prefers_lowest_false_positive_rate() -> None:
    probability = np.asarray([0.9, 0.8, 0.7, 0.1])
    target = np.asarray([1, 1, 0, 0])
    threshold = select_recall_constrained_threshold(
        probability, target, minimum_recall=1.0
    )
    metrics = binary_metrics(probability, target, threshold=threshold)

    assert metrics["recall"] == 1.0
    assert metrics["false_positive_rate"] == 0.0
    assert 0.7 < threshold <= 0.8
