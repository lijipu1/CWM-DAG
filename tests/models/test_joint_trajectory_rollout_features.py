from __future__ import annotations

import numpy as np

from src.models.joint_trajectory_rollout_features import (
    JOINT_TRAJECTORY_ROLLOUT_NODE_DIMENSION,
    joint_trajectory_rollout_node_features,
)


def test_rollout_features_encode_candidate_path_and_entry() -> None:
    prediction = np.zeros((1, 5, 64, 4), np.float32)
    condition = np.zeros((1, 64, 27), np.float32)
    mask = np.zeros((1, 64), np.float32)
    condition[0, 0, 0] = 0.32
    condition[0, 0, 2] = 0.5
    mask[0, 0] = 1.0
    prediction[0, :, 0, 0] = (-0.01, -0.02, -0.03, -0.04, -0.05)
    prediction[0, :, 0, 2] = 0.5

    features = joint_trajectory_rollout_node_features(
        predicted_trajectory=prediction,
        agent_condition=condition,
        agent_mask=mask,
    )

    assert features.shape == (1, 64, JOINT_TRAJECTORY_ROLLOUT_NODE_DIMENSION)
    assert features[0, 0, -4] > 0.0
    assert np.isclose(features[0, 0, -3], 0.27)
    assert features[0, 0, -2] == 1.0
    assert features[0, 0, -1] == 0.0
    np.testing.assert_array_equal(features[0, 1:], 0.0)
