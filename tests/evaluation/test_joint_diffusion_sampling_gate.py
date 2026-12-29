from __future__ import annotations

import numpy as np

from src.evaluation.joint_diffusion_sampling_gate import (
    _average_ranks,
    dataset_counterfactual_effect_alignment,
    paired_counterfactual_effect_metrics,
    trajectory_sample_errors,
)


def test_joint_trajectory_errors_use_only_valid_future_frames() -> None:
    actual = np.zeros((3, 2, 4), np.float32)
    predicted = np.zeros((2, 3, 2, 4), np.float32)
    predicted[0, 0, 0, 0] = 0.01
    predicted[0, 2, 0, 0] = 10.0
    predicted[1, :2, 0, 0] = 0.02
    mask = np.zeros((3, 2), np.float32)
    mask[:2, 0] = 1.0

    result = trajectory_sample_errors(
        predicted,
        actual,
        mask,
        position_scale_m=100.0,
        speed_scale_mps=20.0,
    )

    np.testing.assert_allclose(result["ade_m"], (0.5, 2.0))
    np.testing.assert_allclose(result["fde_m"], (0.0, 2.0))


def test_paired_joint_effect_recovers_magnitude_and_direction() -> None:
    left = np.zeros((2, 2, 1, 4), np.float32)
    right = np.zeros_like(left)
    left[..., 0] = 0.01
    actual_left = np.zeros((2, 1, 4), np.float32)
    actual_right = np.zeros_like(actual_left)
    actual_left[..., 0] = 0.01
    mask = np.ones((2, 1), np.float32)

    result = paired_counterfactual_effect_metrics(
        predicted_left=left,
        predicted_right=right,
        actual_left=actual_left,
        actual_right=actual_right,
        mask_left=mask,
        mask_right=mask,
        position_scale_m=100.0,
    )

    np.testing.assert_allclose(result["actual_maximum_delta_m"], 1.0)
    np.testing.assert_allclose(result["predicted_maximum_delta_m"], 1.0)
    np.testing.assert_allclose(result["effect_alignment_cosine"], 1.0)


def test_paired_joint_effect_uses_difference_of_ensemble_means() -> None:
    left = np.zeros((2, 1, 1, 4), np.float32)
    right = np.zeros_like(left)
    left[0, 0, 0, 0] = 0.02
    left[1, 0, 0, 0] = -0.02
    actual_left = np.zeros((1, 1, 4), np.float32)
    actual_right = np.zeros_like(actual_left)
    mask = np.ones((1, 1), np.float32)

    result = paired_counterfactual_effect_metrics(
        predicted_left=left,
        predicted_right=right,
        actual_left=actual_left,
        actual_right=actual_right,
        mask_left=mask,
        mask_right=mask,
        position_scale_m=100.0,
    )

    np.testing.assert_allclose(result["predicted_maximum_delta_m"], 0.0)
    np.testing.assert_allclose(result["mean_samplewise_maximum_delta_m"], 2.0)


def test_average_ranks_handles_ties() -> None:
    np.testing.assert_allclose(
        _average_ranks(np.asarray([2.0, 1.0, 2.0])),
        (1.5, 0.0, 1.5),
    )


def test_dataset_effect_alignment_weights_by_intervention_energy() -> None:
    rows = (
        {
            "effect_dot_product_m2": -0.01,
            "actual_effect_squared_norm_m2": 0.01,
            "predicted_effect_squared_norm_m2": 0.01,
        },
        {
            "effect_dot_product_m2": 100.0,
            "actual_effect_squared_norm_m2": 100.0,
            "predicted_effect_squared_norm_m2": 100.0,
        },
    )

    alignment = dataset_counterfactual_effect_alignment(rows)

    np.testing.assert_allclose(alignment, 99.99 / 100.01)
