from __future__ import annotations

import numpy as np
import pytest

from src.models.joint_mean_residual_diffusion import (
    center_joint_residual_samples,
    fuse_joint_mean_and_residual,
    restore_joint_residual_scale,
    state_only_joint_residual_condition,
)


def test_joint_mean_residual_fusion_broadcasts_samples_and_masks_agents() -> None:
    mean = np.full((3, 2, 4), 2.0, np.float32)
    residual = np.full((5, 3, 2, 4), 0.5, np.float32)

    fused = fuse_joint_mean_and_residual(
        mean, residual, np.asarray((1.0, 0.0), np.float32)
    )

    np.testing.assert_allclose(fused[:, :, 0], 2.5)
    np.testing.assert_allclose(fused[:, :, 1], 0.0)


def test_joint_mean_residual_fusion_batches_conditions() -> None:
    mean = np.full((2, 3, 2, 4), 1.0, np.float32)
    residual = np.full((2, 5, 3, 2, 4), 0.25, np.float32)

    fused = fuse_joint_mean_and_residual(
        mean, residual, np.ones((2, 2), np.float32)
    )

    assert fused.shape == residual.shape
    np.testing.assert_allclose(fused, 1.25)


def test_joint_mean_residual_fusion_rejects_coordinate_shape_mismatch() -> None:
    with pytest.raises(ValueError, match="shapes"):
        fuse_joint_mean_and_residual(
            np.zeros((3, 2, 4), np.float32),
            np.zeros((5, 4, 2, 4), np.float32),
            np.ones(2, np.float32),
        )


def test_joint_residual_inverse_scale_only_changes_state_dimension() -> None:
    standardized = np.ones((2, 3, 4, 5, 4), np.float32)
    scale = np.asarray((0.1, 0.2, 0.3, 0.4), np.float32)

    restored = restore_joint_residual_scale(standardized, scale)

    assert restored.shape == standardized.shape
    np.testing.assert_allclose(restored[1, 2, 3, 4], scale)


def test_joint_residual_temperature_scales_inverse_transform() -> None:
    standardized = np.ones((2, 3, 4, 4), np.float32)
    scale = np.asarray((0.1, 0.2, 0.3, 0.4), np.float32)

    restored = restore_joint_residual_scale(standardized, scale * 0.5)

    np.testing.assert_allclose(restored[0, 0, 0], scale * 0.5)


def test_state_only_residual_condition_removes_only_current_plan() -> None:
    conditions = np.arange(2 * 1664, dtype=np.float32).reshape(2, 1664)
    agent_conditions = np.arange(2 * 3 * 27, dtype=np.float32).reshape(2, 3, 27)

    state, agent_state = state_only_joint_residual_condition(
        conditions, agent_conditions
    )

    np.testing.assert_array_equal(state[:, :-128], conditions[:, :-128])
    np.testing.assert_array_equal(state[:, -128:], 0.0)
    np.testing.assert_array_equal(agent_state[:, :, :19], agent_conditions[:, :, :19])
    np.testing.assert_array_equal(agent_state[:, :, 19:], 0.0)


def test_joint_residual_sample_centering_preserves_each_condition_mean() -> None:
    residual = np.arange(2 * 5 * 3 * 2 * 4, dtype=np.float32).reshape(
        2, 5, 3, 2, 4
    )
    residual[1] *= np.arange(1, 6, dtype=np.float32)[:, None, None, None]

    centered = center_joint_residual_samples(residual)

    np.testing.assert_allclose(centered.mean(axis=1), 0.0, atol=1.0e-6)
    assert not np.array_equal(centered[0], centered[1])
