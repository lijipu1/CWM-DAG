from __future__ import annotations

import numpy as np

from src.evaluation.joint_trajectory_mpc_gate import (
    JointTrajectoryMPCConfig,
    _lower_conformal_quantile,
    predicted_physical_mpc_components,
)


def test_physical_mpc_counts_longitudinal_crossing_and_progress() -> None:
    config = JointTrajectoryMPCConfig(collision_overlap_penalty=20.0)
    condition = np.zeros((64, 27), np.float32)
    condition[0, 0] = 0.2
    condition[0, 2] = 0.5
    condition[0, 4] = 1.0  # E approach moves toward negative x.
    condition[0, 18] = 0.2  # 10 meters to the stop line.
    mask = np.zeros(64, np.float32)
    mask[0] = 1.0
    trajectory = np.zeros((2, 64, 4), np.float32)
    trajectory[..., :2] = condition[None, :, :2]
    trajectory[:, 0, 0] = (0.14, 0.08)
    trajectory[:, 0, 2] = 0.5

    components = predicted_physical_mpc_components(
        projected_trajectory=trajectory,
        agent_condition=condition,
        agent_observation=np.zeros((64, 22), np.float32),
        agent_mask=mask,
        collision_pair_mask=np.zeros((64, 64), np.float32),
        step_seconds=0.4,
        config=config,
    )

    assert components["predicted_crossed_count"] == 1.0
    assert components["predicted_progress_meters"] == 10.0
    assert components["physical_score"] == 5.2


def test_physical_mpc_penalizes_simultaneous_conflict_overlap() -> None:
    condition = np.zeros((64, 27), np.float32)
    condition[:2, 4] = 1.0
    mask = np.zeros(64, np.float32)
    mask[:2] = 1.0
    trajectory = np.zeros((1, 64, 4), np.float32)
    pair_mask = np.zeros((64, 64), np.float32)
    pair_mask[0, 1] = pair_mask[1, 0] = 1.0

    components = predicted_physical_mpc_components(
        projected_trajectory=trajectory,
        agent_condition=condition,
        agent_observation=np.zeros((64, 22), np.float32),
        agent_mask=mask,
        collision_pair_mask=pair_mask,
        step_seconds=0.4,
        config=JointTrajectoryMPCConfig(),
    )

    assert components["predicted_collision_overlap_risk"] == 1.0
    assert components["physical_score"] < 0.0


def test_lower_conformal_quantile_is_conservative_order_statistic() -> None:
    residual = np.arange(1.0, 10.0)

    assert _lower_conformal_quantile(residual, miscoverage=0.2) == 2.0
