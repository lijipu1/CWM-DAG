from __future__ import annotations

from src.training.joint_counterfactual_audit import (
    _condition_shapes_valid,
    _paired_maximum_trajectory_delta,
)


def _row(x: float) -> dict:
    return {
        "joint_plan_embedding": [0.0] * 128,
        "source_agent_condition": [[0.0] * 27 for _ in range(64)],
        "source_agent_mask": [0.0] * 64,
        "source_collision_pair_mask": [[0.0] * 64 for _ in range(64)],
        "source_icv_slot_ids": [""] * 32,
        "source_hdv_slot_ids": [""] * 32,
        "trajectory": [
            {
                "vehicles": [
                    {"vehicle_id": "a", "x": x, "y": 0.0},
                    {"vehicle_id": "b", "x": 2.0, "y": 3.0},
                ]
            }
        ],
    }


def test_joint_counterfactual_audit_detects_effective_trajectory_delta() -> None:
    left = _row(0.0)
    right = _row(1.25)

    assert _condition_shapes_valid(left)
    assert _paired_maximum_trajectory_delta(left, right) == 1.25


def test_joint_counterfactual_audit_rejects_wrong_condition_shape() -> None:
    row = _row(0.0)
    row["joint_plan_embedding"] = [0.0] * 64

    assert not _condition_shapes_valid(row)
