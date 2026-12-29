from __future__ import annotations

import numpy as np

from src.training.joint_counterfactual_actor_improvement import (
    _actor_on_support_metrics,
    _actor_validation_score,
    _anchor_drift_metrics,
)


def test_on_support_metrics_compare_all_safe_candidates_in_each_group() -> None:
    actions = np.zeros((4, 128), np.float32)
    actions[1, 0] = 1.0
    actions[3, 0] = 1.0
    actor_output = actions.copy()
    actor_output[0] = actions[1]
    actor_output[1] = actions[1]
    actor_output[2] = actions[2]
    actor_output[3] = actions[2]
    arrays = {
        "group_id": np.asarray(["a", "a", "b", "b"]),
        "safe_candidate": np.ones(4, np.int8),
        "proposed_action": actions,
        "request_mask": np.tile(
            np.asarray([[1.0, *([0.0] * 31)]], np.float32), (4, 1)
        ),
        "utility": np.asarray([10.0, 4.0, 3.0, 8.0], np.float32),
        "is_group_best_safe": np.asarray([1, 0, 0, 1], np.int8),
    }

    metrics = _actor_on_support_metrics(
        arrays,
        indices=np.arange(4),
        actor_output=actor_output,
    )

    assert metrics["on_support_best_safe_top1_rate"] == 0.0
    assert metrics["on_support_mean_utility"] == 3.5
    assert metrics["on_support_mean_regret"] == 5.5


def test_anchor_drift_reports_tail_separately_from_mean() -> None:
    output = np.zeros((2, 128), np.float32)
    base = np.zeros_like(output)
    output[1, 0] = 0.4
    slot_mask = np.zeros((2, 32), np.float32)
    slot_mask[:, 0] = 1.0

    metrics = _anchor_drift_metrics(
        output=output,
        base_output=base,
        slot_mask=slot_mask,
    )

    assert np.isclose(metrics["anchor_active_action_mae"], 0.05)
    assert np.isclose(metrics["anchor_maximum_active_drift"], 0.4)


def test_validation_score_penalizes_tail_drift_above_gate() -> None:
    base = {
        "arrival_offset_mae": 0.1,
        "priority_mae": 0.2,
        "on_support_mean_regret": 0.0,
        "anchor_active_action_mae": 0.01,
        "anchor_maximum_active_drift": 0.1,
    }
    unsafe_tail = dict(base, anchor_maximum_active_drift=0.4)

    bounded_score = _actor_validation_score(
        base, maximum_anchor_maximum_active_drift=0.15
    )
    unsafe_score = _actor_validation_score(
        unsafe_tail, maximum_anchor_maximum_active_drift=0.15
    )

    assert unsafe_score > bounded_score + 2.0
