from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.training.joint_actor_training import (
    JointActorOfflineTrainingConfig,
    _actor_split_indices,
    _causal_continuity_inputs,
    _discounted_agent_returns,
    _load_npz_arrays,
    _normalized_return_advantages,
    _normalized_slot_return_advantages,
    _robust_actor_score,
    _validate_row_alignment,
)


def test_actor_selection_score_prefers_high_advantage_timing_fit() -> None:
    base = {
        "advantage_weighted_balanced_timing_action_mae": 0.2,
        "balanced_timing_action_mae": 0.1,
        "balanced_action_mae": 0.1,
    }
    better_advantage_fit = {
        **base,
        "advantage_weighted_balanced_timing_action_mae": 0.1,
        "balanced_timing_action_mae": 0.11,
        "balanced_action_mae": 0.11,
    }

    assert _robust_actor_score(
        better_advantage_fit, better_advantage_fit
    ) < _robust_actor_score(base, base)


def test_actor_validation_score_deadband_is_bounded() -> None:
    assert (
        JointActorOfflineTrainingConfig().minimum_validation_score_relative_improvement
        == pytest.approx(0.001)
    )
    with pytest.raises(ValueError, match="validation-score"):
        JointActorOfflineTrainingConfig(
            minimum_validation_score_relative_improvement=1.0
        )


def test_joint_actor_risk_v2_tail_validation_is_disjoint() -> None:
    replay = {
        "seed": np.repeat(np.asarray([7, 17], np.int32), 100),
        "episode_id": np.repeat(np.asarray([0, 1], np.int32), 100),
    }
    manifest = {
        "train_seeds": [7, 17],
        "validation_seed": None,
    }

    train, validation, contract = _actor_split_indices(replay, manifest)

    assert len(train) == 180
    assert len(validation) == 20
    assert not len(np.intersect1d(train, validation))
    assert contract["validation_strategy"] == "per_episode_tail_10_percent"


def test_joint_actor_split_excludes_empty_no_request_rows() -> None:
    replay = {
        "seed": np.asarray([7, 7, 7, 42, 42], np.int32),
        "episode_id": np.asarray([0, 0, 0, 1, 1], np.int32),
        "joint_action_mask": np.asarray(
            [[0, 0], [1, 0], [0, 0], [0, 0], [0, 1]], np.float32
        ),
    }
    train, validation, contract = _actor_split_indices(
        replay, {"train_seeds": [7], "validation_seed": 42}
    )

    np.testing.assert_array_equal(train, [1])
    np.testing.assert_array_equal(validation, [4])
    assert contract["active_action_rows_only"] is True
    assert contract["inactive_train_row_count_excluded"] == 2
    assert contract["inactive_validation_row_count_excluded"] == 1


def test_joint_actor_continuity_requires_same_vehicle_identity() -> None:
    current_action = np.asarray(
        [
            [0.8, 0.2, 1.0, 0.5, 0.0, 0.0, 0.0, 0.0],
            [0.7, 0.3, 1.0, 0.5, 0.6, 0.2, 1.0, 0.5],
            [0.6, 0.4, 0.0, 0.5, 0.5, 0.3, 1.0, 0.5],
        ],
        np.float32,
    )
    replay = {
        "previous_joint_action": np.vstack(
            (np.zeros((1, 8), np.float32), current_action[:-1])
        ),
        "joint_action": current_action,
        "source_icv_slot_ids": np.asarray([["a", ""], ["a", "b"], ["c", "b"]]),
        "joint_action_mask": np.asarray([[1, 0], [1, 1], [1, 1]], np.float32),
        "is_first": np.asarray([1, 0, 0], np.uint8),
        "episode_id": np.asarray([0, 0, 0], np.int32),
        "simulation_time": np.asarray([0.0, 0.2, 0.4], np.float32),
    }

    previous, mask = _causal_continuity_inputs(replay, maximum_icvs=2)

    np.testing.assert_allclose(
        previous[1],
        [0.8, 0.2 - 0.2 / 30.0, 1.0, 0.5, 0, 0, 0, 0],
    )
    np.testing.assert_array_equal(previous[2, :4], np.zeros(4))
    np.testing.assert_array_equal(mask, [[0, 0], [1, 0], [0, 1]])


def test_agent_returns_follow_vehicle_identity_across_slots_and_gaps() -> None:
    returns = _discounted_agent_returns(
        agent_reward=np.asarray([[1.0, 10.0], [2.0, 0.0], [0.0, 3.0]], np.float32),
        source_icv_slot_ids=np.asarray(
            [["icv_a", "icv_b"], ["icv_b", ""], ["", "icv_a"]]
        ),
        joint_action_mask=np.asarray([[1, 1], [1, 0], [0, 1]], np.float32),
        continuation=np.asarray([1.0, 1.0, 0.0], np.float32),
        episode_id=np.zeros(3, np.int32),
        discount=0.5,
    )

    np.testing.assert_allclose(
        returns,
        [[1.75, 11.0], [2.0, 0.0], [0.0, 3.0]],
    )


def test_slot_advantage_removes_time_bias_without_mixing_inactive_slots() -> None:
    returns = np.asarray(
        [[10.0, 3.0], [5.0, 1.0], [12.0, 7.0], [7.0, 5.0]],
        np.float32,
    )
    active = np.ones_like(returns, bool)
    advantages, audit = _normalized_slot_return_advantages(
        returns=returns,
        seed=np.full(4, 7, np.int32),
        simulation_time=np.asarray([0.0, 1.0, 0.0, 1.0], np.float32),
        active_slot_mask=active,
        train_indices=np.arange(4),
        mode="same_seed_time_return_residual",
    )

    assert advantages[[0, 2]].mean() == pytest.approx(0.0, abs=1.0e-7)
    assert advantages[[1, 3]].mean() == pytest.approx(0.0, abs=1.0e-7)
    assert audit["credit_assignment"] == "identity_stable_slot_local_return"
    assert audit["train_active_slot_count"] == 8
    assert abs(audit["advantage_time_correlation_after"]) < 1.0e-7


def test_same_seed_time_advantage_removes_horizon_bias() -> None:
    advantages, audit = _normalized_return_advantages(
        returns=np.asarray([10.0, 5.0, 12.0, 7.0], np.float32),
        seed=np.asarray([7, 7, 7, 7], np.int32),
        simulation_time=np.asarray([0.0, 1.0, 0.0, 1.0], np.float32),
        active_rows=np.ones(4, bool),
        train_indices=np.arange(4),
        mode="same_seed_time_return_residual",
    )

    np.testing.assert_allclose(advantages, [-1.0, -1.0, 1.0, 1.0])
    assert audit["group_count"] == 2
    assert abs(audit["advantage_time_correlation_after"]) < 1.0e-9


def test_same_seed_time_bin_advantage_is_nonzero_without_horizon_bias() -> None:
    advantages, audit = _normalized_return_advantages(
        returns=np.asarray([10.0, 5.0, 12.0, 7.0], np.float32),
        seed=np.asarray([7, 7, 7, 7], np.int32),
        simulation_time=np.asarray([0.1, 0.8, 1.1, 1.8], np.float32),
        active_rows=np.ones(4, bool),
        train_indices=np.arange(4),
        mode="same_seed_time_bin_return_residual",
        time_bin_seconds=1.0,
    )

    np.testing.assert_allclose(advantages, [1.0, -1.0, 1.0, -1.0])
    assert audit["group_count"] == 2
    assert audit["singleton_group_count"] == 0
    assert audit["nonzero_train_advantage_fraction"] == 1.0
    assert audit["time_bin_seconds"] == 1.0
    assert advantages[:2].mean() == pytest.approx(0.0)
    assert advantages[2:].mean() == pytest.approx(0.0)


def test_joint_actor_npz_loader_does_not_materialize_unrequested_fields(
    tmp_path: Path,
) -> None:
    path = tmp_path / "payload.npz"
    required = np.arange(6, dtype=np.float32)
    unused = np.ones((128, 128), np.float32)
    np.savez_compressed(path, required=required, unused_audit_tensor=unused)

    arrays, loaded_bytes = _load_npz_arrays(
        path,
        ("required",),
        artifact_name="test payload",
    )

    assert set(arrays) == {"required"}
    assert loaded_bytes == required.nbytes
    np.testing.assert_array_equal(arrays["required"], required)


def test_joint_actor_minimal_latent_alignment_uses_source_row_contract() -> None:
    replay = {
        "reward": np.zeros(3, np.float32),
        "seed": np.asarray((7, 7, 42), np.int32),
        "episode_id": np.asarray((0, 0, 1), np.int32),
        "simulation_time": np.asarray((0.0, 0.2, 0.0), np.float32),
    }
    latent = {
        "latent": np.zeros((3, 4), np.float32),
        "seed": replay["seed"].copy(),
        "episode_id": replay["episode_id"].copy(),
        "simulation_time": replay["simulation_time"].copy(),
        "source_row_index": np.arange(3, dtype=np.int64),
    }
    manifest = {"train_seeds": [7], "validation_seed": 42}

    _validate_row_alignment(replay, latent, manifest)

    latent["source_row_index"] = np.asarray((0, 2, 1), np.int64)
    with pytest.raises(ValueError, match="source row indices"):
        _validate_row_alignment(replay, latent, manifest)
