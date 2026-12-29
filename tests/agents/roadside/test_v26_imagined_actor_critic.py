from __future__ import annotations

import json

import numpy as np
import pytest

from src.agents.roadside.v26_imagined_actor_critic import (
    V26ImaginedActorCriticConfig,
    _bounded_support_scaled_action,
    _coordination_eligible_start_positions,
    _replay_actor_action_bounds,
    _sample_actor_start_positions,
    _stratified_motion_validation_positions,
    _require_approved_world_model_checkpoint,
    actor_validation_gate,
    lambda_returns,
    neutralize_singleton_service_priority,
)


def test_actor_validation_zero_exploration_returns_exact_policy_mean() -> None:
    mean = np.asarray([0.5, 0.01, 0.02], np.float32)
    noise = np.asarray([2.0, -3.0, 4.0], np.float32)
    lower = np.asarray([0.25, 0.0, 0.0], np.float32)
    upper = np.asarray([0.75, 0.25, 0.26], np.float32)

    action = _bounded_support_scaled_action(
        mean,
        noise,
        lower,
        upper,
        0.0,
        jnp=np,
    )

    np.testing.assert_array_equal(action, mean)


def test_actor_training_exploration_scales_with_each_feasible_support() -> None:
    mean = np.asarray([0.5, 0.1, 0.1], np.float32)
    noise = np.ones(3, np.float32)
    lower = np.asarray([0.25, 0.0, 0.0], np.float32)
    upper = np.asarray([0.75, 0.25, 0.5], np.float32)

    action = _bounded_support_scaled_action(
        mean,
        noise,
        lower,
        upper,
        0.1,
        jnp=np,
    )

    np.testing.assert_allclose(action, np.asarray([0.55, 0.125, 0.15]))


def test_singleton_actor_priority_is_neutral_but_motion_residuals_are_preserved() -> (
    None
):
    action = np.asarray([[0.72, 0.1, 0.2, 0.31, 0.2, 0.1]], np.float32)
    slot_mask = np.asarray([[1.0, 0.0]], np.float32)

    result = neutralize_singleton_service_priority(
        action,
        slot_mask,
        maximum_icvs=2,
        action_fields_per_icv=3,
        jnp=np,
    )

    np.testing.assert_allclose(result, np.asarray([[0.5, 0.1, 0.2, 0.5, 0.2, 0.1]]))


def test_multi_icv_actor_priorities_remain_learnable() -> None:
    action = np.asarray([[0.72, 0.1, 0.2, 0.31, 0.2, 0.1]], np.float32)
    slot_mask = np.asarray([[1.0, 1.0]], np.float32)

    result = neutralize_singleton_service_priority(
        action,
        slot_mask,
        maximum_icvs=2,
        action_fields_per_icv=3,
        jnp=np,
    )

    np.testing.assert_array_equal(result, action)


def test_lambda_returns_propagate_imagined_reward_backwards() -> None:
    reward = np.asarray([[1.0, 2.0, 3.0]], np.float32)
    continuation = np.ones_like(reward)
    bootstrap = np.zeros_like(reward)

    result = lambda_returns(
        reward,
        continuation,
        bootstrap,
        discount=1.0,
        lambda_=1.0,
        jnp=np,
    )

    np.testing.assert_allclose(result, np.asarray([[6.0, 5.0, 3.0]]))


def test_fixed_actor_validation_covers_every_held_out_episode() -> None:
    dataset = {
        "starts": {"validation": list(range(12))},
        "arrays": {
            "episode_id": np.repeat(np.asarray([10, 20, 30, 40]), 3),
        },
    }

    selected = _stratified_motion_validation_positions(
        dataset,
        eligible_positions=list(range(12)),
        sample_count=8,
    )

    assert len(selected) == 8
    assert {
        int(dataset["arrays"]["episode_id"][position]) for position in selected
    } == {10, 20, 30, 40}
    assert selected == _stratified_motion_validation_positions(
        dataset,
        eligible_positions=list(range(12)),
        sample_count=8,
    )


def test_actor_validation_stratifies_multi_icv_coordination_starts() -> None:
    dataset = {
        "starts": {"validation": list(range(20))},
        "arrays": {
            "episode_id": np.repeat(np.asarray([10, 20, 30, 40]), 5),
        },
    }
    coordination = [1, 3, 6, 8, 11, 13, 16, 18]

    selected = _stratified_motion_validation_positions(
        dataset,
        eligible_positions=list(range(20)),
        coordination_positions=coordination,
        sample_count=12,
        minimum_coordination_fraction=0.5,
    )

    assert len(selected) == 12
    assert sum(position in coordination for position in selected) >= 6
    assert {
        int(dataset["arrays"]["episode_id"][position]) for position in selected
    } == {10, 20, 30, 40}


def test_actor_training_batch_guarantees_coordination_fraction() -> None:
    selected, guaranteed, observed = _sample_actor_start_positions(
        np.random.default_rng(7),
        eligible_positions=list(range(20)),
        coordination_positions=[1, 3, 5],
        size=16,
        coordination_fraction=0.5,
    )

    assert selected.shape == (16,)
    assert guaranteed == 8
    assert observed >= 8


def test_actor_validation_gate_uses_coordination_gain_without_dilution() -> None:
    gate = actor_validation_gate(
        start_step=0,
        best_step=800,
        initial_overall_return=-40.0,
        best_overall_return=-39.9,
        initial_coordination_return=-40.0,
        best_coordination_return=-39.75,
    )

    assert gate["selection_metric"] == ("coordination_imagined_truncated_return")
    assert gate["policy_relevant_relative_improvement"] == pytest.approx(0.00625)
    assert gate["eligible_for_online_evaluation"] is True


def test_actor_validation_gate_rejects_overall_regression() -> None:
    gate = actor_validation_gate(
        start_step=0,
        best_step=800,
        initial_overall_return=-40.0,
        best_overall_return=-40.01,
        initial_coordination_return=-40.0,
        best_coordination_return=-39.0,
    )

    assert gate["policy_relevant_relative_improvement"] > 0.005
    assert gate["overall_relative_improvement"] < 0.0
    assert gate["eligible_for_online_evaluation"] is False


def test_actor_validation_gate_falls_back_when_no_coordination_exists() -> None:
    gate = actor_validation_gate(
        start_step=0,
        best_step=100,
        initial_overall_return=-20.0,
        best_overall_return=-19.8,
        initial_coordination_return=None,
        best_coordination_return=None,
    )

    assert gate["selection_metric"] == ("overall_imagined_truncated_return_fallback")
    assert gate["eligible_for_online_evaluation"] is True


def test_coordination_starts_require_two_active_final_slots() -> None:
    dataset = {
        "starts": {"train": [0, 1, 2]},
        "arrays": {
            "joint_action_mask": np.asarray(
                [[1, 0], [1, 1], [0, 0], [1, 1]], np.float32
            )
        },
    }

    assert _coordination_eligible_start_positions(
        dataset, split="train", sequence_length=2
    ) == [0, 2]


def test_actor_training_rejects_unreviewed_world_model(tmp_path) -> None:
    (tmp_path / "manifest.json").write_text(
        json.dumps({"approved_for_downstream": False}), encoding="utf-8"
    )

    with pytest.raises(RuntimeError, match="reviewed World Model"):
        _require_approved_world_model_checkpoint(tmp_path)

    (tmp_path / "manifest.json").write_text(
        json.dumps({"approved_for_downstream": True}), encoding="utf-8"
    )
    _require_approved_world_model_checkpoint(tmp_path)


def test_actor_support_bounds_follow_empirical_replay_coverage() -> None:
    manifest = {
        "empirical_active_action_support": {
            "field_order": [
                "service_priority_residual",
                "slot_delay_residual",
                "speed_reduction_residual",
            ],
            "minimum": [0.26, 0.001, 0.002],
            "maximum": [0.74, 0.24, 0.25],
        }
    }

    assert _replay_actor_action_bounds(manifest, lower=True) == pytest.approx(
        (0.25, 0.0, 0.0)
    )
    assert _replay_actor_action_bounds(manifest, lower=False) == pytest.approx(
        (0.75, 0.25, 0.26)
    )


def test_actor_rejects_inverted_support_bounds() -> None:
    with pytest.raises(ValueError, match="support bounds"):
        V26ImaginedActorCriticConfig(
            action_lower_bound_by_field=(0.5, 0.0, 0.0),
            action_upper_bound_by_field=(0.5, 0.25, 0.25),
        )
