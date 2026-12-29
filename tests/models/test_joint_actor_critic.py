from __future__ import annotations

import numpy as np
import pytest

from src.agents.roadside.actor_critic import RoadsideValueSupport
from src.agents.roadside.joint_actor_critic import (
    JOINT_GUIDANCE_FIELDS,
    JointActorCriticBatch,
    JointActorCriticConfig,
    JointActorCriticTrainer,
    joint_guidance_vector,
)
from src.models.vlm_planner import VLMGuidance


def _trainer(*, causal_continuity_input: bool = False) -> JointActorCriticTrainer:
    return JointActorCriticTrainer(
        JointActorCriticConfig(
            latent_dimension=8,
            maximum_icvs=3,
            hidden_dimensions=(16, 16),
            causal_continuity_input=causal_continuity_input,
        ),
        RoadsideValueSupport(-4.0, 4.0),
        seed=7,
    )


def _batch() -> JointActorCriticBatch:
    rng = np.random.default_rng(9)
    slot_mask = np.asarray([[1, 1, 0], [1, 0, 0], [1, 1, 1]], np.float32)
    behavior = rng.uniform(size=(3, 12)).astype(np.float32)
    behavior *= np.repeat(slot_mask, 4, axis=-1)
    return JointActorCriticBatch(
        rng.normal(size=(3, 8)).astype(np.float32),
        np.zeros((3, 8), np.float32),
        slot_mask,
        behavior,
        np.asarray([-2.0, 1.0, 0.5], np.float32),
        np.asarray([1.0, -0.5, 0.25], np.float32),
        np.zeros((3, 12), np.float32),
        np.zeros((3, 3), np.float32),
    )


def test_joint_actor_updates_and_empty_slots_never_emit_actions() -> None:
    trainer = _trainer()
    before = trainer.outputs(_batch())
    metrics = trainer.update(_batch())
    after = trainer.outputs(_batch())

    assert metrics["actor_update_norm"] > 0.0
    assert metrics["value_update_norm"] > 0.0
    assert metrics["masked_action_leakage"] == 0.0
    assert np.all(before["action_mean"][_batch().slot_mask.repeat(4, -1) == 0] == 0.0)
    assert np.isfinite(after["raw_value_prediction"]).all()


def test_joint_actor_evaluation_uses_only_active_fields() -> None:
    metrics = _trainer().evaluate(_batch())

    assert metrics["active_slot_count"] == 6.0
    assert 0.0 <= metrics["active_action_mae"] <= 1.0
    assert metrics["timing_action_mae"] == pytest.approx(
        0.25 * metrics["arrival_offset_mae"] + 0.75 * metrics["target_speed_mae"]
    )
    assert metrics["new_slot_count"] == metrics["active_slot_count"]
    assert metrics["continuity_slot_count"] == 0.0
    assert metrics["new_slot_action_mae"] == pytest.approx(metrics["active_action_mae"])
    assert metrics["balanced_timing_action_mae"] == pytest.approx(
        metrics["new_slot_timing_action_mae"]
    )
    for field in (
        "advantage_weighted_action_mae",
        "advantage_weighted_timing_action_mae",
        "advantage_weighted_balanced_action_mae",
        "advantage_weighted_balanced_timing_action_mae",
    ):
        assert 0.0 <= metrics[field] <= 1.0
    assert metrics["masked_action_leakage"] == 0.0
    assert metrics["action_bound_violation_count"] == 0.0
    for field in (
        "priority_mae",
        "arrival_offset_mae",
        "target_speed_mae",
        "flexibility_mae",
    ):
        assert 0.0 <= metrics[field] <= 1.0


def test_joint_actor_advantage_metric_prioritizes_high_return_behavior() -> None:
    trainer = _trainer()
    batch = _batch()
    output = trainer.outputs(batch)["action_mean"].reshape(3, 3, 4)
    behavior = batch.behavior_action.reshape(3, 3, 4)
    mask = batch.slot_mask[..., None]
    row_timing_error = (
        np.abs(output - behavior) * mask * np.asarray([0.0, 0.25, 0.75, 0.0])
    ).sum((1, 2)) / np.maximum(batch.slot_mask.sum(1), 1.0)
    best_row = int(np.argmin(row_timing_error))
    advantages = np.full(3, -5.0, np.float32)
    advantages[best_row] = 5.0
    prioritized = batch._replace(normalized_advantage=advantages)

    metrics = trainer.evaluate(prioritized)

    assert (
        metrics["advantage_weighted_balanced_timing_action_mae"]
        < metrics["balanced_timing_action_mae"]
    )


def test_joint_actor_accepts_slot_local_advantages() -> None:
    trainer = _trainer()
    batch = _batch()
    output = trainer.outputs(batch)["action_mean"].reshape(3, 3, 4)
    behavior = batch.behavior_action.reshape(3, 3, 4)
    slot_timing_error = (
        np.abs(output - behavior) * np.asarray([0.0, 0.25, 0.75, 0.0])
    ).sum(-1)
    slot_timing_error[batch.slot_mask < 0.5] = np.inf
    best_row, best_slot = np.unravel_index(
        int(np.argmin(slot_timing_error)), slot_timing_error.shape
    )
    advantages = np.full(batch.slot_mask.shape, -5.0, np.float32)
    advantages[best_row, best_slot] = 5.0
    prioritized = batch._replace(normalized_advantage=advantages)

    metrics = trainer.evaluate(prioritized)
    update_metrics = trainer.update(prioritized)

    assert (
        metrics["advantage_weighted_timing_action_mae"] < metrics["timing_action_mae"]
    )
    assert np.isfinite(update_metrics["actor_loss"])


def test_joint_actor_deterministic_action_is_bounded_and_slot_masked() -> None:
    trainer = _trainer()
    action = trainer.deterministic_action(
        latent=np.zeros(8, np.float32),
        slot_mask=np.asarray([1, 0, 1], np.float32),
    )

    assert action.shape == (12,)
    assert np.all((0.0 <= action) & (action <= 1.0))
    assert np.all(action[4:8] == 0.0)


def test_joint_actor_residual_uses_only_identity_stable_continuity_slots() -> None:
    trainer = _trainer(causal_continuity_input=True)
    previous = np.asarray(
        [0.8, 0.2, 1.0, 0.5, 0.1, 0.3, 0.0, 0.5, 0, 0, 0, 0],
        np.float32,
    )
    action = trainer.deterministic_action(
        latent=np.zeros(8, np.float32),
        slot_mask=np.asarray([1, 1, 0], np.float32),
        continuity_action=previous,
        continuity_slot_mask=np.asarray([1, 0, 0], np.float32),
    )

    np.testing.assert_allclose(action[:4], previous[:4], atol=0.01)
    assert np.max(np.abs(action[4:8] - previous[4:8])) > 0.1
    assert np.all(action[8:] == 0.0)


def test_joint_actor_separate_residual_head_is_bounded_per_field() -> None:
    trainer = JointActorCriticTrainer(
        JointActorCriticConfig(
            latent_dimension=8,
            maximum_icvs=3,
            hidden_dimensions=(16, 16),
            causal_continuity_input=True,
            separate_continuity_residual_head=True,
            bounded_continuity_residual=True,
            continuity_maximum_delta_by_field=(0.01, 0.02, 0.03, 0.04),
        ),
        RoadsideValueSupport(-4.0, 4.0),
        seed=7,
    )
    previous = np.asarray(
        [0.8, 0.2, 0.7, 0.5, 0.1, 0.3, 0.0, 0.5, 0, 0, 0, 0],
        np.float32,
    )
    action = trainer.deterministic_action(
        latent=np.zeros(8, np.float32),
        slot_mask=np.asarray([1, 1, 0], np.float32),
        continuity_action=previous,
        continuity_slot_mask=np.asarray([1, 0, 0], np.float32),
    )

    assert np.all(
        np.abs(action[:4] - previous[:4])
        <= np.asarray([0.01, 0.02, 0.03, 0.04]) + 1.0e-7
    )
    assert np.max(np.abs(action[4:8] - previous[4:8])) > 0.1
    assert np.all(action[8:] == 0.0)


def test_joint_actor_checkpoint_restores_exact_outputs(tmp_path) -> None:
    trainer = _trainer()
    trainer.update(_batch())
    before = trainer.outputs(_batch())
    trainer.save_checkpoint(tmp_path, dependencies={"world_model": "abc"})
    restored = JointActorCriticTrainer.restore(
        tmp_path, expected_support=RoadsideValueSupport(-4.0, 4.0)
    )

    assert restored.global_step == 1
    for key in before:
        np.testing.assert_array_equal(before[key], restored.outputs(_batch())[key])


def test_joint_actor_rejects_nonbinary_slot_mask() -> None:
    batch = list(_batch())
    batch[2] = np.full((3, 3), 0.5, np.float32)

    with pytest.raises(ValueError, match="binary"):
        _trainer().update(JointActorCriticBatch(*batch))


def test_joint_actor_rejects_invalid_field_loss_weights() -> None:
    with pytest.raises(ValueError, match="field-loss weights"):
        JointActorCriticConfig(actor_field_loss_weights=(1.0, 2.0))


def test_joint_actor_guidance_uses_coordination_stability_not_phase_smoothing() -> None:
    vector = joint_guidance_vector(
        VLMGuidance(
            minimum_ttc_delta=0.2,
            minimum_pet_delta=0.1,
            collision_threshold_multiplier=0.8,
            confidence=0.7,
            reward_multipliers={"coordination_stability": 1.2},
        )
    )

    assert JOINT_GUIDANCE_FIELDS[-1] == "coordination_stability_reward_multiplier"
    assert vector.shape == (8,)
    assert vector[-1] == pytest.approx(1.2)


def test_joint_value_support_accepts_registered_risk_v2_gradient_seeds() -> None:
    support = RoadsideValueSupport(
        -4.0,
        4.0,
        source_seeds=(7, 13, 17, 29, 37, 53, 61),
    )

    assert support.source_seeds == (7, 13, 17, 29, 37, 53, 61)
