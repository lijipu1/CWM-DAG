from __future__ import annotations

import numpy as np
import pytest

from src.agents.roadside.joint_counterfactual_critic import (
    JOINT_COUNTERFACTUAL_ACTOR_ANCHORED_GRAPH_FEATURE_SCHEMA,
    JOINT_COUNTERFACTUAL_GRAPH_FEATURE_SCHEMA_V1,
    JOINT_COUNTERFACTUAL_GRAPH_SUMMARY_DIMENSION,
    JointCounterfactualCriticBatch,
    JointCounterfactualCriticConfig,
    JointCounterfactualCriticTrainer,
    joint_counterfactual_graph_summary,
    joint_counterfactual_critic_features,
)


def _batch() -> JointCounterfactualCriticBatch:
    rng = np.random.default_rng(7)
    feature = rng.normal(size=(8, 6)).astype(np.float32)
    utility = (feature[:, 0] - 0.5 * feature[:, 1]).astype(np.float32)
    unsafe = (feature[:, 2] > 0.0).astype(np.float32)
    left = np.arange(4, dtype=np.int32)
    right = np.arange(4, 8, dtype=np.int32)
    preference = np.sign(utility[left] - utility[right]).astype(np.float32)
    return JointCounterfactualCriticBatch(
        feature,
        utility,
        unsafe,
        np.ones(8, np.float32),
        np.ones(8, np.float32),
        np.ones((8, 2), np.float32),
        left,
        right,
        preference,
        np.ones(4, np.float32),
    )


def _trainer() -> JointCounterfactualCriticTrainer:
    return JointCounterfactualCriticTrainer(
        JointCounterfactualCriticConfig(
            feature_dimension=6,
            hidden_dimensions=(12, 12),
            learning_rate=1.0e-3,
        ),
        seed=7,
    )


def test_joint_counterfactual_twin_critic_updates_both_heads() -> None:
    trainer = _trainer()
    before = trainer.outputs(_batch().feature)
    metrics = trainer.update(_batch())
    after = trainer.outputs(_batch().feature)

    assert metrics["gradient_norm"] > 0.0
    assert metrics["update_norm"] > 0.0
    assert np.max(np.abs(after["normalized_q1"] - before["normalized_q1"])) > 0.0
    assert np.max(np.abs(after["normalized_q2"] - before["normalized_q2"])) > 0.0
    assert np.isfinite(tuple(metrics.values())).all()


def test_joint_counterfactual_twin_critic_restores_exact_outputs(tmp_path) -> None:
    trainer = _trainer()
    trainer.update(_batch())
    before = trainer.outputs(_batch().feature)
    trainer.save_checkpoint(
        tmp_path,
        dependencies={"dataset": "abc"},
        preprocessing={"utility_mean": 0.0},
    )
    restored = JointCounterfactualCriticTrainer.restore(tmp_path)

    assert restored.global_step == 1
    for key, value in before.items():
        np.testing.assert_array_equal(value, restored.outputs(_batch().feature)[key])


def test_joint_counterfactual_twin_critic_rejects_invalid_pairs() -> None:
    batch = list(_batch())
    batch[6] = np.asarray([99, 1, 2, 3], np.int32)

    with pytest.raises(ValueError, match="pair labels"):
        _trainer().update(JointCounterfactualCriticBatch(*batch))


def test_runtime_feature_preprocessing_matches_training_concatenation() -> None:
    rng = np.random.default_rng(11)
    arrays = {
        "latent": rng.normal(size=(3, 5)).astype(np.float32),
        "guidance": rng.normal(size=(3, 8)).astype(np.float32),
        "request_mask": rng.normal(size=(3, 2)).astype(np.float32),
        "continuity_action": rng.normal(size=(3, 8)).astype(np.float32),
        "continuity_slot_mask": rng.normal(size=(3, 2)).astype(np.float32),
        "proposed_action": rng.normal(size=(3, 8)).astype(np.float32),
    }
    preprocessing = {
        "latent_mean": np.zeros(5, np.float32),
        "latent_scale": np.ones(5, np.float32),
        "latent_components": np.eye(5, dtype=np.float32)[:2],
    }
    raw = np.concatenate(
        (
            arrays["latent"] @ preprocessing["latent_components"].T,
            arrays["guidance"],
            arrays["request_mask"],
            arrays["continuity_action"],
            arrays["continuity_slot_mask"],
            arrays["proposed_action"],
        ),
        axis=-1,
    )
    preprocessing["feature_mean"] = raw.mean(0)
    preprocessing["feature_scale"] = np.maximum(raw.std(0), 0.05)

    feature = joint_counterfactual_critic_features(
        **arrays,
        preprocessing=preprocessing,
    )

    np.testing.assert_allclose(
        feature,
        (raw - preprocessing["feature_mean"]) / preprocessing["feature_scale"],
        atol=1.0e-6,
    )


def test_runtime_feature_preprocessing_applies_checkpoint_clip() -> None:
    arrays = {
        "latent": np.asarray([[10.0]], np.float32),
        "guidance": np.asarray([[0.0]], np.float32),
        "request_mask": np.asarray([[0.0]], np.float32),
        "continuity_action": np.asarray([[0.0]], np.float32),
        "continuity_slot_mask": np.asarray([[0.0]], np.float32),
        "proposed_action": np.asarray([[0.0]], np.float32),
    }
    preprocessing = {
        "latent_mean": np.zeros(1, np.float32),
        "latent_scale": np.ones(1, np.float32),
        "latent_components": np.ones((1, 1), np.float32),
        "feature_mean": np.zeros(6, np.float32),
        "feature_scale": np.ones(6, np.float32),
        "standardized_feature_clip": 3.0,
    }

    feature = joint_counterfactual_critic_features(
        **arrays,
        preprocessing=preprocessing,
    )

    assert feature[0, 0] == 3.0
    assert np.max(np.abs(feature)) <= 3.0


def test_actor_anchored_features_encode_candidate_delta_from_batch_base() -> None:
    count = 2
    agent_condition = np.zeros((count, 64, 27), np.float32)
    agent_observation_condition = np.zeros((count, 64, 22), np.float32)
    agent_mask = np.zeros((count, 64), np.float32)
    collision_pair_mask = np.zeros((count, 64, 64), np.float32)
    request_mask = np.zeros((count, 32), np.float32)
    proposed_action = np.zeros((count, 128), np.float32)
    agent_mask[:, 0] = 1.0
    request_mask[:, 0] = 1.0
    agent_condition[:, 0, 19] = 1.0
    agent_condition[0, 0, 20:22] = (0.1, 0.3)
    agent_condition[1, 0, 20:22] = (0.8, 1.0)
    proposed_action[0, :4] = (0.8, 0.1, 0.6, 0.5)
    proposed_action[1, :4] = (0.8, 0.8, 0.6, 0.5)
    preprocessing = {
        "latent_mean": np.zeros(1, np.float32),
        "latent_scale": np.ones(1, np.float32),
        "latent_components": np.zeros((0, 1), np.float32),
        "feature_mean": np.zeros(
            2 * JOINT_COUNTERFACTUAL_GRAPH_SUMMARY_DIMENSION, np.float32
        ),
        "feature_scale": np.ones(
            2 * JOINT_COUNTERFACTUAL_GRAPH_SUMMARY_DIMENSION, np.float32
        ),
        "feature_schema": JOINT_COUNTERFACTUAL_ACTOR_ANCHORED_GRAPH_FEATURE_SCHEMA,
    }

    feature = joint_counterfactual_critic_features(
        latent=np.zeros((count, 1), np.float32),
        guidance=np.zeros((count, 8), np.float32),
        request_mask=request_mask,
        continuity_action=np.zeros((count, 128), np.float32),
        continuity_slot_mask=np.zeros((count, 32), np.float32),
        proposed_action=proposed_action,
        preprocessing=preprocessing,
        agent_condition=agent_condition,
        agent_observation_condition=agent_observation_condition,
        agent_mask=agent_mask,
        collision_pair_mask=collision_pair_mask,
    )

    dimension = JOINT_COUNTERFACTUAL_GRAPH_SUMMARY_DIMENSION
    assert feature.shape == (count, 2 * dimension)
    np.testing.assert_array_equal(feature[0, dimension:], 0.0)
    np.testing.assert_array_equal(feature[0, :dimension], feature[1, :dimension])
    assert np.max(np.abs(feature[1, dimension:])) > 0.0


def test_conflict_graph_summary_is_invariant_to_icv_slot_permutation() -> None:
    condition = np.zeros((1, 64, 27), np.float32)
    observation_condition = np.zeros((1, 64, 22), np.float32)
    agent_mask = np.zeros((1, 64), np.float32)
    request_mask = np.zeros((1, 32), np.float32)
    collision = np.zeros((1, 64, 64), np.float32)
    proposed = np.zeros((1, 128), np.float32)
    continuity = np.zeros((1, 128), np.float32)
    guidance = np.ones((1, 8), np.float32)
    for slot, arrival, movement in ((0, 0.2, 1), (1, 0.5, 7)):
        agent_mask[0, slot] = 1.0
        request_mask[0, slot] = 1.0
        condition[0, slot, 4 + movement] = 1.0
        condition[0, slot, 16] = 1.0
        condition[0, slot, 19] = 1.0
        condition[0, slot, 20:22] = (arrival, arrival + 0.2)
        condition[0, slot, 22:25] = (0.6, 0.8, 0.5)
        observation_condition[0, slot, 12:17] = (
            0.4,
            0.6,
            0.0,
            arrival,
            0.0,
        )
        proposed[0, slot * 4 : slot * 4 + 4] = (
            0.8,
            arrival,
            0.6,
            0.5,
        )
    agent_mask[0, 32] = 1.0
    condition[0, 32, 4] = 1.0
    condition[0, 32, 19:22] = (1.0, 0.35, 0.55)
    condition[0, 32, 26] = 1.0
    for left, right in ((0, 1), (0, 32)):
        collision[0, left, right] = collision[0, right, left] = 1.0

    original = joint_counterfactual_graph_summary(
        agent_condition=condition,
        agent_observation_condition=observation_condition,
        agent_mask=agent_mask,
        collision_pair_mask=collision,
        request_mask=request_mask,
        proposed_action=proposed,
        continuity_action=continuity,
        guidance=guidance,
    )
    permutation = np.arange(64)
    permutation[[0, 5]] = permutation[[5, 0]]
    action_permutation = np.arange(32)
    action_permutation[[0, 5]] = action_permutation[[5, 0]]
    permuted = joint_counterfactual_graph_summary(
        agent_condition=condition[:, permutation],
        agent_observation_condition=observation_condition[:, permutation],
        agent_mask=agent_mask[:, permutation],
        collision_pair_mask=collision[:, permutation][:, :, permutation],
        request_mask=request_mask[:, action_permutation],
        proposed_action=proposed.reshape(1, 32, 4)[:, action_permutation].reshape(
            1, 128
        ),
        continuity_action=continuity.reshape(1, 32, 4)[:, action_permutation].reshape(
            1, 128
        ),
        guidance=guidance,
    )

    assert original.shape == (1, JOINT_COUNTERFACTUAL_GRAPH_SUMMARY_DIMENSION)
    np.testing.assert_allclose(original, permuted, atol=1.0e-7)


def test_service_plan_graph_preserves_vehicle_to_plan_time_assignment() -> None:
    condition = np.zeros((2, 64, 27), np.float32)
    observation = np.zeros((2, 64, 22), np.float32)
    mask = np.zeros((2, 64), np.float32)
    request = np.zeros((2, 32), np.float32)
    collision = np.zeros((2, 64, 64), np.float32)
    proposed = np.zeros((2, 128), np.float32)
    continuity = np.zeros((2, 128), np.float32)
    guidance = np.ones((2, 8), np.float32)
    for batch in range(2):
        mask[batch, :2] = 1.0
        request[batch, :2] = 1.0
        condition[batch, :2, 16] = 1.0
        condition[batch, :2, 19] = 1.0
        condition[batch, :2, 4] = 1.0
        observation[batch, 0, 15] = 0.8
        observation[batch, 1, 15] = 0.1
        collision[batch, 0, 1] = collision[batch, 1, 0] = 1.0
    condition[0, :2, 20] = (0.1, 0.5)
    condition[1, :2, 20] = (0.5, 0.1)
    condition[:, :2, 21] = condition[:, :2, 20] + 0.2

    inputs = {
        "agent_condition": condition,
        "agent_observation_condition": observation,
        "agent_mask": mask,
        "collision_pair_mask": collision,
        "request_mask": request,
        "proposed_action": proposed,
        "continuity_action": continuity,
        "guidance": guidance,
    }
    legacy = joint_counterfactual_graph_summary(
        **inputs,
        feature_schema=JOINT_COUNTERFACTUAL_GRAPH_FEATURE_SCHEMA_V1,
    )
    service_plan = joint_counterfactual_graph_summary(**inputs)

    np.testing.assert_allclose(legacy[0], legacy[1], atol=1.0e-7)
    assert np.max(np.abs(service_plan[0] - service_plan[1])) > 0.0
