from pathlib import Path

import numpy as np

from src.agents.roadside.world_model import (
    LEGACY_TRANSITION_ACTION_ARCHITECTURE,
    RoadsideWorldModelConfig,
    TRANSITION_ACTION_ARCHITECTURE,
    causal_focused_advantage_loss,
    canonicalize_option_action,
    load_roadside_sequences,
    pre_action_feature_tensor,
    residual_transition_prediction,
    roadside_sequence_batch,
    state_action_interaction_features,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPLAY_PATH = (
    PROJECT_ROOT
    / "outputs/hierarchical_dreamer/roadside_replay_v1/roadside_replay_v1.npz"
)


def test_transition_action_architecture_is_explicit_and_backward_compatible() -> None:
    legacy = RoadsideWorldModelConfig(
        observation_dimension=8,
        action_dimension=4,
        reward_action_conditioned=True,
        transition_action_interaction=True,
    )
    residual = RoadsideWorldModelConfig(
        observation_dimension=8,
        action_dimension=4,
        reward_action_conditioned=True,
        transition_action_interaction=True,
        transition_action_architecture=TRANSITION_ACTION_ARCHITECTURE,
    )

    assert (
        legacy.transition_action_architecture
        == LEGACY_TRANSITION_ACTION_ARCHITECTURE
    )
    assert residual.transition_action_architecture == TRANSITION_ACTION_ARCHITECTURE


def test_transition_reward_features_precede_the_action() -> None:
    features = np.asarray(
        [
            [[10.0, 11.0], [20.0, 21.0], [30.0, 31.0]],
        ],
        np.float32,
    )

    aligned = pre_action_feature_tensor(features, array_module=np)

    np.testing.assert_array_equal(
        aligned,
        np.asarray([[[0.0, 0.0], [10.0, 11.0], [20.0, 21.0]]], np.float32),
    )


def test_state_action_interaction_features_expose_conditional_effect() -> None:
    state = np.asarray([[2.0, -1.0]], np.float32)
    action = np.asarray([[0.5, 3.0]], np.float32)

    fused = state_action_interaction_features(state, action, array_module=np)

    np.testing.assert_array_equal(
        fused,
        np.asarray([[2.0, -1.0, 0.5, 3.0, 1.0, -3.0]], np.float32),
    )


def test_residual_transition_is_exact_state_baseline_without_action() -> None:
    baseline = np.asarray([[1.5, -0.2]], np.float32)
    residual = np.asarray([[9.0, 4.0]], np.float32)

    prediction = residual_transition_prediction(
        baseline,
        residual,
        np.zeros((1, 2, 4), np.float32),
        array_module=np,
    )

    np.testing.assert_array_equal(prediction, baseline)


def test_residual_transition_applies_delta_on_active_action() -> None:
    baseline = np.asarray([[1.5, -0.2]], np.float32)
    residual = np.asarray([[0.4, -0.3]], np.float32)

    prediction = residual_transition_prediction(
        baseline,
        residual,
        np.ones((1, 2, 4), np.float32),
        array_module=np,
    )

    np.testing.assert_allclose(prediction, baseline + residual, atol=1.0e-6)


def test_semantic_option_action_removes_absolute_score_confounders() -> None:
    actions = np.asarray(
        [
            [0.75, 0.2, 0.1, 0.3, 0.75, 0.8, 0.2, 0.4],
            [1.00, 0.3, 0.1, 0.3, 1.00, 0.9, 0.2, 0.4],
        ],
        np.float32,
    )
    masks = np.ones((2, 2), np.float32)

    canonical = canonicalize_option_action(
        actions,
        masks,
        enabled=True,
        array_module=np,
    ).reshape(2, 2, 4)

    np.testing.assert_allclose(canonical[0], canonical[1], atol=5.0e-5)
    np.testing.assert_allclose(canonical[:, :, 1].sum(axis=1), 0.0, atol=1.0e-6)
    assert np.all(canonical[:, :, 0] > 0.9999)


def test_semantic_option_action_masks_inactive_slots() -> None:
    action = np.asarray([[1.0, 0.9, 0.8, 0.7, 1.0, 0.1, 0.2, 0.3]], np.float32)
    canonical = canonicalize_option_action(
        action,
        np.asarray([[1.0, 0.0]], np.float32),
        enabled=True,
        array_module=np,
    ).reshape(1, 2, 4)

    np.testing.assert_array_equal(canonical[0, 1], np.zeros(4, np.float32))
    np.testing.assert_allclose(canonical[0, 0, 1], 0.0, atol=1.0e-6)


def test_causal_focus_loss_balances_countertrend_and_boundary_rows() -> None:
    loss, base, countertrend, boundary = causal_focused_advantage_loss(
        np.asarray([1.0, 3.0, 5.0, 7.0], np.float32),
        np.ones(4, np.float32),
        np.asarray([1.0, 0.0, 0.0, 0.0], np.float32),
        np.asarray([0.0, 1.0, 1.0, 0.0], np.float32),
        focus_weight=2.0,
        array_module=np,
    )

    assert base == 21.0
    assert countertrend == 1.0
    assert boundary == 17.0
    assert loss == 39.0


def test_roadside_sequence_index_is_lazy_and_respects_boundaries() -> None:
    dataset = load_roadside_sequences(REPLAY_PATH, sequence_length=32)

    assert "batch" not in dataset
    assert dataset["starts"]["train"]
    assert dataset["starts"]["validation"]
    train = roadside_sequence_batch(dataset, split="train", batch_size=4)
    validation = roadside_sequence_batch(dataset, split="validation", batch_size=4)
    assert train["target_value"].shape == (4, 32, 328)
    assert validation["action_vector"].shape == (4, 32, 112)
    assert not np.any(train["is_first"][:, 1:])
    assert not np.any(validation["is_first"][:, 1:])


def test_roadside_sequence_splits_exclude_seed100() -> None:
    dataset = load_roadside_sequences(REPLAY_PATH, sequence_length=32)
    arrays = dataset["arrays"]

    train_seeds = {int(arrays["seed"][start]) for start in dataset["starts"]["train"]}
    validation_seeds = {
        int(arrays["seed"][start]) for start in dataset["starts"]["validation"]
    }
    assert train_seeds == {7, 13, 21}
    assert validation_seeds == {42}
    assert 100 not in train_seeds | validation_seeds


def test_roadside_sequence_tail_holdout_is_disjoint(tmp_path: Path) -> None:
    replay_path = tmp_path / "risk_v2_replay.npz"
    count = 80
    np.savez_compressed(
        replay_path,
        reward=np.zeros(count, np.float32),
        episode_id=np.zeros(count, np.int32),
        seed=np.full(count, 17, np.int32),
        is_first=np.asarray([True] + [False] * (count - 1)),
    )

    dataset = load_roadside_sequences(
        replay_path,
        sequence_length=8,
        train_seeds=(17,),
        validation_seeds=(),
        validation_tail_fraction=0.1,
    )

    train_rows = {
        row for start in dataset["starts"]["train"] for row in range(start, start + 8)
    }
    validation_rows = {
        row
        for start in dataset["starts"]["validation"]
        for row in range(start, start + 8)
    }
    assert dataset["starts"]["train"]
    assert dataset["starts"]["validation"]
    assert train_rows.isdisjoint(validation_rows)


def test_world_model_loader_skips_non_training_replay_payloads(
    tmp_path: Path,
) -> None:
    replay_path = tmp_path / "rich_replay.npz"
    count = 8
    observation = np.zeros((count, 3), np.float32)
    action = np.zeros((count, 2), np.float32)
    np.savez_compressed(
        replay_path,
        target_observation=observation,
        target_observation_mask=np.ones_like(observation),
        joint_action=action,
        joint_action_mask=np.ones_like(action),
        reward=np.zeros(count, np.float32),
        continuation=np.ones(count, np.float32),
        episode_id=np.asarray([0] * 4 + [1] * 4, np.int32),
        seed=np.asarray([7] * 4 + [42] * 4, np.int32),
        is_first=np.asarray([True, False, False, False] * 2),
        shield_intervention_count=np.zeros(count, np.int32),
        trajectory_feasibility_rejection_count=np.zeros(count, np.int32),
        trajectory_terminal_speed_projection_count=np.zeros(count, np.int32),
        reward_components=np.zeros((count, 4), np.float32),
        effective_reward_weights=np.ones((count, 4), np.float32),
        source_agent_condition=np.ones((count, 1024), np.float32),
    )

    dataset = load_roadside_sequences(replay_path, sequence_length=2)
    contract = dataset["host_memory_loading_contract"]

    assert "source_agent_condition" not in dataset["arrays"]
    assert "shield_intervention_count" in dataset["arrays"]
    assert contract["mode"] == "world_model_required_fields_only"
    assert contract["skipped_field_count"] == 1
    assert contract["loaded_array_bytes"] == sum(
        value.nbytes for value in dataset["arrays"].values()
    )
    batch = roadside_sequence_batch(dataset, split="train", batch_size=1)
    assert batch["target_value"].shape == (1, 2, 3)
    assert batch["action_vector"].shape == (1, 2, 2)
    assert batch["safety_event_mask"].shape == (1, 2)
