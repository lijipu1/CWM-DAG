from __future__ import annotations

from pathlib import Path

import numpy as np

from src.models.diffusion_jax import DiffusionTrainingBatch
from src.models.joint_trajectory_mean import (
    JAXJointTrajectoryMeanTrainer,
    JointTrajectoryMeanConfig,
    joint_constant_velocity_baseline,
)
from src.training.joint_trajectory_mean_training import (
    JointTrajectoryMeanTrainingConfig,
    _complete_counterfactual_pair_indices,
    _sample_counterfactual_only_pair_batch,
)


def _config() -> JointTrajectoryMeanConfig:
    return JointTrajectoryMeanConfig(
        condition_dimension=12,
        horizon=3,
        maximum_agents=2,
        trajectory_dimensions=4,
        agent_condition_dimension=4,
        hidden_dimensions=(32, 32),
        paired_effect_loss_weight=1.0,
        paired_direction_loss_weight=0.01,
    )


def _batch() -> DiffusionTrainingBatch:
    rng = np.random.default_rng(7)
    trajectory = rng.normal(size=(4, 3, 2, 4)).astype(np.float32)
    trajectory[1, :, 0, 0] += 0.1
    return DiffusionTrainingBatch(
        trajectory,
        rng.normal(size=(4, 12)).astype(np.float32),
        np.asarray([[1, 1], [1, 1], [1, 0], [1, 0]], np.float32),
        np.ones((4, 3, 2), np.float32),
        rng.normal(size=(4, 2, 4)).astype(np.float32),
        np.asarray([1, 0, 3, 2], np.int32),
    )


def test_joint_trajectory_mean_trains_and_predicts() -> None:
    trainer = JAXJointTrajectoryMeanTrainer(_config(), seed=7)
    batch = _batch()

    metrics = trainer.update(batch)
    prediction = trainer.predict(
        batch.condition, batch.agent_mask, batch.agent_condition
    )

    assert metrics["finite"] is True
    assert metrics["paired_effect_pair_count"] == 2
    assert 0.0 <= metrics["paired_direction_loss"] <= 2.0
    assert -1.0 <= metrics["paired_effect_alignment_cosine"] <= 1.0
    assert metrics["gradient_norm"] > 0.0
    assert prediction.shape == batch.trajectory.shape
    assert np.isfinite(prediction).all()


def test_joint_trajectory_mean_checkpoint_roundtrip(tmp_path: Path) -> None:
    trainer = JAXJointTrajectoryMeanTrainer(_config(), seed=8)
    batch = _batch()
    trainer.update(batch)
    trainer.save_checkpoint(tmp_path / "checkpoint", dataset_metadata={"seed": 7})

    restored = JAXJointTrajectoryMeanTrainer.restore(tmp_path / "checkpoint")

    assert restored.global_step == trainer.global_step
    np.testing.assert_array_equal(
        restored.predict(batch.condition, batch.agent_mask, batch.agent_condition),
        trainer.predict(batch.condition, batch.agent_mask, batch.agent_condition),
    )


def test_explicit_joint_plan_encoder_trains() -> None:
    config = JointTrajectoryMeanConfig(
        condition_dimension=16,
        horizon=3,
        maximum_agents=2,
        trajectory_dimensions=4,
        agent_condition_dimension=6,
        hidden_dimensions=(32, 32),
        explicit_plan_encoder=True,
        plan_condition_dimension=4,
        plan_hidden_dimension=8,
        agent_plan_condition_start=4,
        agent_plan_condition_dimension=2,
        agent_plan_hidden_dimension=8,
    )
    trainer = JAXJointTrajectoryMeanTrainer(config, seed=9)
    source = _batch()
    batch = DiffusionTrainingBatch(
        source.trajectory,
        np.pad(source.condition, ((0, 0), (0, 4))),
        source.agent_mask,
        source.trajectory_mask,
        np.pad(source.agent_condition, ((0, 0), (0, 0), (0, 2))),
        source.pair_index,
    )

    metrics = trainer.update(batch)

    assert metrics["finite"] is True
    assert metrics["gradient_norm"] > 0.0


def test_constant_velocity_baseline_uses_movement_heading_and_step() -> None:
    import jax.numpy as jnp

    condition = np.zeros((1, 2, 27), np.float32)
    condition[0, 0, 2] = 0.5
    condition[0, 0, 4] = 1.0  # E approach travels west.
    condition[0, 1, 2] = 0.25
    condition[0, 1, 13] = 1.0  # N approach travels south.
    config = JointTrajectoryMeanConfig(
        horizon=2,
        kinematic_residual_baseline=True,
        trajectory_step_seconds=0.4,
    )

    baseline = np.asarray(joint_constant_velocity_baseline(condition, config, jnp=jnp))

    np.testing.assert_allclose(baseline[0, :, 0, 0], (-0.04, -0.08), atol=1e-6)
    np.testing.assert_allclose(baseline[0, :, 1, 1], (-0.02, -0.04), atol=1e-6)
    np.testing.assert_allclose(baseline[0, :, 0, 2], 0.5)


def test_complete_counterfactual_validation_enumerates_every_pair() -> None:
    class Dataset:
        validation_indices = np.asarray([0, 1, 2, 3, 4], np.int64)
        seed = np.full(5, 42, np.int32)
        sample_origin = np.asarray([1, 1, 1, 1, 0], np.uint8)
        counterfactual_group_id = np.asarray(["a", "a", "a", "b", ""], dtype="U1")

    try:
        _complete_counterfactual_pair_indices(Dataset())
    except ValueError as error:
        assert "lack complete alternatives" in str(error)

    Dataset.counterfactual_group_id = np.asarray(["a", "a", "a", "b", "b"], dtype="U1")
    Dataset.sample_origin = np.ones(5, np.uint8)
    indices, group_count, pair_count = _complete_counterfactual_pair_indices(Dataset())
    assert group_count == 2
    assert pair_count == 4
    np.testing.assert_array_equal(indices, (0, 1, 0, 2, 1, 2, 3, 4))


def test_counterfactual_only_training_samples_distinct_complete_pairs() -> None:
    class Dataset:
        sample_origin = np.ones(8, np.uint8)
        counterfactual_group_id = np.asarray(
            ["a", "a", "b", "b", "c", "c", "d", "d"], dtype="U1"
        )

    selected = _sample_counterfactual_only_pair_batch(
        dataset=Dataset(),
        indices=np.arange(8, dtype=np.int64),
        batch_size=6,
        rng=np.random.default_rng(17),
    )

    assert selected.shape == (6,)
    groups = Dataset.counterfactual_group_id[selected].reshape(-1, 2)
    assert len(set(groups[:, 0])) == 3
    np.testing.assert_array_equal(groups[:, 0], groups[:, 1])


def test_joint_mean_training_accepts_development_validation_seed() -> None:
    assert JointTrajectoryMeanTrainingConfig(validation_seed=61).validation_seed == 61
    try:
        JointTrajectoryMeanTrainingConfig(validation_seed=100)
    except ValueError as error:
        assert "forbidden" in str(error)
    else:
        raise AssertionError("seed100 must remain forbidden")
