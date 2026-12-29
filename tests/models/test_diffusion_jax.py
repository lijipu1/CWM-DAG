from __future__ import annotations

import numpy as np

from src.models.diffusion_jax import (
    CHECKPOINT_SCHEMA,
    JOINT_TRAJECTORY_DENOISER,
    DiffusionTrainingBatch,
    JAXConditionalDiffusionTrainer,
    JAXDiffusionConfig,
    JAXNoisePredictor,
    denoiser_apply,
    sinusoidal_time_embedding,
)
from src.models.diffusion_wm import (
    ConditionalLatentDiffusion,
    DiffusionCondition,
    DiffusionConfig,
    collision_statistics,
)


def _config() -> JAXDiffusionConfig:
    return JAXDiffusionConfig(
        condition_dimension=12,
        horizon=3,
        maximum_agents=2,
        trajectory_dimensions=4,
        hidden_dimensions=(16, 16),
        time_embedding_dimension=8,
        diffusion_steps=4,
    )


def _batch() -> DiffusionTrainingBatch:
    rng = np.random.default_rng(7)
    return DiffusionTrainingBatch(
        rng.normal(size=(4, 3, 2, 4)).astype(np.float32),
        rng.normal(size=(4, 12)).astype(np.float32),
        np.asarray([[1, 1], [1, 0], [1, 1], [1, 0]], dtype=np.float32),
    )


def test_diffusion_update_is_finite_and_updates_parameters() -> None:
    trainer = JAXConditionalDiffusionTrainer(_config(), seed=3)
    before = [np.asarray(layer["weight"]).copy() for layer in trainer.params]
    metrics = trainer.update(_batch())
    assert metrics["finite"] is True
    assert np.isfinite(metrics["noise_prediction_loss"])
    assert metrics["gradient_norm"] > 0.0
    assert any(not np.array_equal(old, np.asarray(layer["weight"])) for old, layer in zip(before, trainer.params))


def test_diffusion_supports_temporal_agent_mask() -> None:
    batch = _batch()
    temporal = np.broadcast_to(batch.agent_mask[:, None, :], (4, 3, 2)).copy()
    temporal[:, -1, 1] = 0.0
    trainer = JAXConditionalDiffusionTrainer(_config(), seed=4)
    metrics = trainer.update(DiffusionTrainingBatch(batch.trajectory, batch.condition, batch.agent_mask, temporal))
    assert metrics["finite"] is True


def test_diffusion_requires_and_trains_with_per_agent_condition() -> None:
    config = JAXDiffusionConfig(
        condition_dimension=12,
        horizon=3,
        maximum_agents=2,
        trajectory_dimensions=4,
        agent_condition_dimension=4,
        hidden_dimensions=(16, 16),
        time_embedding_dimension=8,
        diffusion_steps=4,
    )
    base = _batch()
    agent_condition = np.zeros((4, 2, 4), np.float32)
    agent_condition[:, :, :2] = base.trajectory[:, 0, :, :2]
    trainer = JAXConditionalDiffusionTrainer(config, seed=15)

    metrics = trainer.update(
        DiffusionTrainingBatch(
            base.trajectory,
            base.condition,
            base.agent_mask,
            None,
            agent_condition,
        )
    )

    assert metrics["finite"] is True
    with np.testing.assert_raises_regex(ValueError, "agent_condition is required"):
        trainer.evaluate(base, seed=1)


def test_joint_trajectory_denoiser_trains_whole_agent_horizon() -> None:
    config = JAXDiffusionConfig(
        condition_dimension=12,
        horizon=3,
        maximum_agents=2,
        trajectory_dimensions=4,
        agent_condition_dimension=4,
        hidden_dimensions=(32, 32),
        time_embedding_dimension=8,
        diffusion_steps=4,
        denoiser_architecture=JOINT_TRAJECTORY_DENOISER,
    )
    base = _batch()
    batch = DiffusionTrainingBatch(
        base.trajectory,
        base.condition,
        base.agent_mask,
        None,
        np.zeros((4, 2, 4), np.float32),
    )
    trainer = JAXConditionalDiffusionTrainer(config, seed=16)

    first = trainer.update(batch)
    second = trainer.update(batch)

    assert first["finite"] is True
    assert second["finite"] is True
    assert first["gradient_norm"] > 0.0
    assert second["parameter_update_norm"] > 0.0
    assert trainer.params[-1]["weight"].shape[-1] == 3 * 4


def test_joint_paired_effect_objective_has_pairs_and_gradient() -> None:
    config = JAXDiffusionConfig(
        condition_dimension=12,
        horizon=3,
        maximum_agents=2,
        trajectory_dimensions=4,
        agent_condition_dimension=4,
        hidden_dimensions=(32, 32),
        time_embedding_dimension=8,
        diffusion_steps=4,
        denoiser_architecture=JOINT_TRAJECTORY_DENOISER,
        paired_effect_loss_weight=10.0,
        paired_effect_diffusion_step=3,
    )
    base = _batch()
    trajectory = np.asarray(base.trajectory).copy()
    trajectory[1, :, 0, 0] += 0.1
    batch = DiffusionTrainingBatch(
        trajectory,
        base.condition,
        base.agent_mask,
        None,
        np.zeros((4, 2, 4), np.float32),
        np.asarray([1, 0, 3, 2], np.int32),
    )
    trainer = JAXConditionalDiffusionTrainer(config, seed=18)

    metrics = trainer.update(batch)

    assert metrics["finite"] is True
    assert metrics["paired_effect_pair_count"] == 2
    assert metrics["paired_effect_loss"] > 0.0
    assert metrics["objective_loss"] > metrics["noise_prediction_loss"]
    assert metrics["gradient_norm"] > 0.0


def test_temporal_mask_is_not_used_as_denoiser_condition() -> None:
    batch = _batch()
    temporal = np.broadcast_to(batch.agent_mask[:, None, :], (4, 3, 2)).copy()
    temporal[:, -1, 1] = 0.0
    trainer = JAXConditionalDiffusionTrainer(_config(), seed=14)
    captured = {}

    def capture_update(params, optimizer_state, device_batch, _key):
        captured["agent_mask"] = np.asarray(device_batch.agent_mask)
        captured["trajectory_mask"] = np.asarray(device_batch.trajectory_mask)
        return params, optimizer_state, {
            "noise_prediction_loss": 1.0,
            "prediction_mean": 0.0,
            "prediction_std": 0.0,
            "noise_mean": 0.0,
            "noise_std": 1.0,
            "active_agent_ratio": 0.5,
            "finite": True,
            "gradient_norm": 1.0,
            "parameter_update_norm": 1.0,
        }

    trainer._update = capture_update
    trainer.update(
        DiffusionTrainingBatch(
            batch.trajectory,
            batch.condition,
            batch.agent_mask,
            temporal,
        )
    )

    np.testing.assert_array_equal(captured["agent_mask"], batch.agent_mask)
    np.testing.assert_array_equal(captured["trajectory_mask"], temporal)


def test_diffusion_checkpoint_restores_optimizer_rng_and_prediction(tmp_path) -> None:
    trainer = JAXConditionalDiffusionTrainer(_config(), seed=5)
    trainer.update(_batch())
    manifest = trainer.save_checkpoint(tmp_path / "checkpoint", dataset_metadata={"split": "train_7_13_21"})
    restored = JAXConditionalDiffusionTrainer.restore(tmp_path / "checkpoint")
    assert manifest["schema_version"] == CHECKPOINT_SCHEMA
    assert restored.global_step == trainer.global_step
    for original, loaded in zip(trainer.params, restored.params):
        np.testing.assert_array_equal(np.asarray(original["weight"]), np.asarray(loaded["weight"]))
        np.testing.assert_array_equal(np.asarray(original["bias"]), np.asarray(loaded["bias"]))
    assert restored.evaluate(_batch(), seed=11) == trainer.evaluate(_batch(), seed=11)


def test_jax_predictor_implements_numpy_sampler_contract(tmp_path) -> None:
    trainer = JAXConditionalDiffusionTrainer(_config(), seed=9)
    trainer.save_checkpoint(tmp_path / "checkpoint", dataset_metadata={"split": "train_7_13_21"})
    predictor = JAXNoisePredictor(tmp_path / "checkpoint")
    sampler = ConditionalLatentDiffusion(
        predictor,
        DiffusionConfig(
            horizon=3,
            samples=2,
            diffusion_steps=4,
            maximum_agents=2,
            trajectory_dimensions=4,
        ),
    )
    condition = DiffusionCondition(
        rssm_latent=np.zeros((8,), dtype=np.float32),
        phase_embedding=np.zeros((4,), dtype=np.float32),
        agent_mask=np.ones((2,), dtype=np.float32),
        collision_pairs=np.asarray([[0, 1]], dtype=np.int32),
        collision_radii=np.ones((2,), dtype=np.float32),
    )
    forecast = sampler.forecast(phase_id="phase_test", condition=condition, seed=13)
    assert forecast.trajectory_samples.shape == (2, 3, 2, 4)
    assert 0.0 <= forecast.collision_probability <= 1.0


def test_collision_probability_uses_any_horizon_calibration_semantics() -> None:
    trajectory = np.zeros((2, 2, 2, 4), np.float32)
    trajectory[0, 1, 1, 0] = 10.0
    trajectory[1, 0, 1, 0] = 10.0
    condition = DiffusionCondition(
        rssm_latent=np.zeros(1, np.float32),
        phase_embedding=np.zeros(1, np.float32),
        agent_mask=np.ones(2, np.float32),
        collision_pairs=np.asarray([[0, 1]], np.int32),
        collision_radii=np.asarray([0.1, 0.1], np.float32),
    )

    per_step, _density, any_horizon = collision_statistics(trajectory, condition)

    assert per_step.tolist() == [0.5, 0.5]
    assert any_horizon == 1.0


def test_jax_predictor_batches_independent_candidate_samples(tmp_path) -> None:
    trainer = JAXConditionalDiffusionTrainer(_config(), seed=10)
    trainer.save_checkpoint(tmp_path / "checkpoint", dataset_metadata={"split": "train"})
    predictor = JAXNoisePredictor(tmp_path / "checkpoint")
    rng = np.random.default_rng(11)
    initial = rng.normal(size=(2, 2, 3, 2, 4)).astype(np.float32)
    noises = rng.normal(size=(4, 2, 2, 3, 2, 4)).astype(np.float32)
    conditions = rng.normal(size=(2, 12)).astype(np.float32)
    masks = np.ones((2, 2), np.float32)

    batched = predictor.sample_trajectory_batch(initial, noises, conditions, masks)

    assert batched.shape == initial.shape
    assert np.isfinite(batched).all()


def test_factorized_denoiser_matches_original_broadcast_algebra() -> None:
    trainer = JAXConditionalDiffusionTrainer(_config(), seed=12)
    jnp = trainer.jnp
    batch = _batch()
    noisy = jnp.asarray(batch.trajectory)
    condition = jnp.asarray(batch.condition)
    mask = jnp.asarray(batch.agent_mask)
    steps = jnp.asarray([0, 1, 2, 3])
    expected = _legacy_denoiser(
        trainer.params, noisy, steps, condition, mask, trainer.config, jnp
    )

    actual = denoiser_apply(
        trainer.params,
        noisy,
        steps,
        condition,
        mask,
        trainer.config,
        jnp=jnp,
    )

    np.testing.assert_allclose(np.asarray(actual), np.asarray(expected), atol=2e-6)


def _legacy_denoiser(params, noisy, steps, condition, mask, config, jnp):
    batch, horizon, agents, _dimensions = noisy.shape
    valid = jnp.broadcast_to(mask[:, None, :], (batch, horizon, agents))[..., None]
    denominator = jnp.maximum(valid.sum(axis=(1, 2)), 1.0)
    pooled = (noisy * valid).sum(axis=(1, 2)) / denominator
    pooled = jnp.broadcast_to(pooled[:, None, None, :], noisy.shape)
    condition_grid = jnp.broadcast_to(
        condition[:, None, None, :],
        (batch, horizon, agents, config.condition_dimension),
    )
    time = sinusoidal_time_embedding(
        steps, config.time_embedding_dimension, config.diffusion_steps, jnp
    )
    time_grid = jnp.broadcast_to(
        time[:, None, None, :],
        (batch, horizon, agents, config.time_embedding_dimension),
    )
    horizon_coord = jnp.broadcast_to(
        jnp.linspace(-1.0, 1.0, horizon)[None, :, None, None],
        (batch, horizon, agents, 1),
    )
    agent_coord = jnp.broadcast_to(
        jnp.linspace(-1.0, 1.0, agents)[None, None, :, None],
        (batch, horizon, agents, 1),
    )
    hidden = jnp.concatenate(
        [noisy, pooled, condition_grid, time_grid, horizon_coord, agent_coord], axis=-1
    )
    for index, layer in enumerate(params):
        hidden = hidden @ layer["weight"] + layer["bias"]
        if index < len(params) - 1:
            hidden = hidden * jnp.reciprocal(1.0 + jnp.exp(-hidden))
    return hidden * valid
