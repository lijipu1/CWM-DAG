from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import pickle
from pathlib import Path
from typing import Any, Mapping, NamedTuple

import numpy as np


CHECKPOINT_SCHEMA = "roadside_conditional_diffusion_jax_v1"
FACTORIZED_DENOISER = "factorized_cell_v1"
JOINT_TRAJECTORY_DENOISER = "joint_agent_trajectory_mlp_v2"


@dataclass(frozen=True)
class JAXDiffusionConfig:
    condition_dimension: int = 1600
    horizon: int = 25
    maximum_agents: int = 32
    trajectory_dimensions: int = 4
    agent_condition_dimension: int = 0
    trajectory_position_semantics: str = "absolute_normalized_junction"
    hidden_dimensions: tuple[int, ...] = (256, 256, 256)
    time_embedding_dimension: int = 32
    diffusion_steps: int = 20
    beta_start: float = 1.0e-4
    beta_end: float = 2.0e-2
    learning_rate: float = 1.0e-4
    gradient_clip: float = 100.0
    denoiser_architecture: str = FACTORIZED_DENOISER
    paired_effect_loss_weight: float = 0.0
    paired_effect_diffusion_step: int = 0

    def __post_init__(self) -> None:
        integer_values = (
            self.condition_dimension,
            self.horizon,
            self.maximum_agents,
            self.trajectory_dimensions,
            self.time_embedding_dimension,
            self.diffusion_steps,
        )
        if min(integer_values) <= 0 or not self.hidden_dimensions or min(self.hidden_dimensions) <= 0:
            raise ValueError("Diffusion model dimensions must be positive.")
        if self.agent_condition_dimension < 0:
            raise ValueError("agent_condition_dimension must be non-negative.")
        if self.trajectory_position_semantics not in {
            "absolute_normalized_junction",
            "relative_to_current_agent_state",
            "residual_to_plan_conditioned_mean",
            "standardized_residual_to_plan_conditioned_mean",
        }:
            raise ValueError("Unsupported trajectory_position_semantics.")
        if self.time_embedding_dimension % 2:
            raise ValueError("time_embedding_dimension must be even.")
        if not 0.0 < self.beta_start <= self.beta_end < 1.0:
            raise ValueError("Invalid beta schedule.")
        if self.learning_rate <= 0.0 or self.gradient_clip <= 0.0:
            raise ValueError("Optimizer values must be positive.")
        if self.paired_effect_loss_weight < 0.0:
            raise ValueError("paired_effect_loss_weight must be non-negative.")
        if not 0 <= self.paired_effect_diffusion_step < self.diffusion_steps:
            raise ValueError("paired_effect_diffusion_step is outside the schedule.")
        if self.denoiser_architecture not in {
            FACTORIZED_DENOISER,
            JOINT_TRAJECTORY_DENOISER,
        }:
            raise ValueError("Unsupported Diffusion denoiser architecture.")


class DiffusionTrainingBatch(NamedTuple):
    trajectory: Any
    condition: Any
    agent_mask: Any
    trajectory_mask: Any = None
    agent_condition: Any = None
    pair_index: Any = None


def init_denoiser_params(key: Any, config: JAXDiffusionConfig, *, jax: Any, jnp: Any) -> list[dict[str, Any]]:
    if config.denoiser_architecture == JOINT_TRAJECTORY_DENOISER:
        trajectory_dimension = config.horizon * config.trajectory_dimensions
        input_dimension = (
            2 * trajectory_dimension
            + config.condition_dimension
            + 2 * config.agent_condition_dimension
            + config.time_embedding_dimension
            + 2
        )
        output_dimension = trajectory_dimension
    else:
        input_dimension = (
            2 * config.trajectory_dimensions
            + config.condition_dimension
            + config.agent_condition_dimension
            + config.time_embedding_dimension
            + 2
        )
        output_dimension = config.trajectory_dimensions
    sizes = (input_dimension, *config.hidden_dimensions, output_dimension)
    keys = jax.random.split(key, len(sizes) - 1)
    params: list[dict[str, Any]] = []
    for index, (layer_key, input_size, output_size) in enumerate(zip(keys, sizes[:-1], sizes[1:])):
        scale = 0.0 if index == len(sizes) - 2 else np.sqrt(2.0 / input_size)
        params.append(
            {
                "weight": jax.random.normal(layer_key, (input_size, output_size), dtype=jnp.float32) * scale,
                "bias": jnp.zeros((output_size,), dtype=jnp.float32),
            }
        )
    return params


def denoiser_apply(
    params: list[dict[str, Any]],
    noisy_trajectory: Any,
    diffusion_step: Any,
    condition: Any,
    agent_mask: Any,
    config: JAXDiffusionConfig,
    *,
    jnp: Any,
    agent_condition: Any = None,
) -> Any:
    _validate_shapes(noisy_trajectory, condition, agent_mask, config)
    agent_condition = _validated_agent_condition(
        noisy_trajectory, agent_condition, config, jnp
    )
    if config.denoiser_architecture == JOINT_TRAJECTORY_DENOISER:
        return _joint_trajectory_denoiser_apply(
            params,
            noisy_trajectory,
            diffusion_step,
            condition,
            agent_mask,
            agent_condition,
            config,
            jnp=jnp,
        )
    batch, horizon, agents, _dimensions = noisy_trajectory.shape
    valid = _temporal_agent_mask(agent_mask, horizon, jnp).astype(noisy_trajectory.dtype)[..., None]
    denominator = jnp.maximum(valid.sum(axis=(1, 2)), 1.0)
    pooled = (noisy_trajectory * valid).sum(axis=(1, 2)) / denominator
    time_embedding = sinusoidal_time_embedding(diffusion_step, config.time_embedding_dimension, config.diffusion_steps, jnp)
    horizon_coordinate = jnp.linspace(-1.0, 1.0, horizon, dtype=noisy_trajectory.dtype)
    agent_coordinate = jnp.linspace(-1.0, 1.0, agents, dtype=noisy_trajectory.dtype)

    # Project broadcast-constant feature groups before expansion. This is
    # algebraically the same first affine layer as concatenating a 1600-D
    # condition into every horizon-agent cell, without materializing that grid.
    first = params[0]
    offset = 0
    noisy_weight = first["weight"][offset : offset + config.trajectory_dimensions]
    offset += config.trajectory_dimensions
    pooled_weight = first["weight"][offset : offset + config.trajectory_dimensions]
    offset += config.trajectory_dimensions
    condition_weight = first["weight"][offset : offset + config.condition_dimension]
    offset += config.condition_dimension
    agent_condition_weight = first["weight"][
        offset : offset + config.agent_condition_dimension
    ]
    offset += config.agent_condition_dimension
    time_weight = first["weight"][offset : offset + config.time_embedding_dimension]
    offset += config.time_embedding_dimension
    horizon_weight = first["weight"][offset : offset + 1]
    agent_weight = first["weight"][offset + 1 : offset + 2]
    hidden = noisy_trajectory @ noisy_weight
    hidden += (pooled @ pooled_weight)[:, None, None, :]
    hidden += (condition @ condition_weight)[:, None, None, :]
    if config.agent_condition_dimension:
        hidden += (agent_condition @ agent_condition_weight)[:, None, :, :]
    hidden += (time_embedding @ time_weight)[:, None, None, :]
    hidden += horizon_coordinate[None, :, None, None] * horizon_weight[0]
    hidden += agent_coordinate[None, None, :, None] * agent_weight[0]
    hidden += first["bias"]
    hidden = hidden * jnp.reciprocal(1.0 + jnp.exp(-hidden))
    for index, layer in enumerate(params[1:], start=1):
        hidden = hidden @ layer["weight"] + layer["bias"]
        if index < len(params) - 1:
            hidden = hidden * jnp.reciprocal(1.0 + jnp.exp(-hidden))
    return hidden * valid


def _joint_trajectory_denoiser_apply(
    params: list[dict[str, Any]],
    noisy_trajectory: Any,
    diffusion_step: Any,
    condition: Any,
    agent_mask: Any,
    agent_condition: Any,
    config: JAXDiffusionConfig,
    *,
    jnp: Any,
) -> Any:
    """Predict one coherent horizon per agent with pooled scene coupling."""

    batch, horizon, agents, dimensions = noisy_trajectory.shape
    source_mask = (
        agent_mask.max(axis=1) if agent_mask.ndim == 3 else agent_mask
    ).astype(noisy_trajectory.dtype)
    valid = source_mask[:, None, :, None]
    trajectory_dimension = horizon * dimensions
    per_agent = noisy_trajectory.transpose((0, 2, 1, 3)).reshape(
        (batch, agents, trajectory_dimension)
    )
    denominator = jnp.maximum(source_mask.sum(axis=1, keepdims=True), 1.0)
    pooled_trajectory = (
        (per_agent * source_mask[..., None]).sum(axis=1) / denominator
    )
    pooled_agent_condition = (
        (agent_condition * source_mask[..., None]).sum(axis=1) / denominator
    )
    time_embedding = sinusoidal_time_embedding(
        diffusion_step,
        config.time_embedding_dimension,
        config.diffusion_steps,
        jnp,
    )
    agent_coordinate = jnp.linspace(
        -1.0, 1.0, agents, dtype=noisy_trajectory.dtype
    )

    first = params[0]
    offset = 0
    per_agent_weight = first["weight"][
        offset : offset + trajectory_dimension
    ]
    offset += trajectory_dimension
    pooled_trajectory_weight = first["weight"][
        offset : offset + trajectory_dimension
    ]
    offset += trajectory_dimension
    condition_weight = first["weight"][
        offset : offset + config.condition_dimension
    ]
    offset += config.condition_dimension
    agent_condition_weight = first["weight"][
        offset : offset + config.agent_condition_dimension
    ]
    offset += config.agent_condition_dimension
    pooled_agent_condition_weight = first["weight"][
        offset : offset + config.agent_condition_dimension
    ]
    offset += config.agent_condition_dimension
    time_weight = first["weight"][
        offset : offset + config.time_embedding_dimension
    ]
    offset += config.time_embedding_dimension
    agent_coordinate_weight = first["weight"][offset : offset + 1]
    active_weight = first["weight"][offset + 1 : offset + 2]

    hidden = per_agent @ per_agent_weight
    hidden += (pooled_trajectory @ pooled_trajectory_weight)[:, None, :]
    hidden += (condition @ condition_weight)[:, None, :]
    if config.agent_condition_dimension:
        hidden += agent_condition @ agent_condition_weight
        hidden += (
            pooled_agent_condition @ pooled_agent_condition_weight
        )[:, None, :]
    hidden += (time_embedding @ time_weight)[:, None, :]
    hidden += agent_coordinate[None, :, None] * agent_coordinate_weight[0]
    hidden += source_mask[..., None] * active_weight[0]
    hidden += first["bias"]
    hidden = hidden * jnp.reciprocal(1.0 + jnp.exp(-hidden))
    for index, layer in enumerate(params[1:], start=1):
        hidden = hidden @ layer["weight"] + layer["bias"]
        if index < len(params) - 1:
            hidden = hidden * jnp.reciprocal(1.0 + jnp.exp(-hidden))
    output = hidden.reshape((batch, agents, horizon, dimensions)).transpose(
        (0, 2, 1, 3)
    )
    return output * valid


def diffusion_loss(
    params: list[dict[str, Any]],
    batch: DiffusionTrainingBatch,
    key: Any,
    config: JAXDiffusionConfig,
    *,
    jax: Any,
    jnp: Any,
) -> tuple[Any, dict[str, Any]]:
    trajectory = jnp.asarray(batch.trajectory, dtype=jnp.float32)
    condition = jnp.asarray(batch.condition, dtype=jnp.float32)
    agent_mask = jnp.asarray(batch.agent_mask, dtype=jnp.float32)
    _validate_shapes(trajectory, condition, agent_mask, config)
    trajectory_mask = (
        agent_mask
        if batch.trajectory_mask is None
        else jnp.asarray(batch.trajectory_mask, dtype=jnp.float32)
    )
    _validate_trajectory_mask(trajectory, trajectory_mask, config)
    step_key, noise_key, pair_noise_key = jax.random.split(key, 3)
    steps = jax.random.randint(step_key, (trajectory.shape[0],), 0, config.diffusion_steps)
    noise = jax.random.normal(noise_key, trajectory.shape, dtype=trajectory.dtype)
    alpha_bars = _alpha_bars(config, jnp)
    alpha_bar = alpha_bars[steps].reshape((-1, 1, 1, 1))
    noisy = jnp.sqrt(alpha_bar) * trajectory + jnp.sqrt(1.0 - alpha_bar) * noise
    prediction = denoiser_apply(
        params,
        noisy,
        steps,
        condition,
        agent_mask,
        config,
        jnp=jnp,
        agent_condition=batch.agent_condition,
    )
    # The denoiser may only condition on agents visible now. Future presence is
    # unavailable online and is used solely to exclude padded targets from loss.
    valid = _temporal_agent_mask(
        trajectory_mask, config.horizon, jnp
    ).astype(jnp.float32)[..., None]
    squared_error = jnp.square(prediction - noise) * valid
    denominator = jnp.maximum(valid.sum() * config.trajectory_dimensions, 1.0)
    noise_loss = squared_error.sum() / denominator
    pair_loss = jnp.asarray(0.0, dtype=trajectory.dtype)
    pair_count = jnp.asarray(0, dtype=jnp.int32)
    if config.paired_effect_loss_weight > 0.0:
        if batch.pair_index is None:
            raise ValueError(
                "Paired Joint Diffusion loss requires counterfactual pair indices."
            )
        pair_index = jnp.asarray(batch.pair_index, dtype=jnp.int32)
        if pair_index.shape != (trajectory.shape[0],):
            raise ValueError("Diffusion pair_index shape differs from batch size.")
        row_index = jnp.arange(trajectory.shape[0], dtype=jnp.int32)
        safe_partner = jnp.maximum(pair_index, 0)
        pair_owner = (pair_index > row_index).astype(trajectory.dtype)
        pair_count = pair_owner.astype(jnp.int32).sum()
        base_pair_noise = jax.random.normal(
            pair_noise_key, trajectory.shape, dtype=trajectory.dtype
        )
        shared_pair_noise = (
            base_pair_noise + base_pair_noise[safe_partner]
        ) / jnp.sqrt(2.0)
        shared_clean = 0.5 * (trajectory + trajectory[safe_partner])
        pair_alpha_bar = alpha_bars[config.paired_effect_diffusion_step]
        shared_noisy = (
            jnp.sqrt(pair_alpha_bar) * shared_clean
            + jnp.sqrt(1.0 - pair_alpha_bar) * shared_pair_noise
        )
        pair_prediction = denoiser_apply(
            params,
            shared_noisy,
            jnp.full(
                (trajectory.shape[0],),
                config.paired_effect_diffusion_step,
                dtype=jnp.int32,
            ),
            condition,
            agent_mask,
            config,
            jnp=jnp,
            agent_condition=batch.agent_condition,
        )
        predicted_clean = (
            shared_noisy
            - jnp.sqrt(1.0 - pair_alpha_bar) * pair_prediction
        ) / jnp.sqrt(pair_alpha_bar)
        predicted_effect = predicted_clean - predicted_clean[safe_partner]
        target_effect = trajectory - trajectory[safe_partner]
        common_valid = (
            valid
            * valid[safe_partner]
            * pair_owner[:, None, None, None]
        )
        dimension_weight = jnp.asarray(
            (1.0, 1.0, 0.25, 0.10), dtype=trajectory.dtype
        ).reshape((1, 1, 1, 4))
        pair_squared_error = (
            jnp.square(predicted_effect - target_effect)
            * common_valid
            * dimension_weight
        )
        pair_denominator = jnp.maximum(
            common_valid.sum() * dimension_weight.sum(), 1.0
        )
        pair_loss = pair_squared_error.sum() / pair_denominator
    loss = noise_loss + config.paired_effect_loss_weight * pair_loss
    metrics = {
        "noise_prediction_loss": noise_loss,
        "paired_effect_loss": pair_loss,
        "paired_effect_pair_count": pair_count,
        "objective_loss": loss,
        "prediction_mean": prediction.mean(),
        "prediction_std": prediction.std(),
        "noise_mean": noise.mean(),
        "noise_std": noise.std(),
        "active_agent_ratio": valid.mean(),
        "finite": jnp.isfinite(loss) & jnp.all(jnp.isfinite(prediction)),
    }
    return loss, metrics


class JAXConditionalDiffusionTrainer:
    def __init__(self, config: JAXDiffusionConfig, *, seed: int = 0) -> None:
        import jax
        import jax.numpy as jnp
        import optax

        self.jax = jax
        self.jnp = jnp
        self.optax = optax
        self.config = config
        self.rng = jax.random.PRNGKey(seed)
        self.rng, init_key = jax.random.split(self.rng)
        self.params = init_denoiser_params(init_key, config, jax=jax, jnp=jnp)
        self.optimizer = optax.chain(
            optax.clip_by_global_norm(config.gradient_clip),
            optax.adam(config.learning_rate),
        )
        self.optimizer_state = self.optimizer.init(self.params)
        self.global_step = 0
        self._update = jax.jit(self._build_update())

    def _build_update(self):
        jax, jnp, optax = self.jax, self.jnp, self.optax
        config, optimizer = self.config, self.optimizer

        def update(params: Any, optimizer_state: Any, batch: DiffusionTrainingBatch, key: Any):
            (loss, metrics), gradients = jax.value_and_grad(diffusion_loss, has_aux=True)(
                params, batch, key, config, jax=jax, jnp=jnp
            )
            updates, optimizer_state = optimizer.update(gradients, optimizer_state, params)
            params = optax.apply_updates(params, updates)
            metrics = {
                **metrics,
                "gradient_norm": optax.tree.norm(gradients),
                "parameter_update_norm": optax.tree.norm(updates),
            }
            return params, optimizer_state, metrics

        return update

    def update(self, batch: DiffusionTrainingBatch) -> Mapping[str, float | bool]:
        self.rng, update_key = self.jax.random.split(self.rng)
        temporal_mask = batch.trajectory_mask if batch.trajectory_mask is not None else batch.agent_mask
        device_batch = DiffusionTrainingBatch(
            self.jnp.asarray(batch.trajectory, dtype=self.jnp.float32),
            self.jnp.asarray(batch.condition, dtype=self.jnp.float32),
            self.jnp.asarray(batch.agent_mask, dtype=self.jnp.float32),
            self.jnp.asarray(temporal_mask, dtype=self.jnp.float32),
            (
                None
                if batch.agent_condition is None
                else self.jnp.asarray(batch.agent_condition, dtype=self.jnp.float32)
            ),
            (
                None
                if batch.pair_index is None
                else self.jnp.asarray(batch.pair_index, dtype=self.jnp.int32)
            ),
        )
        self.params, self.optimizer_state, metrics = self._update(
            self.params, self.optimizer_state, device_batch, update_key
        )
        self.global_step += 1
        return {key: _host_scalar(value) for key, value in metrics.items()}

    def evaluate(self, batch: DiffusionTrainingBatch, *, seed: int = 0) -> Mapping[str, float | bool]:
        temporal_mask = batch.trajectory_mask if batch.trajectory_mask is not None else batch.agent_mask
        loss, metrics = diffusion_loss(
            self.params,
            DiffusionTrainingBatch(
                self.jnp.asarray(batch.trajectory, dtype=self.jnp.float32),
                self.jnp.asarray(batch.condition, dtype=self.jnp.float32),
                self.jnp.asarray(batch.agent_mask, dtype=self.jnp.float32),
                self.jnp.asarray(temporal_mask, dtype=self.jnp.float32),
                (
                    None
                    if batch.agent_condition is None
                    else self.jnp.asarray(
                        batch.agent_condition, dtype=self.jnp.float32
                    )
                ),
                (
                    None
                    if batch.pair_index is None
                    else self.jnp.asarray(batch.pair_index, dtype=self.jnp.int32)
                ),
            ),
            self.jax.random.PRNGKey(seed),
            self.config,
            jax=self.jax,
            jnp=self.jnp,
        )
        return {
            **{key: _host_scalar(value) for key, value in metrics.items()},
            "objective_loss": float(loss),
        }

    def save_checkpoint(self, directory: Path, *, dataset_metadata: Mapping[str, Any]) -> Mapping[str, Any]:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": CHECKPOINT_SCHEMA,
            "config": asdict(self.config),
            "params": self.jax.device_get(self.params),
            "optimizer_state": self.jax.device_get(self.optimizer_state),
            "rng": self.jax.device_get(self.rng),
            "global_step": self.global_step,
            "dataset_metadata": dict(dataset_metadata),
        }
        checkpoint = directory / "checkpoint.pkl"
        with checkpoint.open("wb") as handle:
            pickle.dump(payload, handle)
        manifest = {
            "schema_version": CHECKPOINT_SCHEMA,
            "global_step": self.global_step,
            "config": asdict(self.config),
            "dataset_metadata": dict(dataset_metadata),
            "checkpoint_sha256": _sha256(checkpoint),
            "contains_optimizer_state": True,
            "contains_rng": True,
            "approved_for_control": False,
        }
        (directory / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
        return manifest

    @classmethod
    def restore(cls, directory: Path) -> "JAXConditionalDiffusionTrainer":
        directory = Path(directory)
        with (directory / "checkpoint.pkl").open("rb") as handle:
            payload = pickle.load(handle)
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        if payload.get("schema_version") != CHECKPOINT_SCHEMA or manifest.get("schema_version") != CHECKPOINT_SCHEMA:
            raise ValueError("Unsupported Diffusion checkpoint schema.")
        if _sha256(directory / "checkpoint.pkl") != manifest.get("checkpoint_sha256"):
            raise ValueError("Diffusion checkpoint hash mismatch.")
        config_data = dict(payload["config"])
        config_data["hidden_dimensions"] = tuple(config_data["hidden_dimensions"])
        trainer = cls(JAXDiffusionConfig(**config_data))
        trainer.params = trainer.jax.tree.map(trainer.jnp.asarray, payload["params"])
        trainer.optimizer_state = trainer.jax.tree.map(trainer.jnp.asarray, payload["optimizer_state"])
        trainer.rng = trainer.jnp.asarray(payload["rng"])
        trainer.global_step = int(payload["global_step"])
        return trainer


class JAXNoisePredictor:
    def __init__(self, checkpoint_dir: Path) -> None:
        self.trainer = JAXConditionalDiffusionTrainer.restore(checkpoint_dir)
        config = self.trainer.config
        self.checkpoint_id = _sha256(Path(checkpoint_dir) / "checkpoint.pkl")
        self.agent_condition_dimension = config.agent_condition_dimension
        manifest = json.loads((Path(checkpoint_dir) / "manifest.json").read_text(encoding="utf-8"))
        self.control_approved = bool(manifest.get("approved_for_control", False))

        def apply(
            noisy: Any,
            step: Any,
            condition_vector: Any,
            agent_mask: Any,
            agent_condition: Any,
        ) -> Any:
            return denoiser_apply(
                self.trainer.params,
                noisy,
                step,
                condition_vector,
                agent_mask,
                self.trainer.config,
                jnp=self.trainer.jnp,
                agent_condition=agent_condition,
            )

        self._apply = self.trainer.jax.jit(apply)

        betas = self.trainer.jnp.linspace(
            config.beta_start, config.beta_end, config.diffusion_steps, dtype=self.trainer.jnp.float32
        )
        alphas = 1.0 - betas
        alpha_bars = self.trainer.jnp.cumprod(alphas)
        previous_alpha_bars = self.trainer.jnp.concatenate(
            [self.trainer.jnp.ones((1,), alpha_bars.dtype), alpha_bars[:-1]]
        )
        posterior_variances = betas * (
            (1.0 - previous_alpha_bars) / (1.0 - alpha_bars)
        )

        def sample(
            initial: Any,
            noises: Any,
            condition_vector: Any,
            agent_mask: Any,
            agent_condition: Any,
        ) -> Any:
            trajectory = initial
            samples = initial.shape[0]
            for step in range(config.diffusion_steps - 1, -1, -1):
                predicted = denoiser_apply(
                    self.trainer.params,
                    trajectory,
                    self.trainer.jnp.full((samples,), step, dtype=self.trainer.jnp.int32),
                    condition_vector,
                    agent_mask,
                    config,
                    jnp=self.trainer.jnp,
                    agent_condition=agent_condition,
                )
                alpha = alphas[step]
                alpha_bar = alpha_bars[step]
                mean = (
                    trajectory
                    - ((1.0 - alpha) / self.trainer.jnp.sqrt(1.0 - alpha_bar)) * predicted
                ) / self.trainer.jnp.sqrt(alpha)
                trajectory = (
                    mean
                    + self.trainer.jnp.sqrt(posterior_variances[step])
                    * noises[step]
                )
            return trajectory

        self._sample = self.trainer.jax.jit(sample)

    def predict_noise(self, noisy_trajectory: np.ndarray, diffusion_step: int, condition: Any) -> np.ndarray:
        config = self.trainer.config
        noisy = np.asarray(noisy_trajectory, dtype=np.float32)
        samples = noisy.shape[0]
        condition_vector = np.concatenate(
            [np.asarray(condition.rssm_latent).reshape(-1), np.asarray(condition.phase_embedding).reshape(-1)]
        ).astype(np.float32)
        if condition_vector.shape != (config.condition_dimension,):
            raise ValueError("Diffusion condition dimension does not match checkpoint metadata.")
        output = self._apply(
            self.trainer.jnp.asarray(noisy),
            self.trainer.jnp.full((samples,), diffusion_step, dtype=self.trainer.jnp.int32),
            self.trainer.jnp.broadcast_to(self.trainer.jnp.asarray(condition_vector), (samples, config.condition_dimension)),
            self.trainer.jnp.broadcast_to(self.trainer.jnp.asarray(condition.agent_mask), (samples, config.maximum_agents)),
            self.trainer.jnp.broadcast_to(
                self.trainer.jnp.asarray(
                    _condition_agent_state(condition, config),
                    dtype=self.trainer.jnp.float32,
                ),
                (samples, config.maximum_agents, config.agent_condition_dimension),
            ),
        )
        return np.asarray(self.trainer.jax.device_get(output), dtype=np.float32)

    def sample_trajectories(
        self,
        initial: np.ndarray,
        noises: np.ndarray,
        condition: Any,
    ) -> np.ndarray:
        config = self.trainer.config
        initial = np.asarray(initial, np.float32)
        samples = initial.shape[0]
        condition_vector = np.concatenate(
            [
                np.asarray(condition.rssm_latent).reshape(-1),
                np.asarray(condition.phase_embedding).reshape(-1),
            ]
        ).astype(np.float32)
        if condition_vector.shape != (config.condition_dimension,):
            raise ValueError("Diffusion condition dimension does not match checkpoint metadata.")
        condition_batch = self.trainer.jnp.broadcast_to(
            self.trainer.jnp.asarray(condition_vector), (samples, config.condition_dimension)
        )
        mask_batch = self.trainer.jnp.broadcast_to(
            self.trainer.jnp.asarray(condition.agent_mask), (samples, config.maximum_agents)
        )
        agent_condition_batch = self.trainer.jnp.broadcast_to(
            self.trainer.jnp.asarray(
                _condition_agent_state(condition, config),
                dtype=self.trainer.jnp.float32,
            ),
            (samples, config.maximum_agents, config.agent_condition_dimension),
        )
        output = self._sample(
            self.trainer.jnp.asarray(initial),
            self.trainer.jnp.asarray(noises),
            condition_batch,
            mask_batch,
            agent_condition_batch,
        )
        return np.asarray(self.trainer.jax.device_get(output), np.float32)

    def sample_trajectory_batch(
        self,
        initial: np.ndarray,
        noises: np.ndarray,
        condition_vectors: np.ndarray,
        agent_masks: np.ndarray,
        agent_conditions: np.ndarray | None = None,
    ) -> np.ndarray:
        """Sample several candidate conditions in one device invocation."""

        config = self.trainer.config
        initial = np.asarray(initial, np.float32)
        noises = np.asarray(noises, np.float32)
        conditions = np.asarray(condition_vectors, np.float32)
        masks = np.asarray(agent_masks, np.float32)
        if agent_conditions is None:
            agent_conditions = np.zeros(
                (
                    len(conditions),
                    config.maximum_agents,
                    config.agent_condition_dimension,
                ),
                np.float32,
            )
        per_agent = np.asarray(agent_conditions, np.float32)
        if initial.ndim != 5 or tuple(initial.shape[2:]) != (
            config.horizon,
            config.maximum_agents,
            config.trajectory_dimensions,
        ):
            raise ValueError("Batched Diffusion initial tensor has invalid shape.")
        candidates, samples = initial.shape[:2]
        expected_noise = (config.diffusion_steps, *initial.shape)
        if noises.shape != expected_noise:
            raise ValueError("Batched Diffusion noise tensor has invalid shape.")
        if conditions.shape != (candidates, config.condition_dimension):
            raise ValueError("Batched Diffusion condition tensor has invalid shape.")
        if masks.shape != (candidates, config.maximum_agents):
            raise ValueError("Batched Diffusion mask tensor has invalid shape.")
        if per_agent.shape != (
            candidates,
            config.maximum_agents,
            config.agent_condition_dimension,
        ):
            raise ValueError("Batched Diffusion agent-condition tensor has invalid shape.")
        flat_initial = initial.reshape(
            candidates * samples,
            config.horizon,
            config.maximum_agents,
            config.trajectory_dimensions,
        )
        flat_noises = noises.reshape(
            config.diffusion_steps,
            candidates * samples,
            config.horizon,
            config.maximum_agents,
            config.trajectory_dimensions,
        )
        condition_batch = np.repeat(conditions, samples, axis=0)
        mask_batch = np.repeat(masks, samples, axis=0)
        agent_condition_batch = np.repeat(per_agent, samples, axis=0)
        output = self._sample(
            self.trainer.jnp.asarray(flat_initial),
            self.trainer.jnp.asarray(flat_noises),
            self.trainer.jnp.asarray(condition_batch),
            self.trainer.jnp.asarray(mask_batch),
            self.trainer.jnp.asarray(agent_condition_batch),
        )
        return np.asarray(self.trainer.jax.device_get(output), np.float32).reshape(
            initial.shape
        )


def sinusoidal_time_embedding(steps: Any, dimension: int, diffusion_steps: int, jnp: Any) -> Any:
    steps = jnp.asarray(steps, dtype=jnp.float32) / max(diffusion_steps - 1, 1)
    frequencies = jnp.exp(jnp.linspace(0.0, -9.0, dimension // 2, dtype=jnp.float32))
    angles = steps[:, None] * frequencies[None, :] * (2.0 * jnp.pi)
    return jnp.concatenate([jnp.sin(angles), jnp.cos(angles)], axis=-1)


def _alpha_bars(config: JAXDiffusionConfig, jnp: Any) -> Any:
    betas = jnp.linspace(config.beta_start, config.beta_end, config.diffusion_steps, dtype=jnp.float32)
    return jnp.cumprod(1.0 - betas)


def _validate_shapes(trajectory: Any, condition: Any, agent_mask: Any, config: JAXDiffusionConfig) -> None:
    expected = (config.horizon, config.maximum_agents, config.trajectory_dimensions)
    if trajectory.ndim != 4 or tuple(trajectory.shape[1:]) != expected:
        raise ValueError(f"trajectory must have shape [batch, {expected}], got {trajectory.shape}")
    if condition.shape != (trajectory.shape[0], config.condition_dimension):
        raise ValueError("condition shape does not match batch and condition_dimension.")
    allowed_masks = {
        (trajectory.shape[0], config.maximum_agents),
        (trajectory.shape[0], config.horizon, config.maximum_agents),
    }
    if tuple(agent_mask.shape) not in allowed_masks:
        raise ValueError("agent_mask must be [batch, agent] or [batch, horizon, agent].")


def _validate_trajectory_mask(
    trajectory: Any, trajectory_mask: Any, config: JAXDiffusionConfig
) -> None:
    allowed_masks = {
        (trajectory.shape[0], config.maximum_agents),
        (trajectory.shape[0], config.horizon, config.maximum_agents),
    }
    if tuple(trajectory_mask.shape) not in allowed_masks:
        raise ValueError(
            "trajectory_mask must be [batch, agent] or [batch, horizon, agent]."
        )


def _validated_agent_condition(
    trajectory: Any,
    agent_condition: Any,
    config: JAXDiffusionConfig,
    jnp: Any,
) -> Any:
    expected = (
        trajectory.shape[0],
        config.maximum_agents,
        config.agent_condition_dimension,
    )
    if agent_condition is None:
        if config.agent_condition_dimension:
            raise ValueError("agent_condition is required by this Diffusion model.")
        return jnp.zeros(expected, dtype=trajectory.dtype)
    value = jnp.asarray(agent_condition, dtype=trajectory.dtype)
    if tuple(value.shape) != expected:
        raise ValueError(f"agent_condition must have shape {expected}.")
    return value


def _condition_agent_state(condition: Any, config: JAXDiffusionConfig) -> np.ndarray:
    expected = (config.maximum_agents, config.agent_condition_dimension)
    if config.agent_condition_dimension == 0:
        return np.zeros(expected, np.float32)
    value = getattr(condition, "agent_state", None)
    if value is None:
        raise ValueError("Diffusion condition lacks required per-agent state.")
    array = np.asarray(value, np.float32)
    if array.shape != expected or not np.isfinite(array).all():
        raise ValueError(f"Diffusion per-agent state must have shape {expected}.")
    return array


def _temporal_agent_mask(agent_mask: Any, horizon: int, jnp: Any) -> Any:
    if agent_mask.ndim == 2:
        return jnp.broadcast_to(agent_mask[:, None, :], (agent_mask.shape[0], horizon, agent_mask.shape[1]))
    return agent_mask


def _host_scalar(value: Any) -> float | bool:
    host = np.asarray(value)
    if host.dtype == np.bool_:
        return bool(host)
    return float(host)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(Path(path).read_bytes())
    return digest.hexdigest()
