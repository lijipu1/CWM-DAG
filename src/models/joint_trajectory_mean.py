from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import pickle
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from src.models.diffusion_jax import DiffusionTrainingBatch


JOINT_TRAJECTORY_MEAN_CHECKPOINT_SCHEMA = (
    "joint_plan_conditioned_trajectory_mean_jax_v1"
)


@dataclass(frozen=True)
class JointTrajectoryMeanConfig:
    condition_dimension: int = 1664
    horizon: int = 25
    maximum_agents: int = 64
    trajectory_dimensions: int = 4
    agent_condition_dimension: int = 27
    hidden_dimensions: tuple[int, ...] = (256, 256, 256)
    learning_rate: float = 1.0e-4
    gradient_clip: float = 100.0
    paired_effect_loss_weight: float = 1.0
    paired_direction_loss_weight: float = 0.0
    explicit_plan_encoder: bool = False
    plan_condition_dimension: int = 128
    plan_hidden_dimension: int = 64
    agent_plan_condition_start: int = 19
    agent_plan_condition_dimension: int = 8
    agent_plan_hidden_dimension: int = 32
    dimension_weights: tuple[float, ...] = (1.0, 1.0, 0.25, 0.10)
    kinematic_residual_baseline: bool = False
    trajectory_step_seconds: float = 0.2
    position_scale_meters: float = 100.0
    speed_scale_mps: float = 20.0

    def __post_init__(self) -> None:
        dimensions = (
            self.condition_dimension,
            self.horizon,
            self.maximum_agents,
            self.trajectory_dimensions,
            self.agent_condition_dimension,
        )
        if min(dimensions) <= 0 or not self.hidden_dimensions:
            raise ValueError("Joint trajectory mean dimensions must be positive.")
        if min(self.hidden_dimensions) <= 0:
            raise ValueError("Joint trajectory mean hidden dimensions must be positive.")
        if self.learning_rate <= 0.0 or self.gradient_clip <= 0.0:
            raise ValueError("Joint trajectory mean optimizer values must be positive.")
        if min(
            self.trajectory_step_seconds,
            self.position_scale_meters,
            self.speed_scale_mps,
        ) <= 0.0:
            raise ValueError("Joint trajectory mean physical scales must be positive.")
        if (
            self.paired_effect_loss_weight < 0.0
            or self.paired_direction_loss_weight < 0.0
        ):
            raise ValueError("Joint trajectory paired loss weights must be non-negative.")
        if self.explicit_plan_encoder:
            if min(
                self.plan_condition_dimension,
                self.plan_hidden_dimension,
                self.agent_plan_condition_dimension,
                self.agent_plan_hidden_dimension,
            ) <= 0:
                raise ValueError("Explicit Joint plan encoder dimensions must be positive.")
            if self.plan_condition_dimension > self.condition_dimension:
                raise ValueError("Joint global plan condition exceeds the condition vector.")
            if (
                self.agent_plan_condition_start < 0
                or self.agent_plan_condition_start
                + self.agent_plan_condition_dimension
                > self.agent_condition_dimension
            ):
                raise ValueError("Joint per-agent plan condition slice is invalid.")
        if (
            len(self.dimension_weights) != self.trajectory_dimensions
            or min(self.dimension_weights) <= 0.0
        ):
            raise ValueError("Joint trajectory mean dimension weights are invalid.")


def init_joint_trajectory_mean_params(
    key: Any, config: JointTrajectoryMeanConfig, *, jax: Any, jnp: Any
) -> Any:
    input_dimension = (
        config.condition_dimension
        + 2 * config.agent_condition_dimension
        + 2
    )
    output_dimension = config.horizon * config.trajectory_dimensions
    sizes = (input_dimension, *config.hidden_dimensions, output_dimension)
    if not config.explicit_plan_encoder:
        return _init_mlp_params(key, sizes, jax=jax, jnp=jnp)
    trunk_key, global_plan_key, agent_plan_key = jax.random.split(key, 3)
    first_hidden = config.hidden_dimensions[0]
    return {
        "trunk": _init_mlp_params(trunk_key, sizes, jax=jax, jnp=jnp),
        "global_plan": _init_mlp_params(
            global_plan_key,
            (
                config.plan_condition_dimension,
                config.plan_hidden_dimension,
                first_hidden,
            ),
            jax=jax,
            jnp=jnp,
        ),
        "agent_plan": _init_mlp_params(
            agent_plan_key,
            (
                config.agent_plan_condition_dimension,
                config.agent_plan_hidden_dimension,
                first_hidden,
            ),
            jax=jax,
            jnp=jnp,
        ),
    }


def _init_mlp_params(
    key: Any,
    sizes: tuple[int, ...],
    *,
    jax: Any,
    jnp: Any,
) -> list[dict[str, Any]]:
    keys = jax.random.split(key, len(sizes) - 1)
    return [
        {
            "weight": jax.random.normal(
                layer_key, (input_size, output_size), dtype=jnp.float32
            )
            * np.sqrt(2.0 / input_size),
            "bias": jnp.zeros((output_size,), dtype=jnp.float32),
        }
        for layer_key, input_size, output_size in zip(
            keys, sizes[:-1], sizes[1:], strict=True
        )
    ]


def _mlp_apply(params: list[dict[str, Any]], value: Any, *, jnp: Any) -> Any:
    hidden = value
    for index, layer in enumerate(params):
        hidden = hidden @ layer["weight"] + layer["bias"]
        if index < len(params) - 1:
            hidden = hidden * jnp.reciprocal(1.0 + jnp.exp(-hidden))
    return hidden


def joint_trajectory_mean_apply(
    params: Any,
    condition: Any,
    agent_mask: Any,
    agent_condition: Any,
    config: JointTrajectoryMeanConfig,
    *,
    jnp: Any,
) -> Any:
    condition = jnp.asarray(condition, dtype=jnp.float32)
    agent_mask = jnp.asarray(agent_mask, dtype=jnp.float32)
    agent_condition = jnp.asarray(agent_condition, dtype=jnp.float32)
    batch = condition.shape[0]
    if condition.shape != (batch, config.condition_dimension):
        raise ValueError("Joint trajectory mean condition shape is invalid.")
    if agent_mask.shape != (batch, config.maximum_agents):
        raise ValueError("Joint trajectory mean agent mask shape is invalid.")
    if agent_condition.shape != (
        batch,
        config.maximum_agents,
        config.agent_condition_dimension,
    ):
        raise ValueError("Joint trajectory mean per-agent condition shape is invalid.")
    source_mask = agent_mask.astype(condition.dtype)
    denominator = jnp.maximum(source_mask.sum(axis=1, keepdims=True), 1.0)
    pooled_agent_condition = (
        (agent_condition * source_mask[..., None]).sum(axis=1) / denominator
    )
    agent_coordinate = jnp.linspace(
        -1.0, 1.0, config.maximum_agents, dtype=condition.dtype
    )
    trunk = params["trunk"] if config.explicit_plan_encoder else params
    first = trunk[0]
    offset = 0
    condition_weight = first["weight"][
        offset : offset + config.condition_dimension
    ]
    offset += config.condition_dimension
    agent_weight = first["weight"][
        offset : offset + config.agent_condition_dimension
    ]
    offset += config.agent_condition_dimension
    pooled_weight = first["weight"][
        offset : offset + config.agent_condition_dimension
    ]
    offset += config.agent_condition_dimension
    coordinate_weight = first["weight"][offset : offset + 1]
    active_weight = first["weight"][offset + 1 : offset + 2]
    hidden = (condition @ condition_weight)[:, None, :]
    hidden += agent_condition @ agent_weight
    hidden += (pooled_agent_condition @ pooled_weight)[:, None, :]
    hidden += agent_coordinate[None, :, None] * coordinate_weight[0]
    hidden += source_mask[..., None] * active_weight[0]
    if config.explicit_plan_encoder:
        plan = condition[:, -config.plan_condition_dimension :]
        agent_plan_start = config.agent_plan_condition_start
        agent_plan = agent_condition[
            :,
            :,
            agent_plan_start : (
                agent_plan_start + config.agent_plan_condition_dimension
            ),
        ]
        hidden += _mlp_apply(params["global_plan"], plan, jnp=jnp)[:, None, :]
        hidden += _mlp_apply(params["agent_plan"], agent_plan, jnp=jnp)
    hidden += first["bias"]
    hidden = hidden * jnp.reciprocal(1.0 + jnp.exp(-hidden))
    for index, layer in enumerate(trunk[1:], start=1):
        hidden = hidden @ layer["weight"] + layer["bias"]
        if index < len(trunk) - 1:
            hidden = hidden * jnp.reciprocal(1.0 + jnp.exp(-hidden))
    output = hidden.reshape(
        (
            batch,
            config.maximum_agents,
            config.horizon,
            config.trajectory_dimensions,
        )
    ).transpose((0, 2, 1, 3))
    if config.kinematic_residual_baseline:
        output += joint_constant_velocity_baseline(
            agent_condition,
            config,
            jnp=jnp,
        )
    return output * source_mask[:, None, :, None]


def joint_constant_velocity_baseline(
    agent_condition: Any,
    config: JointTrajectoryMeanConfig,
    *,
    jnp: Any,
) -> Any:
    """Build an online-causal baseline that cancels in same-state plan pairs."""

    condition = jnp.asarray(agent_condition, dtype=jnp.float32)
    batch, agents, _features = condition.shape
    movement = jnp.argmax(condition[..., 4:16], axis=-1)
    approach = movement // 3
    headings = jnp.asarray(
        (np.pi, np.pi / 2.0, 0.0, -np.pi / 2.0),
        dtype=condition.dtype,
    )
    heading = headings[approach]
    speed_normalized = jnp.clip(
        condition[..., 2],
        0.0,
        15.0 / config.speed_scale_mps,
    )
    times = (
        jnp.arange(1, config.horizon + 1, dtype=condition.dtype)
        * config.trajectory_step_seconds
    )
    distance_normalized = (
        times[None, :, None]
        * speed_normalized[:, None, :]
        * config.speed_scale_mps
        / config.position_scale_meters
    )
    baseline = jnp.zeros(
        (batch, config.horizon, agents, config.trajectory_dimensions),
        dtype=condition.dtype,
    )
    baseline = baseline.at[..., 0].set(
        distance_normalized * jnp.cos(heading)[:, None, :]
    )
    baseline = baseline.at[..., 1].set(
        distance_normalized * jnp.sin(heading)[:, None, :]
    )
    if config.trajectory_dimensions > 2:
        baseline = baseline.at[..., 2].set(speed_normalized[:, None, :])
    if config.trajectory_dimensions > 3:
        baseline = baseline.at[..., 3].set(condition[:, None, :, 3])
    return baseline


def joint_trajectory_mean_loss(
    params: Any,
    batch: DiffusionTrainingBatch,
    config: JointTrajectoryMeanConfig,
    *,
    jnp: Any,
) -> tuple[Any, dict[str, Any]]:
    trajectory = jnp.asarray(batch.trajectory, dtype=jnp.float32)
    condition = jnp.asarray(batch.condition, dtype=jnp.float32)
    agent_mask = jnp.asarray(batch.agent_mask, dtype=jnp.float32)
    if batch.agent_condition is None:
        raise ValueError("Joint trajectory mean requires per-agent conditions.")
    prediction = joint_trajectory_mean_apply(
        params,
        condition,
        agent_mask,
        batch.agent_condition,
        config,
        jnp=jnp,
    )
    temporal_mask = (
        jnp.broadcast_to(
            agent_mask[:, None, :],
            (trajectory.shape[0], config.horizon, config.maximum_agents),
        )
        if batch.trajectory_mask is None
        else jnp.asarray(batch.trajectory_mask, dtype=jnp.float32)
    )
    valid = temporal_mask[..., None]
    weights = jnp.asarray(config.dimension_weights, trajectory.dtype).reshape(
        (1, 1, 1, config.trajectory_dimensions)
    )
    squared_error = jnp.square(prediction - trajectory) * valid * weights
    denominator = jnp.maximum(valid.sum() * weights.sum(), 1.0)
    trajectory_loss = squared_error.sum() / denominator
    paired_effect_loss = jnp.asarray(0.0, trajectory.dtype)
    paired_direction_loss = jnp.asarray(0.0, trajectory.dtype)
    paired_effect_alignment_cosine = jnp.asarray(0.0, trajectory.dtype)
    paired_effect_pair_count = jnp.asarray(0, jnp.int32)
    if (
        config.paired_effect_loss_weight > 0.0
        or config.paired_direction_loss_weight > 0.0
    ):
        if batch.pair_index is None:
            raise ValueError("Joint trajectory mean paired loss requires pair indices.")
        pair_index = jnp.asarray(batch.pair_index, jnp.int32)
        if pair_index.shape != (trajectory.shape[0],):
            raise ValueError("Joint trajectory mean pair index shape is invalid.")
        row_index = jnp.arange(trajectory.shape[0], dtype=jnp.int32)
        partner = jnp.maximum(pair_index, 0)
        owner = (pair_index > row_index).astype(trajectory.dtype)
        paired_effect_pair_count = owner.astype(jnp.int32).sum()
        common = valid * valid[partner] * owner[:, None, None, None]
        target_effect = trajectory - trajectory[partner]
        predicted_effect = prediction - prediction[partner]
        paired_error = (
            jnp.square(predicted_effect - target_effect) * common * weights
        )
        paired_denominator = jnp.maximum(common.sum() * weights.sum(), 1.0)
        paired_effect_loss = paired_error.sum() / paired_denominator
        common_position = common[..., :1]
        target_position_effect = target_effect[..., :2] * common_position
        predicted_position_effect = predicted_effect[..., :2] * common_position
        effect_dot = (target_position_effect * predicted_position_effect).sum(
            axis=(1, 2, 3)
        )
        target_effect_squared_norm = jnp.square(target_position_effect).sum(
            axis=(1, 2, 3)
        )
        predicted_effect_squared_norm = jnp.square(
            predicted_position_effect
        ).sum(axis=(1, 2, 3))
        target_effect_norm = jnp.sqrt(target_effect_squared_norm + 1.0e-12)
        predicted_effect_norm = jnp.sqrt(
            predicted_effect_squared_norm + 1.0e-12
        )
        direction_pair = owner * (target_effect_squared_norm > 1.0e-12).astype(
            trajectory.dtype
        )
        effect_cosine = effect_dot / jnp.maximum(
            target_effect_norm * predicted_effect_norm, 1.0e-6
        )
        effect_cosine = jnp.clip(effect_cosine, -1.0, 1.0)
        direction_denominator = jnp.maximum(direction_pair.sum(), 1.0)
        paired_effect_alignment_cosine = (
            effect_cosine * direction_pair
        ).sum() / direction_denominator
        paired_direction_loss = (
            (1.0 - effect_cosine) * direction_pair
        ).sum() / direction_denominator
    objective = (
        trajectory_loss
        + config.paired_effect_loss_weight * paired_effect_loss
        + config.paired_direction_loss_weight * paired_direction_loss
    )
    position_error = jnp.linalg.norm(
        prediction[..., :2] - trajectory[..., :2], axis=-1
    )
    position_denominator = jnp.maximum(temporal_mask.sum(), 1.0)
    speed_error = jnp.abs(prediction[..., 2] - trajectory[..., 2])
    return objective, {
        "objective_loss": objective,
        "trajectory_loss": trajectory_loss,
        "paired_effect_loss": paired_effect_loss,
        "paired_direction_loss": paired_direction_loss,
        "paired_effect_alignment_cosine": paired_effect_alignment_cosine,
        "paired_effect_pair_count": paired_effect_pair_count,
        "position_mae_m": (
            (position_error * temporal_mask).sum()
            / position_denominator
            * 100.0
        ),
        "speed_mae_mps": (
            (speed_error * temporal_mask).sum()
            / position_denominator
            * 20.0
        ),
        "prediction_mean": prediction.mean(),
        "prediction_std": prediction.std(),
        "finite": jnp.isfinite(objective) & jnp.all(jnp.isfinite(prediction)),
    }


class JAXJointTrajectoryMeanTrainer:
    def __init__(
        self, config: JointTrajectoryMeanConfig, *, seed: int = 0
    ) -> None:
        import jax
        import jax.numpy as jnp
        import optax

        self.jax = jax
        self.jnp = jnp
        self.optax = optax
        self.config = config
        self.rng = jax.random.PRNGKey(seed)
        self.rng, init_key = jax.random.split(self.rng)
        self.params = init_joint_trajectory_mean_params(
            init_key, config, jax=jax, jnp=jnp
        )
        self.optimizer = optax.chain(
            optax.clip_by_global_norm(config.gradient_clip),
            optax.adam(config.learning_rate),
        )
        self.optimizer_state = self.optimizer.init(self.params)
        self.global_step = 0
        self._update = jax.jit(self._build_update())
        self._predict = jax.jit(
            lambda params, condition, mask, agent_condition: (
                joint_trajectory_mean_apply(
                    params,
                    condition,
                    mask,
                    agent_condition,
                    config,
                    jnp=jnp,
                )
            )
        )

    def _build_update(self) -> Any:
        jax, jnp, optax = self.jax, self.jnp, self.optax
        config, optimizer = self.config, self.optimizer

        def update(
            params: Any,
            optimizer_state: Any,
            batch: DiffusionTrainingBatch,
        ) -> tuple[Any, Any, Mapping[str, Any]]:
            (loss, metrics), gradients = jax.value_and_grad(
                joint_trajectory_mean_loss, has_aux=True
            )(params, batch, config, jnp=jnp)
            updates, optimizer_state = optimizer.update(
                gradients, optimizer_state, params
            )
            params = optax.apply_updates(params, updates)
            metrics = {
                **metrics,
                "gradient_norm": optax.tree.norm(gradients),
                "parameter_update_norm": optax.tree.norm(updates),
            }
            return params, optimizer_state, metrics

        return update

    def _device_batch(self, batch: DiffusionTrainingBatch) -> DiffusionTrainingBatch:
        if batch.agent_condition is None:
            raise ValueError("Joint trajectory mean requires per-agent conditions.")
        temporal = (
            batch.agent_mask
            if batch.trajectory_mask is None
            else batch.trajectory_mask
        )
        return DiffusionTrainingBatch(
            self.jnp.asarray(batch.trajectory, self.jnp.float32),
            self.jnp.asarray(batch.condition, self.jnp.float32),
            self.jnp.asarray(batch.agent_mask, self.jnp.float32),
            self.jnp.asarray(temporal, self.jnp.float32),
            self.jnp.asarray(batch.agent_condition, self.jnp.float32),
            (
                None
                if batch.pair_index is None
                else self.jnp.asarray(batch.pair_index, self.jnp.int32)
            ),
        )

    def update(self, batch: DiffusionTrainingBatch) -> dict[str, float | bool]:
        self.params, self.optimizer_state, metrics = self._update(
            self.params, self.optimizer_state, self._device_batch(batch)
        )
        self.global_step += 1
        return _host_metrics(metrics)

    def evaluate(self, batch: DiffusionTrainingBatch) -> dict[str, float | bool]:
        _loss, metrics = joint_trajectory_mean_loss(
            self.params,
            self._device_batch(batch),
            self.config,
            jnp=self.jnp,
        )
        return _host_metrics(metrics)

    def predict(
        self,
        condition: np.ndarray,
        agent_mask: np.ndarray,
        agent_condition: np.ndarray,
    ) -> np.ndarray:
        output = self._predict(
            self.params,
            self.jnp.asarray(condition, self.jnp.float32),
            self.jnp.asarray(agent_mask, self.jnp.float32),
            self.jnp.asarray(agent_condition, self.jnp.float32),
        )
        return np.asarray(self.jax.device_get(output), np.float32)

    def save_checkpoint(
        self, directory: Path, *, dataset_metadata: Mapping[str, Any]
    ) -> dict[str, Any]:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": JOINT_TRAJECTORY_MEAN_CHECKPOINT_SCHEMA,
            "config": asdict(self.config),
            "params": self.jax.device_get(self.params),
            "optimizer_state": self.jax.device_get(self.optimizer_state),
            "rng": self.jax.device_get(self.rng),
            "global_step": self.global_step,
            "dataset_metadata": dict(dataset_metadata),
        }
        path = directory / "checkpoint.pkl"
        with path.open("wb") as handle:
            pickle.dump(payload, handle)
        manifest = {
            "schema_version": JOINT_TRAJECTORY_MEAN_CHECKPOINT_SCHEMA,
            "config": asdict(self.config),
            "global_step": self.global_step,
            "dataset_metadata": dict(dataset_metadata),
            "checkpoint_sha256": _sha256(path),
            "approved_for_joint_trajectory_fusion": False,
            "approved_for_control": False,
        }
        (directory / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
        )
        return manifest

    @classmethod
    def restore(cls, directory: Path) -> "JAXJointTrajectoryMeanTrainer":
        directory = Path(directory)
        with (directory / "checkpoint.pkl").open("rb") as handle:
            payload = pickle.load(handle)
        manifest = json.loads(
            (directory / "manifest.json").read_text(encoding="utf-8")
        )
        if (
            payload.get("schema_version")
            != JOINT_TRAJECTORY_MEAN_CHECKPOINT_SCHEMA
            or manifest.get("schema_version")
            != JOINT_TRAJECTORY_MEAN_CHECKPOINT_SCHEMA
        ):
            raise ValueError("Unsupported Joint trajectory mean checkpoint schema.")
        if _sha256(directory / "checkpoint.pkl") != manifest.get(
            "checkpoint_sha256"
        ):
            raise ValueError("Joint trajectory mean checkpoint hash mismatch.")
        config_data = dict(payload["config"])
        config_data["hidden_dimensions"] = tuple(config_data["hidden_dimensions"])
        config_data["dimension_weights"] = tuple(config_data["dimension_weights"])
        trainer = cls(JointTrajectoryMeanConfig(**config_data))
        trainer.params = trainer.jax.tree.map(
            trainer.jnp.asarray, payload["params"]
        )
        trainer.optimizer_state = trainer.jax.tree.map(
            trainer.jnp.asarray, payload["optimizer_state"]
        )
        trainer.rng = trainer.jnp.asarray(payload["rng"])
        trainer.global_step = int(payload["global_step"])
        return trainer


class JAXJointTrajectoryMeanPredictor:
    def __init__(self, checkpoint_dir: Path) -> None:
        self.checkpoint_dir = Path(checkpoint_dir).resolve()
        self.trainer = JAXJointTrajectoryMeanTrainer.restore(self.checkpoint_dir)
        self.checkpoint_id = _sha256(self.checkpoint_dir / "checkpoint.pkl")
        self.control_approved = bool(
            json.loads(
                (self.checkpoint_dir / "manifest.json").read_text(encoding="utf-8")
            ).get("approved_for_control", False)
        )

    def predict(
        self,
        condition: np.ndarray,
        agent_mask: np.ndarray,
        agent_condition: np.ndarray,
    ) -> np.ndarray:
        return self.trainer.predict(condition, agent_mask, agent_condition)


def _host_metrics(metrics: Mapping[str, Any]) -> dict[str, float | bool]:
    result: dict[str, float | bool] = {}
    for key, value in metrics.items():
        host = np.asarray(value)
        result[key] = bool(host.item()) if host.dtype == np.bool_ else float(host.item())
    return result


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
