from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math
import pickle
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from src.agents.roadside.actor_critic import _init_mlp, _mlp


RISK_HEAD_SCHEMA = "reservation_diffusion_supervised_risk_head_v1"
@dataclass(frozen=True)
class ReservationRiskHeadConfig:
    latent_dimension: int = 1536
    plan_dimension: int = 64
    maximum_agents: int = 32
    agent_condition_dimension: int = 19
    hidden_dimensions: tuple[int, ...] = (512, 256, 128)
    learning_rate: float = 1.0e-4
    gradient_clip: float = 100.0
    positive_weight: float = 1.0
    input_feature_mode: str = "all"
    ranking_loss_weight: float = 0.0
    ranking_margin: float = 1.0

    @property
    def input_dimension(self) -> int:
        engineered_dimension = 3 * self.agent_condition_dimension + 519
        return self.latent_dimension + self.plan_dimension + engineered_dimension

    def __post_init__(self) -> None:
        if min(
            self.latent_dimension,
            self.plan_dimension,
            self.maximum_agents,
            self.agent_condition_dimension,
            *self.hidden_dimensions,
        ) <= 0:
            raise ValueError("Reservation risk-head dimensions must be positive.")
        if self.positive_weight <= 0.0 or not math.isfinite(self.positive_weight):
            raise ValueError("Reservation positive class weight must be finite and positive.")
        if self.input_feature_mode not in {"all", "plan_engineered"}:
            raise ValueError("Unsupported reservation risk-head input feature mode.")
        if (
            self.ranking_loss_weight < 0.0
            or not math.isfinite(self.ranking_loss_weight)
            or self.ranking_margin <= 0.0
            or not math.isfinite(self.ranking_margin)
        ):
            raise ValueError("Reservation ranking loss parameters are invalid.")


def risk_head_inputs(
    latent: np.ndarray,
    plan_embedding: np.ndarray,
    agent_condition: np.ndarray,
    agent_mask: np.ndarray,
    conflict_pair_mask: np.ndarray,
) -> np.ndarray:
    latent = np.asarray(latent, np.float32)
    plan_embedding = np.asarray(plan_embedding, np.float32)
    agent_condition = np.asarray(agent_condition, np.float32)
    agent_mask = np.asarray(agent_mask, np.float32)
    conflict_pair_mask = np.asarray(conflict_pair_mask, bool)
    if (
        latent.ndim != 2
        or plan_embedding.ndim != 2
        or agent_condition.ndim != 3
        or agent_mask.ndim != 2
        or len({len(latent), len(plan_embedding), len(agent_condition), len(agent_mask)})
        != 1
        or agent_condition.shape[:2] != agent_mask.shape
        or conflict_pair_mask.shape
        != (len(agent_mask), agent_mask.shape[1], agent_mask.shape[1])
    ):
        raise ValueError("Reservation risk-head inputs do not align.")
    count = np.maximum(agent_mask.sum(axis=1, keepdims=True), 1.0)
    masked_agents = agent_condition * agent_mask[..., None]
    agent_mean = masked_agents.sum(axis=1) / count
    centered = (agent_condition - agent_mean[:, None, :]) * agent_mask[..., None]
    agent_std = np.sqrt(np.square(centered).sum(axis=1) / count)
    agent_max = np.max(
        np.where(agent_mask[..., None] > 0.0, agent_condition, -np.inf), axis=1
    )
    agent_max = np.where(np.isfinite(agent_max), agent_max, 0.0)
    movement = agent_condition[..., 4:16]
    movement_count = movement.sum(axis=1) / np.maximum(count, 1.0)
    movement_speed = (movement * agent_condition[..., 2:3]).sum(axis=1) / np.maximum(
        movement.sum(axis=1), 1.0
    )
    movement_distance = (
        movement * agent_condition[..., 18:19]
    ).sum(axis=1) / np.maximum(movement.sum(axis=1), 1.0)
    if agent_condition.shape[-1] >= 23:
        movement_reserved = (
            movement * agent_condition[..., 19:20]
        ).sum(axis=1) / np.maximum(movement.sum(axis=1), 1.0)
        movement_entry = (
            movement * agent_condition[..., 20:21]
        ).sum(axis=1) / np.maximum(movement.sum(axis=1), 1.0)
    else:
        movement_reserved = np.zeros_like(movement_count)
        movement_entry = np.zeros_like(movement_count)
    pair_features = np.stack(
        [
            _pair_statistics(agent_condition[index], agent_mask[index], conflict_pair_mask[index])
            for index in range(len(agent_condition))
        ],
        axis=0,
    )
    engineered = np.concatenate(
        [
            count / max(agent_mask.shape[1], 1),
            agent_mean,
            agent_max,
            agent_std,
            movement_count,
            movement_speed,
            movement_distance,
            movement_reserved,
            movement_entry,
            pair_features,
        ],
        axis=-1,
    )
    if engineered.shape[-1] != 3 * agent_condition.shape[-1] + 519:
        raise RuntimeError("Reservation engineered risk feature width changed.")
    result = np.concatenate(
        [latent, plan_embedding, engineered],
        axis=-1,
    )
    if not np.isfinite(result).all():
        raise ValueError("Reservation risk-head inputs contain NaN or Inf.")
    return result.astype(np.float32, copy=False)


def _pair_statistics(
    agents: np.ndarray, mask: np.ndarray, conflict_pairs: np.ndarray
) -> np.ndarray:
    active = mask > 0.0
    valid = conflict_pairs & active[:, None] & active[None, :]
    valid &= np.triu(np.ones_like(valid, bool), 1)
    left, right = np.nonzero(valid)
    if not len(left):
        base = np.asarray(
            (
                0.0, 1.0, 1.0, 0.0,
                0.0, 0.0, 0.0, 0.0,
                1.0, 1.0, 0.0,
                0.0, 0.0, 0.0, 0.0,
                0.0, 0.0,
                1.0, 1.0,
                0.0, 0.0, 0.0, 0.0,
                0.0, 0.0, 0.0,
            ),
            np.float32,
        )
        return np.concatenate(
            [
                base,
                np.zeros(144, np.float32),
                np.ones(144, np.float32),
                np.ones(144, np.float32),
            ]
        )
    delta = agents[left, :2] - agents[right, :2]
    distance = np.linalg.norm(delta, axis=-1)
    movement_index = np.argmax(agents[:, 4:16], axis=-1)
    direction = np.asarray(
        [
            (-1.0, 0.0),
            (-1.0, 0.0),
            (-1.0, 0.0),
            (0.0, 1.0),
            (0.0, 1.0),
            (0.0, 1.0),
            (1.0, 0.0),
            (1.0, 0.0),
            (1.0, 0.0),
            (0.0, -1.0),
            (0.0, -1.0),
            (0.0, -1.0),
        ],
        np.float32,
    )
    velocity = direction[movement_index] * agents[:, 2:3] * 0.2
    relative_velocity = velocity[left] - velocity[right]
    velocity_squared = np.square(relative_velocity).sum(axis=-1)
    closest_time = np.clip(
        -np.sum(delta * relative_velocity, axis=-1)
        / np.maximum(velocity_squared, 1.0e-8),
        0.0,
        5.0,
    )
    closest = np.linalg.norm(
        delta + closest_time[:, None] * relative_velocity, axis=-1
    )
    relative_speed = np.abs(agents[left, 2] - agents[right, 2])
    eta = agents[:, 18] * 2.5 / np.maximum(agents[:, 2], 0.005)
    eta_difference = np.abs(eta[left] - eta[right])
    if agents.shape[-1] >= 23:
        reserved = agents[:, 19] > 0.5
        scheduled_entry = agents[:, 20] * 12.0
    else:
        reserved = np.zeros(len(agents), bool)
        scheduled_entry = np.zeros(len(agents), np.float32)
    effective_eta = np.where(reserved, scheduled_entry, eta)
    effective_difference = np.abs(effective_eta[left] - effective_eta[right])
    both_reserved = reserved[left] & reserved[right]
    one_reserved = reserved[left] ^ reserved[right]
    scheduled_overlap = both_reserved & (
        np.abs(scheduled_entry[left] - scheduled_entry[right]) < 6.5
    )
    base = np.asarray(
        (
            len(left) / 64.0,
            distance.min(),
            distance.mean(),
            distance.std(),
            *(float(np.mean(distance <= threshold)) for threshold in (0.05, 0.1, 0.2, 0.3)),
            closest.min(),
            closest.mean(),
            closest.std(),
            *(float(np.mean(closest <= threshold)) for threshold in (0.05, 0.1, 0.2, 0.3)),
            relative_speed.mean(),
            eta_difference.mean(),
            effective_difference.min() / 10.0,
            effective_difference.mean() / 10.0,
            *(float(np.mean(effective_difference <= threshold)) for threshold in (0.5, 1.0, 2.0, 3.0)),
            float(np.mean(both_reserved)),
            float(np.mean(one_reserved)),
            float(np.mean(scheduled_overlap)),
        ),
        np.float32,
    )
    pair_type = movement_index[left] * 12 + movement_index[right]
    type_count = np.zeros(144, np.float32)
    type_min_distance = np.ones(144, np.float32)
    type_min_eta_difference = np.ones(144, np.float32)
    for type_index in np.unique(pair_type):
        selected = pair_type == type_index
        type_count[type_index] = min(float(selected.sum()) / 8.0, 1.0)
        type_min_distance[type_index] = min(float(distance[selected].min()), 1.0)
        type_min_eta_difference[type_index] = min(
            float(effective_difference[selected].min()) / 10.0, 1.0
        )
    return np.concatenate(
        [base, type_count, type_min_distance, type_min_eta_difference]
    )


class ReservationRiskHeadTrainer:
    def __init__(
        self, config: ReservationRiskHeadConfig, *, seed: int = 7
    ) -> None:
        import jax
        import jax.numpy as jnp
        import optax

        self.jax, self.jnp, self.optax = jax, jnp, optax
        self.config = config
        key = jax.random.PRNGKey(seed)
        self.params = _init_mlp(
            key,
            (config.input_dimension, *config.hidden_dimensions, 1),
            final_scale=0.01,
            jax=jax,
            jnp=jnp,
        )
        self.optimizer = optax.chain(
            optax.clip_by_global_norm(config.gradient_clip),
            optax.adam(config.learning_rate),
        )
        self.optimizer_state = self.optimizer.init(self.params)
        self.global_step = 0
        self._update = jax.jit(self._build_update())
        self._predict = jax.jit(
            lambda params, features: jax.nn.sigmoid(
                _mlp(params, features, jnp)[..., 0]
            )
        )

    def _build_update(self):
        jax, jnp, optax = self.jax, self.jnp, self.optax
        optimizer = self.optimizer
        positive_weight = self.config.positive_weight
        ranking_loss_weight = self.config.ranking_loss_weight
        ranking_margin = self.config.ranking_margin

        def loss(params: Any, features: Any, target: Any):
            logits = _mlp(params, features, jnp)[..., 0]
            per_sample = optax.sigmoid_binary_cross_entropy(logits, target)
            weights = 1.0 + target * (positive_weight - 1.0)
            binary_cross_entropy = (per_sample * weights).mean()
            positive = target >= 0.5
            negative = ~positive
            pair_mask = positive[:, None] & negative[None, :]
            pair_loss = jax.nn.softplus(
                ranking_margin - (logits[:, None] - logits[None, :])
            )
            ranking_loss = (pair_loss * pair_mask).sum() / jnp.maximum(
                pair_mask.sum(), 1
            )
            value = binary_cross_entropy + ranking_loss_weight * ranking_loss
            probability = jax.nn.sigmoid(logits)
            return value, (probability, binary_cross_entropy, ranking_loss)

        def update(params: Any, optimizer_state: Any, features: Any, target: Any):
            (
                loss_value,
                (probability, binary_cross_entropy, ranking_loss),
            ), gradients = jax.value_and_grad(loss, has_aux=True)(
                params, features, target
            )
            updates, optimizer_state = optimizer.update(
                gradients, optimizer_state, params
            )
            params = optax.apply_updates(params, updates)
            metrics = {
                "loss": loss_value,
                "binary_cross_entropy": binary_cross_entropy,
                "ranking_loss": ranking_loss,
                "brier_score": jnp.square(probability - target).mean(),
                "accuracy": ((probability >= 0.5) == (target >= 0.5)).mean(),
                "gradient_norm": optax.tree.norm(gradients),
                "update_norm": optax.tree.norm(updates),
            }
            return params, optimizer_state, metrics

        return update

    def update(self, features: np.ndarray, target: np.ndarray) -> dict[str, float]:
        self._validate(features, target)
        features = self._prepare_features(features)
        self.params, self.optimizer_state, metrics = self._update(
            self.params,
            self.optimizer_state,
            self.jnp.asarray(features, self.jnp.float32),
            self.jnp.asarray(target, self.jnp.float32),
        )
        self.global_step += 1
        result = {
            key: float(np.asarray(value))
            for key, value in self.jax.device_get(metrics).items()
        }
        if not all(math.isfinite(value) for value in result.values()):
            raise RuntimeError("Reservation risk head produced NaN or Inf.")
        return result

    def predict(self, features: np.ndarray, *, batch_size: int = 256) -> np.ndarray:
        features = np.asarray(features, np.float32)
        if features.ndim != 2 or features.shape[1] != self.config.input_dimension:
            raise ValueError("Reservation risk-head feature shape is invalid.")
        features = self._prepare_features(features)
        result = []
        for offset in range(0, len(features), batch_size):
            value = self._predict(
                self.params,
                self.jnp.asarray(features[offset : offset + batch_size]),
            )
            result.append(np.asarray(self.jax.device_get(value), np.float32))
        return np.concatenate(result) if result else np.zeros(0, np.float32)

    def evaluate(self, features: np.ndarray, target: np.ndarray) -> dict[str, float]:
        self._validate(features, target)
        probability = self.predict(features)
        return {
            "binary_cross_entropy": float(
                -np.mean(
                    target * np.log(np.maximum(probability, 1.0e-7))
                    + (1.0 - target)
                    * np.log(np.maximum(1.0 - probability, 1.0e-7))
                )
            ),
            "brier_score": float(np.mean(np.square(probability - target))),
            "accuracy": float(np.mean((probability >= 0.5) == (target >= 0.5))),
            "mean_probability": float(probability.mean()),
            "roc_auc": _roc_auc(probability, target),
        }

    def save_checkpoint(
        self, directory: Path, *, dependencies: Mapping[str, str]
    ) -> dict[str, Any]:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": RISK_HEAD_SCHEMA,
            "config": asdict(self.config),
            "params": self.jax.device_get(self.params),
            "optimizer_state": self.jax.device_get(self.optimizer_state),
            "global_step": self.global_step,
            "dependencies": dict(dependencies),
        }
        checkpoint = directory / "checkpoint.pkl"
        with checkpoint.open("wb") as handle:
            pickle.dump(payload, handle)
        manifest = {
            "schema_version": RISK_HEAD_SCHEMA,
            "config": asdict(self.config),
            "global_step": self.global_step,
            "dependencies": dict(dependencies),
            "checkpoint_sha256": _sha256(checkpoint),
            "approved_for_control": False,
        }
        (directory / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
        )
        return manifest

    @classmethod
    def restore(cls, directory: Path) -> "ReservationRiskHeadTrainer":
        with (Path(directory) / "checkpoint.pkl").open("rb") as handle:
            payload = pickle.load(handle)
        if payload.get("schema_version") != RISK_HEAD_SCHEMA:
            raise ValueError("Reservation risk-head checkpoint schema is incompatible.")
        config = ReservationRiskHeadConfig(
            **{
                **payload["config"],
                "hidden_dimensions": tuple(payload["config"]["hidden_dimensions"]),
            }
        )
        instance = cls(config)
        instance.params = instance.jax.tree.map(instance.jnp.asarray, payload["params"])
        instance.optimizer_state = instance.jax.tree.map(
            instance.jnp.asarray, payload["optimizer_state"]
        )
        instance.global_step = int(payload["global_step"])
        return instance

    def _validate(self, features: np.ndarray, target: np.ndarray) -> None:
        features = np.asarray(features)
        target = np.asarray(target)
        if (
            features.ndim != 2
            or features.shape[1] != self.config.input_dimension
            or target.shape != (len(features),)
            or not np.isfinite(features).all()
            or not np.isfinite(target).all()
            or np.any((target < 0.0) | (target > 1.0))
        ):
            raise ValueError("Reservation risk-head batch is invalid.")

    def set_input_feature_mode(self, mode: str) -> None:
        self.config = replace(self.config, input_feature_mode=str(mode))

    def set_ranking_objective(self, *, weight: float, margin: float = 1.0) -> None:
        self.config = replace(
            self.config,
            ranking_loss_weight=float(weight),
            ranking_margin=float(margin),
        )
        self._update = self.jax.jit(self._build_update())

    def _prepare_features(self, features: np.ndarray) -> np.ndarray:
        features = np.asarray(features, np.float32)
        if self.config.input_feature_mode == "all":
            return features
        prepared = features.copy()
        prepared[:, : self.config.latent_dimension] = 0.0
        return prepared


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _roc_auc(probability: np.ndarray, target: np.ndarray) -> float:
    positive = np.asarray(probability)[np.asarray(target) >= 0.5]
    negative = np.asarray(probability)[np.asarray(target) < 0.5]
    if not len(positive) or not len(negative):
        return 0.5
    combined = np.concatenate([positive, negative])
    order = np.argsort(combined, kind="mergesort")
    ranks = np.empty(len(combined), np.float64)
    ranks[order] = np.arange(1, len(combined) + 1, dtype=np.float64)
    sorted_values = combined[order]
    start = 0
    while start < len(sorted_values):
        end = start + 1
        while end < len(sorted_values) and sorted_values[end] == sorted_values[start]:
            end += 1
        ranks[order[start:end]] = ranks[order[start:end]].mean()
        start = end
    rank_sum = ranks[: len(positive)].sum()
    return float(
        (rank_sum - len(positive) * (len(positive) + 1) / 2.0)
        / (len(positive) * len(negative))
    )
