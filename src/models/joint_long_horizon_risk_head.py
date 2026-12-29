from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
import pickle
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from src.agents.roadside.actor_critic import _init_mlp, _mlp
from src.models.reservation_risk_head import risk_head_inputs


JOINT_LONG_HORIZON_RISK_HEAD_SCHEMA = (
    "joint_long_horizon_adverse_response_pet_dual_head_v2"
)


@dataclass(frozen=True)
class JointLongHorizonRiskConfig:
    latent_dimension: int = 1536
    plan_dimension: int = 128
    maximum_agents: int = 64
    agent_condition_dimension: int = 27
    hidden_dimensions: tuple[int, ...] = (256, 128)
    pet_hidden_dimensions: tuple[int, ...] = ()
    learning_rate: float = 1.0e-4
    gradient_clip: float = 100.0
    positive_weight: float = 1.0
    pet_ranking_loss_weight: float = 0.5
    pet_ranking_margin_logits: float = 0.5
    input_feature_mode: str = "all"
    classification_l2_weight: float = 1.0e-3
    pet_l2_weight: float = 1.0e-3
    normalization_clip: float = 8.0

    @property
    def input_dimension(self) -> int:
        engineered_dimension = 3 * self.agent_condition_dimension + 519
        return self.latent_dimension + self.plan_dimension + engineered_dimension

    @property
    def pet_input_dimension(self) -> int:
        return self.plan_dimension

    def __post_init__(self) -> None:
        positive_dimensions = (
            self.latent_dimension,
            self.plan_dimension,
            self.maximum_agents,
            self.agent_condition_dimension,
            *self.hidden_dimensions,
            *self.pet_hidden_dimensions,
        )
        if min(positive_dimensions) <= 0:
            raise ValueError("Joint long-horizon risk dimensions must be positive.")
        positive_values = (
            self.learning_rate,
            self.gradient_clip,
            self.positive_weight,
            self.pet_ranking_margin_logits,
            self.normalization_clip,
        )
        if min(positive_values) <= 0.0 or not all(
            math.isfinite(value) for value in positive_values
        ):
            raise ValueError("Joint long-horizon risk values must be finite and positive.")
        if (
            self.pet_ranking_loss_weight < 0.0
            or not math.isfinite(self.pet_ranking_loss_weight)
        ):
            raise ValueError("Joint PET ranking loss weight is invalid.")
        if self.input_feature_mode not in {"all", "plan_engineered"}:
            raise ValueError("Unsupported joint long-horizon risk feature mode.")
        if any(
            value < 0.0 or not math.isfinite(value)
            for value in (self.classification_l2_weight, self.pet_l2_weight)
        ):
            raise ValueError("Joint long-horizon L2 weights are invalid.")


class JointLongHorizonRiskTrainer:
    """Train independent adverse-response and same-state PET-order heads."""

    def __init__(
        self,
        config: JointLongHorizonRiskConfig,
        *,
        seed: int = 7,
    ) -> None:
        import jax
        import jax.numpy as jnp
        import optax

        self.jax = jax
        self.jnp = jnp
        self.optax = optax
        self.config = config
        classification_key, pet_key = jax.random.split(jax.random.PRNGKey(seed))
        self.params = {
            "classification": _init_mlp(
                classification_key,
                (config.input_dimension, *config.hidden_dimensions, 1),
                final_scale=0.01,
                jax=jax,
                jnp=jnp,
            ),
            "pet": _init_mlp(
                pet_key,
                (config.pet_input_dimension, *config.pet_hidden_dimensions, 1),
                final_scale=0.01,
                jax=jax,
                jnp=jnp,
            ),
        }
        self.classification_optimizer = optax.chain(
            optax.clip_by_global_norm(config.gradient_clip),
            optax.adam(config.learning_rate),
        )
        self.pet_optimizer = optax.chain(
            optax.clip_by_global_norm(config.gradient_clip),
            optax.adam(config.learning_rate),
        )
        self.optimizer_state = {
            "classification": self.classification_optimizer.init(
                self.params["classification"]
            ),
            "pet": self.pet_optimizer.init(self.params["pet"]),
        }
        self.classification_feature_mean = np.zeros(
            config.input_dimension, np.float32
        )
        self.classification_feature_std = np.ones(
            config.input_dimension, np.float32
        )
        self.pet_feature_mean = np.zeros(config.pet_input_dimension, np.float32)
        self.pet_feature_std = np.ones(config.pet_input_dimension, np.float32)
        self.normalization_fitted = False
        self.global_step = 0
        self._update = jax.jit(self._build_update())
        self._predict_classification_logits = jax.jit(
            lambda params, features: _mlp(params, features, jnp)[..., 0]
        )
        self._predict_pet_logits = jax.jit(
            lambda params, features: _mlp(params, features, jnp)[..., 0]
        )

    def _build_update(self) -> Any:
        jax, jnp, optax = self.jax, self.jnp, self.optax
        config = self.config
        classification_optimizer = self.classification_optimizer
        pet_optimizer = self.pet_optimizer

        def classification_loss(
            params: Any,
            classification_features: Any,
            classification_target: Any,
        ) -> tuple[Any, tuple[Any, ...]]:
            logits = _mlp(params, classification_features, jnp)[..., 0]
            per_sample = optax.sigmoid_binary_cross_entropy(
                logits, classification_target
            )
            class_weights = 1.0 + classification_target * (
                config.positive_weight - 1.0
            )
            binary_cross_entropy = (per_sample * class_weights).mean()
            regularization = 0.5 * config.classification_l2_weight * sum(
                jnp.square(layer["weight"]).sum() for layer in params
            )
            objective = binary_cross_entropy + regularization
            probability = jax.nn.sigmoid(logits)
            return objective, (probability, binary_cross_entropy, regularization)

        def pet_loss(
            params: Any,
            riskier_pet_features: Any,
            safer_pet_features: Any,
            pet_pair_weights: Any,
        ) -> tuple[Any, tuple[Any, ...]]:
            riskier_logits = _mlp(params, riskier_pet_features, jnp)[..., 0]
            safer_logits = _mlp(params, safer_pet_features, jnp)[..., 0]
            pet_margin = riskier_logits - safer_logits
            pair_loss = jax.nn.softplus(
                config.pet_ranking_margin_logits - pet_margin
            )
            pair_denominator = jnp.maximum(pet_pair_weights.sum(), 1.0)
            pet_ranking_loss = (
                pair_loss * pet_pair_weights
            ).sum() / pair_denominator
            regularization = 0.5 * config.pet_l2_weight * sum(
                jnp.square(layer["weight"]).sum() for layer in params
            )
            objective = config.pet_ranking_loss_weight * (
                pet_ranking_loss + regularization
            )
            return objective, (pet_ranking_loss, regularization, pet_margin)

        def update(
            params: Any,
            optimizer_state: Any,
            classification_features: Any,
            classification_target: Any,
            riskier_pet_features: Any,
            safer_pet_features: Any,
            pet_pair_weights: Any,
        ) -> tuple[Any, Any, Mapping[str, Any]]:
            (
                classification_objective,
                (probability, binary_cross_entropy, classification_regularization),
            ), classification_gradients = jax.value_and_grad(
                classification_loss, has_aux=True
            )(
                params["classification"],
                classification_features,
                classification_target,
            )
            (
                pet_objective,
                (pet_ranking_loss, pet_regularization, pet_margin),
            ), pet_gradients = jax.value_and_grad(pet_loss, has_aux=True)(
                params["pet"],
                riskier_pet_features,
                safer_pet_features,
                pet_pair_weights,
            )
            classification_updates, classification_optimizer_state = (
                classification_optimizer.update(
                    classification_gradients,
                    optimizer_state["classification"],
                    params["classification"],
                )
            )
            pet_updates, pet_optimizer_state = pet_optimizer.update(
                pet_gradients,
                optimizer_state["pet"],
                params["pet"],
            )
            params = {
                "classification": optax.apply_updates(
                    params["classification"], classification_updates
                ),
                "pet": optax.apply_updates(params["pet"], pet_updates),
            }
            optimizer_state = {
                "classification": classification_optimizer_state,
                "pet": pet_optimizer_state,
            }
            classification_gradient_norm = optax.tree.norm(
                classification_gradients
            )
            pet_gradient_norm = optax.tree.norm(pet_gradients)
            classification_update_norm = optax.tree.norm(classification_updates)
            pet_update_norm = optax.tree.norm(pet_updates)
            metrics = {
                "objective_loss": classification_objective + pet_objective,
                "classification_loss": binary_cross_entropy,
                "classification_regularization": classification_regularization,
                "pet_ranking_loss": pet_ranking_loss,
                "pet_regularization": pet_regularization,
                "brier_score": jnp.square(
                    probability - classification_target
                ).mean(),
                "classification_accuracy": (
                    (probability >= 0.5) == (classification_target >= 0.5)
                ).mean(),
                "pet_pair_accuracy": (pet_margin > 0.0).mean(),
                "pet_pair_mean_logit_margin": pet_margin.mean(),
                "classification_gradient_norm": classification_gradient_norm,
                "pet_gradient_norm": pet_gradient_norm,
                "gradient_norm": jnp.sqrt(
                    jnp.square(classification_gradient_norm)
                    + jnp.square(pet_gradient_norm)
                ),
                "classification_update_norm": classification_update_norm,
                "pet_update_norm": pet_update_norm,
                "update_norm": jnp.sqrt(
                    jnp.square(classification_update_norm)
                    + jnp.square(pet_update_norm)
                ),
            }
            return params, optimizer_state, metrics

        return update

    def update(
        self,
        classification_features: np.ndarray,
        classification_target: np.ndarray,
        riskier_pet_features: np.ndarray,
        safer_pet_features: np.ndarray,
        pet_pair_weights: np.ndarray,
    ) -> dict[str, float]:
        arrays = self._validate_training_batch(
            classification_features,
            classification_target,
            riskier_pet_features,
            safer_pet_features,
            pet_pair_weights,
        )
        self.params, self.optimizer_state, metrics = self._update(
            self.params,
            self.optimizer_state,
            *(
                self.jnp.asarray(value, self.jnp.float32)
                for value in (
                    self._prepare_features(arrays[0]),
                    arrays[1],
                    self._prepare_pet_features(arrays[2]),
                    self._prepare_pet_features(arrays[3]),
                    arrays[4],
                )
            ),
        )
        self.global_step += 1
        result = {
            key: float(np.asarray(value))
            for key, value in self.jax.device_get(metrics).items()
        }
        if not all(math.isfinite(value) for value in result.values()):
            raise RuntimeError("Joint long-horizon risk update is non-finite.")
        return result

    def predict_logits(
        self,
        features: np.ndarray,
        *,
        batch_size: int = 256,
    ) -> np.ndarray:
        values = self._validate_features(features)
        values = self._prepare_features(values)
        rows = []
        for offset in range(0, len(values), batch_size):
            logits = self._predict_classification_logits(
                self.params["classification"],
                self.jnp.asarray(values[offset : offset + batch_size]),
            )
            rows.append(np.asarray(self.jax.device_get(logits), np.float32))
        return np.concatenate(rows) if rows else np.zeros(0, np.float32)

    def predict(
        self,
        features: np.ndarray,
        *,
        batch_size: int = 256,
    ) -> np.ndarray:
        logits = self.predict_logits(features, batch_size=batch_size)
        return (1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))).astype(
            np.float32
        )

    def predict_pet_logits(
        self,
        features: np.ndarray,
        *,
        batch_size: int = 256,
    ) -> np.ndarray:
        values = self._prepare_pet_features(self._validate_features(features))
        rows = []
        for offset in range(0, len(values), batch_size):
            logits = self._predict_pet_logits(
                self.params["pet"],
                self.jnp.asarray(values[offset : offset + batch_size]),
            )
            rows.append(np.asarray(self.jax.device_get(logits), np.float32))
        return np.concatenate(rows) if rows else np.zeros(0, np.float32)

    def set_feature_normalization(
        self,
        classification_features: np.ndarray,
        pet_features: np.ndarray,
    ) -> None:
        if self.global_step:
            raise RuntimeError("Risk feature normalization must be frozen before updates.")
        classification = self._select_classification_features(
            self._validate_features(classification_features)
        )
        pet = self._select_pet_features(self._validate_features(pet_features))
        self.classification_feature_mean, self.classification_feature_std = (
            _normalization_statistics(classification)
        )
        self.pet_feature_mean, self.pet_feature_std = _normalization_statistics(pet)
        self.normalization_fitted = True

    def save_checkpoint(
        self,
        directory: Path,
        *,
        dependencies: Mapping[str, Any],
    ) -> dict[str, Any]:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": JOINT_LONG_HORIZON_RISK_HEAD_SCHEMA,
            "config": asdict(self.config),
            "params": self.jax.device_get(self.params),
            "optimizer_state": self.jax.device_get(self.optimizer_state),
            "normalization": {
                "classification_feature_mean": self.classification_feature_mean,
                "classification_feature_std": self.classification_feature_std,
                "pet_feature_mean": self.pet_feature_mean,
                "pet_feature_std": self.pet_feature_std,
                "fitted": self.normalization_fitted,
            },
            "global_step": self.global_step,
            "dependencies": dict(dependencies),
        }
        checkpoint = directory / "checkpoint.pkl"
        with checkpoint.open("wb") as handle:
            pickle.dump(payload, handle)
        manifest = {
            "schema_version": JOINT_LONG_HORIZON_RISK_HEAD_SCHEMA,
            "model_role": (
                "joint_plan_10_second_independent_adverse_response_probability_"
                "and_same_state_pet_ranking"
            ),
            "config": asdict(self.config),
            "global_step": self.global_step,
            "dependencies": dict(dependencies),
            "checkpoint_sha256": _sha256(checkpoint),
            "normalization_fitted": self.normalization_fitted,
            "normalization_semantics": (
                "gradient_seed_only_zscore_with_constant_features_scale_one"
            ),
            "approved_for_risk_scoring": False,
            "approved_for_collision_risk_decision": False,
            "approved_for_control": False,
        }
        (directory / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
        )
        return manifest

    @classmethod
    def restore(cls, directory: Path) -> "JointLongHorizonRiskTrainer":
        directory = Path(directory)
        checkpoint = directory / "checkpoint.pkl"
        with checkpoint.open("rb") as handle:
            payload = pickle.load(handle)
        manifest = json.loads(
            (directory / "manifest.json").read_text(encoding="utf-8")
        )
        if (
            payload.get("schema_version")
            != JOINT_LONG_HORIZON_RISK_HEAD_SCHEMA
            or manifest.get("schema_version")
            != JOINT_LONG_HORIZON_RISK_HEAD_SCHEMA
            or _sha256(checkpoint) != manifest.get("checkpoint_sha256")
        ):
            raise ValueError("Joint long-horizon risk checkpoint is incompatible.")
        config_data = dict(payload["config"])
        config_data["hidden_dimensions"] = tuple(config_data["hidden_dimensions"])
        config_data["pet_hidden_dimensions"] = tuple(
            config_data["pet_hidden_dimensions"]
        )
        instance = cls(JointLongHorizonRiskConfig(**config_data))
        instance.params = instance.jax.tree.map(
            instance.jnp.asarray, payload["params"]
        )
        instance.optimizer_state = instance.jax.tree.map(
            instance.jnp.asarray, payload["optimizer_state"]
        )
        normalization = payload["normalization"]
        instance.classification_feature_mean = np.asarray(
            normalization["classification_feature_mean"], np.float32
        )
        instance.classification_feature_std = np.asarray(
            normalization["classification_feature_std"], np.float32
        )
        instance.pet_feature_mean = np.asarray(
            normalization["pet_feature_mean"], np.float32
        )
        instance.pet_feature_std = np.asarray(
            normalization["pet_feature_std"], np.float32
        )
        instance.normalization_fitted = bool(normalization["fitted"])
        instance.global_step = int(payload["global_step"])
        return instance

    def _validate_training_batch(
        self,
        classification_features: np.ndarray,
        classification_target: np.ndarray,
        riskier_pet_features: np.ndarray,
        safer_pet_features: np.ndarray,
        pet_pair_weights: np.ndarray,
    ) -> tuple[np.ndarray, ...]:
        classification = self._validate_features(classification_features)
        riskier = self._validate_features(riskier_pet_features)
        safer = self._validate_features(safer_pet_features)
        target = np.asarray(classification_target, np.float32)
        weights = np.asarray(pet_pair_weights, np.float32)
        if (
            target.shape != (len(classification),)
            or weights.shape != (len(riskier),)
            or len(riskier) != len(safer)
            or not len(riskier)
            or not np.isfinite(target).all()
            or not np.isfinite(weights).all()
            or np.any((target < 0.0) | (target > 1.0))
            or np.any(weights <= 0.0)
        ):
            raise ValueError("Joint long-horizon risk training batch is invalid.")
        return classification, target, riskier, safer, weights

    def _validate_features(self, features: np.ndarray) -> np.ndarray:
        values = np.asarray(features, np.float32)
        if (
            values.ndim != 2
            or values.shape[1] != self.config.input_dimension
            or not np.isfinite(values).all()
        ):
            raise ValueError("Joint long-horizon risk features are invalid.")
        return values

    def _prepare_features(self, features: np.ndarray) -> np.ndarray:
        values = self._select_classification_features(features)
        values = (values - self.classification_feature_mean) / (
            self.classification_feature_std
        )
        return np.clip(
            values, -self.config.normalization_clip, self.config.normalization_clip
        ).astype(np.float32, copy=False)

    def _select_classification_features(self, features: np.ndarray) -> np.ndarray:
        values = np.asarray(features, np.float32)
        if self.config.input_feature_mode == "all":
            return values
        prepared = values.copy()
        prepared[:, : self.config.latent_dimension] = 0.0
        return prepared

    def _prepare_pet_features(self, features: np.ndarray) -> np.ndarray:
        values = self._select_pet_features(features)
        values = (values - self.pet_feature_mean) / self.pet_feature_std
        return np.clip(
            values, -self.config.normalization_clip, self.config.normalization_clip
        ).astype(np.float32, copy=False)

    def _select_pet_features(self, features: np.ndarray) -> np.ndarray:
        start = self.config.latent_dimension
        return np.asarray(
            features[:, start : start + self.config.plan_dimension], np.float32
        )


def _normalization_statistics(
    features: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(features, np.float64)
    if values.ndim != 2 or not len(values) or not np.isfinite(values).all():
        raise ValueError("Risk normalization features are invalid.")
    mean = values.mean(axis=0)
    std = values.std(axis=0)
    std = np.where(std >= 1.0e-6, std, 1.0)
    return mean.astype(np.float32), std.astype(np.float32)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


__all__ = [
    "JOINT_LONG_HORIZON_RISK_HEAD_SCHEMA",
    "JointLongHorizonRiskConfig",
    "JointLongHorizonRiskTrainer",
    "risk_head_inputs",
]
