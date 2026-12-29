from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
import pickle
from pathlib import Path
from typing import Any, Mapping, NamedTuple, Sequence

import numpy as np

from src.agents.roadside.actor_critic import (
    GUIDANCE_DIMENSION,
    RoadsideValueSupport,
    _init_mlp,
    _mlp,
    _official_twohot,
    guidance_vector,
)
from src.control.spatiotemporal_reservation import (
    RESERVATION_CANDIDATE_FEATURE_DIMENSION,
    ReservationPlanCandidate,
)
from src.models.vlm_planner import VLMGuidance


CHECKPOINT_SCHEMA = "roadside_reservation_actor_value_stack_v1"
FEATURE_SCHEMA = "reservation_plan_features_v1_16d"


@dataclass(frozen=True)
class ReservationActorCriticConfig:
    latent_dimension: int = 1536
    candidate_feature_dimension: int = RESERVATION_CANDIDATE_FEATURE_DIMENSION
    guidance_dimension: int = GUIDANCE_DIMENSION
    hidden_dimensions: tuple[int, ...] = (256, 256)
    actor_learning_rate: float = 3.0e-5
    value_learning_rate: float = 3.0e-5
    entropy_scale: float = 3.0e-4
    slow_value_tau: float = 0.01
    gradient_clip: float = 100.0

    def __post_init__(self) -> None:
        dimensions = (
            self.latent_dimension,
            self.candidate_feature_dimension,
            self.guidance_dimension,
            *self.hidden_dimensions,
        )
        if min(dimensions) <= 0:
            raise ValueError("Reservation Actor-Critic dimensions must be positive.")
        if self.candidate_feature_dimension != RESERVATION_CANDIDATE_FEATURE_DIMENSION:
            raise ValueError("Reservation candidate feature schema is incompatible.")
        if min(self.actor_learning_rate, self.value_learning_rate, self.gradient_clip) <= 0.0:
            raise ValueError("Reservation optimizer values must be positive.")
        if not 0.0 <= self.entropy_scale or not 0.0 < self.slow_value_tau <= 1.0:
            raise ValueError("Reservation entropy or slow-value configuration is invalid.")


class ReservationActorCriticBatch(NamedTuple):
    latent: Any
    guidance: Any
    candidate_features: Any
    action_mask: Any
    selected_action: Any
    raw_value_target: Any
    normalized_advantage: Any


def init_reservation_actor_critic_params(
    key: Any,
    config: ReservationActorCriticConfig,
    *,
    jax: Any,
    jnp: Any,
) -> dict[str, Any]:
    actor_key, value_key = jax.random.split(key)
    state_dimension = config.latent_dimension + config.guidance_dimension
    return {
        "actor": _init_mlp(
            actor_key,
            (
                state_dimension + config.candidate_feature_dimension,
                *config.hidden_dimensions,
                1,
            ),
            final_scale=0.01,
            jax=jax,
            jnp=jnp,
        ),
        "value": _init_mlp(
            value_key,
            (state_dimension, *config.hidden_dimensions, 255),
            final_scale=0.0,
            jax=jax,
            jnp=jnp,
        ),
    }


def reservation_actor_critic_outputs(
    params: Mapping[str, Any],
    batch: ReservationActorCriticBatch,
    support: RoadsideValueSupport,
    *,
    jax: Any,
    jnp: Any,
) -> dict[str, Any]:
    state = jnp.concatenate([batch.latent, batch.guidance], axis=-1)
    candidate_count = batch.candidate_features.shape[1]
    expanded_state = jnp.broadcast_to(
        state[:, None, :], (state.shape[0], candidate_count, state.shape[-1])
    )
    actor_input = jnp.concatenate([expanded_state, batch.candidate_features], axis=-1)
    actor_logits = _mlp(params["actor"], actor_input, jnp)[..., 0]
    action_mask = jnp.asarray(batch.action_mask, dtype=bool)
    legal_count = action_mask.sum(-1)
    masked_logits = jnp.where(action_mask, actor_logits, -1.0e30)
    probabilities = jax.nn.softmax(masked_logits, axis=-1)
    probabilities = jnp.where(action_mask, probabilities, 0.0)
    probabilities = probabilities / jnp.maximum(
        probabilities.sum(-1, keepdims=True), 1.0e-8
    )
    value_logits = _mlp(params["value"], state, jnp)
    value_distribution = _official_twohot(value_logits, support, jnp)
    return {
        "actor_logits": actor_logits,
        "masked_actor_logits": masked_logits,
        "action_probability": probabilities,
        "value_logits": value_logits,
        "raw_value_prediction": value_distribution.pred(),
        "legal_action_count": legal_count,
    }


class ReservationActorCriticTrainer:
    def __init__(
        self,
        config: ReservationActorCriticConfig,
        support: RoadsideValueSupport,
        *,
        seed: int = 0,
    ) -> None:
        import jax
        import jax.numpy as jnp
        import optax

        if support.bins != 255:
            raise ValueError("Reservation Value head requires the official 255-bin support.")
        self.jax, self.jnp, self.optax = jax, jnp, optax
        self.config, self.support = config, support
        self.rng = jax.random.PRNGKey(seed)
        self.rng, init_key = jax.random.split(self.rng)
        params = init_reservation_actor_critic_params(
            init_key, config, jax=jax, jnp=jnp
        )
        self.actor_params = params["actor"]
        self.value_params = params["value"]
        self.slow_value_params = jax.tree.map(
            lambda value: value.copy(), self.value_params
        )
        self.actor_optimizer = optax.chain(
            optax.clip_by_global_norm(config.gradient_clip),
            optax.adam(config.actor_learning_rate),
        )
        self.value_optimizer = optax.chain(
            optax.clip_by_global_norm(config.gradient_clip),
            optax.adam(config.value_learning_rate),
        )
        self.actor_optimizer_state = self.actor_optimizer.init(self.actor_params)
        self.value_optimizer_state = self.value_optimizer.init(self.value_params)
        self.global_step = 0
        self._update = jax.jit(self._build_update())

    def _build_update(self):
        jax, jnp, optax = self.jax, self.jnp, self.optax
        config, support = self.config, self.support
        actor_optimizer, value_optimizer = self.actor_optimizer, self.value_optimizer

        def actor_loss(actor_params: Any, value_params: Any, batch: ReservationActorCriticBatch):
            outputs = reservation_actor_critic_outputs(
                {"actor": actor_params, "value": value_params},
                batch,
                support,
                jax=jax,
                jnp=jnp,
            )
            selected = jnp.asarray(batch.selected_action, dtype=jnp.float32)
            log_probability = (
                jax.nn.log_softmax(outputs["masked_actor_logits"], -1) * selected
            ).sum(-1)
            entropy = -(
                outputs["action_probability"]
                * jnp.log(jnp.maximum(outputs["action_probability"], 1.0e-8))
            ).sum(-1)
            advantage = jax.lax.stop_gradient(
                jnp.asarray(batch.normalized_advantage, jnp.float32)
            )
            loss = -(
                log_probability * advantage + config.entropy_scale * entropy
            ).mean()
            return loss, (outputs, entropy.mean())

        def value_loss(value_params: Any, actor_params: Any, batch: ReservationActorCriticBatch):
            outputs = reservation_actor_critic_outputs(
                {"actor": actor_params, "value": value_params},
                batch,
                support,
                jax=jax,
                jnp=jnp,
            )
            distribution = _official_twohot(outputs["value_logits"], support, jnp)
            target = jax.lax.stop_gradient(
                jnp.asarray(batch.raw_value_target, jnp.float32)
            )
            return distribution.loss(target).mean(), outputs

        def update(
            actor_params: Any,
            value_params: Any,
            slow_value_params: Any,
            actor_optimizer_state: Any,
            value_optimizer_state: Any,
            batch: ReservationActorCriticBatch,
        ):
            (actor_loss_value, (actor_outputs, entropy)), actor_gradients = (
                jax.value_and_grad(actor_loss, has_aux=True)(
                    actor_params, value_params, batch
                )
            )
            (value_loss_value, value_outputs), value_gradients = (
                jax.value_and_grad(value_loss, has_aux=True)(
                    value_params, actor_params, batch
                )
            )
            actor_updates, actor_optimizer_state = actor_optimizer.update(
                actor_gradients, actor_optimizer_state, actor_params
            )
            value_updates, value_optimizer_state = value_optimizer.update(
                value_gradients, value_optimizer_state, value_params
            )
            actor_params = optax.apply_updates(actor_params, actor_updates)
            value_params = optax.apply_updates(value_params, value_updates)
            slow_value_params = jax.tree.map(
                lambda slow, online: (1.0 - config.slow_value_tau) * slow
                + config.slow_value_tau * online,
                slow_value_params,
                value_params,
            )
            metrics = {
                "actor_loss": actor_loss_value,
                "value_distribution_loss": value_loss_value,
                "actor_entropy": entropy,
                "actor_gradient_norm": optax.tree.norm(actor_gradients),
                "value_gradient_norm": optax.tree.norm(value_gradients),
                "actor_update_norm": optax.tree.norm(actor_updates),
                "value_update_norm": optax.tree.norm(value_updates),
                "raw_value_mae": jnp.abs(
                    value_outputs["raw_value_prediction"] - batch.raw_value_target
                ).mean(),
                "illegal_action_probability": (
                    actor_outputs["action_probability"] * (1.0 - batch.action_mask)
                ).sum(),
                "no_legal_action_count": (
                    actor_outputs["legal_action_count"] == 0
                ).sum(),
            }
            return (
                actor_params,
                value_params,
                slow_value_params,
                actor_optimizer_state,
                value_optimizer_state,
                metrics,
            )

        return update

    def update(self, batch: ReservationActorCriticBatch) -> dict[str, float]:
        self._validate_batch(batch)
        (
            self.actor_params,
            self.value_params,
            self.slow_value_params,
            self.actor_optimizer_state,
            self.value_optimizer_state,
            metrics,
        ) = self._update(
            self.actor_params,
            self.value_params,
            self.slow_value_params,
            self.actor_optimizer_state,
            self.value_optimizer_state,
            self._device_batch(batch),
        )
        self.global_step += 1
        result = {
            key: float(np.asarray(value))
            for key, value in self.jax.device_get(metrics).items()
        }
        if not all(math.isfinite(value) for value in result.values()):
            raise RuntimeError("Reservation Actor-Critic produced NaN or Inf.")
        return result

    def outputs(self, batch: ReservationActorCriticBatch) -> dict[str, np.ndarray]:
        self._validate_batch(batch)
        output = reservation_actor_critic_outputs(
            {"actor": self.actor_params, "value": self.value_params},
            self._device_batch(batch),
            self.support,
            jax=self.jax,
            jnp=self.jnp,
        )
        return {
            key: np.asarray(self.jax.device_get(value)) for key, value in output.items()
        }

    def evaluate(self, batch: ReservationActorCriticBatch) -> dict[str, float]:
        self._validate_batch(batch)
        device = self._device_batch(batch)
        output = reservation_actor_critic_outputs(
            {"actor": self.actor_params, "value": self.value_params},
            device,
            self.support,
            jax=self.jax,
            jnp=self.jnp,
        )
        distribution = _official_twohot(output["value_logits"], self.support, self.jnp)
        probability = output["action_probability"]
        entropy = -(
            probability * self.jnp.log(self.jnp.maximum(probability, 1.0e-8))
        ).sum(-1)
        predicted_action = self.jnp.argmax(probability, axis=-1)
        behavior_action = self.jnp.argmax(device.selected_action, axis=-1)
        multi_choice = output["legal_action_count"] > 1
        multi_choice_count = self.jnp.maximum(multi_choice.sum(), 1)
        metrics = {
            "value_distribution_loss": distribution.loss(
                device.raw_value_target
            ).mean(),
            "raw_value_mae": self.jnp.abs(
                output["raw_value_prediction"] - device.raw_value_target
            ).mean(),
            "actor_entropy": entropy.mean(),
            "illegal_action_probability": (
                probability * (1.0 - device.action_mask)
            ).sum(),
            "selected_action_probability": (
                probability * device.selected_action
            ).sum(-1).mean(),
            "behavior_action_accuracy": (
                predicted_action == behavior_action
            ).mean(),
            "multi_choice_behavior_action_accuracy": (
                ((predicted_action == behavior_action) & multi_choice).sum()
                / multi_choice_count
            ),
            "multi_choice_sample_count": multi_choice.sum(),
        }
        return {
            key: float(np.asarray(value))
            for key, value in self.jax.device_get(metrics).items()
        }

    def score_candidates(
        self,
        *,
        rssm_latent: np.ndarray,
        candidates: Sequence[ReservationPlanCandidate],
        guidance: VLMGuidance,
    ) -> dict[str, float]:
        if not candidates or any(not item.feasible for item in candidates):
            raise ValueError("Only non-empty, feasible reservation candidates may be scored.")
        features = np.asarray(
            [[item.feature_vector for item in candidates]], np.float32
        )
        mask = np.ones((1, len(candidates)), np.float32)
        selected = np.zeros_like(mask)
        selected[0, 0] = 1.0
        batch = ReservationActorCriticBatch(
            np.asarray(rssm_latent, np.float32).reshape(1, -1),
            guidance_vector(guidance).reshape(1, -1),
            features,
            mask,
            selected,
            np.zeros((1,), np.float32),
            np.zeros((1,), np.float32),
        )
        logits = self.outputs(batch)["actor_logits"][0]
        return {
            candidate.candidate_id: float(logit)
            for candidate, logit in zip(candidates, logits)
        }

    def save_checkpoint(
        self, directory: Path, *, dependencies: Mapping[str, str]
    ) -> dict[str, Any]:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": CHECKPOINT_SCHEMA,
            "feature_schema": FEATURE_SCHEMA,
            "config": asdict(self.config),
            "support": asdict(self.support),
            "actor_params": self.jax.device_get(self.actor_params),
            "value_params": self.jax.device_get(self.value_params),
            "slow_value_params": self.jax.device_get(self.slow_value_params),
            "actor_optimizer_state": self.jax.device_get(self.actor_optimizer_state),
            "value_optimizer_state": self.jax.device_get(self.value_optimizer_state),
            "rng": self.jax.device_get(self.rng),
            "global_step": self.global_step,
            "dependencies": dict(dependencies),
        }
        checkpoint = directory / "checkpoint.pkl"
        with checkpoint.open("wb") as handle:
            pickle.dump(payload, handle)
        manifest = {
            "schema_version": CHECKPOINT_SCHEMA,
            "feature_schema": FEATURE_SCHEMA,
            "checkpoint_sha256": _sha256(checkpoint),
            "global_step": self.global_step,
            "support": asdict(self.support),
            "dependencies": dict(dependencies),
            "approved_for_control": False,
        }
        (directory / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
        )
        return manifest

    @classmethod
    def restore(
        cls,
        directory: Path,
        *,
        expected_support: RoadsideValueSupport,
    ) -> "ReservationActorCriticTrainer":
        directory = Path(directory)
        manifest = json.loads(
            (directory / "manifest.json").read_text(encoding="utf-8")
        )
        checkpoint = directory / "checkpoint.pkl"
        if (
            manifest.get("schema_version") != CHECKPOINT_SCHEMA
            or manifest.get("feature_schema") != FEATURE_SCHEMA
            or _sha256(checkpoint) != manifest.get("checkpoint_sha256")
        ):
            raise ValueError("Reservation Actor checkpoint schema or hash mismatch.")
        with checkpoint.open("rb") as handle:
            payload = pickle.load(handle)
        if payload.get("support") != asdict(expected_support):
            raise ValueError("Reservation value support metadata mismatch.")
        config_data = dict(payload["config"])
        config_data["hidden_dimensions"] = tuple(config_data["hidden_dimensions"])
        trainer = cls(ReservationActorCriticConfig(**config_data), expected_support)
        for name in (
            "actor_params",
            "value_params",
            "slow_value_params",
            "actor_optimizer_state",
            "value_optimizer_state",
            "rng",
        ):
            setattr(
                trainer,
                name,
                trainer.jax.tree.map(trainer.jnp.asarray, payload[name]),
            )
        trainer.global_step = int(payload["global_step"])
        return trainer

    def _validate_batch(self, batch: ReservationActorCriticBatch) -> None:
        latent = np.asarray(batch.latent)
        guidance = np.asarray(batch.guidance)
        features = np.asarray(batch.candidate_features)
        mask = np.asarray(batch.action_mask)
        selected = np.asarray(batch.selected_action)
        if latent.ndim != 2 or latent.shape[-1] != self.config.latent_dimension:
            raise ValueError("Reservation latent batch shape is invalid.")
        if guidance.shape != (latent.shape[0], self.config.guidance_dimension):
            raise ValueError("Reservation guidance batch shape is invalid.")
        if features.ndim != 3 or features.shape[0] != latent.shape[0] or (
            features.shape[-1] != self.config.candidate_feature_dimension
        ):
            raise ValueError("Reservation candidate feature batch shape is invalid.")
        if mask.shape != features.shape[:2] or selected.shape != mask.shape:
            raise ValueError("Reservation action mask or selection shape is invalid.")
        if np.any(mask.sum(-1) == 0):
            raise ValueError("Every reservation state needs at least one legal candidate.")
        if np.any(selected * (1.0 - mask)):
            raise ValueError("Reservation behavior action is illegal under its mask.")
        if not np.allclose(selected.sum(-1), 1.0):
            raise ValueError("Reservation selected_action must be one-hot.")

    def _device_batch(
        self, batch: ReservationActorCriticBatch
    ) -> ReservationActorCriticBatch:
        return ReservationActorCriticBatch(
            *(self.jnp.asarray(value, dtype=self.jnp.float32) for value in batch)
        )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
