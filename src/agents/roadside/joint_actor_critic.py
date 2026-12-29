from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
import pickle
from pathlib import Path
from typing import Any, Mapping, NamedTuple

import numpy as np

from src.agents.roadside.actor_critic import (
    GUIDANCE_DIMENSION,
    RoadsideValueSupport,
    _init_mlp,
    _mlp,
    _official_twohot,
)
from src.models.vlm_planner import VLMGuidance


JOINT_ACTOR_CHECKPOINT_SCHEMA = "roadside_joint_continuous_actor_value_v1"
JOINT_ACTION_FIELDS_PER_ICV = 4
JOINT_GUIDANCE_FIELDS = (
    "minimum_ttc_delta",
    "minimum_pet_delta",
    "collision_threshold_multiplier",
    "confidence",
    "throughput_reward_multiplier",
    "delay_reward_multiplier",
    "safety_reward_multiplier",
    "coordination_stability_reward_multiplier",
)


def joint_guidance_vector(guidance: VLMGuidance) -> np.ndarray:
    """Encode slow-system guidance without retaining virtual-phase semantics."""

    rewards = guidance.reward_multipliers
    return np.asarray(
        [
            guidance.minimum_ttc_delta,
            guidance.minimum_pet_delta,
            guidance.collision_threshold_multiplier,
            guidance.confidence,
            float(rewards.get("throughput", 1.0)),
            float(rewards.get("delay", 1.0)),
            float(rewards.get("safety", 1.0)),
            float(rewards.get("coordination_stability", 1.0)),
        ],
        dtype=np.float32,
    )


@dataclass(frozen=True)
class JointActorCriticConfig:
    latent_dimension: int = 1536
    maximum_icvs: int = 32
    action_fields_per_icv: int = JOINT_ACTION_FIELDS_PER_ICV
    guidance_dimension: int = GUIDANCE_DIMENSION
    hidden_dimensions: tuple[int, ...] = (256, 256)
    actor_learning_rate: float = 3.0e-5
    value_learning_rate: float = 3.0e-5
    entropy_scale: float = 3.0e-4
    slow_value_tau: float = 0.01
    gradient_clip: float = 100.0
    minimum_standard_deviation: float = 0.03
    maximum_standard_deviation: float = 0.35
    maximum_advantage_weight: float = 20.0
    actor_field_loss_weights: tuple[float, ...] = (1.0, 2.0, 3.0, 0.1)
    causal_continuity_input: bool = False
    separate_continuity_residual_head: bool = False
    bounded_continuity_residual: bool = False
    continuity_maximum_delta_by_field: tuple[float, ...] = (
        0.05,
        0.03,
        0.15,
        0.05,
    )
    continuity_logit_epsilon: float = 0.005
    continuity_planning_horizon_seconds: float = 30.0

    def __post_init__(self) -> None:
        dimensions = (
            self.latent_dimension,
            self.maximum_icvs,
            self.action_fields_per_icv,
            self.guidance_dimension,
            *self.hidden_dimensions,
        )
        if min(dimensions) <= 0:
            raise ValueError("Joint Actor-Critic dimensions must be positive.")
        if self.action_fields_per_icv != JOINT_ACTION_FIELDS_PER_ICV:
            raise ValueError("Joint action field schema is incompatible.")
        if (
            len(self.actor_field_loss_weights) != self.action_fields_per_icv
            or min(self.actor_field_loss_weights) <= 0.0
        ):
            raise ValueError("Joint Actor field-loss weights are invalid.")
        if not 0.0 < self.continuity_logit_epsilon < 0.5:
            raise ValueError("Joint Actor continuity epsilon is invalid.")
        if self.separate_continuity_residual_head and not self.causal_continuity_input:
            raise ValueError(
                "Joint Actor residual head requires causal continuity input."
            )
        if self.bounded_continuity_residual and not (
            self.causal_continuity_input and self.separate_continuity_residual_head
        ):
            raise ValueError(
                "Joint Actor bounded residual requires a separate causal head."
            )
        if (
            len(self.continuity_maximum_delta_by_field) != self.action_fields_per_icv
            or min(self.continuity_maximum_delta_by_field) <= 0.0
            or max(self.continuity_maximum_delta_by_field) > 1.0
        ):
            raise ValueError("Joint Actor continuity delta bounds are invalid.")
        if self.continuity_planning_horizon_seconds <= 0.0:
            raise ValueError("Joint Actor continuity horizon is invalid.")
        if (
            min(
                self.actor_learning_rate,
                self.value_learning_rate,
                self.gradient_clip,
                self.minimum_standard_deviation,
                self.maximum_advantage_weight,
            )
            <= 0.0
        ):
            raise ValueError("Joint Actor-Critic optimizer values must be positive.")
        if self.minimum_standard_deviation > self.maximum_standard_deviation:
            raise ValueError("Joint Actor standard-deviation bounds are invalid.")
        if not 0.0 <= self.entropy_scale or not 0.0 < self.slow_value_tau <= 1.0:
            raise ValueError("Joint Actor entropy/slow-value configuration is invalid.")

    @property
    def action_dimension(self) -> int:
        return self.maximum_icvs * self.action_fields_per_icv


class JointActorCriticBatch(NamedTuple):
    latent: Any
    guidance: Any
    slot_mask: Any
    behavior_action: Any
    raw_value_target: Any
    normalized_advantage: Any
    continuity_action: Any
    continuity_slot_mask: Any


def init_joint_actor_critic_params(
    key: Any,
    config: JointActorCriticConfig,
    *,
    jax: Any,
    jnp: Any,
) -> dict[str, Any]:
    actor_key, value_key = jax.random.split(key)
    state_dimension = config.latent_dimension + config.guidance_dimension
    if config.causal_continuity_input:
        state_dimension += config.action_dimension + config.maximum_icvs
    # New slots need an absolute action while persistent slots need a
    # correction around their last projected action. Separate heads prevent
    # those two targets from competing in the same output logits.
    actor_head_count = 3 if config.separate_continuity_residual_head else 2
    actor_dimension = actor_head_count * config.action_dimension
    return {
        "actor": _init_mlp(
            actor_key,
            (state_dimension, *config.hidden_dimensions, actor_dimension),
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


def joint_actor_critic_outputs(
    params: Mapping[str, Any],
    batch: JointActorCriticBatch,
    config: JointActorCriticConfig,
    support: RoadsideValueSupport,
    *,
    jax: Any,
    jnp: Any,
) -> dict[str, Any]:
    continuity_action = jnp.clip(
        jnp.asarray(batch.continuity_action, jnp.float32), 0.0, 1.0
    )
    continuity_slot_mask = jnp.asarray(batch.continuity_slot_mask, jnp.float32)
    state_parts = [batch.latent, batch.guidance]
    if config.causal_continuity_input:
        state_parts.extend((continuity_action, continuity_slot_mask))
    state = jnp.concatenate(state_parts, axis=-1)
    actor_raw = _mlp(params["actor"], state, jnp)
    if config.separate_continuity_residual_head:
        raw_generated_mean, raw_residual_mean, raw_scale = jnp.split(
            actor_raw, 3, axis=-1
        )
    else:
        raw_generated_mean, raw_scale = jnp.split(actor_raw, 2, axis=-1)
        raw_residual_mean = raw_generated_mean
    action_mean = jax.nn.sigmoid(raw_generated_mean)
    scale_fraction = jax.nn.sigmoid(raw_scale)
    action_standard_deviation = config.minimum_standard_deviation + scale_fraction * (
        config.maximum_standard_deviation - config.minimum_standard_deviation
    )
    slot_mask = jnp.asarray(batch.slot_mask, jnp.float32)
    field_mask = jnp.repeat(slot_mask, config.action_fields_per_icv, axis=-1)
    action_mean = action_mean * field_mask
    action_standard_deviation = action_standard_deviation * field_mask
    continuity_field_mask = jnp.repeat(
        continuity_slot_mask, config.action_fields_per_icv, axis=-1
    )
    generated_action_mean = action_mean
    if config.causal_continuity_input:
        if config.bounded_continuity_residual:
            maximum_delta = jnp.tile(
                jnp.asarray(config.continuity_maximum_delta_by_field, jnp.float32),
                config.maximum_icvs,
            )
            residual_action_mean = jnp.clip(
                continuity_action
                + maximum_delta[None, :] * jnp.tanh(raw_residual_mean),
                0.0,
                1.0,
            )
        else:
            epsilon = config.continuity_logit_epsilon
            clipped_continuity = jnp.clip(continuity_action, epsilon, 1.0 - epsilon)
            continuity_logit = jnp.log(clipped_continuity) - jnp.log1p(
                -clipped_continuity
            )
            residual_action_mean = jax.nn.sigmoid(continuity_logit + raw_residual_mean)
        action_mean = (
            continuity_field_mask * residual_action_mean
            + (1.0 - continuity_field_mask) * generated_action_mean
        ) * field_mask
    value_logits = _mlp(params["value"], state, jnp)
    value_distribution = _official_twohot(value_logits, support, jnp)
    return {
        "action_mean_logits": (
            continuity_field_mask * raw_residual_mean
            + (1.0 - continuity_field_mask) * raw_generated_mean
        ),
        "generated_action_mean_logits": raw_generated_mean,
        "residual_action_mean_logits": raw_residual_mean,
        "generated_action_mean": generated_action_mean,
        "action_mean": action_mean,
        "action_standard_deviation": action_standard_deviation,
        "field_mask": field_mask,
        "continuity_field_mask": continuity_field_mask,
        "learned_field_mask": field_mask,
        "value_logits": value_logits,
        "raw_value_prediction": value_distribution.pred(),
        "active_slot_count": slot_mask.sum(-1),
    }


def _slot_advantage_weights(
    normalized_advantage: Any,
    slot_mask: Any,
    config: JointActorCriticConfig,
    *,
    jnp: Any,
) -> Any:
    advantage = jnp.asarray(normalized_advantage, jnp.float32)
    if advantage.ndim == 1:
        advantage = jnp.broadcast_to(
            advantage[:, None], (advantage.shape[0], config.maximum_icvs)
        )
    weight = jnp.exp(jnp.clip(advantage, -5.0, 5.0))
    weight = jnp.minimum(weight, config.maximum_advantage_weight)
    active_mask = jnp.asarray(slot_mask, jnp.float32)
    active_mean = (weight * active_mask).sum() / jnp.maximum(active_mask.sum(), 1.0)
    return weight / jnp.maximum(active_mean, 1.0e-6)


class JointActorCriticTrainer:
    """Advantage-weighted continuous Actor plus Dreamer two-hot Critic."""

    def __init__(
        self,
        config: JointActorCriticConfig,
        support: RoadsideValueSupport,
        *,
        seed: int = 0,
    ) -> None:
        import jax
        import jax.numpy as jnp
        import optax

        if support.bins != 255:
            raise ValueError("Joint Value head requires the official 255-bin support.")
        self.jax, self.jnp, self.optax = jax, jnp, optax
        self.config, self.support = config, support
        self.rng = jax.random.PRNGKey(seed)
        self.rng, init_key = jax.random.split(self.rng)
        params = init_joint_actor_critic_params(init_key, config, jax=jax, jnp=jnp)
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

        def actor_loss(
            actor_params: Any,
            value_params: Any,
            batch: JointActorCriticBatch,
        ):
            outputs = joint_actor_critic_outputs(
                {"actor": actor_params, "value": value_params},
                batch,
                config,
                support,
                jax=jax,
                jnp=jnp,
            )
            behavior = jnp.clip(
                jnp.asarray(batch.behavior_action, jnp.float32), 0.0, 1.0
            )
            mask = outputs["field_mask"]
            standard_deviation = jnp.maximum(
                outputs["action_standard_deviation"],
                config.minimum_standard_deviation,
            )
            standardized = (behavior - outputs["action_mean"]) / standard_deviation
            gaussian_nll = 0.5 * (
                standardized * standardized
                + 2.0 * jnp.log(standard_deviation)
                + math.log(2.0 * math.pi)
            )
            field_indices = jnp.arange(config.action_dimension) % (
                config.action_fields_per_icv
            )
            speed_field = field_indices == 2
            probability = jnp.clip(outputs["action_mean"], 1.0e-6, 1.0 - 1.0e-6)
            binary_speed_nll = -(
                behavior * jnp.log(probability)
                + (1.0 - behavior) * jnp.log1p(-probability)
            )
            per_field_nll = jnp.where(
                speed_field[None, :], binary_speed_nll, gaussian_nll
            )
            field_weights = jnp.asarray(config.actor_field_loss_weights, jnp.float32)[
                field_indices
            ]
            weighted_mask = mask * field_weights[None, :]
            entropy_per_field = 0.5 * jnp.log(
                2.0 * math.pi * math.e * standard_deviation * standard_deviation
            )
            bernoulli_probability = probability
            bernoulli_entropy = -(
                bernoulli_probability
                * jnp.log(jnp.maximum(bernoulli_probability, 1.0e-6))
                + (1.0 - bernoulli_probability)
                * jnp.log(jnp.maximum(1.0 - bernoulli_probability, 1.0e-6))
            )
            per_field_entropy = jnp.where(
                speed_field[None, :], bernoulli_entropy, entropy_per_field
            )
            slot_advantage_weight = jax.lax.stop_gradient(
                _slot_advantage_weights(
                    batch.normalized_advantage,
                    batch.slot_mask,
                    config,
                    jnp=jnp,
                )
            )
            weighted_advantage = jnp.repeat(
                slot_advantage_weight,
                config.action_fields_per_icv,
                axis=-1,
            )
            objective = weighted_advantage * (
                per_field_nll - config.entropy_scale * per_field_entropy
            )
            continuity_weight = weighted_mask * outputs["continuity_field_mask"]
            new_slot_weight = weighted_mask * (1.0 - outputs["continuity_field_mask"])
            continuity_available = (continuity_weight.sum() > 0).astype(jnp.float32)
            new_slot_available = (new_slot_weight.sum() > 0).astype(jnp.float32)
            continuity_loss = (continuity_weight * objective).sum() / jnp.maximum(
                continuity_weight.sum(), 1.0
            )
            new_slot_loss = (new_slot_weight * objective).sum() / jnp.maximum(
                new_slot_weight.sum(), 1.0
            )
            loss = (
                continuity_available * continuity_loss
                + new_slot_available * new_slot_loss
            ) / jnp.maximum(continuity_available + new_slot_available, 1.0)
            mean_entropy = (per_field_entropy * mask).sum() / jnp.maximum(
                mask.sum(), 1.0
            )
            return loss, (
                outputs,
                mean_entropy,
                continuity_loss,
                new_slot_loss,
            )

        def value_loss(
            value_params: Any,
            actor_params: Any,
            batch: JointActorCriticBatch,
        ):
            outputs = joint_actor_critic_outputs(
                {"actor": actor_params, "value": value_params},
                batch,
                config,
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
            batch: JointActorCriticBatch,
        ):
            (
                (
                    actor_loss_value,
                    (
                        actor_outputs,
                        entropy,
                        continuity_actor_loss,
                        new_slot_actor_loss,
                    ),
                ),
                actor_gradients,
            ) = jax.value_and_grad(actor_loss, has_aux=True)(
                actor_params, value_params, batch
            )
            (value_loss_value, value_outputs), value_gradients = jax.value_and_grad(
                value_loss, has_aux=True
            )(value_params, actor_params, batch)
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
                "continuity_actor_loss": continuity_actor_loss,
                "new_slot_actor_loss": new_slot_actor_loss,
                "actor_gradient_norm": optax.tree.norm(actor_gradients),
                "value_gradient_norm": optax.tree.norm(value_gradients),
                "actor_update_norm": optax.tree.norm(actor_updates),
                "value_update_norm": optax.tree.norm(value_updates),
                "raw_value_mae": jnp.abs(
                    value_outputs["raw_value_prediction"] - batch.raw_value_target
                ).mean(),
                "masked_action_leakage": (
                    jnp.abs(actor_outputs["action_mean"])
                    * (1.0 - actor_outputs["field_mask"])
                ).sum(),
                "empty_sample_count": (actor_outputs["active_slot_count"] == 0).sum(),
                "continuity_slot_count": (
                    actor_outputs["continuity_field_mask"].sum()
                    / config.action_fields_per_icv
                ),
                "learned_slot_count": (
                    actor_outputs["learned_field_mask"].sum()
                    / config.action_fields_per_icv
                ),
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

    def update(self, batch: JointActorCriticBatch) -> dict[str, float]:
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
            raise RuntimeError("Joint Actor-Critic produced NaN or Inf.")
        return result

    def outputs(self, batch: JointActorCriticBatch) -> dict[str, np.ndarray]:
        self._validate_batch(batch)
        result = joint_actor_critic_outputs(
            {"actor": self.actor_params, "value": self.value_params},
            self._device_batch(batch),
            self.config,
            self.support,
            jax=self.jax,
            jnp=self.jnp,
        )
        return {
            key: np.asarray(self.jax.device_get(value)) for key, value in result.items()
        }

    def evaluate(self, batch: JointActorCriticBatch) -> dict[str, float]:
        self._validate_batch(batch)
        device = self._device_batch(batch)
        output = joint_actor_critic_outputs(
            {"actor": self.actor_params, "value": self.value_params},
            device,
            self.config,
            self.support,
            jax=self.jax,
            jnp=self.jnp,
        )
        distribution = _official_twohot(output["value_logits"], self.support, self.jnp)
        error = self.jnp.abs(output["action_mean"] - device.behavior_action)
        mask = output["field_mask"]
        denominator = self.jnp.maximum(mask.sum(), 1.0)
        reshaped_error = error.reshape(
            (-1, self.config.maximum_icvs, self.config.action_fields_per_icv)
        )
        slot_mask = device.slot_mask[..., None]
        continuity_slot_mask = device.continuity_slot_mask[..., None]
        new_slot_mask = slot_mask * (1.0 - continuity_slot_mask)
        advantage_weight = _slot_advantage_weights(
            device.normalized_advantage,
            device.slot_mask,
            self.config,
            jnp=self.jnp,
        )
        advantage_slot_weight = slot_mask * advantage_weight[..., None]
        advantage_continuity_weight = continuity_slot_mask * advantage_weight[..., None]
        advantage_new_slot_weight = new_slot_mask * advantage_weight[..., None]
        per_field_denominator = self.jnp.maximum(slot_mask.sum(), 1.0)
        field_mae = (reshaped_error * slot_mask).sum((0, 1)) / (per_field_denominator)
        advantage_field_mae = (reshaped_error * advantage_slot_weight).sum(
            (0, 1)
        ) / self.jnp.maximum(advantage_slot_weight.sum(), 1.0)
        continuity_denominator = self.jnp.maximum(continuity_slot_mask.sum(), 1.0)
        continuity_field_mae = (reshaped_error * continuity_slot_mask).sum(
            (0, 1)
        ) / continuity_denominator
        advantage_continuity_field_mae = (
            reshaped_error * advantage_continuity_weight
        ).sum((0, 1)) / self.jnp.maximum(advantage_continuity_weight.sum(), 1.0)
        new_slot_denominator = self.jnp.maximum(new_slot_mask.sum(), 1.0)
        new_slot_field_mae = (reshaped_error * new_slot_mask).sum(
            (0, 1)
        ) / new_slot_denominator
        advantage_new_slot_field_mae = (reshaped_error * advantage_new_slot_weight).sum(
            (0, 1)
        ) / self.jnp.maximum(advantage_new_slot_weight.sum(), 1.0)
        continuity_available = (continuity_slot_mask.sum() > 0).astype(self.jnp.float32)
        new_slot_available = (new_slot_mask.sum() > 0).astype(self.jnp.float32)
        continuity_timing_action_mae = (
            0.25 * continuity_field_mae[1] + 0.75 * continuity_field_mae[2]
        )
        new_slot_timing_action_mae = (
            0.25 * new_slot_field_mae[1] + 0.75 * new_slot_field_mae[2]
        )
        advantage_timing_action_mae = (
            0.25 * advantage_field_mae[1] + 0.75 * advantage_field_mae[2]
        )
        advantage_continuity_timing_action_mae = (
            0.25 * advantage_continuity_field_mae[1]
            + 0.75 * advantage_continuity_field_mae[2]
        )
        advantage_new_slot_timing_action_mae = (
            0.25 * advantage_new_slot_field_mae[1]
            + 0.75 * advantage_new_slot_field_mae[2]
        )
        balanced_action_mae = (
            continuity_available * continuity_field_mae.mean()
            + new_slot_available * new_slot_field_mae.mean()
        ) / self.jnp.maximum(continuity_available + new_slot_available, 1.0)
        balanced_timing_action_mae = (
            continuity_available * continuity_timing_action_mae
            + new_slot_available * new_slot_timing_action_mae
        ) / self.jnp.maximum(continuity_available + new_slot_available, 1.0)
        advantage_balanced_action_mae = (
            continuity_available * advantage_continuity_field_mae.mean()
            + new_slot_available * advantage_new_slot_field_mae.mean()
        ) / self.jnp.maximum(continuity_available + new_slot_available, 1.0)
        advantage_balanced_timing_action_mae = (
            continuity_available * advantage_continuity_timing_action_mae
            + new_slot_available * advantage_new_slot_timing_action_mae
        ) / self.jnp.maximum(continuity_available + new_slot_available, 1.0)
        metrics = {
            "value_distribution_loss": distribution.loss(
                device.raw_value_target
            ).mean(),
            "raw_value_mae": self.jnp.abs(
                output["raw_value_prediction"] - device.raw_value_target
            ).mean(),
            "active_action_mae": (error * mask).sum() / denominator,
            "priority_mae": field_mae[0],
            "arrival_offset_mae": field_mae[1],
            "target_speed_mae": field_mae[2],
            "flexibility_mae": field_mae[3],
            "timing_action_mae": 0.25 * field_mae[1] + 0.75 * field_mae[2],
            "continuity_action_mae": continuity_field_mae.mean(),
            "continuity_timing_action_mae": continuity_timing_action_mae,
            "new_slot_action_mae": new_slot_field_mae.mean(),
            "new_slot_timing_action_mae": new_slot_timing_action_mae,
            "balanced_action_mae": balanced_action_mae,
            "balanced_timing_action_mae": balanced_timing_action_mae,
            "advantage_weighted_action_mae": advantage_field_mae.mean(),
            "advantage_weighted_timing_action_mae": (advantage_timing_action_mae),
            "advantage_weighted_continuity_action_mae": (
                advantage_continuity_field_mae.mean()
            ),
            "advantage_weighted_continuity_timing_action_mae": (
                advantage_continuity_timing_action_mae
            ),
            "advantage_weighted_new_slot_action_mae": (
                advantage_new_slot_field_mae.mean()
            ),
            "advantage_weighted_new_slot_timing_action_mae": (
                advantage_new_slot_timing_action_mae
            ),
            "advantage_weighted_balanced_action_mae": (advantage_balanced_action_mae),
            "advantage_weighted_balanced_timing_action_mae": (
                advantage_balanced_timing_action_mae
            ),
            "masked_action_leakage": (
                self.jnp.abs(output["action_mean"]) * (1.0 - mask)
            ).sum(),
            "action_bound_violation_count": (
                (output["action_mean"] < 0.0) | (output["action_mean"] > 1.0)
            ).sum(),
            "active_slot_count": device.slot_mask.sum(),
            "continuity_slot_count": device.continuity_slot_mask.sum(),
            "new_slot_count": new_slot_mask.sum(),
        }
        return {
            key: float(np.asarray(value))
            for key, value in self.jax.device_get(metrics).items()
        }

    def deterministic_action(
        self,
        *,
        latent: np.ndarray,
        slot_mask: np.ndarray,
        guidance: VLMGuidance | None = None,
        continuity_action: np.ndarray | None = None,
        continuity_slot_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        mask = np.asarray(slot_mask, np.float32).reshape(1, -1)
        continuity = np.asarray(
            (
                np.zeros(self.config.action_dimension, np.float32)
                if continuity_action is None
                else continuity_action
            ),
            np.float32,
        ).reshape(1, -1)
        continuity_mask = np.asarray(
            (
                np.zeros(self.config.maximum_icvs, np.float32)
                if continuity_slot_mask is None
                else continuity_slot_mask
            ),
            np.float32,
        ).reshape(1, -1)
        batch = JointActorCriticBatch(
            np.asarray(latent, np.float32).reshape(1, -1),
            joint_guidance_vector(guidance or VLMGuidance()).reshape(1, -1),
            mask,
            np.zeros((1, self.config.action_dimension), np.float32),
            np.zeros((1,), np.float32),
            np.zeros((1,), np.float32),
            continuity,
            continuity_mask,
        )
        return self.outputs(batch)["action_mean"][0]

    def save_checkpoint(
        self,
        directory: Path,
        *,
        dependencies: Mapping[str, str],
    ) -> dict[str, Any]:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": JOINT_ACTOR_CHECKPOINT_SCHEMA,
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
            "action_semantics": (
                "stable_icv_slot_x_priority_arrival_speed_flexibility_unit_interval"
            ),
            "guidance_semantics": JOINT_GUIDANCE_FIELDS,
            "actor_loss_semantics": _actor_loss_semantics(self.config),
            "actor_continuity_semantics": (
                "identity_stable_previous_hard_projected_joint_action_t_minus_1"
            ),
        }
        checkpoint = directory / "checkpoint.pkl"
        with checkpoint.open("wb") as handle:
            pickle.dump(payload, handle)
        manifest = {
            "schema_version": JOINT_ACTOR_CHECKPOINT_SCHEMA,
            "checkpoint_sha256": _sha256(checkpoint),
            "global_step": self.global_step,
            "config": asdict(self.config),
            "support": asdict(self.support),
            "dependencies": dict(dependencies),
            "action_semantics": payload["action_semantics"],
            "guidance_semantics": list(JOINT_GUIDANCE_FIELDS),
            "actor_continuity_semantics": payload["actor_continuity_semantics"],
            "contains_actor_optimizer": True,
            "contains_value_optimizer": True,
            "contains_slow_value": True,
            "contains_rng": True,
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
        expected_support: RoadsideValueSupport | None = None,
    ) -> "JointActorCriticTrainer":
        directory = Path(directory)
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        checkpoint = directory / "checkpoint.pkl"
        if manifest.get("schema_version") != JOINT_ACTOR_CHECKPOINT_SCHEMA or _sha256(
            checkpoint
        ) != manifest.get("checkpoint_sha256"):
            raise ValueError("Joint Actor checkpoint schema or hash mismatch.")
        with checkpoint.open("rb") as handle:
            payload = pickle.load(handle)
        support = RoadsideValueSupport(**payload["support"])
        if expected_support is not None and payload["support"] != asdict(
            expected_support
        ):
            raise ValueError("Joint Actor value support metadata mismatch.")
        config_data = dict(payload["config"])
        config_data["hidden_dimensions"] = tuple(config_data["hidden_dimensions"])
        trainer = cls(JointActorCriticConfig(**config_data), support)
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

    def _validate_batch(self, batch: JointActorCriticBatch) -> None:
        latent = np.asarray(batch.latent)
        guidance = np.asarray(batch.guidance)
        slot_mask = np.asarray(batch.slot_mask)
        behavior = np.asarray(batch.behavior_action)
        continuity_action = np.asarray(batch.continuity_action)
        continuity_slot_mask = np.asarray(batch.continuity_slot_mask)
        raw_value_target = np.asarray(batch.raw_value_target)
        normalized_advantage = np.asarray(batch.normalized_advantage)
        if latent.ndim != 2 or latent.shape[-1] != self.config.latent_dimension:
            raise ValueError("Joint Actor latent shape is invalid.")
        batch_size = latent.shape[0]
        if guidance.shape != (batch_size, self.config.guidance_dimension):
            raise ValueError("Joint Actor guidance shape is invalid.")
        if slot_mask.shape != (batch_size, self.config.maximum_icvs):
            raise ValueError("Joint Actor slot mask shape is invalid.")
        if behavior.shape != (batch_size, self.config.action_dimension):
            raise ValueError("Joint Actor behavior action shape is invalid.")
        if raw_value_target.shape != (batch_size,):
            raise ValueError("Joint Actor raw value target shape is invalid.")
        if normalized_advantage.shape not in {
            (batch_size,),
            (batch_size, self.config.maximum_icvs),
        }:
            raise ValueError("Joint Actor normalized advantage shape is invalid.")
        if continuity_action.shape != (batch_size, self.config.action_dimension):
            raise ValueError("Joint Actor continuity action shape is invalid.")
        if continuity_slot_mask.shape != (
            batch_size,
            self.config.maximum_icvs,
        ):
            raise ValueError("Joint Actor continuity slot mask shape is invalid.")
        if np.any((slot_mask != 0.0) & (slot_mask != 1.0)):
            raise ValueError("Joint Actor slot mask must be binary.")
        if np.any((continuity_slot_mask != 0.0) & (continuity_slot_mask != 1.0)):
            raise ValueError("Joint Actor continuity slot mask must be binary.")
        if np.any(continuity_slot_mask > slot_mask):
            raise ValueError("Joint Actor continuity mask activates an inactive slot.")
        if np.any((behavior < 0.0) | (behavior > 1.0)) or np.any(
            (continuity_action < 0.0) | (continuity_action > 1.0)
        ):
            raise ValueError("Joint Actor actions must be in [0, 1].")
        values = tuple(np.asarray(value) for value in batch)
        if not all(np.isfinite(value).all() for value in values):
            raise ValueError("Joint Actor batch contains NaN or Inf.")

    def _device_batch(self, batch: JointActorCriticBatch) -> JointActorCriticBatch:
        return JointActorCriticBatch(
            *(self.jnp.asarray(value, self.jnp.float32) for value in batch)
        )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _actor_loss_semantics(config: JointActorCriticConfig) -> str:
    prefix = (
        "separate_absolute_new_slot_and_continuity_residual_heads_"
        if config.separate_continuity_residual_head
        else "shared_absolute_and_continuity_residual_head_"
    )
    return (
        prefix + "balanced_slot_gaussian_priority_arrival_flexibility_"
        "plus_bernoulli_target_speed"
    )
