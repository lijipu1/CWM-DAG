from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import csv
import hashlib
import json
import math
import os
import pickle
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np

from src.agents.roadside.actor_critic import _init_mlp, _mlp
from src.agents.roadside.v39_replay import V39_COST_FIELDS, V39_REPLAY_SCHEMA
from src.agents.roadside.world_model import (
    RoadsideWorldModelConfig,
    canonicalize_option_action,
    hurdle_cost_prediction,
    load_roadside_sequences,
    make_official_roadside_world_model,
    roadside_sequence_batch,
)
from src.agents.roadside.world_model_training import _load_checkpoint
from src.control.v39_contract import (
    V39_CONTROL_SEMANTICS,
    V39_PARAMETER_COMPATIBLE_PREDECESSOR_SEMANTICS,
    V39_SERVICE_PRIORITY_QUANTIZATION_STEP,
)


V39_IMAGINED_ACTOR_SCHEMA = (
    "roadside_v39_constrained_option_actor_critic_v4_scaled_safety_dual"
)
V39_ACTOR_INITIALIZATION_SEMANTICS = "zero_output_weights_explicit_field_bias_v1"
V39_CAUSAL_COUNTERTREND_ACTION_DELTA = 0.10


@dataclass(frozen=True)
class V39ImaginedActorCriticConfig:
    latent_dimension: int = 1536
    action_dimension: int = 128
    maximum_icvs: int = 32
    action_fields_per_icv: int = 4
    cost_dimension: int = len(V39_COST_FIELDS)
    hidden_dimensions: tuple[int, ...] = (256, 256)
    imagination_horizon: int = 40
    posterior_starts_per_sequence: int = 4
    discount: float = 0.997
    lambda_return: float = 0.95
    actor_learning_rate: float = 3.0e-5
    critic_learning_rate: float = 3.0e-5
    entropy_scale: float = 1.0e-4
    exploration_standard_deviation: float = 0.08
    slow_critic_tau: float = 0.01
    gradient_clip: float = 100.0
    lagrange_learning_rate: float = 0.005
    maximum_lagrange_multiplier: float = 100.0
    cost_limits: tuple[float, ...] = (
        0.0,
        0.02,
        0.01,
        0.01,
        0.02,
        0.0,
        0.0,
        0.15,
        0.05,
    )
    initial_cost_multipliers: tuple[float, ...] = (
        20.0,
        2.0,
        2.0,
        2.0,
        2.0,
        10.0,
        20.0,
        1.0,
        2.0,
    )
    service_bias: float = 2.0
    priority_bias: float = 0.0
    delay_residual_bias: float = -1.0
    speed_reduction_bias: float = 0.0
    service_denial_regularization: float = 2.0
    delay_regularization: float = 0.5
    speed_regularization: float = 0.0
    delay_logit_temperature: float = 4.0
    speed_logit_temperature: float = 1.0
    active_sequence_fraction: float = 0.5
    causal_advantage_sequence_fraction: float = 0.0
    causal_countertrend_sequence_fraction: float = 0.0
    counterfactual_incremental_cost: bool = False
    option_cost_auxiliary_scale: float = 0.0
    causal_option_reward: bool = False
    # Matched option advantages are small relative to the multi-step lambda
    # return. This scale keeps their causal gradient numerically visible to
    # the imagined policy update without changing runtime action bounds.
    causal_option_advantage_scale: float = 4.0
    detach_absolute_option_reward_for_actor: bool = False
    causal_preference_ranking_scale: float = 0.0
    causal_preference_temperature: float = 0.05
    environment_winner_residual_anchor_scale: float = 0.0

    def __post_init__(self) -> None:
        if self.action_dimension != self.maximum_icvs * self.action_fields_per_icv:
            raise ValueError("v39 Actor action dimensions are inconsistent.")
        if self.action_fields_per_icv != 4 or self.cost_dimension != len(
            V39_COST_FIELDS
        ):
            raise ValueError("v39 Actor field dimensions are invalid.")
        if len(self.cost_limits) != self.cost_dimension or any(
            not math.isfinite(value) or value < 0.0 for value in self.cost_limits
        ):
            raise ValueError("v39 cost limits are invalid.")
        if len(self.initial_cost_multipliers) != self.cost_dimension or any(
            not math.isfinite(value)
            or value < 0.0
            or value > self.maximum_lagrange_multiplier
            for value in self.initial_cost_multipliers
        ):
            raise ValueError("v39 initial cost multipliers are invalid.")
        positive = (
            self.latent_dimension,
            self.action_dimension,
            *self.hidden_dimensions,
            self.imagination_horizon,
            self.posterior_starts_per_sequence,
            self.actor_learning_rate,
            self.critic_learning_rate,
            self.gradient_clip,
            self.lagrange_learning_rate,
            self.maximum_lagrange_multiplier,
        )
        if min(positive) <= 0.0:
            raise ValueError("v39 Actor-Critic values must be positive.")
        if not 0.0 < self.discount <= 1.0 or not 0.0 <= self.lambda_return <= 1.0:
            raise ValueError("v39 return parameters are invalid.")
        if not 0.0 < self.slow_critic_tau <= 1.0:
            raise ValueError("v39 slow Critic tau must be in (0, 1].")
        if not 0.0 <= self.exploration_standard_deviation <= 0.5:
            raise ValueError("v39 exploration scale is invalid.")
        if any(
            not math.isfinite(value) or value < 0.0
            for value in (
                self.service_denial_regularization,
                self.delay_regularization,
                self.speed_regularization,
            )
        ):
            raise ValueError("v39 analytic action regularization is invalid.")
        if any(
            not math.isfinite(value) or value < 1.0
            for value in (
                self.delay_logit_temperature,
                self.speed_logit_temperature,
            )
        ):
            raise ValueError("v39 residual logit temperatures must be at least one.")
        if not 0.0 <= self.active_sequence_fraction <= 1.0:
            raise ValueError("v39 active-sequence fraction must be in [0, 1].")
        if not (
            0.0
            <= self.causal_advantage_sequence_fraction
            <= self.active_sequence_fraction
        ):
            raise ValueError(
                "v39 causal-advantage sequence fraction must be within the "
                "active sequence fraction."
            )
        if not (
            0.0
            <= self.causal_countertrend_sequence_fraction
            <= self.causal_advantage_sequence_fraction
        ):
            raise ValueError(
                "v39 causal countertrend fraction must be within the causal "
                "advantage sequence fraction."
            )
        if not isinstance(self.counterfactual_incremental_cost, bool):
            raise ValueError("v39 counterfactual cost flag must be boolean.")
        if (
            not math.isfinite(self.option_cost_auxiliary_scale)
            or self.option_cost_auxiliary_scale < 0.0
            or (
                self.counterfactual_incremental_cost
                and self.option_cost_auxiliary_scale > 0.0
            )
        ):
            raise ValueError("v39 attributed option-cost auxiliary scale is invalid.")
        if not isinstance(self.causal_option_reward, bool):
            raise ValueError("v39 causal option-reward flag must be boolean.")
        if (
            not math.isfinite(self.causal_option_advantage_scale)
            or self.causal_option_advantage_scale < 0.0
        ):
            raise ValueError("v39 causal option-advantage scale is invalid.")
        if not isinstance(self.detach_absolute_option_reward_for_actor, bool):
            raise ValueError(
                "v39 detached absolute option-reward flag must be boolean."
            )
        if (
            not math.isfinite(self.causal_preference_ranking_scale)
            or self.causal_preference_ranking_scale < 0.0
            or not math.isfinite(self.causal_preference_temperature)
            or self.causal_preference_temperature <= 0.0
        ):
            raise ValueError("v39 causal preference settings are invalid.")
        if (
            not math.isfinite(self.environment_winner_residual_anchor_scale)
            or self.environment_winner_residual_anchor_scale < 0.0
        ):
            raise ValueError("v39 environment-winner anchor scale is invalid.")


@dataclass(frozen=True)
class V39SequenceSamplingStrata:
    sequence_count: int
    active_mask: np.ndarray
    causal_advantage_mask: np.ndarray
    countertrend_mask: np.ndarray
    active_positions: np.ndarray
    inactive_positions: np.ndarray
    advantage_positions: np.ndarray
    countertrend_positions: np.ndarray
    ordinary_advantage_positions: np.ndarray
    ordinary_active_positions: np.ndarray


def build_v39_sequence_sampling_strata(
    dataset: Mapping[str, Any],
    *,
    split: str,
    posterior_starts_per_sequence: int,
    chunk_size: int = 8192,
) -> V39SequenceSamplingStrata:
    """Classify Replay sequences once with bounded temporary memory."""

    starts = np.asarray(dataset["starts"][split], np.int64)
    sequence_length = int(dataset["sequence_length"])
    if (
        posterior_starts_per_sequence <= 0
        or posterior_starts_per_sequence > sequence_length
        or chunk_size <= 0
    ):
        raise ValueError("v39 sequence-strata configuration is invalid.")
    arrays = dataset["arrays"]
    masks = np.asarray(arrays["joint_action_mask"])
    advantage_rows = arrays.get("option_advantage_mask")
    advantage_rows = np.asarray(advantage_rows) if advantage_rows is not None else None
    offsets = np.arange(
        sequence_length - posterior_starts_per_sequence,
        sequence_length,
        dtype=np.int64,
    )
    active = np.zeros(starts.size, dtype=bool)
    causal_advantage = np.zeros(starts.size, dtype=bool)
    countertrend = np.zeros(starts.size, dtype=bool)
    for begin in range(0, starts.size, chunk_size):
        end = min(starts.size, begin + chunk_size)
        chunk_starts = starts[begin:end]
        rows = chunk_starts[:, None] + offsets
        active[begin:end] = masks[rows].sum(axis=(1, 2)) > 0.0
        if advantage_rows is not None:
            causal_advantage[begin:end] = advantage_rows[rows].sum(axis=1) > 0.0
        countertrend[begin:end] = _causal_countertrend_sequence_mask(
            dataset,
            starts=chunk_starts,
            offsets=offsets,
        )
    causal_advantage &= active
    countertrend &= causal_advantage
    return V39SequenceSamplingStrata(
        sequence_count=int(starts.size),
        active_mask=active,
        causal_advantage_mask=causal_advantage,
        countertrend_mask=countertrend,
        active_positions=np.flatnonzero(active),
        inactive_positions=np.flatnonzero(~active),
        advantage_positions=np.flatnonzero(causal_advantage),
        countertrend_positions=np.flatnonzero(countertrend),
        ordinary_advantage_positions=np.flatnonzero(causal_advantage & ~countertrend),
        ordinary_active_positions=np.flatnonzero(active & ~causal_advantage),
    )


def stratified_v39_sequence_positions(
    dataset: Mapping[str, Any],
    *,
    split: str,
    batch_size: int,
    posterior_starts_per_sequence: int,
    active_sequence_fraction: float,
    causal_advantage_sequence_fraction: float = 0.0,
    causal_countertrend_sequence_fraction: float = 0.0,
    sampling_strata: V39SequenceSamplingStrata | None = None,
    rng: np.random.Generator,
) -> tuple[np.ndarray, float]:
    """Stratify posterior starts by causal contrast, active, and neutral rows."""

    starts = np.asarray(dataset["starts"][split], np.int64)
    sequence_length = int(dataset["sequence_length"])
    if (
        batch_size <= 0
        or posterior_starts_per_sequence <= 0
        or posterior_starts_per_sequence > sequence_length
        or not 0.0 <= active_sequence_fraction <= 1.0
        or not 0.0 <= causal_advantage_sequence_fraction <= active_sequence_fraction
        or not 0.0
        <= causal_countertrend_sequence_fraction
        <= causal_advantage_sequence_fraction
    ):
        raise ValueError("v39 stratified sequence sampling configuration is invalid.")
    advantage_mask = dataset["arrays"].get("option_advantage_mask")
    if causal_advantage_sequence_fraction > 0.0 and advantage_mask is None:
        raise ValueError(
            "v39 causal-advantage sampling requires option_advantage_mask."
        )
    strata = sampling_strata or build_v39_sequence_sampling_strata(
        dataset,
        split=split,
        posterior_starts_per_sequence=posterior_starts_per_sequence,
    )
    if strata.sequence_count != starts.size:
        raise ValueError("v39 cached sequence strata do not match the Replay split.")
    active_positions = strata.active_positions
    inactive_positions = strata.inactive_positions
    countertrend_positions = strata.countertrend_positions
    ordinary_advantage_positions = strata.ordinary_advantage_positions
    advantage_positions = strata.advantage_positions
    ordinary_active_positions = strata.ordinary_active_positions
    requested_active = min(
        batch_size,
        int(math.ceil(batch_size * active_sequence_fraction)),
    )
    active_count = requested_active if active_positions.size else 0
    requested_advantage = min(
        active_count,
        int(math.ceil(batch_size * causal_advantage_sequence_fraction)),
    )
    advantage_count = requested_advantage if advantage_positions.size else 0
    requested_countertrend = min(
        advantage_count,
        int(math.ceil(batch_size * causal_countertrend_sequence_fraction)),
    )
    countertrend_count = requested_countertrend if countertrend_positions.size else 0
    ordinary_advantage_count = advantage_count - countertrend_count
    ordinary_active_count = active_count - advantage_count
    inactive_count = batch_size - active_count

    sampled: list[np.ndarray] = []
    if countertrend_count:
        sampled.append(
            rng.choice(
                countertrend_positions,
                size=countertrend_count,
                replace=countertrend_positions.size < countertrend_count,
            )
        )
    if ordinary_advantage_count:
        ordinary_advantage_pool = (
            ordinary_advantage_positions
            if ordinary_advantage_positions.size
            else advantage_positions
        )
        sampled.append(
            rng.choice(
                ordinary_advantage_pool,
                size=ordinary_advantage_count,
                replace=(ordinary_advantage_pool.size < ordinary_advantage_count),
            )
        )
    if ordinary_active_count:
        ordinary_pool = (
            ordinary_active_positions
            if ordinary_active_positions.size
            else active_positions
        )
        sampled.append(
            rng.choice(
                ordinary_pool,
                size=ordinary_active_count,
                replace=ordinary_pool.size < ordinary_active_count,
            )
        )
    fallback = inactive_positions if inactive_positions.size else np.arange(starts.size)
    if inactive_count:
        sampled.append(
            rng.choice(
                fallback,
                size=inactive_count,
                replace=fallback.size < inactive_count,
            )
        )
    positions = np.concatenate(sampled).astype(np.int64, copy=False)
    rng.shuffle(positions)
    return positions, active_count / batch_size


def _causal_countertrend_sequence_mask(
    dataset: Mapping[str, Any],
    *,
    starts: np.ndarray,
    offsets: np.ndarray,
) -> np.ndarray:
    """Find outcome pairs where a larger cooperative residual won.

    A positive winner delta in either delay or speed reduction means that the
    higher-throughput return came from yielding some space or time instead of
    always selecting the free-flow boundary. Balancing this minority stratum
    is prioritized experience replay; it does not itself alter an action.
    """

    arrays = dataset["arrays"]
    required = {
        "joint_action",
        "joint_action_mask",
        "option_reference_action",
        "option_advantage_target",
        "option_advantage_mask",
    }
    if not required <= set(arrays):
        return np.zeros(len(starts), dtype=bool)
    rows = starts[:, None] + offsets
    action = np.asarray(arrays["joint_action"])[rows].reshape((*rows.shape, -1, 4))
    reference = np.asarray(arrays["option_reference_action"])[rows].reshape(
        (*rows.shape, -1, 4)
    )
    mask = np.asarray(arrays["joint_action_mask"])[rows]
    if {
        "selected_action_mask",
        "option_reference_selected_action_mask",
    } <= set(arrays):
        selected = np.asarray(arrays["selected_action_mask"])[rows]
        reference_selected = np.asarray(
            arrays["option_reference_selected_action_mask"]
        )[rows]
        behavior_won = (np.asarray(arrays["option_advantage_target"])[rows] >= 0.0)[
            ..., None
        ]
        mask = np.where(behavior_won, selected, reference_selected)
    active_count = np.maximum(mask.sum(axis=-1, keepdims=True), 1.0)
    action_delta = ((action - reference) * mask[..., None]).sum(axis=-2) / active_count
    target_sign = np.sign(np.asarray(arrays["option_advantage_target"])[rows])[
        ..., None
    ]
    winner_delta = target_sign * action_delta
    paired = np.asarray(arrays["option_advantage_mask"])[rows] > 0.0
    countertrend = paired & (
        (winner_delta[..., 2] > V39_CAUSAL_COUNTERTREND_ACTION_DELTA)
        | (winner_delta[..., 3] > V39_CAUSAL_COUNTERTREND_ACTION_DELTA)
    )
    return np.any(countertrend, axis=1)


def init_v39_actor_critic_params(
    key: Any,
    config: V39ImaginedActorCriticConfig,
    *,
    jax: Any,
    jnp: Any,
) -> tuple[Any, Any, Any]:
    actor_key, reward_key, cost_key = jax.random.split(key, 3)
    actor = list(
        _init_mlp(
            actor_key,
            (
                config.latent_dimension,
                *config.hidden_dimensions,
                config.action_dimension,
            ),
            # The explicit field biases define the safe initial policy.  A
            # fixed 0.01 output scale is not fan-in normalized and, with 256
            # hidden units, its random logits can overwhelm service_bias.
            # Starting the last layer at zero preserves the configured
            # service/residual semantics on every RSSM latent.
            final_scale=0.0,
            jax=jax,
            jnp=jnp,
        )
    )
    actor[-1] = {
        **actor[-1],
        "bias": jnp.tile(
            jnp.asarray(
                (
                    config.service_bias,
                    config.priority_bias,
                    config.delay_residual_bias,
                    config.speed_reduction_bias,
                ),
                jnp.float32,
            ),
            config.maximum_icvs,
        ),
    }
    reward_critic = _init_mlp(
        reward_key,
        (config.latent_dimension, *config.hidden_dimensions, 1),
        final_scale=0.0,
        jax=jax,
        jnp=jnp,
    )
    cost_critic = _init_mlp(
        cost_key,
        (
            config.latent_dimension,
            *config.hidden_dimensions,
            config.cost_dimension,
        ),
        final_scale=0.0,
        jax=jax,
        jnp=jnp,
    )
    return tuple(actor), reward_critic, cost_critic


def v39_actor_mean(
    params: Any,
    latent: Any,
    config: V39ImaginedActorCriticConfig,
    *,
    jax: Any,
    jnp: Any,
) -> Any:
    logits = _mlp(params, latent, jnp).reshape(
        (*latent.shape[:-1], config.maximum_icvs, config.action_fields_per_icv)
    )
    temperatures = jnp.asarray(
        (
            1.0,
            1.0,
            config.delay_logit_temperature,
            config.speed_logit_temperature,
        ),
        dtype=logits.dtype,
    )
    probabilities = jax.nn.sigmoid(logits / temperatures)
    residual_zero_points = jax.nn.sigmoid(
        jnp.asarray(
            (
                config.delay_residual_bias / config.delay_logit_temperature,
                config.speed_reduction_bias / config.speed_logit_temperature,
            ),
            dtype=logits.dtype,
        )
    )
    # A sigmoid never reaches zero, so the old residual contract imposed an
    # unavoidable delay/speed reduction even when the policy requested the
    # physical EFSS boundary.  Affinely map the initialized residual
    # probabilities to exact zero while preserving [0, 1] bounds and a direct
    # gradient toward larger risk margins when the learned return requires it.
    unconstrained_residual = (probabilities[..., 2:] - residual_zero_points) / (
        1.0 - residual_zero_points
    )
    bounded_residual = jnp.clip(unconstrained_residual, 0.0, 1.0)
    # Exact-zero residuals are physical boundary actions, but a hard clip also
    # leaves a policy that moved infinitesimally below that boundary unable to
    # recover when later Replay reveals a delayed risk. Preserve the bounded
    # forward action while passing the local sigmoid gradient to the Actor.
    residual = unconstrained_residual + jax.lax.stop_gradient(
        bounded_residual - unconstrained_residual
    )
    probabilities = probabilities.at[..., 2:].set(residual)
    return probabilities.reshape((*latent.shape[:-1], config.action_dimension))


def actor_resume_config_is_compatible(
    previous: V39ImaginedActorCriticConfig,
    current: V39ImaginedActorCriticConfig,
) -> bool:
    """Permit objective/horizon updates that do not change policy parameters."""

    return (
        replace(
            previous,
            imagination_horizon=current.imagination_horizon,
            actor_learning_rate=current.actor_learning_rate,
            lagrange_learning_rate=current.lagrange_learning_rate,
            exploration_standard_deviation=(current.exploration_standard_deviation),
            service_denial_regularization=current.service_denial_regularization,
            delay_regularization=current.delay_regularization,
            speed_regularization=current.speed_regularization,
            delay_residual_bias=current.delay_residual_bias,
            speed_reduction_bias=current.speed_reduction_bias,
            delay_logit_temperature=current.delay_logit_temperature,
            speed_logit_temperature=current.speed_logit_temperature,
            initial_cost_multipliers=current.initial_cost_multipliers,
            causal_advantage_sequence_fraction=(
                current.causal_advantage_sequence_fraction
            ),
            causal_countertrend_sequence_fraction=(
                current.causal_countertrend_sequence_fraction
            ),
            counterfactual_incremental_cost=(current.counterfactual_incremental_cost),
            option_cost_auxiliary_scale=current.option_cost_auxiliary_scale,
            causal_option_reward=current.causal_option_reward,
            causal_option_advantage_scale=current.causal_option_advantage_scale,
            detach_absolute_option_reward_for_actor=(
                current.detach_absolute_option_reward_for_actor
            ),
            causal_preference_ranking_scale=(current.causal_preference_ranking_scale),
            causal_preference_temperature=current.causal_preference_temperature,
            environment_winner_residual_anchor_scale=(
                current.environment_winner_residual_anchor_scale
            ),
        )
        == current
    )


def actor_optimizer_reset_required(
    previous: V39ImaginedActorCriticConfig,
    current: V39ImaginedActorCriticConfig,
) -> bool:
    """Discard Adam moments when a compatible policy objective changes."""

    if not actor_resume_config_is_compatible(previous, current):
        raise ValueError("Cannot compare incompatible v39 Actor configurations.")
    return previous != current


def actor_lagrange_reset_required(
    previous: V39ImaginedActorCriticConfig,
    current: V39ImaginedActorCriticConfig,
) -> bool:
    """Apply explicitly configured dual initialization after a risk migration."""

    if not actor_resume_config_is_compatible(previous, current):
        raise ValueError("Cannot compare incompatible v39 Actor configurations.")
    return previous.initial_cost_multipliers != current.initial_cost_multipliers


def actor_policy_reset_required(
    previous: V39ImaginedActorCriticConfig,
    current: V39ImaginedActorCriticConfig,
) -> bool:
    """Detect a policy-target migration that cannot reuse old parameters."""

    if not actor_resume_config_is_compatible(previous, current):
        raise ValueError("Cannot compare incompatible v39 Actor configurations.")
    # The matched causal target changes the direction of the policy gradient.
    # A shape-compatible policy trained without it is not a valid warm start.
    return bool(
        not previous.causal_option_reward
        and current.causal_option_reward
        or (
            not previous.detach_absolute_option_reward_for_actor
            and current.detach_absolute_option_reward_for_actor
        )
        or (
            previous.causal_preference_ranking_scale <= 0.0
            and current.causal_preference_ranking_scale > 0.0
        )
        or previous.delay_residual_bias != current.delay_residual_bias
        or previous.speed_reduction_bias != current.speed_reduction_bias
        or previous.delay_logit_temperature != current.delay_logit_temperature
        or previous.speed_logit_temperature != current.speed_logit_temperature
        or (
            previous.delay_regularization > 0.0
            and current.delay_regularization == 0.0
        )
        or (
            previous.speed_regularization > 0.0
            and current.speed_regularization == 0.0
        )
    )


def actor_control_semantics_reset_required(previous_semantics: Any) -> bool:
    """Reset policy weights only when the residual action contract changed."""

    return previous_semantics not in {
        V39_CONTROL_SEMANTICS,
        *V39_PARAMETER_COMPATIBLE_PREDECESSOR_SEMANTICS,
    }


def actor_value_state_reset_required(previous_semantics: Any) -> bool:
    """Reset value-side state whenever execution dynamics changed."""

    return previous_semantics != V39_CONTROL_SEMANTICS


def actor_resume_data_reset_requirements(
    resume: Mapping[str, Any],
    *,
    replay_sha256: str,
    world_model_checkpoint_sha256: str,
) -> tuple[bool, bool]:
    """Return optimizer and value resets required by changed training data."""

    replay_changed = str(resume.get("replay_sha256", "")) != str(replay_sha256)
    world_changed = str(resume.get("world_model_checkpoint_sha256", "")) != str(
        world_model_checkpoint_sha256
    )
    return replay_changed or world_changed, world_changed


def v39_actor_objective_semantics(
    config: V39ImaginedActorCriticConfig,
) -> str:
    if config.causal_option_reward and config.detach_absolute_option_reward_for_actor:
        suffix = (
            "and_counterfactual_cost_lambda_return"
            if config.counterfactual_incremental_cost
            else "q_lambda_return"
        )
        objective = f"detached_absolute_option_value_matched_option_advantage_{suffix}"
    elif config.causal_option_reward and config.counterfactual_incremental_cost:
        objective = (
            "state_conditioned_matched_option_advantage_and_"
            "counterfactual_cost_lambda_return"
        )
    elif config.causal_option_reward:
        objective = "state_conditioned_matched_option_advantage_q_lambda_return"
    elif config.counterfactual_incremental_cost:
        objective = "state_conditioned_counterfactual_option_cost_lambda_return"
    else:
        objective = "initial_option_lambda_return"
    if config.option_cost_auxiliary_scale > 0.0:
        objective = "attributed_option_cost_regularized_" + objective
    if config.causal_preference_ranking_scale > 0.0:
        objective = "environment_return_pairwise_preference_regularized_" + objective
    if config.environment_winner_residual_anchor_scale > 0.0:
        objective = "environment_winner_residual_anchored_" + objective
    return objective


def one_shot_option_action_sequence(
    option_action: Any,
    *,
    imagination_horizon: int,
    array_module: Any,
) -> Any:
    """Expand one atomic reservation decision into its true action sequence."""

    if imagination_horizon <= 0 or option_action.ndim != 2:
        raise ValueError("v39 option action sequence dimensions are invalid.")
    decision_gate = (array_module.arange(imagination_horizon) == 0).astype(
        option_action.dtype
    )
    return option_action[:, None, :] * decision_gate[None, :, None]


def quantize_imagined_service_priority(
    action: Any,
    *,
    step: float,
    array_module: Any,
    stop_gradient: Any | None = None,
) -> Any:
    """Use deployment scheduling ranks during imagined rollouts.

    With JAX, the optional straight-through path keeps an Actor gradient while
    the World Model sees exactly the finite priority value used at deployment.
    NumPy callers receive the ordinary hard-quantized action.
    """

    if action.ndim < 1 or action.shape[-1] % 4 != 0:
        raise ValueError("v39 imagined action dimension is invalid.")
    resolution = float(step)
    levels = round(1.0 / resolution) if resolution > 0.0 else 0
    if (
        not math.isfinite(resolution)
        or not 0.0 < resolution <= 1.0
        or levels <= 0
        or not math.isclose(levels * resolution, 1.0, abs_tol=1.0e-9)
    ):
        raise ValueError("v39 imagined priority step must evenly divide [0, 1].")
    rows = action.reshape((*action.shape[:-1], action.shape[-1] // 4, 4))
    priority = array_module.clip(rows[..., 1], 0.0, 1.0)
    quantized = array_module.clip(
        array_module.floor(priority / resolution + 0.5 + 1.0e-12)
        * resolution,
        0.0,
        1.0,
    )
    if stop_gradient is not None:
        quantized = priority + stop_gradient(quantized - priority)
    result = array_module.stack(
        (rows[..., 0], quantized, rows[..., 2], rows[..., 3]), axis=-1
    )
    return result.reshape(action.shape)


def active_slot_action_statistics(
    option_rows: Any,
    slot_mask: Any,
    *,
    array_module: Any,
) -> tuple[Any, Any, Any]:
    """Return field means over active ICV slots, excluding empty starts."""

    if (
        option_rows.ndim != slot_mask.ndim + 1
        or option_rows.shape[:-1] != slot_mask.shape
        or option_rows.shape[-1] != 4
    ):
        raise ValueError("v39 option rows and slot mask have invalid shapes.")
    active_total = array_module.maximum(slot_mask.sum(), 1.0)
    return tuple(
        (option_rows[..., field] * slot_mask).sum() / active_total
        for field in (0, 2, 3)
    )


def matched_preference_ranking_metrics(
    *,
    policy_action: Any,
    behavior_action: Any,
    reference_action: Any,
    advantage_target: Any,
    pair_mask: Any,
    field_mask: Any,
    temperature: float,
    array_module: Any,
) -> Mapping[str, Any]:
    """Rank two same-state environment actions without imitating projection."""

    expected = policy_action.shape
    if (
        behavior_action.shape != expected
        or reference_action.shape != expected
        or field_mask.shape != expected
        or advantage_target.shape != expected[:-1]
        or pair_mask.shape != expected[:-1]
        or temperature <= 0.0
    ):
        raise ValueError("v39 matched preference shapes are invalid.")
    winner = array_module.where(
        advantage_target[..., None] >= 0.0,
        behavior_action,
        reference_action,
    )
    loser = array_module.where(
        advantage_target[..., None] >= 0.0,
        reference_action,
        behavior_action,
    )
    fields = array_module.maximum(field_mask.sum(-1), 1.0)
    winner_distance = (array_module.square(policy_action - winner) * field_mask).sum(
        -1
    ) / fields
    loser_distance = (array_module.square(policy_action - loser) * field_mask).sum(
        -1
    ) / fields
    gap = loser_distance - winner_distance
    informative = pair_mask * (array_module.abs(advantage_target) > 0.01).astype(
        policy_action.dtype
    )
    count = array_module.maximum(informative.sum(), 1.0)
    ranking_loss = (
        array_module.logaddexp(0.0, -gap / temperature) * temperature * informative
    ).sum() / count
    return {
        "loss": ranking_loss,
        "accuracy": ((gap > 0.0).astype(policy_action.dtype) * informative).sum()
        / count,
        "gap": (gap * informative).sum() / count,
        "count": informative.sum(),
    }


def matched_environment_winner_residual_metrics(
    *,
    policy_action: Any,
    behavior_action: Any,
    reference_action: Any,
    behavior_selected_mask: Any,
    reference_selected_mask: Any,
    advantage_target: Any,
    pair_mask: Any,
    array_module: Any,
) -> Mapping[str, Any]:
    """Anchor EFSS residuals to better outcomes from paired SUMO exploration.

    The target is a raw Actor proposal, never the projected/executed action. Only
    delay and speed residuals for slots selected by the winning proposal are
    eligible, so service/priority decisions remain under the imagined objective.
    Adding this regularizer therefore preserves the policy action contract and
    can warm-start from an already validated Actor; Adam moments are still reset.
    """

    expected = policy_action.shape
    if not expected or expected[-1] % 4:
        raise ValueError("v39 environment-winner action dimensions are invalid.")
    selected_shape = (*expected[:-1], expected[-1] // 4)
    if (
        behavior_action.shape != expected
        or reference_action.shape != expected
        or behavior_selected_mask.shape != selected_shape
        or reference_selected_mask.shape != selected_shape
        or advantage_target.shape != expected[:-1]
        or pair_mask.shape != expected[:-1]
    ):
        raise ValueError("v39 environment-winner anchor shapes are invalid.")
    behavior_won = advantage_target[..., None] >= 0.0
    winner = array_module.where(
        behavior_won,
        behavior_action,
        reference_action,
    )
    loser = array_module.where(
        behavior_won,
        reference_action,
        behavior_action,
    )
    winner_selected = array_module.where(
        behavior_won,
        behavior_selected_mask,
        reference_selected_mask,
    )
    residual_fields = array_module.asarray(
        (0.0, 0.0, 1.0, 1.0), dtype=policy_action.dtype
    )
    residual_mask = (winner_selected[..., :, None] * residual_fields).reshape(expected)
    fields = array_module.maximum(residual_mask.sum(-1), 1.0)
    residual_contrast = (array_module.abs(winner - loser) * residual_mask).sum(
        -1
    ) / fields
    informative = (
        pair_mask
        * (array_module.abs(advantage_target) > 0.01).astype(policy_action.dtype)
        * (residual_contrast > V39_CAUSAL_COUNTERTREND_ACTION_DELTA).astype(
            policy_action.dtype
        )
    )
    importance = (
        array_module.clip(
            array_module.abs(advantage_target) / 0.05,
            0.25,
            4.0,
        )
        * informative
    )
    weight = array_module.maximum(importance.sum(), 1.0)
    squared_error = (array_module.square(policy_action - winner) * residual_mask).sum(
        -1
    ) / fields
    absolute_error = (array_module.abs(policy_action - winner) * residual_mask).sum(
        -1
    ) / fields
    return {
        "loss": (squared_error * importance).sum() / weight,
        "mae": (absolute_error * importance).sum() / weight,
        "residual_contrast": (residual_contrast * importance).sum() / weight,
        "count": informative.sum(),
    }


def _lambda_returns(
    signal: Any,
    continuation: Any,
    bootstrap: Any,
    *,
    discount: float,
    lambda_: float,
    jnp: Any,
) -> Any:
    vector = signal.ndim == continuation.ndim + 1
    next_return = bootstrap[:, -1]
    rows = []
    for index in range(signal.shape[1] - 1, -1, -1):
        mixed = (1.0 - lambda_) * bootstrap[:, index] + lambda_ * next_return
        cont = continuation[:, index]
        if vector:
            cont = cont[..., None]
        next_return = signal[:, index] + discount * cont * mixed
        rows.append(next_return)
    return jnp.stack(tuple(reversed(rows)), axis=1)


def lambda_trace_normalization_mass(
    *,
    horizon: int,
    discount: float,
    lambda_: float,
) -> float:
    """Return the finite discounted mass represented by a lambda trace."""

    if horizon <= 0 or not 0.0 < discount <= 1.0 or not 0.0 <= lambda_ <= 1.0:
        raise ValueError("v39 lambda-trace normalization values are invalid.")
    ratio = discount * lambda_
    if math.isclose(ratio, 1.0):
        return float(horizon)
    return float((1.0 - ratio**horizon) / (1.0 - ratio))


def _action_conditioned_transition_features(
    state_tensor: Any,
    action: Any,
    *,
    enabled: bool,
    array_module: Any,
) -> Any:
    """Build reward/cost inputs from the state that chose ``action``.

    The Dreamer RSSM reward and cost heads are trained on the posterior feature
    at time ``t`` together with the action issued at ``t``.  Imagined features
    returned by ``dyn.imagine`` are the post-transition states, so using them
    here would shift the action-conditioning by one step and give the Actor a
    non-causal gradient.
    """

    if state_tensor.shape[:-1] != action.shape[:-1]:
        raise ValueError("v39 transition feature and action shapes are invalid.")
    if not enabled:
        return state_tensor
    return array_module.concatenate((state_tensor, action), axis=-1)


def actor_candidate_checkpoint_due(
    *,
    local_step: int,
    max_updates: int,
    checkpoint_every: int,
) -> bool:
    """Return whether a real-environment Actor candidate must be persisted."""

    if local_step <= 0 or max_updates <= 0 or local_step > max_updates:
        raise ValueError("v39 Actor checkpoint steps are invalid.")
    if checkpoint_every < 0:
        raise ValueError("v39 Actor checkpoint interval cannot be negative.")
    return bool(
        checkpoint_every
        and (local_step % checkpoint_every == 0 or local_step == max_updates)
    )


def train_v39_imagined_actor_critic(
    *,
    replay_path: Path,
    replay_manifest_path: Path,
    world_model_checkpoint: Path,
    output_dir: Path,
    max_updates: int,
    sequence_length: int = 16,
    batch_size: int = 16,
    imagination_horizon: int = 40,
    validation_every: int = 25,
    validation_checkpoint_every: int = 0,
    seed: int = 7,
    resume_actor_checkpoint: Path | None = None,
    actor_learning_rate: float = 3.0e-5,
    lagrange_learning_rate: float = 0.005,
    initial_cost_multipliers: tuple[float, ...] = (
        20.0,
        2.0,
        2.0,
        2.0,
        2.0,
        10.0,
        20.0,
        1.0,
        2.0,
    ),
    exploration_standard_deviation: float = 0.08,
    service_denial_regularization: float = 2.0,
    delay_regularization: float = 0.5,
    speed_regularization: float = 0.0,
    delay_residual_bias: float = -1.0,
    speed_reduction_bias: float = 0.0,
    delay_logit_temperature: float = 4.0,
    speed_logit_temperature: float = 1.0,
    causal_advantage_sequence_fraction: float = 0.0,
    causal_countertrend_sequence_fraction: float = 0.0,
    counterfactual_incremental_cost: bool = False,
    option_cost_auxiliary_scale: float = 0.0,
    causal_option_reward: bool = False,
    causal_option_advantage_scale: float = 4.0,
    detach_absolute_option_reward_for_actor: bool = False,
    causal_preference_ranking_scale: float = 0.0,
    causal_preference_temperature: float = 0.05,
    environment_winner_residual_anchor_scale: float = 0.0,
) -> dict[str, Any]:
    if max_updates <= 0 or sequence_length <= 0 or batch_size <= 0:
        raise ValueError("v39 training sizes must be positive.")
    if validation_checkpoint_every < 0:
        raise ValueError("v39 validation checkpoint interval cannot be negative.")
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    import elements
    import jax
    import jax.numpy as jnp
    import ninjax as nj
    import optax

    project_root = Path(__file__).resolve().parents[3]
    dreamer_root = project_root / "third_party" / "dreamerv3"
    if str(dreamer_root) not in sys.path:
        sys.path.insert(0, str(dreamer_root))
    import embodied
    import embodied.jax.nets as dreamer_nets
    from dreamerv3 import rssm

    try:
        jax.config.update("jax_platforms", "cuda")
    except Exception:
        pass
    dreamer_nets.COMPUTE_DTYPE = jnp.float32
    if jax.default_backend() != "gpu":
        raise RuntimeError(
            f"v39 imagined training requires GPU, got {jax.default_backend()}."
        )

    manifest = json.loads(Path(replay_manifest_path).read_text(encoding="utf-8"))
    _validate_replay_manifest(manifest)
    validation_seeds = tuple(
        int(value)
        for value in manifest.get(
            "validation_seeds",
            (
                [manifest["validation_seed"]]
                if manifest.get("validation_seed") is not None
                else []
            ),
        )
    )
    dataset = load_roadside_sequences(
        Path(replay_path),
        sequence_length=sequence_length,
        train_seeds=tuple(int(value) for value in manifest["train_seeds"]),
        validation_seeds=validation_seeds,
        validation_tail_fraction=0.0,
    )
    if len(dataset["starts"]["train"]) < batch_size:
        raise ValueError("v39 Replay has insufficient training sequences.")
    if (
        causal_option_reward
        or causal_preference_ranking_scale > 0.0
        or environment_winner_residual_anchor_scale > 0.0
    ) and manifest.get("option_advantage_actor_eligible") is not True:
        raise ValueError(
            "v39 Replay option contrasts are diagnostic-only and cannot drive "
            "Actor causal losses."
        )
    if (
        causal_preference_ranking_scale > 0.0
        or environment_winner_residual_anchor_scale > 0.0
    ) and not {
        "option_reference_action",
        "option_advantage_target",
        "option_advantage_mask",
    } <= set(dataset["arrays"]):
        raise ValueError(
            "v39 causal preference ranking requires matched Replay fields."
        )
    if environment_winner_residual_anchor_scale > 0.0:
        arrays = dataset["arrays"]
        required = {
            "selected_action_mask",
            "option_advantage_reference_row",
        }
        if not required <= set(arrays):
            raise ValueError(
                "v39 environment-winner anchor requires selected-action Replay fields."
            )
        if "option_reference_selected_action_mask" not in arrays:
            selected = np.asarray(arrays["selected_action_mask"], np.float32)
            reference_rows = np.asarray(
                arrays["option_advantage_reference_row"], np.int64
            )
            valid = reference_rows >= 0
            if np.any(reference_rows[valid] >= len(selected)):
                raise ValueError("v39 matched reference row is outside Replay.")
            reference_selected = np.zeros_like(selected)
            reference_selected[valid] = selected[reference_rows[valid]]
            arrays["option_reference_selected_action_mask"] = reference_selected
    validation_batch_size = min(batch_size, len(dataset["starts"]["validation"]))
    if validation_batch_size <= 0:
        raise ValueError("v39 Replay has no validation sequences.")

    world_payload = _load_checkpoint(Path(world_model_checkpoint))
    current_replay_sha256 = str(manifest["replay_sha256"])
    current_world_checkpoint_sha256 = _sha256(
        Path(world_model_checkpoint) / "checkpoint.pkl"
    )
    world_config = RoadsideWorldModelConfig(**world_payload["config"])
    if world_config.action_dimension != int(
        manifest["action_dimension"]
    ) or world_config.cost_dimension != int(manifest["cost_dimension"]):
        raise ValueError("v39 World Model dimensions do not match Replay.")
    model = make_official_roadside_world_model(
        world_config,
        elements=elements,
        embodied=embodied,
        rssm=rssm,
        jnp=jnp,
    )
    if counterfactual_incremental_cost and (
        model.option_cost is None or not world_config.option_cost_state_conditioned
    ):
        raise ValueError(
            "v39 counterfactual Actor requires a state-conditioned option-cost head."
        )
    if option_cost_auxiliary_scale > 0.0 and (
        model.option_cost is None or not world_config.option_cost_state_conditioned
    ):
        raise ValueError(
            "v39 attributed option-cost Actor requires a state-conditioned head."
        )
    if causal_option_reward and (
        model.option_rew is None or not world_config.option_cost_state_conditioned
    ):
        raise ValueError(
            "v39 causal Actor requires a state-conditioned option-reward head."
        )
    world_params = jax.tree.map(jnp.asarray, world_payload["params"])
    latent_dimension = (
        world_config.deterministic_state_dimension
        + world_config.stochastic_state_dimension * world_config.stochastic_classes
    )
    config = V39ImaginedActorCriticConfig(
        latent_dimension=latent_dimension,
        action_dimension=world_config.action_dimension,
        maximum_icvs=world_config.action_dimension // 4,
        cost_dimension=world_config.cost_dimension,
        imagination_horizon=imagination_horizon,
        actor_learning_rate=actor_learning_rate,
        lagrange_learning_rate=lagrange_learning_rate,
        initial_cost_multipliers=tuple(initial_cost_multipliers),
        exploration_standard_deviation=exploration_standard_deviation,
        service_denial_regularization=service_denial_regularization,
        delay_regularization=delay_regularization,
        speed_regularization=speed_regularization,
        delay_residual_bias=delay_residual_bias,
        speed_reduction_bias=speed_reduction_bias,
        delay_logit_temperature=delay_logit_temperature,
        speed_logit_temperature=speed_logit_temperature,
        causal_advantage_sequence_fraction=(causal_advantage_sequence_fraction),
        causal_countertrend_sequence_fraction=(causal_countertrend_sequence_fraction),
        counterfactual_incremental_cost=counterfactual_incremental_cost,
        option_cost_auxiliary_scale=option_cost_auxiliary_scale,
        causal_option_reward=causal_option_reward,
        causal_option_advantage_scale=causal_option_advantage_scale,
        detach_absolute_option_reward_for_actor=(
            detach_absolute_option_reward_for_actor
        ),
        causal_preference_ranking_scale=causal_preference_ranking_scale,
        causal_preference_temperature=causal_preference_temperature,
        environment_winner_residual_anchor_scale=(
            environment_winner_residual_anchor_scale
        ),
    )
    rng = jax.random.PRNGKey(seed)
    rng, init_key = jax.random.split(rng)
    actor_params, reward_critic_params, cost_critic_params = (
        init_v39_actor_critic_params(init_key, config, jax=jax, jnp=jnp)
    )
    lagrange = jnp.asarray(config.initial_cost_multipliers, jnp.float32)
    start_step = 0
    optimizer_reset_on_resume = False
    policy_reset_on_resume = False
    critic_reset_on_resume = False
    lagrange_reset_on_resume = False
    replay_changed_on_resume = False
    world_model_changed_on_resume = False
    if resume_actor_checkpoint is not None:
        resume = load_v39_actor_checkpoint(Path(resume_actor_checkpoint))
        resume_semantics = resume.get("control_semantics")
        if resume_semantics not in {
            V39_CONTROL_SEMANTICS,
            *V39_PARAMETER_COMPATIBLE_PREDECESSOR_SEMANTICS,
        }:
            raise ValueError("v39 Actor resume control semantics are incompatible.")
        previous_config = V39ImaginedActorCriticConfig(**resume["config"])
        if not actor_resume_config_is_compatible(previous_config, config):
            raise ValueError("v39 Actor resume configuration differs.")
        initialization_changed = (
            resume.get("actor_initialization_semantics")
            != V39_ACTOR_INITIALIZATION_SEMANTICS
        )
        execution_dynamics_changed = actor_value_state_reset_required(resume_semantics)
        data_optimizer_reset, data_critic_reset = actor_resume_data_reset_requirements(
            resume,
            replay_sha256=current_replay_sha256,
            world_model_checkpoint_sha256=current_world_checkpoint_sha256,
        )
        replay_changed_on_resume = (
            str(resume.get("replay_sha256", "")) != current_replay_sha256
        )
        world_model_changed_on_resume = (
            str(resume.get("world_model_checkpoint_sha256", ""))
            != current_world_checkpoint_sha256
        )
        optimizer_reset_on_resume = bool(
            initialization_changed
            or execution_dynamics_changed
            or data_optimizer_reset
            or actor_optimizer_reset_required(previous_config, config)
        )
        policy_reset_on_resume = bool(
            initialization_changed
            or actor_control_semantics_reset_required(resume_semantics)
            or actor_policy_reset_required(previous_config, config)
        )
        critic_reset_on_resume = bool(
            execution_dynamics_changed or policy_reset_on_resume or data_critic_reset
        )
        lagrange_reset_on_resume = actor_lagrange_reset_required(
            previous_config, config
        )
        if not policy_reset_on_resume:
            actor_params = jax.tree.map(jnp.asarray, resume["actor_params"])
        if not critic_reset_on_resume:
            reward_critic_params = jax.tree.map(
                jnp.asarray, resume["reward_critic_params"]
            )
            cost_critic_params = jax.tree.map(jnp.asarray, resume["cost_critic_params"])
            lagrange = jnp.asarray(
                (
                    config.initial_cost_multipliers
                    if lagrange_reset_on_resume
                    else resume["lagrange_multipliers"]
                ),
                jnp.float32,
            )
            start_step = int(resume["global_step"])
        else:
            # Execution-domain changes invalidate value targets and Adam
            # moments, but a parameter-compatible residual policy remains a
            # useful warm start. Objective migrations may still reset that
            # policy independently above.
            lagrange = jnp.asarray(config.initial_cost_multipliers, jnp.float32)
            start_step = 0

    slow_reward_critic = jax.tree.map(
        jnp.asarray,
        (
            resume["slow_reward_critic_params"]
            if resume_actor_checkpoint is not None
            and "slow_reward_critic_params" in resume
            and not critic_reset_on_resume
            else reward_critic_params
        ),
    )
    slow_cost_critic = jax.tree.map(
        jnp.asarray,
        (
            resume["slow_cost_critic_params"]
            if resume_actor_checkpoint is not None
            and "slow_cost_critic_params" in resume
            and not critic_reset_on_resume
            else cost_critic_params
        ),
    )
    actor_optimizer = optax.chain(
        optax.clip_by_global_norm(config.gradient_clip),
        optax.adam(config.actor_learning_rate),
    )
    critic_optimizer = optax.chain(
        optax.clip_by_global_norm(config.gradient_clip),
        optax.adam(config.critic_learning_rate),
    )
    actor_optimizer_state = (
        jax.tree.map(jnp.asarray, resume["actor_optimizer_state"])
        if resume_actor_checkpoint is not None
        and "actor_optimizer_state" in resume
        and not optimizer_reset_on_resume
        else actor_optimizer.init(actor_params)
    )
    reward_optimizer_state = (
        jax.tree.map(jnp.asarray, resume["reward_optimizer_state"])
        if resume_actor_checkpoint is not None
        and "reward_optimizer_state" in resume
        and not optimizer_reset_on_resume
        else critic_optimizer.init(reward_critic_params)
    )
    cost_optimizer_state = (
        jax.tree.map(jnp.asarray, resume["cost_optimizer_state"])
        if resume_actor_checkpoint is not None
        and "cost_optimizer_state" in resume
        and not optimizer_reset_on_resume
        else critic_optimizer.init(cost_critic_params)
    )

    def rollout(
        batch: Mapping[str, Any],
        current_actor: Any,
        current_reward_critic: Any,
        current_cost_critic: Any,
        current_slow_reward: Any,
        current_slow_cost: Any,
        exploration_std: float,
    ) -> Mapping[str, Any]:
        starts = model.posterior_decision_starts(
            batch, config.posterior_starts_per_sequence, False
        )
        start_tensor = model.feat2tensor(starts)
        slot_mask = batch["action_mask"][
            :, -config.posterior_starts_per_sequence :
        ].reshape((-1, config.maximum_icvs))
        field_mask = jnp.repeat(slot_mask, config.action_fields_per_icv, axis=-1)

        mean = v39_actor_mean(current_actor, start_tensor, config, jax=jax, jnp=jnp)
        noise = jax.random.normal(nj.seed(), mean.shape)
        raw_option_action = (
            jnp.clip(mean + exploration_std * noise, 0.0, 1.0) * field_mask
        )
        option_action = quantize_imagined_service_priority(
            raw_option_action,
            step=V39_SERVICE_PRIORITY_QUANTIZATION_STEP,
            array_module=jnp,
            stop_gradient=jax.lax.stop_gradient,
        )
        policy_mean_action = quantize_imagined_service_priority(
            mean * field_mask,
            step=V39_SERVICE_PRIORITY_QUANTIZATION_STEP,
            array_module=jnp,
            stop_gradient=jax.lax.stop_gradient,
        )
        if config.causal_preference_ranking_scale > 0.0:
            preference = matched_preference_ranking_metrics(
                policy_action=policy_mean_action,
                behavior_action=batch["action_vector"][
                    :, -config.posterior_starts_per_sequence :
                ].reshape((-1, config.action_dimension)),
                reference_action=batch["option_reference_action"][
                    :, -config.posterior_starts_per_sequence :
                ].reshape((-1, config.action_dimension)),
                advantage_target=batch["option_advantage_target"][
                    :, -config.posterior_starts_per_sequence :
                ].reshape(-1),
                pair_mask=batch["option_advantage_mask"][
                    :, -config.posterior_starts_per_sequence :
                ].reshape(-1),
                field_mask=field_mask,
                temperature=config.causal_preference_temperature,
                array_module=jnp,
            )
        else:
            zero = jnp.asarray(0.0, jnp.float32)
            preference = {
                "loss": zero,
                "accuracy": zero,
                "gap": zero,
                "count": zero,
            }
        if config.environment_winner_residual_anchor_scale > 0.0:
            winner_anchor = matched_environment_winner_residual_metrics(
                policy_action=policy_mean_action,
                behavior_action=batch["action_vector"][
                    :, -config.posterior_starts_per_sequence :
                ].reshape((-1, config.action_dimension)),
                reference_action=batch["option_reference_action"][
                    :, -config.posterior_starts_per_sequence :
                ].reshape((-1, config.action_dimension)),
                behavior_selected_mask=batch["selected_action_mask"][
                    :, -config.posterior_starts_per_sequence :
                ].reshape((-1, config.maximum_icvs)),
                reference_selected_mask=batch["option_reference_selected_action_mask"][
                    :, -config.posterior_starts_per_sequence :
                ].reshape((-1, config.maximum_icvs)),
                advantage_target=batch["option_advantage_target"][
                    :, -config.posterior_starts_per_sequence :
                ].reshape(-1),
                pair_mask=batch["option_advantage_mask"][
                    :, -config.posterior_starts_per_sequence :
                ].reshape(-1),
                array_module=jnp,
            )
        else:
            zero = jnp.asarray(0.0, jnp.float32)
            winner_anchor = {
                "loss": zero,
                "mae": zero,
                "residual_contrast": zero,
                "count": zero,
            }
        # A roadside action creates one atomic reservation option. In the real
        # environment that vehicle is then transaction-locked and its action
        # mask becomes zero until completion or rollback. Repeating the same
        # residual on every imagined frame changes its meaning and trains on an
        # action sequence that never occurs in Replay.
        action_sequence = one_shot_option_action_sequence(
            option_action,
            imagination_horizon=config.imagination_horizon,
            array_module=jnp,
        )
        _carry, imagined_feat, imagined_action = model.dyn.imagine(
            starts,
            {world_config.action_key: action_sequence},
            config.imagination_horizon,
            True,
        )
        next_tensor = model.feat2tensor(imagined_feat)
        state_tensor = jnp.concatenate(
            (start_tensor[:, None], next_tensor[:, :-1]), axis=1
        )
        action = imagined_action[world_config.action_key]
        action_rows = action.reshape(
            (*action.shape[:-1], config.maximum_icvs, config.action_fields_per_icv)
        )
        active = slot_mask[:, None, :]
        active_count = jnp.maximum(active.sum(-1), 1.0)
        decision_step = (
            jnp.zeros((1, config.imagination_horizon), jnp.float32).at[:, 0].set(1.0)
        )
        option_rows = option_action.reshape(
            (-1, config.maximum_icvs, config.action_fields_per_icv)
        )
        (
            service_probability,
            delay_residual_fraction,
            speed_reduction_fraction,
        ) = active_slot_action_statistics(
            option_rows,
            slot_mask,
            array_module=jnp,
        )
        active_slot_total = jnp.maximum(slot_mask.sum(), 1.0)
        priority_mean = (option_rows[..., 1] * slot_mask).sum() / active_slot_total
        priority_variance = (
            jnp.square(option_rows[..., 1] - priority_mean) * slot_mask
        ).sum() / active_slot_total
        priority_standard_deviation = jnp.sqrt(jnp.maximum(priority_variance, 0.0))
        speed_low_saturation_fraction = (
            (option_rows[..., 3] < 0.01).astype(jnp.float32) * slot_mask
        ).sum() / active_slot_total
        service_denial_regularization = (
            config.service_denial_regularization
            * ((1.0 - action_rows[..., 0]) * active).sum(-1)
            / active_count
        ) * decision_step
        residual_regularization = (
            (
                config.delay_regularization * (action_rows[..., 2] * active).sum(-1)
                + config.speed_regularization * (action_rows[..., 3] * active).sum(-1)
            )
            / active_count
            * decision_step
        )
        analytic_regularization = (
            service_denial_regularization + residual_regularization
        )
        reward_features = _action_conditioned_transition_features(
            state_tensor,
            action,
            enabled=world_config.reward_action_conditioned,
            array_module=jnp,
        )
        dynamics_reward = model.rew(reward_features, 2).pred()
        option_context = jax.lax.stop_gradient(start_tensor)
        causal_option_reward_prediction = jnp.zeros_like(dynamics_reward[:, 0])
        causal_option_advantage_prediction = jnp.zeros_like(dynamics_reward[:, 0])
        if config.causal_option_reward:
            semantic_option_action = canonicalize_option_action(
                option_action,
                slot_mask,
                enabled=world_config.option_action_semantic_canonicalization,
                array_module=jnp,
            )
            option_prediction_features = jnp.concatenate(
                (
                    option_context,
                    world_config.option_reward_action_scale * semantic_option_action,
                ),
                axis=-1,
            )
            causal_option_reward_prediction = model.option_rew(
                option_prediction_features, 1
            ).pred()
            if config.detach_absolute_option_reward_for_actor:
                # Absolute option return is dominated by scene difficulty and
                # is retained as a value baseline only. The matched advantage
                # head supplies the identifiable same-state action gradient.
                causal_option_reward_prediction = jax.lax.stop_gradient(
                    causal_option_reward_prediction
                )
            if model.option_adv is not None:
                causal_option_advantage_prediction = model.option_adv(
                    option_prediction_features, 1
                ).pred()
                causal_option_reward_prediction = (
                    causal_option_reward_prediction
                    + config.causal_option_advantage_scale
                    * causal_option_advantage_prediction
                )
            dynamics_reward = dynamics_reward.at[:, 0].set(
                causal_option_reward_prediction
            )
        reward = dynamics_reward - analytic_regularization
        if model.cost is None:
            raise RuntimeError("v39 World Model has no cost head.")
        cost_features = _action_conditioned_transition_features(
            state_tensor,
            action,
            enabled=world_config.cost_action_conditioned,
            array_module=jnp,
        )
        cost_output = model.cost(cost_features, 2)
        if world_config.cost_hurdle_head:
            if model.cost_event is None:
                raise RuntimeError("v39 World Model has no cost event head.")
            cost, _, _ = hurdle_cost_prediction(
                cost_output,
                model.cost_event(cost_features, 2),
                positive_weights=world_config.positive_cost_field_weights,
                array_module=jnp,
            )
        else:
            cost = jnp.maximum(0.0, cost_output.pred())
        continuation = model.con(next_tensor, 2).prob(jnp.ones_like(reward))
        reward_critic_tensor = jax.lax.stop_gradient(state_tensor)
        reward_symlog = _mlp(current_reward_critic, reward_critic_tensor, jnp)[..., 0]
        cost_prediction = _mlp(current_cost_critic, reward_critic_tensor, jnp)
        slow_reward_symlog = _mlp(current_slow_reward, next_tensor, jnp)[..., 0]
        slow_reward_value = jnp.sign(slow_reward_symlog) * jnp.expm1(
            jnp.abs(slow_reward_symlog)
        )
        slow_cost_value = jnp.maximum(0.0, _mlp(current_slow_cost, next_tensor, jnp))
        reward_returns = _lambda_returns(
            reward,
            continuation,
            jax.lax.stop_gradient(slow_reward_value),
            discount=config.discount,
            lambda_=config.lambda_return,
            jnp=jnp,
        )
        cost_returns = _lambda_returns(
            cost,
            continuation,
            jax.lax.stop_gradient(slow_cost_value),
            discount=config.discount,
            lambda_=config.lambda_return,
            jnp=jnp,
        )
        incremental_cost_returns = cost_returns
        baseline_cost = jnp.zeros_like(cost)
        attributed_option_cost = jnp.zeros(
            (option_action.shape[0], config.cost_dimension), jnp.float32
        )
        attributed_option_cost_residual_sensitivity = jnp.asarray(0.0, jnp.float32)
        if config.option_cost_auxiliary_scale > 0.0:
            semantic_option_action = canonicalize_option_action(
                option_action,
                slot_mask,
                enabled=world_config.option_action_semantic_canonicalization,
                array_module=jnp,
            )
            option_cost_action = (
                world_config.option_reward_action_scale * semantic_option_action
                if world_config.option_state_action_interaction
                else option_action
            )
            attributed_option_cost = jnp.maximum(
                0.0,
                model.option_cost(
                    jnp.concatenate((option_context, option_cost_action), axis=-1), 1
                ).pred(),
            )
            efss_option_action = jax.lax.stop_gradient(
                option_rows.at[..., 2:].set(0.0).reshape(option_action.shape)
            )
            semantic_efss_option_action = canonicalize_option_action(
                efss_option_action,
                slot_mask,
                enabled=world_config.option_action_semantic_canonicalization,
                array_module=jnp,
            )
            efss_option_cost_action = (
                world_config.option_reward_action_scale * semantic_efss_option_action
                if world_config.option_state_action_interaction
                else efss_option_action
            )
            efss_option_cost = jnp.maximum(
                0.0,
                model.option_cost(
                    jnp.concatenate((option_context, efss_option_cost_action), axis=-1),
                    1,
                ).pred(),
            )
            attributed_option_cost_residual_sensitivity = jnp.abs(
                attributed_option_cost - efss_option_cost
            ).mean()
        if config.counterfactual_incremental_cost:
            # The randomized action-only head estimates causal option cost.
            # Compare residual timing/speed against the same service and
            # priority decision at the physical EFSS boundary.
            baseline_option_rows = option_rows.at[..., 2:].set(0.0)
            baseline_option_action = jax.lax.stop_gradient(
                baseline_option_rows.reshape(option_action.shape)
            )
            semantic_option_action = canonicalize_option_action(
                option_action,
                slot_mask,
                enabled=world_config.option_action_semantic_canonicalization,
                array_module=jnp,
            )
            semantic_baseline_option_action = canonicalize_option_action(
                baseline_option_action,
                slot_mask,
                enabled=world_config.option_action_semantic_canonicalization,
                array_module=jnp,
            )
            option_cost_action = (
                world_config.option_reward_action_scale * semantic_option_action
                if world_config.option_state_action_interaction
                else option_action
            )
            baseline_option_cost_action = (
                world_config.option_reward_action_scale
                * semantic_baseline_option_action
                if world_config.option_state_action_interaction
                else baseline_option_action
            )
            option_cost = jnp.maximum(
                0.0,
                model.option_cost(
                    jnp.concatenate((option_context, option_cost_action), axis=-1), 1
                ).pred(),
            )
            baseline_option_cost = jnp.maximum(
                0.0,
                model.option_cost(
                    jnp.concatenate(
                        (option_context, baseline_option_cost_action), axis=-1
                    ),
                    1,
                ).pred(),
            )
            incremental_option_cost = option_cost - jax.lax.stop_gradient(
                baseline_option_cost
            )
            incremental_cost_returns = (
                jnp.zeros_like(cost_returns).at[:, 0, :].set(incremental_option_cost)
            )
            baseline_cost = baseline_cost.at[:, 0, :].set(baseline_option_cost)
        probability = jnp.clip(mean, 1.0e-6, 1.0 - 1.0e-6)
        entropy = -(
            probability * jnp.log(probability)
            + (1.0 - probability) * jnp.log1p(-probability)
        )
        active_field = field_mask
        entropy = (entropy * active_field).sum(-1) / jnp.maximum(
            active_field.sum(-1), 1.0
        )
        weights = jnp.concatenate(
            (
                jnp.ones_like(continuation[:, :1]),
                jnp.cumprod(config.discount * continuation[:, :-1], axis=1),
            ),
            axis=1,
        )
        return {
            "action": option_action,
            "reward": reward,
            "cost": cost,
            "reward_returns": reward_returns,
            "cost_returns": cost_returns,
            "incremental_cost_returns": incremental_cost_returns,
            "baseline_cost": baseline_cost,
            "attributed_option_cost": attributed_option_cost,
            "attributed_option_cost_residual_sensitivity": (
                attributed_option_cost_residual_sensitivity
            ),
            "reward_critic_symlog": reward_symlog,
            "cost_critic_prediction": cost_prediction,
            "weights": weights,
            "entropy": entropy,
            "continuation": continuation,
            "active_slot_count": slot_mask.sum(),
            "service_probability": service_probability,
            "priority_mean": priority_mean,
            "priority_standard_deviation": priority_standard_deviation,
            "delay_residual_fraction": delay_residual_fraction,
            "speed_reduction_fraction": speed_reduction_fraction,
            "speed_low_saturation_fraction": speed_low_saturation_fraction,
            "service_denial_regularization": service_denial_regularization,
            "analytic_regularization": analytic_regularization,
            "causal_option_reward": causal_option_reward_prediction,
            "causal_option_advantage": causal_option_advantage_prediction,
            "causal_preference_ranking_loss": preference["loss"],
            "causal_preference_ranking_accuracy": preference["accuracy"],
            "causal_preference_ranking_gap": preference["gap"],
            "causal_preference_pair_count": preference["count"],
            "environment_winner_residual_anchor_loss": winner_anchor["loss"],
            "environment_winner_residual_anchor_mae": winner_anchor["mae"],
            "environment_winner_residual_contrast": winner_anchor["residual_contrast"],
            "environment_winner_residual_pair_count": winner_anchor["count"],
        }

    pure_rollout = nj.pure(rollout)

    def total_loss(
        current_actor: Any,
        current_reward_critic: Any,
        current_cost_critic: Any,
        current_slow_reward: Any,
        current_slow_cost: Any,
        current_lagrange: Any,
        batch: Mapping[str, Any],
        update_seed: Any,
        exploration_std: float,
    ):
        _unused, result = pure_rollout(
            world_params,
            batch,
            current_actor,
            current_reward_critic,
            current_cost_critic,
            current_slow_reward,
            current_slow_cost,
            exploration_std,
            seed=update_seed,
        )
        weights = jax.lax.stop_gradient(result["weights"])
        reward_returns = result["reward_returns"]
        cost_returns = result["cost_returns"]
        raw_actor_cost_returns = result["incremental_cost_returns"]
        cost_return_normalization_mass = lambda_trace_normalization_mass(
            horizon=config.imagination_horizon,
            discount=config.discount,
            lambda_=config.lambda_return,
        )
        # Full rollout costs are lambda-return sums, while the dual limits and
        # multiplier updates are defined per imagined step. Convert only the
        # full-cost objective to the same scale. A counterfactual option cost is
        # already a one-shot delta and must remain unscaled.
        actor_cost_returns = raw_actor_cost_returns
        if not config.counterfactual_incremental_cost:
            actor_cost_returns = actor_cost_returns / cost_return_normalization_mass
            if config.option_cost_auxiliary_scale > 0.0:
                actor_cost_returns = actor_cost_returns.at[:, 0, :].add(
                    config.option_cost_auxiliary_scale
                    * result["attributed_option_cost"]
                )
        reward_scale = jax.lax.stop_gradient(jnp.maximum(jnp.std(reward_returns), 1.0))
        constrained_return = reward_returns / reward_scale - (
            actor_cost_returns * current_lagrange[None, None, :]
        ).sum(-1)
        # This is an option-value objective: only the first imagined frame is a
        # policy decision, while its consequences propagate through the full
        # lambda return. Later frames train the critics but are not fictitious
        # repeated Actor decisions.
        actor_objective = (
            constrained_return[:, 0]
            + config.entropy_scale * result["entropy"]
            - config.causal_preference_ranking_scale
            * result["causal_preference_ranking_loss"]
            - config.environment_winner_residual_anchor_scale
            * result["environment_winner_residual_anchor_loss"]
        ).mean()
        reward_target = jax.lax.stop_gradient(
            jnp.sign(reward_returns) * jnp.log1p(jnp.abs(reward_returns))
        )
        reward_critic_loss = (
            weights * jnp.square(result["reward_critic_symlog"] - reward_target)
        ).sum() / jnp.maximum(weights.sum(), 1.0)
        cost_target = jax.lax.stop_gradient(cost_returns)
        cost_critic_loss = (
            weights[..., None]
            * jnp.square(result["cost_critic_prediction"] - cost_target)
        ).sum() / jnp.maximum(weights.sum() * config.cost_dimension, 1.0)
        total = -actor_objective + reward_critic_loss + cost_critic_loss
        return total, {
            "actor_loss": -actor_objective,
            "reward_critic_loss": reward_critic_loss,
            "cost_critic_loss": cost_critic_loss,
            "imagined_reward_mean": result["reward"].mean(),
            "causal_option_reward_mean": result["causal_option_reward"].mean(),
            "causal_option_advantage_mean": result["causal_option_advantage"].mean(),
            "causal_preference_ranking_loss": result["causal_preference_ranking_loss"],
            "causal_preference_ranking_accuracy": result[
                "causal_preference_ranking_accuracy"
            ],
            "causal_preference_ranking_gap": result["causal_preference_ranking_gap"],
            "causal_preference_pair_count": result["causal_preference_pair_count"],
            "environment_winner_residual_anchor_loss": result[
                "environment_winner_residual_anchor_loss"
            ],
            "environment_winner_residual_anchor_mae": result[
                "environment_winner_residual_anchor_mae"
            ],
            "environment_winner_residual_contrast": result[
                "environment_winner_residual_contrast"
            ],
            "environment_winner_residual_pair_count": result[
                "environment_winner_residual_pair_count"
            ],
            "imagined_return_mean": reward_returns.mean(),
            "constrained_return_mean": constrained_return.mean(),
            "imagined_cost_mean": result["cost"].mean(),
            "imagined_cost_by_field": result["cost"].mean(axis=(0, 1)),
            "imagined_baseline_cost_by_field": result["baseline_cost"].mean(
                axis=(0, 1)
            ),
            "imagined_incremental_cost_return_by_field": actor_cost_returns[:, 0].mean(
                axis=0
            ),
            "imagined_raw_actor_cost_return_by_field": raw_actor_cost_returns[
                :, 0
            ].mean(axis=0),
            "actor_cost_return_normalization_mass": jnp.asarray(
                cost_return_normalization_mass, jnp.float32
            ),
            "attributed_option_cost_by_field": result["attributed_option_cost"].mean(
                axis=0
            ),
            "attributed_option_cost_residual_sensitivity": result[
                "attributed_option_cost_residual_sensitivity"
            ],
            "actor_entropy": result["entropy"].mean(),
            "action_mean": result["action"].mean(),
            "action_standard_deviation": result["action"].std(),
            "active_slot_count": result["active_slot_count"],
            "service_probability_mean": result["service_probability"].mean(),
            "priority_mean": result["priority_mean"],
            "priority_standard_deviation": result["priority_standard_deviation"],
            "delay_residual_fraction_mean": result["delay_residual_fraction"].mean(),
            "speed_reduction_fraction_mean": result["speed_reduction_fraction"].mean(),
            "speed_low_saturation_fraction": result["speed_low_saturation_fraction"],
            "service_denial_regularization_mean": result[
                "service_denial_regularization"
            ].mean(),
            "analytic_regularization_mean": result["analytic_regularization"].mean(),
        }

    @jax.jit
    def update(
        current_actor: Any,
        current_reward_critic: Any,
        current_cost_critic: Any,
        current_slow_reward: Any,
        current_slow_cost: Any,
        current_lagrange: Any,
        actor_opt_state: Any,
        reward_opt_state: Any,
        cost_opt_state: Any,
        batch: Mapping[str, Any],
        update_seed: Any,
    ):
        (loss, metrics), gradients = jax.value_and_grad(
            total_loss, argnums=(0, 1, 2), has_aux=True
        )(
            current_actor,
            current_reward_critic,
            current_cost_critic,
            current_slow_reward,
            current_slow_cost,
            current_lagrange,
            batch,
            update_seed,
            config.exploration_standard_deviation,
        )
        actor_grad, reward_grad, cost_grad = gradients
        actor_updates, next_actor_opt = actor_optimizer.update(
            actor_grad, actor_opt_state, current_actor
        )
        reward_updates, next_reward_opt = critic_optimizer.update(
            reward_grad, reward_opt_state, current_reward_critic
        )
        cost_updates, next_cost_opt = critic_optimizer.update(
            cost_grad, cost_opt_state, current_cost_critic
        )
        next_actor = optax.apply_updates(current_actor, actor_updates)
        next_reward = optax.apply_updates(current_reward_critic, reward_updates)
        next_cost = optax.apply_updates(current_cost_critic, cost_updates)
        next_slow_reward = jax.tree.map(
            lambda slow, online: (1.0 - config.slow_critic_tau) * slow
            + config.slow_critic_tau * online,
            current_slow_reward,
            next_reward,
        )
        next_slow_cost = jax.tree.map(
            lambda slow, online: (1.0 - config.slow_critic_tau) * slow
            + config.slow_critic_tau * online,
            current_slow_cost,
            next_cost,
        )
        dual_signal = (
            metrics["imagined_incremental_cost_return_by_field"]
            if config.counterfactual_incremental_cost
            else metrics["imagined_cost_by_field"]
        )
        limits = (
            jnp.zeros(config.cost_dimension, jnp.float32)
            if config.counterfactual_incremental_cost
            else jnp.asarray(config.cost_limits, jnp.float32)
        )
        next_lagrange = jnp.clip(
            current_lagrange
            + config.lagrange_learning_rate
            * (jax.lax.stop_gradient(dual_signal) - limits),
            0.0,
            config.maximum_lagrange_multiplier,
        )
        return (
            next_actor,
            next_reward,
            next_cost,
            next_slow_reward,
            next_slow_cost,
            next_lagrange,
            next_actor_opt,
            next_reward_opt,
            next_cost_opt,
            {
                **metrics,
                "total_loss": loss,
                "actor_gradient_norm": optax.tree.norm(actor_grad),
                "reward_critic_gradient_norm": optax.tree.norm(reward_grad),
                "cost_critic_gradient_norm": optax.tree.norm(cost_grad),
                "lagrange_mean": next_lagrange.mean(),
                "lagrange_maximum": next_lagrange.max(),
                "lagrange_by_field": next_lagrange,
            },
        )

    sampling_rng = np.random.default_rng(seed)
    sampling_strata = {
        split: build_v39_sequence_sampling_strata(
            dataset,
            split=split,
            posterior_starts_per_sequence=config.posterior_starts_per_sequence,
        )
        for split in ("train", "validation")
    }

    def sample_batch(
        split: str, size: int
    ) -> tuple[dict[str, Any], float, float, float]:
        positions, sampled_active_fraction = stratified_v39_sequence_positions(
            dataset,
            split=split,
            batch_size=size,
            posterior_starts_per_sequence=config.posterior_starts_per_sequence,
            active_sequence_fraction=config.active_sequence_fraction,
            causal_advantage_sequence_fraction=(
                config.causal_advantage_sequence_fraction
            ),
            causal_countertrend_sequence_fraction=(
                config.causal_countertrend_sequence_fraction
            ),
            sampling_strata=sampling_strata[split],
            rng=sampling_rng,
        )
        batch = {
            key: jnp.asarray(value)
            for key, value in roadside_sequence_batch(
                dataset,
                split=split,
                batch_size=size,
                start_positions=np.asarray(positions, np.int64),
            ).items()
        }
        sampled_advantage_fraction = float(
            np.mean(sampling_strata[split].causal_advantage_mask[positions])
        )
        sampled_countertrend_fraction = float(
            np.mean(sampling_strata[split].countertrend_mask[positions])
        )
        return (
            batch,
            sampled_active_fraction,
            sampled_advantage_fraction,
            sampled_countertrend_fraction,
        )

    (
        validation_batch,
        validation_active_fraction,
        validation_advantage_fraction,
        validation_countertrend_fraction,
    ) = sample_batch("validation", validation_batch_size)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    validation_checkpoint_dirs: list[Path] = []
    initial_checkpoint_dir: Path | None = None
    if validation_checkpoint_every:
        initial_payload = _checkpoint_payload(
            actor_params=actor_params,
            reward_critic_params=reward_critic_params,
            cost_critic_params=cost_critic_params,
            slow_reward_critic_params=slow_reward_critic,
            slow_cost_critic_params=slow_cost_critic,
            lagrange=lagrange,
            actor_optimizer_state=actor_optimizer_state,
            reward_optimizer_state=reward_optimizer_state,
            cost_optimizer_state=cost_optimizer_state,
            config=config,
            global_step=start_step,
            replay_sha256=str(manifest["replay_sha256"]),
            world_model_checkpoint=Path(world_model_checkpoint),
            jax=jax,
        )
        initial_checkpoint_dir = output / "candidate_checkpoints" / "initial"
        _save_actor_evaluation_checkpoint(
            initial_checkpoint_dir,
            initial_payload,
            config=config,
            constrained_imagined_return=None,
        )
    history: list[dict[str, Any]] = []
    validation_history: list[dict[str, Any]] = []
    best_score = -math.inf
    best_payload: dict[str, Any] | None = None
    started = time.monotonic()
    for local_step in range(1, max_updates + 1):
        global_step = start_step + local_step
        (
            batch,
            training_active_fraction,
            training_advantage_fraction,
            training_countertrend_fraction,
        ) = sample_batch("train", batch_size)
        rng, update_seed = jax.random.split(rng)
        (
            actor_params,
            reward_critic_params,
            cost_critic_params,
            slow_reward_critic,
            slow_cost_critic,
            lagrange,
            actor_optimizer_state,
            reward_optimizer_state,
            cost_optimizer_state,
            metrics,
        ) = update(
            actor_params,
            reward_critic_params,
            cost_critic_params,
            slow_reward_critic,
            slow_cost_critic,
            lagrange,
            actor_optimizer_state,
            reward_optimizer_state,
            cost_optimizer_state,
            batch,
            update_seed,
        )
        host = _host_metrics(metrics, jax)
        host["sampled_active_sequence_fraction"] = training_active_fraction
        host["sampled_causal_advantage_sequence_fraction"] = training_advantage_fraction
        host["sampled_causal_countertrend_sequence_fraction"] = (
            training_countertrend_fraction
        )
        if not all(math.isfinite(value) for value in host.values()):
            raise RuntimeError(f"v39 imagined training produced NaN/Inf: {host}")
        history.append({"global_step": global_step, **host})
        candidate_checkpoint_due = actor_candidate_checkpoint_due(
            local_step=local_step,
            max_updates=max_updates,
            checkpoint_every=validation_checkpoint_every,
        )
        if (
            global_step % validation_every == 0
            or local_step == max_updates
            or candidate_checkpoint_due
        ):
            _loss, validation_metrics = total_loss(
                actor_params,
                reward_critic_params,
                cost_critic_params,
                slow_reward_critic,
                slow_cost_critic,
                lagrange,
                validation_batch,
                jax.random.PRNGKey(seed + 100_003),
                0.0,
            )
            validation_host = _host_metrics(validation_metrics, jax)
            validation_host["sampled_active_sequence_fraction"] = (
                validation_active_fraction
            )
            validation_host["sampled_causal_advantage_sequence_fraction"] = (
                validation_advantage_fraction
            )
            validation_host["sampled_causal_countertrend_sequence_fraction"] = (
                validation_countertrend_fraction
            )
            row = {"global_step": global_step, **validation_host}
            validation_history.append(row)
            score = validation_host["constrained_return_mean"]
            if candidate_checkpoint_due:
                candidate_payload = _checkpoint_payload(
                    actor_params=actor_params,
                    reward_critic_params=reward_critic_params,
                    cost_critic_params=cost_critic_params,
                    slow_reward_critic_params=slow_reward_critic,
                    slow_cost_critic_params=slow_cost_critic,
                    lagrange=lagrange,
                    actor_optimizer_state=actor_optimizer_state,
                    reward_optimizer_state=reward_optimizer_state,
                    cost_optimizer_state=cost_optimizer_state,
                    config=config,
                    global_step=global_step,
                    replay_sha256=str(manifest["replay_sha256"]),
                    world_model_checkpoint=Path(world_model_checkpoint),
                    jax=jax,
                )
                candidate_dir = (
                    output / "candidate_checkpoints" / f"step_{global_step:08d}"
                )
                _save_actor_evaluation_checkpoint(
                    candidate_dir,
                    candidate_payload,
                    config=config,
                    constrained_imagined_return=score,
                )
                validation_checkpoint_dirs.append(candidate_dir)
            if score > best_score:
                best_score = score
                best_payload = _checkpoint_payload(
                    actor_params=actor_params,
                    reward_critic_params=reward_critic_params,
                    cost_critic_params=cost_critic_params,
                    slow_reward_critic_params=slow_reward_critic,
                    slow_cost_critic_params=slow_cost_critic,
                    lagrange=lagrange,
                    actor_optimizer_state=actor_optimizer_state,
                    reward_optimizer_state=reward_optimizer_state,
                    cost_optimizer_state=cost_optimizer_state,
                    config=config,
                    global_step=global_step,
                    replay_sha256=str(manifest["replay_sha256"]),
                    world_model_checkpoint=Path(world_model_checkpoint),
                    jax=jax,
                )
    if best_payload is None:
        raise RuntimeError("v39 Actor training produced no checkpoint.")
    checkpoint_dir = output / "best_checkpoint"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    with (checkpoint_dir / "checkpoint.pkl").open("wb") as file:
        pickle.dump(best_payload, file, protocol=pickle.HIGHEST_PROTOCOL)
    checkpoint_manifest = {
        "schema_version": V39_IMAGINED_ACTOR_SCHEMA,
        "control_semantics": V39_CONTROL_SEMANTICS,
        "actor_initialization_semantics": V39_ACTOR_INITIALIZATION_SEMANTICS,
        "global_step": best_payload["global_step"],
        "replay_sha256": manifest["replay_sha256"],
        "world_model_checkpoint_sha256": best_payload["world_model_checkpoint_sha256"],
        "behavior_cloning_loss_enabled": False,
        "projected_action_nll_enabled": False,
        "imagined_rollout_optimization": True,
        "imagined_action_semantics": (
            "one_shot_priority_quantized_reservation_option_then_zero"
        ),
        "imagined_start_semantics": "pre_action_posterior_t",
        "actor_objective_semantics": v39_actor_objective_semantics(config),
        "counterfactual_incremental_cost": (config.counterfactual_incremental_cost),
        "option_cost_auxiliary_scale": config.option_cost_auxiliary_scale,
        "option_cost_auxiliary_semantics": (
            "post_episode_attributed_committed_option_cost"
            if config.option_cost_auxiliary_scale > 0.0
            else "disabled"
        ),
        "full_cost_return_normalization": (
            "finite_discounted_lambda_trace_mean"
            if not config.counterfactual_incremental_cost
            else "not_applicable_counterfactual_option_delta"
        ),
        "actor_cost_return_normalization_mass": lambda_trace_normalization_mass(
            horizon=config.imagination_horizon,
            discount=config.discount,
            lambda_=config.lambda_return,
        ),
        "causal_option_reward": config.causal_option_reward,
        "causal_option_advantage_scale": config.causal_option_advantage_scale,
        "detach_absolute_option_reward_for_actor": (
            config.detach_absolute_option_reward_for_actor
        ),
        "environment_return_pairwise_preference_regularization_enabled": (
            config.causal_preference_ranking_scale > 0.0
        ),
        "causal_preference_ranking_scale": (config.causal_preference_ranking_scale),
        "causal_preference_temperature": config.causal_preference_temperature,
        "environment_return_winner_residual_anchor_enabled": (
            config.environment_winner_residual_anchor_scale > 0.0
        ),
        "environment_winner_residual_anchor_scale": (
            config.environment_winner_residual_anchor_scale
        ),
        "environment_winner_residual_anchor_semantics": (
            "paired_raw_exploration_winner_selected_delta_t_delta_v_only"
        ),
        "teacher_action_regression_enabled": False,
        "cost_critic_enabled": True,
        "lagrangian_constraint_enabled": True,
        "critic_gradient_isolated_from_actor": True,
        "eligible_for_online_evaluation": True,
        "approved_for_online_control": False,
        "best_constrained_imagined_return": best_score,
        "lagrange_multipliers": np.asarray(
            best_payload["lagrange_multipliers"]
        ).tolist(),
        "cost_fields": list(V39_COST_FIELDS),
        "config": asdict(config),
        "checkpoint_sha256": _sha256(checkpoint_dir / "checkpoint.pkl"),
        "contains_optimizer": True,
        "contains_slow_critics": True,
        "optimizer_reset_on_resume": optimizer_reset_on_resume,
        "policy_reset_on_resume": policy_reset_on_resume,
        "critic_reset_on_resume": critic_reset_on_resume,
        "lagrange_reset_on_resume": lagrange_reset_on_resume,
        "replay_changed_on_resume": replay_changed_on_resume,
        "world_model_changed_on_resume": world_model_changed_on_resume,
        "actor_parameters_transferred_on_resume": bool(
            resume_actor_checkpoint is not None and not policy_reset_on_resume
        ),
    }
    (checkpoint_dir / "manifest.json").write_text(
        json.dumps(checkpoint_manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    final_payload = _checkpoint_payload(
        actor_params=actor_params,
        reward_critic_params=reward_critic_params,
        cost_critic_params=cost_critic_params,
        slow_reward_critic_params=slow_reward_critic,
        slow_cost_critic_params=slow_cost_critic,
        lagrange=lagrange,
        actor_optimizer_state=actor_optimizer_state,
        reward_optimizer_state=reward_optimizer_state,
        cost_optimizer_state=cost_optimizer_state,
        config=config,
        global_step=start_step + max_updates,
        replay_sha256=str(manifest["replay_sha256"]),
        world_model_checkpoint=Path(world_model_checkpoint),
        jax=jax,
    )
    final_dir = output / "final_checkpoint"
    final_dir.mkdir(parents=True, exist_ok=True)
    with (final_dir / "checkpoint.pkl").open("wb") as file:
        pickle.dump(final_payload, file, protocol=pickle.HIGHEST_PROTOCOL)
    final_manifest = {
        **checkpoint_manifest,
        "global_step": final_payload["global_step"],
        "checkpoint_sha256": _sha256(final_dir / "checkpoint.pkl"),
        "best_constrained_imagined_return": best_score,
        "checkpoint_role": "continuous_online_resume",
        "lagrange_multipliers": np.asarray(
            final_payload["lagrange_multipliers"]
        ).tolist(),
        "contains_optimizer": True,
        "contains_slow_critics": True,
    }
    (final_dir / "manifest.json").write_text(
        json.dumps(final_manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    _write_csv(output / "training_history.csv", history)
    _write_csv(output / "validation_history.csv", validation_history)
    summary = {
        **checkpoint_manifest,
        "completed_updates": max_updates,
        "runtime_seconds": time.monotonic() - started,
        "checkpoint": str(checkpoint_dir.resolve()),
        "resume_checkpoint": str(final_dir.resolve()),
        "training_history": str((output / "training_history.csv").resolve()),
        "validation_history": str((output / "validation_history.csv").resolve()),
        "initial_checkpoint": (
            str(initial_checkpoint_dir.resolve())
            if initial_checkpoint_dir is not None
            else None
        ),
        "validation_checkpoints": [
            str(path.resolve()) for path in validation_checkpoint_dirs
        ],
    }
    (output / "training_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    return summary


def load_v39_actor_checkpoint(directory: Path) -> dict[str, Any]:
    root = Path(directory)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema_version") != V39_IMAGINED_ACTOR_SCHEMA:
        raise ValueError("Unsupported v39 Actor checkpoint schema.")
    with (root / "checkpoint.pkl").open("rb") as file:
        payload = pickle.load(file)
    if payload.get("schema_version") != V39_IMAGINED_ACTOR_SCHEMA:
        raise ValueError("v39 Actor payload schema is invalid.")
    return payload


def _validate_replay_manifest(manifest: Mapping[str, Any]) -> None:
    if (
        manifest.get("schema_version") != V39_REPLAY_SCHEMA
        or manifest.get("control_semantics") != V39_CONTROL_SEMANTICS
        or int(manifest.get("action_dimension", 0)) != 128
        or int(manifest.get("cost_dimension", 0)) != len(V39_COST_FIELDS)
        or manifest.get("teacher_target_count") != 0
        or manifest.get("behavior_cloning_loss_enabled") is not False
        or manifest.get("projected_action_nll_enabled") is not False
        or manifest.get("raw_actor_action_is_world_model_input") is not False
        or manifest.get("decoded_semantic_action_is_world_model_input") is not True
        or manifest.get("executed_action_is_actor_target") is not False
        or manifest.get("policy_failures_retained") is not True
    ):
        raise ValueError("v39 Replay training contract is invalid.")


def _checkpoint_payload(
    *,
    actor_params: Any,
    reward_critic_params: Any,
    cost_critic_params: Any,
    slow_reward_critic_params: Any,
    slow_cost_critic_params: Any,
    lagrange: Any,
    actor_optimizer_state: Any,
    reward_optimizer_state: Any,
    cost_optimizer_state: Any,
    config: V39ImaginedActorCriticConfig,
    global_step: int,
    replay_sha256: str,
    world_model_checkpoint: Path,
    jax: Any,
) -> dict[str, Any]:
    return {
        "schema_version": V39_IMAGINED_ACTOR_SCHEMA,
        "control_semantics": V39_CONTROL_SEMANTICS,
        "actor_initialization_semantics": V39_ACTOR_INITIALIZATION_SEMANTICS,
        "actor_params": jax.device_get(actor_params),
        "reward_critic_params": jax.device_get(reward_critic_params),
        "cost_critic_params": jax.device_get(cost_critic_params),
        "slow_reward_critic_params": jax.device_get(slow_reward_critic_params),
        "slow_cost_critic_params": jax.device_get(slow_cost_critic_params),
        "lagrange_multipliers": np.asarray(jax.device_get(lagrange)),
        "actor_optimizer_state": jax.device_get(actor_optimizer_state),
        "reward_optimizer_state": jax.device_get(reward_optimizer_state),
        "cost_optimizer_state": jax.device_get(cost_optimizer_state),
        "config": asdict(config),
        "global_step": int(global_step),
        "replay_sha256": replay_sha256,
        "world_model_checkpoint_sha256": _sha256(
            Path(world_model_checkpoint) / "checkpoint.pkl"
        ),
    }


def _save_actor_evaluation_checkpoint(
    directory: Path,
    payload: Mapping[str, Any],
    *,
    config: V39ImaginedActorCriticConfig,
    constrained_imagined_return: float | None,
) -> None:
    """Persist a policy candidate for independent real-environment selection."""

    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    checkpoint = target / "checkpoint.pkl"
    with checkpoint.open("wb") as file:
        pickle.dump(dict(payload), file, protocol=pickle.HIGHEST_PROTOCOL)
    objective = v39_actor_objective_semantics(config)
    manifest = {
        "schema_version": V39_IMAGINED_ACTOR_SCHEMA,
        "control_semantics": V39_CONTROL_SEMANTICS,
        "global_step": int(payload["global_step"]),
        "replay_sha256": str(payload["replay_sha256"]),
        "world_model_checkpoint_sha256": str(payload["world_model_checkpoint_sha256"]),
        "behavior_cloning_loss_enabled": False,
        "projected_action_nll_enabled": False,
        "imagined_rollout_optimization": True,
        "imagined_action_semantics": (
            "one_shot_priority_quantized_reservation_option_then_zero"
        ),
        "imagined_start_semantics": "pre_action_posterior_t",
        "actor_objective_semantics": objective,
        "counterfactual_incremental_cost": config.counterfactual_incremental_cost,
        "option_cost_auxiliary_scale": config.option_cost_auxiliary_scale,
        "option_cost_auxiliary_semantics": (
            "post_episode_attributed_committed_option_cost"
            if config.option_cost_auxiliary_scale > 0.0
            else "disabled"
        ),
        "full_cost_return_normalization": (
            "finite_discounted_lambda_trace_mean"
            if not config.counterfactual_incremental_cost
            else "not_applicable_counterfactual_option_delta"
        ),
        "actor_cost_return_normalization_mass": lambda_trace_normalization_mass(
            horizon=config.imagination_horizon,
            discount=config.discount,
            lambda_=config.lambda_return,
        ),
        "causal_option_reward": config.causal_option_reward,
        "causal_option_advantage_scale": config.causal_option_advantage_scale,
        "detach_absolute_option_reward_for_actor": (
            config.detach_absolute_option_reward_for_actor
        ),
        "environment_return_pairwise_preference_regularization_enabled": (
            config.causal_preference_ranking_scale > 0.0
        ),
        "causal_preference_ranking_scale": (config.causal_preference_ranking_scale),
        "causal_preference_temperature": config.causal_preference_temperature,
        "environment_return_winner_residual_anchor_enabled": (
            config.environment_winner_residual_anchor_scale > 0.0
        ),
        "environment_winner_residual_anchor_scale": (
            config.environment_winner_residual_anchor_scale
        ),
        "environment_winner_residual_anchor_semantics": (
            "paired_raw_exploration_winner_selected_delta_t_delta_v_only"
        ),
        "teacher_action_regression_enabled": False,
        "cost_critic_enabled": True,
        "lagrangian_constraint_enabled": True,
        "critic_gradient_isolated_from_actor": True,
        "eligible_for_online_evaluation": True,
        "approved_for_online_control": False,
        "constrained_imagined_return": constrained_imagined_return,
        "cost_fields": list(V39_COST_FIELDS),
        "config": asdict(config),
        "checkpoint_sha256": _sha256(checkpoint),
        "contains_optimizer": True,
        "contains_slow_critics": True,
        "checkpoint_role": "real_environment_candidate",
    }
    (target / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )


def _host_metrics(metrics: Mapping[str, Any], jax: Any) -> dict[str, float]:
    host = jax.device_get(metrics)
    result: dict[str, float] = {}
    for key, value in host.items():
        array = np.asarray(value)
        if array.ndim == 0:
            result[key] = float(array)
            continue
        for index, item in enumerate(array.reshape(-1)):
            label = (
                V39_COST_FIELDS[index]
                if array.size == len(V39_COST_FIELDS)
                else str(index)
            )
            result[f"{key}_{label}"] = float(item)
    return result


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        return
    fields = sorted({key for row in rows for key in row})
    with Path(path).open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
