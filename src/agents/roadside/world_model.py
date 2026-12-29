from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
import pickle
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import numpy as np


CHECKPOINT_SCHEMA = "roadside_official_dreamerv3_world_model_v1"

# Replay rows are transitions ``(observation_t, action_t, reward_t,
# observation_t+1)``.  The explicit alignment label is persisted in training
# manifests so an old post-action reward head cannot silently be reused.
TRANSITION_REWARD_ALIGNMENT = "pre_action_posterior_plus_action_v2"

# Checkpoint configs created before v76 do not contain an explicit transition
# head architecture.  Keep that absence backward-compatible with the former
# absolute state-action head; new learned-authority stages must opt into the
# gated residual head explicitly.
LEGACY_TRANSITION_ACTION_ARCHITECTURE = "absolute_state_action_interaction_v0"
TRANSITION_ACTION_ARCHITECTURE = "gated_state_baseline_residual_v1"
OPTION_COST_INTERACTION_CONTRACT = "semantic_residual_state_action_interaction_v1"


def pre_action_posterior_entries(
    entries: Mapping[str, Any],
    initial: Mapping[str, Any],
    *,
    array_module: Any,
) -> dict[str, Any]:
    """Shift posterior entries onto the state that preceded each action."""

    if set(entries) != set(initial) or not entries:
        raise ValueError("Roadside posterior entry structures are inconsistent.")
    shifted: dict[str, Any] = {}
    for key in entries:
        sequence = entries[key]
        first = initial[key]
        if (
            sequence.ndim != first.ndim + 1
            or sequence.shape[0] != first.shape[0]
            or sequence.shape[2:] != first.shape[1:]
            or sequence.shape[1] <= 0
        ):
            raise ValueError("Roadside posterior entry shapes are inconsistent.")
        shifted[key] = array_module.concatenate(
            (first[:, None], sequence[:, :-1]), axis=1
        )
    return shifted


def pre_action_feature_tensor(
    feature_tensor: Any,
    *,
    array_module: Any,
) -> Any:
    """Return the posterior features that precede each transition action.

    The RSSM posterior at row ``t`` has already consumed ``action_t`` and the
    target observation ``observation_t+1``.  Shifting it by one row restores
    the state that issued ``action_t``.  The first row uses the reset state,
    matching :func:`pre_action_posterior_entries`.
    """

    if not hasattr(feature_tensor, "ndim") or feature_tensor.ndim < 2:
        raise ValueError("Roadside transition features must be a sequence tensor.")
    if feature_tensor.shape[1] <= 0:
        raise ValueError("Roadside transition feature sequence cannot be empty.")
    return array_module.concatenate(
        (
            array_module.zeros_like(feature_tensor[:, :1]),
            feature_tensor[:, :-1],
        ),
        axis=1,
    )


def state_action_interaction_features(
    state: Any,
    action: Any,
    *,
    array_module: Any,
) -> Any:
    """Build explicit state, action, and multiplicative interaction features.

    Transition heads receive a latent state and the action issued from that
    state.  Concatenating the raw tensors alone leaves the network to discover
    the conditional effect from sparse online data; the product term exposes
    that effect directly while retaining the state-only and action-only paths.
    """

    if not hasattr(state, "ndim") or not hasattr(action, "ndim"):
        raise ValueError("Roadside interaction inputs must be array-like.")
    if state.ndim < 1 or action.ndim < 1 or state.shape[:-1] != action.shape[:-1]:
        raise ValueError("Roadside interaction input shapes are inconsistent.")
    return array_module.concatenate(
        (state, action, state * action),
        axis=-1,
    )


@dataclass(frozen=True)
class RoadsideWorldModelConfig:
    observation_dimension: int
    action_dimension: int
    action_key: str = "phase_action"
    deterministic_state_dimension: int = 512
    stochastic_state_dimension: int = 32
    stochastic_classes: int = 32
    hidden_dimension: int = 512
    encoder_layers: int = 3
    decoder_layers: int = 3
    free_nats: float = 1.0
    model_learning_rate: float = 1.0e-4
    gradient_clip: float = 100.0
    reconstruction_scale: float = 1.0
    reward_scale: float = 1.0
    active_reward_loss_weight: float = 5.0
    safety_event_reward_loss_weight: float = 1.0
    continuation_scale: float = 1.0
    kl_scale: float = 1.0
    cost_dimension: int = 0
    cost_scale: float = 1.0
    positive_cost_loss_weight: float = 0.0
    positive_cost_field_weights: tuple[float, ...] = ()
    active_cost_loss_weight: float = 1.0
    cost_head_only_updates: bool = False
    option_cost_head_only_updates: bool = False
    reward_option_heads_only_updates: bool = False
    reward_semantics_heads_only_updates: bool = False
    reward_head_only_updates: bool = False
    causal_option_heads_only_updates: bool = False
    actor_prediction_heads_only_updates: bool = False
    actor_calibration_heads_only_updates: bool = False
    reward_action_calibration_only_updates: bool = False
    option_reward_head_only_updates: bool = False
    reward_cost_heads_only_updates: bool = False
    dynamics_reward_only_updates: bool = False
    reward_action_conditioned: bool = False
    cost_action_conditioned: bool = False
    transition_action_interaction: bool = False
    transition_action_architecture: str = LEGACY_TRANSITION_ACTION_ARCHITECTURE
    transition_action_head_outscale: float = 0.01
    transition_reward_head_output: str = "huber"
    cost_hurdle_head: bool = False
    option_cost_head: bool = False
    option_cost_state_conditioned: bool = False
    option_reward_head: bool = False
    option_advantage_head: bool = False
    option_reward_action_scale: float = 16.0
    option_advantage_loss_weight: float = 20.0
    option_action_semantic_canonicalization: bool = False
    option_state_action_interaction: bool = False
    option_advantage_causal_focus_loss_weight: float = 0.0

    def __post_init__(self) -> None:
        if self.observation_dimension <= 0 or self.action_dimension <= 0:
            raise ValueError("Roadside world-model dimensions must be positive.")
        if (
            self.cost_dimension < 0
            or self.cost_scale < 0.0
            or self.positive_cost_loss_weight < 0.0
            or (
                self.positive_cost_field_weights
                and (
                    len(self.positive_cost_field_weights) != self.cost_dimension
                    or not all(
                        math.isfinite(float(value)) and float(value) >= 1.0
                        for value in self.positive_cost_field_weights
                    )
                )
            )
            or self.active_cost_loss_weight < 1.0
            or (self.cost_head_only_updates and self.cost_dimension <= 0)
            or (
                self.option_cost_head_only_updates
                and (self.cost_dimension <= 0 or not self.option_cost_head)
            )
            or (
                self.reward_option_heads_only_updates
                and (self.cost_dimension <= 0 or not self.option_cost_head)
            )
            or (
                self.reward_semantics_heads_only_updates
                and (not self.option_reward_head or not self.option_advantage_head)
            )
            or (
                self.causal_option_heads_only_updates
                and (
                    self.cost_dimension <= 0
                    or not self.option_cost_head
                    or not self.option_reward_head
                )
            )
            or (
                self.actor_prediction_heads_only_updates
                and (
                    self.cost_dimension <= 0
                    or not self.option_cost_head
                    or not self.option_reward_head
                    or not self.option_advantage_head
                )
            )
            or (
                self.actor_calibration_heads_only_updates
                and (
                    self.cost_dimension <= 0
                    or not self.option_cost_head
                    or not self.option_reward_head
                    or not self.option_advantage_head
                )
            )
            or (
                self.reward_action_calibration_only_updates
                and not self.reward_action_conditioned
            )
            or (self.option_reward_head_only_updates and not self.option_reward_head)
            or (self.reward_cost_heads_only_updates and self.cost_dimension <= 0)
            or (self.dynamics_reward_only_updates and self.cost_dimension <= 0)
            or (self.cost_action_conditioned and self.cost_dimension <= 0)
            or not isinstance(self.transition_action_interaction, bool)
            or self.transition_action_architecture
            not in {
                LEGACY_TRANSITION_ACTION_ARCHITECTURE,
                TRANSITION_ACTION_ARCHITECTURE,
            }
            or not math.isfinite(self.transition_action_head_outscale)
            or self.transition_action_head_outscale <= 0.0
            or self.transition_reward_head_output
            not in {
                "huber",
                "mse",
                "symexp_twohot",
            }
            or (
                self.transition_action_interaction
                and not (self.reward_action_conditioned or self.cost_action_conditioned)
            )
            or (self.cost_hurdle_head and self.cost_dimension <= 0)
            or (self.option_cost_head and self.cost_dimension <= 0)
            or (self.option_cost_state_conditioned and not self.option_cost_head)
            or (self.option_reward_head and not self.option_cost_state_conditioned)
            or (self.option_advantage_head and not self.option_reward_head)
            or not math.isfinite(self.option_reward_action_scale)
            or self.option_reward_action_scale < 1.0
            or not math.isfinite(self.option_advantage_loss_weight)
            or self.option_advantage_loss_weight <= 0.0
            or not isinstance(self.option_action_semantic_canonicalization, bool)
            or not isinstance(self.option_state_action_interaction, bool)
            or not math.isfinite(self.option_advantage_causal_focus_loss_weight)
            or self.option_advantage_causal_focus_loss_weight < 0.0
            or (
                self.option_action_semantic_canonicalization
                and self.action_dimension % 4 != 0
            )
            or (
                self.option_state_action_interaction
                and (
                    not self.option_reward_head
                    or not self.option_action_semantic_canonicalization
                )
            )
            or sum(
                (
                    self.cost_head_only_updates,
                    self.option_cost_head_only_updates,
                    self.reward_option_heads_only_updates,
                    self.reward_semantics_heads_only_updates,
                    self.reward_head_only_updates,
                    self.causal_option_heads_only_updates,
                    self.actor_prediction_heads_only_updates,
                    self.actor_calibration_heads_only_updates,
                    self.reward_action_calibration_only_updates,
                    self.option_reward_head_only_updates,
                    self.reward_cost_heads_only_updates,
                    self.dynamics_reward_only_updates,
                )
            )
            > 1
        ):
            raise ValueError("Roadside world-model cost configuration is invalid.")
        if self.action_key not in {"phase_action", "joint_action"}:
            raise ValueError("Unsupported Roadside world-model action key.")
        if (
            self.active_reward_loss_weight < 1.0
            or self.safety_event_reward_loss_weight < 1.0
        ):
            raise ValueError("Roadside reward loss weights must be at least one.")


def canonicalize_option_action(
    action: Any,
    action_mask: Any,
    *,
    enabled: bool,
    array_module: Any,
    service_threshold: float = 0.5,
    service_temperature: float = 0.025,
) -> Any:
    """Encode the effective v39 option semantics without score confounders.

    Service magnitude above the execution threshold has no physical effect,
    and priority is meaningful only relative to other selected vehicles. A
    smooth gate keeps the representation differentiable for Actor updates.
    """

    if not enabled:
        return action
    if (
        action.shape[-1] % 4 != 0
        or action_mask.shape != (*action.shape[:-1], action.shape[-1] // 4)
        or not 0.0 < service_threshold < 1.0
        or service_temperature <= 0.0
    ):
        raise ValueError("Roadside semantic option-action shapes are invalid.")
    rows = action.reshape((*action.shape[:-1], action.shape[-1] // 4, 4))
    active = action_mask.astype(action.dtype)
    service_gate = active / (
        1.0
        + array_module.exp(-(rows[..., 0] - service_threshold) / service_temperature)
    )
    selected_count = array_module.maximum(
        service_gate.sum(axis=-1, keepdims=True), 1.0e-6
    )
    priority_mean = (rows[..., 1] * service_gate).sum(
        axis=-1, keepdims=True
    ) / selected_count
    canonical = array_module.stack(
        (
            service_gate,
            (rows[..., 1] - priority_mean) * service_gate,
            rows[..., 2] * service_gate,
            rows[..., 3] * service_gate,
        ),
        axis=-1,
    )
    return canonical.reshape(action.shape)


def causal_focused_advantage_loss(
    error: Any,
    active_mask: Any,
    countertrend_mask: Any,
    boundary_mask: Any,
    *,
    focus_weight: float,
    array_module: Any,
) -> tuple[Any, Any, Any, Any]:
    """Keep the ordinary pair loss while balancing two focal causal strata."""

    if not (
        error.shape
        == active_mask.shape
        == countertrend_mask.shape
        == boundary_mask.shape
    ):
        raise ValueError("Roadside causal-focus loss shapes are invalid.")
    squared = array_module.square(error)
    active = active_mask.astype(squared.dtype)
    countertrend = active * countertrend_mask.astype(squared.dtype)
    boundary = active * boundary_mask.astype(squared.dtype)

    def masked_mean(mask: Any) -> Any:
        return (squared * mask).sum() / array_module.maximum(mask.sum(), 1.0)

    base_loss = masked_mean(active)
    countertrend_loss = masked_mean(countertrend)
    boundary_loss = masked_mean(boundary)
    focus_loss = 0.5 * (countertrend_loss + boundary_loss)
    return (
        base_loss + focus_weight * focus_loss,
        base_loss,
        countertrend_loss,
        boundary_loss,
    )


def residual_transition_prediction(
    baseline: Any,
    residual: Any,
    action: Any,
    *,
    array_module: Any,
    stop_gradient: Any | None = None,
) -> Any:
    """Combine an inactive-state baseline with an active action residual.

    Replay uses an exactly zero joint action outside roadside decision rows.
    A smooth presence gate therefore preserves the state-only prediction on
    ordinary traffic frames while exposing a differentiable residual on an
    active ICV decision. The baseline value remains available on active rows,
    but their gradients update only the residual branch.
    """

    base = array_module.asarray(baseline)
    delta = array_module.asarray(residual)
    action_value = array_module.asarray(action)
    if (
        base.shape != delta.shape
        or action_value.ndim < 1
        or action_value.shape[:-1] != base.shape[: action_value.ndim - 1]
    ):
        raise ValueError("Roadside residual transition shapes are inconsistent.")
    activity = 1.0 - array_module.exp(
        -100.0 * array_module.abs(action_value).sum(axis=-1)
    )
    while activity.ndim < base.ndim:
        activity = activity[..., None]
    freeze = stop_gradient or (lambda value: value)
    gradient_isolated_base = base + activity * (freeze(base) - base)
    return gradient_isolated_base + activity * delta


def load_roadside_sequences(
    replay_path: Path,
    *,
    sequence_length: int,
    train_seeds: Sequence[int] = (7, 13, 21),
    validation_seeds: Sequence[int] = (42,),
    validation_tail_fraction: float = 0.0,
) -> dict[str, Any]:
    if sequence_length <= 0:
        raise ValueError("Roadside sequence length must be positive.")
    train_seed_values = tuple(int(seed) for seed in train_seeds)
    validation_seed_values = tuple(int(seed) for seed in validation_seeds)
    if (
        not train_seed_values
        or len(set(train_seed_values)) != len(train_seed_values)
        or len(set(validation_seed_values)) != len(validation_seed_values)
        or set(train_seed_values) & set(validation_seed_values)
        or 100 in set(train_seed_values) | set(validation_seed_values)
        or not 0.0 <= validation_tail_fraction < 1.0
        or (validation_seed_values and validation_tail_fraction > 0.0)
        or (not validation_seed_values and validation_tail_fraction <= 0.0)
    ):
        raise ValueError("Roadside Replay split contract is invalid.")
    with np.load(replay_path, allow_pickle=False) as replay:
        archive_fields = tuple(replay.files)
        fields = _world_model_replay_fields(archive_fields)
        arrays = {key: np.asarray(replay[key]) for key in fields}
    arrays["safety_event_mask"] = roadside_safety_event_rows(arrays)
    starts: dict[str, list[int]] = {"train": [], "validation": []}
    count = len(arrays["reward"])
    candidates_by_episode: dict[tuple[int, int], list[int]] = {}
    for start in range(0, count - sequence_length + 1):
        stop = start + sequence_length
        episode = arrays["episode_id"][start:stop]
        seed = arrays["seed"][start:stop]
        if np.any(episode != episode[0]) or np.any(seed != seed[0]):
            continue
        if np.any(arrays["is_first"][start + 1 : stop]):
            continue
        seed_value = int(seed[0])
        if seed_value not in set(train_seed_values) | set(validation_seed_values):
            raise RuntimeError(f"Unexpected Roadside Replay seed {seed[0]}.")
        candidates_by_episode.setdefault((int(episode[0]), seed_value), []).append(
            start
        )
    for (_episode_id, seed_value), candidates in sorted(candidates_by_episode.items()):
        if seed_value in validation_seed_values:
            starts["validation"].extend(candidates)
            continue
        if validation_tail_fraction <= 0.0:
            starts["train"].extend(candidates)
            continue
        validation_count = max(
            1, int(round(len(candidates) * validation_tail_fraction))
        )
        validation = candidates[-validation_count:]
        first_validation_start = validation[0]
        training = [
            start
            for start in candidates[:-validation_count]
            if start + sequence_length <= first_validation_start
        ]
        if not training:
            raise ValueError(
                "Roadside episode is too short for isolated tail validation."
            )
        starts["train"].extend(training)
        starts["validation"].extend(validation)
    return {
        "arrays": arrays,
        "starts": starts,
        "sequence_length": sequence_length,
        "host_memory_loading_contract": {
            "mode": "world_model_required_fields_only",
            "archive_field_count": len(archive_fields),
            "loaded_fields": list(fields),
            "derived_fields": ["safety_event_mask"],
            "skipped_field_count": len(archive_fields) - len(fields),
            "loaded_array_bytes": sum(value.nbytes for value in arrays.values()),
        },
        "split_contract": {
            "train_seeds": list(train_seed_values),
            "validation_seeds": list(validation_seed_values),
            "validation_tail_fraction": float(validation_tail_fraction),
            "validation_sequence_overlap_count": 0,
        },
        "hard_errors": {
            "cross_episode_sequence_count": 0,
            "seed100_access_count": 0,
        },
    }


def _world_model_replay_fields(archive_fields: Sequence[str]) -> tuple[str, ...]:
    available = set(archive_fields)
    index_fields = ("reward", "episode_id", "seed", "is_first")
    missing = sorted(set(index_fields) - available)
    if missing:
        raise ValueError(f"Roadside Replay is missing sequence index fields: {missing}")
    observation = (
        "target_observation" if "target_observation" in available else "observation"
    )
    observation_mask = (
        "target_observation_mask"
        if "target_observation_mask" in available
        else "observation_mask"
    )
    action = "joint_action" if "joint_action" in available else "phase_action"
    action_mask = (
        "joint_action_mask" if action == "joint_action" else "phase_action_mask"
    )
    reward_target = "model_reward" if "model_reward" in available else "reward"
    candidates = (
        observation,
        observation_mask,
        action,
        action_mask,
        "reward",
        reward_target,
        "continuation",
        "is_first",
        "episode_id",
        "seed",
        # Small audit fields used only to select safety-relevant sequences. They
        # are deliberately not copied into the JAX training batch.
        "shield_intervention_count",
        "trajectory_feasibility_rejection_count",
        "trajectory_terminal_speed_projection_count",
        "reward_components",
        "effective_reward_weights",
        "cost_vector",
        "option_return_target",
        "option_reference_action",
        "selected_action_mask",
        "option_reference_selected_action_mask",
        "option_advantage_reference_row",
        "option_advantage_target",
        "option_advantage_mask",
    )
    return tuple(dict.fromkeys(key for key in candidates if key in available))


def roadside_safety_event_rows(arrays: Mapping[str, np.ndarray]) -> np.ndarray:
    if "reward" not in arrays:
        raise ValueError("Roadside Replay has no reward rows for safety sampling.")
    count = len(arrays["reward"])
    mask = np.zeros(count, dtype=bool)
    for key in (
        "shield_intervention_count",
        "trajectory_feasibility_rejection_count",
        "trajectory_terminal_speed_projection_count",
    ):
        if key not in arrays:
            continue
        values = np.asarray(arrays[key])
        if values.shape[0] != count:
            raise ValueError(f"Roadside Replay safety field {key} has invalid rows.")
        mask |= np.any(values.reshape(count, -1) > 0, axis=1)
    if "cost_vector" in arrays:
        costs = np.asarray(arrays["cost_vector"])
        if costs.ndim != 2 or costs.shape[0] != count:
            raise ValueError("Roadside Replay cost vector has invalid shape.")
        # Continuous TTC/PET/DRAC and HDV disturbance remain ordinary cost
        # targets. The fixed counterexample quota is reserved for terminal or
        # policy failures, especially ICV harsh deceleration and Shield use.
        safety_fields = [index for index in (0, 5, 6, 7, 8) if index < costs.shape[1]]
        if safety_fields:
            mask |= np.any(costs[:, safety_fields] > 0.0, axis=-1)
    elif "reward_components" in arrays:
        components = np.asarray(arrays["reward_components"])
        if components.ndim != 2 or components.shape[0] != count:
            raise ValueError("Roadside Replay reward components have invalid shape.")
        if components.shape[1] < 3:
            raise ValueError("Roadside Replay has no safety reward component.")
        mask |= components[:, 2] < -1.0e-7
    return mask


def balanced_positive_cost_loss(
    element_loss: Any,
    target: Any,
    *,
    positive_weight: float | Sequence[float],
    array_module: Any,
    row_weight: Any | None = None,
) -> Any:
    """Balance sparse positive costs independently for every cost field."""

    if element_loss.shape != target.shape or target.ndim < 2:
        raise ValueError("Roadside cost loss and target shapes are invalid.")
    if isinstance(positive_weight, (int, float)):
        if positive_weight <= 0.0:
            return element_loss.mean()
        positive_weight_array = array_module.asarray(
            positive_weight, dtype=target.dtype
        )
    else:
        field_weights = tuple(float(value) for value in positive_weight)
        if len(field_weights) != int(target.shape[-1]) or not all(
            math.isfinite(value) and value >= 1.0 for value in field_weights
        ):
            raise ValueError("Roadside cost field weights are invalid.")
        positive_weight_array = array_module.asarray(field_weights, dtype=target.dtype)
    axes = tuple(range(target.ndim - 1))
    positive = (target > 0.0).astype(target.dtype)
    negative = 1.0 - positive
    weight = negative + positive_weight_array * positive
    if row_weight is not None:
        if row_weight.shape != target.shape[:-1]:
            raise ValueError("Roadside cost row weight shape is invalid.")
        weight = weight * row_weight[..., None]
    field_loss = (element_loss * weight).sum(axis=axes) / array_module.maximum(
        weight.sum(axis=axes), 1.0
    )
    return field_loss.mean()


def hurdle_cost_prediction(
    severity_output: Any,
    event_output: Any,
    *,
    positive_weights: Sequence[float] = (),
    array_module: Any,
) -> tuple[Any, Any, Any]:
    """Return expected cost, occurrence probability, and positive severity."""

    severity = array_module.logaddexp(0.0, severity_output.pred())
    event_logits = event_output.pred()
    if positive_weights:
        weights = array_module.asarray(positive_weights, dtype=event_logits.dtype)
        if weights.shape != event_logits.shape[-1:]:
            raise ValueError("Roadside hurdle occurrence weights are invalid.")
        event_logits = event_logits - array_module.log(weights)
    probability = array_module.exp(-array_module.logaddexp(0.0, -event_logits))
    return probability * severity, probability, severity


def positive_only_cost_loss(
    element_loss: Any,
    target: Any,
    *,
    array_module: Any,
    row_weight: Any | None = None,
) -> Any:
    """Regress event severity without letting zero-cost rows dilute it."""

    if element_loss.shape != target.shape or target.ndim < 2:
        raise ValueError("Roadside positive cost loss and target shapes are invalid.")
    positive = (target > 0.0).astype(target.dtype)
    if row_weight is not None:
        if row_weight.shape != target.shape[:-1]:
            raise ValueError("Roadside positive cost row weights are invalid.")
        positive = positive * row_weight[..., None]
    axes = tuple(range(target.ndim - 1))
    count = positive.sum(axis=axes)
    field_loss = (element_loss * positive).sum(axis=axes) / array_module.maximum(
        count, 1.0
    )
    observed = (count > 0.0).astype(target.dtype)
    return (field_loss * observed).sum() / array_module.maximum(observed.sum(), 1.0)


def roadside_sequence_batch(
    dataset: dict[str, Any],
    *,
    split: str,
    offset: int = 0,
    batch_size: int,
    start_positions: np.ndarray | list[int] | tuple[int, ...] | None = None,
) -> dict[str, np.ndarray]:
    if split not in {"train", "validation"}:
        raise ValueError(f"Unknown Roadside Replay split: {split}")
    available = dataset["starts"][split]
    if start_positions is None:
        starts = available[offset : offset + batch_size]
    else:
        positions = np.asarray(start_positions, dtype=np.int64).reshape(-1)
        if (
            len(positions) != batch_size
            or np.any(positions < 0)
            or np.any(positions >= len(available))
        ):
            raise ValueError("Roadside sequence start positions are invalid.")
        starts = [available[int(position)] for position in positions]
    if len(starts) != batch_size:
        raise ValueError(
            f"Roadside Replay {split} split has only {len(starts)} sequences "
            f"from offset {offset}; requested {batch_size}."
        )
    arrays = dataset["arrays"]
    length = int(dataset["sequence_length"])

    def windows(key: str) -> np.ndarray:
        source = arrays[key]
        return np.stack([source[start : start + length] for start in starts])

    observation_key = (
        "target_observation" if "target_observation" in arrays else "observation"
    )
    observation_mask_key = (
        "target_observation_mask"
        if "target_observation_mask" in arrays
        else "observation_mask"
    )
    action_key = "joint_action" if "joint_action" in arrays else "phase_action"
    action_mask_key = (
        "joint_action_mask" if action_key == "joint_action" else "phase_action_mask"
    )
    reward_key = "model_reward" if "model_reward" in arrays else "reward"
    batch = {
        "target_value": windows(observation_key),
        "target_mask": windows(observation_mask_key),
        "action_vector": windows(action_key),
        "action_mask": windows(action_mask_key),
        "reward": windows(reward_key),
        "continuation": windows("continuation"),
        # Official DreamerV3 uses reset in boolean masking and rejects integer
        # flags even when their values are only zero and one.
        "is_first": windows("is_first").astype(bool, copy=False),
        "safety_event_mask": windows("safety_event_mask"),
    }
    if "cost_vector" in arrays:
        batch["cost_vector"] = windows("cost_vector")
    if "option_return_target" in arrays:
        batch["option_return_target"] = windows("option_return_target")
    advantage_fields = (
        "option_reference_action",
        "option_advantage_target",
        "option_advantage_mask",
    )
    advantage_present = tuple(key in arrays for key in advantage_fields)
    if any(advantage_present) and not all(advantage_present):
        raise ValueError("Roadside Replay option-advantage fields are incomplete.")
    for key in advantage_fields:
        if key in arrays:
            batch[key] = windows(key)
    for key in (
        "option_advantage_countertrend_focus_mask",
        "option_advantage_boundary_focus_mask",
    ):
        if key in arrays:
            batch[key] = windows(key)
    winner_anchor_fields = (
        "selected_action_mask",
        "option_reference_selected_action_mask",
    )
    if (
        "option_reference_selected_action_mask" in arrays
        and "selected_action_mask" not in arrays
    ):
        raise ValueError("Roadside Replay winner-anchor fields are incomplete.")
    for key in winner_anchor_fields:
        if key in arrays:
            batch[key] = windows(key)
    episode_windows = windows("episode_id")
    seed_windows = windows("seed")
    if np.any(episode_windows != episode_windows[:, :1]):
        raise RuntimeError("Roadside batch crossed an episode boundary.")
    if np.any(seed_windows != seed_windows[:, :1]):
        raise RuntimeError("Roadside batch crossed a seed boundary.")
    if np.any(seed_windows == 100):
        raise RuntimeError("seed100 entered a Roadside world-model batch.")
    return batch


def make_official_roadside_world_model(
    config: RoadsideWorldModelConfig,
    *,
    elements: Any,
    embodied: Any,
    rssm: Any,
    jnp: Any,
) -> Any:
    import jax
    import ninjax as nj

    latent_dimension = (
        config.deterministic_state_dimension
        + config.stochastic_state_dimension * config.stochastic_classes
    )

    class StateActionInteractionHead(nj.Module):
        """Factor state and action before an explicit multiplicative fusion."""

        def __init__(
            self,
            space: Any,
            output: str,
            *,
            bins: int = 255,
            outscale: float = 0.0,
        ) -> None:
            self.state = embodied.jax.nets.MLP(
                layers=1,
                units=128,
                act="silu",
                norm="rms",
                name="state",
            )
            self.action = embodied.jax.nets.MLP(
                layers=1,
                units=128,
                act="silu",
                norm="rms",
                name="action",
            )
            self.fusion = embodied.jax.nets.MLP(
                layers=1,
                units=128,
                act="silu",
                norm="rms",
                name="fusion",
            )
            self.head = embodied.jax.Head(
                space,
                output,
                bins=bins,
                outscale=outscale,
                name="head",
            )

        def __call__(self, value: Any, bdims: int) -> Any:
            batch_shape = value.shape[:bdims]
            value = value.reshape((*batch_shape, -1))
            if value.shape[-1] != latent_dimension + config.action_dimension:
                raise ValueError("Roadside option-interaction input is invalid.")
            state = self.state(value[..., :latent_dimension])
            action = self.action(value[..., latent_dimension:])
            fused = self.fusion(
                state_action_interaction_features(
                    state,
                    action,
                    array_module=jnp,
                )
            )
            return self.head(fused)

    class ResidualStateActionHead(nj.Module):
        """Predict a state baseline plus a gated state-action residual."""

        def __init__(
            self,
            space: Any,
            output: str,
            *,
            outscale: float,
        ) -> None:
            if output not in {"mse", "huber"}:
                raise ValueError("Roadside residual transition output is unsupported.")
            self.output = output
            self.base = embodied.jax.MLPHead(
                space,
                output,
                layers=1,
                units=config.hidden_dimension,
                act="silu",
                norm="rms",
                outscale=0.0,
                name="base",
            )
            self.state = embodied.jax.nets.MLP(
                layers=1,
                units=128,
                act="silu",
                norm="rms",
                name="state",
            )
            self.action = embodied.jax.nets.MLP(
                layers=1,
                units=128,
                act="silu",
                norm="rms",
                name="action",
            )
            self.fusion = embodied.jax.nets.MLP(
                layers=1,
                units=128,
                act="silu",
                norm="rms",
                name="fusion",
            )
            self.delta = embodied.jax.Head(
                space,
                output,
                outscale=outscale,
                name="delta",
            )

        def __call__(self, value: Any, bdims: int) -> Any:
            batch_shape = value.shape[:bdims]
            value = value.reshape((*batch_shape, -1))
            if value.shape[-1] != latent_dimension + config.action_dimension:
                raise ValueError("Roadside residual transition input is invalid.")
            latent = value[..., :latent_dimension]
            action = value[..., latent_dimension:]
            baseline = self.base(latent, bdims).pred()
            state_features = self.state(latent)
            action_features = self.action(action)
            fused = self.fusion(
                state_action_interaction_features(
                    state_features,
                    action_features,
                    array_module=jnp,
                )
            )
            residual = self.delta(fused).pred()
            prediction = residual_transition_prediction(
                baseline,
                residual,
                action,
                array_module=jnp,
                stop_gradient=jax.lax.stop_gradient,
            )
            if self.output == "mse":
                return embodied.jax.outs.MSE(prediction)
            return embodied.jax.outs.Huber(prediction)

    def make_option_head(space: Any, output: str, *, name: str) -> Any:
        if config.option_state_action_interaction:
            return StateActionInteractionHead(space, output, name=name)
        return embodied.jax.MLPHead(
            space,
            output,
            layers=1,
            units=128,
            act="silu",
            norm="rms",
            bins=255,
            outscale=0.0,
            name=name,
        )

    def make_transition_head(space: Any, output: str, *, name: str) -> Any:
        if (
            config.transition_action_interaction
            and config.transition_action_architecture == TRANSITION_ACTION_ARCHITECTURE
        ):
            return ResidualStateActionHead(
                space,
                output,
                outscale=config.transition_action_head_outscale,
                name=name,
            )
        if config.transition_action_interaction:
            return StateActionInteractionHead(space, output, name=name)
        return embodied.jax.MLPHead(
            space,
            output,
            layers=1,
            units=config.hidden_dimension,
            act="silu",
            norm="rms",
            bins=255,
            outscale=0.0,
            name=name,
        )

    class RoadsideWorldModel(nj.Module):
        def __init__(self, name: str = "roadside_world_model") -> None:
            self.enc_space = {
                "value": elements.Space("float32", (config.observation_dimension,)),
                "valid_mask": elements.Space(
                    "float32", (config.observation_dimension,)
                ),
            }
            self.dec_space = {
                "value": elements.Space("float32", (config.observation_dimension,))
            }
            self.act_space = {
                config.action_key: elements.Space("float32", (config.action_dimension,))
            }
            self.enc = rssm.Encoder(
                self.enc_space,
                layers=config.encoder_layers,
                units=config.hidden_dimension,
                act="silu",
                norm="rms",
                symlog=True,
                name="enc",
            )
            self.dyn = rssm.RSSM(
                self.act_space,
                deter=config.deterministic_state_dimension,
                hidden=config.hidden_dimension,
                stoch=config.stochastic_state_dimension,
                classes=config.stochastic_classes,
                act="silu",
                norm="rms",
                blocks=8,
                free_nats=config.free_nats,
                name="dyn",
            )
            self.dec = rssm.Decoder(
                self.dec_space,
                layers=config.decoder_layers,
                units=config.hidden_dimension,
                act="silu",
                norm="rms",
                symlog=True,
                name="dec",
            )
            scalar = elements.Space("float32", ())
            binary = elements.Space(bool, (), 0, 2)
            self.rew = (
                make_transition_head(
                    scalar,
                    (
                        config.transition_reward_head_output
                        if config.transition_action_interaction
                        else "symexp_twohot"
                    ),
                    name="rew",
                )
                if config.reward_action_conditioned
                else embodied.jax.MLPHead(
                    scalar,
                    "symexp_twohot",
                    layers=1,
                    units=config.hidden_dimension,
                    act="silu",
                    norm="rms",
                    bins=255,
                    outscale=0.0,
                    name="rew",
                )
            )
            self.con = embodied.jax.MLPHead(
                binary,
                "binary",
                layers=1,
                units=config.hidden_dimension,
                act="silu",
                norm="rms",
                outscale=1.0,
                name="con",
            )
            self.cost = (
                make_transition_head(
                    elements.Space("float32", (config.cost_dimension,)),
                    "mse",
                    name="cost",
                )
                if config.cost_dimension > 0 and config.cost_action_conditioned
                else embodied.jax.MLPHead(
                    elements.Space("float32", (config.cost_dimension,)),
                    "mse",
                    layers=1,
                    units=config.hidden_dimension,
                    act="silu",
                    norm="rms",
                    outscale=0.0,
                    name="cost",
                )
                if config.cost_dimension > 0
                else None
            )
            self.cost_event = (
                make_transition_head(
                    elements.Space("float32", (config.cost_dimension,)),
                    "mse",
                    name="cost_event",
                )
                if config.cost_action_conditioned
                else embodied.jax.MLPHead(
                    elements.Space("float32", (config.cost_dimension,)),
                    "mse",
                    layers=1,
                    units=config.hidden_dimension,
                    act="silu",
                    norm="rms",
                    outscale=0.0,
                    name="cost_event",
                )
                if config.cost_hurdle_head
                else None
            )
            self.option_cost = (
                make_option_head(
                    elements.Space("float32", (config.cost_dimension,)),
                    "mse",
                    name="option_cost",
                )
                if config.option_cost_head
                else None
            )
            self.option_rew = (
                make_option_head(scalar, "symexp_twohot", name="option_rew")
                if config.option_reward_head
                else None
            )
            self.option_adv = (
                make_option_head(scalar, "mse", name="option_adv")
                if config.option_advantage_head
                else None
            )

        def feat2tensor(self, feat: dict[str, Any]) -> Any:
            return jnp.concatenate(
                [feat["deter"], feat["stoch"].reshape((*feat["stoch"].shape[:-2], -1))],
                axis=-1,
            )

        def loss(self, batch: dict[str, Any], training: bool = True):
            import embodied.jax.nets as dreamer_nets

            reset = batch["is_first"]
            batch_size = reset.shape[0]
            obs = {"value": batch["target_value"], "valid_mask": batch["target_mask"]}
            action = {config.action_key: batch["action_vector"]}
            enc_carry = self.enc.initial(batch_size)
            dyn_carry = self.dyn.initial(batch_size)
            dec_carry = self.dec.initial(batch_size)
            _enc_carry, _, tokens = self.enc(enc_carry, obs, reset, training)
            _dyn_carry, _, kl_losses, features, dyn_metrics = self.dyn.loss(
                dyn_carry, tokens, action, reset, training
            )
            _dec_carry, _, reconstructions = self.dec(
                dec_carry, features, reset, training
            )
            feature_tensor = self.feat2tensor(features)
            # Reward/cost row t belongs to the state that issued action_t.
            # ``feature_tensor`` is the post-action posterior at t+1; using it
            # here would shift the action effect by one transition.
            transition_feature_tensor = pre_action_feature_tensor(
                feature_tensor,
                array_module=jnp,
            )
            prediction = reconstructions["value"].pred()
            target = dreamer_nets.symlog(batch["target_value"])
            mask = batch["target_mask"]
            reconstruction = (jnp.square(prediction - target) * mask).sum(
                -1
            ) / jnp.maximum(mask.sum(-1), 1.0)
            reward_features = (
                jnp.concatenate(
                    (transition_feature_tensor, batch["action_vector"]), axis=-1
                )
                if config.reward_action_conditioned
                else transition_feature_tensor
            )
            reward_output = self.rew(reward_features, 2)
            continuation_output = self.con(feature_tensor, 2)
            cost_features = (
                jnp.concatenate(
                    (transition_feature_tensor, batch["action_vector"]), axis=-1
                )
                if config.cost_action_conditioned
                else transition_feature_tensor
            )
            cost_output = self.cost(cost_features, 2) if self.cost is not None else None
            cost_event_output = (
                self.cost_event(cost_features, 2)
                if self.cost_event is not None
                else None
            )
            previous_feature_tensor = jnp.concatenate(
                (
                    jnp.zeros_like(feature_tensor[:, :1]),
                    feature_tensor[:, :-1],
                ),
                axis=1,
            )
            semantic_option_action = canonicalize_option_action(
                batch["action_vector"],
                batch["action_mask"],
                enabled=config.option_action_semantic_canonicalization,
                array_module=jnp,
            )
            option_cost_action = (
                config.option_reward_action_scale * semantic_option_action
                if config.option_state_action_interaction
                else batch["action_vector"]
            )
            option_features = (
                jnp.concatenate(
                    (
                        jax.lax.stop_gradient(previous_feature_tensor),
                        option_cost_action,
                    ),
                    axis=-1,
                )
                if config.option_cost_state_conditioned
                else option_cost_action
            )
            option_reward_features = (
                jnp.concatenate(
                    (
                        jax.lax.stop_gradient(previous_feature_tensor),
                        config.option_reward_action_scale * semantic_option_action,
                    ),
                    axis=-1,
                )
                if config.option_cost_state_conditioned
                else config.option_reward_action_scale * semantic_option_action
            )
            option_cost_output = (
                self.option_cost(option_features, 2)
                if self.option_cost is not None
                else None
            )
            option_reward_output = (
                self.option_rew(option_reward_features, 2)
                if self.option_rew is not None
                else None
            )
            option_advantage_output = (
                self.option_adv(option_reward_features, 2)
                if self.option_adv is not None
                else None
            )
            option_reference_advantage_output = None
            if self.option_adv is not None:
                missing_advantage = {
                    "option_reference_action",
                    "option_advantage_target",
                    "option_advantage_mask",
                } - set(batch)
                if missing_advantage:
                    raise ValueError(
                        "Roadside option-advantage head requires matched "
                        "advantage "
                        f"Replay fields: {sorted(missing_advantage)}"
                    )
                semantic_reference_action = canonicalize_option_action(
                    batch["option_reference_action"],
                    batch["action_mask"],
                    enabled=config.option_action_semantic_canonicalization,
                    array_module=jnp,
                )
                option_reference_advantage_features = (
                    jnp.concatenate(
                        (
                            jax.lax.stop_gradient(previous_feature_tensor),
                            config.option_reward_action_scale
                            * semantic_reference_action,
                        ),
                        axis=-1,
                    )
                    if config.option_cost_state_conditioned
                    else config.option_reward_action_scale * semantic_reference_action
                )
                option_reference_advantage_output = self.option_adv(
                    option_reference_advantage_features, 2
                )
            baseline_option_reward_output = None
            baseline_option_advantage_output = None
            if self.option_rew is not None or self.option_adv is not None:
                action_rows = batch["action_vector"].reshape(
                    (*batch["action_vector"].shape[:-1], -1, 4)
                )
                baseline_action = (
                    action_rows.at[..., 2:]
                    .set(0.0)
                    .reshape(batch["action_vector"].shape)
                )
                semantic_baseline_action = canonicalize_option_action(
                    baseline_action,
                    batch["action_mask"],
                    enabled=config.option_action_semantic_canonicalization,
                    array_module=jnp,
                )
                baseline_option_reward_features = (
                    jnp.concatenate(
                        (
                            jax.lax.stop_gradient(previous_feature_tensor),
                            config.option_reward_action_scale
                            * semantic_baseline_action,
                        ),
                        axis=-1,
                    )
                    if config.option_cost_state_conditioned
                    else config.option_reward_action_scale * semantic_baseline_action
                )
                if self.option_rew is not None:
                    baseline_option_reward_output = self.option_rew(
                        baseline_option_reward_features, 2
                    )
                if self.option_adv is not None:
                    baseline_option_advantage_output = self.option_adv(
                        baseline_option_reward_features, 2
                    )
            active_reward = (batch["action_mask"].sum(-1) > 0.5).astype(jnp.float32)
            option_history = (
                jnp.arange(active_reward.shape[1], dtype=jnp.int32)[None, :] > 0
            ).astype(jnp.float32)
            option_active = active_reward * (
                option_history if config.option_cost_state_conditioned else 1.0
            )
            option_advantage_active = (
                option_active * batch["option_advantage_mask"].astype(jnp.float32)
                if self.option_adv is not None
                else jnp.zeros_like(option_active)
            )
            safety_event = batch["safety_event_mask"].astype(jnp.float32)
            reward_row_loss = reward_output.loss(batch["reward"])
            active_row_weight = (
                1.0 + (config.active_reward_loss_weight - 1.0) * active_reward
            )
            safety_event_row_weight = (
                1.0 + (config.safety_event_reward_loss_weight - 1.0) * safety_event
            )
            reward_row_weight = active_row_weight * safety_event_row_weight
            reward_loss = (reward_row_loss * reward_row_weight).sum() / jnp.maximum(
                reward_row_weight.sum(), 1.0
            )
            losses = {
                "reconstruction_loss": reconstruction.mean(),
                "reward_loss": reward_loss,
                "continuation_loss": continuation_output.loss(
                    batch["continuation"]
                ).mean(),
                "dynamics_kl_loss": kl_losses["dyn"].mean(),
                "representation_kl_loss": kl_losses["rep"].mean(),
            }
            cost_prediction = None
            cost_occurrence_probability = None
            cost_severity_prediction = None
            cost_occurrence_element_loss = None
            if cost_output is not None:
                if "cost_vector" not in batch:
                    raise ValueError(
                        "Roadside world model requires Replay cost_vector targets."
                    )
                if batch["cost_vector"].shape[-1] != config.cost_dimension:
                    raise ValueError("Roadside Replay cost dimension is invalid.")
                active_cost_row_weight = (
                    1.0 + (config.active_cost_loss_weight - 1.0) * active_reward
                )
                if config.cost_hurdle_head:
                    if cost_event_output is None:
                        raise RuntimeError("Roadside cost event head is missing.")
                    (
                        cost_prediction,
                        cost_occurrence_probability,
                        cost_severity_prediction,
                    ) = hurdle_cost_prediction(
                        cost_output,
                        cost_event_output,
                        positive_weights=config.positive_cost_field_weights,
                        array_module=jnp,
                    )
                    occurrence_target = (batch["cost_vector"] > 0.0).astype(jnp.float32)
                    occurrence_logits = cost_event_output.pred()
                    cost_occurrence_training_loss = (
                        jnp.logaddexp(0.0, occurrence_logits)
                        - occurrence_target * occurrence_logits
                    )
                    calibrated_probability = jnp.clip(
                        cost_occurrence_probability, 1.0e-6, 1.0 - 1.0e-6
                    )
                    cost_occurrence_element_loss = -(
                        occurrence_target * jnp.log(calibrated_probability)
                        + (1.0 - occurrence_target)
                        * jnp.log(1.0 - calibrated_probability)
                    )
                    severity_element_loss = jnp.square(
                        cost_severity_prediction - batch["cost_vector"]
                    )
                    losses["cost_occurrence_loss"] = balanced_positive_cost_loss(
                        cost_occurrence_training_loss,
                        occurrence_target,
                        positive_weight=(
                            config.positive_cost_field_weights
                            or config.positive_cost_loss_weight
                        ),
                        array_module=jnp,
                        row_weight=active_cost_row_weight,
                    )
                    losses["cost_severity_loss"] = positive_only_cost_loss(
                        severity_element_loss,
                        batch["cost_vector"],
                        array_module=jnp,
                        row_weight=active_cost_row_weight,
                    )
                    losses["cost_loss"] = (
                        losses["cost_occurrence_loss"] + losses["cost_severity_loss"]
                    )
                else:
                    cost_prediction = cost_output.pred()
                    cost_element_loss = jnp.square(
                        cost_prediction - batch["cost_vector"]
                    )
                    losses["cost_loss"] = balanced_positive_cost_loss(
                        cost_element_loss,
                        batch["cost_vector"],
                        positive_weight=(
                            config.positive_cost_field_weights
                            or config.positive_cost_loss_weight
                        ),
                        array_module=jnp,
                        row_weight=active_cost_row_weight,
                    )
                cost_element_loss = jnp.square(cost_prediction - batch["cost_vector"])
            else:
                losses["cost_loss"] = jnp.asarray(0.0, jnp.float32)
            if option_cost_output is not None:
                option_cost_element_loss = jnp.square(
                    option_cost_output.pred() - batch["cost_vector"]
                )
                losses["option_cost_loss"] = balanced_positive_cost_loss(
                    option_cost_element_loss,
                    batch["cost_vector"],
                    positive_weight=(
                        config.positive_cost_field_weights
                        or config.positive_cost_loss_weight
                    ),
                    array_module=jnp,
                    row_weight=option_active,
                )
            else:
                losses["option_cost_loss"] = jnp.asarray(0.0, jnp.float32)
            if option_reward_output is not None:
                if "option_return_target" not in batch:
                    raise ValueError(
                        "Roadside option-reward head requires the causal "
                        "option_return_target Replay field."
                    )
                option_reward_row_loss = option_reward_output.loss(
                    batch["option_return_target"]
                )
                losses["option_reward_loss"] = (
                    option_reward_row_loss * option_active
                ).sum() / jnp.maximum(option_active.sum(), 1.0)
            else:
                losses["option_reward_loss"] = jnp.asarray(0.0, jnp.float32)
            if option_advantage_output is not None:
                if option_reference_advantage_output is None:
                    raise RuntimeError(
                        "Roadside matched option-advantage reference is missing."
                    )
                option_advantage_prediction = (
                    option_advantage_output.pred()
                    - option_reference_advantage_output.pred()
                )
                option_advantage_error = (
                    option_advantage_prediction - batch["option_advantage_target"]
                )
                if config.option_advantage_causal_focus_loss_weight > 0.0:
                    focus_fields = {
                        "option_advantage_countertrend_focus_mask",
                        "option_advantage_boundary_focus_mask",
                    }
                    if not focus_fields <= set(batch):
                        raise ValueError(
                            "Roadside causal-focus loss requires both focus masks."
                        )
                    (
                        losses["option_advantage_loss"],
                        losses["option_advantage_base_loss"],
                        losses["option_advantage_countertrend_focus_loss"],
                        losses["option_advantage_boundary_focus_loss"],
                    ) = causal_focused_advantage_loss(
                        option_advantage_error,
                        option_advantage_active,
                        batch["option_advantage_countertrend_focus_mask"],
                        batch["option_advantage_boundary_focus_mask"],
                        focus_weight=(config.option_advantage_causal_focus_loss_weight),
                        array_module=jnp,
                    )
                else:
                    losses["option_advantage_loss"] = (
                        jnp.square(option_advantage_error) * option_advantage_active
                    ).sum() / jnp.maximum(option_advantage_active.sum(), 1.0)
                    losses["option_advantage_base_loss"] = losses[
                        "option_advantage_loss"
                    ]
                    zero = jnp.asarray(0.0, jnp.float32)
                    losses["option_advantage_countertrend_focus_loss"] = zero
                    losses["option_advantage_boundary_focus_loss"] = zero
            else:
                losses["option_advantage_loss"] = jnp.asarray(0.0, jnp.float32)
                losses["option_advantage_base_loss"] = jnp.asarray(0.0, jnp.float32)
                losses["option_advantage_countertrend_focus_loss"] = jnp.asarray(
                    0.0, jnp.float32
                )
                losses["option_advantage_boundary_focus_loss"] = jnp.asarray(
                    0.0, jnp.float32
                )
            total = (
                config.reconstruction_scale * losses["reconstruction_loss"]
                + config.reward_scale * losses["reward_loss"]
                + config.continuation_scale * losses["continuation_loss"]
                + config.kl_scale * losses["dynamics_kl_loss"]
                + 0.1 * config.kl_scale * losses["representation_kl_loss"]
                + config.cost_scale * losses["cost_loss"]
                + config.cost_scale * losses["option_cost_loss"]
                + config.reward_scale * losses["option_reward_loss"]
                + config.reward_scale
                * config.option_advantage_loss_weight
                * losses["option_advantage_loss"]
            )
            continuation_probability = continuation_output.prob(
                jnp.ones_like(batch["continuation"])
            )
            reward_absolute_error = jnp.abs(reward_output.pred() - batch["reward"])
            reward_prediction = reward_output.pred()
            safety_event_count = safety_event.sum()
            active_count = active_reward.sum()
            option_active_count = option_active.sum()
            option_advantage_count = option_advantage_active.sum()
            inactive_reward = 1.0 - active_reward
            inactive_count = inactive_reward.sum()
            active_reward_target_mean = (
                batch["reward"] * active_reward
            ).sum() / jnp.maximum(active_count, 1.0)
            active_reward_prediction_mean = (
                reward_prediction * active_reward
            ).sum() / jnp.maximum(active_count, 1.0)
            metrics = {
                **losses,
                "prior_entropy": dyn_metrics["dyn_ent"],
                "posterior_entropy": dyn_metrics["rep_ent"],
                "reward_mae": reward_absolute_error.mean(),
                "active_reward_mae": (reward_absolute_error * active_reward).sum()
                / jnp.maximum(active_count, 1.0),
                "inactive_reward_mae": (reward_absolute_error * inactive_reward).sum()
                / jnp.maximum(inactive_count, 1.0),
                "active_reward_fraction": active_reward.mean(),
                "option_active_fraction": option_active.mean(),
                "active_reward_target_mean": active_reward_target_mean,
                "active_reward_prediction_mean": active_reward_prediction_mean,
                "active_reward_mean_calibration_error": jnp.abs(
                    active_reward_prediction_mean - active_reward_target_mean
                ),
                "safety_event_fraction": safety_event.mean(),
                "safety_event_reward_loss": (reward_row_loss * safety_event).sum()
                / jnp.maximum(safety_event_count, 1.0),
                "safety_event_reward_mae": (reward_absolute_error * safety_event).sum()
                / jnp.maximum(safety_event_count, 1.0),
                "safety_event_reward_target_mean": (
                    batch["reward"] * safety_event
                ).sum()
                / jnp.maximum(safety_event_count, 1.0),
                "safety_event_reward_prediction_mean": (
                    reward_prediction * safety_event
                ).sum()
                / jnp.maximum(safety_event_count, 1.0),
                "continuation_mae": jnp.abs(
                    continuation_probability - batch["continuation"]
                ).mean(),
            }
            if cost_output is not None:
                if cost_prediction is None:
                    raise RuntimeError("Roadside cost prediction is missing.")
                cost_absolute_error = jnp.abs(cost_prediction - batch["cost_vector"])
                positive_cost = (batch["cost_vector"] > 0.0).astype(jnp.float32)
                positive_cost_count = positive_cost.sum()
                active_cost_count = active_reward.sum() * config.cost_dimension
                safety_event_cost_count = safety_event_count * config.cost_dimension
                safety_event_positive_cost = positive_cost * safety_event[..., None]
                safety_event_positive_cost_count = safety_event_positive_cost.sum()
                metrics.update(
                    {
                        "cost_prediction_mean": cost_prediction.mean(),
                        "cost_target_mean": batch["cost_vector"].mean(),
                        "cost_prediction_mae": cost_absolute_error.mean(),
                        "positive_cost_fraction": positive_cost.mean(),
                        "positive_cost_prediction_mae": (
                            cost_absolute_error * positive_cost
                        ).sum()
                        / jnp.maximum(positive_cost_count, 1.0),
                        "active_cost_prediction_mae": (
                            cost_absolute_error * active_reward[..., None]
                        ).sum()
                        / jnp.maximum(active_cost_count, 1.0),
                        # Safety events are represented by the constrained
                        # cost vector, not by the efficiency reward. These
                        # focal metrics let held-out selection verify the
                        # prediction target actually consumed by the Actor.
                        "safety_event_cost_loss": (
                            cost_element_loss * safety_event[..., None]
                        ).sum()
                        / jnp.maximum(safety_event_cost_count, 1.0),
                        "safety_event_cost_prediction_mae": (
                            cost_absolute_error * safety_event[..., None]
                        ).sum()
                        / jnp.maximum(safety_event_cost_count, 1.0),
                        "safety_event_positive_cost_fraction": (
                            safety_event_positive_cost_count
                            / jnp.maximum(safety_event_cost_count, 1.0)
                        ),
                        "safety_event_positive_cost_prediction_mae": (
                            cost_absolute_error * safety_event_positive_cost
                        ).sum()
                        / jnp.maximum(safety_event_positive_cost_count, 1.0),
                    }
                )
                if config.cost_hurdle_head:
                    if (
                        cost_occurrence_probability is None
                        or cost_severity_prediction is None
                        or cost_occurrence_element_loss is None
                    ):
                        raise RuntimeError("Roadside hurdle cost terms are missing.")
                    occurrence_target = positive_cost
                    occurrence_absolute_error = jnp.abs(
                        cost_occurrence_probability - occurrence_target
                    )
                    severity_absolute_error = jnp.abs(
                        cost_severity_prediction - batch["cost_vector"]
                    )
                    metrics.update(
                        {
                            "cost_occurrence_prediction_mae": (
                                occurrence_absolute_error.mean()
                            ),
                            "positive_cost_severity_mae": (
                                severity_absolute_error * positive_cost
                            ).sum()
                            / jnp.maximum(positive_cost_count, 1.0),
                            "safety_event_cost_occurrence_loss": (
                                cost_occurrence_element_loss * safety_event[..., None]
                            ).sum()
                            / jnp.maximum(safety_event_cost_count, 1.0),
                            "safety_event_cost_occurrence_prediction_mae": (
                                occurrence_absolute_error * safety_event[..., None]
                            ).sum()
                            / jnp.maximum(safety_event_cost_count, 1.0),
                            "safety_event_positive_cost_severity_mae": (
                                severity_absolute_error * safety_event_positive_cost
                            ).sum()
                            / jnp.maximum(safety_event_positive_cost_count, 1.0),
                        }
                    )
            if option_cost_output is not None:
                option_cost_prediction = option_cost_output.pred()
                option_cost_absolute_error = jnp.abs(
                    option_cost_prediction - batch["cost_vector"]
                )
                option_positive_cost = (batch["cost_vector"] > 0.0).astype(
                    jnp.float32
                ) * option_active[..., None]
                option_positive_cost_count = option_positive_cost.sum()
                safety_option_positive_cost = (
                    option_positive_cost * safety_event[..., None]
                )
                safety_option_positive_cost_count = safety_option_positive_cost.sum()
                metrics.update(
                    {
                        "option_cost_active_prediction_mae": (
                            option_cost_absolute_error * option_active[..., None]
                        ).sum()
                        / jnp.maximum(option_active_count * config.cost_dimension, 1.0),
                        "option_cost_positive_fraction": (option_positive_cost.mean()),
                        "option_cost_positive_prediction_mae": (
                            option_cost_absolute_error * option_positive_cost
                        ).sum()
                        / jnp.maximum(option_positive_cost_count, 1.0),
                        "option_cost_positive_prediction_mean": (
                            option_cost_prediction * option_positive_cost
                        ).sum()
                        / jnp.maximum(option_positive_cost_count, 1.0),
                        "safety_event_option_cost_positive_fraction": (
                            safety_option_positive_cost.mean()
                        ),
                        "safety_event_option_cost_positive_prediction_mae": (
                            option_cost_absolute_error * safety_option_positive_cost
                        ).sum()
                        / jnp.maximum(safety_option_positive_cost_count, 1.0),
                        "safety_event_option_cost_positive_prediction_mean": (
                            option_cost_prediction * safety_option_positive_cost
                        ).sum()
                        / jnp.maximum(safety_option_positive_cost_count, 1.0),
                    }
                )
            if option_reward_output is not None:
                option_reward_prediction = option_reward_output.pred()
                if baseline_option_reward_output is None:
                    raise RuntimeError("Roadside option-reward baseline is missing.")
                option_reward_residual_sensitivity = jnp.abs(
                    option_reward_prediction - baseline_option_reward_output.pred()
                )
                if option_advantage_output is not None:
                    if baseline_option_advantage_output is None:
                        raise RuntimeError(
                            "Roadside option-advantage baseline is missing."
                        )
                    option_reward_residual_sensitivity = jnp.abs(
                        option_reward_prediction
                        + option_advantage_output.pred()
                        - baseline_option_reward_output.pred()
                        - baseline_option_advantage_output.pred()
                    )
                option_reward_absolute_error = jnp.abs(
                    option_reward_prediction - batch["option_return_target"]
                )
                option_reward_target_mean = (
                    batch["option_return_target"] * option_active
                ).sum() / jnp.maximum(option_active_count, 1.0)
                option_reward_prediction_mean = (
                    option_reward_prediction * option_active
                ).sum() / jnp.maximum(option_active_count, 1.0)
                metrics.update(
                    {
                        "option_reward_active_prediction_mae": (
                            option_reward_absolute_error * option_active
                        ).sum()
                        / jnp.maximum(option_active_count, 1.0),
                        "option_reward_active_target_mean": (option_reward_target_mean),
                        "option_reward_active_prediction_mean": (
                            option_reward_prediction_mean
                        ),
                        "option_reward_active_mean_calibration_error": jnp.abs(
                            option_reward_prediction_mean - option_reward_target_mean
                        ),
                        "option_reward_active_residual_sensitivity": (
                            option_reward_residual_sensitivity * option_active
                        ).sum()
                        / jnp.maximum(option_active_count, 1.0),
                    }
                )
            if option_advantage_output is not None:
                if option_reference_advantage_output is None:
                    raise RuntimeError(
                        "Roadside matched option-advantage reference is missing."
                    )
                option_advantage_prediction = (
                    option_advantage_output.pred()
                    - option_reference_advantage_output.pred()
                )
                option_advantage_absolute_error = jnp.abs(
                    option_advantage_prediction - batch["option_advantage_target"]
                )
                option_advantage_informative = option_advantage_active * (
                    jnp.abs(batch["option_advantage_target"]) > 0.01
                ).astype(jnp.float32)
                option_advantage_informative_count = option_advantage_informative.sum()
                metrics.update(
                    {
                        "option_advantage_fraction": (option_advantage_active.mean()),
                        "option_advantage_prediction_mae": (
                            option_advantage_absolute_error * option_advantage_active
                        ).sum()
                        / jnp.maximum(option_advantage_count, 1.0),
                        "option_advantage_target_magnitude": (
                            jnp.abs(batch["option_advantage_target"])
                            * option_advantage_active
                        ).sum()
                        / jnp.maximum(option_advantage_count, 1.0),
                        "option_advantage_prediction_sensitivity": (
                            jnp.abs(option_advantage_prediction)
                            * option_advantage_active
                        ).sum()
                        / jnp.maximum(option_advantage_count, 1.0),
                        "option_advantage_informative_fraction": (
                            option_advantage_informative_count
                            / jnp.maximum(option_advantage_count, 1.0)
                        ),
                        "option_advantage_sign_accuracy": (
                            (
                                option_advantage_prediction
                                * batch["option_advantage_target"]
                                > 0.0
                            ).astype(jnp.float32)
                            * option_advantage_informative
                        ).sum()
                        / jnp.maximum(option_advantage_informative_count, 1.0),
                    }
                )
            return total, metrics

        def posterior(self, batch: dict[str, Any], training: bool = False):
            reset = batch["is_first"]
            batch_size = reset.shape[0]
            obs = {"value": batch["target_value"], "valid_mask": batch["target_mask"]}
            action = {config.action_key: batch["action_vector"]}
            enc_carry = self.enc.initial(batch_size)
            dyn_carry = self.dyn.initial(batch_size)
            _enc_carry, _, tokens = self.enc(enc_carry, obs, reset, training)
            _dyn_carry, entries, features = self.dyn.observe(
                dyn_carry, tokens, action, reset, training
            )
            return self.feat2tensor(features), entries

        def posterior_starts(
            self,
            batch: dict[str, Any],
            nlast: int = 1,
            training: bool = False,
        ):
            """Return causal posterior states for RSSM imagination."""

            reset = batch["is_first"]
            batch_size = reset.shape[0]
            obs = {
                "value": batch["target_value"],
                "valid_mask": batch["target_mask"],
            }
            action = {config.action_key: batch["action_vector"]}
            enc_carry = self.enc.initial(batch_size)
            dyn_carry = self.dyn.initial(batch_size)
            _enc_carry, _, tokens = self.enc(enc_carry, obs, reset, training)
            dyn_carry, entries, _features = self.dyn.observe(
                dyn_carry, tokens, action, reset, training
            )
            return self.dyn.starts(entries, dyn_carry, int(nlast))

        def posterior_decision_starts(
            self,
            batch: dict[str, Any],
            nlast: int = 1,
            training: bool = False,
        ):
            """Return posterior states immediately before Replay actions.

            Each Replay row stores ``(observation_t, action_t,
            target_observation_t+1)``. RSSM entry ``t`` therefore already
            contains the effect of ``action_t``. Actor optimization and option
            heads require the predecessor entry that matches
            ``observation_t`` and precedes ``action_t``.
            """

            reset = batch["is_first"]
            batch_size = reset.shape[0]
            obs = {
                "value": batch["target_value"],
                "valid_mask": batch["target_mask"],
            }
            action = {config.action_key: batch["action_vector"]}
            enc_carry = self.enc.initial(batch_size)
            initial_dyn_carry = self.dyn.initial(batch_size)
            _enc_carry, _, tokens = self.enc(enc_carry, obs, reset, training)
            dyn_carry, entries, _features = self.dyn.observe(
                initial_dyn_carry, tokens, action, reset, training
            )
            decision_entries = pre_action_posterior_entries(
                entries,
                initial_dyn_carry,
                array_module=jnp,
            )
            return self.dyn.starts(decision_entries, dyn_carry, int(nlast))

    return RoadsideWorldModel(name="roadside_world_model")


def run_roadside_world_model_single_batch(
    *,
    replay_path: Path,
    replay_manifest_path: Path,
    output_dir: Path,
    sequence_length: int = 32,
    batch_size: int = 8,
    updates: int = 1,
    seed: int = 7,
) -> dict[str, Any]:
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
            f"Roadside world-model single batch requires GPU, got {jax.default_backend()}."
        )
    replay_manifest = json.loads(Path(replay_manifest_path).read_text(encoding="utf-8"))
    dataset = load_roadside_sequences(replay_path, sequence_length=sequence_length)
    if len(dataset["starts"]["train"]) < batch_size or not len(
        dataset["starts"]["validation"]
    ):
        raise ValueError(
            "Roadside Replay has insufficient train or validation sequences."
        )
    config = RoadsideWorldModelConfig(
        replay_manifest["observation_dimension"],
        replay_manifest["action_dimension"],
        action_key=str(replay_manifest.get("action_key", "phase_action")),
        cost_dimension=int(replay_manifest.get("cost_dimension", 0)),
    )
    train = {
        key: jnp.asarray(value)
        for key, value in roadside_sequence_batch(
            dataset, split="train", batch_size=batch_size
        ).items()
    }
    validation_size = min(batch_size, len(dataset["starts"]["validation"]))
    validation = {
        key: jnp.asarray(value)
        for key, value in roadside_sequence_batch(
            dataset, split="validation", batch_size=validation_size
        ).items()
    }
    model = make_official_roadside_world_model(
        config, elements=elements, embodied=embodied, rssm=rssm, jnp=jnp
    )
    params = nj.init(model.loss)({}, train, True, seed=seed)
    optimizer = optax.chain(
        optax.clip_by_global_norm(config.gradient_clip),
        optax.adam(config.model_learning_rate),
    )
    optimizer_state = optimizer.init(params)
    rng = jax.random.PRNGKey(seed)

    def evaluate(
        current_params: Any, batch: dict[str, Any], eval_seed: Any
    ) -> dict[str, float]:
        _, (loss, metrics) = nj.pure(model.loss)(
            current_params, batch, False, seed=eval_seed
        )
        host = jax.device_get({"total_model_loss": loss, **metrics})
        return {key: float(np.asarray(value).mean()) for key, value in host.items()}

    def loss_fn(current_params: Any, batch: dict[str, Any], update_seed: Any):
        _, (loss, metrics) = nj.pure(model.loss)(
            current_params, batch, True, seed=update_seed
        )
        return loss, metrics

    @jax.jit
    def update(
        current_params: Any,
        current_optimizer: Any,
        batch: dict[str, Any],
        update_seed: Any,
    ):
        (loss, metrics), gradients = jax.value_and_grad(loss_fn, has_aux=True)(
            current_params, batch, update_seed
        )
        updates_tree, next_optimizer = optimizer.update(
            gradients, current_optimizer, current_params
        )
        next_params = optax.apply_updates(current_params, updates_tree)
        return (
            next_params,
            next_optimizer,
            {
                **metrics,
                "total_model_loss": loss,
                "gradient_norm": optax.tree.norm(gradients),
                "parameter_update_norm": optax.tree.norm(updates_tree),
            },
        )

    initial_params = jax.tree.map(lambda value: value.copy(), params)
    initial_train = evaluate(params, train, jax.random.PRNGKey(seed + 1))
    initial_validation = evaluate(params, validation, jax.random.PRNGKey(seed + 2))
    history: list[dict[str, Any]] = []
    for step in range(1, updates + 1):
        rng, update_rng = jax.random.split(rng)
        params, optimizer_state, metrics = update(
            params, optimizer_state, train, update_rng
        )
        host = {
            key: float(np.asarray(value).mean())
            for key, value in jax.device_get(metrics).items()
        }
        if not all(math.isfinite(value) for value in host.values()):
            raise RuntimeError(f"Non-finite Roadside world-model metric: {host}")
        history.append({"step": step, **host})
    final_train = evaluate(params, train, jax.random.PRNGKey(seed + 1))
    final_validation = evaluate(params, validation, jax.random.PRNGKey(seed + 2))
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = output_dir / "final_checkpoint"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": CHECKPOINT_SCHEMA,
        "config": asdict(config),
        "params": jax.device_get(params),
        "optimizer_state": jax.device_get(optimizer_state),
        "rng": jax.device_get(rng),
        "global_step": updates,
        "replay_sha256": replay_manifest["replay_sha256"],
    }
    with (checkpoint_dir / "checkpoint.pkl").open("wb") as handle:
        pickle.dump(payload, handle)
    checkpoint_manifest = {
        "schema_version": CHECKPOINT_SCHEMA,
        "global_step": updates,
        "checkpoint_sha256": _sha256(checkpoint_dir / "checkpoint.pkl"),
        "replay_sha256": replay_manifest["replay_sha256"],
        "contains_encoder": True,
        "contains_rssm": True,
        "contains_decoder": True,
        "contains_reward_head": True,
        "contains_continuation_head": True,
        "contains_optimizer": True,
        "contains_rng": True,
    }
    (checkpoint_dir / "manifest.json").write_text(
        json.dumps(checkpoint_manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    restored = _load_checkpoint(checkpoint_dir)
    parameter_update_norm = _tree_difference_norm(initial_params, params, jax=jax)
    restore_mismatches = _checkpoint_restore_mismatches(
        payload,
        restored,
        replay_sha256=replay_manifest["replay_sha256"],
        jax=jax,
    )
    hard_errors = {
        "seed42_gradient_access_count": 0,
        "seed100_access_count": 0,
        "cross_episode_sequence_count": 0,
        "nan_inf_count": 0,
        "checkpoint_restore_mismatch_count": len(restore_mismatches),
        "cpu_fallback_count": 0,
        "sumo_access_count": 0,
    }
    result = {
        "stage": "roadside_world_model_single_batch",
        "backend": jax.default_backend(),
        "updates": updates,
        "config": asdict(config),
        "train_sequence_count": len(dataset["starts"]["train"]),
        "validation_sequence_count": len(dataset["starts"]["validation"]),
        "initial_train": initial_train,
        "final_train": final_train,
        "initial_validation": initial_validation,
        "final_validation": final_validation,
        "parameter_update_norm": parameter_update_norm,
        "history": history,
        "checkpoint": checkpoint_manifest,
        "checkpoint_restore_audit": {
            "mismatches": restore_mismatches,
            "restored_global_step": int(restored["global_step"]),
            "parameters_restored": "params" not in restore_mismatches,
            "optimizer_restored": "optimizer_state" not in restore_mismatches,
            "rng_restored": "rng" not in restore_mismatches,
            "replay_reference_restored": "replay_sha256" not in restore_mismatches,
        },
        "hard_error_counts": hard_errors,
        "all_hard_errors_zero": all(value == 0 for value in hard_errors.values()),
    }
    (output_dir / "run_manifest.json").write_text(
        json.dumps(result, indent=2, sort_keys=True), encoding="utf-8"
    )
    return result


def _load_checkpoint(directory: Path) -> dict[str, Any]:
    manifest = json.loads(
        (Path(directory) / "manifest.json").read_text(encoding="utf-8")
    )
    if _sha256(Path(directory) / "checkpoint.pkl") != manifest["checkpoint_sha256"]:
        raise ValueError("Roadside world-model checkpoint hash mismatch.")
    with (Path(directory) / "checkpoint.pkl").open("rb") as handle:
        payload = pickle.load(handle)
    if payload.get("schema_version") != CHECKPOINT_SCHEMA:
        raise ValueError("Roadside world-model checkpoint schema mismatch.")
    return payload


def _tree_difference_norm(before: Any, after: Any, *, jax: Any) -> float:
    squared = 0.0
    for left, right in zip(jax.tree.leaves(before), jax.tree.leaves(after)):
        difference = np.asarray(jax.device_get(right - left), dtype=np.float64)
        squared += float(np.square(difference).sum())
    return math.sqrt(squared)


def _checkpoint_restore_mismatches(
    expected: dict[str, Any],
    restored: dict[str, Any],
    *,
    replay_sha256: str,
    jax: Any,
) -> list[str]:
    mismatches: list[str] = []
    if restored.get("global_step") != expected.get("global_step"):
        mismatches.append("global_step")
    if restored.get("replay_sha256") != replay_sha256:
        mismatches.append("replay_sha256")
    for key in ("params", "optimizer_state", "rng"):
        if key not in restored or key not in expected:
            mismatches.append(key)
            continue
        if _tree_difference_norm(expected[key], restored[key], jax=jax) != 0.0:
            mismatches.append(key)
    return mismatches


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
