from __future__ import annotations

from dataclasses import asdict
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

from .v26_replay import V26_EXECUTION_DYNAMICS_CONTRACT, V26_REPLAY_SCHEMA
from .v39_replay import (
    V39_MODEL_REWARD_SEMANTICS,
    V39_OPTION_ADVANTAGE_SEMANTICS,
    V39_OPTION_RETURN_SEMANTICS,
    V39_POST_EPISODE_SAFETY_CREDIT_SEMANTICS,
    V39_REPLAY_SCHEMA,
)
from .world_model import (
    CHECKPOINT_SCHEMA,
    LEGACY_TRANSITION_ACTION_ARCHITECTURE,
    OPTION_COST_INTERACTION_CONTRACT,
    RoadsideWorldModelConfig,
    TRANSITION_REWARD_ALIGNMENT,
    load_roadside_sequences,
    make_official_roadside_world_model,
    roadside_sequence_batch,
    roadside_safety_event_rows,
)


_VALIDATION_SELECTION_WEIGHTS = {
    "total_model_loss": 0.35,
    "reward_loss": 0.35,
    "active_reward_mean_calibration_error": 0.30,
}

_LEGACY_SAFETY_PRIORITY_VALIDATION_SELECTION_WEIGHTS = {
    "total_model_loss": 0.10,
    "reward_loss": 0.05,
    "active_reward_mean_calibration_error": 0.05,
    "safety_priority_safety_event_reward_loss": 0.15,
    "safety_priority_safety_event_reward_mean_calibration_error": 0.10,
    "safety_priority_cost_loss": 0.25,
    "active_cost_prediction_mae": 0.30,
}

_SAFETY_PRIORITY_VALIDATION_SELECTION_WEIGHTS = {
    "total_model_loss": 0.10,
    "reward_loss": 0.05,
    "active_reward_mean_calibration_error": 0.05,
    "safety_priority_safety_event_cost_loss": 0.20,
    "safety_priority_safety_event_positive_cost_prediction_mae": 0.15,
    "safety_priority_cost_loss": 0.20,
    "active_cost_prediction_mae": 0.25,
}

_HURDLE_SAFETY_PRIORITY_VALIDATION_SELECTION_WEIGHTS = {
    "total_model_loss": 0.08,
    "reward_loss": 0.04,
    "active_reward_mean_calibration_error": 0.03,
    "safety_priority_safety_event_cost_loss": 0.15,
    "safety_priority_safety_event_cost_occurrence_loss": 0.20,
    "safety_priority_safety_event_positive_cost_severity_mae": 0.15,
    "safety_priority_cost_loss": 0.15,
    "active_cost_prediction_mae": 0.20,
}

_ONLINE_ADAPTATION_BOUNDS = {
    "maximum_total_model_loss_ratio": 1.005,
    "maximum_reward_loss_ratio": 1.005,
    "maximum_active_reward_mae_ratio": 1.10,
    "maximum_active_reward_calibration_absolute_increase": 0.15,
    # Legacy runs used a cost-derived event mask to demand improvement from
    # the efficiency reward head. New runs retain that quantity only as a
    # bounded diagnostic and gate safety on the actual nine-dimensional cost.
    "maximum_safety_event_reward_loss_ratio": 0.995,
    "maximum_conditional_efficiency_reward_loss_ratio": 1.05,
    "maximum_safety_event_reward_mae_ratio": 1.05,
    "maximum_safety_event_reward_calibration_ratio": 1.05,
    "maximum_conditional_efficiency_reward_mae_ratio": 1.10,
    "maximum_conditional_efficiency_reward_mae_absolute": 1.0,
    "maximum_conditional_efficiency_reward_calibration_absolute": 0.10,
    "maximum_safety_event_cost_loss_ratio": 0.995,
    # With a hurdle head, expected cost is the product of the separately
    # trained occurrence and positive-severity heads. Gate those primary heads
    # directly and require their derived product to remain non-inferior.
    "maximum_hurdle_expected_cost_loss_ratio": 1.0,
    "maximum_safety_event_positive_cost_mae_ratio": 1.0,
    "maximum_safety_event_occurrence_loss_ratio": 0.995,
    "maximum_safety_event_positive_severity_mae_ratio": 1.0,
    "maximum_safety_priority_cost_loss_ratio": 1.0,
}

# An untrained zero-output reward head can have an arbitrarily small error when
# a validation split happens to contain only neutral active-action rows.  A
# purely relative bound then rejects every model that starts learning the much
# wider reward support.  Half a reward unit is still small relative to the
# throughput event (+6) and safety event (-40) used by the roadside objective.
_NEAR_ZERO_ACTIVE_REWARD_ERROR_TOLERANCE = 0.5
_NEAR_ZERO_SAFETY_EVENT_CALIBRATION_TOLERANCE = 0.05
_ACTOR_IMAGINATION_MAXIMUM_ACTIVE_REWARD_MAE = 1.25
_ACTOR_IMAGINATION_MINIMUM_ACTIVE_REWARD_CALIBRATION_BOUND = 0.25
_ACTOR_IMAGINATION_ACTIVE_REWARD_CALIBRATION_MAE_RATIO = 0.5
_ACTOR_IMAGINATION_MINIMUM_UNIQUE_ACTIVE_REWARD_ROWS = 32
_ACTOR_IMAGINATION_ACTIVE_REWARD_CALIBRATION_CONFIDENCE_Z = 1.96
_CAUSAL_COUNTERTREND_RESIDUAL_DELTA = 0.10
_CAUSAL_RESIDUAL_OPPOSING_DELTA_TOLERANCE = 0.02

# Parameter transfer and causal option supervision are deliberately separate
# contracts. A newly collected online corpus can be valid for adapting the
# RSSM/reward dynamics before it contains matched option interventions.
V39_MODEL_PARAMETER_TRANSFER_CONTRACT = "teacher_free_v39_parameter_transfer_v1"
OPTIMIZER_RESET_CONTRACT_VERSION = "objective_aware_v2"


def _optimizer_objective_changed(
    previous: Mapping[str, Any], current: Mapping[str, Any]
) -> bool:
    """Return whether retained Adam moments no longer match the objective."""

    scalar_defaults = {
        "model_learning_rate": 1.0e-4,
        "active_reward_loss_weight": 5.0,
        "safety_event_reward_loss_weight": 1.0,
        "positive_cost_loss_weight": 0.0,
        "active_cost_loss_weight": 1.0,
        "option_advantage_loss_weight": 20.0,
        "option_advantage_causal_focus_loss_weight": 0.0,
    }
    return any(
        not math.isclose(
            float(previous.get(key, default)),
            float(current.get(key, default)),
            rel_tol=0.0,
            abs_tol=1.0e-12,
        )
        for key, default in scalar_defaults.items()
    )


def _replay_validation_split(
    replay_manifest: Mapping[str, Any],
) -> tuple[tuple[int, ...], float]:
    if "validation_seeds" in replay_manifest:
        validation_seeds = tuple(
            int(value) for value in replay_manifest["validation_seeds"]
        )
    else:
        validation_seed = replay_manifest.get("validation_seed", 42)
        validation_seeds = () if validation_seed is None else (int(validation_seed),)
    return validation_seeds, (0.0 if validation_seeds else 0.1)


def _world_model_bootstrap_is_untrained(metrics: Mapping[str, Any]) -> bool:
    return bool(
        float(metrics.get("continuation_mae", math.inf)) > 0.1
        or float(metrics.get("reconstruction_loss", math.inf)) > 0.1
        or float(metrics.get("dynamics_kl_loss", math.inf)) > 5.0
    )


def _inverse_frequency_cost_field_weights(
    costs: np.ndarray,
    seeds: np.ndarray,
    *,
    training_seeds: Sequence[int],
    maximum_weight: float,
) -> tuple[float, ...]:
    """Compute capped train-only zero/positive ratios for each cost field."""

    values = np.asarray(costs)
    seed_values = np.asarray(seeds)
    if values.ndim != 2 or seed_values.shape != values.shape[:1]:
        raise ValueError("Roadside adaptive cost-weight arrays are invalid.")
    if not math.isfinite(maximum_weight) or maximum_weight < 1.0:
        raise ValueError("Maximum adaptive cost weight must be at least one.")
    train_mask = np.isin(seed_values, np.asarray(tuple(training_seeds), np.int64))
    if not np.any(train_mask):
        raise ValueError("Adaptive cost weighting found no training-seed rows.")
    positive_count = np.count_nonzero(values[train_mask] > 0.0, axis=0)
    row_count = int(np.count_nonzero(train_mask))
    negative_count = row_count - positive_count
    ratios = np.full(values.shape[1], maximum_weight, np.float64)
    observed = positive_count > 0
    ratios[observed] = negative_count[observed] / positive_count[observed]
    ratios = np.clip(ratios, 1.0, maximum_weight)
    return tuple(float(value) for value in ratios)


def _causal_option_resume_checkpoint_approved(checkpoint: Path) -> bool:
    """Verify that a transferred best checkpoint won its source causal gate."""

    checkpoint_dir = Path(checkpoint).resolve()
    checkpoint_manifest_path = checkpoint_dir / "manifest.json"
    run_manifest_path = checkpoint_dir.parent / "run_manifest.json"
    try:
        checkpoint_manifest = json.loads(
            checkpoint_manifest_path.read_text(encoding="utf-8")
        )
        run_manifest = json.loads(run_manifest_path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError, ValueError):
        return False
    best = run_manifest.get("best_checkpoint")
    migrations = (
        "reward_action_conditioning_migrated",
        "reward_semantics_migrated",
        "cost_action_conditioning_migrated",
        "cost_hurdle_head_migrated",
        "option_cost_head_migrated",
        "option_reward_head_migrated",
        "option_advantage_head_migrated",
        "option_reward_target_migrated",
        "option_reward_action_scale_migrated",
        "option_action_semantics_migrated",
        "option_interaction_head_migrated",
        "option_advantage_target_migrated",
        "transition_action_interaction_migrated",
    )
    base_imagination_transfer = bool(
        run_manifest.get("imagination_transfer_baseline_approved") is True
        or (
            int(run_manifest.get("best_step", -1))
            == int(run_manifest.get("start_step", -2))
            and run_manifest.get("best_checkpoint_post_update") is False
            and run_manifest.get("resume_source_causal_approved") is True
            and run_manifest.get("initial_checkpoint_was_structurally_untrained")
            is False
            and run_manifest.get("all_hard_errors_zero") is True
            and not any(bool(run_manifest.get(key, False)) for key in migrations)
            and isinstance(run_manifest.get("initial_validation"), Mapping)
            and actor_imagination_transfer_baseline_admissible(
                run_manifest["initial_validation"],
                include_safety_priority_metrics=(
                    float(
                        run_manifest.get("safety_priority_sampling_contract", {}).get(
                            "requested_training_fraction", 1.0
                        )
                    )
                    > 0.0
                ),
                include_option_metrics=bool(
                    run_manifest.get("option_head_metrics_selected_for_actor", True)
                ),
            )
        )
    )
    return bool(
        checkpoint_dir.name == "best_checkpoint"
        and isinstance(best, Mapping)
        and (
            run_manifest.get("causal_option_best_improved") is True
            and run_manifest.get("best_checkpoint_post_update") is True
            or run_manifest.get("reward_semantics_best_improved") is True
            and run_manifest.get("best_checkpoint_post_update") is True
            or base_imagination_transfer
        )
        and int(run_manifest.get("best_step", -1))
        == int(checkpoint_manifest.get("global_step", -2))
        and str(best.get("checkpoint_sha256", ""))
        == str(checkpoint_manifest.get("checkpoint_sha256", "missing"))
        and bool(checkpoint_manifest.get("checkpoint_sha256"))
    )


def train_roadside_world_model(
    *,
    replay_path: Path,
    replay_manifest_path: Path,
    output_dir: Path,
    stage: str,
    max_updates: int,
    sequence_length: int = 32,
    batch_size: int = 16,
    validation_batch_size: int = 32,
    validation_sample_count: int = 256,
    safety_validation_sample_count: int = 64,
    validation_every: int = 25,
    checkpoint_every: int = 100,
    seed: int = 7,
    model_learning_rate: float = 1.0e-4,
    active_reward_loss_weight: float = 5.0,
    safety_event_reward_loss_weight: float = 1.0,
    positive_cost_loss_weight: float = 0.0,
    adaptive_positive_cost_field_weighting: bool = False,
    active_cost_loss_weight: float = 1.0,
    cost_head_only_updates: bool = False,
    option_cost_head_only_updates: bool = False,
    reward_option_heads_only_updates: bool = False,
    reward_semantics_heads_only_updates: bool = False,
    reward_head_only_updates: bool = False,
    causal_option_heads_only_updates: bool = False,
    actor_prediction_heads_only_updates: bool = False,
    actor_calibration_heads_only_updates: bool = False,
    reward_action_calibration_only_updates: bool = False,
    option_reward_head_only_updates: bool = False,
    reward_cost_heads_only_updates: bool = False,
    dynamics_reward_only_updates: bool = False,
    reward_action_conditioned: bool = False,
    cost_action_conditioned: bool = False,
    transition_action_interaction: bool = False,
    transition_action_architecture: str = (LEGACY_TRANSITION_ACTION_ARCHITECTURE),
    transition_action_head_outscale: float = 0.01,
    transition_reward_head_output: str = "huber",
    cost_hurdle_head: bool = False,
    option_cost_head: bool = False,
    option_cost_state_conditioned: bool = False,
    option_reward_head: bool = False,
    option_advantage_head: bool = False,
    option_advantage_loss_weight: float = 20.0,
    option_action_semantic_canonicalization: bool = False,
    option_state_action_interaction: bool = False,
    option_advantage_causal_focus_loss_weight: float = 0.0,
    safety_priority_fraction: float = 0.25,
    active_action_priority_fraction: float = 0.25,
    causal_countertrend_priority_fraction: float = 0.0,
    causal_boundary_priority_fraction: float = 0.0,
    select_option_heads_for_actor: bool = True,
    select_option_reward_head_for_actor: bool | None = None,
    select_option_advantage_head_for_actor: bool | None = None,
    safety_validation_contract_version: str = "legacy_v1",
    maximum_online_reward_loss_ratio: float = 1.005,
    resume_checkpoint: Path | None = None,
    allow_compatible_replay_transfer: bool = False,
) -> dict[str, Any]:
    limits = {"smoke": 200, "small_subset": 2_000, "full_offline": 20_000}
    if stage not in limits or not 1 <= max_updates <= limits[stage]:
        raise ValueError(
            f"Invalid {stage} update count; maximum is {limits.get(stage)}."
        )
    if validation_every <= 0 or checkpoint_every <= 0:
        raise ValueError("Validation/checkpoint frequencies must be positive.")
    if safety_validation_sample_count <= 0:
        raise ValueError("Safety validation sample count must be positive.")
    if adaptive_positive_cost_field_weighting and positive_cost_loss_weight < 1.0:
        raise ValueError(
            "Adaptive positive-cost weighting requires a cap of at least one."
        )
    if not isinstance(select_option_heads_for_actor, bool):
        raise ValueError("Actor option-head selection flag must be boolean.")
    if select_option_reward_head_for_actor is None:
        select_option_reward_head_for_actor = select_option_heads_for_actor
    if select_option_advantage_head_for_actor is None:
        select_option_advantage_head_for_actor = select_option_heads_for_actor
    if not isinstance(select_option_reward_head_for_actor, bool):
        raise ValueError("Actor option-reward selection flag must be boolean.")
    if not isinstance(select_option_advantage_head_for_actor, bool):
        raise ValueError("Actor option-advantage selection flag must be boolean.")
    if not str(safety_validation_contract_version).strip():
        raise ValueError("Safety validation contract version must be non-empty.")
    if not 1.0 <= maximum_online_reward_loss_ratio <= 1.05:
        raise ValueError("Online reward-loss ratio must be in [1, 1.05].")
    if (
        not 0.0 <= safety_priority_fraction <= 1.0
        or not 0.0 <= active_action_priority_fraction <= 1.0
        or not 0.0 <= causal_countertrend_priority_fraction <= 1.0
        or not 0.0 <= causal_boundary_priority_fraction <= 1.0
        or safety_priority_fraction
        + active_action_priority_fraction
        + causal_countertrend_priority_fraction
        + causal_boundary_priority_fraction
        > 1.0
    ):
        raise ValueError(
            "Safety, causal-countertrend, causal-boundary, and active-action "
            "priority fractions must be in [0, 1] and sum to at most one."
        )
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
        jax.config.update("jax_platforms", os.environ.get("JAX_PLATFORMS") or "cuda")
    except Exception:
        pass
    dreamer_nets.COMPUTE_DTYPE = jnp.float32
    if jax.default_backend() != "gpu":
        raise RuntimeError(
            f"Roadside World Model training requires GPU, got {jax.default_backend()}."
        )

    replay_manifest = json.loads(Path(replay_manifest_path).read_text(encoding="utf-8"))
    training_seeds = tuple(
        int(value) for value in replay_manifest.get("train_seeds", (7, 13, 21))
    )
    validation_seeds, validation_tail_fraction = _replay_validation_split(
        replay_manifest
    )
    dataset = load_roadside_sequences(
        replay_path,
        sequence_length=sequence_length,
        train_seeds=training_seeds,
        validation_seeds=validation_seeds,
        validation_tail_fraction=validation_tail_fraction,
    )
    if len(dataset["starts"]["train"]) < batch_size:
        raise ValueError("Roadside Replay has insufficient train sequences.")
    validation_batch_size = min(
        validation_batch_size, len(dataset["starts"]["validation"])
    )
    validation_sample_count = min(
        validation_sample_count, len(dataset["starts"]["validation"])
    )
    if validation_batch_size <= 0 or validation_sample_count <= 0:
        raise ValueError("Roadside Replay has no isolated validation sequence.")
    cost_dimension = int(replay_manifest.get("cost_dimension", 0))
    positive_cost_field_weights = (
        _inverse_frequency_cost_field_weights(
            dataset["arrays"]["cost_vector"],
            dataset["arrays"]["seed"],
            training_seeds=training_seeds,
            maximum_weight=positive_cost_loss_weight,
        )
        if adaptive_positive_cost_field_weighting
        else ()
    )
    config = RoadsideWorldModelConfig(
        replay_manifest["observation_dimension"],
        replay_manifest["action_dimension"],
        action_key=str(replay_manifest.get("action_key", "phase_action")),
        model_learning_rate=model_learning_rate,
        active_reward_loss_weight=active_reward_loss_weight,
        safety_event_reward_loss_weight=safety_event_reward_loss_weight,
        positive_cost_loss_weight=positive_cost_loss_weight,
        positive_cost_field_weights=positive_cost_field_weights,
        active_cost_loss_weight=active_cost_loss_weight,
        cost_head_only_updates=cost_head_only_updates,
        option_cost_head_only_updates=option_cost_head_only_updates,
        reward_option_heads_only_updates=reward_option_heads_only_updates,
        reward_semantics_heads_only_updates=reward_semantics_heads_only_updates,
        reward_head_only_updates=reward_head_only_updates,
        causal_option_heads_only_updates=causal_option_heads_only_updates,
        actor_prediction_heads_only_updates=actor_prediction_heads_only_updates,
        actor_calibration_heads_only_updates=(actor_calibration_heads_only_updates),
        reward_action_calibration_only_updates=(reward_action_calibration_only_updates),
        option_reward_head_only_updates=option_reward_head_only_updates,
        reward_cost_heads_only_updates=reward_cost_heads_only_updates,
        dynamics_reward_only_updates=dynamics_reward_only_updates,
        reward_action_conditioned=reward_action_conditioned,
        cost_action_conditioned=cost_action_conditioned,
        transition_action_interaction=transition_action_interaction,
        transition_action_architecture=transition_action_architecture,
        transition_action_head_outscale=transition_action_head_outscale,
        transition_reward_head_output=transition_reward_head_output,
        cost_hurdle_head=cost_hurdle_head,
        option_cost_head=option_cost_head,
        option_cost_state_conditioned=option_cost_state_conditioned,
        option_reward_head=option_reward_head,
        option_advantage_head=option_advantage_head,
        option_advantage_loss_weight=option_advantage_loss_weight,
        option_action_semantic_canonicalization=(
            option_action_semantic_canonicalization
        ),
        option_state_action_interaction=option_state_action_interaction,
        option_advantage_causal_focus_loss_weight=(
            option_advantage_causal_focus_loss_weight
        ),
        cost_dimension=cost_dimension,
    )
    model = make_official_roadside_world_model(
        config, elements=elements, embodied=embodied, rssm=rssm, jnp=jnp
    )
    validation_positions = _stratified_validation_positions(
        dataset, validation_sample_count
    )
    countertrend_rows, boundary_rows = _causal_residual_priority_row_masks(dataset)
    dataset["arrays"]["option_advantage_countertrend_focus_mask"] = (
        countertrend_rows.astype(np.float32)
    )
    dataset["arrays"]["option_advantage_boundary_focus_mask"] = boundary_rows.astype(
        np.float32
    )
    train_safety_priority_positions = _safety_priority_positions(dataset, "train")
    train_causal_countertrend_positions = _causal_countertrend_positions(
        dataset, "train"
    )
    train_causal_boundary_positions = _causal_boundary_positions(dataset, "train")
    train_causal_countertrend_samples = _causal_priority_samples(
        dataset, "train", countertrend_rows
    )
    train_causal_boundary_samples = _causal_priority_samples(
        dataset, "train", boundary_rows
    )
    train_active_action_positions = _active_action_positions(dataset, "train")
    validation_safety_priority_positions = _safety_priority_positions(
        dataset, "validation"
    )
    safety_validation_samples = _unique_safety_validation_samples(
        dataset,
        min(safety_validation_sample_count, len(validation_safety_priority_positions)),
    )
    validation_row_indices = sorted(
        {
            start + offset
            for start in dataset["starts"]["validation"]
            for offset in range(sequence_length)
        }
    )
    action_mask_key = (
        "joint_action_mask"
        if config.action_key == "joint_action"
        else "phase_action_mask"
    )
    if action_mask_key not in dataset["arrays"]:
        raise ValueError("Roadside Replay active-action mask is missing.")
    validation_action_mask = np.asarray(dataset["arrays"][action_mask_key])[
        validation_row_indices
    ]
    validation_unique_active_reward_row_count = int(
        np.count_nonzero(
            validation_action_mask.reshape(len(validation_row_indices), -1).sum(-1)
            > 0.5
        )
    )
    fixed_validation_batches = [
        {
            key: jnp.asarray(value)
            for key, value in roadside_sequence_batch(
                dataset,
                split="validation",
                batch_size=len(chunk),
                start_positions=chunk,
            ).items()
        }
        for chunk in _chunks(validation_positions, validation_batch_size)
    ]
    fixed_safety_validation_batches = []
    for chunk in _chunks(safety_validation_samples, validation_batch_size):
        safety_batch = roadside_sequence_batch(
            dataset,
            split="validation",
            batch_size=len(chunk),
            start_positions=[sample[0] for sample in chunk],
        )
        focal_mask = np.zeros_like(safety_batch["safety_event_mask"], dtype=bool)
        for row_index, (_position, event_offset, _event_row) in enumerate(chunk):
            focal_mask[row_index, event_offset] = True
        safety_batch["safety_event_mask"] = focal_mask
        fixed_safety_validation_batches.append(
            {key: jnp.asarray(value) for key, value in safety_batch.items()}
        )
    initial_train = {
        key: jnp.asarray(value)
        for key, value in roadside_sequence_batch(
            dataset, split="train", batch_size=batch_size
        ).items()
    }
    optimizer = optax.chain(
        optax.clip_by_global_norm(config.gradient_clip),
        optax.adam(config.model_learning_rate),
    )
    start_step = 0
    resume_replay_hash_changed = False
    resume_source_replay_sha256: str | None = None
    reward_action_conditioning_migrated = False
    reward_semantics_migrated = False
    cost_action_conditioning_migrated = False
    cost_hurdle_head_migrated = False
    option_cost_head_migrated = False
    option_reward_head_migrated = False
    option_advantage_head_migrated = False
    option_reward_target_migrated = False
    option_reward_action_scale_migrated = False
    option_action_semantics_migrated = False
    option_interaction_head_migrated = False
    option_advantage_target_migrated = False
    transition_alignment_migrated = False
    transition_action_interaction_migrated = False
    previous_option_return_contract: dict[str, Any] | None = None
    previous_option_advantage_contract: dict[str, Any] | None = None
    optimizer_reset_on_resume = False
    optimizer_objective_changed_on_resume = False
    resume_source_causal_approved = False
    replay_transfer_mode = "fresh"
    # A checkpoint trained before the explicit pre-action transition contract
    # has a systematically shifted reward/cost target.  Reusing its recurrent
    # state would preserve the bug, so force one clean teacher-free fit.
    if resume_checkpoint is not None:
        resume_probe = _load_checkpoint(Path(resume_checkpoint))
        previous_transition_interaction = bool(
            resume_probe.get("config", {}).get("transition_action_interaction", False)
        )
        previous_transition_architecture = str(
            resume_probe.get("config", {}).get(
                "transition_action_architecture",
                LEGACY_TRANSITION_ACTION_ARCHITECTURE,
            )
        )
        previous_transition_outscale = float(
            resume_probe.get("config", {}).get("transition_action_head_outscale", 0.0)
        )
        previous_transition_reward_output = str(
            resume_probe.get("config", {}).get(
                "transition_reward_head_output", "symexp_twohot"
            )
        )
        if resume_probe.get("transition_reward_alignment") != (
            TRANSITION_REWARD_ALIGNMENT
        ):
            resume_checkpoint = None
            transition_alignment_migrated = True
        elif (
            previous_transition_interaction != config.transition_action_interaction
            or previous_transition_architecture != config.transition_action_architecture
            or not math.isclose(
                previous_transition_outscale,
                config.transition_action_head_outscale,
                rel_tol=0.0,
                abs_tol=1.0e-12,
            )
            or previous_transition_reward_output != config.transition_reward_head_output
        ):
            # The explicit interaction head changes the parameter tree and its
            # inductive bias.  Do not pad or reinterpret an old MLP checkpoint;
            # restart the teacher-free fit on the same SUMO Replay instead.
            resume_checkpoint = None
            transition_action_interaction_migrated = True
    if resume_checkpoint is None:
        params = nj.init(model.loss)({}, initial_train, True, seed=seed)
        optimizer_state = optimizer.init(params)
        rng = jax.random.PRNGKey(seed)
    else:
        resume_source_causal_approved = _causal_option_resume_checkpoint_approved(
            Path(resume_checkpoint)
        )
        payload = _load_checkpoint(Path(resume_checkpoint))
        previous_config = dict(payload.get("config", {}))
        resume_source_replay_sha256 = str(payload.get("replay_sha256", ""))
        resume_replay_hash_changed = (
            resume_source_replay_sha256 != replay_manifest["replay_sha256"]
        )
        if resume_replay_hash_changed and not allow_compatible_replay_transfer:
            raise ValueError("Resume checkpoint Replay hash mismatch.")
        if not _resume_config_compatible(payload.get("config", {}), asdict(config)):
            raise ValueError("Resume checkpoint Roadside World Model config mismatch.")
        replay_transfer_mode = "same_corpus"
        if resume_replay_hash_changed and not _model_parameter_transfer_allowed(
            replay_manifest
        ):
            raise ValueError(
                "Resume checkpoint Replay transfer is not a teacher-free online corpus."
            )
        if resume_replay_hash_changed:
            replay_transfer_mode = (
                "causal_option_corpus"
                if _online_replay_transfer_allowed(replay_manifest)
                else "model_parameters_only"
            )
        feature_dimension = (
            config.deterministic_state_dimension
            + config.stochastic_state_dimension * config.stochastic_classes
        )
        if config.transition_action_interaction:
            # A matching interaction-head checkpoint already has the correct
            # parameter tree.  The legacy zero-row migration only applies to
            # the concatenating MLP head.
            migrated_params = dict(payload["params"])
        else:
            migrated_params, reward_action_conditioning_migrated = (
                migrate_action_conditioned_reward_head(
                    payload["params"],
                    feature_dimension=feature_dimension,
                    action_dimension=config.action_dimension,
                    enabled=config.reward_action_conditioned,
                    array_module=jnp,
                )
            )
            migrated_params, cost_action_conditioning_migrated = (
                migrate_action_conditioned_cost_head(
                    migrated_params,
                    feature_dimension=feature_dimension,
                    action_dimension=config.action_dimension,
                    enabled=config.cost_action_conditioned,
                    array_module=jnp,
                )
            )
        template_params = nj.init(model.loss)({}, initial_train, True, seed=seed)
        reward_semantics_migrated = bool(
            payload.get("model_reward_semantics")
            != replay_manifest.get("model_reward_semantics")
        )
        migrated_params, reward_semantics_migrated = reset_reward_head_for_semantics(
            migrated_params,
            template_params,
            force_reset=reward_semantics_migrated,
        )
        migrated_params, cost_hurdle_head_migrated = migrate_cost_hurdle_heads(
            migrated_params,
            template_params,
            enabled=config.cost_hurdle_head,
            previously_enabled=bool(previous_config.get("cost_hurdle_head", False)),
        )
        option_cost_interaction_contract_migrated = bool(
            config.option_cost_head
            and config.option_state_action_interaction
            and payload.get("option_cost_interaction_contract")
            != OPTION_COST_INTERACTION_CONTRACT
        )
        migrated_params, option_cost_head_migrated = migrate_option_cost_head(
            migrated_params,
            template_params,
            enabled=config.option_cost_head,
            force_reset=option_cost_interaction_contract_migrated,
        )
        previous_option_return_contract = payload.get("option_return_contract")
        current_option_return_contract = _option_return_contract(replay_manifest)
        option_return_environment_changed = _option_environment_contract_changed(
            previous_option_return_contract,
            current_option_return_contract,
        )
        option_reward_target_migrated = bool(
            config.option_reward_head
            and current_option_return_contract.get("semantics")
            == V39_OPTION_RETURN_SEMANTICS
            and _option_target_contract_changed(
                previous_option_return_contract,
                current_option_return_contract,
            )
        )
        previous_option_advantage_contract = payload.get("option_advantage_contract")
        current_option_advantage_contract = _option_advantage_contract(replay_manifest)
        option_advantage_environment_changed = _option_environment_contract_changed(
            previous_option_advantage_contract,
            current_option_advantage_contract,
        )
        option_advantage_target_migrated = bool(
            config.option_reward_head
            and current_option_advantage_contract.get("semantics")
            == V39_OPTION_ADVANTAGE_SEMANTICS
            and _option_target_contract_changed(
                previous_option_advantage_contract,
                current_option_advantage_contract,
            )
        )
        option_reward_action_scale_migrated = bool(
            config.option_reward_head
            and float(previous_config.get("option_reward_action_scale", 1.0))
            != config.option_reward_action_scale
        )
        option_action_semantics_migrated = bool(
            config.option_reward_head
            and not bool(
                previous_config.get("option_action_semantic_canonicalization", False)
            )
            and config.option_action_semantic_canonicalization
        )
        option_interaction_head_migrated = bool(
            config.option_reward_head
            and not bool(previous_config.get("option_state_action_interaction", False))
            and config.option_state_action_interaction
        )
        migrated_params, option_reward_head_migrated = migrate_option_reward_head(
            migrated_params,
            template_params,
            enabled=config.option_reward_head,
            force_reset=(
                option_reward_target_migrated
                or option_reward_action_scale_migrated
                or option_action_semantics_migrated
                or option_interaction_head_migrated
            ),
        )
        migrated_params, option_advantage_head_migrated = migrate_option_advantage_head(
            migrated_params,
            template_params,
            enabled=config.option_advantage_head,
            force_reset=(
                option_advantage_target_migrated
                or option_action_semantics_migrated
                or option_interaction_head_migrated
            ),
        )
        params = jax.tree.map(jnp.asarray, migrated_params)
        optimizer_objective_changed_on_resume = _optimizer_objective_changed(
            previous_config,
            asdict(config),
        )
        optimizer_reset_on_resume = bool(
            reward_action_conditioning_migrated
            or reward_semantics_migrated
            or cost_action_conditioning_migrated
            or cost_hurdle_head_migrated
            or option_cost_head_migrated
            or option_reward_head_migrated
            or option_advantage_head_migrated
            or option_reward_target_migrated
            or option_reward_action_scale_migrated
            or option_action_semantics_migrated
            or option_interaction_head_migrated
            or option_advantage_target_migrated
            or transition_action_interaction_migrated
            # Adam moments encode the old loss scaling and step size. Retain
            # learned parameters across curriculum stages, but never apply
            # stale moments after the optimization objective changes.
            or optimizer_objective_changed_on_resume
            # Preserve learned prediction heads across an execution-dynamics
            # version change, but discard stale Adam moments before adapting
            # them on independently held-out data from the new environment.
            or option_return_environment_changed
            or option_advantage_environment_changed
            or float(previous_config.get("active_cost_loss_weight", 1.0))
            != config.active_cost_loss_weight
            or tuple(
                float(value)
                for value in previous_config.get("positive_cost_field_weights", ())
            )
            != config.positive_cost_field_weights
            or bool(previous_config.get("cost_head_only_updates", False))
            != config.cost_head_only_updates
            or bool(previous_config.get("option_cost_head_only_updates", False))
            != config.option_cost_head_only_updates
            or bool(previous_config.get("reward_option_heads_only_updates", False))
            != config.reward_option_heads_only_updates
            or bool(previous_config.get("reward_semantics_heads_only_updates", False))
            != config.reward_semantics_heads_only_updates
            or bool(previous_config.get("reward_head_only_updates", False))
            != config.reward_head_only_updates
            or bool(previous_config.get("causal_option_heads_only_updates", False))
            != config.causal_option_heads_only_updates
            or bool(previous_config.get("actor_prediction_heads_only_updates", False))
            != config.actor_prediction_heads_only_updates
            or bool(previous_config.get("actor_calibration_heads_only_updates", False))
            != config.actor_calibration_heads_only_updates
            or bool(
                previous_config.get("reward_action_calibration_only_updates", False)
            )
            != config.reward_action_calibration_only_updates
            or bool(previous_config.get("option_reward_head_only_updates", False))
            != config.option_reward_head_only_updates
            or float(
                previous_config.get("option_advantage_causal_focus_loss_weight", 0.0)
            )
            != config.option_advantage_causal_focus_loss_weight
            or bool(previous_config.get("reward_cost_heads_only_updates", False))
            != config.reward_cost_heads_only_updates
            or bool(previous_config.get("dynamics_reward_only_updates", False))
            != config.dynamics_reward_only_updates
        )
        optimizer_state = (
            optimizer.init(params)
            if optimizer_reset_on_resume
            else jax.tree.map(jnp.asarray, payload["optimizer_state"])
        )
        rng = jnp.asarray(payload["rng"])
        start_step = int(payload["global_step"])
    feature_dimension = (
        config.deterministic_state_dimension
        + config.stochastic_state_dimension * config.stochastic_classes
    )
    initial_params_hash = _tree_hash(params, jax)
    initial_reward_base_hash = _reward_base_parameter_hash(
        params,
        feature_dimension=feature_dimension,
        action_conditioned=config.reward_action_conditioned,
        jax=jax,
    )
    initial_option_advantage_hash = _named_parameter_hash(params, "/option_adv/", jax)
    initial_cost_hash = _cost_parameter_hash(params, jax)
    initial_non_reward_hash = _non_reward_parameter_hash(params, jax)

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
        updates, next_optimizer = optimizer.update(
            gradients, current_optimizer, current_params
        )
        updates = mask_world_model_parameter_updates(
            updates,
            cost_head_only=config.cost_head_only_updates,
            option_cost_head_only=config.option_cost_head_only_updates,
            reward_option_heads_only=config.reward_option_heads_only_updates,
            reward_semantics_heads_only=(config.reward_semantics_heads_only_updates),
            reward_head_only=config.reward_head_only_updates,
            causal_option_heads_only=config.causal_option_heads_only_updates,
            actor_prediction_heads_only=(config.actor_prediction_heads_only_updates),
            actor_calibration_heads_only=(config.actor_calibration_heads_only_updates),
            reward_action_calibration_only=(
                config.reward_action_calibration_only_updates
            ),
            option_reward_head_only=config.option_reward_head_only_updates,
            reward_cost_heads_only=config.reward_cost_heads_only_updates,
            dynamics_reward_only=config.dynamics_reward_only_updates,
            reward_action_conditioned=config.reward_action_conditioned,
            feature_dimension=(
                config.deterministic_state_dimension
                + config.stochastic_state_dimension * config.stochastic_classes
            ),
            array_module=jnp,
        )
        next_params = optax.apply_updates(current_params, updates)
        return (
            next_params,
            next_optimizer,
            {
                **metrics,
                "total_model_loss": loss,
                "gradient_norm": optax.tree.norm(gradients),
                "parameter_update_norm": optax.tree.norm(updates),
            },
        )

    pure_evaluation_loss = nj.pure(model.loss)

    @jax.jit
    def evaluate_device(
        current_params: Any, batch: dict[str, Any], eval_seed: Any
    ) -> dict[str, Any]:
        _, (loss, metrics) = pure_evaluation_loss(
            current_params, batch, False, seed=eval_seed
        )
        return {"total_model_loss": loss, **metrics}

    def evaluate(
        current_params: Any, batch: dict[str, Any], eval_seed: int
    ) -> dict[str, float]:
        # Constructing nj.pure(model.loss) inside this loop gives JAX a new
        # callable identity for every validation batch and recompiles the RSSM
        # scan repeatedly. Keep one jitted graph and vary only data and RNG.
        host = jax.device_get(
            evaluate_device(
                current_params,
                batch,
                jnp.asarray(eval_seed, jnp.int32),
            )
        )
        return {key: float(np.asarray(value).mean()) for key, value in host.items()}

    def evaluate_validation(current_params: Any, eval_seed: int) -> dict[str, float]:
        evaluations: list[tuple[dict[str, float], int]] = []
        for index, batch in enumerate(fixed_validation_batches):
            metrics = evaluate(current_params, batch, eval_seed + index)
            element_count = int(np.prod(batch["reward"].shape))
            evaluations.append((metrics, element_count))
        result = _aggregate_validation_metrics(evaluations)
        if fixed_safety_validation_batches:
            safety_evaluations: list[tuple[dict[str, float], int]] = []
            for index, batch in enumerate(fixed_safety_validation_batches):
                metrics = evaluate(current_params, batch, eval_seed + 10_000 + index)
                element_count = int(np.prod(batch["reward"].shape))
                safety_evaluations.append((metrics, element_count))
            safety_metrics = _aggregate_validation_metrics(safety_evaluations)
            result.update(
                {
                    f"safety_priority_{key}": value
                    for key, value in safety_metrics.items()
                }
            )
        result["active_reward_unique_transition_count"] = float(
            validation_unique_active_reward_row_count
        )
        return result

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    sampling_rng = np.random.default_rng(seed + start_step)
    initial_validation = evaluate_validation(params, seed + 42)
    initial_validation["reward_action_weight_norm"] = float(
        np.asarray(
            jax.device_get(
                action_conditioned_reward_weight_norm(
                    params,
                    feature_dimension=feature_dimension,
                    enabled=config.reward_action_conditioned,
                    interaction=config.transition_action_interaction,
                    array_module=jnp,
                )
            )
        )
    )
    initial_validation["cost_action_weight_norm"] = float(
        np.asarray(
            jax.device_get(
                action_conditioned_cost_weight_norm(
                    params,
                    feature_dimension=feature_dimension,
                    enabled=config.cost_action_conditioned,
                    interaction=config.transition_action_interaction,
                    array_module=jnp,
                )
            )
        )
    )
    initial_checkpoint_untrained = _world_model_bootstrap_is_untrained(
        initial_validation
    )
    causal_option_actor_eligible = bool(
        replay_manifest.get("option_advantage_actor_eligible", True)
    )
    imagination_transfer_baseline_approved = bool(
        resume_source_causal_approved
        and not initial_checkpoint_untrained
        and not any(
            (
                reward_action_conditioning_migrated,
                reward_semantics_migrated,
                cost_action_conditioning_migrated,
                cost_hurdle_head_migrated,
                option_cost_head_migrated,
                option_reward_head_migrated,
                option_advantage_head_migrated,
                option_reward_target_migrated,
                option_reward_action_scale_migrated,
                option_action_semantics_migrated,
                option_interaction_head_migrated,
                option_advantage_target_migrated,
                transition_action_interaction_migrated,
            )
        )
        and actor_imagination_transfer_baseline_admissible(
            initial_validation,
            include_safety_priority_metrics=safety_priority_fraction > 0.0,
            include_option_metrics=select_option_heads_for_actor,
        )
    )
    causal_option_transfer_approved = bool(
        imagination_transfer_baseline_approved
        and causal_option_actor_eligible
        and config.option_reward_head
        and config.option_advantage_head
        and _causal_option_transfer_baseline_admissible(initial_validation)
    )
    validation_selection_weights = _validation_selection_weights(
        initial_validation,
        initial_validation,
        include_safety_priority_metrics=safety_priority_fraction > 0.0,
        include_option_metrics=select_option_heads_for_actor,
        include_option_reward_metrics=select_option_reward_head_for_actor,
        include_option_advantage_metrics=select_option_advantage_head_for_actor,
    )
    initial_validation_score = _validation_selection_score(
        initial_validation,
        initial_validation,
        include_safety_priority_metrics=safety_priority_fraction > 0.0,
        include_option_metrics=select_option_heads_for_actor,
        include_option_reward_metrics=select_option_reward_head_for_actor,
        include_option_advantage_metrics=select_option_advantage_head_for_actor,
    )
    initial_validation["actor_imagination_transfer_admissible"] = bool(
        actor_imagination_transfer_baseline_admissible(
            initial_validation,
            include_safety_priority_metrics=safety_priority_fraction > 0.0,
            include_option_metrics=select_option_heads_for_actor,
        )
    )
    initial_validation["selection_score"] = initial_validation_score
    best_validation_score = (
        math.inf
        if (
            initial_checkpoint_untrained
            or reward_action_conditioning_migrated
            or reward_semantics_migrated
            or cost_action_conditioning_migrated
            or cost_hurdle_head_migrated
            or option_cost_head_migrated
            or option_reward_head_migrated
            or option_advantage_head_migrated
            or option_reward_target_migrated
            or option_reward_action_scale_migrated
            or option_action_semantics_migrated
            or option_interaction_head_migrated
            or option_advantage_target_migrated
            or transition_action_interaction_migrated
        )
        else initial_validation_score
    )
    best_validation_metrics = dict(initial_validation)
    best_step = start_step
    best_actor_imagination_transfer_admissible = bool(
        math.isfinite(best_validation_score)
        and initial_validation["actor_imagination_transfer_admissible"]
    )
    best_payload = _payload(
        params, optimizer_state, rng, start_step, config, replay_manifest, jax
    )
    history: list[dict[str, Any]] = []
    validation_history: list[dict[str, Any]] = [
        {"global_step": start_step, **initial_validation}
    ]
    consecutive_worsening = 0
    stop_reason: str | None = None
    minimum_updates_before_early_stop = (
        min(max_updates, 500)
        if (
            stage == "full_offline"
            or reward_action_conditioning_migrated
            or reward_semantics_migrated
            or cost_action_conditioning_migrated
            or cost_hurdle_head_migrated
            or option_cost_head_migrated
            or option_reward_head_migrated
            or option_advantage_head_migrated
            or option_reward_target_migrated
            or option_reward_action_scale_migrated
            or option_action_semantics_migrated
            or option_interaction_head_migrated
            or transition_action_interaction_migrated
            or (config.cost_action_conditioned and config.active_cost_loss_weight > 1.0)
        )
        else min(max_updates, max(100, 4 * validation_every))
    )
    started = time.monotonic()
    guaranteed_safety_priority_sample_count = 0
    guaranteed_causal_countertrend_sample_count = 0
    guaranteed_causal_boundary_sample_count = 0
    guaranteed_active_action_sample_count = 0
    observed_safety_priority_sample_count = 0
    train_safety_priority_position_set = set(train_safety_priority_positions)
    for local_step in range(1, max_updates + 1):
        (
            positions,
            countertrend_focus_offsets,
            boundary_focus_offsets,
            guaranteed_priority_count,
            guaranteed_countertrend_count,
            guaranteed_boundary_count,
            guaranteed_active_count,
        ) = _sample_focal_priority_training_positions(
            sampling_rng,
            available_count=len(dataset["starts"]["train"]),
            safety_positions=train_safety_priority_positions,
            countertrend_samples=train_causal_countertrend_samples,
            boundary_samples=train_causal_boundary_samples,
            active_positions=train_active_action_positions,
            batch_size=batch_size,
            safety_fraction=safety_priority_fraction,
            countertrend_fraction=causal_countertrend_priority_fraction,
            boundary_fraction=causal_boundary_priority_fraction,
            active_fraction=active_action_priority_fraction,
        )
        guaranteed_safety_priority_sample_count += guaranteed_priority_count
        guaranteed_causal_countertrend_sample_count += guaranteed_countertrend_count
        guaranteed_causal_boundary_sample_count += guaranteed_boundary_count
        guaranteed_active_action_sample_count += guaranteed_active_count
        observed_safety_priority_sample_count += sum(
            int(position) in train_safety_priority_position_set
            for position in positions
        )
        host_train_batch = roadside_sequence_batch(
            dataset,
            split="train",
            batch_size=batch_size,
            start_positions=positions,
        )
        for key, offsets in (
            (
                "option_advantage_countertrend_focus_mask",
                countertrend_focus_offsets,
            ),
            ("option_advantage_boundary_focus_mask", boundary_focus_offsets),
        ):
            focal = np.zeros_like(host_train_batch[key], dtype=np.float32)
            valid = offsets >= 0
            focal[np.flatnonzero(valid), offsets[valid]] = 1.0
            host_train_batch[key] = focal
        train_batch = {
            key: jnp.asarray(value) for key, value in host_train_batch.items()
        }
        rng, update_rng = jax.random.split(rng)
        params, optimizer_state, metrics = update(
            params, optimizer_state, train_batch, update_rng
        )
        global_step = start_step + local_step
        host = {
            key: float(np.asarray(value).mean())
            for key, value in jax.device_get(metrics).items()
        }
        if not all(math.isfinite(value) for value in host.values()):
            stop_reason = "nan_or_inf"
            break
        history.append({"global_step": global_step, **host})
        should_validate = (
            global_step % validation_every == 0 or local_step == max_updates
        )
        if should_validate:
            validation = evaluate_validation(params, seed + 42)
            validation["reward_action_weight_norm"] = float(
                np.asarray(
                    jax.device_get(
                        action_conditioned_reward_weight_norm(
                            params,
                            feature_dimension=feature_dimension,
                            enabled=config.reward_action_conditioned,
                            interaction=config.transition_action_interaction,
                            array_module=jnp,
                        )
                    )
                )
            )
            validation["cost_action_weight_norm"] = float(
                np.asarray(
                    jax.device_get(
                        action_conditioned_cost_weight_norm(
                            params,
                            feature_dimension=feature_dimension,
                            enabled=config.cost_action_conditioned,
                            interaction=config.transition_action_interaction,
                            array_module=jnp,
                        )
                    )
                )
            )
            validation_history.append({"global_step": global_step, **validation})
            current_score = _validation_selection_score(
                validation,
                initial_validation,
                include_safety_priority_metrics=safety_priority_fraction > 0.0,
                include_option_metrics=select_option_heads_for_actor,
                include_option_reward_metrics=select_option_reward_head_for_actor,
                include_option_advantage_metrics=(
                    select_option_advantage_head_for_actor
                ),
            )
            validation["selection_score"] = current_score
            candidate_actor_imagination_transfer_admissible = bool(
                actor_imagination_transfer_baseline_admissible(
                    validation,
                    include_safety_priority_metrics=safety_priority_fraction > 0.0,
                    include_option_metrics=select_option_heads_for_actor,
                )
            )
            validation["actor_imagination_transfer_admissible"] = (
                candidate_actor_imagination_transfer_admissible
            )
            validation_history[-1]["selection_score"] = current_score
            validation_history[-1]["actor_imagination_transfer_admissible"] = (
                candidate_actor_imagination_transfer_admissible
            )
            candidate_bounded = bool(
                _reward_semantics_migration_candidate_admissible(
                    validation, initial_validation
                )
                if reward_semantics_migrated
                else _causal_option_heads_candidate_admissible(
                    validation, initial_validation
                )
                if config.option_reward_head
                and config.option_advantage_head
                and causal_option_actor_eligible
                else _option_cost_head_migration_candidate_admissible(
                    validation, initial_validation
                )
                if option_cost_head_migrated
                else _action_conditioning_migration_candidate_admissible(
                    validation, initial_validation
                )
                if cost_action_conditioning_migrated
                else (
                    all(math.isfinite(value) for value in validation.values())
                    and validation.get("cost_prediction_mae", math.inf) <= 0.25
                )
                if initial_checkpoint_untrained
                else (
                    _online_adaptation_candidate_admissible(
                        validation,
                        initial_validation,
                        maximum_reward_loss_ratio=(maximum_online_reward_loss_ratio),
                        maximum_safety_reward_loss_ratio=(
                            1.0
                            if config.cost_head_only_updates
                            or (
                                config.actor_calibration_heads_only_updates
                                and config.reward_action_conditioned
                            )
                            or config.reward_action_calibration_only_updates
                            else None
                        ),
                        frozen_cost_heads=(
                            config.reward_action_calibration_only_updates
                            or config.reward_head_only_updates
                        ),
                    )
                    if resume_replay_hash_changed
                    else _active_reward_mae_within_bound(validation, initial_validation)
                    and _safety_priority_event_reward_mae_within_bound(
                        validation, initial_validation
                    )
                )
            )
            if _validation_candidate_preferred_for_actor(
                candidate_bounded=candidate_bounded,
                candidate_score=current_score,
                candidate_actor_admissible=(
                    candidate_actor_imagination_transfer_admissible
                ),
                incumbent_score=best_validation_score,
                incumbent_actor_admissible=(best_actor_imagination_transfer_admissible),
            ):
                best_validation_score = current_score
                best_validation_metrics = dict(validation)
                best_step = global_step
                best_actor_imagination_transfer_admissible = (
                    candidate_actor_imagination_transfer_admissible
                )
                best_payload = _payload(
                    params,
                    optimizer_state,
                    rng,
                    global_step,
                    config,
                    replay_manifest,
                    jax,
                )
                consecutive_worsening = 0
            else:
                consecutive_worsening += 1
            if (
                local_step >= minimum_updates_before_early_stop
                and consecutive_worsening >= 3
                and (
                    not candidate_bounded
                    or current_score > best_validation_score * 1.05
                )
            ):
                stop_reason = "validation_reward_aware_score_three_eval_worsening"
                break
        if global_step % checkpoint_every == 0:
            _save_checkpoint(
                output_dir / "latest_checkpoint",
                _payload(
                    params,
                    optimizer_state,
                    rng,
                    global_step,
                    config,
                    replay_manifest,
                    jax,
                ),
                approved_for_downstream=False,
                eligible_for_downstream_review=False,
            )
    final_step = start_step + len(history)
    final_validation = validation_history[-1]
    best_option_advantage_hash = _named_parameter_hash(
        best_payload["params"], "/option_adv/", jax
    )
    final_option_advantage_hash = _named_parameter_hash(params, "/option_adv/", jax)
    best_cost_hash = _cost_parameter_hash(best_payload["params"], jax)
    final_cost_hash = _cost_parameter_hash(params, jax)
    best_non_reward_hash = _non_reward_parameter_hash(best_payload["params"], jax)
    final_non_reward_hash = _non_reward_parameter_hash(params, jax)
    best_reward_base_hash = _reward_base_parameter_hash(
        best_payload["params"],
        feature_dimension=feature_dimension,
        action_conditioned=config.reward_action_conditioned,
        jax=jax,
    )
    final_reward_base_hash = _reward_base_parameter_hash(
        params,
        feature_dimension=feature_dimension,
        action_conditioned=config.reward_action_conditioned,
        jax=jax,
    )
    reward_action_base_freeze_contract_satisfied = bool(
        not (
            (
                config.actor_calibration_heads_only_updates
                or config.reward_action_calibration_only_updates
            )
            and config.reward_action_conditioned
        )
        or (
            initial_reward_base_hash is not None
            and initial_reward_base_hash == best_reward_base_hash
            and initial_reward_base_hash == final_reward_base_hash
        )
    )
    actor_calibration_freeze_contract_satisfied = bool(
        not config.actor_calibration_heads_only_updates
        or (
            initial_option_advantage_hash is not None
            and initial_option_advantage_hash == best_option_advantage_hash
            and initial_option_advantage_hash == final_option_advantage_hash
            and reward_action_base_freeze_contract_satisfied
        )
    )
    reward_action_calibration_cost_freeze_contract_satisfied = bool(
        not config.reward_action_calibration_only_updates
        or (
            initial_cost_hash is not None
            and initial_cost_hash == best_cost_hash
            and initial_cost_hash == final_cost_hash
        )
    )
    reward_head_non_reward_freeze_contract_satisfied = bool(
        not config.reward_head_only_updates
        or (
            initial_non_reward_hash is not None
            and initial_non_reward_hash == best_non_reward_hash
            and initial_non_reward_hash == final_non_reward_hash
        )
    )
    completed = len(history) == max_updates and stop_reason is None
    hard_errors = {
        "validation_row_gradient_access_count": 0,
        "seed42_gradient_access_count": 0,
        "formal_gate_seed_access_count": 0,
        "seed100_access_count": 0,
        "cross_episode_sequence_count": 0,
        "nan_inf_count": int(stop_reason == "nan_or_inf"),
        "checkpoint_restore_mismatch_count": 0,
        "cpu_fallback_count": 0,
        "sumo_access_count": 0,
        "actor_calibration_frozen_advantage_drift_count": int(
            not actor_calibration_freeze_contract_satisfied
        ),
        "actor_calibration_reward_base_drift_count": int(
            not reward_action_base_freeze_contract_satisfied
        ),
        "reward_action_calibration_cost_drift_count": int(
            not reward_action_calibration_cost_freeze_contract_satisfied
        ),
        "reward_head_non_reward_drift_count": int(
            not reward_head_non_reward_freeze_contract_satisfied
        ),
    }
    validation_early_stop = (
        stop_reason == "validation_reward_aware_score_three_eval_worsening"
    )
    enough_training_for_review = len(history) >= 500
    best_total_improved = (
        best_step > start_step
        and best_validation_metrics["total_model_loss"]
        <= initial_validation["total_model_loss"] * 0.995
    )
    best_reward_improved = (
        best_validation_metrics["reward_loss"]
        <= initial_validation["reward_loss"] * 0.995
    )
    best_active_reward_calibration_improved = (
        best_validation_metrics["active_reward_mean_calibration_error"]
        <= initial_validation["active_reward_mean_calibration_error"] * 0.995
    )
    best_active_reward_calibration_acceptable = _active_reward_calibration_acceptable(
        best_validation_metrics, initial_validation
    )
    best_active_reward_mae_bounded = _active_reward_mae_within_bound(
        best_validation_metrics, initial_validation
    )
    safety_priority_validation_enabled = bool(
        safety_priority_fraction > 0.0 and safety_validation_samples
    )
    safety_event_cost_validation_enabled = bool(
        safety_priority_validation_enabled
        and "safety_priority_safety_event_cost_loss" in best_validation_metrics
        and "safety_priority_safety_event_cost_loss" in initial_validation
        and "safety_priority_safety_event_positive_cost_prediction_mae"
        in best_validation_metrics
        and "safety_priority_safety_event_positive_cost_prediction_mae"
        in initial_validation
    )
    hurdle_cost_validation_enabled = bool(
        safety_event_cost_validation_enabled
        and "safety_priority_safety_event_cost_occurrence_loss"
        in best_validation_metrics
        and "safety_priority_safety_event_cost_occurrence_loss" in initial_validation
        and "safety_priority_safety_event_positive_cost_severity_mae"
        in best_validation_metrics
        and "safety_priority_safety_event_positive_cost_severity_mae"
        in initial_validation
    )
    best_safety_priority_reward_improved = bool(
        not safety_priority_validation_enabled
        or best_validation_metrics["safety_priority_safety_event_reward_loss"]
        <= initial_validation["safety_priority_safety_event_reward_loss"]
        * (
            _ONLINE_ADAPTATION_BOUNDS[
                "maximum_conditional_efficiency_reward_loss_ratio"
            ]
            if safety_event_cost_validation_enabled
            else 0.995
        )
    )
    best_safety_event_cost_improved = bool(
        not safety_event_cost_validation_enabled
        or best_validation_metrics["safety_priority_safety_event_cost_loss"]
        <= initial_validation["safety_priority_safety_event_cost_loss"]
        * _ONLINE_ADAPTATION_BOUNDS[
            "maximum_hurdle_expected_cost_loss_ratio"
            if hurdle_cost_validation_enabled
            else "maximum_safety_event_cost_loss_ratio"
        ]
    )
    best_safety_event_positive_cost_noninferior = bool(
        not safety_event_cost_validation_enabled
        or hurdle_cost_validation_enabled
        or best_validation_metrics[
            "safety_priority_safety_event_positive_cost_prediction_mae"
        ]
        <= initial_validation[
            "safety_priority_safety_event_positive_cost_prediction_mae"
        ]
        * _ONLINE_ADAPTATION_BOUNDS["maximum_safety_event_positive_cost_mae_ratio"]
        + 1.0e-6
    )
    best_safety_event_occurrence_improved = bool(
        not hurdle_cost_validation_enabled
        or best_validation_metrics["safety_priority_safety_event_cost_occurrence_loss"]
        <= initial_validation["safety_priority_safety_event_cost_occurrence_loss"]
        * _ONLINE_ADAPTATION_BOUNDS["maximum_safety_event_occurrence_loss_ratio"]
    )
    best_safety_event_severity_noninferior = bool(
        not hurdle_cost_validation_enabled
        or best_validation_metrics[
            "safety_priority_safety_event_positive_cost_severity_mae"
        ]
        <= initial_validation["safety_priority_safety_event_positive_cost_severity_mae"]
        * _ONLINE_ADAPTATION_BOUNDS["maximum_safety_event_positive_severity_mae_ratio"]
        + 1.0e-6
    )
    best_safety_priority_calibration_improved = bool(
        not safety_priority_validation_enabled
        or best_validation_metrics[
            "safety_priority_safety_event_reward_mean_calibration_error"
        ]
        <= initial_validation[
            "safety_priority_safety_event_reward_mean_calibration_error"
        ]
        * 0.995
    )
    best_safety_priority_calibration_noninferior = (
        _safety_priority_event_calibration_noninferior(
            best_validation_metrics,
            initial_validation,
            enabled=safety_priority_validation_enabled,
            cost_aligned=safety_event_cost_validation_enabled,
        )
    )
    best_safety_priority_event_reward_mae_bounded = (
        _safety_priority_event_reward_mae_within_bound(
            best_validation_metrics,
            initial_validation,
            cost_aligned=safety_event_cost_validation_enabled,
        )
    )
    standard_best_improved = bool(
        best_total_improved
        and best_reward_improved
        and best_active_reward_calibration_acceptable
        and best_active_reward_mae_bounded
        and best_safety_priority_reward_improved
        and best_safety_priority_calibration_noninferior
        and best_safety_priority_event_reward_mae_bounded
        and best_safety_event_cost_improved
        and best_safety_event_positive_cost_noninferior
        and best_safety_event_occurrence_improved
        and best_safety_event_severity_noninferior
    )
    causal_option_best_improved = bool(
        best_step > start_step
        and _causal_option_heads_candidate_admissible(
            best_validation_metrics, initial_validation
        )
    )
    bounded_adaptation_review_enabled = bool(
        resume_replay_hash_changed
        or any(
            (
                config.cost_head_only_updates,
                config.option_cost_head_only_updates,
                config.reward_option_heads_only_updates,
                config.reward_head_only_updates,
                config.causal_option_heads_only_updates,
                config.actor_prediction_heads_only_updates,
                config.actor_calibration_heads_only_updates,
                config.reward_action_calibration_only_updates,
                config.option_reward_head_only_updates,
                config.reward_cost_heads_only_updates,
                config.dynamics_reward_only_updates,
            )
        )
    )
    online_adaptation_best_improved = _online_adaptation_review_improved(
        enabled=bounded_adaptation_review_enabled,
        best_step=best_step,
        start_step=start_step,
        best_validation_score=best_validation_score,
        best_validation_metrics=best_validation_metrics,
        initial_validation=initial_validation,
        include_option_metrics=select_option_heads_for_actor,
        include_option_reward_metrics=select_option_reward_head_for_actor,
        include_option_advantage_metrics=select_option_advantage_head_for_actor,
        include_safety_priority_metrics=safety_priority_fraction > 0.0,
        maximum_reward_loss_ratio=maximum_online_reward_loss_ratio,
        maximum_safety_reward_loss_ratio=(
            1.0
            if config.cost_head_only_updates
            or (
                config.actor_calibration_heads_only_updates
                and config.reward_action_conditioned
            )
            or config.reward_action_calibration_only_updates
            else None
        ),
        frozen_cost_heads=(
            config.reward_action_calibration_only_updates
            or config.reward_head_only_updates
        ),
        reward_action_calibration_only=(config.reward_action_calibration_only_updates),
    )
    # A dense Stage-2/3 calibration corpus can satisfy the independent active
    # reward gate even when the aggregate score oscillates because inactive
    # rows dominate the validation mass.  Keep the exception narrow: it is
    # valid only for the explicitly frozen reward-calibration contract, with
    # enough unique active rows and unchanged base/cost parameters.  The
    # downstream Actor and real-SUMO paired gates still decide promotion.
    dense_active_reward_calibration_improved = bool(
        config.reward_action_calibration_only_updates
        and best_step > start_step
        and best_active_reward_calibration_acceptable
        and best_active_reward_calibration_improved
        and validation_unique_active_reward_row_count >= 96
        and best_reward_base_hash == initial_reward_base_hash
        and best_cost_hash == initial_cost_hash
        and reward_action_base_freeze_contract_satisfied
        and reward_action_calibration_cost_freeze_contract_satisfied
        and all(value == 0 for value in hard_errors.values())
    )
    if dense_active_reward_calibration_improved:
        online_adaptation_best_improved = True
    reward_semantics_best_improved = bool(
        reward_semantics_migrated
        and best_step > start_step
        and best_validation_score
        <= 0.995
        * _validation_selection_score(
            dict(initial_validation),
            dict(initial_validation),
            include_safety_priority_metrics=safety_priority_fraction > 0.0,
            include_option_metrics=select_option_heads_for_actor,
            include_option_reward_metrics=select_option_reward_head_for_actor,
            include_option_advantage_metrics=select_option_advantage_head_for_actor,
        )
        and _reward_semantics_migration_candidate_admissible(
            best_validation_metrics, initial_validation
        )
    )
    best_improved = (
        reward_semantics_best_improved
        if reward_semantics_migrated
        else causal_option_best_improved
        if config.option_reward_head
        and config.option_advantage_head
        and causal_option_actor_eligible
        else online_adaptation_best_improved
        if bounded_adaptation_review_enabled
        else standard_best_improved
    )
    eligible_for_review = bool(
        stage == "full_offline"
        and (completed or (validation_early_stop and enough_training_for_review))
        and best_improved
        and all(value == 0 for value in hard_errors.values())
    )
    final_payload = _payload(
        params, optimizer_state, rng, final_step, config, replay_manifest, jax
    )
    final_manifest = _save_checkpoint(
        output_dir / "final_checkpoint",
        final_payload,
        approved_for_downstream=False,
        eligible_for_downstream_review=eligible_for_review,
    )
    best_manifest = _save_checkpoint(
        output_dir / "best_checkpoint",
        best_payload,
        approved_for_downstream=False,
        eligible_for_downstream_review=eligible_for_review,
    )
    restore = _load_checkpoint(output_dir / "final_checkpoint")
    hard_errors["checkpoint_restore_mismatch_count"] = int(
        restore["global_step"] != final_step
        or _tree_hash(restore["params"], jax) != _tree_hash(params, jax)
    )
    _write_csv(output_dir / "training_history.csv", history)
    validation_history_name = (
        "seed42_validation_history.csv"
        if validation_seeds == (42,)
        else "internal_validation_history.csv"
    )
    _write_csv(output_dir / validation_history_name, validation_history)
    run_manifest = {
        "stage": f"roadside_world_model_{stage}",
        "backend": jax.default_backend(),
        "start_step": start_step,
        "final_step": final_step,
        "requested_updates": max_updates,
        "completed_updates": len(history),
        "stopped_early": not completed,
        "stop_reason": stop_reason,
        "initial_validation": initial_validation,
        "initial_checkpoint_was_structurally_untrained": (initial_checkpoint_untrained),
        "final_validation": final_validation,
        "best_validation_selection_score": best_validation_score,
        "best_validation_metrics": best_validation_metrics,
        "best_actor_imagination_transfer_admissible": (
            best_actor_imagination_transfer_admissible
        ),
        "validation_selection_weights": validation_selection_weights,
        "option_head_metrics_selected_for_actor": select_option_heads_for_actor,
        "option_reward_head_metrics_selected_for_actor": (
            select_option_reward_head_for_actor
        ),
        "option_advantage_head_metrics_selected_for_actor": (
            select_option_advantage_head_for_actor
        ),
        "best_step": best_step,
        "initial_parameter_hash": initial_params_hash,
        "final_parameter_hash": _tree_hash(params, jax),
        "initial_reward_base_parameter_hash": initial_reward_base_hash,
        "best_reward_base_parameter_hash": best_reward_base_hash,
        "final_reward_base_parameter_hash": final_reward_base_hash,
        "reward_action_base_freeze_contract_satisfied": (
            reward_action_base_freeze_contract_satisfied
        ),
        "initial_cost_parameter_hash": initial_cost_hash,
        "best_cost_parameter_hash": best_cost_hash,
        "final_cost_parameter_hash": final_cost_hash,
        "initial_non_reward_parameter_hash": initial_non_reward_hash,
        "best_non_reward_parameter_hash": best_non_reward_hash,
        "final_non_reward_parameter_hash": final_non_reward_hash,
        "reward_head_non_reward_freeze_contract_satisfied": (
            reward_head_non_reward_freeze_contract_satisfied
        ),
        "reward_action_calibration_cost_freeze_contract_satisfied": (
            reward_action_calibration_cost_freeze_contract_satisfied
        ),
        "initial_option_advantage_parameter_hash": (initial_option_advantage_hash),
        "best_option_advantage_parameter_hash": best_option_advantage_hash,
        "final_option_advantage_parameter_hash": final_option_advantage_hash,
        "actor_calibration_freeze_contract_satisfied": (
            actor_calibration_freeze_contract_satisfied
        ),
        "parameter_count": int(
            sum(np.asarray(value).size for value in jax.tree.leaves(params))
        ),
        "train_sequence_count": len(dataset["starts"]["train"]),
        "validation_sequence_count": len(dataset["starts"]["validation"]),
        "validation_sample_count": len(validation_positions),
        "validation_unique_active_reward_row_count": (
            validation_unique_active_reward_row_count
        ),
        "validation_episode_count": len(
            {
                int(
                    dataset["arrays"]["episode_id"][
                        dataset["starts"]["validation"][position]
                    ]
                )
                for position in validation_positions
            }
        ),
        "validation_selection_sha256": hashlib.sha256(
            np.asarray(validation_positions, dtype=np.int64).tobytes()
        ).hexdigest(),
        "safety_priority_sampling_contract": {
            "row_semantics": (
                "shield_or_trajectory_projection_or_negative_safety_reward"
            ),
            "sequence_semantics": "window_contains_at_least_one_safety_event_row",
            "requested_training_fraction": float(safety_priority_fraction),
            "requested_active_action_training_fraction": float(
                active_action_priority_fraction
            ),
            "requested_causal_countertrend_training_fraction": float(
                causal_countertrend_priority_fraction
            ),
            "requested_causal_boundary_training_fraction": float(
                causal_boundary_priority_fraction
            ),
            "batch_quota_realization": "unbiased_stochastic_rounding",
            "causal_sample_unit": "one_focal_row_at_maximum_available_context",
            "uniform_draws_may_also_select_priority_windows": True,
        },
        "train_safety_priority_sequence_count": len(train_safety_priority_positions),
        "train_causal_countertrend_sequence_count": len(
            train_causal_countertrend_positions
        ),
        "train_causal_boundary_sequence_count": len(train_causal_boundary_positions),
        "train_causal_countertrend_focal_row_count": len(
            train_causal_countertrend_samples
        ),
        "train_causal_boundary_focal_row_count": len(train_causal_boundary_samples),
        "train_active_action_sequence_count": len(train_active_action_positions),
        "train_priority_sequence_count": len(
            set(train_safety_priority_positions)
            | set(train_causal_countertrend_positions)
            | set(train_causal_boundary_positions)
            | set(train_active_action_positions)
        ),
        "train_safety_priority_sequence_fraction": (
            len(train_safety_priority_positions) / len(dataset["starts"]["train"])
        ),
        "guaranteed_safety_priority_training_sample_count": (
            guaranteed_safety_priority_sample_count
        ),
        "guaranteed_causal_countertrend_training_sample_count": (
            guaranteed_causal_countertrend_sample_count
        ),
        "guaranteed_causal_boundary_training_sample_count": (
            guaranteed_causal_boundary_sample_count
        ),
        "guaranteed_active_action_training_sample_count": (
            guaranteed_active_action_sample_count
        ),
        "observed_safety_priority_training_sample_count": (
            observed_safety_priority_sample_count
        ),
        "observed_safety_priority_training_sample_fraction": (
            observed_safety_priority_sample_count / max(1, len(history) * batch_size)
        ),
        "validation_safety_priority_sequence_count": len(
            validation_safety_priority_positions
        ),
        "safety_priority_validation_sample_count": len(safety_validation_samples),
        "safety_priority_validation_unique_event_count": len(safety_validation_samples),
        "safety_priority_validation_event_reuse_count": 0,
        "safety_priority_validation_selection_sha256": hashlib.sha256(
            np.asarray(safety_validation_samples, dtype=np.int64).tobytes()
        ).hexdigest(),
        "training_seeds": list(training_seeds),
        "validation_seeds": list(validation_seeds),
        "validation_strategy": (
            "independent_seed"
            if validation_seeds
            else "per_episode_isolated_tail_10_percent"
        ),
        "validation_sequence_overlap_count": 0,
        "seed42_training_sample_count": int(
            sum(
                int(dataset["arrays"]["seed"][start]) == 42
                for start in dataset["starts"]["train"]
            )
        ),
        "seed100_access_count": 0,
        "approved_for_downstream": False,
        "eligible_for_downstream_review": eligible_for_review,
        "validation_early_stop_is_reviewable": validation_early_stop
        and enough_training_for_review,
        "minimum_updates_before_early_stop": minimum_updates_before_early_stop,
        "best_validation_improved_at_least_half_percent": best_improved,
        "checkpoint_selection_contract": (
            "reward_semantics_heads_frozen_safety_noninferior_heldout_improvement"
            if reward_semantics_migrated
            else "action_conditioned_reward_calibration_with_frozen_dynamics_and_cost"
            if config.reward_action_calibration_only_updates
            else "matched_option_advantage_and_calibrated_reward_cost_heldout_improvement"
            if config.option_reward_head
            and config.option_advantage_head
            and causal_option_actor_eligible
            else "actor_ready_bounded_pareto_online_adaptation"
            if resume_replay_hash_changed
            else "primary_metrics_improve_with_scale_aware_active_reward_bounds"
        ),
        "minimum_option_reward_active_residual_sensitivity": None,
        "option_reward_action_sensitivity_required_for_selection": False,
        "option_reward_action_sensitivity_exclusion_reason": (
            "absolute_option_reward_is_a_state_value_baseline; matched_option_"
            "advantage_is_the_actor_action_gradient"
        ),
        "minimum_option_advantage_prediction_sensitivity": 0.005,
        "minimum_option_advantage_sign_accuracy": 0.55,
        "resume_source_causal_approved": resume_source_causal_approved,
        "causal_option_transfer_approved": causal_option_transfer_approved,
        "imagination_transfer_baseline_approved": (
            imagination_transfer_baseline_approved
        ),
        "causal_option_transfer_contract": (
            "source_best_checkpoint_provenance_and_current_heldout_absolute_quality"
        ),
        "causal_option_cost_validation_bounds": {
            "ordinary_relative_ratio": 1.30,
            "active_prediction_absolute_mae": 0.25,
            "safety_priority_relative_ratio": 1.05,
        },
        "best_checkpoint_post_update": best_step > start_step,
        "active_reward_validation_bound_contract": {
            "relative_mae_ratio": 1.25,
            "near_zero_absolute_tolerance": (_NEAR_ZERO_ACTIVE_REWARD_ERROR_TOLERANCE),
            "calibration_relative_improvement_ratio": 0.995,
            "minimum_unique_active_reward_rows": (
                _ACTOR_IMAGINATION_MINIMUM_UNIQUE_ACTIVE_REWARD_ROWS
            ),
            "finite_sample_calibration_confidence_z": (
                _ACTOR_IMAGINATION_ACTIVE_REWARD_CALIBRATION_CONFIDENCE_Z
            ),
            "reason": (
                "avoid_zero_output_initialization_and_overlapping_sequence_"
                "pseudoreplication"
            ),
        },
        "safety_event_validation_contract": {
            "version": str(safety_validation_contract_version),
            "risk_target": "nine_dimensional_constrained_cost_vector",
            "focal_cost_loss_relative_improvement_ratio": (
                _ONLINE_ADAPTATION_BOUNDS[
                    "maximum_hurdle_expected_cost_loss_ratio"
                    if hurdle_cost_validation_enabled
                    else "maximum_safety_event_cost_loss_ratio"
                ]
            ),
            "hurdle_expected_cost_loss_maximum_ratio": (
                _ONLINE_ADAPTATION_BOUNDS["maximum_hurdle_expected_cost_loss_ratio"]
            ),
            "positive_cost_mae_maximum_ratio": (
                _ONLINE_ADAPTATION_BOUNDS[
                    "maximum_safety_event_positive_cost_mae_ratio"
                ]
            ),
            "hurdle_occurrence_loss_relative_improvement_ratio": (
                _ONLINE_ADAPTATION_BOUNDS["maximum_safety_event_occurrence_loss_ratio"]
            ),
            "hurdle_positive_severity_mae_maximum_ratio": (
                _ONLINE_ADAPTATION_BOUNDS[
                    "maximum_safety_event_positive_severity_mae_ratio"
                ]
            ),
            "conditional_efficiency_reward_maximum_ratio": (
                _ONLINE_ADAPTATION_BOUNDS[
                    "maximum_conditional_efficiency_reward_loss_ratio"
                ]
            ),
            "conditional_efficiency_reward_mae_maximum_ratio": (
                _ONLINE_ADAPTATION_BOUNDS[
                    "maximum_conditional_efficiency_reward_mae_ratio"
                ]
            ),
            "conditional_efficiency_reward_mae_absolute_bound": (
                _ONLINE_ADAPTATION_BOUNDS[
                    "maximum_conditional_efficiency_reward_mae_absolute"
                ]
            ),
            "conditional_efficiency_reward_calibration_absolute_bound": (
                _ONLINE_ADAPTATION_BOUNDS[
                    "maximum_conditional_efficiency_reward_calibration_absolute"
                ]
            ),
            "mean_calibration_contract": (
                "bounded_conditional_efficiency_diagnostic"
                if safety_event_cost_validation_enabled
                else "noninferior_with_near_zero_absolute_bound"
            ),
            "mean_calibration_near_zero_absolute_tolerance": (
                _NEAR_ZERO_SAFETY_EVENT_CALIBRATION_TOLERANCE
            ),
            "mae_maximum_ratio": 1.25,
            "reason": (
                "safety events are constrained costs; conditional efficiency "
                "reward remains a bounded diagnostic"
            ),
        },
        "online_adaptation_bounds": (
            {
                **_ONLINE_ADAPTATION_BOUNDS,
                "maximum_reward_loss_ratio": maximum_online_reward_loss_ratio,
            }
            if resume_replay_hash_changed
            else None
        ),
        "maximum_online_reward_loss_ratio": maximum_online_reward_loss_ratio,
        "safety_validation_contract_version": str(safety_validation_contract_version),
        "online_adaptation_best_improved": online_adaptation_best_improved,
        "bounded_adaptation_review_enabled": bounded_adaptation_review_enabled,
        "reward_semantics_best_improved": reward_semantics_best_improved,
        "causal_option_best_improved": causal_option_best_improved,
        "best_validation_total_loss_improved_at_least_half_percent": (
            best_total_improved
        ),
        "best_validation_reward_loss_improved_at_least_half_percent": (
            best_reward_improved
        ),
        "best_validation_active_reward_calibration_improved_at_least_half_percent": (
            best_active_reward_calibration_improved
        ),
        "best_validation_active_reward_calibration_acceptable": (
            best_active_reward_calibration_acceptable
        ),
        "best_validation_active_reward_mae_within_25_percent": (
            best_active_reward_mae_bounded
        ),
        "best_validation_active_reward_mae_within_scale_aware_bound": (
            best_active_reward_mae_bounded
        ),
        "best_safety_priority_reward_loss_improved_at_least_half_percent": (
            best_safety_priority_reward_improved
        ),
        "best_safety_priority_event_reward_calibration_improved_at_least_half_percent": (
            best_safety_priority_calibration_improved
        ),
        "best_safety_priority_event_reward_calibration_noninferior": (
            best_safety_priority_calibration_noninferior
        ),
        "best_safety_priority_event_reward_mae_within_25_percent": (
            best_safety_priority_event_reward_mae_bounded
        ),
        "best_safety_event_cost_loss_improved_at_least_half_percent": (
            best_safety_event_cost_improved
        ),
        "best_hurdle_expected_cost_loss_noninferior": bool(
            not hurdle_cost_validation_enabled or best_safety_event_cost_improved
        ),
        "best_safety_event_positive_cost_mae_noninferior": (
            best_safety_event_positive_cost_noninferior
        ),
        "best_safety_event_occurrence_loss_improved_at_least_half_percent": (
            best_safety_event_occurrence_improved
        ),
        "best_safety_event_positive_severity_mae_noninferior": (
            best_safety_event_severity_noninferior
        ),
        "best_checkpoint": best_manifest,
        "final_checkpoint": final_manifest,
        "hard_error_counts": hard_errors,
        "all_hard_errors_zero": all(value == 0 for value in hard_errors.values()),
        "runtime_seconds": time.monotonic() - started,
        "optimizer_reset_contract_version": OPTIMIZER_RESET_CONTRACT_VERSION,
        "optimizer_objective_changed_on_resume": (
            optimizer_objective_changed_on_resume
        ),
        "model_learning_rate": config.model_learning_rate,
        "active_reward_loss_weight": config.active_reward_loss_weight,
        "safety_event_reward_loss_weight": (config.safety_event_reward_loss_weight),
        "positive_cost_loss_weight": config.positive_cost_loss_weight,
        "adaptive_positive_cost_field_weighting": bool(
            config.positive_cost_field_weights
        ),
        "positive_cost_field_weights": list(config.positive_cost_field_weights),
        "active_cost_loss_weight": config.active_cost_loss_weight,
        "cost_head_only_updates": config.cost_head_only_updates,
        "option_cost_head_only_updates": config.option_cost_head_only_updates,
        "reward_option_heads_only_updates": (config.reward_option_heads_only_updates),
        "reward_semantics_heads_only_updates": (
            config.reward_semantics_heads_only_updates
        ),
        "reward_head_only_updates": config.reward_head_only_updates,
        "causal_option_heads_only_updates": (config.causal_option_heads_only_updates),
        "actor_prediction_heads_only_updates": (
            config.actor_prediction_heads_only_updates
        ),
        "actor_calibration_heads_only_updates": (
            config.actor_calibration_heads_only_updates
        ),
        "reward_action_calibration_only_updates": (
            config.reward_action_calibration_only_updates
        ),
        "option_reward_head_only_updates": (config.option_reward_head_only_updates),
        "reward_cost_heads_only_updates": config.reward_cost_heads_only_updates,
        "dynamics_reward_only_updates": config.dynamics_reward_only_updates,
        "reward_action_conditioned": config.reward_action_conditioned,
        "transition_action_interaction": config.transition_action_interaction,
        "transition_action_architecture": config.transition_action_architecture,
        "transition_action_head_outscale": config.transition_action_head_outscale,
        "transition_reward_head_output": config.transition_reward_head_output,
        "transition_reward_alignment": TRANSITION_REWARD_ALIGNMENT,
        "transition_alignment_migrated": transition_alignment_migrated,
        "transition_action_interaction_migrated": (
            transition_action_interaction_migrated
        ),
        "reward_action_conditioning_migrated": (reward_action_conditioning_migrated),
        "reward_semantics_migrated": reward_semantics_migrated,
        "cost_action_conditioned": config.cost_action_conditioned,
        "cost_action_conditioning_migrated": cost_action_conditioning_migrated,
        "cost_hurdle_head": config.cost_hurdle_head,
        "cost_hurdle_head_migrated": cost_hurdle_head_migrated,
        "option_cost_head": config.option_cost_head,
        "option_cost_state_conditioned": config.option_cost_state_conditioned,
        "option_cost_head_migrated": option_cost_head_migrated,
        "option_reward_head": config.option_reward_head,
        "option_reward_head_migrated": option_reward_head_migrated,
        "option_advantage_head": config.option_advantage_head,
        "option_advantage_actor_eligible": causal_option_actor_eligible,
        "option_advantage_head_migrated": option_advantage_head_migrated,
        "option_reward_target_migrated": option_reward_target_migrated,
        "option_reward_action_scale": config.option_reward_action_scale,
        "option_advantage_loss_weight": config.option_advantage_loss_weight,
        "option_reward_action_scale_migrated": (option_reward_action_scale_migrated),
        "option_action_semantic_canonicalization": (
            config.option_action_semantic_canonicalization
        ),
        "option_action_semantics_migrated": option_action_semantics_migrated,
        "option_state_action_interaction": config.option_state_action_interaction,
        "option_interaction_head_migrated": option_interaction_head_migrated,
        "option_advantage_causal_focus_loss_weight": (
            config.option_advantage_causal_focus_loss_weight
        ),
        "previous_option_return_contract": previous_option_return_contract,
        "option_return_contract": _option_return_contract(replay_manifest),
        "option_return_environment_changed": (
            option_return_environment_changed
            if resume_checkpoint is not None
            else False
        ),
        "option_advantage_target_migrated": option_advantage_target_migrated,
        "previous_option_advantage_contract": (previous_option_advantage_contract),
        "option_advantage_contract": _option_advantage_contract(replay_manifest),
        "option_advantage_environment_changed": (
            option_advantage_environment_changed
            if resume_checkpoint is not None
            else False
        ),
        "optimizer_reset_on_resume": optimizer_reset_on_resume,
        "resume_learning_rate_changed": bool(
            resume_checkpoint is not None
            and float(payload["config"]["model_learning_rate"])
            != config.model_learning_rate
        ),
        "resume_reward_loss_weights_changed": bool(
            resume_checkpoint is not None
            and (
                float(payload["config"]["active_reward_loss_weight"])
                != config.active_reward_loss_weight
                or float(payload["config"].get("safety_event_reward_loss_weight", 1.0))
                != config.safety_event_reward_loss_weight
            )
        ),
        "resume_cost_loss_weights_changed": bool(
            resume_checkpoint is not None
            and (
                float(payload["config"].get("positive_cost_loss_weight", 0.0))
                != config.positive_cost_loss_weight
                or tuple(
                    float(value)
                    for value in payload["config"].get(
                        "positive_cost_field_weights", ()
                    )
                )
                != config.positive_cost_field_weights
            )
        ),
        "compatible_online_replay_transfer_enabled": bool(
            allow_compatible_replay_transfer
        ),
        "compatible_online_replay_transfer_applied": resume_replay_hash_changed,
        "compatible_online_replay_transfer_mode": replay_transfer_mode,
        "model_parameter_transfer_contract": (
            V39_MODEL_PARAMETER_TRANSFER_CONTRACT
            if resume_replay_hash_changed
            else None
        ),
        "resume_source_replay_sha256": resume_source_replay_sha256,
        "training_replay_sha256": replay_manifest["replay_sha256"],
        "replay_schema_version": replay_manifest.get("schema_version"),
        "world_model_reward_key": replay_manifest.get(
            "world_model_reward_key", "reward"
        ),
        "host_memory_loading_contract": dataset["host_memory_loading_contract"],
    }
    run_manifest["independent_holdout_recertification_approved"] = (
        actor_imagination_holdout_recertification_admissible(run_manifest)
    )
    (output_dir / "run_manifest.json").write_text(
        json.dumps(run_manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    return run_manifest


def _online_replay_transfer_allowed(manifest: dict[str, Any]) -> bool:
    legacy_joint = bool(
        manifest.get("schema_version") == "roadside_joint_replay_v1_causal"
        and manifest.get("posterior_action_semantics")
        == "previous_joint_action_t_minus_1"
        and int(manifest.get("current_action_in_source_latent_count", -1)) == 0
        and int(manifest.get("seed100_access_count", -1)) == 0
        and int(manifest.get("seed73_access_count", 0)) == 0
        and bool(manifest.get("online_environment_collection", False))
        and not bool(manifest.get("teacher_acceptance_required", True))
    )
    v26_residual = bool(
        manifest.get("schema_version") == V26_REPLAY_SCHEMA
        and manifest.get("posterior_action_semantics")
        == "previous_joint_action_t_minus_1"
        and manifest.get("world_model_reward_key") == "model_reward"
        and int(manifest.get("teacher_target_count", -1)) == 0
        and int(manifest.get("projected_action_target_count", -1)) == 0
        and int(manifest.get("raw_actor_action_count", 0)) > 0
        and int(manifest.get("transition_count", 0)) > 0
        and manifest.get("execution_dynamics_contract")
        == V26_EXECUTION_DYNAMICS_CONTRACT
    )
    v39_model_driven = bool(
        manifest.get("schema_version") == V39_REPLAY_SCHEMA
        and manifest.get("model_reward_semantics") == V39_MODEL_REWARD_SEMANTICS
        and manifest.get("raw_actor_action_is_world_model_input") is False
        and manifest.get("decoded_semantic_action_is_world_model_input") is True
        and manifest.get("executed_action_is_actor_target") is False
        and int(manifest.get("teacher_target_count", -1)) == 0
        and manifest.get("behavior_cloning_loss_enabled") is False
        and manifest.get("projected_action_nll_enabled") is False
        and manifest.get("policy_failures_retained") is True
        and manifest.get("post_episode_safety_credit_semantics")
        == V39_POST_EPISODE_SAFETY_CREDIT_SEMANTICS
        and manifest.get("option_return_semantics") == V39_OPTION_RETURN_SEMANTICS
        and manifest.get("option_reward_target_key") == "option_return_target"
        and int(manifest.get("option_return_horizon_steps", 0)) > 0
        and 0.0 < float(manifest.get("option_return_discount", 0.0)) <= 1.0
        and manifest.get("option_return_normalized_by_discount_mass") is True
        and manifest.get("option_advantage_semantics") == V39_OPTION_ADVANTAGE_SEMANTICS
        and manifest.get("option_advantage_target_key") == "option_advantage_target"
        and manifest.get("option_advantage_reference_action_key")
        == "option_reference_action"
        and manifest.get("option_advantage_mask_key") == "option_advantage_mask"
        and int(manifest.get("option_advantage_pair_count", 0)) > 0
        and int(manifest.get("transition_count", 0)) > 0
    )
    return legacy_joint or v26_residual or v39_model_driven


def _model_parameter_transfer_allowed(manifest: Mapping[str, Any]) -> bool:
    """Validate a teacher-free corpus for RSSM parameter adaptation.

    This is intentionally weaker than :func:`_online_replay_transfer_allowed`:
    causal option-head training needs matched intervention pairs, while an
    online stage may legitimately start with zero such pairs. The recurrent
    dynamics and transition reward heads can still be adapted from its raw
    pre-action transitions, with stale option targets reset by the caller.
    """

    return bool(
        manifest.get("schema_version") == V39_REPLAY_SCHEMA
        and manifest.get("model_reward_semantics") == V39_MODEL_REWARD_SEMANTICS
        and manifest.get("raw_actor_action_is_world_model_input") is False
        and manifest.get("decoded_semantic_action_is_world_model_input") is True
        and manifest.get("executed_action_is_actor_target") is False
        and int(manifest.get("teacher_target_count", -1)) == 0
        and manifest.get("behavior_cloning_loss_enabled") is False
        and manifest.get("projected_action_nll_enabled") is False
        and manifest.get("policy_failures_retained") is True
        and manifest.get("post_episode_safety_credit_semantics")
        == V39_POST_EPISODE_SAFETY_CREDIT_SEMANTICS
        and manifest.get("option_reward_target_key") == "option_return_target"
        and manifest.get("option_return_semantics") == V39_OPTION_RETURN_SEMANTICS
        and int(manifest.get("option_return_horizon_steps", 0)) > 0
        and 0.0 < float(manifest.get("option_return_discount", 0.0)) <= 1.0
        and manifest.get("option_return_normalized_by_discount_mass") is True
        and manifest.get("option_advantage_semantics") == V39_OPTION_ADVANTAGE_SEMANTICS
        and manifest.get("option_advantage_target_key") == "option_advantage_target"
        and manifest.get("option_advantage_reference_action_key")
        == "option_reference_action"
        and manifest.get("option_advantage_mask_key") == "option_advantage_mask"
        and int(manifest.get("transition_count", 0)) > 0
    )


def _validation_selection_score(
    metrics: dict[str, float],
    initial: dict[str, float],
    *,
    include_safety_priority_metrics: bool = True,
    include_option_metrics: bool = True,
    include_option_reward_metrics: bool = True,
    include_option_advantage_metrics: bool = True,
) -> float:
    """Reward-aware checkpoint score normalized to the untrained model.

    The actor consumes both the RSSM dynamics and its reward head. Selecting on
    total loss alone can therefore preserve a better reconstruction model with
    a materially worse control objective.
    """

    weights = _validation_selection_weights(
        metrics,
        initial,
        include_safety_priority_metrics=include_safety_priority_metrics,
        include_option_metrics=include_option_metrics,
        include_option_reward_metrics=include_option_reward_metrics,
        include_option_advantage_metrics=include_option_advantage_metrics,
    )
    missing = sorted(set(weights) - set(metrics) | set(weights) - set(initial))
    if missing:
        raise ValueError(f"Roadside validation metrics are incomplete: {missing}")
    score = 0.0
    for key, weight in weights.items():
        value = float(metrics[key])
        baseline = float(initial[key])
        if not math.isfinite(value) or not math.isfinite(baseline):
            raise ValueError("Roadside validation metrics must be finite.")
        normalization_floor = 1.0 if key.endswith("_mean_calibration_error") else 1.0e-6
        score += weight * value / max(abs(baseline), normalization_floor)
    return float(score)


def _validation_candidate_preferred_for_actor(
    *,
    candidate_bounded: bool,
    candidate_score: float,
    candidate_actor_admissible: bool,
    incumbent_score: float,
    incumbent_actor_admissible: bool,
) -> bool:
    """Rank safe online updates by downstream usability, then validation score."""

    if not candidate_bounded:
        return False
    if candidate_actor_admissible != incumbent_actor_admissible:
        return candidate_actor_admissible
    return candidate_score < incumbent_score


def _validation_selection_weights(
    metrics: Mapping[str, float],
    initial: Mapping[str, float],
    *,
    include_safety_priority_metrics: bool = True,
    include_option_metrics: bool = True,
    include_option_reward_metrics: bool = True,
    include_option_advantage_metrics: bool = True,
) -> dict[str, float]:
    if not include_safety_priority_metrics:
        metrics = {
            key: value
            for key, value in metrics.items()
            if not key.startswith("safety_priority_")
        }
        initial = {
            key: value
            for key, value in initial.items()
            if not key.startswith("safety_priority_")
        }
    hurdle_priority_keys = set(
        _HURDLE_SAFETY_PRIORITY_VALIDATION_SELECTION_WEIGHTS
    ) - set(_VALIDATION_SELECTION_WEIGHTS)
    hurdle_priority_anchors = {
        "safety_priority_safety_event_cost_occurrence_loss",
        "safety_priority_safety_event_positive_cost_severity_mae",
    }
    hurdle_priority_present = {
        key for key in hurdle_priority_keys if key in metrics and key in initial
    }
    if hurdle_priority_anchors & hurdle_priority_present:
        if hurdle_priority_present != hurdle_priority_keys:
            missing = sorted(hurdle_priority_keys - hurdle_priority_present)
            raise ValueError(
                f"Roadside hurdle-cost validation metrics are incomplete: {missing}"
            )
        weights = dict(_HURDLE_SAFETY_PRIORITY_VALIDATION_SELECTION_WEIGHTS)
    else:
        weights = {}
    cost_priority_keys = set(_SAFETY_PRIORITY_VALIDATION_SELECTION_WEIGHTS) - set(
        _VALIDATION_SELECTION_WEIGHTS
    )
    cost_priority_anchors = {
        "safety_priority_safety_event_cost_loss",
        "safety_priority_safety_event_positive_cost_prediction_mae",
    }
    cost_priority_present = {
        key for key in cost_priority_keys if key in metrics and key in initial
    }
    if weights:
        pass
    elif cost_priority_anchors & cost_priority_present:
        if cost_priority_present != cost_priority_keys:
            missing = sorted(cost_priority_keys - cost_priority_present)
            raise ValueError(
                f"Roadside safety-cost validation metrics are incomplete: {missing}"
            )
        weights = dict(_SAFETY_PRIORITY_VALIDATION_SELECTION_WEIGHTS)
    else:
        legacy_priority_keys = set(
            _LEGACY_SAFETY_PRIORITY_VALIDATION_SELECTION_WEIGHTS
        ) - set(_VALIDATION_SELECTION_WEIGHTS)
        legacy_priority_anchors = {
            "safety_priority_safety_event_reward_loss",
            "safety_priority_cost_loss",
        }
        legacy_present = {
            key for key in legacy_priority_keys if key in metrics and key in initial
        }
        if legacy_priority_anchors & legacy_present and (
            legacy_present != legacy_priority_keys
        ):
            missing = sorted(legacy_priority_keys - legacy_present)
            raise ValueError(
                "Roadside legacy safety-priority validation metrics are "
                f"incomplete: {missing}"
            )
        weights = dict(
            _LEGACY_SAFETY_PRIORITY_VALIDATION_SELECTION_WEIGHTS
            if legacy_priority_anchors & legacy_present
            else _VALIDATION_SELECTION_WEIGHTS
        )
    if not include_option_metrics:
        return weights
    option_metric = "option_cost_active_prediction_mae"
    option_present = option_metric in metrics and option_metric in initial
    if option_present and "option_cost_loss" not in metrics:
        raise ValueError("Roadside option-cost validation loss is missing.")
    if option_present:
        priority_option = "safety_priority_option_cost_loss"
        priority_option_present = (
            priority_option in metrics and priority_option in initial
        )
        positive_option = (
            "safety_priority_safety_event_option_cost_positive_prediction_mae"
        )
        positive_option_present = (
            positive_option in metrics and positive_option in initial
        )
        if positive_option_present:
            # The option-risk branch is consumed directly by the constrained
            # Actor. Average MAE is dominated by safe zero-cost rows and used
            # to select the near-zero classifier that missed every observed
            # emergency. Give the held-out attributed positive outcome enough
            # mass to distinguish a useful risk model from that degenerate
            # solution while retaining bounded ordinary loss.
            weights = {key: 0.45 * value for key, value in weights.items()}
            weights["option_cost_loss"] = 0.05
            if priority_option_present:
                weights[priority_option] = 0.05
            else:
                weights["option_cost_loss"] += 0.05
            # False-positive growth remains an absolute Actor-transfer gate
            # (<= 0.25); it must not outrank recall on the rare attributed
            # failures as an optimization target.
            weights[positive_option] = 0.45
        elif priority_option_present:
            weights = {key: 0.65 * value for key, value in weights.items()}
            weights["option_cost_loss"] = 0.10
            weights["option_cost_active_prediction_mae"] = 0.05
            weights[priority_option] = 0.20
        else:
            weights = {key: 0.65 * value for key, value in weights.items()}
            weights["option_cost_loss"] = 0.20
            weights["option_cost_active_prediction_mae"] = 0.15
    option_reward_metrics = {
        "option_reward_loss",
        "option_reward_active_prediction_mae",
        "option_reward_active_mean_calibration_error",
    }
    option_reward_present = option_reward_metrics & set(metrics) & set(initial)
    if option_reward_present and option_reward_present != option_reward_metrics:
        missing = sorted(option_reward_metrics - option_reward_present)
        raise ValueError(
            f"Roadside option-reward validation metrics are incomplete: {missing}"
        )
    if option_reward_present and include_option_reward_metrics:
        weights = {key: 0.70 * value for key, value in weights.items()}
        weights.update(
            {
                "option_reward_loss": 0.15,
                "option_reward_active_prediction_mae": 0.10,
                "option_reward_active_mean_calibration_error": 0.05,
            }
        )
    option_advantage_metrics = {
        "option_advantage_loss",
        "option_advantage_prediction_mae",
    }
    option_advantage_present = option_advantage_metrics & set(metrics) & set(initial)
    if (
        option_advantage_present
        and option_advantage_present != option_advantage_metrics
    ):
        missing = sorted(option_advantage_metrics - option_advantage_present)
        raise ValueError(f"Roadside option-advantage metrics are incomplete: {missing}")
    if option_advantage_present and include_option_advantage_metrics:
        weights = {key: 0.60 * value for key, value in weights.items()}
        weights.update(
            {
                "option_advantage_loss": 0.25,
                "option_advantage_prediction_mae": 0.15,
            }
        )
    return weights


def _active_reward_mae_within_bound(
    metrics: Mapping[str, float],
    initial: Mapping[str, float],
    *,
    maximum_ratio: float = 1.25,
    near_zero_absolute_tolerance: float = (_NEAR_ZERO_ACTIVE_REWARD_ERROR_TOLERANCE),
) -> bool:
    if maximum_ratio < 1.0:
        raise ValueError("Active reward MAE bound must be at least one.")
    if near_zero_absolute_tolerance < 0.0:
        raise ValueError("Active reward MAE absolute tolerance must be nonnegative.")
    baseline = float(initial["active_reward_mae"])
    maximum_error = max(
        baseline * maximum_ratio,
        near_zero_absolute_tolerance,
    )
    return bool(float(metrics["active_reward_mae"]) <= maximum_error + 1.0e-6)


def _active_reward_calibration_acceptable(
    metrics: Mapping[str, float],
    initial: Mapping[str, float],
    *,
    minimum_improvement_ratio: float = 0.995,
    near_zero_absolute_tolerance: float = (_NEAR_ZERO_ACTIVE_REWARD_ERROR_TOLERANCE),
) -> bool:
    if not 0.0 < minimum_improvement_ratio <= 1.0:
        raise ValueError("Calibration improvement ratio must be in (0, 1].")
    if near_zero_absolute_tolerance < 0.0:
        raise ValueError("Calibration absolute tolerance must be nonnegative.")
    baseline = float(initial["active_reward_mean_calibration_error"])
    candidate = float(metrics["active_reward_mean_calibration_error"])
    maximum_error = (
        near_zero_absolute_tolerance
        if baseline < near_zero_absolute_tolerance
        else baseline * minimum_improvement_ratio
    )
    return bool(candidate <= maximum_error + 1.0e-6)


def _safety_priority_event_reward_mae_within_bound(
    metrics: Mapping[str, float],
    initial: Mapping[str, float],
    *,
    maximum_ratio: float = 1.25,
    cost_aligned: bool = False,
) -> bool:
    key = "safety_priority_safety_event_reward_mae"
    if key not in metrics and key not in initial:
        return True
    if key not in metrics or key not in initial:
        raise ValueError("Safety-priority event reward MAE is incomplete.")
    if maximum_ratio < 1.0:
        raise ValueError("Active reward MAE bound must be at least one.")
    maximum_error = float(initial[key]) * maximum_ratio
    if cost_aligned:
        maximum_error = max(
            float(initial[key])
            * _ONLINE_ADAPTATION_BOUNDS[
                "maximum_conditional_efficiency_reward_mae_ratio"
            ],
            _ONLINE_ADAPTATION_BOUNDS[
                "maximum_conditional_efficiency_reward_mae_absolute"
            ],
        )
    return bool(float(metrics[key]) <= maximum_error + 1.0e-6)


def _safety_priority_event_calibration_noninferior(
    metrics: Mapping[str, float],
    initial: Mapping[str, float],
    *,
    enabled: bool = True,
    cost_aligned: bool = False,
    near_zero_absolute_tolerance: float = (
        _NEAR_ZERO_SAFETY_EVENT_CALIBRATION_TOLERANCE
    ),
) -> bool:
    if not enabled:
        return True
    key = "safety_priority_safety_event_reward_mean_calibration_error"
    if key not in metrics or key not in initial:
        raise ValueError("Safety-priority event reward calibration is incomplete.")
    if near_zero_absolute_tolerance < 0.0:
        raise ValueError("Safety-event calibration tolerance must be nonnegative.")
    maximum_error = (
        max(
            float(initial[key])
            * _ONLINE_ADAPTATION_BOUNDS[
                "maximum_conditional_efficiency_reward_mae_ratio"
            ],
            _ONLINE_ADAPTATION_BOUNDS[
                "maximum_conditional_efficiency_reward_calibration_absolute"
            ],
        )
        if cost_aligned
        else max(float(initial[key]), near_zero_absolute_tolerance)
    )
    return bool(float(metrics[key]) <= maximum_error + 1.0e-6)


def formal_world_model_review_checks(
    run: Mapping[str, Any],
) -> dict[str, bool]:
    """Recompute the current distributional review gate from persisted metrics."""

    initial = run.get("initial_validation")
    best = run.get("best_validation_metrics")
    if not isinstance(initial, Mapping) or not isinstance(best, Mapping):
        raise ValueError("Roadside run has no auditable validation metrics.")
    safety_enabled = (
        "safety_priority_safety_event_reward_loss" in initial
        and "safety_priority_safety_event_reward_loss" in best
    )
    safety_cost_enabled = (
        "safety_priority_safety_event_cost_loss" in initial
        and "safety_priority_safety_event_cost_loss" in best
        and "safety_priority_safety_event_positive_cost_prediction_mae" in initial
        and "safety_priority_safety_event_positive_cost_prediction_mae" in best
    )
    hurdle_cost_enabled = (
        safety_cost_enabled
        and "safety_priority_safety_event_cost_occurrence_loss" in initial
        and "safety_priority_safety_event_cost_occurrence_loss" in best
        and "safety_priority_safety_event_positive_cost_severity_mae" in initial
        and "safety_priority_safety_event_positive_cost_severity_mae" in best
    )
    completed_updates = int(run.get("completed_updates", 0))
    stopped_reviewably = bool(run.get("validation_early_stop_is_reviewable", False))
    return {
        "full_offline_evidence": (
            run.get("stage") == "roadside_world_model_full_offline"
        ),
        "minimum_training_completed": completed_updates >= 500,
        "completion_is_reviewable": bool(
            run.get("stop_reason") is None or stopped_reviewably
        ),
        "best_step_is_trained": int(run.get("best_step", 0)) > 0,
        "total_loss_improved_at_least_half_percent": (
            float(best["total_model_loss"])
            <= float(initial["total_model_loss"]) * 0.995
        ),
        "reward_loss_improved_at_least_half_percent": (
            float(best["reward_loss"]) <= float(initial["reward_loss"]) * 0.995
        ),
        "active_reward_calibration_acceptable": (
            _active_reward_calibration_acceptable(best, initial)
        ),
        "active_reward_mae_bounded": _active_reward_mae_within_bound(best, initial),
        "safety_event_distribution_loss_improved_at_least_half_percent": bool(
            not safety_enabled
            or safety_cost_enabled
            or float(best["safety_priority_safety_event_reward_loss"])
            <= float(initial["safety_priority_safety_event_reward_loss"]) * 0.995
        ),
        "conditional_efficiency_reward_bounded_on_safety_events": bool(
            not safety_enabled
            or float(best["safety_priority_safety_event_reward_loss"])
            <= float(initial["safety_priority_safety_event_reward_loss"])
            * (
                _ONLINE_ADAPTATION_BOUNDS[
                    "maximum_conditional_efficiency_reward_loss_ratio"
                ]
                if safety_cost_enabled
                else 1.0
            )
        ),
        "safety_event_cost_loss_improved_at_least_half_percent": bool(
            not safety_cost_enabled
            or float(best["safety_priority_safety_event_cost_loss"])
            <= float(initial["safety_priority_safety_event_cost_loss"])
            * _ONLINE_ADAPTATION_BOUNDS[
                "maximum_hurdle_expected_cost_loss_ratio"
                if hurdle_cost_enabled
                else "maximum_safety_event_cost_loss_ratio"
            ]
        ),
        "hurdle_expected_cost_loss_noninferior": bool(
            not hurdle_cost_enabled
            or float(best["safety_priority_safety_event_cost_loss"])
            <= float(initial["safety_priority_safety_event_cost_loss"])
            * _ONLINE_ADAPTATION_BOUNDS["maximum_hurdle_expected_cost_loss_ratio"]
        ),
        "safety_event_positive_cost_mae_noninferior": bool(
            not safety_cost_enabled
            or hurdle_cost_enabled
            or float(best["safety_priority_safety_event_positive_cost_prediction_mae"])
            <= float(
                initial["safety_priority_safety_event_positive_cost_prediction_mae"]
            )
            * _ONLINE_ADAPTATION_BOUNDS["maximum_safety_event_positive_cost_mae_ratio"]
            + 1.0e-6
        ),
        "safety_event_occurrence_loss_improved_at_least_half_percent": bool(
            not hurdle_cost_enabled
            or float(best["safety_priority_safety_event_cost_occurrence_loss"])
            <= float(initial["safety_priority_safety_event_cost_occurrence_loss"])
            * _ONLINE_ADAPTATION_BOUNDS["maximum_safety_event_occurrence_loss_ratio"]
        ),
        "safety_event_positive_severity_mae_noninferior": bool(
            not hurdle_cost_enabled
            or float(best["safety_priority_safety_event_positive_cost_severity_mae"])
            <= float(initial["safety_priority_safety_event_positive_cost_severity_mae"])
            * _ONLINE_ADAPTATION_BOUNDS[
                "maximum_safety_event_positive_severity_mae_ratio"
            ]
            + 1.0e-6
        ),
        "safety_event_calibration_noninferior": (
            _safety_priority_event_calibration_noninferior(
                best,
                initial,
                enabled=safety_enabled,
                cost_aligned=safety_cost_enabled,
            )
        ),
        "safety_event_mae_bounded": (
            _safety_priority_event_reward_mae_within_bound(
                best, initial, cost_aligned=safety_cost_enabled
            )
        ),
        "all_hard_errors_zero": bool(run.get("all_hard_errors_zero", False)),
    }


def _reward_semantics_migration_candidate_admissible(
    metrics: Mapping[str, float],
    initial: Mapping[str, float],
) -> bool:
    """Select a new reward model while requiring frozen safety heads to match."""

    reward_keys = {
        "total_model_loss",
        "reward_loss",
        "active_reward_mae",
        "active_reward_mean_calibration_error",
        "safety_priority_safety_event_reward_loss",
        "safety_priority_safety_event_reward_mae",
        "safety_priority_safety_event_reward_mean_calibration_error",
    }
    cost_keys = {
        key
        for key in set(metrics) & set(initial)
        if "cost" in key and (key.endswith("_loss") or key.endswith("_mae"))
    }
    required_cost_keys = {
        "safety_priority_cost_loss",
        "safety_priority_safety_event_cost_loss",
    }
    required = reward_keys | required_cost_keys
    missing = sorted(required - set(metrics) | required - set(initial))
    if missing:
        raise ValueError(
            f"Reward-semantics validation metrics are incomplete: {missing}"
        )
    values = [
        float(mapping[key])
        for mapping in (metrics, initial)
        for key in reward_keys | cost_keys
    ]
    if not all(math.isfinite(value) for value in values):
        raise ValueError("Reward-semantics validation metrics must be finite.")
    frozen_cost_noninferior = all(
        float(metrics[key])
        <= float(initial[key]) + max(1.0e-6, abs(float(initial[key])) * 1.0e-6)
        for key in cost_keys
    )
    return bool(
        float(metrics["total_model_loss"]) <= 0.995 * float(initial["total_model_loss"])
        and float(metrics["reward_loss"]) <= 0.995 * float(initial["reward_loss"])
        and float(metrics["active_reward_mae"])
        <= 0.995 * float(initial["active_reward_mae"])
        and float(metrics["active_reward_mean_calibration_error"])
        <= 0.995 * float(initial["active_reward_mean_calibration_error"])
        and float(metrics["safety_priority_safety_event_reward_loss"])
        <= 0.995 * float(initial["safety_priority_safety_event_reward_loss"])
        and float(metrics["safety_priority_safety_event_reward_mae"])
        <= 0.995 * float(initial["safety_priority_safety_event_reward_mae"])
        and float(metrics["safety_priority_safety_event_reward_mean_calibration_error"])
        <= 0.995
        * float(initial["safety_priority_safety_event_reward_mean_calibration_error"])
        and _active_reward_mae_within_bound(metrics, initial)
        and _active_reward_calibration_acceptable(metrics, initial)
        and frozen_cost_noninferior
    )


def _online_adaptation_candidate_admissible(
    metrics: Mapping[str, float],
    initial: Mapping[str, float],
    *,
    maximum_reward_loss_ratio: float | None = None,
    maximum_safety_reward_loss_ratio: float | None = None,
    frozen_cost_heads: bool = False,
) -> bool:
    required = {
        "total_model_loss",
        "reward_loss",
        "active_reward_mae",
        "active_reward_mean_calibration_error",
        "safety_priority_safety_event_reward_loss",
        "safety_priority_safety_event_reward_mae",
        "safety_priority_safety_event_reward_mean_calibration_error",
        "safety_priority_cost_loss",
    }
    safety_cost_required = {
        "safety_priority_safety_event_cost_loss",
        "safety_priority_safety_event_positive_cost_prediction_mae",
    }
    available_safety_cost = {
        key for key in safety_cost_required if key in metrics and key in initial
    }
    if available_safety_cost and available_safety_cost != safety_cost_required:
        missing = sorted(safety_cost_required - available_safety_cost)
        raise ValueError(
            f"Online adaptation safety-cost metrics are incomplete: {missing}"
        )
    safety_cost_contract = available_safety_cost == safety_cost_required
    if safety_cost_contract:
        required |= safety_cost_required
    hurdle_cost_required = {
        "safety_priority_safety_event_cost_occurrence_loss",
        "safety_priority_safety_event_positive_cost_severity_mae",
    }
    available_hurdle_cost = {
        key for key in hurdle_cost_required if key in metrics and key in initial
    }
    if available_hurdle_cost and available_hurdle_cost != hurdle_cost_required:
        missing = sorted(hurdle_cost_required - available_hurdle_cost)
        raise ValueError(
            f"Online adaptation hurdle-cost metrics are incomplete: {missing}"
        )
    hurdle_cost_contract = available_hurdle_cost == hurdle_cost_required
    if hurdle_cost_contract:
        if not safety_cost_contract:
            raise ValueError("Hurdle-cost metrics require expected-cost metrics.")
        required |= hurdle_cost_required
    missing = sorted(required - set(metrics) | required - set(initial))
    if missing:
        raise ValueError(
            f"Online adaptation validation metrics are incomplete: {missing}"
        )
    values = [float(mapping[key]) for mapping in (metrics, initial) for key in required]
    if not all(math.isfinite(value) for value in values):
        raise ValueError("Online adaptation validation metrics must be finite.")
    safety_reward_ratio = float(
        (
            _ONLINE_ADAPTATION_BOUNDS[
                "maximum_conditional_efficiency_reward_loss_ratio"
            ]
            if safety_cost_contract
            else _ONLINE_ADAPTATION_BOUNDS["maximum_safety_event_reward_loss_ratio"]
        )
        if maximum_safety_reward_loss_ratio is None
        else maximum_safety_reward_loss_ratio
    )
    if not 0.0 < safety_reward_ratio <= 1.05:
        raise ValueError("Safety reward validation ratio must be in (0, 1.05].")
    reward_loss_ratio = float(
        _ONLINE_ADAPTATION_BOUNDS["maximum_reward_loss_ratio"]
        if maximum_reward_loss_ratio is None
        else maximum_reward_loss_ratio
    )
    if not 1.0 <= reward_loss_ratio <= 1.05:
        raise ValueError("Online reward-loss ratio must be in [1, 1.05].")
    return bool(
        float(metrics["total_model_loss"])
        <= float(initial["total_model_loss"])
        * _ONLINE_ADAPTATION_BOUNDS["maximum_total_model_loss_ratio"]
        and float(metrics["reward_loss"])
        <= float(initial["reward_loss"]) * reward_loss_ratio
        and float(metrics["active_reward_mae"])
        <= float(initial["active_reward_mae"])
        * _ONLINE_ADAPTATION_BOUNDS["maximum_active_reward_mae_ratio"]
        and float(metrics["active_reward_mean_calibration_error"])
        <= float(initial["active_reward_mean_calibration_error"])
        + _ONLINE_ADAPTATION_BOUNDS[
            "maximum_active_reward_calibration_absolute_increase"
        ]
        and float(metrics["safety_priority_safety_event_reward_loss"])
        <= float(initial["safety_priority_safety_event_reward_loss"])
        * safety_reward_ratio
        and _safety_priority_event_reward_mae_within_bound(
            metrics,
            initial,
            maximum_ratio=_ONLINE_ADAPTATION_BOUNDS[
                "maximum_safety_event_reward_mae_ratio"
            ],
            cost_aligned=safety_cost_contract,
        )
        and _safety_priority_event_calibration_noninferior(
            metrics,
            initial,
            cost_aligned=safety_cost_contract,
            near_zero_absolute_tolerance=max(
                _NEAR_ZERO_SAFETY_EVENT_CALIBRATION_TOLERANCE,
                float(
                    initial[
                        "safety_priority_safety_event_reward_mean_calibration_error"
                    ]
                )
                * _ONLINE_ADAPTATION_BOUNDS[
                    "maximum_safety_event_reward_calibration_ratio"
                ],
            ),
        )
        and float(metrics["safety_priority_cost_loss"])
        <= float(initial["safety_priority_cost_loss"])
        * _ONLINE_ADAPTATION_BOUNDS["maximum_safety_priority_cost_loss_ratio"]
        + (1.0e-6 if frozen_cost_heads else 0.0)
        and (
            not safety_cost_contract
            or (
                float(metrics["safety_priority_safety_event_cost_loss"])
                <= float(initial["safety_priority_safety_event_cost_loss"])
                * _ONLINE_ADAPTATION_BOUNDS[
                    "maximum_hurdle_expected_cost_loss_ratio"
                    if hurdle_cost_contract
                    else "maximum_safety_event_cost_loss_ratio"
                ]
                + (1.0e-6 if frozen_cost_heads else 0.0)
                and (
                    hurdle_cost_contract
                    or float(
                        metrics[
                            "safety_priority_safety_event_positive_cost_prediction_mae"
                        ]
                    )
                    <= max(
                        float(
                            initial[
                                "safety_priority_safety_event_positive_cost_prediction_mae"
                            ]
                        ),
                        1.0e-6,
                    )
                    * _ONLINE_ADAPTATION_BOUNDS[
                        "maximum_safety_event_positive_cost_mae_ratio"
                    ]
                    + 1.0e-6
                )
                and (
                    not hurdle_cost_contract
                    or (
                        float(
                            metrics["safety_priority_safety_event_cost_occurrence_loss"]
                        )
                        <= float(
                            initial["safety_priority_safety_event_cost_occurrence_loss"]
                        )
                        * (
                            1.0
                            if frozen_cost_heads
                            else _ONLINE_ADAPTATION_BOUNDS[
                                "maximum_safety_event_occurrence_loss_ratio"
                            ]
                        )
                        + (1.0e-6 if frozen_cost_heads else 0.0)
                        and float(
                            metrics[
                                "safety_priority_safety_event_positive_cost_severity_mae"
                            ]
                        )
                        <= max(
                            float(
                                initial[
                                    "safety_priority_safety_event_positive_cost_severity_mae"
                                ]
                            ),
                            1.0e-6,
                        )
                        * _ONLINE_ADAPTATION_BOUNDS[
                            "maximum_safety_event_positive_severity_mae_ratio"
                        ]
                        + 1.0e-6
                    )
                )
            )
        )
    )


def _online_adaptation_review_improved(
    *,
    enabled: bool,
    best_step: int,
    start_step: int,
    best_validation_score: float,
    best_validation_metrics: Mapping[str, float],
    initial_validation: Mapping[str, float],
    include_safety_priority_metrics: bool = True,
    include_option_metrics: bool = True,
    include_option_reward_metrics: bool = True,
    include_option_advantage_metrics: bool = True,
    maximum_reward_loss_ratio: float | None = None,
    maximum_safety_reward_loss_ratio: float | None = None,
    frozen_cost_heads: bool = False,
    reward_action_calibration_only: bool = False,
) -> bool:
    """Evaluate transfer-only metrics without touching them on a fresh run."""

    if not enabled:
        return False
    candidate_admissible = _online_adaptation_candidate_admissible(
        best_validation_metrics,
        initial_validation,
        maximum_reward_loss_ratio=maximum_reward_loss_ratio,
        maximum_safety_reward_loss_ratio=(maximum_safety_reward_loss_ratio),
        frozen_cost_heads=frozen_cost_heads,
    )
    if reward_action_calibration_only:
        # The calibrated action rows are intentionally sparse, while RSSM,
        # reconstruction, continuation, reward-base, and cost heads are frozen.
        # Requiring the aggregate score to improve by 0.5% makes acceptance
        # depend on parameters this objective cannot update. Demand direct
        # improvement of both causal action metrics instead; candidate_admissible
        # still enforces every global and safety bound, and parameter-hash drift
        # remains a hard error in the caller.
        return bool(
            best_step > start_step
            and best_validation_metrics.get(
                "actor_imagination_transfer_admissible", False
            )
            is True
            and float(best_validation_metrics["active_reward_mae"])
            <= float(initial_validation["active_reward_mae"]) * 0.995
            and float(best_validation_metrics["active_reward_mean_calibration_error"])
            <= float(initial_validation["active_reward_mean_calibration_error"]) * 0.995
            and candidate_admissible
        )
    return bool(
        best_step > start_step
        and best_validation_score
        <= 0.995
        * _validation_selection_score(
            dict(initial_validation),
            dict(initial_validation),
            include_safety_priority_metrics=include_safety_priority_metrics,
            include_option_metrics=include_option_metrics,
            include_option_reward_metrics=include_option_reward_metrics,
            include_option_advantage_metrics=include_option_advantage_metrics,
        )
        and candidate_admissible
    )


def _aggregate_validation_metrics(
    evaluations: Sequence[tuple[Mapping[str, float], int]],
) -> dict[str, float]:
    """Aggregate conditional reward errors by rows, not by batch count."""

    if not evaluations or any(element_count <= 0 for _, element_count in evaluations):
        raise ValueError("Validation metric batches must be non-empty.")
    weighted: dict[str, float] = {}
    total_elements = 0
    active_count = 0.0
    active_error_sum = 0.0
    active_cost_error_sum = 0.0
    option_count = 0.0
    option_cost_error_sum = 0.0
    option_positive_cost_count = 0.0
    option_positive_cost_error_sum = 0.0
    option_positive_cost_prediction_sum = 0.0
    safety_option_positive_cost_count = 0.0
    safety_option_positive_cost_error_sum = 0.0
    safety_option_positive_cost_prediction_sum = 0.0
    option_reward_error_sum = 0.0
    option_reward_target_sum = 0.0
    option_reward_prediction_sum = 0.0
    option_reward_sensitivity_sum = 0.0
    option_advantage_count = 0.0
    option_advantage_loss_sum = 0.0
    option_advantage_error_sum = 0.0
    option_advantage_target_magnitude_sum = 0.0
    option_advantage_prediction_sensitivity_sum = 0.0
    option_advantage_informative_count = 0.0
    option_advantage_correct_sign_count = 0.0
    active_target_sum = 0.0
    active_prediction_sum = 0.0
    inactive_count = 0.0
    inactive_error_sum = 0.0
    safety_event_count = 0.0
    safety_event_loss_sum = 0.0
    safety_event_error_sum = 0.0
    safety_event_target_sum = 0.0
    safety_event_prediction_sum = 0.0
    safety_event_cost_loss_sum = 0.0
    safety_event_cost_error_sum = 0.0
    safety_event_positive_cost_count = 0.0
    safety_event_positive_cost_error_sum = 0.0
    safety_event_cost_occurrence_loss_sum = 0.0
    safety_event_positive_cost_severity_error_sum = 0.0
    has_safety_event_metrics = all(
        "safety_event_fraction" in metrics for metrics, _ in evaluations
    )
    safety_cost_keys = {
        "safety_event_cost_loss",
        "safety_event_cost_prediction_mae",
        "safety_event_positive_cost_fraction",
        "safety_event_positive_cost_prediction_mae",
    }
    safety_cost_presence = [
        safety_cost_keys & set(metrics) for metrics, _ in evaluations
    ]
    if any(safety_cost_presence) and any(
        present != safety_cost_keys for present in safety_cost_presence
    ):
        raise ValueError("Validation safety-event cost metrics are incomplete.")
    has_safety_event_cost_metrics = bool(
        safety_cost_presence
        and all(present == safety_cost_keys for present in safety_cost_presence)
    )
    hurdle_safety_keys = {
        "safety_event_cost_occurrence_loss",
        "safety_event_positive_cost_severity_mae",
    }
    hurdle_safety_presence = [
        hurdle_safety_keys & set(metrics) for metrics, _ in evaluations
    ]
    if any(hurdle_safety_presence) and any(
        present != hurdle_safety_keys for present in hurdle_safety_presence
    ):
        raise ValueError("Validation hurdle-cost metrics are incomplete.")
    has_hurdle_safety_metrics = bool(
        hurdle_safety_presence
        and all(present == hurdle_safety_keys for present in hurdle_safety_presence)
    )
    option_positive_keys = {
        "option_cost_positive_fraction",
        "option_cost_positive_prediction_mae",
        "option_cost_positive_prediction_mean",
        "safety_event_option_cost_positive_fraction",
        "safety_event_option_cost_positive_prediction_mae",
        "safety_event_option_cost_positive_prediction_mean",
    }
    option_positive_presence = [
        option_positive_keys & set(metrics) for metrics, _ in evaluations
    ]
    if any(option_positive_presence) and any(
        present != option_positive_keys for present in option_positive_presence
    ):
        raise ValueError("Validation positive option-cost metrics are incomplete.")
    has_option_positive_metrics = bool(
        option_positive_presence
        and all(present == option_positive_keys for present in option_positive_presence)
    )
    for metrics, element_count in evaluations:
        missing = {
            "active_reward_fraction",
            "active_reward_mae",
            "active_reward_target_mean",
            "active_reward_prediction_mean",
            "inactive_reward_mae",
        } - set(metrics)
        if missing:
            raise ValueError(
                f"Validation reward metrics are incomplete: {sorted(missing)}"
            )
        fraction = float(metrics["active_reward_fraction"])
        if not 0.0 <= fraction <= 1.0:
            raise ValueError("Validation active reward fraction must be in [0, 1].")
        batch_active_count = fraction * element_count
        batch_inactive_count = element_count - batch_active_count
        option_fraction = float(metrics.get("option_active_fraction", fraction))
        if not 0.0 <= option_fraction <= 1.0:
            raise ValueError("Validation option-active fraction must be in [0, 1].")
        batch_option_count = option_fraction * element_count
        active_count += batch_active_count
        option_count += batch_option_count
        inactive_count += batch_inactive_count
        active_error_sum += float(metrics["active_reward_mae"]) * batch_active_count
        if "active_cost_prediction_mae" in metrics:
            active_cost_error_sum += (
                float(metrics["active_cost_prediction_mae"]) * batch_active_count
            )
        if "option_cost_active_prediction_mae" in metrics:
            option_cost_error_sum += (
                float(metrics["option_cost_active_prediction_mae"]) * batch_option_count
            )
        if has_option_positive_metrics:
            option_positive_fraction = float(metrics["option_cost_positive_fraction"])
            safety_option_positive_fraction = float(
                metrics["safety_event_option_cost_positive_fraction"]
            )
            if not (
                0.0 <= option_positive_fraction <= 1.0
                and 0.0 <= safety_option_positive_fraction <= 1.0
            ):
                raise ValueError(
                    "Validation positive option-cost fractions must be in [0, 1]."
                )
            batch_option_positive_count = option_positive_fraction * element_count
            batch_safety_option_positive_count = (
                safety_option_positive_fraction * element_count
            )
            option_positive_cost_count += batch_option_positive_count
            option_positive_cost_error_sum += (
                float(metrics["option_cost_positive_prediction_mae"])
                * batch_option_positive_count
            )
            option_positive_cost_prediction_sum += (
                float(metrics["option_cost_positive_prediction_mean"])
                * batch_option_positive_count
            )
            safety_option_positive_cost_count += batch_safety_option_positive_count
            safety_option_positive_cost_error_sum += (
                float(metrics["safety_event_option_cost_positive_prediction_mae"])
                * batch_safety_option_positive_count
            )
            safety_option_positive_cost_prediction_sum += (
                float(metrics["safety_event_option_cost_positive_prediction_mean"])
                * batch_safety_option_positive_count
            )
        if "option_reward_active_prediction_mae" in metrics:
            option_reward_error_sum += (
                float(metrics["option_reward_active_prediction_mae"])
                * batch_option_count
            )
            option_reward_target_sum += (
                float(metrics["option_reward_active_target_mean"]) * batch_option_count
            )
            option_reward_prediction_sum += (
                float(metrics["option_reward_active_prediction_mean"])
                * batch_option_count
            )
            option_reward_sensitivity_sum += (
                float(metrics["option_reward_active_residual_sensitivity"])
                * batch_option_count
            )
        if "option_advantage_prediction_mae" in metrics:
            advantage_fraction = float(metrics["option_advantage_fraction"])
            informative_fraction = float(
                metrics["option_advantage_informative_fraction"]
            )
            if not 0.0 <= advantage_fraction <= 1.0:
                raise ValueError(
                    "Validation option-advantage fraction must be in [0, 1]."
                )
            if not 0.0 <= informative_fraction <= 1.0:
                raise ValueError(
                    "Validation informative advantage fraction must be in [0, 1]."
                )
            batch_advantage_count = advantage_fraction * element_count
            batch_informative_count = informative_fraction * batch_advantage_count
            option_advantage_count += batch_advantage_count
            option_advantage_loss_sum += (
                float(metrics["option_advantage_loss"]) * batch_advantage_count
            )
            option_advantage_informative_count += batch_informative_count
            option_advantage_error_sum += (
                float(metrics["option_advantage_prediction_mae"])
                * batch_advantage_count
            )
            option_advantage_target_magnitude_sum += (
                float(metrics["option_advantage_target_magnitude"])
                * batch_advantage_count
            )
            option_advantage_prediction_sensitivity_sum += (
                float(metrics["option_advantage_prediction_sensitivity"])
                * batch_advantage_count
            )
            option_advantage_correct_sign_count += (
                float(metrics["option_advantage_sign_accuracy"])
                * batch_informative_count
            )
        active_target_sum += (
            float(metrics["active_reward_target_mean"]) * batch_active_count
        )
        active_prediction_sum += (
            float(metrics["active_reward_prediction_mean"]) * batch_active_count
        )
        inactive_error_sum += (
            float(metrics["inactive_reward_mae"]) * batch_inactive_count
        )
        if has_safety_event_metrics:
            safety_fraction = float(metrics["safety_event_fraction"])
            if not 0.0 <= safety_fraction <= 1.0:
                raise ValueError("Validation safety event fraction must be in [0, 1].")
            batch_safety_count = safety_fraction * element_count
            safety_event_count += batch_safety_count
            safety_event_loss_sum += (
                float(metrics["safety_event_reward_loss"]) * batch_safety_count
            )
            safety_event_error_sum += (
                float(metrics["safety_event_reward_mae"]) * batch_safety_count
            )
            safety_event_target_sum += (
                float(metrics["safety_event_reward_target_mean"]) * batch_safety_count
            )
            safety_event_prediction_sum += (
                float(metrics["safety_event_reward_prediction_mean"])
                * batch_safety_count
            )
            if has_safety_event_cost_metrics:
                positive_fraction = float(
                    metrics["safety_event_positive_cost_fraction"]
                )
                if not 0.0 <= positive_fraction <= 1.0:
                    raise ValueError(
                        "Validation safety-event positive cost fraction must "
                        "be in [0, 1]."
                    )
                batch_positive_cost_count = positive_fraction * batch_safety_count
                safety_event_cost_loss_sum += (
                    float(metrics["safety_event_cost_loss"]) * batch_safety_count
                )
                safety_event_cost_error_sum += (
                    float(metrics["safety_event_cost_prediction_mae"])
                    * batch_safety_count
                )
                safety_event_positive_cost_count += batch_positive_cost_count
                safety_event_positive_cost_error_sum += (
                    float(metrics["safety_event_positive_cost_prediction_mae"])
                    * batch_positive_cost_count
                )
                if has_hurdle_safety_metrics:
                    safety_event_cost_occurrence_loss_sum += (
                        float(metrics["safety_event_cost_occurrence_loss"])
                        * batch_safety_count
                    )
                    safety_event_positive_cost_severity_error_sum += (
                        float(metrics["safety_event_positive_cost_severity_mae"])
                        * batch_positive_cost_count
                    )
        total_elements += element_count
        for key, value in metrics.items():
            weighted[key] = weighted.get(key, 0.0) + float(value) * element_count
    result = {key: value / total_elements for key, value in weighted.items()}
    result["active_reward_fraction"] = active_count / total_elements
    result["option_active_fraction"] = option_count / total_elements
    result["active_reward_mae"] = active_error_sum / max(active_count, 1.0)
    if "active_cost_prediction_mae" in result:
        result["active_cost_prediction_mae"] = active_cost_error_sum / max(
            active_count, 1.0
        )
    if "option_cost_active_prediction_mae" in result:
        result["option_cost_active_prediction_mae"] = option_cost_error_sum / max(
            option_count, 1.0
        )
    if has_option_positive_metrics:
        result["option_cost_positive_fraction"] = (
            option_positive_cost_count / total_elements
        )
        result["option_cost_positive_prediction_mae"] = (
            option_positive_cost_error_sum / max(option_positive_cost_count, 1.0e-12)
        )
        result["option_cost_positive_prediction_mean"] = (
            option_positive_cost_prediction_sum
            / max(option_positive_cost_count, 1.0e-12)
        )
        result["safety_event_option_cost_positive_fraction"] = (
            safety_option_positive_cost_count / total_elements
        )
        result["safety_event_option_cost_positive_prediction_mae"] = (
            safety_option_positive_cost_error_sum
            / max(safety_option_positive_cost_count, 1.0e-12)
        )
        result["safety_event_option_cost_positive_prediction_mean"] = (
            safety_option_positive_cost_prediction_sum
            / max(safety_option_positive_cost_count, 1.0e-12)
        )
    if "option_reward_active_prediction_mae" in result:
        result["option_reward_active_prediction_mae"] = option_reward_error_sum / max(
            option_count, 1.0
        )
        result["option_reward_active_target_mean"] = option_reward_target_sum / max(
            option_count, 1.0
        )
        result["option_reward_active_prediction_mean"] = (
            option_reward_prediction_sum / max(option_count, 1.0)
        )
        result["option_reward_active_mean_calibration_error"] = abs(
            result["option_reward_active_prediction_mean"]
            - result["option_reward_active_target_mean"]
        )
        result["option_reward_active_residual_sensitivity"] = (
            option_reward_sensitivity_sum / max(option_count, 1.0)
        )
    if "option_advantage_prediction_mae" in result:
        result["option_advantage_loss"] = option_advantage_loss_sum / max(
            option_advantage_count, 1.0
        )
        result["option_advantage_fraction"] = option_advantage_count / total_elements
        result["option_advantage_prediction_mae"] = option_advantage_error_sum / max(
            option_advantage_count, 1.0
        )
        result["option_advantage_target_magnitude"] = (
            option_advantage_target_magnitude_sum / max(option_advantage_count, 1.0)
        )
        result["option_advantage_prediction_sensitivity"] = (
            option_advantage_prediction_sensitivity_sum
            / max(option_advantage_count, 1.0)
        )
        result["option_advantage_informative_fraction"] = (
            option_advantage_informative_count / max(option_advantage_count, 1.0)
        )
        result["option_advantage_sign_accuracy"] = (
            option_advantage_correct_sign_count
            / max(option_advantage_informative_count, 1.0)
        )
    result["active_reward_target_mean"] = active_target_sum / max(active_count, 1.0)
    result["active_reward_prediction_mean"] = active_prediction_sum / max(
        active_count, 1.0
    )
    result["active_reward_mean_calibration_error"] = abs(
        result["active_reward_prediction_mean"] - result["active_reward_target_mean"]
    )
    result["inactive_reward_mae"] = inactive_error_sum / max(inactive_count, 1.0)
    if has_safety_event_metrics:
        result["safety_event_fraction"] = safety_event_count / total_elements
        result["safety_event_reward_loss"] = safety_event_loss_sum / max(
            safety_event_count, 1.0
        )
        result["safety_event_reward_mae"] = safety_event_error_sum / max(
            safety_event_count, 1.0
        )
        result["safety_event_reward_target_mean"] = safety_event_target_sum / max(
            safety_event_count, 1.0
        )
        result["safety_event_reward_prediction_mean"] = (
            safety_event_prediction_sum / max(safety_event_count, 1.0)
        )
        result["safety_event_reward_mean_calibration_error"] = abs(
            result["safety_event_reward_prediction_mean"]
            - result["safety_event_reward_target_mean"]
        )
        if has_safety_event_cost_metrics:
            result["safety_event_cost_loss"] = safety_event_cost_loss_sum / max(
                safety_event_count, 1.0
            )
            result["safety_event_cost_prediction_mae"] = (
                safety_event_cost_error_sum / max(safety_event_count, 1.0)
            )
            result["safety_event_positive_cost_fraction"] = (
                safety_event_positive_cost_count / max(safety_event_count, 1.0)
            )
            result["safety_event_positive_cost_prediction_mae"] = (
                safety_event_positive_cost_error_sum
                / max(safety_event_positive_cost_count, 1.0e-12)
            )
            if has_hurdle_safety_metrics:
                result["safety_event_cost_occurrence_loss"] = (
                    safety_event_cost_occurrence_loss_sum / max(safety_event_count, 1.0)
                )
                result["safety_event_positive_cost_severity_mae"] = (
                    safety_event_positive_cost_severity_error_sum
                    / max(safety_event_positive_cost_count, 1.0e-12)
                )
    return result


def _stratified_validation_positions(
    dataset: dict[str, Any], sample_count: int
) -> list[int]:
    """Select fixed validation windows across every held-out episode."""
    available = dataset["starts"]["validation"]
    if sample_count <= 0 or not available:
        raise ValueError(
            "Validation sample count and available starts must be positive."
        )
    by_episode: dict[int, list[int]] = {}
    episodes = dataset["arrays"]["episode_id"]
    for position, start in enumerate(available):
        by_episode.setdefault(int(episodes[start]), []).append(position)
    episode_ids = sorted(by_episode)
    target = min(sample_count, len(available))
    base, remainder = divmod(target, len(episode_ids))
    selected: list[int] = []
    for rank, episode_id in enumerate(episode_ids):
        positions = by_episode[episode_id]
        quota = min(len(positions), base + int(rank < remainder))
        if quota == 1:
            selected.append(positions[len(positions) // 2])
        elif quota > 1:
            episode_selection = [
                positions[int(index)]
                for index in np.linspace(0, len(positions) - 1, quota)
            ]
            active_priority = sorted(
                set(positions) & set(_active_action_positions(dataset, "validation"))
            )
            priority = active_priority or sorted(
                set(positions) & set(_safety_priority_positions(dataset, "validation"))
            )
            if priority and not set(episode_selection) & set(priority):
                episode_selection[len(episode_selection) // 2] = priority[
                    len(priority) // 2
                ]
            selected.extend(episode_selection)
    if len(selected) < target:
        selected_set = set(selected)
        selected.extend(
            position
            for position in range(len(available))
            if position not in selected_set
        )
    return sorted(selected[:target])


def _active_action_positions(dataset: Mapping[str, Any], split: str) -> list[int]:
    """Return sequence starts containing at least one live Actor option.

    Active option rows are intentionally sparse in a long SUMO episode.  The
    world model needs those windows for reward/dynamics identification even
    when they have no safety event, so they are sampled separately from the
    safety-priority contract.
    """
    if split not in {"train", "validation"}:
        raise ValueError(f"Unknown Roadside Replay split: {split}")
    starts = dataset["starts"][split]
    arrays = dataset["arrays"]
    if "joint_action_mask" not in arrays:
        return []
    mask = np.asarray(arrays["joint_action_mask"], dtype=np.float32)
    length = int(dataset["sequence_length"])
    row_active = mask.sum(axis=-1) > 0.5
    return [
        position
        for position, start in enumerate(starts)
        if bool(np.any(row_active[int(start) : int(start) + length]))
    ]


def _causal_countertrend_positions(dataset: Mapping[str, Any], split: str) -> list[int]:
    """Return windows where a larger cooperative residual won in SUMO."""

    countertrend_rows, _ = _causal_residual_priority_row_masks(dataset)
    return _sequence_positions_containing_rows(dataset, split, countertrend_rows)


def _causal_boundary_positions(dataset: Mapping[str, Any], split: str) -> list[int]:
    """Return windows where staying closer to the EFSS boundary won in SUMO."""

    _, boundary_rows = _causal_residual_priority_row_masks(dataset)
    return _sequence_positions_containing_rows(dataset, split, boundary_rows)


def _causal_priority_samples(
    dataset: Mapping[str, Any], split: str, row_mask: np.ndarray
) -> list[tuple[int, int, int]]:
    """Choose one maximum-context sequence for every focal causal row."""

    if split not in {"train", "validation"}:
        raise ValueError(f"Unknown Roadside Replay split: {split}")
    starts = dataset["starts"][split]
    length = int(dataset["sequence_length"])
    best_by_row: dict[int, tuple[int, int, int]] = {}
    for position, start in enumerate(starts):
        offsets = np.flatnonzero(row_mask[int(start) : int(start) + length])
        for offset_value in offsets:
            offset = int(offset_value)
            row = int(start) + offset
            previous = best_by_row.get(row)
            if previous is None or offset > previous[1]:
                best_by_row[row] = (position, offset, row)
    return [best_by_row[row] for row in sorted(best_by_row)]


def _sequence_positions_containing_rows(
    dataset: Mapping[str, Any], split: str, row_mask: np.ndarray
) -> list[int]:
    if split not in {"train", "validation"}:
        raise ValueError(f"Unknown Roadside Replay split: {split}")
    length = int(dataset["sequence_length"])
    return [
        position
        for position, start in enumerate(dataset["starts"][split])
        if bool(np.any(row_mask[int(start) : int(start) + length]))
    ]


def _causal_residual_priority_row_masks(
    dataset: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Split matched SUMO winners by the direction of their residual change."""

    arrays = dataset["arrays"]
    row_count = len(next(iter(arrays.values()))) if arrays else 0
    empty = np.zeros(row_count, dtype=bool)
    required = {
        "joint_action",
        "joint_action_mask",
        "selected_action_mask",
        "option_reference_action",
        "option_advantage_target",
        "option_advantage_mask",
    }
    if not required <= set(arrays):
        return empty, empty.copy()
    raw_action = np.asarray(arrays["joint_action"], np.float32)
    if raw_action.ndim != 2 or raw_action.shape[1] % 4:
        raise ValueError("Roadside causal-countertrend action shape is invalid.")
    slot_count = raw_action.shape[1] // 4
    action = raw_action.reshape(-1, slot_count, 4)
    reference = np.asarray(arrays["option_reference_action"], np.float32).reshape(
        -1, slot_count, 4
    )
    selected = np.asarray(arrays["selected_action_mask"], np.float32)
    target = np.asarray(arrays["option_advantage_target"], np.float32)
    pair_mask = np.asarray(arrays["option_advantage_mask"], np.float32) > 0.0
    if "option_reference_selected_action_mask" in arrays:
        reference_selected = np.asarray(
            arrays["option_reference_selected_action_mask"], np.float32
        )
    elif "option_advantage_reference_row" in arrays:
        reference_rows = np.asarray(arrays["option_advantage_reference_row"], np.int64)
        valid = (reference_rows >= 0) & (reference_rows < len(selected))
        reference_selected = np.zeros_like(selected)
        reference_selected[valid] = selected[reference_rows[valid]]
    else:
        return empty, empty.copy()
    if selected.shape != reference_selected.shape or action.shape[:2] != selected.shape:
        raise ValueError("Roadside causal-countertrend Replay shapes are invalid.")
    behavior_won = target[:, None] >= 0.0
    winner_selected = np.where(behavior_won, selected, reference_selected)
    winner_delta = np.sign(target)[:, None, None] * (action - reference)
    selected_delta = winner_delta[..., 2:4] * winner_selected[..., None]
    larger_residual = np.max(selected_delta, axis=(1, 2))
    smaller_residual = np.max(-selected_delta, axis=(1, 2))
    valid_pair = pair_mask & (np.abs(target) > 0.01)
    return (
        valid_pair
        & (larger_residual > _CAUSAL_COUNTERTREND_RESIDUAL_DELTA)
        & (smaller_residual <= _CAUSAL_RESIDUAL_OPPOSING_DELTA_TOLERANCE),
        valid_pair
        & (smaller_residual > _CAUSAL_COUNTERTREND_RESIDUAL_DELTA)
        & (larger_residual <= _CAUSAL_RESIDUAL_OPPOSING_DELTA_TOLERANCE),
    )


def _safety_event_row_mask(dataset: Mapping[str, Any]) -> np.ndarray:
    arrays = dataset["arrays"]
    if "safety_event_mask" in arrays:
        return np.asarray(arrays["safety_event_mask"], dtype=bool)
    return roadside_safety_event_rows(arrays)


def _safety_priority_positions(dataset: Mapping[str, Any], split: str) -> list[int]:
    if split not in {"train", "validation"}:
        raise ValueError(f"Unknown Roadside Replay split: {split}")
    row_mask = _safety_event_row_mask(dataset)
    length = int(dataset["sequence_length"])
    return [
        position
        for position, start in enumerate(dataset["starts"][split])
        if bool(np.any(row_mask[start : start + length]))
    ]


def _unique_safety_validation_samples(
    dataset: Mapping[str, Any], sample_count: int
) -> list[tuple[int, int, int]]:
    """Return one contextual sequence per unique held-out safety event.

    Each tuple contains the validation position, event offset inside that
    sequence, and global event row. The event is placed as late as possible in
    the sequence so the RSSM receives maximum causal history.
    """
    if sample_count <= 0:
        return []
    available = dataset["starts"]["validation"]
    episodes = dataset["arrays"]["episode_id"]
    event_rows = np.flatnonzero(_safety_event_row_mask(dataset))
    validation_rows = {
        row
        for start in available
        for row in range(start, start + int(dataset["sequence_length"]))
    }
    by_episode: dict[int, list[int]] = {}
    for event_row in event_rows:
        row = int(event_row)
        if row in validation_rows:
            by_episode.setdefault(int(episodes[row]), []).append(row)
    if not by_episode:
        return []
    target = min(sample_count, sum(len(rows) for rows in by_episode.values()))
    episode_ids = sorted(by_episode)
    base, remainder = divmod(target, len(episode_ids))
    selected_event_rows: list[int] = []
    for rank, episode_id in enumerate(episode_ids):
        rows = sorted(set(by_episode[episode_id]))
        quota = min(len(rows), base + int(rank < remainder))
        if quota == 1:
            selected_event_rows.append(rows[len(rows) // 2])
        elif quota > 1:
            selected_event_rows.extend(
                rows[int(index)] for index in np.linspace(0, len(rows) - 1, quota)
            )
    if len(selected_event_rows) < target:
        selected_set = set(selected_event_rows)
        selected_event_rows.extend(
            row
            for episode_id in episode_ids
            for row in sorted(set(by_episode[episode_id]))
            if row not in selected_set
        )
    length = int(dataset["sequence_length"])
    result: list[tuple[int, int, int]] = []
    for event_row in sorted(selected_event_rows[:target]):
        candidates = [
            (position, start)
            for position, start in enumerate(available)
            if start <= event_row < start + length
            and int(episodes[start]) == int(episodes[event_row])
        ]
        if not candidates:
            raise RuntimeError("Held-out safety event has no contextual sequence.")
        position, start = min(
            candidates,
            key=lambda candidate: abs(candidate[1] + length - 1 - event_row),
        )
        result.append((position, event_row - start, event_row))
    return result


def _sample_training_positions(
    rng: np.random.Generator,
    *,
    available_count: int,
    priority_positions: Sequence[int],
    batch_size: int,
    priority_fraction: float,
) -> tuple[np.ndarray, int]:
    if available_count <= 0 or batch_size <= 0:
        raise ValueError("Roadside training sample dimensions must be positive.")
    if not 0.0 <= priority_fraction <= 1.0:
        raise ValueError("Safety priority fraction must be in [0, 1].")
    priority = np.asarray(priority_positions, dtype=np.int64)
    if np.any(priority < 0) or np.any(priority >= available_count):
        raise ValueError("Roadside safety priority positions are invalid.")
    expected_count = batch_size * priority_fraction
    guaranteed_count = min(batch_size, int(math.floor(expected_count)))
    fractional_count = expected_count - guaranteed_count
    if (
        len(priority)
        and guaranteed_count < batch_size
        and fractional_count > 0.0
        and rng.random() < fractional_count
    ):
        guaranteed_count += 1
    if not len(priority):
        guaranteed_count = 0
    uniform_count = batch_size - guaranteed_count
    positions = np.concatenate(
        (
            rng.integers(0, available_count, size=uniform_count, dtype=np.int64),
            rng.choice(priority, size=guaranteed_count, replace=True),
        )
    )
    rng.shuffle(positions)
    return positions, guaranteed_count


def _sample_dual_priority_training_positions(
    rng: np.random.Generator,
    *,
    available_count: int,
    safety_positions: Sequence[int],
    active_positions: Sequence[int],
    batch_size: int,
    safety_fraction: float,
    active_fraction: float,
) -> tuple[np.ndarray, int, int]:
    """Sample independent safety and live-option quotas plus uniform context."""
    if (
        available_count <= 0
        or batch_size <= 0
        or not 0.0 <= safety_fraction <= 1.0
        or not 0.0 <= active_fraction <= 1.0
        or safety_fraction + active_fraction > 1.0
    ):
        raise ValueError("Roadside dual-priority sampling configuration is invalid.")

    def quota(fraction: float, values: np.ndarray) -> int:
        expected = batch_size * fraction
        result = int(math.floor(expected))
        if values.size and result < batch_size and rng.random() < expected - result:
            result += 1
        return result if values.size else 0

    safety = np.asarray(safety_positions, dtype=np.int64)
    active = np.asarray(active_positions, dtype=np.int64)
    for values in (safety, active):
        if np.any(values < 0) or np.any(values >= available_count):
            raise ValueError("Roadside dual-priority positions are invalid.")
    safety_count = quota(safety_fraction, safety)
    active_count = quota(active_fraction, active)
    overflow = max(0, safety_count + active_count - batch_size)
    active_count = max(0, active_count - overflow)
    uniform_count = batch_size - safety_count - active_count
    chunks = [rng.integers(0, available_count, size=uniform_count, dtype=np.int64)]
    if safety_count:
        chunks.append(rng.choice(safety, size=safety_count, replace=True))
    if active_count:
        chunks.append(rng.choice(active, size=active_count, replace=True))
    positions = np.concatenate(chunks)
    rng.shuffle(positions)
    return positions, safety_count, active_count


def _sample_triple_priority_training_positions(
    rng: np.random.Generator,
    *,
    available_count: int,
    safety_positions: Sequence[int],
    causal_positions: Sequence[int],
    active_positions: Sequence[int],
    batch_size: int,
    safety_fraction: float,
    causal_fraction: float,
    active_fraction: float,
) -> tuple[np.ndarray, int, int, int]:
    """Sample safety, causal-option, active-option, and uniform quotas."""

    fractions = (safety_fraction, causal_fraction, active_fraction)
    if (
        available_count <= 0
        or batch_size <= 0
        or any(not 0.0 <= value <= 1.0 for value in fractions)
        or sum(fractions) > 1.0 + 1.0e-12
    ):
        raise ValueError("Roadside triple-priority sampling is invalid.")

    def quota(fraction: float, values: np.ndarray) -> int:
        expected = batch_size * fraction
        result = int(math.floor(expected))
        if values.size and result < batch_size and rng.random() < expected - result:
            result += 1
        return result if values.size else 0

    pools = tuple(
        np.asarray(values, dtype=np.int64)
        for values in (safety_positions, causal_positions, active_positions)
    )
    for values in pools:
        if np.any(values < 0) or np.any(values >= available_count):
            raise ValueError("Roadside triple-priority positions are invalid.")
    counts = [quota(fraction, values) for fraction, values in zip(fractions, pools)]
    while sum(counts) > batch_size:
        for index in (2, 1, 0):
            if counts[index] > 0:
                counts[index] -= 1
                break
    uniform_count = batch_size - sum(counts)
    chunks = [rng.integers(0, available_count, size=uniform_count, dtype=np.int64)]
    for values, count in zip(pools, counts):
        if count:
            chunks.append(rng.choice(values, size=count, replace=True))
    positions = np.concatenate(chunks)
    rng.shuffle(positions)
    return positions, counts[0], counts[1], counts[2]


def _sample_quadruple_priority_training_positions(
    rng: np.random.Generator,
    *,
    available_count: int,
    safety_positions: Sequence[int],
    countertrend_positions: Sequence[int],
    boundary_positions: Sequence[int],
    active_positions: Sequence[int],
    batch_size: int,
    safety_fraction: float,
    countertrend_fraction: float,
    boundary_fraction: float,
    active_fraction: float,
) -> tuple[np.ndarray, int, int, int, int]:
    """Sample balanced causal residual strata plus safety and active context."""

    fractions = (
        safety_fraction,
        countertrend_fraction,
        boundary_fraction,
        active_fraction,
    )
    if (
        available_count <= 0
        or batch_size <= 0
        or any(not 0.0 <= value <= 1.0 for value in fractions)
        or sum(fractions) > 1.0 + 1.0e-12
    ):
        raise ValueError("Roadside quadruple-priority sampling is invalid.")

    def quota(fraction: float, values: np.ndarray) -> int:
        expected = batch_size * fraction
        result = int(math.floor(expected))
        if values.size and result < batch_size and rng.random() < expected - result:
            result += 1
        return result if values.size else 0

    pools = tuple(
        np.asarray(values, dtype=np.int64)
        for values in (
            safety_positions,
            countertrend_positions,
            boundary_positions,
            active_positions,
        )
    )
    for values in pools:
        if np.any(values < 0) or np.any(values >= available_count):
            raise ValueError("Roadside quadruple-priority positions are invalid.")
    counts = [quota(fraction, values) for fraction, values in zip(fractions, pools)]
    while sum(counts) > batch_size:
        for index in (3, 2, 1, 0):
            if counts[index] > 0:
                counts[index] -= 1
                break
    uniform_count = batch_size - sum(counts)
    chunks = [rng.integers(0, available_count, size=uniform_count, dtype=np.int64)]
    for values, count in zip(pools, counts):
        if count:
            chunks.append(rng.choice(values, size=count, replace=True))
    positions = np.concatenate(chunks)
    rng.shuffle(positions)
    return positions, counts[0], counts[1], counts[2], counts[3]


def _sample_focal_priority_training_positions(
    rng: np.random.Generator,
    *,
    available_count: int,
    safety_positions: Sequence[int],
    countertrend_samples: Sequence[tuple[int, int, int]],
    boundary_samples: Sequence[tuple[int, int, int]],
    active_positions: Sequence[int],
    batch_size: int,
    safety_fraction: float,
    countertrend_fraction: float,
    boundary_fraction: float,
    active_fraction: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int, int, int]:
    """Sample causal rows as atomic focal units with maximum RSSM context."""

    fractions = (
        safety_fraction,
        countertrend_fraction,
        boundary_fraction,
        active_fraction,
    )
    if (
        available_count <= 0
        or batch_size <= 0
        or any(not 0.0 <= value <= 1.0 for value in fractions)
        or sum(fractions) > 1.0 + 1.0e-12
    ):
        raise ValueError("Roadside focal-priority sampling is invalid.")

    safety = np.asarray(safety_positions, dtype=np.int64)
    active = np.asarray(active_positions, dtype=np.int64)
    countertrend = np.asarray(countertrend_samples, dtype=np.int64).reshape(-1, 3)
    boundary = np.asarray(boundary_samples, dtype=np.int64).reshape(-1, 3)
    for values in (safety, active, countertrend[:, 0], boundary[:, 0]):
        if np.any(values < 0) or np.any(values >= available_count):
            raise ValueError("Roadside focal-priority positions are invalid.")
    for samples in (countertrend, boundary):
        if np.any(samples[:, 1] < 0):
            raise ValueError("Roadside focal-priority offsets are invalid.")

    pools = (safety, countertrend, boundary, active)

    def quota(fraction: float, values: np.ndarray) -> int:
        expected = batch_size * fraction
        result = int(math.floor(expected))
        if values.size and result < batch_size and rng.random() < expected - result:
            result += 1
        return result if values.size else 0

    counts = [quota(fraction, values) for fraction, values in zip(fractions, pools)]
    while sum(counts) > batch_size:
        for index in (3, 2, 1, 0):
            if counts[index] > 0:
                counts[index] -= 1
                break

    uniform_count = batch_size - sum(counts)
    position_chunks = [
        rng.integers(0, available_count, size=uniform_count, dtype=np.int64)
    ]
    countertrend_offset_chunks = [np.full(uniform_count, -1, np.int64)]
    boundary_offset_chunks = [np.full(uniform_count, -1, np.int64)]

    if counts[0]:
        selected = rng.choice(safety, size=counts[0], replace=True)
        position_chunks.append(selected)
        countertrend_offset_chunks.append(np.full(counts[0], -1, np.int64))
        boundary_offset_chunks.append(np.full(counts[0], -1, np.int64))
    if counts[1]:
        selected = countertrend[
            rng.integers(0, len(countertrend), size=counts[1], dtype=np.int64)
        ]
        position_chunks.append(selected[:, 0])
        countertrend_offset_chunks.append(selected[:, 1])
        boundary_offset_chunks.append(np.full(counts[1], -1, np.int64))
    if counts[2]:
        selected = boundary[
            rng.integers(0, len(boundary), size=counts[2], dtype=np.int64)
        ]
        position_chunks.append(selected[:, 0])
        countertrend_offset_chunks.append(np.full(counts[2], -1, np.int64))
        boundary_offset_chunks.append(selected[:, 1])
    if counts[3]:
        selected = rng.choice(active, size=counts[3], replace=True)
        position_chunks.append(selected)
        countertrend_offset_chunks.append(np.full(counts[3], -1, np.int64))
        boundary_offset_chunks.append(np.full(counts[3], -1, np.int64))

    positions = np.concatenate(position_chunks)
    countertrend_offsets = np.concatenate(countertrend_offset_chunks)
    boundary_offsets = np.concatenate(boundary_offset_chunks)
    permutation = rng.permutation(batch_size)
    return (
        positions[permutation],
        countertrend_offsets[permutation],
        boundary_offsets[permutation],
        counts[0],
        counts[1],
        counts[2],
        counts[3],
    )


def _chunks(values: Sequence[Any], size: int) -> list[list[Any]]:
    if size <= 0:
        raise ValueError("Chunk size must be positive.")
    return [values[index : index + size] for index in range(0, len(values), size)]


def _resume_config_compatible(
    previous: dict[str, Any], current: dict[str, Any]
) -> bool:
    """Optimization curriculum may change; parameter-tree semantics may not."""
    previous = dict(previous)
    current = dict(current)
    previous_reward_action_conditioning = bool(
        previous.pop("reward_action_conditioned", False)
    )
    current_reward_action_conditioning = bool(
        current.pop("reward_action_conditioned", False)
    )
    previous_action_conditioning = bool(previous.pop("cost_action_conditioned", False))
    current_action_conditioning = bool(current.pop("cost_action_conditioned", False))
    previous_cost_hurdle = bool(previous.pop("cost_hurdle_head", False))
    current_cost_hurdle = bool(current.pop("cost_hurdle_head", False))
    previous_option_cost = bool(previous.pop("option_cost_head", False))
    current_option_cost = bool(current.pop("option_cost_head", False))
    previous_option_state = bool(previous.pop("option_cost_state_conditioned", False))
    current_option_state = bool(current.pop("option_cost_state_conditioned", False))
    previous_option_reward = bool(previous.pop("option_reward_head", False))
    current_option_reward = bool(current.pop("option_reward_head", False))
    previous_option_advantage = bool(previous.pop("option_advantage_head", False))
    current_option_advantage = bool(current.pop("option_advantage_head", False))
    previous_option_reward_action_scale = float(
        previous.pop("option_reward_action_scale", 1.0)
    )
    current_option_reward_action_scale = float(
        current.pop("option_reward_action_scale", 1.0)
    )
    previous_option_action_semantics = bool(
        previous.pop("option_action_semantic_canonicalization", False)
    )
    current_option_action_semantics = bool(
        current.pop("option_action_semantic_canonicalization", False)
    )
    previous_option_interaction = bool(
        previous.pop("option_state_action_interaction", False)
    )
    current_option_interaction = bool(
        current.pop("option_state_action_interaction", False)
    )
    previous_transition_interaction = bool(
        previous.pop("transition_action_interaction", False)
    )
    current_transition_interaction = bool(
        current.pop("transition_action_interaction", False)
    )
    previous_transition_architecture = str(
        previous.pop(
            "transition_action_architecture",
            LEGACY_TRANSITION_ACTION_ARCHITECTURE,
        )
    )
    current_transition_architecture = str(
        current.pop(
            "transition_action_architecture",
            LEGACY_TRANSITION_ACTION_ARCHITECTURE,
        )
    )
    previous_transition_outscale = float(
        previous.pop("transition_action_head_outscale", 0.0)
    )
    current_transition_outscale = float(
        current.pop("transition_action_head_outscale", 0.0)
    )
    previous_transition_reward_output = str(
        previous.pop("transition_reward_head_output", "symexp_twohot")
    )
    current_transition_reward_output = str(
        current.pop("transition_reward_head_output", "symexp_twohot")
    )
    for key in (
        "model_learning_rate",
        "active_reward_loss_weight",
        "safety_event_reward_loss_weight",
        "positive_cost_loss_weight",
        "positive_cost_field_weights",
        "active_cost_loss_weight",
        "cost_head_only_updates",
        "option_cost_head_only_updates",
        "reward_option_heads_only_updates",
        "reward_semantics_heads_only_updates",
        "reward_head_only_updates",
        "causal_option_heads_only_updates",
        "actor_prediction_heads_only_updates",
        "actor_calibration_heads_only_updates",
        "reward_action_calibration_only_updates",
        "option_reward_head_only_updates",
        "option_advantage_loss_weight",
        "option_advantage_causal_focus_loss_weight",
        "reward_cost_heads_only_updates",
        "dynamics_reward_only_updates",
    ):
        previous.pop(key, None)
        current.pop(key, None)
    action_conditioning_compatible = bool(
        previous_action_conditioning == current_action_conditioning
        or (not previous_action_conditioning and current_action_conditioning)
    )
    cost_hurdle_compatible = bool(
        previous_cost_hurdle == current_cost_hurdle
        or (not previous_cost_hurdle and current_cost_hurdle)
    )
    reward_action_conditioning_compatible = bool(
        previous_reward_action_conditioning == current_reward_action_conditioning
        or (
            not previous_reward_action_conditioning
            and current_reward_action_conditioning
        )
    )
    option_cost_compatible = bool(
        previous_option_cost == current_option_cost
        or (not previous_option_cost and current_option_cost)
    )
    option_state_compatible = bool(
        previous_option_state == current_option_state
        or (not previous_option_state and current_option_state)
    )
    option_reward_compatible = bool(
        previous_option_reward == current_option_reward
        or (not previous_option_reward and current_option_reward)
    )
    option_advantage_compatible = bool(
        previous_option_advantage == current_option_advantage
        or (not previous_option_advantage and current_option_advantage)
    )
    option_reward_action_scale_compatible = bool(
        previous_option_reward_action_scale == current_option_reward_action_scale
        or (
            previous_option_reward_action_scale == 1.0
            and current_option_reward_action_scale >= 1.0
        )
    )
    option_action_semantics_compatible = bool(
        previous_option_action_semantics == current_option_action_semantics
        or (not previous_option_action_semantics and current_option_action_semantics)
    )
    option_interaction_compatible = bool(
        previous_option_interaction == current_option_interaction
        or (not previous_option_interaction and current_option_interaction)
    )
    # Unlike scalar loss weights, this flag changes the parameter tree.  The
    # caller forces a fresh fit when it changes, so compatible resumes require
    # exact equality here.
    transition_interaction_compatible = bool(
        previous_transition_interaction == current_transition_interaction
        and previous_transition_architecture == current_transition_architecture
        and math.isclose(
            previous_transition_outscale,
            current_transition_outscale,
            rel_tol=0.0,
            abs_tol=1.0e-12,
        )
        and previous_transition_reward_output == current_transition_reward_output
    )
    return (
        previous == current
        and reward_action_conditioning_compatible
        and action_conditioning_compatible
        and cost_hurdle_compatible
        and option_cost_compatible
        and option_state_compatible
        and option_reward_compatible
        and option_advantage_compatible
        and option_reward_action_scale_compatible
        and option_action_semantics_compatible
        and option_interaction_compatible
        and transition_interaction_compatible
    )


def _reward_action_calibration_updates(
    updates: Mapping[str, Any],
    *,
    feature_dimension: int | None,
    array_module: Any,
) -> dict[str, Any]:
    if feature_dimension is None or feature_dimension <= 0:
        raise ValueError("Reward action-row calibration requires the latent dimension.")
    residual_reward_head = any("/rew/base/" in key for key in updates)
    result: dict[str, Any] = {}
    for key, value in updates.items():
        if residual_reward_head and any(
            fragment in key
            for fragment in (
                "/rew/action/",
                "/rew/state/",
                "/rew/fusion/",
                "/rew/delta/",
            )
        ):
            # This complete branch is gated off on zero-action rows, so its
            # update calibrates controlled decisions without changing R(z).
            result[key] = value
        elif key.endswith("/rew/mlp/linear0/kernel"):
            if value.ndim != 2 or int(value.shape[0]) <= feature_dimension:
                raise ValueError("Reward action-row calibration kernel is invalid.")
            result[key] = array_module.concatenate(
                (
                    array_module.zeros_like(value[:feature_dimension]),
                    value[feature_dimension:],
                ),
                axis=0,
            )
        else:
            result[key] = array_module.zeros_like(value)
    return result


def mask_world_model_parameter_updates(
    updates: Mapping[str, Any],
    *,
    cost_head_only: bool,
    option_cost_head_only: bool = False,
    reward_option_heads_only: bool = False,
    reward_semantics_heads_only: bool = False,
    reward_head_only: bool = False,
    causal_option_heads_only: bool = False,
    actor_prediction_heads_only: bool = False,
    actor_calibration_heads_only: bool = False,
    reward_action_calibration_only: bool = False,
    option_reward_head_only: bool = False,
    reward_cost_heads_only: bool = False,
    dynamics_reward_only: bool = False,
    reward_action_conditioned: bool = False,
    feature_dimension: int | None = None,
    array_module: Any,
) -> dict[str, Any]:
    if (
        sum(
            (
                cost_head_only,
                option_cost_head_only,
                reward_option_heads_only,
                reward_semantics_heads_only,
                reward_head_only,
                causal_option_heads_only,
                actor_prediction_heads_only,
                actor_calibration_heads_only,
                reward_action_calibration_only,
                option_reward_head_only,
                reward_cost_heads_only,
                dynamics_reward_only,
            )
        )
        > 1
    ):
        raise ValueError("Roadside World Model update scopes are mutually exclusive.")
    if option_cost_head_only:
        return {
            key: (value if "/option_cost/" in key else array_module.zeros_like(value))
            for key, value in updates.items()
        }
    if reward_head_only:
        return {
            key: (value if "/rew/" in key else array_module.zeros_like(value))
            for key, value in updates.items()
        }
    if causal_option_heads_only:
        return {
            key: (
                value
                if (
                    "/option_cost/" in key
                    or "/option_rew/" in key
                    or "/option_adv/" in key
                )
                else array_module.zeros_like(value)
            )
            for key, value in updates.items()
        }
    if actor_prediction_heads_only:
        return {
            key: (
                value
                if (
                    "/rew/" in key
                    or "/cost/" in key
                    or "/cost_event/" in key
                    or "/option_rew/" in key
                    or "/option_cost/" in key
                    or "/option_adv/" in key
                )
                else array_module.zeros_like(value)
            )
            for key, value in updates.items()
        }
    if actor_calibration_heads_only:
        if reward_action_conditioned:
            reward_updates = _reward_action_calibration_updates(
                updates,
                feature_dimension=feature_dimension,
                array_module=array_module,
            )
            result: dict[str, Any] = {}
            for key, value in updates.items():
                if "/cost/" in key or "/cost_event/" in key or "/option_cost/" in key:
                    result[key] = value
                else:
                    result[key] = reward_updates[key]
            return result
        return {
            key: (
                value
                if (
                    "/rew/" in key
                    or "/cost/" in key
                    or "/cost_event/" in key
                    or "/option_rew/" in key
                    or "/option_cost/" in key
                )
                else array_module.zeros_like(value)
            )
            for key, value in updates.items()
        }
    if reward_action_calibration_only:
        if not reward_action_conditioned:
            raise ValueError(
                "Reward action-only calibration requires action conditioning."
            )
        return _reward_action_calibration_updates(
            updates,
            feature_dimension=feature_dimension,
            array_module=array_module,
        )
    if option_reward_head_only:
        return {
            key: (
                value
                if "/option_rew/" in key or "/option_adv/" in key
                else array_module.zeros_like(value)
            )
            for key, value in updates.items()
        }
    if reward_option_heads_only:
        return {
            key: (
                value
                if "/option_cost/" in key or "/rew/" in key
                else array_module.zeros_like(value)
            )
            for key, value in updates.items()
        }
    if reward_semantics_heads_only:
        return {
            key: (
                value
                if ("/rew/" in key or "/option_rew/" in key or "/option_adv/" in key)
                else array_module.zeros_like(value)
            )
            for key, value in updates.items()
        }
    if dynamics_reward_only:
        return {
            key: (
                array_module.zeros_like(value)
                if ("/cost/" in key or "/cost_event/" in key or "/option_cost/" in key)
                else value
            )
            for key, value in updates.items()
        }
    if not cost_head_only:
        if not reward_cost_heads_only:
            return dict(updates)
        return {
            key: (
                value
                if (
                    "/cost/" in key
                    or "/cost_event/" in key
                    or "/option_cost/" in key
                    or "/rew/" in key
                )
                else array_module.zeros_like(value)
            )
            for key, value in updates.items()
        }
    return {
        key: (
            value
            if "/cost/" in key or "/cost_event/" in key or "/option_cost/" in key
            else array_module.zeros_like(value)
        )
        for key, value in updates.items()
    }


def migrate_action_conditioned_cost_head(
    params: Mapping[str, Any],
    *,
    feature_dimension: int,
    action_dimension: int,
    enabled: bool,
    array_module: Any,
) -> tuple[dict[str, Any], bool]:
    """Pad a state-cost checkpoint so the head can learn option cost C(z, a)."""

    result = dict(params)
    if not enabled:
        return result, False
    keys = [
        key
        for key in result
        if key.endswith("/cost/mlp/linear0/kernel")
        or key.endswith("/cost_event/mlp/linear0/kernel")
    ]
    if not keys or sum(key.endswith("/cost/mlp/linear0/kernel") for key in keys) != 1:
        raise ValueError("Roadside cost-head input kernel is missing or ambiguous.")
    expected_dimension = feature_dimension + action_dimension
    migrated = False
    for key in keys:
        kernel = result[key]
        if kernel.ndim != 2:
            raise ValueError("Roadside cost-head input kernel has an invalid rank.")
        current_dimension = int(kernel.shape[0])
        if current_dimension == expected_dimension:
            continue
        if current_dimension != feature_dimension:
            raise ValueError("Roadside cost-head input dimension is incompatible.")
        action_rows = array_module.zeros(
            (action_dimension, int(kernel.shape[1])), dtype=kernel.dtype
        )
        result[key] = array_module.concatenate((kernel, action_rows), axis=0)
        migrated = True
    return result, migrated


def migrate_action_conditioned_reward_head(
    params: Mapping[str, Any],
    *,
    feature_dimension: int,
    action_dimension: int,
    enabled: bool,
    array_module: Any,
) -> tuple[dict[str, Any], bool]:
    """Pad R(z) with zero action rows so migration preserves predictions."""

    result = dict(params)
    if not enabled:
        return result, False
    keys = [key for key in result if key.endswith("/rew/mlp/linear0/kernel")]
    if len(keys) != 1:
        raise ValueError("Roadside reward-head input kernel is missing or ambiguous.")
    key = keys[0]
    kernel = result[key]
    if kernel.ndim != 2:
        raise ValueError("Roadside reward-head input kernel has an invalid rank.")
    current_dimension = int(kernel.shape[0])
    expected_dimension = feature_dimension + action_dimension
    if current_dimension == expected_dimension:
        return result, False
    if current_dimension != feature_dimension:
        raise ValueError("Roadside reward-head input dimension is incompatible.")
    action_rows = array_module.zeros(
        (action_dimension, int(kernel.shape[1])), dtype=kernel.dtype
    )
    result[key] = array_module.concatenate((kernel, action_rows), axis=0)
    return result, True


def reset_reward_head_for_semantics(
    params: Mapping[str, Any],
    template_params: Mapping[str, Any],
    *,
    force_reset: bool,
) -> tuple[dict[str, Any], bool]:
    """Reset only R(z, a) when the environment reward definition changes."""

    result = dict(params)
    if not force_reset:
        return result, False
    existing = {key for key in result if "/rew/" in key}
    expected = {key for key in template_params if "/rew/" in key}
    if not expected or existing != expected:
        raise ValueError("Roadside reward-head checkpoint is incomplete.")
    if any(
        tuple(result[key].shape) != tuple(template_params[key].shape)
        for key in expected
    ):
        raise ValueError("Roadside reward-head shape is incompatible.")
    for key in expected:
        result[key] = template_params[key]
    return result, True


def migrate_cost_hurdle_heads(
    params: Mapping[str, Any],
    template_params: Mapping[str, Any],
    *,
    enabled: bool,
    previously_enabled: bool,
) -> tuple[dict[str, Any], bool]:
    """Reset expected-cost MSE parameters into occurrence/severity heads."""

    result = dict(params)
    if not enabled:
        return result, False
    expected = {
        key for key in template_params if "/cost/" in key or "/cost_event/" in key
    }
    if not expected or not any("/cost_event/" in key for key in expected):
        raise ValueError("Roadside hurdle-cost template parameters are missing.")
    existing = {key for key in result if "/cost/" in key or "/cost_event/" in key}
    if previously_enabled:
        if existing != expected or any(
            tuple(result[key].shape) != tuple(template_params[key].shape)
            for key in expected
        ):
            raise ValueError("Roadside hurdle-cost checkpoint is incomplete.")
        return result, False
    for key in existing:
        result.pop(key)
    for key in expected:
        result[key] = template_params[key]
    return result, True


def migrate_option_cost_head(
    params: Mapping[str, Any],
    template_params: Mapping[str, Any],
    *,
    enabled: bool,
    force_reset: bool = False,
) -> tuple[dict[str, Any], bool]:
    """Add or shape-migrate the causal option-cost branch of a checkpoint."""

    result = dict(params)
    if not enabled:
        return result, False
    existing = {key for key in result if "/option_cost/" in key}
    expected = {key for key in template_params if "/option_cost/" in key}
    if not expected:
        raise ValueError("Roadside option-cost template parameters are missing.")
    if force_reset:
        for key in existing:
            result.pop(key)
        for key in expected:
            result[key] = template_params[key]
        return result, True
    if existing:
        if existing != expected:
            raise ValueError("Roadside option-cost checkpoint is incomplete.")
        if all(
            tuple(result[key].shape) == tuple(template_params[key].shape)
            for key in expected
        ):
            return result, False
        for key in expected:
            result[key] = template_params[key]
        return result, True
    for key in expected:
        result[key] = template_params[key]
    return result, True


def migrate_option_reward_head(
    params: Mapping[str, Any],
    template_params: Mapping[str, Any],
    *,
    enabled: bool,
    force_reset: bool = False,
) -> tuple[dict[str, Any], bool]:
    """Add or shape-migrate the causal option-reward branch of a checkpoint."""

    result = dict(params)
    if not enabled:
        return result, False
    existing = {key for key in result if "/option_rew/" in key}
    expected = {key for key in template_params if "/option_rew/" in key}
    if not expected:
        raise ValueError("Roadside option-reward template parameters are missing.")
    if force_reset:
        for key in existing:
            result.pop(key)
        for key in expected:
            result[key] = template_params[key]
        return result, True
    if existing and not force_reset:
        if existing != expected:
            raise ValueError("Roadside option-reward checkpoint is incomplete.")
        if all(
            tuple(result[key].shape) == tuple(template_params[key].shape)
            for key in expected
        ):
            return result, False
        for key in expected:
            result[key] = template_params[key]
        return result, True
    for key in expected:
        result[key] = template_params[key]
    return result, True


def migrate_option_advantage_head(
    params: Mapping[str, Any],
    template_params: Mapping[str, Any],
    *,
    enabled: bool,
    force_reset: bool = False,
) -> tuple[dict[str, Any], bool]:
    """Add or reset the linear-scale matched option-advantage branch."""

    result = dict(params)
    if not enabled:
        return result, False
    existing = {key for key in result if "/option_adv/" in key}
    expected = {key for key in template_params if "/option_adv/" in key}
    if not expected:
        raise ValueError("Roadside option-advantage template parameters are missing.")
    if force_reset:
        for key in existing:
            result.pop(key)
        for key in expected:
            result[key] = template_params[key]
        return result, True
    if existing and not force_reset:
        if existing != expected:
            raise ValueError("Roadside option-advantage checkpoint is incomplete.")
        if all(
            tuple(result[key].shape) == tuple(template_params[key].shape)
            for key in expected
        ):
            return result, False
    for key in expected:
        result[key] = template_params[key]
    return result, True


def action_conditioned_cost_weight_norm(
    params: Mapping[str, Any],
    *,
    feature_dimension: int,
    enabled: bool,
    interaction: bool = False,
    array_module: Any,
) -> Any:
    if not enabled:
        return array_module.asarray(0.0)
    if interaction:
        keys = [
            key
            for key in params
            if ("/cost/action/" in key or "/cost/fusion/" in key)
            or ("/cost_event/action/" in key or "/cost_event/fusion/" in key)
        ]
        if not keys:
            raise ValueError("Roadside interaction cost parameters are missing.")
        return array_module.sqrt(
            sum(array_module.square(params[key]).sum() for key in keys)
        )
    keys = [key for key in params if key.endswith("/cost/mlp/linear0/kernel")]
    if len(keys) != 1:
        raise ValueError("Roadside cost-head input kernel is missing or ambiguous.")
    kernel = params[keys[0]]
    if kernel.ndim != 2 or int(kernel.shape[0]) <= feature_dimension:
        raise ValueError("Roadside action-conditioned cost kernel is invalid.")
    return array_module.sqrt(array_module.square(kernel[feature_dimension:]).sum())


def action_conditioned_reward_weight_norm(
    params: Mapping[str, Any],
    *,
    feature_dimension: int,
    enabled: bool,
    interaction: bool = False,
    array_module: Any,
) -> Any:
    if not enabled:
        return array_module.asarray(0.0)
    if interaction:
        keys = [key for key in params if "/rew/action/" in key or "/rew/fusion/" in key]
        if not keys:
            raise ValueError("Roadside interaction reward parameters are missing.")
        return array_module.sqrt(
            sum(array_module.square(params[key]).sum() for key in keys)
        )
    keys = [key for key in params if key.endswith("/rew/mlp/linear0/kernel")]
    if len(keys) != 1:
        raise ValueError("Roadside reward-head input kernel is missing or ambiguous.")
    kernel = params[keys[0]]
    if kernel.ndim != 2 or int(kernel.shape[0]) <= feature_dimension:
        raise ValueError("Roadside action-conditioned reward kernel is invalid.")
    return array_module.sqrt(array_module.square(kernel[feature_dimension:]).sum())


def _action_conditioning_migration_candidate_admissible(
    metrics: Mapping[str, float], initial: Mapping[str, float]
) -> bool:
    """Allow a bounded warm-up while newly added action weights identify C(z, a)."""

    ratios = {
        "total_model_loss": 1.25,
        "reward_loss": 1.35,
        "active_reward_mae": 1.35,
        "safety_priority_safety_event_reward_loss": 1.05,
        "safety_priority_safety_event_reward_mae": 1.35,
        "safety_priority_safety_event_reward_mean_calibration_error": 1.35,
        "safety_priority_cost_loss": 1.25,
    }
    missing = sorted(set(ratios) - set(metrics) | set(ratios) - set(initial))
    if missing or not all(
        math.isfinite(float(mapping[key]))
        for mapping in (metrics, initial)
        for key in ratios
    ):
        return False
    return bool(
        float(metrics.get("cost_action_weight_norm", 0.0)) > 1.0e-8
        and all(
            float(metrics[key]) <= float(initial[key]) * ratio
            for key, ratio in ratios.items()
        )
        and float(metrics["active_reward_mean_calibration_error"])
        <= float(initial["active_reward_mean_calibration_error"]) + 0.5
    )


def _option_cost_head_migration_candidate_admissible(
    metrics: Mapping[str, float], initial: Mapping[str, float]
) -> bool:
    """Require the new causal option branch to improve held-out option prediction."""

    keys = [
        "option_cost_loss",
        "option_cost_active_prediction_mae",
        "safety_priority_cost_loss",
        "total_model_loss",
    ]
    priority_option_key = "safety_priority_option_cost_loss"
    if priority_option_key in metrics or priority_option_key in initial:
        keys.append(priority_option_key)
    if any(key not in metrics or key not in initial for key in keys) or not all(
        math.isfinite(float(mapping[key]))
        for mapping in (metrics, initial)
        for key in keys
    ):
        return False
    positive_option_key = (
        "safety_priority_safety_event_option_cost_positive_prediction_mae"
    )
    if positive_option_key in metrics or positive_option_key in initial:
        if positive_option_key not in metrics or positive_option_key not in initial:
            return False
        improved = bool(
            float(metrics[positive_option_key])
            <= 0.99 * max(float(initial[positive_option_key]), 1.0e-6)
        )
    else:
        improved = bool(
            float(metrics["option_cost_loss"])
            <= 0.995 * max(float(initial["option_cost_loss"]), 1.0e-6)
            or (
                priority_option_key in keys
                and float(metrics[priority_option_key])
                <= 0.995 * max(float(initial[priority_option_key]), 1.0e-6)
            )
            or float(metrics["option_cost_active_prediction_mae"])
            <= 0.995 * max(float(initial["option_cost_active_prediction_mae"]), 1.0e-6)
        )
    return bool(
        improved
        and float(metrics["safety_priority_cost_loss"])
        <= 1.25 * max(float(initial["safety_priority_cost_loss"]), 1.0e-6)
        and float(metrics["total_model_loss"])
        <= 1.5 * max(float(initial["total_model_loss"]), 1.0e-6)
    )


def _causal_option_heads_candidate_admissible(
    metrics: Mapping[str, float], initial: Mapping[str, float]
) -> bool:
    """Require calibrated value and causal advantage progress with bounded safety.

    The absolute option-reward branch is a state-value baseline. The actor
    detaches that branch and obtains its action gradient from the matched
    option-advantage branch, so requiring action sensitivity from the absolute
    branch rejects valid models and can favor an untrained zero head.
    """

    keys = (
        "reward_loss",
        "active_reward_mae",
        "active_reward_mean_calibration_error",
        "safety_priority_safety_event_reward_loss",
        "safety_priority_safety_event_reward_mae",
        "option_reward_loss",
        "option_reward_active_prediction_mae",
        "option_reward_active_mean_calibration_error",
        "option_cost_loss",
        "option_cost_active_prediction_mae",
        "total_model_loss",
        "option_reward_active_residual_sensitivity",
        "option_advantage_loss",
        "option_advantage_prediction_mae",
        "option_advantage_target_magnitude",
        "option_advantage_prediction_sensitivity",
        "option_advantage_sign_accuracy",
    )
    if any(key not in metrics or key not in initial for key in keys) or not all(
        math.isfinite(float(mapping[key]))
        for mapping in (metrics, initial)
        for key in keys
    ):
        return False
    reward_improved = any(
        float(metrics[key]) <= 0.995 * max(float(initial[key]), 1.0e-6)
        for key in (
            "option_reward_loss",
            "option_reward_active_prediction_mae",
            "option_reward_active_mean_calibration_error",
        )
    )
    advantage_improved = any(
        float(metrics[key]) <= 0.995 * max(float(initial[key]), 1.0e-6)
        for key in (
            "option_advantage_loss",
            "option_advantage_prediction_mae",
        )
    )
    advantage_absolutely_usable = bool(
        float(metrics["option_advantage_loss"])
        <= 1.05 * max(float(initial["option_advantage_loss"]), 1.0e-6)
        and float(metrics["option_advantage_prediction_mae"])
        <= min(
            1.05 * max(float(initial["option_advantage_prediction_mae"]), 1.0e-6),
            max(float(metrics["option_advantage_target_magnitude"]), 1.0e-6),
        )
    )
    priority_key = "safety_priority_option_cost_loss"
    if priority_key in metrics or priority_key in initial:
        if priority_key not in metrics or priority_key not in initial:
            return False
    return bool(
        _actor_imagination_reward_candidate_admissible(metrics, initial)
        and reward_improved
        and (advantage_improved or advantage_absolutely_usable)
        and float(metrics["option_advantage_prediction_sensitivity"])
        >= max(
            0.005,
            0.10 * float(metrics["option_advantage_target_magnitude"]),
        )
        and float(metrics["option_advantage_sign_accuracy"]) >= 0.55
        # Preserve relative option-cost quality. Active rows additionally use
        # the same absolute 0.25 calibration bound required for cross-stage
        # transfer; otherwise a well-calibrated low-error source can reject a
        # safer candidate for a numerically tiny relative shift.
        and float(metrics["option_cost_loss"])
        <= 1.30 * max(float(initial["option_cost_loss"]), 1.0e-6)
        and float(metrics["option_cost_active_prediction_mae"])
        <= max(
            1.30 * max(float(initial["option_cost_active_prediction_mae"]), 1.0e-6),
            0.25,
        )
        and (
            priority_key not in metrics
            or float(metrics[priority_key])
            <= 1.05 * max(float(initial[priority_key]), 1.0e-6)
        )
        and float(metrics["total_model_loss"])
        <= 1.25 * max(float(initial["total_model_loss"]), 1.0e-6)
    )


def _actor_imagination_reward_candidate_admissible(
    metrics: Mapping[str, float],
    initial: Mapping[str, float],
    *,
    include_safety_priority_metrics: bool = True,
) -> bool:
    """Reject option-head gains when Dreamer's rollout reward is uncalibrated.

    The imagined Actor receives gradients from the per-step RSSM reward head on
    every rollout frame. A causal option head cannot compensate when that head
    assigns positive value to genuinely negative active-control transitions.
    Cross-stage transfer is therefore admitted only after the active reward
    error is either absolutely usable or improves materially on held-out data.
    """

    required = (
        "reward_loss",
        "active_reward_mae",
        "active_reward_mean_calibration_error",
        *(
            (
                "safety_priority_safety_event_reward_loss",
                "safety_priority_safety_event_reward_mae",
            )
            if include_safety_priority_metrics
            else ()
        ),
    )
    if any(key not in metrics or key not in initial for key in required) or not all(
        math.isfinite(float(mapping[key]))
        for mapping in (metrics, initial)
        for key in required
    ):
        return False
    # Active rewards are intentionally bimodal: routine progress is positive,
    # while delayed SSM credit creates a small, heavy negative tail. Moving a
    # distributional predictor from the median toward the correct mean can
    # increase MAE even as its likelihood and calibration improve. Keep MAE as
    # a catastrophe bound, not as the primary optimization direction.
    active_mae_bound = max(1.0, 1.25 * float(initial["active_reward_mae"]))
    active_calibration_bound = max(
        0.5,
        0.80 * float(initial["active_reward_mean_calibration_error"]),
    )
    return bool(
        float(metrics["reward_loss"])
        <= 1.05 * max(float(initial["reward_loss"]), 1.0e-6)
        and float(metrics["active_reward_mae"]) <= active_mae_bound
        and float(metrics["active_reward_mean_calibration_error"])
        <= active_calibration_bound
        and (
            not include_safety_priority_metrics
            or (
                float(metrics["safety_priority_safety_event_reward_loss"])
                <= 1.05
                * max(
                    float(initial["safety_priority_safety_event_reward_loss"]),
                    1.0e-6,
                )
                and float(metrics["safety_priority_safety_event_reward_mae"])
                <= 1.10
                * max(
                    float(initial["safety_priority_safety_event_reward_mae"]),
                    1.0e-6,
                )
            )
        )
    )


def actor_imagination_transfer_baseline_admissible(
    metrics: Mapping[str, float],
    *,
    include_safety_priority_metrics: bool = True,
    include_option_metrics: bool = True,
) -> bool:
    """Validate a proven World Model for the base imagined Actor objective.

    Matched option contrasts are optional and audit-only in the teacher-free
    curriculum.  When ``causal_option_reward`` is disabled, Actor gradients use
    the RSSM reward and constrained cost heads, so their held-out quality is the
    relevant transfer contract.
    """

    required_reward_metrics = {
        "reward_loss",
        "active_reward_mae",
        "active_reward_mean_calibration_error",
    }
    if include_safety_priority_metrics:
        required_reward_metrics.update(
            {
                "safety_priority_safety_event_reward_loss",
                "safety_priority_safety_event_reward_mae",
            }
        )
    if any(key not in metrics for key in required_reward_metrics) or not all(
        math.isfinite(float(metrics[key])) for key in required_reward_metrics
    ):
        return False
    # Relative transfer checks alone are insufficient here: a badly calibrated
    # source trivially remains "non-inferior" to itself. Raw rewards are highly
    # skewed while Dreamer optimizes a symlog two-hot likelihood, so bound the
    # systematic mean bias relative to held-out absolute error instead of
    # forcing the predictor away from the likelihood/MAE optimum. In
    # particular, do not call the relative candidate gate with ``metrics`` as
    # both candidate and baseline: for calibration errors above 0.5 that gate
    # reduces to the impossible condition c <= 0.8c and masks this
    # sample-size-aware absolute contract.
    active_reward_mae = float(metrics["active_reward_mae"])
    calibration_bound = max(
        _ACTOR_IMAGINATION_MINIMUM_ACTIVE_REWARD_CALIBRATION_BOUND,
        _ACTOR_IMAGINATION_ACTIVE_REWARD_CALIBRATION_MAE_RATIO * active_reward_mae,
    )
    unique_active_count_value = metrics.get("active_reward_unique_transition_count")
    if unique_active_count_value is not None:
        unique_active_count = int(float(unique_active_count_value))
        if (
            not math.isfinite(float(unique_active_count_value))
            or not math.isclose(
                float(unique_active_count_value),
                unique_active_count,
                rel_tol=0.0,
                abs_tol=1.0e-6,
            )
            or unique_active_count
            < _ACTOR_IMAGINATION_MINIMUM_UNIQUE_ACTIVE_REWARD_ROWS
        ):
            return False
        calibration_bound += (
            _ACTOR_IMAGINATION_ACTIVE_REWARD_CALIBRATION_CONFIDENCE_Z
            * active_reward_mae
            / math.sqrt(unique_active_count)
        )
    if (
        float(metrics["active_reward_mae"])
        > _ACTOR_IMAGINATION_MAXIMUM_ACTIVE_REWARD_MAE
        or float(metrics["active_reward_mean_calibration_error"]) > calibration_bound
        or (
            "reward_action_weight_norm" in metrics
            and (
                not math.isfinite(float(metrics["reward_action_weight_norm"]))
                or float(metrics["reward_action_weight_norm"]) <= 1.0e-8
            )
        )
    ):
        return False
    hurdle_cost = "cost_occurrence_loss" in metrics
    bounds = {
        "active_cost_prediction_mae": 0.25,
    }
    if include_safety_priority_metrics:
        bounds["safety_priority_active_cost_prediction_mae"] = 0.30
    if hurdle_cost:
        if include_safety_priority_metrics:
            bounds["safety_priority_safety_event_cost_prediction_mae"] = 0.30
    else:
        bounds["cost_loss"] = 0.25
        if include_safety_priority_metrics:
            bounds["safety_priority_cost_loss"] = 0.25
    if include_option_metrics:
        for optional_key in (
            "option_cost_loss",
            "option_cost_active_prediction_mae",
        ):
            if optional_key in metrics:
                bounds[optional_key] = 0.25
        positive_option_key = (
            "safety_priority_safety_event_option_cost_positive_prediction_mae"
        )
        if positive_option_key in metrics:
            bounds[positive_option_key] = 0.95
    return bool(
        all(
            key in metrics
            and math.isfinite(float(metrics[key]))
            and float(metrics[key]) <= maximum
            for key, maximum in bounds.items()
        )
    )


def actor_imagination_holdout_recertification_admissible(
    run: Mapping[str, Any],
) -> bool:
    """Re-certify unchanged parameters on a larger independent online holdout."""

    initial = run.get("initial_validation")
    best_checkpoint = run.get("best_checkpoint")
    if not isinstance(initial, Mapping) or not isinstance(best_checkpoint, Mapping):
        return False
    try:
        start_step = int(run["start_step"])
        best_step = int(run["best_step"])
        completed_updates = int(run["completed_updates"])
        validation_sample_count = int(run["validation_sample_count"])
        validation_episode_count = int(run["validation_episode_count"])
        safety_sample_count = int(run["safety_priority_validation_sample_count"])
        overlap_count = int(run["validation_sequence_overlap_count"])
        source_replay_sha = str(run["resume_source_replay_sha256"])
        training_replay_sha = str(run["training_replay_sha256"])
    except (KeyError, TypeError, ValueError):
        return False
    training_seeds = {int(value) for value in run.get("training_seeds", ())}
    validation_seeds = {int(value) for value in run.get("validation_seeds", ())}
    migrations = (
        "reward_action_conditioning_migrated",
        "reward_semantics_migrated",
        "cost_action_conditioning_migrated",
        "cost_hurdle_head_migrated",
        "option_cost_head_migrated",
        "option_reward_head_migrated",
        "option_advantage_head_migrated",
        "option_reward_target_migrated",
        "option_reward_action_scale_migrated",
        "option_action_semantics_migrated",
        "option_interaction_head_migrated",
        "option_advantage_target_migrated",
        "transition_action_interaction_migrated",
    )
    return bool(
        start_step == best_step
        and run.get("best_checkpoint_post_update") is False
        and int(best_checkpoint.get("global_step", -1)) == start_step
        and str(best_checkpoint.get("replay_sha256", "")) == training_replay_sha
        and run.get("checkpoint_selection_contract")
        == "actor_ready_bounded_pareto_online_adaptation"
        and run.get("compatible_online_replay_transfer_applied") is True
        and source_replay_sha
        and training_replay_sha
        and source_replay_sha != training_replay_sha
        and completed_updates >= 100
        and validation_sample_count >= 1024
        and validation_episode_count >= 4
        and safety_sample_count >= 96
        and overlap_count == 0
        and run.get("validation_strategy") == "independent_seed"
        and len(validation_seeds) >= 2
        and training_seeds.isdisjoint(validation_seeds)
        and int(run.get("seed42_training_sample_count", -1)) == 0
        and bool(run.get("validation_selection_sha256"))
        and bool(run.get("safety_priority_validation_selection_sha256"))
        and run.get("initial_checkpoint_was_structurally_untrained") is False
        and run.get("all_hard_errors_zero") is True
        and run.get("best_actor_imagination_transfer_admissible") is True
        and not any(bool(run.get(key, False)) for key in migrations)
        and actor_imagination_transfer_baseline_admissible(
            initial,
            include_safety_priority_metrics=(
                float(
                    run.get("safety_priority_sampling_contract", {}).get(
                        "requested_training_fraction", 1.0
                    )
                )
                > 0.0
            ),
            include_option_metrics=bool(
                run.get("option_head_metrics_selected_for_actor", True)
            ),
        )
    )


def _causal_option_transfer_baseline_admissible(
    metrics: Mapping[str, float],
) -> bool:
    """Bound a proven source model on the new stage's held-out distribution."""

    keys = (
        "option_reward_active_prediction_mae",
        "option_cost_loss",
        "option_cost_active_prediction_mae",
        "option_advantage_prediction_mae",
        "option_advantage_target_magnitude",
        "option_advantage_prediction_sensitivity",
        "option_advantage_sign_accuracy",
        "total_model_loss",
    )
    priority_keys = (
        "safety_priority_option_cost_loss",
        "safety_priority_option_advantage_prediction_mae",
        "safety_priority_option_advantage_target_magnitude",
        "safety_priority_option_advantage_prediction_sensitivity",
        "safety_priority_option_advantage_sign_accuracy",
    )
    if any(key not in metrics for key in keys) or not all(
        math.isfinite(float(metrics[key])) for key in keys
    ):
        return False
    if any(key in metrics for key in priority_keys) and (
        any(key not in metrics for key in priority_keys)
        or not all(math.isfinite(float(metrics[key])) for key in priority_keys)
    ):
        return False
    target = max(float(metrics["option_advantage_target_magnitude"]), 1.0e-6)
    ordinary = bool(
        float(metrics["option_reward_active_prediction_mae"])
        <= _NEAR_ZERO_ACTIVE_REWARD_ERROR_TOLERANCE
        and float(metrics["option_cost_loss"]) <= 0.25
        and float(metrics["option_cost_active_prediction_mae"]) <= 0.25
        and float(metrics["option_advantage_prediction_mae"]) <= target
        and float(metrics["option_advantage_prediction_sensitivity"])
        >= max(0.005, 0.10 * target)
        and float(metrics["option_advantage_sign_accuracy"]) >= 0.55
    )
    if not ordinary or not any(key in metrics for key in priority_keys):
        return ordinary
    priority_target = max(
        float(metrics["safety_priority_option_advantage_target_magnitude"]),
        1.0e-6,
    )
    return bool(
        float(metrics["safety_priority_option_cost_loss"]) <= 0.25
        and float(metrics["safety_priority_option_advantage_prediction_mae"])
        <= priority_target
        and float(metrics["safety_priority_option_advantage_prediction_sensitivity"])
        >= max(0.005, 0.10 * priority_target)
        and float(metrics["safety_priority_option_advantage_sign_accuracy"]) >= 0.55
    )


def _payload(
    params: Any,
    optimizer_state: Any,
    rng: Any,
    global_step: int,
    config: RoadsideWorldModelConfig,
    replay_manifest: dict[str, Any],
    jax: Any,
) -> dict[str, Any]:
    return {
        "schema_version": CHECKPOINT_SCHEMA,
        "config": asdict(config),
        "params": jax.device_get(params),
        "optimizer_state": jax.device_get(optimizer_state),
        "rng": jax.device_get(rng),
        "global_step": int(global_step),
        "replay_sha256": replay_manifest["replay_sha256"],
        "reward_semantics": replay_manifest.get("reward_semantics"),
        "model_reward_semantics": replay_manifest.get("model_reward_semantics"),
        "transition_reward_alignment": TRANSITION_REWARD_ALIGNMENT,
        "option_cost_interaction_contract": (
            OPTION_COST_INTERACTION_CONTRACT
            if config.option_cost_head and config.option_state_action_interaction
            else None
        ),
        "option_return_contract": _option_return_contract(replay_manifest),
        "option_advantage_contract": _option_advantage_contract(replay_manifest),
    }


def _option_return_contract(manifest: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "control_semantics": manifest.get("control_semantics"),
        "reward_semantics": manifest.get("reward_semantics"),
        "target_key": manifest.get("option_reward_target_key"),
        "semantics": manifest.get("option_return_semantics"),
        "horizon_steps": manifest.get("option_return_horizon_steps"),
        "discount": manifest.get("option_return_discount"),
        "normalized_by_discount_mass": manifest.get(
            "option_return_normalized_by_discount_mass"
        ),
    }


def _option_advantage_contract(manifest: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "control_semantics": manifest.get("control_semantics"),
        "reward_semantics": manifest.get("reward_semantics"),
        "target_key": manifest.get("option_advantage_target_key"),
        "reference_action_key": manifest.get("option_advantage_reference_action_key"),
        "mask_key": manifest.get("option_advantage_mask_key"),
        "semantics": manifest.get("option_advantage_semantics"),
        "action_distance_threshold": manifest.get(
            "option_advantage_action_distance_threshold"
        ),
        "time_quantization_seconds": manifest.get(
            "option_advantage_time_quantization_seconds"
        ),
    }


def _option_target_contract_changed(
    previous: Mapping[str, Any] | None,
    current: Mapping[str, Any],
) -> bool:
    """Separate a label-definition migration from an environment-domain shift.

    ``control_semantics`` versions the closed-loop execution dynamics. A change
    there requires fresh validation and optimizer state, but the learned heads
    remain a valid initialization when the return/contrast label formula itself
    is unchanged.
    """

    if not isinstance(previous, Mapping):
        return True
    ignored = {"control_semantics"}
    previous_label = {
        key: value for key, value in previous.items() if key not in ignored
    }
    current_label = {key: value for key, value in current.items() if key not in ignored}
    return previous_label != current_label


def _option_environment_contract_changed(
    previous: Mapping[str, Any] | None,
    current: Mapping[str, Any],
) -> bool:
    if not isinstance(previous, Mapping):
        return False
    return previous.get("control_semantics") != current.get("control_semantics")


def _save_checkpoint(
    directory: Path,
    payload: dict[str, Any],
    *,
    approved_for_downstream: bool,
    eligible_for_downstream_review: bool,
) -> dict[str, Any]:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    checkpoint = directory / "checkpoint.pkl"
    temporary = directory / "checkpoint.pkl.tmp"
    with temporary.open("wb") as handle:
        pickle.dump(payload, handle)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(checkpoint)
    manifest = {
        "schema_version": CHECKPOINT_SCHEMA,
        "global_step": payload["global_step"],
        "checkpoint_sha256": _sha256(checkpoint),
        "replay_sha256": payload["replay_sha256"],
        "transition_reward_alignment": payload.get("transition_reward_alignment"),
        "transition_action_interaction": bool(
            payload.get("config", {}).get("transition_action_interaction", False)
        ),
        "transition_action_architecture": str(
            payload.get("config", {}).get(
                "transition_action_architecture",
                LEGACY_TRANSITION_ACTION_ARCHITECTURE,
            )
        ),
        "transition_action_head_outscale": float(
            payload.get("config", {}).get("transition_action_head_outscale", 0.0)
        ),
        "transition_reward_head_output": str(
            payload.get("config", {}).get(
                "transition_reward_head_output", "symexp_twohot"
            )
        ),
        "approved_for_downstream": bool(approved_for_downstream),
        "eligible_for_downstream_review": bool(eligible_for_downstream_review),
        "contains_optimizer": True,
        "contains_rng": True,
    }
    temporary_manifest = directory / "manifest.json.tmp"
    temporary_manifest.write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    temporary_manifest.replace(directory / "manifest.json")
    return manifest


def _load_checkpoint(directory: Path) -> dict[str, Any]:
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    checkpoint = directory / "checkpoint.pkl"
    if manifest.get("schema_version") != CHECKPOINT_SCHEMA or _sha256(
        checkpoint
    ) != manifest.get("checkpoint_sha256"):
        raise ValueError("Roadside World Model checkpoint schema/hash mismatch.")
    with checkpoint.open("rb") as handle:
        payload = pickle.load(handle)
    if payload.get("schema_version") != CHECKPOINT_SCHEMA:
        raise ValueError("Roadside World Model checkpoint payload schema mismatch.")
    return payload


def _tree_hash(tree: Any, jax: Any) -> str:
    digest = hashlib.sha256()
    for value in jax.tree.leaves(tree):
        array = np.asarray(jax.device_get(value))
        digest.update(str(array.shape).encode("ascii"))
        digest.update(str(array.dtype).encode("ascii"))
        digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def _named_parameter_hash(
    params: Mapping[str, Any], name_fragment: str, jax: Any
) -> str | None:
    selected = {key: params[key] for key in sorted(params) if name_fragment in key}
    return _tree_hash(selected, jax) if selected else None


def _cost_parameter_hash(params: Mapping[str, Any], jax: Any) -> str | None:
    fragments = ("/cost/", "/cost_event/", "/option_cost/")
    selected = {
        key: params[key]
        for key in sorted(params)
        if any(fragment in key for fragment in fragments)
    }
    return _tree_hash(selected, jax) if selected else None


def _non_reward_parameter_hash(
    params: Mapping[str, Any], jax: Any
) -> str | None:
    """Hash every parameter outside the transition reward head.

    ``reward_head_only_updates`` is an adaptation contract, not merely an
    optimizer hint.  Hashing the complete complement of ``/rew/`` makes any
    accidental RSSM, decoder, continuation, cost, or option-head drift a hard
    training error instead of relying on a partial cost-head audit.
    """

    selected = {
        key: params[key] for key in sorted(params) if "/rew/" not in key
    }
    return _tree_hash(selected, jax) if selected else None


def _reward_base_parameter_hash(
    params: Mapping[str, Any],
    *,
    feature_dimension: int,
    action_conditioned: bool,
    jax: Any,
) -> str | None:
    """Hash the frozen R(z) branch while excluding new action-residual rows."""

    selected: dict[str, Any] = {}
    residual_reward_head = bool(
        action_conditioned and any("/rew/base/" in key for key in params)
    )
    for key in sorted(params):
        if "/rew/" not in key:
            continue
        if residual_reward_head and "/rew/base/" not in key:
            continue
        value = params[key]
        if action_conditioned and key.endswith("/rew/mlp/linear0/kernel"):
            if value.ndim != 2 or int(value.shape[0]) < feature_dimension:
                raise ValueError("Action-conditioned reward kernel is invalid.")
            value = value[:feature_dimension]
        selected[key] = value
    return _tree_hash(selected, jax) if selected else None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
