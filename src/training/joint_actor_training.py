from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
import gc
import json
import math
from pathlib import Path
import time
from typing import Any, Mapping

import numpy as np

from src.agents.roadside.actor_critic import RoadsideValueSupport
from src.agents.roadside.joint_actor_critic import (
    JointActorCriticBatch,
    JointActorCriticConfig,
    JointActorCriticTrainer,
)
from src.agents.roadside.joint_replay import (
    JOINT_ACTION_SEMANTICS,
    JOINT_POSTERIOR_ACTION_SEMANTICS,
    JOINT_REPLAY_SCHEMA,
)
from src.agents.roadside.latent_export import LATENT_SCHEMA_JOINT
from src.training.roadside_actor_training import discounted_episode_returns


JOINT_ACTOR_TRAINING_SCHEMA = (
    "roadside_joint_actor_full_offline_v2_slot_local_advantage"
)

JOINT_ACTOR_REPLAY_FIELDS = (
    "reward",
    "agent_reward",
    "continuation",
    "episode_id",
    "seed",
    "simulation_time",
    "joint_action_mask",
    "guidance",
    "joint_action",
    "previous_joint_action",
    "source_icv_slot_ids",
    "is_first",
)
JOINT_ACTOR_LATENT_FIELDS = (
    "latent",
    "episode_id",
    "simulation_time",
    "seed",
    "source_row_index",
)


@dataclass(frozen=True)
class JointActorOfflineTrainingConfig:
    updates: int = 2_000
    batch_size: int = 64
    evaluation_interval: int = 50
    validation_batches: int = 8
    early_stop_patience: int = 10
    discount: float = 0.997
    support_margin: float = 0.1
    minimum_relative_action_improvement: float = 0.05
    minimum_validation_score_relative_improvement: float = 0.001
    actor_advantage_weighting: bool = False
    advantage_baseline: str = "global_return_mean"
    advantage_time_bin_seconds: float = 1.0
    continuity_planning_horizon_seconds: float = 30.0
    continuity_input_noise_by_field: tuple[float, ...] = (
        0.05,
        0.03,
        0.15,
        0.05,
    )

    def __post_init__(self) -> None:
        if (
            min(
                self.updates,
                self.batch_size,
                self.evaluation_interval,
                self.validation_batches,
                self.early_stop_patience,
            )
            <= 0
        ):
            raise ValueError("Joint Actor training dimensions must be positive.")
        if not 0.0 < self.discount <= 1.0 or self.support_margin < 0.0:
            raise ValueError("Joint Actor return configuration is invalid.")
        if not 0.0 <= self.minimum_relative_action_improvement < 1.0:
            raise ValueError("Joint Actor action-improvement gate is invalid.")
        if not 0.0 <= self.minimum_validation_score_relative_improvement < 1.0:
            raise ValueError("Joint Actor validation-score gate is invalid.")
        if self.continuity_planning_horizon_seconds <= 0.0:
            raise ValueError("Joint Actor continuity horizon must be positive.")
        if self.advantage_baseline not in {
            "global_return_mean",
            "same_seed_time_return_residual",
            "same_seed_time_bin_return_residual",
        }:
            raise ValueError("Joint Actor advantage baseline is invalid.")
        if self.advantage_time_bin_seconds <= 0.0:
            raise ValueError("Joint Actor advantage time bin must be positive.")
        if (
            len(self.continuity_input_noise_by_field) != 4
            or min(self.continuity_input_noise_by_field) < 0.0
            or max(self.continuity_input_noise_by_field) > 1.0
        ):
            raise ValueError("Joint Actor continuity noise is invalid.")


def train_joint_actor_full_offline(
    *,
    replay_dir: Path,
    latent_dir: Path,
    output_dir: Path,
    training_config: JointActorOfflineTrainingConfig,
    initial_actor_checkpoint: Path | None = None,
    seed: int = 7,
) -> dict[str, Any]:
    import jax

    if jax.default_backend() != "gpu":
        raise RuntimeError(
            f"Formal Joint Actor training requires GPU, got {jax.default_backend()}."
        )
    replay_dir = Path(replay_dir)
    latent_dir = Path(latent_dir)
    replay_manifest = json.loads(
        (replay_dir / "manifest.json").read_text(encoding="utf-8")
    )
    latent_manifest = json.loads(
        (latent_dir / "manifest.json").read_text(encoding="utf-8")
    )
    _validate_manifests(replay_manifest, latent_manifest)
    replay_path = _payload_path(
        replay_manifest,
        "replay_path",
        replay_dir,
        "roadside_joint_replay_v1.npz",
    )
    latent_path = _payload_path(
        latent_manifest,
        "latent_path",
        latent_dir,
        "roadside_joint_source_posterior_latent_v1.npz",
    )
    replay, replay_loaded_bytes = _load_npz_arrays(
        replay_path,
        JOINT_ACTOR_REPLAY_FIELDS,
        artifact_name="Joint Actor Replay",
    )
    latent_arrays, latent_loaded_bytes = _load_npz_arrays(
        latent_path,
        JOINT_ACTOR_LATENT_FIELDS,
        artifact_name="Joint Actor latent",
    )
    _validate_row_alignment(replay, latent_arrays, replay_manifest)

    train_indices, validation_indices, split_contract = _actor_split_indices(
        replay,
        replay_manifest,
    )
    if (
        len(train_indices) < training_config.batch_size
        or len(validation_indices) < training_config.batch_size
    ):
        raise ValueError("Joint Actor train/validation split is too small.")
    latent = np.asarray(latent_arrays["latent"], np.float32)
    returns = discounted_episode_returns(
        replay["reward"],
        replay["continuation"],
        replay["episode_id"],
        discount=training_config.discount,
    )
    support = _value_support(
        returns[train_indices],
        returns[validation_indices],
        margin=training_config.support_margin,
        source_seeds=tuple(split_contract["training_seeds"]),
    )
    maximum_icvs = int(replay_manifest["maximum_icvs"])
    agent_returns = _discounted_agent_returns(
        agent_reward=np.asarray(replay["agent_reward"], np.float32),
        source_icv_slot_ids=np.asarray(replay["source_icv_slot_ids"]),
        joint_action_mask=np.asarray(replay["joint_action_mask"], np.float32),
        continuation=np.asarray(replay["continuation"], np.float32),
        episode_id=np.asarray(replay["episode_id"]),
        discount=training_config.discount,
    )
    normalized_advantages, advantage_audit = _normalized_slot_return_advantages(
        returns=agent_returns,
        seed=np.asarray(replay["seed"]),
        simulation_time=np.asarray(replay["simulation_time"]),
        active_slot_mask=np.asarray(replay["joint_action_mask"], np.float32) > 0.5,
        train_indices=train_indices,
        mode=training_config.advantage_baseline,
        time_bin_seconds=training_config.advantage_time_bin_seconds,
    )
    advantages = (
        normalized_advantages
        if training_config.actor_advantage_weighting
        else np.zeros_like(normalized_advantages)
    )
    continuity_action, continuity_slot_mask = _causal_continuity_inputs(
        replay,
        maximum_icvs=maximum_icvs,
        planning_horizon_seconds=(training_config.continuity_planning_horizon_seconds),
    )
    # The fixed-width vehicle-ID matrix dominates host memory and is only needed
    # to construct the compact continuity mask. Release it before JAX compilation.
    del replay["source_icv_slot_ids"]
    gc.collect()
    trainer = JointActorCriticTrainer(
        JointActorCriticConfig(
            latent_dimension=int(latent.shape[-1]),
            maximum_icvs=maximum_icvs,
            causal_continuity_input=True,
            separate_continuity_residual_head=True,
            bounded_continuity_residual=True,
            continuity_maximum_delta_by_field=(
                training_config.continuity_input_noise_by_field
            ),
            continuity_planning_horizon_seconds=(
                training_config.continuity_planning_horizon_seconds
            ),
        ),
        support,
        seed=seed,
    )
    initialization = _initialize_joint_actor(
        trainer,
        checkpoint=initial_actor_checkpoint,
    )
    initial_global_step = int(trainer.global_step)
    rng = np.random.default_rng(seed)
    validation_groups = _fixed_groups(
        validation_indices,
        batch_size=training_config.batch_size,
        maximum_batches=training_config.validation_batches,
        seed=seed + 42,
    )
    if not validation_groups:
        raise ValueError("Joint Actor has no complete validation batch.")

    noise_bounds = np.tile(
        np.asarray(training_config.continuity_input_noise_by_field, np.float32),
        maximum_icvs,
    )

    def make_batch(
        indices: np.ndarray,
        *,
        perturb_continuity: bool = False,
        batch_rng: np.random.Generator | None = None,
    ) -> JointActorCriticBatch:
        selected_continuity = continuity_action[indices].copy()
        if perturb_continuity:
            if batch_rng is None:
                raise ValueError("Perturbed Actor batch requires an RNG.")
            field_mask = np.repeat(continuity_slot_mask[indices], 4, axis=-1)
            perturbation = batch_rng.uniform(
                -noise_bounds,
                noise_bounds,
                size=selected_continuity.shape,
            ).astype(np.float32)
            selected_continuity = np.clip(
                selected_continuity + perturbation * field_mask,
                0.0,
                1.0,
            )
        return JointActorCriticBatch(
            latent[indices],
            np.asarray(replay["guidance"][indices], np.float32),
            np.asarray(replay["joint_action_mask"][indices], np.float32),
            np.asarray(replay["joint_action"][indices], np.float32),
            returns[indices],
            advantages[indices],
            selected_continuity,
            continuity_slot_mask[indices],
        )

    initial_validation = _evaluate(trainer, make_batch, validation_groups)
    initial_robust_validation = _evaluate_perturbed(
        trainer,
        make_batch,
        validation_groups,
        seed=seed + 142,
    )
    best_score = _robust_actor_score(initial_validation, initial_robust_validation)
    best_validation = dict(initial_validation)
    best_robust_validation = dict(initial_robust_validation)
    best_step = initial_global_step
    patience = 0
    history: list[dict[str, Any]] = []
    hard_errors = {
        "world_model_update_count": 0,
        "validation_row_gradient_access_count": 0,
        "seed42_gradient_access_count": 0,
        "formal_gate_seed_access_count": 0,
        "seed100_access_count": 0,
        "action_bound_violation_count": 0,
        "masked_action_leakage_count": 0,
        "nan_inf_count": 0,
        "sumo_access_count": 0,
        "checkpoint_restore_mismatch_count": 0,
        "cpu_fallback_count": 0,
        "row_alignment_error_count": 0,
    }
    dependencies = {
        "roadside_world_model": str(latent_manifest["world_model_checkpoint_sha256"]),
        "roadside_replay": str(replay_manifest["replay_sha256"]),
        "roadside_latent": str(latent_manifest["latent_sha256"]),
        "posterior_action_semantics": JOINT_POSTERIOR_ACTION_SEMANTICS,
    }
    if initialization["checkpoint_sha256"] is not None:
        dependencies["initial_actor_checkpoint"] = str(
            initialization["checkpoint_sha256"]
        )
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_checkpoint(output_dir / "best_checkpoint", dependencies=dependencies)
    started = time.monotonic()
    stop_reason = "completed_requested_updates"
    for update in range(1, training_config.updates + 1):
        selected = rng.choice(
            train_indices, size=training_config.batch_size, replace=True
        )
        metrics = trainer.update(
            make_batch(selected, perturb_continuity=True, batch_rng=rng)
        )
        if not all(math.isfinite(float(value)) for value in metrics.values()):
            hard_errors["nan_inf_count"] += 1
            stop_reason = "non_finite_training_metric"
            break
        row: dict[str, Any] = {
            "global_step": trainer.global_step,
            **{f"train_{key}": value for key, value in metrics.items()},
        }
        due = (
            update == 1
            or update % training_config.evaluation_interval == 0
            or update == training_config.updates
        )
        if due:
            validation = _evaluate(trainer, make_batch, validation_groups)
            robust_validation = _evaluate_perturbed(
                trainer,
                make_batch,
                validation_groups,
                seed=seed + 142,
            )
            row.update(
                {f"validation_{key}": value for key, value in validation.items()}
            )
            row.update(
                {
                    f"robust_validation_{key}": value
                    for key, value in robust_validation.items()
                }
            )
            hard_errors["action_bound_violation_count"] += int(
                validation["action_bound_violation_count"]
            )
            hard_errors["masked_action_leakage_count"] += int(
                validation["masked_action_leakage"] > 1.0e-8
            )
            score = _robust_actor_score(validation, robust_validation)
            if score < best_score * (
                1.0 - training_config.minimum_validation_score_relative_improvement
            ):
                best_score = score
                best_validation = dict(validation)
                best_robust_validation = dict(robust_validation)
                best_step = trainer.global_step
                patience = 0
                trainer.save_checkpoint(
                    output_dir / "best_checkpoint", dependencies=dependencies
                )
            else:
                patience += 1
            if patience >= training_config.early_stop_patience:
                stop_reason = "validation_advantage_weighted_timing_patience_exhausted"
                history.append(row)
                break
        history.append(row)

    final_validation = _evaluate(trainer, make_batch, validation_groups)
    final_robust_validation = _evaluate_perturbed(
        trainer,
        make_batch,
        validation_groups,
        seed=seed + 142,
    )
    final_checkpoint = trainer.save_checkpoint(
        output_dir / "final_checkpoint", dependencies=dependencies
    )
    restored = JointActorCriticTrainer.restore(
        output_dir / "final_checkpoint", expected_support=support
    )
    restored_validation = _evaluate(restored, make_batch, validation_groups)
    if restored.global_step != trainer.global_step or not _metrics_close(
        final_validation, restored_validation
    ):
        hard_errors["checkpoint_restore_mismatch_count"] += 1

    relative_improvement = max(
        0.0,
        (initial_validation["active_action_mae"] - best_validation["active_action_mae"])
        / max(initial_validation["active_action_mae"], 1.0e-8),
    )
    relative_timing_improvement = max(
        0.0,
        (initial_validation["timing_action_mae"] - best_validation["timing_action_mae"])
        / max(initial_validation["timing_action_mae"], 1.0e-8),
    )
    relative_balanced_timing_improvement = max(
        0.0,
        (
            initial_validation["balanced_timing_action_mae"]
            - best_validation["balanced_timing_action_mae"]
        )
        / max(initial_validation["balanced_timing_action_mae"], 1.0e-8),
    )
    eligible_for_shadow_review = bool(
        best_step > initial_global_step
        and relative_balanced_timing_improvement
        >= training_config.minimum_relative_action_improvement
        and best_validation["continuity_timing_action_mae"] <= 0.05
        and best_validation["new_slot_timing_action_mae"]
        < initial_validation["new_slot_timing_action_mae"]
        and best_robust_validation["continuity_timing_action_mae"] <= 0.08
        and best_robust_validation["continuity_action_mae"] <= 0.08
        and best_validation["masked_action_leakage"] == 0.0
        and best_validation["action_bound_violation_count"] == 0.0
        and support.validation_clipping_ratio <= 0.05
        and all(value == 0 for value in hard_errors.values())
    )
    manifest = {
        "schema_version": JOINT_ACTOR_TRAINING_SCHEMA,
        "stage": "roadside_joint_actor_full_offline",
        "backend": jax.default_backend(),
        "training_config": asdict(training_config),
        "support": asdict(support),
        "train_sample_count": int(len(train_indices)),
        "validation_sample_count": int(len(validation_indices)),
        "training_seeds": split_contract["training_seeds"],
        "validation_seeds": split_contract["validation_seeds"],
        "validation_strategy": split_contract["validation_strategy"],
        "validation_row_overlap_count": split_contract["validation_row_overlap_count"],
        "active_action_rows_only": split_contract["active_action_rows_only"],
        "inactive_train_row_count_excluded": split_contract[
            "inactive_train_row_count_excluded"
        ],
        "inactive_validation_row_count_excluded": split_contract[
            "inactive_validation_row_count_excluded"
        ],
        "train_active_slot_count": int(
            replay["joint_action_mask"][train_indices].sum()
        ),
        "validation_active_slot_count": int(
            replay["joint_action_mask"][validation_indices].sum()
        ),
        "train_continuity_slot_count": int(continuity_slot_mask[train_indices].sum()),
        "train_new_slot_count": int(
            (
                replay["joint_action_mask"][train_indices]
                - continuity_slot_mask[train_indices]
            ).sum()
        ),
        "validation_continuity_slot_count": int(
            continuity_slot_mask[validation_indices].sum()
        ),
        "validation_new_slot_count": int(
            (
                replay["joint_action_mask"][validation_indices]
                - continuity_slot_mask[validation_indices]
            ).sum()
        ),
        "initial_validation": initial_validation,
        "initial_robust_validation": initial_robust_validation,
        "best_validation": best_validation,
        "best_robust_validation": best_robust_validation,
        "best_step": best_step,
        "validation_selection_metric": (
            "advantage_weighted_clean_and_continuity_perturbed_balanced_timing_"
            "mae_with_unweighted_robust_regularization"
        ),
        "initial_validation_selection_score": _robust_actor_score(
            initial_validation, initial_robust_validation
        ),
        "best_validation_selection_score": best_score,
        "initial_global_step": initial_global_step,
        "performed_update_count": trainer.global_step - initial_global_step,
        "actor_initialization": initialization,
        "final_validation": final_validation,
        "final_robust_validation": final_robust_validation,
        "final_step": trainer.global_step,
        "relative_action_mae_improvement": relative_improvement,
        "relative_timing_action_mae_improvement": relative_timing_improvement,
        "relative_balanced_timing_action_mae_improvement": (
            relative_balanced_timing_improvement
        ),
        "actor_loss_semantics": (
            "separate_absolute_new_slot_and_bounded_continuity_residual_heads_"
            "balanced_slot_gaussian_priority_arrival_flexibility_plus_"
            "bernoulli_target_speed_with_continuity_noise_recovery"
        ),
        "actor_continuity_semantics": (
            "identity_stable_previous_hard_projected_joint_action_t_minus_1"
        ),
        "actor_behavior_weighting": (
            (
                "same_seed_time_return_residual_advantage"
                if training_config.advantage_baseline
                == "same_seed_time_return_residual"
                else (
                    "same_seed_local_time_bin_return_residual_advantage"
                    if training_config.advantage_baseline
                    == "same_seed_time_bin_return_residual"
                    else "normalized_episode_return_advantage"
                )
            )
            if training_config.actor_advantage_weighting
            else "uniform_over_all_hard_projected_behavior_slots"
        ),
        "advantage_audit": advantage_audit,
        "actor_credit_assignment": (
            "identity_stable_discounted_slot_local_efficiency_with_shared_safety"
        ),
        "host_memory_loading_contract": {
            "mode": "required_fields_only",
            "replay_fields": list(JOINT_ACTOR_REPLAY_FIELDS),
            "latent_fields": list(JOINT_ACTOR_LATENT_FIELDS),
            "replay_loaded_array_bytes": replay_loaded_bytes,
            "latent_loaded_array_bytes": latent_loaded_bytes,
            "released_before_jax_compilation": ["source_icv_slot_ids"],
        },
        "teacher_policy_required": False,
        "stop_reason": stop_reason,
        "stopped_early": stop_reason != "completed_requested_updates",
        "eligible_for_shadow_review": eligible_for_shadow_review,
        "approved_for_control": False,
        "hard_error_counts": hard_errors,
        "all_hard_errors_zero": all(value == 0 for value in hard_errors.values()),
        "dependencies": dependencies,
        "final_checkpoint": final_checkpoint,
        "runtime_seconds": time.monotonic() - started,
        "seed100_access_count": 0,
        "causal_source_latent": True,
        "current_action_in_source_latent_count": 0,
        "action_semantics": JOINT_ACTION_SEMANTICS,
        "vlm_guidance_nondefault_training_row_count": int(
            _nondefault_guidance_rows(replay["guidance"][train_indices])
        ),
    }
    _write_history(output_dir / "training_history.csv", history)
    (output_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    return manifest


def _initialize_joint_actor(
    trainer: JointActorCriticTrainer,
    *,
    checkpoint: Path | None,
) -> dict[str, Any]:
    if checkpoint is None:
        return {
            "mode": "random_initialization",
            "checkpoint": None,
            "checkpoint_sha256": None,
            "source_global_step": 0,
            "actor_parameters_transferred": False,
            "value_parameters_transferred": False,
            "optimizer_state_transferred": False,
        }
    source_dir = Path(checkpoint).resolve()
    source = JointActorCriticTrainer.restore(source_dir)
    if source.config != trainer.config:
        raise ValueError("Joint Actor warm-start architecture is incompatible.")
    source_manifest = json.loads(
        (source_dir / "manifest.json").read_text(encoding="utf-8")
    )
    trainer.actor_params = trainer.jax.tree.map(
        lambda value: trainer.jnp.asarray(value).copy(), source.actor_params
    )
    trainer.actor_optimizer_state = trainer.actor_optimizer.init(trainer.actor_params)
    trainer.global_step = int(source.global_step)
    return {
        "mode": "accepted_incumbent_actor_warm_start",
        "checkpoint": str(source_dir),
        "checkpoint_sha256": source_manifest["checkpoint_sha256"],
        "source_global_step": int(source.global_step),
        "actor_parameters_transferred": True,
        "value_parameters_transferred": False,
        "optimizer_state_transferred": False,
    }


def _discounted_agent_returns(
    *,
    agent_reward: np.ndarray,
    source_icv_slot_ids: np.ndarray,
    joint_action_mask: np.ndarray,
    continuation: np.ndarray,
    episode_id: np.ndarray,
    discount: float,
) -> np.ndarray:
    """Discount per-ICV rewards without coupling unrelated slot occupants."""

    rewards = np.asarray(agent_reward, np.float32)
    slot_ids = np.asarray(source_icv_slot_ids).astype(str)
    active = np.asarray(joint_action_mask, np.float32)
    continuation_values = np.asarray(continuation, np.float32).reshape(-1)
    episode_values = np.asarray(episode_id).reshape(-1)
    if (
        rewards.ndim != 2
        or slot_ids.shape != rewards.shape
        or active.shape != rewards.shape
        or continuation_values.shape != (len(rewards),)
        or episode_values.shape != (len(rewards),)
    ):
        raise ValueError("Joint Actor agent-return arrays must align.")
    if not 0.0 < discount <= 1.0:
        raise ValueError("Joint Actor agent-return discount is invalid.")
    if np.any((active != 0.0) & (active != 1.0)):
        raise ValueError("Joint Actor agent-return mask must be binary.")
    inactive = active < 0.5
    if np.any(np.abs(rewards[inactive]) > 1.0e-7):
        raise ValueError("Inactive Joint Actor slots contain agent reward.")
    if not all(
        slot_ids[row, slot] for row, slot in zip(*np.nonzero(active > 0.5), strict=True)
    ):
        raise ValueError("Active Joint Actor slots require stable vehicle IDs.")

    result = np.zeros_like(rewards, np.float32)
    ordered_episode_ids = list(dict.fromkeys(episode_values.tolist()))
    for current_episode_id in ordered_episode_ids:
        indices = np.flatnonzero(episode_values == current_episode_id)
        if not len(indices) or np.any(np.diff(indices) != 1):
            raise ValueError("Joint Actor agent-return episodes must be contiguous.")
        future_by_vehicle: dict[str, float] = {}
        for row_index in indices[::-1]:
            carry = float(discount) * float(continuation_values[row_index])
            future_by_vehicle = {
                vehicle_id: carry * value
                for vehicle_id, value in future_by_vehicle.items()
            }
            active_slots = np.flatnonzero(active[row_index] > 0.5)
            active_ids = [slot_ids[row_index, slot] for slot in active_slots]
            if len(active_ids) != len(set(active_ids)):
                raise ValueError(
                    "A Joint Actor row contains duplicate active vehicle IDs."
                )
            for slot_index, vehicle_id in zip(active_slots, active_ids, strict=True):
                value = float(rewards[row_index, slot_index]) + float(
                    future_by_vehicle.get(vehicle_id, 0.0)
                )
                result[row_index, slot_index] = value
                future_by_vehicle[vehicle_id] = value
    return result


def _normalized_slot_return_advantages(
    *,
    returns: np.ndarray,
    seed: np.ndarray,
    simulation_time: np.ndarray,
    active_slot_mask: np.ndarray,
    train_indices: np.ndarray,
    mode: str,
    time_bin_seconds: float = 1.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    values = np.asarray(returns, np.float32)
    active = np.asarray(active_slot_mask, bool)
    seeds = np.asarray(seed).reshape(-1)
    times = np.asarray(simulation_time, np.float64).reshape(-1)
    if values.ndim != 2 or active.shape != values.shape:
        raise ValueError("Joint Actor slot advantage arrays must be two-dimensional.")
    if seeds.shape != (len(values),) or times.shape != (len(values),):
        raise ValueError("Joint Actor slot advantage rows must align.")
    train = np.asarray(train_indices, np.int64).reshape(-1)
    if not len(train) or np.any(active[train].sum(axis=-1) <= 0):
        raise ValueError("Joint Actor slot advantage split contains inactive rows.")
    if not math.isfinite(time_bin_seconds) or time_bin_seconds <= 0.0:
        raise ValueError("Joint Actor advantage time bin must be positive.")

    row_indices, slot_indices = np.nonzero(active)
    flat_values = values[row_indices, slot_indices]
    flat_seeds = seeds[row_indices]
    flat_times = times[row_indices]
    train_row_lookup = np.zeros(len(values), bool)
    train_row_lookup[train] = True
    flat_train = train_row_lookup[row_indices]
    if not np.any(flat_train):
        raise ValueError("Joint Actor slot advantage split has no active slots.")

    if mode == "global_return_mean":
        centered = flat_values - float(flat_values[flat_train].mean())
        group_count = 1
        singleton_group_count = 0
    elif mode in {
        "same_seed_time_return_residual",
        "same_seed_time_bin_return_residual",
    }:
        if mode == "same_seed_time_return_residual":
            time_keys = np.rint(flat_times * 1_000.0).astype(np.int64)
        else:
            time_keys = np.floor(flat_times / float(time_bin_seconds) + 1.0e-9).astype(
                np.int64
            )
        keys = np.rec.fromarrays(
            (flat_seeds.astype(np.int64), time_keys), names=("seed", "time")
        )
        unique, inverse = np.unique(keys, return_inverse=True)
        counts = np.bincount(inverse, minlength=len(unique))
        sums = np.bincount(
            inverse,
            weights=flat_values.astype(np.float64),
            minlength=len(unique),
        )
        baselines = np.divide(
            sums,
            counts,
            out=np.zeros_like(sums),
            where=counts > 0,
        )
        centered = flat_values - baselines[inverse]
        group_count = int(np.count_nonzero(counts))
        singleton_group_count = int(np.count_nonzero(counts == 1))
    else:
        raise ValueError("Joint Actor advantage baseline is invalid.")

    scale = max(float(centered[flat_train].std()), 1.0e-6)
    normalized_flat = (centered / scale).astype(np.float32)
    normalized = np.zeros_like(values, np.float32)
    normalized[row_indices, slot_indices] = normalized_flat
    return normalized, {
        "mode": mode,
        "credit_assignment": "identity_stable_slot_local_return",
        "scale": scale,
        "group_count": group_count,
        "singleton_group_count": singleton_group_count,
        "time_bin_seconds": (
            float(time_bin_seconds)
            if mode == "same_seed_time_bin_return_residual"
            else None
        ),
        "train_active_slot_count": int(np.count_nonzero(flat_train)),
        "nonzero_train_advantage_fraction": float(
            np.mean(np.abs(normalized_flat[flat_train]) > 1.0e-6)
        ),
        "return_time_correlation_before": _finite_correlation(
            flat_values[flat_train], flat_times[flat_train]
        ),
        "advantage_time_correlation_after": _finite_correlation(
            normalized_flat[flat_train], flat_times[flat_train]
        ),
    }


def _normalized_return_advantages(
    *,
    returns: np.ndarray,
    seed: np.ndarray,
    simulation_time: np.ndarray,
    active_rows: np.ndarray,
    train_indices: np.ndarray,
    mode: str,
    time_bin_seconds: float = 1.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    values = np.asarray(returns, np.float32).reshape(-1)
    seeds = np.asarray(seed).reshape(-1)
    times = np.asarray(simulation_time, np.float64).reshape(-1)
    active = np.asarray(active_rows, bool).reshape(-1)
    if not (values.shape == seeds.shape == times.shape == active.shape):
        raise ValueError("Joint Actor advantage arrays must align.")
    train = np.asarray(train_indices, np.int64).reshape(-1)
    if not len(train) or np.any(~active[train]):
        raise ValueError("Joint Actor advantage split contains inactive rows.")
    if not math.isfinite(time_bin_seconds) or time_bin_seconds <= 0.0:
        raise ValueError("Joint Actor advantage time bin must be positive.")

    if mode == "global_return_mean":
        centered = values - float(values[train].mean())
        group_count = 1
        singleton_group_count = 0
    elif mode == "same_seed_time_return_residual":
        time_ticks = np.rint(times * 1_000.0).astype(np.int64)
        keys = np.rec.fromarrays(
            (seeds.astype(np.int64), time_ticks), names=("seed", "time")
        )
        _unique, inverse = np.unique(keys, return_inverse=True)
        active_groups = inverse[active]
        counts = np.bincount(active_groups, minlength=len(_unique))
        sums = np.bincount(
            active_groups,
            weights=values[active].astype(np.float64),
            minlength=len(_unique),
        )
        baselines = np.divide(
            sums,
            counts,
            out=np.zeros_like(sums),
            where=counts > 0,
        )
        centered = np.zeros_like(values)
        centered[active] = values[active] - baselines[inverse[active]]
        group_count = int(np.count_nonzero(counts))
        singleton_group_count = int(np.count_nonzero(counts == 1))
    elif mode == "same_seed_time_bin_return_residual":
        time_bins = np.floor(times / float(time_bin_seconds) + 1.0e-9).astype(np.int64)
        keys = np.rec.fromarrays(
            (seeds.astype(np.int64), time_bins), names=("seed", "time_bin")
        )
        _unique, inverse = np.unique(keys, return_inverse=True)
        active_groups = inverse[active]
        counts = np.bincount(active_groups, minlength=len(_unique))
        sums = np.bincount(
            active_groups,
            weights=values[active].astype(np.float64),
            minlength=len(_unique),
        )
        baselines = np.divide(
            sums,
            counts,
            out=np.zeros_like(sums),
            where=counts > 0,
        )
        centered = np.zeros_like(values)
        centered[active] = values[active] - baselines[inverse[active]]
        group_count = int(np.count_nonzero(counts))
        singleton_group_count = int(np.count_nonzero(counts == 1))
    else:
        raise ValueError("Joint Actor advantage baseline is invalid.")

    scale = max(float(centered[train].std()), 1.0e-6)
    normalized = (centered / scale).astype(np.float32)
    before = _finite_correlation(values[train], times[train])
    after = _finite_correlation(normalized[train], times[train])
    return normalized, {
        "mode": mode,
        "scale": scale,
        "group_count": group_count,
        "singleton_group_count": singleton_group_count,
        "time_bin_seconds": (
            float(time_bin_seconds)
            if mode == "same_seed_time_bin_return_residual"
            else None
        ),
        "nonzero_train_advantage_fraction": float(
            np.mean(np.abs(normalized[train]) > 1.0e-6)
        ),
        "return_time_correlation_before": before,
        "advantage_time_correlation_after": after,
    }


def _finite_correlation(left: np.ndarray, right: np.ndarray) -> float:
    if (
        len(left) < 2
        or float(np.std(left)) <= 1.0e-12
        or float(np.std(right)) <= 1.0e-12
    ):
        return 0.0
    value = float(np.corrcoef(left, right)[0, 1])
    return value if math.isfinite(value) else 0.0


def _validate_manifests(
    replay_manifest: Mapping[str, Any], latent_manifest: Mapping[str, Any]
) -> None:
    checks = {
        "joint_replay_schema": replay_manifest.get("schema_version")
        == JOINT_REPLAY_SCHEMA,
        "joint_latent_schema": latent_manifest.get("schema_version")
        == LATENT_SCHEMA_JOINT,
        "action_key": replay_manifest.get("action_key") == "joint_action"
        and latent_manifest.get("action_key") == "joint_action",
        "action_semantics": replay_manifest.get("action_semantics")
        == JOINT_ACTION_SEMANTICS
        and latent_manifest.get("action_semantics") == JOINT_ACTION_SEMANTICS,
        "causal_posterior": replay_manifest.get("posterior_action_semantics")
        == JOINT_POSTERIOR_ACTION_SEMANTICS
        and latent_manifest.get("posterior_action_semantics")
        == JOINT_POSTERIOR_ACTION_SEMANTICS,
        "no_current_action_leakage": int(
            replay_manifest.get("current_action_in_source_latent_count", -1)
        )
        == 0
        and int(latent_manifest.get("current_action_in_source_latent_count", -1)) == 0,
        "replay_hash": latent_manifest.get("replay_sha256")
        == replay_manifest.get("replay_sha256"),
        "seed100_absent": int(replay_manifest.get("seed100_access_count", -1)) == 0
        and int(latent_manifest.get("seed100_access_count", -1)) == 0,
        "stable_vehicle_ids": bool(replay_manifest.get("contains_stable_vehicle_ids"))
        and bool(latent_manifest.get("contains_stable_vehicle_ids")),
        "slot_local_agent_reward": bool(replay_manifest.get("contains_agent_reward"))
        and replay_manifest.get("agent_reward_key") == "agent_reward"
        and bool(replay_manifest.get("agent_reward_semantics")),
        "vlm_guidance": bool(latent_manifest.get("contains_vlm_guidance")),
    }
    if not all(checks.values()):
        raise ValueError(f"Joint Actor artifact contract failed: {checks}")


def _validate_row_alignment(
    replay: Mapping[str, np.ndarray],
    latent: Mapping[str, np.ndarray],
    replay_manifest: Mapping[str, Any],
) -> None:
    # The latent manifest is cryptographically bound to the Replay payload. A
    # monotonic source-row index plus these compact identity fields is sufficient
    # to validate row alignment without loading duplicated multi-gigabyte ID
    # matrices from both NPZ files.
    equal_fields = ("seed", "episode_id")
    missing = sorted(
        key
        for key in ("latent", "simulation_time", "source_row_index", *equal_fields)
        if key not in latent
    )
    if missing:
        raise ValueError(f"Joint latent is missing aligned fields: {missing}")
    if len(latent["latent"]) != len(replay["reward"]):
        raise ValueError("Joint latent and Replay row counts differ.")
    for key in equal_fields:
        if not np.array_equal(latent[key], replay[key]):
            raise ValueError(f"Joint latent row alignment differs for {key}.")
    if not np.allclose(
        latent["simulation_time"], replay["simulation_time"], atol=1.0e-6
    ):
        raise ValueError("Joint latent simulation times do not align with Replay.")
    if not np.array_equal(
        latent["source_row_index"], np.arange(len(replay["reward"]), dtype=np.int64)
    ):
        raise ValueError("Joint latent source row indices are invalid.")
    observed = set(int(value) for value in np.unique(replay["seed"]))
    expected = set(int(value) for value in replay_manifest.get("episode_seeds", ()))
    if not expected:
        expected = set(int(value) for value in replay_manifest.get("train_seeds", ()))
        validation_seed = replay_manifest.get("validation_seed")
        if validation_seed is not None:
            expected.add(int(validation_seed))
    if observed != expected or 100 in observed:
        raise ValueError(
            f"Joint Actor Replay seed split is invalid: observed={observed} "
            f"expected={expected}"
        )
    if not np.isfinite(latent["latent"]).all():
        raise ValueError("Joint latent contains NaN or Inf.")


def _payload_path(
    manifest: Mapping[str, Any], key: str, parent: Path, default_name: str
) -> Path:
    value = manifest.get(key)
    candidates: list[Path] = []
    if value:
        path = Path(str(value))
        candidates.extend((path, Path.cwd() / path, parent / path.name))
    candidates.append(parent / default_name)
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(f"Could not resolve {key}: {candidates}")


def _load_npz_arrays(
    path: Path,
    fields: tuple[str, ...],
    *,
    artifact_name: str,
) -> tuple[dict[str, np.ndarray], int]:
    """Load only arrays consumed by one training stage.

    Joint Replay intentionally retains rich audit tensors and fixed-width vehicle
    IDs. Loading every NPZ member makes host memory scale with unrelated audit
    data, so callers must declare their exact field contract here.
    """

    with np.load(path, allow_pickle=False) as source:
        missing = sorted(set(fields) - set(source.files))
        if missing:
            raise ValueError(f"{artifact_name} is missing required fields: {missing}")
        arrays = {key: np.asarray(source[key]) for key in fields}
    return arrays, int(sum(array.nbytes for array in arrays.values()))


def _value_support(
    train: np.ndarray,
    validation: np.ndarray,
    *,
    margin: float,
    source_seeds: tuple[int, ...] = (7, 13, 21),
) -> RoadsideValueSupport:
    transformed = np.sign(train) * np.log1p(np.abs(train))
    lower = float(transformed.min() - margin)
    upper = float(transformed.max() + margin)
    raw_lower = -math.expm1(abs(lower)) if lower < 0.0 else math.expm1(lower)
    raw_upper = -math.expm1(abs(upper)) if upper < 0.0 else math.expm1(upper)
    return RoadsideValueSupport(
        lower,
        upper,
        source="joint_gradient_rows_discounted_episode_return",
        source_seeds=source_seeds,
        validation_clipping_ratio=float(
            np.mean((validation < raw_lower) | (validation > raw_upper))
        ),
    )


def _actor_split_indices(
    replay: Mapping[str, np.ndarray],
    manifest: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    training_seeds = tuple(
        int(value) for value in manifest.get("train_seeds", (7, 13, 21))
    )
    validation_seed = manifest.get("validation_seed", 42)
    if validation_seed is not None:
        train = np.flatnonzero(np.isin(replay["seed"], training_seeds))
        validation = np.flatnonzero(replay["seed"] == int(validation_seed))
        validation_seeds = [int(validation_seed)]
        strategy = "independent_seed"
    else:
        train_rows: list[int] = []
        validation_rows: list[int] = []
        for episode_id in sorted(
            int(value) for value in np.unique(replay["episode_id"])
        ):
            episode = np.flatnonzero(replay["episode_id"] == episode_id)
            if not len(episode) or np.any(np.diff(episode) != 1):
                raise ValueError("Joint Actor Replay episodes must be contiguous.")
            validation_count = max(1, int(round(len(episode) * 0.1)))
            split = len(episode) - validation_count
            if split <= 0:
                raise ValueError(
                    "Joint Actor episode is too short for tail validation."
                )
            train_rows.extend(episode[:split].tolist())
            validation_rows.extend(episode[split:].tolist())
        train = np.asarray(train_rows, np.int64)
        validation = np.asarray(validation_rows, np.int64)
        validation_seeds = []
        strategy = "per_episode_tail_10_percent"
    active_rows = (
        np.asarray(replay["joint_action_mask"], np.float32).sum(axis=-1) > 0.5
        if "joint_action_mask" in replay
        else np.ones(len(replay["seed"]), bool)
    )
    unfiltered_train_count = len(train)
    unfiltered_validation_count = len(validation)
    train = train[active_rows[train]]
    validation = validation[active_rows[validation]]
    overlap = int(len(np.intersect1d(train, validation)))
    if overlap:
        raise RuntimeError("Joint Actor validation rows entered gradient split.")
    return (
        train,
        validation,
        {
            "training_seeds": list(training_seeds),
            "validation_seeds": validation_seeds,
            "validation_strategy": strategy,
            "validation_row_overlap_count": overlap,
            "active_action_rows_only": True,
            "inactive_train_row_count_excluded": unfiltered_train_count - len(train),
            "inactive_validation_row_count_excluded": (
                unfiltered_validation_count - len(validation)
            ),
        },
    )


def _causal_continuity_inputs(
    replay: Mapping[str, np.ndarray],
    *,
    maximum_icvs: int,
    planning_horizon_seconds: float = 30.0,
) -> tuple[np.ndarray, np.ndarray]:
    previous_action = np.asarray(replay["previous_joint_action"], np.float32)
    current_slot_ids = np.asarray(replay["source_icv_slot_ids"]).astype(
        "U96", copy=False
    )
    is_first = np.asarray(replay["is_first"], bool).reshape(-1)
    episode_id = np.asarray(replay["episode_id"], np.int64).reshape(-1)
    current_mask = np.asarray(replay["joint_action_mask"], np.float32)
    current_action = np.asarray(replay["joint_action"], np.float32)
    simulation_time = np.asarray(replay["simulation_time"], np.float64).reshape(-1)
    expected_action_shape = (len(episode_id), maximum_icvs * 4)
    expected_slot_shape = (len(episode_id), maximum_icvs)
    if (
        previous_action.shape != expected_action_shape
        or current_slot_ids.shape != expected_slot_shape
        or current_mask.shape != expected_slot_shape
    ):
        raise ValueError("Joint Actor continuity source shapes are invalid.")
    continuity_mask = np.zeros(expected_slot_shape, np.float32)
    continuity_action = np.zeros(expected_action_shape, np.float32)
    previous_rows = previous_action.reshape(len(episode_id), maximum_icvs, 4)
    continuity_rows = continuity_action.reshape(len(episode_id), maximum_icvs, 4)
    current_rows = current_action.reshape(len(episode_id), maximum_icvs, 4)
    for index in range(len(episode_id)):
        if is_first[index]:
            if np.any(previous_rows[index] != 0.0):
                raise ValueError("First Joint Actor row has a previous action.")
            continue
        if index == 0 or episode_id[index - 1] != episode_id[index]:
            raise ValueError("Joint Actor episode boundary lacks is_first.")
        if not np.array_equal(previous_rows[index], current_rows[index - 1]):
            raise ValueError(
                "Joint Actor previous action does not equal prior executed action."
            )
        same_identity = (current_slot_ids[index] != "") & (
            current_slot_ids[index] == current_slot_ids[index - 1]
        )
        continuity_mask[index] = np.asarray(
            same_identity
            & (current_mask[index - 1] > 0.5)
            & (current_mask[index] > 0.5),
            np.float32,
        )
        elapsed = float(simulation_time[index] - simulation_time[index - 1])
        if elapsed <= 0.0:
            raise ValueError("Joint Actor Replay time did not advance.")
        continuity_rows[index] = previous_rows[index]
        continuity_rows[index, :, 1] = np.maximum(
            continuity_rows[index, :, 1] - elapsed / planning_horizon_seconds,
            0.0,
        )
        continuity_rows[index] *= continuity_mask[index, :, None]
    return continuity_action, continuity_mask


def _fixed_groups(
    indices: np.ndarray, *, batch_size: int, maximum_batches: int, seed: int
) -> tuple[np.ndarray, ...]:
    selected = np.random.default_rng(seed).permutation(indices)[
        : batch_size * maximum_batches
    ]
    usable = len(selected) - len(selected) % batch_size
    return tuple(
        selected[offset : offset + batch_size]
        for offset in range(0, usable, batch_size)
    )


def _evaluate(
    trainer: Any,
    make_batch: Any,
    groups: tuple[np.ndarray, ...],
) -> dict[str, float]:
    rows = [trainer.evaluate(make_batch(group)) for group in groups]
    return {key: float(np.mean([row[key] for row in rows])) for key in rows[0]}


def _evaluate_perturbed(
    trainer: Any,
    make_batch: Any,
    groups: tuple[np.ndarray, ...],
    *,
    seed: int,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    rows = [
        trainer.evaluate(make_batch(group, perturb_continuity=True, batch_rng=rng))
        for group in groups
    ]
    return {key: float(np.mean([row[key] for row in rows])) for key in rows[0]}


def _robust_actor_score(
    clean: Mapping[str, float], robust: Mapping[str, float]
) -> float:
    # Select for high-return behavior first. Unweighted robust terms remain as
    # a regularizer so advantage weighting cannot hide continuity or field drift.
    return float(
        0.35 * clean["advantage_weighted_balanced_timing_action_mae"]
        + 0.40 * robust["advantage_weighted_balanced_timing_action_mae"]
        + 0.15 * robust["balanced_timing_action_mae"]
        + 0.10 * robust["balanced_action_mae"]
    )


def _metrics_close(left: Mapping[str, float], right: Mapping[str, float]) -> bool:
    return set(left) == set(right) and all(
        math.isclose(
            float(left[key]), float(right[key]), rel_tol=1.0e-7, abs_tol=1.0e-7
        )
        for key in left
    )


def _nondefault_guidance_rows(guidance: np.ndarray) -> int:
    default = np.asarray([0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0])
    return int(np.count_nonzero(np.any(np.abs(guidance - default) > 1.0e-6, axis=1)))


def _write_history(path: Path, rows: list[Mapping[str, Any]]) -> None:
    if not rows:
        return
    fields = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
