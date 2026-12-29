from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np

from src.agents.roadside.actor_critic import RoadsideValueSupport
from src.agents.roadside.reservation_actor_critic import (
    ReservationActorCriticBatch,
    ReservationActorCriticConfig,
    ReservationActorCriticTrainer,
)
from src.agents.roadside.reservation_replay import (
    RESERVATION_ACTOR_REPLAY_SCHEMA,
)


@dataclass(frozen=True)
class ReservationActorTrainingConfig:
    updates: int = 2000
    batch_size: int = 64
    evaluation_interval: int = 50
    validation_batches: int = 8
    early_stop_patience: int = 10
    support_margin: float = 0.1

    def __post_init__(self) -> None:
        if min(
            self.updates,
            self.batch_size,
            self.evaluation_interval,
            self.validation_batches,
            self.early_stop_patience,
        ) <= 0:
            raise ValueError("Reservation Actor training dimensions must be positive.")
        if self.support_margin < 0.0:
            raise ValueError("Reservation value support margin must be non-negative.")


def train_reservation_actor_offline(
    *,
    replay_dir: Path,
    output_dir: Path,
    training_config: ReservationActorTrainingConfig,
    seed: int = 7,
) -> dict[str, Any]:
    import jax

    if jax.default_backend() != "gpu":
        raise RuntimeError(
            f"Formal Reservation Actor training requires GPU, got {jax.default_backend()}."
        )
    replay_dir = Path(replay_dir)
    manifest = json.loads(
        (replay_dir / "manifest.json").read_text(encoding="utf-8")
    )
    if manifest.get("schema_version") != RESERVATION_ACTOR_REPLAY_SCHEMA:
        raise ValueError("Reservation Actor replay schema is incompatible.")
    if int(manifest.get("seed100_access_count", -1)) != 0:
        raise RuntimeError("seed100 is forbidden during Reservation Actor training.")
    replay_path = Path(manifest["replay_path"])
    if not replay_path.is_file():
        replay_path = replay_dir / replay_path.name
    with np.load(replay_path, allow_pickle=False) as archive:
        replay = {key: np.asarray(archive[key]) for key in archive.files}
    actionable = replay["action_mask"].sum(axis=-1) > 1
    train_indices = np.flatnonzero(
        np.isin(replay["seed"], (7, 13, 21)) & actionable
    )
    validation_indices = np.flatnonzero((replay["seed"] == 42) & actionable)
    if len(train_indices) < training_config.batch_size or len(validation_indices) < (
        training_config.batch_size
    ):
        raise ValueError("Reservation Actor train/validation split is too small.")
    targets = np.asarray(replay["plan_return"], np.float32)
    counterfactual_supervision = (
        manifest.get("supervision_semantics")
        == "argmax_same_state_counterfactual_candidate_return"
    )
    support = _value_support(
        targets[train_indices],
        targets[validation_indices],
        margin=training_config.support_margin,
    )
    mean = float(targets[train_indices].mean())
    standard_deviation = max(float(targets[train_indices].std()), 1.0e-6)
    advantages = (
        np.ones_like(targets, np.float32)
        if counterfactual_supervision
        else ((targets - mean) / standard_deviation).astype(np.float32)
    )
    trainer = ReservationActorCriticTrainer(
        ReservationActorCriticConfig(
            latent_dimension=int(replay["latent"].shape[-1]),
            candidate_feature_dimension=int(replay["candidate_features"].shape[-1]),
        ),
        support,
        seed=seed,
    )
    rng = np.random.default_rng(seed)
    validation_groups = _fixed_groups(
        validation_indices,
        batch_size=training_config.batch_size,
        maximum_batches=training_config.validation_batches,
        seed=seed + 42,
    )

    def make_batch(indices: np.ndarray) -> ReservationActorCriticBatch:
        return ReservationActorCriticBatch(
            replay["latent"][indices],
            np.zeros((len(indices), 8), np.float32),
            replay["candidate_features"][indices],
            replay["action_mask"][indices],
            replay["selected_action"][indices],
            targets[indices],
            advantages[indices],
        )

    initial_validation = _evaluate(trainer, make_batch, validation_groups)
    best_validation = dict(initial_validation)
    best_score = float(initial_validation["raw_value_mae"])
    best_action_accuracy = float(
        initial_validation["multi_choice_behavior_action_accuracy"]
    )
    best_step = 0
    validation_improved = False
    patience = 0
    history: list[dict[str, Any]] = []
    hard_errors = {
        "seed42_gradient_access_count": 0,
        "seed100_access_count": 0,
        "illegal_action_count": 0,
        "nan_inf_count": 0,
        "sumo_access_count": 0,
        "checkpoint_restore_mismatch_count": 0,
        "cpu_fallback_count": 0,
    }
    dependencies = {
        "reservation_replay": str(manifest["replay_sha256"]),
        "roadside_world_model": str(manifest["world_model_checkpoint_sha256"]),
        "roadside_latent": str(manifest["latent_sha256"]),
        "candidate_feature_schema": str(manifest["candidate_feature_schema"]),
        "posterior_action_semantics": str(manifest["posterior_action_semantics"]),
        "world_model_compatible_replay_transfer": str(
            bool(manifest.get("world_model_compatible_replay_transfer", False))
        ),
    }
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    stop_reason = "completed_requested_updates"
    for update in range(1, training_config.updates + 1):
        selected = rng.choice(
            train_indices, size=training_config.batch_size, replace=True
        )
        metrics = trainer.update(make_batch(selected))
        hard_errors["illegal_action_count"] += int(
            metrics["illegal_action_probability"] != 0.0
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
            row.update(
                {f"validation_{key}": value for key, value in validation.items()}
            )
            score = float(validation["raw_value_mae"])
            action_accuracy = float(
                validation["multi_choice_behavior_action_accuracy"]
            )
            action_improved = action_accuracy > best_action_accuracy + 0.005
            value_improved = score < best_score * 0.995
            if (
                (counterfactual_supervision and action_improved)
                or (
                    not counterfactual_supervision
                    and value_improved
                )
                or (
                    counterfactual_supervision
                    and math.isclose(
                        action_accuracy, best_action_accuracy, abs_tol=0.005
                    )
                    and value_improved
                )
            ):
                best_score = score
                best_action_accuracy = action_accuracy
                best_validation = dict(validation)
                best_step = trainer.global_step
                validation_improved = True
                patience = 0
                trainer.save_checkpoint(
                    output_dir / "best_checkpoint", dependencies=dependencies
                )
            else:
                patience += 1
            if patience >= training_config.early_stop_patience:
                stop_reason = "validation_value_mae_patience_exhausted"
                history.append(row)
                break
        history.append(row)
    final_validation = _evaluate(trainer, make_batch, validation_groups)
    trainer.save_checkpoint(output_dir / "final_checkpoint", dependencies=dependencies)
    if not (output_dir / "best_checkpoint/manifest.json").is_file():
        best_step = trainer.global_step
        best_validation = dict(final_validation)
        trainer.save_checkpoint(
            output_dir / "best_checkpoint", dependencies=dependencies
        )
    restored = ReservationActorCriticTrainer.restore(
        output_dir / "final_checkpoint", expected_support=support
    )
    restored_validation = _evaluate(restored, make_batch, validation_groups)
    if restored.global_step != trainer.global_step or not _metrics_close(
        final_validation, restored_validation
    ):
        hard_errors["checkpoint_restore_mismatch_count"] += 1
    result = {
        "schema_version": "reservation_actor_full_offline_v1",
        "stage": "reservation_actor_full_offline",
        "backend": jax.default_backend(),
        "training_config": asdict(training_config),
        "support": asdict(support),
        "train_sample_count": int(len(train_indices)),
        "validation_sample_count": int(len(validation_indices)),
        "training_sample_filter": "two_or_more_distinct_feasible_candidates",
        "actor_supervision": (
            "optimal_counterfactual_candidate_cross_entropy"
            if counterfactual_supervision
            else "advantage_weighted_executed_behavior"
        ),
        "single_candidate_states_are_resolved_by_action_mask": True,
        "initial_validation": initial_validation,
        "best_validation": best_validation,
        "best_step": best_step,
        "final_validation": final_validation,
        "final_step": trainer.global_step,
        "stop_reason": stop_reason,
        "stopped_early": stop_reason != "completed_requested_updates",
        "eligible_for_control_review": bool(
            validation_improved
            and (
                not counterfactual_supervision
                or best_validation[
                    "multi_choice_behavior_action_accuracy"
                ]
                >= max(
                    0.60,
                    initial_validation[
                        "multi_choice_behavior_action_accuracy"
                    ]
                    + 0.02,
                )
            )
            and best_validation["illegal_action_probability"] == 0.0
            and support.validation_clipping_ratio <= 0.05
            and all(value == 0 for value in hard_errors.values())
        ),
        "approved_for_control": False,
        "hard_error_counts": hard_errors,
        "all_hard_errors_zero": all(value == 0 for value in hard_errors.values()),
        "dependencies": dependencies,
        "runtime_seconds": time.monotonic() - start,
        "seed100_access_count": 0,
        "causal_source_latent": True,
        "current_reservation_action_in_source_latent_count": 0,
        "validation_improved_at_least_half_percent": validation_improved,
    }
    _write_history(output_dir / "training_history.csv", history)
    (output_dir / "run_manifest.json").write_text(
        json.dumps(result, indent=2, sort_keys=True), encoding="utf-8"
    )
    return result


def _value_support(
    train: np.ndarray, validation: np.ndarray, *, margin: float
) -> RoadsideValueSupport:
    transformed = np.sign(train) * np.log1p(np.abs(train))
    lower = float(transformed.min() - margin)
    upper = float(transformed.max() + margin)
    raw_lower = -math.expm1(abs(lower)) if lower < 0.0 else math.expm1(lower)
    raw_upper = -math.expm1(abs(upper)) if upper < 0.0 else math.expm1(upper)
    validation_clipping = float(
        np.mean((validation < raw_lower) | (validation > raw_upper))
    )
    return RoadsideValueSupport(
        lower,
        upper,
        source="train_seeds_7_13_21_reservation_25_step_return",
        validation_clipping_ratio=validation_clipping,
    )


def _fixed_groups(
    indices: np.ndarray, *, batch_size: int, maximum_batches: int, seed: int
) -> tuple[np.ndarray, ...]:
    selected = np.random.default_rng(seed).permutation(indices)[
        : batch_size * maximum_batches
    ]
    return tuple(
        selected[offset : min(offset + batch_size, len(selected))]
        for offset in range(0, len(selected), batch_size)
    )


def _evaluate(
    trainer: ReservationActorCriticTrainer,
    make_batch: Any,
    groups: tuple[np.ndarray, ...],
) -> dict[str, float]:
    values = [
        (trainer.evaluate(make_batch(indices)), len(indices)) for indices in groups
    ]
    sample_count = sum(count for _metrics, count in values)
    return {
        key: (
            float(sum(metrics[key] for metrics, _count in values))
            if key.endswith("_sample_count")
            else float(
                sum(metrics[key] * count for metrics, count in values)
                / sample_count
            )
        )
        for key in values[0][0]
    }


def _metrics_close(left: dict[str, float], right: dict[str, float]) -> bool:
    return all(
        math.isclose(left[key], right[key], rel_tol=1.0e-6, abs_tol=1.0e-6)
        for key in left
    )


def _write_history(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fields = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
