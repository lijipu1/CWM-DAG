from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import time
from typing import Any, Mapping

import numpy as np

from src.models.diffusion_dataset import load_diffusion_dataset
from src.models.diffusion_jax import JAXConditionalDiffusionTrainer, JAXDiffusionConfig


@dataclass(frozen=True)
class DiffusionOfflineTrainingConfig:
    updates: int = 2000
    batch_size: int = 16
    evaluation_interval: int = 50
    validation_batches: int = 8
    early_stop_patience: int = 8
    minimum_relative_improvement: float = 0.005
    counterfactual_batch_fraction: float | None = None

    def __post_init__(self) -> None:
        if min(
            self.updates,
            self.batch_size,
            self.evaluation_interval,
            self.validation_batches,
            self.early_stop_patience,
        ) <= 0:
            raise ValueError("Diffusion training dimensions must be positive.")
        if not 0.0 <= self.minimum_relative_improvement < 1.0:
            raise ValueError("minimum_relative_improvement must be in [0, 1).")
        if self.counterfactual_batch_fraction is not None and not (
            0.0 < self.counterfactual_batch_fraction < 1.0
        ):
            raise ValueError("counterfactual_batch_fraction must be in (0, 1).")


def train_diffusion_full_offline(
    *,
    dataset_path: Path,
    output_dir: Path,
    model_config: JAXDiffusionConfig,
    training_config: DiffusionOfflineTrainingConfig,
    seed: int = 7,
    resume_checkpoint: Path | None = None,
) -> dict[str, Any]:
    import jax

    if jax.default_backend() != "gpu":
        raise RuntimeError(f"Formal Diffusion training requires GPU, got {jax.default_backend()}.")
    dataset = load_diffusion_dataset(dataset_path, model_config)
    audit = dataset.audit()
    if not audit["approved_for_candidate_phase_risk_training"]:
        raise RuntimeError(
            "Only reviewed candidate-phase or reservation-plan data may train Diffusion."
        )
    if audit["seed100_access_count"] != 0:
        raise RuntimeError("seed100 is forbidden during Diffusion development.")
    trainer = (
        JAXConditionalDiffusionTrainer.restore(resume_checkpoint)
        if resume_checkpoint is not None
        else JAXConditionalDiffusionTrainer(model_config, seed=seed)
    )
    if trainer.config != model_config:
        if not _objective_override_compatible(trainer.config, model_config):
            raise ValueError(
                "Resume checkpoint Diffusion config does not match the requested config."
            )
        trainer.config = model_config
        trainer._update = trainer.jax.jit(trainer._build_update())
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    validation_groups = _training_or_validation_groups(
        dataset=dataset,
        indices=dataset.validation_indices,
        batch_size=training_config.batch_size,
        maximum_batches=training_config.validation_batches,
        seed=seed + 42,
        counterfactual_fraction=training_config.counterfactual_batch_fraction,
        require_counterfactual_pairs=model_config.paired_effect_loss_weight > 0.0,
    )
    # Keep both validation rows and diffusion perturbations fixed. Changing the
    # evaluation noise at every checkpoint makes random noise variance look like
    # model improvement and invalidates best-checkpoint/early-stop selection.
    validation_noise_seed = seed + 1000
    initial_validation = _evaluate_groups(
        trainer, dataset, validation_groups, seed=validation_noise_seed
    )
    validation_selection_metric = (
        "objective_loss"
        if model_config.paired_effect_loss_weight > 0.0
        else "noise_prediction_loss"
    )
    best_loss = float(initial_validation[validation_selection_metric])
    best_step = trainer.global_step
    best_validation = dict(initial_validation)
    evaluations_without_improvement = 0
    history: list[dict[str, Any]] = []
    start = time.monotonic()
    start_step = trainer.global_step
    stop_reason = "completed_requested_updates"
    hard_errors = {
        "seed42_gradient_access_count": 0,
        "seed100_access_count": 0,
        "sumo_access_count": 0,
        "world_model_update_count": 0,
        "actor_update_count": 0,
        "nan_inf_count": 0,
        "checkpoint_restore_mismatch_count": 0,
        "cpu_fallback_count": 0,
    }
    dependencies = {
        "source_sha256": dataset.source_sha256,
        "train_seeds": [7, 13, 21],
        "validation_seed": 42,
    }
    for local_update in range(1, training_config.updates + 1):
        selected = _sample_training_batch(
            dataset=dataset,
            indices=dataset.train_indices,
            batch_size=training_config.batch_size,
            rng=rng,
            counterfactual_fraction=training_config.counterfactual_batch_fraction,
            require_counterfactual_pairs=model_config.paired_effect_loss_weight > 0.0,
        )
        train_metrics = trainer.update(dataset.batch(selected))
        if not all(_finite(value) for value in train_metrics.values()):
            hard_errors["nan_inf_count"] += 1
            stop_reason = "non_finite_training_metric"
            break
        row: dict[str, Any] = {
            "global_step": trainer.global_step,
            **{f"train_{key}": value for key, value in train_metrics.items()},
        }
        due = local_update == 1 or local_update % training_config.evaluation_interval == 0
        due = due or local_update == training_config.updates
        if due:
            validation = _evaluate_groups(
                trainer, dataset, validation_groups, seed=validation_noise_seed
            )
            row.update({f"validation_{key}": value for key, value in validation.items()})
            loss = float(validation[validation_selection_metric])
            improvement_threshold = best_loss * (1.0 - training_config.minimum_relative_improvement)
            if loss < improvement_threshold:
                best_loss = loss
                best_step = trainer.global_step
                best_validation = dict(validation)
                evaluations_without_improvement = 0
                trainer.save_checkpoint(output_dir / "best_checkpoint", dataset_metadata=dependencies)
            else:
                evaluations_without_improvement += 1
            if evaluations_without_improvement >= training_config.early_stop_patience:
                stop_reason = "validation_noise_loss_patience_exhausted"
                history.append(row)
                break
        history.append(row)
    final_validation = _evaluate_groups(
        trainer, dataset, validation_groups, seed=validation_noise_seed
    )
    final_checkpoint = trainer.save_checkpoint(
        output_dir / "final_checkpoint", dataset_metadata=dependencies
    )
    if not (output_dir / "best_checkpoint" / "manifest.json").is_file():
        best_step = trainer.global_step
        best_validation = dict(final_validation)
        trainer.save_checkpoint(output_dir / "best_checkpoint", dataset_metadata=dependencies)
    restored = JAXConditionalDiffusionTrainer.restore(output_dir / "final_checkpoint")
    restored_validation = _evaluate_groups(
        restored, dataset, validation_groups, seed=validation_noise_seed
    )
    if restored.global_step != trainer.global_step or not _metrics_close(
        final_validation, restored_validation
    ):
        hard_errors["checkpoint_restore_mismatch_count"] += 1
    initial_loss = float(initial_validation[validation_selection_metric])
    relative_improvement = (initial_loss - best_loss) / max(abs(initial_loss), 1e-8)
    manifest = {
        "schema_version": "roadside_diffusion_full_offline_v1",
        "stage": "roadside_diffusion_full_offline",
        "backend": jax.default_backend(),
        "model_config": asdict(model_config),
        "training_config": asdict(training_config),
        "validation_noise_seed": validation_noise_seed,
        "validation_selection_metric": validation_selection_metric,
        "fixed_validation_perturbations": True,
        "dataset": audit,
        "start_step": start_step,
        "final_step": trainer.global_step,
        "completed_updates": trainer.global_step - start_step,
        "stopped_early": stop_reason != "completed_requested_updates",
        "stop_reason": stop_reason,
        "initial_validation": initial_validation,
        "best_validation": best_validation,
        "best_step": best_step,
        "final_validation": final_validation,
        "relative_validation_improvement": relative_improvement,
        "eligible_for_control_review": bool(
            relative_improvement >= training_config.minimum_relative_improvement
            and all(value == 0 for value in hard_errors.values())
        ),
        "approved_for_control": False,
        "control_approval_requires_collision_calibration": True,
        "hard_error_counts": hard_errors,
        "all_hard_errors_zero": all(value == 0 for value in hard_errors.values()),
        "final_checkpoint": final_checkpoint,
        "runtime_seconds": time.monotonic() - start,
        "seed100_access_count": 0,
    }
    _write_history(output_dir / "training_history.csv", history)
    (output_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    return manifest


def _fixed_validation_groups(
    indices: np.ndarray, *, batch_size: int, maximum_batches: int, seed: int
) -> tuple[np.ndarray, ...]:
    if len(indices) < batch_size:
        raise ValueError("Validation split is smaller than one batch.")
    rng = np.random.default_rng(seed)
    selected = rng.permutation(indices)[: min(len(indices), batch_size * maximum_batches)]
    usable = len(selected) - len(selected) % batch_size
    return tuple(selected[offset : offset + batch_size] for offset in range(0, usable, batch_size))


def _training_or_validation_groups(
    *,
    dataset: Any,
    indices: np.ndarray,
    batch_size: int,
    maximum_batches: int,
    seed: int,
    counterfactual_fraction: float | None,
    require_counterfactual_pairs: bool = False,
) -> tuple[np.ndarray, ...]:
    if counterfactual_fraction is None:
        return _fixed_validation_groups(
            indices,
            batch_size=batch_size,
            maximum_batches=maximum_batches,
            seed=seed,
        )
    if dataset.sample_origin is None:
        raise ValueError(
            "Counterfactual-stratified validation requires sample_origin metadata."
        )
    rng = np.random.default_rng(seed)
    return tuple(
        _sample_stratified_indices(
            indices=indices,
            sample_origin=dataset.sample_origin,
            batch_size=batch_size,
            rng=rng,
            counterfactual_fraction=counterfactual_fraction,
            counterfactual_group_id=getattr(
                dataset, "counterfactual_group_id", None
            ),
            require_pairs=require_counterfactual_pairs,
        )
        for _ in range(maximum_batches)
    )


def _sample_training_batch(
    *,
    dataset: Any,
    indices: np.ndarray,
    batch_size: int,
    rng: np.random.Generator,
    counterfactual_fraction: float | None,
    require_counterfactual_pairs: bool = False,
) -> np.ndarray:
    if counterfactual_fraction is None:
        return rng.choice(indices, size=batch_size, replace=True)
    if dataset.sample_origin is None:
        raise ValueError(
            "Counterfactual-stratified training requires sample_origin metadata."
        )
    return _sample_stratified_indices(
        indices=indices,
        sample_origin=dataset.sample_origin,
        batch_size=batch_size,
        rng=rng,
        counterfactual_fraction=counterfactual_fraction,
        counterfactual_group_id=getattr(dataset, "counterfactual_group_id", None),
        require_pairs=require_counterfactual_pairs,
    )


def _sample_stratified_indices(
    *,
    indices: np.ndarray,
    sample_origin: np.ndarray,
    batch_size: int,
    rng: np.random.Generator,
    counterfactual_fraction: float,
    counterfactual_group_id: np.ndarray | None = None,
    require_pairs: bool = False,
) -> np.ndarray:
    counterfactual = indices[sample_origin[indices] == 1]
    observational = indices[sample_origin[indices] == 0]
    if not len(counterfactual) or not len(observational):
        raise ValueError(
            "Both observational and counterfactual rows are required per split."
        )
    counterfactual_count = int(round(batch_size * counterfactual_fraction))
    counterfactual_count = min(max(counterfactual_count, 1), batch_size - 1)
    if require_pairs:
        if counterfactual_group_id is None:
            raise ValueError(
                "Paired counterfactual sampling requires counterfactual_group_id."
            )
        if counterfactual_count % 2:
            raise ValueError("Paired counterfactual batch count must be even.")
        group_members: dict[str, list[int]] = {}
        for index in counterfactual:
            group_id = str(counterfactual_group_id[index])
            if group_id:
                group_members.setdefault(group_id, []).append(int(index))
        eligible_groups = [
            group_id
            for group_id, members in group_members.items()
            if len(members) >= 2
        ]
        pair_count = counterfactual_count // 2
        if len(eligible_groups) < pair_count:
            raise ValueError(
                "Counterfactual split has too few distinct groups for paired batch."
            )
        selected_groups = rng.choice(
            np.asarray(eligible_groups), size=pair_count, replace=False
        )
        paired = np.concatenate(
            [
                rng.choice(
                    np.asarray(group_members[str(group_id)]),
                    size=2,
                    replace=False,
                )
                for group_id in selected_groups
            ]
        )
    else:
        paired = rng.choice(
            counterfactual, size=counterfactual_count, replace=True
        )
    selected = np.concatenate(
        (
            rng.choice(
                observational,
                size=batch_size - counterfactual_count,
                replace=True,
            ),
            paired,
        )
    )
    return rng.permutation(selected)


def _objective_override_compatible(
    checkpoint: JAXDiffusionConfig, requested: JAXDiffusionConfig
) -> bool:
    checkpoint_values = asdict(checkpoint)
    requested_values = asdict(requested)
    for key in (
        "paired_effect_loss_weight",
        "paired_effect_diffusion_step",
    ):
        checkpoint_values.pop(key, None)
        requested_values.pop(key, None)
    return checkpoint_values == requested_values


def _evaluate_groups(
    trainer: JAXConditionalDiffusionTrainer,
    dataset: Any,
    groups: tuple[np.ndarray, ...],
    *,
    seed: int,
) -> dict[str, float | bool]:
    rows = [trainer.evaluate(dataset.batch(group), seed=seed + index) for index, group in enumerate(groups)]
    keys = rows[0]
    result: dict[str, float | bool] = {}
    for key in keys:
        values = [row[key] for row in rows]
        result[key] = all(bool(value) for value in values) if isinstance(values[0], bool) else float(np.mean(values))
    return result


def _finite(value: Any) -> bool:
    return isinstance(value, bool) or math.isfinite(float(value))


def _metrics_close(left: Mapping[str, Any], right: Mapping[str, Any]) -> bool:
    return set(left) == set(right) and all(
        bool(left[key]) == bool(right[key])
        if isinstance(left[key], bool)
        else math.isclose(float(left[key]), float(right[key]), rel_tol=1e-7, abs_tol=1e-7)
        for key in left
    )


def _write_history(path: Path, rows: list[Mapping[str, Any]]) -> None:
    fields = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
