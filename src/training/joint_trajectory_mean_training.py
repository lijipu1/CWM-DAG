from __future__ import annotations

from dataclasses import asdict, dataclass
import csv
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any, Mapping

import numpy as np

from src.models.diffusion_dataset import (
    FORBIDDEN_SEED,
    JOINT_DEVELOPMENT_SEED_CONTRACT,
    load_diffusion_dataset,
)
from src.models.diffusion_jax import JAXDiffusionConfig
from src.models.joint_counterfactual_dataset_builder import (
    JOINT_COUNTERFACTUAL_LABEL_SEMANTICS,
)
from src.models.joint_trajectory_mean import (
    JAXJointTrajectoryMeanTrainer,
    JointTrajectoryMeanConfig,
)
from src.training.diffusion_training import (
    _sample_training_batch,
)


@dataclass(frozen=True)
class JointTrajectoryMeanTrainingConfig:
    updates: int = 4_000
    batch_size: int = 32
    evaluation_interval: int = 50
    validation_batches: int = 8
    early_stop_patience: int = 12
    minimum_relative_improvement: float = 0.002
    counterfactual_batch_fraction: float = 0.5
    validation_seed: int = 42

    def __post_init__(self) -> None:
        positive = (
            self.updates,
            self.batch_size,
            self.evaluation_interval,
            self.validation_batches,
            self.early_stop_patience,
        )
        if min(positive) <= 0:
            raise ValueError("Joint trajectory mean training values must be positive.")
        if not 0.0 <= self.minimum_relative_improvement < 1.0:
            raise ValueError("Joint mean minimum improvement is invalid.")
        if not 0.0 < self.counterfactual_batch_fraction < 1.0:
            raise ValueError("Joint mean counterfactual fraction is invalid.")
        if self.validation_seed < 0 or self.validation_seed == FORBIDDEN_SEED:
            raise ValueError("Joint mean validation seed is invalid or forbidden.")


def train_joint_trajectory_mean_offline(
    *,
    dataset_dir: Path,
    output_dir: Path,
    model_config: JointTrajectoryMeanConfig | None = None,
    training_config: JointTrajectoryMeanTrainingConfig | None = None,
    seed: int = 7,
    initial_checkpoint_dir: Path | None = None,
    initial_checkpoint_gate_path: Path | None = None,
) -> dict[str, Any]:
    import jax

    if jax.default_backend() != "gpu":
        raise RuntimeError("Formal Joint trajectory mean training requires GPU.")
    dataset_dir = Path(dataset_dir).resolve()
    output_dir = Path(output_dir).resolve()
    manifest = json.loads((dataset_dir / "manifest.json").read_text(encoding="utf-8"))
    training_config = training_config or JointTrajectoryMeanTrainingConfig()
    _validate_dataset_manifest(
        manifest,
        expected_validation_seed=training_config.validation_seed,
    )
    data_config = manifest["config"]
    model_config = model_config or JointTrajectoryMeanConfig(
        condition_dimension=int(data_config["condition_dimension"]),
        horizon=int(data_config["horizon"]),
        maximum_agents=int(data_config["maximum_agents"]),
        trajectory_dimensions=int(data_config["trajectory_dimensions"]),
        agent_condition_dimension=int(data_config["agent_condition_dimension"]),
    )
    diffusion_config = JAXDiffusionConfig(
        condition_dimension=model_config.condition_dimension,
        horizon=model_config.horizon,
        maximum_agents=model_config.maximum_agents,
        trajectory_dimensions=model_config.trajectory_dimensions,
        agent_condition_dimension=model_config.agent_condition_dimension,
        trajectory_position_semantics="relative_to_current_agent_state",
    )
    dataset = load_diffusion_dataset(dataset_dir, diffusion_config)
    if dataset.counterfactual_group_id is None or dataset.sample_origin is None:
        raise ValueError(
            "Joint trajectory mean requires audited counterfactual groups."
        )
    validation_seed = int(training_config.validation_seed)
    explicit_seed_contract = (
        manifest.get("development_seed_contract") == JOINT_DEVELOPMENT_SEED_CONTRACT
    )
    if explicit_seed_contract:
        train_seeds = list(dataset.training_seeds)
    else:
        train_seeds = sorted({7, 13, 21} - {validation_seed})
        if validation_seed == 42:
            train_seeds = [7, 13, 21]
    training_indices = np.flatnonzero(np.isin(dataset.seed, train_seeds))
    if not len(training_indices):
        raise ValueError("Joint trajectory mean training split is empty.")
    training_origins = np.unique(dataset.sample_origin[training_indices])
    counterfactual_only_training = np.array_equal(
        training_origins, np.asarray([1], training_origins.dtype)
    )
    if not counterfactual_only_training and not np.array_equal(
        training_origins, np.asarray([0, 1], training_origins.dtype)
    ):
        raise ValueError(
            "Joint trajectory mean training requires paired counterfactual rows."
        )
    trainer, initialization = _initialize_trainer(
        model_config=model_config,
        seed=seed,
        initial_checkpoint_dir=initial_checkpoint_dir,
        initial_checkpoint_gate_path=initial_checkpoint_gate_path,
        validation_seed=validation_seed,
        blind_test_seeds=tuple(
            int(value) for value in manifest.get("blind_test_seeds", ())
        ),
    )
    validation_pair_indices, validation_group_count, validation_pair_count = (
        _complete_counterfactual_pair_indices(
            dataset,
            validation_seed=validation_seed,
        )
    )
    validation_groups = (validation_pair_indices,)
    initial_validation = _evaluate(trainer, dataset, validation_groups)
    best_loss = float(initial_validation["objective_loss"])
    best_step = 0
    best_validation = dict(initial_validation)
    evaluations_without_improvement = 0
    history: list[dict[str, Any]] = []
    rng = np.random.default_rng(seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    dependencies = {
        "dataset_source_sha256": dataset.source_sha256,
        "trajectory_step_seconds": float(
            data_config.get("trajectory_step_seconds", 0.2)
        ),
        "trajectory_horizon_seconds": float(
            data_config.get(
                "trajectory_horizon_seconds",
                int(data_config["horizon"])
                * float(data_config.get("trajectory_step_seconds", 0.2)),
            )
        ),
        "train_seeds": train_seeds,
        "validation_seed": validation_seed,
        "validation_counterfactual_group_count": validation_group_count,
        "validation_counterfactual_pair_count": validation_pair_count,
        "validation_selection_semantics": (
            f"all_seed{validation_seed}_same_state_counterfactual_pairs_"
            "without_replacement"
        ),
        "training_sampling_semantics": (
            "same_state_two_plan_counterfactual_pairs"
            if counterfactual_only_training
            else "observational_counterfactual_stratified_pairs"
        ),
        "review_role": (
            "explicit_development_seed_validation"
            if explicit_seed_contract
            else (
                "formal_seed42_validation"
                if validation_seed == 42
                else "train_seed_leave_one_seed_out_design_validation"
            )
        ),
        "initialization": initialization,
    }
    if initialization["mode"] == "approved_pretrained_checkpoint":
        trainer.save_checkpoint(
            output_dir / "best_checkpoint", dataset_metadata=dependencies
        )
    hard_errors = {
        "seed42_gradient_access_count": 0,
        "validation_gradient_access_count": 0,
        "seed100_access_count": 0,
        "sumo_access_count": 0,
        "world_model_update_count": 0,
        "actor_update_count": 0,
        "diffusion_update_count": 0,
        "nan_inf_count": 0,
        "checkpoint_restore_mismatch_count": 0,
        "cpu_fallback_count": 0,
    }
    start = time.monotonic()
    stop_reason = "completed_requested_updates"
    for update in range(1, training_config.updates + 1):
        if counterfactual_only_training:
            indices = _sample_counterfactual_only_pair_batch(
                dataset=dataset,
                indices=training_indices,
                batch_size=training_config.batch_size,
                rng=rng,
            )
        else:
            indices = _sample_training_batch(
                dataset=dataset,
                indices=training_indices,
                batch_size=training_config.batch_size,
                rng=rng,
                counterfactual_fraction=(training_config.counterfactual_batch_fraction),
                require_counterfactual_pairs=True,
            )
        train_metrics = trainer.update(dataset.batch(indices))
        if not all(_finite(value) for value in train_metrics.values()):
            hard_errors["nan_inf_count"] += 1
            stop_reason = "non_finite_training_metric"
            break
        row: dict[str, Any] = {
            "global_step": trainer.global_step,
            **{f"train_{key}": value for key, value in train_metrics.items()},
        }
        due = update == 1 or update % training_config.evaluation_interval == 0
        due = due or update == training_config.updates
        if due:
            validation = _evaluate(trainer, dataset, validation_groups)
            row.update(
                {f"validation_{key}": value for key, value in validation.items()}
            )
            loss = float(validation["objective_loss"])
            threshold = best_loss * (1.0 - training_config.minimum_relative_improvement)
            if loss < threshold:
                best_loss = loss
                best_step = trainer.global_step
                best_validation = dict(validation)
                evaluations_without_improvement = 0
                trainer.save_checkpoint(
                    output_dir / "best_checkpoint", dataset_metadata=dependencies
                )
            else:
                evaluations_without_improvement += 1
            if evaluations_without_improvement >= training_config.early_stop_patience:
                stop_reason = "validation_objective_patience_exhausted"
                history.append(row)
                break
        history.append(row)
    final_validation = _evaluate(trainer, dataset, validation_groups)
    trainer.save_checkpoint(
        output_dir / "final_checkpoint", dataset_metadata=dependencies
    )
    if not (output_dir / "best_checkpoint/manifest.json").is_file():
        best_step = trainer.global_step
        best_validation = dict(final_validation)
        trainer.save_checkpoint(
            output_dir / "best_checkpoint", dataset_metadata=dependencies
        )
    restored = JAXJointTrajectoryMeanTrainer.restore(output_dir / "final_checkpoint")
    restored_validation = _evaluate(restored, dataset, validation_groups)
    if restored.global_step != trainer.global_step or not _metrics_close(
        final_validation, restored_validation
    ):
        hard_errors["checkpoint_restore_mismatch_count"] += 1
    relative_improvement = (
        float(initial_validation["objective_loss"]) - best_loss
    ) / max(abs(float(initial_validation["objective_loss"])), 1.0e-8)
    result = {
        "schema_version": "joint_trajectory_mean_offline_training_v2",
        "backend": jax.default_backend(),
        "model_role": "joint_plan_conditioned_deterministic_trajectory_mean",
        "initialization": initialization,
        "model_config": asdict(model_config),
        "training_config": asdict(training_config),
        "dataset_source_sha256": dataset.source_sha256,
        "dataset_label_semantics": manifest["label_semantics"],
        "initial_validation": initial_validation,
        "best_validation": best_validation,
        "final_validation": final_validation,
        "best_step": best_step,
        "final_step": trainer.global_step,
        "completed_updates": trainer.global_step,
        "stop_reason": stop_reason,
        "stopped_early": stop_reason != "completed_requested_updates",
        "relative_validation_improvement": relative_improvement,
        "hard_error_counts": hard_errors,
        "all_hard_errors_zero": all(value == 0 for value in hard_errors.values()),
        "eligible_for_joint_trajectory_fusion_review": bool(
            validation_seed == 42
            and relative_improvement >= training_config.minimum_relative_improvement
            and all(value == 0 for value in hard_errors.values())
        ),
        "eligible_for_design_selection": bool(
            relative_improvement >= training_config.minimum_relative_improvement
            and all(value == 0 for value in hard_errors.values())
        ),
        "approved_for_joint_trajectory_fusion": False,
        "approved_for_control": False,
        "seed100_access_count": 0,
        "validation_counterfactual_group_count": validation_group_count,
        "validation_counterfactual_pair_count": validation_pair_count,
        "train_seeds": train_seeds,
        "validation_seed": validation_seed,
        "validation_selection_semantics": dependencies[
            "validation_selection_semantics"
        ],
        "review_role": dependencies["review_role"],
        "training_sampling_semantics": dependencies["training_sampling_semantics"],
        "seed42_metric_access_count": int(validation_seed == 42),
        "runtime_seconds": time.monotonic() - start,
    }
    _write_history(output_dir / "training_history.csv", history)
    (output_dir / "run_manifest.json").write_text(
        json.dumps(result, indent=2, sort_keys=True), encoding="utf-8"
    )
    return result


def _validate_dataset_manifest(
    manifest: Mapping[str, Any], *, expected_validation_seed: int
) -> None:
    explicit_seed_contract = (
        manifest.get("development_seed_contract") == JOINT_DEVELOPMENT_SEED_CONTRACT
    )
    train_seeds = {int(value) for value in manifest.get("train_seeds", ())}
    validation_seeds = {int(value) for value in manifest.get("validation_seeds", ())}
    blind_test_seeds = {int(value) for value in manifest.get("blind_test_seeds", ())}
    checks = {
        "label": manifest.get("label_semantics")
        == JOINT_COUNTERFACTUAL_LABEL_SEMANTICS,
        "trajectory_approved": bool(
            manifest.get("approved_for_joint_plan_trajectory_training")
        ),
        "counterfactual_approved": bool(
            manifest.get("approved_counterfactual_branch_source")
        ),
        "causal": bool(manifest.get("causal_source_latent")),
        "previous_action": manifest.get("posterior_action_semantics")
        == "previous_joint_action_t_minus_1",
        "seed100_absent": int(manifest.get("seed100_access_count", -1)) == 0,
        "control_unapproved": not bool(manifest.get("approved_for_control")),
    }
    if explicit_seed_contract:
        checks.update(
            {
                "development_only": bool(manifest.get("development_only")),
                "training_seeds_present": bool(train_seeds),
                "expected_validation_seed": validation_seeds
                == {int(expected_validation_seed)},
                "disjoint_seed_split": not (
                    train_seeds & validation_seeds
                    or train_seeds & blind_test_seeds
                    or validation_seeds & blind_test_seeds
                ),
                "forbidden_seed_absent": FORBIDDEN_SEED
                not in train_seeds | validation_seeds | blind_test_seeds,
            }
        )
    else:
        checks["seed42_validation"] = int(manifest.get("validation_seed", -1)) == 42
    if not all(checks.values()):
        raise ValueError(f"Joint trajectory mean dataset contract failed: {checks}")


def _initialize_trainer(
    *,
    model_config: JointTrajectoryMeanConfig,
    seed: int,
    initial_checkpoint_dir: Path | None,
    initial_checkpoint_gate_path: Path | None,
    validation_seed: int,
    blind_test_seeds: tuple[int, ...],
) -> tuple[JAXJointTrajectoryMeanTrainer, dict[str, Any]]:
    if (initial_checkpoint_dir is None) != (initial_checkpoint_gate_path is None):
        raise ValueError(
            "Joint mean pretraining checkpoint and approval gate must be provided "
            "together."
        )
    trainer = JAXJointTrajectoryMeanTrainer(model_config, seed=seed)
    if initial_checkpoint_dir is None:
        return trainer, {"mode": "random_initialization"}

    checkpoint_dir = Path(initial_checkpoint_dir).resolve()
    gate_path = Path(initial_checkpoint_gate_path).resolve()
    checkpoint_manifest = json.loads(
        (checkpoint_dir / "manifest.json").read_text(encoding="utf-8")
    )
    gate = json.loads(gate_path.read_text(encoding="utf-8"))
    selected = gate.get("selected_checkpoint") or {}
    metadata = checkpoint_manifest.get("dataset_metadata") or {}
    pretraining_seeds = {int(value) for value in metadata.get("train_seeds", ())}
    if metadata.get("validation_seed") is not None:
        pretraining_seeds.add(int(metadata["validation_seed"]))
    excluded = {int(validation_seed), *blind_test_seeds, FORBIDDEN_SEED}
    checks = {
        "checkpoint_hash": _sha256(checkpoint_dir / "checkpoint.pkl")
        == checkpoint_manifest.get("checkpoint_sha256"),
        "gate_approved": bool(gate.get("approved_for_joint_trajectory_fusion")),
        "gate_selected_hash": selected.get("checkpoint_sha256")
        == checkpoint_manifest.get("checkpoint_sha256"),
        "pretraining_seeds_declared": bool(pretraining_seeds),
        "evaluation_seeds_unseen": not bool(pretraining_seeds & excluded),
        "pretraining_control_unapproved": not bool(
            checkpoint_manifest.get("approved_for_control")
        ),
    }
    if not all(checks.values()):
        raise ValueError(f"Joint mean pretraining contract failed: {checks}")
    restored = JAXJointTrajectoryMeanTrainer.restore(checkpoint_dir)
    structural_fields = (
        "condition_dimension",
        "horizon",
        "maximum_agents",
        "trajectory_dimensions",
        "agent_condition_dimension",
        "hidden_dimensions",
        "explicit_plan_encoder",
        "plan_condition_dimension",
        "plan_hidden_dimension",
        "agent_plan_condition_start",
        "agent_plan_condition_dimension",
        "agent_plan_hidden_dimension",
        "kinematic_residual_baseline",
    )
    if not all(
        getattr(restored.config, name) == getattr(model_config, name)
        for name in structural_fields
    ):
        raise ValueError("Joint mean pretraining architecture is incompatible.")
    trainer.params = trainer.jax.tree.map(trainer.jnp.asarray, restored.params)
    trainer.optimizer_state = trainer.optimizer.init(trainer.params)
    return trainer, {
        "mode": "approved_pretrained_checkpoint",
        "checkpoint_path": str(checkpoint_dir),
        "checkpoint_sha256": str(checkpoint_manifest["checkpoint_sha256"]),
        "checkpoint_dataset_source_sha256": str(
            metadata.get("dataset_source_sha256", "")
        ),
        "approval_gate_path": str(gate_path),
        "approval_gate_sha256": _sha256(gate_path),
        "pretraining_seeds": sorted(pretraining_seeds),
        "optimizer_state_reset": True,
        "global_step_reset": True,
    }


def _sample_counterfactual_only_pair_batch(
    *,
    dataset: Any,
    indices: np.ndarray,
    batch_size: int,
    rng: np.random.Generator,
) -> np.ndarray:
    if batch_size <= 0 or batch_size % 2:
        raise ValueError(
            "Counterfactual-only paired batch size must be positive and even."
        )
    if dataset.sample_origin is None or dataset.counterfactual_group_id is None:
        raise ValueError("Counterfactual-only sampling requires group metadata.")
    selected = indices[dataset.sample_origin[indices] == 1]
    group_members: dict[str, list[int]] = {}
    for index in selected:
        group_id = str(dataset.counterfactual_group_id[index])
        if group_id:
            group_members.setdefault(group_id, []).append(int(index))
    eligible = {
        group_id: members
        for group_id, members in group_members.items()
        if len(members) >= 2
    }
    pair_count = batch_size // 2
    if len(eligible) < pair_count:
        raise ValueError(
            "Counterfactual-only split has too few distinct groups for a batch."
        )
    selected_groups = rng.choice(
        np.asarray(tuple(eligible)), size=pair_count, replace=False
    )
    return np.concatenate(
        [
            rng.choice(np.asarray(eligible[str(group_id)]), size=2, replace=False)
            for group_id in selected_groups
        ]
    )


def _complete_counterfactual_pair_indices(
    dataset: Any,
    *,
    validation_seed: int = 42,
) -> tuple[np.ndarray, int, int]:
    if dataset.sample_origin is None or dataset.counterfactual_group_id is None:
        raise ValueError("Complete Joint validation requires counterfactual metadata.")
    validation_indices = np.flatnonzero(dataset.seed == validation_seed)
    selected = validation_indices[dataset.sample_origin[validation_indices] == 1]
    groups: dict[str, list[int]] = {}
    for index in selected:
        group_id = str(dataset.counterfactual_group_id[index])
        if group_id:
            groups.setdefault(group_id, []).append(int(index))
    pairs = [
        (left, right)
        for members in groups.values()
        for member_index, left in enumerate(members)
        for right in members[member_index + 1 :]
    ]
    if not groups or not pairs or any(len(members) < 2 for members in groups.values()):
        raise ValueError(
            f"Seed{validation_seed} Joint validation groups lack complete alternatives."
        )
    flattened = np.asarray(pairs, np.int64).reshape(-1)
    return flattened, len(groups), len(pairs)


def _evaluate(
    trainer: JAXJointTrajectoryMeanTrainer,
    dataset: Any,
    groups: tuple[np.ndarray, ...],
) -> dict[str, float | bool]:
    rows = [trainer.evaluate(dataset.batch(group)) for group in groups]
    result: dict[str, float | bool] = {}
    for key in rows[0]:
        values = [row[key] for row in rows]
        result[key] = (
            all(bool(value) for value in values)
            if isinstance(values[0], bool)
            else float(np.mean(values))
        )
    return result


def _finite(value: Any) -> bool:
    return isinstance(value, bool) or math.isfinite(float(value))


def _metrics_close(left: Mapping[str, Any], right: Mapping[str, Any]) -> bool:
    return set(left) == set(right) and all(
        bool(left[key]) == bool(right[key])
        if isinstance(left[key], bool)
        else math.isclose(
            float(left[key]), float(right[key]), rel_tol=1.0e-7, abs_tol=1.0e-7
        )
        for key in left
    )


def _write_history(path: Path, rows: list[Mapping[str, Any]]) -> None:
    fields = sorted({key for row in rows for key in row})
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
