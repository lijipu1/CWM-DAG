from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import csv
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from src.models.diffusion_dataset import _directory_hash
from src.models.diffusion_wm import ProbabilityCalibrator
from src.models.joint_counterfactual_dataset_builder import (
    JOINT_COUNTERFACTUAL_LABEL_SEMANTICS,
)
from src.models.joint_long_horizon_risk_head import (
    JointLongHorizonRiskConfig,
    JointLongHorizonRiskTrainer,
    risk_head_inputs,
)


JOINT_LONG_HORIZON_RISK_TRAINING_SCHEMA = (
    "joint_long_horizon_risk_seed7_13_design21_training_v1"
)


@dataclass(frozen=True)
class JointLongHorizonRiskTrainingConfig:
    updates: int = 3000
    batch_size: int = 64
    evaluation_interval: int = 50
    patience: int = 16
    random_seed: int = 7
    minimum_pet_difference_seconds: float = 0.05
    minimum_design_roc_auc: float = 0.65
    minimum_design_pet_pair_accuracy: float = 2.0 / 3.0
    minimum_design_pet_pair_count: int = 3

    def __post_init__(self) -> None:
        if min(
            self.updates,
            self.batch_size,
            self.evaluation_interval,
            self.patience,
            self.minimum_design_pet_pair_count,
        ) <= 0:
            raise ValueError("Long-horizon risk training counts must be positive.")
        bounded = (
            self.minimum_design_roc_auc,
            self.minimum_design_pet_pair_accuracy,
        )
        if not all(0.0 <= value <= 1.0 for value in bounded):
            raise ValueError("Long-horizon risk design thresholds must be bounded.")
        if (
            self.minimum_pet_difference_seconds <= 0.0
            or not math.isfinite(self.minimum_pet_difference_seconds)
        ):
            raise ValueError("Minimum PET difference must be finite and positive.")


def train_joint_long_horizon_risk(
    *,
    general_dataset_dir: Path,
    strict_pet_dataset_dir: Path,
    output_dir: Path,
    model_config: JointLongHorizonRiskConfig | None = None,
    training_config: JointLongHorizonRiskTrainingConfig | None = None,
) -> dict[str, Any]:
    """Train without reading seed 42 and freeze seed-21 calibration artifacts."""

    training_config = training_config or JointLongHorizonRiskTrainingConfig()
    general_dataset_dir = Path(general_dataset_dir).resolve()
    strict_pet_dataset_dir = Path(strict_pet_dataset_dir).resolve()
    output_dir = Path(output_dir).resolve()
    general_manifest = _read_json(general_dataset_dir / "manifest.json")
    strict_manifest = _read_json(strict_pet_dataset_dir / "manifest.json")
    _validate_dataset_contracts(general_manifest, strict_manifest)
    general_hash = _verified_content_hash(general_dataset_dir, general_manifest)
    strict_hash = _verified_content_hash(strict_pet_dataset_dir, strict_manifest)

    general = _load_counterfactual_rows(
        general_dataset_dir,
        allowed_seeds=(7, 13, 21),
        pet_name="trajectory_horizon_minimum_executed_geometry_pet_seconds",
    )
    strict = _load_counterfactual_rows(
        strict_pet_dataset_dir,
        allowed_seeds=(7, 13, 21),
        pet_name="trajectory_horizon_target_pair_executed_pet_seconds",
    )
    if np.any(general["seed"] == 42) or np.any(strict["seed"] == 42):
        raise RuntimeError("Seed 42 entered the design-only risk training arrays.")
    train_mask = np.isin(general["seed"], (7, 13))
    design_mask = general["seed"] == 21
    train_target = general["target"][train_mask]
    design_target = general["target"][design_mask]
    if len(np.unique(train_target)) != 2 or len(np.unique(design_target)) != 2:
        raise ValueError("Classification train/design splits need both adverse classes.")
    train_pairs = build_same_state_pet_pairs(
        features=strict["features"],
        pet_seconds=strict["pet"],
        group_id=strict["group_id"],
        selected=np.isin(strict["seed"], (7, 13)),
        minimum_difference_seconds=training_config.minimum_pet_difference_seconds,
    )
    design_pairs = build_same_state_pet_pairs(
        features=strict["features"],
        pet_seconds=strict["pet"],
        group_id=strict["group_id"],
        selected=strict["seed"] == 21,
        minimum_difference_seconds=training_config.minimum_pet_difference_seconds,
    )
    if not len(train_pairs["weights"]) or not len(design_pairs["weights"]):
        raise ValueError("Strict PET train/design pairs are empty.")

    if model_config is None:
        negative_count = int(np.sum(train_target < 0.5))
        positive_count = int(np.sum(train_target >= 0.5))
        model_config = JointLongHorizonRiskConfig(
            latent_dimension=int(general["latent_dimension"]),
            plan_dimension=int(general["plan_dimension"]),
            maximum_agents=int(general["maximum_agents"]),
            agent_condition_dimension=int(general["agent_condition_dimension"]),
            positive_weight=negative_count / max(positive_count, 1),
        )
    else:
        negative_count = int(np.sum(train_target < 0.5))
        positive_count = int(np.sum(train_target >= 0.5))
        model_config = replace(
            model_config,
            positive_weight=negative_count / max(positive_count, 1),
        )
    _validate_model_dimensions(model_config, general, strict)
    trainer = JointLongHorizonRiskTrainer(
        model_config, seed=training_config.random_seed
    )
    trainer.set_feature_normalization(
        general["features"][train_mask],
        strict["features"][np.isin(strict["seed"], (7, 13))],
    )
    dependencies = {
        "general_dataset_content_sha256": general_hash,
        "strict_pet_dataset_content_sha256": strict_hash,
        "observational_content_sha256": general_manifest[
            "observational_content_sha256"
        ],
        "world_model_checkpoint_sha256": general_manifest[
            "world_model_checkpoint_sha256"
        ],
        "classification_label_semantics": general_manifest["collision_labels"][
            "adverse_safety_outcome_semantics"
        ],
        "pet_label_semantics": general_manifest["collision_labels"][
            "geometry_pet_semantics"
        ]["trajectory_horizon_target_pair_executed_pet_seconds"],
        "gradient_seeds": [7, 13],
        "design_seed": 21,
        "formal_gate_seed": 42,
        "seed42_gradient_access_count": 0,
        "seed42_metric_access_count": 0,
        "seed100_access_count": 0,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    initial = _evaluate_design(
        trainer,
        classification_features=general["features"][design_mask],
        classification_target=design_target,
        pet_pairs=design_pairs,
    )
    initial_score = _design_score(initial)
    best = dict(initial)
    best_score = initial_score
    best_step = 0
    trainer.save_checkpoint(output_dir / "best_checkpoint", dependencies=dependencies)
    history: list[dict[str, float | int]] = []
    rng = np.random.default_rng(training_config.random_seed)
    train_indices = np.flatnonzero(train_mask)
    stale_evaluations = 0
    for update in range(1, training_config.updates + 1):
        selected = rng.choice(
            train_indices, training_config.batch_size, replace=True
        )
        pair_selected = rng.choice(
            len(train_pairs["weights"]),
            max(training_config.batch_size // 2, 1),
            replace=True,
            p=train_pairs["sampling_probability"],
        )
        train_metrics = trainer.update(
            general["features"][selected],
            general["target"][selected],
            train_pairs["riskier"][pair_selected],
            train_pairs["safer"][pair_selected],
            train_pairs["weights"][pair_selected],
        )
        if update != 1 and update % training_config.evaluation_interval:
            continue
        design = _evaluate_design(
            trainer,
            classification_features=general["features"][design_mask],
            classification_target=design_target,
            pet_pairs=design_pairs,
        )
        score = _design_score(design)
        history.append(
            {
                "step": trainer.global_step,
                "design_score": score,
                **{f"train_{key}": value for key, value in train_metrics.items()},
                **{f"design_{key}": value for key, value in design.items()},
            }
        )
        if score > best_score + 1.0e-5:
            best = dict(design)
            best_score = score
            best_step = trainer.global_step
            stale_evaluations = 0
            trainer.save_checkpoint(
                output_dir / "best_checkpoint", dependencies=dependencies
            )
        else:
            stale_evaluations += 1
        if stale_evaluations >= training_config.patience:
            break

    trainer.save_checkpoint(output_dir / "final_checkpoint", dependencies=dependencies)
    best_trainer = JointLongHorizonRiskTrainer.restore(
        output_dir / "best_checkpoint"
    )
    design_raw_probability = best_trainer.predict(
        general["features"][design_mask]
    )
    calibrator = ProbabilityCalibrator.fit_logit_affine(
        design_raw_probability, design_target
    )
    calibrated_design_probability = np.asarray(
        calibrator.apply(design_raw_probability), np.float64
    )
    decision_threshold = select_recall_constrained_threshold(
        calibrated_design_probability, design_target, minimum_recall=1.0
    )
    calibrated_design = binary_metrics(
        calibrated_design_probability,
        design_target,
        threshold=decision_threshold,
    )
    calibrator.save(output_dir / "probability_calibrator.json")
    threshold_payload = {
        "schema_version": "joint_long_horizon_risk_threshold_v1",
        "decision_threshold": decision_threshold,
        "selection_seed": 21,
        "minimum_recall": 1.0,
        "label_semantics": dependencies["classification_label_semantics"],
        "probability_semantics": (
            "10_second_adverse_response_probability_not_collision_probability"
        ),
        "design_metrics": calibrated_design,
        "seed42_access_count": 0,
        "approved_for_control": False,
    }
    (output_dir / "decision_threshold.json").write_text(
        json.dumps(threshold_payload, indent=2, sort_keys=True), encoding="utf-8"
    )
    if history:
        with (output_dir / "training_history.csv").open(
            "w", encoding="utf-8", newline=""
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=history[0].keys())
            writer.writeheader()
            writer.writerows(history)
    checks = {
        "design_roc_auc": best["classification_roc_auc"]
        >= training_config.minimum_design_roc_auc,
        "design_pet_pair_accuracy": best["pet_pair_accuracy"]
        >= training_config.minimum_design_pet_pair_accuracy,
        "design_pet_pair_count": int(best["pet_pair_count"])
        >= training_config.minimum_design_pet_pair_count,
        "seed_isolation": True,
        "all_metrics_finite": _all_finite((initial, best, calibrated_design)),
    }
    result = {
        "schema_version": JOINT_LONG_HORIZON_RISK_TRAINING_SCHEMA,
        "model_config": asdict(model_config),
        "training_config": asdict(training_config),
        "dependencies": dependencies,
        "initial_design": initial,
        "initial_design_score": initial_score,
        "best_design": best,
        "best_design_score": best_score,
        "best_step": best_step,
        "final_step": trainer.global_step,
        "train_classification_count": int(train_mask.sum()),
        "train_classification_positive_count": int(train_target.sum()),
        "design_classification_count": int(design_mask.sum()),
        "design_classification_positive_count": int(design_target.sum()),
        "train_pet_pair_count": int(len(train_pairs["weights"])),
        "design_pet_pair_count": int(len(design_pairs["weights"])),
        "calibration": threshold_payload,
        "checks": checks,
        "eligible_for_frozen_seed42_gate": all(checks.values()),
        "approved_for_risk_scoring": False,
        "approved_for_collision_risk_decision": False,
        "approved_for_control": False,
    }
    (output_dir / "run_manifest.json").write_text(
        json.dumps(result, indent=2, sort_keys=True), encoding="utf-8"
    )
    return result


def build_same_state_pet_pairs(
    *,
    features: np.ndarray,
    pet_seconds: np.ndarray,
    group_id: np.ndarray,
    selected: np.ndarray,
    minimum_difference_seconds: float,
) -> dict[str, np.ndarray]:
    features = np.asarray(features, np.float32)
    pet_seconds = np.asarray(pet_seconds, np.float64)
    group_id = np.asarray(group_id).astype(str)
    selected = np.asarray(selected, bool)
    if (
        features.ndim != 2
        or pet_seconds.shape != (len(features),)
        or group_id.shape != (len(features),)
        or selected.shape != (len(features),)
        or minimum_difference_seconds <= 0.0
    ):
        raise ValueError("Same-state PET pair inputs are invalid.")
    riskier: list[np.ndarray] = []
    safer: list[np.ndarray] = []
    differences: list[float] = []
    pair_groups: list[str] = []
    for value in sorted(set(group_id[selected].tolist())):
        members = np.flatnonzero(
            selected & (group_id == value) & np.isfinite(pet_seconds)
        )
        for left_offset, left in enumerate(members):
            for right in members[left_offset + 1 :]:
                difference = float(abs(pet_seconds[left] - pet_seconds[right]))
                if difference < minimum_difference_seconds:
                    continue
                low, high = (
                    (left, right)
                    if pet_seconds[left] < pet_seconds[right]
                    else (right, left)
                )
                riskier.append(features[low])
                safer.append(features[high])
                differences.append(difference)
                pair_groups.append(value)
    width = features.shape[1]
    difference_array = np.asarray(differences, np.float32)
    weights = np.clip(
        difference_array / max(float(np.median(difference_array)), 1.0e-6),
        0.25,
        4.0,
    ) if len(difference_array) else np.zeros(0, np.float32)
    sampling = weights.astype(np.float64)
    if len(sampling):
        sampling /= sampling.sum(dtype=np.float64)
    return {
        "riskier": np.asarray(riskier, np.float32).reshape(-1, width),
        "safer": np.asarray(safer, np.float32).reshape(-1, width),
        "pet_difference_seconds": difference_array,
        "weights": weights.astype(np.float32, copy=False),
        "sampling_probability": sampling,
        "group_id": np.asarray(pair_groups, dtype="U256"),
    }


def evaluate_pet_pairs(
    trainer: JointLongHorizonRiskTrainer,
    pairs: Mapping[str, np.ndarray],
) -> dict[str, float]:
    riskier = trainer.predict_pet_logits(pairs["riskier"])
    safer = trainer.predict_pet_logits(pairs["safer"])
    margin = np.asarray(riskier - safer, np.float64)
    return {
        "pet_pair_count": float(len(margin)),
        "pet_pair_group_count": float(len(set(pairs["group_id"].tolist()))),
        "pet_pair_accuracy": float(np.mean(margin > 0.0)) if len(margin) else 0.0,
        "pet_pair_tie_rate": float(np.mean(margin == 0.0)) if len(margin) else 1.0,
        "pet_pair_mean_logit_margin": float(margin.mean()) if len(margin) else 0.0,
        "pet_pair_weighted_accuracy": (
            float(np.average(margin > 0.0, weights=pairs["weights"]))
            if len(margin)
            else 0.0
        ),
    }


def binary_metrics(
    probability: np.ndarray,
    target: np.ndarray,
    *,
    threshold: float,
) -> dict[str, float]:
    probability = np.asarray(probability, np.float64).reshape(-1)
    target = np.asarray(target, np.float64).reshape(-1)
    if (
        probability.shape != target.shape
        or not len(target)
        or not np.isfinite(probability).all()
        or not np.isfinite(target).all()
    ):
        raise ValueError("Binary metric arrays are invalid.")
    positive = target >= 0.5
    negative = ~positive
    predicted = probability >= threshold
    prevalence = float(target.mean())
    brier = float(np.mean(np.square(probability - target)))
    epsilon = 1.0e-7
    return {
        "sample_count": float(len(target)),
        "positive_count": float(positive.sum()),
        "negative_count": float(negative.sum()),
        "roc_auc": roc_auc(probability, target),
        "binary_cross_entropy": float(
            -np.mean(
                target * np.log(np.maximum(probability, epsilon))
                + (1.0 - target)
                * np.log(np.maximum(1.0 - probability, epsilon))
            )
        ),
        "recall": float((predicted & positive).sum() / max(positive.sum(), 1)),
        "precision": float((predicted & positive).sum() / max(predicted.sum(), 1)),
        "false_positive_rate": float(
            (predicted & negative).sum() / max(negative.sum(), 1)
        ),
        "balanced_accuracy": 0.5
        * (
            float((predicted & positive).sum() / max(positive.sum(), 1))
            + float(((~predicted) & negative).sum() / max(negative.sum(), 1))
        ),
        "brier_score": brier,
        "brier_skill_score": float(
            1.0 - brier / max(prevalence * (1.0 - prevalence), 1.0e-12)
        ),
        "mean_probability": float(probability.mean()),
        "decision_threshold": float(threshold),
    }


def select_recall_constrained_threshold(
    probability: np.ndarray,
    target: np.ndarray,
    *,
    minimum_recall: float,
) -> float:
    probability = np.asarray(probability, np.float64).reshape(-1)
    target = np.asarray(target, np.float64).reshape(-1)
    if not 0.0 < minimum_recall <= 1.0 or probability.shape != target.shape:
        raise ValueError("Recall-constrained threshold inputs are invalid.")
    candidates = np.unique(
        np.concatenate(
            ([1.0e-8], probability, np.nextafter(probability, -np.inf))
        )
    )
    feasible: list[tuple[float, float]] = []
    for threshold in candidates:
        if not 0.0 < threshold < 1.0:
            continue
        metrics = binary_metrics(probability, target, threshold=float(threshold))
        if metrics["recall"] >= minimum_recall:
            feasible.append((metrics["false_positive_rate"], -float(threshold)))
    if not feasible:
        raise RuntimeError("No threshold satisfies the recall constraint.")
    return -min(feasible)[1]


def roc_auc(probability: np.ndarray, target: np.ndarray) -> float:
    positive = np.asarray(probability)[np.asarray(target) >= 0.5]
    negative = np.asarray(probability)[np.asarray(target) < 0.5]
    if not len(positive) or not len(negative):
        return 0.5
    return float(
        (
            (positive[:, None] > negative[None, :]).sum()
            + 0.5 * (positive[:, None] == negative[None, :]).sum()
        )
        / (len(positive) * len(negative))
    )


def _evaluate_design(
    trainer: JointLongHorizonRiskTrainer,
    *,
    classification_features: np.ndarray,
    classification_target: np.ndarray,
    pet_pairs: Mapping[str, np.ndarray],
) -> dict[str, float]:
    probability = trainer.predict(classification_features)
    classification = binary_metrics(probability, classification_target, threshold=0.5)
    pairs = evaluate_pet_pairs(trainer, pet_pairs)
    return {
        **{f"classification_{key}": value for key, value in classification.items()},
        **pairs,
    }


def _design_score(metrics: Mapping[str, float]) -> float:
    return float(
        metrics["classification_roc_auc"]
        + 0.35 * metrics["pet_pair_weighted_accuracy"]
        - 0.15 * min(metrics["classification_binary_cross_entropy"], 5.0)
    )


def _load_counterfactual_rows(
    dataset_dir: Path,
    *,
    allowed_seeds: Sequence[int],
    pet_name: str,
) -> dict[str, Any]:
    seed = np.asarray(np.load(dataset_dir / "seed.npy", mmap_mode="r"), np.int32)
    origin = np.asarray(
        np.load(dataset_dir / "sample_origin.npy", mmap_mode="r"), np.uint8
    )
    selected = np.flatnonzero((origin == 1) & np.isin(seed, allowed_seeds))
    latent = np.asarray(
        np.load(dataset_dir / "rssm_latent.npy", mmap_mode="r")[selected],
        np.float32,
    )
    plan = np.asarray(
        np.load(dataset_dir / "phase_embedding.npy", mmap_mode="r")[selected],
        np.float32,
    )
    agents = np.asarray(
        np.load(dataset_dir / "agent_condition.npy", mmap_mode="r")[selected],
        np.float32,
    )
    mask = np.asarray(
        np.load(dataset_dir / "agent_mask.npy", mmap_mode="r")[selected],
        np.float32,
    )
    pairs = np.asarray(
        np.load(dataset_dir / "conflict_pair_mask.npy", mmap_mode="r")[selected],
        np.uint8,
    )
    return {
        "features": risk_head_inputs(latent, plan, agents, mask, pairs),
        "target": np.asarray(
            np.load(
                dataset_dir / "adverse_safety_outcome_label.npy", mmap_mode="r"
            )[selected],
            np.float32,
        ),
        "pet": np.asarray(
            np.load(dataset_dir / f"{pet_name}.npy", mmap_mode="r")[selected],
            np.float32,
        ),
        "group_id": np.asarray(
            np.load(dataset_dir / "counterfactual_group_id.npy", mmap_mode="r")
            [selected]
        ).astype(str),
        "seed": seed[selected],
        "latent_dimension": latent.shape[-1],
        "plan_dimension": plan.shape[-1],
        "maximum_agents": agents.shape[1],
        "agent_condition_dimension": agents.shape[2],
    }


def _validate_dataset_contracts(
    general: Mapping[str, Any], strict: Mapping[str, Any]
) -> None:
    common_valid = all(
        manifest.get("label_semantics") == JOINT_COUNTERFACTUAL_LABEL_SEMANTICS
        and manifest.get("approved_counterfactual_branch_source")
        and int(manifest.get("seed100_access_count", -1)) == 0
        and float(manifest.get("config", {}).get("trajectory_horizon_seconds", 0.0))
        == 10.0
        for manifest in (general, strict)
    )
    if (
        not common_valid
        or not general.get("approved_for_joint_plan_trajectory_training")
        or not strict.get("approved_for_long_horizon_pet_risk_training")
        or sorted(strict.get("counterfactual_required_seeds", ())) != [7, 13, 21]
        or strict.get("counterfactual_validation_seed") is not None
        or general.get("observational_content_sha256")
        != strict.get("observational_content_sha256")
        or general.get("world_model_checkpoint_sha256")
        != strict.get("world_model_checkpoint_sha256")
    ):
        raise ValueError("Long-horizon risk dataset contract failed.")


def _validate_model_dimensions(
    config: JointLongHorizonRiskConfig,
    general: Mapping[str, Any],
    strict: Mapping[str, Any],
) -> None:
    expected = (
        config.latent_dimension,
        config.plan_dimension,
        config.maximum_agents,
        config.agent_condition_dimension,
    )
    for values in (general, strict):
        actual = (
            values["latent_dimension"],
            values["plan_dimension"],
            values["maximum_agents"],
            values["agent_condition_dimension"],
        )
        if actual != expected:
            raise ValueError("Long-horizon risk model and dataset dimensions differ.")


def _verified_content_hash(
    directory: Path, manifest: Mapping[str, Any]
) -> str:
    value = _directory_hash(directory, tuple(manifest["content_files"]))
    if value != manifest.get("content_sha256"):
        raise ValueError(f"Dataset content hash failed: {directory}")
    return value


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _all_finite(value: Any) -> bool:
    if isinstance(value, Mapping):
        return all(_all_finite(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return all(_all_finite(item) for item in value)
    if isinstance(value, (int, float, np.number)):
        return math.isfinite(float(value))
    return True


__all__ = [
    "JOINT_LONG_HORIZON_RISK_TRAINING_SCHEMA",
    "JointLongHorizonRiskTrainingConfig",
    "binary_metrics",
    "build_same_state_pet_pairs",
    "evaluate_pet_pairs",
    "roc_auc",
    "select_recall_constrained_threshold",
    "train_joint_long_horizon_risk",
]
