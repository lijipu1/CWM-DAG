from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from src.models.diffusion_dataset import _directory_hash
from src.models.diffusion_wm import ProbabilityCalibrator
from src.models.joint_long_horizon_risk_head import JointLongHorizonRiskTrainer
from src.training.joint_long_horizon_risk_training import (
    _load_counterfactual_rows,
    binary_metrics,
)


JOINT_LONG_HORIZON_RISK_GATE_SCHEMA = (
    "joint_long_horizon_risk_frozen_classification_gate_v1"
)


def evaluate_joint_long_horizon_classification_gate(
    *,
    project_root: Path,
    protocol_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """Evaluate the frozen adverse-response head without granting control."""

    project_root = Path(project_root).resolve()
    protocol_path = Path(protocol_path).resolve()
    output_dir = Path(output_dir).resolve()
    protocol = _read_json(protocol_path)
    if protocol.get("schema_version") != (
        "joint_long_horizon_risk_frozen_seed42_protocol_v1"
    ):
        raise ValueError("Long-horizon risk gate protocol is incompatible.")

    candidate = protocol["candidate"]
    checkpoint_dir = _project_path(project_root, candidate["checkpoint_path"])
    calibrator_path = _project_path(
        project_root, candidate["probability_calibrator_path"]
    )
    threshold_path = _project_path(
        project_root, candidate["decision_threshold_path"]
    )
    run_manifest_path = _project_path(
        project_root, candidate["run_manifest_path"]
    )
    artifact_checks = {
        "checkpoint_sha256": _sha256(checkpoint_dir / "checkpoint.pkl")
        == candidate["checkpoint_sha256"],
        "probability_calibrator_sha256": _sha256(calibrator_path)
        == candidate["probability_calibrator_sha256"],
        "decision_threshold_sha256": _sha256(threshold_path)
        == candidate["decision_threshold_sha256"],
        "run_manifest_sha256": _sha256(run_manifest_path)
        == candidate["run_manifest_sha256"],
    }
    if not all(artifact_checks.values()):
        raise ValueError("A frozen long-horizon risk artifact hash changed.")

    dataset_contract = protocol["classification_gate_dataset"]
    dataset_dir = _project_path(project_root, dataset_contract["path"])
    dataset_manifest = _read_json(dataset_dir / "manifest.json")
    dataset_hash = _directory_hash(
        dataset_dir, tuple(dataset_manifest["content_files"])
    )
    if dataset_hash != dataset_contract["content_sha256"]:
        raise ValueError("Frozen classification gate dataset hash changed.")
    checkpoint_manifest = _read_json(checkpoint_dir / "manifest.json")
    if (
        checkpoint_manifest.get("dependencies", {}).get(
            "general_dataset_content_sha256"
        )
        != dataset_hash
        or checkpoint_manifest.get("dependencies", {}).get(
            "seed42_gradient_access_count"
        )
        != 0
    ):
        raise ValueError("Risk checkpoint dependency isolation failed.")

    evaluation_seed = int(dataset_contract["seed"])
    rows = _load_counterfactual_rows(
        dataset_dir,
        allowed_seeds=(evaluation_seed,),
        pet_name="trajectory_horizon_minimum_executed_geometry_pet_seconds",
    )
    target = np.asarray(rows["target"], np.float64)
    if set(np.unique(target).tolist()) != {0.0, 1.0}:
        raise ValueError("Frozen classification gate requires both outcome classes.")

    trainer = JointLongHorizonRiskTrainer.restore(checkpoint_dir)
    raw_probability = np.asarray(trainer.predict(rows["features"]), np.float64)
    calibrator = ProbabilityCalibrator.load(calibrator_path)
    probability = np.asarray(calibrator.apply(raw_probability), np.float64)
    threshold_payload = _read_json(threshold_path)
    decision_threshold = float(threshold_payload["decision_threshold"])
    raw_metrics = binary_metrics(raw_probability, target, threshold=0.5)
    metrics = binary_metrics(
        probability, target, threshold=decision_threshold
    )
    checks = classification_gate_checks(
        metrics,
        thresholds=protocol["thresholds"],
    )
    checks.update(
        {
            "frozen_artifact_hashes": all(artifact_checks.values()),
            "dataset_content_hash": dataset_hash
            == dataset_contract["content_sha256"],
            "seed42_only": set(np.asarray(rows["seed"], np.int32).tolist())
            == {evaluation_seed},
            "both_outcome_classes": set(np.unique(target).tolist())
            == {0.0, 1.0},
            "finite_predictions": bool(
                np.isfinite(raw_probability).all()
                and np.isfinite(probability).all()
            ),
            "no_gradient_or_optimizer_update": trainer.global_step
            == int(checkpoint_manifest["global_step"]),
        }
    )
    passed = all(checks.values())

    output_dir.mkdir(parents=True, exist_ok=True)
    _write_predictions(
        dataset_dir=dataset_dir,
        output_path=output_dir / "classification_predictions.csv",
        evaluation_seed=evaluation_seed,
        raw_probability=raw_probability,
        probability=probability,
        target=target,
        decision_threshold=decision_threshold,
    )
    result = {
        "schema_version": JOINT_LONG_HORIZON_RISK_GATE_SCHEMA,
        "protocol_path": str(protocol_path),
        "protocol_sha256": _sha256(protocol_path),
        "evaluation_seed": evaluation_seed,
        "sample_origin": int(dataset_contract["sample_origin"]),
        "dataset_content_sha256": dataset_hash,
        "candidate_checkpoint_sha256": candidate["checkpoint_sha256"],
        "decision_threshold": decision_threshold,
        "raw_metrics": raw_metrics,
        "calibrated_metrics": metrics,
        "artifact_checks": artifact_checks,
        "checks": checks,
        "classification_gate_passed": passed,
        "strict_pet_gate_status": "pending_independent_target_pair_dataset",
        "gradient_update_count": 0,
        "optimizer_update_count": 0,
        "seed42_metric_access_count": 1,
        "seed100_access_count": 0,
        "approved_for_risk_scoring": False,
        "approved_for_collision_risk_decision": False,
        "approved_for_control": False,
    }
    (output_dir / "classification_gate.json").write_text(
        json.dumps(result, indent=2, sort_keys=True), encoding="utf-8"
    )
    return result


def classification_gate_checks(
    metrics: Mapping[str, float],
    *,
    thresholds: Mapping[str, float],
) -> dict[str, bool]:
    required = (
        "roc_auc",
        "recall",
        "false_positive_rate",
        "brier_skill_score",
    )
    if not all(key in metrics and math.isfinite(float(metrics[key])) for key in required):
        raise ValueError("Classification gate metrics are incomplete or non-finite.")
    return {
        "classification_roc_auc": float(metrics["roc_auc"])
        >= float(thresholds["minimum_classification_roc_auc"]),
        "classification_recall": float(metrics["recall"])
        >= float(thresholds["minimum_classification_recall"]),
        "classification_false_positive_rate": float(
            metrics["false_positive_rate"]
        )
        <= float(thresholds["maximum_classification_false_positive_rate"]),
        "classification_brier_skill_score": float(metrics["brier_skill_score"])
        >= float(thresholds["minimum_classification_brier_skill_score"]),
    }


def _write_predictions(
    *,
    dataset_dir: Path,
    output_path: Path,
    evaluation_seed: int,
    raw_probability: np.ndarray,
    probability: np.ndarray,
    target: np.ndarray,
    decision_threshold: float,
) -> None:
    seed = np.asarray(np.load(dataset_dir / "seed.npy", mmap_mode="r"), np.int32)
    origin = np.asarray(
        np.load(dataset_dir / "sample_origin.npy", mmap_mode="r"), np.uint8
    )
    selected = np.flatnonzero((seed == evaluation_seed) & (origin == 1))
    group = np.asarray(
        np.load(dataset_dir / "counterfactual_group_id.npy", mmap_mode="r")
    ).astype(str)
    strategy = np.asarray(
        np.load(dataset_dir / "branch_strategy.npy", mmap_mode="r")
    ).astype(str)
    simulation_time = np.asarray(
        np.load(dataset_dir / "simulation_time.npy", mmap_mode="r"), np.float64
    )
    if len(selected) != len(target):
        raise RuntimeError("Prediction metadata and evaluated rows differ.")
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
                "dataset_index",
                "counterfactual_group_id",
                "branch_strategy",
                "simulation_time",
                "target",
                "raw_probability",
                "calibrated_probability",
                "predicted_positive",
            ),
        )
        writer.writeheader()
        for local, index in enumerate(selected):
            writer.writerow(
                {
                    "dataset_index": int(index),
                    "counterfactual_group_id": group[index],
                    "branch_strategy": strategy[index],
                    "simulation_time": float(simulation_time[index]),
                    "target": int(target[local] >= 0.5),
                    "raw_probability": float(raw_probability[local]),
                    "calibrated_probability": float(probability[local]),
                    "predicted_positive": int(
                        probability[local] >= decision_threshold
                    ),
                }
            )


def _project_path(project_root: Path, value: str) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (project_root / path).resolve()


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


__all__ = [
    "JOINT_LONG_HORIZON_RISK_GATE_SCHEMA",
    "classification_gate_checks",
    "evaluate_joint_long_horizon_classification_gate",
]
