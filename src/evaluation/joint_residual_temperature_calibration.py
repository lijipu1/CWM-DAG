from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from src.evaluation.joint_diffusion_sampling_gate import (
    _group_indices,
    _load_arrays,
    _validate_groups,
)
from src.evaluation.joint_mean_residual_sampling_gate import (
    JOINT_CAUSAL_EFFECT_ESTIMAND,
    JointMeanResidualSamplingThresholds,
    _evaluate,
)
from src.models.joint_mean_residual_diffusion import (
    JOINT_MEAN_RESIDUAL_FUSION_SCHEMA,
    JOINT_RESIDUAL_SAMPLE_CENTERING,
    JointMeanResidualDiffusionPredictor,
)


JOINT_RESIDUAL_TEMPERATURE_CALIBRATION_SCHEMA = (
    "joint_residual_temperature_calibration_train_seeds_v2"
)


def calibrate_joint_residual_temperature(
    *,
    mean_checkpoint_dir: Path,
    residual_checkpoint_dir: Path,
    residual_dataset_dir: Path,
    source_dataset_dir: Path,
    mean_gate_path: Path,
    output_path: Path,
    temperatures: Iterable[float] = (1.0, 0.75, 0.5, 0.35, 0.25),
    trajectory_samples: int = 8,
    thresholds: JointMeanResidualSamplingThresholds | None = None,
    minimum_train_plan_to_stochastic_ratio: float = 1.0,
) -> dict[str, Any]:
    temperatures = tuple(float(value) for value in temperatures)
    if (
        not temperatures
        or len(set(temperatures)) != len(temperatures)
        or any(not 0.0 < value <= 1.0 for value in temperatures)
    ):
        raise ValueError("Joint residual temperature candidates are invalid.")
    if trajectory_samples < 2:
        raise ValueError("Joint residual calibration requires multiple samples.")
    if minimum_train_plan_to_stochastic_ratio < 1.0:
        raise ValueError(
            "Joint residual calibration requires a train-side plan margin of at least 1."
        )
    thresholds = thresholds or JointMeanResidualSamplingThresholds()
    source_dataset_dir = Path(source_dataset_dir).resolve()
    residual_dataset_dir = Path(residual_dataset_dir).resolve()
    source_manifest = _read_json(source_dataset_dir / "manifest.json")
    residual_manifest = _read_json(residual_dataset_dir / "manifest.json")
    arrays = _load_arrays(source_dataset_dir)
    selected = np.flatnonzero(
        np.isin(arrays["seed"], (7, 13, 21))
        & (arrays["sample_origin"] == 1)
    )
    if np.any(arrays["seed"][selected] == 42):
        raise RuntimeError("Seed42 entered residual temperature calibration.")
    groups = _group_indices(arrays["counterfactual_group_id"], selected)
    _validate_groups(arrays, groups)
    candidates: list[dict[str, Any]] = []
    dependencies: dict[str, Any] | None = None
    for temperature in sorted(temperatures, reverse=True):
        predictor = JointMeanResidualDiffusionPredictor(
            mean_checkpoint_dir=mean_checkpoint_dir,
            residual_checkpoint_dir=residual_checkpoint_dir,
            residual_dataset_dir=residual_dataset_dir,
            mean_gate_path=mean_gate_path,
            residual_temperature=temperature,
        )
        dependencies = predictor.audit()
        metrics, _rows, _pairs, _audits = _evaluate(
            predictor=predictor,
            arrays=arrays,
            groups=groups,
            manifest=source_manifest,
            trajectory_samples=trajectory_samples,
            seed=7,
            minimum_predicted_delta_m=thresholds.minimum_predicted_delta_m,
        )
        checks = _calibration_checks(
            metrics,
            thresholds,
            minimum_train_plan_to_stochastic_ratio=(
                minimum_train_plan_to_stochastic_ratio
            ),
        )
        candidates.append(
            {
                "temperature": temperature,
                "metrics": metrics,
                "checks": checks,
                "all_checks_passed": all(checks.values()),
            }
        )
    passing = [row for row in candidates if row["all_checks_passed"]]
    selected_candidate = max(passing, key=lambda row: row["temperature"]) if passing else None
    if dependencies is None:
        raise RuntimeError("Joint residual calibration produced no dependencies.")
    output_path = Path(output_path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "schema_version": JOINT_RESIDUAL_TEMPERATURE_CALIBRATION_SCHEMA,
        "source_dataset_content_sha256": source_manifest["content_sha256"],
        "residual_dataset_content_sha256": residual_manifest["content_sha256"],
        "mean_checkpoint_sha256": dependencies["mean_checkpoint_sha256"],
        "residual_checkpoint_sha256": dependencies[
            "residual_checkpoint_sha256"
        ],
        "fusion_schema_version": JOINT_MEAN_RESIDUAL_FUSION_SCHEMA,
        "residual_sample_centering": JOINT_RESIDUAL_SAMPLE_CENTERING,
        "calibration_seeds": [7, 13, 21],
        "calibration_group_count": len(groups),
        "calibration_sample_count": int(len(selected)),
        "trajectory_samples_per_plan": trajectory_samples,
        "common_noise_across_counterfactual_alternatives": True,
        "causal_effect_estimand": JOINT_CAUSAL_EFFECT_ESTIMAND,
        "candidate_temperatures": list(sorted(temperatures, reverse=True)),
        "thresholds": asdict(thresholds),
        "minimum_train_plan_to_stochastic_ratio": (
            minimum_train_plan_to_stochastic_ratio
        ),
        "candidates": candidates,
        "selected_temperature": (
            float(selected_candidate["temperature"])
            if selected_candidate is not None
            else None
        ),
        "selection_rule": "highest_temperature_passing_all_train_seed_checks",
        "seed42_metric_access_count": 0,
        "seed42_gradient_access_count": 0,
        "seed100_access_count": 0,
        "sumo_access_count": 0,
        "approved_for_seed42_sampling_review": selected_candidate is not None,
        "approved_for_collision_risk_decision": False,
        "approved_for_control": False,
    }
    output_path.write_text(
        json.dumps(result, indent=2, sort_keys=True), encoding="utf-8"
    )
    return result


def _calibration_checks(
    metrics: dict[str, Any],
    thresholds: JointMeanResidualSamplingThresholds,
    *,
    minimum_train_plan_to_stochastic_ratio: float,
) -> dict[str, bool]:
    return {
        "minimum_group_count": metrics["group_count"]
        >= thresholds.minimum_group_count,
        "minimum_pair_count": metrics["pair_count"]
        >= thresholds.minimum_pair_count,
        "finite": bool(metrics["finite_predictions"]),
        "dynamics": bool(metrics["projected_dynamics_valid"]),
        "minade": metrics["mean_minade_m"] <= thresholds.maximum_minade_m,
        "minfde": metrics["mean_minfde_m"] <= thresholds.maximum_minfde_m,
        "speed": metrics["mean_best_ade_speed_mae_mps"]
        <= thresholds.maximum_speed_mae_mps,
        "pearson": metrics["effect_magnitude_pearson_correlation"]
        >= thresholds.minimum_effect_pearson_correlation,
        "spearman": metrics["effect_magnitude_spearman_correlation"]
        >= thresholds.minimum_effect_spearman_correlation,
        "alignment": metrics["dataset_effect_alignment_cosine"]
        >= thresholds.minimum_dataset_effect_alignment_cosine,
        "response": metrics["group_response_rate"]
        >= thresholds.minimum_group_response_rate,
        "plan_signal": metrics["plan_to_stochastic_response_ratio"]
        >= thresholds.minimum_plan_to_stochastic_ratio,
        "robust_train_plan_signal_margin": metrics[
            "plan_to_stochastic_response_ratio"
        ]
        >= minimum_train_plan_to_stochastic_ratio,
        "nondegenerate_stochasticity": metrics["mean_stochastic_residual_rms_m"]
        >= thresholds.minimum_stochastic_rms_m,
        "bounded_stochasticity": metrics["mean_stochastic_residual_rms_m"]
        <= thresholds.maximum_stochastic_rms_m,
    }


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value
