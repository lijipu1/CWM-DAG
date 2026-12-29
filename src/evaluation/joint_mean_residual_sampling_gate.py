from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import itertools
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from src.evaluation.joint_diffusion_sampling_gate import (
    _group_indices,
    _load_arrays,
    _rank_correlation,
    _safe_correlation,
    _validate_groups,
    dataset_counterfactual_effect_alignment,
    paired_counterfactual_effect_metrics,
    stochastic_trajectory_rms,
    trajectory_sample_errors,
)
from src.models.joint_diffusion_wm import (
    JointKinematicProjectionConfig,
    JointKinematicTrajectoryProjector,
)
from src.models.joint_mean_residual_diffusion import (
    JOINT_MEAN_RESIDUAL_FUSION_SCHEMA,
    JOINT_RESIDUAL_SAMPLE_CENTERING,
    JointMeanResidualDiffusionPredictor,
)


JOINT_MEAN_RESIDUAL_SAMPLING_GATE_SCHEMA = (
    "joint_mean_residual_diffusion_seed42_sampling_gate_v2"
)
JOINT_CAUSAL_EFFECT_ESTIMAND = "difference_of_ensemble_means"


@dataclass(frozen=True)
class JointMeanResidualSamplingThresholds:
    minimum_group_count: int = 12
    minimum_pair_count: int = 20
    maximum_minade_m: float = 4.5
    maximum_minfde_m: float = 10.0
    maximum_speed_mae_mps: float = 2.0
    minimum_effect_pearson_correlation: float = 0.25
    minimum_effect_spearman_correlation: float = 0.25
    minimum_dataset_effect_alignment_cosine: float = 0.20
    minimum_group_response_rate: float = 0.80
    minimum_plan_to_stochastic_ratio: float = 0.20
    minimum_predicted_delta_m: float = 0.25
    minimum_stochastic_rms_m: float = 0.05
    maximum_stochastic_rms_m: float = 4.0


def evaluate_joint_mean_residual_sampling_gate(
    *,
    mean_checkpoint_dir: Path,
    residual_checkpoint_dir: Path,
    residual_dataset_dir: Path,
    source_dataset_dir: Path,
    mean_gate_path: Path,
    output_dir: Path,
    trajectory_samples: int = 16,
    seed: int = 42,
    thresholds: JointMeanResidualSamplingThresholds | None = None,
    residual_temperature: float = 1.0,
    temperature_calibration_path: Path | None = None,
) -> dict[str, Any]:
    if trajectory_samples < 2:
        raise ValueError("Joint fusion sampling requires multiple trajectories.")
    if seed != 42:
        raise ValueError("Formal Joint fusion review is reserved for seed42.")
    thresholds = thresholds or JointMeanResidualSamplingThresholds()
    source_dataset_dir = Path(source_dataset_dir).resolve()
    residual_dataset_dir = Path(residual_dataset_dir).resolve()
    output_dir = Path(output_dir).resolve()
    source_manifest = _read_json(source_dataset_dir / "manifest.json")
    residual_manifest = _read_json(residual_dataset_dir / "manifest.json")
    if residual_manifest.get("source_dataset_content_sha256") != source_manifest.get(
        "content_sha256"
    ):
        raise ValueError("Joint fusion source and residual datasets differ.")
    arrays = _load_arrays(source_dataset_dir)
    selected = np.flatnonzero(
        (arrays["seed"] == seed) & (arrays["sample_origin"] == 1)
    )
    groups = _group_indices(arrays["counterfactual_group_id"], selected)
    _validate_groups(arrays, groups)
    predictor = JointMeanResidualDiffusionPredictor(
        mean_checkpoint_dir=mean_checkpoint_dir,
        residual_checkpoint_dir=residual_checkpoint_dir,
        residual_dataset_dir=residual_dataset_dir,
        mean_gate_path=mean_gate_path,
        residual_temperature=residual_temperature,
    )
    calibration = _validate_temperature_calibration(
        temperature_calibration_path,
        predictor.audit(),
        residual_temperature,
    )
    metrics, row_metrics, pair_metrics, projection_audits = _evaluate(
        predictor=predictor,
        arrays=arrays,
        groups=groups,
        manifest=source_manifest,
        trajectory_samples=trajectory_samples,
        seed=seed,
        minimum_predicted_delta_m=thresholds.minimum_predicted_delta_m,
    )
    checks = {
        "seed42_only": set(int(value) for value in arrays["seed"][selected])
        == {42},
        "seed100_absent": not np.any(arrays["seed"] == 100),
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
        "nondegenerate_stochasticity": metrics["mean_stochastic_residual_rms_m"]
        >= thresholds.minimum_stochastic_rms_m,
        "bounded_stochasticity": metrics["mean_stochastic_residual_rms_m"]
        <= thresholds.maximum_stochastic_rms_m,
    }
    approved = all(checks.values())
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(output_dir / "row_metrics.jsonl", row_metrics)
    _write_jsonl(output_dir / "pair_metrics.jsonl", pair_metrics)
    result = {
        "schema_version": JOINT_MEAN_RESIDUAL_SAMPLING_GATE_SCHEMA,
        "source_dataset_content_sha256": source_manifest["content_sha256"],
        "residual_dataset_content_sha256": residual_manifest["content_sha256"],
        "fusion_dependencies": predictor.audit(),
        "trajectory_samples": trajectory_samples,
        "evaluation_seed": seed,
        "common_noise_across_counterfactual_alternatives": True,
        "causal_effect_estimand": JOINT_CAUSAL_EFFECT_ESTIMAND,
        "residual_temperature": residual_temperature,
        "temperature_calibration": calibration,
        "thresholds": asdict(thresholds),
        "metrics": metrics,
        "checks": checks,
        "projection_audit_count": len(projection_audits),
        "row_metrics_sha256": _sha256(output_dir / "row_metrics.jsonl"),
        "pair_metrics_sha256": _sha256(output_dir / "pair_metrics.jsonl"),
        "gradient_update_count": 0,
        "sumo_access_count": 0,
        "seed100_access_count": 0,
        "all_sampling_checks_passed": approved and calibration is not None,
        "approved_for_joint_trajectory_sampling": approved
        and calibration is not None,
        "approved_for_collision_risk_decision": False,
        "approved_for_control": False,
        "collision_risk_calibration_required": True,
    }
    (output_dir / "sampling_gate.json").write_text(
        json.dumps(result, indent=2, sort_keys=True), encoding="utf-8"
    )
    return result


def _validate_temperature_calibration(
    path: Path | None,
    dependencies: Mapping[str, Any],
    temperature: float,
) -> dict[str, Any] | None:
    if path is None:
        return None
    path = Path(path).resolve()
    calibration = _read_json(path)
    checks = {
        "schema": calibration.get("schema_version")
        == "joint_residual_temperature_calibration_train_seeds_v2",
        "approved": calibration.get("approved_for_seed42_sampling_review") is True,
        "temperature": float(calibration.get("selected_temperature", -1.0))
        == float(temperature),
        "source_dataset": calibration.get("source_dataset_content_sha256")
        == dependencies.get("source_dataset_content_sha256"),
        "residual_dataset": calibration.get("residual_dataset_content_sha256")
        == dependencies.get("residual_dataset_content_sha256"),
        "mean_checkpoint": calibration.get("mean_checkpoint_sha256")
        == dependencies.get("mean_checkpoint_sha256"),
        "residual_checkpoint": calibration.get("residual_checkpoint_sha256")
        == dependencies.get("residual_checkpoint_sha256"),
        "fusion_schema": calibration.get("fusion_schema_version")
        == JOINT_MEAN_RESIDUAL_FUSION_SCHEMA,
        "residual_centering": calibration.get("residual_sample_centering")
        == JOINT_RESIDUAL_SAMPLE_CENTERING,
        "causal_effect_estimand": calibration.get("causal_effect_estimand")
        == JOINT_CAUSAL_EFFECT_ESTIMAND,
        "train_seeds": calibration.get("calibration_seeds") == [7, 13, 21],
        "seed42_metrics_absent": int(
            calibration.get("seed42_metric_access_count", -1)
        )
        == 0,
        "seed100_absent": int(calibration.get("seed100_access_count", -1)) == 0,
    }
    if not all(checks.values()):
        raise ValueError(f"Joint residual temperature calibration failed: {checks}")
    return {
        "path": str(path),
        "sha256": _sha256(path),
        "selected_temperature": float(calibration["selected_temperature"]),
        "all_checks_passed": True,
    }


def _evaluate(
    *,
    predictor: JointMeanResidualDiffusionPredictor,
    arrays: Mapping[str, np.ndarray],
    groups: Mapping[str, np.ndarray],
    manifest: Mapping[str, Any],
    trajectory_samples: int,
    seed: int,
    minimum_predicted_delta_m: float,
) -> tuple[
    dict[str, Any],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    config = predictor.residual_predictor.trainer.config
    position_scale = float(manifest["normalization"]["position_scale_meters"])
    speed_scale = float(manifest["normalization"]["speed_scale_mps"])
    rows: list[dict[str, Any]] = []
    pairs: list[dict[str, Any]] = []
    projection_audits: list[dict[str, Any]] = []
    group_responses: list[bool] = []
    stochastic_residual_rms: list[float] = []
    all_finite = True
    trajectory_step_seconds = float(
        manifest.get("config", {}).get("trajectory_step_seconds", 0.2)
    )
    projector = JointKinematicTrajectoryProjector(
        JointKinematicProjectionConfig(step_seconds=trajectory_step_seconds)
    )
    for group_offset, (group_id, indices) in enumerate(sorted(groups.items())):
        conditions = np.concatenate(
            (arrays["rssm_latent"][indices], arrays["phase_embedding"][indices]),
            axis=-1,
        ).astype(np.float32)
        masks = arrays["agent_mask"][indices].astype(np.float32)
        agent_conditions = arrays["agent_condition"][indices].astype(np.float32)
        means = predictor.mean_predictor.predict(conditions, masks, agent_conditions)
        shape = (
            trajectory_samples,
            config.horizon,
            config.maximum_agents,
            config.trajectory_dimensions,
        )
        rng = np.random.default_rng(seed * 10_000 + group_offset)
        common_initial = rng.standard_normal(shape).astype(np.float32)
        common_noises = np.zeros((config.diffusion_steps, *shape), np.float32)
        for step in range(config.diffusion_steps - 1, 0, -1):
            common_noises[step] = rng.standard_normal(shape).astype(np.float32)
        relative = predictor.sample_trajectory_batch(
            np.repeat(common_initial[None], len(indices), axis=0),
            np.repeat(common_noises[:, None], len(indices), axis=1),
            conditions,
            masks,
            agent_conditions,
        )
        residuals = relative - means[:, None]
        all_finite = all_finite and bool(np.isfinite(relative).all())
        projected_group: list[np.ndarray] = []
        truth_group: list[np.ndarray] = []
        mask_group: list[np.ndarray] = []
        for local_index, dataset_index in enumerate(indices):
            initial_position = agent_conditions[local_index, :, :2]
            absolute = relative[local_index].copy()
            absolute[..., :2] += initial_position[None, None]
            truth = np.asarray(arrays["trajectory"][dataset_index]).copy()
            truth[..., :2] += initial_position[None]
            temporal_mask = np.asarray(
                arrays["trajectory_mask"][dataset_index], np.float32
            )
            projected, projection_audit = projector.project(
                absolute, agent_conditions[local_index], masks[local_index]
            )
            projection_audits.append(projection_audit)
            error = trajectory_sample_errors(
                projected,
                truth,
                temporal_mask,
                position_scale_m=position_scale,
                speed_scale_mps=speed_scale,
            )
            best = int(np.argmin(error["ade_m"]))
            rows.append(
                {
                    "group_id": group_id,
                    "dataset_index": int(dataset_index),
                    "strategy": str(arrays["branch_strategy"][dataset_index]),
                    "minade_m": float(error["ade_m"][best]),
                    "minfde_m": float(np.min(error["fde_m"])),
                    "best_ade_speed_mae_mps": float(error["speed_mae_mps"][best]),
                }
            )
            stochastic_residual_rms.append(
                stochastic_trajectory_rms(
                    residuals[local_index], position_scale_m=position_scale
                )
            )
            projected_group.append(projected)
            truth_group.append(truth)
            mask_group.append(temporal_mask)
        maximum_predicted_delta = 0.0
        for left, right in itertools.combinations(range(len(indices)), 2):
            pair = paired_counterfactual_effect_metrics(
                predicted_left=projected_group[left],
                predicted_right=projected_group[right],
                actual_left=truth_group[left],
                actual_right=truth_group[right],
                mask_left=mask_group[left],
                mask_right=mask_group[right],
                position_scale_m=position_scale,
            )
            maximum_predicted_delta = max(
                maximum_predicted_delta,
                float(pair["predicted_maximum_delta_m"]),
            )
            pairs.append(
                {
                    "group_id": group_id,
                    "left_dataset_index": int(indices[left]),
                    "right_dataset_index": int(indices[right]),
                    **pair,
                }
            )
        group_responses.append(
            maximum_predicted_delta >= minimum_predicted_delta_m
        )
    actual_effect = np.asarray(
        [row["actual_maximum_delta_m"] for row in pairs], np.float64
    )
    predicted_effect = np.asarray(
        [row["predicted_maximum_delta_m"] for row in pairs], np.float64
    )
    alignments = np.asarray(
        [row["effect_alignment_cosine"] for row in pairs], np.float64
    )
    plan_response = float(
        np.mean([row["predicted_effect_rms_m"] for row in pairs])
    )
    stochastic_response = float(np.mean(stochastic_residual_rms))
    metrics = {
        "trajectory_step_seconds": trajectory_step_seconds,
        "group_count": len(groups),
        "row_count": len(rows),
        "pair_count": len(pairs),
        "finite_predictions": all_finite,
        "mean_minade_m": float(np.mean([row["minade_m"] for row in rows])),
        "mean_minfde_m": float(np.mean([row["minfde_m"] for row in rows])),
        "mean_best_ade_speed_mae_mps": float(
            np.mean([row["best_ade_speed_mae_mps"] for row in rows])
        ),
        "effect_magnitude_pearson_correlation": _safe_correlation(
            actual_effect, predicted_effect
        ),
        "effect_magnitude_spearman_correlation": _rank_correlation(
            actual_effect, predicted_effect
        ),
        "dataset_effect_alignment_cosine": (
            dataset_counterfactual_effect_alignment(pairs)
        ),
        "mean_pair_effect_alignment_cosine": float(np.mean(alignments)),
        "median_pair_effect_alignment_cosine": float(np.median(alignments)),
        "group_response_rate": float(np.mean(group_responses)),
        "mean_predicted_plan_effect_rms_m": plan_response,
        "mean_stochastic_residual_rms_m": stochastic_response,
        "plan_to_stochastic_response_ratio": plan_response
        / max(stochastic_response, 1.0e-8),
        "projected_dynamics_valid": all(
            bool(row["all_projected_dynamics_valid"])
            for row in projection_audits
        ),
        "maximum_projected_kinematic_residual_m": float(
            max(
                row["maximum_projected_kinematic_residual_m"]
                for row in projection_audits
            )
        ),
    }
    return metrics, rows, pairs, projection_audits


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _write_jsonl(path: Path, rows: list[Mapping[str, Any]]) -> None:
    with Path(path).open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
