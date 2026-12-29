from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import itertools
import json
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

from src.models.diffusion_jax import JAXNoisePredictor
from src.models.joint_counterfactual_dataset_builder import (
    JOINT_COUNTERFACTUAL_LABEL_SEMANTICS,
)
from src.models.joint_diffusion_wm import (
    JointKinematicProjectionConfig,
    JointKinematicTrajectoryProjector,
)


JOINT_DIFFUSION_SAMPLING_GATE_SCHEMA = (
    "joint_counterfactual_diffusion_sampling_gate_v1"
)


@dataclass(frozen=True)
class JointDiffusionSamplingThresholds:
    minimum_group_count: int = 12
    minimum_pair_count: int = 20
    maximum_minade_m: float = 6.0
    maximum_minfde_m: float = 12.0
    maximum_speed_mae_mps: float = 2.0
    minimum_effect_magnitude_correlation: float = 0.25
    minimum_effect_alignment_cosine: float = 0.20
    minimum_effective_group_response_rate: float = 0.80
    minimum_plan_to_stochastic_ratio: float = 0.20
    minimum_predicted_effective_delta_m: float = 0.25
    maximum_ade_regression_fraction: float = 0.05
    minimum_causal_metric_gain: float = 0.05

    def __post_init__(self) -> None:
        positive = (
            self.minimum_group_count,
            self.minimum_pair_count,
            self.maximum_minade_m,
            self.maximum_minfde_m,
            self.maximum_speed_mae_mps,
            self.minimum_predicted_effective_delta_m,
        )
        if min(positive) <= 0.0:
            raise ValueError("Joint sampling thresholds must be positive.")
        bounded = (
            self.minimum_effect_magnitude_correlation,
            self.minimum_effect_alignment_cosine,
            self.minimum_effective_group_response_rate,
            self.minimum_plan_to_stochastic_ratio,
            self.maximum_ade_regression_fraction,
            self.minimum_causal_metric_gain,
        )
        if any(not 0.0 <= value <= 1.0 for value in bounded):
            raise ValueError("Joint sampling fractional thresholds must be in [0, 1].")


def evaluate_joint_diffusion_sampling_gate(
    *,
    checkpoint_dir: Path,
    dataset_dir: Path,
    output_dir: Path,
    baseline_checkpoint_dir: Path | None = None,
    trajectory_samples: int = 16,
    seed: int = 42,
    thresholds: JointDiffusionSamplingThresholds | None = None,
) -> dict[str, Any]:
    if trajectory_samples < 2:
        raise ValueError("Joint sampling gate requires at least two trajectories.")
    if seed != 42:
        raise ValueError("Formal Joint sampling review is reserved for seed42.")
    thresholds = thresholds or JointDiffusionSamplingThresholds()
    dataset_dir = Path(dataset_dir).resolve()
    output_dir = Path(output_dir).resolve()
    manifest = _read_json(dataset_dir / "manifest.json")
    _validate_dataset_manifest(manifest)
    arrays = _load_arrays(dataset_dir)
    selected = np.flatnonzero(
        (arrays["seed"] == seed) & (arrays["sample_origin"] == 1)
    )
    if not len(selected):
        raise RuntimeError("No seed42 Joint counterfactual samples are available.")
    group_indices = _group_indices(arrays["counterfactual_group_id"], selected)
    _validate_groups(arrays, group_indices)

    candidate = _evaluate_checkpoint(
        checkpoint_dir=Path(checkpoint_dir).resolve(),
        dataset_manifest=manifest,
        arrays=arrays,
        group_indices=group_indices,
        trajectory_samples=trajectory_samples,
        seed=seed,
    )
    baseline = None
    if baseline_checkpoint_dir is not None:
        baseline = _evaluate_checkpoint(
            checkpoint_dir=Path(baseline_checkpoint_dir).resolve(),
            dataset_manifest=manifest,
            arrays=arrays,
            group_indices=group_indices,
            trajectory_samples=trajectory_samples,
            seed=seed,
            require_dataset_hash_match=False,
        )

    metrics = candidate["metrics"]
    checks = {
        "seed42_only": set(int(value) for value in arrays["seed"][selected])
        == {42},
        "seed100_absent": not np.any(arrays["seed"] == 100),
        "minimum_group_count": int(metrics["group_count"])
        >= thresholds.minimum_group_count,
        "minimum_pair_count": int(metrics["pair_count"])
        >= thresholds.minimum_pair_count,
        "finite_predictions": bool(metrics["finite_predictions"]),
        "projected_dynamics_valid": bool(metrics["projected_dynamics_valid"]),
        "trajectory_minade": float(metrics["mean_minade_m"])
        <= thresholds.maximum_minade_m,
        "trajectory_minfde": float(metrics["mean_minfde_m"])
        <= thresholds.maximum_minfde_m,
        "trajectory_speed_mae": float(metrics["mean_best_ade_speed_mae_mps"])
        <= thresholds.maximum_speed_mae_mps,
        "causal_effect_magnitude_correlation": float(
            metrics["effect_magnitude_pearson_correlation"]
        )
        >= thresholds.minimum_effect_magnitude_correlation,
        "causal_effect_alignment": float(metrics["mean_effect_alignment_cosine"])
        >= thresholds.minimum_effect_alignment_cosine,
        "effective_group_response": float(metrics["effective_group_response_rate"])
        >= thresholds.minimum_effective_group_response_rate,
        "plan_signal_over_stochastic_noise": float(
            metrics["plan_to_stochastic_response_ratio"]
        )
        >= thresholds.minimum_plan_to_stochastic_ratio,
    }
    comparison: dict[str, Any] | None = None
    if baseline is not None:
        baseline_metrics = baseline["metrics"]
        correlation_gain = float(
            metrics["effect_magnitude_pearson_correlation"]
            - baseline_metrics["effect_magnitude_pearson_correlation"]
        )
        alignment_gain = float(
            metrics["mean_effect_alignment_cosine"]
            - baseline_metrics["mean_effect_alignment_cosine"]
        )
        ade_ratio = float(
            metrics["mean_minade_m"]
            / max(float(baseline_metrics["mean_minade_m"]), 1.0e-8)
        )
        causal_gain = max(correlation_gain, alignment_gain)
        checks["improves_over_observational_baseline"] = bool(
            causal_gain >= thresholds.minimum_causal_metric_gain
        )
        checks["fidelity_not_regressed_vs_baseline"] = bool(
            ade_ratio <= 1.0 + thresholds.maximum_ade_regression_fraction
        )
        comparison = {
            "correlation_gain": correlation_gain,
            "alignment_gain": alignment_gain,
            "maximum_causal_metric_gain": causal_gain,
            "minade_ratio_candidate_over_baseline": ade_ratio,
        }

    output_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(output_dir / "candidate_row_metrics.jsonl", candidate["row_metrics"])
    _write_jsonl(output_dir / "candidate_pair_metrics.jsonl", candidate["pair_metrics"])
    if baseline is not None:
        _write_jsonl(
            output_dir / "baseline_row_metrics.jsonl", baseline["row_metrics"]
        )
        _write_jsonl(
            output_dir / "baseline_pair_metrics.jsonl", baseline["pair_metrics"]
        )
    approved = all(checks.values())
    result = {
        "schema_version": JOINT_DIFFUSION_SAMPLING_GATE_SCHEMA,
        "dataset_content_sha256": manifest["content_sha256"],
        "dataset_label_semantics": manifest["label_semantics"],
        "candidate_checkpoint": candidate["checkpoint"],
        "baseline_checkpoint": (
            baseline["checkpoint"] if baseline is not None else None
        ),
        "trajectory_samples": trajectory_samples,
        "common_noise_across_counterfactual_alternatives": True,
        "evaluation_seed": seed,
        "gradient_update_count": 0,
        "sumo_access_count": 0,
        "seed100_access_count": 0,
        "thresholds": asdict(thresholds),
        "candidate_metrics": metrics,
        "baseline_metrics": (
            baseline["metrics"] if baseline is not None else None
        ),
        "candidate_vs_baseline": comparison,
        "checks": checks,
        "all_sampling_checks_passed": approved,
        "approved_for_joint_trajectory_sampling": approved,
        "approved_for_collision_risk_decision": False,
        "approved_for_control": False,
        "collision_risk_calibration_required": True,
        "row_metrics_sha256": _sha256(
            output_dir / "candidate_row_metrics.jsonl"
        ),
        "pair_metrics_sha256": _sha256(
            output_dir / "candidate_pair_metrics.jsonl"
        ),
    }
    (output_dir / "sampling_gate.json").write_text(
        json.dumps(result, indent=2, sort_keys=True), encoding="utf-8"
    )
    return result


def _evaluate_checkpoint(
    *,
    checkpoint_dir: Path,
    dataset_manifest: Mapping[str, Any],
    arrays: Mapping[str, np.ndarray],
    group_indices: Mapping[str, np.ndarray],
    trajectory_samples: int,
    seed: int,
    require_dataset_hash_match: bool = True,
) -> dict[str, Any]:
    checkpoint_manifest = _read_json(checkpoint_dir / "manifest.json")
    checkpoint_dataset_hash = checkpoint_manifest.get("dataset_metadata", {}).get(
        "source_sha256"
    )
    if require_dataset_hash_match and checkpoint_dataset_hash != dataset_manifest.get(
        "content_sha256"
    ):
        raise ValueError("Joint candidate checkpoint and sampling dataset differ.")
    predictor = JAXNoisePredictor(checkpoint_dir)
    config = predictor.trainer.config
    expected = dataset_manifest["config"]
    if (
        config.horizon != int(expected["horizon"])
        or config.maximum_agents != int(expected["maximum_agents"])
        or config.trajectory_dimensions != int(expected["trajectory_dimensions"])
        or config.agent_condition_dimension
        != int(expected["agent_condition_dimension"])
        or config.condition_dimension != int(expected["condition_dimension"])
    ):
        raise ValueError("Joint sampling checkpoint dimensions differ from dataset.")
    row_metrics: list[dict[str, Any]] = []
    pair_metrics: list[dict[str, Any]] = []
    projection_audits: list[dict[str, Any]] = []
    predicted_group_responses: list[bool] = []
    plan_response_values: list[float] = []
    stochastic_response_values: list[float] = []
    all_finite = True
    position_scale = float(
        dataset_manifest["normalization"]["position_scale_meters"]
    )
    speed_scale = float(dataset_manifest["normalization"]["speed_scale_mps"])
    trajectory_step_seconds = float(expected.get("trajectory_step_seconds", 0.2))
    projector = JointKinematicTrajectoryProjector(
        JointKinematicProjectionConfig(step_seconds=trajectory_step_seconds)
    )

    for group_offset, (group_id, indices) in enumerate(sorted(group_indices.items())):
        conditions = np.concatenate(
            (arrays["rssm_latent"][indices], arrays["phase_embedding"][indices]),
            axis=-1,
        ).astype(np.float32)
        agent_masks = arrays["agent_mask"][indices].astype(np.float32)
        agent_conditions = arrays["agent_condition"][indices].astype(np.float32)
        group_rng = np.random.default_rng(seed * 10_000 + group_offset)
        sample_shape = (
            trajectory_samples,
            config.horizon,
            config.maximum_agents,
            config.trajectory_dimensions,
        )
        common_initial = group_rng.standard_normal(sample_shape).astype(np.float32)
        common_noises = np.zeros(
            (config.diffusion_steps, *sample_shape), np.float32
        )
        for diffusion_step in range(config.diffusion_steps - 1, 0, -1):
            common_noises[diffusion_step] = group_rng.standard_normal(
                sample_shape
            ).astype(np.float32)
        raw_relative = predictor.sample_trajectory_batch(
            np.repeat(common_initial[None, ...], len(indices), axis=0),
            np.repeat(common_noises[:, None, ...], len(indices), axis=1),
            conditions,
            agent_masks,
            agent_conditions,
        )
        all_finite = all_finite and bool(np.isfinite(raw_relative).all())
        projected_group: list[np.ndarray] = []
        truth_group: list[np.ndarray] = []
        mask_group: list[np.ndarray] = []
        for local_index, dataset_index in enumerate(indices):
            initial_position = agent_conditions[local_index, :, :2]
            raw_absolute = np.asarray(raw_relative[local_index], np.float32).copy()
            raw_absolute[..., :2] += initial_position[None, None, :, :]
            truth_absolute = np.asarray(
                arrays["trajectory"][dataset_index], np.float32
            ).copy()
            truth_absolute[..., :2] += initial_position[None, :, :]
            temporal_mask = np.asarray(
                arrays["trajectory_mask"][dataset_index], np.float32
            )
            projected, projection_audit = projector.project(
                raw_absolute,
                agent_conditions[local_index],
                agent_masks[local_index],
            )
            projection_audits.append(projection_audit)
            error = trajectory_sample_errors(
                projected,
                truth_absolute,
                temporal_mask,
                position_scale_m=position_scale,
                speed_scale_mps=speed_scale,
            )
            best_ade = int(np.argmin(error["ade_m"]))
            row_metrics.append(
                {
                    "group_id": group_id,
                    "dataset_index": int(dataset_index),
                    "strategy": str(arrays["branch_strategy"][dataset_index]),
                    "minade_m": float(error["ade_m"][best_ade]),
                    "best_ade_fde_m": float(error["fde_m"][best_ade]),
                    "minfde_m": float(np.min(error["fde_m"])),
                    "best_ade_speed_mae_mps": float(
                        error["speed_mae_mps"][best_ade]
                    ),
                    "best_sample_index": best_ade,
                    "valid_agent_frame_count": int(np.count_nonzero(temporal_mask)),
                }
            )
            projected_group.append(projected)
            truth_group.append(truth_absolute)
            mask_group.append(temporal_mask)

        maximum_group_predicted_delta = 0.0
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
            maximum_group_predicted_delta = max(
                maximum_group_predicted_delta,
                float(pair["predicted_maximum_delta_m"]),
            )
            plan_response_values.append(float(pair["predicted_effect_rms_m"]))
            pair_metrics.append(
                {
                    "group_id": group_id,
                    "left_dataset_index": int(indices[left]),
                    "right_dataset_index": int(indices[right]),
                    "left_strategy": str(arrays["branch_strategy"][indices[left]]),
                    "right_strategy": str(arrays["branch_strategy"][indices[right]]),
                    **pair,
                }
            )
        predicted_group_responses.append(
            maximum_group_predicted_delta
            >= JointDiffusionSamplingThresholds().minimum_predicted_effective_delta_m
        )
        for projected in projected_group:
            stochastic_response_values.append(
                stochastic_trajectory_rms(
                    projected, position_scale_m=position_scale
                )
            )

    actual_effect = np.asarray(
        [row["actual_maximum_delta_m"] for row in pair_metrics], np.float64
    )
    predicted_effect = np.asarray(
        [row["predicted_maximum_delta_m"] for row in pair_metrics], np.float64
    )
    alignment = np.asarray(
        [row["effect_alignment_cosine"] for row in pair_metrics], np.float64
    )
    row_minade = np.asarray([row["minade_m"] for row in row_metrics], np.float64)
    row_best_fde = np.asarray(
        [row["best_ade_fde_m"] for row in row_metrics], np.float64
    )
    row_minfde = np.asarray([row["minfde_m"] for row in row_metrics], np.float64)
    row_speed = np.asarray(
        [row["best_ade_speed_mae_mps"] for row in row_metrics], np.float64
    )
    projection_valid = all(
        bool(row["all_projected_dynamics_valid"]) for row in projection_audits
    )
    metrics = {
        "group_count": len(group_indices),
        "row_count": len(row_metrics),
        "pair_count": len(pair_metrics),
        "finite_predictions": all_finite,
        "mean_minade_m": float(np.mean(row_minade)),
        "p95_minade_m": float(np.percentile(row_minade, 95)),
        "mean_best_ade_fde_m": float(np.mean(row_best_fde)),
        "mean_minfde_m": float(np.mean(row_minfde)),
        "mean_best_ade_speed_mae_mps": float(np.mean(row_speed)),
        "effect_magnitude_pearson_correlation": _safe_correlation(
            actual_effect, predicted_effect
        ),
        "effect_magnitude_spearman_correlation": _rank_correlation(
            actual_effect, predicted_effect
        ),
        "mean_effect_alignment_cosine": float(np.mean(alignment)),
        "median_effect_alignment_cosine": float(np.median(alignment)),
        "effective_group_response_rate": float(np.mean(predicted_group_responses)),
        "mean_predicted_effect_rms_m": float(np.mean(plan_response_values)),
        "mean_stochastic_trajectory_rms_m": float(
            np.mean(stochastic_response_values)
        ),
        "plan_to_stochastic_response_ratio": float(
            np.mean(plan_response_values)
            / max(np.mean(stochastic_response_values), 1.0e-8)
        ),
        "projected_dynamics_valid": projection_valid,
        "projected_speed_violation_count": int(
            sum(row["projected_speed_violation_count"] for row in projection_audits)
        ),
        "projected_acceleration_violation_count": int(
            sum(
                row["projected_acceleration_violation_count"]
                for row in projection_audits
            )
        ),
        "maximum_projected_kinematic_residual_m": float(
            max(
                row["maximum_projected_kinematic_residual_m"]
                for row in projection_audits
            )
        ),
    }
    return {
        "checkpoint": {
            "path": str(checkpoint_dir),
            "checkpoint_sha256": checkpoint_manifest["checkpoint_sha256"],
            "global_step": int(checkpoint_manifest["global_step"]),
            "training_dataset_sha256": checkpoint_dataset_hash,
            "evaluation_dataset_hash_match": checkpoint_dataset_hash
            == dataset_manifest["content_sha256"],
        },
        "trajectory_step_seconds": trajectory_step_seconds,
        "metrics": metrics,
        "row_metrics": row_metrics,
        "pair_metrics": pair_metrics,
    }


def trajectory_sample_errors(
    predicted: np.ndarray,
    actual: np.ndarray,
    temporal_mask: np.ndarray,
    *,
    position_scale_m: float,
    speed_scale_mps: float,
) -> dict[str, np.ndarray]:
    predicted = np.asarray(predicted, np.float64)
    actual = np.asarray(actual, np.float64)
    mask = np.asarray(temporal_mask, bool)
    if predicted.ndim != 4 or actual.shape != predicted.shape[1:]:
        raise ValueError("Joint trajectory error tensor shapes are invalid.")
    if mask.shape != actual.shape[:2] or not np.any(mask):
        raise ValueError("Joint trajectory error mask is invalid or empty.")
    position_error = (
        np.linalg.norm(predicted[..., :2] - actual[None, ..., :2], axis=-1)
        * position_scale_m
    )
    speed_error = (
        np.abs(predicted[..., 2] - actual[None, ..., 2]) * speed_scale_mps
    )
    ade = position_error[:, mask].mean(axis=1)
    speed_mae = speed_error[:, mask].mean(axis=1)
    terminal_errors: list[np.ndarray] = []
    for agent in np.flatnonzero(mask.any(axis=0)):
        last = int(np.flatnonzero(mask[:, agent])[-1])
        terminal_errors.append(position_error[:, last, agent])
    fde = np.stack(terminal_errors, axis=1).mean(axis=1)
    return {"ade_m": ade, "fde_m": fde, "speed_mae_mps": speed_mae}


def paired_counterfactual_effect_metrics(
    *,
    predicted_left: np.ndarray,
    predicted_right: np.ndarray,
    actual_left: np.ndarray,
    actual_right: np.ndarray,
    mask_left: np.ndarray,
    mask_right: np.ndarray,
    position_scale_m: float,
) -> dict[str, float]:
    left = np.asarray(predicted_left, np.float64)
    right = np.asarray(predicted_right, np.float64)
    if left.shape != right.shape or left.ndim != 4:
        raise ValueError("Paired predicted Joint trajectories differ in shape.")
    actual_left = np.asarray(actual_left, np.float64)
    actual_right = np.asarray(actual_right, np.float64)
    common = np.asarray(mask_left, bool) & np.asarray(mask_right, bool)
    if not np.any(common):
        raise ValueError("Paired Joint alternatives have no common future frames.")
    actual_difference = (
        actual_left[..., :2] - actual_right[..., :2]
    )[common] * position_scale_m
    predicted_difference = (
        left[..., :2] - right[..., :2]
    )[:, common] * position_scale_m
    predicted_mean_difference = predicted_difference.mean(axis=0)
    actual_flat = actual_difference.reshape(-1)
    predicted_flat = predicted_mean_difference.reshape(-1)
    actual_squared_norm = float(np.dot(actual_flat, actual_flat))
    predicted_squared_norm = float(np.dot(predicted_flat, predicted_flat))
    effect_dot_product = float(np.dot(actual_flat, predicted_flat))
    actual_norm = float(np.sqrt(actual_squared_norm))
    predicted_norm = float(np.sqrt(predicted_squared_norm))
    alignment = float(
        effect_dot_product / max(actual_norm * predicted_norm, 1.0e-8)
    )
    actual_maximum = float(np.max(np.linalg.norm(actual_difference, axis=-1)))
    mean_samplewise_maximum = float(
        np.mean(np.max(np.linalg.norm(predicted_difference, axis=-1), axis=1))
    )
    predicted_maximum = float(
        np.max(np.linalg.norm(predicted_mean_difference, axis=-1))
    )
    return {
        "actual_maximum_delta_m": actual_maximum,
        "predicted_maximum_delta_m": predicted_maximum,
        "mean_samplewise_maximum_delta_m": mean_samplewise_maximum,
        "actual_effect_rms_m": float(
            np.sqrt(np.mean(np.square(actual_difference)))
        ),
        "predicted_effect_rms_m": float(
            np.sqrt(np.mean(np.square(predicted_mean_difference)))
        ),
        "effect_alignment_cosine": alignment,
        "effect_dot_product_m2": effect_dot_product,
        "actual_effect_squared_norm_m2": actual_squared_norm,
        "predicted_effect_squared_norm_m2": predicted_squared_norm,
    }


def dataset_counterfactual_effect_alignment(
    pair_metrics: Iterable[Mapping[str, float]],
) -> float:
    """Compute one cosine after concatenating all paired intervention effects."""
    rows = tuple(pair_metrics)
    if not rows:
        raise ValueError("Dataset effect alignment requires counterfactual pairs.")
    dot_product = sum(float(row["effect_dot_product_m2"]) for row in rows)
    actual_squared_norm = sum(
        float(row["actual_effect_squared_norm_m2"]) for row in rows
    )
    predicted_squared_norm = sum(
        float(row["predicted_effect_squared_norm_m2"]) for row in rows
    )
    denominator = float(np.sqrt(actual_squared_norm * predicted_squared_norm))
    return float(dot_product / max(denominator, 1.0e-8))


def stochastic_trajectory_rms(
    predicted: np.ndarray, *, position_scale_m: float
) -> float:
    values = np.asarray(predicted, np.float64)
    if values.ndim != 4 or values.shape[0] < 2:
        raise ValueError("Stochastic Joint trajectories require multiple samples.")
    centered = values[..., :2] - values[..., :2].mean(axis=0, keepdims=True)
    return float(np.sqrt(np.mean(np.square(centered))) * position_scale_m)


def _validate_dataset_manifest(manifest: Mapping[str, Any]) -> None:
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
        "no_current_action": int(
            manifest.get("current_joint_action_in_source_latent_count", -1)
        )
        == 0,
        "seed42_validation": int(manifest.get("validation_seed", -1)) == 42,
        "seed100_absent": int(manifest.get("seed100_access_count", -1)) == 0,
        "temporal_mask": manifest.get("trajectory_mask_semantics")
        == (
            "source_slots_only_while_present_in_future_sumo_frame;_"
            "departed_terminal_hold_values_are_padding_and_masked_from_loss"
        ),
        "not_risk_approved": not bool(
            manifest.get("approved_for_collision_risk_calibration")
        ),
    }
    if not all(checks.values()):
        raise ValueError(f"Joint sampling dataset contract failed: {checks}")


def _load_arrays(directory: Path) -> dict[str, np.ndarray]:
    names = (
        "trajectory",
        "rssm_latent",
        "phase_embedding",
        "agent_mask",
        "trajectory_mask",
        "agent_condition",
        "seed",
        "sample_origin",
        "counterfactual_group_id",
        "branch_strategy",
        "agent_id",
    )
    return {
        name: np.load(directory / f"{name}.npy", mmap_mode="r", allow_pickle=False)
        for name in names
    }


def _group_indices(
    group_id: np.ndarray, selected: np.ndarray
) -> dict[str, np.ndarray]:
    result: dict[str, list[int]] = {}
    for index in selected:
        result.setdefault(str(group_id[index]), []).append(int(index))
    return {
        key: np.asarray(indices, np.int64) for key, indices in result.items()
    }


def _validate_groups(
    arrays: Mapping[str, np.ndarray], groups: Mapping[str, np.ndarray]
) -> None:
    for group_id, indices in groups.items():
        if not group_id or len(indices) < 2:
            raise ValueError("Joint counterfactual group lacks alternatives.")
        reference = int(indices[0])
        for index in indices[1:]:
            if not np.array_equal(
                arrays["rssm_latent"][reference], arrays["rssm_latent"][index]
            ):
                raise ValueError("Same-state Joint alternatives have different latents.")
            if not np.array_equal(
                arrays["agent_id"][reference], arrays["agent_id"][index]
            ):
                raise ValueError("Same-state Joint alternatives have different slots.")
            if not np.array_equal(
                arrays["agent_mask"][reference], arrays["agent_mask"][index]
            ):
                raise ValueError("Same-state Joint alternatives have different masks.")
            if not np.allclose(
                arrays["agent_condition"][reference, :, :19],
                arrays["agent_condition"][index, :, :19],
                atol=1.0e-6,
            ):
                raise ValueError("Same-state Joint alternatives have different states.")


def _safe_correlation(left: np.ndarray, right: np.ndarray) -> float:
    if len(left) < 2 or np.std(left) <= 1.0e-12 or np.std(right) <= 1.0e-12:
        return 0.0
    return float(np.corrcoef(left, right)[0, 1])


def _rank_correlation(left: np.ndarray, right: np.ndarray) -> float:
    return _safe_correlation(_average_ranks(left), _average_ranks(right))


def _average_ranks(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, np.float64)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), np.float64)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and values[order[end]] == values[order[start]]:
            end += 1
        ranks[order[start:end]] = 0.5 * (start + end - 1)
        start = end
    return ranks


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
