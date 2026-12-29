from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from src.evaluation.joint_mean_residual_sampling_gate import (
    JOINT_MEAN_RESIDUAL_SAMPLING_GATE_SCHEMA,
)
from src.models.diffusion_wm import DiffusionConditionGuard


JOINT_FUSION_CONDITION_GUARD_SCHEMA = (
    "joint_mean_residual_runtime_condition_guard_v1"
)
JOINT_FUSION_ONLINE_CONDITION_GUARD_SCHEMA = (
    "joint_mean_residual_runtime_condition_guard_v2_online_train_shadow"
)
JOINT_FUSION_GUARD_TRAIN_SEEDS = (7, 13, 21)
JOINT_FUSION_GUARD_VALIDATION_SEED = 42
JOINT_FUSION_GUARD_DETERMINISTIC_DIMENSION = 512


def fit_joint_fusion_condition_guard(
    *,
    source_dataset_dir: Path,
    sampling_gate_path: Path,
    output_dir: Path,
    quantile: float = 0.999,
    margin: float = 1.1,
) -> dict[str, Any]:
    """Fit runtime support from train seeds, then audit seed42 without tuning."""

    source_dataset_dir = Path(source_dataset_dir).resolve()
    sampling_gate_path = Path(sampling_gate_path).resolve()
    if sampling_gate_path.is_dir():
        sampling_gate_path = sampling_gate_path / "sampling_gate.json"
    output_dir = Path(output_dir).resolve()
    source = _read_json(source_dataset_dir / "manifest.json")
    gate = _read_json(sampling_gate_path)
    checks = {
        "sampling_gate_schema": gate.get("schema_version")
        == JOINT_MEAN_RESIDUAL_SAMPLING_GATE_SCHEMA,
        "sampling_gate_passed": gate.get("all_sampling_checks_passed") is True,
        "trajectory_sampling_approved": gate.get(
            "approved_for_joint_trajectory_sampling"
        )
        is True,
        "risk_not_approved": gate.get("approved_for_collision_risk_decision")
        is False,
        "control_not_approved": gate.get("approved_for_control") is False,
        "source_dataset_hash": gate.get("source_dataset_content_sha256")
        == source.get("content_sha256"),
        "source_train_seeds": source.get("train_seeds")
        == list(JOINT_FUSION_GUARD_TRAIN_SEEDS),
        "source_validation_seed": int(source.get("validation_seed", -1))
        == JOINT_FUSION_GUARD_VALIDATION_SEED,
        "causal_latent": source.get("causal_source_latent") is True,
        "previous_action_semantics": source.get("posterior_action_semantics")
        == "previous_joint_action_t_minus_1",
        "no_current_action_leakage": int(
            source.get("current_joint_action_in_source_latent_count", -1)
        )
        == 0,
    }
    if not all(checks.values()):
        raise ValueError(f"Joint fusion guard dependency gate failed: {checks}")

    seeds = np.load(source_dataset_dir / "seed.npy", mmap_mode="r")
    rssm_latent = np.load(
        source_dataset_dir / "rssm_latent.npy", mmap_mode="r"
    )
    plan_embedding = np.load(
        source_dataset_dir / "phase_embedding.npy", mmap_mode="r"
    )
    if rssm_latent.ndim != 2 or plan_embedding.ndim != 2:
        raise ValueError("Joint fusion guard condition arrays must be rank two.")
    if len(seeds) != len(rssm_latent) or len(seeds) != len(plan_embedding):
        raise ValueError("Joint fusion guard condition sample counts differ.")
    if np.any(seeds == 100):
        raise RuntimeError("Forbidden seed100 entered Joint fusion guard data.")
    train_indices = np.flatnonzero(
        np.isin(seeds, JOINT_FUSION_GUARD_TRAIN_SEEDS)
    )
    validation_indices = np.flatnonzero(
        seeds == JOINT_FUSION_GUARD_VALIDATION_SEED
    )
    if not len(train_indices) or not len(validation_indices):
        raise ValueError("Joint fusion guard requires train and seed42 audit rows.")
    condition = np.concatenate([rssm_latent, plan_embedding], axis=-1)
    latent_dimension = int(rssm_latent.shape[-1])
    if latent_dimension <= JOINT_FUSION_GUARD_DETERMINISTIC_DIMENSION:
        raise ValueError("Joint RSSM latent lacks reviewed categorical state.")
    floor = np.full(condition.shape[-1], 1.0e-3, np.float32)
    categorical_probability = 1.0 / 32.0
    categorical_floor = float(
        np.sqrt(categorical_probability * (1.0 - categorical_probability))
    )
    floor[
        JOINT_FUSION_GUARD_DETERMINISTIC_DIMENSION:latent_dimension
    ] = categorical_floor
    # The 128-D plan embedding is produced by bounded hard-validated code.
    # Sparse legal buckets must remain admissible even if rare in finite data.
    floor[latent_dimension:] = 1.0
    guard = DiffusionConditionGuard.fit(
        np.asarray(condition[train_indices], np.float32),
        quantile=quantile,
        margin=margin,
        standard_deviation_floor=floor,
    )
    train_rms_z = _rms_z_batch(guard, condition[train_indices])
    validation_rms_z = _rms_z_batch(guard, condition[validation_indices])
    validation_coverage = float(
        np.mean(validation_rms_z <= guard.maximum_rms_z)
    )
    extreme = guard.mean.copy()
    extreme[0] += (
        guard.standard_deviation[0] * guard.maximum_rms_z * 100.0
    )
    ood_fail_closed = bool(
        not guard.allows(extreme)
        and not guard.allows(np.full_like(guard.mean, np.nan))
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    guard_path = output_dir / "condition_guard.npz"
    guard.save(guard_path)
    result = {
        "schema_version": JOINT_FUSION_CONDITION_GUARD_SCHEMA,
        "source_dataset_path": str(source_dataset_dir),
        "source_dataset_content_sha256": source["content_sha256"],
        "sampling_gate_path": str(sampling_gate_path),
        "sampling_gate_sha256": _sha256(sampling_gate_path),
        "condition_guard_path": str(guard_path),
        "condition_guard_sha256": _sha256(guard_path),
        "condition_dimension": int(condition.shape[-1]),
        "rssm_latent_dimension": latent_dimension,
        "plan_embedding_dimension": int(plan_embedding.shape[-1]),
        "deterministic_dimension": JOINT_FUSION_GUARD_DETERMINISTIC_DIMENSION,
        "categorical_dimension": latent_dimension
        - JOINT_FUSION_GUARD_DETERMINISTIC_DIMENSION,
        "categorical_standard_deviation_floor": categorical_floor,
        "plan_standard_deviation_floor": 1.0,
        "fit_quantile": float(quantile),
        "fit_margin": float(margin),
        "maximum_rms_z": guard.maximum_rms_z,
        "fit_seeds": list(JOINT_FUSION_GUARD_TRAIN_SEEDS),
        "fit_sample_count": int(len(train_indices)),
        "validation_seed": JOINT_FUSION_GUARD_VALIDATION_SEED,
        "validation_sample_count": int(len(validation_indices)),
        "validation_used_for_fitting": False,
        "validation_threshold_tuning_count": 0,
        "validation_coverage": validation_coverage,
        "train_maximum_rms_z": float(np.max(train_rms_z)),
        "validation_maximum_rms_z": float(np.max(validation_rms_z)),
        "ood_fail_closed": ood_fail_closed,
        "dependency_checks": checks,
        "all_checks_passed": bool(
            all(checks.values())
            and validation_coverage >= 0.99
            and ood_fail_closed
        ),
        "approved_for_read_only_trajectory_shadow": bool(
            validation_coverage >= 0.99 and ood_fail_closed
        ),
        "approved_for_collision_risk_decision": False,
        "approved_for_control": False,
        "gradient_update_count": 0,
        "sumo_access_count": 0,
        "seed42_fit_access_count": 0,
        "seed42_threshold_tuning_count": 0,
        "seed100_access_count": 0,
    }
    (output_dir / "condition_guard_manifest.json").write_text(
        json.dumps(result, indent=2, sort_keys=True), encoding="utf-8"
    )
    return result


def calibrate_joint_fusion_online_condition_guard(
    *,
    offline_guard_manifest_path: Path,
    train_shadow_episode_paths: tuple[Path, ...],
    output_dir: Path,
    online_margin: float = 1.05,
) -> dict[str, Any]:
    """Expand only the scalar support threshold from train-seed shadow runs."""

    if online_margin < 1.0:
        raise ValueError("Joint online guard margin must be at least one.")
    offline_guard_manifest_path = Path(
        offline_guard_manifest_path
    ).resolve()
    offline = _read_json(offline_guard_manifest_path)
    offline_checks = {
        "offline_schema": offline.get("schema_version")
        == JOINT_FUSION_CONDITION_GUARD_SCHEMA,
        "offline_gate_passed": offline.get("all_checks_passed") is True,
        "offline_shadow_approved": offline.get(
            "approved_for_read_only_trajectory_shadow"
        )
        is True,
        "offline_not_risk": offline.get(
            "approved_for_collision_risk_decision"
        )
        is False,
        "offline_not_control": offline.get("approved_for_control") is False,
        "offline_fit_seeds": offline.get("fit_seeds")
        == list(JOINT_FUSION_GUARD_TRAIN_SEEDS),
        "offline_seed42_fit_absent": int(
            offline.get("seed42_fit_access_count", -1)
        )
        == 0,
    }
    if not all(offline_checks.values()):
        raise ValueError(
            f"Offline Joint guard is ineligible: {offline_checks}"
        )
    paths = tuple(Path(path).resolve() for path in train_shadow_episode_paths)
    if len(paths) != len(JOINT_FUSION_GUARD_TRAIN_SEEDS):
        raise ValueError("Online Joint guard requires exactly three train episodes.")
    rows: list[dict[str, Any]] = []
    observed_seeds: list[int] = []
    maximum_online_rms_z = 0.0
    total_assessments = 0
    for path in paths:
        episode = _read_json(path)
        seed = int(episode.get("seed", -1))
        if seed == JOINT_FUSION_GUARD_VALIDATION_SEED:
            raise RuntimeError("Seed42 entered online Joint guard calibration.")
        if seed == 100:
            raise RuntimeError("Seed100 entered online Joint guard calibration.")
        summary = episode.get("summary") or {}
        backend = summary.get("joint_diffusion_backend_audit") or {}
        provenance = backend.get("joint_diffusion_runtime_provenance") or {}
        assessment_count = int(
            summary.get("joint_diffusion_assessment_count", 0)
        )
        maximum = float(
            backend.get("joint_diffusion_maximum_condition_rms_z", -1.0)
        )
        checks = {
            "train_seed": seed in JOINT_FUSION_GUARD_TRAIN_SEEDS,
            "train_split": episode.get("split") == "train",
            "read_only_shadow": summary.get("joint_diffusion_mode")
            == "shadow",
            "trajectory_sampling_approved": backend.get(
                "joint_diffusion_trajectory_sampling_approved"
            )
            is True,
            "risk_uncalibrated": backend.get(
                "joint_diffusion_risk_probability_calibrated"
            )
            is False,
            "control_disabled": backend.get(
                "joint_diffusion_control_approved"
            )
            is False,
            "sampling_gate_match": provenance.get("sampling_gate_sha256")
            == offline.get("sampling_gate_sha256"),
            "guard_match": provenance.get("condition_guard_sha256")
            == offline.get("condition_guard_sha256"),
            "assessment_available": assessment_count > 0,
            "finite_maximum": bool(np.isfinite(maximum) and maximum >= 0.0),
            "no_inference_error": int(
                backend.get("joint_diffusion_inference_error_count", -1)
            )
            == 0,
            "no_actuation_fallback": int(
                summary.get("joint_diffusion_fallback_count", -1)
            )
            == 0,
        }
        if not all(checks.values()):
            raise ValueError(
                f"Online Joint guard episode is ineligible ({path}): {checks}"
            )
        observed_seeds.append(seed)
        maximum_online_rms_z = max(maximum_online_rms_z, maximum)
        total_assessments += assessment_count
        rows.append(
            {
                "seed": seed,
                "episode_path": str(path),
                "episode_sha256": _sha256(path),
                "assessment_count": assessment_count,
                "maximum_condition_rms_z": maximum,
                "ood_count_before_calibration": int(
                    backend.get("joint_diffusion_ood_count", 0)
                ),
                "checks": checks,
            }
        )
    if sorted(observed_seeds) != list(JOINT_FUSION_GUARD_TRAIN_SEEDS):
        raise ValueError(
            "Online Joint guard train seeds are incomplete or duplicated."
        )
    old_guard_path = Path(str(offline["condition_guard_path"])).resolve()
    if _sha256(old_guard_path) != offline.get("condition_guard_sha256"):
        raise ValueError("Offline Joint guard file hash changed.")
    old_guard = DiffusionConditionGuard.load(old_guard_path)
    online_threshold = maximum_online_rms_z * float(online_margin)
    selected_threshold = max(old_guard.maximum_rms_z, online_threshold)
    guard = DiffusionConditionGuard(
        mean=old_guard.mean,
        standard_deviation=old_guard.standard_deviation,
        maximum_rms_z=float(selected_threshold),
    )
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    guard_path = output_dir / "condition_guard.npz"
    guard.save(guard_path)
    result = {
        **offline,
        "schema_version": JOINT_FUSION_ONLINE_CONDITION_GUARD_SCHEMA,
        "offline_guard_manifest_path": str(offline_guard_manifest_path),
        "offline_guard_manifest_sha256": _sha256(
            offline_guard_manifest_path
        ),
        "offline_condition_guard_sha256": offline[
            "condition_guard_sha256"
        ],
        "condition_guard_path": str(guard_path),
        "condition_guard_sha256": _sha256(guard_path),
        "offline_maximum_rms_z": old_guard.maximum_rms_z,
        "online_train_maximum_rms_z": maximum_online_rms_z,
        "online_train_margin": float(online_margin),
        "online_margin_threshold": online_threshold,
        "maximum_rms_z": float(selected_threshold),
        "threshold_selection_rule": (
            "max_offline_train_threshold_or_train_online_max_times_margin"
        ),
        "online_train_shadow_seeds": list(observed_seeds),
        "online_train_shadow_assessment_count": total_assessments,
        "online_train_shadow_episodes": rows,
        "online_train_shadow_calibrated": True,
        "validation_used_for_fitting": False,
        "validation_threshold_tuning_count": 0,
        "seed42_fit_access_count": 0,
        "seed42_threshold_tuning_count": 0,
        "seed100_access_count": 0,
        "approved_for_read_only_trajectory_shadow": True,
        "approved_for_collision_risk_decision": False,
        "approved_for_control": False,
        "all_checks_passed": True,
        "dependency_checks": {
            **dict(offline.get("dependency_checks") or {}),
            **offline_checks,
            "complete_online_train_seed_set": True,
            "online_inference_errors_absent": True,
            "online_actuation_absent": True,
        },
    }
    (output_dir / "condition_guard_manifest.json").write_text(
        json.dumps(result, indent=2, sort_keys=True), encoding="utf-8"
    )
    return result


def _rms_z_batch(
    guard: DiffusionConditionGuard, condition: np.ndarray
) -> np.ndarray:
    value = np.asarray(condition, np.float32)
    return np.sqrt(
        np.mean(
            np.square(
                (value - guard.mean[None])
                / guard.standard_deviation[None]
            ),
            axis=1,
        )
    )


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
