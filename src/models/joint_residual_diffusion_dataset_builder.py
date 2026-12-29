from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from src.evaluation.joint_trajectory_mean_gate import (
    JOINT_TRAJECTORY_MEAN_COMPATIBLE_GATE_SCHEMAS,
)
from src.models.diffusion_dataset import (
    JOINT_PLAN_RELATIVE_TRAJECTORY_SCHEMA,
    JOINT_PLAN_RESIDUAL_TRAJECTORY_SCHEMA,
    JOINT_PLAN_STANDARDIZED_RESIDUAL_TRAJECTORY_SCHEMA,
    JOINT_STATE_ONLY_STANDARDIZED_RESIDUAL_TRAJECTORY_SCHEMA,
)
from src.models.joint_counterfactual_dataset_builder import (
    JOINT_COUNTERFACTUAL_LABEL_SEMANTICS,
)
from src.models.joint_trajectory_mean import JAXJointTrajectoryMeanPredictor


JOINT_RESIDUAL_LABEL_SEMANTICS = (
    "residual_to_approved_plan_conditioned_joint_trajectory_mean"
)
JOINT_STANDARDIZED_RESIDUAL_LABEL_SEMANTICS = (
    "train_rms_standardized_residual_to_approved_plan_conditioned_"
    "joint_trajectory_mean"
)
JOINT_STATE_ONLY_STANDARDIZED_RESIDUAL_LABEL_SEMANTICS = (
    "train_rms_standardized_state_conditioned_residual_to_approved_"
    "plan_conditioned_joint_trajectory_mean"
)
JOINT_AGENT_PLAN_FEATURE_START = 19


def build_joint_residual_diffusion_dataset(
    *,
    source_dataset_dir: Path,
    mean_gate_path: Path,
    output_dir: Path,
    batch_size: int = 64,
    standardize_targets: bool = True,
    state_only_residual_condition: bool = True,
) -> dict[str, Any]:
    if batch_size <= 0:
        raise ValueError("Residual dataset batch size must be positive.")
    state_only_residual_condition = bool(
        standardize_targets and state_only_residual_condition
    )
    source_dataset_dir = Path(source_dataset_dir).resolve()
    output_dir = Path(output_dir).resolve()
    mean_gate_path = Path(mean_gate_path).resolve()
    if mean_gate_path.is_dir():
        mean_gate_path = mean_gate_path / "mean_gate.json"
    source = _read_json(source_dataset_dir / "manifest.json")
    gate = _read_json(mean_gate_path)
    _validate_dependencies(source_dataset_dir, source, mean_gate_path, gate)
    selected = gate["selected_checkpoint"]
    mean_checkpoint_dir = Path(str(selected["path"])).resolve()
    predictor = JAXJointTrajectoryMeanPredictor(mean_checkpoint_dir)

    required = (
        "trajectory",
        "rssm_latent",
        "phase_embedding",
        "agent_mask",
        "trajectory_mask",
        "agent_condition",
        "seed",
    )
    arrays = {
        name: np.load(
            source_dataset_dir / f"{name}.npy",
            mmap_mode="r",
            allow_pickle=False,
        )
        for name in required
    }
    trajectory = np.asarray(arrays["trajectory"], np.float32)
    residual = np.zeros_like(trajectory)
    maximum_reconstruction_error = 0.0
    for start in range(0, len(trajectory), batch_size):
        stop = min(start + batch_size, len(trajectory))
        indices = slice(start, stop)
        condition = np.concatenate(
            (
                arrays["rssm_latent"][indices],
                arrays["phase_embedding"][indices],
            ),
            axis=-1,
        )
        mean = predictor.predict(
            condition,
            arrays["agent_mask"][indices],
            arrays["agent_condition"][indices],
        )
        mask = np.asarray(arrays["trajectory_mask"][indices], bool)[..., None]
        batch_residual = np.where(
            mask,
            trajectory[indices] - np.asarray(mean, np.float32),
            0.0,
        )
        residual[indices] = batch_residual
        reconstruction_error = np.where(
            mask,
            np.abs(np.asarray(mean, np.float32) + batch_residual - trajectory[indices]),
            0.0,
        )
        maximum_reconstruction_error = max(
            maximum_reconstruction_error,
            float(np.max(reconstruction_error)),
        )
    if not np.all(np.isfinite(residual)):
        raise ValueError("Joint residual target contains NaN or Inf.")

    temporal_mask = np.asarray(arrays["trajectory_mask"], bool)
    train_mask = temporal_mask & np.isin(arrays["seed"], (7, 13, 21))[:, None, None]
    validation_mask = temporal_mask & (arrays["seed"] == 42)[:, None, None]
    residual_scale = _masked_rms_by_dimension(residual, train_mask)
    if np.any(residual_scale < 1.0e-4):
        raise ValueError("Joint residual training RMS is too small to standardize.")
    stored_trajectory = (
        np.where(
            temporal_mask[..., None],
            residual / residual_scale.reshape((1, 1, 1, -1)),
            0.0,
        ).astype(np.float32)
        if standardize_targets
        else residual
    )
    residual_phase_embedding = (
        np.zeros_like(arrays["phase_embedding"])
        if state_only_residual_condition
        else np.asarray(arrays["phase_embedding"])
    )
    residual_agent_condition = np.asarray(arrays["agent_condition"]).copy()
    if state_only_residual_condition:
        residual_agent_condition[..., JOINT_AGENT_PLAN_FEATURE_START:] = 0.0
    global_plan_nonzero_count = int(
        np.count_nonzero(residual_phase_embedding)
    )
    agent_plan_nonzero_count = int(
        np.count_nonzero(
            residual_agent_condition[..., JOINT_AGENT_PLAN_FEATURE_START:]
        )
    )
    state_condition_maximum_change = float(
        np.max(
            np.abs(
                residual_agent_condition[..., :JOINT_AGENT_PLAN_FEATURE_START]
                - arrays["agent_condition"][..., :JOINT_AGENT_PLAN_FEATURE_START]
            )
        )
    )
    reconstruction = (
        stored_trajectory * residual_scale.reshape((1, 1, 1, -1))
        if standardize_targets
        else stored_trajectory
    )
    maximum_reconstruction_error = float(
        np.max(
            np.where(
                temporal_mask[..., None],
                np.abs(reconstruction - residual),
                0.0,
            )
        )
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    content_files = tuple(str(value) for value in source["content_files"])
    for filename in content_files:
        name = Path(filename).stem
        if name == "trajectory":
            value = stored_trajectory
        elif name == "phase_embedding" and state_only_residual_condition:
            value = residual_phase_embedding
        elif name == "agent_condition" and state_only_residual_condition:
            value = residual_agent_condition
        else:
            value = np.load(
                source_dataset_dir / filename,
                mmap_mode="r",
                allow_pickle=False,
            )
        np.save(output_dir / filename, value, allow_pickle=False)

    normalization = source["normalization"]
    scales = np.asarray(
        (
            normalization["position_scale_meters"],
            normalization["position_scale_meters"],
            normalization["speed_scale_mps"],
            normalization["acceleration_scale_mps2"],
        ),
        np.float32,
    )
    residual_statistics = {
        "all": _residual_statistics(residual, temporal_mask, scales),
        "train_seeds_7_13_21": _residual_statistics(residual, train_mask, scales),
        "validation_seed_42": _residual_statistics(
            residual, validation_mask, scales
        ),
    }
    standardized_statistics = (
        {
            "all": _residual_statistics(
                stored_trajectory, temporal_mask, np.ones(4, np.float32)
            ),
            "train_seeds_7_13_21": _residual_statistics(
                stored_trajectory, train_mask, np.ones(4, np.float32)
            ),
            "validation_seed_42": _residual_statistics(
                stored_trajectory, validation_mask, np.ones(4, np.float32)
            ),
        }
        if standardize_targets
        else None
    )
    config = dict(source["config"])
    config["trajectory_position_semantics"] = (
        "standardized_residual_to_plan_conditioned_mean"
        if standardize_targets
        else "residual_to_plan_conditioned_mean"
    )
    manifest = {
        **source,
        "schema_version": (
            JOINT_STATE_ONLY_STANDARDIZED_RESIDUAL_TRAJECTORY_SCHEMA
            if standardize_targets and state_only_residual_condition
            else (
                JOINT_PLAN_STANDARDIZED_RESIDUAL_TRAJECTORY_SCHEMA
                if standardize_targets
                else JOINT_PLAN_RESIDUAL_TRAJECTORY_SCHEMA
            )
        ),
        "config": config,
        "label_semantics": (
            JOINT_STATE_ONLY_STANDARDIZED_RESIDUAL_LABEL_SEMANTICS
            if standardize_targets and state_only_residual_condition
            else (
                JOINT_STANDARDIZED_RESIDUAL_LABEL_SEMANTICS
                if standardize_targets
                else JOINT_RESIDUAL_LABEL_SEMANTICS
            )
        ),
        "source_trajectory_label_semantics": source["label_semantics"],
        "source_dataset_path": str(source_dataset_dir),
        "source_dataset_content_sha256": source["content_sha256"],
        "mean_gate_path": str(mean_gate_path),
        "mean_gate_sha256": _sha256(mean_gate_path),
        "mean_gate_schema_version": gate["schema_version"],
        "mean_checkpoint_path": str(mean_checkpoint_dir),
        "mean_checkpoint_sha256": selected["checkpoint_sha256"],
        "mean_checkpoint_global_step": int(selected["global_step"]),
        "mean_approved_for_joint_trajectory_fusion": True,
        "approved_for_joint_plan_trajectory_training": False,
        "approved_for_joint_plan_residual_training": True,
        "approved_for_collision_risk_calibration": False,
        "approved_for_control": False,
        "residual_reconstruction_maximum_absolute_error": (
            maximum_reconstruction_error
        ),
        "residual_statistics": residual_statistics,
        "residual_target_transform": (
            "divide_by_train_seeds_7_13_21_masked_rms_per_dimension"
            if standardize_targets
            else "identity"
        ),
        "residual_target_scale_normalized_by_dimension": (
            residual_scale.tolist()
            if standardize_targets
            else np.ones(4, np.float32).tolist()
        ),
        "residual_target_scale_fit_seeds": [7, 13, 21],
        "residual_target_scale_seed42_access_count": 0,
        "standardized_residual_statistics": standardized_statistics,
        "residual_condition_semantics": (
            "causal_rssm_state_plus_zero_current_global_plan_128d_and_"
            "zero_current_agent_plan_8d"
            if state_only_residual_condition
            else "causal_rssm_state_plus_current_joint_plan"
        ),
        "residual_current_plan_condition_removed": bool(
            state_only_residual_condition
        ),
        "residual_global_plan_nonzero_count": (
            global_plan_nonzero_count
        ),
        "residual_agent_plan_nonzero_count": (
            agent_plan_nonzero_count
        ),
        "residual_state_condition_maximum_absolute_change": (
            state_condition_maximum_change
        ),
        "content_files": list(content_files),
    }
    manifest["content_sha256"] = _directory_hash(output_dir, content_files)
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    return manifest


def _validate_dependencies(
    source_dir: Path,
    source: Mapping[str, Any],
    gate_path: Path,
    gate: Mapping[str, Any],
) -> None:
    selected = gate.get("selected_checkpoint") or {}
    checkpoint_path = Path(str(selected.get("path", "")))
    checkpoint_manifest = (
        _read_json(checkpoint_path / "manifest.json")
        if checkpoint_path.is_dir()
        else {}
    )
    checks = {
        "source_schema": source.get("schema_version")
        == JOINT_PLAN_RELATIVE_TRAJECTORY_SCHEMA,
        "source_label": source.get("label_semantics")
        == JOINT_COUNTERFACTUAL_LABEL_SEMANTICS,
        "source_approved": bool(
            source.get("approved_for_joint_plan_trajectory_training")
        ),
        "source_hash": _directory_hash(
            source_dir, tuple(str(value) for value in source.get("content_files", ()))
        )
        == source.get("content_sha256"),
        "gate_exists": gate_path.is_file(),
        "gate_schema": gate.get("schema_version")
        in JOINT_TRAJECTORY_MEAN_COMPATIBLE_GATE_SCHEMAS,
        "gate_dataset": gate.get("dataset_content_sha256")
        == source.get("content_sha256"),
        "gate_approved": bool(gate.get("approved_for_joint_trajectory_fusion")),
        "gate_not_control": gate.get("approved_for_control") is False,
        "checkpoint_exists": checkpoint_path.is_dir(),
        "checkpoint_hash": checkpoint_manifest.get("checkpoint_sha256")
        == selected.get("checkpoint_sha256"),
        "checkpoint_dataset": checkpoint_manifest.get(
            "dataset_metadata", {}
        ).get("dataset_source_sha256")
        == source.get("content_sha256"),
    }
    if not all(checks.values()):
        raise ValueError(f"Joint residual dependency gate failed: {checks}")


def _residual_statistics(
    residual: np.ndarray,
    temporal_mask: np.ndarray,
    physical_scales: np.ndarray,
) -> dict[str, Any]:
    values = np.asarray(residual)[np.asarray(temporal_mask, bool)]
    if not len(values):
        raise ValueError("Joint residual split contains no valid frames.")
    physical = values * physical_scales[None]
    return {
        "valid_agent_frame_count": int(len(values)),
        "normalized_rms_by_dimension": np.sqrt(np.mean(values**2, axis=0)).tolist(),
        "physical_rms_by_dimension": np.sqrt(
            np.mean(physical**2, axis=0)
        ).tolist(),
        "normalized_mean_by_dimension": np.mean(values, axis=0).tolist(),
        "physical_mean_by_dimension": np.mean(physical, axis=0).tolist(),
    }


def _masked_rms_by_dimension(
    values: np.ndarray, temporal_mask: np.ndarray
) -> np.ndarray:
    selected = np.asarray(values, np.float32)[np.asarray(temporal_mask, bool)]
    if not len(selected):
        raise ValueError("Joint residual scale fit contains no valid frames.")
    return np.sqrt(np.mean(np.square(selected), axis=0)).astype(np.float32)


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


def _directory_hash(directory: Path, names: tuple[str, ...]) -> str:
    digest = hashlib.sha256()
    for name in names:
        digest.update(name.encode("utf-8"))
        with (Path(directory) / name).open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()
