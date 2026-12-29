from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from src.models.joint_trajectory_mean import JAXJointTrajectoryMeanPredictor


JOINT_TRAJECTORY_ROLLOUT_FEATURE_SCHEMA = (
    "joint_plan_trajectory_rollout_node_features_v1"
)
JOINT_TRAJECTORY_ROLLOUT_FRACTIONS = (0.2, 0.4, 0.6, 0.8, 1.0)
JOINT_TRAJECTORY_ROLLOUT_NODE_FEATURES = (
    *(
        name
        for fraction in JOINT_TRAJECTORY_ROLLOUT_FRACTIONS
        for name in (
            f"relative_x_at_{fraction:.1f}",
            f"relative_y_at_{fraction:.1f}",
            f"speed_fraction_at_{fraction:.1f}",
        )
    ),
    "cumulative_path_fraction",
    "minimum_center_radius_fraction",
    "entered_junction_probability_mean",
    "low_speed_horizon_fraction",
)
JOINT_TRAJECTORY_ROLLOUT_NODE_DIMENSION = len(JOINT_TRAJECTORY_ROLLOUT_NODE_FEATURES)


def joint_trajectory_rollout_node_features(
    *,
    predicted_trajectory: np.ndarray,
    agent_condition: np.ndarray,
    agent_mask: np.ndarray,
    junction_radius_fraction: float = 0.28,
) -> np.ndarray:
    prediction = np.asarray(predicted_trajectory, np.float32)
    condition = np.asarray(agent_condition, np.float32)
    mask = np.asarray(agent_mask, np.float32)
    if (
        prediction.ndim != 4
        or prediction.shape[2:] != (64, 4)
        or condition.shape != (len(prediction), 64, 27)
        or mask.shape != (len(prediction), 64)
        or prediction.shape[1] < 2
        or not 0.0 < junction_radius_fraction < 1.0
    ):
        raise ValueError("Joint trajectory rollout feature inputs are invalid.")
    horizon = prediction.shape[1]
    horizon_indices = tuple(
        min(horizon - 1, max(0, int(round(fraction * horizon)) - 1))
        for fraction in JOINT_TRAJECTORY_ROLLOUT_FRACTIONS
    )
    checkpoints = np.concatenate(
        [prediction[:, index, :, :3] for index in horizon_indices], axis=-1
    )
    positions = prediction[..., :2]
    path_steps = np.diff(
        np.concatenate(
            (
                np.zeros((len(prediction), 1, 64, 2), np.float32),
                positions,
            ),
            axis=1,
        ),
        axis=1,
    )
    cumulative_path = np.linalg.norm(path_steps, axis=-1).sum(axis=1)
    center_positions = condition[:, None, :, :2] + positions
    center_radius = np.linalg.norm(center_positions, axis=-1)
    minimum_radius = center_radius.min(axis=1)
    initial_radius = np.linalg.norm(condition[:, :, :2], axis=-1)
    entered = (
        (initial_radius > junction_radius_fraction)
        & (minimum_radius <= junction_radius_fraction)
    ).astype(np.float32)
    low_speed = (prediction[..., 2] < 0.005).mean(axis=1).astype(np.float32)
    result = np.concatenate(
        (
            checkpoints,
            cumulative_path[..., None],
            minimum_radius[..., None],
            entered[..., None],
            low_speed[..., None],
        ),
        axis=-1,
    )
    result *= mask[..., None]
    if (
        result.shape
        != (
            len(prediction),
            64,
            JOINT_TRAJECTORY_ROLLOUT_NODE_DIMENSION,
        )
        or not np.isfinite(result).all()
    ):
        raise ValueError("Joint trajectory rollout features are invalid.")
    return np.asarray(result, np.float32)


def build_joint_trajectory_rollout_feature_dataset(
    *,
    checkpoint_dir: Path,
    mean_gate_path: Path,
    trajectory_dataset_dir: Path,
    policy_dataset_dir: Path,
    output_dir: Path,
    batch_size: int = 64,
) -> dict[str, Any]:
    if batch_size <= 0:
        raise ValueError("Joint trajectory rollout batch size must be positive.")
    checkpoint_dir = Path(checkpoint_dir).resolve()
    trajectory_dir = Path(trajectory_dataset_dir).resolve()
    policy_dir = Path(policy_dataset_dir).resolve()
    output_dir = Path(output_dir).resolve()
    checkpoint = _read_json(checkpoint_dir / "manifest.json")
    mean_gate = _read_json(mean_gate_path)
    trajectory_manifest = _read_json(trajectory_dir / "manifest.json")
    policy_manifest = _read_json(policy_dir / "manifest.json")
    selected = mean_gate.get("selected_checkpoint") or {}
    checks = {
        "mean_gate_passed": bool(mean_gate.get("approved_for_design_selection")),
        "mean_gate_selected": selected.get("checkpoint_sha256")
        == checkpoint.get("checkpoint_sha256"),
        "checkpoint_hash": _sha256(checkpoint_dir / "checkpoint.pkl")
        == checkpoint.get("checkpoint_sha256"),
        "checkpoint_dataset": checkpoint.get("dataset_metadata", {}).get(
            "dataset_source_sha256"
        )
        == trajectory_manifest.get("content_sha256"),
        "policy_dependency": trajectory_manifest.get("source_dependencies", {}).get(
            "policy_dataset_sha256"
        )
        == policy_manifest.get("data_sha256"),
        "seed100_absent": int(trajectory_manifest.get("seed100_access_count", -1)) == 0,
        "control_unapproved": not bool(checkpoint.get("approved_for_control")),
    }
    if not all(checks.values()):
        raise ValueError(f"Joint trajectory rollout source contract failed: {checks}")
    names = (
        "rssm_latent",
        "phase_embedding",
        "agent_condition",
        "agent_mask",
        "seed",
        "counterfactual_group_id",
        "branch_strategy",
    )
    arrays = {
        name: np.load(trajectory_dir / f"{name}.npy", mmap_mode="r", allow_pickle=False)
        for name in names
    }
    predictor = JAXJointTrajectoryMeanPredictor(checkpoint_dir)
    features = np.zeros(
        (
            len(arrays["seed"]),
            64,
            JOINT_TRAJECTORY_ROLLOUT_NODE_DIMENSION,
        ),
        np.float32,
    )
    for start in range(0, len(features), batch_size):
        stop = min(start + batch_size, len(features))
        indices = np.arange(start, stop, dtype=np.int64)
        condition = np.concatenate(
            (
                arrays["rssm_latent"][indices],
                arrays["phase_embedding"][indices],
            ),
            axis=-1,
        )
        prediction = predictor.predict(
            condition,
            arrays["agent_mask"][indices],
            arrays["agent_condition"][indices],
        )
        features[indices] = joint_trajectory_rollout_node_features(
            predicted_trajectory=prediction,
            agent_condition=arrays["agent_condition"][indices],
            agent_mask=arrays["agent_mask"][indices],
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "rollout_node_condition": features,
        "seed": np.asarray(arrays["seed"], np.int32),
        "counterfactual_group_id": np.asarray(arrays["counterfactual_group_id"]).astype(
            "U256"
        ),
        "branch_strategy": np.asarray(arrays["branch_strategy"]).astype("U48"),
    }
    for name, value in payload.items():
        np.save(output_dir / f"{name}.npy", value, allow_pickle=False)
    content_files = tuple(f"{name}.npy" for name in sorted(payload))
    result = {
        "schema_version": JOINT_TRAJECTORY_ROLLOUT_FEATURE_SCHEMA,
        "sample_count": len(features),
        "node_feature_dimension": JOINT_TRAJECTORY_ROLLOUT_NODE_DIMENSION,
        "node_features": list(JOINT_TRAJECTORY_ROLLOUT_NODE_FEATURES),
        "horizon": int(trajectory_manifest["config"]["horizon"]),
        "horizon_fractions": list(JOINT_TRAJECTORY_ROLLOUT_FRACTIONS),
        "junction_radius_fraction": 0.28,
        "content_files": list(content_files),
        "content_sha256": _directory_hash(output_dir, content_files),
        "source_dependencies": {
            "trajectory_dataset_content_sha256": trajectory_manifest["content_sha256"],
            "policy_dataset_sha256": policy_manifest["data_sha256"],
            "trajectory_mean_checkpoint_sha256": checkpoint["checkpoint_sha256"],
            "trajectory_mean_gate_sha256": _sha256(Path(mean_gate_path)),
        },
        "development_only": True,
        "approved_for_outcome_head_training": True,
        "approved_for_control": False,
        "seed100_access_count": 0,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(result, indent=2, sort_keys=True), encoding="utf-8"
    )
    return result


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


def _directory_hash(directory: Path, names: Sequence[str]) -> str:
    digest = hashlib.sha256()
    for name in names:
        digest.update(name.encode("utf-8"))
        with (Path(directory) / name).open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()
