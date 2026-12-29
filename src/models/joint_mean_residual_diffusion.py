from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from src.evaluation.joint_trajectory_mean_gate import (
    JOINT_TRAJECTORY_MEAN_COMPATIBLE_GATE_SCHEMAS,
)
from src.models.diffusion_dataset import (
    JOINT_PLAN_RESIDUAL_TRAJECTORY_SCHEMA,
    JOINT_PLAN_STANDARDIZED_RESIDUAL_TRAJECTORY_SCHEMA,
    JOINT_STATE_ONLY_STANDARDIZED_RESIDUAL_TRAJECTORY_SCHEMA,
)
from src.models.diffusion_jax import JAXNoisePredictor
from src.models.joint_residual_diffusion_dataset_builder import (
    JOINT_RESIDUAL_LABEL_SEMANTICS,
    JOINT_STANDARDIZED_RESIDUAL_LABEL_SEMANTICS,
    JOINT_STATE_ONLY_STANDARDIZED_RESIDUAL_LABEL_SEMANTICS,
)
from src.models.joint_trajectory_mean import JAXJointTrajectoryMeanPredictor


JOINT_MEAN_RESIDUAL_FUSION_SCHEMA = "joint_mean_residual_diffusion_fusion_v2"
JOINT_RESIDUAL_SAMPLE_CENTERING = "per_condition_ensemble_zero_mean"


class JointMeanResidualDiffusionPredictor:
    """Sample stochastic residuals around an approved plan-conditioned mean."""

    def __init__(
        self,
        *,
        mean_checkpoint_dir: Path,
        residual_checkpoint_dir: Path,
        residual_dataset_dir: Path,
        mean_gate_path: Path,
        residual_temperature: float = 1.0,
    ) -> None:
        if not 0.0 < residual_temperature <= 1.0:
            raise ValueError("Joint residual temperature must be in (0, 1].")
        self.mean_checkpoint_dir = Path(mean_checkpoint_dir).resolve()
        self.residual_checkpoint_dir = Path(residual_checkpoint_dir).resolve()
        self.residual_dataset_dir = Path(residual_dataset_dir).resolve()
        self.mean_gate_path = Path(mean_gate_path).resolve()
        if self.mean_gate_path.is_dir():
            self.mean_gate_path = self.mean_gate_path / "mean_gate.json"
        dependencies = validate_joint_mean_residual_dependencies(
            mean_checkpoint_dir=self.mean_checkpoint_dir,
            residual_checkpoint_dir=self.residual_checkpoint_dir,
            residual_dataset_dir=self.residual_dataset_dir,
            mean_gate_path=self.mean_gate_path,
        )
        self.mean_predictor = JAXJointTrajectoryMeanPredictor(
            self.mean_checkpoint_dir
        )
        self.residual_predictor = JAXNoisePredictor(
            self.residual_checkpoint_dir
        )
        self.residual_target_scale = np.asarray(
            dependencies["residual_target_scale_normalized_by_dimension"],
            np.float32,
        )
        self.state_only_residual_condition = bool(
            dependencies["residual_current_plan_condition_removed"]
        )
        self.residual_temperature = float(residual_temperature)
        self.agent_condition_dimension = (
            self.residual_predictor.agent_condition_dimension
        )
        runtime_identity = {
            "base_fusion_artifact_sha256": dependencies[
                "fusion_artifact_sha256"
            ],
            "fusion_schema_version": JOINT_MEAN_RESIDUAL_FUSION_SCHEMA,
            "residual_sample_centering": JOINT_RESIDUAL_SAMPLE_CENTERING,
            "residual_temperature": self.residual_temperature,
        }
        self.checkpoint_id = hashlib.sha256(
            json.dumps(runtime_identity, sort_keys=True).encode("utf-8")
        ).hexdigest()
        self.control_approved = False
        self.trajectory_sampling_approved = False
        self.dependencies = dependencies

    def sample_trajectories(
        self,
        initial: np.ndarray,
        noises: np.ndarray,
        condition: Any,
    ) -> np.ndarray:
        config = self.residual_predictor.trainer.config
        condition_vector = np.concatenate(
            (
                np.asarray(condition.rssm_latent).reshape(-1),
                np.asarray(condition.phase_embedding).reshape(-1),
            )
        ).astype(np.float32)
        agent_mask = np.asarray(condition.agent_mask, np.float32)
        agent_condition = np.asarray(condition.agent_state, np.float32)
        if condition_vector.shape != (config.condition_dimension,):
            raise ValueError("Joint fusion condition dimension is invalid.")
        mean = self.mean_predictor.predict(
            condition_vector[None], agent_mask[None], agent_condition[None]
        )[0]
        residual_conditions, residual_agent_conditions = (
            state_only_joint_residual_condition(
                condition_vector[None], agent_condition[None]
            )
            if self.state_only_residual_condition
            else (condition_vector[None], agent_condition[None])
        )
        residual = restore_joint_residual_scale(
            self.residual_predictor.sample_trajectory_batch(
                initial[None],
                noises[:, None],
                residual_conditions,
                agent_mask[None],
                residual_agent_conditions,
            )[0],
            self.residual_target_scale * self.residual_temperature,
        )
        residual = center_joint_residual_samples(residual)
        return fuse_joint_mean_and_residual(mean, residual, agent_mask)

    def sample_trajectory_batch(
        self,
        initial: np.ndarray,
        noises: np.ndarray,
        condition_vectors: np.ndarray,
        agent_masks: np.ndarray,
        agent_conditions: np.ndarray | None = None,
    ) -> np.ndarray:
        if agent_conditions is None:
            raise ValueError("Joint fusion requires per-agent state and plan features.")
        conditions = np.asarray(condition_vectors, np.float32)
        masks = np.asarray(agent_masks, np.float32)
        per_agent = np.asarray(agent_conditions, np.float32)
        means = self.mean_predictor.predict(conditions, masks, per_agent)
        residual_conditions, residual_agent_conditions = (
            state_only_joint_residual_condition(conditions, per_agent)
            if self.state_only_residual_condition
            else (conditions, per_agent)
        )
        residuals = restore_joint_residual_scale(
            self.residual_predictor.sample_trajectory_batch(
                initial,
                noises,
                residual_conditions,
                masks,
                residual_agent_conditions,
            ),
            self.residual_target_scale * self.residual_temperature,
        )
        residuals = center_joint_residual_samples(residuals)
        return fuse_joint_mean_and_residual(means, residuals, masks)

    def audit(self) -> dict[str, Any]:
        return {
            "schema_version": JOINT_MEAN_RESIDUAL_FUSION_SCHEMA,
            **self.dependencies,
            "agent_condition_dimension": self.agent_condition_dimension,
            "runtime_fusion_artifact_sha256": self.checkpoint_id,
            "trajectory_sampling_approved": self.trajectory_sampling_approved,
            "approved_for_control": self.control_approved,
            "residual_temperature": self.residual_temperature,
            "residual_sample_centering": JOINT_RESIDUAL_SAMPLE_CENTERING,
        }


def fuse_joint_mean_and_residual(
    mean: np.ndarray,
    residual: np.ndarray,
    agent_mask: np.ndarray,
) -> np.ndarray:
    mean = np.asarray(mean, np.float32)
    residual = np.asarray(residual, np.float32)
    mask = np.asarray(agent_mask, np.float32)
    if residual.ndim == 4:
        if mean.shape != residual.shape[1:] or mask.shape != (residual.shape[2],):
            raise ValueError("Single-condition Joint fusion shapes are invalid.")
        result = residual + mean[None]
        return result * mask[None, None, :, None]
    if residual.ndim == 5:
        if (
            mean.shape != (residual.shape[0], *residual.shape[2:])
            or mask.shape != (residual.shape[0], residual.shape[3])
        ):
            raise ValueError("Batched Joint fusion shapes are invalid.")
        result = residual + mean[:, None]
        return result * mask[:, None, None, :, None]
    raise ValueError("Joint fusion residual must be rank 4 or rank 5.")


def restore_joint_residual_scale(
    standardized_residual: np.ndarray, scale: np.ndarray
) -> np.ndarray:
    residual = np.asarray(standardized_residual, np.float32)
    scale = np.asarray(scale, np.float32)
    if residual.ndim not in {4, 5} or scale.shape != (residual.shape[-1],):
        raise ValueError("Joint residual inverse-scale shapes are invalid.")
    if not np.all(np.isfinite(scale)) or np.any(scale <= 0.0):
        raise ValueError("Joint residual inverse scale must be finite and positive.")
    return residual * scale.reshape((1,) * (residual.ndim - 1) + (-1,))


def center_joint_residual_samples(residual: np.ndarray) -> np.ndarray:
    values = np.asarray(residual, np.float32)
    if values.ndim == 4:
        sample_axis = 0
    elif values.ndim == 5:
        sample_axis = 1
    else:
        raise ValueError("Joint residual sample tensor must be rank 4 or rank 5.")
    if values.shape[sample_axis] < 2:
        raise ValueError("Joint residual centering requires multiple samples.")
    return values - np.mean(values, axis=sample_axis, keepdims=True)


def state_only_joint_residual_condition(
    condition_vectors: np.ndarray,
    agent_conditions: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    conditions = np.asarray(condition_vectors, np.float32).copy()
    per_agent = np.asarray(agent_conditions, np.float32).copy()
    if conditions.ndim != 2 or conditions.shape[-1] < 128:
        raise ValueError("Joint residual global condition shape is invalid.")
    if per_agent.ndim != 3 or per_agent.shape[-1] < 27:
        raise ValueError("Joint residual per-agent condition shape is invalid.")
    conditions[:, -128:] = 0.0
    per_agent[:, :, 19:] = 0.0
    return conditions, per_agent


def validate_joint_mean_residual_dependencies(
    *,
    mean_checkpoint_dir: Path,
    residual_checkpoint_dir: Path,
    residual_dataset_dir: Path,
    mean_gate_path: Path,
) -> dict[str, Any]:
    mean_checkpoint_dir = Path(mean_checkpoint_dir).resolve()
    residual_checkpoint_dir = Path(residual_checkpoint_dir).resolve()
    residual_dataset_dir = Path(residual_dataset_dir).resolve()
    mean_gate_path = Path(mean_gate_path).resolve()
    gate = _read_json(mean_gate_path)
    mean = _read_json(mean_checkpoint_dir / "manifest.json")
    residual = _read_json(residual_checkpoint_dir / "manifest.json")
    dataset = _read_json(residual_dataset_dir / "manifest.json")
    selected = gate.get("selected_checkpoint") or {}
    checks = {
        "gate_schema": gate.get("schema_version")
        in JOINT_TRAJECTORY_MEAN_COMPATIBLE_GATE_SCHEMAS,
        "gate_approved": gate.get("approved_for_joint_trajectory_fusion") is True,
        "gate_not_control": gate.get("approved_for_control") is False,
        "selected_mean_path": Path(str(selected.get("path", ""))).resolve()
        == mean_checkpoint_dir,
        "selected_mean_hash": selected.get("checkpoint_sha256")
        == mean.get("checkpoint_sha256"),
        "mean_checkpoint_hash": _sha256(mean_checkpoint_dir / "checkpoint.pkl")
        == mean.get("checkpoint_sha256"),
        "dataset_schema": dataset.get("schema_version")
        in {
            JOINT_PLAN_RESIDUAL_TRAJECTORY_SCHEMA,
            JOINT_PLAN_STANDARDIZED_RESIDUAL_TRAJECTORY_SCHEMA,
            JOINT_STATE_ONLY_STANDARDIZED_RESIDUAL_TRAJECTORY_SCHEMA,
        },
        "dataset_label": dataset.get("label_semantics")
        in {
            JOINT_RESIDUAL_LABEL_SEMANTICS,
            JOINT_STANDARDIZED_RESIDUAL_LABEL_SEMANTICS,
            JOINT_STATE_ONLY_STANDARDIZED_RESIDUAL_LABEL_SEMANTICS,
        },
        "dataset_approved": dataset.get(
            "approved_for_joint_plan_residual_training"
        )
        is True,
        "dataset_hash": _directory_hash(
            residual_dataset_dir,
            tuple(str(value) for value in dataset.get("content_files", ())),
        )
        == dataset.get("content_sha256"),
        "dataset_source_matches_gate": dataset.get(
            "source_dataset_content_sha256"
        )
        == gate.get("dataset_content_sha256"),
        "dataset_mean_matches": dataset.get("mean_checkpoint_sha256")
        == mean.get("checkpoint_sha256"),
        "dataset_gate_matches": dataset.get("mean_gate_sha256")
        == _sha256(mean_gate_path),
        "residual_checkpoint_hash": _sha256(
            residual_checkpoint_dir / "checkpoint.pkl"
        )
        == residual.get("checkpoint_sha256"),
        "residual_dataset_matches": residual.get("dataset_metadata", {}).get(
            "source_sha256"
        )
        == dataset.get("content_sha256"),
        "residual_mean_matches": residual.get("mean_checkpoint_sha256")
        == mean.get("checkpoint_sha256"),
        "residual_gate_matches": residual.get("mean_gate_sha256")
        == _sha256(mean_gate_path),
        "residual_role": residual.get("model_role")
        == "joint_plan_conditioned_multi_agent_residual_generator",
        "residual_not_control": residual.get("approved_for_control") is False,
        "residual_condition_matches": residual.get(
            "residual_condition_semantics"
        )
        == dataset.get("residual_condition_semantics"),
        "residual_plan_removal_matches": residual.get(
            "residual_current_plan_condition_removed"
        )
        == dataset.get("residual_current_plan_condition_removed"),
    }
    if not all(checks.values()):
        raise ValueError(f"Joint mean/residual dependency gate failed: {checks}")
    scale = dataset.get("residual_target_scale_normalized_by_dimension", ())
    if (
        not isinstance(scale, list)
        or len(scale) != 4
        or any(not np.isfinite(float(value)) or float(value) <= 0.0 for value in scale)
    ):
        raise ValueError("Joint residual dataset scale is invalid.")
    if residual.get("residual_target_scale_normalized_by_dimension") != scale:
        raise ValueError("Joint residual checkpoint and dataset scales differ.")
    identifiers = {
        "mean_checkpoint_sha256": mean["checkpoint_sha256"],
        "residual_checkpoint_sha256": residual["checkpoint_sha256"],
        "residual_dataset_content_sha256": dataset["content_sha256"],
        "source_dataset_content_sha256": dataset[
            "source_dataset_content_sha256"
        ],
        "mean_gate_sha256": _sha256(mean_gate_path),
        "residual_target_transform": dataset["residual_target_transform"],
        "residual_target_scale_normalized_by_dimension": scale,
        "residual_current_plan_condition_removed": bool(
            dataset.get("residual_current_plan_condition_removed", False)
        ),
        "residual_condition_semantics": dataset.get(
            "residual_condition_semantics"
        ),
        "residual_sample_centering": JOINT_RESIDUAL_SAMPLE_CENTERING,
    }
    payload = json.dumps(identifiers, sort_keys=True).encode("utf-8")
    return {
        **identifiers,
        "fusion_artifact_sha256": hashlib.sha256(payload).hexdigest(),
        "all_dependency_checks_passed": True,
    }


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
