from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

from src.evaluation.joint_fusion_condition_guard import (
    JOINT_FUSION_CONDITION_GUARD_SCHEMA,
    JOINT_FUSION_ONLINE_CONDITION_GUARD_SCHEMA,
)
from src.evaluation.joint_mean_residual_sampling_gate import (
    JOINT_MEAN_RESIDUAL_SAMPLING_GATE_SCHEMA,
)
from src.evaluation.joint_residual_temperature_calibration import (
    JOINT_RESIDUAL_TEMPERATURE_CALIBRATION_SCHEMA,
)
from src.models.diffusion_wm import (
    DiffusionConditionGuard,
    DiffusionConfig,
)
from src.models.joint_diffusion_wm import (
    JointPlanDiffusionRiskBackend,
    JointPlanRiskSceneBuilder,
)
from src.models.joint_mean_residual_diffusion import (
    JOINT_MEAN_RESIDUAL_FUSION_SCHEMA,
    JOINT_RESIDUAL_SAMPLE_CENTERING,
    JointMeanResidualDiffusionPredictor,
)


JOINT_FUSION_SHADOW_RUNTIME_SCHEMA = (
    "joint_mean_residual_read_only_shadow_runtime_v1"
)


def build_joint_fusion_shadow_backend(
    *,
    mean_checkpoint_dir: Path,
    residual_checkpoint_dir: Path,
    residual_dataset_dir: Path,
    mean_gate_path: Path,
    sampling_gate_path: Path,
    condition_guard_manifest_path: Path,
    conflict_matrix: Mapping[str, Any],
    maximum_agents: int,
    junction_center: tuple[float, float],
    planning_horizon_seconds: float = 12.0,
    trajectory_samples: int = 8,
) -> JointPlanDiffusionRiskBackend:
    """Build a hash-bound trajectory-only backend with no actuation authority."""

    mean_checkpoint_dir = Path(mean_checkpoint_dir).resolve()
    residual_checkpoint_dir = Path(residual_checkpoint_dir).resolve()
    residual_dataset_dir = Path(residual_dataset_dir).resolve()
    mean_gate_path = _resolve_json(mean_gate_path, "mean_gate.json")
    sampling_gate_path = _resolve_json(
        sampling_gate_path, "sampling_gate.json"
    )
    condition_guard_manifest_path = _resolve_json(
        condition_guard_manifest_path, "condition_guard_manifest.json"
    )
    sampling = _read_json(sampling_gate_path)
    calibration_row = sampling.get("temperature_calibration") or {}
    calibration_path = Path(str(calibration_row.get("path", ""))).resolve()
    guard_manifest = _read_json(condition_guard_manifest_path)
    calibration = _read_json(calibration_path)
    checks = {
        "sampling_schema": sampling.get("schema_version")
        == JOINT_MEAN_RESIDUAL_SAMPLING_GATE_SCHEMA,
        "sampling_gate_passed": sampling.get("all_sampling_checks_passed")
        is True,
        "trajectory_sampling_approved": sampling.get(
            "approved_for_joint_trajectory_sampling"
        )
        is True,
        "risk_not_approved": sampling.get(
            "approved_for_collision_risk_decision"
        )
        is False,
        "control_not_approved": sampling.get("approved_for_control") is False,
        "temperature_calibration_hash": _sha256(calibration_path)
        == calibration_row.get("sha256"),
        "temperature_calibration_schema": calibration.get("schema_version")
        == JOINT_RESIDUAL_TEMPERATURE_CALIBRATION_SCHEMA,
        "temperature_calibration_train_only": calibration.get(
            "calibration_seeds"
        )
        == [7, 13, 21]
        and int(calibration.get("seed42_metric_access_count", -1)) == 0,
        "temperature_selected": float(
            calibration.get("selected_temperature", -1.0)
        )
        == float(sampling.get("residual_temperature", -2.0)),
        "guard_schema": guard_manifest.get("schema_version")
        in {
            JOINT_FUSION_CONDITION_GUARD_SCHEMA,
            JOINT_FUSION_ONLINE_CONDITION_GUARD_SCHEMA,
        },
        "guard_passed": guard_manifest.get("all_checks_passed") is True,
        "guard_read_only_approved": guard_manifest.get(
            "approved_for_read_only_trajectory_shadow"
        )
        is True,
        "guard_risk_not_approved": guard_manifest.get(
            "approved_for_collision_risk_decision"
        )
        is False,
        "guard_control_not_approved": guard_manifest.get(
            "approved_for_control"
        )
        is False,
        "guard_sampling_gate_hash": guard_manifest.get(
            "sampling_gate_sha256"
        )
        == _sha256(sampling_gate_path),
        "source_dataset_match": guard_manifest.get(
            "source_dataset_content_sha256"
        )
        == sampling.get("source_dataset_content_sha256"),
        "guard_fit_train_only": guard_manifest.get("fit_seeds")
        == [7, 13, 21]
        and guard_manifest.get("validation_used_for_fitting") is False
        and int(guard_manifest.get("seed42_fit_access_count", -1)) == 0,
        "guard_file_hash": _sha256(
            Path(str(guard_manifest.get("condition_guard_path", "")))
        )
        == guard_manifest.get("condition_guard_sha256"),
    }
    if not all(checks.values()):
        raise ValueError(f"Joint fusion shadow dependency gate failed: {checks}")
    predictor = JointMeanResidualDiffusionPredictor(
        mean_checkpoint_dir=mean_checkpoint_dir,
        residual_checkpoint_dir=residual_checkpoint_dir,
        residual_dataset_dir=residual_dataset_dir,
        mean_gate_path=mean_gate_path,
        residual_temperature=float(sampling["residual_temperature"]),
    )
    predictor_audit = predictor.audit()
    fusion = sampling.get("fusion_dependencies") or {}
    predictor_checks = {
        "fusion_schema": predictor_audit.get("schema_version")
        == JOINT_MEAN_RESIDUAL_FUSION_SCHEMA,
        "mean_checkpoint": predictor_audit.get("mean_checkpoint_sha256")
        == fusion.get("mean_checkpoint_sha256"),
        "residual_checkpoint": predictor_audit.get(
            "residual_checkpoint_sha256"
        )
        == fusion.get("residual_checkpoint_sha256"),
        "residual_dataset": predictor_audit.get(
            "residual_dataset_content_sha256"
        )
        == fusion.get("residual_dataset_content_sha256"),
        "source_dataset": predictor_audit.get(
            "source_dataset_content_sha256"
        )
        == fusion.get("source_dataset_content_sha256"),
        "residual_centering": predictor_audit.get(
            "residual_sample_centering"
        )
        == JOINT_RESIDUAL_SAMPLE_CENTERING,
        "temperature": float(predictor_audit.get("residual_temperature", -1.0))
        == float(sampling["residual_temperature"]),
        "predictor_control_disabled": predictor.control_approved is False,
    }
    if not all(predictor_checks.values()):
        raise ValueError(
            f"Joint fusion shadow predictor gate failed: {predictor_checks}"
        )
    residual_config = predictor.residual_predictor.trainer.config
    if maximum_agents != residual_config.maximum_agents:
        raise ValueError(
            "Joint fusion shadow agent count differs from checkpoint."
        )
    if trajectory_samples < 2:
        raise ValueError("Joint fusion shadow requires multiple samples.")
    guard = DiffusionConditionGuard.load(
        Path(str(guard_manifest["condition_guard_path"]))
    )
    if guard.mean.size != residual_config.condition_dimension:
        raise ValueError("Joint fusion guard condition dimension is incompatible.")
    runtime_config = DiffusionConfig(
        horizon=residual_config.horizon,
        samples=int(trajectory_samples),
        diffusion_steps=residual_config.diffusion_steps,
        maximum_agents=residual_config.maximum_agents,
        trajectory_dimensions=residual_config.trajectory_dimensions,
        beta_start=residual_config.beta_start,
        beta_end=residual_config.beta_end,
        trajectory_position_semantics="relative_to_current_agent_state",
    )
    scene = JointPlanRiskSceneBuilder(
        conflict_matrix,
        maximum_agents=maximum_agents,
        junction_center=junction_center,
        collision_distance_normalized=0.05,
        planning_horizon_seconds=planning_horizon_seconds,
    )
    provenance = {
        "schema_version": JOINT_FUSION_SHADOW_RUNTIME_SCHEMA,
        "sampling_gate_path": str(sampling_gate_path),
        "sampling_gate_sha256": _sha256(sampling_gate_path),
        "temperature_calibration_path": str(calibration_path),
        "temperature_calibration_sha256": _sha256(calibration_path),
        "condition_guard_manifest_path": str(
            condition_guard_manifest_path
        ),
        "condition_guard_manifest_sha256": _sha256(
            condition_guard_manifest_path
        ),
        "condition_guard_sha256": guard_manifest[
            "condition_guard_sha256"
        ],
        "runtime_fusion_artifact_sha256": predictor.checkpoint_id,
        "trajectory_samples": int(trajectory_samples),
        "risk_probability_semantics": (
            "uncalibrated_geometry_diagnostic_only"
        ),
        "read_only_shadow": True,
        "approved_for_collision_risk_decision": False,
        "approved_for_control": False,
        "dependency_checks": {**checks, **predictor_checks},
    }
    backend = JointPlanDiffusionRiskBackend(
        predictor=predictor,
        config=runtime_config,
        scene_builder=scene,
        guard=guard,
        planning_horizon_seconds=planning_horizon_seconds,
        trajectory_sampling_approved=True,
        risk_probability_calibrated=False,
        runtime_provenance=provenance,
    )
    if backend.control_approved:
        raise RuntimeError("Read-only Joint fusion backend gained control authority.")
    return backend


def _resolve_json(path: Path, filename: str) -> Path:
    value = Path(path).resolve()
    return value / filename if value.is_dir() else value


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
