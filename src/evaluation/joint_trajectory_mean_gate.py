from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import itertools
import json
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

from src.evaluation.joint_diffusion_sampling_gate import (
    _rank_correlation,
    _safe_correlation,
    dataset_counterfactual_effect_alignment,
    paired_counterfactual_effect_metrics,
    trajectory_sample_errors,
)
from src.models.joint_counterfactual_dataset_builder import (
    JOINT_COUNTERFACTUAL_LABEL_SEMANTICS,
)
from src.models.diffusion_dataset import JOINT_DEVELOPMENT_SEED_CONTRACT
from src.models.joint_diffusion_wm import (
    JointKinematicProjectionConfig,
    JointKinematicTrajectoryProjector,
)
from src.models.joint_trajectory_mean import JAXJointTrajectoryMeanPredictor


JOINT_TRAJECTORY_MEAN_GATE_SCHEMA = "joint_trajectory_mean_seed_gate_v3"
JOINT_TRAJECTORY_MEAN_COMPATIBLE_GATE_SCHEMAS = frozenset(
    {
        "joint_trajectory_mean_seed42_gate_v2",
        JOINT_TRAJECTORY_MEAN_GATE_SCHEMA,
    }
)


@dataclass(frozen=True)
class JointTrajectoryMeanThresholds:
    maximum_ade_m: float = 4.5
    maximum_fde_m: float = 10.0
    maximum_speed_mae_mps: float = 2.0
    minimum_effect_pearson_correlation: float = 0.25
    minimum_effect_spearman_correlation: float = 0.25
    minimum_effect_alignment_cosine: float = 0.20
    minimum_group_response_rate: float = 0.80
    minimum_predicted_delta_m: float = 0.25


def evaluate_joint_trajectory_mean_candidates(
    *,
    checkpoint_dirs: Iterable[Path],
    dataset_dir: Path,
    output_dir: Path,
    thresholds: JointTrajectoryMeanThresholds | None = None,
    evaluation_seed: int = 42,
) -> dict[str, Any]:
    thresholds = thresholds or JointTrajectoryMeanThresholds()
    checkpoint_dirs = tuple(Path(value).resolve() for value in checkpoint_dirs)
    if not checkpoint_dirs:
        raise ValueError("Joint mean gate requires candidate checkpoints.")
    dataset_dir = Path(dataset_dir).resolve()
    output_dir = Path(output_dir).resolve()
    manifest = _read_json(dataset_dir / "manifest.json")
    explicit_seed_contract = (
        manifest.get("development_seed_contract") == JOINT_DEVELOPMENT_SEED_CONTRACT
    )
    allowed_seeds = (
        {
            int(value)
            for key in ("train_seeds", "validation_seeds", "blind_test_seeds")
            for value in manifest.get(key, ())
        }
        if explicit_seed_contract
        else {7, 13, 21, 42}
    )
    contract_checks = {
        "label": manifest.get("label_semantics")
        == JOINT_COUNTERFACTUAL_LABEL_SEMANTICS,
        "counterfactual_approved": bool(
            manifest.get("approved_counterfactual_branch_source")
        ),
        "seed100_absent": int(manifest.get("seed100_access_count", -1)) == 0,
        "control_unapproved": not bool(manifest.get("approved_for_control")),
        "development_only": (
            bool(manifest.get("development_only")) if explicit_seed_contract else True
        ),
        "legacy_seed42": (
            True
            if explicit_seed_contract
            else int(manifest.get("validation_seed", -1)) == 42
        ),
    }
    if not all(contract_checks.values()):
        raise ValueError("Joint mean gate dataset contract failed.")
    if evaluation_seed not in allowed_seeds or evaluation_seed == 100:
        raise ValueError("Joint mean gate evaluation seed is not audited.")
    formal_review = not explicit_seed_contract and evaluation_seed == 42
    design_validation = bool(
        explicit_seed_contract
        and evaluation_seed
        in {int(value) for value in manifest.get("validation_seeds", ())}
    )
    arrays = _load_arrays(dataset_dir)
    selected = np.flatnonzero(
        (arrays["seed"] == evaluation_seed) & (arrays["sample_origin"] == 1)
    )
    groups: dict[str, list[int]] = {}
    for index in selected:
        groups.setdefault(str(arrays["counterfactual_group_id"][index]), []).append(
            int(index)
        )
    candidates = [
        _evaluate_checkpoint(
            checkpoint_dir=checkpoint_dir,
            dataset_manifest=manifest,
            arrays=arrays,
            groups=groups,
            thresholds=thresholds,
        )
        for checkpoint_dir in checkpoint_dirs
    ]
    passing = [row for row in candidates if row["all_checks_passed"]]
    selected_candidate = (
        max(
            passing,
            key=lambda row: (
                float(row["metrics"]["effect_magnitude_pearson_correlation"]),
                float(row["metrics"]["dataset_effect_alignment_cosine"]),
                -float(row["metrics"]["mean_ade_m"]),
            ),
        )
        if passing
        else None
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "schema_version": JOINT_TRAJECTORY_MEAN_GATE_SCHEMA,
        "dataset_content_sha256": manifest["content_sha256"],
        "thresholds": asdict(thresholds),
        "candidate_count": len(candidates),
        "candidates": candidates,
        "selected_checkpoint": (
            selected_candidate["checkpoint"] if selected_candidate else None
        ),
        "all_candidates_evaluated_on_same_seed_groups": True,
        "evaluation_seed": evaluation_seed,
        "formal_seed42_review": formal_review,
        "explicit_development_seed_contract": explicit_seed_contract,
        "design_validation_review": design_validation,
        "group_count": len(groups),
        "gradient_update_count": 0,
        "sumo_access_count": 0,
        "seed42_metric_access_count": int(formal_review),
        "seed100_access_count": 0,
        "approved_for_design_selection": bool(
            selected_candidate is not None
            and (design_validation or not explicit_seed_contract)
        ),
        "approved_for_joint_trajectory_fusion": bool(
            formal_review and selected_candidate is not None
        ),
        "approved_for_collision_risk_decision": False,
        "approved_for_control": False,
    }
    (output_dir / "mean_gate.json").write_text(
        json.dumps(result, indent=2, sort_keys=True), encoding="utf-8"
    )
    return result


def _evaluate_checkpoint(
    *,
    checkpoint_dir: Path,
    dataset_manifest: Mapping[str, Any],
    arrays: Mapping[str, np.ndarray],
    groups: Mapping[str, list[int]],
    thresholds: JointTrajectoryMeanThresholds,
) -> dict[str, Any]:
    checkpoint_manifest = _read_json(checkpoint_dir / "manifest.json")
    checkpoint_dataset = checkpoint_manifest.get("dataset_metadata", {}).get(
        "dataset_source_sha256"
    )
    if checkpoint_dataset != dataset_manifest["content_sha256"]:
        raise ValueError("Joint mean checkpoint and gate dataset hashes differ.")
    predictor = JAXJointTrajectoryMeanPredictor(checkpoint_dir)
    rows: list[dict[str, Any]] = []
    pairs: list[dict[str, Any]] = []
    group_responses: list[bool] = []
    projection_audits: list[dict[str, Any]] = []
    trajectory_step_seconds = float(
        dataset_manifest.get("config", {}).get("trajectory_step_seconds", 0.2)
    )
    projector = JointKinematicTrajectoryProjector(
        JointKinematicProjectionConfig(step_seconds=trajectory_step_seconds)
    )
    for group_id, members in sorted(groups.items()):
        indices = np.asarray(members, np.int64)
        condition = np.concatenate(
            (arrays["rssm_latent"][indices], arrays["phase_embedding"][indices]),
            axis=-1,
        )
        predictions = predictor.predict(
            condition,
            arrays["agent_mask"][indices],
            arrays["agent_condition"][indices],
        )
        projected_group: list[np.ndarray] = []
        actual_group: list[np.ndarray] = []
        mask_group: list[np.ndarray] = []
        for local_index, dataset_index in enumerate(indices):
            initial_position = arrays["agent_condition"][dataset_index, :, :2]
            absolute = predictions[local_index][None].copy()
            absolute[..., :2] += initial_position[None, None]
            projected, projection_audit = projector.project(
                absolute,
                arrays["agent_condition"][dataset_index],
                arrays["agent_mask"][dataset_index],
            )
            projection_audits.append(projection_audit)
            actual = np.asarray(arrays["trajectory"][dataset_index]).copy()
            actual[..., :2] += initial_position[None]
            temporal_mask = arrays["trajectory_mask"][dataset_index]
            error = trajectory_sample_errors(
                projected,
                actual,
                temporal_mask,
                position_scale_m=100.0,
                speed_scale_mps=20.0,
            )
            rows.append(
                {
                    "group_id": group_id,
                    "dataset_index": int(dataset_index),
                    "strategy": str(arrays["branch_strategy"][dataset_index]),
                    "ade_m": float(error["ade_m"][0]),
                    "fde_m": float(error["fde_m"][0]),
                    "speed_mae_mps": float(error["speed_mae_mps"][0]),
                }
            )
            projected_group.append(projected)
            actual_group.append(actual)
            mask_group.append(temporal_mask)
        maximum_predicted_delta = 0.0
        for left, right in itertools.combinations(range(len(indices)), 2):
            metrics = paired_counterfactual_effect_metrics(
                predicted_left=projected_group[left],
                predicted_right=projected_group[right],
                actual_left=actual_group[left],
                actual_right=actual_group[right],
                mask_left=mask_group[left],
                mask_right=mask_group[right],
                position_scale_m=100.0,
            )
            maximum_predicted_delta = max(
                maximum_predicted_delta,
                float(metrics["predicted_maximum_delta_m"]),
            )
            pairs.append({"group_id": group_id, **metrics})
        group_responses.append(
            maximum_predicted_delta >= thresholds.minimum_predicted_delta_m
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
    metrics = {
        "row_count": len(rows),
        "pair_count": len(pairs),
        "mean_ade_m": float(np.mean([row["ade_m"] for row in rows])),
        "mean_fde_m": float(np.mean([row["fde_m"] for row in rows])),
        "mean_speed_mae_mps": float(np.mean([row["speed_mae_mps"] for row in rows])),
        "effect_magnitude_pearson_correlation": _safe_correlation(
            actual_effect, predicted_effect
        ),
        "effect_magnitude_spearman_correlation": _rank_correlation(
            actual_effect, predicted_effect
        ),
        "mean_effect_alignment_cosine": float(np.mean(alignments)),
        "median_effect_alignment_cosine": float(np.median(alignments)),
        "dataset_effect_alignment_cosine": (
            dataset_counterfactual_effect_alignment(pairs)
        ),
        "mean_predicted_effect_rms_m": float(
            np.mean([row["predicted_effect_rms_m"] for row in pairs])
        ),
        "mean_actual_effect_rms_m": float(
            np.mean([row["actual_effect_rms_m"] for row in pairs])
        ),
        "group_response_rate": float(np.mean(group_responses)),
        "projected_dynamics_valid": all(
            bool(row["all_projected_dynamics_valid"]) for row in projection_audits
        ),
        "maximum_projected_kinematic_residual_m": float(
            max(
                row["maximum_projected_kinematic_residual_m"]
                for row in projection_audits
            )
        ),
    }
    checks = {
        "finite": all(np.isfinite(float(value)) for value in metrics.values()),
        "ade": metrics["mean_ade_m"] <= thresholds.maximum_ade_m,
        "fde": metrics["mean_fde_m"] <= thresholds.maximum_fde_m,
        "speed": metrics["mean_speed_mae_mps"] <= thresholds.maximum_speed_mae_mps,
        "pearson": metrics["effect_magnitude_pearson_correlation"]
        >= thresholds.minimum_effect_pearson_correlation,
        "spearman": metrics["effect_magnitude_spearman_correlation"]
        >= thresholds.minimum_effect_spearman_correlation,
        "alignment": metrics["dataset_effect_alignment_cosine"]
        >= thresholds.minimum_effect_alignment_cosine,
        "response": metrics["group_response_rate"]
        >= thresholds.minimum_group_response_rate,
        "dynamics": bool(metrics["projected_dynamics_valid"]),
    }
    return {
        "checkpoint": {
            "path": str(checkpoint_dir),
            "checkpoint_sha256": checkpoint_manifest["checkpoint_sha256"],
            "global_step": int(checkpoint_manifest["global_step"]),
            "paired_effect_loss_weight": float(
                checkpoint_manifest["config"]["paired_effect_loss_weight"]
            ),
            "paired_direction_loss_weight": float(
                checkpoint_manifest["config"].get("paired_direction_loss_weight", 0.0)
            ),
            "explicit_plan_encoder": bool(
                checkpoint_manifest["config"].get("explicit_plan_encoder", False)
            ),
        },
        "trajectory_step_seconds": trajectory_step_seconds,
        "metrics": metrics,
        "checks": checks,
        "all_checks_passed": all(checks.values()),
    }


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
    )
    return {
        name: np.load(directory / f"{name}.npy", mmap_mode="r", allow_pickle=False)
        for name in names
    }


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def checkpoint_sha256(checkpoint_dir: Path) -> str:
    return _sha256(Path(checkpoint_dir) / "checkpoint.pkl")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
