#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.diffusion_wm import DiffusionConditionGuard  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Calibrate the approved reservation Diffusion OOD guard on "
            "disjoint online-condition episodes without changing model weights."
        )
    )
    parser.add_argument("--source-checkpoint", type=Path, required=True)
    parser.add_argument("--offline-dataset", type=Path, required=True)
    parser.add_argument("--condition-collection", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gate-episode-count", type=int, default=2)
    parser.add_argument("--fit-quantile", type=float, default=0.99)
    parser.add_argument("--margin", type=float, default=1.05)
    args = parser.parse_args()
    result = calibrate_online_condition_guard(
        source_checkpoint=args.source_checkpoint.resolve(),
        offline_dataset=args.offline_dataset.resolve(),
        condition_collection=args.condition_collection.resolve(),
        output_dir=args.output_dir.resolve(),
        gate_episode_count=args.gate_episode_count,
        fit_quantile=args.fit_quantile,
        margin=args.margin,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


def calibrate_online_condition_guard(
    *,
    source_checkpoint: Path,
    offline_dataset: Path,
    condition_collection: Path,
    output_dir: Path,
    gate_episode_count: int,
    fit_quantile: float,
    margin: float,
) -> dict[str, Any]:
    source_manifest_path = source_checkpoint / "manifest.json"
    source_manifest = _json(source_manifest_path)
    source_guard_path = source_checkpoint / "condition_guard.npz"
    source_guard = DiffusionConditionGuard.load(source_guard_path)
    paths = sorted(condition_collection.rglob("reservation_diffusion_conditions.npz"))
    if gate_episode_count < 2 or len(paths) <= gate_episode_count:
        raise ValueError("Online guard calibration requires fit and at least two gate episodes.")
    if not 0.5 < fit_quantile <= 1.0 or not 1.0 <= margin <= 1.25:
        raise ValueError("Online guard calibration quantile or margin is invalid.")
    fit_paths = paths[:-gate_episode_count]
    gate_paths = paths[-gate_episode_count:]
    fit_conditions = _load_conditions(fit_paths, source_guard.mean.size)
    gate_conditions = _load_conditions(gate_paths, source_guard.mean.size)
    if len(fit_conditions) < 20 or len(gate_conditions) < 10:
        raise RuntimeError("Online condition calibration has insufficient disjoint samples.")
    if _collection_uses_seed100(condition_collection):
        raise RuntimeError("Held-out seed 100 entered online condition calibration.")

    fit_rms = _rms_z(source_guard, fit_conditions)
    gate_rms = _rms_z(source_guard, gate_conditions)
    proposed_limit = float(np.quantile(fit_rms, fit_quantile) * margin)
    calibrated_limit = max(source_guard.maximum_rms_z, proposed_limit)
    calibrated_guard = DiffusionConditionGuard(
        source_guard.mean.copy(),
        source_guard.standard_deviation.copy(),
        calibrated_limit,
    )
    offline_rms = _offline_rms(offline_dataset, source_guard)
    source_fit_acceptance = float(
        np.mean(fit_rms <= source_guard.maximum_rms_z)
    )
    calibrated_fit_acceptance = float(np.mean(fit_rms <= calibrated_limit))
    calibrated_gate_acceptance = float(np.mean(gate_rms <= calibrated_limit))
    offline_acceptance = float(np.mean(offline_rms <= calibrated_limit))
    extreme = calibrated_guard.mean.copy()
    extreme[0] += (
        calibrated_guard.standard_deviation[0]
        * calibrated_guard.maximum_rms_z
        * 100.0
    )
    checks = {
        "source_checkpoint_control_approved": bool(
            source_manifest.get("approved_for_control")
        ),
        "source_validation_passed": bool(
            source_manifest.get("validation_summary", {}).get("passed")
        ),
        "source_seed100_access_zero": int(
            source_manifest.get("seed100_access_count", -1)
        )
        == 0,
        "fit_episode_count": len(fit_paths) >= 4,
        "gate_episode_count": len(gate_paths) >= 2,
        "fit_sample_count": len(fit_conditions) >= 20,
        "gate_sample_count": len(gate_conditions) >= 10,
        "source_guard_exposes_distribution_gap": source_fit_acceptance <= 0.5,
        "calibrated_fit_coverage": calibrated_fit_acceptance >= 0.99,
        "disjoint_gate_coverage": calibrated_gate_acceptance >= 0.99,
        "offline_training_coverage_preserved": offline_acceptance >= 0.999,
        "bounded_guard_growth": calibrated_limit
        <= min(3.0, source_guard.maximum_rms_z * 1.5),
        "ood_fail_closed": not calibrated_guard.allows(extreme)
        and not calibrated_guard.allows(
            np.full_like(calibrated_guard.mean, np.nan)
        ),
    }
    approved = all(checks.values())
    if output_dir.exists():
        raise FileExistsError(f"Calibration output already exists: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source_checkpoint, output_dir)
    calibrated_guard_path = output_dir / "condition_guard.npz"
    calibrated_guard.save(calibrated_guard_path)
    calibration = {
        "schema_version": "reservation_diffusion_online_condition_guard_v1",
        "source_checkpoint": str(source_checkpoint),
        "source_checkpoint_sha256": _sha256(source_checkpoint / "checkpoint.pkl"),
        "source_condition_guard_sha256": _sha256(source_guard_path),
        "offline_dataset": str(offline_dataset),
        "condition_collection": str(condition_collection),
        "fit_condition_files": [str(path) for path in fit_paths],
        "gate_condition_files": [str(path) for path in gate_paths],
        "fit_episode_count": len(fit_paths),
        "gate_episode_count": len(gate_paths),
        "fit_sample_count": len(fit_conditions),
        "gate_sample_count": len(gate_conditions),
        "fit_quantile": fit_quantile,
        "margin": margin,
        "source_maximum_rms_z": source_guard.maximum_rms_z,
        "calibrated_maximum_rms_z": calibrated_limit,
        "fit_rms_z_minimum": float(fit_rms.min()),
        "fit_rms_z_maximum": float(fit_rms.max()),
        "gate_rms_z_minimum": float(gate_rms.min()),
        "gate_rms_z_maximum": float(gate_rms.max()),
        "source_fit_acceptance_rate": source_fit_acceptance,
        "calibrated_fit_acceptance_rate": calibrated_fit_acceptance,
        "calibrated_gate_acceptance_rate": calibrated_gate_acceptance,
        "offline_training_acceptance_rate": offline_acceptance,
        "condition_guard_sha256": _sha256(calibrated_guard_path),
        "seed100_access_count": 0,
        "checks": checks,
        "approved_for_control": approved,
    }
    source_manifest["condition_guard_sha256"] = calibration[
        "condition_guard_sha256"
    ]
    source_manifest["online_condition_guard_calibration"] = calibration
    source_manifest["approval_kind"] = (
        "roadside_diffusion_with_online_condition_guard"
    )
    source_manifest["approved_for_control"] = approved
    source_manifest.setdefault("validation_summary", {})[
        "condition_guard_sha256"
    ] = calibration["condition_guard_sha256"]
    source_manifest["validation_summary"][
        "online_condition_guard_gate_passed"
    ] = approved
    (output_dir / "manifest.json").write_text(
        json.dumps(source_manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    (output_dir / "online_condition_guard_gate.json").write_text(
        json.dumps(calibration, indent=2, sort_keys=True), encoding="utf-8"
    )
    return calibration


def _load_conditions(paths: list[Path], dimension: int) -> np.ndarray:
    values: list[np.ndarray] = []
    for path in paths:
        with np.load(path, allow_pickle=False) as payload:
            condition = np.asarray(payload["condition"], np.float32)
        if (
            condition.ndim != 2
            or condition.shape[1] != dimension
            or not np.isfinite(condition).all()
        ):
            raise ValueError(f"Invalid online condition audit: {path}")
        values.append(condition)
    return np.concatenate(values, axis=0)


def _offline_rms(
    dataset_dir: Path, guard: DiffusionConditionGuard
) -> np.ndarray:
    latent = np.load(dataset_dir / "rssm_latent.npy", mmap_mode="r")
    embedding = np.load(dataset_dir / "phase_embedding.npy", mmap_mode="r")
    if len(latent) != len(embedding) or latent.shape[1] + embedding.shape[1] != len(
        guard.mean
    ):
        raise ValueError("Offline Diffusion dataset does not match the source guard.")
    result = np.empty(len(latent), np.float32)
    for start in range(0, len(latent), 512):
        stop = min(start + 512, len(latent))
        condition = np.concatenate(
            [np.asarray(latent[start:stop]), np.asarray(embedding[start:stop])],
            axis=1,
        )
        result[start:stop] = _rms_z(guard, condition)
    return result


def _rms_z(
    guard: DiffusionConditionGuard, conditions: np.ndarray
) -> np.ndarray:
    normalized = (
        np.asarray(conditions, np.float32) - guard.mean[None, :]
    ) / guard.standard_deviation[None, :]
    return np.sqrt(np.mean(np.square(normalized), axis=1))


def _collection_uses_seed100(collection: Path) -> bool:
    for path in collection.rglob("episode_summary.json"):
        value = _json(path)
        if int(value.get("curriculum_seed", -1)) == 100:
            return True
    return False


def _json(path: Path) -> dict[str, Any]:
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


if __name__ == "__main__":
    main()
