from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from src.models.diffusion_dataset import RESERVATION_RELATIVE_TRAJECTORY_SCHEMA


def merge_reservation_diffusion_datasets(
    *,
    executed_dataset_dir: Path,
    counterfactual_dataset_dir: Path,
    output_dir: Path,
    counterfactual_train_repeat: int = 4,
    collision_distance_m: float = 3.0,
) -> dict[str, Any]:
    if counterfactual_train_repeat <= 0:
        raise ValueError("Counterfactual training repeat must be positive.")
    if collision_distance_m <= 0.0:
        raise ValueError("Collision distance must be positive.")
    executed_dir = Path(executed_dataset_dir)
    counterfactual_dir = Path(counterfactual_dataset_dir)
    executed_manifest = _read_manifest(executed_dir)
    counterfactual_manifest = _read_manifest(counterfactual_dir)
    for manifest in (executed_manifest, counterfactual_manifest):
        if manifest.get("schema_version") != RESERVATION_RELATIVE_TRAJECTORY_SCHEMA:
            raise ValueError("Reservation Diffusion merge requires relative trajectory V3.")
        if not manifest.get("causal_source_latent") or int(
            manifest.get("current_reservation_action_in_source_latent_count", -1)
        ) != 0:
            raise ValueError("Reservation Diffusion merge received a non-causal source.")
        collision_labels = manifest.get("collision_labels", {})
        if not bool(collision_labels.get("same_movement_pairs_excluded", False)):
            raise ValueError(
                "Reservation Diffusion merge requires coordination-only conflict pairs."
            )
    for key in (
        "config",
        "replay_sha256",
        "latent_sha256",
        "world_model_checkpoint_sha256",
        "posterior_action_semantics",
    ):
        if executed_manifest.get(key) != counterfactual_manifest.get(key):
            raise ValueError(f"Reservation Diffusion source mismatch: {key}")
    files = tuple(str(value) for value in executed_manifest["content_files"])
    if set(files) != set(counterfactual_manifest["content_files"]):
        raise ValueError("Reservation Diffusion content arrays differ.")
    executed_keys = _sample_keys(executed_dir)
    counterfactual_keys = _sample_keys(counterfactual_dir)
    counterfactual_key_set = set(counterfactual_keys)
    executed_keep = np.asarray(
        [key not in counterfactual_key_set for key in executed_keys], bool
    )
    counterfactual_seed = np.load(
        counterfactual_dir / "seed.npy", mmap_mode="r", allow_pickle=False
    )
    counterfactual_train = np.isin(counterfactual_seed, (7, 13, 21))
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for filename in files:
        executed = np.load(executed_dir / filename, mmap_mode="r", allow_pickle=False)
        counterfactual = np.load(
            counterfactual_dir / filename, mmap_mode="r", allow_pickle=False
        )
        if executed.shape[1:] != counterfactual.shape[1:]:
            raise ValueError(f"Reservation Diffusion array shape mismatch: {filename}")
        pieces = [executed[executed_keep], counterfactual]
        pieces.extend(
            counterfactual[counterfactual_train]
            for _ in range(counterfactual_train_repeat - 1)
        )
        np.save(output_dir / filename, np.concatenate(pieces, axis=0), allow_pickle=False)
    seeds = np.load(output_dir / "seed.npy", mmap_mode="r", allow_pickle=False)
    collision = np.load(
        output_dir / "sumo_collision_label.npy", mmap_mode="r", allow_pickle=False
    )
    minimum_distance = np.load(
        output_dir / "minimum_conflict_distance_m.npy",
        mmap_mode="r",
        allow_pickle=False,
    )
    overlap = np.asarray(minimum_distance <= collision_distance_m, np.uint8)
    np.save(
        output_dir / "conflict_overlap_by_horizon.npy",
        overlap,
        allow_pickle=False,
    )
    validation_keys = [
        key
        for key, seed in zip(
            _sample_keys(output_dir), seeds, strict=True
        )
        if int(seed) == 42
    ]
    if len(validation_keys) != len(set(validation_keys)):
        raise RuntimeError("Merged seed42 calibration rows contain duplicate state-actions.")
    manifest = {
        **counterfactual_manifest,
        "sample_count": int(len(seeds)),
        "train_sample_count": int(np.isin(seeds, (7, 13, 21)).sum()),
        "validation_sample_count": int((seeds == 42).sum()),
        "content_files": list(files),
        "label_semantics": "causal_executed_plus_same_state_counterfactual_reservation_trajectories",
        "approved_for_candidate_phase_risk_training": True,
        "approved_for_reservation_plan_risk_training": True,
        "merge": {
            "executed_dataset_sha256": _directory_hash(executed_dir, files),
            "counterfactual_dataset_sha256": _directory_hash(
                counterfactual_dir, files
            ),
            "executed_source_sample_count": int(
                executed_manifest["sample_count"]
            ),
            "executed_duplicate_state_action_removed_count": int(
                (~executed_keep).sum()
            ),
            "counterfactual_source_sample_count": int(
                counterfactual_manifest["sample_count"]
            ),
            "counterfactual_train_repeat": counterfactual_train_repeat,
            "counterfactual_validation_repeat": 1,
            "validation_duplicate_state_action_count": 0,
        },
        "collision_labels": {
            **counterfactual_manifest["collision_labels"],
            "center_distance_threshold_m": collision_distance_m,
            "label_definition": (
                "critical_cross_movement_coordination_conflict_center_distance_"
                "not_vehicle_length_bounding_circle"
            ),
            "same_movement_pairs_excluded": True,
            "longitudinal_safety_owner": "sumo_car_following_plus_vehicle_ttc_gate",
            "conflict_overlap_positive_count": int(overlap.any(axis=1).sum()),
            "sumo_collision_positive_count": int(collision.sum()),
            "minimum_distance_available_count": int(
                np.isfinite(minimum_distance).any(axis=1).sum()
            ),
        },
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    return manifest


def _sample_keys(directory: Path) -> list[tuple[str, int, str]]:
    scenario = np.load(directory / "scenario_id.npy", mmap_mode="r", allow_pickle=False)
    time = np.load(directory / "simulation_time.npy", mmap_mode="r", allow_pickle=False)
    candidate = np.load(directory / "candidate_id.npy", mmap_mode="r", allow_pickle=False)
    return [
        (str(left), int(round(float(middle) * 1000.0)), str(right))
        for left, middle, right in zip(scenario, time, candidate, strict=True)
    ]


def _read_manifest(directory: Path) -> dict[str, Any]:
    value = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("Diffusion manifest must be a JSON object.")
    return value


def _directory_hash(directory: Path, files: tuple[str, ...]) -> str:
    digest = hashlib.sha256()
    for name in sorted(files):
        digest.update(name.encode())
        with (directory / name).open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()
