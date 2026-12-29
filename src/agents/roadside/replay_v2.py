from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


REPLAY_SCHEMA_V2 = "roadside_replay_v2"


def build_roadside_replay_v2(
    *,
    source_replay_path: Path,
    source_manifest_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """Convert Replay V1 rows into causal source/action/target transitions."""

    source_replay_path = Path(source_replay_path)
    source_manifest = json.loads(Path(source_manifest_path).read_text(encoding="utf-8"))
    if source_manifest.get("schema_version") != "roadside_replay_v1":
        raise ValueError("Roadside Replay V2 requires a reviewed Replay V1 source.")
    if int(source_manifest.get("seed100_access_count", -1)) != 0:
        raise RuntimeError("Replay V1 source has an invalid seed100 boundary.")
    with np.load(source_replay_path, allow_pickle=False) as archive:
        source = {key: np.asarray(archive[key]) for key in archive.files}
    _validate_source(source, source_manifest)

    phase_ids = tuple(str(value) for value in source_manifest["phase_ids"])
    phase_count = len(phase_ids)
    clearance_index = phase_ids.index("phase_clearance")
    episode_to_scenario = {
        int(item["episode_id"]): str(item["scenario"])
        for item in source_manifest["scenarios"]
    }
    current_phase_indices = _field_indices(
        source_manifest["observation_fields"], "current_phase."
    )
    if len(current_phase_indices) != phase_count:
        raise ValueError("Replay V1 current-phase observation fields are incomplete.")

    rows: dict[str, list[np.ndarray | int | float | str | bool]] = {
        key: []
        for key in (
            "source_observation",
            "source_observation_mask",
            "previous_phase_action",
            "phase_action",
            "phase_action_mask",
            "phase_candidate_mask",
            "target_observation",
            "target_observation_mask",
            "reward",
            "reward_components",
            "continuation",
            "is_first",
            "is_terminal",
            "seed",
            "episode_id",
            "scenario_id",
            "simulation_time",
            "target_simulation_time",
            "traffic_level",
            "icv_penetration",
            "source_row_index",
            "target_row_index",
        )
    }
    phase_context_mismatch_count = 0
    dropped_terminal_source_count = 0
    for episode_id in np.unique(source["episode_id"]):
        indices = np.flatnonzero(source["episode_id"] == episode_id)
        if len(indices) < 2 or np.any(np.diff(indices) != 1):
            raise ValueError("Each Replay V1 episode must contain contiguous transition rows.")
        scenario_id = episode_to_scenario.get(int(episode_id))
        if not scenario_id:
            raise ValueError(f"Replay V1 manifest has no scenario for episode {episode_id}.")
        clearance = np.zeros(phase_count, np.float32)
        clearance[clearance_index] = 1.0
        for local_index, source_index in enumerate(indices[:-1]):
            target_index = int(indices[local_index + 1])
            previous_action = (
                clearance
                if local_index == 0
                else np.asarray(source["phase_action"][indices[local_index - 1]], np.float32)
            )
            observed_phase = np.asarray(
                source["observation"][source_index][current_phase_indices], np.float32
            )
            phase_context_mismatch_count += int(not np.array_equal(observed_phase, previous_action))
            values: dict[str, Any] = {
                "source_observation": source["observation"][source_index],
                "source_observation_mask": source["observation_mask"][source_index],
                "previous_phase_action": previous_action,
                "phase_action": source["phase_action"][source_index],
                "phase_action_mask": source["phase_action_mask"][source_index],
                "phase_candidate_mask": source["phase_candidate_mask"][source_index],
                "target_observation": source["observation"][target_index],
                "target_observation_mask": source["observation_mask"][target_index],
                "reward": source["reward"][source_index],
                "reward_components": source["reward_components"][source_index],
                "continuation": 0.0 if bool(source["is_terminal"][target_index]) else 1.0,
                "is_first": local_index == 0,
                "is_terminal": bool(source["is_terminal"][target_index]),
                "seed": source["seed"][source_index],
                "episode_id": episode_id,
                "scenario_id": scenario_id,
                "simulation_time": source["simulation_time"][source_index],
                "target_simulation_time": source["simulation_time"][target_index],
                "traffic_level": source["traffic_level"][source_index],
                "icv_penetration": source["icv_penetration"][source_index],
                "source_row_index": int(source_index),
                "target_row_index": target_index,
            }
            for key, value in values.items():
                rows[key].append(value)
        dropped_terminal_source_count += 1

    if phase_context_mismatch_count:
        raise RuntimeError(
            f"Replay V1 current-phase context disagrees with previous actions: "
            f"{phase_context_mismatch_count} rows."
        )
    arrays = _arrays(rows)
    _validate_v2(arrays, phase_count)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    replay_path = output_dir / "roadside_replay_v2.npz"
    np.savez_compressed(replay_path, **arrays)
    manifest = {
        "schema_version": REPLAY_SCHEMA_V2,
        "replay_path": str(replay_path),
        "replay_sha256": _sha256(replay_path),
        "source_replay_path": str(source_replay_path),
        "source_replay_sha256": _sha256(source_replay_path),
        "source_manifest_sha256": _sha256(Path(source_manifest_path)),
        "phase_count": phase_count,
        "phase_ids": list(phase_ids),
        "observation_dimension": int(arrays["source_observation"].shape[-1]),
        "observation_fields": list(source_manifest["observation_fields"]),
        "action_dimension": phase_count,
        "reward_components": list(source_manifest["reward_components"]),
        "transition_count": int(len(arrays["reward"])),
        "train_transition_count": int(np.isin(arrays["seed"], (7, 13, 21)).sum()),
        "validation_transition_count": int((arrays["seed"] == 42).sum()),
        "train_seeds": [7, 13, 21],
        "validation_seed": 42,
        "seed100_access_count": 0,
        "scenario_count": int(len(np.unique(arrays["scenario_id"]))),
        "scenarios": list(source_manifest["scenarios"]),
        "dropped_terminal_source_count": dropped_terminal_source_count,
        "phase_context_mismatch_count": phase_context_mismatch_count,
        "current_action_in_source_latent_count": 0,
        "action_alignment": {
            "source_latent": "posterior(observation_t, previous_phase_action_t_minus_1)",
            "transition": "observation_t + phase_action_t -> observation_t_plus_1 + reward_t",
            "actor_target": "phase_action_t",
            "future_information_allowed": False,
        },
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    return manifest


def _arrays(rows: dict[str, list[Any]]) -> dict[str, np.ndarray]:
    float_matrix = {
        "source_observation",
        "source_observation_mask",
        "previous_phase_action",
        "phase_action",
        "phase_action_mask",
        "phase_candidate_mask",
        "target_observation",
        "target_observation_mask",
        "reward_components",
    }
    float_scalar = {"reward", "continuation", "simulation_time", "target_simulation_time", "icv_penetration"}
    int_scalar = {"seed", "episode_id", "traffic_level", "source_row_index", "target_row_index"}
    bool_scalar = {"is_first", "is_terminal"}
    arrays: dict[str, np.ndarray] = {}
    for key, values in rows.items():
        if key in float_matrix or key in float_scalar:
            arrays[key] = np.asarray(values, np.float32)
        elif key in int_scalar:
            arrays[key] = np.asarray(values, np.int32)
        elif key in bool_scalar:
            arrays[key] = np.asarray(values, bool)
        elif key == "scenario_id":
            maximum = max(len(str(value)) for value in values)
            arrays[key] = np.asarray(values, dtype=f"<U{maximum}")
        else:
            raise KeyError(key)
    return arrays


def _validate_source(source: dict[str, np.ndarray], manifest: dict[str, Any]) -> None:
    required = {
        "observation", "observation_mask", "phase_action", "phase_action_mask",
        "phase_candidate_mask", "reward", "reward_components", "is_first", "is_terminal",
        "seed", "episode_id", "simulation_time", "traffic_level", "icv_penetration",
    }
    if required - set(source):
        raise ValueError(f"Replay V1 is missing arrays: {sorted(required - set(source))}")
    if np.any(source["seed"] == 100):
        raise RuntimeError("seed100 entered Roadside Replay V2 construction.")
    if _sha256(Path(manifest["replay_path"])) != manifest.get("replay_sha256"):
        raise ValueError("Replay V1 source hash does not match its manifest.")


def _validate_v2(arrays: dict[str, np.ndarray], phase_count: int) -> None:
    count = len(arrays["reward"])
    if not count or any(len(value) != count for value in arrays.values()):
        raise ValueError("Replay V2 arrays have inconsistent lengths.")
    for key in ("previous_phase_action", "phase_action", "phase_action_mask", "phase_candidate_mask"):
        if arrays[key].shape != (count, phase_count):
            raise ValueError(f"Replay V2 {key} has an invalid shape.")
    if not np.allclose(arrays["phase_action"].sum(-1), 1.0):
        raise ValueError("Replay V2 behavior actions must be one-hot.")
    if np.any(arrays["phase_action"] * (1.0 - arrays["phase_action_mask"])):
        raise ValueError("Replay V2 contains an illegal behavior action.")
    if np.any(arrays["target_simulation_time"] <= arrays["simulation_time"]):
        raise ValueError("Replay V2 target observations must be strictly in the future.")
    if np.any(arrays["seed"] == 100):
        raise RuntimeError("seed100 entered Roadside Replay V2.")
    if any(not np.isfinite(value).all() for value in arrays.values() if value.dtype.kind == "f"):
        raise ValueError("Replay V2 contains NaN or Inf.")


def _field_indices(fields: list[str], prefix: str) -> list[int]:
    return [index for index, field in enumerate(fields) if str(field).startswith(prefix)]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
