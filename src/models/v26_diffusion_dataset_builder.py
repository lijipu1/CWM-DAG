from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from src.agents.roadside.latent_export import LATENT_SCHEMA_V26
from src.agents.roadside.v26_replay import (
    V26_REPLAY_ACTION_SEMANTICS,
    V26_REPLAY_SCHEMA,
)
from src.control.efss_residual import V26_CONTROL_SEMANTICS
from src.models.diffusion_dataset import JOINT_PLAN_RELATIVE_TRAJECTORY_SCHEMA


def build_v26_diffusion_dataset(
    *,
    replay_path: Path,
    replay_manifest_path: Path,
    latent_dir: Path,
    output_dir: Path,
    horizon: int = 25,
    trajectory_step_seconds: float = 0.2,
    position_scale_meters: float = 100.0,
    speed_scale_mps: float = 20.0,
    acceleration_scale_mps2: float = 10.0,
    collision_distance_m: float = 5.0,
) -> dict[str, Any]:
    """Build v26 plan-conditioned trajectories from exact executed SUMO frames."""

    if horizon <= 0 or min(
        trajectory_step_seconds,
        position_scale_meters,
        speed_scale_mps,
        acceleration_scale_mps2,
        collision_distance_m,
    ) <= 0.0:
        raise ValueError("v26 Diffusion dataset dimensions/scales are invalid.")
    replay_path = Path(replay_path).resolve()
    replay_manifest_path = Path(replay_manifest_path).resolve()
    latent_dir = Path(latent_dir).resolve()
    output_dir = Path(output_dir).resolve()
    replay_manifest = _read_json(replay_manifest_path)
    latent_manifest = _read_json(latent_dir / "manifest.json")
    _validate_manifests(replay_path, replay_manifest, latent_manifest)
    latent_path = _resolve_latent(latent_dir, latent_manifest)

    required = {
        "reward",
        "episode_id",
        "seed",
        "scenario_id",
        "simulation_time",
        "target_simulation_time",
        "joint_action",
        "joint_action_mask",
        "joint_plan_embedding",
        "source_agent_condition",
        "source_agent_mask",
        "source_collision_pair_mask",
        "source_agent_ids",
        "source_icv_slot_ids",
        "source_hdv_slot_ids",
    }
    with np.load(replay_path, allow_pickle=False) as archive:
        missing = sorted(required - set(archive.files))
        if missing:
            raise ValueError(f"v26 Diffusion Replay fields are missing: {missing}")
        replay = {key: np.asarray(archive[key]) for key in required}
    with np.load(latent_path, allow_pickle=False) as archive:
        latent = {key: np.asarray(archive[key]) for key in archive.files}
    _validate_alignment(replay, latent)

    row_count = len(replay["reward"])
    complete_horizon = np.zeros(row_count, bool)
    for episode_id in np.unique(replay["episode_id"]):
        indices = np.flatnonzero(replay["episode_id"] == episode_id)
        maximum_time = float(np.max(replay["target_simulation_time"][indices]))
        complete_horizon[indices] = (
            np.asarray(replay["simulation_time"][indices], np.float64)
            + horizon * trajectory_step_seconds
            <= maximum_time + 1.0e-6
        )
    active_scene = np.any(
        np.asarray(replay["source_agent_mask"], bool), axis=1
    )
    active_indices = np.flatnonzero(active_scene & complete_horizon)
    if not len(active_indices):
        raise RuntimeError("v26 Diffusion corpus has no complete active scenes.")

    maximum_agents = int(replay["source_agent_mask"].shape[-1])
    agent_condition_dimension = int(
        replay["source_agent_condition"].shape[-1]
    )
    count = len(active_indices)
    trajectory = np.zeros((count, horizon, maximum_agents, 4), np.float32)
    trajectory_mask = np.zeros((count, horizon, maximum_agents), np.float32)
    agent_mask = np.asarray(
        replay["source_agent_mask"][active_indices], np.float32
    )
    agent_condition = np.asarray(
        replay["source_agent_condition"][active_indices], np.float32
    )
    rssm_latent = np.asarray(latent["latent"][active_indices], np.float32)
    plan_embedding = np.asarray(
        replay["joint_plan_embedding"][active_indices], np.float32
    )
    seeds = np.asarray(replay["seed"][active_indices], np.int32)
    episode_ids = np.asarray(replay["episode_id"][active_indices], np.int32)
    simulation_times = np.asarray(
        replay["simulation_time"][active_indices], np.float32
    )
    scenario_ids = np.asarray(replay["scenario_id"][active_indices]).astype(
        "U128"
    )
    agent_ids = np.asarray(replay["source_agent_ids"][active_indices]).astype(
        "U96"
    )
    pair_mask = np.asarray(
        replay["source_collision_pair_mask"][active_indices] > 0,
        np.uint8,
    )
    overlap = np.zeros((count, horizon), np.uint8)
    minimum_distance = np.full((count, horizon), np.inf, np.float32)
    source_rows = tuple(replay_manifest.get("source_replays") or ())
    episode_trajectories = _validated_episode_trajectory_paths(source_rows)
    if len(episode_trajectories) != int(replay_manifest["episode_count"]):
        raise ValueError("v26 source Replay/episode mapping is incomplete.")

    descriptors: dict[int, list[tuple[int, int]]] = {}
    for output_index, replay_index in enumerate(active_indices):
        descriptors.setdefault(int(replay["episode_id"][replay_index]), []).append(
            (output_index, int(replay_index))
        )
    inferred_center: np.ndarray | None = None
    position_mismatch_count = 0
    future_timestamp_missing_count = 0
    future_vehicle_terminal_hold_count = 0
    for episode_id, rows in descriptors.items():
        frames = _trajectory_by_time(episode_trajectories[episode_id])
        for output_index, replay_index in rows:
            now = float(replay["simulation_time"][replay_index])
            current = frames.get(_time_key(now), {})
            active_slots = np.flatnonzero(agent_mask[output_index] > 0.5)
            ids = agent_ids[output_index]
            if any(not ids[slot] for slot in active_slots):
                raise ValueError("An active v26 Diffusion slot has no vehicle ID.")
            if len(set(ids[active_slots])) != len(active_slots):
                raise ValueError("v26 Diffusion stable slots contain duplicates.")
            initial: dict[int, tuple[float, float]] = {}
            last: dict[int, tuple[float, float, float, float]] = {}
            for slot in active_slots:
                vehicle_id = str(ids[slot])
                row = current.get(vehicle_id)
                if row is None:
                    raise ValueError(
                        "v26 source slot is absent from its exact SUMO frame: "
                        f"episode={episode_id} time={now} vehicle={vehicle_id}"
                    )
                state = _trajectory_state(row)
                initial[slot] = state[:2]
                last[slot] = state
                center = np.asarray(state[:2], np.float32) - (
                    agent_condition[output_index, slot, :2]
                    * position_scale_meters
                )
                if inferred_center is None:
                    inferred_center = center
                elif float(np.max(np.abs(center - inferred_center))) > 2.0e-2:
                    position_mismatch_count += 1
            for horizon_index in range(horizon):
                future_time = now + (horizon_index + 1) * trajectory_step_seconds
                future = frames.get(_time_key(future_time))
                if future is None:
                    future_timestamp_missing_count += 1
                    future = {}
                positions: dict[int, tuple[float, float]] = {}
                for slot in active_slots:
                    row = future.get(str(ids[slot]))
                    if row is not None:
                        last[slot] = _trajectory_state(row)
                    else:
                        future_vehicle_terminal_hold_count += 1
                    x, y, speed, acceleration = last[slot]
                    x0, y0 = initial[slot]
                    trajectory[output_index, horizon_index, slot] = (
                        (x - x0) / position_scale_meters,
                        (y - y0) / position_scale_meters,
                        speed / speed_scale_mps,
                        acceleration / acceleration_scale_mps2,
                    )
                    if row is not None:
                        trajectory_mask[output_index, horizon_index, slot] = 1.0
                        positions[slot] = (x, y)
                distances = [
                    float(np.hypot(
                        positions[left][0] - positions[right][0],
                        positions[left][1] - positions[right][1],
                    ))
                    for left in positions
                    for right in positions
                    if left < right and pair_mask[output_index, left, right]
                ]
                if distances:
                    value = min(distances)
                    minimum_distance[output_index, horizon_index] = value
                    overlap[output_index, horizon_index] = int(
                        value <= collision_distance_m
                    )
    if position_mismatch_count:
        raise ValueError("v26 Diffusion conditions do not match SUMO positions.")
    if set(np.unique(seeds)) != {7, 13, 21, 42} or np.any(seeds == 100):
        raise RuntimeError("v26 Diffusion seed split is invalid.")

    arrays = {
        "trajectory": trajectory,
        "rssm_latent": rssm_latent,
        "phase_embedding": plan_embedding,
        "agent_mask": agent_mask,
        "trajectory_mask": trajectory_mask,
        "agent_condition": agent_condition,
        "seed": seeds,
        "episode_id": episode_ids,
        "simulation_time": simulation_times,
        "scenario_id": scenario_ids,
        "agent_id": agent_ids,
        "conflict_pair_mask": pair_mask,
        "conflict_overlap_by_horizon": overlap,
        "minimum_conflict_distance_m": minimum_distance,
        "sumo_collision_label": np.zeros(count, np.uint8),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, value in arrays.items():
        np.save(output_dir / f"{name}.npy", value, allow_pickle=False)
    content_files = [f"{name}.npy" for name in sorted(arrays)]
    manifest = {
        "schema_version": JOINT_PLAN_RELATIVE_TRAJECTORY_SCHEMA,
        "source_control_semantics": V26_CONTROL_SEMANTICS,
        "source_action_semantics": V26_REPLAY_ACTION_SEMANTICS,
        "sample_count": count,
        "source_transition_count": row_count,
        "dropped_total_count": row_count - count,
        "dropped_no_active_agent_count": int(np.count_nonzero(~active_scene)),
        "dropped_incomplete_horizon_count": int(
            np.count_nonzero(active_scene & ~complete_horizon)
        ),
        "train_sample_count": int(np.isin(seeds, (7, 13, 21)).sum()),
        "validation_sample_count": int((seeds == 42).sum()),
        "train_seeds": [7, 13, 21],
        "validation_seed": 42,
        "seed100_access_count": 0,
        "config": {
            "horizon": horizon,
            "trajectory_step_seconds": trajectory_step_seconds,
            "trajectory_horizon_seconds": horizon * trajectory_step_seconds,
            "maximum_agents": maximum_agents,
            "trajectory_dimensions": 4,
            "condition_dimension": int(
                rssm_latent.shape[-1] + plan_embedding.shape[-1]
            ),
            "agent_condition_dimension": agent_condition_dimension,
            "trajectory_position_semantics": "relative_to_current_agent_state",
        },
        "control_plan_condition_schema": (
            "joint_plan_v1_128d_plus_stable_agent_plan_v1_27d"
        ),
        "label_semantics": (
            "same_episode_sumo_executed_joint_plan_future_multi_agent_trajectory"
        ),
        "approved_for_joint_plan_trajectory_training": True,
        "approved_for_candidate_phase_risk_training": False,
        "approved_for_reservation_plan_risk_training": False,
        "risk_calibration_requires_counterfactual_branches": True,
        "trajectory_mask_is_temporal": True,
        "causal_source_latent": True,
        "posterior_action_semantics": "previous_joint_action_t_minus_1",
        "current_joint_action_in_source_latent_count": 0,
        "stable_slot_identity_checked": True,
        "replay_sha256": replay_manifest["replay_sha256"],
        "latent_sha256": latent_manifest["latent_sha256"],
        "world_model_checkpoint_sha256": latent_manifest[
            "world_model_checkpoint_sha256"
        ],
        "current_position_mismatch_count": position_mismatch_count,
        "future_timestamp_missing_count": future_timestamp_missing_count,
        "future_vehicle_terminal_hold_count": future_vehicle_terminal_hold_count,
        "normalization": {
            "inferred_junction_center_meters": (
                inferred_center.tolist() if inferred_center is not None else None
            ),
            "position_scale_meters": position_scale_meters,
            "speed_scale_mps": speed_scale_mps,
            "acceleration_scale_mps2": acceleration_scale_mps2,
        },
        "collision_labels": {
            "center_distance_threshold_m": collision_distance_m,
            "conflict_overlap_positive_count": int(overlap.any(axis=1).sum()),
            "sumo_collision_positive_count": 0,
            "used_for_diffusion_noise_loss": False,
            "used_for_control_calibration": False,
        },
        "content_files": content_files,
    }
    manifest["content_sha256"] = _directory_hash(output_dir, content_files)
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    return manifest


def _validate_manifests(
    replay_path: Path,
    replay: Mapping[str, Any],
    latent: Mapping[str, Any],
) -> None:
    checks = {
        "replay_schema": replay.get("schema_version") == V26_REPLAY_SCHEMA,
        "control_semantics": replay.get("control_semantics")
        == V26_CONTROL_SEMANTICS,
        "action_semantics": replay.get("action_semantics")
        == V26_REPLAY_ACTION_SEMANTICS,
        "diffusion_fields": bool(replay.get("contains_diffusion_training_fields")),
        "causal_action": replay.get("posterior_action_semantics")
        == "previous_joint_action_t_minus_1",
        "no_action_leakage": int(
            replay.get("current_action_in_source_latent_count", -1)
        )
        == 0,
        "replay_hash": _sha256(replay_path) == replay.get("replay_sha256"),
        "latent_schema": latent.get("schema_version") == LATENT_SCHEMA_V26,
        "latent_replay_hash": latent.get("replay_sha256")
        == replay.get("replay_sha256"),
        "latent_causal_action": latent.get("posterior_action_semantics")
        == "previous_joint_action_t_minus_1",
        "latent_no_action_leakage": int(
            latent.get("current_action_in_source_latent_count", -1)
        )
        == 0,
        "seed100_absent": int(replay.get("seed100_access_count", 0)) == 0
        and int(latent.get("seed100_access_count", -1)) == 0,
    }
    if not all(checks.values()):
        raise ValueError(f"v26 Diffusion artifact contract failed: {checks}")


def _validate_alignment(
    replay: Mapping[str, np.ndarray], latent: Mapping[str, np.ndarray]
) -> None:
    if len(latent.get("latent", ())) != len(replay["reward"]):
        raise ValueError("v26 latent and Replay row counts differ.")
    for key in (
        "seed",
        "episode_id",
        "scenario_id",
        "joint_action",
        "joint_action_mask",
        "source_icv_slot_ids",
        "source_hdv_slot_ids",
    ):
        if key not in latent or not np.array_equal(latent[key], replay[key]):
            raise ValueError(f"v26 latent alignment differs for {key}.")
    if not np.allclose(
        latent["simulation_time"], replay["simulation_time"], atol=1.0e-6
    ):
        raise ValueError("v26 latent times do not align with Replay.")


def _validated_episode_trajectory_paths(
    source_rows: tuple[Mapping[str, Any], ...],
) -> dict[int, Path]:
    result: dict[int, Path] = {}
    for episode_id, source in enumerate(source_rows):
        replay_path = Path(str(source["path"])).resolve()
        if _sha256(replay_path) != source.get("sha256"):
            raise ValueError(f"v26 source Replay changed: {replay_path}")
        episode_dir = replay_path.parent
        summary = _read_json(episode_dir / "episode_summary.json")
        hard = summary.get("hard_counters")
        if (
            not isinstance(hard, dict)
            or any(int(value) != 0 for value in hard.values())
            or int(summary.get("collision_count", -1)) != 0
            or int(summary.get("deadlock_count", -1)) != 0
            or int(summary.get("joint_model_error_count", -1)) != 0
            or float(summary.get("completion_rate", 0.0)) < 1.0 - 1.0e-9
        ):
            raise RuntimeError(f"Unsafe/incomplete v26 source episode: {episode_dir}")
        trajectory = episode_dir / "vehicle_trajectory.csv"
        if not trajectory.is_file():
            raise FileNotFoundError(trajectory)
        result[episode_id] = trajectory
    return result


def _resolve_latent(directory: Path, manifest: Mapping[str, Any]) -> Path:
    candidates = [
        Path(str(manifest.get("latent_path", ""))),
        directory / "roadside_v26_source_posterior_latent_v1.npz",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(f"Could not resolve v26 latent payload: {candidates}")


def _trajectory_by_time(path: Path) -> dict[int, dict[str, dict[str, str]]]:
    result: dict[int, dict[str, dict[str, str]]] = {}
    with Path(path).open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            result.setdefault(_time_key(row["simulation_time"]), {})[
                row["vehicle_id"]
            ] = row
    return result


def _trajectory_state(row: Mapping[str, str]) -> tuple[float, float, float, float]:
    return (
        float(row["x"]),
        float(row["y"]),
        float(row["speed"]),
        float(row["acceleration"]),
    )


def _time_key(value: str | float | np.floating[Any]) -> int:
    return int(round(float(value) * 1000.0))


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


def _directory_hash(directory: Path, names: list[str]) -> str:
    digest = hashlib.sha256()
    for name in names:
        digest.update(name.encode("utf-8"))
        with (directory / name).open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()
