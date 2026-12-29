from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from src.agents.roadside.joint_replay import (
    JOINT_ACTION_SEMANTICS,
    JOINT_POSTERIOR_ACTION_SEMANTICS,
    JOINT_REPLAY_SCHEMA,
)
from src.models.diffusion_dataset import JOINT_PLAN_RELATIVE_TRAJECTORY_SCHEMA


JOINT_DIFFUSION_DATASET_SCHEMA = JOINT_PLAN_RELATIVE_TRAJECTORY_SCHEMA


def build_joint_diffusion_dataset(
    *,
    teacher_acceptance_dir: Path,
    replay_dir: Path,
    latent_dir: Path,
    output_dir: Path,
    horizon: int = 25,
    trajectory_dimensions: int = 4,
    trajectory_step_seconds: float = 0.2,
    position_scale_meters: float = 100.0,
    speed_scale_mps: float = 20.0,
    acceleration_scale_mps2: float = 10.0,
    collision_distance_m: float = 5.0,
) -> dict[str, Any]:
    if min(horizon, trajectory_dimensions) <= 0 or trajectory_dimensions < 4:
        raise ValueError("Joint Diffusion trajectory dimensions are invalid.")
    if min(
        trajectory_step_seconds,
        position_scale_meters,
        speed_scale_mps,
        acceleration_scale_mps2,
        collision_distance_m,
    ) <= 0.0:
        raise ValueError("Joint Diffusion normalization values must be positive.")

    teacher_acceptance_dir = Path(teacher_acceptance_dir).resolve()
    replay_dir = Path(replay_dir).resolve()
    latent_dir = Path(latent_dir).resolve()
    output_dir = Path(output_dir).resolve()
    acceptance = _read_json(teacher_acceptance_dir / "acceptance.json")
    replay_manifest = _read_json(replay_dir / "manifest.json")
    latent_manifest = _read_json(latent_dir / "manifest.json")
    _validate_manifests(acceptance, replay_manifest, latent_manifest)
    replay_path = _resolve_payload(
        replay_manifest,
        "replay_path",
        replay_dir,
        "roadside_joint_replay_v1.npz",
    )
    latent_path = _resolve_payload(
        latent_manifest,
        "latent_path",
        latent_dir,
        "roadside_joint_source_posterior_latent_v1.npz",
    )
    with np.load(replay_path, allow_pickle=False) as archive:
        replay = {key: np.asarray(archive[key]) for key in archive.files}
    with np.load(latent_path, allow_pickle=False) as archive:
        latent = {key: np.asarray(archive[key]) for key in archive.files}
    _validate_alignment(replay, latent)

    maximum_agents = int(replay_manifest["maximum_agents"])
    plan_dimension = int(replay_manifest["plan_embedding_dimension"])
    agent_condition_dimension = int(replay_manifest["agent_condition_dimension"])
    complete_horizon = np.zeros(len(replay["reward"]), bool)
    for episode_id in np.unique(replay["episode_id"]):
        episode_indices = np.flatnonzero(replay["episode_id"] == episode_id)
        if not len(episode_indices):
            continue
        maximum_time = float(np.max(replay["target_simulation_time"][episode_indices]))
        complete_horizon[episode_indices] = (
            np.asarray(replay["simulation_time"][episode_indices], np.float64)
            + horizon * trajectory_step_seconds
            <= maximum_time + 1.0e-6
        )
    active_scene = np.any(
        np.asarray(replay["source_agent_mask"], bool), axis=1
    )
    active_indices = np.flatnonzero(active_scene & complete_horizon)
    if not len(active_indices):
        raise RuntimeError("Joint Diffusion corpus contains no active-agent rows.")

    count = len(active_indices)
    trajectory = np.zeros(
        (count, horizon, maximum_agents, trajectory_dimensions), np.float32
    )
    trajectory_mask = np.zeros((count, horizon, maximum_agents), np.float32)
    agent_mask = np.asarray(
        replay["source_agent_mask"][active_indices], np.float32
    ).copy()
    agent_condition = np.asarray(
        replay["source_agent_condition"][active_indices], np.float32
    ).copy()
    rssm_latent = np.asarray(latent["latent"][active_indices], np.float32).copy()
    plan_embedding = np.asarray(
        replay["joint_plan_embedding"][active_indices], np.float32
    ).copy()
    seeds = np.asarray(replay["seed"][active_indices], np.int32).copy()
    episode_ids = np.asarray(replay["episode_id"][active_indices], np.int32).copy()
    simulation_times = np.asarray(
        replay["simulation_time"][active_indices], np.float32
    ).copy()
    scenario_ids = np.asarray(replay["scenario_id"][active_indices]).astype("U128")
    slot_ids = np.concatenate(
        [
            np.asarray(replay["source_icv_slot_ids"][active_indices]),
            np.asarray(replay["source_hdv_slot_ids"][active_indices]),
        ],
        axis=1,
    ).astype("U96")
    conflict_pair_mask = np.asarray(
        replay["source_collision_pair_mask"][active_indices] > 0.5,
        np.uint8,
    )
    conflict_overlap_by_horizon = np.zeros((count, horizon), np.uint8)
    minimum_conflict_distance_m = np.full((count, horizon), np.inf, np.float32)
    current_position_mismatch_count = 0
    inferred_junction_center: np.ndarray | None = None
    future_timestamp_missing_count = 0
    future_vehicle_terminal_hold_count = 0

    descriptors_by_seed: dict[int, list[tuple[int, int]]] = {}
    for output_index, replay_index in enumerate(active_indices):
        descriptors_by_seed.setdefault(int(replay["seed"][replay_index]), []).append(
            (output_index, int(replay_index))
        )
    for seed, descriptors in descriptors_by_seed.items():
        episode_dir = teacher_acceptance_dir / f"seed_{seed}" / "sumo"
        trajectory_by_time = _trajectory_by_time(
            episode_dir / "vehicle_trajectory.csv"
        )
        for output_index, replay_index in descriptors:
            now = float(replay["simulation_time"][replay_index])
            current = trajectory_by_time.get(_time_key(now), {})
            ids = slot_ids[output_index]
            active_slots = np.flatnonzero(agent_mask[output_index] > 0.5)
            if any(not ids[slot] for slot in active_slots):
                raise ValueError("Active Joint Diffusion slot lacks a vehicle ID.")
            if len(set(ids[active_slots])) != len(active_slots):
                raise ValueError("Joint Diffusion active stable slots contain duplicates.")
            initial_positions: dict[int, tuple[float, float]] = {}
            last_states: dict[int, tuple[float, float, float, float]] = {}
            for slot in active_slots:
                vehicle_id = str(ids[slot])
                row = current.get(vehicle_id)
                if row is None:
                    raise ValueError(
                        "Joint Diffusion source slot is missing from the exact SUMO "
                        f"frame: seed={seed} time={now} vehicle={vehicle_id}"
                    )
                state = _trajectory_state(row)
                initial_positions[slot] = state[:2]
                last_states[slot] = state
                expected_xy = np.asarray(
                    agent_condition[output_index, slot, :2], np.float32
                )
                inferred_center = np.asarray(state[:2], np.float32) - (
                    expected_xy * position_scale_meters
                )
                if inferred_junction_center is None:
                    inferred_junction_center = inferred_center
                if float(
                    np.max(np.abs(inferred_center - inferred_junction_center))
                ) > 5.0e-3:
                    current_position_mismatch_count += 1

            for horizon_index in range(horizon):
                future_time = now + (horizon_index + 1) * trajectory_step_seconds
                future = trajectory_by_time.get(_time_key(future_time))
                if future is None:
                    future_timestamp_missing_count += 1
                    future = {}
                positions: dict[int, tuple[float, float]] = {}
                for slot in active_slots:
                    vehicle_id = str(ids[slot])
                    row = future.get(vehicle_id)
                    if row is not None:
                        last_states[slot] = _trajectory_state(row)
                    else:
                        future_vehicle_terminal_hold_count += 1
                    x, y, speed, acceleration = last_states[slot]
                    initial_x, initial_y = initial_positions[slot]
                    trajectory[output_index, horizon_index, slot, :4] = (
                        (x - initial_x) / position_scale_meters,
                        (y - initial_y) / position_scale_meters,
                        speed / speed_scale_mps,
                        acceleration / acceleration_scale_mps2,
                    )
                    if row is not None:
                        trajectory_mask[output_index, horizon_index, slot] = 1.0
                        positions[slot] = (x, y)
                distances = [
                    float(
                        np.hypot(
                            positions[left][0] - positions[right][0],
                            positions[left][1] - positions[right][1],
                        )
                    )
                    for left in positions
                    for right in positions
                    if left < right and conflict_pair_mask[output_index, left, right]
                ]
                if distances:
                    minimum = min(distances)
                    minimum_conflict_distance_m[output_index, horizon_index] = minimum
                    conflict_overlap_by_horizon[output_index, horizon_index] = int(
                        minimum <= collision_distance_m
                    )

    if current_position_mismatch_count:
        raise ValueError(
            "Joint Diffusion source conditions do not match stable SUMO slots."
        )
    if set(np.unique(seeds)) != {7, 13, 21, 42} or np.any(seeds == 100):
        raise RuntimeError("Joint Diffusion seed split is invalid.")
    if agent_condition.shape != (
        count,
        maximum_agents,
        agent_condition_dimension,
    ):
        raise ValueError("Joint Diffusion per-agent condition shape is invalid.")
    if plan_embedding.shape != (count, plan_dimension):
        raise ValueError("Joint Diffusion plan condition shape is invalid.")
    if np.any(trajectory_mask > agent_mask[:, None, :]):
        raise ValueError("Joint Diffusion temporal mask activates a padded slot.")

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
        "agent_id": slot_ids,
        "conflict_pair_mask": conflict_pair_mask,
        "conflict_overlap_by_horizon": conflict_overlap_by_horizon,
        "minimum_conflict_distance_m": minimum_conflict_distance_m,
        "sumo_collision_label": np.zeros(count, np.uint8),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, value in arrays.items():
        np.save(output_dir / f"{name}.npy", value, allow_pickle=False)
    content_files = [f"{name}.npy" for name in sorted(arrays)]
    manifest = {
        "schema_version": JOINT_DIFFUSION_DATASET_SCHEMA,
        "sample_count": count,
        "source_transition_count": int(len(replay["reward"])),
        "dropped_total_count": int(len(replay["reward"]) - count),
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
            "trajectory_dimensions": trajectory_dimensions,
            "condition_dimension": int(rssm_latent.shape[-1] + plan_dimension),
            "agent_condition_dimension": agent_condition_dimension,
            "trajectory_position_semantics": "relative_to_current_agent_state",
        },
        "control_plan_condition_schema": (
            "joint_plan_v1_128d_plus_stable_agent_plan_v1_27d"
        ),
        "label_semantics": (
            "same_episode_sumo_executed_joint_plan_future_multi_agent_trajectory"
        ),
        "approved_for_candidate_phase_risk_training": False,
        "approved_for_reservation_plan_risk_training": False,
        "approved_for_joint_plan_trajectory_training": True,
        "risk_calibration_requires_counterfactual_branches": True,
        "trajectory_mask_is_temporal": True,
        "trajectory_mask_semantics": (
            "source_slots_only_while_present_in_future_sumo_frame;_"
            "departed_terminal_hold_values_are_padding_and_masked_from_loss"
        ),
        "agent_condition_semantics": (
            "stable_icv_then_hdv_slots_state19_plus_joint_plan_features8"
        ),
        "replay_sha256": replay_manifest["replay_sha256"],
        "latent_sha256": latent_manifest["latent_sha256"],
        "world_model_checkpoint_sha256": latent_manifest[
            "world_model_checkpoint_sha256"
        ],
        "causal_source_latent": True,
        "posterior_action_semantics": JOINT_POSTERIOR_ACTION_SEMANTICS,
        "current_joint_action_in_source_latent_count": 0,
        "action_semantics": JOINT_ACTION_SEMANTICS,
        "stable_slot_identity_checked": True,
        "current_position_mismatch_count": current_position_mismatch_count,
        "future_timestamp_missing_count": future_timestamp_missing_count,
        "future_vehicle_terminal_hold_count": future_vehicle_terminal_hold_count,
        "normalization": {
            "inferred_junction_center_meters": (
                inferred_junction_center.tolist()
                if inferred_junction_center is not None
                else None
            ),
            "position_scale_meters": position_scale_meters,
            "speed_scale_mps": speed_scale_mps,
            "acceleration_scale_mps2": acceleration_scale_mps2,
        },
        "collision_labels": {
            "center_distance_threshold_m": collision_distance_m,
            "conflict_overlap_positive_count": int(
                conflict_overlap_by_horizon.any(axis=1).sum()
            ),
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
    acceptance: Mapping[str, Any],
    replay: Mapping[str, Any],
    latent: Mapping[str, Any],
) -> None:
    checks = {
        "teacher_accepted": bool(acceptance.get("all_teacher_gates_passed")),
        "world_model_training_eligible": bool(
            acceptance.get("eligible_for_world_model_training")
        ),
        "joint_replay_schema": replay.get("schema_version") == JOINT_REPLAY_SCHEMA,
        "joint_latent_schema": latent.get("schema_version")
        == "roadside_joint_source_posterior_latent_v1",
        "replay_hash": replay.get("replay_sha256") == latent.get("replay_sha256"),
        "causal_action": replay.get("posterior_action_semantics")
        == JOINT_POSTERIOR_ACTION_SEMANTICS
        and latent.get("posterior_action_semantics")
        == JOINT_POSTERIOR_ACTION_SEMANTICS,
        "action_semantics": replay.get("action_semantics")
        == JOINT_ACTION_SEMANTICS
        and latent.get("action_semantics") == JOINT_ACTION_SEMANTICS,
        "stable_slots": bool(replay.get("contains_stable_vehicle_ids"))
        and bool(latent.get("contains_stable_vehicle_ids")),
        "joint_plan": bool(replay.get("contains_joint_plan_embedding"))
        and bool(replay.get("contains_agent_plan_conditions")),
        "seed100_absent": int(replay.get("seed100_access_count", -1)) == 0
        and int(latent.get("seed100_access_count", -1)) == 0,
        "no_current_action_leakage": int(
            replay.get("current_action_in_source_latent_count", -1)
        )
        == 0
        and int(latent.get("current_action_in_source_latent_count", -1)) == 0,
    }
    if not all(checks.values()):
        raise ValueError(f"Joint Diffusion artifact contract failed: {checks}")


def _validate_alignment(
    replay: Mapping[str, np.ndarray], latent: Mapping[str, np.ndarray]
) -> None:
    equal_fields = (
        "seed",
        "episode_id",
        "scenario_id",
        "joint_action",
        "joint_action_mask",
        "source_icv_slot_ids",
        "source_hdv_slot_ids",
    )
    if len(latent["latent"]) != len(replay["reward"]):
        raise ValueError("Joint Diffusion latent and replay row counts differ.")
    for key in equal_fields:
        if key not in latent or not np.array_equal(latent[key], replay[key]):
            raise ValueError(f"Joint Diffusion latent alignment differs for {key}.")
    if not np.allclose(
        latent["simulation_time"], replay["simulation_time"], atol=1.0e-6
    ):
        raise ValueError("Joint Diffusion latent times do not align with replay.")
    if "source_row_index" in latent and not np.array_equal(
        latent["source_row_index"], np.arange(len(replay["reward"]))
    ):
        raise ValueError("Joint Diffusion latent source indices are invalid.")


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


def _resolve_payload(
    manifest: Mapping[str, Any], key: str, parent: Path, default_name: str
) -> Path:
    candidates: list[Path] = []
    if manifest.get(key):
        path = Path(str(manifest[key]))
        candidates.extend((path, Path.cwd() / path, parent / path.name))
    candidates.append(parent / default_name)
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(f"Could not resolve {key}: {candidates}")


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _directory_hash(directory: Path, names: list[str]) -> str:
    digest = hashlib.sha256()
    for name in names:
        digest.update(name.encode("utf-8"))
        with (directory / name).open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()
