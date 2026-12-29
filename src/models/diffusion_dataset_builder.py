from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence
import xml.etree.ElementTree as ET

import numpy as np

from src.agents.roadside.latent_export import LATENT_SCHEMA
from src.agents.roadside.replay_builder import MOVEMENT_ORDER
from src.control.spatiotemporal_reservation import ReservationPlanCandidate
from src.models.diffusion_jax import JAXDiffusionConfig


DATASET_SCHEMA = "roadside_diffusion_dataset_v1"


def build_roadside_diffusion_dataset(
    *,
    replay_path: Path,
    replay_manifest_path: Path,
    latent_path: Path,
    latent_manifest_path: Path,
    scenarios_dir: Path,
    phase_library_path: Path,
    network_path: Path,
    output_dir: Path,
    config: JAXDiffusionConfig,
    trajectory_step_seconds: float = 0.2,
    position_scale_meters: float = 100.0,
    speed_scale_mps: float = 20.0,
    acceleration_scale_mps2: float = 10.0,
    maximum_samples: int | None = None,
) -> dict[str, Any]:
    """Build an offline Diffusion dataset without opening SUMO or seed100 logs."""

    if trajectory_step_seconds <= 0.0:
        raise ValueError("trajectory_step_seconds must be positive.")
    replay_manifest = json.loads(Path(replay_manifest_path).read_text(encoding="utf-8"))
    latent_manifest = json.loads(Path(latent_manifest_path).read_text(encoding="utf-8"))
    if latent_manifest.get("schema_version") != LATENT_SCHEMA:
        raise ValueError("Roadside posterior latent schema is incompatible.")
    if latent_manifest.get("replay_sha256") != replay_manifest.get("replay_sha256"):
        raise ValueError("Roadside latent export and Replay V1 hashes do not match.")
    if latent_manifest.get("seed100_access_count") != 0:
        raise RuntimeError("Latent source accessed seed100.")
    with np.load(replay_path, allow_pickle=False) as archive:
        replay = {key: np.asarray(archive[key]) for key in archive.files}
    with np.load(latent_path, allow_pickle=False) as archive:
        latent = np.asarray(archive["latent"], dtype=np.float32)
        latent_episode = np.asarray(archive["episode_id"], dtype=np.int32)
        latent_time = np.asarray(archive["simulation_time"], dtype=np.float32)
        latent_seed = np.asarray(archive["seed"], dtype=np.int32)
    _validate_alignment(replay, latent, latent_episode, latent_time, latent_seed, config)
    if np.any(replay["seed"] == 100):
        raise RuntimeError("seed100 entered Diffusion dataset construction.")

    phase_library = json.loads(Path(phase_library_path).read_text(encoding="utf-8"))["phases"]
    phase_ids = tuple(replay_manifest["phase_ids"])
    phase_by_id = {item["phase_id"]: item for item in phase_library}
    if set(phase_ids) != set(phase_by_id):
        raise ValueError("Replay and phase-library IDs do not match.")
    junction_center = _junction_center(network_path, "82")
    scenario_by_episode = {int(item["episode_id"]): item for item in replay_manifest["scenarios"]}

    eligible_count = 0
    for episode_id in sorted(scenario_by_episode):
        scenario = scenario_by_episode[episode_id]
        if int(scenario["seed"]) == 100:
            continue
        decision_indices = np.flatnonzero(replay["episode_id"] == episode_id)
        trajectory_rows = _read_trajectory(
            Path(scenarios_dir) / scenario["scenario"] / "vehicle_trajectory.csv",
            trajectory_step_seconds,
        )
        eligible_count += sum(
            bool(
                _eligible_current_ids(
                    trajectory_rows,
                    float(replay["simulation_time"][index]),
                    step_seconds=trajectory_step_seconds,
                    horizon=config.horizon,
                )
            )
            for index in decision_indices
        )
    sample_count = eligible_count if maximum_samples is None else min(eligible_count, maximum_samples)
    if sample_count <= 0:
        raise RuntimeError("No eligible Roadside Diffusion samples were found.")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    arrays = {
        "trajectory": np.lib.format.open_memmap(
            output_dir / "trajectory.npy", mode="w+", dtype=np.float32,
            shape=(sample_count, config.horizon, config.maximum_agents, config.trajectory_dimensions),
        ),
        "rssm_latent": np.lib.format.open_memmap(
            output_dir / "rssm_latent.npy", mode="w+", dtype=np.float32,
            shape=(sample_count, latent.shape[-1]),
        ),
        "phase_embedding": np.lib.format.open_memmap(
            output_dir / "phase_embedding.npy", mode="w+", dtype=np.float32,
            shape=(sample_count, config.condition_dimension - latent.shape[-1]),
        ),
        "agent_mask": np.lib.format.open_memmap(
            output_dir / "agent_mask.npy", mode="w+", dtype=np.float32,
            shape=(sample_count, config.maximum_agents),
        ),
        "trajectory_mask": np.lib.format.open_memmap(
            output_dir / "trajectory_mask.npy", mode="w+", dtype=np.float32,
            shape=(sample_count, config.horizon, config.maximum_agents),
        ),
        "seed": np.lib.format.open_memmap(
            output_dir / "seed.npy", mode="w+", dtype=np.int32, shape=(sample_count,)
        ),
    }
    metadata = {
        "episode_id": np.lib.format.open_memmap(
            output_dir / "episode_id.npy", mode="w+", dtype=np.int32, shape=(sample_count,)
        ),
        "simulation_time": np.lib.format.open_memmap(
            output_dir / "simulation_time.npy", mode="w+", dtype=np.float32, shape=(sample_count,)
        ),
        "phase_index": np.lib.format.open_memmap(
            output_dir / "phase_index.npy", mode="w+", dtype=np.int16, shape=(sample_count,)
        ),
    }
    arrays["trajectory"][:] = 0.0
    arrays["agent_mask"][:] = 0.0
    arrays["trajectory_mask"][:] = 0.0
    write_index = 0
    for episode_id in sorted(scenario_by_episode):
        if write_index >= sample_count:
            break
        scenario = scenario_by_episode[episode_id]
        seed = int(scenario["seed"])
        if seed == 100:
            continue
        trajectory_rows = _read_trajectory(
            Path(scenarios_dir) / scenario["scenario"] / "vehicle_trajectory.csv",
            trajectory_step_seconds,
        )
        decision_indices = np.flatnonzero(replay["episode_id"] == episode_id)
        for replay_index in decision_indices:
            if write_index >= sample_count:
                break
            simulation_time = float(replay["simulation_time"][replay_index])
            current_rows = trajectory_rows.get(_time_key(simulation_time, trajectory_step_seconds), {})
            if not current_rows:
                continue
            eligible_ids = _eligible_current_ids(
                trajectory_rows,
                simulation_time,
                step_seconds=trajectory_step_seconds,
                horizon=config.horizon,
            )
            selected_ids = sorted(
                eligible_ids,
                key=lambda vehicle_id: _distance_to_center(current_rows[vehicle_id], junction_center),
            )[: config.maximum_agents]
            if not selected_ids:
                continue
            phase_index = int(np.argmax(replay["phase_action"][replay_index]))
            phase_id = phase_ids[phase_index]
            arrays["rssm_latent"][write_index] = latent[replay_index]
            arrays["phase_embedding"][write_index] = encode_phase_embedding(
                phase_id,
                phase_by_id[phase_id],
                phase_index=phase_index,
                phase_count=len(phase_ids),
                dimension=arrays["phase_embedding"].shape[-1],
            )
            arrays["agent_mask"][write_index, : len(selected_ids)] = 1.0
            for horizon_index in range(config.horizon):
                target_time = simulation_time + (horizon_index + 1) * trajectory_step_seconds
                future_rows = trajectory_rows.get(_time_key(target_time, trajectory_step_seconds), {})
                for agent_index, vehicle_id in enumerate(selected_ids):
                    row = future_rows.get(vehicle_id)
                    if row is None:
                        continue
                    values = (
                        (float(row["x"]) - junction_center[0]) / position_scale_meters,
                        (float(row["y"]) - junction_center[1]) / position_scale_meters,
                        float(row["speed"]) / speed_scale_mps,
                        float(row["acceleration"]) / acceleration_scale_mps2,
                    )
                    arrays["trajectory"][write_index, horizon_index, agent_index, : len(values)] = values
                    arrays["trajectory_mask"][write_index, horizon_index, agent_index] = 1.0
            arrays["seed"][write_index] = seed
            metadata["episode_id"][write_index] = episode_id
            metadata["simulation_time"][write_index] = simulation_time
            metadata["phase_index"][write_index] = phase_index
            write_index += 1
    if write_index != sample_count:
        raise RuntimeError(f"Diffusion dataset wrote {write_index} samples, expected {sample_count}.")
    for value in (*arrays.values(), *metadata.values()):
        value.flush()
    if np.any(np.asarray(arrays["seed"]) == 100):
        raise RuntimeError("seed100 was written to Diffusion dataset.")
    if not np.any(np.isin(np.asarray(arrays["seed"]), (7, 13, 21))) or not np.any(np.asarray(arrays["seed"]) == 42):
        raise RuntimeError("Diffusion dataset requires train and seed42 validation samples.")

    manifest = {
        "schema_version": DATASET_SCHEMA,
        "sample_count": sample_count,
        "train_sample_count": int(np.isin(np.asarray(arrays["seed"]), (7, 13, 21)).sum()),
        "validation_sample_count": int((np.asarray(arrays["seed"]) == 42).sum()),
        "train_seeds": [7, 13, 21],
        "validation_seed": 42,
        "seed100_access_count": 0,
        "sumo_access_count": 0,
        "config": {
            "horizon": config.horizon,
            "maximum_agents": config.maximum_agents,
            "trajectory_dimensions": config.trajectory_dimensions,
            "condition_dimension": config.condition_dimension,
        },
        "normalization": {
            "junction_center": list(junction_center),
            "position_scale_meters": position_scale_meters,
            "speed_scale_mps": speed_scale_mps,
            "acceleration_scale_mps2": acceleration_scale_mps2,
            "trajectory_fields": ["local_x", "local_y", "speed", "acceleration"],
        },
        "phase_embedding": {
            "dimension": int(arrays["phase_embedding"].shape[-1]),
            "implementation": "movement_approach_turn_features_plus_phase_index_sinusoid_v1",
        },
        "replay_sha256": replay_manifest["replay_sha256"],
        "latent_sha256": latent_manifest["latent_sha256"],
        "world_model_checkpoint_sha256": latent_manifest["world_model_checkpoint_sha256"],
        "source_hashes": {
            "phase_library": _sha256(Path(phase_library_path)),
            "network": _sha256(Path(network_path)),
        },
        "trajectory_mask_is_temporal": True,
        "new_agents_after_condition_time_included": False,
        "label_semantics": "executed_behavior_phase_only",
        "approved_for_candidate_phase_risk_training": False,
        "candidate_phase_warning": "Unchosen M7.5 candidate phases have no factual trajectory label in formal logs.",
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    return manifest


def encode_phase_embedding(
    phase_id: str,
    phase: Mapping[str, Any],
    *,
    phase_index: int,
    phase_count: int,
    dimension: int,
) -> np.ndarray:
    if dimension < 24:
        raise ValueError("Phase embedding dimension must be at least 24.")
    embedding = np.zeros(dimension, dtype=np.float32)
    movements = tuple(str(value) for value in phase.get("movement_ids", ()))
    movement_index = {movement: index for index, movement in enumerate(MOVEMENT_ORDER)}
    for movement in movements:
        if movement not in movement_index:
            raise ValueError(f"Unknown movement in phase {phase_id}: {movement}")
        embedding[movement_index[movement]] = 1.0
        approach, turn = movement.split("_")
        embedding[12 + "ESWN".index(approach)] = 1.0
        embedding[16 + "LSR".index(turn)] = 1.0
    embedding[19] = float(phase_id == "phase_clearance")
    embedding[20] = len(movements) / max(len(MOVEMENT_ORDER), 1)
    normalized_index = phase_index / max(phase_count - 1, 1)
    position = 21
    frequency = 1.0
    while position + 1 < dimension:
        angle = 2.0 * math.pi * normalized_index * frequency
        embedding[position] = math.sin(angle)
        embedding[position + 1] = math.cos(angle)
        position += 2
        frequency *= 2.0
    if position < dimension:
        embedding[position] = normalized_index
    return embedding


def encode_reservation_plan_embedding(
    candidate: ReservationPlanCandidate,
    *,
    simulation_time: float,
    dimension: int,
    planning_horizon_seconds: float = 4.5,
) -> np.ndarray:
    """Encode vehicle-level entry windows into the existing 64-D condition width."""

    if dimension < 64:
        raise ValueError("Reservation plan embedding dimension must be at least 64.")
    if planning_horizon_seconds <= 0.0:
        raise ValueError("Reservation planning horizon must be positive.")
    embedding = np.zeros(dimension, dtype=np.float32)
    movement_index = {movement: index for index, movement in enumerate(MOVEMENT_ORDER)}
    bucket_width = planning_horizon_seconds / 3.0
    earliest_by_movement: dict[str, float] = {}
    for reservation in candidate.plan.reservations:
        index = movement_index.get(reservation.movement_id)
        if index is None:
            raise ValueError(f"Unknown movement in reservation plan: {reservation.movement_id}")
        offset = max(0.0, float(reservation.entry_time) - float(simulation_time))
        bucket = min(2, int(offset / max(bucket_width, 1.0e-6)))
        embedding[index * 3 + bucket] = 1.0
        earliest_by_movement[reservation.movement_id] = min(
            earliest_by_movement.get(reservation.movement_id, float("inf")), offset
        )
    for movement, offset in earliest_by_movement.items():
        embedding[36 + movement_index[movement]] = min(
            offset / planning_horizon_seconds, 1.0
        )
    features = np.asarray(candidate.feature_vector, np.float32)
    if features.shape != (16,) or not np.isfinite(features).all():
        raise ValueError("Reservation candidate feature vector is invalid.")
    embedding[48:64] = features
    return embedding


def _validate_alignment(
    replay: Mapping[str, np.ndarray],
    latent: np.ndarray,
    latent_episode: np.ndarray,
    latent_time: np.ndarray,
    latent_seed: np.ndarray,
    config: JAXDiffusionConfig,
) -> None:
    count = len(replay["reward"])
    if latent.shape != (count, config.condition_dimension - 64):
        raise ValueError("Roadside posterior latent shape does not match Diffusion condition contract.")
    if not np.array_equal(latent_episode, replay["episode_id"]):
        raise ValueError("Latent and Replay episode IDs do not align.")
    if not np.allclose(latent_time, replay["simulation_time"], atol=1e-6):
        raise ValueError("Latent and Replay timestamps do not align.")
    if not np.array_equal(latent_seed, replay["seed"]):
        raise ValueError("Latent and Replay seeds do not align.")
    if not np.all(np.isfinite(latent)):
        raise ValueError("Roadside posterior latents contain NaN or Inf.")


def _read_trajectory(path: Path, step_seconds: float) -> dict[int, dict[str, dict[str, str]]]:
    result: dict[int, dict[str, dict[str, str]]] = {}
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            key = _time_key(float(row["simulation_time"]), step_seconds)
            result.setdefault(key, {})[row["vehicle_id"]] = row
    return result


def _eligible_current_ids(
    trajectory_rows: Mapping[int, Mapping[str, Mapping[str, str]]],
    simulation_time: float,
    *,
    step_seconds: float,
    horizon: int,
) -> set[str]:
    current = set(
        trajectory_rows.get(_time_key(simulation_time, step_seconds), {}).keys()
    )
    future: set[str] = set()
    for horizon_index in range(horizon):
        target_time = simulation_time + (horizon_index + 1) * step_seconds
        future.update(
            trajectory_rows.get(_time_key(target_time, step_seconds), {}).keys()
        )
    return current & future


def _junction_center(path: Path, junction_id: str) -> tuple[float, float]:
    for _event, element in ET.iterparse(path, events=("end",)):
        if element.tag == "junction" and element.attrib.get("id") == junction_id:
            return float(element.attrib["x"]), float(element.attrib["y"])
        element.clear()
    raise ValueError(f"Junction {junction_id} was not found in {path}.")


def _distance_to_center(row: Mapping[str, str], center: tuple[float, float]) -> float:
    return math.hypot(float(row["x"]) - center[0], float(row["y"]) - center[1])


def _time_key(value: float, step_seconds: float) -> int:
    return int(round(value / step_seconds))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
