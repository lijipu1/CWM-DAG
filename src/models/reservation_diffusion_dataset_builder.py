from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from src.agents.roadside.replay_builder import MOVEMENT_ORDER
from src.control.spatiotemporal_reservation import (
    ReservationPlan,
    ReservationPlanCandidate,
    ReservationWindow,
)
from src.models.diffusion_dataset_builder import (
    _junction_center,
    encode_reservation_plan_embedding,
)
from src.models.diffusion_dataset import RESERVATION_RELATIVE_TRAJECTORY_SCHEMA
from src.models.conflict_pairs import is_coordination_conflict


DATASET_SCHEMA = RESERVATION_RELATIVE_TRAJECTORY_SCHEMA


def build_reservation_diffusion_dataset(
    *,
    corpus_root: Path,
    phase_replay_v2_dir: Path,
    latent_dir: Path,
    conflict_matrix_path: Path,
    network_path: Path,
    output_dir: Path,
    horizon: int = 25,
    maximum_agents: int = 32,
    trajectory_dimensions: int = 4,
    plan_embedding_dimension: int = 64,
    trajectory_step_seconds: float = 0.2,
    collision_distance_m: float = 5.0,
) -> dict[str, Any]:
    if min(horizon, maximum_agents, trajectory_dimensions) <= 0:
        raise ValueError("Reservation Diffusion dimensions must be positive.")
    if trajectory_dimensions < 4 or trajectory_step_seconds <= 0.0:
        raise ValueError("Reservation trajectory schema is invalid.")
    corpus_audit_path = Path(corpus_root) / "corpus_training_audit.json"
    corpus_audit = _read_json(corpus_audit_path)
    if not corpus_audit.get("approved_for_reservation_diffusion_training"):
        raise RuntimeError("Reservation corpus is not approved for Diffusion training.")
    replay_manifest = _read_json(Path(phase_replay_v2_dir) / "manifest.json")
    latent_manifest = _read_json(Path(latent_dir) / "manifest.json")
    if replay_manifest.get("schema_version") != "roadside_replay_v2":
        raise ValueError("Reservation Diffusion requires phase Replay V2.")
    if (
        latent_manifest.get("schema_version")
        != "roadside_source_posterior_latent_v2"
        or latent_manifest.get("replay_sha256") != replay_manifest.get("replay_sha256")
        or latent_manifest.get("posterior_action_semantics")
        != "previous_phase_action_t_minus_1"
    ):
        raise ValueError("Reservation Diffusion latent contract is not causal.")
    if int(replay_manifest.get("seed100_access_count", -1)) != 0 or int(
        latent_manifest.get("seed100_access_count", -1)
    ) != 0:
        raise RuntimeError("seed100 entered Reservation Diffusion construction.")
    replay_path = _resolve_payload(
        replay_manifest,
        "replay_path",
        Path(phase_replay_v2_dir),
        "roadside_replay_v2.npz",
    )
    latent_path = _resolve_payload(
        latent_manifest,
        "latent_path",
        Path(latent_dir),
        "roadside_source_posterior_latent_v2.npz",
    )
    with np.load(replay_path, allow_pickle=False) as archive:
        replay = {key: np.asarray(archive[key]) for key in archive.files}
    with np.load(latent_path, allow_pickle=False) as archive:
        latents = np.asarray(archive["latent"], np.float32)
        latent_scenario = np.asarray(archive["scenario_id"]).astype(str)
        latent_time = np.asarray(archive["simulation_time"], np.float32)
        latent_seed = np.asarray(archive["seed"], np.int32)
    if not (
        np.array_equal(latent_scenario, replay["scenario_id"].astype(str))
        and np.allclose(latent_time, replay["simulation_time"], atol=1.0e-6)
        and np.array_equal(latent_seed, replay["seed"])
    ):
        raise ValueError("Reservation Diffusion latent rows do not align with replay.")

    descriptors: list[tuple[int, str, dict[str, str]]] = []
    decisions_by_scenario: dict[str, dict[int, dict[str, str]]] = {}
    for replay_index in range(len(replay["reward"])):
        scenario = str(replay["scenario_id"][replay_index])
        decisions = decisions_by_scenario.get(scenario)
        if decisions is None:
            path = Path(corpus_root) / scenario / "phase_decisions.csv"
            decisions = {
                _time_key(row["simulation_time"]): row for row in _read_csv(path)
            }
            decisions_by_scenario[scenario] = decisions
        decision = decisions.get(_time_key(replay["simulation_time"][replay_index]))
        if decision is None:
            raise ValueError(f"Missing phase decision for {scenario}.")
        selected_id = str(decision.get("selected_reservation_candidate_id", ""))
        if selected_id:
            descriptors.append((replay_index, scenario, decision))
    if not descriptors:
        raise RuntimeError("No reservation-conditioned Diffusion samples were found.")

    count = len(descriptors)
    trajectory = np.zeros(
        (count, horizon, maximum_agents, trajectory_dimensions), np.float32
    )
    trajectory_mask = np.zeros((count, horizon, maximum_agents), np.float32)
    agent_mask = np.zeros((count, maximum_agents), np.float32)
    movement_index = np.full((count, maximum_agents), -1, np.int8)
    conflict_pair_mask = np.zeros(
        (count, maximum_agents, maximum_agents), np.uint8
    )
    conflict_overlap_by_horizon = np.zeros((count, horizon), np.uint8)
    minimum_conflict_distance_m = np.full((count, horizon), np.inf, np.float32)
    rssm = np.zeros((count, latents.shape[-1]), np.float32)
    embedding = np.zeros((count, plan_embedding_dimension), np.float32)
    agent_condition_dimension = 23
    agent_condition = np.zeros(
        (count, maximum_agents, agent_condition_dimension), np.float32
    )
    seeds = np.zeros(count, np.int32)
    episode_ids = np.zeros(count, np.int32)
    simulation_times = np.zeros(count, np.float32)
    scenario_ids = np.empty(count, dtype="U96")
    candidate_ids = np.empty(count, dtype="U40")
    center = _junction_center(network_path, "82")
    conflict = _read_json(conflict_matrix_path).get("matrix", {})
    movement_lookup = {movement: index for index, movement in enumerate(MOVEMENT_ORDER)}
    descriptor_by_scenario: dict[str, list[tuple[int, int, dict[str, str]]]] = {}
    for output_index, (replay_index, scenario, decision) in enumerate(descriptors):
        descriptor_by_scenario.setdefault(scenario, []).append(
            (output_index, replay_index, decision)
        )
    for scenario, scenario_descriptors in descriptor_by_scenario.items():
        trajectory_rows = _trajectory_by_time(
            Path(corpus_root) / scenario / "vehicle_trajectory.csv"
        )
        for output_index, replay_index, decision in scenario_descriptors:
            now = float(replay["simulation_time"][replay_index])
            current = trajectory_rows.get(_time_key(now), [])
            visible = [row for row in current if _inside_control_zone(row)]
            selected_ids = sorted(row["vehicle_id"] for row in visible)[:maximum_agents]
            current_by_id = {row["vehicle_id"]: row for row in visible}
            if not selected_ids:
                raise RuntimeError(f"Reservation sample has no visible agents: {scenario} {now}")
            plan_candidate = _candidate_from_decision(decision, now)
            reservation_by_vehicle = {
                item.vehicle_id: item
                for item in plan_candidate.plan.reservations
            }
            rssm[output_index] = latents[replay_index]
            embedding[output_index] = encode_reservation_plan_embedding(
                plan_candidate,
                simulation_time=now,
                dimension=plan_embedding_dimension,
            )
            agent_mask[output_index, : len(selected_ids)] = 1.0
            movements = [current_by_id[vehicle_id]["movement_id"] for vehicle_id in selected_ids]
            current_position = {
                agent_index: (
                    float(current_by_id[vehicle_id]["x"]),
                    float(current_by_id[vehicle_id]["y"]),
                )
                for agent_index, vehicle_id in enumerate(selected_ids)
            }
            last_state = {
                agent_index: (
                    float(current_by_id[vehicle_id]["x"]),
                    float(current_by_id[vehicle_id]["y"]),
                    float(current_by_id[vehicle_id]["speed"]),
                    float(current_by_id[vehicle_id]["acceleration"]),
                )
                for agent_index, vehicle_id in enumerate(selected_ids)
            }
            for agent_index, vehicle_id in enumerate(selected_ids):
                row = current_by_id[vehicle_id]
                agent_condition[output_index, agent_index, :4] = (
                    (float(row["x"]) - center[0]) / 100.0,
                    (float(row["y"]) - center[1]) / 100.0,
                    float(row["speed"]) / 20.0,
                    float(row["acceleration"]) / 10.0,
                )
                movement_slot = movement_lookup[str(row["movement_id"])]
                agent_condition[output_index, agent_index, 4 + movement_slot] = 1.0
                agent_condition[output_index, agent_index, 16] = float(
                    str(row.get("vehicle_type", "")) == "ICV"
                )
                agent_condition[output_index, agent_index, 17] = float(
                    str(row.get("inside_target_junction", "")).lower() == "true"
                )
                raw_distance = str(row.get("distance_to_stop_line", ""))
                if raw_distance:
                    agent_condition[output_index, agent_index, 18] = float(
                        np.clip(float(raw_distance) / 50.0, -1.0, 1.0)
                    )
                reservation = reservation_by_vehicle.get(vehicle_id)
                if reservation is not None:
                    agent_condition[output_index, agent_index, 19:23] = (
                        1.0,
                        np.clip(
                            (reservation.entry_time - now) / 12.0, 0.0, 1.0
                        ),
                        np.clip(
                            (reservation.exit_time - now) / 20.0, 0.0, 1.0
                        ),
                        np.clip(
                            reservation.delay_seconds / 12.0, 0.0, 1.0
                        ),
                    )
            movement_index[output_index, : len(selected_ids)] = [
                movement_lookup[movement] for movement in movements
            ]
            for left in range(len(selected_ids)):
                for right in range(left + 1, len(selected_ids)):
                    if is_coordination_conflict(
                        conflict, movements[left], movements[right]
                    ):
                        conflict_pair_mask[output_index, left, right] = 1
                        conflict_pair_mask[output_index, right, left] = 1
            for horizon_index in range(horizon):
                future_time = now + (horizon_index + 1) * trajectory_step_seconds
                future = {
                    row["vehicle_id"]: row
                    for row in trajectory_rows.get(_time_key(future_time), [])
                }
                positions: dict[int, tuple[float, float]] = {}
                for agent_index, vehicle_id in enumerate(selected_ids):
                    row = future.get(vehicle_id)
                    if row is not None:
                        last_state[agent_index] = (
                            float(row["x"]),
                            float(row["y"]),
                            float(row["speed"]),
                            float(row["acceleration"]),
                        )
                    x, y, speed, acceleration = last_state[agent_index]
                    current_x, current_y = current_position[agent_index]
                    trajectory[output_index, horizon_index, agent_index, :4] = (
                        (x - current_x) / 100.0,
                        (y - current_y) / 100.0,
                        speed / 20.0,
                        acceleration / 10.0,
                    )
                    trajectory_mask[output_index, horizon_index, agent_index] = 1.0
                    if row is not None:
                        positions[agent_index] = (x, y)
                distances = [
                    float(
                        np.hypot(
                            positions[left][0] - positions[right][0],
                            positions[left][1] - positions[right][1],
                        )
                    )
                    for left in positions
                    for right in positions
                    if left < right
                    and conflict_pair_mask[output_index, left, right]
                ]
                if distances:
                    minimum_conflict_distance_m[
                        output_index, horizon_index
                    ] = min(distances)
                    conflict_overlap_by_horizon[
                        output_index, horizon_index
                    ] = int(min(distances) <= collision_distance_m)
            seeds[output_index] = int(replay["seed"][replay_index])
            episode_ids[output_index] = int(replay["episode_id"][replay_index])
            simulation_times[output_index] = now
            scenario_ids[output_index] = scenario
            candidate_ids[output_index] = plan_candidate.candidate_id
    if np.any(seeds == 100) or not np.any(np.isin(seeds, (7, 13, 21))) or not np.any(
        seeds == 42
    ):
        raise RuntimeError("Reservation Diffusion seed split is invalid.")
    arrays = {
        "trajectory": trajectory,
        "rssm_latent": rssm,
        "phase_embedding": embedding,
        "agent_mask": agent_mask,
        "agent_condition": agent_condition,
        "trajectory_mask": trajectory_mask,
        "seed": seeds,
        "episode_id": episode_ids,
        "simulation_time": simulation_times,
        "scenario_id": scenario_ids,
        "candidate_id": candidate_ids,
        "movement_index": movement_index,
        "conflict_pair_mask": conflict_pair_mask,
        "conflict_overlap_by_horizon": conflict_overlap_by_horizon,
        "minimum_conflict_distance_m": minimum_conflict_distance_m,
        "sumo_collision_label": np.zeros(count, np.uint8),
    }
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, value in arrays.items():
        np.save(output_dir / f"{name}.npy", value, allow_pickle=False)
    content_files = [f"{name}.npy" for name in sorted(arrays)]
    manifest = {
        "schema_version": DATASET_SCHEMA,
        "sample_count": count,
        "train_sample_count": int(np.isin(seeds, (7, 13, 21)).sum()),
        "validation_sample_count": int((seeds == 42).sum()),
        "train_seeds": [7, 13, 21],
        "validation_seed": 42,
        "seed100_access_count": 0,
        "config": {
            "horizon": horizon,
            "maximum_agents": maximum_agents,
            "trajectory_dimensions": trajectory_dimensions,
            "condition_dimension": int(rssm.shape[-1] + embedding.shape[-1]),
            "agent_condition_dimension": agent_condition_dimension,
            "trajectory_position_semantics": "relative_to_current_agent_state",
        },
        "control_plan_condition_schema": (
            "reservation_plan_v2_64d_plus_agent_assigned_window_v3_23d"
        ),
        "label_semantics": (
            "sumo_executed_reservation_plan_future_trajectory_with_cross_"
            "movement_coordination_conflict_pairs"
        ),
        "approved_for_candidate_phase_risk_training": False,
        "approved_for_reservation_plan_risk_training": True,
        "trajectory_mask_is_temporal": True,
        "trajectory_mask_semantics": "full_horizon_with_departed_agent_terminal_hold",
        "agent_condition_semantics": (
            "slot_aligned_state19_plus_reserved_entry_exit_delay4"
        ),
        "replay_sha256": replay_manifest["replay_sha256"],
        "latent_sha256": latent_manifest["latent_sha256"],
        "world_model_checkpoint_sha256": latent_manifest[
            "world_model_checkpoint_sha256"
        ],
        "world_model_training_replay_sha256": latent_manifest.get(
            "world_model_training_replay_sha256"
        ),
        "world_model_compatible_replay_transfer": bool(
            latent_manifest.get("compatible_replay_transfer", False)
        ),
        "causal_source_latent": True,
        "posterior_action_semantics": "previous_phase_action_t_minus_1",
        "current_reservation_action_in_source_latent_count": 0,
        "normalization": {
            "junction_center": list(center),
            "position_scale_meters": 100.0,
            "speed_scale_mps": 20.0,
            "acceleration_scale_mps2": 10.0,
        },
        "collision_labels": {
            "pair_source": str(conflict_matrix_path),
            "movement_order": list(MOVEMENT_ORDER),
            "center_distance_threshold_m": collision_distance_m,
            "same_movement_pairs_excluded": True,
            "longitudinal_safety_owner": "sumo_car_following_plus_vehicle_ttc_gate",
            "conflict_overlap_positive_count": int(
                conflict_overlap_by_horizon.any(axis=1).sum()
            ),
            "sumo_collision_positive_count": 0,
            "minimum_distance_available_count": int(
                np.isfinite(minimum_conflict_distance_m).any(axis=1).sum()
            ),
        },
        "content_files": content_files,
        "corpus_training_audit_sha256": _sha256(corpus_audit_path),
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    return manifest


def _candidate_from_decision(
    decision: dict[str, str], simulation_time: float
) -> ReservationPlanCandidate:
    candidate_id = decision["selected_reservation_candidate_id"]
    feature_map = json.loads(decision["reservation_candidate_features"] or "{}")
    mask_map = json.loads(decision["reservation_candidate_mask"] or "{}")
    plan_map = json.loads(decision["reservation_candidate_plans"] or "{}")
    if not bool(mask_map.get(candidate_id)) or candidate_id not in plan_map:
        raise ValueError("Selected reservation candidate lacks a feasible plan payload.")
    windows = tuple(
        ReservationWindow(
            vehicle_id=str(item["vehicle_id"]),
            movement_id=str(item["movement_id"]),
            entry_time=float(item["entry_time"]),
            exit_time=float(item["exit_time"]),
            natural_entry_time=float(item["natural_entry_time"]),
            lane_id=str(item.get("lane_id", "")),
        )
        for item in plan_map[candidate_id]
    )
    feature = tuple(float(value) for value in feature_map[candidate_id])
    ordering = candidate_id.removeprefix("reservation_")
    return ReservationPlanCandidate(
        candidate_id=candidate_id,
        ordering=ordering,  # type: ignore[arg-type]
        planning_time=float(simulation_time),
        plan=ReservationPlan(
            reservations=windows,
            rejected_vehicle_ids=(),
            maximum_delay_seconds=max(
                (item.delay_seconds for item in windows), default=0.0
            ),
            safe_conflicting_pair_count=0,
        ),
        feature_vector=feature,
        feasible=True,
    )


def _trajectory_by_time(path: Path) -> dict[int, list[dict[str, str]]]:
    result: dict[int, list[dict[str, str]]] = {}
    for row in _read_csv(path):
        result.setdefault(_time_key(row["simulation_time"]), []).append(row)
    return result


def _inside_control_zone(row: dict[str, str]) -> bool:
    if str(row.get("inside_target_junction", "")).lower() == "true":
        return True
    distance = row.get("distance_to_stop_line", "")
    return bool(distance) and 0.0 <= float(distance) <= 50.0


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _read_csv(path: Path) -> list[dict[str, str]]:
    with Path(path).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _time_key(value: str | float | np.floating[Any]) -> int:
    return int(round(float(value) * 1000.0))


def _resolve_payload(
    manifest: dict[str, Any], key: str, parent: Path, default_name: str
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


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(Path(path).read_bytes())
    return digest.hexdigest()
