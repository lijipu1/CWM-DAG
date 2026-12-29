from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from src.agents.roadside.replay_builder import MOVEMENT_ORDER
from src.agents.roadside.reservation_replay import (
    RESERVATION_ACTOR_REPLAY_SCHEMA,
    RESERVATION_CANDIDATE_IDS,
)
from src.control.spatiotemporal_reservation import (
    ReservationPlan,
    ReservationPlanCandidate,
    ReservationWindow,
)
from src.models.diffusion_dataset import RESERVATION_RELATIVE_TRAJECTORY_SCHEMA
from src.models.conflict_pairs import is_coordination_conflict
from src.models.diffusion_dataset_builder import (
    _junction_center,
    encode_reservation_plan_embedding,
)


def build_reservation_counterfactual_datasets(
    *,
    branch_dir: Path,
    phase_replay_v2_dir: Path,
    latent_dir: Path,
    conflict_matrix_path: Path,
    network_path: Path,
    diffusion_output_dir: Path,
    actor_output_dir: Path,
    horizon: int = 25,
    maximum_agents: int = 32,
    collision_distance_m: float = 5.0,
) -> dict[str, Any]:
    branch_dir = Path(branch_dir)
    branch_manifest = _read_json(branch_dir / "manifest.json")
    if not branch_manifest.get("approved_for_reservation_counterfactual_training"):
        raise RuntimeError("Reservation counterfactual branch audit is not approved.")
    if int(branch_manifest.get("seed100_access_count", -1)) != 0:
        raise RuntimeError("seed100 entered reservation counterfactual data.")
    rows = [
        json.loads(line)
        for line in (branch_dir / "reservation_counterfactual_branches.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    if not rows:
        raise RuntimeError("Reservation counterfactual branch data is empty.")
    replay_manifest = _read_json(Path(phase_replay_v2_dir) / "manifest.json")
    latent_manifest = _read_json(Path(latent_dir) / "manifest.json")
    if replay_manifest.get("schema_version") != "roadside_replay_v2":
        raise ValueError("Counterfactual datasets require causal phase Replay V2.")
    if (
        latent_manifest.get("schema_version")
        != "roadside_source_posterior_latent_v2"
        or latent_manifest.get("replay_sha256")
        != replay_manifest.get("replay_sha256")
        or latent_manifest.get("posterior_action_semantics")
        != "previous_phase_action_t_minus_1"
    ):
        raise ValueError("Counterfactual latent contract is not causal.")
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
        latent = np.asarray(archive["latent"], np.float32)
        latent_scenario = np.asarray(archive["scenario_id"]).astype(str)
        latent_time = np.asarray(archive["simulation_time"], np.float32)
        latent_seed = np.asarray(archive["seed"], np.int32)
    if not (
        np.array_equal(latent_scenario, replay["scenario_id"].astype(str))
        and np.allclose(latent_time, replay["simulation_time"], atol=1.0e-6)
        and np.array_equal(latent_seed, replay["seed"])
    ):
        raise ValueError("Counterfactual latent rows do not align with Replay V2.")
    replay_index = {
        (str(scenario), _time_key(time)): index
        for index, (scenario, time) in enumerate(
            zip(replay["scenario_id"], replay["simulation_time"], strict=True)
        )
    }
    source_row_count = len(rows)
    rows = [
        row
        for row in rows
        if (
            str(row["source_scenario_id"]),
            _time_key(row["simulation_time"]),
        )
        in replay_index
    ]
    dropped_without_causal_latent = source_row_count - len(rows)
    if not rows:
        raise ValueError("No counterfactual branch state has a causal latent row.")
    diffusion_manifest = _build_diffusion(
        rows=rows,
        replay=replay,
        latent=latent,
        replay_index=replay_index,
        conflict_matrix_path=conflict_matrix_path,
        network_path=network_path,
        output_dir=diffusion_output_dir,
        horizon=horizon,
        maximum_agents=maximum_agents,
        collision_distance_m=collision_distance_m,
        replay_manifest=replay_manifest,
        latent_manifest=latent_manifest,
        branch_manifest=branch_manifest,
        dropped_without_causal_latent=dropped_without_causal_latent,
    )
    actor_manifest = _build_actor(
        rows=rows,
        replay=replay,
        latent=latent,
        replay_index=replay_index,
        output_dir=actor_output_dir,
        replay_manifest=replay_manifest,
        latent_manifest=latent_manifest,
        branch_manifest=branch_manifest,
        dropped_without_causal_latent=dropped_without_causal_latent,
    )
    return {"diffusion": diffusion_manifest, "actor": actor_manifest}


def _build_diffusion(
    *,
    rows: list[dict[str, Any]],
    replay: Mapping[str, np.ndarray],
    latent: np.ndarray,
    replay_index: Mapping[tuple[str, int], int],
    conflict_matrix_path: Path,
    network_path: Path,
    output_dir: Path,
    horizon: int,
    maximum_agents: int,
    collision_distance_m: float,
    replay_manifest: Mapping[str, Any],
    latent_manifest: Mapping[str, Any],
    branch_manifest: Mapping[str, Any],
    dropped_without_causal_latent: int,
) -> dict[str, Any]:
    count = len(rows)
    trajectory = np.zeros((count, horizon, maximum_agents, 4), np.float32)
    trajectory_mask = np.zeros((count, horizon, maximum_agents), np.float32)
    agent_mask = np.zeros((count, maximum_agents), np.float32)
    agent_condition = np.zeros((count, maximum_agents, 23), np.float32)
    movement_index = np.full((count, maximum_agents), -1, np.int8)
    conflict_pair_mask = np.zeros((count, maximum_agents, maximum_agents), np.uint8)
    overlap = np.zeros((count, horizon), np.uint8)
    minimum_distance = np.full((count, horizon), np.inf, np.float32)
    rssm = np.zeros((count, latent.shape[-1]), np.float32)
    embedding = np.zeros((count, 64), np.float32)
    seeds = np.zeros(count, np.int32)
    episode_ids = np.zeros(count, np.int32)
    times = np.zeros(count, np.float32)
    scenario_ids = np.empty(count, dtype="U96")
    candidate_ids = np.empty(count, dtype="U40")
    sumo_collision = np.zeros(count, np.uint8)
    center = _junction_center(network_path, "82")
    conflict = _read_json(conflict_matrix_path).get("matrix", {})
    movement_lookup = {
        movement: index for index, movement in enumerate(MOVEMENT_ORDER)
    }
    for output_index, row in enumerate(rows):
        scenario = str(row["source_scenario_id"])
        now = float(row["simulation_time"])
        source_index = replay_index[(scenario, _time_key(now))]
        current_rows = sorted(
            row["initial_vehicles"], key=lambda item: str(item["vehicle_id"])
        )[:maximum_agents]
        if not current_rows:
            raise RuntimeError("Counterfactual Diffusion sample has no visible agents.")
        candidate = _candidate_from_branch(row)
        reservation_by_vehicle = {
            item.vehicle_id: item for item in candidate.plan.reservations
        }
        rssm[output_index] = latent[source_index]
        embedding[output_index] = encode_reservation_plan_embedding(
            candidate, simulation_time=now, dimension=64
        )
        agent_mask[output_index, : len(current_rows)] = 1.0
        current_by_id = {str(item["vehicle_id"]): item for item in current_rows}
        selected_ids = tuple(current_by_id)
        movements = [str(current_by_id[item]["movement_id"]) for item in selected_ids]
        current_position: dict[int, tuple[float, float]] = {}
        last_state: dict[int, tuple[float, float, float, float]] = {}
        for agent_index, vehicle_id in enumerate(selected_ids):
            current = current_by_id[vehicle_id]
            x, y = float(current["x"]), float(current["y"])
            speed, acceleration = float(current["speed"]), float(current["acceleration"])
            current_position[agent_index] = (x, y)
            last_state[agent_index] = (x, y, speed, acceleration)
            movement_slot = movement_lookup[str(current["movement_id"])]
            movement_index[output_index, agent_index] = movement_slot
            agent_condition[output_index, agent_index, :4] = (
                (x - center[0]) / 100.0,
                (y - center[1]) / 100.0,
                speed / 20.0,
                acceleration / 10.0,
            )
            agent_condition[output_index, agent_index, 4 + movement_slot] = 1.0
            agent_condition[output_index, agent_index, 16] = float(
                str(current.get("vehicle_type", "")) == "ICV"
            )
            agent_condition[output_index, agent_index, 17] = float(
                bool(current.get("inside_target_junction", False))
            )
            distance = current.get("distance_to_stop_line")
            if distance is not None:
                agent_condition[output_index, agent_index, 18] = float(
                    np.clip(float(distance) / 50.0, -1.0, 1.0)
                )
            reservation = reservation_by_vehicle.get(vehicle_id)
            if reservation is not None:
                agent_condition[output_index, agent_index, 19:23] = (
                    1.0,
                    np.clip((reservation.entry_time - now) / 12.0, 0.0, 1.0),
                    np.clip((reservation.exit_time - now) / 20.0, 0.0, 1.0),
                    np.clip(reservation.delay_seconds / 12.0, 0.0, 1.0),
                )
        for left in range(len(selected_ids)):
            for right in range(left + 1, len(selected_ids)):
                if is_coordination_conflict(
                    conflict, movements[left], movements[right]
                ):
                    conflict_pair_mask[output_index, left, right] = 1
                    conflict_pair_mask[output_index, right, left] = 1
        branch_trajectory = row["trajectory"]
        if len(branch_trajectory) != horizon:
            raise ValueError("Counterfactual trajectory horizon differs from dataset.")
        for horizon_index, step in enumerate(branch_trajectory):
            future = {
                str(item["vehicle_id"]): item for item in step["vehicles"]
            }
            positions: dict[int, tuple[float, float]] = {}
            for agent_index, vehicle_id in enumerate(selected_ids):
                future_row = future.get(vehicle_id)
                if future_row is not None:
                    last_state[agent_index] = (
                        float(future_row["x"]),
                        float(future_row["y"]),
                        float(future_row["speed"]),
                        float(future_row["acceleration"]),
                    )
                x, y, speed, acceleration = last_state[agent_index]
                current_x, current_y = current_position[agent_index]
                trajectory[output_index, horizon_index, agent_index] = (
                    (x - current_x) / 100.0,
                    (y - current_y) / 100.0,
                    speed / 20.0,
                    acceleration / 10.0,
                )
                trajectory_mask[output_index, horizon_index, agent_index] = 1.0
                if future_row is not None:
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
                if left < right and conflict_pair_mask[output_index, left, right]
            ]
            if distances:
                minimum_distance[output_index, horizon_index] = min(distances)
                overlap[output_index, horizon_index] = int(
                    min(distances) <= collision_distance_m
                )
        seeds[output_index] = int(replay["seed"][source_index])
        episode_ids[output_index] = int(replay["episode_id"][source_index])
        times[output_index] = now
        scenario_ids[output_index] = scenario
        candidate_ids[output_index] = str(row["candidate_id"])
        sumo_collision[output_index] = int(bool(row["collision_ids"]))
    arrays = {
        "trajectory": trajectory,
        "rssm_latent": rssm,
        "phase_embedding": embedding,
        "agent_mask": agent_mask,
        "agent_condition": agent_condition,
        "trajectory_mask": trajectory_mask,
        "seed": seeds,
        "episode_id": episode_ids,
        "simulation_time": times,
        "scenario_id": scenario_ids,
        "candidate_id": candidate_ids,
        "movement_index": movement_index,
        "conflict_pair_mask": conflict_pair_mask,
        "conflict_overlap_by_horizon": overlap,
        "minimum_conflict_distance_m": minimum_distance,
        "sumo_collision_label": sumo_collision,
    }
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, value in arrays.items():
        np.save(output_dir / f"{name}.npy", value, allow_pickle=False)
    content_files = [f"{name}.npy" for name in sorted(arrays)]
    manifest = {
        "schema_version": RESERVATION_RELATIVE_TRAJECTORY_SCHEMA,
        "sample_count": count,
        "train_sample_count": int(np.isin(seeds, (7, 13, 21)).sum()),
        "validation_sample_count": int((seeds == 42).sum()),
        "train_seeds": [7, 13, 21],
        "validation_seed": 42,
        "seed100_access_count": 0,
        "config": {
            "horizon": horizon,
            "maximum_agents": maximum_agents,
            "trajectory_dimensions": 4,
            "condition_dimension": int(latent.shape[-1] + 64),
            "agent_condition_dimension": 23,
            "trajectory_position_semantics": "relative_to_current_agent_state",
        },
        "control_plan_condition_schema": "reservation_plan_v2_64d_plus_agent_assigned_window_v3_23d",
        "label_semantics": (
            "same_state_sumo_counterfactual_reservation_plan_trajectory_"
            "cross_movement_coordination_conflicts"
        ),
        "approved_for_candidate_phase_risk_training": True,
        "approved_for_reservation_plan_risk_training": True,
        "trajectory_mask_is_temporal": True,
        "trajectory_mask_semantics": "full_horizon_with_departed_agent_terminal_hold",
        "agent_condition_semantics": "slot_aligned_state19_plus_reserved_entry_exit_delay4",
        "replay_sha256": replay_manifest["replay_sha256"],
        "latent_sha256": latent_manifest["latent_sha256"],
        "world_model_checkpoint_sha256": latent_manifest[
            "world_model_checkpoint_sha256"
        ],
        "world_model_training_replay_sha256": latent_manifest.get(
            "world_model_training_replay_sha256"
        ),
        "causal_source_latent": True,
        "posterior_action_semantics": "previous_phase_action_t_minus_1",
        "current_reservation_action_in_source_latent_count": 0,
        "counterfactual_branch_sha256": branch_manifest["data_sha256"],
        "source_branch_sample_count": int(branch_manifest["sample_count"]),
        "dropped_without_causal_latent_count": dropped_without_causal_latent,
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
            "conflict_overlap_positive_count": int(overlap.any(axis=1).sum()),
            "sumo_collision_positive_count": int(sumo_collision.sum()),
            "minimum_distance_available_count": int(
                np.isfinite(minimum_distance).any(axis=1).sum()
            ),
        },
        "content_files": content_files,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    return manifest


def _build_actor(
    *,
    rows: list[dict[str, Any]],
    replay: Mapping[str, np.ndarray],
    latent: np.ndarray,
    replay_index: Mapping[tuple[str, int], int],
    output_dir: Path,
    replay_manifest: Mapping[str, Any],
    latent_manifest: Mapping[str, Any],
    branch_manifest: Mapping[str, Any],
    dropped_without_causal_latent: int,
) -> dict[str, Any]:
    groups: dict[tuple[str, int, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[
            (
                str(row["source_scenario_id"]),
                _time_key(row["simulation_time"]),
                str(row["initial_state_sha256"]),
            )
        ].append(row)
    result: dict[str, list[Any]] = defaultdict(list)
    candidate_returns: list[np.ndarray] = []
    for (scenario, time_key, _state_hash), alternatives in sorted(groups.items()):
        unique = {str(row["candidate_id"]): row for row in alternatives}
        if len(unique) < 2:
            continue
        source_index = replay_index[(scenario, time_key)]
        features = np.zeros((len(RESERVATION_CANDIDATE_IDS), 16), np.float32)
        mask = np.zeros(len(RESERVATION_CANDIDATE_IDS), np.float32)
        returns = np.full(len(RESERVATION_CANDIDATE_IDS), -np.inf, np.float32)
        components_by_slot: dict[int, np.ndarray] = {}
        for candidate_id, row in unique.items():
            if candidate_id not in RESERVATION_CANDIDATE_IDS:
                raise ValueError(f"Unknown reservation candidate: {candidate_id}")
            slot = RESERVATION_CANDIDATE_IDS.index(candidate_id)
            feature_map = _json_mapping(row["candidate_features"])
            feature = np.asarray(feature_map[candidate_id], np.float32)
            if feature.shape != (16,) or not np.isfinite(feature).all():
                raise ValueError("Counterfactual reservation feature is invalid.")
            features[slot] = feature
            mask[slot] = 1.0
            returns[slot], components_by_slot[slot] = _branch_return(row)
        best_slot = max(
            np.flatnonzero(mask),
            key=lambda slot: (
                float(returns[slot]),
                -int(slot),
            ),
        )
        selected = np.zeros(len(RESERVATION_CANDIDATE_IDS), np.float32)
        selected[best_slot] = 1.0
        result["latent"].append(latent[source_index])
        result["candidate_features"].append(features)
        result["action_mask"].append(mask)
        result["selected_action"].append(selected)
        result["reward"].append(float(returns[best_slot]))
        result["reward_components"].append(components_by_slot[best_slot])
        result["plan_return"].append(float(returns[best_slot]))
        result["continuation"].append(1.0)
        result["seed"].append(int(replay["seed"][source_index]))
        result["episode_id"].append(int(replay["episode_id"][source_index]))
        result["scenario_id"].append(scenario)
        result["simulation_time"].append(
            float(replay["simulation_time"][source_index])
        )
        result["traffic_level"].append(int(replay["traffic_level"][source_index]))
        result["icv_penetration"].append(
            float(replay["icv_penetration"][source_index])
        )
        result["phase_action"].append(replay["phase_action"][source_index])
        candidate_returns.append(returns)
    if not result["reward"]:
        raise RuntimeError("No multi-candidate counterfactual Actor states were found.")
    arrays = {
        "latent": np.asarray(result["latent"], np.float32),
        "candidate_features": np.asarray(result["candidate_features"], np.float32),
        "action_mask": np.asarray(result["action_mask"], np.float32),
        "selected_action": np.asarray(result["selected_action"], np.float32),
        "reward": np.asarray(result["reward"], np.float32),
        "reward_components": np.asarray(result["reward_components"], np.float32),
        "plan_return": np.asarray(result["plan_return"], np.float32),
        "continuation": np.asarray(result["continuation"], np.float32),
        "seed": np.asarray(result["seed"], np.int32),
        "episode_id": np.asarray(result["episode_id"], np.int32),
        "scenario_id": np.asarray(result["scenario_id"], dtype="U96"),
        "simulation_time": np.asarray(result["simulation_time"], np.float32),
        "traffic_level": np.asarray(result["traffic_level"], np.int8),
        "icv_penetration": np.asarray(result["icv_penetration"], np.float32),
        "phase_action": np.asarray(result["phase_action"], np.float32),
        "candidate_returns": np.asarray(candidate_returns, np.float32),
    }
    seeds = arrays["seed"]
    if np.any(seeds == 100) or not {7, 13, 21}.issubset(set(seeds)) or 42 not in seeds:
        raise RuntimeError("Counterfactual Actor seed split is incomplete.")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    replay_output = output_dir / "reservation_actor_replay_v1.npz"
    np.savez_compressed(replay_output, **arrays)
    selected_counts = {
        candidate_id: int(arrays["selected_action"][:, index].sum())
        for index, candidate_id in enumerate(RESERVATION_CANDIDATE_IDS)
    }
    manifest = {
        "schema_version": RESERVATION_ACTOR_REPLAY_SCHEMA,
        "replay_path": str(replay_output.resolve()),
        "replay_sha256": _sha256(replay_output),
        "phase_replay_sha256": replay_manifest["replay_sha256"],
        "latent_sha256": latent_manifest["latent_sha256"],
        "world_model_checkpoint_sha256": latent_manifest[
            "world_model_checkpoint_sha256"
        ],
        "world_model_training_replay_sha256": latent_manifest.get(
            "world_model_training_replay_sha256"
        ),
        "posterior_action_semantics": "previous_phase_action_t_minus_1",
        "current_reservation_action_in_source_latent_count": 0,
        "candidate_ids": list(RESERVATION_CANDIDATE_IDS),
        "candidate_feature_schema": "reservation_plan_features_v1_16d",
        "return_semantics": "same_state_25_step_sumo_counterfactual_efficiency_safety_return",
        "supervision_semantics": "argmax_same_state_counterfactual_candidate_return",
        "sample_count": int(len(seeds)),
        "train_sample_count": int(np.isin(seeds, (7, 13, 21)).sum()),
        "validation_sample_count": int((seeds == 42).sum()),
        "train_seeds": [7, 13, 21],
        "validation_seed": 42,
        "seed100_access_count": 0,
        "selected_infeasible_action_count": 0,
        "minimum_candidates_per_state": int(arrays["action_mask"].sum(-1).min()),
        "selected_action_counts": selected_counts,
        "counterfactual_branch_sha256": branch_manifest["data_sha256"],
        "source_branch_sample_count": int(branch_manifest["sample_count"]),
        "dropped_without_causal_latent_count": dropped_without_causal_latent,
        "reward_formula": {
            "crossed_initial_vehicle": 20.0,
            "arrived_initial_vehicle": 5.0,
            "progress_meter": 0.1,
            "waiting_log_second": -0.5,
            "collision": -1000.0,
            "teleport": -500.0,
            "emergency_brake_step_below_minus_4_5_mps2": -20.0,
        },
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    return manifest


def _branch_return(row: Mapping[str, Any]) -> tuple[float, np.ndarray]:
    throughput = (
        20.0 * len(row["crossed_initial_ids"])
        + 5.0 * len(row["arrived_initial_ids"])
        + 0.1 * float(row["progress_meters"])
    )
    delay = -0.5 * float(row["waiting_log_integral"])
    emergency_brake_steps = sum(
        float(vehicle["acceleration"]) < -4.501
        for step in row["trajectory"]
        for vehicle in step["vehicles"]
    )
    safety = (
        -1000.0 * len(row["collision_ids"])
        - 500.0 * len(row["teleport_ids"])
        - 20.0 * emergency_brake_steps
    )
    components = np.asarray((throughput, delay, safety, 0.0), np.float32)
    return float(components.sum()), components


def _candidate_from_branch(row: Mapping[str, Any]) -> ReservationPlanCandidate:
    candidate_id = str(row["candidate_id"])
    features = _json_mapping(row["candidate_features"])
    plans = _json_mapping(row["candidate_plans"])
    windows = tuple(
        ReservationWindow(
            vehicle_id=str(item["vehicle_id"]),
            movement_id=str(item["movement_id"]),
            entry_time=float(item["entry_time"]),
            exit_time=float(item["exit_time"]),
            natural_entry_time=float(item["natural_entry_time"]),
            lane_id=str(item.get("lane_id", "")),
        )
        for item in plans[candidate_id]
    )
    feature = tuple(float(value) for value in features[candidate_id])
    return ReservationPlanCandidate(
        candidate_id=candidate_id,
        ordering=candidate_id.removeprefix("reservation_"),  # type: ignore[arg-type]
        planning_time=float(row["simulation_time"]),
        plan=ReservationPlan(
            reservations=windows,
            rejected_vehicle_ids=(),
            maximum_delay_seconds=max(
                (window.delay_seconds for window in windows), default=0.0
            ),
            safe_conflicting_pair_count=0,
        ),
        feature_vector=feature,
        feasible=True,
    )


def _json_mapping(value: Any) -> dict[str, Any]:
    decoded = json.loads(value) if isinstance(value, str) else value
    if not isinstance(decoded, dict):
        raise ValueError("Expected a JSON mapping in branch payload.")
    return decoded


def _time_key(value: str | float | np.floating[Any]) -> int:
    return int(round(float(value) * 1000.0))


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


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


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
