from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any, Iterable

import numpy as np


REPLAY_SCHEMA = "roadside_replay_v1"
CONTROL_OBSERVATION_SCHEMA = "hierarchical_control_observation_v3_stopline_distance_50m"
SCENARIO_PATTERN = re.compile(
    r"^rule_formal_(low|medium|high)_"
    r"(10|20|30|40|50|60|80|100)_seed(7|13|21|42|100)$"
)
TRAIN_SEEDS = frozenset({7, 13, 21})
VALIDATION_SEED = 42
FORBIDDEN_SEED = 100
MOVEMENT_ORDER = tuple(f"{approach}_{turn}" for approach in "ESWN" for turn in "LSR")
MOVEMENT_FEATURES = (
    "vehicle_count",
    "icv_count",
    "hdv_count",
    "stopped_count",
    "inside_count",
    "mean_speed",
    "mean_abs_acceleration",
    "log_waiting_sum",
)


def build_roadside_replay(
    *,
    scenarios_dir: Path,
    phase_library_path: Path,
    output_dir: Path,
    allowed_seeds: frozenset[int] = TRAIN_SEEDS | {VALIDATION_SEED},
    allow_reservation_phase_prior: bool = False,
) -> dict[str, Any]:
    scenarios_dir = Path(scenarios_dir)
    output_dir = Path(output_dir)
    phases = json.loads(Path(phase_library_path).read_text(encoding="utf-8"))["phases"]
    phase_ids = tuple(item["phase_id"] for item in phases)
    phase_index = {phase_id: index for index, phase_id in enumerate(phase_ids)}
    if len(phase_ids) != len(set(phase_ids)) or "phase_clearance" not in phase_index:
        raise ValueError("Phase library must contain unique IDs and phase_clearance.")
    scenario_specs = discover_scenarios(scenarios_dir, allowed_seeds=allowed_seeds)
    if not scenario_specs:
        raise FileNotFoundError("No allowed M7.5 formal scenarios were found.")

    accumulated: dict[str, list[Any]] = {
        key: []
        for key in (
            "observation",
            "observation_mask",
            "phase_action",
            "phase_action_mask",
            "phase_candidate_mask",
            "reward",
            "reward_components",
            "continuation",
            "is_first",
            "is_terminal",
            "seed",
            "episode_id",
            "simulation_time",
            "traffic_level",
            "icv_penetration",
        )
    }
    source_hashes: dict[str, dict[str, str]] = {}
    scenario_rows: list[dict[str, Any]] = []
    for episode_id, spec in enumerate(scenario_specs):
        scenario_data, hashes = build_scenario_replay(
            spec,
            phase_ids,
            phase_index,
            episode_id=episode_id,
            allow_reservation_phase_prior=allow_reservation_phase_prior,
        )
        for key in accumulated:
            accumulated[key].extend(scenario_data[key])
        source_hashes[spec["name"]] = hashes
        scenario_rows.append(
            {
                "episode_id": episode_id,
                "scenario": spec["name"],
                "seed": spec["seed"],
                "traffic_level": spec["traffic_level"],
                "icv_penetration": spec["icv_penetration"],
                "transition_count": len(scenario_data["reward"]),
            }
        )

    arrays = {
        "observation": np.asarray(accumulated["observation"], dtype=np.float32),
        "observation_mask": np.asarray(accumulated["observation_mask"], dtype=np.float32),
        "phase_action": np.asarray(accumulated["phase_action"], dtype=np.float32),
        "phase_action_mask": np.asarray(accumulated["phase_action_mask"], dtype=np.float32),
        "phase_candidate_mask": np.asarray(accumulated["phase_candidate_mask"], dtype=np.float32),
        "reward": np.asarray(accumulated["reward"], dtype=np.float32),
        "reward_components": np.asarray(accumulated["reward_components"], dtype=np.float32),
        "continuation": np.asarray(accumulated["continuation"], dtype=np.float32),
        "is_first": np.asarray(accumulated["is_first"], dtype=bool),
        "is_terminal": np.asarray(accumulated["is_terminal"], dtype=bool),
        "seed": np.asarray(accumulated["seed"], dtype=np.int32),
        "episode_id": np.asarray(accumulated["episode_id"], dtype=np.int32),
        "simulation_time": np.asarray(accumulated["simulation_time"], dtype=np.float32),
        "traffic_level": np.asarray(accumulated["traffic_level"], dtype=np.int8),
        "icv_penetration": np.asarray(accumulated["icv_penetration"], dtype=np.float32),
    }
    _validate_replay(arrays, len(phase_ids))
    output_dir.mkdir(parents=True, exist_ok=True)
    replay_path = output_dir / "roadside_replay_v1.npz"
    np.savez_compressed(replay_path, **arrays)
    observation_fields = observation_field_names(phase_ids)
    manifest = {
        "schema_version": REPLAY_SCHEMA,
        "replay_path": str(replay_path),
        "replay_sha256": _sha256(replay_path),
        "phase_library_sha256": _sha256(Path(phase_library_path)),
        "phase_count": len(phase_ids),
        "phase_ids": list(phase_ids),
        "observation_dimension": arrays["observation"].shape[1],
        "observation_fields": observation_fields,
        "action_dimension": len(phase_ids),
        "reward_components": ["throughput", "delay", "safety", "smooth_phase"],
        "transition_count": int(len(arrays["reward"])),
        "train_transition_count": int(np.isin(arrays["seed"], tuple(TRAIN_SEEDS)).sum()),
        "validation_transition_count": int((arrays["seed"] == VALIDATION_SEED).sum()),
        "train_seeds": sorted(TRAIN_SEEDS),
        "validation_seed": VALIDATION_SEED,
        "seed100_access_count": 0,
        "cross_episode_sequence_count": 0,
        "selected_infeasible_action_count": int(np.sum(arrays["phase_action"] * (1.0 - arrays["phase_action_mask"]))),
        "minimum_hold_mask_extension_count": int(np.sum(arrays["phase_action_mask"] - arrays["phase_candidate_mask"])),
        "reservation_phase_prior_mask_extension_count": (
            int(np.sum(arrays["phase_action_mask"] - arrays["phase_candidate_mask"]))
            if allow_reservation_phase_prior
            else 0
        ),
        "scenario_count": len(scenario_specs),
        "scenarios": scenario_rows,
        "source_hashes": source_hashes,
        "data_semantics": {
            "source": "curriculum_v2_50m_stopline_distance_logs",
            "control_observation_schema": CONTROL_OBSERVATION_SCHEMA,
            "control_zone_distance_m": 50.0,
            "roadside_interval_seconds": 0.2,
            "counterfactual_actions_included": False,
            "selected_phase_is_behavior_action": True,
            "selected_phase_is_reservation_prior_context": bool(
                allow_reservation_phase_prior
            ),
            "reservation_plan_is_primary_control_action": bool(
                allow_reservation_phase_prior
            ),
            "seed100_discovered_by_directory_name_but_no_file_opened": True,
        },
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    _write_csv(output_dir / "scenario_usage.csv", scenario_rows)
    return manifest


def discover_scenarios(scenarios_dir: Path, *, allowed_seeds: frozenset[int]) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for directory in sorted(Path(scenarios_dir).iterdir()):
        match = SCENARIO_PATTERN.fullmatch(directory.name)
        if not directory.is_dir() or not match:
            continue
        traffic, penetration, seed_text = match.groups()
        seed = int(seed_text)
        if seed == FORBIDDEN_SEED or seed not in allowed_seeds:
            continue
        results.append(
            {
                "name": directory.name,
                "path": directory,
                "traffic_level": traffic,
                "traffic_index": {"low": 0, "medium": 1, "high": 2}[traffic],
                "icv_penetration": int(penetration) / 100.0,
                "seed": seed,
            }
        )
    return results


def build_scenario_replay(
    spec: dict[str, Any],
    phase_ids: tuple[str, ...],
    phase_index: dict[str, int],
    *,
    episode_id: int,
    allow_reservation_phase_prior: bool = False,
) -> tuple[dict[str, list[Any]], dict[str, str]]:
    directory = Path(spec["path"])
    paths = {
        "global_state": directory / "global_state.csv",
        "trajectory": directory / "vehicle_trajectory.csv",
        "phase_decisions": directory / "phase_decisions.csv",
        "candidate_phases": directory / "candidate_phases.csv",
    }
    missing = [name for name, path in paths.items() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Scenario {spec['name']} is missing {missing}.")
    decisions = _read_csv(paths["phase_decisions"])
    decision_times = {_time_key(row["simulation_time"]) for row in decisions}
    globals_by_time = {
        _time_key(row["simulation_time"]): row
        for row in _read_csv(paths["global_state"])
        if _time_key(row["simulation_time"]) in decision_times
    }
    vehicles_by_time: dict[int, list[dict[str, str]]] = {key: [] for key in decision_times}
    with paths["trajectory"].open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if "distance_to_stop_line" not in (reader.fieldnames or ()):
            raise ValueError(
                "Roadside replay V3 contract requires distance_to_stop_line in trajectory rows."
            )
        for row in reader:
            key = _time_key(row["simulation_time"])
            if key in decision_times:
                if _inside_control_zone(row):
                    vehicles_by_time[key].append(row)
    candidate_masks: dict[int, np.ndarray] = {key: np.zeros(len(phase_ids), dtype=np.float32) for key in decision_times}
    with paths["candidate_phases"].open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            key = _time_key(row["simulation_time"])
            if key in candidate_masks and row["phase_id"] in phase_index and _bool(row["feasible"]):
                candidate_masks[key][phase_index[row["phase_id"]]] = 1.0
    results = {key: [] for key in (
        "observation", "observation_mask", "phase_action", "phase_action_mask", "phase_candidate_mask", "reward", "reward_components",
        "continuation", "is_first", "is_terminal", "seed", "episode_id", "simulation_time", "traffic_level", "icv_penetration"
    )}
    previous_phase = "phase_clearance"
    for index, row in enumerate(decisions):
        time_key = _time_key(row["simulation_time"])
        if time_key not in globals_by_time:
            continue
        candidate_mask = candidate_masks[time_key]
        selected_phase = row["selected_phase_id"]
        if selected_phase not in phase_index:
            raise ValueError(f"Unknown selected phase {selected_phase}.")
        action = np.zeros(len(phase_ids), dtype=np.float32)
        action[phase_index[selected_phase]] = 1.0
        action_mask = candidate_mask.copy()
        if not action_mask[phase_index[selected_phase]]:
            selection_reason = str(row.get("selection_reason", ""))
            hard_reason = selection_reason.split(";", 1)[0]
            if hard_reason not in {
                "minimum_phase_hold_active",
                "idle_hold_current_service_phase",
            } and not (
                allow_reservation_phase_prior
                and "spatiotemporal_reservation_plan" in selection_reason
            ):
                raise RuntimeError(f"Selected phase {selected_phase} was not feasible in {spec['name']} at {row['simulation_time']}.")
            action_mask[phase_index[selected_phase]] = 1.0
        observation = encode_observation(
            vehicle_rows=vehicles_by_time.get(time_key, ()),
            global_row=globals_by_time[time_key],
            previous_phase_id=previous_phase,
            candidate_mask=action_mask,
            phase_index=phase_index,
            traffic_index=spec["traffic_index"],
            icv_penetration=spec["icv_penetration"],
        )
        next_global = None
        for future in decisions[index + 1 :]:
            future_key = _time_key(future["simulation_time"])
            if future_key in globals_by_time:
                next_global = globals_by_time[future_key]
                break
        components = reward_components(
            vehicles_by_time.get(time_key, ()),
            globals_by_time[time_key],
            next_global,
            phase_changed=_bool(row["phase_changed"]),
        )
        terminal = next_global is None
        results["observation"].append(observation)
        results["observation_mask"].append(np.ones_like(observation, dtype=np.float32))
        results["phase_action"].append(action)
        results["phase_action_mask"].append(action_mask)
        results["phase_candidate_mask"].append(candidate_mask)
        results["reward_components"].append(components)
        results["reward"].append(float(sum(components)))
        results["continuation"].append(0.0 if terminal else 1.0)
        results["is_first"].append(len(results["reward"]) == 1)
        results["is_terminal"].append(terminal)
        results["seed"].append(spec["seed"])
        results["episode_id"].append(-1)
        results["simulation_time"].append(float(row["simulation_time"]))
        results["traffic_level"].append(spec["traffic_index"])
        results["icv_penetration"].append(spec["icv_penetration"])
        previous_phase = selected_phase
    results["episode_id"] = [episode_id] * len(results["reward"])
    return results, {name: _sha256(path) for name, path in paths.items()}


def encode_observation(
    *,
    vehicle_rows: Iterable[dict[str, str]],
    global_row: dict[str, str],
    previous_phase_id: str,
    candidate_mask: np.ndarray,
    phase_index: dict[str, int],
    traffic_index: int,
    icv_penetration: float,
) -> np.ndarray:
    visible_rows = list(vehicle_rows)
    by_movement: dict[str, list[dict[str, str]]] = {movement: [] for movement in MOVEMENT_ORDER}
    for row in visible_rows:
        if row["movement_id"] in by_movement:
            by_movement[row["movement_id"]].append(row)
    values: list[float] = []
    for movement in MOVEMENT_ORDER:
        rows = by_movement[movement]
        speeds = [float(row["speed"]) for row in rows]
        accelerations = [abs(float(row["acceleration"])) for row in rows]
        values.extend(
            [
                float(len(rows)),
                float(sum(row["vehicle_type"] == "ICV" for row in rows)),
                float(sum(row["vehicle_type"] == "HDV" for row in rows)),
                float(sum(speed < 0.1 for speed in speeds)),
                float(sum(_bool(row["inside_target_junction"]) for row in rows)),
                float(np.mean(speeds)) if speeds else 0.0,
                float(np.mean(accelerations)) if accelerations else 0.0,
                float(sum(math.log1p(float(row["waiting_time"])) for row in rows)),
            ]
        )
    values.extend(
        [
            float(sum(row["vehicle_type"] == "ICV" for row in visible_rows)),
            float(sum(row["vehicle_type"] == "HDV" for row in visible_rows)),
            float(len(visible_rows)),
            float(
                sum(_bool(row["inside_target_junction"]) for row in visible_rows)
            ),
        ]
    )
    values.extend(float(index == traffic_index) for index in range(3))
    values.append(float(icv_penetration))
    current_phase = np.zeros(len(phase_index), dtype=np.float32)
    current_phase[phase_index.get(previous_phase_id, phase_index["phase_clearance"])] = 1.0
    return np.concatenate([np.asarray(values, dtype=np.float32), current_phase, candidate_mask.astype(np.float32)])


def _inside_control_zone(row: dict[str, str]) -> bool:
    if _bool(row.get("inside_target_junction", "")):
        return True
    value = row.get("distance_to_stop_line", "")
    if value == "":
        # SUMO outgoing edges are already beyond the controlled junction and
        # intentionally have no stop-line distance.
        return False
    return 0.0 <= float(value) <= 50.0


def reward_components(
    vehicle_rows: Iterable[dict[str, str]],
    current_global: dict[str, str],
    next_global: dict[str, str] | None,
    *,
    phase_changed: bool,
) -> tuple[float, float, float, float]:
    if next_global is None:
        throughput = 0.0
        collision_delta = 0
    else:
        throughput = max(0.0, float(next_global["cumulative_arrived"]) - float(current_global["cumulative_arrived"]))
        collision_delta = max(0, int(next_global["cumulative_collision"]) - int(current_global["cumulative_collision"]))
    delay = -sum(math.log1p(float(row["waiting_time"])) for row in vehicle_rows)
    safety = -20.0 * collision_delta
    smooth = -1.0 if phase_changed else 0.0
    return float(throughput), float(delay), float(safety), float(smooth)


def observation_field_names(phase_ids: tuple[str, ...]) -> list[str]:
    fields = [f"movement.{movement}.{feature}" for movement in MOVEMENT_ORDER for feature in MOVEMENT_FEATURES]
    fields += ["global.icv_count", "global.hdv_count", "global.network_vehicle_count", "global.inside_count"]
    fields += ["context.traffic_low", "context.traffic_medium", "context.traffic_high", "context.icv_penetration"]
    fields += [f"current_phase.{phase_id}" for phase_id in phase_ids]
    fields += [f"candidate_feasible.{phase_id}" for phase_id in phase_ids]
    return fields


def _validate_replay(arrays: dict[str, np.ndarray], phase_count: int) -> None:
    count = len(arrays["reward"])
    if not count or any(len(value) != count for value in arrays.values()):
        raise ValueError("Roadside replay arrays have inconsistent lengths.")
    if any(arrays[key].shape != (count, phase_count) for key in ("phase_action", "phase_action_mask", "phase_candidate_mask")):
        raise ValueError("Roadside action dimensions do not match phase library.")
    if not np.allclose(arrays["phase_action"].sum(-1), 1.0):
        raise ValueError("Each roadside behavior action must be one-hot.")
    if np.any(arrays["phase_action"] * (1.0 - arrays["phase_action_mask"])):
        raise ValueError("Replay contains an infeasible selected phase.")
    if np.any(arrays["phase_candidate_mask"] > arrays["phase_action_mask"]):
        raise ValueError("Candidate mask cannot exceed the execution-legal action mask.")
    if np.any(arrays["seed"] == FORBIDDEN_SEED):
        raise RuntimeError("seed100 entered Roadside Replay.")
    if not all(np.all(np.isfinite(value)) for value in arrays.values() if value.dtype.kind == "f"):
        raise ValueError("Roadside replay contains NaN or Inf.")


def _read_csv(path: Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _time_key(value: str | float) -> int:
    return int(round(float(value) * 1000.0))


def _bool(value: str | bool) -> bool:
    return value is True or str(value).lower() == "true"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
