from __future__ import annotations

from collections.abc import Mapping, Sequence
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any
import zipfile

import numpy as np

from src.agents.roadside.joint_replay import JOINT_REWARD_SEMANTICS
from src.rewards.rs_reward import JOINT_RS_COMPONENTS, JointRoadsideRewardConfig


PAIRED_COUNTERFACTUAL_CREDIT_SCHEMA = "joint_paired_counterfactual_credit_v1"


def apply_paired_counterfactual_credit(
    *,
    replay_path: Path,
    replay_manifest_path: Path,
    controlled_episode_summary_path: Path,
    native_episode_summary_path: Path,
    controlled_vehicle_summary_path: Path,
    native_vehicle_summary_path: Path,
    measurement_begin_seconds: float,
    measurement_end_seconds: float,
    reward_config: JointRoadsideRewardConfig | None = None,
) -> dict[str, Any]:
    """Add exact-route native-baseline credit to one causal Replay episode.

    Local efficiency credit is attached to each ICV's final active action. Only
    the positive total critical-encounter delta is treated as a background
    safety externality; critical encounters already present in native SUMO are
    never charged to the controller.
    """

    if not (
        math.isfinite(measurement_begin_seconds)
        and math.isfinite(measurement_end_seconds)
        and measurement_end_seconds > measurement_begin_seconds
    ):
        raise ValueError("Counterfactual measurement window is invalid.")
    replay_path = Path(replay_path).resolve()
    manifest_path = Path(replay_manifest_path).resolve()
    manifest = _read_json(manifest_path)
    if manifest.get("reward_semantics") != JOINT_REWARD_SEMANTICS:
        raise ValueError("Counterfactual credit requires the current reward contract.")
    if manifest.get("paired_counterfactual_credit_applied"):
        raise ValueError("Counterfactual credit has already been applied.")
    if _sha256(replay_path) != manifest.get("replay_sha256"):
        raise ValueError("Counterfactual credit Replay hash mismatch.")

    controlled_summary = _read_json(controlled_episode_summary_path)
    native_summary = _read_json(native_episode_summary_path)
    controlled_vehicles = _vehicle_rows(controlled_vehicle_summary_path)
    native_vehicles = _vehicle_rows(native_vehicle_summary_path)
    config = reward_config or JointRoadsideRewardConfig.default()

    required = {
        "simulation_time",
        "source_icv_slot_ids",
        "joint_action_mask",
        "reward_components",
        "effective_reward_weights",
        "reward",
        "agent_reward_components",
        "agent_reward",
    }
    with np.load(replay_path, allow_pickle=False) as source:
        missing = required - set(source.files)
        if missing:
            raise ValueError(
                f"Counterfactual credit Replay fields are missing: {sorted(missing)}"
            )
        simulation_time = np.asarray(source["simulation_time"], np.float64)
        slot_ids = np.asarray(source["source_icv_slot_ids"]).astype(str)
        action_mask = np.asarray(source["joint_action_mask"], np.float32) > 0.5
        reward_components = np.asarray(
            source["reward_components"], np.float32
        ).copy()
        effective_weights = np.asarray(
            source["effective_reward_weights"], np.float32
        )
        agent_components = np.asarray(
            source["agent_reward_components"], np.float32
        ).copy()

    if (
        reward_components.shape != effective_weights.shape
        or agent_components.shape[:2] != slot_ids.shape
        or agent_components.shape[-1] != len(JOINT_RS_COMPONENTS)
        or reward_components.shape[-1] != len(JOINT_RS_COMPONENTS)
    ):
        raise ValueError("Counterfactual credit Replay shapes are inconsistent.")
    delay_index = JOINT_RS_COMPONENTS.index("delay")
    safety_index = JOINT_RS_COMPONENTS.index("safety")

    efficiency_rows: list[dict[str, Any]] = []
    unmatched_icv_ids: list[str] = []
    for vehicle_id, controlled in sorted(controlled_vehicles.items()):
        if controlled.get("vehicle_type") != "ICV" or vehicle_id not in native_vehicles:
            continue
        scheduled_depart = _number(controlled.get("scheduled_depart"), -math.inf)
        if not measurement_begin_seconds <= scheduled_depart < measurement_end_seconds:
            continue
        native = native_vehicles[vehicle_id]
        waiting_delta = _number(controlled.get("waiting_time")) - _number(
            native.get("waiting_time")
        )
        time_loss_delta = _number(controlled.get("time_loss")) - _number(
            native.get("time_loss")
        )
        clip = config.counterfactual_efficiency_delta_clip_seconds
        clipped_waiting_delta = float(np.clip(waiting_delta, -clip, clip))
        clipped_time_loss_delta = float(np.clip(time_loss_delta, -clip, clip))
        raw_delay_credit = -(
            config.counterfactual_wait_delta_cost_per_second
            * clipped_waiting_delta
            + config.counterfactual_time_loss_delta_cost_per_second
            * clipped_time_loss_delta
        )
        row_index, slot_index = _last_vehicle_action(
            vehicle_id=vehicle_id,
            slot_ids=slot_ids,
            action_mask=action_mask,
        )
        if row_index is None or slot_index is None:
            unmatched_icv_ids.append(vehicle_id)
            continue
        reward_components[row_index, delay_index] += raw_delay_credit
        agent_components[row_index, slot_index, delay_index] += raw_delay_credit
        efficiency_rows.append(
            {
                "vehicle_id": vehicle_id,
                "row_index": row_index,
                "simulation_time": float(simulation_time[row_index]),
                "waiting_time_delta_seconds": waiting_delta,
                "time_loss_delta_seconds": time_loss_delta,
                "raw_delay_credit": raw_delay_credit,
            }
        )

    controlled_safety = _safety_summary(controlled_summary)
    native_safety = _safety_summary(native_summary)
    controlled_critical = _critical_encounters(controlled_safety)
    native_critical_keys = {
        _encounter_pair(row) for row in _critical_encounters(native_safety)
    }
    vehicle_types = {
        vehicle_id: str(row.get("vehicle_type", ""))
        for vehicle_id, row in controlled_vehicles.items()
    }
    direct_control_relevant_pairs = {
        _event_pair(row)
        for row in controlled_safety.get("critical_measure_control_relevance", ())
        if isinstance(row, Mapping)
        and row.get("classification") == "control_relevant"
    }
    controlled_only = [
        row
        for row in controlled_critical
        if _encounter_pair(row) not in native_critical_keys
    ]
    direct_controlled_only_count = sum(
        _encounter_pair(row) in direct_control_relevant_pairs
        for row in controlled_only
    )
    controlled_critical_count = int(
        controlled_safety.get("critical_encounter_count", len(controlled_critical))
    )
    native_critical_count = int(
        native_safety.get("critical_encounter_count", len(native_critical_keys))
    )
    positive_critical_delta = max(0, controlled_critical_count - native_critical_count)
    background_budget = max(0, positive_critical_delta - direct_controlled_only_count)
    background_candidates: list[dict[str, Any]] = []
    for encounter in controlled_only:
        pair = _encounter_pair(encounter)
        if pair in direct_control_relevant_pairs or any(
            vehicle_types.get(vehicle_id) == "ICV" for vehicle_id in pair
        ):
            continue
        event_time = _critical_event_time(encounter, controlled_safety)
        row_index = _latest_active_action_before(
            event_time=event_time,
            simulation_time=simulation_time,
            action_mask=action_mask,
        )
        lag = (
            event_time - float(simulation_time[row_index])
            if row_index is not None
            else math.inf
        )
        background_candidates.append(
            {
                "encounter": encounter,
                "pair": pair,
                "event_time": event_time,
                "row_index": row_index,
                "causal_lag_seconds": lag,
                "severity": _critical_severity(encounter, controlled_safety),
            }
        )
    background_candidates.sort(
        key=lambda row: (
            row["row_index"] is None,
            float(row["causal_lag_seconds"]),
            -float(row["severity"]),
            row["pair"],
        )
    )
    selected_background = background_candidates[:background_budget]
    safety_rows: list[dict[str, Any]] = []
    for candidate in selected_background:
        row_index = candidate["row_index"]
        if row_index is None:
            continue
        raw_penalty = -config.counterfactual_background_critical_penalty
        reward_components[row_index, safety_index] += raw_penalty
        active_slots = np.flatnonzero(action_mask[row_index])
        agent_components[row_index, active_slots, safety_index] += raw_penalty
        safety_rows.append(
            {
                "ego_id": candidate["pair"][0],
                "foe_id": candidate["pair"][1],
                "event_time": candidate["event_time"],
                "row_index": int(row_index),
                "action_time": float(simulation_time[row_index]),
                "causal_lag_seconds": candidate["causal_lag_seconds"],
                "active_icv_ids": slot_ids[row_index, active_slots].tolist(),
                "raw_safety_penalty": raw_penalty,
            }
        )

    reward = np.sum(
        reward_components * effective_weights,
        axis=-1,
        dtype=np.float32,
    )
    agent_reward = np.sum(
        agent_components * effective_weights[:, None, :],
        axis=-1,
        dtype=np.float32,
    )
    inactive = ~action_mask
    if np.any(np.abs(agent_reward[inactive]) > 1.0e-6) or np.any(
        np.abs(agent_components[inactive]) > 1.0e-6
    ):
        raise ValueError("Counterfactual credit modified an inactive ICV slot.")

    replacements = {
        "reward_components": reward_components,
        "reward": reward,
        "agent_reward_components": agent_components,
        "agent_reward": agent_reward,
    }
    _rewrite_npz(replay_path, replacements)
    report = {
        "schema_version": PAIRED_COUNTERFACTUAL_CREDIT_SCHEMA,
        "reward_semantics": JOINT_REWARD_SEMANTICS,
        "measurement_window": {
            "begin": float(measurement_begin_seconds),
            "end": float(measurement_end_seconds),
        },
        "controlled_critical_encounter_count": controlled_critical_count,
        "native_critical_encounter_count": native_critical_count,
        "positive_critical_encounter_delta": positive_critical_delta,
        "direct_controlled_only_critical_count": direct_controlled_only_count,
        "background_externality_budget": background_budget,
        "background_externality_credit_count": len(safety_rows),
        "background_externality_unattributed_count": (
            background_budget - len(safety_rows)
        ),
        "background_safety_credit_rows": safety_rows,
        "icv_efficiency_credit_count": len(efficiency_rows),
        "icv_efficiency_unattributed_count": len(unmatched_icv_ids),
        "icv_efficiency_unattributed_vehicle_ids": unmatched_icv_ids,
        "icv_efficiency_credit_rows": efficiency_rows,
        "mean_icv_waiting_time_delta_seconds": _mean(
            row["waiting_time_delta_seconds"] for row in efficiency_rows
        ),
        "mean_icv_time_loss_delta_seconds": _mean(
            row["time_loss_delta_seconds"] for row in efficiency_rows
        ),
        "raw_counterfactual_delay_credit": float(
            sum(row["raw_delay_credit"] for row in efficiency_rows)
        ),
        "raw_counterfactual_safety_penalty": float(
            sum(row["raw_safety_penalty"] for row in safety_rows)
        ),
        "costs": {
            "background_critical_penalty": (
                config.counterfactual_background_critical_penalty
            ),
            "wait_delta_cost_per_second": (
                config.counterfactual_wait_delta_cost_per_second
            ),
            "time_loss_delta_cost_per_second": (
                config.counterfactual_time_loss_delta_cost_per_second
            ),
            "efficiency_delta_clip_seconds": (
                config.counterfactual_efficiency_delta_clip_seconds
            ),
        },
    }
    manifest["replay_sha256"] = _sha256(replay_path)
    manifest["paired_counterfactual_credit_applied"] = True
    manifest["paired_counterfactual_credit"] = report
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    return {**report, "replay_sha256": manifest["replay_sha256"]}


def _last_vehicle_action(
    *, vehicle_id: str, slot_ids: np.ndarray, action_mask: np.ndarray
) -> tuple[int | None, int | None]:
    matches = action_mask & (slot_ids == vehicle_id)
    rows = np.flatnonzero(np.any(matches, axis=1))
    if not len(rows):
        return None, None
    row_index = int(rows[-1])
    slots = np.flatnonzero(matches[row_index])
    if len(slots) != 1:
        raise ValueError("Stable ICV identity appears in multiple active slots.")
    return row_index, int(slots[0])


def _latest_active_action_before(
    *, event_time: float, simulation_time: np.ndarray, action_mask: np.ndarray
) -> int | None:
    rows = np.flatnonzero(
        (simulation_time <= event_time + 1.0e-6) & np.any(action_mask, axis=1)
    )
    return int(rows[-1]) if len(rows) else None


def _critical_encounters(safety: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    thresholds = safety.get("thresholds") or {}
    ttc = float(thresholds.get("critical_ttc_seconds", 1.5))
    pet = float(thresholds.get("critical_pet_seconds", 1.0))
    drac = float(thresholds.get("critical_drac_mps2", 3.0))
    return [
        row
        for row in safety.get("encounters", ())
        if isinstance(row, Mapping)
        and (
            _optional_number(row.get("minimum_ttc_seconds"), math.inf) < ttc
            or _optional_number(row.get("minimum_pet_seconds"), math.inf) < pet
            or _optional_number(row.get("maximum_drac_mps2"), -math.inf) > drac
        )
    ]


def _critical_event_time(
    encounter: Mapping[str, Any], safety: Mapping[str, Any]
) -> float:
    thresholds = safety.get("thresholds") or {}
    candidates: list[float] = []
    measures = (
        ("minimum_ttc_seconds", "minimum_ttc_time", "critical_ttc_seconds", 1.5, "lt"),
        ("minimum_pet_seconds", "minimum_pet_time", "critical_pet_seconds", 1.0, "lt"),
        ("maximum_drac_mps2", "maximum_drac_time", "critical_drac_mps2", 3.0, "gt"),
    )
    for value_key, time_key, threshold_key, default, direction in measures:
        value = _optional_number(encounter.get(value_key), math.nan)
        threshold = float(thresholds.get(threshold_key, default))
        critical = value < threshold if direction == "lt" else value > threshold
        time_value = _optional_number(encounter.get(time_key), math.nan)
        if critical and math.isfinite(time_value):
            candidates.append(time_value)
    if candidates:
        return min(candidates)
    return _number(encounter.get("begin"))


def _critical_severity(
    encounter: Mapping[str, Any], safety: Mapping[str, Any]
) -> float:
    thresholds = safety.get("thresholds") or {}
    ttc_threshold = float(thresholds.get("critical_ttc_seconds", 1.5))
    pet_threshold = float(thresholds.get("critical_pet_seconds", 1.0))
    drac_threshold = float(thresholds.get("critical_drac_mps2", 3.0))
    ttc = _optional_number(encounter.get("minimum_ttc_seconds"), math.inf)
    pet = _optional_number(encounter.get("minimum_pet_seconds"), math.inf)
    drac = _optional_number(encounter.get("maximum_drac_mps2"), 0.0)
    return max(
        ttc_threshold / max(ttc, 1.0e-3) if ttc < ttc_threshold else 0.0,
        pet_threshold / max(pet, 1.0e-3) if pet < pet_threshold else 0.0,
        drac / max(drac_threshold, 1.0e-3) if drac > drac_threshold else 0.0,
    )


def _safety_summary(summary: Mapping[str, Any]) -> Mapping[str, Any]:
    safety = summary.get("surrogate_safety")
    if not isinstance(safety, Mapping):
        raise ValueError("Counterfactual episode is missing surrogate safety evidence.")
    if not safety.get("geometry_validation_available", False):
        raise ValueError("Counterfactual safety credit requires geometry validation.")
    return safety


def _encounter_pair(row: Mapping[str, Any]) -> tuple[str, str]:
    return tuple(sorted((str(row.get("ego_id", "")), str(row.get("foe_id", "")))))


def _event_pair(row: Mapping[str, Any]) -> tuple[str, str]:
    return tuple(sorted((str(row.get("ego_id", "")), str(row.get("foe_id", "")))))


def _vehicle_rows(path: Path) -> dict[str, dict[str, str]]:
    with Path(path).open(encoding="utf-8", newline="") as handle:
        return {
            str(row["vehicle_id"]): dict(row)
            for row in csv.DictReader(handle)
            if row.get("vehicle_id")
        }


def _rewrite_npz(path: Path, replacements: Mapping[str, np.ndarray]) -> None:
    path = Path(path)
    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.stem}_", suffix=".npz", dir=path.parent
    )
    os.close(file_descriptor)
    Path(temporary_name).unlink(missing_ok=True)
    try:
        with np.load(path, allow_pickle=False) as source, zipfile.ZipFile(
            temporary_name,
            mode="w",
            compression=zipfile.ZIP_DEFLATED,
            allowZip64=True,
        ) as archive:
            for key in source.files:
                values = replacements.get(key)
                if values is None:
                    values = np.asarray(source[key])
                with archive.open(f"{key}.npy", mode="w", force_zip64=True) as handle:
                    np.lib.format.write_array(
                        handle, np.asanyarray(values), allow_pickle=False
                    )
        Path(temporary_name).replace(path)
    finally:
        Path(temporary_name).unlink(missing_ok=True)


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _number(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) else default


def _optional_number(value: Any, default: float) -> float:
    if value is None or value == "":
        return default
    return _number(value, default)


def _mean(values: Sequence[float] | Any) -> float:
    rows = [float(value) for value in values]
    return float(sum(rows) / len(rows)) if rows else 0.0


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
