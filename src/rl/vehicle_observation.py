from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable
import json
import math


MOVEMENTS = ("E_L", "E_S", "E_R", "S_L", "S_S", "S_R", "W_L", "W_S", "W_R", "N_L", "N_S", "N_R")
APPROACHES = ("E", "S", "W", "N")
TURNS = ("L", "S", "R")
CONTROL_MODES = ("SUMO_WAIT", "RULE_ENTER", "DREAMER_ENTER")
TACTICAL_ACTIONS = ("WAIT", "ENTER")
MOTION_ACTIONS = ("ACCELERATE", "KEEP", "DECELERATE", "STOP")


@dataclass(frozen=True)
class ObservationField:
    name: str
    unit: str
    lower: float
    upper: float
    normalization: str = "clip_min_max"
    missing_allowed: bool = False
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "unit": self.unit,
            "range": [self.lower, self.upper],
            "normalization": self.normalization,
            "missing_allowed": self.missing_allowed,
            "description": self.description,
        }


OBSERVATION_FIELDS: tuple[ObservationField, ...] = (
    ObservationField("speed", "m/s", 0.0, 30.0, description="Ego vehicle speed."),
    ObservationField("acceleration", "m/s^2", -10.0, 5.0, description="Ego acceleration."),
    ObservationField("distance_to_stop_line", "m", 0.0, 120.0, description="Distance to the Junction 82 stop line/control boundary."),
    ObservationField("distance_to_conflict_zone", "m", 0.0, 120.0, description="Distance to first target conflict-zone entry."),
    ObservationField("distance_to_exit", "m", 0.0, 180.0, description="Approximate remaining distance to target exit."),
    ObservationField("inside_conflict_zone", "bool", 0.0, 1.0, normalization="identity"),
    ObservationField("movement_id_code", "index", 0.0, 11.0, description="Ordinal code for the fixed 12-movement order."),
    ObservationField("approach_code", "index", 0.0, 3.0, description="Ordinal approach code E/S/W/N."),
    ObservationField("turn_code", "index", 0.0, 2.0, description="Ordinal turn code L/S/R."),
    ObservationField("leader_exists", "bool", 0.0, 1.0, normalization="identity", missing_allowed=True),
    ObservationField("leader_gap", "m", 0.0, 120.0, missing_allowed=True),
    ObservationField("leader_speed", "m/s", 0.0, 30.0, missing_allowed=True),
    ObservationField("relative_speed", "m/s", -30.0, 30.0, missing_allowed=True),
    ObservationField("grant_valid", "bool", 0.0, 1.0, normalization="identity"),
    ObservationField("grant_remaining_time", "s", 0.0, 30.0, missing_allowed=True),
    ObservationField("grant_age", "s", 0.0, 30.0, missing_allowed=True),
    ObservationField("current_phase_age", "s", 0.0, 120.0, missing_allowed=True),
    ObservationField("conflict_zone_occupancy", "bool", 0.0, 1.0, normalization="identity", missing_allowed=True),
    ObservationField("nearest_conflicting_vehicle_distance", "m", 0.0, 120.0, missing_allowed=True),
    ObservationField("nearest_conflicting_vehicle_speed", "m/s", 0.0, 30.0, missing_allowed=True),
    ObservationField("predicted_ttc", "s", 0.0, 20.0, missing_allowed=True),
    ObservationField("predicted_pet", "s", 0.0, 20.0, missing_allowed=True),
    ObservationField("downstream_available", "bool", 0.0, 1.0, normalization="identity", missing_allowed=True),
    ObservationField("downstream_space", "m", 0.0, 120.0, missing_allowed=True),
    ObservationField("current_control_mode_code", "index", 0.0, 2.0, missing_allowed=True),
    ObservationField("previous_tactical_action_code", "index", 0.0, 1.0, missing_allowed=True),
    ObservationField("previous_motion_action_code", "index", 0.0, 3.0, missing_allowed=True),
)


@dataclass(frozen=True)
class VehicleObservation:
    values: dict[str, float]
    masks: dict[str, int]

    def __post_init__(self) -> None:
        expected = {field.name for field in OBSERVATION_FIELDS}
        if set(self.values) != expected:
            missing = sorted(expected - set(self.values))
            extra = sorted(set(self.values) - expected)
            raise ValueError(f"Observation fields mismatch. missing={missing} extra={extra}")
        if set(self.masks) != expected:
            raise ValueError("Observation mask fields must match observation values.")
        for name, value in self.values.items():
            if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise ValueError(f"Observation field {name} is not finite: {value!r}")
        for name, value in self.masks.items():
            if value not in (0, 1):
                raise ValueError(f"Observation mask {name} must be 0 or 1.")

    @property
    def value_dimension(self) -> int:
        return len(OBSERVATION_FIELDS)

    @property
    def array_dimension(self) -> int:
        return len(OBSERVATION_FIELDS) * 2

    def to_array(self, *, include_mask: bool = True, normalized: bool = True) -> list[float]:
        values = [self._field_value(field, normalized=normalized) for field in OBSERVATION_FIELDS]
        if not include_mask:
            return values
        return values + [float(self.masks[field.name]) for field in OBSERVATION_FIELDS]

    def to_dict(self) -> dict[str, Any]:
        return {"values": dict(self.values), "masks": dict(self.masks)}

    def missing_rate(self) -> float:
        return 1.0 - (sum(self.masks.values()) / len(self.masks))

    def _field_value(self, field: ObservationField, *, normalized: bool) -> float:
        raw = float(self.values[field.name])
        if not normalized or field.normalization == "identity":
            return raw
        clipped = min(max(raw, field.lower), field.upper)
        span = field.upper - field.lower
        if span <= 0:
            return 0.0
        return (clipped - field.lower) / span


def empty_observation() -> VehicleObservation:
    return VehicleObservation(
        values={field.name: 0.0 for field in OBSERVATION_FIELDS},
        masks={field.name: 0 for field in OBSERVATION_FIELDS},
    )


def build_observation(
    *,
    trajectory_row: dict[str, str] | None,
    control_row: dict[str, str] | None,
    safety_row: dict[str, str] | None,
    phase_row: dict[str, str] | None,
    previous_control_row: dict[str, str] | None = None,
    control_zone_distance: float = 50.0,
) -> VehicleObservation:
    values = {field.name: 0.0 for field in OBSERVATION_FIELDS}
    masks = {field.name: 0 for field in OBSERVATION_FIELDS}

    movement_id = _first_non_empty(control_row, trajectory_row, key="movement_id")
    approach = _first_non_empty(control_row, trajectory_row, key="approach") or (movement_id[:1] if movement_id else "")
    turn = _first_non_empty(control_row, trajectory_row, key="turn") or (movement_id[2:3] if len(movement_id) >= 3 else "")
    inside = _as_bool(_first_non_empty(control_row, trajectory_row, key="inside_conflict_zone") or _first_non_empty(trajectory_row, key="inside_target_junction"))
    lane_pos = _as_float(_first_non_empty(trajectory_row, key="lane_position"), default=0.0)
    measured_distance = _as_float(
        _first_non_empty(trajectory_row, key="distance_to_stop_line"), default=None
    )
    distance_to_stop = (
        0.0
        if inside
        else measured_distance
        if measured_distance is not None
        else max(0.0, control_zone_distance - lane_pos)
    )
    distance_to_conflict = 0.0 if inside else distance_to_stop
    distance_to_exit = max(0.0, 50.0 - lane_pos) if inside else distance_to_stop + 50.0

    _set(values, masks, "speed", _as_float(_first_non_empty(trajectory_row, key="speed")))
    _set(values, masks, "acceleration", _as_float(_first_non_empty(trajectory_row, key="acceleration")))
    _set(values, masks, "distance_to_stop_line", distance_to_stop)
    _set(values, masks, "distance_to_conflict_zone", distance_to_conflict)
    _set(values, masks, "distance_to_exit", distance_to_exit)
    _set(values, masks, "inside_conflict_zone", float(inside))
    _set(values, masks, "movement_id_code", float(MOVEMENTS.index(movement_id)) if movement_id in MOVEMENTS else None)
    _set(values, masks, "approach_code", float(APPROACHES.index(approach)) if approach in APPROACHES else None)
    _set(values, masks, "turn_code", float(TURNS.index(turn)) if turn in TURNS else None)

    failed_checks = _json_list((safety_row or {}).get("failed_checks", ""))
    conflicting_ids = _json_list((safety_row or {}).get("conflicting_vehicle_ids", ""))
    conflict_occupied = "conflict_zone_occupied" in failed_checks or bool(conflicting_ids)
    downstream_available = "downstream_blocked" not in failed_checks

    _set(values, masks, "leader_exists", None)
    _set(values, masks, "leader_gap", None)
    _set(values, masks, "leader_speed", None)
    _set(values, masks, "relative_speed", None)
    _set(values, masks, "grant_valid", float(_as_bool((control_row or {}).get("grant_valid"))))
    _set(values, masks, "grant_remaining_time", _as_float((control_row or {}).get("grant_remaining_time")))
    _set(values, masks, "grant_age", _as_float((control_row or {}).get("grant_age")))
    _set(values, masks, "current_phase_age", _as_float((phase_row or {}).get("current_phase_age")))
    _set(values, masks, "conflict_zone_occupancy", float(conflict_occupied))
    _set(values, masks, "nearest_conflicting_vehicle_distance", None)
    _set(values, masks, "nearest_conflicting_vehicle_speed", None)
    _set(values, masks, "predicted_ttc", None)
    _set(values, masks, "predicted_pet", None)
    _set(values, masks, "downstream_available", float(downstream_available))
    _set(values, masks, "downstream_space", None)

    mode = (control_row or {}).get("control_mode", "")
    prev_tactical = (previous_control_row or {}).get("tactical_action", "")
    prev_motion = (previous_control_row or {}).get("motion_action", "")
    _set(values, masks, "current_control_mode_code", float(CONTROL_MODES.index(mode)) if mode in CONTROL_MODES else None)
    _set(values, masks, "previous_tactical_action_code", float(TACTICAL_ACTIONS.index(prev_tactical)) if prev_tactical in TACTICAL_ACTIONS else None)
    _set(values, masks, "previous_motion_action_code", float(MOTION_ACTIONS.index(prev_motion)) if prev_motion in MOTION_ACTIONS else None)
    return VehicleObservation(values=values, masks=masks)


def write_observation_spec(path: Path) -> dict[str, Any]:
    spec = {
        "field_order": [field.name for field in OBSERVATION_FIELDS],
        "value_dimension": len(OBSERVATION_FIELDS),
        "array_dimension_with_mask": len(OBSERVATION_FIELDS) * 2,
        "include_missing_mask": True,
        "no_future_information": True,
        "no_pending_rule_action": True,
        "fields": [field.to_dict() for field in OBSERVATION_FIELDS],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(spec, indent=2, ensure_ascii=False), encoding="utf-8")
    return spec


def observation_spec() -> dict[str, Any]:
    return {
        "field_order": [field.name for field in OBSERVATION_FIELDS],
        "value_dimension": len(OBSERVATION_FIELDS),
        "array_dimension_with_mask": len(OBSERVATION_FIELDS) * 2,
        "fields": [field.to_dict() for field in OBSERVATION_FIELDS],
    }


def _set(values: dict[str, float], masks: dict[str, int], name: str, value: float | None) -> None:
    if value is None or not math.isfinite(float(value)):
        values[name] = 0.0
        masks[name] = 0
    else:
        values[name] = float(value)
        masks[name] = 1


def _as_float(value: Any, *, default: float | None = None) -> float | None:
    if value in (None, "", "None", "unknown"):
        return default
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    return parsed if math.isfinite(parsed) else default


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", "1", "yes"}


def _first_non_empty(*rows: dict[str, str] | None, key: str) -> str:
    for row in rows:
        if row and row.get(key) not in (None, ""):
            return row[key]
    return ""


def _json_list(value: str) -> list[Any]:
    if not value:
        return []
    try:
        loaded = json.loads(value)
    except json.JSONDecodeError:
        return []
    return loaded if isinstance(loaded, list) else []


def count_non_finite(observations: Iterable[VehicleObservation]) -> int:
    count = 0
    for observation in observations:
        count += sum(not math.isfinite(value) for value in observation.values.values())
    return count
