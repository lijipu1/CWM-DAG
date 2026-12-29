from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import json
import math


MOVEMENTS = ("E_L", "E_S", "E_R", "S_L", "S_S", "S_R", "W_L", "W_S", "W_R", "N_L", "N_S", "N_R")
APPROACHES = ("E", "S", "W", "N")
TURNS = ("L", "S", "R")
CONTROL_MODES = ("SUMO_WAIT", "RULE_ENTER", "DREAMER_ENTER")
TACTICAL_ACTIONS = ("WAIT", "ENTER")
MOTION_ACTIONS = ("ACCELERATE", "KEEP", "DECELERATE", "STOP")

SEMANTIC_MISSING_REASONS = {
    "not_applicable",
    "no_leader",
    "no_conflicting_vehicle",
    "no_valid_grant",
    "outside_control_region",
}
UNEXPECTED_MISSING_REASONS = {"source_unavailable", "computation_failed"}


@dataclass(frozen=True)
class OnlineObservationField:
    name: str
    unit: str
    lower: float
    upper: float
    source: str
    normalization: str = "clip_min_max"
    always_expected: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "unit": self.unit,
            "range": [self.lower, self.upper],
            "source": self.source,
            "normalization": self.normalization,
            "always_expected": self.always_expected,
        }


ONLINE_OBSERVATION_FIELDS: tuple[OnlineObservationField, ...] = (
    OnlineObservationField("speed", "m/s", 0.0, 30.0, "libsumo.vehicle.getSpeed", always_expected=True),
    OnlineObservationField("acceleration", "m/s^2", -10.0, 5.0, "libsumo.vehicle.getAcceleration", always_expected=True),
    OnlineObservationField("distance_to_stop_line", "m", 0.0, 120.0, "VehicleObservationBuilder.distance_to_stop_line", always_expected=True),
    OnlineObservationField("distance_to_conflict_zone", "m", 0.0, 120.0, "VehicleObservationBuilder.distance_to_conflict_zone", always_expected=True),
    OnlineObservationField("distance_to_exit", "m", 0.0, 180.0, "VehicleObservationBuilder.distance_to_exit", always_expected=True),
    OnlineObservationField("inside_conflict_zone", "bool", 0.0, 1.0, "VehicleState.inside_target_junction", "identity", True),
    OnlineObservationField("movement_id_code", "index", 0.0, 11.0, "VehicleRegistry.movement_id", always_expected=True),
    OnlineObservationField("approach_code", "index", 0.0, 3.0, "VehicleRegistry.approach", always_expected=True),
    OnlineObservationField("turn_code", "index", 0.0, 2.0, "VehicleRegistry.turn", always_expected=True),
    OnlineObservationField("leader_exists", "bool", 0.0, 1.0, "libsumo.vehicle.getLeader", "identity", True),
    OnlineObservationField("leader_gap", "m", 0.0, 120.0, "libsumo.vehicle.getLeader"),
    OnlineObservationField("leader_speed", "m/s", 0.0, 30.0, "libsumo.vehicle.getSpeed(leader_id)"),
    OnlineObservationField("relative_speed", "m/s", -30.0, 30.0, "ego_speed - leader_speed"),
    OnlineObservationField("grant_valid", "bool", 0.0, 1.0, "GrantManager.active_grant_for", "identity", True),
    OnlineObservationField("grant_remaining_time", "s", 0.0, 30.0, "Grant.valid_until - simulation_time"),
    OnlineObservationField("grant_age", "s", 0.0, 30.0, "simulation_time - Grant.issued_time"),
    OnlineObservationField("current_phase_age", "s", 0.0, 120.0, "RuleController.roadside.phase_started_at", always_expected=True),
    OnlineObservationField("conflict_zone_occupancy", "bool", 0.0, 1.0, "OnlineRiskFeatureExtractor.current_conflict_occupancy", "identity", True),
    OnlineObservationField("nearest_conflicting_vehicle_exists", "bool", 0.0, 1.0, "OnlineRiskFeatureExtractor.nearest_conflict", "identity", True),
    OnlineObservationField("nearest_conflicting_vehicle_distance", "m", 0.0, 120.0, "OnlineRiskFeatureExtractor.nearest_conflict"),
    OnlineObservationField("nearest_conflicting_vehicle_speed", "m/s", 0.0, 30.0, "OnlineRiskFeatureExtractor.nearest_conflict"),
    OnlineObservationField("predicted_ttc", "s", 0.0, 20.0, "OnlineRiskFeatureExtractor.ttc_current_state"),
    OnlineObservationField("predicted_pet", "s", 0.0, 20.0, "OnlineRiskFeatureExtractor.pet_current_state"),
    OnlineObservationField("downstream_available", "bool", 0.0, 1.0, "DownstreamFeatureExtractor.target_exit_space", "identity", True),
    OnlineObservationField("downstream_space", "m", 0.0, 120.0, "DownstreamFeatureExtractor.target_exit_space", always_expected=True),
    OnlineObservationField("downstream_vehicle_count", "count", 0.0, 50.0, "DownstreamFeatureExtractor.target_exit_space", always_expected=True),
    OnlineObservationField("nearest_downstream_vehicle_gap", "m", 0.0, 120.0, "DownstreamFeatureExtractor.target_exit_space"),
    OnlineObservationField("current_control_mode_code", "index", 0.0, 2.0, "ICVGate.ControlDecision", always_expected=True),
    OnlineObservationField("previous_tactical_action_code", "index", 0.0, 1.0, "VehicleAgentHistory.previous_tactical_action"),
    OnlineObservationField("previous_motion_action_code", "index", 0.0, 3.0, "VehicleAgentHistory.previous_motion_action"),
)


@dataclass(frozen=True)
class OnlineVehicleObservation:
    values: dict[str, float]
    valid_mask: dict[str, int]
    missing_reason: dict[str, str]
    metadata: dict[str, Any]

    def __post_init__(self) -> None:
        expected = {field.name for field in ONLINE_OBSERVATION_FIELDS}
        if set(self.values) != expected or set(self.valid_mask) != expected or set(self.missing_reason) != expected:
            raise ValueError("Online observation values, mask and missing_reason must match the fixed field spec.")
        for name, value in self.values.items():
            if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise ValueError(f"Online observation value is not finite: {name}={value!r}")
        for name, valid in self.valid_mask.items():
            if valid not in (0, 1):
                raise ValueError(f"valid_mask must be 0/1 for {name}")
            reason = self.missing_reason[name]
            if valid and reason != "":
                raise ValueError(f"Valid field {name} must not have a missing reason.")
            if not valid and reason not in SEMANTIC_MISSING_REASONS | UNEXPECTED_MISSING_REASONS:
                raise ValueError(f"Invalid missing reason for {name}: {reason}")

    @property
    def value_dimension(self) -> int:
        return len(ONLINE_OBSERVATION_FIELDS)

    @property
    def array_dimension(self) -> int:
        return len(ONLINE_OBSERVATION_FIELDS) * 2

    @property
    def semantic_missing_count(self) -> int:
        return sum(reason in SEMANTIC_MISSING_REASONS for reason in self.missing_reason.values())

    @property
    def unexpected_missing_count(self) -> int:
        return sum(reason in UNEXPECTED_MISSING_REASONS for reason in self.missing_reason.values())

    @property
    def observation_source_status(self) -> str:
        return "ok" if self.unexpected_missing_count == 0 else "unexpected_missing"

    def to_array(self, *, include_mask: bool = True, normalized: bool = True) -> list[float]:
        values = [self._value(field, normalized=normalized) for field in ONLINE_OBSERVATION_FIELDS]
        if include_mask:
            values.extend(float(self.valid_mask[field.name]) for field in ONLINE_OBSERVATION_FIELDS)
        return values

    def to_dict(self) -> dict[str, Any]:
        return {
            "values": dict(self.values),
            "valid_mask": dict(self.valid_mask),
            "missing_reason": dict(self.missing_reason),
            "metadata": dict(self.metadata),
        }

    def _value(self, field: OnlineObservationField, *, normalized: bool) -> float:
        raw = self.values[field.name]
        if not normalized or field.normalization == "identity":
            return raw
        clipped = min(max(raw, field.lower), field.upper)
        span = field.upper - field.lower
        return 0.0 if span <= 0 else (clipped - field.lower) / span


def online_observation_spec() -> dict[str, Any]:
    return {
        "observation_version": "v2_online_current_state",
        "field_order": [field.name for field in ONLINE_OBSERVATION_FIELDS],
        "value_dimension": len(ONLINE_OBSERVATION_FIELDS),
        "array_dimension_with_mask": len(ONLINE_OBSERVATION_FIELDS) * 2,
        "missing_reasons": sorted(SEMANTIC_MISSING_REASONS | UNEXPECTED_MISSING_REASONS),
        "semantic_missing_reasons": sorted(SEMANTIC_MISSING_REASONS),
        "unexpected_missing_reasons": sorted(UNEXPECTED_MISSING_REASONS),
        "no_future_information": True,
        "built_before_action": True,
        "fields": [field.to_dict() for field in ONLINE_OBSERVATION_FIELDS],
    }


def write_online_observation_spec(path: Path) -> dict[str, Any]:
    spec = online_observation_spec()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(spec, indent=2, ensure_ascii=False), encoding="utf-8")
    return spec


def write_observation_source_map(path: Path) -> dict[str, str]:
    source_map = {field.name: field.source for field in ONLINE_OBSERVATION_FIELDS}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(source_map, indent=2, ensure_ascii=False), encoding="utf-8")
    return source_map


def make_online_observation(values: dict[str, float | None], missing_reason: dict[str, str], metadata: dict[str, Any]) -> OnlineVehicleObservation:
    completed_values: dict[str, float] = {}
    valid_mask: dict[str, int] = {}
    completed_reasons: dict[str, str] = {}
    for field in ONLINE_OBSERVATION_FIELDS:
        value = values.get(field.name)
        if value is None or not math.isfinite(float(value)):
            completed_values[field.name] = 0.0
            valid_mask[field.name] = 0
            completed_reasons[field.name] = missing_reason.get(field.name) or ("source_unavailable" if field.always_expected else "not_applicable")
        else:
            completed_values[field.name] = float(value)
            valid_mask[field.name] = 1
            completed_reasons[field.name] = ""
    return OnlineVehicleObservation(completed_values, valid_mask, completed_reasons, metadata)

