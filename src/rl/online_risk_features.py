from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import math

from src.conflict.movement_conflict_matrix import conflicting_movements


@dataclass(frozen=True)
class RiskFeatureResult:
    conflict_zone_occupancy: bool
    nearest_conflicting_vehicle_exists: bool
    nearest_conflicting_vehicle_distance: float | None
    nearest_conflicting_vehicle_speed: float | None
    predicted_ttc: float | None
    predicted_pet: float | None
    involved_vehicle_ids: tuple[str, ...]
    involved_movements: tuple[str, ...]
    conflict_zone_id: str | None
    prediction_assumptions: tuple[str, ...]
    validity: bool
    missing_reason: str


def compute_online_risk_features(
    *,
    ego: dict[str, Any],
    current_states: list[dict[str, Any]],
    conflict_matrix: dict[str, Any],
    control_zone_distance: float = 80.0,
    clip_seconds: float = 20.0,
) -> RiskFeatureResult:
    ego_movement = str(ego.get("movement_id", ""))
    conflicts = set(conflicting_movements(conflict_matrix, ego_movement)) if ego_movement else set()
    candidates = [
        state
        for state in current_states
        if state.get("vehicle_id") != ego.get("vehicle_id")
        and state.get("movement_id") in conflicts
        and _inside_perception(state, control_zone_distance)
    ]
    if not candidates:
        return RiskFeatureResult(False, False, None, None, None, None, (), (), None, ("constant-speed-current-state",), False, "no_conflicting_vehicle")
    ego_distance = _distance_to_conflict(ego, control_zone_distance)
    nearest = min(candidates, key=lambda state: _euclidean_distance(ego, state))
    nearest_distance = _euclidean_distance(ego, nearest)
    nearest_speed = _float(nearest.get("speed"), 0.0)
    ego_speed = _float(ego.get("speed"), 0.0)
    other_distance = _distance_to_conflict(nearest, control_zone_distance)
    relative_speed = max(ego_speed - nearest_speed, 0.0)
    ttc = None if relative_speed <= 1e-6 else min(clip_seconds, nearest_distance / relative_speed)
    ego_eta = ego_distance / max(ego_speed, 0.1)
    other_eta = other_distance / max(nearest_speed, 0.1)
    pet = min(clip_seconds, abs(ego_eta - other_eta))
    occupied = any(_bool(state.get("inside_target_junction") or state.get("inside_conflict_zone")) for state in candidates)
    return RiskFeatureResult(
        conflict_zone_occupancy=occupied,
        nearest_conflicting_vehicle_exists=True,
        nearest_conflicting_vehicle_distance=min(120.0, nearest_distance),
        nearest_conflicting_vehicle_speed=min(30.0, max(0.0, nearest_speed)),
        predicted_ttc=ttc,
        predicted_pet=pet,
        involved_vehicle_ids=(str(nearest.get("vehicle_id", "")),),
        involved_movements=(str(nearest.get("movement_id", "")),),
        conflict_zone_id=f"{ego_movement}:{nearest.get('movement_id', '')}",
        prediction_assumptions=("constant-speed-current-state", "euclidean-nearest-conflict-vehicle", "no-future-trajectory"),
        validity=ttc is not None or pet is not None,
        missing_reason="" if (ttc is not None or pet is not None) else "computation_failed",
    )


def _distance_to_conflict(state: dict[str, Any], control_zone_distance: float) -> float:
    if _bool(state.get("inside_target_junction") or state.get("inside_conflict_zone")):
        return 0.0
    measured = state.get("distance_to_stop_line")
    if measured not in (None, ""):
        return max(0.0, _float(measured, control_zone_distance))
    return max(0.0, control_zone_distance - _float(state.get("lane_position"), 0.0))


def _inside_perception(state: dict[str, Any], control_zone_distance: float) -> bool:
    if _bool(state.get("inside_target_junction") or state.get("inside_conflict_zone")):
        return True
    measured = state.get("distance_to_stop_line")
    if measured in (None, ""):
        return True
    return 0.0 <= _float(measured, control_zone_distance + 1.0) <= control_zone_distance


def _euclidean_distance(a: dict[str, Any], b: dict[str, Any]) -> float:
    ax, ay = _float(a.get("x"), 0.0), _float(a.get("y"), 0.0)
    bx, by = _float(b.get("x"), 0.0), _float(b.get("y"), 0.0)
    return math.hypot(ax - bx, ay - by)


def _float(value: Any, default: float) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    return parsed if math.isfinite(parsed) else default


def _bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", "1", "yes"}
