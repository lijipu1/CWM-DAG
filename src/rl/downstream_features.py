from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class DownstreamFeatureResult:
    downstream_available: bool | None
    downstream_space: float | None
    downstream_vehicle_count: int | None
    nearest_downstream_vehicle_gap: float | None
    target_exit_edge: str | None
    validity: bool
    missing_reason: str


def compute_downstream_features(
    *,
    ego: dict[str, Any],
    current_states: list[dict[str, Any]],
    movement_map: dict[str, Any],
    minimum_space: float = 8.0,
    lookahead: float = 120.0,
    projection_seconds: float = 1.0,
) -> DownstreamFeatureResult:
    movement = _movement_lookup(movement_map).get(str(ego.get("movement_id", "")))
    if movement is None:
        return DownstreamFeatureResult(None, None, None, None, None, False, "source_unavailable")
    target_edge = movement["outgoing_edge"]
    target_lanes = _target_exit_lanes(movement)
    vehicles = [
        state
        for state in current_states
        if state.get("edge_id") == target_edge
        and state.get("vehicle_id") != ego.get("vehicle_id")
        and (
            not target_lanes
            or state.get("lane_id") is None
            or str(state.get("lane_id")) in target_lanes
        )
    ]
    # The ego is still on an incoming edge, so outgoing lane positions already
    # express free space from the junction exit and use a different origin.
    raw_gaps = sorted(
        max(0.0, _float(state.get("lane_position"), 0.0)) for state in vehicles
    )
    projected_gaps = sorted(
        max(0.0, _float(state.get("lane_position"), 0.0))
        + max(0.0, _float(state.get("speed"), 0.0)) * projection_seconds
        for state in vehicles
    )
    nearest_gap = raw_gaps[0] if raw_gaps else lookahead
    space = min(lookahead, projected_gaps[0] if projected_gaps else lookahead)
    return DownstreamFeatureResult(
        downstream_available=space >= minimum_space,
        downstream_space=space,
        downstream_vehicle_count=len(vehicles),
        nearest_downstream_vehicle_gap=nearest_gap if vehicles else None,
        target_exit_edge=target_edge,
        validity=True,
        missing_reason="" if vehicles else "not_applicable",
    )


def _movement_lookup(movement_map: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {item.get("movement"): item for item in movement_map.get("movements", [])}


def _target_exit_lanes(movement: dict[str, Any]) -> frozenset[str]:
    connected = frozenset(
        str(item.get("to_lane", ""))
        for item in movement.get("connection_lanes", ())
        if isinstance(item, dict) and item.get("to_lane")
    )
    if connected:
        return connected
    return frozenset(str(lane) for lane in movement.get("outgoing_lanes", ()) if lane)


def _float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default
