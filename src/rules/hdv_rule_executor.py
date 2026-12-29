from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.rules.hdv_law_policy import HDVDecision
from src.rules.hdv_state import HDVState


@dataclass
class RuleExecutionState:
    stopped_vehicle_ids: set[str]


class HDVRuleExecutor:
    def __init__(self) -> None:
        self.state = RuleExecutionState(stopped_vehicle_ids=set())

    def apply(self, libsumo: Any, state: HDVState, decision: HDVDecision) -> None:
        if decision.action == "FOLLOW":
            return
        if decision.action in {"YIELD", "STOP"}:
            self._set_stop_before_line(libsumo, state)
            return
        if decision.action == "PROCEED":
            self.release(libsumo, state.vehicle_id)

    def release(self, libsumo: Any, vehicle_id: str) -> None:
        if vehicle_id not in self.state.stopped_vehicle_ids:
            return
        try:
            libsumo.vehicle.resume(vehicle_id)
        except Exception:
            pass
        self.state.stopped_vehicle_ids.discard(vehicle_id)

    def _set_stop_before_line(self, libsumo: Any, state: HDVState) -> None:
        stop_position = _stop_position_before_line(
            libsumo,
            vehicle_id=state.vehicle_id,
            lane_id=state.lane_id,
            fallback_distance=float(state.distance_to_stop_line),
            stop_line_buffer=2.0,
            current_position=_vehicle_position(libsumo, state.vehicle_id),
        )
        try:
            libsumo.vehicle.setStop(
                state.vehicle_id,
                state.edge_id,
                pos=stop_position,
                laneIndex=_lane_index(state.lane_id),
                duration=1.0,
            )
            self.state.stopped_vehicle_ids.add(state.vehicle_id)
        except Exception:
            pass


def _lane_index(lane_id: str) -> int:
    if "_" not in lane_id:
        return 0
    try:
        return int(lane_id.rsplit("_", 1)[1])
    except ValueError:
        return 0


def _stop_position_before_line(
    libsumo: Any,
    *,
    vehicle_id: str,
    lane_id: str,
    fallback_distance: float,
    stop_line_buffer: float,
    current_position: float | None = None,
) -> float:
    try:
        lane_length = float(libsumo.lane.getLength(lane_id))
    except Exception:
        lane_length = None
    if lane_length is not None and lane_length > 0:
        desired = max(0.0, lane_length - stop_line_buffer)
        if current_position is not None and current_position >= desired:
            lane_end_guard = max(0.0, lane_length - 0.01)
            return min(max(current_position + 0.05, desired), lane_end_guard)
        return desired
    return max(0.0, fallback_distance - stop_line_buffer)


def _vehicle_position(libsumo: Any, vehicle_id: str) -> float | None:
    try:
        return float(libsumo.vehicle.getLanePosition(vehicle_id))
    except Exception:
        return None
