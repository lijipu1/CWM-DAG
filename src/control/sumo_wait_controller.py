from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any


@dataclass(frozen=True)
class StopConstraint:
    vehicle_id: str
    owner: str
    edge_id: str
    lane_id: str
    stop_position: float
    active: bool = True


@dataclass
class SUMOWaitController:
    stop_line_buffer: float = 2.0
    stop_duration: float = 1.0
    mode: str = "scheduled_stop"
    control_interval: float = 0.2
    comfortable_deceleration: float = 3.0
    maximum_creep_speed: float = 0.5
    maximum_creep_acceleration: float = 1.0
    constraints: dict[str, dict[str, StopConstraint]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.mode not in {"scheduled_stop", "kinematic_stop"}:
            raise ValueError("SUMO wait mode must be scheduled_stop or kinematic_stop")
        if self.control_interval <= 0.0 or self.comfortable_deceleration <= 0.0:
            raise ValueError("Kinematic wait parameters must be positive")
        if self.maximum_creep_speed < 0.0 or self.maximum_creep_acceleration < 0.0:
            raise ValueError("Kinematic wait creep parameters must be non-negative")

    def apply_wait(
        self,
        libsumo: Any,
        *,
        vehicle_id: str,
        edge_id: str,
        lane_id: str,
        distance_to_stop_line: float,
        owner: str = "icv_gate",
        stop_line_buffer: float | None = None,
    ) -> StopConstraint:
        effective_buffer = (
            self.stop_line_buffer
            if stop_line_buffer is None
            else float(stop_line_buffer)
        )
        if not math.isfinite(effective_buffer) or effective_buffer < 0.0:
            raise ValueError("Wait stop-line buffer must be finite and non-negative")
        stop_position = _stop_position_before_line(
            libsumo,
            vehicle_id=vehicle_id,
            lane_id=lane_id,
            fallback_distance=float(distance_to_stop_line),
            stop_line_buffer=effective_buffer,
            current_position=_vehicle_position(libsumo, vehicle_id),
        )
        constraint = StopConstraint(
            vehicle_id=vehicle_id,
            owner=owner,
            edge_id=edge_id,
            lane_id=lane_id,
            stop_position=stop_position,
        )
        self.constraints.setdefault(vehicle_id, {})[owner] = constraint
        if self.mode == "kinematic_stop":
            # Keep a centimetre of numerical headroom for repeated discrete
            # slowDown segments and SUMO's finite lane-position precision.
            remaining = max(
                0.0,
                float(distance_to_stop_line) - effective_buffer - 0.01,
            )
            try:
                try:
                    allowed_speed = max(
                        0.0,
                        float(libsumo.vehicle.getAllowedSpeed(vehicle_id)),
                    )
                except Exception:
                    allowed_speed = 13.89
                try:
                    current_speed = max(
                        0.0, float(libsumo.vehicle.getSpeed(vehicle_id))
                    )
                except Exception:
                    current_speed = allowed_speed
                braking_speed = _discrete_braking_envelope_speed(
                    remaining_distance=remaining,
                    current_speed=current_speed,
                    control_interval=self.control_interval,
                    deceleration=self.comfortable_deceleration,
                )
                comfortable_lower_bound = max(
                    0.0,
                    current_speed
                    - self.comfortable_deceleration * self.control_interval,
                )
                if current_speed <= 0.1 + 1.0e-9:
                    # A stationary queue head may creep toward the configured
                    # stop buffer, but WAIT must never launch it toward the
                    # junction at the much larger braking-envelope speed.
                    bounded_target = min(
                        braking_speed,
                        self.maximum_creep_speed,
                        current_speed
                        + self.maximum_creep_acceleration * self.control_interval,
                    )
                else:
                    # ``braking_speed`` is an upper bound, not a command.  A
                    # moving WAIT vehicle may coast or brake, never accelerate.
                    bounded_target = max(
                        comfortable_lower_bound,
                        min(current_speed, braking_speed),
                    )
                libsumo.vehicle.slowDown(
                    vehicle_id,
                    min(allowed_speed, bounded_target),
                    self.control_interval,
                )
            except Exception:
                pass
            return constraint
        try:
            libsumo.vehicle.setStop(
                vehicle_id,
                edge_id,
                pos=stop_position,
                laneIndex=_lane_index(lane_id),
                duration=self.stop_duration,
            )
        except Exception:
            pass
        return constraint

    def release(self, libsumo: Any, vehicle_id: str, *, owner: str = "icv_gate") -> None:
        owners = self.constraints.get(vehicle_id)
        if not owners or owner not in owners:
            return
        owners.pop(owner, None)
        if owners:
            return
        self.constraints.pop(vehicle_id, None)
        if self.mode == "kinematic_stop":
            try:
                libsumo.vehicle.setSpeed(vehicle_id, -1.0)
            except Exception:
                pass
            return
        try:
            stops = libsumo.vehicle.getStops(vehicle_id)
            if stops:
                libsumo.vehicle.replaceStop(vehicle_id, 0, "")
        except Exception:
            pass
        try:
            libsumo.vehicle.resume(vehicle_id)
        except Exception:
            pass

    def stop_constraint_active(self, vehicle_id: str, *, owner: str = "icv_gate") -> bool:
        return owner in self.constraints.get(vehicle_id, {})


def _discrete_braking_envelope_speed(
    *,
    remaining_distance: float,
    current_speed: float,
    control_interval: float,
    deceleration: float,
) -> float:
    """Target speed whose next linear control segment preserves a safe stop."""

    remaining = max(0.0, float(remaining_distance))
    speed = max(0.0, float(current_speed))
    interval = float(control_interval)
    decel = float(deceleration)
    if interval <= 0.0 or decel <= 0.0:
        raise ValueError("Kinematic braking parameters must be positive")
    # During SUMO slowDown the speed changes linearly from v to u. Requiring
    # dt*(v+u)/2 + u^2/(2*a) <= remaining yields this positive quadratic root.
    linear = decel * interval
    constant = decel * interval * speed - 2.0 * decel * remaining
    discriminant = max(0.0, linear * linear - 4.0 * constant)
    return max(0.0, (-linear + math.sqrt(discriminant)) / 2.0)


def discrete_stop_before_line_possible(
    *,
    distance_to_stop_line: float,
    current_speed: float,
    stop_line_buffer: float,
    control_interval: float,
    deceleration: float,
) -> bool:
    """Return whether the kinematic WAIT actuator can still stop before entry."""

    values = (
        distance_to_stop_line,
        current_speed,
        stop_line_buffer,
        control_interval,
        deceleration,
    )
    if not all(math.isfinite(float(value)) for value in values):
        return False
    if min(distance_to_stop_line, current_speed, stop_line_buffer) < 0.0:
        raise ValueError("Kinematic stopping state must be non-negative")
    if control_interval <= 0.0 or deceleration <= 0.0:
        raise ValueError("Kinematic stopping bounds must be positive")
    available = (
        distance_to_stop_line - stop_line_buffer
        if distance_to_stop_line > stop_line_buffer
        else distance_to_stop_line
    )
    next_speed = max(0.0, current_speed - deceleration * control_interval)
    controlled_segment = 0.5 * (
        current_speed + next_speed
    ) * control_interval
    remaining_braking = next_speed * next_speed / (2.0 * deceleration)
    return controlled_segment + remaining_braking <= available + 1.0e-9


def _lane_index(lane_id: str) -> int:
    try:
        return int(lane_id.rsplit("_", 1)[1])
    except (IndexError, ValueError):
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
        try:
            current_lane_id = str(libsumo.vehicle.getLaneID(vehicle_id))
        except Exception:
            current_lane_id = lane_id
        if current_lane_id != lane_id:
            current_position = None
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
