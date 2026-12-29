from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any


MOTION_ACTIONS = ("ACCELERATE", "KEEP", "DECELERATE", "STOP")


@dataclass(frozen=True)
class DreamerMotionResult:
    vehicle_id: str
    requested_action: str
    applied: bool
    target_speed: float | None
    fallback_required: bool
    reason_code: str


class DreamerMotionController:
    """Execute a reviewed discrete motion action within physical bounds."""

    def __init__(
        self,
        *,
        decision_interval: float,
        maximum_acceleration: float = 3.0,
        maximum_deceleration: float = -6.0,
    ) -> None:
        if decision_interval <= 0.0 or maximum_acceleration <= 0.0 or maximum_deceleration >= 0.0:
            raise ValueError("Dreamer motion dynamics configuration is invalid.")
        self.decision_interval = float(decision_interval)
        self.maximum_acceleration = float(maximum_acceleration)
        self.maximum_deceleration = float(maximum_deceleration)
        self.call_count = 0

    def apply(
        self,
        libsumo: Any,
        *,
        vehicle_id: str,
        motion_action: str,
        speed_limit: float,
        downstream_available: bool,
        leader_gap: float | None,
        minimum_leader_gap: float,
        delegate_leader_gap_to_sumo: bool = False,
        reference_speed: float | None = None,
    ) -> DreamerMotionResult:
        self.call_count += 1
        if motion_action not in MOTION_ACTIONS:
            raise ValueError(f"Unsupported Dreamer motion action: {motion_action}")
        if not math.isfinite(speed_limit) or speed_limit <= 0.0:
            raise ValueError("speed_limit must be finite and positive.")
        if not downstream_available:
            return DreamerMotionResult(vehicle_id, motion_action, False, None, True, "downstream_blocked")
        if (
            not delegate_leader_gap_to_sumo
            and leader_gap is not None
            and leader_gap < minimum_leader_gap
        ):
            return DreamerMotionResult(vehicle_id, motion_action, False, None, True, "leader_gap")
        current_speed = max(0.0, float(libsumo.vehicle.getSpeed(vehicle_id)))
        if reference_speed is not None and (
            not math.isfinite(reference_speed) or reference_speed < 0.0
        ):
            raise ValueError("reference_speed must be finite and non-negative.")
        motion_reference = (
            current_speed if reference_speed is None else float(reference_speed)
        )
        if motion_action == "ACCELERATE":
            desired_speed = max(current_speed, motion_reference) + (
                self.maximum_acceleration * self.decision_interval
            )
        elif motion_action == "KEEP":
            desired_speed = motion_reference
        elif motion_action == "DECELERATE":
            desired_speed = min(current_speed, motion_reference) + (
                self.maximum_deceleration * self.decision_interval
            )
        else:
            desired_speed = 0.0
        lower_bound = max(
            0.0,
            current_speed + self.maximum_deceleration * self.decision_interval,
        )
        upper_bound = current_speed + self.maximum_acceleration * self.decision_interval
        target_speed = min(
            speed_limit,
            max(lower_bound, min(upper_bound, desired_speed)),
        )
        try:
            libsumo.vehicle.slowDown(vehicle_id, target_speed, self.decision_interval)
        except Exception as exc:
            return DreamerMotionResult(
                vehicle_id,
                motion_action,
                False,
                None,
                True,
                f"sumo_motion_command_failed:{type(exc).__name__}",
            )
        return DreamerMotionResult(
            vehicle_id,
            motion_action,
            True,
            target_speed,
            False,
            (
                (
                    "bounded_reservation_reference_action_with_sumo_leader_safety"
                    if reference_speed is not None
                    else "bounded_discrete_action_with_sumo_leader_safety"
                )
                if delegate_leader_gap_to_sumo
                and leader_gap is not None
                and leader_gap < minimum_leader_gap
                else (
                    "bounded_reservation_reference_action_applied"
                    if reference_speed is not None
                    else "bounded_discrete_action_applied"
                )
            ),
        )
