from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class MotionProxyDecision:
    vehicle_id: str
    applied: bool
    reason_code: str
    target_speed: float | None
    rl_action_used: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "vehicle_id": self.vehicle_id,
            "applied": self.applied,
            "reason_code": self.reason_code,
            "target_speed": self.target_speed,
            "rl_action_used": self.rl_action_used,
        }


class RuleMotionProxy:
    def __init__(self) -> None:
        self.call_count = 0

    def apply(
        self,
        libsumo: Any,
        *,
        vehicle_id: str,
        grant_valid: bool,
        tactical_enter: bool,
        safety_enter_allowed: bool,
        speed_limit: float,
        downstream_available: bool,
        leader_gap: float | None,
        minimum_leader_gap: float = 6.0,
        target_speed: float | None = None,
        control_interval: float = 0.2,
    ) -> MotionProxyDecision:
        self.call_count += 1
        if not grant_valid or not tactical_enter or not safety_enter_allowed:
            raise ValueError("RuleMotionProxy may only control granted ENTER vehicles that passed safety.")
        if not downstream_available:
            return MotionProxyDecision(vehicle_id, False, "downstream_blocked", None)
        if leader_gap is not None and leader_gap < minimum_leader_gap:
            return MotionProxyDecision(vehicle_id, False, "leader_gap", None)
        if target_speed is not None:
            bounded_target = min(float(speed_limit), max(0.0, float(target_speed)))
            try:
                libsumo.vehicle.slowDown(
                    vehicle_id, bounded_target, float(control_interval)
                )
            except Exception:
                return MotionProxyDecision(
                    vehicle_id, False, "reservation_speed_command_failed", None
                )
            return MotionProxyDecision(
                vehicle_id,
                True,
                "spatiotemporal_reservation_speed_control",
                bounded_target,
            )
        return MotionProxyDecision(vehicle_id, True, "sumo_default_longitudinal_control", speed_limit)
