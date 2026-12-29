from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.rl.vehicle_action import VehicleAction, VehicleMotionAction, VehicleTacticalAction


TACTICAL_ORDER = (VehicleTacticalAction.WAIT, VehicleTacticalAction.ENTER)
MOTION_ORDER = (
    VehicleMotionAction.ACCELERATE,
    VehicleMotionAction.KEEP,
    VehicleMotionAction.DECELERATE,
    VehicleMotionAction.STOP,
)


@dataclass(frozen=True)
class ActionMask:
    tactical_mask: tuple[int, int]
    motion_mask: tuple[int, int, int, int]
    grant_valid: bool
    safety_allowed: bool
    inside_conflict_zone: bool = False
    reason: str = ""

    def __post_init__(self) -> None:
        if any(value not in (0, 1) for value in self.tactical_mask + self.motion_mask):
            raise ValueError("Action masks must contain only 0/1 values.")
        if not self.grant_valid and (any(self.tactical_mask) or any(self.motion_mask)):
            raise ValueError("Ungrantable vehicles must have zero action masks.")
        if any(self.motion_mask) and not self.safety_allowed:
            raise ValueError("Motion actions require SafetyGate approval.")

    @property
    def motion_enabled(self) -> bool:
        return any(self.motion_mask)

    def to_dict(self) -> dict[str, Any]:
        return {
            "tactical_mask": list(self.tactical_mask),
            "motion_mask": list(self.motion_mask),
            "grant_valid": self.grant_valid,
            "safety_allowed": self.safety_allowed,
            "inside_conflict_zone": self.inside_conflict_zone,
            "reason": self.reason,
        }


def build_action_mask(
    *,
    vehicle_type: str,
    grant_valid: bool,
    safety_allowed: bool,
    inside_conflict_zone: bool,
    tactical_action: VehicleTacticalAction | str | None = None,
) -> ActionMask:
    if vehicle_type != "ICV":
        return ActionMask((0, 0), (0, 0, 0, 0), False, False, inside_conflict_zone, "hdv_no_agent_action")
    if not grant_valid:
        return ActionMask((0, 0), (0, 0, 0, 0), False, False, inside_conflict_zone, "ungranted_icv_no_agent_action")
    tactical = _parse_tactical(tactical_action)
    if inside_conflict_zone:
        return ActionMask((0, 1), (1, 1, 1, 1), True, True, True, "inside_conflict_zone_motion_continues")
    if tactical == VehicleTacticalAction.ENTER and safety_allowed:
        return ActionMask((1, 1), (1, 1, 1, 1), True, True, False, "granted_enter_safety_passed")
    return ActionMask((1, 1), (0, 0, 0, 0), True, safety_allowed, False, "tactical_only_or_safety_denied")


def validate_action(action: VehicleAction, mask: ActionMask) -> None:
    if action.tactical_action is None:
        if any(mask.tactical_mask):
            raise ValueError("A tactical action is required when tactical mask is non-zero.")
        return
    tactical_index = TACTICAL_ORDER.index(action.tactical_action)
    if mask.tactical_mask[tactical_index] != 1:
        raise ValueError(f"Tactical action {action.tactical_action.value} is not allowed by mask {mask.tactical_mask}.")
    if mask.inside_conflict_zone and action.tactical_action == VehicleTacticalAction.WAIT:
        raise ValueError("Vehicles already inside the conflict zone cannot choose normal WAIT.")
    if action.motion_action is None:
        if action.tactical_action == VehicleTacticalAction.ENTER and mask.motion_enabled and not action.safety_denied:
            raise ValueError("ENTER with enabled motion mask requires a motion action.")
        return
    motion_index = MOTION_ORDER.index(action.motion_action)
    if mask.motion_mask[motion_index] != 1:
        raise ValueError(f"Motion action {action.motion_action.value} is not allowed by mask {mask.motion_mask}.")
    if action.tactical_action != VehicleTacticalAction.ENTER:
        raise ValueError("Motion actions are only valid for ENTER decisions.")


def _parse_tactical(value: VehicleTacticalAction | str | None) -> VehicleTacticalAction | None:
    if value is None or value == "":
        return None
    if isinstance(value, VehicleTacticalAction):
        return value
    return VehicleTacticalAction(value)

