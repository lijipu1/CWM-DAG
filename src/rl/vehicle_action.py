from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any


class VehicleTacticalAction(str, Enum):
    WAIT = "WAIT"
    ENTER = "ENTER"


class VehicleMotionAction(str, Enum):
    ACCELERATE = "ACCELERATE"
    KEEP = "KEEP"
    DECELERATE = "DECELERATE"
    STOP = "STOP"


@dataclass(frozen=True)
class VehicleAction:
    tactical_action: VehicleTacticalAction | None
    motion_action: VehicleMotionAction | None = None
    safety_denied: bool = False

    def __post_init__(self) -> None:
        if self.tactical_action == VehicleTacticalAction.WAIT and self.motion_action is not None:
            raise ValueError("WAIT samples must not carry a motion action.")
        if self.safety_denied and self.motion_action is not None:
            raise ValueError("Safety-denied ENTER samples must not carry a motion action.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "tactical_action": self.tactical_action.value if self.tactical_action else None,
            "motion_action": self.motion_action.value if self.motion_action else None,
            "safety_denied": self.safety_denied,
        }


def derive_motion_action(current_speed: float, next_speed: float | None, *, stopped_threshold: float = 0.1) -> VehicleMotionAction:
    if next_speed is None:
        return VehicleMotionAction.KEEP
    delta = next_speed - current_speed
    if next_speed <= stopped_threshold:
        return VehicleMotionAction.STOP
    if delta > 0.2:
        return VehicleMotionAction.ACCELERATE
    if delta < -0.2:
        return VehicleMotionAction.DECELERATE
    return VehicleMotionAction.KEEP


def parse_tactical_action(value: str | None) -> VehicleTacticalAction | None:
    if value in (None, ""):
        return None
    return VehicleTacticalAction(value)


def parse_motion_action(value: str | None) -> VehicleMotionAction | None:
    if value in (None, ""):
        return None
    return VehicleMotionAction(value)

