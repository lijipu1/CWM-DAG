from __future__ import annotations

from enum import Enum


class ControlMode(str, Enum):
    SUMO_WAIT = "SUMO_WAIT"
    SUMO_NATIVE = "SUMO_NATIVE"
    RULE_ENTER = "RULE_ENTER"
    DREAMER_ENTER = "DREAMER_ENTER"


class TacticalAction(str, Enum):
    ENTER = "ENTER"
    WAIT = "WAIT"
