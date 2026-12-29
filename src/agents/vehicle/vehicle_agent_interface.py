from __future__ import annotations

from dataclasses import dataclass
from random import Random
from typing import Protocol

from src.rl.action_mask import ActionMask, MOTION_ORDER, TACTICAL_ORDER, validate_action
from src.rl.vehicle_action import VehicleAction, VehicleMotionAction, VehicleTacticalAction


@dataclass(frozen=True)
class VehicleAgentDecision:
    vehicle_id: str
    tactical_action: VehicleTacticalAction | None
    motion_action: VehicleMotionAction | None
    source: str

    def as_action(self) -> VehicleAction:
        return VehicleAction(self.tactical_action, self.motion_action)


class VehicleAgentPolicy(Protocol):
    def decide(self, *, vehicle_id: str, observation: dict, action_mask: ActionMask) -> VehicleAgentDecision:
        ...


class RuleVehiclePolicyAdapter:
    """Adapts M7.5 rule-control log decisions to the M8A vehicle-agent interface."""

    def decide(self, *, vehicle_id: str, observation: dict, action_mask: ActionMask) -> VehicleAgentDecision:
        row = observation.get("source_control_row", {}) if isinstance(observation, dict) else {}
        control_mode = row.get("control_mode")
        tactical = row.get("tactical_action") or None
        motion = row.get("motion_action") or None
        if control_mode == "RULE_ENTER":
            tactical_action = VehicleTacticalAction.ENTER
            motion_action = VehicleMotionAction(motion) if motion else VehicleMotionAction.KEEP
        elif tactical == "WAIT" or control_mode == "SUMO_WAIT":
            tactical_action = VehicleTacticalAction.WAIT
            motion_action = None
        else:
            tactical_action = VehicleTacticalAction(tactical) if tactical else None
            motion_action = VehicleMotionAction(motion) if motion else None
        decision = VehicleAgentDecision(vehicle_id, tactical_action, motion_action, "rule_policy_adapter")
        validate_action(decision.as_action(), action_mask)
        return decision


class RandomValidVehiclePolicy:
    def __init__(self, seed: int = 0):
        self.rng = Random(seed)

    def decide(self, *, vehicle_id: str, observation: dict, action_mask: ActionMask) -> VehicleAgentDecision:
        tactical_choices = [action for action, allowed in zip(TACTICAL_ORDER, action_mask.tactical_mask) if allowed]
        if not tactical_choices:
            decision = VehicleAgentDecision(vehicle_id, None, None, "random_valid_policy")
            validate_action(decision.as_action(), action_mask)
            return decision
        tactical = self.rng.choice(tactical_choices)
        motion = None
        if tactical == VehicleTacticalAction.ENTER and action_mask.motion_enabled:
            motion_choices = [action for action, allowed in zip(MOTION_ORDER, action_mask.motion_mask) if allowed]
            motion = self.rng.choice(motion_choices)
        decision = VehicleAgentDecision(vehicle_id, tactical, motion, "random_valid_policy")
        validate_action(decision.as_action(), action_mask)
        return decision

