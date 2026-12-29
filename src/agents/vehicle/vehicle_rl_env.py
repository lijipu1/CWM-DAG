from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from src.control.safety_gate import SafetyDecision
from src.rl.action_mask import ActionMask, build_action_mask, validate_action
from src.rl.vehicle_action import VehicleAction
from src.rl.vehicle_observation import VehicleObservation, empty_observation


@dataclass
class VehicleAgentState:
    vehicle_id: str
    vehicle_type: str
    grant_valid: bool = False
    safety_allowed: bool = False
    inside_conflict_zone: bool = False
    observation: VehicleObservation = field(default_factory=empty_observation)
    last_action: VehicleAction | None = None
    active_segment_id: str | None = None


class VehicleRLEnv:
    """Minimal multi-vehicle adapter for the future DreamerV3-Vehicle policy."""

    def __init__(self) -> None:
        self.agent_states: dict[str, VehicleAgentState] = {}
        self.hard_errors = {
            "unauthorized_agent_action_count": 0,
            "hdv_agent_action_count": 0,
            "invalid_action_mask_count": 0,
            "safety_gate_bypass_count": 0,
            "inside_vehicle_wait_action_count": 0,
        }

    def reset_vehicle_segment(self, state: VehicleAgentState, segment_id: str) -> None:
        state.active_segment_id = segment_id
        state.last_action = None
        self.agent_states[state.vehicle_id] = state

    def get_observation(self, vehicle_id: str) -> VehicleObservation:
        return self.agent_states[vehicle_id].observation

    def get_action_mask(self, vehicle_id: str, tactical_action: str | None = None) -> ActionMask:
        state = self.agent_states[vehicle_id]
        try:
            return build_action_mask(
                vehicle_type=state.vehicle_type,
                grant_valid=state.grant_valid,
                safety_allowed=state.safety_allowed,
                inside_conflict_zone=state.inside_conflict_zone,
                tactical_action=tactical_action,
            )
        except ValueError:
            self.hard_errors["invalid_action_mask_count"] += 1
            raise

    def apply_tactical_action(self, vehicle_id: str, action: VehicleAction, safety_decision: SafetyDecision | None = None) -> dict[str, Any]:
        state = self.agent_states[vehicle_id]
        mask = self.get_action_mask(vehicle_id, action.tactical_action.value if action.tactical_action else None)
        if state.vehicle_type != "ICV" and action.tactical_action is not None:
            self.hard_errors["hdv_agent_action_count"] += 1
        if not state.grant_valid and action.tactical_action is not None:
            self.hard_errors["unauthorized_agent_action_count"] += 1
        if safety_decision is not None and action.motion_action is not None and not safety_decision.allowed:
            self.hard_errors["safety_gate_bypass_count"] += 1
        try:
            validate_action(action, mask)
        except ValueError as exc:
            if state.inside_conflict_zone and action.tactical_action and action.tactical_action.value == "WAIT":
                self.hard_errors["inside_vehicle_wait_action_count"] += 1
            raise exc
        state.last_action = action
        return {"executed": True, "mask": mask.to_dict(), "safety_allowed": safety_decision.allowed if safety_decision else state.safety_allowed}

    def apply_motion_action(self, vehicle_id: str, action: VehicleAction) -> dict[str, Any]:
        return self.apply_tactical_action(vehicle_id, action)

    def step(self) -> dict[str, Any]:
        return {"active_agent_count": len(self.agent_states), "hard_errors": dict(self.hard_errors)}

    def end_segment(self, vehicle_id: str) -> None:
        if vehicle_id in self.agent_states:
            self.agent_states[vehicle_id].active_segment_id = None

    def close(self) -> None:
        self.agent_states.clear()
