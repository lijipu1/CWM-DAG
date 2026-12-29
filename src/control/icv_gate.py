from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.control.control_mode import ControlMode, TacticalAction
from src.control.rule_tactical_policy import TacticalDecision
from src.control.safety_gate import SafetyDecision


@dataclass(frozen=True)
class ControlDecision:
    vehicle_id: str
    control_mode: ControlMode
    previous_control_mode: ControlMode | None
    grant_valid: bool
    tactical_action: TacticalAction | None
    safety_allowed: bool
    stop_constraint_active: bool
    transition_reason: str
    motion_action: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "vehicle_id": self.vehicle_id,
            "control_mode": self.control_mode.value,
            "previous_control_mode": self.previous_control_mode.value if self.previous_control_mode else None,
            "grant_valid": self.grant_valid,
            "tactical_action": self.tactical_action.value if self.tactical_action else None,
            "safety_allowed": self.safety_allowed,
            "stop_constraint_active": self.stop_constraint_active,
            "transition_reason": self.transition_reason,
            "motion_action": self.motion_action,
        }


class ICVGate:
    def decide(
        self,
        *,
        vehicle_id: str,
        grant_valid: bool,
        tactical_decision: TacticalDecision | None,
        safety_decision: SafetyDecision | None,
        inside_conflict_zone: bool,
        previous_control_mode: ControlMode | None,
        enter_control_mode: ControlMode = ControlMode.RULE_ENTER,
        motion_action: str | None = None,
    ) -> ControlDecision:
        if enter_control_mode not in {ControlMode.RULE_ENTER, ControlMode.DREAMER_ENTER}:
            raise ValueError("enter_control_mode must be an ENTER control mode.")
        if inside_conflict_zone and previous_control_mode in {
            ControlMode.RULE_ENTER,
            ControlMode.DREAMER_ENTER,
        }:
            return ControlDecision(
                vehicle_id=vehicle_id,
                control_mode=previous_control_mode,
                previous_control_mode=previous_control_mode,
                grant_valid=grant_valid,
                tactical_action=tactical_decision.tactical_action if tactical_decision else TacticalAction.ENTER,
                safety_allowed=True,
                stop_constraint_active=False,
                transition_reason="inside_conflict_zone_keep_enter",
                motion_action=motion_action,
            )
        if not grant_valid:
            return ControlDecision(
                vehicle_id=vehicle_id,
                control_mode=ControlMode.SUMO_WAIT,
                previous_control_mode=previous_control_mode,
                grant_valid=False,
                tactical_action=tactical_decision.tactical_action if tactical_decision else None,
                safety_allowed=False if safety_decision is None else safety_decision.allowed,
                stop_constraint_active=True,
                transition_reason="g_i_zero",
            )
        if tactical_decision is None or tactical_decision.tactical_action == TacticalAction.WAIT:
            return ControlDecision(
                vehicle_id=vehicle_id,
                control_mode=ControlMode.SUMO_WAIT,
                previous_control_mode=previous_control_mode,
                grant_valid=True,
                tactical_action=TacticalAction.WAIT if tactical_decision is None else tactical_decision.tactical_action,
                safety_allowed=False if safety_decision is None else safety_decision.allowed,
                stop_constraint_active=True,
                transition_reason="granted_tactical_wait",
            )
        if safety_decision is not None and safety_decision.allowed:
            return ControlDecision(
                vehicle_id=vehicle_id,
                control_mode=enter_control_mode,
                previous_control_mode=previous_control_mode,
                grant_valid=True,
                tactical_action=TacticalAction.ENTER,
                safety_allowed=True,
                stop_constraint_active=False,
                transition_reason=(
                    "granted_dreamer_enter_safety_passed"
                    if enter_control_mode is ControlMode.DREAMER_ENTER
                    else "granted_enter_safety_passed"
                ),
                motion_action=motion_action,
            )
        return ControlDecision(
            vehicle_id=vehicle_id,
            control_mode=ControlMode.SUMO_WAIT,
            previous_control_mode=previous_control_mode,
            grant_valid=True,
            tactical_action=TacticalAction.ENTER,
            safety_allowed=False,
            stop_constraint_active=True,
            transition_reason="enter_blocked_by_safety_gate",
        )
