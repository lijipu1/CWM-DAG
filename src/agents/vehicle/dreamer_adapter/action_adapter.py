from __future__ import annotations

from dataclasses import dataclass


TACTICAL_ACTIONS = ("WAIT", "ENTER")
MOTION_ACTIONS = ("ACCELERATE", "KEEP", "DECELERATE", "STOP")


@dataclass(frozen=True)
class DreamerActionDecision:
    actor_call_allowed: bool
    tactical_mask: tuple[int, int]
    motion_mask: tuple[int, int, int, int]
    control_mode_if_wait: str
    reason: str


@dataclass(frozen=True)
class DreamerActionAdapter:
    safety_gate_external: bool = True

    def masks_for_vehicle(
        self,
        *,
        vehicle_type: str,
        grant_valid: bool,
        safety_allowed: bool = True,
        inside_conflict_zone: bool = False,
        execution_right: bool = False,
    ) -> DreamerActionDecision:
        if vehicle_type == "HDV":
            return DreamerActionDecision(False, (0, 0), (0, 0, 0, 0), "NO_AGENT", "hdv_no_dreamer_actor")
        if not grant_valid:
            return DreamerActionDecision(False, (0, 0), (0, 0, 0, 0), "SUMO_WAIT", "ungranted_icv_no_actor")
        if inside_conflict_zone or execution_right:
            return DreamerActionDecision(
                True,
                (0, 1),
                (1, 1, 1, 1),
                "RULE_ENTER",
                (
                    "inside_conflict_zone_no_normal_wait"
                    if inside_conflict_zone
                    else "crossing_commitment_no_wait"
                ),
            )
        if not safety_allowed:
            return DreamerActionDecision(True, (1, 1), (0, 0, 0, 0), "SUMO_WAIT", "safety_gate_denied_motion")
        return DreamerActionDecision(True, (1, 1), (1, 1, 1, 1), "SUMO_WAIT", "authorized_icv")

    def validate_requested_action(
        self,
        *,
        decision: DreamerActionDecision,
        tactical_action: str,
        motion_action: str | None,
    ) -> dict[str, object]:
        if tactical_action not in TACTICAL_ACTIONS:
            raise ValueError(f"Unknown tactical action: {tactical_action}")
        if motion_action is not None and motion_action not in MOTION_ACTIONS:
            raise ValueError(f"Unknown motion action: {motion_action}")
        tactical_index = TACTICAL_ACTIONS.index(tactical_action)
        if not decision.actor_call_allowed or decision.tactical_mask[tactical_index] == 0:
            return {"accepted": False, "control_mode": decision.control_mode_if_wait, "motion_action": None, "reason": decision.reason}
        if tactical_action == "WAIT":
            return {"accepted": True, "control_mode": "SUMO_WAIT", "motion_action": None, "reason": "wait_has_no_motion_action"}
        if not any(decision.motion_mask):
            return {"accepted": False, "control_mode": "SUMO_WAIT", "motion_action": None, "reason": decision.reason}
        if motion_action is None:
            return {"accepted": False, "control_mode": "SUMO_WAIT", "motion_action": None, "reason": "missing_motion_action_for_enter"}
        return {"accepted": True, "control_mode": "RULE_ENTER", "motion_action": motion_action, "reason": "enter_motion_allowed"}
