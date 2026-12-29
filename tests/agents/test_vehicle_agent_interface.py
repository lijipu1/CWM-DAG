from __future__ import annotations

import pytest

from src.agents.vehicle.vehicle_agent_interface import RandomValidVehiclePolicy, RuleVehiclePolicyAdapter
from src.agents.vehicle.vehicle_rl_env import VehicleAgentState, VehicleRLEnv
from src.control.safety_gate import SafetyDecision
from src.rl.action_mask import build_action_mask
from src.rl.vehicle_action import VehicleAction, VehicleMotionAction, VehicleTacticalAction


def test_rule_policy_adapter_matches_rule_baseline() -> None:
    mask = build_action_mask(vehicle_type="ICV", grant_valid=True, safety_allowed=True, inside_conflict_zone=False, tactical_action="ENTER")
    decision = RuleVehiclePolicyAdapter().decide(
        vehicle_id="veh",
        observation={"source_control_row": {"control_mode": "RULE_ENTER", "tactical_action": "ENTER", "motion_action": "KEEP"}},
        action_mask=mask,
    )
    assert decision.tactical_action == VehicleTacticalAction.ENTER
    assert decision.motion_action == VehicleMotionAction.KEEP


def test_random_policy_respects_action_mask() -> None:
    mask = build_action_mask(vehicle_type="ICV", grant_valid=True, safety_allowed=False, inside_conflict_zone=False, tactical_action="WAIT")
    for _ in range(10):
        decision = RandomValidVehiclePolicy(seed=3).decide(vehicle_id="veh", observation={}, action_mask=mask)
        assert decision.motion_action is None


def test_safety_gate_cannot_be_bypassed() -> None:
    env = VehicleRLEnv()
    env.reset_vehicle_segment(
        VehicleAgentState(vehicle_id="veh", vehicle_type="ICV", grant_valid=True, safety_allowed=False),
        "seg1",
    )
    with pytest.raises(ValueError):
        env.apply_tactical_action(
            "veh",
            VehicleAction(VehicleTacticalAction.ENTER, VehicleMotionAction.KEEP),
            SafetyDecision(False, ("ttc",), (), (), "SUMO_WAIT", ("check_ttc",)),
        )
    assert env.hard_errors["safety_gate_bypass_count"] == 1

