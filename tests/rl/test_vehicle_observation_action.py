from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.agents.vehicle.vehicle_agent_interface import RandomValidVehiclePolicy
from src.rl.action_mask import build_action_mask, validate_action
from src.rl.vehicle_action import VehicleAction, VehicleMotionAction, VehicleTacticalAction
from src.rl.vehicle_observation import build_observation, empty_observation


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_vehicle_observation_dimension_fixed() -> None:
    observation = empty_observation()
    assert observation.value_dimension == 27
    assert observation.array_dimension == 54
    assert len(observation.to_array(include_mask=True)) == 54


def test_observation_spec_matches_array() -> None:
    spec = json.loads((PROJECT_ROOT / "outputs" / "vehicle_rl_preparation" / "observation_spec.json").read_text(encoding="utf-8"))
    observation = build_observation(
        trajectory_row={"speed": "3", "acceleration": "0", "lane_position": "10", "inside_target_junction": "False", "movement_id": "E_L", "approach": "E", "turn": "L"},
        control_row={"movement_id": "E_L", "grant_valid": "True", "control_mode": "SUMO_WAIT"},
        safety_row={"failed_checks": "[]", "conflicting_vehicle_ids": "[]"},
        phase_row={"current_phase_age": "5"},
    )
    assert spec["field_order"] == list(observation.values)
    assert spec["array_dimension_with_mask"] == len(observation.to_array())


def test_observation_has_no_future_information() -> None:
    spec = json.loads((PROJECT_ROOT / "outputs" / "vehicle_rl_preparation" / "observation_spec.json").read_text(encoding="utf-8"))
    assert spec["no_future_information"] is True
    assert spec["no_pending_rule_action"] is True
    assert not any("next_" in name or "future" in name for name in spec["field_order"])


def test_ungranted_icv_has_no_agent_action() -> None:
    mask = build_action_mask(vehicle_type="ICV", grant_valid=False, safety_allowed=False, inside_conflict_zone=False)
    decision = RandomValidVehiclePolicy(seed=1).decide(vehicle_id="icv", observation={}, action_mask=mask)
    assert decision.tactical_action is None
    assert mask.tactical_mask == (0, 0)
    assert mask.motion_mask == (0, 0, 0, 0)


def test_hdv_has_no_agent_action() -> None:
    mask = build_action_mask(vehicle_type="HDV", grant_valid=True, safety_allowed=True, inside_conflict_zone=False)
    assert mask.tactical_mask == (0, 0)
    assert mask.motion_mask == (0, 0, 0, 0)


def test_wait_action_has_no_motion_action() -> None:
    assert VehicleAction(VehicleTacticalAction.WAIT, None).motion_action is None
    with pytest.raises(ValueError):
        VehicleAction(VehicleTacticalAction.WAIT, VehicleMotionAction.KEEP)


def test_wait_motion_mask_is_zero() -> None:
    mask = build_action_mask(vehicle_type="ICV", grant_valid=True, safety_allowed=False, inside_conflict_zone=False, tactical_action="WAIT")
    assert mask.motion_mask == (0, 0, 0, 0)


def test_enter_motion_mask_requires_safety() -> None:
    denied = build_action_mask(vehicle_type="ICV", grant_valid=True, safety_allowed=False, inside_conflict_zone=False, tactical_action="ENTER")
    allowed = build_action_mask(vehicle_type="ICV", grant_valid=True, safety_allowed=True, inside_conflict_zone=False, tactical_action="ENTER")
    assert denied.motion_mask == (0, 0, 0, 0)
    assert allowed.motion_mask == (1, 1, 1, 1)


def test_inside_vehicle_cannot_choose_normal_wait() -> None:
    mask = build_action_mask(vehicle_type="ICV", grant_valid=True, safety_allowed=True, inside_conflict_zone=True, tactical_action="ENTER")
    with pytest.raises(ValueError):
        validate_action(VehicleAction(VehicleTacticalAction.WAIT), mask)

