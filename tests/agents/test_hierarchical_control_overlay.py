from __future__ import annotations

import numpy as np
import pytest

from src.control.hierarchical_controller import (
    HierarchicalControlMode,
    HierarchicalControlOverlay,
    RoadsideShadowInput,
    VehicleShadowInput,
)
from src.control.safety_gate import SafetyContext, SafetyGate
from src.env.safety_checker import HierarchicalSafetyChecker
from src.models.dreamerv3_rs import RoadsideControlDecision
from src.models.dreamerv3_vehicle import DreamerV3VehicleAgent, VehiclePolicyLogits
from src.models.vlm_planner import VLMGuidance
from src.phase.icv_request import ICVRequest
from src.phase.grant_manager import Grant


class _Roadside:
    def decide(self, **kwargs):
        del kwargs
        return RoadsideControlDecision("phase_shadow", {"phase_shadow": 1.0}, {}, (), "test")


class _VehiclePolicy:
    checkpoint_id = "test_vehicle"
    roadside_latent_conditioned = True

    def __init__(self) -> None:
        self.calls = 0

    def logits(self, vehicle_latent, roadside_latent_context):
        del vehicle_latent, roadside_latent_context
        self.calls += 1
        return VehiclePolicyLogits(np.asarray([0.0, 1.0]), np.asarray([1.0, 0.0, 0.0, 0.0]))


def _request() -> ICVRequest:
    return ICVRequest("icv_1", "N_S", "N", "S", "lane_0", 5.0, 1.0, 0.0, 0.0, 5.0, True, False)


def _overlay(tmp_path, policy=None) -> HierarchicalControlOverlay:
    vehicle = DreamerV3VehicleAgent(policy or _VehiclePolicy())
    checker = HierarchicalSafetyChecker(SafetyGate(), require_diffusion_risk=False)
    return HierarchicalControlOverlay(
        mode=HierarchicalControlMode.SHADOW,
        output_dir=tmp_path,
        roadside_agent=_Roadside(),
        vehicle_agent=vehicle,
        safety_checker=checker,
    )


def test_shadow_roadside_never_replaces_rule_decision(tmp_path) -> None:
    overlay = _overlay(tmp_path)
    result = overlay.evaluate_roadside(
        RoadsideShadowInput(1.0, "phase_rule", np.zeros(4), (), (), set(), None, 0.0, 1.0, False, VLMGuidance(), 7)
    )
    assert result.executed_phase_id == "phase_rule"
    assert result.shadow_phase_id == "phase_shadow"
    assert overlay.audit()["sumo_command_count"] == 0


def test_ungranted_vehicle_does_not_call_actor_and_rule_mode_executes(tmp_path) -> None:
    policy = _VehiclePolicy()
    overlay = _overlay(tmp_path, policy)
    result = overlay.evaluate_vehicle(
        VehicleShadowInput(
            1.0,
            "icv_1",
            "ICV",
            "SUMO_WAIT",
            _request(),
            None,
            SafetyContext(),
            np.zeros(4),
            np.zeros(4),
        )
    )
    assert result.executed_control_mode == "SUMO_WAIT"
    assert result.shadow_policy_decision is not None
    assert result.shadow_policy_decision.actor_called is False
    assert policy.calls == 0


def test_online_mode_is_blocked_even_with_unreviewed_request(tmp_path) -> None:
    with pytest.raises(RuntimeError, match="blocked"):
        HierarchicalControlOverlay(mode=HierarchicalControlMode.ONLINE, output_dir=tmp_path)


def test_reviewed_online_mode_executes_model_phase_and_safe_vehicle_action(tmp_path) -> None:
    policy = _VehiclePolicy()
    checker = HierarchicalSafetyChecker(SafetyGate(), require_diffusion_risk=False)
    overlay = HierarchicalControlOverlay(
        mode=HierarchicalControlMode.ONLINE,
        output_dir=tmp_path,
        roadside_agent=_Roadside(),
        vehicle_agent=DreamerV3VehicleAgent(policy),
        safety_checker=checker,
        online_gate={"ready_for_online_control": True},
    )
    roadside = overlay.evaluate_roadside(
        RoadsideShadowInput(1.0, "phase_rule", np.zeros(4), (), (), set(), None, 0.0, 1.0, False, VLMGuidance(), 7)
    )
    grant = Grant("g1", "icv_1", "N_S", "phase_shadow", 0.0, 0.0, 5.0)
    vehicle = overlay.evaluate_vehicle(
        VehicleShadowInput(
            1.0,
            "icv_1",
            "ICV",
            "RULE_ENTER",
            _request(),
            grant,
            SafetyContext(),
            np.zeros(4),
            np.zeros(4),
        )
    )
    assert roadside.executed_phase_id == "phase_shadow"
    assert vehicle.executed_control_mode == "DREAMER_ENTER"
    assert vehicle.executed_motion_action == "ACCELERATE"
    assert policy.calls == 1
    assert overlay.audit()["online_control_enabled"] is True


def test_online_safe_enter_guard_uses_grant_age_when_wait_timer_resets(
    tmp_path,
) -> None:
    class WaitPolicy(_VehiclePolicy):
        def logits(self, vehicle_latent, roadside_latent_context):
            del vehicle_latent, roadside_latent_context
            self.calls += 1
            return VehiclePolicyLogits(
                np.asarray([3.0, 1.0]),
                np.asarray([0.0, 1.0, 0.0, 0.0]),
            )

    policy = WaitPolicy()
    overlay = HierarchicalControlOverlay(
        mode=HierarchicalControlMode.ONLINE,
        output_dir=tmp_path,
        roadside_agent=_Roadside(),
        vehicle_agent=DreamerV3VehicleAgent(policy),
        safety_checker=HierarchicalSafetyChecker(
            SafetyGate(), require_diffusion_risk=False
        ),
        online_gate={
            "ready_for_online_control": True,
            "vehicle_starvation_enter_seconds": 10.0,
            "vehicle_safe_grant_enter_seconds": 15.0,
        },
    )
    request = _request()
    grant = Grant("g1", "icv_1", "N_S", "phase_shadow", 0.0, 0.0, 20.0)

    vehicle = overlay.evaluate_vehicle(
        VehicleShadowInput(
            12.0,
            "icv_1",
            "ICV",
            "RULE_ENTER",
            request,
            grant,
            SafetyContext(),
            np.zeros(4),
            np.zeros(4),
        )
    )

    assert request.waiting_time < 10.0
    assert vehicle.executed_control_mode == "DREAMER_ENTER"
    assert vehicle.shadow_policy_decision is not None
    assert (
        vehicle.shadow_policy_decision.reason_code
        == "authorized_starvation_enter_override"
    )
    assert overlay.audit()["vehicle_authorized_age_force_enter_count"] == 1


def test_online_overlay_overrides_safe_authorized_wait_without_ten_second_delay(
    tmp_path,
) -> None:
    class WaitPolicy(_VehiclePolicy):
        def logits(self, vehicle_latent, roadside_latent_context):
            del vehicle_latent, roadside_latent_context
            self.calls += 1
            return VehiclePolicyLogits(
                np.asarray([3.0, 1.0]),
                np.asarray([0.0, 1.0, 0.0, 0.0]),
            )

    overlay = HierarchicalControlOverlay(
        mode=HierarchicalControlMode.ONLINE,
        output_dir=tmp_path,
        roadside_agent=_Roadside(),
        vehicle_agent=DreamerV3VehicleAgent(WaitPolicy()),
        safety_checker=HierarchicalSafetyChecker(
            SafetyGate(), require_diffusion_risk=False
        ),
        online_gate={
            "ready_for_online_control": True,
            "vehicle_starvation_enter_seconds": 10.0,
            "vehicle_safe_grant_enter_seconds": 0.6,
        },
    )
    request = _request()
    grant = Grant("g1", "icv_1", "N_S", "phase_shadow", 0.0, 0.0, 20.0)

    vehicle = overlay.evaluate_vehicle(
        VehicleShadowInput(
            1.0,
            "icv_1",
            "ICV",
            "RULE_ENTER",
            request,
            grant,
            SafetyContext(),
            np.zeros(4),
            np.zeros(4),
        )
    )

    assert request.waiting_time < 10.0
    assert vehicle.executed_control_mode == "DREAMER_ENTER"
    assert vehicle.shadow_policy_decision is not None
    assert (
        vehicle.shadow_policy_decision.reason_code
        == "authorized_safe_grant_enter_override"
    )
    assert vehicle.executed_motion_action == "ACCELERATE"
    assert overlay.audit()["vehicle_safe_grant_force_enter_count"] == 1
    assert overlay.audit()["vehicle_startup_acceleration_override_count"] == 1
