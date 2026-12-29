from __future__ import annotations

from dataclasses import asdict, dataclass, is_dataclass, replace
from enum import Enum
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from src.control.safety_gate import SafetyContext
from src.env.safety_checker import HierarchicalSafetyChecker, VehicleSafetyResult
from src.models.dreamerv3_rs import DreamerV3RoadsideAgent, RoadsideControlDecision
from src.models.dreamerv3_vehicle import DreamerV3VehicleAgent, VehicleControlDecision
from src.models.vlm_planner import VLMGuidance
from src.phase.grant_manager import Grant
from src.phase.icv_request import ICVRequest


class HierarchicalControlMode(str, Enum):
    RULE_ONLY = "RULE_ONLY"
    SHADOW = "SHADOW"
    ONLINE = "ONLINE"


@dataclass(frozen=True)
class RoadsideShadowInput:
    simulation_time: float
    rule_selected_phase_id: str
    rssm_latent: np.ndarray
    requests: Sequence[ICVRequest]
    hdv_states: Sequence[Any]
    occupied_movements: set[str]
    current_phase_id: str | None
    current_phase_age: float
    minimum_hold_time: float
    clearance_required: bool
    guidance: VLMGuidance
    seed: int


@dataclass(frozen=True)
class VehicleShadowInput:
    simulation_time: float
    vehicle_id: str
    vehicle_type: str
    rule_control_mode: str
    request: ICVRequest
    grant: Grant | None
    safety_context: SafetyContext
    vehicle_latent: np.ndarray
    roadside_latent_context: np.ndarray
    execution_right: bool = False


@dataclass(frozen=True)
class RoadsideOverlayDecision:
    executed_phase_id: str
    shadow_phase_id: str | None
    shadow_decision: RoadsideControlDecision | None
    model_error: str | None
    execution_source: str = "m7_5_rule_controller"


@dataclass(frozen=True)
class VehicleOverlayDecision:
    executed_control_mode: str
    shadow_policy_decision: VehicleControlDecision | None
    shadow_safety_decision: VehicleSafetyResult | None
    model_error: str | None
    executed_motion_action: str | None = None
    execution_source: str = "m7_5_rule_controller"


class HierarchicalControlOverlay:
    """Audited model selector; command execution remains in RuleController."""

    def __init__(
        self,
        *,
        mode: HierarchicalControlMode,
        output_dir: Path,
        roadside_agent: DreamerV3RoadsideAgent | None = None,
        vehicle_agent: DreamerV3VehicleAgent | None = None,
        safety_checker: HierarchicalSafetyChecker | None = None,
        online_gate: Mapping[str, Any] | None = None,
    ) -> None:
        if mode is HierarchicalControlMode.ONLINE and (
            not online_gate or not bool(online_gate.get("ready_for_online_control"))
        ):
            raise RuntimeError("Online hierarchical control is blocked until an explicit reviewed gate passes.")
        if mode in {HierarchicalControlMode.SHADOW, HierarchicalControlMode.ONLINE} and not (
            roadside_agent and vehicle_agent and safety_checker
        ):
            raise ValueError("Shadow/online mode requires Roadside, Vehicle, and Safety components.")
        self.mode = mode
        self.roadside_agent = roadside_agent
        self.vehicle_agent = vehicle_agent
        self.safety_checker = safety_checker
        self.vehicle_online_enabled = not bool(
            online_gate and online_gate.get("reservation_only_diagnostic")
        )
        self.reservation_shadow_only = bool(
            online_gate and online_gate.get("reservation_shadow_only")
        )
        self.vehicle_starvation_enter_seconds = float(
            (online_gate or {}).get("vehicle_starvation_enter_seconds", math.inf)
        )
        self.vehicle_safe_grant_enter_seconds = float(
            (online_gate or {}).get("vehicle_safe_grant_enter_seconds", 0.6)
        )
        self.vehicle_startup_acceleration_speed_threshold = float(
            (online_gate or {}).get(
                "vehicle_startup_acceleration_speed_threshold", 2.0
            )
        )
        if self.vehicle_starvation_enter_seconds <= 0.0:
            raise ValueError("Vehicle starvation override threshold must be positive.")
        if self.vehicle_safe_grant_enter_seconds <= 0.0:
            raise ValueError("Vehicle safe-grant entry threshold must be positive.")
        if self.vehicle_startup_acceleration_speed_threshold <= 0.0:
            raise ValueError(
                "Vehicle startup acceleration speed threshold must be positive."
            )
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.audit_path = self.output_dir / "hierarchical_shadow_decisions.jsonl"
        self.model_error_count = 0
        self.shadow_evaluation_count = 0
        self.sumo_command_count = 0
        self.vehicle_authorized_age_force_enter_count = 0
        self.vehicle_safe_grant_force_enter_count = 0
        self.vehicle_startup_acceleration_override_count = 0

    def evaluate_roadside(self, item: RoadsideShadowInput) -> RoadsideOverlayDecision:
        if self.mode is HierarchicalControlMode.RULE_ONLY:
            return RoadsideOverlayDecision(item.rule_selected_phase_id, None, None, None)
        assert self.roadside_agent is not None
        try:
            shadow = self.roadside_agent.decide(
                rssm_latent=item.rssm_latent,
                requests=item.requests,
                hdv_states=item.hdv_states,
                occupied_movements=item.occupied_movements,
                current_phase_id=item.current_phase_id,
                current_phase_age=item.current_phase_age,
                minimum_hold_time=item.minimum_hold_time,
                clearance_required=item.clearance_required,
                guidance=item.guidance,
                seed=item.seed,
            )
            decision = RoadsideOverlayDecision(
                executed_phase_id=(
                    shadow.selected_phase_id
                    if self.mode is HierarchicalControlMode.ONLINE
                    else item.rule_selected_phase_id
                ),
                shadow_phase_id=shadow.selected_phase_id,
                shadow_decision=shadow,
                model_error=None,
                execution_source=(
                    "dreamerv3_rs_after_hard_filters"
                    if self.mode is HierarchicalControlMode.ONLINE
                    else "m7_5_rule_controller"
                ),
            )
        except Exception as exc:
            self.model_error_count += 1
            decision = RoadsideOverlayDecision(
                executed_phase_id=item.rule_selected_phase_id,
                shadow_phase_id=None,
                shadow_decision=None,
                model_error=f"{type(exc).__name__}: {exc}",
            )
        self.shadow_evaluation_count += 1
        self._append("roadside", item.simulation_time, decision)
        return decision

    def evaluate_vehicle(self, item: VehicleShadowInput) -> VehicleOverlayDecision:
        if self.mode is HierarchicalControlMode.RULE_ONLY:
            return VehicleOverlayDecision(item.rule_control_mode, None, None, None)
        if (
            self.mode is HierarchicalControlMode.ONLINE
            and not self.vehicle_online_enabled
        ):
            return VehicleOverlayDecision(
                item.rule_control_mode,
                None,
                None,
                None,
                execution_source="reservation_only_diagnostic_rule_vehicle",
            )
        assert self.vehicle_agent is not None and self.safety_checker is not None
        try:
            preliminary = self.safety_checker.gate.evaluate(
                request=item.request,
                grant=item.grant,
                simulation_time=item.simulation_time,
                context=item.safety_context,
            )
            authorized_age = max(
                float(item.request.waiting_time),
                (
                    max(
                        0.0,
                        float(item.simulation_time)
                        - float(item.grant.issued_time),
                    )
                    if item.grant is not None
                    else 0.0
                ),
            )
            grant_age = (
                max(
                    0.0,
                    float(item.simulation_time) - float(item.grant.issued_time),
                )
                if item.grant is not None
                else 0.0
            )
            force_safe_grant_enter = bool(
                self.mode is HierarchicalControlMode.ONLINE
                and preliminary.allowed
                and item.grant is not None
                and item.grant.valid_at(item.simulation_time)
                and grant_age >= self.vehicle_safe_grant_enter_seconds
            )
            force_starvation_enter = bool(
                self.mode is HierarchicalControlMode.ONLINE
                and preliminary.allowed
                and item.grant is not None
                and item.grant.valid_at(item.simulation_time)
                and authorized_age >= self.vehicle_starvation_enter_seconds
            )
            force_safe_enter = force_safe_grant_enter or force_starvation_enter
            force_safe_enter_reason = (
                "authorized_safe_grant_enter_override"
                if force_safe_grant_enter
                else "authorized_starvation_enter_override"
            )
            policy = self.vehicle_agent.decide(
                vehicle_type=item.vehicle_type,
                grant_valid=(
                    item.execution_right
                    or bool(item.grant and item.grant.valid_at(item.simulation_time))
                ),
                safety_allowed=preliminary.allowed,
                inside_conflict_zone=item.request.inside_conflict_zone,
                execution_right=item.execution_right,
                vehicle_latent=item.vehicle_latent,
                roadside_latent_context=item.roadside_latent_context,
                force_safe_enter=force_safe_enter,
                force_safe_enter_reason=force_safe_enter_reason,
            )
            if (
                force_safe_enter
                and policy.tactical_action == "ENTER"
                and item.request.speed
                < self.vehicle_startup_acceleration_speed_threshold
                and policy.motion_action != "ACCELERATE"
            ):
                # A tactical liveness override must also produce forward
                # motion. KEEP from rest otherwise recreates a virtual red.
                policy = replace(policy, motion_action="ACCELERATE")
                self.vehicle_startup_acceleration_override_count += 1
            if policy.reason_code == "authorized_safe_grant_enter_override":
                self.vehicle_safe_grant_force_enter_count += 1
            elif policy.reason_code == "authorized_starvation_enter_override":
                self.vehicle_authorized_age_force_enter_count += 1
            safety = None
            if policy.actor_called and policy.tactical_action is not None:
                safety = self.safety_checker.evaluate_vehicle_action(
                    request=item.request,
                    grant=item.grant,
                    simulation_time=item.simulation_time,
                    context=item.safety_context,
                    tactical_action=policy.tactical_action,
                    motion_action=policy.motion_action,
                )
            decision = VehicleOverlayDecision(
                executed_control_mode=(
                    safety.executed_control_mode
                    if self.mode is HierarchicalControlMode.ONLINE and safety is not None
                    else item.rule_control_mode
                ),
                shadow_policy_decision=policy,
                shadow_safety_decision=safety,
                model_error=None,
                executed_motion_action=(
                    safety.executed_motion_action
                    if self.mode is HierarchicalControlMode.ONLINE and safety is not None
                    else None
                ),
                execution_source=(
                    "dreamerv3_vehicle_after_hard_gate"
                    if self.mode is HierarchicalControlMode.ONLINE and safety is not None
                    else "m7_5_rule_controller"
                ),
            )
        except Exception as exc:
            self.model_error_count += 1
            decision = VehicleOverlayDecision(
                executed_control_mode=item.rule_control_mode,
                shadow_policy_decision=None,
                shadow_safety_decision=None,
                model_error=f"{type(exc).__name__}: {exc}",
            )
        self.shadow_evaluation_count += 1
        self._append("vehicle", item.simulation_time, decision)
        return decision

    def record_reservation(self, simulation_time: float, decision: Any) -> None:
        if getattr(decision, "model_error", None) is not None:
            self.model_error_count += 1
        self.shadow_evaluation_count += 1
        self._append("reservation", simulation_time, decision)

    def audit(self) -> dict[str, Any]:
        result = {
            "mode": self.mode.value,
            "shadow_evaluation_count": self.shadow_evaluation_count,
            "shadow_model_error_count": self.model_error_count,
            "sumo_command_count": self.sumo_command_count,
            "m7_rule_decision_remains_executed": self.mode is not HierarchicalControlMode.ONLINE,
            "online_control_enabled": self.mode is HierarchicalControlMode.ONLINE,
            "commands_are_executed_by_rule_controller": True,
            "vehicle_online_enabled": self.vehicle_online_enabled,
            "vehicle_starvation_enter_seconds": self.vehicle_starvation_enter_seconds,
            "vehicle_safe_grant_enter_seconds": (
                self.vehicle_safe_grant_enter_seconds
            ),
            "vehicle_authorized_age_force_enter_count": (
                self.vehicle_authorized_age_force_enter_count
            ),
            "vehicle_safe_grant_force_enter_count": (
                self.vehicle_safe_grant_force_enter_count
            ),
            "vehicle_startup_acceleration_speed_threshold": (
                self.vehicle_startup_acceleration_speed_threshold
            ),
            "vehicle_startup_acceleration_override_count": (
                self.vehicle_startup_acceleration_override_count
            ),
            "vehicle_minimum_wait_probability": getattr(
                self.vehicle_agent, "minimum_wait_probability", 0.5
            ),
        }
        risk_backend = getattr(self.roadside_agent, "risk_backend", None)
        risk_audit = getattr(risk_backend, "audit", None)
        if callable(risk_audit):
            result.update(risk_audit())
        return result

    def _append(self, kind: str, simulation_time: float, decision: Any) -> None:
        payload = {
            "kind": kind,
            "simulation_time": float(simulation_time),
            "decision": _jsonable(decision),
        }
        with self.audit_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, sort_keys=True) + "\n")


def _jsonable(value: Any) -> Any:
    if is_dataclass(value):
        return _jsonable(asdict(value))
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Enum):
        return value.value
    return value
