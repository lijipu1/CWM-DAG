from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Protocol, Sequence

import numpy as np

from src.control.hierarchical_controller import (
    HierarchicalControlOverlay,
    RoadsideShadowInput,
    VehicleShadowInput,
)
from src.control.safety_gate import SafetyContext, SafetyDecision
from src.control.spatiotemporal_reservation import ReservationPlanCandidate
from src.env.state_reader import VehicleState
from src.models.vlm_planner import VLMGuidance
from src.phase.candidate_generator import CandidatePhase
from src.phase.grant_manager import Grant
from src.phase.icv_request import ICVRequest


@dataclass(frozen=True)
class RuntimeRoadsideContext:
    simulation_time: float
    rule_selected_phase_id: str
    candidates: Sequence[CandidatePhase]
    requests: Sequence[ICVRequest]
    hdv_states: Sequence[Any]
    occupied_movements: set[str]
    current_phase_id: str | None
    current_phase_age: float
    minimum_hold_time: float
    clearance_required: bool
    vehicle_states: Sequence[VehicleState] = ()


@dataclass(frozen=True)
class RuntimeRoadsideDecision:
    selected_phase_id: str
    scores: dict[str, float]
    source: str
    model_error: str | None


@dataclass(frozen=True)
class RuntimeReservationContext:
    simulation_time: float
    rule_selected_candidate_id: str
    candidates: Sequence[ReservationPlanCandidate]


@dataclass(frozen=True)
class RuntimeReservationDecision:
    selected_candidate_id: str | None
    shadow_candidate_id: str | None
    scores: dict[str, float]
    collision_probabilities: dict[str, float | None]
    source: str
    model_error: str | None


@dataclass(frozen=True)
class RuntimeVehicleContext:
    simulation_time: float
    state: VehicleState
    rule_control_mode: str
    request: ICVRequest
    grant: Grant | None
    execution_right: bool
    safety_context: SafetyContext
    current_states: Sequence[VehicleState] = ()
    leader_id: str | None = None
    leader_gap: float | None = None
    leader_speed: float | None = None
    current_phase_age: float = 0.0


@dataclass(frozen=True)
class RuntimeVehicleDecision:
    executed_control_mode: str
    tactical_action: str | None
    motion_action: str | None
    safety_decision: SafetyDecision | None
    source: str
    model_error: str | None


class HierarchicalRuntime(Protocol):
    def reset(self) -> None:
        ...

    def select_roadside(self, context: RuntimeRoadsideContext) -> RuntimeRoadsideDecision:
        ...

    def select_vehicle(self, context: RuntimeVehicleContext) -> RuntimeVehicleDecision:
        ...

    def select_reservation(
        self, context: RuntimeReservationContext
    ) -> RuntimeReservationDecision:
        ...


class LatentContextProvider(Protocol):
    def reset(self) -> None:
        ...

    def roadside_latent(self, context: RuntimeRoadsideContext) -> np.ndarray:
        ...

    def vehicle_latents(self, context: RuntimeVehicleContext) -> tuple[np.ndarray, np.ndarray]:
        ...


class DreamerHierarchicalRuntime:
    """Connect approved agents to RuleController without moving hard authority."""

    def __init__(
        self,
        *,
        overlay: HierarchicalControlOverlay,
        latent_provider: LatentContextProvider,
        guidance_provider: Callable[[Any], VLMGuidance] | None = None,
        reservation_agent: Any | None = None,
        seed: int = 7,
    ) -> None:
        self.overlay = overlay
        self.latent_provider = latent_provider
        self.guidance_provider = guidance_provider or (lambda _context: VLMGuidance())
        self.reservation_agent = reservation_agent
        self.seed = int(seed)
        self.roadside_calls = 0
        self.reservation_calls = 0
        self.reservation_unavailable_fallbacks = 0
        self.vehicle_calls = 0
        self.latest_roadside_latent: np.ndarray | None = None
        self.latest_guidance: VLMGuidance | None = None
        self.latest_roadside_time: float | None = None

    def reset(self) -> None:
        self.roadside_calls = 0
        self.reservation_calls = 0
        self.reservation_unavailable_fallbacks = 0
        self.vehicle_calls = 0
        self.latest_roadside_latent = None
        self.latest_guidance = None
        self.latest_roadside_time = None
        reset = getattr(self.latent_provider, "reset", None)
        if callable(reset):
            reset()

    def select_roadside(self, context: RuntimeRoadsideContext) -> RuntimeRoadsideDecision:
        latent = np.asarray(self.latent_provider.roadside_latent(context), np.float32).reshape(-1)
        if not latent.size or not np.isfinite(latent).all():
            raise ValueError("Roadside runtime latent is empty or non-finite.")
        self.roadside_calls += 1
        guidance = self._guidance(context)
        self.latest_roadside_latent = latent.copy()
        self.latest_guidance = guidance
        self.latest_roadside_time = float(context.simulation_time)
        checker = getattr(self.overlay, "safety_checker", None)
        apply_guidance = getattr(checker, "apply_vlm_guidance", None)
        if callable(apply_guidance):
            apply_guidance(guidance)
        result = self.overlay.evaluate_roadside(
            RoadsideShadowInput(
                simulation_time=context.simulation_time,
                rule_selected_phase_id=context.rule_selected_phase_id,
                rssm_latent=latent,
                requests=context.requests,
                hdv_states=context.hdv_states,
                occupied_movements=context.occupied_movements,
                current_phase_id=context.current_phase_id,
                current_phase_age=context.current_phase_age,
                minimum_hold_time=context.minimum_hold_time,
                clearance_required=context.clearance_required,
                guidance=guidance,
                seed=self.seed + self.roadside_calls,
            )
        )
        scores = dict(result.shadow_decision.candidate_scores) if result.shadow_decision else {}
        return RuntimeRoadsideDecision(
            result.executed_phase_id,
            scores,
            result.execution_source,
            result.model_error,
        )

    def select_reservation(
        self, context: RuntimeReservationContext
    ) -> RuntimeReservationDecision:
        if self.reservation_agent is None:
            return RuntimeReservationDecision(
                context.rule_selected_candidate_id,
                None,
                {},
                {},
                "configured_reservation_ordering",
                None,
            )
        if (
            self.latest_roadside_latent is None
            or self.latest_guidance is None
            or self.latest_roadside_time is None
            or abs(self.latest_roadside_time - context.simulation_time) > 1.0e-6
        ):
            raise RuntimeError(
                "Reservation Actor has no same-step causal Roadside latent."
            )
        self.reservation_calls += 1
        try:
            model = self.reservation_agent.decide(
                rssm_latent=self.latest_roadside_latent,
                candidates=context.candidates,
                guidance=self.latest_guidance,
                seed=self.seed + 100_000 + self.reservation_calls,
            )
            shadow_id = (
                model.selected_candidate.candidate_id
                if model.selected_candidate is not None
                else None
            )
            online = str(getattr(self.overlay.mode, "value", self.overlay.mode)) == "ONLINE"
            reservation_shadow_only = bool(
                getattr(self.overlay, "reservation_shadow_only", False)
            )
            diffusion_unavailable = (
                "diffusion_unavailable_rule_fallback"
                in model.selection_source
            )
            if diffusion_unavailable:
                self.reservation_unavailable_fallbacks += 1
            executed_id = (
                context.rule_selected_candidate_id
                if online and diffusion_unavailable
                else shadow_id
                if online and not reservation_shadow_only
                else context.rule_selected_candidate_id
            )
            decision = RuntimeReservationDecision(
                selected_candidate_id=executed_id,
                shadow_candidate_id=shadow_id,
                scores=dict(model.candidate_scores),
                collision_probabilities=dict(model.collision_probabilities),
                source=(
                    f"{model.selection_source}_shadow_only_rule_executed"
                    if online and reservation_shadow_only
                    else model.selection_source
                    if online
                    else "configured_reservation_ordering"
                ),
                model_error=None,
            )
        except Exception as exc:
            decision = RuntimeReservationDecision(
                context.rule_selected_candidate_id,
                None,
                {},
                {},
                "configured_reservation_ordering",
                f"{type(exc).__name__}: {exc}",
            )
        record = getattr(self.overlay, "record_reservation", None)
        if callable(record):
            record(context.simulation_time, decision)
        return decision

    def select_vehicle(self, context: RuntimeVehicleContext) -> RuntimeVehicleDecision:
        vehicle_latent, roadside_context = self.latent_provider.vehicle_latents(context)
        vehicle_latent = np.asarray(vehicle_latent, np.float32).reshape(-1)
        roadside_context = np.asarray(roadside_context, np.float32).reshape(-1)
        if not vehicle_latent.size or not roadside_context.size:
            raise ValueError("Vehicle runtime latent context is empty.")
        if not np.isfinite(vehicle_latent).all() or not np.isfinite(roadside_context).all():
            raise ValueError("Vehicle runtime latent context is non-finite.")
        self.vehicle_calls += 1
        result = self.overlay.evaluate_vehicle(
            VehicleShadowInput(
                simulation_time=context.simulation_time,
                vehicle_id=context.state.vehicle_id,
                vehicle_type=context.state.vehicle_type,
                rule_control_mode=context.rule_control_mode,
                request=context.request,
                grant=context.grant,
                safety_context=context.safety_context,
                vehicle_latent=vehicle_latent,
                roadside_latent_context=roadside_context,
                execution_right=context.execution_right,
            )
        )
        record = getattr(self.latent_provider, "record_vehicle_action", None)
        if callable(record):
            record(context, result)
        policy = result.shadow_policy_decision
        safety = result.shadow_safety_decision
        return RuntimeVehicleDecision(
            executed_control_mode=result.executed_control_mode,
            tactical_action=policy.tactical_action if policy else None,
            motion_action=result.executed_motion_action,
            safety_decision=safety.gate_decision if safety else None,
            source=result.execution_source,
            model_error=result.model_error,
        )

    def _guidance(self, context: RuntimeRoadsideContext) -> VLMGuidance:
        try:
            return self.guidance_provider(context)
        except (AttributeError, TypeError):
            # Compatibility for existing time-only providers.
            return self.guidance_provider(context.simulation_time)

    def audit(self) -> dict[str, Any]:
        result = dict(self.overlay.audit())
        result.update(
            {
                "runtime_roadside_call_count": self.roadside_calls,
                "runtime_reservation_call_count": self.reservation_calls,
                "reservation_diffusion_unavailable_fallback_count": (
                    self.reservation_unavailable_fallbacks
                ),
                "runtime_vehicle_call_count": self.vehicle_calls,
            }
        )
        backend = getattr(self.reservation_agent, "risk_backend", None)
        backend_audit = getattr(backend, "audit", None)
        if callable(backend_audit):
            result.update(backend_audit())
        return result
