from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, Sequence

from src.control.safety_gate import SafetyContext, SafetyDecision, SafetyGate
from src.phase.candidate_generator import CandidatePhase
from src.phase.grant_manager import Grant
from src.phase.icv_request import ICVRequest


@dataclass(frozen=True)
class KinematicState:
    x: float
    y: float
    velocity_x: float
    velocity_y: float
    collision_radius: float = 2.5


@dataclass(frozen=True)
class ConflictOccupancy:
    entry_time: float
    exit_time: float

    def __post_init__(self) -> None:
        if self.exit_time < self.entry_time:
            raise ValueError("exit_time must not precede entry_time.")


@dataclass(frozen=True)
class PhaseSafetyResult:
    candidate: CandidatePhase
    rule_feasible: bool
    diffusion_collision_probability: float | None
    allowed: bool
    rejection_reasons: tuple[str, ...]


@dataclass(frozen=True)
class VehicleSafetyResult:
    requested_tactical_action: str
    requested_motion_action: str | None
    executed_control_mode: str
    executed_motion_action: str | None
    gate_decision: SafetyDecision | None
    fallback_required: bool
    reason_codes: tuple[str, ...]


def constant_velocity_ttc(
    ego: KinematicState,
    other: KinematicState,
    *,
    horizon_seconds: float | None = None,
) -> float | None:
    """Return first circle-overlap time under constant velocity, or None."""

    px = other.x - ego.x
    py = other.y - ego.y
    vx = other.velocity_x - ego.velocity_x
    vy = other.velocity_y - ego.velocity_y
    radius = ego.collision_radius + other.collision_radius
    a = vx * vx + vy * vy
    b = 2.0 * (px * vx + py * vy)
    c = px * px + py * py - radius * radius
    if c <= 0.0:
        return 0.0
    if a <= 1e-12:
        return None
    discriminant = b * b - 4.0 * a * c
    if discriminant < 0.0:
        return None
    root = math.sqrt(discriminant)
    candidates = [value for value in ((-b - root) / (2.0 * a), (-b + root) / (2.0 * a)) if value >= 0.0]
    if not candidates:
        return None
    ttc = min(candidates)
    if horizon_seconds is not None and ttc > horizon_seconds:
        return None
    return ttc


def post_encroachment_time(first: ConflictOccupancy, second: ConflictOccupancy) -> float:
    """Return temporal separation between two conflict-zone occupancy intervals."""

    if first.exit_time < second.entry_time:
        return second.entry_time - first.exit_time
    if second.exit_time < first.entry_time:
        return first.entry_time - second.exit_time
    return 0.0


class HierarchicalSafetyChecker:
    """Adds numerical risk checks without replacing the M7.5 SafetyGate."""

    def __init__(
        self,
        gate: SafetyGate,
        *,
        maximum_phase_collision_probability: float = 0.05,
        require_diffusion_risk: bool = True,
    ) -> None:
        if not 0.0 <= maximum_phase_collision_probability <= 1.0:
            raise ValueError("maximum_phase_collision_probability must be in [0, 1].")
        self.gate = gate
        self.maximum_phase_collision_probability = maximum_phase_collision_probability
        self.require_diffusion_risk = require_diffusion_risk
        self._base_gate_config = gate.config
        self._base_phase_collision_probability = maximum_phase_collision_probability

    def apply_vlm_guidance(self, guidance: object) -> None:
        """Apply bounded theta_vlm to hard thresholds; legal checks remain authoritative."""

        from dataclasses import replace

        ttc_delta = float(getattr(guidance, "minimum_ttc_delta", 0.0))
        pet_delta = float(getattr(guidance, "minimum_pet_delta", 0.0))
        collision_multiplier = float(
            getattr(guidance, "collision_threshold_multiplier", 1.0)
        )
        if not (
            0.0 <= ttc_delta <= 1.5
            and 0.0 <= pet_delta <= 1.0
            and 0.5 <= collision_multiplier <= 1.0
        ):
            raise ValueError("VLM hard-threshold guidance is outside reviewed bounds.")
        self.gate.config = replace(
            self._base_gate_config,
            minimum_ttc=self._base_gate_config.minimum_ttc + ttc_delta,
            minimum_pet=self._base_gate_config.minimum_pet + pet_delta,
        )
        self.maximum_phase_collision_probability = (
            self._base_phase_collision_probability * collision_multiplier
        )

    def filter_phases(
        self,
        candidates: Sequence[CandidatePhase],
        collision_probability_by_phase: Mapping[str, float | None],
    ) -> list[PhaseSafetyResult]:
        results: list[PhaseSafetyResult] = []
        for candidate in candidates:
            probability = collision_probability_by_phase.get(candidate.phase_id)
            reasons: list[str] = []
            if not candidate.feasible:
                reasons.append("m7_rule_infeasible")
            if candidate.phase_id != "phase_clearance":
                if probability is None and self.require_diffusion_risk:
                    reasons.append("diffusion_risk_unavailable")
                elif probability is not None:
                    if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
                        reasons.append("invalid_diffusion_probability")
                    elif probability > self.maximum_phase_collision_probability:
                        reasons.append("diffusion_risk_threshold")
            results.append(
                PhaseSafetyResult(
                    candidate=candidate,
                    rule_feasible=candidate.feasible,
                    diffusion_collision_probability=probability,
                    allowed=not reasons,
                    rejection_reasons=tuple(reasons),
                )
            )
        return results

    def evaluate_vehicle_action(
        self,
        *,
        request: ICVRequest,
        grant: Grant | None,
        simulation_time: float,
        context: SafetyContext,
        tactical_action: str,
        motion_action: str | None,
    ) -> VehicleSafetyResult:
        if tactical_action == "WAIT":
            return VehicleSafetyResult(
                requested_tactical_action=tactical_action,
                requested_motion_action=motion_action,
                executed_control_mode="SUMO_WAIT",
                executed_motion_action=None,
                gate_decision=None,
                fallback_required=True,
                reason_codes=("tactical_wait_native_sumo",),
            )
        if tactical_action != "ENTER":
            raise ValueError(f"Unsupported tactical action: {tactical_action}")
        decision = self.gate.evaluate(
            request=request,
            grant=grant,
            simulation_time=simulation_time,
            context=context,
        )
        if not decision.allowed:
            return VehicleSafetyResult(
                requested_tactical_action=tactical_action,
                requested_motion_action=motion_action,
                executed_control_mode="SUMO_WAIT",
                executed_motion_action=None,
                gate_decision=decision,
                fallback_required=True,
                reason_codes=tuple(decision.failed_checks),
            )
        if motion_action is None:
            raise ValueError("An allowed ENTER decision requires a motion action.")
        return VehicleSafetyResult(
            requested_tactical_action=tactical_action,
            requested_motion_action=motion_action,
            executed_control_mode="DREAMER_ENTER",
            executed_motion_action=motion_action,
            gate_decision=decision,
            fallback_required=False,
            reason_codes=("m7_safety_gate_passed",),
        )
