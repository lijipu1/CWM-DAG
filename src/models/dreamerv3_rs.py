from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Mapping, Protocol, Sequence

import numpy as np

from src.env.safety_checker import HierarchicalSafetyChecker, PhaseSafetyResult
from src.control.spatiotemporal_reservation import ReservationPlanCandidate
from src.models.vlm_planner import VLMGuidance
from src.phase.candidate_generator import CandidatePhase
from src.phase.icv_request import ICVRequest
from src.phase.rule_phase_selector import RulePhaseSelector
from src.phase.virtual_phase import VirtualPhaseGenerator


class PhaseRiskBackend(Protocol):
    checkpoint_id: str

    def collision_probability(
        self,
        *,
        rssm_latent: np.ndarray,
        candidate: CandidatePhase,
        seed: int,
    ) -> float: ...


class RoadsidePhasePolicy(Protocol):
    checkpoint_id: str

    def phase_scores(
        self,
        *,
        rssm_latent: np.ndarray,
        candidates: Sequence[CandidatePhase],
        guidance: VLMGuidance,
    ) -> Mapping[str, float]: ...


class ReservationPlanRiskBackend(Protocol):
    checkpoint_id: str
    control_approved: bool

    def collision_probabilities(
        self,
        *,
        rssm_latent: np.ndarray,
        candidates: Sequence[ReservationPlanCandidate],
        seeds: Sequence[int],
    ) -> Mapping[str, float]: ...


class RoadsideReservationPolicy(Protocol):
    checkpoint_id: str
    control_approved: bool

    def reservation_scores(
        self,
        *,
        rssm_latent: np.ndarray,
        candidates: Sequence[ReservationPlanCandidate],
        guidance: VLMGuidance,
    ) -> Mapping[str, float]: ...


@dataclass(frozen=True)
class RoadsideControlDecision:
    selected_phase_id: str
    candidate_scores: Mapping[str, float]
    collision_probabilities: Mapping[str, float | None]
    safety_results: tuple[PhaseSafetyResult, ...]
    selection_source: str
    grant_manager_remains_authoritative: bool = True


@dataclass(frozen=True)
class ReservationControlDecision:
    selected_candidate: ReservationPlanCandidate | None
    candidate_scores: Mapping[str, float]
    collision_probabilities: Mapping[str, float | None]
    rejected_reasons: Mapping[str, tuple[str, ...]]
    selection_source: str
    hard_plan_validator_remains_authoritative: bool = True


class DreamerV3ReservationAgent:
    """Candidate-conditioned plan selector behind PET and Diffusion hard masks."""

    def __init__(
        self,
        *,
        risk_backend: ReservationPlanRiskBackend,
        policy: RoadsideReservationPolicy,
        maximum_collision_probability: float,
        minimum_alternative_score_margin: float = 0.0,
        allow_shadow_checkpoint: bool = False,
    ) -> None:
        if not 0.0 < maximum_collision_probability < 1.0:
            raise ValueError("Reservation collision threshold must be in (0, 1).")
        if not getattr(risk_backend, "checkpoint_id", "") or not getattr(
            risk_backend, "control_approved", False
        ):
            raise ValueError(
                "A control-approved reservation Diffusion checkpoint is required."
            )
        if not getattr(policy, "checkpoint_id", ""):
            raise ValueError("A reviewed reservation Actor checkpoint is required.")
        if not getattr(policy, "control_approved", False) and not (
            allow_shadow_checkpoint and getattr(policy, "shadow_approved", False)
        ):
            raise ValueError(
                "Reservation Actor checkpoint is not approved for evaluation."
            )
        if minimum_alternative_score_margin < 0.0:
            raise ValueError(
                "Reservation alternative score margin must be non-negative."
            )
        self.risk_backend = risk_backend
        self.policy = policy
        self.maximum_collision_probability = float(maximum_collision_probability)
        self.minimum_alternative_score_margin = float(minimum_alternative_score_margin)

    def decide(
        self,
        *,
        rssm_latent: np.ndarray,
        candidates: Sequence[ReservationPlanCandidate],
        guidance: VLMGuidance,
        seed: int,
    ) -> ReservationControlDecision:
        rule_feasible = [candidate for candidate in candidates if candidate.feasible]
        risks: dict[str, float | None] = {
            candidate.candidate_id: None for candidate in candidates
        }
        rejected: dict[str, tuple[str, ...]] = {
            candidate.candidate_id: candidate.rejection_reasons
            for candidate in candidates
            if not candidate.feasible
        }
        if rule_feasible:
            predicted = dict(
                self.risk_backend.collision_probabilities(
                    rssm_latent=rssm_latent,
                    candidates=rule_feasible,
                    seeds=[seed + index for index in range(len(rule_feasible))],
                )
            )
            expected = {candidate.candidate_id for candidate in rule_feasible}
            if set(predicted) != expected or any(
                not np.isfinite(value) or not 0.0 <= value <= 1.0
                for value in predicted.values()
            ):
                raise ValueError(
                    "Reservation Diffusion returned an invalid risk mapping."
                )
            risks.update(predicted)
        valid_prediction_count = int(
            getattr(
                self.risk_backend,
                "last_batch_prediction_count",
                len(rule_feasible),
            )
        )
        allowed: list[ReservationPlanCandidate] = []
        for candidate in rule_feasible:
            risk = risks[candidate.candidate_id]
            if risk is None or risk > self.maximum_collision_probability:
                rejected[candidate.candidate_id] = ("diffusion_collision_risk",)
            else:
                allowed.append(candidate)
        if not allowed:
            diffusion_unavailable = bool(rule_feasible and valid_prediction_count == 0)
            return ReservationControlDecision(
                selected_candidate=None,
                candidate_scores={},
                collision_probabilities=risks,
                rejected_reasons=rejected,
                selection_source=(
                    "dreamerv3_rs_reservation_diffusion_unavailable_rule_fallback"
                    if diffusion_unavailable
                    else "dreamerv3_rs_reservation_diffusion_abstain_rule_candidate"
                    if rule_feasible
                    else "hard_safe_phase_fallback_no_reservation_plan"
                ),
            )
        scores = dict(
            self.policy.reservation_scores(
                rssm_latent=rssm_latent,
                candidates=allowed,
                guidance=guidance,
            )
        )
        if set(scores) != {candidate.candidate_id for candidate in allowed} or any(
            not np.isfinite(value) for value in scores.values()
        ):
            raise ValueError("Reservation Actor returned an invalid score mapping.")
        selected = max(
            allowed,
            key=lambda candidate: (
                scores[candidate.candidate_id],
                candidate.candidate_id,
            ),
        )
        conservative_earliest_anchor = False
        earliest = next(
            (
                candidate
                for candidate in allowed
                if candidate.ordering == "earliest_arrival"
            ),
            None,
        )
        if earliest is not None and selected is not earliest:
            alternative_advantage = (
                scores[selected.candidate_id] - scores[earliest.candidate_id]
            )
            if alternative_advantage < self.minimum_alternative_score_margin:
                selected = earliest
                conservative_earliest_anchor = True
        return ReservationControlDecision(
            selected_candidate=selected,
            candidate_scores=scores,
            collision_probabilities=risks,
            rejected_reasons=rejected,
            selection_source=(
                "dreamerv3_rs_reservation_actor_conservative_earliest_anchor"
                if conservative_earliest_anchor
                else "dreamerv3_rs_reservation_actor_after_pet_and_diffusion"
            ),
        )


class DreamerV3RoadsideAgent:
    """Roadside selector; grant creation remains in the existing GrantManager."""

    def __init__(
        self,
        *,
        phase_generator: VirtualPhaseGenerator,
        safety_checker: HierarchicalSafetyChecker,
        risk_backend: PhaseRiskBackend,
        policy: RoadsidePhasePolicy,
        allow_shadow_checkpoint: bool = False,
        maximum_risk_candidates: int | None = None,
    ) -> None:
        if not getattr(risk_backend, "checkpoint_id", ""):
            raise ValueError(
                "A reviewed Diffusion risk checkpoint identifier is required."
            )
        if not getattr(risk_backend, "control_approved", False):
            raise ValueError(
                "Diffusion risk checkpoint is not approved for control evaluation."
            )
        if not getattr(policy, "checkpoint_id", ""):
            raise ValueError(
                "A reviewed Roadside Actor checkpoint identifier is required."
            )
        if not getattr(policy, "control_approved", False) and not (
            allow_shadow_checkpoint and getattr(policy, "shadow_approved", False)
        ):
            raise ValueError(
                "Roadside Actor checkpoint is not approved for control evaluation."
            )
        self.phase_generator = phase_generator
        self.safety_checker = safety_checker
        self.risk_backend = risk_backend
        self.policy = policy
        self.unsupported_phase_filter_count = 0
        self.unsupported_phase_ids: set[str] = set()
        if maximum_risk_candidates is not None and maximum_risk_candidates < 1:
            raise ValueError(
                "maximum_risk_candidates must be positive when configured."
            )
        self.maximum_risk_candidates = maximum_risk_candidates

    def decide(
        self,
        *,
        rssm_latent: np.ndarray,
        requests: Sequence[ICVRequest],
        hdv_states: Sequence[Any],
        occupied_movements: set[str],
        current_phase_id: str | None,
        current_phase_age: float,
        minimum_hold_time: float,
        clearance_required: bool,
        guidance: VLMGuidance,
        seed: int,
    ) -> RoadsideControlDecision:
        batch = self.phase_generator.generate(
            requests=requests,
            hdv_states=hdv_states,
            occupied_movements=occupied_movements,
            current_phase_id=current_phase_id,
            current_phase_age=current_phase_age,
            minimum_hold_time=minimum_hold_time,
            clearance_required=clearance_required,
        )
        # A reviewed Actor checkpoint may intentionally cover a strict subset
        # of a larger network phase library. Treat uncovered combinations as
        # infeasible before Actor scoring instead of throwing an inference
        # error and silently handing the whole roadside decision to rules.
        known_phase_ids = getattr(self.policy, "phase_ids", None)
        if known_phase_ids is not None:
            known = {str(value) for value in known_phase_ids}
            filtered: list[CandidatePhase] = []
            for candidate in batch.candidates:
                if candidate.phase_id in known or not candidate.feasible:
                    filtered.append(candidate)
                    continue
                self.unsupported_phase_filter_count += 1
                self.unsupported_phase_ids.add(candidate.phase_id)
                reasons = dict(candidate.rejection_reasons)
                reasons["__actor_phase_contract__"] = "phase_not_in_actor_checkpoint"
                filtered.append(
                    replace(
                        candidate,
                        feasible=False,
                        rejection_reasons=reasons,
                    )
                )
            batch = replace(
                batch,
                candidates=tuple(filtered),
                rule_feasible_count=sum(item.feasible for item in filtered),
                source=f"{batch.source}_actor_phase_contract_filtered",
            )
        preselection_scores: dict[str, float] | None = None
        risk_candidate_ids: set[str] | None = None
        if self.maximum_risk_candidates is not None:
            rule_feasible = [item for item in batch.candidates if item.feasible]
            preselection_scores = dict(
                self.policy.phase_scores(
                    rssm_latent=rssm_latent,
                    candidates=rule_feasible,
                    guidance=guidance,
                )
            )
            if set(preselection_scores) != {
                candidate.phase_id for candidate in rule_feasible
            } or any(not np.isfinite(value) for value in preselection_scores.values()):
                raise ValueError("Roadside Actor returned invalid preselection scores.")
            ranked = sorted(
                (item for item in rule_feasible if item.phase_id != "phase_clearance"),
                key=lambda item: (preselection_scores[item.phase_id], item.phase_id),
                reverse=True,
            )[: self.maximum_risk_candidates]
            risk_candidate_ids = {item.phase_id for item in ranked}
        risks: dict[str, float | None] = {}
        risk_candidates: list[CandidatePhase] = []
        risk_seeds: list[int] = []
        for index, candidate in enumerate(batch.candidates):
            if candidate.phase_id == "phase_clearance":
                risks[candidate.phase_id] = 0.0
            elif not candidate.feasible:
                risks[candidate.phase_id] = None
            elif (
                risk_candidate_ids is not None
                and candidate.phase_id not in risk_candidate_ids
            ):
                risks[candidate.phase_id] = None
            else:
                risk_candidates.append(candidate)
                risk_seeds.append(seed + index)
        batch_predict = getattr(self.risk_backend, "collision_probabilities", None)
        if risk_candidates and callable(batch_predict):
            risks.update(
                batch_predict(
                    rssm_latent=rssm_latent,
                    candidates=risk_candidates,
                    seeds=risk_seeds,
                )
            )
        else:
            for candidate, candidate_seed in zip(risk_candidates, risk_seeds):
                risks[candidate.phase_id] = float(
                    self.risk_backend.collision_probability(
                        rssm_latent=rssm_latent,
                        candidate=candidate,
                        seed=candidate_seed,
                    )
                )
        safety_results = self.safety_checker.filter_phases(batch.candidates, risks)
        allowed = [result.candidate for result in safety_results if result.allowed]
        if not allowed:
            raise RuntimeError("No safe phase is available, including clearance.")
        scores = (
            {
                candidate.phase_id: preselection_scores[candidate.phase_id]
                for candidate in allowed
            }
            if preselection_scores is not None
            else dict(
                self.policy.phase_scores(
                    rssm_latent=rssm_latent,
                    candidates=allowed,
                    guidance=guidance,
                )
            )
        )
        if set(scores) != {candidate.phase_id for candidate in allowed}:
            raise ValueError(
                "Roadside Actor must score each and only each allowed candidate."
            )
        if any(not np.isfinite(value) for value in scores.values()):
            raise ValueError("Roadside Actor returned a non-finite phase score.")
        selected = max(
            allowed,
            key=lambda candidate: (scores[candidate.phase_id], candidate.phase_id),
        )
        return RoadsideControlDecision(
            selected_phase_id=selected.phase_id,
            candidate_scores=scores,
            collision_probabilities=risks,
            safety_results=tuple(safety_results),
            selection_source=(
                "dreamerv3_rs_actor_topk_then_m7_diffusion_filters"
                if self.maximum_risk_candidates is not None
                else "dreamerv3_rs_actor_after_m7_and_diffusion_filters"
            ),
        )


class RuleRoadsidePolicyAdapter:
    """Deterministic comparison policy that preserves the M7.5 phase selector."""

    checkpoint_id = "m7_rule_phase_selector"
    control_approved = True

    def __init__(
        self,
        selector: RulePhaseSelector,
        *,
        requests: Sequence[ICVRequest],
        current_phase_id: str | None,
        current_phase_age: float,
    ) -> None:
        self.selector = selector
        self.requests = tuple(requests)
        self.current_phase_id = current_phase_id
        self.current_phase_age = current_phase_age

    def phase_scores(
        self,
        *,
        rssm_latent: np.ndarray,
        candidates: Sequence[CandidatePhase],
        guidance: VLMGuidance,
    ) -> Mapping[str, float]:
        del rssm_latent, guidance
        selection = self.selector.select(
            candidates=list(candidates),
            requests=list(self.requests),
            current_phase_id=self.current_phase_id,
            current_phase_age=self.current_phase_age,
        )
        return selection.candidate_scores
