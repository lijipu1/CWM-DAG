from __future__ import annotations

import numpy as np

from src.control.safety_gate import SafetyGate
from src.env.safety_checker import HierarchicalSafetyChecker
from src.control.spatiotemporal_reservation import (
    ReservationPlan,
    ReservationPlanCandidate,
)
from src.models.dreamerv3_rs import (
    DreamerV3ReservationAgent,
    DreamerV3RoadsideAgent,
)
from src.models.vlm_planner import VLMGuidance
from src.phase.candidate_generator import CandidatePhase
from src.phase.virtual_phase import VirtualPhaseBatch


def _candidate(phase_id: str) -> CandidatePhase:
    return CandidatePhase(
        phase_id=phase_id,
        movement_ids=() if phase_id == "phase_clearance" else ("N_S",),
        requested_vehicle_ids=(),
        rejected_vehicle_ids=(),
        rejection_reasons={},
        related_hdv_ids=(),
        occupied_conflict_zones=(),
        downstream_status={},
        feasible=True,
    )


class _Generator:
    def generate(self, **kwargs):
        del kwargs
        candidates = (
            _candidate("phase_clearance"),
            _candidate("phase_safe"),
            _candidate("phase_risky"),
        )
        return VirtualPhaseBatch(candidates, len(candidates), len(candidates))


class _Risk:
    checkpoint_id = "diffusion_test"
    control_approved = True

    def collision_probability(self, *, rssm_latent, candidate, seed):
        del rssm_latent, seed
        return 0.2 if candidate.phase_id == "phase_risky" else 0.01


class _Policy:
    checkpoint_id = "roadside_actor_test"
    control_approved = True

    def phase_scores(self, *, rssm_latent, candidates, guidance):
        del rssm_latent, guidance
        return {
            candidate.phase_id: (2.0 if candidate.phase_id == "phase_safe" else 0.0)
            for candidate in candidates
        }


class _SubsetPolicy(_Policy):
    phase_ids = ("phase_clearance", "phase_safe")


def test_roadside_actor_cannot_select_diffusion_rejected_phase() -> None:
    agent = DreamerV3RoadsideAgent(
        phase_generator=_Generator(),
        safety_checker=HierarchicalSafetyChecker(
            SafetyGate(),
            maximum_phase_collision_probability=0.05,
            require_diffusion_risk=True,
        ),
        risk_backend=_Risk(),
        policy=_Policy(),
    )
    decision = agent.decide(
        rssm_latent=np.zeros(4),
        requests=(),
        hdv_states=(),
        occupied_movements=set(),
        current_phase_id=None,
        current_phase_age=0.0,
        minimum_hold_time=10.0,
        clearance_required=False,
        guidance=VLMGuidance(),
        seed=7,
    )
    assert decision.selected_phase_id == "phase_safe"
    assert "phase_risky" not in decision.candidate_scores
    risky = next(
        result
        for result in decision.safety_results
        if result.candidate.phase_id == "phase_risky"
    )
    assert not risky.allowed


def test_actor_topk_cannot_execute_an_unforecast_candidate() -> None:
    agent = DreamerV3RoadsideAgent(
        phase_generator=_Generator(),
        safety_checker=HierarchicalSafetyChecker(
            SafetyGate(),
            maximum_phase_collision_probability=0.05,
            require_diffusion_risk=True,
        ),
        risk_backend=_Risk(),
        policy=_Policy(),
        maximum_risk_candidates=1,
    )

    decision = agent.decide(
        rssm_latent=np.zeros(4),
        requests=(),
        hdv_states=(),
        occupied_movements=set(),
        current_phase_id=None,
        current_phase_age=0.0,
        minimum_hold_time=10.0,
        clearance_required=False,
        guidance=VLMGuidance(),
        seed=7,
    )

    assert decision.selected_phase_id == "phase_safe"
    unforecast = next(
        result
        for result in decision.safety_results
        if result.candidate.phase_id == "phase_risky"
    )
    assert not unforecast.allowed
    assert "diffusion_risk_unavailable" in unforecast.rejection_reasons


def test_actor_phase_subset_filters_untrained_network_combinations() -> None:
    agent = DreamerV3RoadsideAgent(
        phase_generator=_Generator(),
        safety_checker=HierarchicalSafetyChecker(
            SafetyGate(),
            maximum_phase_collision_probability=0.05,
            require_diffusion_risk=True,
        ),
        risk_backend=_Risk(),
        policy=_SubsetPolicy(),
    )
    decision = agent.decide(
        rssm_latent=np.zeros(4),
        requests=(),
        hdv_states=(),
        occupied_movements=set(),
        current_phase_id=None,
        current_phase_age=0.0,
        minimum_hold_time=10.0,
        clearance_required=False,
        guidance=VLMGuidance(),
        seed=7,
    )
    assert decision.selected_phase_id == "phase_safe"
    assert agent.unsupported_phase_filter_count == 1
    unknown = next(
        result
        for result in decision.safety_results
        if result.candidate.phase_id == "phase_risky"
    )
    assert not unknown.allowed
    assert (
        "phase_not_in_actor_checkpoint" in unknown.candidate.rejection_reasons.values()
    )


def _plan(candidate_id: str, *, feasible: bool = True) -> ReservationPlanCandidate:
    return ReservationPlanCandidate(
        candidate_id=candidate_id,
        ordering="earliest_arrival",
        planning_time=0.0,
        plan=ReservationPlan((), (), 0.0, 0),
        feature_vector=(0.0,) * 16,
        feasible=feasible,
        rejection_reasons=(() if feasible else ("minimum_pet_violation",)),
    )


class _ReservationRisk:
    checkpoint_id = "reservation_diffusion_test"
    control_approved = True

    def collision_probabilities(self, *, rssm_latent, candidates, seeds):
        del rssm_latent, seeds
        return {
            item.candidate_id: (0.2 if item.candidate_id == "risky" else 0.01)
            for item in candidates
        }


class _ReservationPolicy:
    checkpoint_id = "reservation_actor_test"
    control_approved = True

    def reservation_scores(self, *, rssm_latent, candidates, guidance):
        del rssm_latent, guidance
        return {
            item.candidate_id: (10.0 if item.candidate_id == "risky" else 1.0)
            for item in candidates
        }


class _AllHighReservationRisk:
    checkpoint_id = "reservation_diffusion_test"
    control_approved = True

    def collision_probabilities(self, *, rssm_latent, candidates, seeds):
        del rssm_latent, seeds
        return {
            item.candidate_id: (0.8 if item.candidate_id == "risky" else 0.7)
            for item in candidates
        }


class _SmallAlternativeAdvantagePolicy:
    checkpoint_id = "reservation_actor_test"
    control_approved = True

    def reservation_scores(self, *, rssm_latent, candidates, guidance):
        del rssm_latent, guidance
        return {
            item.candidate_id: (
                1.2 if item.candidate_id == "reservation_movement_batch" else 1.0
            )
            for item in candidates
        }


def test_reservation_actor_cannot_select_pet_or_diffusion_rejected_plan() -> None:
    agent = DreamerV3ReservationAgent(
        risk_backend=_ReservationRisk(),
        policy=_ReservationPolicy(),
        maximum_collision_probability=0.05,
    )

    decision = agent.decide(
        rssm_latent=np.zeros(8, np.float32),
        candidates=(_plan("safe"), _plan("risky"), _plan("pet_bad", feasible=False)),
        guidance=VLMGuidance(),
        seed=7,
    )

    assert decision.selected_candidate is not None
    assert decision.selected_candidate.candidate_id == "safe"
    assert "risky" not in decision.candidate_scores
    assert decision.rejected_reasons["risky"] == ("diffusion_collision_risk",)
    assert decision.rejected_reasons["pet_bad"] == ("minimum_pet_violation",)


def test_reservation_diffusion_abstains_when_all_plans_are_above_threshold() -> None:
    agent = DreamerV3ReservationAgent(
        risk_backend=_AllHighReservationRisk(),
        policy=_ReservationPolicy(),
        maximum_collision_probability=0.05,
    )

    decision = agent.decide(
        rssm_latent=np.zeros(8, np.float32),
        candidates=(_plan("safe"), _plan("risky")),
        guidance=VLMGuidance(),
        seed=7,
    )

    assert decision.selected_candidate is None
    assert decision.selection_source.endswith("diffusion_abstain_rule_candidate")


def test_reservation_diffusion_unavailable_uses_rule_fallback_source() -> None:
    risk = _AllHighReservationRisk()
    risk.last_batch_prediction_count = 0
    agent = DreamerV3ReservationAgent(
        risk_backend=risk,
        policy=_ReservationPolicy(),
        maximum_collision_probability=0.05,
    )

    decision = agent.decide(
        rssm_latent=np.zeros(8, np.float32),
        candidates=(_plan("safe"), _plan("risky")),
        guidance=VLMGuidance(),
        seed=7,
    )

    assert decision.selected_candidate is None
    assert decision.selection_source.endswith("diffusion_unavailable_rule_fallback")
    assert decision.rejected_reasons["safe"] == ("diffusion_collision_risk",)
    assert decision.rejected_reasons["risky"] == ("diffusion_collision_risk",)


def test_reservation_actor_requires_margin_to_replace_earliest_safe_plan() -> None:
    agent = DreamerV3ReservationAgent(
        risk_backend=_ReservationRisk(),
        policy=_SmallAlternativeAdvantagePolicy(),
        maximum_collision_probability=0.05,
        minimum_alternative_score_margin=0.35,
    )
    earliest = _plan("reservation_earliest_arrival")
    alternative = ReservationPlanCandidate(
        candidate_id="reservation_movement_batch",
        ordering="movement_batch",
        planning_time=0.0,
        plan=ReservationPlan((), (), 0.0, 0),
        feature_vector=(0.0,) * 16,
        feasible=True,
        rejection_reasons=(),
    )

    decision = agent.decide(
        rssm_latent=np.zeros(8, np.float32),
        candidates=(earliest, alternative),
        guidance=VLMGuidance(),
        seed=7,
    )

    assert decision.selected_candidate is earliest
    assert decision.selection_source.endswith("conservative_earliest_anchor")
