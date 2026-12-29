from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.phase.candidate_generator import CandidatePhase
from src.phase.icv_request import ICVRequest


@dataclass(frozen=True)
class PhaseSelection:
    selected_phase_id: str
    candidate_scores: dict[str, float]
    selection_reason: str
    current_phase_age: float
    phase_changed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "selected_phase_id": self.selected_phase_id,
            "candidate_scores": self.candidate_scores,
            "selection_reason": self.selection_reason,
            "current_phase_age": self.current_phase_age,
            "phase_changed": self.phase_changed,
        }


class RulePhaseSelector:
    def __init__(self, weights: dict[str, float] | None = None):
        self.weights = {
            "service_count": 100.0,
            "total_wait": 1.0,
            "longest_wait": 0.5,
            "hdv_interference_penalty": 25.0,
            "phase_switch_penalty": 10.0,
            "downstream_block_penalty": 1000.0,
            **(weights or {}),
        }

    def select(
        self,
        *,
        candidates: list[CandidatePhase],
        requests: list[ICVRequest],
        current_phase_id: str | None,
        current_phase_age: float,
    ) -> PhaseSelection:
        request_lookup = {request.vehicle_id: request for request in requests}
        scores: dict[str, float] = {}
        feasible_candidates = [candidate for candidate in candidates if candidate.feasible]
        for candidate in candidates:
            scores[candidate.phase_id] = self._score(candidate, request_lookup, current_phase_id)
        non_clearance = [candidate for candidate in feasible_candidates if candidate.phase_id != "phase_clearance"]
        if non_clearance:
            selected = max(
                non_clearance,
                key=lambda candidate: (scores[candidate.phase_id], -len(candidate.movement_ids), candidate.phase_id),
            )
            reason = "highest_deterministic_rule_score"
        else:
            clearance = next((candidate for candidate in feasible_candidates if candidate.phase_id == "phase_clearance"), None)
            if clearance is None:
                raise RuntimeError("No feasible candidate phase is available.")
            selected = clearance
            reason = "no_safe_non_clearance_candidate"
        return PhaseSelection(
            selected_phase_id=selected.phase_id,
            candidate_scores={phase_id: round(score, 6) for phase_id, score in sorted(scores.items())},
            selection_reason=reason,
            current_phase_age=current_phase_age,
            phase_changed=current_phase_id is not None and current_phase_id != selected.phase_id,
        )

    def _score(
        self,
        candidate: CandidatePhase,
        request_lookup: dict[str, ICVRequest],
        current_phase_id: str | None,
    ) -> float:
        if not candidate.feasible:
            return -1_000_000.0
        served = [request_lookup[vehicle_id] for vehicle_id in candidate.requested_vehicle_ids if vehicle_id in request_lookup]
        total_wait = sum(request.waiting_time for request in served)
        longest_wait = max((request.waiting_time for request in served), default=0.0)
        score = 0.0
        score += len(served) * self.weights["service_count"]
        score += total_wait * self.weights["total_wait"]
        score += longest_wait * self.weights["longest_wait"]
        score -= len(candidate.related_hdv_ids) * self.weights["hdv_interference_penalty"]
        if current_phase_id and candidate.phase_id != current_phase_id:
            score -= self.weights["phase_switch_penalty"]
        if any(not available for available in candidate.downstream_status.values()):
            score -= self.weights["downstream_block_penalty"]
        return score
