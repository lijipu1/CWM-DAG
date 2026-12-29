from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from src.phase.candidate_generator import CandidateGenerator, CandidatePhase
from src.phase.icv_request import ICVRequest


@dataclass(frozen=True)
class VirtualPhaseBatch:
    candidates: tuple[CandidatePhase, ...]
    candidate_count: int
    rule_feasible_count: int
    source: str = "m7_candidate_generator"


class VirtualPhaseGenerator:
    """Stable adapter over the authoritative M7.5 candidate generator."""

    def __init__(
        self,
        generator: CandidateGenerator,
        phase_library: dict[str, Any],
        *,
        maximum_candidates: int | None = None,
    ) -> None:
        if maximum_candidates is not None and maximum_candidates < 1:
            raise ValueError("maximum_candidates must be positive when configured.")
        self.generator = generator
        self.phase_library = phase_library
        self.maximum_candidates = maximum_candidates

    def generate(
        self,
        *,
        requests: Sequence[ICVRequest],
        hdv_states: Sequence[Any],
        occupied_movements: set[str],
        current_phase_id: str | None,
        current_phase_age: float,
        minimum_hold_time: float,
        clearance_required: bool,
    ) -> VirtualPhaseBatch:
        candidates = self.generator.generate(
            requests=list(requests),
            phase_library=self.phase_library,
            hdv_states=list(hdv_states),
            occupied_movements=set(occupied_movements),
            current_phase_id=current_phase_id,
            current_phase_age=current_phase_age,
            minimum_hold_time=minimum_hold_time,
            clearance_required=clearance_required,
        )
        if self.maximum_candidates is not None:
            clearance = next(
                (item for item in candidates if item.phase_id == "phase_clearance"),
                None,
            )
            feasible = [
                item
                for item in candidates
                if item.feasible and item.phase_id != "phase_clearance"
            ]
            feasible.sort(
                key=lambda item: (
                    item.phase_id != current_phase_id,
                    -len(item.requested_vehicle_ids),
                    len(item.related_hdv_ids),
                    len(item.occupied_conflict_zones),
                    len(item.movement_ids),
                    item.phase_id,
                )
            )
            limit = self.maximum_candidates - int(clearance is not None)
            candidates = ([clearance] if clearance is not None else []) + feasible[:limit]
        return VirtualPhaseBatch(
            candidates=tuple(candidates),
            candidate_count=len(candidates),
            rule_feasible_count=sum(candidate.feasible for candidate in candidates),
            source=(
                "m7_candidate_generator_bounded_v1"
                if self.maximum_candidates is not None
                else "m7_candidate_generator"
            ),
        )
