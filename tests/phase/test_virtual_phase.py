from __future__ import annotations

from src.phase.candidate_generator import CandidatePhase
from src.phase.virtual_phase import VirtualPhaseGenerator


def _candidate(
    phase_id: str,
    *,
    requested: int = 1,
    movements: int = 1,
    feasible: bool = True,
) -> CandidatePhase:
    return CandidatePhase(
        phase_id=phase_id,
        movement_ids=tuple(f"M{index}" for index in range(movements)),
        requested_vehicle_ids=tuple(f"veh{index}" for index in range(requested)),
        rejected_vehicle_ids=(),
        rejection_reasons={},
        related_hdv_ids=(),
        occupied_conflict_zones=(),
        downstream_status={},
        feasible=feasible,
    )


class _Generator:
    def generate(self, **_kwargs):
        return [
            _candidate("phase_clearance", requested=0, movements=0),
            _candidate("phase_current", requested=1),
            _candidate("phase_more", requested=3, movements=3),
            _candidate("phase_compact", requested=2),
            _candidate("phase_large", requested=2, movements=2),
            _candidate("phase_infeasible", requested=5, feasible=False),
        ]


def test_bounded_virtual_phase_set_has_no_unfiltered_execution_path() -> None:
    generator = VirtualPhaseGenerator(
        _Generator(), {"phases": []}, maximum_candidates=4
    )

    batch = generator.generate(
        requests=(),
        hdv_states=(),
        occupied_movements=set(),
        current_phase_id="phase_current",
        current_phase_age=20.0,
        minimum_hold_time=10.0,
        clearance_required=False,
    )

    assert [item.phase_id for item in batch.candidates] == [
        "phase_clearance",
        "phase_current",
        "phase_more",
        "phase_compact",
    ]
    assert all(item.feasible for item in batch.candidates)
    assert batch.source == "m7_candidate_generator_bounded_v1"
