from __future__ import annotations

import pytest

from src.baselines.reservation_counterfactual_branch_runner import (
    ForcedReservationRuntime,
)


class Candidate:
    def __init__(self, candidate_id: str, feasible: bool) -> None:
        self.candidate_id = candidate_id
        self.feasible = feasible


class Context:
    rule_selected_candidate_id = "reservation_earliest_arrival"
    candidates = (
        Candidate("reservation_earliest_arrival", True),
        Candidate("reservation_longest_wait", True),
    )


def test_forced_reservation_runtime_selects_requested_feasible_candidate() -> None:
    decision = ForcedReservationRuntime(
        "reservation_longest_wait"
    ).select_reservation(Context())

    assert decision.selected_candidate_id == "reservation_longest_wait"
    assert decision.model_error is None


def test_forced_reservation_runtime_rejects_unknown_candidate() -> None:
    with pytest.raises(RuntimeError, match="not feasible"):
        ForcedReservationRuntime("reservation_unknown").select_reservation(Context())
