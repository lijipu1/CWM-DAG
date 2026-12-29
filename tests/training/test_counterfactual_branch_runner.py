import pytest

from src.baselines.counterfactual_branch_runner import ForcedFeasiblePhaseSelector
from src.baselines.rule_episode_runner import _leader_info


class Candidate:
    def __init__(self, phase_id: str, feasible: bool):
        self.phase_id = phase_id
        self.feasible = feasible


def test_forced_branch_selector_only_accepts_feasible_candidate() -> None:
    selector = ForcedFeasiblePhaseSelector("p1")
    result = selector.select(candidates=[Candidate("p1", True), Candidate("p2", True)], requests=[], current_phase_id="p2", current_phase_age=11.0)
    assert result.selected_phase_id == "p1"
    assert result.selection_reason == "offline_counterfactual_branch"


def test_forced_branch_selector_rejects_illegal_candidate() -> None:
    selector = ForcedFeasiblePhaseSelector("p1")
    with pytest.raises(RuntimeError, match="not feasible"):
        selector.select(candidates=[Candidate("p1", False)], requests=[], current_phase_id="p1", current_phase_age=0.0)


def test_leader_info_clamps_transient_negative_sumo_gap() -> None:
    class Vehicle:
        @staticmethod
        def getLeader(_vehicle_id, _distance):
            return ("leader", -0.01)

    class Libsumo:
        vehicle = Vehicle()

    class State:
        vehicle_id = "follower"

    assert _leader_info(Libsumo(), [State()]) == {
        "follower": ("leader", 0.0)
    }
