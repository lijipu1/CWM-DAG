from types import SimpleNamespace

import pytest

from src.control.conflict_gap_controller import ConflictGapConfig, ConflictGapController, _Plan


def controller_case(condition):
    ctrl = object.__new__(ConflictGapController)
    ctrl.gap_config = ConflictGapConfig()
    ctrl.timing = SimpleNamespace(vehicle_decision_interval=0.2)
    ctrl.gap_audit = SimpleNamespace(committed_pair_replans_tested=0, committed_pair_replans_accepted=0)
    ctrl._committed_crossing_pairs = set()
    first, second = ["west", "south"]
    vehicles = {key: SimpleNamespace(vehicle_id=key, vehicle_type="ICV", connection=SimpleNamespace(from_lane=key),
                                     s=-20.0, speed=8.0) for key in (first, second)}
    if condition == "human":
        vehicles[second].vehicle_type = "HDV"
    if condition == "occupied":
        vehicles[second].s = 0.0
    ctrl.geometry = SimpleNamespace(yields=lambda a, b: a.from_lane == second and condition != "no_right_of_way",
                                    conflicts={(first, second): [(0.0, 0.0, False, 1.0, 1.0)]})
    ctrl._committed = lambda v: True
    def plan(t, *, bound=(), feasible=True):
        return _Plan(t, 8.0, 0.0, 2.0, 13.89, 20.3, 8.0, feasible, bound)
    ctrl.last_plans = {first: plan(20.3), second: plan(25.0, bound=(first,))}
    ctrl._current_control_rows = [
        dict(vehicle_id=k, simulation_time=19.8 if condition != "old_observation" else 19.6, committed=k == first,
             certificate=True, plan_feasible=True) for k in (first, second)]
    base = {first: (plan(65.3, feasible=False), {second}, False, True),
            second: (plan(24.8), set(), True, True)}
    result = {first: (plan(20.3), set(), True, True),
              second: (plan(20.31 if condition == "short_pet" else 25.0), set(), True, True)}
    if condition == "lost_third_certificate":
        base["third"] = (plan(26.0), set(), True, True)
        result["third"] = (plan(26.0), set(), False, True)
    ctrl._priority_planner_copy = lambda: SimpleNamespace(_plan_pass=lambda *args: result,
                                                           _regret_bounded=lambda *args, **kwargs: condition != "budget")
    calls = []
    def real_pass(order, vehicles, now):
        calls.append([v.vehicle_id for v in order])
        return result
    ctrl._plan_pass = real_pass
    return ctrl, list(vehicles.values()), vehicles, base, result, calls


@pytest.mark.parametrize("condition", ["accepted", "short_pet", "occupied", "human", "budget",
                                       "lost_third_certificate", "no_right_of_way", "old_observation"])
def test_joint_recalculation_requires_legal_order_full_clearance_and_other_certificates(condition):
    ctrl, order, vehicles, base, expected, calls = controller_case(condition)
    result = ctrl._recover_committed_pair(order, base, base, vehicles, 20.0)
    if condition == "accepted":
        assert result is expected and ctrl._committed_crossing_pairs == {("west", "south")}
        assert calls == [["south", "west"]]
        assert [v.vehicle_id for v in order] == ["west", "south"]
    else:
        assert result is base and not calls and not ctrl._committed_crossing_pairs


def test_pair_replanning_is_opt_in_and_requires_the_full_occupancy_geometry():
    assert not ConflictGapConfig.from_mapping({}).replan_committed_crossing_pair
    with pytest.raises(ValueError, match="guards"):
        ConflictGapConfig.from_mapping({"replan_committed_crossing_pair": True})
    assert ConflictGapConfig.from_mapping(dict(replan_committed_crossing_pair=True, observed_occupancy_guard=True,
                                               preconflict_hold_guard=True, swept_footprint_guard=True)).replan_committed_crossing_pair
