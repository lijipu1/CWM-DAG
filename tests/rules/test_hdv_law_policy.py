import json
from pathlib import Path
import subprocess
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.rules.hdv_law_policy import HDVLawPolicy
from src.rules.hdv_rule_executor import HDVRuleExecutor
from src.rules.hdv_state import HDVState
from src.rules.rule_config import load_hdv_rule_config


MATRIX_PATH = PROJECT_ROOT / "data" / "metadata" / "junction_82_conflict_matrix.json"
SUMMARY_PATH = PROJECT_ROOT / "outputs" / "hdv_rule_validation" / "hdv_rule_summary.json"


def test_single_hdv_proceeds() -> None:
    decision = _policy().decide(_state("ego", "E_S"), [])

    assert decision.action == "PROCEED"


def test_leader_causes_follow() -> None:
    decision = _policy().decide(_state("ego", "E_S", leader_id="lead", leader_gap=5.0), [])

    assert decision.action == "FOLLOW"


def test_occupied_conflict_zone_causes_yield_or_stop() -> None:
    decision = _policy().decide(
        _state("ego", "E_S"),
        [_state("other", "N_L", inside=True, arrival_sequence=0)],
    )

    assert decision.action in {"YIELD", "STOP"}
    assert decision.reason_code == "conflict_zone_occupied"


def test_lower_priority_vehicle_yields() -> None:
    decision = _policy().decide(
        _state("ego", "N_L", arrival_sequence=2),
        [_state("other", "S_S", arrival_sequence=1)],
    )

    assert decision.action in {"YIELD", "STOP"}
    assert decision.conflicting_vehicle_ids == ("other",)


def test_downstream_block_prevents_proceed() -> None:
    decision = _policy().decide(_state("ego", "W_S", downstream=False), [])

    assert decision.action in {"YIELD", "STOP"}
    assert decision.stop_required is True


def test_rule_releases_vehicle_after_conflict_clears() -> None:
    policy = _policy()
    first = policy.decide(
        _state("ego", "S_L", arrival_sequence=3),
        [_state("other", "E_S", arrival_sequence=1)],
    )
    second = policy.decide(_state("ego", "S_L", arrival_sequence=3), [])

    assert first.action in {"YIELD", "STOP"}
    assert second.action == "PROCEED"


def test_inside_vehicle_not_normally_stopped() -> None:
    decision = _policy().decide(
        _state("ego", "N_L", inside=True),
        [_state("other", "S_S", arrival_sequence=1)],
    )

    assert decision.action == "PROCEED"
    assert decision.reason_code == "already_inside_conflict_zone"


def test_stop_vehicle_does_not_cross_stop_line() -> None:
    summary = _summary()

    assert summary["stop_line_violation_count"] == 0


def test_proceed_releases_rule_stop() -> None:
    class Vehicle:
        def __init__(self):
            self.resumed = []

        def resume(self, vehicle_id):
            self.resumed.append(vehicle_id)

    class Libsumo:
        def __init__(self):
            self.vehicle = Vehicle()

    executor = HDVRuleExecutor()
    executor.state.stopped_vehicle_ids.add("ego")
    libsumo = Libsumo()

    executor.release(libsumo, "ego")

    assert libsumo.vehicle.resumed == ["ego"]
    assert "ego" not in executor.state.stopped_vehicle_ids


def test_rule_decision_contains_trace() -> None:
    decision = _policy().decide(_state("ego", "E_S"), [])

    assert decision.rule_trace
    assert decision.reason_code
    assert isinstance(decision.to_dict()["rule_trace"], list)


def test_multiple_hdvs_finish_without_deadlock() -> None:
    scenario = next(row for row in _summary()["scenarios"] if row["scenario"] == "multiple_hdv_no_deadlock")

    assert scenario["all_completed"] is True
    assert scenario["deadlock"] is False


def test_hdv_never_enters_rl_action_space() -> None:
    summary = _summary()

    assert "GrantSet" not in json.dumps(summary)
    assert "DreamerV3" not in json.dumps(summary)
    assert "PPO" not in json.dumps(summary)


def test_all_rule_runs_use_libsumo() -> None:
    summary = _summary()

    assert summary["actual_backend"] == "libsumo"
    assert summary["backend_fallback_used"] is False
    assert all(row["actual_backend"] == "libsumo" for row in summary["scenarios"])


def test_validation_scenarios_match_expected_actions() -> None:
    summary = _summary()

    assert summary["scenario_count"] == 10
    assert summary["action_match_count"] == 10
    assert summary["collision_count"] == 0
    assert summary["teleport_count"] == 0
    assert summary["deadlock_count"] == 0


def _policy() -> HDVLawPolicy:
    _ensure_outputs()
    matrix = json.loads(MATRIX_PATH.read_text(encoding="utf-8"))
    config = load_hdv_rule_config(PROJECT_ROOT / "configs" / "hdv_rules.yaml")
    return HDVLawPolicy(config, matrix)


def _summary() -> dict:
    _ensure_outputs()
    return json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))


def _ensure_outputs() -> None:
    if MATRIX_PATH.exists() and SUMMARY_PATH.exists():
        return
    subprocess.run(
        [sys.executable, "scripts/13_build_hdv_rule_model.py"],
        cwd=PROJECT_ROOT,
        check=True,
    )
    subprocess.run(
        [sys.executable, "scripts/14_validate_hdv_rules.py"],
        cwd=PROJECT_ROOT,
        check=True,
    )


def _state(
    vehicle_id: str,
    movement_id: str,
    *,
    arrival_sequence: int = 1,
    inside: bool = False,
    leader_id: str | None = None,
    leader_gap: float | None = None,
    downstream: bool = True,
    emergency: bool = False,
) -> HDVState:
    return HDVState(
        vehicle_id=vehicle_id,
        movement_id=movement_id,
        approach=movement_id[0],
        turn=movement_id[2],
        edge_id=f"edge_{movement_id[0]}",
        lane_id=f"edge_{movement_id[0]}_0",
        speed=3.0,
        acceleration=0.0,
        distance_to_stop_line=8.0,
        distance_to_conflict_zone=10.0,
        inside_conflict_zone=inside,
        leader_id=leader_id,
        leader_gap=leader_gap,
        waiting_time=0.0,
        arrival_sequence=arrival_sequence,
        downstream_available=downstream,
        emergency_priority=emergency,
    )


def test_emergency_vehicle_overrides_normal_arrival_priority() -> None:
    normal = _state("normal", "N_L", arrival_sequence=1)
    emergency = _state("ambulance", "S_S", arrival_sequence=9, emergency=True)

    normal_decision = _policy().decide(normal, [emergency])
    emergency_decision = _policy().decide(emergency, [normal])

    assert normal_decision.action in {"YIELD", "STOP"}
    assert emergency_decision.action == "PROCEED"
