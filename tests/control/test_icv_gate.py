import csv
import json
from pathlib import Path
import subprocess
import sys

# ruff: noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.control.control_mode import ControlMode, TacticalAction
from src.control.icv_gate import ICVGate
from src.control.rule_motion_proxy import RuleMotionProxy
from src.control.rule_tactical_policy import TacticalDecision
from src.control.safety_gate import SafetyDecision
from src.control.sumo_wait_controller import (
    SUMOWaitController,
    _discrete_braking_envelope_speed,
    discrete_stop_before_line_possible,
)
from src.phase.grant_manager import GrantManager
from src.phase.icv_request import ICVRequest


SUMMARY_PATH = PROJECT_ROOT / "outputs" / "icv_gate_validation" / "summary.json"
PHASE_LIBRARY_PATH = PROJECT_ROOT / "data" / "metadata" / "junction_82_phase_library.json"


def test_grant_contains_only_icv() -> None:
    phase = _phase_for("E_S")
    requests = [_request("icv_1", "E_S"), _request("hdv_1", "E_S")]
    manager = GrantManager()

    grants = manager.issue_for_phase(
        phase=phase,
        requests=requests,
        vehicle_types={"icv_1": "ICV", "hdv_1": "HDV"},
        simulation_time=0.0,
    )

    assert [grant.vehicle_id for grant in grants] == ["icv_1"]


def test_grant_maps_to_selected_phase() -> None:
    phase = _phase_for("E_S")
    manager = GrantManager()

    grants = manager.issue_for_phase(
        phase=phase,
        requests=[_request("icv_1", "E_S")],
        vehicle_types={"icv_1": "ICV"},
        simulation_time=0.0,
    )

    assert grants
    assert grants[0].phase_id == phase["phase_id"]
    assert grants[0].movement_id in phase["movement_ids"]


def test_expired_grant_sets_g_zero() -> None:
    phase = _phase_for("E_S")
    manager = GrantManager(validity_seconds=1.0)
    manager.issue_for_phase(
        phase=phase,
        requests=[_request("icv_1", "E_S")],
        vehicle_types={"icv_1": "ICV"},
        simulation_time=0.0,
    )

    manager.expire(2.0)

    assert manager.g_i("icv_1", 2.0) == 0


def test_batch_grants_fill_multiple_lanes_and_backfill() -> None:
    phase = _phase_for("E_S")
    manager = GrantManager(validity_seconds=10.0, max_per_movement=3)
    requests = [
        _request("lane1_head", "E_S", lane_id="-66_1", distance=5.0),
        _request("lane1_follow", "E_S", lane_id="-66_1", distance=12.0),
        _request("lane2_head", "E_S", lane_id="-66_2", distance=6.0),
        _request("lane2_follow", "E_S", lane_id="-66_2", distance=13.0),
    ]
    types = {request.vehicle_id: "ICV" for request in requests}

    first = manager.issue_for_phase(
        phase=phase, requests=requests, vehicle_types=types, simulation_time=0.0
    )
    assert [grant.vehicle_id for grant in first] == [
        "lane1_head",
        "lane2_head",
        "lane1_follow",
    ]

    manager.consume("lane1_head", 1.0)
    second = manager.issue_for_phase(
        phase=phase, requests=requests, vehicle_types=types, simulation_time=1.0
    )
    assert [grant.vehicle_id for grant in second] == ["lane2_follow"]


def test_no_grant_uses_sumo_wait() -> None:
    decision = ICVGate().decide(
        vehicle_id="icv_1",
        grant_valid=False,
        tactical_decision=None,
        safety_decision=None,
        inside_conflict_zone=False,
        previous_control_mode=None,
    )

    assert decision.control_mode == ControlMode.SUMO_WAIT
    assert decision.stop_constraint_active is True


def test_granted_wait_uses_sumo_wait() -> None:
    decision = ICVGate().decide(
        vehicle_id="icv_1",
        grant_valid=True,
        tactical_decision=_tactical(TacticalAction.WAIT),
        safety_decision=_safety(False),
        inside_conflict_zone=False,
        previous_control_mode=None,
    )

    assert decision.control_mode == ControlMode.SUMO_WAIT


def test_granted_enter_uses_rule_enter() -> None:
    decision = ICVGate().decide(
        vehicle_id="icv_1",
        grant_valid=True,
        tactical_decision=_tactical(TacticalAction.ENTER),
        safety_decision=_safety(True),
        inside_conflict_zone=False,
        previous_control_mode=None,
    )

    assert decision.control_mode == ControlMode.RULE_ENTER


def test_failed_safety_check_blocks_enter() -> None:
    decision = ICVGate().decide(
        vehicle_id="icv_1",
        grant_valid=True,
        tactical_decision=_tactical(TacticalAction.ENTER),
        safety_decision=_safety(False),
        inside_conflict_zone=False,
        previous_control_mode=None,
    )

    assert decision.control_mode == ControlMode.SUMO_WAIT
    assert decision.transition_reason == "enter_blocked_by_safety_gate"


def test_wait_never_calls_motion_proxy() -> None:
    summary = _summary()

    assert summary["wait_vehicle_rule_motion_call_count"] == 0


def test_wait_has_no_motion_action() -> None:
    decision = ICVGate().decide(
        vehicle_id="icv_1",
        grant_valid=False,
        tactical_decision=None,
        safety_decision=None,
        inside_conflict_zone=False,
        previous_control_mode=None,
    )

    assert decision.motion_action is None


def test_ungranted_vehicle_cannot_cross_stop_line() -> None:
    controller = SUMOWaitController(stop_line_buffer=2.0)
    libsumo = _DummyLibsumo()

    constraint = controller.apply_wait(
        libsumo,
        vehicle_id="icv_1",
        edge_id="edge_E",
        lane_id="edge_E_0",
        distance_to_stop_line=8.0,
    )

    assert constraint.stop_position == 6.0
    assert controller.stop_constraint_active("icv_1")
    assert libsumo.vehicle.stops


def test_stop_constraint_released_on_enter() -> None:
    controller = SUMOWaitController()
    libsumo = _DummyLibsumo()
    controller.apply_wait(
        libsumo,
        vehicle_id="icv_1",
        edge_id="edge_E",
        lane_id="edge_E_0",
        distance_to_stop_line=8.0,
    )

    controller.release(libsumo, "icv_1")

    assert not controller.stop_constraint_active("icv_1")
    assert libsumo.vehicle.resumed == ["icv_1"]

    controller.release(libsumo, "icv_1")
    assert libsumo.vehicle.resumed == ["icv_1"]


def test_kinematic_wait_has_no_persistent_route_stop() -> None:
    controller = SUMOWaitController(
        mode="kinematic_stop", control_interval=0.2, comfortable_deceleration=3.0
    )
    libsumo = _DummyLibsumo()

    controller.apply_wait(
        libsumo,
        vehicle_id="icv_1",
        edge_id="edge_E",
        lane_id="edge_E_0",
        distance_to_stop_line=8.0,
    )
    controller.release(libsumo, "icv_1")

    assert not libsumo.vehicle.stops
    assert libsumo.vehicle.slowdowns
    assert libsumo.vehicle.speed_commands == [("icv_1", -1.0)]


def test_kinematic_wait_releases_a_stopped_follower_toward_stop_line() -> None:
    controller = SUMOWaitController(
        mode="kinematic_stop", control_interval=0.2, comfortable_deceleration=3.0
    )
    libsumo = _DummyLibsumo()
    libsumo.vehicle.current_speed = 0.0

    controller.apply_wait(
        libsumo,
        vehicle_id="icv_1",
        edge_id="edge_E",
        lane_id="edge_E_0",
        distance_to_stop_line=8.0,
    )

    assert 0.0 < libsumo.vehicle.slowdowns[-1][1] <= 0.2 + 1.0e-9


def test_kinematic_wait_never_accelerates_a_moving_vehicle() -> None:
    controller = SUMOWaitController(
        mode="kinematic_stop", control_interval=0.2, comfortable_deceleration=3.0
    )
    libsumo = _DummyLibsumo()
    libsumo.vehicle.current_speed = 0.89

    controller.apply_wait(
        libsumo,
        vehicle_id="icv_waiting",
        edge_id="edge_E",
        lane_id="edge_E_0",
        distance_to_stop_line=7.47,
    )

    assert libsumo.vehicle.slowdowns[-1][1] <= 0.89 + 1.0e-9


def test_kinematic_wait_honors_a_dynamic_upstream_buffer() -> None:
    controller = SUMOWaitController(
        mode="kinematic_stop", control_interval=0.2, comfortable_deceleration=3.0
    )
    libsumo = _DummyLibsumo()
    libsumo.vehicle.current_speed = 10.0

    constraint = controller.apply_wait(
        libsumo,
        vehicle_id="icv_staged",
        edge_id="edge_E",
        lane_id="edge_E_0",
        distance_to_stop_line=30.0,
        stop_line_buffer=12.0,
    )

    assert constraint.stop_position == 18.0
    assert libsumo.vehicle.slowdowns[-1][1] < 10.0


def test_discrete_kinematic_wait_respects_deceleration_and_stop_buffer() -> None:
    interval = 0.2
    deceleration = 3.0
    distance_to_line = 47.67
    speed = 13.89

    for _ in range(60):
        target = _discrete_braking_envelope_speed(
            remaining_distance=max(0.0, distance_to_line - 2.0 - 0.01),
            current_speed=speed,
            control_interval=interval,
            deceleration=deceleration,
        )
        target = min(13.89, target)
        assert speed - target <= deceleration * interval + 1.0e-9
        distance_to_line -= (speed + target) * interval / 2.0
        speed = target
        if speed <= 1.0e-6:
            break

    assert speed <= 1.0e-6
    assert distance_to_line >= 2.0 - 1.0e-3


def test_discrete_stop_proof_matches_late_wait_actuator_state() -> None:
    assert discrete_stop_before_line_possible(
        distance_to_stop_line=2.4330341484220894,
        current_speed=1.4941863815800445,
        stop_line_buffer=0.1,
        control_interval=0.2,
        deceleration=3.0,
    )
    assert not discrete_stop_before_line_possible(
        distance_to_stop_line=0.2,
        current_speed=2.0,
        stop_line_buffer=0.1,
        control_interval=0.2,
        deceleration=3.0,
    )


def test_late_kinematic_wait_command_is_comfortably_bounded() -> None:
    controller = SUMOWaitController(
        mode="kinematic_stop", control_interval=0.2, comfortable_deceleration=3.0
    )
    libsumo = _DummyLibsumo()
    libsumo.vehicle.current_speed = 13.89

    controller.apply_wait(
        libsumo,
        vehicle_id="icv_late",
        edge_id="edge_E",
        lane_id="edge_E_0",
        distance_to_stop_line=10.0,
    )

    target = libsumo.vehicle.slowdowns[-1][1]
    assert target >= 13.89 - 3.0 * 0.2 - 1.0e-9


def test_inside_vehicle_not_returned_to_normal_wait() -> None:
    decision = ICVGate().decide(
        vehicle_id="icv_1",
        grant_valid=False,
        tactical_decision=None,
        safety_decision=None,
        inside_conflict_zone=True,
        previous_control_mode=ControlMode.RULE_ENTER,
    )

    assert decision.control_mode == ControlMode.RULE_ENTER


def test_non_conflicting_icvs_can_be_granted_together() -> None:
    scenario = _scenario("two_non_conflicting_icvs_parallel_grant")

    assert scenario["action_match"] is True
    assert "RULE_ENTER" in scenario["actual_action"]
    assert scenario["issued_grant_count"] == 2


def test_conflicting_icvs_not_granted_together() -> None:
    scenario = _scenario("two_conflicting_icvs_not_granted_together")

    assert scenario["action_match"] is True
    assert scenario["issued_grant_count"] == 1
    assert _summary()["conflicting_parallel_grant_count"] == 0


def test_multiple_icvs_finish_without_deadlock() -> None:
    scenario = _scenario("multiple_icvs_no_deadlock")

    assert scenario["action_match"] is True
    assert scenario["deadlock"] is False
    assert scenario["sumo_all_completed"] is True


def test_hdv_never_receives_icv_grant() -> None:
    rows = _grant_rows()

    assert all(not row["vehicle_id"].startswith("hdv") for row in rows)


def test_all_m6_runs_use_libsumo() -> None:
    summary = _summary()

    assert summary["requested_backend"] == "libsumo"
    assert summary["actual_backend"] == "libsumo"
    assert summary["backend_fallback_used"] is False
    assert all(row["actual_backend"] == "libsumo" for row in summary["scenarios"])


def test_rule_motion_proxy_rejects_wait_vehicle() -> None:
    proxy = RuleMotionProxy()
    try:
        proxy.apply(
            _DummyLibsumo(),
            vehicle_id="icv_1",
            grant_valid=False,
            tactical_enter=False,
            safety_enter_allowed=False,
            speed_limit=13.89,
            downstream_available=True,
            leader_gap=None,
        )
    except ValueError as exc:
        assert "granted ENTER" in str(exc)
    else:
        raise AssertionError("RuleMotionProxy accepted a WAIT vehicle.")


def test_rule_motion_proxy_does_not_resume_without_a_wait_constraint() -> None:
    libsumo = _DummyLibsumo()

    RuleMotionProxy().apply(
        libsumo,
        vehicle_id="icv_1",
        grant_valid=True,
        tactical_enter=True,
        safety_enter_allowed=True,
        speed_limit=13.89,
        downstream_available=True,
        leader_gap=None,
    )

    assert libsumo.vehicle.resumed == []


def test_rule_motion_proxy_applies_reservation_target_speed() -> None:
    libsumo = _DummyLibsumo()

    result = RuleMotionProxy().apply(
        libsumo,
        vehicle_id="icv_1",
        grant_valid=True,
        tactical_enter=True,
        safety_enter_allowed=True,
        speed_limit=13.89,
        downstream_available=True,
        leader_gap=None,
        target_speed=7.5,
        control_interval=0.2,
    )

    assert result.applied
    assert result.reason_code == "spatiotemporal_reservation_speed_control"
    assert libsumo.vehicle.slowdowns == [("icv_1", 7.5, 0.2)]


def _summary() -> dict:
    _ensure_outputs()
    return json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))


def _scenario(name: str) -> dict:
    return next(row for row in _summary()["scenarios"] if row["scenario"] == name)


def _grant_rows() -> list[dict[str, str]]:
    _ensure_outputs()
    with (PROJECT_ROOT / "outputs" / "icv_gate_validation" / "grant_log.csv").open(
        newline="",
        encoding="utf-8",
    ) as file:
        return list(csv.DictReader(file))


def _ensure_outputs() -> None:
    if SUMMARY_PATH.exists():
        return
    subprocess.run(
        [sys.executable, "scripts/15_build_phase_library.py"],
        cwd=PROJECT_ROOT,
        check=True,
    )
    subprocess.run(
        [sys.executable, "scripts/16_validate_icv_gate.py"],
        cwd=PROJECT_ROOT,
        check=True,
    )


def _phase_for(movement_id: str) -> dict:
    _ensure_outputs()
    library = json.loads(PHASE_LIBRARY_PATH.read_text(encoding="utf-8"))
    return next(phase for phase in library["phases"] if phase["movement_ids"] == [movement_id])


def _request(
    vehicle_id: str,
    movement_id: str,
    *,
    lane_id: str | None = None,
    distance: float = 8.0,
) -> ICVRequest:
    return ICVRequest(
        vehicle_id=vehicle_id,
        movement_id=movement_id,
        approach=movement_id[0],
        turn=movement_id[2],
        lane_id=lane_id or f"edge_{movement_id[0]}_0",
        distance_to_stop_line=distance,
        speed=3.0,
        request_time=0.0,
        waiting_time=3.0,
        estimated_arrival_time=2.0,
        downstream_available=True,
        inside_conflict_zone=False,
    )


def _tactical(action: TacticalAction) -> TacticalDecision:
    return TacticalDecision(
        tactical_action=action,
        reason_code="test",
        safety_checks={"test": action == TacticalAction.ENTER},
        grant_remaining_time=3.0,
        conflicting_vehicle_ids=(),
        downstream_available=True,
    )


def _safety(allowed: bool) -> SafetyDecision:
    return SafetyDecision(
        allowed=allowed,
        failed_checks=() if allowed else ("test_failed",),
        conflicting_vehicle_ids=(),
        conflict_zones=(),
        override_action=None if allowed else "SUMO_WAIT",
        decision_trace=("test",),
    )


class _DummyVehicle:
    def __init__(self) -> None:
        self.stops = []
        self.resumed = []
        self.slowdowns = []
        self.speed_commands = []
        self.current_speed = 10.0

    def setStop(self, vehicle_id: str, edge_id: str, pos: float, laneIndex: int, duration: float) -> None:
        self.stops.append((vehicle_id, edge_id, pos, laneIndex, duration))

    def resume(self, vehicle_id: str) -> None:
        self.resumed.append(vehicle_id)

    def getSpeed(self, vehicle_id: str) -> float:
        del vehicle_id
        return self.current_speed

    def slowDown(self, vehicle_id: str, speed: float, duration: float) -> None:
        self.slowdowns.append((vehicle_id, speed, duration))

    def setSpeed(self, vehicle_id: str, speed: float) -> None:
        self.speed_commands.append((vehicle_id, speed))


class _DummyLibsumo:
    def __init__(self) -> None:
        self.vehicle = _DummyVehicle()
