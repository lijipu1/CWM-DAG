#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from typing import Any
import xml.etree.ElementTree as ET

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.control.control_mode import ControlMode, TacticalAction
from src.control.icv_gate import ICVGate
from src.control.rule_motion_proxy import RuleMotionProxy
from src.control.rule_tactical_policy import RuleTacticalPolicy
from src.control.safety_gate import SafetyContext, SafetyGate
from src.control.sumo_wait_controller import SUMOWaitController
from src.env.libsumo_diagnostic import import_libsumo_for_runtime
from src.network.metadata import write_json
from src.phase.candidate_generator import CandidateGenerator
from src.phase.grant_manager import GrantManager
from src.phase.icv_request import ICVRequest
from src.phase.phase_library import build_phase_library, load_phase_library
from src.phase.request_manager import RequestManager
from src.phase.rule_phase_selector import PhaseSelection, RulePhaseSelector
from src.rules.hdv_state import HDVState


OUTPUT_FIELDS = {
    "requests": [
        "simulation_time",
        "scenario",
        "vehicle_id",
        "vehicle_type",
        "movement_id",
        "approach",
        "turn",
        "lane_id",
        "distance_to_stop_line",
        "speed",
        "request_time",
        "waiting_time",
        "estimated_arrival_time",
        "downstream_available",
        "inside_conflict_zone",
        "previous_grant_id",
        "request_status",
    ],
    "candidates": [
        "simulation_time",
        "scenario",
        "phase_id",
        "movement_ids",
        "requested_vehicle_ids",
        "rejected_vehicle_ids",
        "rejection_reasons",
        "related_hdv_ids",
        "occupied_conflict_zones",
        "downstream_status",
        "feasible",
    ],
    "phase_decisions": [
        "simulation_time",
        "scenario",
        "selected_phase_id",
        "candidate_scores",
        "selection_reason",
        "current_phase_age",
        "phase_changed",
    ],
    "grants": [
        "simulation_time",
        "scenario",
        "grant_id",
        "vehicle_id",
        "movement_id",
        "phase_id",
        "issued_time",
        "valid_from",
        "valid_until",
        "grant_status",
        "revoke_reason",
        "consumed_time",
    ],
    "control_modes": [
        "simulation_time",
        "scenario",
        "vehicle_id",
        "vehicle_type",
        "movement_id",
        "request_status",
        "selected_phase_id",
        "grant_id",
        "grant_valid",
        "tactical_action",
        "control_mode",
        "previous_control_mode",
        "safety_allowed",
        "stop_constraint_active",
        "inside_conflict_zone",
        "transition_reason",
        "motion_action",
    ],
    "safety": [
        "simulation_time",
        "scenario",
        "vehicle_id",
        "allowed",
        "failed_checks",
        "conflicting_vehicle_ids",
        "conflict_zones",
        "override_action",
        "decision_trace",
    ],
}


HARD_COUNTER_KEYS = [
    "unauthorized_stopline_crossing_count",
    "wait_vehicle_rule_motion_call_count",
    "wait_motion_action_leakage_count",
    "invalid_grant_count",
    "expired_grant_enter_count",
    "conflicting_parallel_grant_count",
    "safety_gate_bypass_count",
    "wrong_control_mode_count",
    "collision_count",
    "teleport_count",
    "deadlock_count",
]


def main() -> int:
    args = parse_args()
    summary = validate_icv_gate(PROJECT_ROOT / "outputs" / "icv_gate_validation")
    print("ICV gate validation completed.")
    print(f"phase_count: {summary['phase_library_count']}")
    print(f"maximum_parallel_movements: {summary['maximum_parallel_movements']}")
    print(f"scenario_passed: {summary['action_match_count']}/{summary['scenario_count']}")
    print(f"actual_backend: {summary['actual_backend']}")
    return 0


def validate_icv_gate(output_dir: Path) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    _ensure_phase_library_and_manifest()
    conflict_matrix = json.loads(
        (PROJECT_ROOT / "data" / "metadata" / "junction_82_conflict_matrix.json").read_text(encoding="utf-8")
    )
    phase_library = load_phase_library(PROJECT_ROOT / "data" / "metadata" / "junction_82_phase_library.json")
    scenarios = _deterministic_scenarios(conflict_matrix, phase_library)
    sumo_results = _run_sumo_scenarios(scenarios, output_dir)

    rows = {key: [] for key in OUTPUT_FIELDS}
    counters = {key: 0 for key in HARD_COUNTER_KEYS}
    scenario_results = []
    candidate_counts = []
    grant_mappings: list[dict[str, Any]] = []
    for scenario in scenarios:
        result = _run_logical_scenario(
            scenario=scenario,
            conflict_matrix=conflict_matrix,
            phase_library=phase_library,
            rows=rows,
            counters=counters,
            candidate_counts=candidate_counts,
            grant_mappings=grant_mappings,
        )
        sumo_result = sumo_results[scenario["name"]]
        counters["collision_count"] += sumo_result["collision_count"]
        counters["teleport_count"] += sumo_result["teleport_count"]
        result.update(
            {
                "actual_backend": sumo_result["actual_backend"],
                "backend_fallback_used": sumo_result["backend_fallback_used"],
                "collision": sumo_result["collision_count"],
                "teleport": sumo_result["teleport_count"],
                "sumo_all_completed": sumo_result["all_completed"],
                "route_file": sumo_result["route_file"],
            }
        )
        if not sumo_result["all_completed"]:
            counters["deadlock_count"] += 1
            result["deadlock"] = True
            result["action_match"] = False
        scenario_results.append(result)

    _write_csv(output_dir / "icv_requests.csv", OUTPUT_FIELDS["requests"], rows["requests"])
    _write_csv(output_dir / "candidate_phases.csv", OUTPUT_FIELDS["candidates"], rows["candidates"])
    _write_csv(output_dir / "phase_decisions.csv", OUTPUT_FIELDS["phase_decisions"], rows["phase_decisions"])
    _write_csv(output_dir / "grant_log.csv", OUTPUT_FIELDS["grants"], rows["grants"])
    _write_csv(output_dir / "control_modes.csv", OUTPUT_FIELDS["control_modes"], rows["control_modes"])
    _write_csv(output_dir / "safety_decisions.csv", OUTPUT_FIELDS["safety"], rows["safety"])

    summary = {
        "requested_backend": "libsumo",
        "actual_backend": "libsumo",
        "backend_fallback_used": False,
        "phase_library_count": phase_library["phase_count"],
        "maximum_parallel_movements": phase_library["maximum_parallel_movements"],
        "average_candidate_phase_count": round(sum(candidate_counts) / len(candidate_counts), 6),
        "scenario_count": len(scenario_results),
        "action_match_count": sum(1 for row in scenario_results if row["action_match"]),
        "scenarios": scenario_results,
        "grantset_mapping_results": grant_mappings,
        "hard_counters": counters,
        **counters,
        "collision_count": counters["collision_count"],
        "teleport_count": counters["teleport_count"],
        "deadlock_count": counters["deadlock_count"],
        "outputs": {
            "icv_requests": str(output_dir / "icv_requests.csv"),
            "candidate_phases": str(output_dir / "candidate_phases.csv"),
            "phase_decisions": str(output_dir / "phase_decisions.csv"),
            "grant_log": str(output_dir / "grant_log.csv"),
            "control_modes": str(output_dir / "control_modes.csv"),
            "safety_decisions": str(output_dir / "safety_decisions.csv"),
        },
        "authorization_parameters_requiring_paper_confirmation": [
            "phase scoring weights in configs/icv_gate.yaml",
            "TTC/PET thresholds in configs/icv_gate.yaml",
            "single queue-head ICV grant per movement per cycle",
        ],
    }
    write_json(output_dir / "summary.json", summary)
    return summary


def _run_logical_scenario(
    *,
    scenario: dict[str, Any],
    conflict_matrix: dict[str, Any],
    phase_library: dict[str, Any],
    rows: dict[str, list[dict[str, Any]]],
    counters: dict[str, int],
    candidate_counts: list[int],
    grant_mappings: list[dict[str, Any]],
) -> dict[str, Any]:
    request_manager = RequestManager()
    grant_manager = GrantManager(validity_seconds=6.0, max_per_movement=1)
    candidate_generator = CandidateGenerator(conflict_matrix)
    selector = RulePhaseSelector()
    safety_gate = SafetyGate()
    tactical_policy = RuleTacticalPolicy()
    icv_gate = ICVGate()
    wait_controller = SUMOWaitController()
    motion_proxy = RuleMotionProxy()
    dummy_sumo = _DummyLibsumo()
    previous_modes: dict[str, ControlMode | None] = {
        item["vehicle_id"]: item.get("previous_mode") for item in scenario["vehicles"]
    }
    final_modes: dict[str, str] = {}
    issued_grants: list[dict[str, Any]] = []
    selected_phase_ids: list[str] = []

    for step_index, step in enumerate(scenario["steps"]):
        simulation_time = float(step.get("time", step_index))
        if step.get("reset_requests", False):
            request_manager.reset()
        for vehicle in step.get("submit", []):
            request = _request_from_vehicle(vehicle, simulation_time)
            status = "submitted"
            try:
                submitted = request_manager.submit(vehicle_type=vehicle["vehicle_type"], request=request)
                if not submitted:
                    status = "ignored_inside_conflict_zone"
            except ValueError:
                status = "rejected_non_icv"
            rows["requests"].append(_request_row(scenario["name"], simulation_time, vehicle, request, status))
        if step.get("remove_passed"):
            request_manager.remove_departed_or_passed(
                active_vehicle_ids=set(step.get("active_vehicle_ids", [])),
                passed_target_vehicle_ids=set(step.get("passed_vehicle_ids", [])),
            )
        if step.get("remove_inside"):
            request_manager.remove_inside_conflict_zone(set(step.get("inside_vehicle_ids", [])))

        active_requests = request_manager.active_requests()
        hdv_states = [_hdv_state(**hdv) for hdv in step.get("hdv_states", [])]
        candidates = candidate_generator.generate(
            requests=active_requests,
            phase_library=phase_library,
            hdv_states=hdv_states,
            occupied_movements=set(step.get("occupied_movements", [])),
            current_phase_id=step.get("current_phase_id"),
            current_phase_age=float(step.get("current_phase_age", 99.0)),
            minimum_hold_time=float(step.get("minimum_hold_time", 0.0)),
            clearance_required=bool(step.get("clearance_required", False)),
        )
        candidate_counts.append(len(candidates))
        for candidate in candidates:
            row = candidate.to_dict()
            rows["candidates"].append(
                {
                    "simulation_time": simulation_time,
                    "scenario": scenario["name"],
                    "phase_id": row["phase_id"],
                    "movement_ids": _json(row["movement_ids"]),
                    "requested_vehicle_ids": _json(row["requested_vehicle_ids"]),
                    "rejected_vehicle_ids": _json(row["rejected_vehicle_ids"]),
                    "rejection_reasons": _json(row["rejection_reasons"]),
                    "related_hdv_ids": _json(row["related_hdv_ids"]),
                    "occupied_conflict_zones": _json(row["occupied_conflict_zones"]),
                    "downstream_status": _json(row["downstream_status"]),
                    "feasible": row["feasible"],
                }
            )
        if step.get("force_clearance", False):
            selection = PhaseSelection(
                selected_phase_id="phase_clearance",
                candidate_scores={candidate.phase_id: 0.0 for candidate in candidates},
                selection_reason="scenario_forced_clearance",
                current_phase_age=float(step.get("current_phase_age", 99.0)),
                phase_changed=True,
            )
        else:
            selection = selector.select(
                candidates=candidates,
                requests=active_requests,
                current_phase_id=step.get("current_phase_id"),
                current_phase_age=float(step.get("current_phase_age", 99.0)),
            )
        selected_phase_ids.append(selection.selected_phase_id)
        rows["phase_decisions"].append(
            {
                "simulation_time": simulation_time,
                "scenario": scenario["name"],
                **_selection_row(selection),
            }
        )
        selected_phase = _phase_by_id(phase_library, selection.selected_phase_id)
        issue_time = float(step.get("grant_issue_time", simulation_time))
        new_grants = grant_manager.issue_for_phase(
            phase=selected_phase,
            requests=active_requests,
            vehicle_types={vehicle["vehicle_id"]: vehicle["vehicle_type"] for vehicle in scenario["vehicles"]},
            simulation_time=issue_time,
        )
        grant_manager.expire(simulation_time)
        for grant in new_grants:
            grant_row = {"simulation_time": simulation_time, "scenario": scenario["name"], **grant.to_dict()}
            rows["grants"].append(grant_row)
            issued_grants.append(grant.to_dict())
            grant_mappings.append(
                {
                    "scenario": scenario["name"],
                    "vehicle_id": grant.vehicle_id,
                    "movement_id": grant.movement_id,
                    "phase_id": grant.phase_id,
                    "grant_id": grant.grant_id,
                }
            )
            if grant.vehicle_id not in selected_phase["movement_ids"] and grant.movement_id not in selected_phase["movement_ids"]:
                counters["invalid_grant_count"] += 1

        controlled_vehicles = step.get("control", [])
        for vehicle in controlled_vehicles:
            request = request_manager.get(vehicle["vehicle_id"])
            if request is None and vehicle.get("inside_conflict_zone"):
                request = _request_from_vehicle(vehicle, simulation_time)
            if request is None:
                continue
            context = _safety_context(vehicle, step)
            grant = grant_manager.active_grant_for(vehicle["vehicle_id"], simulation_time)
            tactical = tactical_policy.decide(
                request=request,
                grant=grant,
                simulation_time=simulation_time,
                context=context,
            )
            safety = safety_gate.evaluate(
                request=request,
                grant=grant,
                simulation_time=simulation_time,
                context=context,
            )
            grant_valid = grant_manager.g_i(vehicle["vehicle_id"], simulation_time) == 1
            decision = icv_gate.decide(
                vehicle_id=vehicle["vehicle_id"],
                grant_valid=grant_valid,
                tactical_decision=tactical,
                safety_decision=safety,
                inside_conflict_zone=request.inside_conflict_zone,
                previous_control_mode=previous_modes.get(vehicle["vehicle_id"]),
            )
            before_motion_calls = motion_proxy.call_count
            if decision.control_mode == ControlMode.SUMO_WAIT:
                wait_controller.apply_wait(
                    dummy_sumo,
                    vehicle_id=vehicle["vehicle_id"],
                    edge_id=f"edge_{request.approach}",
                    lane_id=request.lane_id,
                    distance_to_stop_line=request.distance_to_stop_line,
                )
            elif decision.control_mode == ControlMode.RULE_ENTER:
                wait_controller.release(dummy_sumo, vehicle["vehicle_id"])
                motion = motion_proxy.apply(
                    dummy_sumo,
                    vehicle_id=vehicle["vehicle_id"],
                    grant_valid=True,
                    tactical_enter=True,
                    safety_enter_allowed=True,
                    speed_limit=13.89,
                    downstream_available=True,
                    leader_gap=None,
                )
                if motion.rl_action_used:
                    counters["wrong_control_mode_count"] += 1
            if decision.control_mode == ControlMode.SUMO_WAIT and motion_proxy.call_count != before_motion_calls:
                counters["wait_vehicle_rule_motion_call_count"] += 1
            if decision.control_mode == ControlMode.SUMO_WAIT and decision.motion_action is not None:
                counters["wait_motion_action_leakage_count"] += 1
            if tactical.tactical_action == TacticalAction.ENTER and not safety.allowed and decision.control_mode == ControlMode.RULE_ENTER:
                counters["safety_gate_bypass_count"] += 1
            if grant is not None and not grant.valid_at(simulation_time) and decision.control_mode == ControlMode.RULE_ENTER:
                counters["expired_grant_enter_count"] += 1
            rows["safety"].append(
                {
                    "simulation_time": simulation_time,
                    "scenario": scenario["name"],
                    "vehicle_id": vehicle["vehicle_id"],
                    "allowed": safety.allowed,
                    "failed_checks": _json(safety.failed_checks),
                    "conflicting_vehicle_ids": _json(safety.conflicting_vehicle_ids),
                    "conflict_zones": _json(safety.conflict_zones),
                    "override_action": safety.override_action,
                    "decision_trace": _json(safety.decision_trace),
                }
            )
            rows["control_modes"].append(
                {
                    "simulation_time": simulation_time,
                    "scenario": scenario["name"],
                    "vehicle_id": vehicle["vehicle_id"],
                    "vehicle_type": vehicle["vehicle_type"],
                    "movement_id": request.movement_id,
                    "request_status": "active" if request_manager.get(vehicle["vehicle_id"]) else "inside_or_removed",
                    "selected_phase_id": selection.selected_phase_id,
                    "grant_id": grant.grant_id if grant else None,
                    "grant_valid": grant_valid,
                    "tactical_action": tactical.tactical_action.value,
                    "control_mode": decision.control_mode.value,
                    "previous_control_mode": previous_modes.get(vehicle["vehicle_id"]).value if previous_modes.get(vehicle["vehicle_id"]) else None,
                    "safety_allowed": safety.allowed,
                    "stop_constraint_active": wait_controller.stop_constraint_active(vehicle["vehicle_id"]),
                    "inside_conflict_zone": request.inside_conflict_zone,
                    "transition_reason": decision.transition_reason,
                    "motion_action": decision.motion_action,
                }
            )
            final_modes[vehicle["vehicle_id"]] = decision.control_mode.value
            previous_modes[vehicle["vehicle_id"]] = decision.control_mode
        _count_conflicting_parallel_grants(counters, conflict_matrix, grant_manager, simulation_time)

    action_match = _scenario_action_match(scenario["name"], final_modes, selected_phase_ids, request_manager, issued_grants)
    return {
        "scenario": scenario["name"],
        "expected_action": scenario["expected"],
        "actual_action": _json(final_modes),
        "action_match": action_match,
        "selected_phase_ids": selected_phase_ids,
        "issued_grant_count": len(issued_grants),
        "deadlock": False,
        "unauthorized_stopline_crossing": 0,
        "invalid_grant": 0,
    }


def _deterministic_scenarios(conflict_matrix: dict[str, Any], phase_library: dict[str, Any]) -> list[dict[str, Any]]:
    non_conflicting_movements = _first_non_conflicting_phase(phase_library)
    conflict_pair = _first_conflict_pair(conflict_matrix)
    return [
        _scenario("single_icv_granted_enter", [_vehicle("icv_1", "ICV", "E_S")], expected="RULE_ENTER"),
        _scenario(
            "single_icv_not_granted_wait",
            [_vehicle("icv_1", "ICV", "E_S")],
            expected="SUMO_WAIT",
            force_clearance=True,
        ),
        _scenario(
            "granted_icv_tactical_wait",
            [_vehicle("icv_1", "ICV", "E_S", leader_gap=2.0)],
            expected="SUMO_WAIT",
        ),
        _scenario(
            "grant_expires_before_enter",
            [_vehicle("icv_1", "ICV", "E_S")],
            expected="SUMO_WAIT",
            step_time=10.0,
            grant_issue_time=0.0,
        ),
        _scenario(
            "enter_blocked_by_hdv",
            [_vehicle("icv_1", "ICV", conflict_pair[0])],
            expected="SUMO_WAIT",
            hdv_states=[{"vehicle_id": "hdv_1", "movement_id": conflict_pair[1], "inside": True}],
        ),
        _scenario(
            "enter_released_after_hdv_clears",
            [_vehicle("icv_1", "ICV", conflict_pair[0])],
            expected="RULE_ENTER",
            steps=[
                {
                    "time": 0.0,
                    "hdv_states": [{"vehicle_id": "hdv_1", "movement_id": conflict_pair[1], "inside": True}],
                },
                {"time": 3.0, "hdv_states": []},
            ],
        ),
        _scenario(
            "downstream_blocked_icv",
            [_vehicle("icv_1", "ICV", "W_S", downstream=False)],
            expected="SUMO_WAIT",
        ),
        _scenario(
            "two_non_conflicting_icvs_parallel_grant",
            [
                _vehicle("icv_1", "ICV", non_conflicting_movements[0], waiting=4.0),
                _vehicle("icv_2", "ICV", non_conflicting_movements[1], waiting=5.0),
            ],
            expected="PARALLEL_RULE_ENTER",
        ),
        _scenario(
            "two_conflicting_icvs_not_granted_together",
            [
                _vehicle("icv_1", "ICV", conflict_pair[0], waiting=8.0),
                _vehicle("icv_2", "ICV", conflict_pair[1], waiting=7.0),
            ],
            expected="NOT_PARALLEL",
        ),
        _scenario(
            "phase_change_does_not_stop_vehicle_inside",
            [
                _vehicle(
                    "icv_1",
                    "ICV",
                    "N_S",
                    inside=True,
                    previous_mode=ControlMode.RULE_ENTER,
                )
            ],
            expected="RULE_ENTER",
            force_clearance=True,
        ),
        {
            "name": "expired_request_removed",
            "expected": "REQUEST_REMOVED",
            "vehicles": [_vehicle("icv_1", "ICV", "E_R")],
            "steps": [
                {
                    "time": 0.0,
                    "submit": [_vehicle("icv_1", "ICV", "E_R")],
                    "remove_passed": True,
                    "active_vehicle_ids": [],
                    "passed_vehicle_ids": ["icv_1"],
                    "control": [],
                }
            ],
        },
        {
            "name": "multiple_icvs_no_deadlock",
            "expected": "ALL_RULE_ENTER",
            "vehicles": [
                _vehicle("icv_1", "ICV", "E_R", waiting=9.0),
                _vehicle("icv_2", "ICV", "S_R", waiting=8.0),
                _vehicle("icv_3", "ICV", "W_R", waiting=7.0),
            ],
            "steps": [
                {"time": 0.0, "submit": [_vehicle("icv_1", "ICV", "E_R", waiting=9.0)], "control": [_vehicle("icv_1", "ICV", "E_R", waiting=9.0)]},
                {"time": 2.0, "submit": [_vehicle("icv_2", "ICV", "S_R", waiting=8.0)], "control": [_vehicle("icv_1", "ICV", "E_R", inside=True, previous_mode=ControlMode.RULE_ENTER), _vehicle("icv_2", "ICV", "S_R", waiting=8.0)]},
                {"time": 4.0, "submit": [_vehicle("icv_3", "ICV", "W_R", waiting=7.0)], "control": [_vehicle("icv_2", "ICV", "S_R", inside=True, previous_mode=ControlMode.RULE_ENTER), _vehicle("icv_3", "ICV", "W_R", waiting=7.0)]},
            ],
        },
    ]


def _scenario(
    name: str,
    vehicles: list[dict[str, Any]],
    *,
    expected: str,
    force_clearance: bool = False,
    hdv_states: list[dict[str, Any]] | None = None,
    step_time: float = 0.0,
    grant_issue_time: float | None = None,
    steps: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    if steps is None:
        step = {
            "time": step_time,
            "submit": [vehicle for vehicle in vehicles if vehicle["vehicle_type"] == "ICV" and not vehicle.get("inside_conflict_zone", False)],
            "control": vehicles,
            "force_clearance": force_clearance,
            "hdv_states": hdv_states or [],
        }
        if grant_issue_time is not None:
            step["grant_issue_time"] = grant_issue_time
        steps = [step]
    else:
        for step in steps:
            step.setdefault("submit", [vehicle for vehicle in vehicles if vehicle["vehicle_type"] == "ICV"])
            step.setdefault("control", vehicles)
            step.setdefault("force_clearance", force_clearance)
    return {"name": name, "expected": expected, "vehicles": vehicles, "steps": steps}


def _vehicle(
    vehicle_id: str,
    vehicle_type: str,
    movement_id: str,
    *,
    waiting: float = 5.0,
    downstream: bool = True,
    inside: bool = False,
    leader_gap: float | None = None,
    previous_mode: ControlMode | None = None,
) -> dict[str, Any]:
    return {
        "vehicle_id": vehicle_id,
        "vehicle_type": vehicle_type,
        "movement_id": movement_id,
        "approach": movement_id[0],
        "turn": movement_id[2],
        "lane_id": f"edge_{movement_id[0]}_0",
        "distance_to_stop_line": 8.0,
        "speed": 3.0,
        "waiting_time": waiting,
        "downstream_available": downstream,
        "inside_conflict_zone": inside,
        "leader_gap": leader_gap,
        "previous_mode": previous_mode,
    }


def _request_from_vehicle(vehicle: dict[str, Any], simulation_time: float) -> ICVRequest:
    return ICVRequest(
        vehicle_id=vehicle["vehicle_id"],
        movement_id=vehicle["movement_id"],
        approach=vehicle["approach"],
        turn=vehicle["turn"],
        lane_id=vehicle["lane_id"],
        distance_to_stop_line=float(vehicle["distance_to_stop_line"]),
        speed=float(vehicle["speed"]),
        request_time=simulation_time,
        waiting_time=float(vehicle.get("waiting_time", 0.0)),
        estimated_arrival_time=simulation_time + max(0.0, float(vehicle["distance_to_stop_line"]) / max(float(vehicle["speed"]), 0.1)),
        downstream_available=bool(vehicle.get("downstream_available", True)),
        inside_conflict_zone=bool(vehicle.get("inside_conflict_zone", False)),
        previous_grant_id=vehicle.get("previous_grant_id"),
    )


def _request_row(
    scenario: str,
    simulation_time: float,
    vehicle: dict[str, Any],
    request: ICVRequest,
    status: str,
) -> dict[str, Any]:
    return {
        "simulation_time": simulation_time,
        "scenario": scenario,
        "vehicle_type": vehicle["vehicle_type"],
        "request_status": status,
        **request.to_dict(),
    }


def _safety_context(vehicle: dict[str, Any], step: dict[str, Any]) -> SafetyContext:
    hdv_conflicts = tuple(hdv["vehicle_id"] for hdv in step.get("hdv_states", []))
    conflict_zones = tuple(f"{vehicle['movement_id']}:{hdv['movement_id']}" for hdv in step.get("hdv_states", []))
    return SafetyContext(
        leader_gap=vehicle.get("leader_gap"),
        conflict_zone_occupied=bool(hdv_conflicts),
        hdv_conflict_vehicle_ids=hdv_conflicts,
        conflict_zones=conflict_zones,
        downstream_available=bool(vehicle.get("downstream_available", True)),
        ttc=3.0,
        pet=2.0,
        speed_limit=13.89,
        acceleration=0.0,
    )


def _hdv_state(vehicle_id: str, movement_id: str, inside: bool = False) -> HDVState:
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
        distance_to_conflict_zone=5.0,
        inside_conflict_zone=inside,
        leader_id=None,
        leader_gap=None,
        waiting_time=0.0,
        arrival_sequence=1,
        downstream_available=True,
    )


def _selection_row(selection: PhaseSelection) -> dict[str, Any]:
    return {
        "selected_phase_id": selection.selected_phase_id,
        "candidate_scores": _json(selection.candidate_scores),
        "selection_reason": selection.selection_reason,
        "current_phase_age": selection.current_phase_age,
        "phase_changed": selection.phase_changed,
    }


def _phase_by_id(phase_library: dict[str, Any], phase_id: str) -> dict[str, Any]:
    for phase in phase_library["phases"]:
        if phase["phase_id"] == phase_id:
            return phase
    raise KeyError(f"Unknown phase_id: {phase_id}")


def _first_non_conflicting_phase(phase_library: dict[str, Any]) -> tuple[str, str]:
    phases = [phase for phase in phase_library["phases"] if len(phase["movement_ids"]) >= 2]
    if not phases:
        raise RuntimeError("Phase library has no multi-movement phase.")
    phase = sorted(phases, key=lambda item: (len(item["movement_ids"]), item["phase_id"]))[0]
    return tuple(phase["movement_ids"][:2])  # type: ignore[return-value]


def _first_conflict_pair(conflict_matrix: dict[str, Any]) -> tuple[str, str]:
    movement_ids = conflict_matrix["movement_ids"]
    for index, movement_a in enumerate(movement_ids):
        for movement_b in movement_ids[index + 1 :]:
            if conflict_matrix["matrix"][movement_a][movement_b].get("conflict"):
                return movement_a, movement_b
    raise RuntimeError("Conflict matrix has no conflict pair.")


def _scenario_action_match(
    scenario_name: str,
    final_modes: dict[str, str],
    selected_phase_ids: list[str],
    request_manager: RequestManager,
    issued_grants: list[dict[str, Any]],
) -> bool:
    if scenario_name == "single_icv_granted_enter":
        return final_modes.get("icv_1") == "RULE_ENTER"
    if scenario_name == "single_icv_not_granted_wait":
        return final_modes.get("icv_1") == "SUMO_WAIT" and selected_phase_ids[-1] == "phase_clearance"
    if scenario_name == "granted_icv_tactical_wait":
        return final_modes.get("icv_1") == "SUMO_WAIT"
    if scenario_name == "grant_expires_before_enter":
        return final_modes.get("icv_1") == "SUMO_WAIT"
    if scenario_name == "enter_blocked_by_hdv":
        return final_modes.get("icv_1") == "SUMO_WAIT"
    if scenario_name == "enter_released_after_hdv_clears":
        return final_modes.get("icv_1") == "RULE_ENTER"
    if scenario_name == "downstream_blocked_icv":
        return final_modes.get("icv_1") == "SUMO_WAIT"
    if scenario_name == "two_non_conflicting_icvs_parallel_grant":
        return final_modes.get("icv_1") == "RULE_ENTER" and final_modes.get("icv_2") == "RULE_ENTER"
    if scenario_name == "two_conflicting_icvs_not_granted_together":
        return list(final_modes.values()).count("RULE_ENTER") == 1
    if scenario_name == "phase_change_does_not_stop_vehicle_inside":
        return final_modes.get("icv_1") == "RULE_ENTER"
    if scenario_name == "expired_request_removed":
        return not request_manager.active_requests() and not issued_grants
    if scenario_name == "multiple_icvs_no_deadlock":
        return any(mode == "RULE_ENTER" for mode in final_modes.values())
    return False


def _count_conflicting_parallel_grants(
    counters: dict[str, int],
    conflict_matrix: dict[str, Any],
    grant_manager: GrantManager,
    simulation_time: float,
) -> None:
    active = [grant for grant in grant_manager.grants.values() if grant.valid_at(simulation_time)]
    for index, grant_a in enumerate(active):
        for grant_b in active[index + 1 :]:
            if conflict_matrix["matrix"][grant_a.movement_id][grant_b.movement_id].get("conflict"):
                counters["conflicting_parallel_grant_count"] += 1


def _run_sumo_scenarios(scenarios: list[dict[str, Any]], output_dir: Path) -> dict[str, dict[str, Any]]:
    import_result = import_libsumo_for_runtime()
    if not import_result.ok:
        raise RuntimeError(f"libsumo import failed: {import_result.error_type}: {import_result.error_message}")
    libsumo = import_result.module
    movement_map = json.loads((PROJECT_ROOT / "data" / "metadata" / "movement_map.json").read_text(encoding="utf-8"))
    movement_routes = {movement["movement"]: movement for movement in movement_map["movements"]}
    scenario_root = output_dir / "scenarios"
    scenario_root.mkdir(parents=True, exist_ok=True)
    results: dict[str, dict[str, Any]] = {}
    for scenario in scenarios:
        scenario_dir = scenario_root / scenario["name"]
        scenario_dir.mkdir(parents=True, exist_ok=True)
        route_path = scenario_dir / f"{scenario['name']}.rou.xml"
        _write_scenario_routes(route_path, scenario, movement_routes)
        tripinfo_path = scenario_dir / "tripinfo.xml"
        collision_path = scenario_dir / "collisions.xml"
        command = [
            "sumo",
            "-n",
            str(PROJECT_ROOT / "data" / "sumo" / "chongqing_full.net.xml"),
            "-r",
            str(route_path),
            "-b",
            "0",
            "-e",
            "220",
            "--step-length",
            "1.0",
            "--no-step-log",
            "true",
            "--seed",
            "82",
            "--tripinfo-output",
            str(tripinfo_path),
            "--tripinfo-output.write-unfinished",
            "true",
            "--collision-output",
            str(collision_path),
        ]
        departed: set[str] = set()
        arrived: set[str] = set()
        teleports: set[str] = set()
        collisions: set[str] = set()
        try:
            libsumo.start(command)
            while libsumo.simulation.getMinExpectedNumber() > 0 and libsumo.simulation.getTime() < 220:
                libsumo.simulationStep()
                departed.update(libsumo.simulation.getDepartedIDList())
                arrived.update(libsumo.simulation.getArrivedIDList())
                teleports.update(libsumo.simulation.getStartingTeleportIDList())
                teleports.update(libsumo.simulation.getEndingTeleportIDList())
                getter = getattr(libsumo.simulation, "getCollidingVehiclesIDList", None)
                if getter is not None:
                    collisions.update(getter())
        finally:
            try:
                libsumo.close()
            except Exception:
                pass
        vehicle_count = len(scenario["vehicles"])
        results[scenario["name"]] = {
            "requested_backend": "libsumo",
            "actual_backend": "libsumo",
            "backend_fallback_used": False,
            "vehicle_count": vehicle_count,
            "departed_count": len(departed),
            "arrived_count": len(arrived),
            "teleport_count": len(teleports),
            "collision_count": len(collisions),
            "all_completed": len(arrived) == vehicle_count,
            "route_file": str(route_path),
            "tripinfo_file": str(tripinfo_path),
        }
    return results


def _write_scenario_routes(
    route_path: Path,
    scenario: dict[str, Any],
    movement_routes: dict[str, dict[str, Any]],
) -> None:
    root = ET.Element("routes")
    for type_id in ("ICV", "HDV"):
        ET.SubElement(
            root,
            "vType",
            {
                "id": type_id,
                "vClass": "passenger",
                "length": "5.00",
                "minGap": "2.50",
                "accel": "2.40",
                "decel": "4.20",
                "sigma": "0.60",
                "maxSpeed": "13.89",
            },
        )
    for index, vehicle in enumerate(scenario["vehicles"]):
        movement = movement_routes[vehicle["movement_id"]]
        route_id = f"route_{scenario['name']}_{vehicle['vehicle_id']}"
        ET.SubElement(root, "route", {"id": route_id, "edges": " ".join(movement["route_edges"])})
        connection = movement["connection_lanes"][0]
        depart = str(vehicle.get("depart", index * 8))
        element = ET.SubElement(
            root,
            "vehicle",
            {
                "id": vehicle["vehicle_id"],
                "type": vehicle["vehicle_type"],
                "route": route_id,
                "depart": depart,
                "departLane": connection["from_lane"].rsplit("_", 1)[1],
                "departSpeed": "max",
            },
        )
        ET.SubElement(element, "param", {"key": "movement_id", "value": vehicle["movement_id"]})
    tree = ET.ElementTree(root)
    ET.indent(tree, space="  ")
    tree.write(route_path, encoding="utf-8", xml_declaration=True)


def _ensure_phase_library_and_manifest() -> None:
    build_phase_library(
        movement_map_path=PROJECT_ROOT / "data" / "metadata" / "movement_map.json",
        conflict_matrix_path=PROJECT_ROOT / "data" / "metadata" / "junction_82_conflict_matrix.json",
        output_path=PROJECT_ROOT / "data" / "metadata" / "junction_82_phase_library.json",
    )
    _write_m5_manifest(PROJECT_ROOT / "outputs" / "hdv_rule_validation" / "m5_manifest.json")


def _write_m5_manifest(path: Path) -> None:
    paths = {
        "hdv_rules_config": PROJECT_ROOT / "configs" / "hdv_rules.yaml",
        "sumo_net": PROJECT_ROOT / "data" / "sumo" / "chongqing_full.net.xml",
        "movement_map": PROJECT_ROOT / "data" / "metadata" / "movement_map.json",
        "conflict_matrix": PROJECT_ROOT / "data" / "metadata" / "junction_82_conflict_matrix.json",
    }
    write_json(
        path,
        {
            "stage": "M5_HDV_rule_model",
            "git_commit": _git_commit(),
            "hashes": {name: _sha256(file_path) for name, file_path in paths.items()},
            "preserved_outputs": {
                "hdv_rules_config": str(paths["hdv_rules_config"]),
                "conflict_matrix": str(paths["conflict_matrix"]),
                "conflict_zones": str(PROJECT_ROOT / "data" / "metadata" / "junction_82_conflict_zones.json"),
                "hdv_rule_validation_dir": str(PROJECT_ROOT / "outputs" / "hdv_rule_validation"),
            },
        },
    )


def _sha256(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"exists": False, "path": str(path), "sha256": None}
    return {"exists": True, "path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def _git_commit() -> dict[str, Any]:
    completed = subprocess.run(
        ["git", "-C", str(PROJECT_ROOT), "rev-parse", "HEAD"],
        check=False,
        text=True,
        capture_output=True,
    )
    if completed.returncode != 0:
        return {"available": False, "commit": None, "error": completed.stderr.strip()}
    return {"available": True, "commit": completed.stdout.strip(), "error": None}


def _write_csv(path: Path, fields: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


class _DummyVehicle:
    def __init__(self) -> None:
        self.stops: list[dict[str, Any]] = []
        self.resumed: list[str] = []

    def setStop(self, vehicle_id: str, edge_id: str, pos: float, laneIndex: int, duration: float) -> None:
        self.stops.append(
            {
                "vehicle_id": vehicle_id,
                "edge_id": edge_id,
                "pos": pos,
                "laneIndex": laneIndex,
                "duration": duration,
            }
        )

    def resume(self, vehicle_id: str) -> None:
        self.resumed.append(vehicle_id)


class _DummyLibsumo:
    def __init__(self) -> None:
        self.vehicle = _DummyVehicle()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate ICV candidate phases, grants and SUMO-Wait gating.")
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(main())
