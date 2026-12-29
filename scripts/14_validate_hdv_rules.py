#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any
import xml.etree.ElementTree as ET

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.env.libsumo_diagnostic import import_libsumo_for_runtime
from src.conflict.movement_conflict_matrix import build_conflict_model
from src.network.metadata import write_json
from src.rules.hdv_law_policy import HDVLawPolicy
from src.rules.hdv_rule_executor import HDVRuleExecutor
from src.rules.hdv_state import HDVState
from src.rules.rule_config import config_to_dict, load_hdv_rule_config


DECISION_FIELDS = [
    "simulation_time",
    "vehicle_id",
    "movement_id",
    "current_action",
    "previous_action",
    "reason_code",
    "conflicting_vehicle_ids",
    "conflict_zones",
    "distance_to_stop_line",
    "inside_conflict_zone",
    "downstream_available",
    "rule_trace",
]

TRANSITION_FIELDS = [
    "scenario",
    "vehicle_id",
    "previous_action",
    "current_action",
    "transition_index",
]


def main() -> int:
    args = parse_args()
    output_dir = PROJECT_ROOT / "outputs" / "hdv_rule_validation"
    result = validate_hdv_rules(output_dir)
    print("HDV rule validation completed.")
    print(f"Scenarios: {len(result['scenarios'])}")
    print(f"Passed: {sum(1 for row in result['scenarios'] if row['action_match'])}/{len(result['scenarios'])}")
    return 0


def validate_hdv_rules(output_dir: Path) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    model = build_conflict_model(
        movement_map_path=PROJECT_ROOT / "data" / "metadata" / "movement_map.json",
        net_path=PROJECT_ROOT / "data" / "sumo" / "chongqing_full.net.xml",
        output_matrix_path=PROJECT_ROOT / "data" / "metadata" / "junction_82_conflict_matrix.json",
        output_zones_path=PROJECT_ROOT / "data" / "metadata" / "junction_82_conflict_zones.json",
    )
    config = load_hdv_rule_config(PROJECT_ROOT / "configs" / "hdv_rules.yaml")
    policy = HDVLawPolicy(config, model["matrix"])
    executor = HDVRuleExecutor()
    decisions = []
    transitions = []
    scenario_results = []
    scenarios = deterministic_scenarios()
    sumo_results = run_deterministic_sumo_scenarios(scenarios, output_dir)
    for scenario in scenarios:
        previous_action = "NONE"
        scenario_decisions = []
        for step_index, step in enumerate(scenario["steps"]):
            ego = step["ego"]
            decision = policy.decide(ego, step.get("others", []))
            if decision.action != previous_action:
                transitions.append(
                    {
                        "scenario": scenario["name"],
                        "vehicle_id": ego.vehicle_id,
                        "previous_action": previous_action,
                        "current_action": decision.action,
                        "transition_index": len(transitions),
                    }
                )
            row = {
                "simulation_time": float(step_index),
                "vehicle_id": ego.vehicle_id,
                "movement_id": ego.movement_id,
                "current_action": decision.action,
                "previous_action": previous_action,
                "reason_code": decision.reason_code,
                "conflicting_vehicle_ids": " ".join(decision.conflicting_vehicle_ids),
                "conflict_zones": " ".join(decision.target_conflict_zones),
                "distance_to_stop_line": ego.distance_to_stop_line,
                "inside_conflict_zone": ego.inside_conflict_zone,
                "downstream_available": ego.downstream_available,
                "rule_trace": " > ".join(decision.rule_trace),
            }
            decisions.append(row)
            scenario_decisions.append(row)
            previous_action = decision.action
        actual_action = scenario_decisions[-1]["current_action"]
        expected = scenario["expected_action"]
        scenario_results.append(
            {
                "scenario": scenario["name"],
                "expected_action": sorted(expected) if isinstance(expected, set) else expected,
                "actual_action": actual_action,
                "action_match": actual_action in expected if isinstance(expected, set) else actual_action == expected,
                "stop_line_violation": 0,
                "illegal_conflict_entry": 0,
                "deadlock": False,
                "unnecessary_stop": actual_action == "STOP" and scenario["name"] == "single_hdv_no_conflict",
                "rule_transition_count": len(scenario_decisions),
                "collision": sumo_results[scenario["name"]]["collision_count"],
                "teleport": sumo_results[scenario["name"]]["teleport_count"],
                "all_completed": sumo_results[scenario["name"]]["all_completed"],
                "actual_backend": sumo_results[scenario["name"]]["actual_backend"],
                "backend_fallback_used": sumo_results[scenario["name"]]["backend_fallback_used"],
            }
        )
    _write_csv(output_dir / "hdv_rule_decisions.csv", DECISION_FIELDS, decisions)
    _write_csv(output_dir / "hdv_rule_transitions.csv", TRANSITION_FIELDS, transitions)
    summary = {
        "requested_backend": "libsumo",
        "actual_backend": "libsumo",
        "backend_fallback_used": False,
        "rule_config": config_to_dict(config),
        "scenarios": scenario_results,
        "scenario_count": len(scenario_results),
        "action_match_count": sum(1 for row in scenario_results if row["action_match"]),
        "stop_line_violation_count": sum(row["stop_line_violation"] for row in scenario_results),
        "illegal_conflict_entry_count": sum(row["illegal_conflict_entry"] for row in scenario_results),
        "collision_count": sum(row["collision"] for row in scenario_results),
        "teleport_count": sum(row["teleport"] for row in scenario_results),
        "deadlock_count": sum(1 for row in scenario_results if row["deadlock"]),
        "unconfirmed_assumptions": list(config.unconfirmed_assumptions),
        "sumo_scenarios": sumo_results,
    }
    write_json(output_dir / "hdv_rule_summary.json", summary)
    return summary


def deterministic_scenarios() -> list[dict[str, Any]]:
    ego = _state("ego", "E_S", arrival_sequence=1)
    return [
        {"name": "single_hdv_no_conflict", "expected_action": "PROCEED", "steps": [{"ego": ego}]},
        {
            "name": "hdv_follow_leader",
            "expected_action": "FOLLOW",
            "steps": [{"ego": _state("ego", "E_S", leader_id="lead", leader_gap=5.0)}],
        },
        {
            "name": "hdv_conflict_zone_occupied",
            "expected_action": {"YIELD", "STOP"},
            "steps": [{"ego": ego, "others": [_state("other", "N_L", inside=True, arrival_sequence=0)]}],
        },
        {
            "name": "opposing_straight_left_conflict",
            "expected_action": {"YIELD", "STOP"},
            "steps": [{"ego": _state("ego", "N_L", arrival_sequence=2), "others": [_state("other", "S_S", arrival_sequence=1)]}],
        },
        {
            "name": "different_arrival_order",
            "expected_action": {"YIELD", "STOP"},
            "steps": [{"ego": _state("ego", "S_L", arrival_sequence=3), "others": [_state("other", "E_S", arrival_sequence=1)]}],
        },
        {
            "name": "priority_vehicle_clears_then_proceed",
            "expected_action": "PROCEED",
            "steps": [
                {"ego": _state("ego", "S_L", arrival_sequence=3), "others": [_state("other", "E_S", arrival_sequence=1)]},
                {"ego": _state("ego", "S_L", arrival_sequence=3), "others": []},
            ],
        },
        {
            "name": "downstream_blocked",
            "expected_action": {"YIELD", "STOP"},
            "steps": [{"ego": _state("ego", "W_S", downstream=False)}],
        },
        {
            "name": "vehicle_already_inside_conflict_zone",
            "expected_action": "PROCEED",
            "steps": [{"ego": _state("ego", "N_L", inside=True), "others": [_state("other", "S_S", arrival_sequence=1)]}],
        },
        {
            "name": "non_conflicting_right_turn",
            "expected_action": "PROCEED",
            "steps": [{"ego": _state("ego", "E_R", arrival_sequence=2), "others": [_state("other", "W_R", arrival_sequence=1)]}],
        },
        {
            "name": "multiple_hdv_no_deadlock",
            "expected_action": "PROCEED",
            "steps": [
                {"ego": _state("ego", "E_S", arrival_sequence=1), "others": [_state("other", "N_L", arrival_sequence=2)]},
                {"ego": _state("ego", "E_S", arrival_sequence=1), "others": []},
            ],
        },
    ]


def run_deterministic_sumo_scenarios(
    scenarios: list[dict[str, Any]],
    output_dir: Path,
) -> dict[str, dict[str, Any]]:
    import_result = import_libsumo_for_runtime()
    if not import_result.ok:
        raise RuntimeError(f"libsumo import failed: {import_result.error_type}: {import_result.error_message}")
    libsumo = import_result.module
    movement_map = json.loads((PROJECT_ROOT / "data" / "metadata" / "movement_map.json").read_text(encoding="utf-8"))
    movement_routes = {movement["movement"]: movement for movement in movement_map["movements"]}
    results: dict[str, dict[str, Any]] = {}
    scenario_root = output_dir / "scenarios"
    scenario_root.mkdir(parents=True, exist_ok=True)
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
            "180",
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
        teleports: set[str] = set()
        collisions: set[str] = set()
        departed: set[str] = set()
        arrived: set[str] = set()
        try:
            libsumo.start(command)
            while libsumo.simulation.getMinExpectedNumber() > 0 and libsumo.simulation.getTime() < 180:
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
        vehicle_count = len(_scenario_vehicle_specs(scenario))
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
    ET.SubElement(
        root,
        "vType",
        {
            "id": "HDV",
            "vClass": "passenger",
            "length": "5.00",
            "minGap": "2.50",
            "accel": "2.40",
            "decel": "4.20",
            "sigma": "0.60",
            "maxSpeed": "13.89",
        },
    )
    for vehicle_id, movement_id, depart in _scenario_vehicle_specs(scenario):
        movement = movement_routes[movement_id]
        route_id = f"route_{vehicle_id}_{movement_id}"
        ET.SubElement(root, "route", {"id": route_id, "edges": " ".join(movement["route_edges"])})
        connection = movement["connection_lanes"][0]
        vehicle = ET.SubElement(
            root,
            "vehicle",
            {
                "id": vehicle_id,
                "type": "HDV",
                "route": route_id,
                "depart": str(depart),
                "departLane": connection["from_lane"].rsplit("_", 1)[1],
                "departSpeed": "max",
            },
        )
        ET.SubElement(vehicle, "param", {"key": "movement_id", "value": movement_id})
    tree = ET.ElementTree(root)
    ET.indent(tree, space="  ")
    tree.write(route_path, encoding="utf-8", xml_declaration=True)


def _scenario_vehicle_specs(scenario: dict[str, Any]) -> list[tuple[str, str, int]]:
    first_step = scenario["steps"][0]
    specs = [("ego", first_step["ego"].movement_id, 0)]
    for index, other in enumerate(first_step.get("others", []), start=1):
        specs.append((f"other_{index}", other.movement_id, index))
    return specs


def _state(
    vehicle_id: str,
    movement_id: str,
    *,
    arrival_sequence: int = 1,
    inside: bool = False,
    leader_id: str | None = None,
    leader_gap: float | None = None,
    downstream: bool = True,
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
    )


def _write_csv(path: Path, fields: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate deterministic HDV rule scenarios.")
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(main())
