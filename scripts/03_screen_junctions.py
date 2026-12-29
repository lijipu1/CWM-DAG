#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.network.metadata import write_json
from src.network.opendrive import junction_connection_export, parse_opendrive
from src.network.sumo import (
    apply_mapping_error_corrections,
    build_sumo_movement_map,
    diagnose_missing_movements,
    find_sumo_junction_for_opendrive,
    junction_connection_inventory,
    outgoing_inventory_for_incoming_edge,
    parse_sumo_net,
    screen_candidate_junctions,
)


def main() -> int:
    args = parse_args()
    project_root = Path(args.project_root).resolve()
    net_path = Path(args.net).resolve()
    xodr_path = Path(args.xodr).resolve()
    stderr_path = Path(args.netconvert_stderr).resolve()
    metadata_dir = project_root / "data" / "metadata"
    metadata_dir.mkdir(parents=True, exist_ok=True)

    net = parse_sumo_net(net_path)
    opendrive = parse_opendrive(xodr_path)
    target_sumo_id = find_sumo_junction_for_opendrive(
        net, opendrive, args.target_junction
    )
    if target_sumo_id is None:
        raise RuntimeError(
            f"Could not map OpenDRIVE junction {args.target_junction} to SUMO."
        )

    inventory = junction_connection_inventory(net, target_sumo_id)
    _write_connection_inventory_csv(
        metadata_dir / "junction_114_connection_inventory.csv", inventory
    )

    xodr_export = junction_connection_export(
        opendrive,
        args.target_junction,
        movement_pairs={"W_R": ("34", "15"), "N_R": ("58", "34")},
    )
    write_json(metadata_dir / "junction_114_xodr_connections.json", xodr_export)

    movement_map = build_sumo_movement_map(net, target_sumo_id)
    diagnosis = diagnose_missing_movements(
        net=net,
        opendrive=opendrive,
        sumo_junction_id=target_sumo_id,
        opendrive_junction_id=args.target_junction,
        movement_map=movement_map,
        movement_names=("W_R", "N_R"),
    )
    movement_map = apply_mapping_error_corrections(movement_map, diagnosis, net)
    write_json(metadata_dir / "movement_map.json", movement_map)
    write_json(metadata_dir / "junction_114_missing_movement_diagnosis.json", diagnosis)

    screening = screen_candidate_junctions(
        net=net,
        opendrive=opendrive,
        opendrive_junction_ids=tuple(args.candidate_junctions),
        stderr_path=stderr_path,
    )
    write_json(metadata_dir / "junction_screening_report.json", screening)
    _write_screening_csv(
        metadata_dir / "junction_screening_report.csv",
        screening["screened_junctions"],
    )

    print_summary(
        target_sumo_id=target_sumo_id,
        diagnosis=diagnosis,
        screening=screening,
        edge_34_outgoing=outgoing_inventory_for_incoming_edge(net, target_sumo_id, "34"),
        edge_58_outgoing=outgoing_inventory_for_incoming_edge(net, target_sumo_id, "58"),
    )
    return 0


def _write_connection_inventory_csv(
    path: Path, rows: list[dict[str, Any]]
) -> None:
    fields = [
        "from_edge",
        "from_lane",
        "to_edge",
        "to_lane",
        "via_internal_lane",
        "sumo_direction",
        "incoming_heading",
        "outgoing_heading",
        "heading_difference",
        "auto_turn",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fields})


def _write_screening_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = [
        "opendrive_junction_id",
        "sumo_junction_id",
        "mapped",
        "junction_type",
        "incoming_edge_count",
        "outgoing_edge_count",
        "incoming_lane_count",
        "outgoing_lane_count",
        "internal_lane_count",
        "lane_connection_count",
        "left_connected_count",
        "straight_connected_count",
        "right_connected_count",
        "total_connected_count",
        "total_movement_count",
        "connectivity_ratio",
        "all_connected",
        "has_traffic_light",
        "four_in_four_out",
        "lane_to_lane_complete",
        "geometry_clear",
        "netconvert_warning_count",
        "netconvert_warnings_affect_target",
        "target_affecting_warning_count",
        "incoming_lane_balance_delta",
        "suitable_for_main_experiment",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fields})


def print_summary(
    *,
    target_sumo_id: str,
    diagnosis: dict[str, Any],
    screening: dict[str, Any],
    edge_34_outgoing: list[dict[str, Any]],
    edge_58_outgoing: list[dict[str, Any]],
) -> None:
    print(f"Target SUMO junction for OpenDRIVE 114: {target_sumo_id}")
    print("edge 34 actual outgoing edges:")
    for row in edge_34_outgoing:
        print(
            "  "
            f"{row['outgoing_edge']} "
            f"({row['auto_turn']}, connections={row['connection_count']}, "
            f"lanes={row['from_lanes']}->{row['to_lanes']})"
        )
    print("edge 58 actual outgoing edges:")
    for row in edge_58_outgoing:
        print(
            "  "
            f"{row['outgoing_edge']} "
            f"({row['auto_turn']}, connections={row['connection_count']}, "
            f"lanes={row['from_lanes']}->{row['to_lanes']})"
        )

    print("Missing movement diagnosis:")
    for item in diagnosis["diagnoses"]:
        print(
            "  "
            f"{item['movement']}: {item['cause_code']} {item['cause']} "
            f"(mapped={item['mapped_outgoing_edge']}, "
            f"geometry_right={item['geometry_right_outgoing_edge']})"
        )

    print("Candidate junction screening:")
    for row in screening["screened_junctions"]:
        print(
            "  "
            f"ODR {row['opendrive_junction_id']} -> SUMO {row.get('sumo_junction_id')}: "
            f"{row.get('connectivity_ratio', '0/12')}, "
            f"traffic_light={row.get('has_traffic_light')}, "
            f"suitable={row.get('suitable_for_main_experiment')}"
        )
    recommended = screening["recommended"]
    if recommended:
        print(
            "Recommended main-experiment junction: "
            f"OpenDRIVE {recommended['opendrive_junction_id']} "
            f"(SUMO {recommended['sumo_junction_id']}, "
            f"{recommended['connectivity_ratio']})"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Diagnose Junction 114 missing SUMO connections and screen candidate "
            "unsignalized junctions for 12 movement connectivity."
        )
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=PROJECT_ROOT,
        help="Project root. Defaults to this repository root.",
    )
    parser.add_argument(
        "--xodr",
        type=Path,
        default=PROJECT_ROOT / "data" / "raw" / "chongqing_inter.xodr",
        help="Canonical OpenDRIVE input path.",
    )
    parser.add_argument(
        "--net",
        type=Path,
        default=PROJECT_ROOT / "data" / "sumo" / "chongqing_full.net.xml",
        help="SUMO net.xml path.",
    )
    parser.add_argument(
        "--netconvert-stderr",
        type=Path,
        default=PROJECT_ROOT / "data" / "sumo" / "netconvert.stderr.txt",
        help="netconvert stderr file to audit.",
    )
    parser.add_argument(
        "--target-junction",
        default="114",
        help="OpenDRIVE junction id to diagnose.",
    )
    parser.add_argument(
        "--candidate-junctions",
        nargs="+",
        default=["67", "82", "99", "114"],
        help="OpenDRIVE junction ids to screen.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(main())
