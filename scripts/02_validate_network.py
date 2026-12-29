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

from src.network.geojson import parse_geojson
from src.network.metadata import write_json
from src.network.opendrive import parse_opendrive
from src.network.sumo import (
    analyze_netconvert_warnings,
    build_sumo_movement_map,
    find_sumo_junction_for_opendrive,
    junction_connection_inventory,
    parse_sumo_net,
    target_junction_details,
)


def main() -> int:
    args = parse_args()
    project_root = Path(args.project_root).resolve()
    xodr_path = Path(args.xodr).resolve()
    geojson_path = Path(args.geojson).resolve()
    net_path = Path(args.net).resolve()
    stderr_path = Path(args.netconvert_stderr).resolve()
    metadata_dir = project_root / "data" / "metadata"
    metadata_dir.mkdir(parents=True, exist_ok=True)

    errors: list[str] = []
    opendrive = parse_opendrive(xodr_path)
    geojson = parse_geojson(geojson_path, opendrive=opendrive)
    if not net_path.exists():
        raise FileNotFoundError(f"SUMO net.xml is required: {net_path}")

    net = parse_sumo_net(net_path)
    target_sumo_id = find_sumo_junction_for_opendrive(
        net, opendrive, args.target_junction
    )
    if target_sumo_id is None:
        raise RuntimeError(
            f"Could not map OpenDRIVE junction {args.target_junction} to SUMO."
        )

    target_details = target_junction_details(net, target_sumo_id)
    movement_map = build_sumo_movement_map(net, target_sumo_id)
    movement_map["target_opendrive_junction_id"] = args.target_junction
    warning_audit = analyze_netconvert_warnings(
        stderr_path=stderr_path,
        net=net,
        junction_id=target_sumo_id,
        movement_map=movement_map,
    )
    inventory_path = metadata_dir / f"junction_{target_sumo_id}_connection_inventory.csv"
    write_connection_inventory_csv(
        inventory_path, junction_connection_inventory(net, target_sumo_id)
    )
    target_geojson = geojson.target_for_opendrive_junction(args.target_junction)
    report = build_report(
        opendrive=opendrive.statistics(),
        geojson=geojson.statistics(),
        target_geojson=target_geojson.to_dict() if target_geojson else None,
        sumo=net.statistics(),
        target_opendrive_junction_id=args.target_junction,
        target_sumo_id=target_sumo_id,
        target_details=target_details,
        movement_map=movement_map,
        warning_audit=warning_audit,
        connection_inventory_path=inventory_path,
    )

    if net.has_traffic_lights:
        errors.append("Converted SUMO network contains traffic lights.")
    if not movement_map["all_connected"]:
        errors.append("Not all 12 movements have SUMO lane-to-lane connectivity.")
    if warning_audit["warnings_affect_target"]:
        errors.append("netconvert warnings affect the target junction or its immediate routes.")

    write_json(metadata_dir / "target_junction.json", target_details)
    write_json(metadata_dir / "movement_map.json", movement_map)
    write_json(metadata_dir / "network_validation_report.json", report)

    print_summary(report)
    if errors:
        print("Validation errors:")
        for error in errors:
            print(f"  - {error}")
        return 1
    print("Strict target-junction validation completed.")
    return 0


def build_report(
    *,
    opendrive: dict[str, Any],
    geojson: dict[str, Any],
    target_geojson: dict[str, Any] | None,
    sumo: dict[str, Any],
    target_opendrive_junction_id: str,
    target_sumo_id: str,
    target_details: dict[str, Any],
    movement_map: dict[str, Any],
    warning_audit: dict[str, Any],
    connection_inventory_path: Path,
) -> dict[str, Any]:
    unverified = [
        movement
        for movement in movement_map["movements"]
        if not movement["connectivity_verified"]
    ]
    return {
        "target_opendrive_junction_id": target_opendrive_junction_id,
        "target_sumo_junction_id": target_sumo_id,
        "opendrive_statistics": opendrive,
        "geojson_statistics": geojson,
        "target_geojson_junction": target_geojson,
        "sumo_statistics": sumo,
        "target_junction": target_details,
        "connection_inventory_path": str(connection_inventory_path),
        "movement_summary": {
            "connected_count": movement_map["connected_count"],
            "total_count": movement_map["total_count"],
            "all_connected": movement_map["all_connected"],
            "unverified_movements": [
                {
                    "movement": movement["movement"],
                    "incoming_edge": movement["incoming_edge"],
                    "outgoing_edge": movement["outgoing_edge"],
                    "reason": _unverified_reason(movement),
                    "suggested_fix": _movement_fix_suggestion(movement),
                }
                for movement in unverified
            ],
        },
        "netconvert_warning_audit": warning_audit,
    }


def print_summary(report: dict[str, Any]) -> None:
    stats = report["sumo_statistics"]
    target = report["target_junction"]
    movement_summary = report["movement_summary"]
    warning_audit = report["netconvert_warning_audit"]

    print("SUMO network statistics")
    print(f"  junction_count: {stats['junction_count']}")
    print(f"  edge_count: {stats['edge_count']}")
    print(f"  lane_count: {stats['lane_count']}")
    print(f"  connection_count: {stats['connection_count']}")
    print(f"  traffic_light_count: {stats['traffic_light_count']}")
    print(f"Target SUMO junction: {report['target_sumo_junction_id']}")
    print(f"  coord: {target['coord']}")
    print(f"  shape_points: {len(target['shape'])}")
    print(f"  incoming_edges: {target['incoming_edges']}")
    print(f"  outgoing_edges: {target['outgoing_edges']}")
    print(f"  internal_edges: {target['internal_edges']}")
    print(f"  counts: {target['counts']}")
    print("Movement connectivity")
    print(
        f"  connected: {movement_summary['connected_count']}/"
        f"{movement_summary['total_count']}"
    )
    for movement in report["movement_summary"]["unverified_movements"]:
        print(
            "  unverified "
            f"{movement['movement']}: {movement['incoming_edge']} -> "
            f"{movement['outgoing_edge']} ({movement['reason']})"
        )
    print("netconvert warning audit")
    print(f"  warning_count: {warning_audit['warning_count']}")
    print(f"  warnings_affect_target: {warning_audit['warnings_affect_target']}")
    print(f"Connection inventory: {report['connection_inventory_path']}")


def write_connection_inventory_csv(path: Path, rows: list[dict[str, Any]]) -> None:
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
        "movement_class",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fields})


def _unverified_reason(movement: dict[str, Any]) -> str:
    if not movement["incoming_edge"]:
        return "incoming_edge_missing"
    if not movement["outgoing_edge"]:
        return "outgoing_edge_missing"
    if not movement["connection_lanes"]:
        return "no_lane_to_lane_connection_in_sumo_net"
    if not movement["route_edges"]:
        return "route_edges_missing"
    return "unknown"


def _movement_fix_suggestion(movement: dict[str, Any]) -> str:
    if movement["connection_lanes"]:
        return "No fix suggested; SUMO lane connections are present."
    return (
        "Inspect OpenDRIVE laneLink permissions and rerun netconvert; "
        "do not add guessed routes until net.xml contains a legal lane-to-lane connection."
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Strictly validate the selected OpenDRIVE junction in the SUMO net.xml."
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
        "--geojson",
        type=Path,
        default=PROJECT_ROOT / "data" / "raw" / "chongqing_inter.geojson",
        help="Canonical RoadRunner GeoJSON input path.",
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
        "--junction-id",
        dest="target_junction",
        default="82",
        help="OpenDRIVE junction id to inspect. Defaults to 82.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(main())
