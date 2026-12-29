from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .geojson import parse_geojson
from .movements import build_geojson_movement_map
from .opendrive import OpenDriveSummary, parse_opendrive
from .sumo import (
    build_sumo_movement_map,
    find_sumo_junction_for_opendrive,
    parse_sumo_net,
    target_junction_details,
)


def build_metadata(
    xodr_path: Path,
    geojson_path: Path,
    net_path: Path,
    target_opendrive_junction_id: str = "82",
) -> tuple[dict[str, Any], dict[str, Any]]:
    opendrive = parse_opendrive(xodr_path)
    geojson = parse_geojson(geojson_path, opendrive=opendrive)
    target_geojson = geojson.target_for_opendrive_junction(target_opendrive_junction_id)

    sumo_section: dict[str, Any] = {
        "net_path": str(net_path),
        "exists": net_path.exists(),
        "target_opendrive_junction_id": target_opendrive_junction_id,
        "target_sumo_junction_id": None,
        "target_junction": None,
        "statistics": None,
    }
    movement_map: dict[str, Any]

    if net_path.exists():
        net = parse_sumo_net(net_path)
        sumo_id = find_sumo_junction_for_opendrive(
            net, opendrive, target_opendrive_junction_id
        )
        sumo_section["statistics"] = net.statistics()
        sumo_section["target_sumo_junction_id"] = sumo_id
        if sumo_id is not None:
            sumo_section["target_junction"] = target_junction_details(net, sumo_id)
            movement_map = build_sumo_movement_map(net, sumo_id)
        elif target_geojson is not None:
            movement_map = build_geojson_movement_map(target_geojson)
        else:
            movement_map = _empty_movement_map("no_sumo_target_or_geojson_target")
    elif target_geojson is not None:
        movement_map = build_geojson_movement_map(target_geojson)
    else:
        movement_map = _empty_movement_map("missing_sumo_net_and_geojson_target")

    junctions = {
        "opendrive": opendrive.to_dict(),
        "geojson": geojson.to_dict(),
        "sumo": sumo_section,
    }
    movement_map["target_opendrive_junction_id"] = target_opendrive_junction_id
    return junctions, movement_map


def write_json(path: Path, data: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def print_opendrive_summary(summary: OpenDriveSummary) -> None:
    stats = summary.statistics()
    print("OpenDRIVE statistics")
    for key in (
        "road_count",
        "junction_count",
        "lane_count",
        "driving_lane_count",
        "controller_count",
        "signal_count",
        "signal_reference_count",
    ):
        print(f"  {key}: {stats[key]}")
    print("  junction_connection_counts:")
    for junction_id, count in stats["junction_connection_counts"].items():
        print(f"    {junction_id}: {count}")


def _empty_movement_map(reason: str) -> dict[str, Any]:
    movements = []
    for approach in ("north", "east", "south", "west"):
        for turn in ("left", "straight", "right"):
            movements.append(
                {
                    "movement": f"{approach}_{turn}",
                    "approach": approach,
                    "turn": turn,
                    "source": reason,
                    "candidates": [],
                    "connected": False,
                }
            )
    return {"source": reason, "movements": movements, "all_connected": False}
