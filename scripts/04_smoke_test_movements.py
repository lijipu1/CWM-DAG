#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.env.smoke import run_smoke_test
from src.network.metadata import write_json
from src.network.opendrive import parse_opendrive
from src.network.routes import (
    build_smoke_vehicle_specs,
    write_smoke_routes,
    write_smoke_sumocfg,
)
from src.network.sumo import (
    build_sumo_movement_map,
    find_sumo_junction_for_opendrive,
    parse_sumo_net,
)


def main() -> int:
    args = parse_args()
    project_root = Path(args.project_root).resolve()
    net_path = Path(args.net).resolve()
    xodr_path = Path(args.xodr).resolve()
    route_path = Path(args.route_file).resolve()
    cfg_path = Path(args.sumocfg).resolve()
    output_dir = Path(args.output_dir).resolve()

    net = parse_sumo_net(net_path)
    opendrive = parse_opendrive(xodr_path)
    sumo_junction_id = find_sumo_junction_for_opendrive(
        net, opendrive, args.junction_id
    )
    if sumo_junction_id is None:
        raise RuntimeError(
            f"Could not map OpenDRIVE junction {args.junction_id} to SUMO."
        )
    movement_map = build_sumo_movement_map(net, sumo_junction_id)
    movement_map["target_opendrive_junction_id"] = args.junction_id
    if not movement_map["all_connected"]:
        raise RuntimeError(
            f"Junction {args.junction_id} has only "
            f"{movement_map['connected_count']}/{movement_map['total_count']} "
            "SUMO-connected movements."
        )

    specs = build_smoke_vehicle_specs(movement_map)
    write_smoke_routes(route_path, specs)
    write_smoke_sumocfg(
        cfg_path,
        net_path,
        route_path,
        end_time=float(args.end_time),
    )
    write_json(project_root / "data" / "metadata" / "movement_map.json", movement_map)

    summary = run_smoke_test(
        cfg_path=cfg_path,
        route_path=route_path,
        output_dir=output_dir,
        target_junction_id=sumo_junction_id,
        specs=specs,
        sumo_binary=Path(args.sumo_binary).resolve() if args.sumo_binary else None,
        end_time=float(args.end_time),
    )

    print(f"Target SUMO junction: {sumo_junction_id}")
    print(f"Route file: {route_path}")
    print(f"SUMO config: {cfg_path}")
    print(f"Vehicle CSV: {summary['vehicle_csv_path']}")
    print(f"Summary JSON: {output_dir / f'junction_{sumo_junction_id}_smoke_summary.json'}")
    print(
        "Smoke result: "
        f"completed={summary['completed_count']}/{summary['vehicle_count']}, "
        f"route_error={summary['route_error_count']}, "
        f"teleport={summary['teleport_count']}, "
        f"wrong_turn={summary['wrong_turn_count']}, "
        f"stuck={summary['stuck_count']}"
    )
    return 0 if summary["all_passed"] else 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run one explicit SUMO vehicle for each Junction 82 movement."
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
        "--junction-id",
        "--target-junction",
        dest="junction_id",
        default="82",
        help="OpenDRIVE junction id to smoke test. Defaults to 82.",
    )
    parser.add_argument(
        "--route-file",
        type=Path,
        default=PROJECT_ROOT / "data" / "sumo" / "routes" / "junction_82_smoke.rou.xml",
        help="Output route file path.",
    )
    parser.add_argument(
        "--sumocfg",
        type=Path,
        default=PROJECT_ROOT / "data" / "sumo" / "junction_82_smoke.sumocfg",
        help="Output SUMO config path.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "network_validation",
        help="Output directory for vehicle CSV, summary JSON, and SUMO log.",
    )
    parser.add_argument(
        "--sumo-binary",
        type=Path,
        default=None,
        help="Optional explicit path to the SUMO executable.",
    )
    parser.add_argument(
        "--end-time",
        type=float,
        default=300.0,
        help="Simulation end time in seconds.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(main())
