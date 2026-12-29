#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.network.geojson import parse_geojson
from src.network.metadata import build_metadata, print_opendrive_summary, write_json
from src.network.opendrive import parse_opendrive


def main() -> int:
    args = parse_args()
    project_root = Path(args.project_root).resolve()
    raw_dir = project_root / "data" / "raw"
    sumo_dir = project_root / "data" / "sumo"
    metadata_dir = project_root / "data" / "metadata"
    raw_dir.mkdir(parents=True, exist_ok=True)
    sumo_dir.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)

    xodr_path = Path(args.xodr).resolve()
    geojson_path = Path(args.geojson).resolve()
    net_path = Path(args.net).resolve()
    _ensure_inside_project(project_root, xodr_path)
    _ensure_inside_project(project_root, geojson_path)
    _ensure_inside_project(project_root, net_path)

    ensure_raw_inputs(project_root, xodr_path, geojson_path)

    opendrive = parse_opendrive(xodr_path)
    geojson = parse_geojson(geojson_path, opendrive=opendrive)
    print_opendrive_summary(opendrive)
    print("GeoJSON statistics")
    for key, value in geojson.statistics().items():
        print(f"  {key}: {value}")
    print("GeoJSON junctions")
    for junction in geojson.junctions:
        print(
            "  "
            f"{junction.junction_id}: center={junction.center}, "
            f"lanes={junction.lane_count}, gates={junction.gate_count}, "
            f"turns={junction.turn_relation_counts}, "
            f"opendrive_candidates={junction.opendrive_junction_candidates}"
        )

    netconvert_result: dict[str, Any]
    if args.skip_netconvert:
        netconvert_result = {
            "success": False,
            "skipped": True,
            "reason": "--skip-netconvert",
            "command": netconvert_command(xodr_path, net_path),
        }
    else:
        netconvert_result = run_netconvert(xodr_path, net_path, sumo_dir)

    write_json(metadata_dir / "netconvert_result.json", netconvert_result)
    junctions, movement_map = build_metadata(
        xodr_path=xodr_path,
        geojson_path=geojson_path,
        net_path=net_path,
        target_opendrive_junction_id=args.target_junction,
    )
    write_json(metadata_dir / "junctions.json", junctions)
    write_json(metadata_dir / "movement_map_draft.json", movement_map)

    print(f"Metadata written: {metadata_dir / 'junctions.json'}")
    print(f"Movement map written: {metadata_dir / 'movement_map_draft.json'}")
    if netconvert_result.get("success"):
        print(f"netconvert succeeded: {net_path}")
    else:
        print("netconvert did not produce a usable network.")
        print(f"stderr: {sumo_dir / 'netconvert.stderr.txt'}")
        if args.require_netconvert:
            return 1
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare the Chongqing OpenDRIVE/GeoJSON network for SUMO."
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
        help="SUMO net.xml output path.",
    )
    parser.add_argument(
        "--target-junction",
        default="82",
        help="OpenDRIVE junction id to inspect after conversion.",
    )
    parser.add_argument(
        "--skip-netconvert",
        action="store_true",
        help="Parse inputs and write metadata without invoking netconvert.",
    )
    parser.add_argument(
        "--require-netconvert",
        action="store_true",
        help="Return non-zero if netconvert is unavailable or fails.",
    )
    return parser.parse_args()


def ensure_raw_inputs(project_root: Path, xodr_path: Path, geojson_path: Path) -> None:
    uploads_dir = project_root / "资料"
    source_xodr = uploads_dir / "chongqing_inter_sumo 1 .xodr"
    source_geojson = uploads_dir / "chongqing_inter_sumo 1 .geojson"
    if not xodr_path.exists() and source_xodr.exists():
        shutil.copyfile(source_xodr, xodr_path)
    if not geojson_path.exists() and source_geojson.exists():
        shutil.copyfile(source_geojson, geojson_path)
    missing = [str(path) for path in (xodr_path, geojson_path) if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing required raw input(s): {missing}")


def netconvert_command(xodr_path: Path, net_path: Path) -> list[str]:
    return [
        "netconvert",
        "--opendrive-files",
        str(xodr_path),
        "--output-file",
        str(net_path),
        "--tls.discard-loaded",
        "true",
        "--no-turnarounds",
        "true",
    ]


def run_netconvert(xodr_path: Path, net_path: Path, sumo_dir: Path) -> dict[str, Any]:
    command = netconvert_command(xodr_path, net_path)
    (sumo_dir / "netconvert_command.txt").write_text(
        " ".join(command) + "\n", encoding="utf-8"
    )
    if shutil.which("netconvert") is None:
        stderr = "netconvert executable not found in PATH.\n"
        (sumo_dir / "netconvert.stdout.txt").write_text("", encoding="utf-8")
        (sumo_dir / "netconvert.stderr.txt").write_text(stderr, encoding="utf-8")
        return {
            "success": False,
            "returncode": None,
            "command": command,
            "stdout_path": str(sumo_dir / "netconvert.stdout.txt"),
            "stderr_path": str(sumo_dir / "netconvert.stderr.txt"),
            "error": stderr.strip(),
        }

    completed = subprocess.run(
        command,
        cwd=sumo_dir,
        check=False,
        text=True,
        capture_output=True,
    )
    (sumo_dir / "netconvert.stdout.txt").write_text(
        completed.stdout, encoding="utf-8"
    )
    (sumo_dir / "netconvert.stderr.txt").write_text(
        completed.stderr, encoding="utf-8"
    )
    return {
        "success": completed.returncode == 0 and net_path.exists(),
        "returncode": completed.returncode,
        "command": command,
        "stdout_path": str(sumo_dir / "netconvert.stdout.txt"),
        "stderr_path": str(sumo_dir / "netconvert.stderr.txt"),
        "error": completed.stderr.strip() if completed.returncode else "",
    }


def _ensure_inside_project(project_root: Path, path: Path) -> None:
    path.resolve().relative_to(project_root)


if __name__ == "__main__":
    raise SystemExit(main())
