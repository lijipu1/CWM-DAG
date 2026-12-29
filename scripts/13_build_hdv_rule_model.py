#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.conflict.movement_conflict_matrix import build_conflict_model


def main() -> int:
    args = parse_args()
    result = build_conflict_model(
        movement_map_path=PROJECT_ROOT / "data" / "metadata" / "movement_map.json",
        net_path=PROJECT_ROOT / "data" / "sumo" / "chongqing_full.net.xml",
        output_matrix_path=PROJECT_ROOT / "data" / "metadata" / "junction_82_conflict_matrix.json",
        output_zones_path=PROJECT_ROOT / "data" / "metadata" / "junction_82_conflict_zones.json",
    )
    summary = result["matrix"]["summary"]
    print("HDV rule conflict model built.")
    print(f"Conflict pairs: {summary['conflict_pair_count']}")
    print(f"Conflict zones: {result['zones']['zone_count']}")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build Junction 82 HDV conflict matrix.")
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(main())
