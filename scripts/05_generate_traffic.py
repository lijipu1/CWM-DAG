#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.traffic.config import load_traffic_config
from src.traffic.route_generator import generate_routes


def main() -> int:
    args = parse_args()
    config = load_traffic_config(Path(args.config), PROJECT_ROOT)
    summary = generate_routes(config)
    print(f"Route file: {summary['route_file']}")
    print(f"Generated vehicles: {summary['vehicle_count']}")
    print(
        "Vehicle types: "
        f"ICV={summary['icv_count']}, HDV={summary['hdv_count']}, "
        f"actual_icv_penetration={summary['actual_icv_penetration']:.3f}"
    )
    print("Movement counts:")
    for movement_id, count in summary["movement_counts"].items():
        print(f"  {movement_id}: {count}")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate explicit Weibull mixed-traffic SUMO routes."
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Traffic experiment YAML config path.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(main())
