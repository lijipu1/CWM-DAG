#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.traffic_calibration import run_capacity_lower_refinement


def main() -> int:
    args = parse_args()
    result = run_capacity_lower_refinement(Path(args.config), PROJECT_ROOT)
    report = result["capacity_report"]
    throughput = report["throughput_capacity"]
    print("Lower capacity refinement completed.")
    print("Outputs: outputs/capacity_lower_refinement")
    print(f"Robust stable demand: {report['robust_stable_demand']} veh/h")
    print(f"Throughput capacity: {throughput['estimated_vph']} veh/h")
    print(f"Estimated capacity region: {report['estimated_capacity_region']}")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run lower-bound Junction 82 capacity refinement and pending audits."
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Lower capacity refinement YAML config path.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(main())
