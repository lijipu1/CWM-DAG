#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.traffic_calibration import run_capacity_final_refinement


def main() -> int:
    args = parse_args()
    result = run_capacity_final_refinement(Path(args.config), PROJECT_ROOT)
    report = result["final_capacity_report"]
    print("Final capacity refinement completed.")
    print("Outputs: outputs/capacity_final_refinement")
    print(f"Robust stable demand: {report['robust_stable_demand']} veh/h")
    print(f"Throughput capacity: {report['throughput_capacity']['estimated_vph']} veh/h")
    print(f"Estimated capacity region: {report['estimated_capacity_region']}")
    print(f"Recommended main demands: {report['recommended_main_demands']}")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Finalize Junction 82 capacity using 3360-3400 veh/h boundary scan."
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Final capacity refinement YAML config path.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(main())
