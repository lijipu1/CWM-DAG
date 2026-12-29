#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.traffic_calibration import run_demand_sweep


def main() -> int:
    args = parse_args()
    report = run_demand_sweep(Path(args.config), PROJECT_ROOT)
    capacity = report["capacity"]
    print("Demand sweep completed.")
    print(f"Metrics: {report['outputs']['demand_sweep_csv']}")
    if capacity["capacity_estimated"]:
        print(f"Estimated C: {capacity['estimated_max_stable_demand_vph']} veh/h")
    else:
        print(
            "No saturation observed; C is not estimated. "
            f"Stable lower bound: {capacity['stable_capacity_lower_bound_vph']} veh/h"
        )
    print(f"Recommended levels: {capacity['recommendations_vph']}")
    print("Generated scenario configs:")
    for scenario in report["scenario_configs"]:
        print(f"  {scenario['scenario']}: {scenario['config_path']}")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Calibrate Junction 82 traffic demand levels with libsumo."
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Demand sweep YAML config path.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(main())
