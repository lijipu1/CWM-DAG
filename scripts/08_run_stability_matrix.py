#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.traffic_calibration import run_stability_matrix


def main() -> int:
    parse_args()
    report = run_stability_matrix(PROJECT_ROOT)
    print(f"Stability matrix completed: {report['scenario_count']} scenarios")
    print("Outputs: outputs/stability_matrix")
    for row in report["scenarios"]:
        print(
            f"  {row['scenario']}: backend={row['actual_backend']} "
            f"arrived={row['arrived_vehicle_count']}/{row['generated_vehicle_count']} "
            f"errors={row['route_error_count']}/teleport={row['teleport_count']} "
            f"collision={row['collision_count']} stuck={row['stuck_vehicle_count']}"
        )
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the 9-scenario Junction 82 libsumo stability matrix."
    )
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(main())
