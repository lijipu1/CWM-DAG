#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.traffic_calibration import run_extended_demand_sweep


def main() -> int:
    args = parse_args()
    result = run_extended_demand_sweep(Path(args.config), PROJECT_ROOT)
    diagnosis = result["capacity_diagnosis"]
    print("Extended demand sweep completed.")
    print("Outputs: outputs/traffic_calibration_extended")
    if diagnosis["capacity_interval_identified"]:
        print(f"Candidate capacity interval: {diagnosis['capacity_interval_vph']} veh/h")
        print(f"Refinement demands: {diagnosis['refinement_recommended_demands_vph']}")
    else:
        print("No capacity interval identified up to scan upper bound.")
        print(f"Third-round suggested demands: {diagnosis['third_round_recommended_demands_vph']}")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run extended multi-seed Junction 82 demand sweep with libsumo."
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Extended demand sweep YAML config path.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(main())
