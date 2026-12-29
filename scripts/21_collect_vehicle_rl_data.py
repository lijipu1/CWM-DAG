from __future__ import annotations

import argparse
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.vehicle_rl_preparation import audit_emergency_braking, collect_vehicle_rl_data


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect M8A vehicle-level RL replay data from M7.5 rule-baseline logs.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "vehicle_rl_preparation",
        help="Directory for vehicle RL preparation outputs.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    audit_emergency_braking(args.output_dir)
    summary = collect_vehicle_rl_data(args.output_dir)
    print(
        f"transitions={summary['transition_count']} segments={summary['segment_count']} "
        f"wait={summary['wait_sample_count']} enter={summary['enter_sample_count']} "
        f"hard_errors_zero={summary['all_hard_errors_zero']}"
    )


if __name__ == "__main__":
    main()
