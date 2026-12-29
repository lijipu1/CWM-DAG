from __future__ import annotations

import argparse
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.vehicle_rl_preparation_v2 import run_vehicle_rl_data_v2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build M8A.5 online-observation Vehicle RL replay V2 from M7.5 libsumo current-state traces.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "vehicle_rl_preparation_v2",
        help="Output directory for M8A.5 replay V2 artifacts.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = run_vehicle_rl_data_v2(args.output_dir)
    print(
        f"transitions={summary['transition_count']} segments={summary['segment_count']} "
        f"unexpected_missing_rate={summary['unexpected_missing_rate']:.8f} "
        f"hard_errors_zero={summary['all_hard_errors_zero']}"
    )


if __name__ == "__main__":
    main()
