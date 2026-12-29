from __future__ import annotations

import argparse
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.vehicle_rl_preparation import audit_emergency_braking, write_m8a_manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit SUMO emergency braking events from M7.5 formal rule-baseline logs.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "vehicle_rl_preparation",
        help="Directory for emergency braking audit outputs.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    write_m8a_manifest(args.output_dir)
    summary = audit_emergency_braking(args.output_dir)
    print(
        f"emergency_braking_events={summary['event_count']} "
        f"events_preserved={summary['events_preserved']} "
        f"output_dir={args.output_dir}"
    )


if __name__ == "__main__":
    main()

