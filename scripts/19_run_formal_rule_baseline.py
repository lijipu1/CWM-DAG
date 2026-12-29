#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.formal_rule_baseline import run_formal_rule_baseline


def main() -> int:
    parse_args()
    report = run_formal_rule_baseline(PROJECT_ROOT)
    print(f"Formal rule baseline completed: {report['scenario_count']} scenarios")
    for summary in report["scenarios"]:
        hard_total = sum(summary["hard_counters"].values())
        print(
            f"  {summary['scenario']}: vehicles={summary['actual_vehicle_count']} "
            f"measurement_arrived={summary['measurement_arrived']} "
            f"throughput_vph={summary['throughput_vph']:.3f} "
            f"backend={summary['actual_backend']} hard_errors={hard_total} "
            f"collision={summary['collision_count']} teleport={summary['teleport_count']} "
            f"deadlock={summary['deadlock_count']}"
        )
    print("Outputs: outputs/rule_baseline_formal")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run 45 formal Junction 82 rule-baseline scenarios.")
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(main())
