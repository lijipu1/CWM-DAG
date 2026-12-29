#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.baselines.rule_episode_runner import write_m7_manifest
from src.evaluation.rule_baseline import run_rule_baseline_matrix


def main() -> int:
    parse_args()
    write_m7_manifest(PROJECT_ROOT)
    report = run_rule_baseline_matrix(PROJECT_ROOT)
    print(f"Rule baseline matrix completed: {report['scenario_count']} scenarios")
    for summary in report["scenarios"]:
        hard_total = sum(summary["hard_counters"].values())
        print(
            f"  {summary['scenario']}: backend={summary['actual_backend']} "
            f"arrived={summary['arrived_vehicle_count']}/{summary['generated_vehicle_count']} "
            f"hard_errors={hard_total} collision={summary['collision_count']} "
            f"teleport={summary['teleport_count']} deadlock={summary['deadlock_count']}"
        )
    print("Outputs: outputs/rule_baseline")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run low/medium/high x 30/50/80 rule-baseline matrix.")
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(main())
