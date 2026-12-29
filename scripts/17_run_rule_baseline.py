#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.baselines.rule_episode_runner import RuleEpisodeRunner, write_m7_manifest


def main() -> int:
    args = parse_args()
    write_m7_manifest(PROJECT_ROOT)
    summary = RuleEpisodeRunner(PROJECT_ROOT).run(args.config)
    print("Rule baseline episode completed.")
    print(f"config: {args.config}")
    print(f"generated: {summary['generated_vehicle_count']}")
    print(f"departed/arrived: {summary['departed_vehicle_count']}/{summary['arrived_vehicle_count']}")
    print(f"actual_backend: {summary['actual_backend']}")
    print(f"fallback: {summary['backend_fallback_used']}")
    print(f"hard_errors: {sum(summary['hard_counters'].values())}")
    print(f"output_dir: {summary['runtime_environment']['project_root'] if 'project_root' in summary['runtime_environment'] else ''}")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one Junction 82 integrated rule-baseline episode.")
    parser.add_argument("--config", type=Path, required=True, help="Experiment YAML config.")
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(main())
