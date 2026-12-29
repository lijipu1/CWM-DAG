#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.rule_baseline_gui import run_rule_baseline_gui


def main() -> int:
    args = parse_args()
    result = run_rule_baseline_gui(
        project_root=PROJECT_ROOT,
        traffic=args.traffic,
        icv_penetration=args.icv_penetration,
        seed=args.seed,
        duration=args.duration,
        gui=args.gui,
        gui_delay_ms=args.gui_delay_ms,
        output_root=PROJECT_ROOT / args.output_root,
        print_status=not args.no_print_status,
        status_interval=args.status_interval,
        sumo_binary=args.sumo_binary,
        consistency_check=args.consistency_check,
        consistency_duration=args.consistency_duration,
    )
    summary = result["visualization_summary"]
    print(
        "Rule baseline visualization completed: "
        f"traffic={summary['traffic_level']} "
        f"icv={summary['icv_penetration']} "
        f"seed={summary['seed']} "
        f"backend={summary['actual_backend']} "
        f"duration={summary['duration']} "
        f"arrived={summary['arrived']} "
        f"collision={summary['collision_count']} "
        f"teleport={summary['teleport_count']} "
        f"deadlock={summary['deadlock_count']}"
    )
    if result.get("consistency_check") is not None:
        check = result["consistency_check"]
        print(
            "Consistency check: "
            f"all_checked_metrics_match={check['all_checked_metrics_match']} "
            f"mismatches={len(check['differences'])}"
        )
    print(json.dumps({"output_dir": summary["output_dir"]}, ensure_ascii=False))
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Visualize one M7.5 formal rule-baseline scenario with SUMO-GUI + TraCI."
    )
    parser.add_argument("--traffic", choices=("low", "medium", "high"), default="medium")
    parser.add_argument("--icv-penetration", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--duration", type=float, default=300.0)
    parser.add_argument("--gui", action="store_true", help="Use sumo-gui. Omit for headless TraCI checks.")
    parser.add_argument("--gui-delay-ms", type=int, default=100)
    parser.add_argument("--status-interval", type=float, default=1.0)
    parser.add_argument("--no-print-status", action="store_true")
    parser.add_argument("--output-root", type=Path, default=Path("outputs/rule_baseline_gui"))
    parser.add_argument("--sumo-binary", type=Path, default=None)
    parser.add_argument("--consistency-check", action="store_true")
    parser.add_argument("--consistency-duration", type=float, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(main())
