#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.env.libsumo_diagnostic import write_libsumo_diagnostic
from src.env.sumo_env import SumoEnv
from src.traffic.config import load_traffic_config
from src.traffic.route_generator import generate_routes


def main() -> int:
    args = parse_args()
    diagnostic_path = PROJECT_ROOT / "outputs" / "environment" / "libsumo_diagnostic.json"
    diagnostic = write_libsumo_diagnostic(diagnostic_path, PROJECT_ROOT)
    print(f"libsumo diagnostic: {diagnostic_path}")
    if not diagnostic["libsumo"]["ok"]:
        print(
            "libsumo import failed: "
            f"{diagnostic['libsumo']['error_type']}: {diagnostic['libsumo']['error_message']}"
        )
    config = load_traffic_config(Path(args.config), PROJECT_ROOT)
    if not config.path("route_file").exists():
        generate_routes(config)

    env = SumoEnv(PROJECT_ROOT)
    try:
        reset_info = env.reset(config)
        print(
            f"Started SUMO environment requested_backend={reset_info['requested_backend']} "
            f"actual_backend={reset_info['actual_backend']} "
            f"fallback={reset_info['backend_fallback_used']} "
            f"vehicles={reset_info['vehicle_count']}"
        )
        while not env.done:
            env.step()
    finally:
        env.close()

    summary_path = config.path("output_dir") / "episode_summary.json"
    print(f"Episode summary: {summary_path}")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the mixed-traffic Junction 82 SUMO environment."
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Traffic experiment YAML config path.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(main())
