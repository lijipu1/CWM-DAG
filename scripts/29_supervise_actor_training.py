#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.actor_training_supervision import supervise_actor_training


DEFAULT_RUN_DIR = PROJECT_ROOT / "outputs" / "vehicle_dreamer" / "actor_critic_full_offline"
DEFAULT_ABLATION_DIR = PROJECT_ROOT / "outputs" / "vehicle_dreamer" / "actor_critic_stability_ablation"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "vehicle_dreamer" / "actor_training_supervision"


def main() -> None:
    parser = argparse.ArgumentParser(description="Supervise Vehicle Actor-Critic training logs at 100/500 update intervals.")
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--ablation-dir", type=Path, default=DEFAULT_ABLATION_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    summary = supervise_actor_training(
        run_dir=args.run_dir,
        ablation_dir=args.ablation_dir if args.ablation_dir.exists() else None,
        output_dir=args.output_dir,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

