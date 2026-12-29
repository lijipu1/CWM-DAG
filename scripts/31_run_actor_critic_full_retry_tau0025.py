#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_WORLD_MODEL = PROJECT_ROOT / "outputs" / "vehicle_dreamer" / "world_model_full_offline" / "best_checkpoint"
DEFAULT_OUTPUT = PROJECT_ROOT / "outputs" / "vehicle_dreamer" / "actor_critic_full_retry_tau0025"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run M8C-2.7 guarded 3000-step Actor-Critic full replay retry with tau=0.0025.")
    parser.add_argument("--config", type=Path, default=Path("configs/vehicle_dreamer.yaml"))
    parser.add_argument("--world-model-checkpoint", type=Path, default=DEFAULT_WORLD_MODEL)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--max-updates", type=int, default=3000)
    args = parser.parse_args()

    from src.evaluation.actor_critic_full_retry import run_actor_critic_full_retry_tau0025

    summary = run_actor_critic_full_retry_tau0025(
        config_path=args.config,
        world_model_checkpoint=args.world_model_checkpoint,
        output_dir=args.output_dir,
        max_updates=args.max_updates,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

