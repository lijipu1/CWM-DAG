#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agents.vehicle.dreamer_adapter.actor_critic_single_batch import (
    DEFAULT_ACTOR_CRITIC_DIR,
    DEFAULT_ACTOR_CRITIC_FULL_OFFLINE_DIR,
    DEFAULT_ACTOR_CRITIC_SMALL_SUBSET_DIR,
    run_actor_critic_full_offline,
    run_actor_critic_single_batch,
    run_actor_critic_small_subset,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Vehicle TacticalActor, MotionActor, and Critic with frozen Vehicle world model.")
    parser.add_argument("--stage", choices=["single_batch", "small_subset", "full"], required=True)
    parser.add_argument("--world-model-checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/vehicle_dreamer.yaml"))
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--max-updates", type=int, default=None)
    parser.add_argument("--resume-only", action="store_true", help="Internal checkpoint restore subprocess mode.")
    parser.add_argument("--resume-from", type=Path, default=None)
    parser.add_argument("--resume-steps", type=int, default=None)
    args = parser.parse_args()
    if args.stage == "single_batch":
        result = run_actor_critic_single_batch(
            config_path=args.config,
            world_model_checkpoint=args.world_model_checkpoint,
            output_dir=args.output_dir or DEFAULT_ACTOR_CRITIC_DIR,
            resume_only=args.resume_only,
            resume_from=args.resume_from,
            resume_steps=args.resume_steps,
        )
    elif args.stage == "small_subset":
        result = run_actor_critic_small_subset(
            config_path=args.config,
            world_model_checkpoint=args.world_model_checkpoint,
            output_dir=args.output_dir or DEFAULT_ACTOR_CRITIC_SMALL_SUBSET_DIR,
            resume_only=args.resume_only,
            resume_from=args.resume_from,
            resume_steps=args.resume_steps,
            max_updates=args.max_updates,
        )
    else:
        result = run_actor_critic_full_offline(
            config_path=args.config,
            world_model_checkpoint=args.world_model_checkpoint,
            output_dir=args.output_dir or DEFAULT_ACTOR_CRITIC_FULL_OFFLINE_DIR,
            resume_only=args.resume_only,
            resume_from=args.resume_from,
            resume_steps=args.resume_steps,
            max_updates=args.max_updates,
        )
    print(result)


if __name__ == "__main__":
    main()
