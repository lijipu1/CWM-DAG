#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agents.roadside.v26_imagined_actor_critic import (  # noqa: E402
    train_v26_imagined_actor_critic,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train the v26 residual Actor in frozen RSSM imagination."
    )
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--replay-manifest", type=Path, required=True)
    parser.add_argument("--world-model-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=400)
    parser.add_argument("--sequence-length", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--imagination-horizon", type=int, default=30)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--resume-actor-checkpoint", type=Path)
    args = parser.parse_args()
    result = train_v26_imagined_actor_critic(
        replay_path=args.replay,
        replay_manifest_path=args.replay_manifest,
        world_model_checkpoint=args.world_model_checkpoint,
        output_dir=args.output_dir,
        max_updates=args.updates,
        sequence_length=args.sequence_length,
        batch_size=args.batch_size,
        imagination_horizon=args.imagination_horizon,
        seed=args.seed,
        resume_actor_checkpoint=args.resume_actor_checkpoint,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
