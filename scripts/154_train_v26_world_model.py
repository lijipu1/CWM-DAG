#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agents.roadside.world_model_training import (  # noqa: E402
    train_roadside_world_model,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train the v26 official DreamerV3 RSSM World Model."
    )
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=200)
    parser.add_argument("--sequence-length", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--validation-every", type=int, default=25)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--active-reward-loss-weight", type=float, default=5.0)
    parser.add_argument(
        "--safety-event-reward-loss-weight", type=float, default=1.0
    )
    parser.add_argument("--model-learning-rate", type=float, default=1.0e-4)
    parser.add_argument("--safety-priority-fraction", type=float, default=0.25)
    parser.add_argument("--resume-checkpoint", type=Path)
    parser.add_argument("--allow-compatible-replay-transfer", action="store_true")
    parser.add_argument(
        "--stage",
        choices=("smoke", "small_subset", "full_offline"),
        default=None,
        help="Evidence tier; defaults to smoke through 200 updates, otherwise small_subset.",
    )
    args = parser.parse_args()
    result = train_roadside_world_model(
        replay_path=args.replay,
        replay_manifest_path=args.manifest,
        output_dir=args.output_dir,
        stage=(
            args.stage
            if args.stage is not None
            else ("smoke" if args.updates <= 200 else "small_subset")
        ),
        max_updates=args.updates,
        sequence_length=args.sequence_length,
        batch_size=args.batch_size,
        validation_batch_size=16,
        validation_sample_count=128,
        validation_every=args.validation_every,
        checkpoint_every=100,
        seed=args.seed,
        model_learning_rate=args.model_learning_rate,
        active_reward_loss_weight=args.active_reward_loss_weight,
        safety_event_reward_loss_weight=args.safety_event_reward_loss_weight,
        safety_priority_fraction=args.safety_priority_fraction,
        resume_checkpoint=args.resume_checkpoint,
        allow_compatible_replay_transfer=(args.allow_compatible_replay_transfer),
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
