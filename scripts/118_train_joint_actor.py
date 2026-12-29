#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.training.joint_actor_training import (  # noqa: E402
    JointActorOfflineTrainingConfig,
    train_joint_actor_full_offline,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train the causal continuous multi-ICV Roadside Actor-Critic."
    )
    parser.add_argument(
        "--replay-dir",
        type=Path,
        default=ROOT / "outputs/joint_coordination_v2/teacher_acceptance_p080_v5/corpus",
    )
    parser.add_argument(
        "--continuity-planning-horizon-seconds", type=float, default=30.0
    )
    parser.add_argument(
        "--latent-dir",
        type=Path,
        default=ROOT / "outputs/joint_coordination_v2/models/joint_source_latents_v1",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs/joint_coordination_v2/models/joint_actor_full_v1",
    )
    parser.add_argument("--updates", type=int, default=2_000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--evaluation-interval", type=int, default=50)
    parser.add_argument("--validation-batches", type=int, default=8)
    parser.add_argument("--early-stop-patience", type=int, default=10)
    parser.add_argument("--discount", type=float, default=0.997)
    parser.add_argument(
        "--actor-advantage-weighting",
        action="store_true",
        help="Use AWR for Actor cloning; default uniformly imitates safe teacher slots.",
    )
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    result = train_joint_actor_full_offline(
        replay_dir=args.replay_dir.resolve(),
        latent_dir=args.latent_dir.resolve(),
        output_dir=args.output_dir.resolve(),
        training_config=JointActorOfflineTrainingConfig(
            updates=args.updates,
            batch_size=args.batch_size,
            evaluation_interval=args.evaluation_interval,
            validation_batches=args.validation_batches,
            early_stop_patience=args.early_stop_patience,
            discount=args.discount,
            actor_advantage_weighting=args.actor_advantage_weighting,
            continuity_planning_horizon_seconds=(
                args.continuity_planning_horizon_seconds
            ),
        ),
        seed=args.seed,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
