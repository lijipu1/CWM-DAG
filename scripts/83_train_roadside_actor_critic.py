from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.training.roadside_actor_training import (
    RoadsideActorOfflineTrainingConfig,
    train_roadside_actor_full_offline,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Formal offline Roadside Actor-Critic trainer")
    parser.add_argument(
        "--replay-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs/hierarchical_dreamer/roadside_replay_v2",
    )
    parser.add_argument(
        "--latent-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs/hierarchical_dreamer/roadside_source_posterior_latents_v2_20260810",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs/hierarchical_dreamer/roadside_actor_full_offline",
    )
    parser.add_argument("--updates", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--evaluation-interval", type=int, default=50)
    parser.add_argument("--validation-batches", type=int, default=8)
    parser.add_argument("--early-stop-patience", type=int, default=10)
    parser.add_argument("--discount", type=float, default=0.997)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    result = train_roadside_actor_full_offline(
        replay_dir=args.replay_dir.resolve(),
        latent_dir=args.latent_dir.resolve(),
        output_dir=args.output_dir.resolve(),
        training_config=RoadsideActorOfflineTrainingConfig(
            updates=args.updates,
            batch_size=args.batch_size,
            evaluation_interval=args.evaluation_interval,
            validation_batches=args.validation_batches,
            early_stop_patience=args.early_stop_patience,
            discount=args.discount,
        ),
        seed=args.seed,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
