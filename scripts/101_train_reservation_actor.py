#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.training.reservation_actor_training import (  # noqa: E402
    ReservationActorTrainingConfig,
    train_reservation_actor_offline,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the reservation-plan Actor.")
    parser.add_argument("--replay-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--evaluation-interval", type=int, default=50)
    parser.add_argument("--validation-batches", type=int, default=8)
    parser.add_argument("--early-stop-patience", type=int, default=10)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    result = train_reservation_actor_offline(
        replay_dir=args.replay_dir,
        output_dir=args.output_dir,
        training_config=ReservationActorTrainingConfig(
            updates=args.updates,
            batch_size=args.batch_size,
            evaluation_interval=args.evaluation_interval,
            validation_batches=args.validation_batches,
            early_stop_patience=args.early_stop_patience,
        ),
        seed=args.seed,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
