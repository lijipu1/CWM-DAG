from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.training.vehicle_roadside_context_training import (
    ContextEncoderTrainingConfig,
    train_context_encoder,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the Vehicle Roadside context encoder")
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    result = train_context_encoder(
        dataset_dir=args.dataset_dir.resolve(),
        output_dir=args.output_dir.resolve(),
        config=ContextEncoderTrainingConfig(updates=args.updates, batch_size=args.batch_size),
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
