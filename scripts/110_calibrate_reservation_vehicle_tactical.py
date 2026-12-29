#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.training.reservation_vehicle_tactical_calibration import (  # noqa: E402
    calibrate_reservation_vehicle_tactical_actor,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Calibrate Vehicle tactical Actor for reservation control."
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--joint-latents", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs/vehicle_dreamer.yaml"
    )
    parser.add_argument("--updates", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=1.0e-4)
    parser.add_argument("--wait-loss-weight", type=float, default=0.5)
    args = parser.parse_args()
    result = calibrate_reservation_vehicle_tactical_actor(
        checkpoint_dir=args.checkpoint.resolve(),
        joint_latent_dir=args.joint_latents.resolve(),
        config_path=args.config.resolve(),
        output_dir=args.output_dir.resolve(),
        updates=args.updates,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        wait_loss_weight=args.wait_loss_weight,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
