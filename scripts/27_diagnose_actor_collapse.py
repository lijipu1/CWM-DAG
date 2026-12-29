#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agents.vehicle.dreamer_adapter.actor_collapse_diagnosis import DEFAULT_COLLAPSE_DIR, run_actor_collapse_diagnosis


def main() -> None:
    parser = argparse.ArgumentParser(description="Diagnose Vehicle MotionActor STOP near-collapse with frozen world model.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--world-model-checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/vehicle_dreamer.yaml"))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_COLLAPSE_DIR)
    parser.add_argument("--skip-ablations", action="store_true")
    args = parser.parse_args()
    result = run_actor_collapse_diagnosis(
        checkpoint=args.checkpoint,
        world_model_checkpoint=args.world_model_checkpoint,
        config_path=args.config,
        output_dir=args.output_dir,
        run_ablations=not args.skip_ablations,
    )
    print(result)


if __name__ == "__main__":
    main()
