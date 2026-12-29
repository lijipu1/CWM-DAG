from __future__ import annotations

import argparse
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.vehicle_dreamer_audit import OUTPUT_DIR, guard_training_allowed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate DreamerV3-Vehicle world model when a complete implementation is available.")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    guard_training_allowed("world_model_evaluation", args.output_dir)
    raise RuntimeError("Evaluation requires a checkpoint from a complete DreamerV3 implementation; none exists yet.")


if __name__ == "__main__":
    main()
