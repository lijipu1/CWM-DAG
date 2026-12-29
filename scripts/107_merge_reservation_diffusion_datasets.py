#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.diffusion_dataset_merge import (  # noqa: E402
    merge_reservation_diffusion_datasets,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Merge executed and counterfactual reservation Diffusion data."
    )
    parser.add_argument("--executed-dataset-dir", type=Path, required=True)
    parser.add_argument("--counterfactual-dataset-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--counterfactual-train-repeat", type=int, default=4)
    parser.add_argument("--collision-distance-m", type=float, default=3.0)
    args = parser.parse_args()
    result = merge_reservation_diffusion_datasets(
        executed_dataset_dir=args.executed_dataset_dir,
        counterfactual_dataset_dir=args.counterfactual_dataset_dir,
        output_dir=args.output_dir,
        counterfactual_train_repeat=args.counterfactual_train_repeat,
        collision_distance_m=args.collision_distance_m,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
