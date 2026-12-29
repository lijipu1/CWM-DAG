#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.joint_trajectory_rollout_features import (  # noqa: E402
    build_joint_trajectory_rollout_feature_dataset,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build compact plan-conditioned trajectory rollout features."
    )
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--mean-gate", type=Path, required=True)
    parser.add_argument("--trajectory-dataset-dir", type=Path, required=True)
    parser.add_argument("--policy-dataset-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    result = build_joint_trajectory_rollout_feature_dataset(
        checkpoint_dir=args.checkpoint_dir,
        mean_gate_path=args.mean_gate,
        trajectory_dataset_dir=args.trajectory_dataset_dir,
        policy_dataset_dir=args.policy_dataset_dir,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
