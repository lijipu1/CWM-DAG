#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.joint_trajectory_mpc_gate import (  # noqa: E402
    calibrate_joint_trajectory_mpc_guard,
    evaluate_frozen_joint_trajectory_mpc_guard,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Calibrate or evaluate the physical Joint trajectory MPC guard."
    )
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--trajectory-dataset-dir", type=Path, required=True)
    parser.add_argument("--policy-dataset-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--guard-path", type=Path)
    args = parser.parse_args()
    common = {
        "checkpoint_dir": args.checkpoint_dir,
        "trajectory_dataset_dir": args.trajectory_dataset_dir,
        "policy_dataset_dir": args.policy_dataset_dir,
        "output_dir": args.output_dir,
    }
    result = (
        calibrate_joint_trajectory_mpc_guard(
            **common,
            calibration_seed=args.seed,
        )
        if args.guard_path is None
        else evaluate_frozen_joint_trajectory_mpc_guard(
            **common,
            guard_path=args.guard_path,
            evaluation_seed=args.seed,
        )
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
