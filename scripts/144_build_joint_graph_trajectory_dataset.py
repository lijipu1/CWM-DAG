#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.joint_graph_trajectory_dataset_builder import (  # noqa: E402
    build_joint_graph_trajectory_dataset,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build causal graph-schedule multi-agent trajectory data."
    )
    parser.add_argument("--policy-dataset-dir", type=Path, required=True)
    parser.add_argument("--counterfactual-branch-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-seeds", type=int, nargs="+", required=True)
    parser.add_argument("--validation-seeds", type=int, nargs="+", required=True)
    parser.add_argument("--blind-test-seeds", type=int, nargs="*", default=())
    args = parser.parse_args()
    result = build_joint_graph_trajectory_dataset(
        policy_dataset_dir=args.policy_dataset_dir,
        counterfactual_branch_dir=args.counterfactual_branch_dir,
        output_dir=args.output_dir,
        train_seeds=args.train_seeds,
        validation_seeds=args.validation_seeds,
        blind_test_seeds=args.blind_test_seeds,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
