#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.joint_trajectory_mean_gate import (  # noqa: E402
    evaluate_joint_trajectory_mean_candidates,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare Joint trajectory mean candidates on an audited seed."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=ROOT / "outputs/joint_coordination_v2/datasets/"
        "joint_diffusion_counterfactual_p080_v2_temporal_mask",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT
        / "outputs/joint_coordination_v2/evaluation/joint_trajectory_mean_gate_v1",
    )
    parser.add_argument(
        "checkpoint_dirs",
        nargs="*",
        type=Path,
        default=[
            ROOT / "outputs/joint_coordination_v2/models/"
            "joint_trajectory_mean_full_v1/best_checkpoint",
            ROOT / "outputs/joint_coordination_v2/models/"
            "joint_trajectory_mean_w3_full_v2/best_checkpoint",
            ROOT / "outputs/joint_coordination_v2/models/"
            "joint_trajectory_mean_w10_full_v3/best_checkpoint",
        ],
    )
    parser.add_argument("--evaluation-seed", type=int, default=42)
    args = parser.parse_args()
    result = evaluate_joint_trajectory_mean_candidates(
        checkpoint_dirs=args.checkpoint_dirs,
        dataset_dir=args.dataset_dir,
        output_dir=args.output_dir,
        evaluation_seed=args.evaluation_seed,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
