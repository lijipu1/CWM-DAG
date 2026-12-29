#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.joint_diffusion_sampling_gate import (  # noqa: E402
    evaluate_joint_diffusion_sampling_gate,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate Joint Diffusion trajectory fidelity and same-state plan causality."
        )
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=ROOT
        / "outputs/joint_coordination_v2/models/"
        "joint_diffusion_counterfactual_temporal_full_v4/best_checkpoint",
    )
    parser.add_argument(
        "--baseline-checkpoint-dir",
        type=Path,
        default=ROOT
        / "outputs/joint_coordination_v2/models/"
        "joint_diffusion_trajectory_full_v2/best_checkpoint",
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=ROOT
        / "outputs/joint_coordination_v2/datasets/"
        "joint_diffusion_counterfactual_p080_v2_temporal_mask",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT
        / "outputs/joint_coordination_v2/evaluation/"
        "joint_diffusion_counterfactual_sampling_v4",
    )
    parser.add_argument("--trajectory-samples", type=int, default=16)
    args = parser.parse_args()
    result = evaluate_joint_diffusion_sampling_gate(
        checkpoint_dir=args.checkpoint_dir,
        baseline_checkpoint_dir=args.baseline_checkpoint_dir,
        dataset_dir=args.dataset_dir,
        output_dir=args.output_dir,
        trajectory_samples=args.trajectory_samples,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
