#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.joint_residual_diffusion_dataset_builder import (  # noqa: E402
    build_joint_residual_diffusion_dataset,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build residual targets around the approved Joint trajectory mean."
    )
    parser.add_argument(
        "--source-dataset-dir",
        type=Path,
        default=ROOT
        / "outputs/joint_coordination_v2/datasets/"
        "joint_diffusion_counterfactual_p080_v4_local_temporal_risk_labels",
    )
    parser.add_argument(
        "--mean-gate-path",
        type=Path,
        default=ROOT
        / "outputs/joint_coordination_v2/evaluation/"
        "joint_trajectory_mean_energy_gate_v8/mean_gate.json",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT
        / "outputs/joint_coordination_v2/datasets/"
        "joint_residual_diffusion_p080_v3_state_only_standardized",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--raw-targets",
        action="store_true",
        help="Build legacy unstandardized residual targets for diagnostics only.",
    )
    parser.add_argument(
        "--retain-plan-condition",
        action="store_true",
        help="Retain current plan in the residual model for ablation only.",
    )
    args = parser.parse_args()
    result = build_joint_residual_diffusion_dataset(
        source_dataset_dir=args.source_dataset_dir,
        mean_gate_path=args.mean_gate_path,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        standardize_targets=not args.raw_targets,
        state_only_residual_condition=not args.retain_plan_condition,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
