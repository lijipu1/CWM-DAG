#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.joint_residual_temperature_calibration import (  # noqa: E402
    calibrate_joint_residual_temperature,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Calibrate Joint residual sampling temperature on train seeds only."
    )
    parser.add_argument(
        "--mean-checkpoint-dir",
        type=Path,
        default=ROOT
        / "outputs/joint_coordination_v2/models/"
        "joint_trajectory_mean_local_cf075_w10_d001_full_v8/best_checkpoint",
    )
    parser.add_argument(
        "--residual-checkpoint-dir",
        type=Path,
        default=ROOT
        / "outputs/joint_coordination_v2/models/"
        "joint_residual_diffusion_state_only_full_v3/best_checkpoint",
    )
    parser.add_argument(
        "--residual-dataset-dir",
        type=Path,
        default=ROOT
        / "outputs/joint_coordination_v2/datasets/"
        "joint_residual_diffusion_p080_v3_state_only_standardized",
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
        "--output-path",
        type=Path,
        default=ROOT
        / "outputs/joint_coordination_v2/evaluation/"
        "joint_residual_temperature_train_v1/calibration.json",
    )
    parser.add_argument(
        "--temperatures",
        type=float,
        nargs="+",
        default=(1.0, 0.75, 0.5, 0.35, 0.25),
    )
    parser.add_argument("--trajectory-samples", type=int, default=8)
    parser.add_argument(
        "--minimum-train-plan-to-stochastic-ratio",
        type=float,
        default=1.0,
    )
    args = parser.parse_args()
    result = calibrate_joint_residual_temperature(
        mean_checkpoint_dir=args.mean_checkpoint_dir,
        residual_checkpoint_dir=args.residual_checkpoint_dir,
        residual_dataset_dir=args.residual_dataset_dir,
        source_dataset_dir=args.source_dataset_dir,
        mean_gate_path=args.mean_gate_path,
        output_path=args.output_path,
        temperatures=args.temperatures,
        trajectory_samples=args.trajectory_samples,
        minimum_train_plan_to_stochastic_ratio=(
            args.minimum_train_plan_to_stochastic_ratio
        ),
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
