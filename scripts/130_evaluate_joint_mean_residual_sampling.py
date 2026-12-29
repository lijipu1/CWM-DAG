#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.joint_mean_residual_sampling_gate import (  # noqa: E402
    evaluate_joint_mean_residual_sampling_gate,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate the Joint deterministic-mean plus residual Diffusion model."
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
        "joint_residual_diffusion_full_v1/best_checkpoint",
    )
    parser.add_argument(
        "--residual-dataset-dir",
        type=Path,
        default=ROOT
        / "outputs/joint_coordination_v2/datasets/"
        "joint_residual_diffusion_p080_v1",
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
        / "outputs/joint_coordination_v2/evaluation/"
        "joint_mean_residual_sampling_v1",
    )
    parser.add_argument("--trajectory-samples", type=int, default=16)
    parser.add_argument("--residual-temperature", type=float, default=1.0)
    parser.add_argument("--temperature-calibration-path", type=Path)
    args = parser.parse_args()
    result = evaluate_joint_mean_residual_sampling_gate(
        mean_checkpoint_dir=args.mean_checkpoint_dir,
        residual_checkpoint_dir=args.residual_checkpoint_dir,
        residual_dataset_dir=args.residual_dataset_dir,
        source_dataset_dir=args.source_dataset_dir,
        mean_gate_path=args.mean_gate_path,
        output_dir=args.output_dir,
        trajectory_samples=args.trajectory_samples,
        residual_temperature=args.residual_temperature,
        temperature_calibration_path=args.temperature_calibration_path,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
