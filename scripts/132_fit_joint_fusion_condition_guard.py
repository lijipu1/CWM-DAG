#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.joint_fusion_condition_guard import (  # noqa: E402
    fit_joint_fusion_condition_guard,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Fit the Joint fusion runtime condition guard on seeds 7/13/21."
        )
    )
    parser.add_argument(
        "--source-dataset-dir",
        type=Path,
        default=ROOT
        / "outputs/joint_coordination_v2/datasets/"
        "joint_diffusion_counterfactual_p080_v4_local_temporal_risk_labels",
    )
    parser.add_argument(
        "--sampling-gate-path",
        type=Path,
        default=ROOT
        / "outputs/joint_coordination_v2/evaluation/"
        "joint_mean_residual_state_only_centered_estimand_v7/"
        "sampling_gate.json",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT
        / "outputs/joint_coordination_v2/evaluation/"
        "joint_fusion_condition_guard_train_v1",
    )
    parser.add_argument("--quantile", type=float, default=0.999)
    parser.add_argument("--margin", type=float, default=1.1)
    args = parser.parse_args()
    result = fit_joint_fusion_condition_guard(
        source_dataset_dir=args.source_dataset_dir,
        sampling_gate_path=args.sampling_gate_path,
        output_dir=args.output_dir,
        quantile=args.quantile,
        margin=args.margin,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
