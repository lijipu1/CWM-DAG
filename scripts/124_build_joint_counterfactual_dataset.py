#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.joint_counterfactual_dataset_builder import (  # noqa: E402
    build_joint_counterfactual_diffusion_dataset,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Merge audited same-state Joint SUMO branches into the causal "
            "trajectory Diffusion dataset."
        )
    )
    parser.add_argument(
        "--observational-dataset-dir",
        type=Path,
        default=ROOT
        / "outputs/joint_coordination_v2/datasets/joint_diffusion_p080_v2",
    )
    parser.add_argument(
        "--counterfactual-branch-dir",
        type=Path,
        default=ROOT / "outputs/joint_coordination_v2/counterfactual_p080_v1",
    )
    parser.add_argument(
        "--latent-dir",
        type=Path,
        default=ROOT
        / "outputs/joint_coordination_v2/models/joint_source_latents_v1",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT
        / "outputs/joint_coordination_v2/datasets/"
        "joint_diffusion_counterfactual_p080_v1",
    )
    args = parser.parse_args()
    manifest = build_joint_counterfactual_diffusion_dataset(
        observational_dataset_dir=args.observational_dataset_dir,
        counterfactual_branch_dir=args.counterfactual_branch_dir,
        latent_dir=args.latent_dir,
        output_dir=args.output_dir,
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
