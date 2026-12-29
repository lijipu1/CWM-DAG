#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.joint_diffusion_dataset_builder import (  # noqa: E402
    build_joint_diffusion_dataset,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build the causal stable-slot Joint Diffusion trajectory dataset."
    )
    parser.add_argument(
        "--teacher-acceptance-dir",
        type=Path,
        default=ROOT
        / "outputs/joint_coordination_v2/teacher_acceptance_p080_v5",
    )
    parser.add_argument(
        "--replay-dir",
        type=Path,
        default=ROOT
        / "outputs/joint_coordination_v2/teacher_acceptance_p080_v5/corpus",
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
        default=ROOT / "outputs/joint_coordination_v2/datasets/joint_diffusion_p080_v1",
    )
    parser.add_argument("--horizon", type=int, default=25)
    parser.add_argument("--trajectory-step-seconds", type=float, default=0.2)
    args = parser.parse_args()
    result = build_joint_diffusion_dataset(
        teacher_acceptance_dir=args.teacher_acceptance_dir,
        replay_dir=args.replay_dir,
        latent_dir=args.latent_dir,
        output_dir=args.output_dir,
        horizon=args.horizon,
        trajectory_step_seconds=args.trajectory_step_seconds,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
