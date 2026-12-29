#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.v26_diffusion_dataset_builder import (  # noqa: E402
    build_v26_diffusion_dataset,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build causal v26 plan-conditioned Diffusion trajectories."
    )
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--latent-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--horizon", type=int, default=25)
    parser.add_argument("--trajectory-step-seconds", type=float, default=0.2)
    args = parser.parse_args()
    result = build_v26_diffusion_dataset(
        replay_path=args.replay,
        replay_manifest_path=args.manifest,
        latent_dir=args.latent_dir,
        output_dir=args.output_dir,
        horizon=args.horizon,
        trajectory_step_seconds=args.trajectory_step_seconds,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
