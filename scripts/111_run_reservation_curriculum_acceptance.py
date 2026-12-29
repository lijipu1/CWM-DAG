#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.training.model_curriculum_acceptance import (  # noqa: E402
    run_model_curriculum_acceptance,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run actual-model SUMO acceptance for one curriculum stage."
    )
    parser.add_argument("--stage-id", type=int, required=True, choices=range(1, 9))
    parser.add_argument("--episodes", type=int, required=True)
    parser.add_argument("--episode-start", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--episode-seconds",
        type=float,
        help="Diagnostic duration override; results cannot promote a stage.",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--reservation-diffusion-checkpoint",
        type=Path,
        help="Diagnostic override for a reviewed reservation Diffusion artifact.",
    )
    parser.add_argument(
        "--reservation-shadow-only",
        action="store_true",
        help=(
            "Collect reservation model predictions while executing the hard-rule "
            "candidate; shadow-only episodes cannot promote a stage."
        ),
    )
    args = parser.parse_args()
    payload = run_model_curriculum_acceptance(
        project_root=ROOT,
        stage_id=args.stage_id,
        episodes=args.episodes,
        output_dir=args.output,
        episode_seconds=args.episode_seconds,
        resume=args.resume,
        episode_start=args.episode_start,
        reservation_diffusion_checkpoint=(
            args.reservation_diffusion_checkpoint
        ),
        reservation_shadow_only=args.reservation_shadow_only,
    )
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
