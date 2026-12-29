#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.training.diffusion_training import DiffusionOfflineTrainingConfig  # noqa: E402
from src.training.joint_diffusion_training import (  # noqa: E402
    joint_diffusion_model_config,
    train_joint_diffusion_full_offline,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Train the causal joint-plan-conditioned 64-agent trajectory Diffusion model."
        )
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=(
            ROOT
            / "outputs/joint_coordination_v2/datasets/joint_diffusion_p080_v2"
        ),
    )
    parser.add_argument("--paired-effect-loss-weight", type=float, default=0.0)
    parser.add_argument("--paired-effect-diffusion-step", type=int, default=0)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=(
            ROOT
            / "outputs/joint_coordination_v2/models/joint_diffusion_full_v1"
        ),
    )
    parser.add_argument("--updates", type=int, default=2_000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--evaluation-interval", type=int, default=50)
    parser.add_argument("--validation-batches", type=int, default=8)
    parser.add_argument("--early-stop-patience", type=int, default=8)
    parser.add_argument("--minimum-relative-improvement", type=float, default=0.005)
    parser.add_argument("--learning-rate", type=float, default=1.0e-4)
    parser.add_argument("--beta-end", type=float, default=0.4)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--resume-checkpoint", type=Path)
    parser.add_argument(
        "--counterfactual-batch-fraction",
        type=float,
        help="Stratify each batch with this fraction of audited same-state branches.",
    )
    args = parser.parse_args()

    dataset_dir = args.dataset_dir.resolve()
    model_config = joint_diffusion_model_config(
        dataset_dir,
        beta_end=args.beta_end,
        learning_rate=args.learning_rate,
        paired_effect_loss_weight=args.paired_effect_loss_weight,
        paired_effect_diffusion_step=args.paired_effect_diffusion_step,
    )
    result = train_joint_diffusion_full_offline(
        dataset_dir=dataset_dir,
        output_dir=args.output_dir.resolve(),
        model_config=model_config,
        training_config=DiffusionOfflineTrainingConfig(
            updates=args.updates,
            batch_size=args.batch_size,
            evaluation_interval=args.evaluation_interval,
            validation_batches=args.validation_batches,
            early_stop_patience=args.early_stop_patience,
            minimum_relative_improvement=args.minimum_relative_improvement,
            counterfactual_batch_fraction=args.counterfactual_batch_fraction,
        ),
        seed=args.seed,
        resume_checkpoint=(
            args.resume_checkpoint.resolve() if args.resume_checkpoint else None
        ),
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
