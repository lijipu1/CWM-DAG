#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.joint_trajectory_mean import (  # noqa: E402
    JointTrajectoryMeanConfig,
)
from src.training.joint_trajectory_mean_training import (  # noqa: E402
    JointTrajectoryMeanTrainingConfig,
    train_joint_trajectory_mean_offline,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train the deterministic mean of the Joint Diffusion world model."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=ROOT / "outputs/joint_coordination_v2/datasets/"
        "joint_diffusion_counterfactual_p080_v2_temporal_mask",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT
        / "outputs/joint_coordination_v2/models/joint_trajectory_mean_full_v1",
    )
    parser.add_argument("--updates", type=int, default=4_000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--evaluation-interval", type=int, default=50)
    parser.add_argument("--validation-batches", type=int, default=8)
    parser.add_argument("--early-stop-patience", type=int, default=12)
    parser.add_argument("--minimum-relative-improvement", type=float, default=0.002)
    parser.add_argument("--learning-rate", type=float, default=1.0e-4)
    parser.add_argument("--paired-effect-loss-weight", type=float, default=1.0)
    parser.add_argument("--paired-direction-loss-weight", type=float, default=0.0)
    parser.add_argument("--explicit-plan-encoder", action="store_true")
    parser.add_argument("--kinematic-residual-baseline", action="store_true")
    parser.add_argument("--trajectory-step-seconds", type=float, default=None)
    parser.add_argument(
        "--hidden-dimensions",
        type=lambda value: tuple(int(item) for item in value.split(",")),
        default=(256, 256, 256),
    )
    parser.add_argument("--validation-seed", type=int, default=42)
    parser.add_argument("--counterfactual-batch-fraction", type=float, default=0.5)
    parser.add_argument("--initial-checkpoint-dir", type=Path)
    parser.add_argument("--initial-checkpoint-gate", type=Path)
    args = parser.parse_args()
    dataset_manifest = json.loads(
        (args.dataset_dir / "manifest.json").read_text(encoding="utf-8")
    )
    data_config = dataset_manifest["config"]
    normalization = dataset_manifest.get("normalization", {})
    result = train_joint_trajectory_mean_offline(
        dataset_dir=args.dataset_dir,
        output_dir=args.output_dir,
        model_config=JointTrajectoryMeanConfig(
            condition_dimension=int(data_config["condition_dimension"]),
            horizon=int(data_config["horizon"]),
            maximum_agents=int(data_config["maximum_agents"]),
            trajectory_dimensions=int(data_config["trajectory_dimensions"]),
            agent_condition_dimension=int(data_config["agent_condition_dimension"]),
            hidden_dimensions=args.hidden_dimensions,
            learning_rate=args.learning_rate,
            paired_effect_loss_weight=args.paired_effect_loss_weight,
            paired_direction_loss_weight=args.paired_direction_loss_weight,
            explicit_plan_encoder=args.explicit_plan_encoder,
            kinematic_residual_baseline=args.kinematic_residual_baseline,
            trajectory_step_seconds=(
                args.trajectory_step_seconds
                if args.trajectory_step_seconds is not None
                else float(data_config.get("trajectory_step_seconds", 0.2))
            ),
            position_scale_meters=float(
                normalization.get("position_scale_meters", 100.0)
            ),
            speed_scale_mps=float(normalization.get("speed_scale_mps", 20.0)),
        ),
        training_config=JointTrajectoryMeanTrainingConfig(
            updates=args.updates,
            batch_size=args.batch_size,
            evaluation_interval=args.evaluation_interval,
            validation_batches=args.validation_batches,
            early_stop_patience=args.early_stop_patience,
            minimum_relative_improvement=args.minimum_relative_improvement,
            counterfactual_batch_fraction=args.counterfactual_batch_fraction,
            validation_seed=args.validation_seed,
        ),
        initial_checkpoint_dir=args.initial_checkpoint_dir,
        initial_checkpoint_gate_path=args.initial_checkpoint_gate,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
