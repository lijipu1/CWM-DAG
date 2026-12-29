#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.joint_long_horizon_risk_head import (  # noqa: E402
    JointLongHorizonRiskConfig,
)
from src.training.joint_long_horizon_risk_training import (  # noqa: E402
    JointLongHorizonRiskTrainingConfig,
    train_joint_long_horizon_risk,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Train the 10-second joint-plan adverse-response/PET risk head "
            "without seed-42 access."
        )
    )
    parser.add_argument("--general-dataset", type=Path, required=True)
    parser.add_argument("--strict-pet-dataset", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--evaluation-interval", type=int, default=50)
    parser.add_argument("--patience", type=int, default=16)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--learning-rate", type=float, default=1.0e-4)
    parser.add_argument("--pet-ranking-weight", type=float, default=0.5)
    parser.add_argument("--pet-ranking-margin", type=float, default=0.5)
    parser.add_argument(
        "--classification-hidden-dimensions",
        nargs="*",
        type=int,
        default=(256, 128),
    )
    parser.add_argument(
        "--pet-hidden-dimensions", nargs="*", type=int, default=()
    )
    parser.add_argument("--classification-l2-weight", type=float, default=1.0e-3)
    parser.add_argument("--pet-l2-weight", type=float, default=1.0e-3)
    parser.add_argument(
        "--input-feature-mode",
        choices=("all", "plan_engineered"),
        default="all",
    )
    args = parser.parse_args()

    import jax

    if jax.default_backend() != "gpu":
        raise RuntimeError("Formal joint long-horizon risk training requires GPU.")
    model_config = JointLongHorizonRiskConfig(
        learning_rate=args.learning_rate,
        hidden_dimensions=tuple(args.classification_hidden_dimensions),
        pet_hidden_dimensions=tuple(args.pet_hidden_dimensions),
        pet_ranking_loss_weight=args.pet_ranking_weight,
        pet_ranking_margin_logits=args.pet_ranking_margin,
        input_feature_mode=args.input_feature_mode,
        classification_l2_weight=args.classification_l2_weight,
        pet_l2_weight=args.pet_l2_weight,
    )
    training_config = JointLongHorizonRiskTrainingConfig(
        updates=args.updates,
        batch_size=args.batch_size,
        evaluation_interval=args.evaluation_interval,
        patience=args.patience,
        random_seed=args.seed,
    )
    result = train_joint_long_horizon_risk(
        general_dataset_dir=args.general_dataset,
        strict_pet_dataset_dir=args.strict_pet_dataset,
        output_dir=args.output_dir,
        model_config=model_config,
        training_config=training_config,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
