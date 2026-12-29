#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.training.joint_counterfactual_critic_training import (  # noqa: E402
    JointCounterfactualCriticTrainingConfig,
    train_joint_counterfactual_critic,
)
from src.agents.roadside.joint_counterfactual_critic import (  # noqa: E402
    JOINT_COUNTERFACTUAL_GRAPH_SUMMARY_DIMENSION,
    JointCounterfactualCriticConfig,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Train the action-conditioned twin Roadside Critic on audited "
            "same-state SUMO counterfactual outcomes."
        )
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=(
            ROOT / "outputs/joint_coordination_v2/datasets/"
            "joint_counterfactual_policy_risk_v2_gradient_fix50_all7_v2"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=(
            ROOT / "outputs/joint_coordination_v2/models/"
            "joint_counterfactual_critic_risk_v2_gradient_fix50_all7_v1"
        ),
    )
    parser.add_argument("--updates", type=int, default=2_000)
    parser.add_argument("--evaluation-interval", type=int, default=25)
    parser.add_argument("--early-stop-patience", type=int, default=20)
    parser.add_argument("--latent-pca-dimension", type=int, default=48)
    parser.add_argument("--hidden-dimensions", nargs="*", type=int, default=(256, 128))
    parser.add_argument(
        "--safety-hidden-dimensions", nargs="+", type=int, default=(64,)
    )
    parser.add_argument("--learning-rate", type=float, default=3.0e-4)
    parser.add_argument("--regression-loss-weight", type=float, default=1.0)
    parser.add_argument("--ranking-loss-weight", type=float, default=1.0)
    parser.add_argument("--ranking-temperature", type=float, default=0.5)
    parser.add_argument("--l2-regularization", type=float, default=1.0e-6)
    parser.add_argument("--utility-pair-minimum-delta", type=float, default=0.05)
    parser.add_argument("--standardized-feature-clip", type=float, default=0.0)
    parser.add_argument(
        "--development-skip-blind-test",
        action="store_true",
        help="Select hyperparameters on validation without reading or approving on blind test.",
    )
    parser.add_argument("--flat-features", action="store_true")
    parser.add_argument(
        "--absolute-utility-target",
        action="store_true",
        help="Regress cross-scene absolute SUMO utility instead of same-state advantage.",
    )
    parser.add_argument(
        "--actor-anchored-features",
        action="store_true",
        help="Encode the scene's Actor plan plus each candidate's relative graph delta.",
    )
    parser.add_argument(
        "--actor-relative-utility-target",
        action="store_true",
        help="Regress same-state SUMO utility improvement over actor_base.",
    )
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    result = train_joint_counterfactual_critic(
        dataset_dir=args.dataset_dir,
        output_dir=args.output_dir,
        training_config=JointCounterfactualCriticTrainingConfig(
            updates=args.updates,
            evaluation_interval=args.evaluation_interval,
            early_stop_patience=args.early_stop_patience,
            latent_pca_dimension=args.latent_pca_dimension,
            utility_pair_minimum_delta=args.utility_pair_minimum_delta,
            standardized_feature_clip=args.standardized_feature_clip,
            use_conflict_graph_features=not args.flat_features,
            use_group_relative_utility=(
                not args.absolute_utility_target
                and not args.actor_relative_utility_target
            ),
            use_actor_anchored_features=args.actor_anchored_features,
            use_actor_relative_utility=args.actor_relative_utility_target,
            evaluate_blind_test=not args.development_skip_blind_test,
        ),
        critic_config=JointCounterfactualCriticConfig(
            feature_dimension=(
                args.latent_pca_dimension
                + (
                    8 + 32 + 128 + 32 + 128
                    if args.flat_features
                    else 2 * JOINT_COUNTERFACTUAL_GRAPH_SUMMARY_DIMENSION
                    if args.actor_anchored_features
                    else JOINT_COUNTERFACTUAL_GRAPH_SUMMARY_DIMENSION
                )
            ),
            hidden_dimensions=tuple(args.hidden_dimensions),
            safety_hidden_dimensions=tuple(args.safety_hidden_dimensions),
            learning_rate=args.learning_rate,
            regression_loss_weight=args.regression_loss_weight,
            ranking_loss_weight=args.ranking_loss_weight,
            ranking_temperature=args.ranking_temperature,
            l2_regularization=args.l2_regularization,
        ),
        seed=args.seed,
    )
    print(
        json.dumps(
            {key: value for key, value in result.items() if key != "history"},
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
