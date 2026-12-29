#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agents.roadside.joint_graph_advantage_critic import (  # noqa: E402
    JointGraphAdvantageCriticConfig,
)
from src.training.joint_graph_advantage_critic_training import (  # noqa: E402
    JOINT_GRAPH_GLOBAL_INPUT_DIMENSION,
    JOINT_GRAPH_NODE_INPUT_DIMENSION,
    JointGraphAdvantageTrainingConfig,
    train_joint_graph_advantage_critic,
)
from src.models.joint_trajectory_rollout_features import (  # noqa: E402
    JOINT_TRAJECTORY_ROLLOUT_NODE_DIMENSION,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a node/edge graph Twin-Q advantage Critic."
    )
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--trajectory-rollout-dir", type=Path)
    parser.add_argument("--updates", type=int, default=3_000)
    parser.add_argument("--evaluation-interval", type=int, default=10)
    parser.add_argument("--early-stop-patience", type=int, default=100)
    parser.add_argument("--latent-pca-dimension", type=int, default=16)
    parser.add_argument("--node-hidden-dimension", type=int, default=64)
    parser.add_argument("--message-passing-layers", type=int, default=2)
    parser.add_argument(
        "--head-hidden-dimensions", nargs="+", type=int, default=(64, 32)
    )
    parser.add_argument("--learning-rate", type=float, default=1.0e-4)
    parser.add_argument("--l2-regularization", type=float, default=1.0e-4)
    parser.add_argument("--utility-pair-minimum-delta", type=float, default=0.5)
    parser.add_argument("--alternative-pair-weight", type=float, default=0.25)
    parser.add_argument("--standardized-feature-clip", type=float, default=5.0)
    parser.add_argument("--evaluate-blind-test", action="store_true")
    parser.add_argument(
        "--allow-final-approval",
        action="store_true",
        help="Permit a passing blind split to approve the frozen checkpoint.",
    )
    parser.add_argument("--minimum-pairwise-accuracy", type=float, default=0.65)
    parser.add_argument(
        "--minimum-confidence-intervention-rate", type=float, default=0.05
    )
    parser.add_argument(
        "--minimum-confidence-mean-utility-delta", type=float, default=0.0
    )
    parser.add_argument("--maximum-confidence-harm-rate", type=float, default=0.0)
    parser.add_argument(
        "--maximum-confidence-unsafe-selection-rate", type=float, default=0.0
    )
    parser.add_argument(
        "--minimum-per-seed-total-utility-delta", type=float, default=0.0
    )
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    result = train_joint_graph_advantage_critic(
        dataset_dir=args.dataset_dir,
        output_dir=args.output_dir,
        training_config=JointGraphAdvantageTrainingConfig(
            updates=args.updates,
            evaluation_interval=args.evaluation_interval,
            early_stop_patience=args.early_stop_patience,
            latent_pca_dimension=args.latent_pca_dimension,
            standardized_feature_clip=args.standardized_feature_clip,
            utility_pair_minimum_delta=args.utility_pair_minimum_delta,
            alternative_pair_weight=args.alternative_pair_weight,
            evaluate_blind_test=args.evaluate_blind_test,
            allow_final_approval=args.allow_final_approval,
            minimum_pairwise_accuracy=args.minimum_pairwise_accuracy,
            minimum_confidence_intervention_rate=(
                args.minimum_confidence_intervention_rate
            ),
            minimum_confidence_mean_utility_delta=(
                args.minimum_confidence_mean_utility_delta
            ),
            maximum_confidence_harm_rate=args.maximum_confidence_harm_rate,
            maximum_confidence_unsafe_selection_rate=(
                args.maximum_confidence_unsafe_selection_rate
            ),
            minimum_per_seed_total_utility_delta=(
                args.minimum_per_seed_total_utility_delta
            ),
        ),
        critic_config=JointGraphAdvantageCriticConfig(
            node_input_dimension=(
                JOINT_GRAPH_NODE_INPUT_DIMENSION
                + 2 * JOINT_TRAJECTORY_ROLLOUT_NODE_DIMENSION
                if args.trajectory_rollout_dir is not None
                else JOINT_GRAPH_NODE_INPUT_DIMENSION
            ),
            latent_dimension=args.latent_pca_dimension,
            global_dimension=JOINT_GRAPH_GLOBAL_INPUT_DIMENSION,
            node_hidden_dimension=args.node_hidden_dimension,
            message_passing_layers=args.message_passing_layers,
            head_hidden_dimensions=tuple(args.head_hidden_dimensions),
            learning_rate=args.learning_rate,
            l2_regularization=args.l2_regularization,
        ),
        seed=args.seed,
        trajectory_rollout_dir=args.trajectory_rollout_dir,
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
