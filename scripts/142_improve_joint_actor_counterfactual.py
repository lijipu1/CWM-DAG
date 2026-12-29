#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.training.joint_counterfactual_actor_improvement import (  # noqa: E402
    JointCounterfactualActorImprovementConfig,
    improve_joint_actor_from_counterfactuals,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Conservatively improve the Roadside Actor from an approved "
            "same-state SUMO utility Critic while anchoring the base policy."
        )
    )
    parser.add_argument(
        "--base-actor",
        type=Path,
        default=(
            ROOT
            / "outputs/joint_coordination_v2/models/"
            "joint_actor_risk_v2_gradient_fix50_robust_dual_head_v7/"
            "best_checkpoint"
        ),
    )
    parser.add_argument(
        "--critic",
        type=Path,
        default=(
            ROOT
            / "outputs/joint_coordination_v2/models/"
            "joint_counterfactual_critic_ablation_p8_h32_s7/best_checkpoint"
        ),
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=(
            ROOT
            / "outputs/joint_coordination_v2/datasets/"
            "joint_counterfactual_policy_risk_v2_gradient_fix50_all7_v2"
        ),
    )
    parser.add_argument(
        "--anchor-replay",
        type=Path,
        default=(
            ROOT
            / "outputs/joint_coordination_v2/"
            "teacher_acceptance_risk_v2_dev_fix50_staged_restart_metric_all7/"
            "gradient_corpus"
        ),
    )
    parser.add_argument(
        "--anchor-latent",
        type=Path,
        default=(
            ROOT
            / "outputs/joint_coordination_v2/models/"
            "joint_source_latents_risk_v2_gradient_fix50"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=(
            ROOT
            / "outputs/joint_coordination_v2/models/"
            "joint_actor_counterfactual_priority_arrival_v8"
        ),
    )
    parser.add_argument("--updates", type=int, default=600)
    parser.add_argument("--evaluation-interval", type=int, default=10)
    parser.add_argument("--early-stop-patience", type=int, default=30)
    parser.add_argument("--learning-rate", type=float, default=1.0e-4)
    parser.add_argument("--anchor-loss-weight", type=float, default=2.0)
    parser.add_argument(
        "--maximum-anchor-maximum-active-drift",
        type=float,
        default=0.15,
    )
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    result = improve_joint_actor_from_counterfactuals(
        base_actor_checkpoint=args.base_actor,
        critic_checkpoint=args.critic,
        counterfactual_dataset_dir=args.dataset_dir,
        anchor_replay_dir=args.anchor_replay,
        anchor_latent_dir=args.anchor_latent,
        output_dir=args.output_dir,
        config=JointCounterfactualActorImprovementConfig(
            updates=args.updates,
            evaluation_interval=args.evaluation_interval,
            early_stop_patience=args.early_stop_patience,
            learning_rate=args.learning_rate,
            anchor_loss_weight=args.anchor_loss_weight,
            maximum_anchor_maximum_active_drift=(
                args.maximum_anchor_maximum_active_drift
            ),
        ),
        seed=args.seed,
    )
    print(
        json.dumps(
            {
                key: value
                for key, value in result.items()
                if key != "history"
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
