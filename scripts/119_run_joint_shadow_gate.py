#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.training.joint_shadow_gate import (  # noqa: E402
    JointShadowGateConfig,
    run_joint_shadow_gate,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a read-only shadow gate for Joint Dreamer-RS."
    )
    parser.add_argument(
        "--base-config",
        type=Path,
        default=ROOT
        / "configs/experiments/joint_coordination_replay_recovery_smoke_low_80_seed42.yaml",
    )
    parser.add_argument(
        "--world-model",
        type=Path,
        default=ROOT
        / "outputs/joint_coordination_v2/models/world_model_joint_approved_v1",
    )
    parser.add_argument(
        "--actor",
        type=Path,
        default=ROOT
        / "outputs/joint_coordination_v2/models/joint_actor_full_v1/best_checkpoint",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs/joint_coordination_v2/shadow_gate_p080_v1",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[7, 13, 17, 29, 37, 53, 61],
        help="Ordered risk-v2 gradient seeds; design/formal seeds stay sealed.",
    )
    parser.add_argument("--maximum-action-mae", type=float, default=0.20)
    parser.add_argument("--maximum-additional-rejection-rate", type=float, default=0.01)
    parser.add_argument("--maximum-target-time-mae", type=float, default=2.0)
    parser.add_argument("--minimum-passage-coverage", type=float, default=0.98)
    parser.add_argument("--minimum-no-stop-ratio", type=float, default=0.75)
    parser.add_argument(
        "--self-recurrent-actor-continuity",
        action="store_true",
        help=(
            "Feed the previous model hard projection to Actor continuity while "
            "the RSSM and SUMO remain on the actually executed teacher action."
        ),
    )
    parser.add_argument("--with-fusion-shadow", action="store_true")
    parser.add_argument("--with-counterfactual-planner-shadow", action="store_true")
    parser.add_argument(
        "--counterfactual-critic",
        type=Path,
        default=ROOT / "outputs/joint_coordination_v2/models/"
        "joint_counterfactual_critic_ablation_p8_h32_s7/best_checkpoint",
    )
    parser.add_argument("--planner-maximum-conflict-pairs", type=int, default=3)
    parser.add_argument("--planner-minimum-q-improvement", type=float, default=0.0)
    parser.add_argument("--planner-maximum-twin-disagreement", type=float, default=0.5)
    parser.add_argument("--planner-maximum-feature-rms-z", type=float, default=6.0)
    parser.add_argument(
        "--planner-maximum-feature-absolute-z", type=float, default=25.0
    )
    parser.add_argument(
        "--planner-commitment-horizon-seconds", type=float, default=10.0
    )
    parser.add_argument(
        "--planner-graph-commitment-horizon-seconds", type=float, default=2.0
    )
    parser.add_argument(
        "--with-graph-schedule-candidates", action="store_true"
    )
    parser.add_argument(
        "--planner-maximum-graph-schedule-vehicles", type=int, default=12
    )
    parser.add_argument("--fusion-trajectory-samples", type=int, default=8)
    parser.add_argument(
        "--fusion-condition-guard-manifest",
        type=Path,
        default=ROOT / "outputs/joint_coordination_v2/evaluation/"
        "joint_fusion_condition_guard_train_v1/"
        "condition_guard_manifest.json",
    )
    args = parser.parse_args()

    fusion_shadow = None
    if args.with_fusion_shadow:
        fusion_shadow = {
            "mean_checkpoint_dir": ROOT / "outputs/joint_coordination_v2/models/"
            "joint_trajectory_mean_local_cf075_w10_d001_full_v8/"
            "best_checkpoint",
            "residual_checkpoint_dir": ROOT / "outputs/joint_coordination_v2/models/"
            "joint_residual_diffusion_state_only_full_v3/best_checkpoint",
            "residual_dataset_dir": ROOT / "outputs/joint_coordination_v2/datasets/"
            "joint_residual_diffusion_p080_v3_state_only_standardized",
            "mean_gate_path": ROOT / "outputs/joint_coordination_v2/evaluation/"
            "joint_trajectory_mean_energy_gate_v8/mean_gate.json",
            "sampling_gate_path": ROOT / "outputs/joint_coordination_v2/evaluation/"
            "joint_mean_residual_state_only_centered_estimand_v7/"
            "sampling_gate.json",
            "condition_guard_manifest_path": (args.fusion_condition_guard_manifest),
            "trajectory_samples": args.fusion_trajectory_samples,
        }
    report = run_joint_shadow_gate(
        project_root=ROOT,
        base_config_path=args.base_config,
        world_model_checkpoint=args.world_model,
        actor_checkpoint=args.actor,
        output_dir=args.output_dir,
        seeds=tuple(args.seeds),
        gate=JointShadowGateConfig(
            maximum_active_unit_action_mae=args.maximum_action_mae,
            maximum_additional_rejection_rate=(args.maximum_additional_rejection_rate),
            maximum_projected_target_time_mae_seconds=(args.maximum_target_time_mae),
            minimum_teacher_passage_coverage=args.minimum_passage_coverage,
            minimum_model_no_stop_rate_ratio=args.minimum_no_stop_ratio,
            require_self_recurrent_actor_continuity=(
                args.self_recurrent_actor_continuity
            ),
        ),
        fusion_shadow=fusion_shadow,
        counterfactual_planner=(
            {
                "critic_checkpoint": args.counterfactual_critic,
                "maximum_conflict_pairs": args.planner_maximum_conflict_pairs,
                "minimum_normalized_q_improvement": (
                    args.planner_minimum_q_improvement
                ),
                "maximum_normalized_twin_disagreement": (
                    args.planner_maximum_twin_disagreement
                ),
                "maximum_feature_rms_z": args.planner_maximum_feature_rms_z,
                "maximum_feature_absolute_z": (args.planner_maximum_feature_absolute_z),
                "commitment_horizon_seconds": (args.planner_commitment_horizon_seconds),
                "graph_commitment_horizon_seconds": (
                    args.planner_graph_commitment_horizon_seconds
                ),
                "enable_graph_schedule_candidates": (
                    args.with_graph_schedule_candidates
                ),
                "maximum_graph_schedule_vehicles": (
                    args.planner_maximum_graph_schedule_vehicles
                ),
            }
            if args.with_counterfactual_planner_shadow
            else None
        ),
    )
    print(
        json.dumps(
            {
                "all_shadow_gates_passed": report["all_shadow_gates_passed"],
                "passed_episode_count": report["passed_episode_count"],
                "episode_count": report["episode_count"],
                "approved_for_control": report["approved_for_control"],
                "failed_by_seed": {
                    str(row["seed"]): row["decision"]["failed_checks"]
                    for row in report["episodes"]
                    if not row["decision"]["passed"]
                },
                "output_dir": str(args.output_dir.resolve()),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
