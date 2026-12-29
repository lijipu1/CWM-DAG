#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.training.joint_protected_canary import (  # noqa: E402
    JointProtectedCanaryGateConfig,
    run_joint_protected_canary,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run paired SUMO activation of protected Joint Dreamer timing control."
        )
    )
    parser.add_argument(
        "--base-config",
        type=Path,
        default=ROOT / "outputs/joint_coordination_v2/"
        "teacher_acceptance_risk_v2_dev_fix50_staged_restart_metric_all7/"
        "seed_7/joint_teacher_config.yaml",
    )
    parser.add_argument(
        "--teacher-root",
        type=Path,
        default=ROOT / "outputs/joint_coordination_v2/"
        "teacher_acceptance_risk_v2_dev_fix50_staged_restart_metric_all7",
    )
    parser.add_argument(
        "--paired-baseline-root",
        type=Path,
        default=None,
        help=(
            "Optional current-code Teacher/shadow root used only for paired "
            "routes and efficiency metrics. --teacher-root remains the model "
            "activation evidence root."
        ),
    )
    parser.add_argument(
        "--world-model",
        type=Path,
        default=ROOT / "outputs/joint_coordination_v2/models/"
        "world_model_joint_risk_v2_gradient_fix50_approved",
    )
    parser.add_argument(
        "--actor",
        type=Path,
        default=ROOT / "outputs/joint_coordination_v2/models/"
        "joint_actor_risk_v2_gradient_fix50_robust_dual_head_v7/best_checkpoint",
    )
    parser.add_argument(
        "--shadow-gate",
        type=Path,
        default=ROOT / "outputs/joint_coordination_v2/"
        "shadow_gate_risk_v2_robust_dual_head_v7_self_recurrent_all7/"
        "shadow_gate.json",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs/joint_coordination_v2/"
        "protected_canary_risk_v2_robust_dual_head_v7",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[37],
        help=(
            "Risk-v2 gradient seeds only. Use seed 37 for the first diagnostic, "
            "then 7 13 17 29 37 53 61 for expansion review."
        ),
    )
    parser.add_argument("--with-counterfactual-planner", action="store_true")
    parser.add_argument(
        "--counterfactual-critic",
        type=Path,
        default=ROOT / "outputs/joint_coordination_v2/models/"
        "joint_counterfactual_critic_actor_runtime_service_plan_graph_absolute_"
        "dev8_p0_h16_s7_v1/best_checkpoint",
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
    parser.add_argument("--minimum-execution-rate", type=float, default=0.05)
    parser.add_argument("--maximum-target-time-difference", type=float, default=2.0)
    parser.add_argument("--maximum-target-delay-vs-teacher", type=float, default=0.0)
    parser.add_argument("--maximum-wait-ratio", type=float, default=1.10)
    parser.add_argument("--maximum-delay-ratio", type=float, default=1.10)
    parser.add_argument("--maximum-travel-time-ratio", type=float, default=1.10)
    parser.add_argument("--minimum-throughput-ratio", type=float, default=0.95)
    args = parser.parse_args()

    report = run_joint_protected_canary(
        project_root=ROOT,
        base_config_path=args.base_config,
        teacher_root=args.teacher_root,
        paired_baseline_root=args.paired_baseline_root,
        world_model_checkpoint=args.world_model,
        actor_checkpoint=args.actor,
        shadow_gate_path=args.shadow_gate,
        output_dir=args.output_dir,
        seeds=tuple(args.seeds),
        gate=JointProtectedCanaryGateConfig(
            minimum_model_timing_execution_rate=args.minimum_execution_rate,
            maximum_target_time_difference_seconds=(
                args.maximum_target_time_difference
            ),
            maximum_target_delay_vs_teacher_seconds=(
                args.maximum_target_delay_vs_teacher
            ),
            maximum_average_wait_ratio=args.maximum_wait_ratio,
            maximum_average_delay_ratio=args.maximum_delay_ratio,
            maximum_travel_time_ratio=args.maximum_travel_time_ratio,
            minimum_throughput_ratio=args.minimum_throughput_ratio,
        ),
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
            if args.with_counterfactual_planner
            else None
        ),
    )
    print(
        json.dumps(
            {
                "all_requested_canary_gates_passed": report[
                    "all_requested_canary_gates_passed"
                ],
                "all_gradient_canary_gates_passed": report[
                    "all_gradient_canary_gates_passed"
                ],
                "approved_for_timing_canary_expansion": report[
                    "approved_for_timing_canary_expansion"
                ],
                "approved_for_full_actor_control": report[
                    "approved_for_full_actor_control"
                ],
                "failed_by_seed": {
                    str(row["seed"]): row["decision"]["failed_checks"]
                    for row in report["episodes"]
                    if not row["decision"]["passed"]
                },
                "metrics_by_seed": {
                    str(row["seed"]): row["decision"].get("metrics", {})
                    for row in report["episodes"]
                },
                "output_dir": str(args.output_dir.resolve()),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
