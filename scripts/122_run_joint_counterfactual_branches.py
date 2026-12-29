#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baselines.joint_counterfactual_branch_runner import (  # noqa: E402
    ALL_JOINT_BRANCH_STRATEGIES,
    run_joint_counterfactual_branches,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate hard-projected same-state Joint intent SUMO branches."
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--source-scenario-id")
    parser.add_argument("--horizon-steps", type=int, default=25)
    parser.add_argument("--trajectory-stride-steps", type=int, default=1)
    parser.add_argument("--safety-outcome-horizon-steps", type=int)
    parser.add_argument("--maximum-branch-points", type=int, default=20)
    parser.add_argument("--minimum-branch-spacing-seconds", type=float, default=4.0)
    parser.add_argument("--offline-reservation-minimum-pet-seconds", type=float)
    parser.add_argument(
        "--require-target-pair-within-trajectory-horizon",
        action="store_true",
        help="Only branch when the current hard plan clears the selected pair in H steps.",
    )
    parser.add_argument("--minimum-target-pair-pet-delta-seconds", type=float, default=0.05)
    parser.add_argument("--failed-target-pair-cooldown-seconds", type=float, default=5.0)
    parser.add_argument("--accepted-target-pair-cooldown-seconds", type=float, default=15.0)
    parser.add_argument("--maximum-preflight-target-pairs", type=int, default=12)
    parser.add_argument("--teacher-trajectory-path", type=Path)
    parser.add_argument("--preferred-teacher-pet-lead-seconds", type=float)
    parser.add_argument("--teacher-pet-lead-tolerance-seconds", type=float, default=0.5)
    parser.add_argument(
        "--allowed-seeds",
        nargs="+",
        type=int,
        default=(7, 13, 21, 42),
        help="Frozen seed-access contract for this branch-generation run.",
    )
    parser.add_argument(
        "--branch-strategies",
        nargs="+",
        choices=ALL_JOINT_BRANCH_STRATEGIES,
    )
    args = parser.parse_args()
    result = run_joint_counterfactual_branches(
        project_root=ROOT,
        config_path=args.config.resolve(),
        output_dir=args.output_dir.resolve(),
        source_scenario_id=args.source_scenario_id,
        horizon_steps=args.horizon_steps,
        trajectory_stride_steps=args.trajectory_stride_steps,
        safety_outcome_horizon_steps=args.safety_outcome_horizon_steps,
        maximum_branch_points=args.maximum_branch_points,
        minimum_branch_spacing_seconds=args.minimum_branch_spacing_seconds,
        offline_reservation_minimum_pet_seconds=(
            args.offline_reservation_minimum_pet_seconds
        ),
        require_target_pair_within_trajectory_horizon=(
            args.require_target_pair_within_trajectory_horizon
        ),
        minimum_target_pair_pet_delta_seconds=(
            args.minimum_target_pair_pet_delta_seconds
        ),
        failed_target_pair_cooldown_seconds=args.failed_target_pair_cooldown_seconds,
        accepted_target_pair_cooldown_seconds=(
            args.accepted_target_pair_cooldown_seconds
        ),
        maximum_preflight_target_pairs=args.maximum_preflight_target_pairs,
        teacher_trajectory_path=(
            args.teacher_trajectory_path.resolve()
            if args.teacher_trajectory_path is not None
            else None
        ),
        preferred_teacher_pet_lead_seconds=(
            args.preferred_teacher_pet_lead_seconds
        ),
        teacher_pet_lead_tolerance_seconds=(
            args.teacher_pet_lead_tolerance_seconds
        ),
        allowed_seeds=tuple(args.allowed_seeds),
        branch_strategies=(
            tuple(args.branch_strategies)
            if args.branch_strategies
            else (
                "teacher",
                "reverse_priority",
                "compressed_arrival",
                "conservative_delay",
            )
        ),
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
