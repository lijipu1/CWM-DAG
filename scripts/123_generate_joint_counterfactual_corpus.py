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
from src.training.joint_counterfactual_audit import (  # noqa: E402
    aggregate_and_audit_joint_counterfactual_branches,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate and audit four-seed Joint SUMO counterfactual branches."
    )
    parser.add_argument(
        "--teacher-acceptance-dir",
        type=Path,
        default=ROOT / "outputs/joint_coordination_v2/teacher_acceptance_p080_v5",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs/joint_coordination_v2/counterfactual_p080_v1",
    )
    parser.add_argument("--horizon-steps", type=int, default=25)
    parser.add_argument("--trajectory-stride-steps", type=int, default=1)
    parser.add_argument("--safety-outcome-horizon-steps", type=int)
    parser.add_argument("--maximum-branch-points", type=int, default=20)
    parser.add_argument("--minimum-spacing-seconds", type=float, default=4.0)
    parser.add_argument("--offline-reservation-minimum-pet-seconds", type=float)
    parser.add_argument(
        "--branch-strategies",
        nargs="+",
        choices=ALL_JOINT_BRANCH_STRATEGIES,
    )
    parser.add_argument(
        "--require-target-pair-within-trajectory-horizon",
        action="store_true",
    )
    parser.add_argument("--minimum-target-pair-pet-delta-seconds", type=float, default=0.05)
    parser.add_argument("--failed-target-pair-cooldown-seconds", type=float, default=5.0)
    parser.add_argument("--accepted-target-pair-cooldown-seconds", type=float, default=15.0)
    parser.add_argument("--maximum-preflight-target-pairs", type=int, default=12)
    parser.add_argument("--preferred-teacher-pet-lead-seconds", type=float)
    parser.add_argument("--teacher-pet-lead-tolerance-seconds", type=float, default=0.5)
    parser.add_argument(
        "--use-teacher-trajectory-target-sampling",
        action="store_true",
        help="Use accepted teacher future only to select offline PET branch states.",
    )
    parser.add_argument("--minimum-effective-delta-m", type=float, default=0.5)
    parser.add_argument("--minimum-effective-group-rate", type=float, default=0.5)
    parser.add_argument("--seeds", nargs="+", type=int, default=(7, 13, 21, 42))
    parser.add_argument("--train-seeds", nargs="+", type=int, default=(7, 13, 21))
    parser.add_argument("--validation-seed", type=int, default=42)
    parser.add_argument("--no-counterfactual-validation-seed", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    source = args.teacher_acceptance_dir.resolve()
    acceptance = json.loads((source / "acceptance.json").read_text(encoding="utf-8"))
    if not bool(acceptance.get("all_teacher_gates_passed")):
        raise RuntimeError("Joint counterfactual generation requires an accepted teacher.")
    output = args.output_dir.resolve()
    scenario_dirs: list[Path] = []
    seeds = tuple(args.seeds)
    train_seeds = tuple(args.train_seeds)
    validation_seed = (
        None if args.no_counterfactual_validation_seed else args.validation_seed
    )
    for seed in seeds:
        scenario_dir = output / "scenarios" / f"seed_{seed}"
        scenario_dirs.append(scenario_dir)
        replay_manifest = json.loads(
            (
                source
                / f"seed_{seed}/sumo/roadside_joint_replay_manifest.json"
            ).read_text(encoding="utf-8")
        )
        source_scenario_id = str(replay_manifest["scenario_id"])
        if args.resume and (scenario_dir / "manifest.json").is_file():
            result = json.loads(
                (scenario_dir / "manifest.json").read_text(encoding="utf-8")
            )
        else:
            result = run_joint_counterfactual_branches(
                project_root=ROOT,
                config_path=source / f"seed_{seed}/joint_teacher_config.yaml",
                output_dir=scenario_dir,
                source_scenario_id=source_scenario_id,
                horizon_steps=args.horizon_steps,
                trajectory_stride_steps=args.trajectory_stride_steps,
                safety_outcome_horizon_steps=args.safety_outcome_horizon_steps,
                maximum_branch_points=args.maximum_branch_points,
                minimum_branch_spacing_seconds=args.minimum_spacing_seconds,
                offline_reservation_minimum_pet_seconds=(
                    args.offline_reservation_minimum_pet_seconds
                ),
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
                require_target_pair_within_trajectory_horizon=(
                    args.require_target_pair_within_trajectory_horizon
                ),
                minimum_target_pair_pet_delta_seconds=(
                    args.minimum_target_pair_pet_delta_seconds
                ),
                failed_target_pair_cooldown_seconds=(
                    args.failed_target_pair_cooldown_seconds
                ),
                accepted_target_pair_cooldown_seconds=(
                    args.accepted_target_pair_cooldown_seconds
                ),
                maximum_preflight_target_pairs=args.maximum_preflight_target_pairs,
                teacher_trajectory_path=(
                    source / f"seed_{seed}/sumo/vehicle_trajectory.csv"
                    if args.use_teacher_trajectory_target_sampling
                    else None
                ),
                preferred_teacher_pet_lead_seconds=(
                    args.preferred_teacher_pet_lead_seconds
                ),
                teacher_pet_lead_tolerance_seconds=(
                    args.teacher_pet_lead_tolerance_seconds
                ),
                allowed_seeds=seeds,
            )
        print(
            f"Joint counterfactual seed {seed}: "
            f"points={result['branch_point_count']} samples={result['sample_count']}",
            flush=True,
        )
    manifest = aggregate_and_audit_joint_counterfactual_branches(
        scenario_directories=scenario_dirs,
        output_dir=output,
        minimum_effective_trajectory_delta_m=args.minimum_effective_delta_m,
        minimum_effective_group_rate=args.minimum_effective_group_rate,
        required_seeds=seeds,
        train_seeds=train_seeds,
        validation_seed=validation_seed,
    )
    print(
        json.dumps(
            {
                key: value
                for key, value in manifest.items()
                if key != "scenario_manifests"
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
