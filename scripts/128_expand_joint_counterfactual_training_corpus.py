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
    JOINT_LOCAL_BRANCH_STRATEGIES,
    run_joint_counterfactual_branches,
)
from src.training.joint_counterfactual_audit import (  # noqa: E402
    aggregate_and_audit_joint_counterfactual_branches,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Add local same-state alternatives to train seeds while preserving "
            "the frozen seed42 validation branches."
        )
    )
    parser.add_argument(
        "--teacher-acceptance-dir",
        type=Path,
        default=ROOT / "outputs/joint_coordination_v2/teacher_acceptance_p080_v5",
    )
    parser.add_argument(
        "--base-counterfactual-dir",
        type=Path,
        default=ROOT / "outputs/joint_coordination_v2/counterfactual_p080_v1",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT
        / "outputs/joint_coordination_v2/counterfactual_p080_v2_local_train",
    )
    parser.add_argument("--horizon-steps", type=int, default=25)
    parser.add_argument("--trajectory-stride-steps", type=int, default=1)
    parser.add_argument("--safety-outcome-horizon-steps", type=int)
    parser.add_argument("--maximum-branch-points", type=int, default=35)
    parser.add_argument("--minimum-spacing-seconds", type=float, default=2.0)
    parser.add_argument("--offline-reservation-minimum-pet-seconds", type=float)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    teacher = args.teacher_acceptance_dir.resolve()
    base = args.base_counterfactual_dir.resolve()
    output = args.output_dir.resolve()
    acceptance = json.loads((teacher / "acceptance.json").read_text(encoding="utf-8"))
    if not bool(acceptance.get("all_teacher_gates_passed")):
        raise RuntimeError("Local Joint expansion requires an accepted teacher.")

    scenario_dirs = [
        base / "scenarios" / f"seed_{seed}" for seed in (7, 13, 21, 42)
    ]
    for seed in (7, 13, 21):
        scenario_dir = output / "local_scenarios" / f"seed_{seed}"
        if args.resume and (scenario_dir / "manifest.json").is_file():
            result = json.loads(
                (scenario_dir / "manifest.json").read_text(encoding="utf-8")
            )
        else:
            result = run_joint_counterfactual_branches(
                project_root=ROOT,
                config_path=teacher / f"seed_{seed}/joint_teacher_config.yaml",
                output_dir=scenario_dir,
                source_scenario_id=f"joint_teacher_p080_seed{seed}",
                horizon_steps=args.horizon_steps,
                trajectory_stride_steps=args.trajectory_stride_steps,
                safety_outcome_horizon_steps=args.safety_outcome_horizon_steps,
                maximum_branch_points=args.maximum_branch_points,
                minimum_branch_spacing_seconds=args.minimum_spacing_seconds,
                offline_reservation_minimum_pet_seconds=(
                    args.offline_reservation_minimum_pet_seconds
                ),
                branch_strategies=JOINT_LOCAL_BRANCH_STRATEGIES,
            )
        if not bool(result.get("eligible_for_joint_counterfactual_audit")):
            raise RuntimeError(f"Local Joint seed {seed} failed scenario audit.")
        scenario_dirs.append(scenario_dir)
        print(
            f"Local Joint seed {seed}: points={result['branch_point_count']} "
            f"samples={result['sample_count']}",
            flush=True,
        )

    manifest = aggregate_and_audit_joint_counterfactual_branches(
        scenario_directories=scenario_dirs,
        output_dir=output,
        minimum_effective_trajectory_delta_m=0.5,
        minimum_effective_group_rate=0.5,
    )
    manifest["seed42_source_frozen_from_base_corpus"] = True
    manifest["seed42_new_sumo_access_count"] = 0
    manifest["local_training_strategies"] = list(JOINT_LOCAL_BRANCH_STRATEGIES)
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
