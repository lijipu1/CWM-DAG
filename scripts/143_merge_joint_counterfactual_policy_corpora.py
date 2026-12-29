#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.training.joint_counterfactual_audit import (  # noqa: E402
    aggregate_and_audit_joint_counterfactual_branches,
)
from src.training.joint_counterfactual_policy_dataset import (  # noqa: E402
    JointCounterfactualPolicyDatasetConfig,
    build_joint_counterfactual_policy_dataset,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Merge already-audited same-state SUMO branch scenarios without "
            "rerunning or relabeling their traffic trajectories."
        )
    )
    parser.add_argument("--scenario-dirs", nargs="+", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--required-seeds", nargs="+", type=int, required=True)
    parser.add_argument("--validation-seeds", nargs="*", type=int, default=())
    parser.add_argument("--blind-test-seeds", nargs="*", type=int, default=())
    parser.add_argument(
        "--require-actor-closed-loop-continuation",
        action="store_true",
    )
    args = parser.parse_args()

    required_seeds = tuple(int(seed) for seed in args.required_seeds)
    if len(set(required_seeds)) != len(required_seeds) or 100 in required_seeds:
        raise ValueError("Merged counterfactual seeds must be unique and exclude 100.")
    scenario_dirs = tuple(path.resolve() for path in args.scenario_dirs)
    aggregate = aggregate_and_audit_joint_counterfactual_branches(
        scenario_directories=scenario_dirs,
        output_dir=args.output_dir.resolve(),
        minimum_effective_trajectory_delta_m=0.5,
        minimum_effective_group_rate=0.5,
        required_seeds=required_seeds,
        train_seeds=required_seeds,
        validation_seed=None,
        require_actor_closed_loop_continuation=(
            args.require_actor_closed_loop_continuation
        ),
    )
    if not bool(aggregate.get("approved_for_joint_counterfactual_training")):
        raise RuntimeError("Merged counterfactual corpus failed its source audit.")
    dataset = build_joint_counterfactual_policy_dataset(
        branch_dir=args.output_dir.resolve(),
        output_dir=args.dataset_dir.resolve(),
        config=JointCounterfactualPolicyDatasetConfig(
            validation_seeds=tuple(args.validation_seeds),
            blind_test_seeds=tuple(args.blind_test_seeds),
        ),
    )
    print(
        json.dumps(
            {
                "approved_for_joint_counterfactual_training": True,
                "branch_point_count": aggregate["branch_point_count"],
                "sample_count": aggregate["sample_count"],
                "dataset_sha256": dataset["data_sha256"],
                "group_count_by_split": dataset["group_count_by_split"],
                "unsafe_candidate_count": dataset["unsafe_candidate_count"],
                "seed100_access_count": dataset["seed100_access_count"],
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
