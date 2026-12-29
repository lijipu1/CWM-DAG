#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.training.joint_counterfactual_policy_dataset import (  # noqa: E402
    JointCounterfactualPolicyDatasetConfig,
    build_joint_counterfactual_policy_dataset,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Build state-action utility labels from audited same-state SUMO "
            "joint coordination branches."
        )
    )
    parser.add_argument("--branch-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--validation-group-fraction", type=float, default=0.20)
    parser.add_argument("--validation-seeds", nargs="*", type=int, default=())
    parser.add_argument("--blind-test-seeds", nargs="*", type=int, default=())
    args = parser.parse_args()
    manifest = build_joint_counterfactual_policy_dataset(
        branch_dir=args.branch_dir,
        output_dir=args.output_dir,
        config=JointCounterfactualPolicyDatasetConfig(
            validation_group_fraction=args.validation_group_fraction,
            validation_seeds=tuple(args.validation_seeds),
            blind_test_seeds=tuple(args.blind_test_seeds),
        ),
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
