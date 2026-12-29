#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.training.joint_risk_v2_evidence import (  # noqa: E402
    audit_joint_risk_v2_evidence,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit frozen risk-v2 causal evidence before design-seed access."
    )
    parser.add_argument("--counterfactual-branch-dir", type=Path, required=True)
    parser.add_argument(
        "--protocol",
        type=Path,
        default=ROOT
        / "configs/experiments/joint_long_horizon_risk_v2_data_protocol.json",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = audit_joint_risk_v2_evidence(
        counterfactual_branch_dir=args.counterfactual_branch_dir,
        protocol_path=args.protocol,
        output_path=args.output,
    )
    print(
        json.dumps(
            {
                key: report[key]
                for key in (
                    "approved_for_design_seed_generation",
                    "approved_for_binary_risk_head_training",
                    "approved_for_trajectory_pet_training",
                    "effective_group_count",
                    "unique_target_pair_count",
                    "label_varying_group_count",
                    "causal_positive_sample_count",
                    "causal_negative_sample_count",
                    "absolute_adverse_sample_count",
                    "background_adverse_sample_count",
                    "failed_checks",
                )
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
