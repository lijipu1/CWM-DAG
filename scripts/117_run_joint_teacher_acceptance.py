#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.training.joint_teacher_acceptance import (  # noqa: E402
    JointTeacherGateConfig,
    run_joint_teacher_acceptance,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run four-seed acceptance for the joint spatiotemporal teacher."
    )
    parser.add_argument(
        "--base-config",
        type=Path,
        default=ROOT
        / "configs/experiments/joint_coordination_replay_recovery_smoke_low_80_seed42.yaml",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs/joint_coordination_v2/teacher_acceptance_p080",
    )
    parser.add_argument("--minimum-completion-rate", type=float, default=0.95)
    parser.add_argument("--minimum-no-stop-rate", type=float, default=0.20)
    parser.add_argument("--maximum-average-wait", type=float, default=8.0)
    parser.add_argument("--maximum-avoidable-icv-wait", type=float, default=1.0)
    args = parser.parse_args()
    report = run_joint_teacher_acceptance(
        project_root=ROOT,
        base_config_path=args.base_config,
        output_dir=args.output_dir,
        gate=JointTeacherGateConfig(
            minimum_completion_rate=args.minimum_completion_rate,
            minimum_no_stop_plan_rate=args.minimum_no_stop_rate,
            maximum_average_waiting_seconds=args.maximum_average_wait,
            maximum_avoidable_icv_wait_seconds=args.maximum_avoidable_icv_wait,
        ),
    )
    print(
        json.dumps(
            {
                "all_teacher_gates_passed": report["all_teacher_gates_passed"],
                "accepted_episode_count": report["accepted_episode_count"],
                "eligible_for_world_model_training": report[
                    "eligible_for_world_model_training"
                ],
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
