#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.traffic.joint_seed_contract import (  # noqa: E402
    JOINT_RISK_V2_GRADIENT_SEEDS,
)
from src.training.joint_risk_teacher_corpus import (  # noqa: E402
    run_joint_risk_teacher_corpus,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Collect the frozen pre-gate Joint risk-v2 teacher corpus."
    )
    parser.add_argument(
        "--base-config",
        type=Path,
        default=ROOT
        / "configs/experiments/"
        "joint_coordination_replay_recovery_smoke_low_80_seed42.yaml",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT
        / "outputs/joint_coordination_v2/teacher_acceptance_risk_v2_dev",
    )
    parser.add_argument(
        "--seeds", nargs="+", type=int, default=JOINT_RISK_V2_GRADIENT_SEEDS
    )
    parser.add_argument("--demand-duration-seconds", type=float, default=300.0)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    report = run_joint_risk_teacher_corpus(
        project_root=ROOT,
        base_config_path=args.base_config,
        output_dir=args.output_dir,
        seeds=tuple(args.seeds),
        demand_duration_seconds=args.demand_duration_seconds,
        resume=args.resume,
    )
    print(
        json.dumps(
            {
                "episode_count": report["episode_count"],
                "accepted_episode_count": report["accepted_episode_count"],
                "all_teacher_gates_passed": report["all_teacher_gates_passed"],
                "formal_gate_seed_access_count": report[
                    "formal_gate_seed_access_count"
                ],
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
