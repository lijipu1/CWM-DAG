#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baselines.rule_episode_runner import RuleEpisodeRunner  # noqa: E402
from src.control.joint_coordination_controller import (  # noqa: E402
    JointCoordinationController,
)
from src.training.supervisor import (  # noqa: E402
    SupervisorConfig,
    TrainingSupervisor,
)


def main() -> None:
    args = parse_args()
    supervisor = TrainingSupervisor(
        args.supervision_output.resolve(),
        SupervisorConfig(
            deadlock_speed_threshold=0.1,
            deadlock_consecutive_steps=120,
            maximum_icv_wait_seconds=30.0,
            unnecessary_wait_consecutive_steps=25,
            authorized_stop_consecutive_steps=25,
        ),
    )
    summary = RuleEpisodeRunner(ROOT).run(
        args.config,
        controller_factory=JointCoordinationController,
        supervisor=supervisor,
        reuse_existing_route=args.reuse_existing_route,
    )
    result = {
        "controller_architecture": summary.get("controller_architecture"),
        "generated_vehicle_count": summary.get("generated_vehicle_count"),
        "actual_icv_penetration": summary.get("actual_icv_penetration"),
        "arrived_vehicle_count": summary.get("arrived_vehicle_count"),
        "collision_count": summary.get("collision_count"),
        "deadlock_count": summary.get("deadlock_count"),
        "training_terminated_early": summary.get("training_terminated_early"),
        "supervision_failure": summary.get("supervision_failure"),
        "joint_plan_count": summary.get("joint_plan_count"),
        "joint_no_stop_plan_rate": summary.get("joint_no_stop_plan_rate"),
        "joint_required_stop_plan_rate": summary.get(
            "joint_required_stop_plan_rate"
        ),
        "joint_rejected_vehicle_steps": summary.get(
            "joint_rejected_vehicle_steps"
        ),
        "joint_model_error_count": summary.get("joint_model_error_count"),
        "mean_waiting_time": summary.get("mean_waiting_time"),
        "output_dir": summary.get("output_dir"),
    }
    print(json.dumps(result, indent=2, sort_keys=True))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the multi-ICV joint spatiotemporal coordinator."
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--supervision-output", type=Path, required=True)
    parser.add_argument("--reuse-existing-route", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    main()
