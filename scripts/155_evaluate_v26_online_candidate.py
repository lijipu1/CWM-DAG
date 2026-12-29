#!/usr/bin/env python3
from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys

import yaml


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baselines.rule_episode_runner import RuleEpisodeRunner  # noqa: E402
from src.control.joint_coordination_controller import (  # noqa: E402
    JointCoordinationController,
)
from src.control.v26_dreamer_runtime import V26DreamerResidualBackend  # noqa: E402
from src.control.v26_residual_runtime import (  # noqa: E402
    V26ResidualJointIntentProvider,
)
from src.training.supervisor import SupervisorConfig, TrainingSupervisor  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a complete SUMO episode with a v26 imagined Actor candidate."
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--world-model", type=Path, required=True)
    parser.add_argument("--actor", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--reuse-existing-route", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    config = deepcopy(yaml.safe_load(args.config.read_text(encoding="utf-8")))
    config["paths"]["output_dir"] = str((output / "episode").relative_to(ROOT))
    config["rule_baseline"]["overrides"]["coordination"][
        "joint_replay_scenario_id"
    ] = f"{config['run_type']}_imagined_actor_candidate"
    effective_input = output / "candidate_input.yaml"
    effective_input.write_text(
        yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
    )
    backend = V26DreamerResidualBackend(
        world_model_checkpoint=args.world_model.resolve(),
        actor_checkpoint=args.actor.resolve(),
        planning_horizon_seconds=30.0,
        allow_unapproved_development_checkpoint=True,
    )
    provider = V26ResidualJointIntentProvider(backend)

    def controller_factory(**kwargs):
        return JointCoordinationController(
            **kwargs,
            joint_intent_provider=provider,
        )

    supervisor = TrainingSupervisor(
        output / "supervision",
        SupervisorConfig(
            deadlock_speed_threshold=0.1,
            deadlock_consecutive_steps=120,
            maximum_icv_wait_seconds=20.0,
            unnecessary_wait_consecutive_steps=25,
            authorized_stop_consecutive_steps=25,
        ),
    )
    summary = RuleEpisodeRunner(ROOT).run(
        effective_input,
        controller_factory=controller_factory,
        supervisor=supervisor,
        reuse_existing_route=args.reuse_existing_route,
    )
    result = {
        "expected_episode_count": 1,
        "completed_episode_count": 1,
        "collision_count": summary.get("collision_count"),
        "deadlock_count": summary.get("deadlock_count"),
        "completion_rate": summary.get("completion_rate"),
        "joint_model_error_count": summary.get("joint_model_error_count"),
        "joint_no_stop_plan_rate": summary.get("joint_no_stop_plan_rate"),
        "joint_required_stop_plan_rate": summary.get(
            "joint_required_stop_plan_rate"
        ),
        "joint_rejected_vehicle_steps": summary.get(
            "joint_rejected_vehicle_steps"
        ),
        "maximum_icv_request_wait_seconds": summary.get(
            "maximum_icv_request_wait_seconds"
        ),
        "unnecessary_wait_count": summary.get("unnecessary_wait_count"),
        "supervision_failure": summary.get("supervision_failure"),
        "training_terminated_early": summary.get("training_terminated_early"),
        "joint_policy_audit": summary.get("joint_policy_audit"),
        "v26_projection_audit": summary.get("v26_projection_audit"),
        "output_dir": summary.get("output_dir"),
    }
    hard_pass = bool(
        result["completed_episode_count"] == result["expected_episode_count"]
        and int(result["collision_count"] or 0) == 0
        and int(result["deadlock_count"] or 0) == 0
        and int(result["joint_model_error_count"] or 0) == 0
        and int(
            (result.get("joint_policy_audit") or {}).get(
                "backend_error_count", -1
            )
        )
        == 0
        and int(
            ((result.get("joint_policy_audit") or {}).get("backend_audit") or {}).get(
                "actor_call_count", 0
            )
        )
        > 0
        and result["supervision_failure"] is None
        and not bool(result["training_terminated_early"])
    )
    result["hard_gate_passed"] = hard_pass
    (output / "candidate_evaluation.json").write_text(
        json.dumps(result, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
