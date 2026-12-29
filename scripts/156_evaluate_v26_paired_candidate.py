#!/usr/bin/env python3
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Callable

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
from src.evaluation.v26_paired_gate import (  # noqa: E402
    projection_intervention_rate,
)
from src.training.supervisor import SupervisorConfig, TrainingSupervisor  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Exact-route paired gate for a v26 imagined Actor candidate."
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--world-model", type=Path, required=True)
    parser.add_argument("--actor", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--maximum-average-delay-regression-seconds", type=float, default=0.02
    )
    parser.add_argument(
        "--maximum-icv-wait-regression-seconds", type=float, default=0.2
    )
    parser.add_argument(
        "--maximum-projection-intervention-rate", type=float, default=0.05
    )
    args = parser.parse_args()
    if min(
        args.maximum_average_delay_regression_seconds,
        args.maximum_icv_wait_regression_seconds,
    ) < 0.0:
        raise ValueError("v26 paired tolerances must be non-negative.")
    if not 0.0 <= args.maximum_projection_intervention_rate <= 1.0:
        raise ValueError("v26 projection intervention threshold must be in [0, 1].")

    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    source = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    route_path = ROOT / source["paths"]["route_file"]
    if not route_path.is_file():
        raise FileNotFoundError(f"Exact-route input is missing: {route_path}")
    route_sha256 = _sha256(route_path)

    baseline_summary = _run(
        source,
        output / "baseline",
        scenario_suffix="zero_residual_baseline",
        controller_factory=JointCoordinationController,
    )
    backend = V26DreamerResidualBackend(
        world_model_checkpoint=args.world_model.resolve(),
        actor_checkpoint=args.actor.resolve(),
        planning_horizon_seconds=30.0,
        allow_unapproved_development_checkpoint=True,
    )
    provider = V26ResidualJointIntentProvider(backend)

    def candidate_factory(**kwargs: Any) -> JointCoordinationController:
        return JointCoordinationController(
            **kwargs, joint_intent_provider=provider
        )

    candidate_summary = _run(
        source,
        output / "candidate",
        scenario_suffix="imagined_actor_candidate",
        controller_factory=candidate_factory,
    )
    if _sha256(route_path) != route_sha256:
        raise RuntimeError("Exact-route input changed during paired evaluation.")

    baseline = _metrics(baseline_summary)
    candidate = _metrics(candidate_summary)
    audit = dict(candidate_summary.get("joint_policy_audit") or {})
    backend_audit = dict(audit.get("backend_audit") or {})
    safety_passed = all(
        int(row[key] or 0) == 0
        for row in (baseline, candidate)
        for key in (
            "collision_count",
            "deadlock_count",
            "joint_model_error_count",
        )
    ) and all(
        float(row["completion_rate"] or 0.0) >= 1.0 - 1.0e-9
        for row in (baseline, candidate)
    )
    runtime_passed = bool(
        int(audit.get("backend_error_count", -1)) == 0
        and int(backend_audit.get("actor_call_count", 0)) > 0
        and candidate_summary.get("supervision_failure") is None
        and not bool(candidate_summary.get("training_terminated_early"))
    )
    average_delay_delta = (
        float(candidate["average_delay"]) - float(baseline["average_delay"])
    )
    maximum_icv_wait_delta = (
        float(candidate["maximum_icv_request_wait_seconds"])
        - float(baseline["maximum_icv_request_wait_seconds"])
    )
    efficiency_passed = bool(
        average_delay_delta
        <= args.maximum_average_delay_regression_seconds + 1.0e-9
        and maximum_icv_wait_delta
        <= args.maximum_icv_wait_regression_seconds + 1.0e-9
        and int(candidate["unnecessary_wait_count"] or 0) == 0
    )
    projection_passed = bool(
        float(baseline["projection_intervention_rate"])
        <= args.maximum_projection_intervention_rate + 1.0e-12
        and float(candidate["projection_intervention_rate"])
        <= args.maximum_projection_intervention_rate + 1.0e-12
    )
    result = {
        "schema_version": "v26_exact_route_paired_gate_v2_projection_rate",
        "route_path": str(route_path.resolve()),
        "route_sha256": route_sha256,
        "expected_episode_count": 2,
        "completed_episode_count": 2,
        "baseline": baseline,
        "candidate": candidate,
        "average_delay_delta_seconds": average_delay_delta,
        "maximum_icv_request_wait_delta_seconds": maximum_icv_wait_delta,
        "maximum_average_delay_regression_seconds": (
            args.maximum_average_delay_regression_seconds
        ),
        "maximum_icv_wait_regression_seconds": (
            args.maximum_icv_wait_regression_seconds
        ),
        "maximum_projection_intervention_rate": (
            args.maximum_projection_intervention_rate
        ),
        "safety_gate_passed": safety_passed,
        "runtime_gate_passed": runtime_passed,
        "efficiency_gate_passed": efficiency_passed,
        "projection_gate_passed": projection_passed,
        "paired_gate_passed": bool(
            safety_passed
            and runtime_passed
            and efficiency_passed
            and projection_passed
        ),
        "joint_policy_audit": audit,
    }
    (output / "paired_evaluation.json").write_text(
        json.dumps(result, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(result, indent=2, sort_keys=True))


def _run(
    source: dict[str, Any],
    output: Path,
    *,
    scenario_suffix: str,
    controller_factory: Callable[..., JointCoordinationController],
) -> dict[str, Any]:
    output.mkdir(parents=True, exist_ok=True)
    config = deepcopy(source)
    config["paths"]["output_dir"] = str(
        (output / "episode").relative_to(ROOT)
    )
    coordination = config["rule_baseline"]["overrides"]["coordination"]
    coordination["joint_replay_scenario_id"] = (
        f"{config['run_type']}_{scenario_suffix}"
    )
    config_path = output / "input.yaml"
    config_path.write_text(
        yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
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
    return RuleEpisodeRunner(ROOT).run(
        config_path,
        controller_factory=controller_factory,
        supervisor=supervisor,
        reuse_existing_route=True,
    )


def _metrics(summary: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "average_delay",
        "average_waiting_time",
        "completion_rate",
        "throughput",
        "collision_count",
        "deadlock_count",
        "joint_model_error_count",
        "maximum_icv_request_wait_seconds",
        "unnecessary_wait_count",
        "joint_no_stop_plan_rate",
        "joint_required_stop_plan_rate",
        "joint_planned_vehicle_steps",
        "joint_projection_hold_vehicle_steps",
    )
    metrics = {key: summary.get(key) for key in keys}
    metrics["projection_intervention_rate"] = projection_intervention_rate(
        summary
    )
    return metrics


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    main()
