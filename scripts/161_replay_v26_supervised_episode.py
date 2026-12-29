#!/usr/bin/env python3
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys

import yaml


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baselines.rule_controller import HARD_COUNTER_KEYS  # noqa: E402
from src.baselines.rule_episode_runner import RuleEpisodeRunner  # noqa: E402
from src.control.joint_coordination_controller import (  # noqa: E402
    JointCoordinationController,
)
from src.control.efss_residual import V26_CONTROL_SEMANTICS  # noqa: E402
from src.control.v26_residual_runtime import (  # noqa: E402
    V26ResidualJointIntentProvider,
    V26SafeExplorationBackend,
)
from src.training.supervisor import SupervisorConfig, TrainingSupervisor  # noqa: E402


class NoPrepareNativeHandoffController(JointCoordinationController):
    """Diagnostic ablation that retains the pre-v30 execution handshake."""

    def _joint_prepare_yield_native_arbitration_allowed(
        self, **_: object
    ) -> bool:
        return False


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _hard_gate_failures(summary: dict[str, object]) -> list[str]:
    failures: list[str] = []
    if float(summary.get("completion_rate", 0.0)) < 1.0 - 1.0e-9:
        failures.append("episode_incomplete")
    hard_counters = summary.get("hard_counters")
    if not isinstance(hard_counters, dict):
        failures.append("hard_counters_missing")
    else:
        missing = sorted(set(HARD_COUNTER_KEYS) - set(hard_counters))
        failures.extend(f"hard_counter_missing:{key}" for key in missing)
        failures.extend(
            f"hard_counter_nonzero:{key}={int(value)}"
            for key, value in sorted(hard_counters.items())
            if int(value) != 0
        )
    for key in ("collision_count", "deadlock_count", "joint_model_error_count"):
        if int(summary.get(key, -1)) != 0:
            failures.append(f"{key}={int(summary.get(key, -1))}")
    if int(summary.get("icv_starvation_vehicle_count", -1)) != 0:
        failures.append(
            "icv_starvation_vehicle_count="
            f"{int(summary.get('icv_starvation_vehicle_count', -1))}"
        )
    if bool(summary.get("training_terminated_early")):
        failures.append("training_terminated_early")
    if summary.get("supervision_failure") is not None:
        failures.append("supervision_failure")
    surrogate = summary.get("surrogate_safety")
    if not isinstance(surrogate, dict):
        failures.append("surrogate_safety_missing")
    elif int(
        surrogate.get(
            "icv_involved_control_relevant_critical_encounter_count", -1
        )
    ) != 0:
        failures.append("control_relevant_critical_icv_conflict")
    return failures


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Replay one existing exact SUMO route through the formal libsumo, "
            "Supervisor, SSM, and Replay evidence path."
        )
    )
    parser.add_argument("--source-config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--disable-prepare-native-handoff",
        action="store_true",
        help="Run the exact route with the pre-v30 response handshake.",
    )
    parser.add_argument("--exploration-seed", type=int, default=None)
    parser.add_argument("--exploration-delay-fraction", type=float, default=0.0)
    parser.add_argument(
        "--exploration-speed-reduction-fraction", type=float, default=0.0
    )
    parser.add_argument("--exploration-priority-noise", type=float, default=0.2)
    parser.add_argument(
        "--use-current-control-semantics",
        action="store_true",
        help="Replace an older source config's semantic tag for migration diagnostics.",
    )
    args = parser.parse_args()

    source_config_path = args.source_config.resolve()
    source = yaml.safe_load(source_config_path.read_text(encoding="utf-8"))
    route_path = (ROOT / source["paths"]["route_file"]).resolve()
    generation_summary_path = (
        ROOT / source["paths"]["generation_summary"]
    ).resolve()
    if not route_path.is_file() or not generation_summary_path.is_file():
        raise FileNotFoundError("The exact source route evidence is incomplete.")

    output_root = args.output_root.resolve()
    episode_dir = output_root / "episode"
    supervision_dir = output_root / "supervision"
    config = deepcopy(source)
    if args.use_current_control_semantics:
        config["rule_baseline"]["overrides"]["coordination"][
            "joint_control_semantics"
        ] = V26_CONTROL_SEMANTICS
    config["run_type"] = f"{source['run_type']}_formal_supervised_replay"
    config["paths"]["route_file"] = str(route_path)
    config["paths"]["generation_summary"] = str(generation_summary_path)
    config["paths"]["output_dir"] = str(episode_dir)
    config_path = output_root / "replay_config.yaml"
    output_root.mkdir(parents=True, exist_ok=True)
    config_path.write_text(
        yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
    )

    supervisor = TrainingSupervisor(
        supervision_dir,
        SupervisorConfig(
            deadlock_speed_threshold=0.1,
            deadlock_consecutive_steps=120,
            maximum_icv_wait_seconds=20.0,
            unnecessary_wait_consecutive_steps=25,
            authorized_stop_consecutive_steps=25,
            enforce_absolute_icv_surrogate_gate=True,
        ),
    )
    controller_type = (
        NoPrepareNativeHandoffController
        if args.disable_prepare_native_handoff
        else JointCoordinationController
    )
    controller_factory = controller_type
    if args.exploration_seed is not None:
        exploration = V26SafeExplorationBackend(
            seed=args.exploration_seed,
            maximum_delay_fraction=args.exploration_delay_fraction,
            maximum_speed_reduction_fraction=(
                args.exploration_speed_reduction_fraction
            ),
            priority_noise=args.exploration_priority_noise,
        )
        provider = V26ResidualJointIntentProvider(exploration)

        def controller_factory(**kwargs: object) -> JointCoordinationController:
            return controller_type(**kwargs, joint_intent_provider=provider)

    RuleEpisodeRunner(ROOT).run(
        config_path,
        controller_factory=controller_factory,
        supervisor=supervisor,
        reuse_existing_route=True,
    )

    summary_path = episode_dir / "episode_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    surrogate = summary.get("surrogate_safety") or {}
    result = {
        "source_config": str(source_config_path),
        "prepare_native_handoff_enabled": not args.disable_prepare_native_handoff,
        "exploration_seed": args.exploration_seed,
        "route_file": str(route_path),
        "route_sha256": _sha256(route_path),
        "completion_rate": summary.get("completion_rate"),
        "collision_count": summary.get("collision_count"),
        "deadlock_count": summary.get("deadlock_count"),
        "joint_model_error_count": summary.get("joint_model_error_count"),
        "icv_starvation_vehicle_count": summary.get(
            "icv_starvation_vehicle_count"
        ),
        "training_terminated_early": summary.get("training_terminated_early"),
        "supervision_failure": summary.get("supervision_failure"),
        "critical_encounter_count": surrogate.get("critical_encounter_count"),
        "icv_control_relevant_critical_encounter_count": surrogate.get(
            "icv_involved_control_relevant_critical_encounter_count"
        ),
        "hard_counters": summary.get("hard_counters"),
    }
    result["hard_gate_failures"] = _hard_gate_failures(summary)
    result["all_hard_gates_passed"] = not result["hard_gate_failures"]
    result_path = output_root / "supervised_replay_result.json"
    result_path.write_text(
        json.dumps(result, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    if result["hard_gate_failures"]:
        raise RuntimeError(
            "Formal supervised replay failed: "
            + ", ".join(result["hard_gate_failures"])
        )


if __name__ == "__main__":
    main()
