#!/usr/bin/env python3
from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys

import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agents.roadside.v26_replay import (  # noqa: E402
    V26_EXECUTION_DYNAMICS_CONTRACT,
    V26_REPLAY_SCHEMA,
)
from src.agents.roadside.v26_replay_merge import merge_v26_replays  # noqa: E402
from src.baselines.rule_controller import HARD_COUNTER_KEYS  # noqa: E402
from src.baselines.rule_episode_runner import RuleEpisodeRunner  # noqa: E402
from src.control.efss_residual import V26_CONTROL_SEMANTICS  # noqa: E402
from src.control.joint_coordination_controller import (  # noqa: E402
    JointCoordinationController,
)
from src.control.v26_residual_runtime import (  # noqa: E402
    V26ResidualJointIntentProvider,
    V26SafeExplorationBackend,
)
from src.training.supervisor import SupervisorConfig, TrainingSupervisor  # noqa: E402
from src.training.joint_online_curriculum import (  # noqa: E402
    joint_online_route_generation_seed,
    load_joint_online_curriculum,
    validate_joint_development_seed_selection,
)


def npz_sum(path: Path, field: str) -> float:
    with np.load(path, allow_pickle=False) as archive:
        if field not in archive:
            raise ValueError(f"v26 Replay is missing audit field: {field}")
        return float(np.asarray(archive[field]).sum())


def _summary_hard_gate_failures(
    summary: dict[str, object],
    *,
    allow_control_relevant_surrogate_learning_event: bool = False,
) -> tuple[str, ...]:
    failures: list[str] = []
    supervision_failure = summary.get("supervision_failure")
    joint_replay_manifest = summary.get("joint_replay_manifest")
    credit_source_counts = (
        joint_replay_manifest.get("post_episode_safety_credit_source_counts", {})
        if isinstance(joint_replay_manifest, dict)
        else {}
    )
    learnable_safety_failure = bool(
        allow_control_relevant_surrogate_learning_event
        and isinstance(supervision_failure, dict)
        and (
            supervision_failure.get("code")
            == "surrogate_safety_critical_icv_conflict"
            or (
                supervision_failure.get("code") == "sumo_emergency_braking"
                and int(credit_source_counts.get("sumo_emergency_braking", 0)) > 0
            )
        )
    )
    if float(summary.get("completion_rate", 0.0)) < 1.0 - 1.0e-9:
        failures.append("episode_incomplete")
    if (
        summary.get("efficiency_audit_schema")
        != "icv_efficiency_audit_v7_transactional_blockers"
    ):
        failures.append("efficiency_audit_schema_incompatible")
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
    avoidable_starvation_count = int(summary.get("icv_starvation_vehicle_count", -1))
    if avoidable_starvation_count != 0:
        failures.append(f"icv_starvation_vehicle_count={avoidable_starvation_count}")
    if bool(summary.get("training_terminated_early")) and not (
        learnable_safety_failure
    ):
        failures.append("training_terminated_early")
    if supervision_failure is not None and not learnable_safety_failure:
        failures.append("supervision_failure")
    return tuple(failures)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Collect a four-seed v26 curriculum-stage causal Replay."
    )
    parser.add_argument(
        "--base-config",
        type=Path,
        default=ROOT / "configs/curriculum/v26_stage_1_sparse_10_seed7.yaml",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=ROOT / "outputs/joint_online_safe_dreamer_v26/stage_1",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 13, 21, 42])
    parser.add_argument("--validation-seed", type=int, default=42)
    parser.add_argument(
        "--curriculum-contract",
        type=Path,
        default=ROOT / "configs/curriculum/joint_online_safe_dreamer.yaml",
    )
    parser.add_argument("--episodes-per-seed", type=int, default=1)
    parser.add_argument(
        "--icv-penetration",
        type=float,
        default=None,
        help="Override the base config with one fixed exact ICV penetration.",
    )
    parser.add_argument("--exploration-delay-fraction", type=float, default=0.0)
    parser.add_argument(
        "--exploration-speed-reduction-fraction", type=float, default=0.0
    )
    parser.add_argument("--exploration-priority-noise", type=float, default=0.2)
    parser.add_argument(
        "--enable-exploration",
        action="store_true",
        help=(
            "Enable bounded residual exploration even when delay and speed "
            "fractions are zero. This is required for priority-only causal "
            "Replay collection."
        ),
    )
    parser.add_argument("--reuse-valid-existing", action="store_true")
    parser.add_argument(
        "--allow-control-relevant-surrogate-learning-events",
        action="store_true",
        help=(
            "Retain completed, collision-free, causally attributed safety "
            "episodes as negative Replay after safety credit is written back."
        ),
    )
    parser.add_argument("--summary-name", default="stage1_collection_summary.json")
    args = parser.parse_args()

    base = yaml.safe_load(args.base_config.read_text(encoding="utf-8"))
    expected_observation_distance_m = float(
        base["rule_baseline"]["overrides"]["request"]["control_zone_distance"]
    )
    if args.icv_penetration is not None:
        if not 0.0 <= args.icv_penetration <= 1.0:
            raise ValueError("icv-penetration must be in [0, 1].")
        base["icv_penetration"] = float(args.icv_penetration)
    base_run_type = str(base["run_type"])
    stage_id = int(
        base["rule_baseline"]["overrides"]["coordination"]["joint_curriculum_stage_id"]
    )
    penetration = float(base["icv_penetration"])
    output_root = args.output_root.resolve()
    config_root = output_root / "generated_configs"
    config_root.mkdir(parents=True, exist_ok=True)
    replay_paths: list[Path] = []
    episode_rows: list[dict[str, object]] = []
    if args.episodes_per_seed <= 0:
        raise ValueError("episodes-per-seed must be positive.")
    if args.validation_seed not in args.seeds:
        raise ValueError("validation-seed must be included in seeds.")
    train_seeds = tuple(seed for seed in args.seeds if seed != args.validation_seed)
    if not train_seeds:
        raise ValueError("At least one non-validation training seed is required.")
    curriculum = load_joint_online_curriculum(
        args.curriculum_contract, project_root=ROOT
    )
    seed_isolation_audit = validate_joint_development_seed_selection(
        curriculum,
        seeds=args.seeds,
        validation_seed=args.validation_seed,
    )
    route_generation_seeds: list[int] = []
    for seed in args.seeds:
        for repeat in range(args.episodes_per_seed):
            seed_root = (
                output_root / f"seed{seed}"
                if repeat == 0
                else output_root / f"seed{seed}" / f"repeat{repeat:03d}"
            )
            episode_dir = seed_root / "episode"
            config = deepcopy(base)
            config["seed"] = int(seed)
            route_generation_seed = joint_online_route_generation_seed(
                stage_id=stage_id,
                iteration=0,
                repeat=repeat,
                traffic_seed=seed,
            )
            config["route_generation"] = {
                **dict(config.get("route_generation", {})),
                "random_seed": route_generation_seed,
            }
            route_generation_seeds.append(route_generation_seed)
            config["run_type"] = f"{base_run_type}_seed{seed}_repeat{repeat}"
            config["paths"]["route_file"] = str(
                (seed_root / "traffic.rou.xml").relative_to(ROOT)
            )
            config["paths"]["generation_summary"] = str(
                (seed_root / "traffic_generation_summary.json").relative_to(ROOT)
            )
            config["paths"]["output_dir"] = str(episode_dir.relative_to(ROOT))
            config["rule_baseline"]["overrides"]["coordination"][
                "joint_replay_scenario_id"
            ] = (
                f"v26_stage{stage_id}_p{int(round(100 * penetration)):03d}"
                f"_seed{seed}_repeat{repeat}"
            )
            config_path = config_root / f"seed{seed}_repeat{repeat:03d}.yaml"
            config_path.write_text(
                yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
            )
            replay_path = episode_dir / "roadside_v26_replay.npz"
            manifest_path = episode_dir / "roadside_v26_replay_manifest.json"
            summary_path = episode_dir / "episode_summary.json"
            valid_existing = False
            if args.reuse_valid_existing and all(
                path.is_file() for path in (replay_path, manifest_path, summary_path)
            ):
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
                valid_existing = bool(
                    manifest.get("schema_version") == V26_REPLAY_SCHEMA
                    and manifest.get("control_semantics") == V26_CONTROL_SEMANTICS
                    and manifest.get("execution_dynamics_contract")
                    == V26_EXECUTION_DYNAMICS_CONTRACT
                    and float(
                        manifest.get(
                            "observation_control_zone_distance_m", float("nan")
                        )
                    )
                    == expected_observation_distance_m
                    and float(
                        manifest.get("observation_position_scale_m", float("nan"))
                    )
                    == expected_observation_distance_m
                    and int(manifest.get("seed", -1)) == seed
                    and int(manifest.get("action_dimension", -1)) == 96
                    and int(manifest.get("teacher_target_count", -1)) == 0
                    and int(manifest.get("projected_action_target_count", -1)) == 0
                    and not _summary_hard_gate_failures(
                        summary,
                        allow_control_relevant_surrogate_learning_event=(
                            args.allow_control_relevant_surrogate_learning_events
                        ),
                    )
                )
            if not valid_existing:
                supervisor = TrainingSupervisor(
                    seed_root / "supervision",
                    SupervisorConfig(
                        deadlock_speed_threshold=0.1,
                        deadlock_consecutive_steps=120,
                        maximum_icv_wait_seconds=20.0,
                        unnecessary_wait_consecutive_steps=25,
                        authorized_stop_consecutive_steps=25,
                        # Dense mixed traffic is learned from imperfect on-policy
                        # episodes. Predictive SSM events remain in the episode
                        # evidence and the exact-route paired gate, while physical
                        # collisions, emergency braking, deadlock, and every hard
                        # controller counter still reject collection immediately.
                        enforce_absolute_icv_surrogate_gate=stage_id < 3,
                    ),
                )
                controller_factory = JointCoordinationController
                if (
                    args.enable_exploration
                    or args.exploration_delay_fraction > 0.0
                    or args.exploration_speed_reduction_fraction > 0.0
                ):
                    exploration = V26SafeExplorationBackend(
                        seed=seed * 10_000 + repeat,
                        maximum_delay_fraction=args.exploration_delay_fraction,
                        maximum_speed_reduction_fraction=(
                            args.exploration_speed_reduction_fraction
                        ),
                        priority_noise=args.exploration_priority_noise,
                    )
                    provider = V26ResidualJointIntentProvider(exploration)

                    def controller_factory(**kwargs):
                        return JointCoordinationController(
                            **kwargs, joint_intent_provider=provider
                        )

                RuleEpisodeRunner(ROOT).run(
                    config_path,
                    controller_factory=controller_factory,
                    supervisor=supervisor,
                )
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            hard_gate_failures = _summary_hard_gate_failures(
                summary,
                allow_control_relevant_surrogate_learning_event=(
                    args.allow_control_relevant_surrogate_learning_events
                ),
            )
            if hard_gate_failures:
                raise RuntimeError(
                    f"v26 stage {stage_id} seed {seed} repeat {repeat} failed its "
                    f"hard gate: {', '.join(hard_gate_failures)}"
                )
            replay_paths.append(replay_path)
            surrogate_safety = summary.get("surrogate_safety") or {}
            episode_rows.append(
                {
                    "seed": seed,
                    "repeat": repeat,
                    "reused": valid_existing,
                    "transition_count": manifest["transition_count"],
                    "collision_count": summary["collision_count"],
                    "deadlock_count": summary["deadlock_count"],
                    "joint_model_error_count": summary["joint_model_error_count"],
                    "hard_counters_clear": True,
                    "completion_rate": summary.get("completion_rate"),
                    "critical_encounter_count": surrogate_safety.get(
                        "critical_encounter_count"
                    ),
                    "icv_control_relevant_critical_encounter_count": (
                        surrogate_safety.get(
                            "icv_involved_control_relevant_critical_encounter_count"
                        )
                    ),
                    "retained_as_negative_safety_replay": bool(
                        isinstance(summary.get("supervision_failure"), dict)
                        and summary["supervision_failure"].get("code")
                        in {
                            "surrogate_safety_critical_icv_conflict",
                            "sumo_emergency_braking",
                        }
                    ),
                    "post_episode_safety_credit_event_count": int(
                        manifest.get("post_episode_safety_credit_event_count", 0)
                    ),
                    "trajectory_coupling_shift_count": int(
                        manifest.get("trajectory_coupling_shift_count", 0)
                    ),
                    "trajectory_terminal_speed_projection_count": int(
                        manifest.get(
                            "trajectory_terminal_speed_projection_count", 0
                        )
                    ),
                    "trajectory_feasibility_rejection_count": int(
                        manifest.get("trajectory_feasibility_rejection_count", 0)
                    ),
                    "shield_intervention_count": int(
                        npz_sum(replay_path, "shield_intervention_count")
                    ),
                    "active_vehicle_action_count": int(
                        npz_sum(replay_path, "joint_action_mask")
                    ),
                }
            )
    merged = merge_v26_replays(
        replay_paths,
        output_dir=output_root / "dataset",
        train_seeds=train_seeds,
        validation_seed=args.validation_seed,
    )
    result = {
        "control_semantics": V26_CONTROL_SEMANTICS,
        "exploration": {
            "enabled": bool(
                args.enable_exploration
                or args.exploration_delay_fraction > 0.0
                or args.exploration_speed_reduction_fraction > 0.0
            ),
            "maximum_delay_fraction": args.exploration_delay_fraction,
            "maximum_speed_reduction_fraction": (
                args.exploration_speed_reduction_fraction
            ),
            "priority_noise": args.exploration_priority_noise,
        },
        "expected_episode_count": len(args.seeds) * args.episodes_per_seed,
        "completed_episode_count": len(episode_rows),
        "all_hard_gates_passed": len(episode_rows)
        == len(args.seeds) * args.episodes_per_seed,
        "training_seeds": list(train_seeds),
        "validation_seed": args.validation_seed,
        "seed_isolation_audit": seed_isolation_audit,
        "route_generation_audit": {
            "semantics": "distinct_demand_seed_per_stage_split_seed_and_repeat",
            "episode_seed_count": len(route_generation_seeds),
            "distinct_route_generation_seed_count": len(
                set(route_generation_seeds)
            ),
            "all_episode_route_generation_seeds_distinct": (
                len(set(route_generation_seeds)) == len(route_generation_seeds)
            ),
        },
        "control_relevant_surrogate_learning_events_allowed": bool(
            args.allow_control_relevant_surrogate_learning_events
        ),
        "episodes": episode_rows,
        "merged_replay": merged,
    }
    (output_root / args.summary_name).write_text(
        json.dumps(result, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
