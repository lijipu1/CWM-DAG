#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agents.roadside.latent_export import (  # noqa: E402
    export_roadside_posterior_latents,
)
from src.baselines.joint_counterfactual_branch_runner import (  # noqa: E402
    JOINT_ACTOR_GRAPH_BRANCH_STRATEGIES,
    JOINT_ACTOR_ONPOLICY_BRANCH_STRATEGIES,
    JOINT_BOUNDARY_BRANCH_STRATEGIES,
    run_joint_counterfactual_branches,
)
from src.training.joint_counterfactual_audit import (  # noqa: E402
    aggregate_and_audit_joint_counterfactual_branches,
)
from src.training.joint_counterfactual_policy_dataset import (  # noqa: E402
    JointCounterfactualPolicyDatasetConfig,
    build_joint_counterfactual_policy_dataset,
)


DEFAULT_SEEDS = (7, 13, 17, 29, 37, 53, 61)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Generate causally aligned SUMO counterfactual policy labels from "
            "the exact same parent rollout used for each branch state."
        )
    )
    parser.add_argument(
        "--teacher-acceptance-dir",
        type=Path,
        default=(
            ROOT / "outputs/joint_coordination_v2/"
            "teacher_acceptance_risk_v2_dev_fix50_staged_restart_metric_all7"
        ),
    )
    parser.add_argument(
        "--world-model-dir",
        type=Path,
        default=(
            ROOT / "outputs/joint_coordination_v2/models/"
            "world_model_joint_risk_v2_gradient_fix50_approved"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=(
            ROOT / "outputs/joint_coordination_v2/"
            "counterfactual_policy_risk_v2_gradient_fix50_all7_v2"
        ),
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=(
            ROOT / "outputs/joint_coordination_v2/datasets/"
            "joint_counterfactual_policy_risk_v2_gradient_fix50_all7_v2"
        ),
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--maximum-branch-points", type=int, default=20)
    parser.add_argument("--trajectory-horizon-steps", type=int, default=50)
    parser.add_argument("--safety-outcome-horizon-steps", type=int, default=100)
    parser.add_argument("--minimum-branch-spacing-seconds", type=float, default=0.0)
    parser.add_argument(
        "--accepted-target-pair-cooldown-seconds", type=float, default=15.0
    )
    parser.add_argument(
        "--failed-target-pair-cooldown-seconds", type=float, default=1.0
    )
    parser.add_argument("--maximum-preflight-target-pairs", type=int, default=12)
    parser.add_argument(
        "--branch-trigger",
        choices=("periodic", "new_request"),
        default="periodic",
    )
    parser.add_argument("--validation-seeds", nargs="*", type=int, default=())
    parser.add_argument("--blind-test-seeds", nargs="*", type=int, default=())
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--actor-on-distribution",
        action="store_true",
        help=(
            "Generate branches around the synchronized Dreamer Actor proposal "
            "while the accepted teacher remains the parent execution policy."
        ),
    )
    parser.add_argument(
        "--graph-schedule-candidates",
        action="store_true",
        help=(
            "Branch actor_base against multi-ICV conflict-graph schedules, "
            "then resume the forked Actor after a short commitment."
        ),
    )
    parser.add_argument("--graph-schedule-maximum-vehicles", type=int, default=12)
    parser.add_argument("--graph-commitment-seconds", type=float, default=2.0)
    parser.add_argument(
        "--actor-dir",
        type=Path,
        default=(
            ROOT / "outputs/joint_coordination_v2/models/"
            "joint_actor_counterfactual_priority_arrival_v9/best_checkpoint"
        ),
    )
    args = parser.parse_args()

    if args.graph_schedule_candidates and not args.actor_on_distribution:
        raise ValueError("Graph schedules require --actor-on-distribution.")

    teacher = args.teacher_acceptance_dir.resolve()
    world_model = args.world_model_dir.resolve()
    output = args.output_dir.resolve()
    dataset_dir = args.dataset_dir.resolve()
    seeds = tuple(int(seed) for seed in args.seeds)
    if len(set(seeds)) != len(seeds) or 100 in seeds:
        raise ValueError("Counterfactual policy seeds must be unique and exclude 100.")
    acceptance = _read_json(teacher / "acceptance.json")
    if not bool(acceptance.get("all_teacher_gates_passed")):
        raise RuntimeError(
            "Policy counterfactual generation requires an accepted teacher."
        )
    world_manifest = _read_json(world_model / "manifest.json")
    if not bool(world_manifest.get("approved_for_downstream")):
        raise RuntimeError(
            "Policy counterfactual generation requires an approved RSSM."
        )

    scenario_dirs: list[Path] = []
    for seed in seeds:
        scenario_dir = output / "scenarios" / f"seed_{seed}"
        scenario_dirs.append(scenario_dir)
        scenario_manifest_path = scenario_dir / "manifest.json"
        if args.resume and scenario_manifest_path.is_file():
            scenario_manifest = _read_json(scenario_manifest_path)
        else:
            source_replay_manifest = _read_json(
                teacher / f"seed_{seed}/sumo/roadside_joint_replay_manifest.json"
            )
            scenario_manifest = run_joint_counterfactual_branches(
                project_root=ROOT,
                config_path=teacher / f"seed_{seed}/joint_teacher_config.yaml",
                output_dir=scenario_dir,
                source_scenario_id=str(source_replay_manifest["scenario_id"]),
                horizon_steps=args.trajectory_horizon_steps,
                trajectory_stride_steps=2,
                safety_outcome_horizon_steps=args.safety_outcome_horizon_steps,
                maximum_branch_points=args.maximum_branch_points,
                minimum_branch_spacing_seconds=args.minimum_branch_spacing_seconds,
                branch_strategies=(
                    JOINT_ACTOR_GRAPH_BRANCH_STRATEGIES
                    if args.graph_schedule_candidates
                    else JOINT_ACTOR_ONPOLICY_BRANCH_STRATEGIES
                    if args.actor_on_distribution
                    else JOINT_BOUNDARY_BRANCH_STRATEGIES
                ),
                offline_reservation_minimum_pet_seconds=(
                    None if args.graph_schedule_candidates else 1.5
                ),
                require_target_pair_within_trajectory_horizon=(
                    not args.graph_schedule_candidates
                ),
                minimum_target_pair_pet_delta_seconds=0.05,
                failed_target_pair_cooldown_seconds=(
                    args.failed_target_pair_cooldown_seconds
                ),
                accepted_target_pair_cooldown_seconds=(
                    args.accepted_target_pair_cooldown_seconds
                ),
                maximum_preflight_target_pairs=args.maximum_preflight_target_pairs,
                teacher_trajectory_path=(
                    None
                    if args.graph_schedule_candidates
                    else teacher / f"seed_{seed}/sumo/vehicle_trajectory.csv"
                ),
                allowed_seeds=seeds,
                world_model_checkpoint=(
                    world_model if args.actor_on_distribution else None
                ),
                actor_checkpoint=(
                    args.actor_dir.resolve() if args.actor_on_distribution else None
                ),
                branch_trigger=args.branch_trigger,
                graph_schedule_maximum_vehicles=(
                    args.graph_schedule_maximum_vehicles
                ),
                graph_commitment_seconds=args.graph_commitment_seconds,
                minimum_accepted_group_trajectory_delta_m=(
                    0.5 if args.graph_schedule_candidates else None
                ),
            )
        if not bool(scenario_manifest.get("eligible_for_joint_counterfactual_audit")):
            raise RuntimeError(f"Counterfactual policy seed {seed} failed local audit.")
        parent = dict(scenario_manifest.get("parent_replay_manifest", {}))
        replay_path = Path(str(parent.get("replay_path", "")))
        replay_manifest_path = scenario_dir / "parent_replay/manifest.json"
        if not replay_path.is_file() or not replay_manifest_path.is_file():
            raise FileNotFoundError(
                f"Counterfactual policy seed {seed} has no same-run parent replay."
            )
        latent_dir = scenario_dir / "parent_latents"
        latent_manifest_path = latent_dir / "manifest.json"
        reusable_latent = False
        if args.resume and latent_manifest_path.is_file():
            existing_latent = _read_json(latent_manifest_path)
            reusable_latent = bool(
                not args.actor_on_distribution
                or existing_latent.get("runtime_equivalent_streaming_posterior", False)
            )
        if not reusable_latent:
            export_roadside_posterior_latents(
                replay_path=replay_path,
                replay_manifest_path=replay_manifest_path,
                checkpoint_dir=world_model,
                output_dir=latent_dir,
                allow_compatible_replay_transfer=True,
                runtime_equivalent=args.actor_on_distribution,
            )
        latent_manifest = _read_json(latent_manifest_path)
        if (
            int(latent_manifest.get("gradient_update_count", -1)) != 0
            or int(latent_manifest.get("sumo_access_count", -1)) != 0
            or int(latent_manifest.get("seed100_access_count", -1)) != 0
        ):
            raise RuntimeError(
                f"Counterfactual policy seed {seed} latent contract failed."
            )
        print(
            f"policy counterfactual seed={seed} "
            f"groups={scenario_manifest['branch_point_count']} "
            f"samples={scenario_manifest['sample_count']} "
            f"parent_rows={parent['transition_count']}",
            flush=True,
        )

    aggregate = aggregate_and_audit_joint_counterfactual_branches(
        scenario_directories=scenario_dirs,
        output_dir=output,
        minimum_effective_trajectory_delta_m=0.5,
        minimum_effective_group_rate=0.5,
        required_seeds=seeds,
        train_seeds=seeds,
        validation_seed=None,
        require_actor_closed_loop_continuation=args.actor_on_distribution,
        required_branch_trigger=args.branch_trigger,
    )
    if not bool(aggregate.get("approved_for_joint_counterfactual_training")):
        raise RuntimeError("Aggregated counterfactual policy corpus failed audit.")
    dataset = build_joint_counterfactual_policy_dataset(
        branch_dir=output,
        output_dir=dataset_dir,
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
                "dataset_manifest": str(dataset_dir / "manifest.json"),
                "dataset_sha256": dataset["data_sha256"],
                "group_count_by_split": dataset["group_count_by_split"],
                "unsafe_candidate_count": dataset["unsafe_candidate_count"],
                "seed100_access_count": dataset["seed100_access_count"],
            },
            indent=2,
            sort_keys=True,
        )
    )


def _read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
