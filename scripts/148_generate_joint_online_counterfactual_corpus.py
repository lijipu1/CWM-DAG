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
    JOINT_ACTOR_TIMING_BRANCH_STRATEGIES,
    run_joint_counterfactual_branches,
)
from src.training.joint_counterfactual_audit import (  # noqa: E402
    aggregate_and_audit_joint_counterfactual_branches,
)
from src.training.joint_counterfactual_policy_dataset import (  # noqa: E402
    JointCounterfactualPolicyDatasetConfig,
    build_joint_counterfactual_policy_dataset,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Generate teacher-free, same-state SUMO action-advantage data around "
            "the current online Dreamer policy."
        )
    )
    parser.add_argument(
        "--online-output-dir",
        type=Path,
        default=ROOT / "outputs/joint_online_safe_dreamer_v3",
    )
    parser.add_argument("--source-iteration", type=int, default=28)
    parser.add_argument("--seeds", nargs="+", type=int, default=(7, 13, 21))
    parser.add_argument("--blind-test-seeds", nargs="*", type=int, default=(21,))
    parser.add_argument("--maximum-branch-points", type=int, default=12)
    parser.add_argument("--trajectory-horizon-steps", type=int, default=20)
    parser.add_argument("--safety-outcome-horizon-steps", type=int, default=50)
    parser.add_argument("--commitment-seconds", type=float, default=2.0)
    parser.add_argument(
        "--branch-trigger",
        choices=("periodic", "new_request"),
        default="periodic",
    )
    parser.add_argument(
        "--branch-family",
        choices=("timing", "graph"),
        default="timing",
        help=(
            "Explore per-vehicle arrival timing or multi-ICV conflict-graph "
            "schedules around the current Actor."
        ),
    )
    parser.add_argument(
        "--minimum-branch-spacing-seconds", type=float, default=1.0
    )
    parser.add_argument("--minimum-effective-delta-m", type=float, default=0.2)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=(
            ROOT
            / "outputs/joint_online_safe_dreamer_v3/stage_2/"
            "counterfactual_improvement/generation_0001/branches"
        ),
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=(
            ROOT
            / "outputs/joint_online_safe_dreamer_v3/stage_2/"
            "counterfactual_improvement/generation_0001/dataset"
        ),
    )
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    online_output = args.online_output_dir.resolve()
    state = _read_json(online_output / "curriculum_state.json")
    stage_id = int(state["current_stage_id"])
    seeds = tuple(int(seed) for seed in args.seeds)
    blind_test_seeds = tuple(int(seed) for seed in args.blind_test_seeds)
    if (
        not seeds
        or len(set(seeds)) != len(seeds)
        or 100 in seeds
        or not set(blind_test_seeds).issubset(seeds)
    ):
        raise ValueError("Online counterfactual seed contract is invalid.")
    world_model = Path(str(state["best_world_model_checkpoint"])).resolve()
    actor = Path(str(state["best_actor_checkpoint"])).resolve()
    if not (world_model / "checkpoint.pkl").is_file() or not (
        actor / "checkpoint.pkl"
    ).is_file():
        raise FileNotFoundError("The curriculum incumbent checkpoints are missing.")

    output = args.output_dir.resolve()
    dataset_dir = args.dataset_dir.resolve()
    branch_strategies = (
        JOINT_ACTOR_GRAPH_BRANCH_STRATEGIES
        if args.branch_family == "graph"
        else JOINT_ACTOR_TIMING_BRANCH_STRATEGIES
    )
    collection = (
        online_output
        / f"stage_{stage_id}"
        / "collection"
        / f"iteration_{args.source_iteration:04d}"
    )
    scenario_dirs: list[Path] = []
    for seed in seeds:
        source_dir = collection / f"train_seed_{seed}_repeat_00"
        config_path = source_dir / "config.yaml"
        source_manifest_path = source_dir / "sumo/roadside_joint_replay_manifest.json"
        if not config_path.is_file() or not source_manifest_path.is_file():
            raise FileNotFoundError(
                f"Missing online collection source for seed {seed}: {source_dir}"
            )
        source_manifest = _read_json(source_manifest_path)
        scenario_dir = output / "scenarios" / f"seed_{seed}"
        scenario_dirs.append(scenario_dir)
        scenario_manifest_path = scenario_dir / "manifest.json"
        if args.resume and scenario_manifest_path.is_file():
            scenario_manifest = _read_json(scenario_manifest_path)
        else:
            scenario_manifest = run_joint_counterfactual_branches(
                project_root=ROOT,
                config_path=config_path,
                output_dir=scenario_dir,
                source_scenario_id=(
                    f"{source_manifest['scenario_id']}_actor_counterfactual_g1"
                ),
                horizon_steps=args.trajectory_horizon_steps,
                trajectory_stride_steps=1,
                safety_outcome_horizon_steps=args.safety_outcome_horizon_steps,
                maximum_branch_points=args.maximum_branch_points,
                minimum_branch_spacing_seconds=(
                    args.minimum_branch_spacing_seconds
                ),
                branch_strategies=branch_strategies,
                offline_reservation_minimum_pet_seconds=None,
                require_target_pair_within_trajectory_horizon=False,
                teacher_trajectory_path=None,
                allowed_seeds=seeds,
                world_model_checkpoint=world_model,
                actor_checkpoint=actor,
                actor_parent_execution=True,
                branch_trigger=args.branch_trigger,
                graph_commitment_seconds=args.commitment_seconds,
                minimum_accepted_group_trajectory_delta_m=(
                    args.minimum_effective_delta_m
                ),
            )
        _validate_teacher_free_scenario(scenario_manifest, seed=seed)
        parent = dict(scenario_manifest["parent_replay_manifest"])
        replay_path = Path(str(parent["replay_path"])).resolve()
        replay_manifest_path = scenario_dir / "parent_replay/manifest.json"
        latent_dir = scenario_dir / "parent_latents"
        latent_manifest_path = latent_dir / "manifest.json"
        if not (args.resume and latent_manifest_path.is_file()):
            export_roadside_posterior_latents(
                replay_path=replay_path,
                replay_manifest_path=replay_manifest_path,
                checkpoint_dir=world_model,
                output_dir=latent_dir,
                allow_compatible_replay_transfer=True,
                allow_unapproved_development_checkpoint=True,
                runtime_equivalent=True,
            )
        latent_manifest = _read_json(latent_manifest_path)
        if (
            not bool(latent_manifest.get("runtime_equivalent_streaming_posterior"))
            or int(latent_manifest.get("sumo_access_count", -1)) != 0
            or int(latent_manifest.get("seed100_access_count", -1)) != 0
        ):
            raise RuntimeError(f"Runtime latent contract failed for seed {seed}.")
        print(
            f"seed={seed} groups={scenario_manifest['branch_point_count']} "
            f"samples={scenario_manifest['sample_count']} teacher_actions=0",
            flush=True,
        )

    aggregate = aggregate_and_audit_joint_counterfactual_branches(
        scenario_directories=scenario_dirs,
        output_dir=output,
        minimum_effective_trajectory_delta_m=args.minimum_effective_delta_m,
        minimum_effective_group_rate=0.5,
        required_seeds=seeds,
        train_seeds=seeds,
        validation_seed=None,
        require_actor_closed_loop_continuation=True,
        required_branch_trigger=args.branch_trigger,
    )
    if not bool(aggregate.get("approved_for_joint_counterfactual_training")):
        raise RuntimeError("Teacher-free counterfactual corpus failed causal audit.")
    dataset = build_joint_counterfactual_policy_dataset(
        branch_dir=output,
        output_dir=dataset_dir,
        config=JointCounterfactualPolicyDatasetConfig(
            blind_test_seeds=blind_test_seeds,
        ),
    )
    report = {
        "schema_version": "joint_online_teacher_free_counterfactual_generation_v1",
        "stage_id": stage_id,
        "source_iteration": args.source_iteration,
        "parent_execution_policy": "dreamerv3_actor",
        "branch_family": args.branch_family,
        "branch_strategies": list(branch_strategies),
        "teacher_policy_required": False,
        "teacher_action_count": 0,
        "seeds": list(seeds),
        "blind_test_seeds": list(blind_test_seeds),
        "branch_point_count": aggregate["branch_point_count"],
        "sample_count": aggregate["sample_count"],
        "dataset_manifest": str(dataset_dir / "manifest.json"),
        "dataset_sha256": dataset["data_sha256"],
        "group_count_by_split": dataset["group_count_by_split"],
        "seed100_access_count": dataset["seed100_access_count"],
    }
    (output.parent / "generation_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True))


def _validate_teacher_free_scenario(manifest: dict, *, seed: int) -> None:
    checks = {
        "seed": int(manifest.get("seed", -1)) == int(seed),
        "actor_parent": manifest.get("parent_execution_policy")
        == "dreamerv3_actor",
        "actor_parent_flag": bool(manifest.get("actor_parent_execution")),
        "teacher_actions_zero": int(manifest.get("teacher_action_count", -1)) == 0,
        "teacher_future_absent": not bool(
            manifest.get("offline_target_pair_sampling_uses_teacher_future")
        ),
        "eligible": bool(manifest.get("eligible_for_joint_counterfactual_audit")),
        "seed100_absent": int(manifest.get("seed100_access_count", -1)) == 0,
    }
    if not all(checks.values()):
        raise RuntimeError(
            f"Teacher-free counterfactual scenario {seed} failed: {checks}"
        )


def _read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
