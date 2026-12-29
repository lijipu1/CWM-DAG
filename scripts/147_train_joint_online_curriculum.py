#!/usr/bin/env python3
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agents.roadside.latent_export import (  # noqa: E402
    export_roadside_posterior_latents,
)
from src.agents.roadside.joint_replay import JOINT_REWARD_SEMANTICS  # noqa: E402
from src.agents.roadside.world_model_training import (  # noqa: E402
    train_roadside_world_model,
)
from src.baselines.rule_episode_runner import load_rule_config  # noqa: E402
from src.control.joint_coordination_controller import (  # noqa: E402
    _joint_config_from_rule_config,
)
from src.control.joint_coordination import JOINT_CONTROL_SEMANTICS  # noqa: E402
from src.control.joint_runtime import DreamerJointIntentProvider  # noqa: E402
from src.control.joint_safe_exploration import (  # noqa: E402
    JointSafeExplorationConfig,
    SafeExplorationJointIntentProvider,
)
from src.evaluation.paired_penetration import (  # noqa: E402
    run_paired_penetration_episode,
)
from src.rewards.rs_reward import (  # noqa: E402
    JOINT_RS_COMPONENTS,
    JointRoadsideRewardConfig,
)
from src.traffic.config import load_traffic_config  # noqa: E402
from src.training.joint_actor_training import (  # noqa: E402
    JointActorOfflineTrainingConfig,
    train_joint_actor_full_offline,
)
from src.training.joint_online_curriculum import (  # noqa: E402
    JointOnlineCurriculumState,
    build_joint_online_episode_config,
    collect_joint_online_iteration,
    evaluate_joint_candidate,
    evaluate_joint_stage_promotion,
    joint_online_collection_contract_id,
    joint_online_paired_validation_suite_seeds,
    load_joint_online_curriculum,
)
from src.training.joint_online_replay import (  # noqa: E402
    merge_joint_online_replays,
)


def main() -> None:
    args = parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    curriculum = load_joint_online_curriculum(
        args.curriculum_config.resolve(), project_root=ROOT
    )
    state_path = (
        args.state_path.resolve()
        if args.state_path is not None
        else output / "curriculum_state.json"
    )
    state = (
        JointOnlineCurriculumState.restore(state_path)
        if state_path.is_file()
        else JointOnlineCurriculumState.initial(curriculum)
    )
    stage = curriculum.stage(state.current_stage_id)
    collection_contract_id = joint_online_collection_contract_id(curriculum.collection)
    contract_reset_required = not _state_replay_matches_collection_contract(
        state=state,
        curriculum=curriculum,
    )
    contract_event = state.bind_collection_contract(
        curriculum=curriculum,
        contract_id=collection_contract_id,
        reset_existing_evidence=contract_reset_required,
    )
    if contract_event is not None:
        state.save(state_path)
    if args.smoke:
        stage = replace(
            stage,
            warmup_seconds=10.0,
            simulation_seconds=90.0,
            cooldown_seconds=30.0,
        )
    else:
        _reconcile_formal_collection_history(
            state=state,
            output_dir=output,
            stage=stage,
            curriculum=curriculum,
        )
    retune_event = state.apply_pending_retune(curriculum)
    if retune_event is not None:
        state.save(state_path)

    incumbent_world_model = _path_or_none(
        args.world_model_checkpoint
        or state.development_world_model_checkpoint
        or state.best_world_model_checkpoint
    )
    incumbent_actor = _path_or_none(
        args.actor_checkpoint
        or state.development_actor_checkpoint
        or state.best_actor_checkpoint
    )
    if (incumbent_world_model is None) != (incumbent_actor is None):
        raise ValueError("World-model and Actor checkpoints must be supplied together.")
    incumbent_factory = (
        _model_provider_factory(incumbent_world_model, incumbent_actor)
        if incumbent_world_model is not None and incumbent_actor is not None
        else None
    )

    iteration_dir = (
        output / f"stage_{stage.stage_id}" / f"iteration_{state.iteration:04d}"
    )
    corpus_dir = iteration_dir / "replay_corpus"
    collection_report_path = (
        output
        / f"stage_{stage.stage_id}"
        / "collection"
        / f"iteration_{state.iteration:04d}"
        / "collection_report.json"
    )
    if args.resume_incomplete and collection_report_path.is_file():
        collection = json.loads(collection_report_path.read_text(encoding="utf-8"))
    else:
        collection = collect_joint_online_iteration(
            project_root=ROOT,
            curriculum=curriculum,
            stage=stage,
            output_dir=output / f"stage_{stage.stage_id}" / "collection",
            iteration=state.iteration,
            exploration_probability=state.exploration_probability,
            model_provider_factory=incumbent_factory,
            safety_reward_multiplier=state.safety_reward_multiplier,
            delay_reward_multiplier=state.delay_reward_multiplier,
        )
    if not args.smoke:
        state.register_collection(collection)
    corpus_manifest_path = corpus_dir / "manifest.json"
    if args.resume_incomplete and corpus_manifest_path.is_file():
        corpus = json.loads(corpus_manifest_path.read_text(encoding="utf-8"))
    else:
        replay_sources = _replay_sources(collection)
        if state.replay_corpus_path and state.replay_corpus_manifest_path:
            replay_sources.insert(
                0,
                (
                    Path(state.replay_corpus_path),
                    Path(state.replay_corpus_manifest_path),
                ),
            )
        corpus = merge_joint_online_replays(
            replay_sources,
            output_dir=corpus_dir,
            train_seeds=curriculum.train_seeds,
            validation_seed=curriculum.validation_seed,
            target_effective_reward_weights=_current_reward_weights(
                stage_id=stage.stage_id,
                safety_multiplier=state.safety_reward_multiplier,
                delay_multiplier=state.delay_reward_multiplier,
            ),
        )
    state.replay_corpus_path = str(Path(corpus["replay_path"]).resolve())
    state.replay_corpus_manifest_path = str((corpus_dir / "manifest.json").resolve())
    if args.smoke:
        state.stage_environment_episode_count = 0
        state.stage_smoke_episode_count = max(
            state.stage_smoke_episode_count,
            int(corpus.get("episode_count", 0)),
        )

    if args.mode == "collect":
        state.save(state_path)
        result = {
            "mode": "collect",
            "stage_id": stage.stage_id,
            "iteration": state.iteration,
            "teacher_policy_required": False,
            "collection": collection,
            "corpus": corpus,
            "state_path": str(state_path),
        }
        _write_json(iteration_dir / "iteration_report.json", result)
        print(json.dumps(result, indent=2, sort_keys=True))
        return

    world_updates = (
        args.world_model_updates
        if args.world_model_updates is not None
        else (
            20
            if args.smoke
            else curriculum.optimization.world_model_updates_per_iteration
        )
    )
    actor_updates = (
        args.actor_updates
        if args.actor_updates is not None
        else (30 if args.smoke else curriculum.optimization.actor_updates_per_iteration)
    )
    world_stage = "smoke" if world_updates <= 200 else "small_subset"
    world_dir = iteration_dir / "world_model"
    world_run_manifest = world_dir / "run_manifest.json"
    if args.freeze_world_model:
        if incumbent_world_model is None:
            raise ValueError(
                "--freeze-world-model requires an incumbent world-model checkpoint."
            )
        world_checkpoint = incumbent_world_model
        world_result = {
            "stage": "frozen_incumbent_for_actor_policy_iteration",
            "frozen": True,
            "requested_updates": world_updates,
            "completed_updates": 0,
            "checkpoint": str(world_checkpoint),
            "reason": (
                "isolate_actor_reward_update_from_world_model_latent_drift"
            ),
        }
    elif args.resume_incomplete and world_run_manifest.is_file():
        world_result = json.loads(world_run_manifest.read_text(encoding="utf-8"))
        world_checkpoint = world_dir / "best_checkpoint"
    else:
        world_result = train_roadside_world_model(
            replay_path=Path(corpus["replay_path"]),
            replay_manifest_path=corpus_dir / "manifest.json",
            output_dir=world_dir,
            stage=world_stage,
            max_updates=world_updates,
            sequence_length=(
                8 if args.smoke else curriculum.optimization.world_model_sequence_length
            ),
            batch_size=(
                4 if args.smoke else curriculum.optimization.world_model_batch_size
            ),
            validation_batch_size=8,
            validation_sample_count=64,
            validation_every=max(1, min(25, world_updates)),
            checkpoint_every=max(1, min(100, world_updates)),
            seed=curriculum.train_seeds[0],
            resume_checkpoint=incumbent_world_model,
            allow_compatible_replay_transfer=incumbent_world_model is not None,
        )
        world_checkpoint = world_dir / "best_checkpoint"

    latent_dir = iteration_dir / "latents"
    latent_manifest_path = latent_dir / "manifest.json"
    if args.resume_incomplete and latent_manifest_path.is_file():
        latent_result = json.loads(latent_manifest_path.read_text(encoding="utf-8"))
    else:
        latent_result = export_roadside_posterior_latents(
            replay_path=Path(corpus["replay_path"]),
            replay_manifest_path=corpus_dir / "manifest.json",
            checkpoint_dir=world_checkpoint,
            output_dir=latent_dir,
            allow_compatible_replay_transfer=args.freeze_world_model,
            allow_unapproved_development_checkpoint=True,
        )

    actor_batch_size = _bounded_actor_batch_size(
        Path(corpus["replay_path"]),
        train_seeds=curriculum.train_seeds,
        validation_seed=curriculum.validation_seed,
        requested=(4 if args.smoke else curriculum.optimization.actor_batch_size),
    )
    actor_dir = iteration_dir / "actor"
    actor_run_manifest = actor_dir / "run_manifest.json"
    if args.resume_incomplete and actor_run_manifest.is_file():
        actor_result = json.loads(actor_run_manifest.read_text(encoding="utf-8"))
    else:
        actor_result = train_joint_actor_full_offline(
            replay_dir=corpus_dir,
            latent_dir=latent_dir,
            output_dir=actor_dir,
            training_config=JointActorOfflineTrainingConfig(
                updates=actor_updates,
                batch_size=actor_batch_size,
                evaluation_interval=max(1, min(25, actor_updates)),
                validation_batches=4,
                early_stop_patience=5,
                actor_advantage_weighting=True,
                advantage_baseline="same_seed_time_bin_return_residual",
                advantage_time_bin_seconds=1.0,
                minimum_relative_action_improvement=0.0,
                continuity_planning_horizon_seconds=30.0,
            ),
            seed=curriculum.train_seeds[0],
            initial_actor_checkpoint=incumbent_actor,
        )
    actor_checkpoint = actor_dir / "best_checkpoint"

    candidate_factory = _model_provider_factory(world_checkpoint, actor_checkpoint)
    candidate_collection = collect_joint_online_iteration(
        project_root=ROOT,
        curriculum=curriculum,
        stage=stage,
        output_dir=iteration_dir / "candidate_validation",
        iteration=state.iteration,
        exploration_probability=0.0,
        model_provider_factory=candidate_factory,
        seeds=(curriculum.validation_seed,),
        safety_reward_multiplier=state.safety_reward_multiplier,
        delay_reward_multiplier=state.delay_reward_multiplier,
    )

    paired_base_path = _write_paired_base(
        curriculum=curriculum,
        stage=stage,
        iteration=state.iteration,
        output_dir=iteration_dir,
        safety_reward_multiplier=state.safety_reward_multiplier,
        delay_reward_multiplier=state.delay_reward_multiplier,
    )
    paired_seed = (
        curriculum.validation_seed
        if args.smoke
        else state.next_paired_validation_seed(curriculum)
    )
    paired_seeds = joint_online_paired_validation_suite_seeds(
        curriculum,
        primary_seed=paired_seed,
        smoke=args.smoke,
    )
    paired_comparisons: list[dict[str, Any]] = []
    paired_provider_factory = _paired_provider_factory(
        world_checkpoint, actor_checkpoint
    )
    for suite_seed in paired_seeds:
        paired_output_dir = (
            iteration_dir / "paired_validation" / f"seed_{suite_seed}"
        )
        comparison = run_paired_penetration_episode(
            project_root=ROOT,
            base_config_path=paired_base_path,
            output_dir=paired_output_dir,
            seed=suite_seed,
            joint_provider_factory=paired_provider_factory,
            episode_seconds=(130.0 if args.smoke else None),
        )
        comparison["curriculum_validation_seed"] = suite_seed
        comparison["paired_validation_role"] = (
            "primary" if suite_seed == paired_seed else "anchor"
        )
        paired_comparisons.append(comparison)
    paired = paired_comparisons[0]
    validation_summaries = [
        episode["summary"]
        for episode in candidate_collection["episodes"]
        if episode.get("summary")
    ]
    candidate_decision = evaluate_joint_candidate(
        validation_summaries,
        paired_comparisons=tuple(paired_comparisons),
        expected_episode_count=len(candidate_collection["episodes"]),
    )
    pair_meets_stage_efficiency = bool(
        float(
            candidate_decision.metrics.get(
                "mean_icv_wait_improvement_seconds", -math.inf
            )
        )
        >= stage.minimum_icv_wait_improvement_seconds
        and float(
            candidate_decision.metrics.get(
                "mean_icv_time_loss_improvement_seconds", -math.inf
            )
        )
        >= stage.minimum_icv_time_loss_improvement_seconds
    )
    pair_counts = bool(
        all(
            bool(comparison.get("eligible_for_aggregate", False))
            for comparison in paired_comparisons
        )
        and candidate_decision.accepted
        and pair_meets_stage_efficiency
    )
    for comparison in paired_comparisons:
        comparison["counts_toward_stage_validation"] = bool(
            comparison["paired_validation_role"] == "primary" and pair_counts
        )
        comparison["stage_efficiency_threshold_passed"] = (
            pair_meets_stage_efficiency
        )
        comparison_output_dir = (
            iteration_dir
            / "paired_validation"
            / f"seed_{comparison['curriculum_validation_seed']}"
        )
        _write_json(comparison_output_dir / "paired_comparison.json", comparison)
    paired_validation_suite = {
        "primary_seed": paired_seed,
        "seeds": list(paired_seeds),
        "all_eligible": all(
            bool(comparison.get("eligible_for_aggregate", False))
            for comparison in paired_comparisons
        ),
        "all_no_regression_passed": all(
            bool(comparison.get("no_regression_passed", False))
            for comparison in paired_comparisons
        ),
        "counts_toward_stage_validation": pair_counts,
        "comparisons": paired_comparisons,
    }
    if pair_counts:
        if args.smoke:
            state.stage_smoke_validation_pair_count += 1
        else:
            state.stage_validation_pair_count += 1
    checkpoint_decision = state.register_candidate(
        curriculum=curriculum,
        decision=candidate_decision,
        world_model_checkpoint=world_checkpoint,
        actor_checkpoint=actor_checkpoint,
    )
    promotion_candidate = replace(
        candidate_decision,
        accepted=bool(checkpoint_decision["candidate_accepted"]),
    )
    promotion = evaluate_joint_stage_promotion(
        state=state,
        stage=stage,
        candidate=promotion_candidate,
        validation_pair_count=state.stage_validation_pair_count,
    )
    if promotion["passed"] and state.current_stage_id < len(curriculum.stages):
        state.advance(curriculum)
    state.save(state_path)

    diagnosis = {
        "schema_version": "joint_online_training_diagnosis_v1",
        "stage_id": stage.stage_id,
        "iteration": state.iteration - 1,
        "teacher_policy_required": False,
        "candidate": {
            **asdict(candidate_decision),
            "failed_checks": list(candidate_decision.failed_checks),
        },
        "checkpoint_decision": checkpoint_decision,
        "paired_validation_suite": {
            "primary_seed": paired_seed,
            "seeds": list(paired_seeds),
            "all_eligible": paired_validation_suite["all_eligible"],
            "all_no_regression_passed": paired_validation_suite[
                "all_no_regression_passed"
            ],
            "paired_safety_regression_count": candidate_decision.metrics.get(
                "paired_safety_regression_count", 0.0
            ),
            "paired_efficiency_regression_count": candidate_decision.metrics.get(
                "paired_efficiency_regression_count", 0.0
            ),
        },
        "promotion": promotion,
        "automatic_response": (
            "rollback_and_contract_unsafe_exploration"
            if not checkpoint_decision["candidate_safe"]
            else "retain_safe_development_candidate_and_retune_efficiency"
            if checkpoint_decision["development_continuation"]
            else "rollback_after_multiple_cross_seed_efficiency_regressions"
            if not checkpoint_decision["candidate_accepted"]
            else "deploy_candidate_and_continue_environment_learning"
        ),
        "reward_retuning": {
            "safety_multiplier": state.safety_reward_multiplier,
            "delay_multiplier": state.delay_reward_multiplier,
        },
        "exploration_retune_applied_before_iteration": retune_event,
    }
    _write_json(iteration_dir / "diagnosis.json", diagnosis)
    result = {
        "mode": "iteration",
        "stage_id": stage.stage_id,
        "iteration": state.iteration - 1,
        "teacher_policy_required": False,
        "collection_report": str(
            output
            / f"stage_{stage.stage_id}"
            / "collection"
            / f"iteration_{state.iteration - 1:04d}"
            / "collection_report.json"
        ),
        "corpus": corpus,
        "world_model": world_result,
        "latents": latent_result,
        "actor": actor_result,
        "candidate_validation": candidate_collection,
        "paired_validation": paired,
        "paired_validation_suite": paired_validation_suite,
        "diagnosis": diagnosis,
        "state_path": str(state_path),
    }
    _write_json(iteration_dir / "iteration_report.json", result)
    print(json.dumps(result, indent=2, sort_keys=True))


def _model_provider_factory(world_model_checkpoint: Path, actor_checkpoint: Path):
    def factory(config_path: Path, _seed: int) -> DreamerJointIntentProvider:
        return _dreamer_provider(config_path, world_model_checkpoint, actor_checkpoint)

    return factory


def _paired_provider_factory(world_model_checkpoint: Path, actor_checkpoint: Path):
    def factory(
        _runtime_dir: Path,
        _penetration: float,
        seed: int,
        config_path: Path,
    ) -> SafeExplorationJointIntentProvider:
        model = _dreamer_provider(config_path, world_model_checkpoint, actor_checkpoint)
        return SafeExplorationJointIntentProvider(
            JointSafeExplorationConfig(
                seed=900_000 + int(seed), exploration_probability=0.0
            ),
            model_provider=model,
        )

    return factory


def _dreamer_provider(
    config_path: Path,
    world_model_checkpoint: Path,
    actor_checkpoint: Path,
) -> DreamerJointIntentProvider:
    traffic = load_traffic_config(Path(config_path), ROOT)
    rule_reference = Path(
        traffic.raw.get("rule_baseline", {}).get(
            "config_file", "configs/rule_baseline_reservation.yaml"
        )
    )
    if not rule_reference.is_absolute():
        rule_reference = ROOT / rule_reference
    rule = load_rule_config(rule_reference, traffic)
    return DreamerJointIntentProvider.from_checkpoints(
        world_model_checkpoint=world_model_checkpoint,
        actor_checkpoint=actor_checkpoint,
        config=_joint_config_from_rule_config(rule),
        allow_shadow_checkpoint=True,
    )


def _write_paired_base(
    *,
    curriculum: Any,
    stage: Any,
    iteration: int,
    output_dir: Path,
    safety_reward_multiplier: float,
    delay_reward_multiplier: float,
) -> Path:
    base = yaml.safe_load(curriculum.base_traffic_config.read_text(encoding="utf-8"))
    raw = build_joint_online_episode_config(
        base=base,
        stage=stage,
        collection=curriculum.collection,
        seed=curriculum.validation_seed,
        episode_dir=output_dir / "paired_base_unused",
        iteration=iteration,
        safety_reward_multiplier=safety_reward_multiplier,
        delay_reward_multiplier=delay_reward_multiplier,
    )
    path = output_dir / "paired_base_config.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    return path


def _bounded_actor_batch_size(
    replay_path: Path,
    *,
    train_seeds: tuple[int, ...],
    validation_seed: int,
    requested: int,
) -> int:
    with np.load(replay_path, allow_pickle=False) as source:
        seeds = np.asarray(source["seed"])
        active = np.asarray(source["joint_action_mask"], np.float32).sum(-1) > 0.5
    train_count = int((np.isin(seeds, np.asarray(train_seeds)) & active).sum())
    validation_count = int(((seeds == validation_seed) & active).sum())
    batch = min(int(requested), train_count, validation_count)
    if batch <= 0:
        raise ValueError("Joint Actor Replay split has no train/validation rows.")
    return batch


def _replay_sources(report: dict[str, Any]) -> list[tuple[Path, Path]]:
    return [
        (Path(replay), Path(manifest))
        for replay, manifest in report.get("replay_sources", ())
    ]


def _current_reward_weights(
    *, stage_id: int, safety_multiplier: float, delay_multiplier: float
) -> tuple[float, ...]:
    config = JointRoadsideRewardConfig.for_curriculum_stage(stage_id)
    weights = dict(config.weights)
    weights["safety"] *= float(safety_multiplier)
    weights["delay"] *= float(delay_multiplier)
    return tuple(float(weights[name]) for name in JOINT_RS_COMPONENTS)


def _path_or_none(value: Path | str | None) -> Path | None:
    return None if value is None else Path(value).resolve()


def _state_replay_matches_collection_contract(
    *,
    state: JointOnlineCurriculumState,
    curriculum: Any,
) -> bool:
    if state.replay_corpus_manifest_path is None:
        return not bool(
            state.replay_corpus_path
            or state.stage_environment_episode_count
            or state.stage_validation_pair_count
            or state.registered_collection_iterations
        )
    manifest_path = Path(state.replay_corpus_manifest_path)
    if not manifest_path.is_file():
        return False
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = float(curriculum.collection.control_zone_distance_m)
    return bool(
        manifest.get("reward_semantics") == JOINT_REWARD_SEMANTICS
        and manifest.get("control_semantics") == JOINT_CONTROL_SEMANTICS
        and math.isclose(
            float(manifest.get("observation_control_zone_distance_m", 50.0)),
            expected,
        )
        and math.isclose(
            float(manifest.get("observation_position_scale_m", 50.0)),
            expected,
        )
    )


def _reconcile_formal_collection_history(
    *,
    state: JointOnlineCurriculumState,
    output_dir: Path,
    stage: Any,
    curriculum: Any,
) -> None:
    reports: list[dict[str, Any]] = []
    collection_root = output_dir / f"stage_{stage.stage_id}" / "collection"
    for report_path in sorted(
        collection_root.glob("iteration_*/collection_report.json")
    ):
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if int(report.get("stage_id", -1)) != stage.stage_id:
            continue
        episodes = report.get("episodes", ())
        if not episodes:
            continue
        replay_contracts = [
            item.get("summary", {}).get("joint_replay_manifest", {})
            for item in episodes
            if item.get("replay_eligible", False)
        ]
        if not replay_contracts or any(
            item.get("reward_semantics") != JOINT_REWARD_SEMANTICS
            or item.get("control_semantics") != JOINT_CONTROL_SEMANTICS
            or int(item.get("curriculum_stage_id", -1)) != stage.stage_id
            or not math.isclose(
                float(item.get("target_vehicles_per_hour", -1.0)),
                float(stage.target_vehicles_per_hour),
            )
            or not math.isclose(
                float(item.get("icv_penetration", -1.0)),
                float(stage.fixed_icv_penetration),
            )
            for item in replay_contracts
        ):
            continue
        config_path = Path(str(episodes[0].get("config_path", "")))
        if not config_path.is_file():
            continue
        episode_config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        if not isinstance(episode_config, dict):
            continue
        if not (
            math.isclose(
                float(episode_config.get("target_vehicles_per_hour", -1.0)),
                float(stage.target_vehicles_per_hour),
            )
            and math.isclose(
                float(episode_config.get("icv_penetration", -1.0)),
                float(stage.fixed_icv_penetration),
            )
        ):
            continue
        formal_timing = (
            float(episode_config.get("warmup_seconds", -1.0)),
            float(episode_config.get("simulation_seconds", -1.0)),
            float(episode_config.get("cooldown_seconds", -1.0)),
        )
        stage_timing = (
            float(stage.warmup_seconds),
            float(stage.simulation_seconds),
            float(stage.cooldown_seconds),
        )
        if formal_timing != stage_timing:
            continue
        route_generation = episode_config.get("route_generation", {})
        surrogate_safety = episode_config.get("surrogate_safety", {})
        request_overrides = (
            episode_config.get("rule_baseline", {})
            .get("overrides", {})
            .get("request", {})
        )
        collection_contract = (
            float(route_generation.get("spawn_distance_to_stop_line", -1.0)),
            float(surrogate_safety.get("range_m", -1.0)),
            float(request_overrides.get("control_zone_distance", -1.0)),
        )
        expected_collection_contract = (
            float(curriculum.collection.spawn_distance_to_stop_line_m),
            float(curriculum.collection.control_zone_distance_m),
            float(curriculum.collection.control_zone_distance_m),
        )
        if collection_contract != expected_collection_contract:
            continue
        reports.append(report)
    if reports:
        state.reconcile_collections(reports)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Collect SUMO experience and update teacher-free Roadside DreamerV3."
        )
    )
    parser.add_argument(
        "--curriculum-config",
        type=Path,
        default=ROOT / "configs/curriculum/joint_online_safe_dreamer.yaml",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs/joint_online_safe_dreamer",
    )
    parser.add_argument("--state-path", type=Path)
    parser.add_argument("--mode", choices=("collect", "iteration"), default="iteration")
    parser.add_argument("--world-model-checkpoint", type=Path)
    parser.add_argument("--actor-checkpoint", type=Path)
    parser.add_argument("--world-model-updates", type=int)
    parser.add_argument("--actor-updates", type=int)
    parser.add_argument(
        "--freeze-world-model",
        action="store_true",
        help=(
            "Keep the incumbent world model fixed while training and evaluating "
            "a policy-only update."
        ),
    )
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--resume-incomplete",
        action="store_true",
        help="Reuse hash-checked artifacts from an interrupted current iteration.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    main()
