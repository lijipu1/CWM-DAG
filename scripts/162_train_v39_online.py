#!/usr/bin/env python3
from __future__ import annotations

import argparse
from copy import deepcopy
import csv
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import traceback
from typing import Any, Mapping

import yaml


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agents.roadside.v39_imagined_actor_critic import (  # noqa: E402
    train_v39_imagined_actor_critic,
)
from src.agents.roadside.v39_replay import (  # noqa: E402
    V39_COMPATIBLE_PREDECESSOR_OPTION_RETURN_SEMANTICS,
    V39_COMPATIBLE_PREDECESSOR_REPLAY_SCHEMAS,
    V39_COMPATIBLE_PREDECESSOR_REWARD_SEMANTICS,
    V39_OPTION_RETURN_DISCOUNT,
    V39_OPTION_RETURN_HORIZON_STEPS,
    V39_OPTION_RETURN_SEMANTICS,
    V39_POST_EPISODE_SAFETY_CREDIT_SEMANTICS,
    V39_REPLAY_SCHEMA,
    V39_REWARD_SEMANTICS,
    V39ReplayConfig,
)
from src.agents.roadside.v39_replay_merge import merge_v39_replays  # noqa: E402
from src.agents.roadside.world_model import (  # noqa: E402
    LEGACY_TRANSITION_ACTION_ARCHITECTURE,
    TRANSITION_ACTION_ARCHITECTURE,
)
from src.agents.roadside.world_model_training import (  # noqa: E402
    OPTIMIZER_RESET_CONTRACT_VERSION,
    V39_MODEL_PARAMETER_TRANSFER_CONTRACT,
    actor_imagination_holdout_recertification_admissible,
    actor_imagination_transfer_baseline_admissible,
    train_roadside_world_model,
)
from src.baselines.rule_episode_runner import RuleEpisodeRunner  # noqa: E402
from src.control.v39_dreamer_runtime import V39DreamerPolicyBackend  # noqa: E402
from src.control.v39_contract import V39_CONTROL_SEMANTICS  # noqa: E402
from src.control.v39_model_driven_controller import (  # noqa: E402
    V39ModelDrivenController,
    V39RandomPolicyBackend,
    V39RandomPolicyConfig,
)
from src.control.v39_optional_runtime import (  # noqa: E402
    build_v39_optional_providers,
)
from src.control.joint_coordination_controller import (  # noqa: E402
    _joint_junction_center,
)
from src.evaluation.paired_penetration import (  # noqa: E402
    aggregate_paired_matrix,
    run_paired_penetration_episode,
)
from src.training.supervisor import (  # noqa: E402
    SupervisorConfig,
    TrainingSupervisor,
)
from src.training.v39_supervision import (  # noqa: E402
    V39EvaluationMetrics,
    aggregate_v39_evaluation,
    select_v39_control_candidate,
    stage_acceptance,
    supervise_v39_plateau,
    write_v39_diagnosis,
)


STATE_SCHEMA = "v39_online_curriculum_state_v1"
CURRICULUM_SCHEMA = "v39_model_driven_curriculum_stage_v1"
WORLD_MODEL_ACTOR_GATE_MESSAGE = (
    "v39 World Model cannot be passed to Actor: the selected checkpoint "
    "was not trained after the resume step or failed the model-transfer "
    "validation contract."
)


def _world_model_validation_every(optimization: Mapping[str, Any]) -> int:
    return int(optimization["validation_every"])


def _actor_validation_every(optimization: Mapping[str, Any]) -> int:
    return int(
        optimization.get("actor_validation_every", optimization["validation_every"])
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train v39 directly from teacher-free SUMO interaction."
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-iterations", type=int)
    parser.add_argument("--bootstrap-state", type=Path)
    parser.add_argument("--bootstrap-world-model-checkpoint", type=Path)
    parser.add_argument("--bootstrap-actor-checkpoint", type=Path)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.max_iterations is not None and args.max_iterations <= 0:
        raise ValueError("--max-iterations must be positive.")
    spec = _load_spec(args.config)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    state_path = output / "training_state.json"
    if args.resume and state_path.is_file():
        state = _read_json(state_path)
        _validate_state(state, spec)
        _migrate_world_model_resume_to_selected_checkpoint(state)
        _migrate_actor_resume_to_validated_checkpoint(state)
        _migrate_actor_collapse_update_budget(state)
        _recover_completed_world_model_validation_rejection(
            spec=spec,
            output=output,
            state=state,
        )
        _recover_reclassified_world_model_validation_rejection(
            spec=spec,
            output=output,
            state=state,
        )
        _recover_rejected_world_model_optimization_change(
            spec=spec,
            output=output,
            state=state,
        )
        _reset_incompatible_replay_contract(state)
        _write_json(state_path, state)
    elif state_path.exists():
        raise FileExistsError(
            f"v39 output already has state; pass --resume: {state_path}"
        )
    else:
        state = _initial_state(
            spec,
            args.bootstrap_state,
            bootstrap_world_model_checkpoint=(args.bootstrap_world_model_checkpoint),
            bootstrap_actor_checkpoint=args.bootstrap_actor_checkpoint,
        )
        _write_json(state_path, state)
    requested = int(args.max_iterations or spec["max_iterations"])
    for _local in range(requested):
        if state.get("status") == "accepted":
            break
        try:
            _run_iteration(spec=spec, output=output, state=state)
        except Exception as exc:
            failure = {
                "schema_version": "v39_engineering_failure_v1",
                "iteration": int(state["iteration"]),
                "stage_id": int(spec["stage_id"]),
                "exception_type": type(exc).__name__,
                "message": str(exc),
                "traceback": traceback.format_exc(),
                "policy_failure": False,
                "engineering_failure": True,
            }
            _write_json(output / "engineering_failure.json", failure)
            state["status"] = "engineering_failure"
            state["engineering_failure"] = failure
            _write_json(state_path, state)
            raise
        # A resumed run may legitimately recover from a prior engineering
        # exception.  Do not leave a stale failure artifact beside an accepted
        # state, where automation or a human audit could mistake it for the
        # terminal outcome.
        (output / "engineering_failure.json").unlink(missing_ok=True)
        _write_json(state_path, state)
        if state.get("status") == "accepted":
            break
    print(json.dumps(_public_status(state), indent=2, sort_keys=True), flush=True)


def _run_iteration(
    *,
    spec: Mapping[str, Any],
    output: Path,
    state: dict[str, Any],
) -> None:
    iteration = int(state["iteration"])
    iteration_dir = output / f"iteration_{iteration:04d}"
    iteration_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"[v39] stage={spec['stage_id']} iteration={iteration} "
        f"collection_exploration={state['collection_exploration_std']:.3f}",
        flush=True,
    )
    incumbent_world = _optional_path(state.get("control_world_model_checkpoint"))
    incumbent_actor = _optional_path(state.get("control_actor_checkpoint"))
    if (incumbent_world is None) != (incumbent_actor is None):
        raise ValueError("v39 incumbent checkpoint pair is incomplete.")
    incumbent_paired_aggregate: dict[str, Any] | None = None
    counterexample_world = _optional_path(
        state.get("counterexample_world_model_checkpoint")
    )
    counterexample_actor = _optional_path(state.get("counterexample_actor_checkpoint"))
    if (counterexample_world is None) != (counterexample_actor is None):
        raise ValueError("v39 counterexample checkpoint pair is incomplete.")
    use_counterexample_collection = counterexample_world is not None
    episode_repeats = int(spec["episodes_per_seed"])
    random_training_keys = _random_exploration_episode_keys(
        iteration=iteration,
        seeds=spec["train_seeds"],
        repeats=episode_repeats,
        fraction=float(spec.get("random_exploration_episode_fraction", 0.0)),
        namespace="train",
    )
    random_validation_keys = _random_exploration_episode_keys(
        iteration=iteration,
        seeds=spec["validation_seeds"],
        repeats=episode_repeats,
        fraction=float(spec.get("random_validation_exploration_episode_fraction", 0.0)),
        namespace="validation",
    )
    new_sources: list[tuple[Path, Path]] = []
    collection_rows: list[dict[str, Any]] = []
    for split, seeds in (
        ("train", spec["train_seeds"]),
        ("validation", spec["validation_seeds"]),
    ):
        for repeat in range(episode_repeats):
            for seed_value in seeds:
                seed = int(seed_value)
                episode_key = (seed, repeat)
                episode_dir = (
                    iteration_dir
                    / "collection"
                    / split
                    / f"seed{seed}_repeat{repeat:02d}"
                )
                exploration = (
                    float(state["collection_exploration_std"])
                    if split == "train"
                    else 0.0
                )
                counterexample_episode = bool(
                    split == "train"
                    and use_counterexample_collection
                    and episode_key not in random_training_keys
                )
                random_exploration_episode = bool(
                    incumbent_actor is not None
                    and not counterexample_episode
                    and (
                        (split == "train" and episode_key in random_training_keys)
                        or (
                            split == "validation"
                            and episode_key in random_validation_keys
                        )
                    )
                )
                episode_world = (
                    None
                    if random_exploration_episode
                    else counterexample_world
                    if counterexample_episode
                    else incumbent_world
                )
                episode_actor = (
                    None
                    if random_exploration_episode
                    else counterexample_actor
                    if counterexample_episode
                    else incumbent_actor
                )
                policy_role = (
                    "teacher_free_random_feasible_set_validation"
                    if random_exploration_episode and split == "validation"
                    else "teacher_free_random_feasible_set_exploration"
                    if random_exploration_episode
                    else "rejected_candidate_counterexample"
                    if counterexample_episode
                    else "incumbent_control"
                    if incumbent_actor is not None
                    else "initial_teacher_free_exploration"
                )
                summary = _reusable_episode_summary(
                    episode_dir,
                    stage_id=int(spec["stage_id"]),
                    split=split,
                    seed=seed,
                    repeat=repeat,
                )
                reused = summary is not None
                if summary is None:
                    summary = _run_episode(
                        spec=spec,
                        episode_dir=episode_dir,
                        seed=seed,
                        repeat=repeat,
                        split=split,
                        world_model_checkpoint=episode_world,
                        actor_checkpoint=episode_actor,
                        exploration_std=exploration,
                        random_policy_seed=(seed + 10_000 * iteration + 101 * repeat),
                    )
                replay_dir = episode_dir / "v39_replay"
                new_sources.append(
                    (replay_dir / "v39_replay.npz", replay_dir / "manifest.json")
                )
                row = _episode_row(split, seed, repeat, summary)
                row["policy_role"] = policy_role
                collection_rows.append(row)
                print(
                    f"[v39] collected {split} seed={seed} repeat={repeat}: "
                    f"completion={summary.get('completion_rate', 0.0):.3f} "
                    f"collision={summary.get('collision_count', 0)} "
                    f"wait={summary.get('average_waiting_time', 0.0):.3f} "
                    f"reused={reused}",
                    flush=True,
                )
    _write_csv(iteration_dir / "collection_summary.csv", collection_rows)
    source_rows = [
        (Path(row["replay_path"]), Path(row["manifest_path"]))
        for row in state["replay_sources"]
    ]
    source_rows.extend(new_sources)
    corpus_dir = iteration_dir / "replay_corpus"
    corpus = merge_v39_replays(
        source_rows,
        output_dir=corpus_dir,
        train_seeds=spec["train_seeds"],
        validation_seeds=spec["validation_seeds"],
    )
    print(
        f"[v39] merged Replay: episodes={corpus['episode_count']} "
        f"transitions={corpus['transition_count']}",
        flush=True,
    )

    world_updates = int(state["world_model_updates"])
    world_dir = iteration_dir / "world_model"
    replay_sha256 = str(corpus["replay_sha256"])
    world_run = _reusable_world_model_run(
        world_dir,
        expected_updates=world_updates,
        replay_sha256=replay_sha256,
        optimization=spec["optimization"],
    )
    if world_run is None:
        world_run = train_roadside_world_model(
            replay_path=Path(corpus["replay_path"]),
            replay_manifest_path=corpus_dir / "manifest.json",
            output_dir=world_dir,
            stage="smoke" if world_updates <= 200 else "small_subset",
            max_updates=world_updates,
            sequence_length=int(spec["optimization"]["sequence_length"]),
            batch_size=int(spec["optimization"]["batch_size"]),
            validation_batch_size=int(spec["optimization"]["validation_batch_size"]),
            validation_sample_count=int(
                spec["optimization"]["validation_sample_count"]
            ),
            safety_validation_sample_count=int(
                spec["optimization"]["safety_validation_sample_count"]
            ),
            validation_every=_world_model_validation_every(spec["optimization"]),
            checkpoint_every=max(25, world_updates),
            seed=int(spec["train_seeds"][0]) + iteration,
            model_learning_rate=float(
                spec["optimization"]["world_model_learning_rate"]
            ),
            active_reward_loss_weight=float(
                spec["optimization"]["active_reward_loss_weight"]
            ),
            safety_event_reward_loss_weight=float(
                spec["optimization"]["safety_event_reward_loss_weight"]
            ),
            positive_cost_loss_weight=float(
                spec["optimization"].get("positive_cost_loss_weight", 0.0)
            ),
            adaptive_positive_cost_field_weighting=bool(
                spec["optimization"].get(
                    "adaptive_positive_cost_field_weighting", False
                )
            ),
            active_cost_loss_weight=float(
                spec["optimization"].get("active_cost_loss_weight", 1.0)
            ),
            cost_head_only_updates=bool(
                spec["optimization"].get("cost_head_only_updates", False)
            ),
            option_cost_head_only_updates=bool(
                spec["optimization"].get("option_cost_head_only_updates", False)
            ),
            reward_option_heads_only_updates=bool(
                spec["optimization"].get("reward_option_heads_only_updates", False)
            ),
            reward_semantics_heads_only_updates=bool(
                spec["optimization"].get("reward_semantics_heads_only_updates", False)
            ),
            reward_head_only_updates=bool(
                spec["optimization"].get("reward_head_only_updates", False)
            ),
            causal_option_heads_only_updates=bool(
                spec["optimization"].get("causal_option_heads_only_updates", False)
            ),
            actor_prediction_heads_only_updates=bool(
                spec["optimization"].get("actor_prediction_heads_only_updates", False)
            ),
            actor_calibration_heads_only_updates=bool(
                spec["optimization"].get("actor_calibration_heads_only_updates", False)
            ),
            reward_action_calibration_only_updates=bool(
                spec["optimization"].get(
                    "reward_action_calibration_only_updates", False
                )
            ),
            option_reward_head_only_updates=bool(
                spec["optimization"].get("option_reward_head_only_updates", False)
            ),
            reward_cost_heads_only_updates=bool(
                spec["optimization"].get("reward_cost_heads_only_updates", False)
            ),
            dynamics_reward_only_updates=bool(
                spec["optimization"].get("dynamics_reward_only_updates", False)
            ),
            reward_action_conditioned=bool(
                spec["optimization"].get("reward_action_conditioned", False)
            ),
            cost_action_conditioned=bool(
                spec["optimization"].get("cost_action_conditioned", False)
            ),
            transition_action_interaction=bool(
                spec["optimization"].get("transition_action_interaction", False)
            ),
            transition_action_architecture=str(
                spec["optimization"].get(
                    "transition_action_architecture",
                    LEGACY_TRANSITION_ACTION_ARCHITECTURE,
                )
            ),
            transition_action_head_outscale=float(
                spec["optimization"].get("transition_action_head_outscale", 0.01)
            ),
            transition_reward_head_output=str(
                spec["optimization"].get("transition_reward_head_output", "huber")
            ),
            cost_hurdle_head=bool(spec["optimization"].get("cost_hurdle_head", False)),
            option_cost_head=bool(spec["optimization"].get("option_cost_head", False)),
            option_cost_state_conditioned=bool(
                spec["optimization"].get("option_cost_state_conditioned", False)
            ),
            option_reward_head=bool(
                spec["optimization"].get("option_reward_head", False)
            ),
            option_advantage_head=bool(
                spec["optimization"].get("option_advantage_head", False)
            ),
            option_advantage_loss_weight=float(
                spec["optimization"].get("option_advantage_loss_weight", 20.0)
            ),
            option_action_semantic_canonicalization=bool(
                spec["optimization"].get(
                    "option_action_semantic_canonicalization", False
                )
            ),
            option_state_action_interaction=bool(
                spec["optimization"].get("option_state_action_interaction", False)
            ),
            option_advantage_causal_focus_loss_weight=float(
                spec["optimization"].get(
                    "option_advantage_causal_focus_loss_weight", 0.0
                )
            ),
            safety_priority_fraction=float(
                spec["optimization"]["safety_priority_fraction"]
            ),
            active_action_priority_fraction=float(
                spec["optimization"].get("active_action_priority_fraction", 0.25)
            ),
            causal_countertrend_priority_fraction=float(
                spec["optimization"].get("causal_countertrend_priority_fraction", 0.0)
            ),
            causal_boundary_priority_fraction=float(
                spec["optimization"].get("causal_boundary_priority_fraction", 0.0)
            ),
            select_option_heads_for_actor=bool(
                spec["optimization"].get("counterfactual_incremental_cost", False)
                or float(spec["optimization"].get("option_cost_auxiliary_scale", 0.0))
                > 0.0
            ),
            select_option_reward_head_for_actor=bool(
                spec["optimization"].get("causal_option_reward", False)
            ),
            select_option_advantage_head_for_actor=bool(
                spec["optimization"].get("causal_option_reward", False)
                and float(
                    spec["optimization"].get("causal_option_advantage_scale", 0.0)
                )
                > 0.0
            ),
            safety_validation_contract_version=str(
                spec["optimization"].get(
                    "safety_validation_contract_version", "legacy_v1"
                )
            ),
            maximum_online_reward_loss_ratio=float(
                spec["optimization"].get("maximum_online_reward_loss_ratio", 1.005)
            ),
            resume_checkpoint=_optional_path(
                state.get("world_model_resume_checkpoint")
            ),
            allow_compatible_replay_transfer=bool(
                state.get("world_model_resume_checkpoint")
            ),
        )
    else:
        print("[v39] reused completed World Model phase", flush=True)
    if not _world_model_run_ready_for_actor(world_run):
        _record_world_model_validation_rejection(
            spec=spec,
            output=output,
            state=state,
            iteration=iteration,
            iteration_dir=iteration_dir,
            corpus=corpus,
            world_run=world_run,
        )
        return
    world_checkpoint = world_dir / "best_checkpoint"
    actor_dir = iteration_dir / "actor"
    actor_updates = int(state["actor_updates"])
    actor_run = _reusable_actor_run(
        actor_dir,
        expected_updates=actor_updates,
        replay_sha256=replay_sha256,
        world_model_checkpoint=world_checkpoint,
    )
    if actor_run is None:
        actor_run = train_v39_imagined_actor_critic(
            replay_path=Path(corpus["replay_path"]),
            replay_manifest_path=corpus_dir / "manifest.json",
            world_model_checkpoint=world_checkpoint,
            output_dir=actor_dir,
            max_updates=actor_updates,
            sequence_length=int(spec["optimization"]["sequence_length"]),
            batch_size=int(spec["optimization"]["batch_size"]),
            imagination_horizon=int(
                spec["optimization"].get("imagination_horizon", 40)
            ),
            validation_every=_actor_validation_every(spec["optimization"]),
            validation_checkpoint_every=int(
                spec["optimization"].get("actor_real_environment_checkpoint_every", 0)
            ),
            seed=int(spec["train_seeds"][0]) + 1_000 + iteration,
            resume_actor_checkpoint=_optional_path(
                state.get("actor_resume_checkpoint")
            ),
            actor_learning_rate=float(
                spec["optimization"].get("actor_learning_rate", 3.0e-5)
            ),
            lagrange_learning_rate=float(
                spec["optimization"].get("lagrange_learning_rate", 0.005)
            ),
            initial_cost_multipliers=tuple(
                float(value)
                for value in spec["optimization"].get(
                    "initial_cost_multipliers",
                    (20.0, 2.0, 2.0, 2.0, 2.0, 10.0, 20.0, 1.0, 2.0),
                )
            ),
            exploration_standard_deviation=float(
                spec["optimization"].get("actor_imagination_exploration_std", 0.08)
            ),
            service_denial_regularization=float(
                spec["optimization"].get("service_denial_regularization", 2.0)
            ),
            delay_regularization=float(
                spec["optimization"].get("delay_regularization", 0.5)
            ),
            speed_regularization=float(
                spec["optimization"].get("speed_regularization", 0.0)
            ),
            delay_residual_bias=float(
                spec["optimization"].get("delay_residual_bias", -1.0)
            ),
            speed_reduction_bias=float(
                spec["optimization"].get("speed_reduction_bias", 0.0)
            ),
            delay_logit_temperature=float(
                spec["optimization"].get("delay_logit_temperature", 4.0)
            ),
            speed_logit_temperature=float(
                spec["optimization"].get("speed_logit_temperature", 1.0)
            ),
            causal_advantage_sequence_fraction=float(
                spec["optimization"].get("causal_advantage_sequence_fraction", 0.0)
            ),
            causal_countertrend_sequence_fraction=float(
                spec["optimization"].get("causal_countertrend_sequence_fraction", 0.0)
            ),
            counterfactual_incremental_cost=bool(
                spec["optimization"].get("counterfactual_incremental_cost", False)
            ),
            option_cost_auxiliary_scale=float(
                spec["optimization"].get("option_cost_auxiliary_scale", 0.0)
            ),
            causal_option_reward=bool(
                spec["optimization"].get("causal_option_reward", False)
            ),
            causal_option_advantage_scale=float(
                spec["optimization"].get("causal_option_advantage_scale", 4.0)
            ),
            detach_absolute_option_reward_for_actor=bool(
                spec["optimization"].get(
                    "detach_absolute_option_reward_for_actor", False
                )
            ),
            causal_preference_ranking_scale=float(
                spec["optimization"].get("causal_preference_ranking_scale", 0.0)
            ),
            causal_preference_temperature=float(
                spec["optimization"].get("causal_preference_temperature", 0.05)
            ),
            environment_winner_residual_anchor_scale=float(
                spec["optimization"].get(
                    "environment_winner_residual_anchor_scale", 0.0
                )
            ),
        )
    else:
        print("[v39] reused completed Actor phase", flush=True)
    incumbent_metrics, incumbent_paired_aggregate = _incumbent_control_evaluation(
        spec=spec,
        iteration_dir=iteration_dir,
        state=state,
        world_model_checkpoint=incumbent_world,
        actor_checkpoint=incumbent_actor,
    )
    incumbent_control_semantics_current = bool(
        incumbent_actor is not None
        and incumbent_world is not None
        and _checkpoint_uses_current_control_semantics(incumbent_actor)
        and _checkpoint_uses_current_control_semantics(incumbent_world)
    )
    if incumbent_metrics is None:
        incumbent_accepted = False
        incumbent_acceptance_checks: dict[str, bool] = {}
    else:
        incumbent_accepted, incumbent_acceptance_checks = stage_acceptance(
            int(spec["stage_id"]),
            incumbent_metrics,
            spec.get("acceptance"),
            paired_aggregate=incumbent_paired_aggregate,
        )
        incumbent_acceptance_checks["checkpoint_control_semantics_current"] = (
            incumbent_control_semantics_current
        )
        incumbent_accepted = bool(
            incumbent_accepted and incumbent_control_semantics_current
        )

    actor_candidates = [("imagined_best", actor_dir / "best_checkpoint")]
    if actor_run.get("initial_checkpoint"):
        actor_candidates.append(
            ("training_initial", Path(str(actor_run["initial_checkpoint"])))
        )
    actor_candidates.extend(
        (
            f"validation_{Path(str(checkpoint)).name}",
            Path(str(checkpoint)),
        )
        for checkpoint in actor_run.get("validation_checkpoints", ())
    )
    if int(spec["stage_id"]) >= 2:
        actor_candidates.append(("training_final", actor_dir / "final_checkpoint"))
    candidate_evaluations: list[dict[str, Any]] = []
    for label, candidate_checkpoint in actor_candidates:
        candidate_root = (
            iteration_dir
            if label == "imagined_best"
            else iteration_dir / "actor_candidates" / label
        )
        if int(spec["stage_id"]) >= 2:
            evaluation_summaries, paired_comparisons = _run_paired_evaluations(
                spec=spec,
                iteration_dir=candidate_root,
                world_model_checkpoint=world_checkpoint,
                actor_checkpoint=candidate_checkpoint,
            )
        else:
            paired_comparisons = []
            evaluation_summaries = []
            for repeat in range(int(spec["evaluation_repeats"])):
                for seed_value in spec["validation_seeds"]:
                    seed = int(seed_value)
                    episode_dir = (
                        candidate_root / "evaluation" / f"seed{seed}_repeat{repeat:02d}"
                    )
                    summary = _run_episode(
                        spec=spec,
                        episode_dir=episode_dir,
                        seed=seed,
                        repeat=repeat,
                        split="evaluation",
                        world_model_checkpoint=world_checkpoint,
                        actor_checkpoint=candidate_checkpoint,
                        exploration_std=0.0,
                        random_policy_seed=seed,
                    )
                    evaluation_summaries.append(summary)
        candidate_metrics = aggregate_v39_evaluation(evaluation_summaries)
        candidate_paired_aggregate = (
            aggregate_paired_matrix(paired_comparisons) if paired_comparisons else None
        )
        candidate_accepted, candidate_checks = stage_acceptance(
            int(spec["stage_id"]),
            candidate_metrics,
            spec.get("acceptance"),
            paired_aggregate=candidate_paired_aggregate,
        )
        candidate_control_semantics_current = bool(
            _checkpoint_uses_current_control_semantics(candidate_checkpoint)
            and _checkpoint_uses_current_control_semantics(world_checkpoint)
        )
        candidate_checks["checkpoint_control_semantics_current"] = (
            candidate_control_semantics_current
        )
        candidate_accepted = bool(
            candidate_accepted and candidate_control_semantics_current
        )
        candidate_promotion = select_v39_control_candidate(
            candidate=candidate_metrics,
            incumbent=incumbent_metrics,
            candidate_accepted=candidate_accepted,
            incumbent_accepted=incumbent_accepted,
            paired_safety_noninferior=(
                bool(
                    candidate_paired_aggregate.get(
                        "all_penetrations_safety_noninferior", False
                    )
                )
                if candidate_paired_aggregate is not None
                else None
            ),
            paired_efficiency_nonregression=(
                bool(candidate_paired_aggregate.get("all_pairs_no_regression", False))
                if candidate_paired_aggregate is not None
                else None
            ),
        )
        candidate_evaluations.append(
            {
                "label": label,
                "actor_checkpoint": candidate_checkpoint,
                "metrics": candidate_metrics,
                "paired_comparisons": paired_comparisons,
                "paired_aggregate": candidate_paired_aggregate,
                "accepted": candidate_accepted,
                "acceptance_checks": candidate_checks,
                "promotion": candidate_promotion,
            }
        )
        print(
            f"[v39] actor candidate={label} "
            f"score={candidate_metrics.score:.3f} "
            f"emergency={candidate_metrics.icv_emergency_deceleration_event_count} "
            f"promotable={candidate_promotion.promoted}",
            flush=True,
        )
    selected_candidate = _select_real_environment_actor_candidate(candidate_evaluations)
    training_resume_candidate = _select_training_resume_actor_candidate(
        candidate_evaluations
    )
    counterexample_candidate = _select_counterexample_actor_candidate(
        candidate_evaluations
    )
    actor_checkpoint = Path(selected_candidate["actor_checkpoint"])
    metrics = selected_candidate["metrics"]
    paired_comparisons = selected_candidate["paired_comparisons"]
    paired_aggregate = selected_candidate["paired_aggregate"]
    accepted = bool(selected_candidate["accepted"])
    acceptance_checks = dict(selected_candidate["acceptance_checks"])
    promotion = selected_candidate["promotion"]
    world_metrics = dict(world_run.get("best_validation_metrics", {}))
    actor_metrics = _actor_validation_metrics(
        actor_dir / "validation_history.csv", actor_checkpoint
    )
    reference_score = (
        float(state["best_score"]) if state.get("best_score") is not None else None
    )
    if incumbent_metrics is not None and (
        reference_score is None or incumbent_metrics.score > reference_score
    ):
        reference_score = incumbent_metrics.score
    decision = supervise_v39_plateau(
        metrics=metrics,
        previous_best_score=reference_score,
        previous_no_improvement_windows=int(state["no_improvement_windows"]),
        patience=int(spec["supervision"]["plateau_patience"]),
        minimum_score_improvement=float(
            spec["supervision"]["minimum_score_improvement"]
        ),
        collection_exploration_std=float(state["collection_exploration_std"]),
        world_model_updates=world_updates,
        actor_updates=int(state["actor_updates"]),
        world_model_metrics=world_metrics,
        actor_metrics=actor_metrics,
    )
    control_accepted = bool(accepted if promotion.promoted else incumbent_accepted)
    report = {
        "schema_version": "v39_online_iteration_report_v1",
        "stage_id": int(spec["stage_id"]),
        "stage_name": str(spec["stage_name"]),
        "iteration": iteration,
        "evaluation": asdict(metrics),
        "incumbent_evaluation": (
            asdict(incumbent_metrics) if incumbent_metrics is not None else None
        ),
        "candidate_promotion": asdict(promotion),
        "selected_actor_candidate": str(selected_candidate["label"]),
        "selected_training_resume_actor_candidate": (
            str(training_resume_candidate["label"])
            if training_resume_candidate is not None
            else None
        ),
        "selected_counterexample_actor_candidate": (
            str(counterexample_candidate["label"])
            if counterexample_candidate is not None
            else None
        ),
        "actor_candidate_evaluations": [
            {
                "label": str(row["label"]),
                "actor_checkpoint": str(Path(row["actor_checkpoint"]).resolve()),
                "evaluation": asdict(row["metrics"]),
                "paired_evaluation_aggregate": row["paired_aggregate"],
                "accepted": bool(row["accepted"]),
                "acceptance_checks": dict(row["acceptance_checks"]),
                "promotion": asdict(row["promotion"]),
            }
            for row in candidate_evaluations
        ],
        "accepted": control_accepted,
        "candidate_accepted": accepted,
        "acceptance_checks": acceptance_checks,
        "incumbent_accepted": incumbent_accepted,
        "incumbent_checkpoint_control_semantics_current": (
            incumbent_control_semantics_current
        ),
        "incumbent_acceptance_checks": incumbent_acceptance_checks,
        "plateau_supervision": asdict(decision),
        "world_model_run": world_run,
        "actor_run": actor_run,
        "replay_manifest": corpus,
        "policy_failures_are_training_data": True,
        "teacher_action_count": 0,
        "behavior_cloning_enabled": False,
        "projected_action_nll_enabled": False,
        "fixed_validation_seeds": list(spec["validation_seeds"]),
        "paired_evaluation_aggregate": paired_aggregate,
        "incumbent_paired_evaluation_aggregate": (incumbent_paired_aggregate),
        "paired_evaluation_report_count": len(paired_comparisons),
        "rejected_candidate_counterexample_collection_used": (
            use_counterexample_collection
        ),
        "teacher_free_random_exploration_episode_count": sum(
            row["policy_role"] == "teacher_free_random_feasible_set_exploration"
            for row in collection_rows
        ),
        "teacher_free_random_validation_episode_count": sum(
            row["policy_role"] == "teacher_free_random_feasible_set_validation"
            for row in collection_rows
        ),
    }
    _write_json(iteration_dir / "iteration_report.json", report)
    write_v39_diagnosis(
        iteration_dir / "diagnosis.json",
        iteration=iteration,
        stage_id=int(spec["stage_id"]),
        decision=decision,
    )

    state["iteration"] = iteration + 1
    state["replay_sources"] = [
        {"replay_path": str(path.resolve()), "manifest_path": str(manifest.resolve())}
        for path, manifest in source_rows
    ]
    state["replay_corpus"] = str(corpus_dir.resolve())
    state["world_model_resume_checkpoint"] = str(world_checkpoint.resolve())
    state["training_world_model_checkpoint"] = str(world_checkpoint.resolve())
    state.pop("counterexample_world_model_checkpoint", None)
    state.pop("counterexample_actor_checkpoint", None)
    if promotion.promoted:
        # Resume from the exact Actor that passed real-environment evaluation.
        # The unevaluated final optimizer step may already have drifted away
        # from this selected checkpoint.
        state["actor_resume_checkpoint"] = str(actor_checkpoint.resolve())
        state["training_actor_checkpoint"] = str(actor_checkpoint.resolve())
        state["control_world_model_checkpoint"] = str(world_checkpoint.resolve())
        state["control_actor_checkpoint"] = str(actor_checkpoint.resolve())
        state["deployment_checkpoint_available"] = True
        state.pop("deployment_block_reason", None)
        state["control_evaluation"] = asdict(metrics)
        state["control_evaluation_world_model_checkpoint"] = str(
            world_checkpoint.resolve()
        )
        state["control_evaluation_actor_checkpoint"] = str(actor_checkpoint.resolve())
        if paired_aggregate is not None:
            state["control_paired_evaluation_aggregate"] = paired_aggregate
        else:
            state.pop("control_paired_evaluation_aggregate", None)
    else:
        if incumbent_world is None or incumbent_actor is None:
            # A fresh run can legitimately fail its first strict paired gate.
            # There is no validated deployment to roll back to in that case:
            # retain the candidate only as training evidence and make the
            # absence of a deployable model explicit in the state file.
            for key in (
                "control_world_model_checkpoint",
                "control_actor_checkpoint",
                "control_evaluation",
                "control_evaluation_world_model_checkpoint",
                "control_evaluation_actor_checkpoint",
                "control_paired_evaluation_aggregate",
                "accepted_checkpoint",
                "accepted_paired_evaluation_aggregate",
            ):
                state.pop(key, None)
            state["counterexample_world_model_checkpoint"] = str(
                world_checkpoint.resolve()
            )
            training_candidate = (
                training_resume_candidate
                if training_resume_candidate is not None
                else selected_candidate
            )
            training_actor = Path(training_candidate["actor_checkpoint"])
            state["actor_resume_checkpoint"] = str(training_actor.resolve())
            state["training_actor_checkpoint"] = str(training_actor.resolve())
            state["counterexample_actor_checkpoint"] = str(training_actor.resolve())
            state["deployment_checkpoint_available"] = False
            state["deployment_block_reason"] = (
                "initial_candidate_failed_stage_acceptance"
            )
        else:
            # Deployment remains on the validated incumbent. Training
            # continuation is deliberately separate: a real-SUMO-safe
            # candidate that is closer to the stage gates may keep learning
            # even when strict tail-efficiency promotion checks have not
            # passed yet.
            state["control_world_model_checkpoint"] = str(incumbent_world.resolve())
            state["control_actor_checkpoint"] = str(incumbent_actor.resolve())
            if incumbent_metrics is None:
                raise RuntimeError("v39 incumbent fixed evaluation is missing.")
            state["control_evaluation"] = asdict(incumbent_metrics)
            state["control_evaluation_world_model_checkpoint"] = str(
                incumbent_world.resolve()
            )
            state["control_evaluation_actor_checkpoint"] = str(
                incumbent_actor.resolve()
            )
            if incumbent_paired_aggregate is not None:
                state["control_paired_evaluation_aggregate"] = (
                    incumbent_paired_aggregate
                )
            else:
                state.pop("control_paired_evaluation_aggregate", None)
            state["counterexample_world_model_checkpoint"] = str(
                world_checkpoint.resolve()
            )
            if training_resume_candidate is not None:
                training_actor = Path(training_resume_candidate["actor_checkpoint"])
                state["actor_resume_checkpoint"] = str(training_actor.resolve())
                state["training_actor_checkpoint"] = str(training_actor.resolve())
            else:
                state["actor_resume_checkpoint"] = str(incumbent_actor.resolve())
                state.pop("training_actor_checkpoint", None)
            counterexample_actor = Path(
                (
                    counterexample_candidate
                    if counterexample_candidate is not None
                    else training_resume_candidate
                    if training_resume_candidate is not None
                    else selected_candidate
                )["actor_checkpoint"]
            )
            state["counterexample_actor_checkpoint"] = str(
                counterexample_actor.resolve()
            )
    state["best_score"] = decision.best_score
    state["no_improvement_windows"] = decision.no_improvement_windows
    state["collection_exploration_std"] = decision.next_collection_exploration_std
    state["world_model_updates"] = decision.next_world_model_updates
    state["actor_updates"] = decision.next_actor_updates
    state["latest_report"] = str((iteration_dir / "iteration_report.json").resolve())
    state["latest_diagnosis_code"] = decision.diagnosis_code
    state["latest_candidate_promotion"] = asdict(promotion)
    state.pop("engineering_failure", None)
    state["status"] = "accepted" if control_accepted else "training"
    if control_accepted:
        accepted_world = world_checkpoint if promotion.promoted else incumbent_world
        accepted_actor = actor_checkpoint if promotion.promoted else incumbent_actor
        if accepted_world is None or accepted_actor is None:
            raise RuntimeError("v39 accepted control checkpoint pair is incomplete.")
        state["accepted_checkpoint"] = {
            "world_model": str(accepted_world.resolve()),
            "actor": str(accepted_actor.resolve()),
        }
        accepted_paired = (
            paired_aggregate if promotion.promoted else incumbent_paired_aggregate
        )
        if accepted_paired is not None:
            state["accepted_paired_evaluation_aggregate"] = accepted_paired
    paired_no_regression = (
        paired_aggregate.get("all_pairs_no_regression")
        if paired_aggregate is not None
        else None
    )
    print(
        f"[v39] evaluation score={metrics.score:.3f} "
        f"completion={metrics.completion_rate:.3f} "
        f"wait={metrics.average_waiting_time:.3f}s "
        f"safety_events={metrics.critical_control_encounter_count} "
        f"accepted={control_accepted} promoted={promotion.promoted} "
        f"paired_no_regression={paired_no_regression} "
        f"supervision={decision.diagnosis_code}",
        flush=True,
    )


def _record_world_model_validation_rejection(
    *,
    spec: Mapping[str, Any],
    output: Path,
    state: dict[str, Any],
    iteration: int,
    iteration_dir: Path,
    corpus: Mapping[str, Any],
    world_run: Mapping[str, Any],
) -> None:
    """Retain failed-model experience and continue with the validated pair."""

    if _world_model_run_ready_for_actor(world_run):
        raise ValueError("A downstream-ready World Model cannot be rejected.")
    raw_sources = corpus.get("sources", ())
    if not isinstance(raw_sources, list) or not raw_sources:
        raise ValueError("Rejected World Model corpus has no auditable sources.")
    replay_sources = [
        {
            "replay_path": str(Path(str(row["replay_path"])).resolve()),
            "manifest_path": str(Path(str(row["manifest_path"])).resolve()),
        }
        for row in raw_sources
        if isinstance(row, Mapping)
        and row.get("replay_path")
        and row.get("manifest_path")
    ]
    if len(replay_sources) != len(raw_sources):
        raise ValueError("Rejected World Model corpus sources are malformed.")

    diagnosis_code = "world_model_causal_validation_failed"
    report_path = iteration_dir / "iteration_report.json"
    diagnosis_path = iteration_dir / "diagnosis.json"
    report = {
        "schema_version": "v39_world_model_validation_rejection_report_v1",
        "stage_id": int(spec["stage_id"]),
        "stage_name": str(spec["stage_name"]),
        "iteration": int(iteration),
        "accepted": False,
        "candidate_accepted": False,
        "phase": "world_model_validation",
        "diagnosis_code": diagnosis_code,
        "recovery_action": (
            "retain_replay_keep_training_pair_and_collect_more_experience"
        ),
        "world_model_run": dict(world_run),
        "replay_manifest": dict(corpus),
        "teacher_action_count": 0,
        "behavior_cloning_enabled": False,
        "projected_action_nll_enabled": False,
    }
    diagnosis = {
        "schema_version": "v39_world_model_validation_rejection_v1",
        "stage_id": int(spec["stage_id"]),
        "iteration": int(iteration),
        "diagnosis_code": diagnosis_code,
        "reason": WORLD_MODEL_ACTOR_GATE_MESSAGE,
        "best_step": world_run.get("best_step"),
        "start_step": world_run.get("start_step"),
        "causal_option_best_improved": world_run.get("causal_option_best_improved"),
        "replay_episode_count": corpus.get("episode_count"),
        "replay_transition_count": corpus.get("transition_count"),
        "recovery_action": report["recovery_action"],
    }
    _write_json(report_path, report)
    _write_json(diagnosis_path, diagnosis)

    state["iteration"] = int(iteration) + 1
    state["replay_sources"] = replay_sources
    state["replay_corpus"] = str((iteration_dir / "replay_corpus").resolve())
    state["latest_report"] = str(report_path.resolve())
    state["latest_diagnosis_code"] = diagnosis_code
    state["no_improvement_windows"] = int(state.get("no_improvement_windows", 0)) + 1
    state["world_model_validation_rejection_count"] = (
        int(state.get("world_model_validation_rejection_count", 0)) + 1
    )
    state["rejected_world_model_checkpoint"] = str(
        (iteration_dir / "world_model" / "final_checkpoint").resolve()
    )
    # A failed adaptation must not collapse the learning state back to the
    # deployed incumbent.  Deployment and training checkpoints have different
    # contracts: control stays on the last real-SUMO-promoted pair, while the
    # next World Model update resumes from the last downstream-ready training
    # model.  The rejected final parameters are retained for diagnosis only.
    training_world = state.get("training_world_model_checkpoint") or state.get(
        "world_model_resume_checkpoint"
    )
    training_actor = state.get("training_actor_checkpoint") or state.get(
        "actor_resume_checkpoint"
    )
    control_world = state.get("control_world_model_checkpoint")
    control_actor = state.get("control_actor_checkpoint")
    if training_world or control_world:
        selected_world = str(training_world or control_world)
        state["training_world_model_checkpoint"] = selected_world
        state["world_model_resume_checkpoint"] = selected_world
    if training_actor or control_actor:
        selected_actor = str(training_actor or control_actor)
        state["training_actor_checkpoint"] = selected_actor
        state["actor_resume_checkpoint"] = selected_actor
    state.pop("counterexample_world_model_checkpoint", None)
    state.pop("counterexample_actor_checkpoint", None)
    state.pop("engineering_failure", None)
    state["status"] = "training"
    print(
        f"[v39] World Model rejected by causal validation; retained "
        f"episodes={corpus.get('episode_count')} "
        f"transitions={corpus.get('transition_count')}; kept training source "
        "and deployed control unchanged",
        flush=True,
    )


def _recover_completed_world_model_validation_rejection(
    *,
    spec: Mapping[str, Any],
    output: Path,
    state: dict[str, Any],
) -> bool:
    """Migrate the former RuntimeError representation into a learning event."""

    failure = state.get("engineering_failure")
    if (
        state.get("status") != "engineering_failure"
        or not isinstance(failure, Mapping)
        or str(failure.get("message", "")) != WORLD_MODEL_ACTOR_GATE_MESSAGE
    ):
        return False
    iteration = int(state["iteration"])
    iteration_dir = Path(output) / f"iteration_{iteration:04d}"
    world_manifest_path = iteration_dir / "world_model" / "run_manifest.json"
    corpus_manifest_path = iteration_dir / "replay_corpus" / "manifest.json"
    if not world_manifest_path.is_file() or not corpus_manifest_path.is_file():
        return False
    world_run = _read_json(world_manifest_path)
    corpus = _read_json(corpus_manifest_path)
    if (
        int(world_run.get("completed_updates", -1))
        != int(state.get("world_model_updates", -2))
        or _world_model_run_ready_for_actor(world_run)
        or str(world_run.get("training_replay_sha256", ""))
        != str(corpus.get("replay_sha256", ""))
        or not _world_model_run_matches_optimization(
            world_run, spec.get("optimization", {})
        )
    ):
        return False
    _record_world_model_validation_rejection(
        spec=spec,
        output=output,
        state=state,
        iteration=iteration,
        iteration_dir=iteration_dir,
        corpus=corpus,
        world_run=world_run,
    )
    return True


def _recover_reclassified_world_model_validation_rejection(
    *,
    spec: Mapping[str, Any],
    output: Path,
    state: dict[str, Any],
) -> bool:
    """Resume a persisted World candidate after a corrected validation gate.

    A rejected iteration has already appended its episodes to ``replay_sources``.
    Rewinding without removing those rows would merge every episode twice. The
    original report and checkpoints remain untouched; the recovery record makes
    the gate reclassification explicit, and reusable-phase checks verify hashes.
    """

    if (
        state.get("status") != "training"
        or state.get("latest_diagnosis_code") != "world_model_causal_validation_failed"
    ):
        return False
    rejected_iteration = int(state.get("iteration", 0)) - 1
    if rejected_iteration < 0:
        return False
    iteration_dir = Path(output) / f"iteration_{rejected_iteration:04d}"
    world_manifest_path = iteration_dir / "world_model" / "run_manifest.json"
    corpus_manifest_path = iteration_dir / "replay_corpus" / "manifest.json"
    if not world_manifest_path.is_file() or not corpus_manifest_path.is_file():
        return False
    world_run = _read_json(world_manifest_path)
    corpus = _read_json(corpus_manifest_path)
    if (
        int(world_run.get("completed_updates", -1))
        != int(state.get("world_model_updates", -2))
        or str(world_run.get("training_replay_sha256", ""))
        != str(corpus.get("replay_sha256", ""))
        or not _world_model_run_matches_optimization(
            world_run, spec.get("optimization", {})
        )
        or not _world_model_run_ready_for_actor(world_run)
    ):
        return False

    resolved_iteration_dir = iteration_dir.resolve()
    replay_sources = [
        row
        for row in state.get("replay_sources", ())
        if not Path(str(row.get("manifest_path", "")))
        .resolve()
        .is_relative_to(resolved_iteration_dir)
    ]
    removed_source_count = len(state.get("replay_sources", ())) - len(replay_sources)
    expected_removed = int(spec["episodes_per_seed"]) * (
        len(spec["train_seeds"]) + len(spec["validation_seeds"])
    )
    if removed_source_count != expected_removed:
        raise RuntimeError(
            "World-gate recovery could not isolate the rejected iteration's "
            f"Replay sources: removed={removed_source_count} expected={expected_removed}."
        )

    recovery = {
        "schema_version": "v39_world_model_gate_reclassification_v1",
        "stage_id": int(spec["stage_id"]),
        "iteration": rejected_iteration,
        "previous_diagnosis_code": state["latest_diagnosis_code"],
        "reason": (
            "independent_holdout_recertified_actor_imagination_transfer"
            if actor_imagination_holdout_recertification_admissible(world_run)
            else "post_update_causal_candidate_takes_precedence_over_valid_"
            "source_transfer_fallback"
        ),
        "world_model_checkpoint": str(
            (iteration_dir / "world_model" / "best_checkpoint").resolve()
        ),
        "world_model_best_step": int(world_run["best_step"]),
        "causal_option_best_improved": bool(
            world_run.get("causal_option_best_improved")
        ),
        "independent_holdout_recertification_approved": bool(
            actor_imagination_holdout_recertification_admissible(world_run)
        ),
        "removed_replay_source_count_before_reuse": removed_source_count,
        "original_rejection_report_preserved": str(
            (iteration_dir / "iteration_report.json").resolve()
        ),
    }
    _write_json(iteration_dir / "world_model_gate_reclassification.json", recovery)
    state["iteration"] = rejected_iteration
    state["replay_sources"] = replay_sources
    previous_corpus = (
        Path(output) / f"iteration_{rejected_iteration - 1:04d}" / "replay_corpus"
    )
    state["replay_corpus"] = str(previous_corpus.resolve())
    state["latest_diagnosis_code"] = "world_model_gate_reclassified_for_resume"
    state["no_improvement_windows"] = max(
        0, int(state.get("no_improvement_windows", 0)) - 1
    )
    state["world_model_validation_rejection_count"] = max(
        0, int(state.get("world_model_validation_rejection_count", 0)) - 1
    )
    state.pop("rejected_world_model_checkpoint", None)
    return True


def _recover_rejected_world_model_optimization_change(
    *,
    spec: Mapping[str, Any],
    output: Path,
    state: dict[str, Any],
) -> bool:
    """Retry the rejected corpus once after a versioned optimizer-scope change."""

    if (
        state.get("status") != "training"
        or state.get("latest_diagnosis_code") != "world_model_causal_validation_failed"
    ):
        return False
    rejected_iteration = int(state.get("iteration", 0)) - 1
    if rejected_iteration < 0:
        return False
    iteration_dir = Path(output) / f"iteration_{rejected_iteration:04d}"
    world_manifest_path = iteration_dir / "world_model" / "run_manifest.json"
    corpus_manifest_path = iteration_dir / "replay_corpus" / "manifest.json"
    if not world_manifest_path.is_file() or not corpus_manifest_path.is_file():
        return False
    world_run = _read_json(world_manifest_path)
    corpus = _read_json(corpus_manifest_path)
    optimization = spec.get("optimization", {})
    configured_updates = int(optimization.get("world_model_updates", 0))
    optimization_changed = bool(
        configured_updates > 0
        and (
            int(world_run.get("completed_updates", -1)) != configured_updates
            or not _world_model_run_matches_optimization(world_run, optimization)
        )
    )
    if not optimization_changed:
        return False
    if str(world_run.get("training_replay_sha256", "")) != str(
        corpus.get("replay_sha256", "")
    ):
        raise RuntimeError(
            "World Model optimization recovery found a Replay hash mismatch."
        )

    resolved_iteration_dir = iteration_dir.resolve()
    all_sources = state.get("replay_sources", ())
    replay_sources = [
        row
        for row in all_sources
        if not Path(str(row.get("manifest_path", "")))
        .resolve()
        .is_relative_to(resolved_iteration_dir)
    ]
    removed_source_count = len(all_sources) - len(replay_sources)
    expected_removed = int(spec["episodes_per_seed"]) * (
        len(spec["train_seeds"]) + len(spec["validation_seeds"])
    )
    if removed_source_count != expected_removed:
        raise RuntimeError(
            "World Model optimization recovery could not isolate the rejected "
            f"iteration Replay: removed={removed_source_count} "
            f"expected={expected_removed}."
        )

    recovery = {
        "schema_version": "v39_world_model_optimization_recovery_v1",
        "stage_id": int(spec["stage_id"]),
        "iteration": rejected_iteration,
        "reason": "causal_validation_failed_under_superseded_optimizer_scope",
        "previous_completed_updates": int(world_run.get("completed_updates", -1)),
        "configured_updates": configured_updates,
        "previous_actor_calibration_heads_only_updates": bool(
            world_run.get("actor_calibration_heads_only_updates", False)
        ),
        "configured_actor_calibration_heads_only_updates": bool(
            optimization.get("actor_calibration_heads_only_updates", False)
        ),
        "previous_reward_action_calibration_only_updates": bool(
            world_run.get("reward_action_calibration_only_updates", False)
        ),
        "configured_reward_action_calibration_only_updates": bool(
            optimization.get("reward_action_calibration_only_updates", False)
        ),
        "previous_reward_head_only_updates": bool(
            world_run.get("reward_head_only_updates", False)
        ),
        "configured_reward_head_only_updates": bool(
            optimization.get("reward_head_only_updates", False)
        ),
        "training_replay_sha256": str(corpus.get("replay_sha256", "")),
        "removed_replay_source_count_before_reuse": removed_source_count,
        "collection_reuse_required": True,
    }
    _write_json(iteration_dir / "world_model_optimization_recovery.json", recovery)
    state["iteration"] = rejected_iteration
    state["replay_sources"] = replay_sources
    previous_corpus = (
        Path(output) / f"iteration_{rejected_iteration - 1:04d}" / "replay_corpus"
    )
    state["replay_corpus"] = (
        str(previous_corpus.resolve()) if rejected_iteration > 0 else None
    )
    state["world_model_updates"] = configured_updates
    state["latest_diagnosis_code"] = "world_model_retrain_after_optimization_change"
    state["world_model_optimization_recovery_count"] = (
        int(state.get("world_model_optimization_recovery_count", 0)) + 1
    )
    state.pop("rejected_world_model_checkpoint", None)
    return True


def _run_paired_evaluations(
    *,
    spec: Mapping[str, Any],
    iteration_dir: Path,
    world_model_checkpoint: Path,
    actor_checkpoint: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Evaluate a candidate against SUMO native on byte-identical demand."""

    summaries: list[dict[str, Any]] = []
    comparisons: list[dict[str, Any]] = []
    stage_id = int(spec["stage_id"])
    target_flow = float(spec["episode"]["target_vehicles_per_hour"])
    penetration = float(spec["episode"]["icv_penetration"])
    for repeat in range(int(spec["evaluation_repeats"])):
        for seed_value in spec["validation_seeds"]:
            seed = int(seed_value)
            pair_dir = (
                iteration_dir / "paired_evaluation" / f"seed{seed}_repeat{repeat:02d}"
            )
            base_path = _write_episode_config(
                spec=spec,
                path=pair_dir / "paired_base.yaml",
                episode_dir=pair_dir / "base_placeholder",
                seed=seed,
                repeat=repeat,
                split="paired_evaluation",
            )

            def provider(
                runtime_dir: Path,
                pair_penetration: float,
                pair_seed: int,
                _config_path: Path,
            ):
                policy = V39DreamerPolicyBackend(
                    world_model_checkpoint=world_model_checkpoint,
                    actor_checkpoint=actor_checkpoint,
                    exploration_standard_deviation=0.0,
                    seed=pair_seed,
                    allow_development_checkpoints=True,
                    allow_compatible_control_transfer=True,
                )
                replay_config = V39ReplayConfig(
                    seed=pair_seed,
                    scenario_id=(
                        f"v39_stage{stage_id}_paired_{runtime_dir.parent.name}"
                    ),
                    curriculum_stage_id=stage_id,
                    icv_penetration=pair_penetration,
                    target_vehicles_per_hour=target_flow,
                )

                def controller_factory(**kwargs: Any) -> V39ModelDrivenController:
                    vlm_provider, diffusion_provider = build_v39_optional_providers(
                        coordination=kwargs["rule_config"].get("coordination", {}),
                        output_dir=runtime_dir / "system2",
                        project_root=ROOT,
                        policy_backend=policy,
                        movement_map=kwargs["movement_map"],
                        conflict_matrix=kwargs["conflict_matrix"],
                        phase_library=kwargs["phase_library"],
                        junction_center=_joint_junction_center(
                            kwargs["movement_map"]
                        ),
                    )
                    return V39ModelDrivenController(
                        **kwargs,
                        policy_backend=policy,
                        replay_config=replay_config,
                        vlm_guidance_provider=vlm_provider,
                        diffusion_risk_provider=diffusion_provider,
                    )

                return controller_factory

            comparison = _reusable_paired_comparison(
                pair_dir,
                seed=seed,
                target_flow=target_flow,
                penetration=penetration,
                world_model_checkpoint=world_model_checkpoint,
                actor_checkpoint=actor_checkpoint,
            )
            reused = comparison is not None
            if comparison is None:
                comparison = run_paired_penetration_episode(
                    project_root=ROOT,
                    base_config_path=base_path,
                    output_dir=pair_dir,
                    seed=seed,
                    controller_factory_provider=provider,
                )
            comparisons.append(comparison)
            summaries.append(_read_json(Path(comparison["controlled_episode_summary"])))
            delta = comparison["paired_delta"]["icv"]
            safety_gates = comparison["supervision_gates"]
            safety_noninferior = all(
                bool(safety_gates.get(key, False))
                for key in (
                    "collision_noninferiority",
                    "teleport_noninferiority",
                    "critical_conflict_noninferiority",
                    "emergency_braking_noninferiority",
                    "trajectory_emergency_deceleration_noninferiority",
                    "control_relevant_overlap_free",
                )
            )
            print(
                f"[v39] paired seed={seed} repeat={repeat}: "
                f"wait_delta={delta['mean_waiting_time_delta_seconds']:.3f}s "
                f"time_loss_delta={delta['mean_time_loss_delta_seconds']:.3f}s "
                f"safety_noninferior={safety_noninferior} reused={reused}",
                flush=True,
            )
    if any(
        abs(float(row["pair_contract"]["target_icv_penetration"]) - penetration)
        > 1.0e-9
        for row in comparisons
    ):
        raise RuntimeError("v39 paired evaluation penetration contract changed.")
    return summaries, comparisons


def _incumbent_control_evaluation(
    *,
    spec: Mapping[str, Any],
    iteration_dir: Path,
    state: Mapping[str, Any],
    world_model_checkpoint: Path | None,
    actor_checkpoint: Path | None,
) -> tuple[V39EvaluationMetrics | None, dict[str, Any] | None]:
    """Use only fixed, exact-route evidence for incumbent comparisons."""

    if world_model_checkpoint is None or actor_checkpoint is None:
        return None, None
    stored_metrics = state.get("control_evaluation")
    stored_paired = state.get("control_paired_evaluation_aggregate")
    stored_world = state.get("control_evaluation_world_model_checkpoint")
    stored_actor = state.get("control_evaluation_actor_checkpoint")
    if (
        isinstance(stored_metrics, Mapping)
        and isinstance(stored_paired, Mapping)
        and stored_world
        and stored_actor
        and Path(str(stored_world)).resolve() == world_model_checkpoint.resolve()
        and Path(str(stored_actor)).resolve() == actor_checkpoint.resolve()
    ):
        return V39EvaluationMetrics(**stored_metrics), dict(stored_paired)

    summaries, comparisons = _run_paired_evaluations(
        spec=spec,
        iteration_dir=iteration_dir / "incumbent_control",
        world_model_checkpoint=world_model_checkpoint,
        actor_checkpoint=actor_checkpoint,
    )
    return aggregate_v39_evaluation(summaries), aggregate_paired_matrix(comparisons)


def _reusable_world_model_run(
    world_dir: Path,
    *,
    expected_updates: int,
    replay_sha256: str,
    optimization: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    manifest_path = Path(world_dir) / "run_manifest.json"
    checkpoint_dir = Path(world_dir) / "best_checkpoint"
    checkpoint_manifest_path = checkpoint_dir / "manifest.json"
    if not (
        manifest_path.is_file()
        and (checkpoint_dir / "checkpoint.pkl").is_file()
        and checkpoint_manifest_path.is_file()
    ):
        return None
    run = _read_json(manifest_path)
    checkpoint = _read_json(checkpoint_manifest_path)
    if (
        int(run.get("completed_updates", -1)) != int(expected_updates)
        or str(run.get("training_replay_sha256", "")) != replay_sha256
        or str(checkpoint.get("replay_sha256", "")) != replay_sha256
        or str(checkpoint.get("checkpoint_sha256", ""))
        != str(run.get("best_checkpoint", {}).get("checkpoint_sha256", ""))
        or not isinstance(run.get("best_validation_metrics"), Mapping)
        or not _world_model_run_matches_optimization(run, optimization or {})
        or not _world_model_run_ready_for_actor(run)
    ):
        return None
    return run


def _world_model_run_matches_optimization(
    run: Mapping[str, Any], optimization: Mapping[str, Any]
) -> bool:
    """Require persisted World semantics to match every explicit stage setting."""

    key_map = {
        "world_model_learning_rate": "model_learning_rate",
        "active_reward_loss_weight": "active_reward_loss_weight",
        "safety_event_reward_loss_weight": "safety_event_reward_loss_weight",
        "positive_cost_loss_weight": "positive_cost_loss_weight",
        "adaptive_positive_cost_field_weighting": (
            "adaptive_positive_cost_field_weighting"
        ),
        "active_cost_loss_weight": "active_cost_loss_weight",
        "cost_head_only_updates": "cost_head_only_updates",
        "option_cost_head_only_updates": "option_cost_head_only_updates",
        "reward_option_heads_only_updates": "reward_option_heads_only_updates",
        "reward_semantics_heads_only_updates": ("reward_semantics_heads_only_updates"),
        "reward_head_only_updates": "reward_head_only_updates",
        "causal_option_heads_only_updates": "causal_option_heads_only_updates",
        "actor_prediction_heads_only_updates": "actor_prediction_heads_only_updates",
        "actor_calibration_heads_only_updates": (
            "actor_calibration_heads_only_updates"
        ),
        "reward_action_calibration_only_updates": (
            "reward_action_calibration_only_updates"
        ),
        "option_reward_head_only_updates": "option_reward_head_only_updates",
        "reward_cost_heads_only_updates": "reward_cost_heads_only_updates",
        "dynamics_reward_only_updates": "dynamics_reward_only_updates",
        "reward_action_conditioned": "reward_action_conditioned",
        "cost_action_conditioned": "cost_action_conditioned",
        "transition_action_interaction": "transition_action_interaction",
        "transition_action_architecture": "transition_action_architecture",
        "transition_action_head_outscale": "transition_action_head_outscale",
        "transition_reward_head_output": "transition_reward_head_output",
        "cost_hurdle_head": "cost_hurdle_head",
        "optimizer_reset_contract_version": "optimizer_reset_contract_version",
        "maximum_online_reward_loss_ratio": ("maximum_online_reward_loss_ratio"),
        "safety_validation_contract_version": ("safety_validation_contract_version"),
        "option_cost_head": "option_cost_head",
        "option_cost_state_conditioned": "option_cost_state_conditioned",
        "option_reward_head": "option_reward_head",
        "option_advantage_head": "option_advantage_head",
        "option_advantage_loss_weight": "option_advantage_loss_weight",
        "option_action_semantic_canonicalization": (
            "option_action_semantic_canonicalization"
        ),
        "option_state_action_interaction": "option_state_action_interaction",
        "option_advantage_causal_focus_loss_weight": (
            "option_advantage_causal_focus_loss_weight"
        ),
    }
    for optimization_key, run_key in key_map.items():
        if optimization_key not in optimization:
            continue
        expected = optimization[optimization_key]
        actual = run.get(run_key)
        if isinstance(expected, bool):
            if not isinstance(actual, bool) or actual is not expected:
                return False
        elif isinstance(expected, (int, float)):
            try:
                if not math.isclose(
                    float(actual), float(expected), rel_tol=0.0, abs_tol=1.0e-12
                ):
                    return False
            except (TypeError, ValueError):
                return False
        elif actual != expected:
            return False

    sampling = run.get("safety_priority_sampling_contract")
    sampling_map = {
        "safety_priority_fraction": "requested_training_fraction",
        "active_action_priority_fraction": (
            "requested_active_action_training_fraction"
        ),
        "causal_countertrend_priority_fraction": (
            "requested_causal_countertrend_training_fraction"
        ),
        "causal_boundary_priority_fraction": (
            "requested_causal_boundary_training_fraction"
        ),
    }
    for optimization_key, run_key in sampling_map.items():
        if optimization_key not in optimization:
            continue
        if not isinstance(sampling, Mapping):
            return False
        try:
            matches = math.isclose(
                float(sampling.get(run_key)),
                float(optimization[optimization_key]),
                rel_tol=0.0,
                abs_tol=1.0e-12,
            )
        except (TypeError, ValueError):
            return False
        if not matches:
            return False
    return True


def _world_model_run_ready_for_actor(run: Mapping[str, Any]) -> bool:
    """Reject an initial/reset prediction head masquerading as the best model."""

    try:
        start_step = int(run["start_step"])
        best_step = int(run["best_step"])
    except (KeyError, TypeError, ValueError):
        return False
    if run.get("all_hard_errors_zero") is not True:
        return False
    validation_metrics = (
        run.get("best_validation_metrics")
        if best_step > start_step
        else run.get("initial_validation")
    )
    include_option_metrics = bool(
        run.get("option_head_metrics_selected_for_actor", True)
    )
    include_safety_priority_metrics = bool(
        float(
            run.get("safety_priority_sampling_contract", {}).get(
                "requested_training_fraction", 1.0
            )
        )
        > 0.0
    )
    if not isinstance(validation_metrics, Mapping) or not (
        actor_imagination_transfer_baseline_admissible(
            validation_metrics,
            include_safety_priority_metrics=include_safety_priority_metrics,
            include_option_metrics=include_option_metrics,
        )
    ):
        return False
    selection_contract = str(run.get("checkpoint_selection_contract", ""))
    if best_step > start_step and run.get("best_checkpoint_post_update") is True:
        if selection_contract.startswith("matched_option_advantage"):
            return run.get("causal_option_best_improved") is True
        # Action-conditioned reward calibration deliberately freezes the RSSM
        # dynamics and safety-cost base.  In this mode the aggregate validation
        # loss can stay flat while the sparse active-reward head improves enough
        # for a causal Actor transfer.  Accept that transfer only with an
        # independent active-row gate and a dense corpus; real-SUMO paired
        # evaluation remains the deployment authority.
        if selection_contract.startswith(
            "action_conditioned_reward_calibration_with_frozen_dynamics_and_cost"
        ):
            active_rows = int(run.get("validation_unique_active_reward_row_count", 0))
            if (
                run.get("best_validation_active_reward_calibration_acceptable") is True
                and run.get(
                    "best_validation_active_reward_calibration_improved_at_least_half_percent"
                )
                is True
                and active_rows >= 96
                and run.get("best_reward_base_parameter_hash")
                == run.get("initial_reward_base_parameter_hash")
                and run.get("best_cost_parameter_hash")
                == run.get("initial_cost_parameter_hash")
                and run.get("all_hard_errors_zero") is True
            ):
                return True
        return run.get("best_validation_improved_at_least_half_percent") is True
    if actor_imagination_holdout_recertification_admissible(run):
        return True
    if run.get("causal_option_transfer_approved") is True:
        return bool(
            best_step == start_step
            and run.get("best_checkpoint_post_update") is False
            and run.get("resume_source_causal_approved") is True
            and run.get("initial_checkpoint_was_structurally_untrained") is False
        )
    # A conflict-rich stage may begin with no matched option interventions.
    # Permit the Actor to consume a proven RSSM parameter transfer in that
    # case; strict real-SUMO paired gates still decide whether it can deploy.
    if run.get("model_parameter_transfer_contract") == (
        V39_MODEL_PARAMETER_TRANSFER_CONTRACT
    ):
        return bool(
            best_step == start_step
            and run.get("best_checkpoint_post_update") is False
            and run.get("initial_checkpoint_was_structurally_untrained") is False
            and run.get("all_hard_errors_zero") is True
            and isinstance(validation_metrics, Mapping)
            and actor_imagination_transfer_baseline_admissible(
                validation_metrics,
                include_safety_priority_metrics=include_safety_priority_metrics,
                include_option_metrics=include_option_metrics,
            )
        )
    # The current teacher-free Actor does not consume matched option-advantage
    # labels.  A source model that already won a causal gate may therefore be
    # retained when its RSSM reward/cost heads remain usable on the enlarged
    # held-out corpus, even if diagnostic option pairs are not Actor-eligible.
    migrations = (
        "reward_action_conditioning_migrated",
        "reward_semantics_migrated",
        "cost_action_conditioning_migrated",
        "cost_hurdle_head_migrated",
        "option_cost_head_migrated",
        "option_reward_head_migrated",
        "option_advantage_head_migrated",
        "option_reward_target_migrated",
        "option_reward_action_scale_migrated",
        "option_action_semantics_migrated",
        "option_interaction_head_migrated",
        "option_advantage_target_migrated",
        "transition_action_interaction_migrated",
    )
    initial = run.get("initial_validation")
    return bool(
        best_step == start_step
        and run.get("best_checkpoint_post_update") is False
        and run.get("resume_source_causal_approved") is True
        and run.get("initial_checkpoint_was_structurally_untrained") is False
        and run.get("all_hard_errors_zero") is True
        and not any(bool(run.get(key, False)) for key in migrations)
        and isinstance(initial, Mapping)
        and actor_imagination_transfer_baseline_admissible(
            initial,
            include_safety_priority_metrics=include_safety_priority_metrics,
            include_option_metrics=include_option_metrics,
        )
    )
    return False


def _reusable_actor_run(
    actor_dir: Path,
    *,
    expected_updates: int,
    replay_sha256: str,
    world_model_checkpoint: Path,
) -> dict[str, Any] | None:
    summary_path = Path(actor_dir) / "training_summary.json"
    world_manifest_path = Path(world_model_checkpoint) / "manifest.json"
    if not (summary_path.is_file() and world_manifest_path.is_file()):
        return None
    summary = _read_json(summary_path)
    world_manifest = _read_json(world_manifest_path)
    required_checkpoints = [
        summary.get("checkpoint"),
        summary.get("resume_checkpoint"),
        summary.get("initial_checkpoint"),
        *summary.get("validation_checkpoints", ()),
    ]
    if (
        int(summary.get("completed_updates", -1)) != int(expected_updates)
        or summary.get("control_semantics") != V39_CONTROL_SEMANTICS
        or str(summary.get("replay_sha256", "")) != replay_sha256
        or str(summary.get("world_model_checkpoint_sha256", ""))
        != str(world_manifest.get("checkpoint_sha256", ""))
        or not all(
            raw
            and (Path(str(raw)) / "checkpoint.pkl").is_file()
            and (Path(str(raw)) / "manifest.json").is_file()
            for raw in required_checkpoints
        )
        or not Path(str(summary.get("validation_history", ""))).is_file()
    ):
        return None
    return summary


def _reusable_paired_comparison(
    pair_dir: Path,
    *,
    seed: int,
    target_flow: float,
    penetration: float,
    world_model_checkpoint: Path,
    actor_checkpoint: Path,
) -> dict[str, Any] | None:
    comparison_path = Path(pair_dir) / "paired_comparison.json"
    if not comparison_path.is_file():
        return None
    comparison = _read_json(comparison_path)
    pair_contract = comparison.get("pair_contract", {})
    runtime_audit = comparison.get("controlled_runtime_audit", {})
    world_manifest = _read_json(Path(world_model_checkpoint) / "manifest.json")
    actor_manifest = _read_json(Path(actor_checkpoint) / "manifest.json")
    controlled_summary = Path(str(comparison.get("controlled_episode_summary", "")))
    native_summary = Path(str(comparison.get("native_episode_summary", "")))
    if (
        comparison.get("schema_version") != "paired_penetration_comparison_v1"
        or not bool(comparison.get("eligible_for_aggregate", False))
        or int(pair_contract.get("seed", -1)) != int(seed)
        or abs(
            float(pair_contract.get("target_vehicles_per_hour", math.inf)) - target_flow
        )
        > 1.0e-9
        or abs(
            float(pair_contract.get("target_icv_penetration", math.inf)) - penetration
        )
        > 1.0e-9
        or runtime_audit.get("control_semantics") != V39_CONTROL_SEMANTICS
        or runtime_audit.get("checkpoint_control_semantics") != V39_CONTROL_SEMANTICS
        or str(runtime_audit.get("world_model_checkpoint_id", ""))
        != str(world_manifest.get("checkpoint_sha256", ""))
        or str(runtime_audit.get("actor_checkpoint_id", ""))
        != str(actor_manifest.get("checkpoint_sha256", ""))
        or not controlled_summary.is_file()
        or not native_summary.is_file()
    ):
        return None
    return comparison


def _run_episode(
    *,
    spec: Mapping[str, Any],
    episode_dir: Path,
    seed: int,
    repeat: int,
    split: str,
    world_model_checkpoint: Path | None,
    actor_checkpoint: Path | None,
    exploration_std: float,
    random_policy_seed: int,
) -> dict[str, Any]:
    episode_dir.mkdir(parents=True, exist_ok=True)
    config_path = _write_episode_config(
        spec=spec,
        path=episode_dir / "traffic.yaml",
        episode_dir=episode_dir,
        seed=seed,
        repeat=repeat,
        split=split,
    )
    if (world_model_checkpoint is None) != (actor_checkpoint is None):
        raise ValueError("v39 episode checkpoint pair is incomplete.")
    policy = (
        V39RandomPolicyBackend(
            V39RandomPolicyConfig(
                seed=random_policy_seed,
                service_probability=float(spec["random_service_probability"]),
                efss_boundary_probability=float(
                    spec["random_efss_boundary_probability"]
                ),
                denied_action_hold_seconds=float(spec["random_denial_hold_seconds"]),
                residual_exploration_mode=str(
                    spec.get("random_residual_exploration_mode", "product_uniform")
                ),
            )
        )
        if world_model_checkpoint is None
        else V39DreamerPolicyBackend(
            world_model_checkpoint=world_model_checkpoint,
            actor_checkpoint=actor_checkpoint,
            exploration_standard_deviation=exploration_std,
            residual_exploration_standard_deviation=(
                _scaled_residual_exploration_std(spec, exploration_std)
            ),
            seed=random_policy_seed,
            allow_development_checkpoints=True,
            allow_compatible_control_transfer=True,
        )
    )
    replay_config = V39ReplayConfig(
        seed=seed,
        scenario_id=(f"v39_stage{spec['stage_id']}_{split}_seed{seed}_repeat{repeat}"),
        curriculum_stage_id=int(spec["stage_id"]),
        icv_penetration=float(spec["episode"]["icv_penetration"]),
        target_vehicles_per_hour=float(spec["episode"]["target_vehicles_per_hour"]),
    )

    def controller_factory(**kwargs: Any) -> V39ModelDrivenController:
        vlm_provider, diffusion_provider = build_v39_optional_providers(
            coordination=kwargs["rule_config"].get("coordination", {}),
            output_dir=episode_dir / "system2",
            project_root=ROOT,
            policy_backend=policy,
            movement_map=kwargs["movement_map"],
            conflict_matrix=kwargs["conflict_matrix"],
            phase_library=kwargs["phase_library"],
            junction_center=_joint_junction_center(kwargs["movement_map"]),
        )
        return V39ModelDrivenController(
            **kwargs,
            policy_backend=policy,
            replay_config=replay_config,
            vlm_guidance_provider=vlm_provider,
            diffusion_risk_provider=diffusion_provider,
        )

    supervisor = TrainingSupervisor(
        episode_dir / "supervision",
        SupervisorConfig(
            deadlock_speed_threshold=0.1,
            deadlock_consecutive_steps=int(
                spec["supervision"]["deadlock_consecutive_steps"]
            ),
            maximum_icv_wait_seconds=float(
                spec["supervision"]["maximum_icv_wait_seconds"]
            ),
            unnecessary_wait_consecutive_steps=int(
                spec["supervision"]["unnecessary_wait_consecutive_steps"]
            ),
            authorized_stop_consecutive_steps=int(
                spec["supervision"]["authorized_stop_consecutive_steps"]
            ),
            enforce_absolute_icv_wait_gate=bool(
                spec["supervision"].get("enforce_absolute_icv_wait_gate", True)
            ),
            enforce_absolute_sumo_emergency_braking_gate=bool(
                spec["supervision"].get(
                    "enforce_absolute_sumo_emergency_braking_gate", True
                )
            ),
            enforce_absolute_icv_surrogate_gate=(int(spec["stage_id"]) < 2),
        ),
    )
    summary = RuleEpisodeRunner(ROOT).run(
        config_path,
        controller_factory=controller_factory,
        supervisor=supervisor,
    )
    replay_manifest = summary.get("joint_replay_manifest")
    if (
        not isinstance(replay_manifest, dict)
        or replay_manifest.get("teacher_target_count") != 0
    ):
        raise RuntimeError("v39 episode did not produce valid teacher-free Replay.")
    if int(summary.get("hdv_control_command_count", -1)) != 0:
        raise RuntimeError("v39 issued a forbidden HDV control command.")
    return summary


def _scaled_residual_exploration_std(
    spec: Mapping[str, Any], exploration_std: float
) -> float:
    """Apply supervision noise changes to every Actor action field."""

    exploration = float(exploration_std)
    if exploration <= 0.0:
        return 0.0
    reference = float(spec.get("collection_exploration_std", exploration))
    configured = float(spec.get("collection_residual_exploration_std", exploration))
    if not all(
        math.isfinite(value) and value >= 0.0 for value in (reference, configured)
    ):
        raise ValueError("v39 collection exploration scales are invalid.")
    if reference <= 0.0:
        return min(0.5, configured)
    return min(0.5, configured * exploration / reference)


def _reusable_episode_summary(
    episode_dir: Path,
    *,
    stage_id: int,
    split: str,
    seed: int,
    repeat: int,
) -> dict[str, Any] | None:
    summary_path = Path(episode_dir) / "episode_summary.json"
    replay_dir = Path(episode_dir) / "v39_replay"
    replay_path = replay_dir / "v39_replay.npz"
    manifest_path = replay_dir / "manifest.json"
    if not (
        summary_path.is_file() and replay_path.is_file() and manifest_path.is_file()
    ):
        return None
    summary = _read_json(summary_path)
    manifest = _read_json(manifest_path)
    expected_scenario = f"v39_stage{stage_id}_{split}_seed{seed}_repeat{repeat}"
    if (
        manifest.get("control_semantics") != V39_CONTROL_SEMANTICS
        or manifest.get("scenario_id") != expected_scenario
        or int(manifest.get("curriculum_stage_id", -1)) != int(stage_id)
        or int(manifest.get("seed", -1)) != int(seed)
        or int(manifest.get("teacher_target_count", -1)) != 0
        or int(manifest.get("transition_count", 0)) <= 0
        or int(summary.get("hdv_control_command_count", -1)) != 0
        or bool(summary.get("training_terminated_early", False))
    ):
        return None
    return summary


def _write_episode_config(
    *,
    spec: Mapping[str, Any],
    path: Path,
    episode_dir: Path,
    seed: int,
    repeat: int,
    split: str,
) -> Path:
    raw = deepcopy(dict(spec["episode"]))
    stage_coordination = spec.get("coordination", {})
    if not isinstance(stage_coordination, Mapping):
        raise ValueError("v39 curriculum coordination overrides must be a mapping.")
    coordination_overrides = deepcopy(dict(stage_coordination))
    control_zone_distance = float(
        coordination_overrides.pop("control_zone_distance_m", 100.0)
    )
    if not math.isfinite(control_zone_distance) or control_zone_distance <= 0.0:
        raise ValueError("v39 control-zone distance must be positive and finite.")
    coordination_overrides["joint_control_semantics"] = V39_CONTROL_SEMANTICS
    coordination_overrides["joint_residual_maximum_slot_delay_seconds"] = 8.0
    coordination_overrides["joint_maximum_controlled_icvs"] = 32
    coordination_overrides.setdefault("planning_horizon_seconds", 30.0)
    coordination_overrides.setdefault("joint_diffusion_mode", "disabled")
    coordination_overrides.setdefault("joint_stopline_release_distance_m", 5.0)
    coordination_overrides.setdefault("joint_required_stop_staging_buffer_m", 0.5)
    coordination_overrides.setdefault(
        "joint_conflict_profile_minimum_hdv_pet_seconds", 2.7
    )
    coordination_overrides.setdefault(
        "joint_conflict_profile_minimum_leading_hdv_pet_seconds", 1.5
    )
    coordination_overrides.setdefault("joint_conflict_profile_speed_step_mps", 0.1)
    coordination_overrides.setdefault(
        "minimum_pet",
        coordination_overrides["joint_conflict_profile_minimum_hdv_pet_seconds"],
    )
    raw["seed"] = int(seed)
    raw["run_type"] = f"v39_stage{spec['stage_id']}_{split}_seed{seed}_repeat{repeat}"
    raw.setdefault("traffic", {})["penetration_assignment"] = "exact"
    route_generation = raw.setdefault("route_generation", {})
    route_generation["random_seed"] = int(seed)
    route_generation["extend_routes_upstream"] = True
    route_generation["spawn_distance_to_stop_line"] = max(
        150.0, float(route_generation.get("spawn_distance_to_stop_line", 150.0))
    )
    raw["paths"] = {
        "net_file": str((ROOT / "data/sumo/chongqing_full.net.xml").resolve()),
        "movement_map": str((ROOT / "data/metadata/movement_map.json").resolve()),
        "route_file": str((episode_dir / "traffic.rou.xml").resolve()),
        "generation_summary": str(
            (episode_dir / "traffic_generation_summary.json").resolve()
        ),
        "output_dir": str(episode_dir.resolve()),
    }
    raw["rule_baseline"] = {
        "config_file": "configs/rule_baseline_reservation.yaml",
        "overrides": {
            "safety": {"stop_line_buffer": 0.5},
            "request": {"control_zone_distance": control_zone_distance},
            "integration": {
                "hdv_execution_mode": "sumo_native",
                "hdv_priority_detection_distance": control_zone_distance,
                "hdv_hard_safety_preview_distance_m": control_zone_distance,
                "icv_wait_control_mode": "kinematic_stop",
            },
            "coordination": coordination_overrides,
        },
    }
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        yaml.safe_dump(raw, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    return target


def _load_spec(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict) or value.get("schema_version") != CURRICULUM_SCHEMA:
        raise ValueError("Unsupported v39 curriculum stage config.")
    required = {
        "stage_id",
        "stage_name",
        "train_seeds",
        "validation_seeds",
        "max_iterations",
        "episodes_per_seed",
        "evaluation_repeats",
        "random_service_probability",
        "random_efss_boundary_probability",
        "random_denial_hold_seconds",
        "collection_exploration_std",
        "optimization",
        "supervision",
        "episode",
    }
    missing = sorted(required - set(value))
    if missing:
        raise ValueError(f"v39 curriculum config is missing {missing}.")
    train = tuple(int(item) for item in value["train_seeds"])
    validation = tuple(int(item) for item in value["validation_seeds"])
    if (
        not train
        or not validation
        or set(train) & set(validation)
        or 100 in set(train + validation)
    ):
        raise ValueError("v39 curriculum seed split is invalid.")
    value["train_seeds"] = list(train)
    value["validation_seeds"] = list(validation)
    random_episode_fraction = float(
        value.get("random_exploration_episode_fraction", 0.0)
    )
    if not 0.0 <= random_episode_fraction <= 1.0:
        raise ValueError("v39 random exploration episode fraction must be in [0, 1].")
    value["random_exploration_episode_fraction"] = random_episode_fraction
    random_validation_fraction = float(
        value.get("random_validation_exploration_episode_fraction", 0.0)
    )
    if not 0.0 <= random_validation_fraction <= 1.0:
        raise ValueError(
            "v39 random validation exploration fraction must be in [0, 1]."
        )
    value["random_validation_exploration_episode_fraction"] = random_validation_fraction
    residual_mode = str(
        value.get("random_residual_exploration_mode", "product_uniform")
    )
    if residual_mode not in {"product_uniform", "stratified_grid"}:
        raise ValueError("v39 random residual exploration mode is invalid.")
    value["random_residual_exploration_mode"] = residual_mode
    coordination = value.get("coordination", {})
    optimization = value["optimization"]
    if not isinstance(coordination, Mapping) or not isinstance(optimization, Mapping):
        raise ValueError("v39 coordination and optimization configs must be mappings.")
    optimizer_reset_contract = optimization.get("optimizer_reset_contract_version")
    if (
        optimizer_reset_contract is not None
        and str(optimizer_reset_contract) != OPTIMIZER_RESET_CONTRACT_VERSION
    ):
        raise ValueError("v39 optimizer reset contract version is unsupported.")
    learned_icv_authority = bool(
        coordination.get("v39_learned_icv_authority_enabled", False)
    )
    if int(value["stage_id"]) >= 2 and not learned_icv_authority:
        raise ValueError(
            "v39 Stage 2+ requires learned ICV authority; a curriculum stage "
            "must not silently fall back to SUMO-owned ICV control."
        )
    if learned_icv_authority:
        action_conditioning_enabled = all(
            bool(optimization.get(key, False))
            for key in (
                "reward_action_conditioned",
                "cost_action_conditioned",
                "transition_action_interaction",
            )
        )
        residual_architecture_enabled = (
            str(optimization.get("transition_action_architecture", ""))
            == TRANSITION_ACTION_ARCHITECTURE
        )
        if not action_conditioning_enabled or not residual_architecture_enabled:
            raise ValueError(
                "v39 learned ICV authority requires action-conditioned reward/cost "
                "and the gated state-baseline residual transition architecture."
            )
        if float(optimization.get("delay_regularization", 0.0)) <= 0.0:
            raise ValueError(
                "v39 learned ICV authority requires a positive feasible-slot "
                "delay regularization cost."
            )
    return value


def _random_exploration_episode_keys(
    *,
    iteration: int,
    seeds: list[int] | tuple[int, ...],
    repeats: int,
    fraction: float,
    namespace: str,
) -> frozenset[tuple[int, int]]:
    """Select an exact, reproducible exploration quota for an iteration."""

    seed_values = tuple(int(seed) for seed in seeds)
    if (
        iteration < 0
        or repeats <= 0
        or not seed_values
        or any(seed < 0 for seed in seed_values)
        or not 0.0 <= fraction <= 1.0
        or not namespace
    ):
        raise ValueError("v39 random episode exploration selector is invalid.")
    candidates = tuple(
        (seed, repeat) for repeat in range(repeats) for seed in seed_values
    )
    quota = min(len(candidates), int(math.floor(fraction * len(candidates) + 0.5)))
    ranked = sorted(
        candidates,
        key=lambda item: hashlib.sha256(
            f"v39:{namespace}:{iteration}:{item[0]}:{item[1]}".encode("ascii")
        ).digest(),
    )
    return frozenset(ranked[:quota])


def _initial_state(
    spec: Mapping[str, Any],
    bootstrap_state_path: Path | None,
    *,
    bootstrap_world_model_checkpoint: Path | None = None,
    bootstrap_actor_checkpoint: Path | None = None,
) -> dict[str, Any]:
    bootstrap: dict[str, Any] = {}
    accepted_checkpoint: Mapping[str, Any] = {}
    direct_bootstrap = (
        bootstrap_world_model_checkpoint is not None
        or bootstrap_actor_checkpoint is not None
    )
    if direct_bootstrap and (
        bootstrap_state_path is not None or bootstrap_world_model_checkpoint is None
    ):
        raise ValueError(
            "v39 direct bootstrap requires a World Model, permits an optional "
            "compatible Actor, and cannot be combined with a bootstrap state."
        )
    if bootstrap_state_path is not None:
        bootstrap = _read_json(bootstrap_state_path)
        if bootstrap.get("schema_version") != STATE_SCHEMA:
            raise ValueError("v39 bootstrap state schema is invalid.")
        if not bootstrap.get("control_world_model_checkpoint") or not bootstrap.get(
            "control_actor_checkpoint"
        ):
            raise ValueError("v39 bootstrap state has no trained checkpoint pair.")
        raw_accepted = bootstrap.get("accepted_checkpoint", {})
        if bootstrap.get("status") == "accepted" and isinstance(raw_accepted, Mapping):
            accepted_checkpoint = raw_accepted
    elif direct_bootstrap:
        assert bootstrap_world_model_checkpoint is not None
        world = bootstrap_world_model_checkpoint.resolve()
        actor = (
            bootstrap_actor_checkpoint.resolve()
            if bootstrap_actor_checkpoint is not None
            else None
        )
        checkpoints = [("World Model", world)]
        if actor is not None:
            checkpoints.append(("Actor", actor))
        for label, checkpoint in checkpoints:
            if (
                not (checkpoint / "checkpoint.pkl").is_file()
                or not (checkpoint / "manifest.json").is_file()
            ):
                raise FileNotFoundError(
                    f"v39 direct-bootstrap {label} checkpoint is incomplete at "
                    f"{checkpoint}."
                )
        bootstrap = {
            "world_model_resume_checkpoint": str(world),
            "training_world_model_checkpoint": str(world),
            "actor_resume_checkpoint": str(actor) if actor is not None else None,
            "control_world_model_checkpoint": (
                str(world) if actor is not None else None
            ),
            "control_actor_checkpoint": str(actor) if actor is not None else None,
            "replay_sources": [],
            "replay_corpus": None,
        }
    optimization = spec["optimization"]
    bootstrap_world = accepted_checkpoint.get(
        "world_model", bootstrap.get("world_model_resume_checkpoint")
    )
    bootstrap_actor = accepted_checkpoint.get(
        "actor", bootstrap.get("actor_resume_checkpoint")
    )
    return {
        "schema_version": STATE_SCHEMA,
        "stage_id": int(spec["stage_id"]),
        "stage_name": str(spec["stage_name"]),
        "status": "training",
        "iteration": 0,
        "replay_sources": list(bootstrap.get("replay_sources", [])),
        "replay_corpus": bootstrap.get("replay_corpus"),
        "world_model_resume_checkpoint": bootstrap_world,
        "training_world_model_checkpoint": accepted_checkpoint.get(
            "world_model",
            bootstrap.get("training_world_model_checkpoint", bootstrap_world),
        ),
        "actor_resume_checkpoint": bootstrap_actor,
        "training_actor_checkpoint": bootstrap_actor,
        "control_world_model_checkpoint": accepted_checkpoint.get(
            "world_model", bootstrap.get("control_world_model_checkpoint")
        ),
        "control_actor_checkpoint": accepted_checkpoint.get(
            "actor", bootstrap.get("control_actor_checkpoint")
        ),
        "best_score": None,
        "no_improvement_windows": 0,
        "collection_exploration_std": float(spec["collection_exploration_std"]),
        "world_model_updates": int(optimization["world_model_updates"]),
        "actor_updates": int(optimization["actor_updates"]),
        "teacher_action_count": 0,
        "bootstrap_replay_reset": bool(direct_bootstrap),
    }


def _validate_state(state: Mapping[str, Any], spec: Mapping[str, Any]) -> None:
    if state.get("schema_version") != STATE_SCHEMA or int(
        state.get("stage_id", -1)
    ) != int(spec["stage_id"]):
        raise ValueError("v39 resume state does not match the curriculum stage.")


def _migrate_actor_collapse_update_budget(state: dict[str, Any]) -> bool:
    """Undo the former policy of adding updates after an Actor collapse."""

    collapse_codes = {
        "actor_collapse_on_causal_advantage_expand_policy_search",
        "actor_collapse_expand_exploration_and_actor_updates",
        "actor_collapse_expand_real_environment_exploration",
    }
    if state.get("latest_diagnosis_code") not in collapse_codes:
        return False
    current = int(state.get("actor_updates", 0))
    if current <= 200:
        return False
    state["actor_updates"] = 200
    return True


def _reset_incompatible_replay_contract(state: dict[str, Any]) -> bool:
    """Reset stale labels while preserving transferable model parameters."""

    sources = state.get("replay_sources", [])
    if not isinstance(sources, list) or not sources:
        return False
    incompatible: list[dict[str, Any]] = []
    observed_schemas: set[str] = set()
    observed_control_semantics: set[str] = set()
    observed_credit_semantics: set[str] = set()
    observed_option_return_semantics: set[str] = set()
    observed_reward_semantics: set[str] = set()
    for index, source in enumerate(sources):
        if not isinstance(source, Mapping):
            incompatible.append({"index": index, "reason": "invalid_source_row"})
            continue
        manifest_path = Path(str(source.get("manifest_path", "")))
        try:
            manifest = _read_json(manifest_path)
        except (FileNotFoundError, json.JSONDecodeError, OSError, ValueError) as exc:
            incompatible.append(
                {
                    "index": index,
                    "reason": "unreadable_manifest",
                    "manifest_path": str(manifest_path),
                    "error": str(exc),
                }
            )
            continue
        schema = str(manifest.get("schema_version", ""))
        control_semantics = str(manifest.get("control_semantics", ""))
        credit_semantics = str(manifest.get("post_episode_safety_credit_semantics", ""))
        observed_schemas.add(schema)
        observed_control_semantics.add(control_semantics)
        observed_credit_semantics.add(credit_semantics)
        option_return_semantics = str(manifest.get("option_return_semantics", ""))
        observed_option_return_semantics.add(option_return_semantics)
        reward_semantics = str(manifest.get("reward_semantics", ""))
        observed_reward_semantics.add(reward_semantics)
        option_return_horizon = int(manifest.get("option_return_horizon_steps", 0))
        option_return_discount = float(manifest.get("option_return_discount", 0.0))
        if (
            schema
            not in {
                V39_REPLAY_SCHEMA,
                *V39_COMPATIBLE_PREDECESSOR_REPLAY_SCHEMAS,
            }
            or control_semantics != V39_CONTROL_SEMANTICS
            or credit_semantics != V39_POST_EPISODE_SAFETY_CREDIT_SEMANTICS
            or reward_semantics
            not in {
                V39_REWARD_SEMANTICS,
                *V39_COMPATIBLE_PREDECESSOR_REWARD_SEMANTICS,
            }
            or option_return_semantics
            not in {
                V39_OPTION_RETURN_SEMANTICS,
                *V39_COMPATIBLE_PREDECESSOR_OPTION_RETURN_SEMANTICS,
            }
            or option_return_horizon != V39_OPTION_RETURN_HORIZON_STEPS
            or not math.isclose(
                option_return_discount,
                V39_OPTION_RETURN_DISCOUNT,
                rel_tol=0.0,
                abs_tol=1.0e-12,
            )
            or manifest.get("option_return_normalized_by_discount_mass") is not True
        ):
            incompatible.append(
                {
                    "index": index,
                    "reason": "learning_label_contract_mismatch",
                    "manifest_path": str(manifest_path),
                    "schema_version": schema,
                    "control_semantics": control_semantics,
                    "post_episode_safety_credit_semantics": credit_semantics,
                    "reward_semantics": reward_semantics,
                    "option_return_semantics": option_return_semantics,
                    "option_return_horizon_steps": option_return_horizon,
                    "option_return_discount": option_return_discount,
                }
            )
    if not incompatible:
        return False
    previous_corpus = state.get("replay_corpus")
    state["replay_sources"] = []
    state["replay_corpus"] = None
    state["bootstrap_replay_reset"] = True
    state.pop("counterexample_world_model_checkpoint", None)
    state.pop("counterexample_actor_checkpoint", None)
    state["replay_contract_reset"] = {
        "reason": "replay_learning_contract_changed",
        "iteration": int(state.get("iteration", 0)),
        "previous_source_count": len(sources),
        "previous_replay_corpus": previous_corpus,
        "observed_schema_versions": sorted(observed_schemas),
        "observed_control_semantics": sorted(observed_control_semantics),
        "observed_post_episode_safety_credit_semantics": sorted(
            observed_credit_semantics
        ),
        "observed_option_return_semantics": sorted(observed_option_return_semantics),
        "observed_reward_semantics": sorted(observed_reward_semantics),
        "required_schema_version": V39_REPLAY_SCHEMA,
        "required_control_semantics": V39_CONTROL_SEMANTICS,
        "required_post_episode_safety_credit_semantics": (
            V39_POST_EPISODE_SAFETY_CREDIT_SEMANTICS
        ),
        "required_option_return_semantics": V39_OPTION_RETURN_SEMANTICS,
        "required_reward_semantics": V39_REWARD_SEMANTICS,
        "required_option_return_horizon_steps": V39_OPTION_RETURN_HORIZON_STEPS,
        "required_option_return_discount": V39_OPTION_RETURN_DISCOUNT,
        "incompatible_source_count": len(incompatible),
    }
    return True


def _migrate_world_model_resume_to_selected_checkpoint(
    state: dict[str, Any],
) -> None:
    """Repair legacy state that resumed validation-rejected final parameters."""

    raw = state.get("training_world_model_checkpoint") or state.get(
        "world_model_resume_checkpoint"
    )
    if not raw:
        return
    checkpoint = Path(str(raw)).resolve()
    if checkpoint.name != "final_checkpoint":
        state["training_world_model_checkpoint"] = str(checkpoint)
        state["world_model_resume_checkpoint"] = str(checkpoint)
        return
    selected = checkpoint.parent / "best_checkpoint"
    if (
        not (selected / "checkpoint.pkl").is_file()
        or not (selected / "manifest.json").is_file()
    ):
        raise FileNotFoundError(
            "v39 cannot migrate the World Model resume state: selected checkpoint "
            f"is incomplete at {selected}."
        )
    state["training_world_model_checkpoint"] = str(selected.resolve())
    state["world_model_resume_checkpoint"] = str(selected.resolve())


def _migrate_actor_resume_to_validated_checkpoint(
    state: dict[str, Any],
) -> None:
    """Separate a safe training continuation from the deployed Actor."""

    promotion = state.get("latest_candidate_promotion")
    raw_training = state.get("training_actor_checkpoint")
    recover_learned_candidate = bool(
        not raw_training
        or (
            isinstance(promotion, Mapping)
            and not bool(promotion.get("promoted", False))
            and _actor_checkpoint_global_step(raw_training) <= 0
        )
    )
    if (
        recover_learned_candidate
        and isinstance(promotion, Mapping)
        and not bool(promotion.get("promoted", False))
    ):
        latest_report = state.get("latest_report")
        if latest_report:
            try:
                report = _read_json(Path(str(latest_report)))
            except (FileNotFoundError, json.JSONDecodeError, OSError, ValueError):
                report = {}
            rows = report.get("actor_candidate_evaluations", ())
            if isinstance(rows, list):
                training_candidate = _select_training_resume_actor_candidate(rows)
                if training_candidate is not None:
                    raw_training = training_candidate.get("actor_checkpoint")
                    if raw_training:
                        state["training_actor_checkpoint"] = str(raw_training)
                        if state.get(
                            "counterexample_world_model_checkpoint"
                        ) and not state.get("counterexample_actor_checkpoint"):
                            state["counterexample_actor_checkpoint"] = str(raw_training)
    if raw_training:
        training = Path(str(raw_training)).resolve()
        if not (
            (training / "checkpoint.pkl").is_file()
            and (training / "manifest.json").is_file()
        ):
            raise FileNotFoundError(
                f"v39 training Actor checkpoint is incomplete at {training}."
            )
        state["training_actor_checkpoint"] = str(training)
        state["actor_resume_checkpoint"] = str(training)
        return

    if isinstance(promotion, Mapping):
        raw_control = state.get("control_actor_checkpoint")
        if not raw_control:
            raise ValueError(
                "v39 cannot resume an evaluated Actor without a validated "
                "control checkpoint."
            )
        control = Path(str(raw_control)).resolve()
        if (
            not (control / "checkpoint.pkl").is_file()
            or not (control / "manifest.json").is_file()
        ):
            raise FileNotFoundError(
                f"v39 validated Actor checkpoint is incomplete at {control}."
            )
        state["actor_resume_checkpoint"] = str(control)
        return

    raw = state.get("actor_resume_checkpoint")
    if not raw:
        return
    checkpoint = Path(str(raw)).resolve()
    if checkpoint.name != "final_checkpoint":
        return
    selected = checkpoint.parent / "best_checkpoint"
    if (
        not (selected / "checkpoint.pkl").is_file()
        or not (selected / "manifest.json").is_file()
    ):
        raise FileNotFoundError(
            "v39 cannot migrate the Actor resume state: selected checkpoint "
            f"is incomplete at {selected}."
        )
    state["actor_resume_checkpoint"] = str(selected.resolve())


def _episode_row(
    split: str, seed: int, repeat: int, summary: Mapping[str, Any]
) -> dict[str, Any]:
    return {
        "split": split,
        "seed": seed,
        "repeat": repeat,
        "generated_vehicle_count": summary.get("generated_vehicle_count", 0),
        "completion_rate": summary.get("completion_rate", 0.0),
        "average_waiting_time": summary.get("average_waiting_time", 0.0),
        "collision_count": summary.get("collision_count", 0),
        "teleport_count": summary.get("teleport_count", 0),
        "deadlock_count": summary.get("deadlock_count", 0),
        "training_terminated_early": summary.get("training_terminated_early", False),
        "policy_failure_count": summary.get("v39_policy_failure_count", 0),
        "output_dir": summary.get("output_dir", ""),
    }


def _last_csv_row(path: Path) -> dict[str, float]:
    with Path(path).open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise RuntimeError(f"v39 metrics CSV is empty: {path}")
    return {
        key: float(value)
        for key, value in rows[-1].items()
        if value not in (None, "") and math.isfinite(float(value))
    }


def _actor_validation_metrics(
    history_path: Path, actor_checkpoint: Path
) -> dict[str, float]:
    manifest = _read_json(Path(actor_checkpoint) / "manifest.json")
    target_step = int(manifest.get("global_step", -1))
    with Path(history_path).open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    matches = [
        row for row in rows if int(float(row.get("global_step", -1))) == target_step
    ]
    if not matches:
        if (
            Path(actor_checkpoint).name == "initial"
            and manifest.get("checkpoint_role") == "real_environment_candidate"
            and bool(manifest.get("eligible_for_online_evaluation", False))
        ):
            # The pre-update checkpoint is deliberately part of the real-SUMO
            # portfolio, but no imagined validation rollout exists at its step.
            # Preserve that distinction instead of assigning metrics from a
            # different policy or aborting after the expensive evaluation.
            return {
                "global_step": float(target_step),
                "actor_validation_metrics_available": 0.0,
            }
        raise RuntimeError(
            "v39 evaluated Actor checkpoint has no matching validation row: "
            f"step={target_step} checkpoint={actor_checkpoint}"
        )
    metrics = {
        key: float(value)
        for key, value in matches[-1].items()
        if value not in (None, "") and math.isfinite(float(value))
    }
    metrics["actor_validation_metrics_available"] = 1.0
    return metrics


def _select_real_environment_actor_candidate(
    candidates: list[dict[str, Any]],
) -> dict[str, Any]:
    if not candidates:
        raise ValueError("v39 Actor candidate portfolio is empty.")
    promotable = [row for row in candidates if row["promotion"].promoted]
    if promotable:
        pool = promotable
    else:
        training_candidate = _select_training_resume_actor_candidate(candidates)
        if training_candidate is not None:
            return training_candidate
        pool = candidates
    return max(
        pool,
        key=lambda row: (
            bool(row["accepted"]),
            float(row["metrics"].score),
        ),
    )


def _select_training_resume_actor_candidate(
    candidates: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Select learning progress without weakening the deployment contract."""

    hard_safety_checks = (
        "collisions_zero",
        "deadlocks_zero",
        "teleports_zero",
        "completion_rate_meets_stage_threshold",
        "icv_completion_rate_meets_stage_threshold",
        "hdv_control_commands_zero",
        "paired_safety_noninferior",
    )
    safe = [
        row
        for row in candidates
        if isinstance(row.get("acceptance_checks"), Mapping)
        and all(
            bool(row["acceptance_checks"].get(check, False))
            for check in hard_safety_checks
        )
    ]
    if not safe:
        return None
    learned = [
        row
        for row in safe
        if str(row.get("label", "")) not in {"training_initial", "initial", "incumbent"}
    ]
    # Deployment rollback and training rollback are different contracts. Once
    # a learned checkpoint passes the aggregate hard-safety gates, continuing
    # from the unmodified initial policy would discard the policy gradient on
    # every rejected iteration and create a permanent step-0 feedback loop.
    pool = learned or safe

    def metric(row: Mapping[str, Any], name: str, default: float) -> float:
        values = row.get("metrics", row.get("evaluation", {}))
        if isinstance(values, Mapping):
            return float(values.get(name, default))
        return float(getattr(values, name, default))

    def rank(row: dict[str, Any]) -> tuple[Any, ...]:
        checks = row["acceptance_checks"]
        passed_count = sum(bool(value) for value in checks.values())
        return (
            bool(row.get("accepted", False)),
            bool(checks.get("paired_mean_icv_wait_improvement_meets_target", False)),
            bool(
                checks.get("paired_mean_icv_time_loss_improvement_meets_target", False)
            ),
            passed_count,
            -metric(row, "icv_emergency_deceleration_event_count", math.inf),
            -metric(row, "critical_control_encounter_count", math.inf),
            metric(row, "score", -math.inf),
            _actor_candidate_learning_step(row),
        )

    return max(pool, key=rank)


def _actor_candidate_learning_step(candidate: Mapping[str, Any]) -> int:
    """Return a deterministic progress rank for equally safe candidates."""

    label = str(candidate.get("label", ""))
    if label == "training_final":
        return 2**31 - 1
    match = re.search(r"step_(\d+)$", label)
    return int(match.group(1)) if match is not None else 0


def _actor_checkpoint_global_step(checkpoint: Any) -> int:
    """Read policy progress without treating a malformed checkpoint as learned."""

    try:
        manifest = _read_json(Path(str(checkpoint)) / "manifest.json")
        return int(manifest.get("global_step", 0))
    except (FileNotFoundError, json.JSONDecodeError, OSError, TypeError, ValueError):
        return 0


def _select_counterexample_actor_candidate(
    candidates: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Keep a rejected learned policy as data without deploying or cloning it."""

    learned = [
        row
        for row in candidates
        if str(row.get("label", "")) not in {"training_initial", "initial", "incumbent"}
        and not bool(getattr(row.get("promotion"), "promoted", False))
    ]
    if not learned:
        return None

    hard_checks = (
        "collisions_zero",
        "deadlocks_zero",
        "teleports_zero",
        "episodes_not_terminated_early",
        "paired_all_episodes_eligible",
        "paired_safety_noninferior",
    )

    def metric(row: Mapping[str, Any], name: str, default: float) -> float:
        values = row.get("metrics", row.get("evaluation", {}))
        if isinstance(values, Mapping):
            return float(values.get(name, default))
        return float(getattr(values, name, default))

    def rank(row: dict[str, Any]) -> tuple[Any, ...]:
        checks = row.get("acceptance_checks", {})
        failed_hard_checks = sum(
            not bool(checks.get(check, False)) for check in hard_checks
        )
        return (
            failed_hard_checks > 0,
            failed_hard_checks,
            metric(row, "collision_count", 0.0),
            metric(row, "deadlock_count", 0.0),
            metric(row, "training_terminated_episode_count", 0.0),
            metric(row, "critical_control_encounter_count", 0.0),
            metric(row, "icv_emergency_deceleration_event_count", 0.0),
            metric(row, "icv_maximum_waiting_time", 0.0),
            -metric(row, "score", math.inf),
            str(row.get("label", "")),
        )

    return max(learned, key=rank)


def _incumbent_paired_aggregate(
    *,
    state: Mapping[str, Any],
    actor_checkpoint: Path | None,
    output: Path,
) -> dict[str, Any] | None:
    stored = state.get("control_paired_evaluation_aggregate")
    if isinstance(stored, Mapping):
        return dict(stored)
    if actor_checkpoint is None:
        return None
    iteration_dir = actor_checkpoint.resolve().parent.parent
    output_root = Path(output).resolve()
    if not iteration_dir.is_relative_to(output_root):
        return None
    comparison_paths = sorted(
        iteration_dir.glob("paired_evaluation/*/paired_comparison.json")
    )
    if not comparison_paths:
        return None
    comparisons = [_read_json(path) for path in comparison_paths]
    return aggregate_paired_matrix(comparisons)


def _public_status(state: Mapping[str, Any]) -> dict[str, Any]:
    return {
        key: state.get(key)
        for key in (
            "stage_id",
            "stage_name",
            "status",
            "iteration",
            "best_score",
            "latest_diagnosis_code",
            "latest_report",
            "accepted_checkpoint",
        )
    }


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _checkpoint_uses_current_control_semantics(checkpoint: Path) -> bool:
    manifest_path = Path(checkpoint) / "manifest.json"
    if not manifest_path.is_file():
        return False
    try:
        manifest = _read_json(manifest_path)
    except (OSError, ValueError):
        return False
    if manifest.get("control_semantics") == V39_CONTROL_SEMANTICS:
        return True
    run_manifest_path = Path(checkpoint).parent / "run_manifest.json"
    if not run_manifest_path.is_file():
        return False
    try:
        run_manifest = _read_json(run_manifest_path)
    except (OSError, ValueError):
        return False
    option_return = run_manifest.get("option_return_contract", {})
    option_advantage = run_manifest.get("option_advantage_contract", {})
    return bool(
        isinstance(option_return, Mapping)
        and isinstance(option_advantage, Mapping)
        and option_return.get("control_semantics") == V39_CONTROL_SEMANTICS
        and option_advantage.get("control_semantics") == V39_CONTROL_SEMANTICS
    )


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(target)


def _write_csv(path: Path, rows: list[Mapping[str, Any]]) -> None:
    if not rows:
        return
    fields = list(rows[0])
    with Path(path).open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _optional_path(value: Any) -> Path | None:
    return Path(str(value)).resolve() if value else None


if __name__ == "__main__":
    main()
