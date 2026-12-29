from __future__ import annotations

import importlib.util
from pathlib import Path
import json
from types import SimpleNamespace

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[2]


def _script_module():
    path = ROOT / "scripts/162_train_v39_online.py"
    spec = importlib.util.spec_from_file_location("train_v39_online_script", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_world_model_and_actor_validation_intervals_are_independent() -> None:
    module = _script_module()
    optimization = {
        "validation_every": 25,
        "actor_validation_every": 5,
    }

    assert module._world_model_validation_every(optimization) == 25
    assert module._actor_validation_every(optimization) == 5


def test_actor_validation_interval_defaults_to_world_model_interval() -> None:
    module = _script_module()
    optimization = {"validation_every": 25}

    assert module._world_model_validation_every(optimization) == 25
    assert module._actor_validation_every(optimization) == 25


def test_stage2a_uses_sparse_safety_hurdle_contract() -> None:
    source = ROOT / "configs/curriculum/v39_stage_2a_lowflow_10.yaml"
    config = yaml.safe_load(source.read_text(encoding="utf-8"))

    assert config["optimization"]["cost_hurdle_head"] is True
    assert (
        config["optimization"]["safety_validation_contract_version"]
        == "cost_hurdle_reward_action_calibration_v3"
    )
    assert config["optimization"]["reward_action_calibration_only_updates"] is True


def test_stage2b_uses_v97_residual_dreamer_contract() -> None:
    source = ROOT / "configs/curriculum/v39_stage_2b_conflict_rich_10.yaml"
    config = yaml.safe_load(source.read_text(encoding="utf-8"))
    optimization = config["optimization"]
    coordination = config["coordination"]

    assert optimization["cost_head_only_updates"] is False
    assert optimization["reward_action_conditioned"] is True
    assert optimization["cost_action_conditioned"] is True
    assert optimization["transition_action_interaction"] is True
    assert (
        optimization["transition_action_architecture"]
        == "gated_state_baseline_residual_v1"
    )
    assert optimization["cost_hurdle_head"] is True
    assert (
        optimization["safety_validation_contract_version"]
        == "cost_hurdle_reward_action_calibration_v3"
    )
    assert optimization["reward_action_calibration_only_updates"] is True
    assert optimization["optimizer_reset_contract_version"] == "objective_aware_v2"
    assert optimization["maximum_online_reward_loss_ratio"] == pytest.approx(1.015)
    assert config["stage_name"].startswith(
        "v104_priority_quantized_one_shot_wait_replan"
    )
    assert coordination["joint_conflict_profile_quantization_guard_seconds"] == (
        pytest.approx(0.2)
    )
    assert optimization["actor_real_environment_checkpoint_every"] == 25
    assert coordination["control_zone_distance_m"] == pytest.approx(100.0)
    assert coordination["v39_learned_icv_authority_enabled"] is True
    assert coordination["v39_native_free_flow_slot_handoff_enabled"] is False
    assert coordination["v39_starvation_native_handoff_enabled"] is False


def test_stage3_preserves_v101_teacher_free_residual_contract() -> None:
    source = ROOT / "configs/curriculum/v39_stage_3_flow400_10.yaml"
    config = yaml.safe_load(source.read_text(encoding="utf-8"))
    optimization = config["optimization"]
    coordination = config["coordination"]

    assert config["stage_name"].startswith(
        "v104_priority_quantized_one_shot_wait_replan"
    )
    assert config["episode"]["target_vehicles_per_hour"] == 400
    assert config["episode"]["icv_penetration"] == pytest.approx(0.10)
    assert optimization["option_cost_head"] is False
    assert optimization["option_reward_head"] is False
    assert optimization["option_advantage_head"] is False
    assert optimization["option_state_action_interaction"] is False
    assert optimization["causal_option_reward"] is False
    assert optimization["causal_option_advantage_scale"] == pytest.approx(0.0)
    assert optimization["delay_residual_bias"] == pytest.approx(0.0)
    assert optimization["speed_reduction_bias"] == pytest.approx(0.0)
    assert coordination["control_zone_distance_m"] == pytest.approx(100.0)
    assert coordination["v39_starvation_native_handoff_enabled"] is False


def test_stage4_uses_reward_action_only_density_calibration() -> None:
    source = ROOT / "configs/curriculum/v39_stage_4_flow800_10.yaml"
    config = yaml.safe_load(source.read_text(encoding="utf-8"))
    optimization = config["optimization"]

    assert config["stage_name"].startswith(
        "v104_priority_quantized_one_shot_wait_replan"
    )
    assert config["episode"]["target_vehicles_per_hour"] == 800
    assert optimization["reward_action_calibration_only_updates"] is True
    for key in (
        "cost_head_only_updates",
        "actor_prediction_heads_only_updates",
        "actor_calibration_heads_only_updates",
        "reward_cost_heads_only_updates",
        "dynamics_reward_only_updates",
    ):
        assert optimization[key] is False
    assert optimization["reward_action_conditioned"] is True
    assert optimization["option_cost_head"] is False
    assert optimization["option_reward_head"] is False
    assert optimization["option_advantage_head"] is False


def test_learned_icv_authority_requires_action_conditioned_world_model(
    tmp_path: Path,
) -> None:
    module = _script_module()
    source = ROOT / "configs/curriculum/v39_stage_2a_lowflow_10.yaml"
    config = yaml.safe_load(source.read_text(encoding="utf-8"))
    config["optimization"]["reward_action_conditioned"] = False
    path = tmp_path / "invalid_stage.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")

    with pytest.raises(ValueError, match="requires action-conditioned"):
        module._load_spec(path)


def test_stage2_plus_requires_learned_icv_authority(tmp_path: Path) -> None:
    module = _script_module()
    source = ROOT / "configs/curriculum/v39_stage_3_flow400_10.yaml"
    config = yaml.safe_load(source.read_text(encoding="utf-8"))
    config["coordination"]["v39_learned_icv_authority_enabled"] = False
    path = tmp_path / "invalid_stage.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")

    with pytest.raises(ValueError, match="requires learned ICV authority"):
        module._load_spec(path)


def test_learned_icv_authority_requires_positive_delay_cost(
    tmp_path: Path,
) -> None:
    module = _script_module()
    source = ROOT / "configs/curriculum/v39_stage_3_flow400_10.yaml"
    config = yaml.safe_load(source.read_text(encoding="utf-8"))
    config["optimization"]["delay_regularization"] = 0.0
    path = tmp_path / "invalid_stage.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")

    with pytest.raises(ValueError, match="positive feasible-slot delay"):
        module._load_spec(path)


def test_learned_icv_authority_requires_residual_transition_architecture(
    tmp_path: Path,
) -> None:
    module = _script_module()
    source = ROOT / "configs/curriculum/v39_stage_2a_lowflow_10.yaml"
    config = yaml.safe_load(source.read_text(encoding="utf-8"))
    config["optimization"]["transition_action_architecture"] = (
        "absolute_state_action_interaction_v0"
    )
    path = tmp_path / "invalid_stage.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")

    with pytest.raises(ValueError, match="gated state-baseline residual"):
        module._load_spec(path)


def test_resume_migration_selects_validated_world_model_checkpoint(
    tmp_path: Path,
) -> None:
    module = _script_module()
    final = tmp_path / "world_model/final_checkpoint"
    best = tmp_path / "world_model/best_checkpoint"
    final.mkdir(parents=True)
    best.mkdir(parents=True)
    (best / "checkpoint.pkl").write_bytes(b"checkpoint")
    (best / "manifest.json").write_text("{}", encoding="utf-8")
    state = {"world_model_resume_checkpoint": str(final)}

    module._migrate_world_model_resume_to_selected_checkpoint(state)

    assert state["world_model_resume_checkpoint"] == str(best.resolve())
    assert state["training_world_model_checkpoint"] == str(best.resolve())


def test_resume_migration_caps_actor_updates_after_collapse() -> None:
    module = _script_module()
    state = {
        "latest_diagnosis_code": (
            "actor_collapse_on_causal_advantage_expand_policy_search"
        ),
        "actor_updates": 400,
    }

    assert module._migrate_actor_collapse_update_budget(state)
    assert state["actor_updates"] == 200
    assert not module._migrate_actor_collapse_update_budget(state)


def test_resume_migration_rejects_incomplete_selected_checkpoint(
    tmp_path: Path,
) -> None:
    module = _script_module()
    final = tmp_path / "world_model/final_checkpoint"
    final.mkdir(parents=True)
    state = {"world_model_resume_checkpoint": str(final)}

    with pytest.raises(FileNotFoundError, match="selected checkpoint is incomplete"):
        module._migrate_world_model_resume_to_selected_checkpoint(state)


def test_actor_resume_migration_rolls_rejected_candidate_back(
    tmp_path: Path,
) -> None:
    module = _script_module()
    rejected = tmp_path / "iteration_0004/actor/final_checkpoint"
    incumbent = tmp_path / "iteration_0002/actor/best_checkpoint"
    rejected.mkdir(parents=True)
    incumbent.mkdir(parents=True)
    (incumbent / "checkpoint.pkl").write_bytes(b"checkpoint")
    (incumbent / "manifest.json").write_text("{}", encoding="utf-8")
    state = {
        "actor_resume_checkpoint": str(rejected),
        "control_actor_checkpoint": str(incumbent),
        "latest_candidate_promotion": {"promoted": False},
    }

    module._migrate_actor_resume_to_validated_checkpoint(state)

    assert state["actor_resume_checkpoint"] == str(incumbent.resolve())


def test_actor_resume_migration_selects_evaluated_checkpoint(
    tmp_path: Path,
) -> None:
    module = _script_module()
    final = tmp_path / "actor/final_checkpoint"
    best = tmp_path / "actor/best_checkpoint"
    final.mkdir(parents=True)
    best.mkdir(parents=True)
    (best / "checkpoint.pkl").write_bytes(b"checkpoint")
    (best / "manifest.json").write_text("{}", encoding="utf-8")
    state = {"actor_resume_checkpoint": str(final)}

    module._migrate_actor_resume_to_validated_checkpoint(state)

    assert state["actor_resume_checkpoint"] == str(best.resolve())


def test_actor_resume_preserves_real_environment_selected_final_checkpoint(
    tmp_path: Path,
) -> None:
    module = _script_module()
    final = tmp_path / "actor/final_checkpoint"
    final.mkdir(parents=True)
    (final / "checkpoint.pkl").write_bytes(b"checkpoint")
    (final / "manifest.json").write_text("{}", encoding="utf-8")
    state = {
        "actor_resume_checkpoint": str(final),
        "control_actor_checkpoint": str(final),
        "latest_candidate_promotion": {"promoted": True},
    }

    module._migrate_actor_resume_to_validated_checkpoint(state)

    assert state["actor_resume_checkpoint"] == str(final.resolve())


def test_actor_resume_migration_rejects_missing_incumbent(
    tmp_path: Path,
) -> None:
    module = _script_module()
    state = {
        "actor_resume_checkpoint": str(tmp_path / "rejected"),
        "latest_candidate_promotion": {"promoted": False},
    }

    with pytest.raises(ValueError, match="without a validated control checkpoint"):
        module._migrate_actor_resume_to_validated_checkpoint(state)


def test_resume_resets_only_incompatible_replay_labels(tmp_path: Path) -> None:
    module = _script_module()
    old_manifest = tmp_path / "old_manifest.json"
    old_manifest.write_text(
        json.dumps(
            {
                "schema_version": "roadside_v39_old",
                "post_episode_safety_credit_semantics": "old_credit",
            }
        ),
        encoding="utf-8",
    )
    state = {
        "iteration": 2,
        "replay_sources": [
            {"manifest_path": str(old_manifest), "replay_path": "old.npz"}
        ],
        "replay_corpus": "old_corpus",
        "world_model_resume_checkpoint": "preserved_world",
        "actor_resume_checkpoint": "preserved_actor",
    }

    assert module._reset_incompatible_replay_contract(state)
    assert state["replay_sources"] == []
    assert state["replay_corpus"] is None
    assert state["world_model_resume_checkpoint"] == "preserved_world"
    assert state["actor_resume_checkpoint"] == "preserved_actor"
    assert state["replay_contract_reset"]["previous_source_count"] == 1
    assert state["replay_contract_reset"]["iteration"] == 2


def test_resume_preserves_current_replay_contract(tmp_path: Path) -> None:
    module = _script_module()
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "schema_version": module.V39_REPLAY_SCHEMA,
                "control_semantics": module.V39_CONTROL_SEMANTICS,
                "reward_semantics": module.V39_REWARD_SEMANTICS,
                "post_episode_safety_credit_semantics": (
                    module.V39_POST_EPISODE_SAFETY_CREDIT_SEMANTICS
                ),
                "option_return_semantics": module.V39_OPTION_RETURN_SEMANTICS,
                "option_return_horizon_steps": (module.V39_OPTION_RETURN_HORIZON_STEPS),
                "option_return_discount": module.V39_OPTION_RETURN_DISCOUNT,
                "option_return_normalized_by_discount_mass": True,
            }
        ),
        encoding="utf-8",
    )
    sources = [{"manifest_path": str(manifest), "replay_path": "current.npz"}]
    state = {"iteration": 3, "replay_sources": sources, "replay_corpus": "corpus"}

    assert not module._reset_incompatible_replay_contract(state)
    assert state["replay_sources"] == sources
    assert state["replay_corpus"] == "corpus"


def test_resume_resets_previous_reward_contract(tmp_path: Path) -> None:
    module = _script_module()
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "schema_version": (
                    "roadside_v39_vehicle_aware_option_credit_replay_"
                    "v7_dense_dynamics_full_option_return"
                ),
                "control_semantics": module.V39_CONTROL_SEMANTICS,
                "reward_semantics": (
                    "throughput_progress_delay_comfort_with_vehicle_option_"
                    "safety_credit_v7_dense_dynamics_full_option_return"
                ),
                "post_episode_safety_credit_semantics": (
                    module.V39_POST_EPISODE_SAFETY_CREDIT_SEMANTICS
                ),
                "option_return_semantics": (
                    module.V39_COMPATIBLE_PREDECESSOR_OPTION_RETURN_SEMANTICS[0]
                ),
                "option_return_horizon_steps": (module.V39_OPTION_RETURN_HORIZON_STEPS),
                "option_return_discount": module.V39_OPTION_RETURN_DISCOUNT,
                "option_return_normalized_by_discount_mass": True,
            }
        ),
        encoding="utf-8",
    )
    sources = [{"manifest_path": str(manifest), "replay_path": "v7.npz"}]
    state = {"iteration": 3, "replay_sources": sources, "replay_corpus": "corpus"}

    assert module._reset_incompatible_replay_contract(state)
    assert state["replay_sources"] == []
    assert state["replay_corpus"] is None


def test_resume_resets_replay_from_previous_control_semantics(tmp_path: Path) -> None:
    module = _script_module()
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "schema_version": module.V39_REPLAY_SCHEMA,
                "control_semantics": "obsolete_control_contract",
                "post_episode_safety_credit_semantics": (
                    module.V39_POST_EPISODE_SAFETY_CREDIT_SEMANTICS
                ),
                "option_return_semantics": module.V39_OPTION_RETURN_SEMANTICS,
                "option_return_horizon_steps": (module.V39_OPTION_RETURN_HORIZON_STEPS),
                "option_return_discount": module.V39_OPTION_RETURN_DISCOUNT,
                "option_return_normalized_by_discount_mass": True,
            }
        ),
        encoding="utf-8",
    )
    state = {
        "iteration": 3,
        "replay_sources": [{"manifest_path": str(manifest)}],
        "replay_corpus": "old_corpus",
        "counterexample_world_model_checkpoint": "old_world",
        "counterexample_actor_checkpoint": "old_actor",
    }

    assert module._reset_incompatible_replay_contract(state)
    assert state["replay_sources"] == []
    assert state["replay_corpus"] is None
    assert "counterexample_world_model_checkpoint" not in state
    assert "counterexample_actor_checkpoint" not in state
    assert state["replay_contract_reset"]["required_control_semantics"] == (
        module.V39_CONTROL_SEMANTICS
    )


def test_direct_checkpoint_bootstrap_resets_replay(tmp_path: Path) -> None:
    module = _script_module()
    world = tmp_path / "world"
    actor = tmp_path / "actor"
    for checkpoint in (world, actor):
        checkpoint.mkdir()
        (checkpoint / "checkpoint.pkl").write_bytes(b"checkpoint")
        (checkpoint / "manifest.json").write_text("{}", encoding="utf-8")
    spec = {
        "stage_id": 1,
        "stage_name": "test",
        "collection_exploration_std": 0.1,
        "optimization": {"world_model_updates": 10, "actor_updates": 10},
    }

    state = module._initial_state(
        spec,
        None,
        bootstrap_world_model_checkpoint=world,
        bootstrap_actor_checkpoint=actor,
    )

    assert state["replay_sources"] == []
    assert state["replay_corpus"] is None
    assert state["bootstrap_replay_reset"] is True
    assert state["control_world_model_checkpoint"] == str(world.resolve())
    assert state["control_actor_checkpoint"] == str(actor.resolve())


def test_world_only_bootstrap_resets_actor_and_deployed_control(tmp_path: Path) -> None:
    module = _script_module()
    world = tmp_path / "world"
    world.mkdir()
    (world / "checkpoint.pkl").write_bytes(b"checkpoint")
    (world / "manifest.json").write_text("{}", encoding="utf-8")
    spec = {
        "stage_id": 5,
        "stage_name": "joint_feasible_test",
        "collection_exploration_std": 0.1,
        "optimization": {"world_model_updates": 10, "actor_updates": 10},
    }

    state = module._initial_state(
        spec,
        None,
        bootstrap_world_model_checkpoint=world,
    )

    assert state["world_model_resume_checkpoint"] == str(world.resolve())
    assert state["training_world_model_checkpoint"] == str(world.resolve())
    assert state["actor_resume_checkpoint"] is None
    assert state["control_world_model_checkpoint"] is None
    assert state["control_actor_checkpoint"] is None
    assert state["replay_sources"] == []
    assert state["bootstrap_replay_reset"] is True


def test_incumbent_pair_evidence_is_rebuilt_for_same_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _script_module()
    output = tmp_path / "training"
    actor = output / "iteration_0000/actor/best_checkpoint"
    comparison = (
        output
        / "iteration_0000/paired_evaluation/seed42_repeat00"
        / "paired_comparison.json"
    )
    actor.mkdir(parents=True)
    comparison.parent.mkdir(parents=True)
    comparison.write_text(json.dumps({"pair": 42}), encoding="utf-8")
    monkeypatch.setattr(
        module,
        "aggregate_paired_matrix",
        lambda rows: {"episode_count": len(list(rows)), "rebuilt": True},
    )

    aggregate = module._incumbent_paired_aggregate(
        state={},
        actor_checkpoint=actor,
        output=output,
    )

    assert aggregate == {"episode_count": 1, "rebuilt": True}


def test_incumbent_pair_evidence_does_not_leak_between_stage_outputs(
    tmp_path: Path,
) -> None:
    module = _script_module()
    output = tmp_path / "next_stage"
    actor = tmp_path / "previous_stage/iteration_0000/actor/best_checkpoint"
    actor.mkdir(parents=True)

    aggregate = module._incumbent_paired_aggregate(
        state={},
        actor_checkpoint=actor,
        output=output,
    )

    assert aggregate is None


def test_real_environment_actor_portfolio_prefers_promotable_candidate() -> None:
    module = _script_module()
    unsafe = {
        "label": "imagined_best",
        "accepted": False,
        "metrics": SimpleNamespace(score=100.0),
        "promotion": SimpleNamespace(promoted=False),
    }
    safe = {
        "label": "training_final",
        "accepted": False,
        "metrics": SimpleNamespace(score=90.0),
        "promotion": SimpleNamespace(promoted=True),
    }

    selected = module._select_real_environment_actor_candidate([unsafe, safe])

    assert selected["label"] == "training_final"


def test_training_resume_prefers_candidate_closest_to_acceptance_gates() -> None:
    module = _script_module()
    hard_safe = {
        "collisions_zero": True,
        "deadlocks_zero": True,
        "teleports_zero": True,
        "episodes_not_terminated_early": True,
        "completion_rate_meets_stage_threshold": True,
        "icv_completion_rate_meets_stage_threshold": True,
        "hdv_control_commands_zero": True,
        "paired_all_episodes_eligible": True,
        "paired_safety_noninferior": True,
    }
    aggregate_progress = {
        "label": "step_200",
        "accepted": False,
        "acceptance_checks": {
            **hard_safe,
            "paired_mean_icv_wait_improvement_meets_target": True,
            "paired_mean_icv_time_loss_improvement_meets_target": True,
            "paired_individual_icv_wait_regression_bounded": False,
        },
        "metrics": SimpleNamespace(
            score=-40.0,
            icv_emergency_deceleration_event_count=5,
            critical_control_encounter_count=11,
        ),
        "promotion": SimpleNamespace(promoted=False),
    }
    misleading_score = {
        "label": "step_225",
        "accepted": False,
        "acceptance_checks": {
            **hard_safe,
            "paired_mean_icv_wait_improvement_meets_target": True,
            "paired_mean_icv_time_loss_improvement_meets_target": False,
            "paired_individual_icv_wait_regression_bounded": False,
        },
        "metrics": SimpleNamespace(
            score=-10.0,
            icv_emergency_deceleration_event_count=7,
            critical_control_encounter_count=9,
        ),
        "promotion": SimpleNamespace(promoted=False),
    }

    selected = module._select_real_environment_actor_candidate(
        [aggregate_progress, misleading_score]
    )

    assert selected["label"] == "step_200"


def test_resume_recovers_safe_training_candidate_without_deploying_it(
    tmp_path: Path,
) -> None:
    module = _script_module()
    incumbent = tmp_path / "incumbent"
    candidate = tmp_path / "candidate"
    for checkpoint in (incumbent, candidate):
        checkpoint.mkdir()
        (checkpoint / "checkpoint.pkl").write_bytes(b"checkpoint")
        (checkpoint / "manifest.json").write_text("{}", encoding="utf-8")
    report = tmp_path / "iteration_report.json"
    report.write_text(
        json.dumps(
            {
                "actor_candidate_evaluations": [
                    {
                        "label": "step_200",
                        "actor_checkpoint": str(candidate),
                        "accepted": False,
                        "acceptance_checks": {
                            "collisions_zero": True,
                            "deadlocks_zero": True,
                            "teleports_zero": True,
                            "episodes_not_terminated_early": True,
                            "completion_rate_meets_stage_threshold": True,
                            "icv_completion_rate_meets_stage_threshold": True,
                            "hdv_control_commands_zero": True,
                            "paired_all_episodes_eligible": True,
                            "paired_safety_noninferior": True,
                            "paired_mean_icv_wait_improvement_meets_target": True,
                            "paired_mean_icv_time_loss_improvement_meets_target": True,
                        },
                        "evaluation": {
                            "score": -40.0,
                            "icv_emergency_deceleration_event_count": 5,
                            "critical_control_encounter_count": 11,
                        },
                        "promotion": {"promoted": False},
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    state = {
        "actor_resume_checkpoint": str(incumbent),
        "control_actor_checkpoint": str(incumbent),
        "counterexample_world_model_checkpoint": "world",
        "latest_candidate_promotion": {"promoted": False},
        "latest_report": str(report),
    }

    module._migrate_actor_resume_to_validated_checkpoint(state)

    assert state["actor_resume_checkpoint"] == str(candidate.resolve())
    assert state["training_actor_checkpoint"] == str(candidate.resolve())
    assert state["control_actor_checkpoint"] == str(incumbent)
    assert state["counterexample_actor_checkpoint"] == str(candidate)


def test_resume_repairs_explicit_step_zero_training_loop(tmp_path: Path) -> None:
    module = _script_module()
    initial = tmp_path / "initial"
    learned = tmp_path / "final"
    for checkpoint, step in ((initial, 0), (learned, 100)):
        checkpoint.mkdir()
        (checkpoint / "checkpoint.pkl").write_bytes(b"checkpoint")
        (checkpoint / "manifest.json").write_text(
            json.dumps({"global_step": step}), encoding="utf-8"
        )
    checks = {
        "collisions_zero": True,
        "deadlocks_zero": True,
        "teleports_zero": True,
        "completion_rate_meets_stage_threshold": True,
        "icv_completion_rate_meets_stage_threshold": True,
        "hdv_control_commands_zero": True,
        "paired_safety_noninferior": True,
    }
    report = tmp_path / "iteration_report.json"
    report.write_text(
        json.dumps(
            {
                "actor_candidate_evaluations": [
                    {
                        "label": "training_initial",
                        "actor_checkpoint": str(initial),
                        "accepted": False,
                        "acceptance_checks": checks,
                        "evaluation": {"score": -10.0},
                        "promotion": {"promoted": False},
                    },
                    {
                        "label": "training_final",
                        "actor_checkpoint": str(learned),
                        "accepted": False,
                        "acceptance_checks": checks,
                        "evaluation": {"score": -10.001},
                        "promotion": {"promoted": False},
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    state = {
        "actor_resume_checkpoint": str(initial),
        "training_actor_checkpoint": str(initial),
        "control_actor_checkpoint": str(initial),
        "latest_candidate_promotion": {"promoted": False},
        "latest_report": str(report),
    }

    module._migrate_actor_resume_to_validated_checkpoint(state)

    assert state["actor_resume_checkpoint"] == str(learned.resolve())
    assert state["training_actor_checkpoint"] == str(learned.resolve())
    assert state["control_actor_checkpoint"] == str(initial)


def test_counterexample_selector_keeps_rejected_learned_policy() -> None:
    module = _script_module()
    shared_checks = {
        "collisions_zero": True,
        "deadlocks_zero": True,
        "teleports_zero": True,
        "episodes_not_terminated_early": True,
        "paired_all_episodes_eligible": False,
        "paired_safety_noninferior": True,
    }
    candidates = [
        {
            "label": "training_initial",
            "actor_checkpoint": Path("initial"),
            "acceptance_checks": shared_checks,
            "evaluation": {"score": -10.0, "critical_control_encounter_count": 2},
            "promotion": SimpleNamespace(promoted=False),
        },
        {
            "label": "validation_step_00000025",
            "actor_checkpoint": Path("step25"),
            "acceptance_checks": shared_checks,
            "evaluation": {"score": -20.0, "critical_control_encounter_count": 4},
            "promotion": SimpleNamespace(promoted=False),
        },
        {
            "label": "training_final",
            "actor_checkpoint": Path("final"),
            "acceptance_checks": shared_checks,
            "evaluation": {"score": -30.0, "critical_control_encounter_count": 6},
            "promotion": SimpleNamespace(promoted=False),
        },
    ]

    selected = module._select_counterexample_actor_candidate(candidates)

    assert selected is not None
    assert selected["label"] == "training_final"


def test_training_resume_keeps_aggregate_safe_candidate_for_learning() -> None:
    module = _script_module()
    checks = {
        "collisions_zero": True,
        "deadlocks_zero": True,
        "teleports_zero": True,
        "episodes_not_terminated_early": False,
        "completion_rate_meets_stage_threshold": True,
        "icv_completion_rate_meets_stage_threshold": True,
        "hdv_control_commands_zero": True,
        "paired_all_episodes_eligible": False,
        "paired_safety_noninferior": True,
        "paired_mean_icv_wait_improvement_meets_target": True,
        "paired_mean_icv_time_loss_improvement_meets_target": False,
    }
    candidate = {
        "label": "validation_step_00000050",
        "actor_checkpoint": Path("step50"),
        "accepted": False,
        "acceptance_checks": checks,
        "evaluation": {
            "score": -20.0,
            "icv_emergency_deceleration_event_count": 4,
            "critical_control_encounter_count": 2,
        },
    }

    selected = module._select_training_resume_actor_candidate([candidate])

    assert selected is candidate


def test_training_resume_does_not_discard_safe_learned_policy_for_initial_score() -> (
    None
):
    module = _script_module()
    checks = {
        "collisions_zero": True,
        "deadlocks_zero": True,
        "teleports_zero": True,
        "completion_rate_meets_stage_threshold": True,
        "icv_completion_rate_meets_stage_threshold": True,
        "hdv_control_commands_zero": True,
        "paired_safety_noninferior": True,
    }
    initial = {
        "label": "training_initial",
        "actor_checkpoint": Path("initial"),
        "accepted": False,
        "acceptance_checks": checks,
        "evaluation": {
            "score": -10.0,
            "icv_emergency_deceleration_event_count": 4,
            "critical_control_encounter_count": 2,
        },
    }
    learned = {
        "label": "training_final",
        "actor_checkpoint": Path("final"),
        "accepted": False,
        "acceptance_checks": checks,
        "evaluation": {
            "score": -10.001,
            "icv_emergency_deceleration_event_count": 4,
            "critical_control_encounter_count": 2,
        },
    }

    selected = module._select_training_resume_actor_candidate([initial, learned])

    assert selected is learned


def test_training_resume_still_rejects_collision_candidate() -> None:
    module = _script_module()
    candidate = {
        "label": "validation_step_00000050",
        "actor_checkpoint": Path("step50"),
        "accepted": False,
        "acceptance_checks": {
            "collisions_zero": False,
            "deadlocks_zero": True,
            "teleports_zero": True,
            "completion_rate_meets_stage_threshold": True,
            "icv_completion_rate_meets_stage_threshold": True,
            "hdv_control_commands_zero": True,
            "paired_safety_noninferior": True,
        },
        "evaluation": {"score": -20.0},
    }

    assert module._select_training_resume_actor_candidate([candidate]) is None


def test_incumbent_evaluation_reuses_only_checkpoint_bound_fixed_evidence(
    tmp_path: Path,
) -> None:
    module = _script_module()
    world = tmp_path / "world"
    actor = tmp_path / "actor"
    metric_fields = {
        field: 0 for field in module.V39EvaluationMetrics.__dataclass_fields__
    }
    metric_fields.update(
        {
            "episode_count": 2,
            "completion_rate": 1.0,
            "icv_completion_rate": 1.0,
            "score": -12.5,
        }
    )
    state = {
        "control_evaluation": metric_fields,
        "control_paired_evaluation_aggregate": {"episode_count": 2},
        "control_evaluation_world_model_checkpoint": str(world),
        "control_evaluation_actor_checkpoint": str(actor),
    }

    metrics, paired = module._incumbent_control_evaluation(
        spec={},
        iteration_dir=tmp_path / "iteration",
        state=state,
        world_model_checkpoint=world,
        actor_checkpoint=actor,
    )

    assert metrics is not None and metrics.score == -12.5
    assert paired == {"episode_count": 2}


def test_resume_does_not_overwrite_explicit_counterexample_actor(
    tmp_path: Path,
) -> None:
    module = _script_module()
    incumbent = tmp_path / "incumbent"
    safe = tmp_path / "safe"
    rejected = tmp_path / "rejected"
    for checkpoint in (incumbent, safe, rejected):
        checkpoint.mkdir()
        (checkpoint / "checkpoint.pkl").write_bytes(b"checkpoint")
        (checkpoint / "manifest.json").write_text("{}", encoding="utf-8")
    report = tmp_path / "iteration_report.json"
    report.write_text(
        json.dumps(
            {
                "actor_candidate_evaluations": [
                    {
                        "label": "step_25",
                        "actor_checkpoint": str(safe),
                        "accepted": False,
                        "acceptance_checks": {
                            "collisions_zero": True,
                            "deadlocks_zero": True,
                            "teleports_zero": True,
                            "episodes_not_terminated_early": True,
                            "completion_rate_meets_stage_threshold": True,
                            "icv_completion_rate_meets_stage_threshold": True,
                            "hdv_control_commands_zero": True,
                            "paired_all_episodes_eligible": True,
                            "paired_safety_noninferior": True,
                        },
                        "evaluation": {"score": -10.0},
                        "promotion": {"promoted": False},
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    state = {
        "actor_resume_checkpoint": str(incumbent),
        "control_actor_checkpoint": str(incumbent),
        "counterexample_world_model_checkpoint": "world",
        "counterexample_actor_checkpoint": str(rejected),
        "latest_candidate_promotion": {"promoted": False},
        "latest_report": str(report),
    }

    module._migrate_actor_resume_to_validated_checkpoint(state)

    assert state["actor_resume_checkpoint"] == str(safe.resolve())
    assert state["counterexample_actor_checkpoint"] == str(rejected)


def test_initial_actor_candidate_without_imagined_validation_is_reportable(
    tmp_path: Path,
) -> None:
    module = _script_module()
    checkpoint = tmp_path / "candidate_checkpoints/initial"
    checkpoint.mkdir(parents=True)
    (checkpoint / "manifest.json").write_text(
        json.dumps(
            {
                "global_step": 3125,
                "checkpoint_role": "real_environment_candidate",
                "eligible_for_online_evaluation": True,
            }
        ),
        encoding="utf-8",
    )
    history = tmp_path / "validation_history.csv"
    history.write_text(
        "global_step,actor_entropy\n3150,0.2\n",
        encoding="utf-8",
    )

    metrics = module._actor_validation_metrics(history, checkpoint)

    assert metrics == {
        "global_step": 3125.0,
        "actor_validation_metrics_available": 0.0,
    }


def test_residual_exploration_follows_supervision_noise_scale() -> None:
    module = _script_module()
    spec = {
        "collection_exploration_std": 0.12,
        "collection_residual_exploration_std": 0.30,
    }

    assert module._scaled_residual_exploration_std(spec, 0.12) == pytest.approx(0.30)
    assert module._scaled_residual_exploration_std(spec, 0.09) == pytest.approx(0.225)
    assert module._scaled_residual_exploration_std(spec, 0.0) == 0.0


def test_noninitial_actor_without_matching_validation_is_rejected(
    tmp_path: Path,
) -> None:
    module = _script_module()
    checkpoint = tmp_path / "candidate_checkpoints/step_00003125"
    checkpoint.mkdir(parents=True)
    (checkpoint / "manifest.json").write_text(
        json.dumps({"global_step": 3125}), encoding="utf-8"
    )
    history = tmp_path / "validation_history.csv"
    history.write_text(
        "global_step,actor_entropy\n3150,0.2\n",
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError, match="no matching validation row"):
        module._actor_validation_metrics(history, checkpoint)


def _actor_ready_world_metrics() -> dict[str, float]:
    return {
        "reward_loss": 1.8,
        "active_reward_mae": 1.1,
        "active_reward_mean_calibration_error": 0.2,
        "safety_priority_safety_event_reward_loss": 2.4,
        "safety_priority_safety_event_reward_mae": 1.8,
        "cost_loss": 0.06,
        "active_cost_prediction_mae": 0.20,
        "safety_priority_cost_loss": 0.10,
        "safety_priority_active_cost_prediction_mae": 0.21,
    }


def test_completed_world_and_actor_phases_are_reusable(tmp_path: Path) -> None:
    module = _script_module()
    replay_sha = "replay-sha"
    world = tmp_path / "world_model"
    world_checkpoint = world / "best_checkpoint"
    world_checkpoint.mkdir(parents=True)
    (world_checkpoint / "checkpoint.pkl").write_bytes(b"world")
    (world_checkpoint / "manifest.json").write_text(
        json.dumps(
            {
                "checkpoint_sha256": "world-sha",
                "replay_sha256": replay_sha,
            }
        ),
        encoding="utf-8",
    )
    (world / "run_manifest.json").write_text(
        json.dumps(
            {
                "completed_updates": 250,
                "training_replay_sha256": replay_sha,
                "best_checkpoint": {"checkpoint_sha256": "world-sha"},
                "best_validation_metrics": _actor_ready_world_metrics(),
                "start_step": 100,
                "best_step": 200,
                "best_checkpoint_post_update": True,
                "all_hard_errors_zero": True,
                "checkpoint_selection_contract": (
                    "matched_option_advantage_and_calibrated_reward_cost_"
                    "heldout_improvement"
                ),
                "causal_option_best_improved": True,
            }
        ),
        encoding="utf-8",
    )
    actor = tmp_path / "actor"
    checkpoints = [
        actor / "best_checkpoint",
        actor / "final_checkpoint",
        actor / "candidate_checkpoints/initial",
        actor / "candidate_checkpoints/step_00000025",
    ]
    for checkpoint in checkpoints:
        checkpoint.mkdir(parents=True)
        (checkpoint / "checkpoint.pkl").write_bytes(b"actor")
        (checkpoint / "manifest.json").write_text("{}", encoding="utf-8")
    history = actor / "validation_history.csv"
    history.write_text("global_step,actor_entropy\n25,0.2\n", encoding="utf-8")
    (actor / "training_summary.json").write_text(
        json.dumps(
            {
                "completed_updates": 100,
                "control_semantics": module.V39_CONTROL_SEMANTICS,
                "replay_sha256": replay_sha,
                "world_model_checkpoint_sha256": "world-sha",
                "checkpoint": str(checkpoints[0]),
                "resume_checkpoint": str(checkpoints[1]),
                "initial_checkpoint": str(checkpoints[2]),
                "validation_checkpoints": [str(checkpoints[3])],
                "validation_history": str(history),
            }
        ),
        encoding="utf-8",
    )

    world_run = module._reusable_world_model_run(
        world,
        expected_updates=250,
        replay_sha256=replay_sha,
    )
    actor_run = module._reusable_actor_run(
        actor,
        expected_updates=100,
        replay_sha256=replay_sha,
        world_model_checkpoint=world_checkpoint,
    )

    assert world_run is not None
    assert (
        module._reusable_world_model_run(
            world,
            expected_updates=250,
            replay_sha256=replay_sha,
            optimization={"reward_action_conditioned": True},
        )
        is None
    )
    assert actor_run is not None


def test_world_model_actor_gate_rejects_reset_initial_checkpoint() -> None:
    module = _script_module()
    run = {
        "start_step": 3050,
        "best_step": 3050,
        "best_checkpoint_post_update": False,
        "checkpoint_selection_contract": (
            "matched_option_advantage_and_calibrated_reward_cost_heldout_improvement"
        ),
        "causal_option_best_improved": False,
        "all_hard_errors_zero": True,
        "initial_validation": _actor_ready_world_metrics(),
        "best_validation_metrics": _actor_ready_world_metrics(),
    }

    assert not module._world_model_run_ready_for_actor(run)
    assert module._world_model_run_ready_for_actor(
        {
            **run,
            "best_step": 3350,
            "best_checkpoint_post_update": True,
            "causal_option_best_improved": True,
        }
    )
    assert module._world_model_run_ready_for_actor(
        {
            **run,
            "causal_option_transfer_approved": True,
            "resume_source_causal_approved": True,
            "initial_checkpoint_was_structurally_untrained": False,
        }
    )
    assert module._world_model_run_ready_for_actor(
        {
            **run,
            "best_step": 3350,
            "best_checkpoint_post_update": True,
            "causal_option_best_improved": True,
            "causal_option_transfer_approved": True,
            "resume_source_causal_approved": True,
            "initial_checkpoint_was_structurally_untrained": False,
        }
    )
    assert not module._world_model_run_ready_for_actor(
        {
            **run,
            "causal_option_transfer_approved": True,
            "resume_source_causal_approved": True,
            "initial_checkpoint_was_structurally_untrained": True,
        }
    )


def test_world_model_actor_gate_retains_proven_base_imagination_model() -> None:
    module = _script_module()
    initial = {
        **_actor_ready_world_metrics(),
        "option_cost_loss": 0.09,
        "option_cost_active_prediction_mae": 0.20,
    }
    run = {
        "start_step": 6000,
        "best_step": 6000,
        "best_checkpoint_post_update": False,
        "resume_source_causal_approved": True,
        "initial_checkpoint_was_structurally_untrained": False,
        "all_hard_errors_zero": True,
        "initial_validation": initial,
    }

    assert module._world_model_run_ready_for_actor(run)
    audit_only_option_failure = {
        **run,
        "initial_validation": {
            **initial,
            "option_cost_active_prediction_mae": 0.29,
        },
    }
    assert not module._world_model_run_ready_for_actor(audit_only_option_failure)
    assert module._world_model_run_ready_for_actor(
        {
            **audit_only_option_failure,
            "option_head_metrics_selected_for_actor": False,
        }
    )
    assert not module._world_model_run_ready_for_actor(
        {**run, "initial_validation": {**initial, "active_cost_prediction_mae": 0.4}}
    )
    assert not module._world_model_run_ready_for_actor(
        {**run, "initial_validation": {**initial, "active_reward_mae": 1.7}}
    )
    assert not module._world_model_run_ready_for_actor(
        {
            **run,
            "initial_validation": {
                **initial,
                "active_reward_mean_calibration_error": 0.56,
            },
        }
    )
    assert not module._world_model_run_ready_for_actor(
        {
            **run,
            "initial_validation": {
                **initial,
                "active_reward_mae": 0.2,
                "active_reward_mean_calibration_error": 0.251,
            },
        }
    )
    assert not module._world_model_run_ready_for_actor(
        {**run, "cost_action_conditioning_migrated": True}
    )


def test_world_model_actor_gate_allows_model_only_transfer_without_option_pairs() -> (
    None
):
    module = _script_module()
    run = {
        "start_step": 950,
        "best_step": 950,
        "best_checkpoint_post_update": False,
        "model_parameter_transfer_contract": ("teacher_free_v39_parameter_transfer_v1"),
        "resume_source_causal_approved": False,
        "initial_checkpoint_was_structurally_untrained": False,
        "all_hard_errors_zero": True,
        "option_head_metrics_selected_for_actor": False,
        "initial_validation": _actor_ready_world_metrics(),
    }
    assert module._world_model_run_ready_for_actor(run)

    run["initial_checkpoint_was_structurally_untrained"] = True
    assert not module._world_model_run_ready_for_actor(run)


def test_world_model_actor_gate_allows_dense_active_reward_calibration() -> None:
    module = _script_module()
    run = {
        "start_step": 1700,
        "best_step": 2020,
        "best_checkpoint_post_update": True,
        "checkpoint_selection_contract": (
            "action_conditioned_reward_calibration_with_frozen_dynamics_and_cost"
        ),
        "best_validation_active_reward_calibration_acceptable": True,
        "best_validation_active_reward_calibration_improved_at_least_half_percent": True,
        "validation_unique_active_reward_row_count": 125,
        "best_reward_base_parameter_hash": "reward-base",
        "initial_reward_base_parameter_hash": "reward-base",
        "best_cost_parameter_hash": "cost-base",
        "initial_cost_parameter_hash": "cost-base",
        "all_hard_errors_zero": True,
        "best_validation_metrics": _actor_ready_world_metrics(),
    }
    assert module._world_model_run_ready_for_actor(run)
    run["validation_unique_active_reward_row_count"] = 95
    assert not module._world_model_run_ready_for_actor(run)


def test_world_model_validation_rejection_retains_replay_and_training_pair(
    tmp_path: Path,
) -> None:
    module = _script_module()
    iteration_dir = tmp_path / "iteration_0000"
    replay = tmp_path / "episode/replay.npz"
    manifest = tmp_path / "episode/manifest.json"
    replay.parent.mkdir(parents=True)
    replay.write_bytes(b"replay")
    manifest.write_text("{}", encoding="utf-8")
    state = {
        "iteration": 0,
        "status": "training",
        "no_improvement_windows": 0,
        "control_world_model_checkpoint": "validated-world",
        "control_actor_checkpoint": "validated-actor",
        "training_world_model_checkpoint": "training-world",
        "training_actor_checkpoint": "training-actor",
        "world_model_resume_checkpoint": "training-world",
        "actor_resume_checkpoint": "training-actor",
        "engineering_failure": {"message": "old"},
    }
    world_run = {
        "start_step": 100,
        "best_step": 100,
        "best_checkpoint_post_update": False,
        "checkpoint_selection_contract": (
            "matched_option_advantage_and_calibrated_reward_cost_heldout_improvement"
        ),
        "causal_option_best_improved": False,
    }
    corpus = {
        "episode_count": 1,
        "transition_count": 20,
        "sources": [{"replay_path": str(replay), "manifest_path": str(manifest)}],
    }

    module._record_world_model_validation_rejection(
        spec={"stage_id": 4, "stage_name": "flow800"},
        output=tmp_path,
        state=state,
        iteration=0,
        iteration_dir=iteration_dir,
        corpus=corpus,
        world_run=world_run,
    )

    assert state["status"] == "training"
    assert state["iteration"] == 1
    assert state["world_model_resume_checkpoint"] == "training-world"
    assert state["training_world_model_checkpoint"] == "training-world"
    assert state["actor_resume_checkpoint"] == "training-actor"
    assert state["training_actor_checkpoint"] == "training-actor"
    assert state["replay_sources"] == [
        {
            "replay_path": str(replay.resolve()),
            "manifest_path": str(manifest.resolve()),
        }
    ]
    assert state["latest_diagnosis_code"] == ("world_model_causal_validation_failed")
    assert "engineering_failure" not in state
    assert (iteration_dir / "iteration_report.json").is_file()
    assert (iteration_dir / "diagnosis.json").is_file()


def test_reclassified_world_gate_rewinds_without_duplicate_replay(
    tmp_path: Path,
) -> None:
    module = _script_module()
    iteration_dir = tmp_path / "iteration_0002"
    world_dir = iteration_dir / "world_model"
    corpus_dir = iteration_dir / "replay_corpus"
    world_dir.mkdir(parents=True)
    corpus_dir.mkdir(parents=True)
    (world_dir / "run_manifest.json").write_text(
        json.dumps(
            {
                "completed_updates": 500,
                "training_replay_sha256": "replay-sha",
                "start_step": 4250,
                "best_step": 4750,
                "best_checkpoint_post_update": True,
                "all_hard_errors_zero": True,
                "checkpoint_selection_contract": (
                    "matched_option_advantage_and_calibrated_reward_cost_"
                    "heldout_improvement"
                ),
                "causal_option_best_improved": True,
                "causal_option_transfer_approved": True,
                "best_validation_metrics": _actor_ready_world_metrics(),
            }
        ),
        encoding="utf-8",
    )
    (corpus_dir / "manifest.json").write_text(
        json.dumps({"replay_sha256": "replay-sha"}), encoding="utf-8"
    )
    prior_source = {
        "replay_path": str(tmp_path / "iteration_0001/episode/replay.npz"),
        "manifest_path": str(tmp_path / "iteration_0001/episode/manifest.json"),
    }
    rejected_sources = [
        {
            "replay_path": str(iteration_dir / f"episode{index}/replay.npz"),
            "manifest_path": str(iteration_dir / f"episode{index}/manifest.json"),
        }
        for index in range(2)
    ]
    state = {
        "iteration": 3,
        "status": "training",
        "latest_diagnosis_code": "world_model_causal_validation_failed",
        "world_model_updates": 500,
        "replay_sources": [prior_source, *rejected_sources],
        "no_improvement_windows": 1,
        "world_model_validation_rejection_count": 2,
        "rejected_world_model_checkpoint": "rejected",
    }

    recovered = module._recover_reclassified_world_model_validation_rejection(
        spec={
            "stage_id": 5,
            "episodes_per_seed": 1,
            "train_seeds": [7],
            "validation_seeds": [42],
        },
        output=tmp_path,
        state=state,
    )

    assert recovered
    assert state["iteration"] == 2
    assert state["replay_sources"] == [prior_source]
    assert state["world_model_validation_rejection_count"] == 1
    assert state["no_improvement_windows"] == 0
    assert "rejected_world_model_checkpoint" not in state
    assert (iteration_dir / "world_model_gate_reclassification.json").is_file()


def test_world_model_optimization_change_reuses_rejected_iteration_replay_once(
    tmp_path: Path,
) -> None:
    module = _script_module()
    iteration_dir = tmp_path / "iteration_0001"
    world_dir = iteration_dir / "world_model"
    corpus_dir = iteration_dir / "replay_corpus"
    world_dir.mkdir(parents=True)
    corpus_dir.mkdir(parents=True)
    (world_dir / "run_manifest.json").write_text(
        json.dumps(
            {
                "completed_updates": 50,
                "training_replay_sha256": "replay-sha",
                "actor_calibration_heads_only_updates": True,
            }
        ),
        encoding="utf-8",
    )
    (corpus_dir / "manifest.json").write_text(
        json.dumps({"replay_sha256": "replay-sha"}), encoding="utf-8"
    )
    prior_source = {
        "replay_path": str(tmp_path / "iteration_0000/episode/replay.npz"),
        "manifest_path": str(tmp_path / "iteration_0000/episode/manifest.json"),
    }
    rejected_sources = [
        {
            "replay_path": str(iteration_dir / f"episode{index}/replay.npz"),
            "manifest_path": str(iteration_dir / f"episode{index}/manifest.json"),
        }
        for index in range(2)
    ]
    state = {
        "iteration": 2,
        "status": "training",
        "latest_diagnosis_code": "world_model_causal_validation_failed",
        "world_model_updates": 50,
        "replay_sources": [prior_source, *rejected_sources],
        "rejected_world_model_checkpoint": "rejected",
    }
    spec = {
        "stage_id": 5,
        "episodes_per_seed": 1,
        "train_seeds": [7],
        "validation_seeds": [42],
        "optimization": {
            "world_model_updates": 200,
            "actor_calibration_heads_only_updates": False,
        },
    }

    recovered = module._recover_rejected_world_model_optimization_change(
        spec=spec,
        output=tmp_path,
        state=state,
    )

    assert recovered
    assert state["iteration"] == 1
    assert state["replay_sources"] == [prior_source]
    assert state["world_model_updates"] == 200
    assert state["world_model_optimization_recovery_count"] == 1
    assert state["latest_diagnosis_code"] == (
        "world_model_retrain_after_optimization_change"
    )
    assert "rejected_world_model_checkpoint" not in state
    assert (iteration_dir / "world_model_optimization_recovery.json").is_file()


def test_random_exploration_episode_selection_has_exact_reproducible_quota() -> None:
    module = _script_module()

    assert not module._random_exploration_episode_keys(
        iteration=1,
        seeds=[7, 13, 21],
        repeats=2,
        fraction=0.0,
        namespace="train",
    )
    all_keys = module._random_exploration_episode_keys(
        iteration=1,
        seeds=[7, 13, 21],
        repeats=2,
        fraction=1.0,
        namespace="train",
    )
    assert len(all_keys) == 6
    first = module._random_exploration_episode_keys(
        iteration=1,
        seeds=[7, 13, 21],
        repeats=2,
        fraction=0.5,
        namespace="train",
    )
    assert len(first) == 3
    assert first == module._random_exploration_episode_keys(
        iteration=1,
        seeds=[7, 13, 21],
        repeats=2,
        fraction=0.5,
        namespace="train",
    )
    assert first != module._random_exploration_episode_keys(
        iteration=1,
        seeds=[7, 13, 21],
        repeats=2,
        fraction=0.5,
        namespace="validation",
    )


def test_episode_config_applies_curriculum_coordination_overrides(
    tmp_path: Path,
) -> None:
    module = _script_module()
    episode_dir = tmp_path / "episode"
    spec = {
        "stage_id": 2,
        "coordination": {
            "joint_conflict_profile_minimum_hdv_pet_seconds": 3.0,
            "minimum_pet": 2.5,
            "planning_horizon_seconds": 45.0,
            "joint_diffusion_mode": "shadow",
            "control_zone_distance_m": 120.0,
        },
        "episode": {
            "icv_penetration": 0.1,
            "route_generation": {},
        },
    }

    path = module._write_episode_config(
        spec=spec,
        path=episode_dir / "traffic.yaml",
        episode_dir=episode_dir,
        seed=73,
        repeat=0,
        split="validation",
    )

    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    overrides = raw["rule_baseline"]["overrides"]
    coordination = overrides["coordination"]
    assert coordination["joint_conflict_profile_minimum_hdv_pet_seconds"] == 3.0
    assert coordination["minimum_pet"] == 2.5
    assert coordination["planning_horizon_seconds"] == 45.0
    assert coordination["joint_conflict_profile_minimum_leading_hdv_pet_seconds"] == 1.5
    assert coordination["joint_conflict_profile_speed_step_mps"] == 0.1
    assert coordination["joint_required_stop_staging_buffer_m"] == 0.5
    assert coordination["joint_control_semantics"] == module.V39_CONTROL_SEMANTICS
    assert coordination["joint_diffusion_mode"] == "shadow"
    assert overrides["safety"]["stop_line_buffer"] == 0.5
    assert overrides["request"]["control_zone_distance"] == 120.0
    assert overrides["integration"]["hdv_priority_detection_distance"] == 120.0


def test_checkpoint_acceptance_requires_current_control_semantics(
    tmp_path: Path,
) -> None:
    module = _script_module()
    current = tmp_path / "current"
    predecessor = tmp_path / "predecessor"
    malformed = tmp_path / "malformed"
    world = tmp_path / "world" / "best_checkpoint"
    for checkpoint in (current, predecessor, malformed, world):
        checkpoint.mkdir(parents=True)
    (current / "manifest.json").write_text(
        json.dumps({"control_semantics": module.V39_CONTROL_SEMANTICS}),
        encoding="utf-8",
    )
    (predecessor / "manifest.json").write_text(
        json.dumps(
            {
                "control_semantics": (
                    "v39_bidirectional_sumo_priority_residual_coordination_v24"
                )
            }
        ),
        encoding="utf-8",
    )
    (malformed / "manifest.json").write_text("{", encoding="utf-8")
    (world / "manifest.json").write_text(
        json.dumps({"schema_version": "roadside_world_model"}),
        encoding="utf-8",
    )
    (world.parent / "run_manifest.json").write_text(
        json.dumps(
            {
                "option_return_contract": {
                    "control_semantics": module.V39_CONTROL_SEMANTICS
                },
                "option_advantage_contract": {
                    "control_semantics": module.V39_CONTROL_SEMANTICS
                },
            }
        ),
        encoding="utf-8",
    )

    assert module._checkpoint_uses_current_control_semantics(current)
    assert module._checkpoint_uses_current_control_semantics(world)
    assert not module._checkpoint_uses_current_control_semantics(predecessor)
    assert not module._checkpoint_uses_current_control_semantics(malformed)
    assert not module._checkpoint_uses_current_control_semantics(tmp_path / "missing")
