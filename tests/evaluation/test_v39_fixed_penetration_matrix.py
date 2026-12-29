from __future__ import annotations

import importlib.util
from pathlib import Path

import yaml
import pytest


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/163_run_v39_fixed_penetration_paired_matrix.py"
SPEC = importlib.util.spec_from_file_location("v39_fixed_penetration_matrix", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_paired_base_applies_curriculum_coordination_overrides(
    tmp_path: Path,
) -> None:
    curriculum = MODULE._load_curriculum(
        ROOT / "configs/curriculum/v39_stage_2b_conflict_rich_10.yaml"
    )

    output = MODULE._write_base(curriculum, tmp_path / "paired.yaml", penetration=0.1)

    raw = yaml.safe_load(output.read_text(encoding="utf-8"))
    overrides = raw["rule_baseline"]["overrides"]
    coordination = overrides["coordination"]
    assert coordination["joint_conflict_profile_minimum_hdv_pet_seconds"] == 2.7
    assert coordination["joint_conflict_profile_minimum_leading_hdv_pet_seconds"] == 1.5
    assert coordination["joint_conflict_profile_speed_step_mps"] == 0.1
    assert coordination["joint_required_stop_staging_buffer_m"] == 0.5
    assert coordination["joint_control_semantics"] == MODULE.V39_CONTROL_SEMANTICS
    assert coordination["joint_diffusion_mode"] == "disabled"
    assert overrides["safety"]["stop_line_buffer"] == 0.5
    assert overrides["request"]["control_zone_distance"] == 100.0
    acceptance = curriculum["acceptance"]
    assert acceptance["paired_acceptance_mode"] == "lowflow_safety_pareto"
    assert acceptance["maximum_mean_icv_time_loss_regression_seconds"] == 3.0
    assert acceptance["maximum_individual_icv_time_loss_regression_seconds"] == 3.2


def test_paired_base_can_override_control_zone_for_diagnostic(
    tmp_path: Path,
) -> None:
    curriculum = MODULE._load_curriculum(
        ROOT / "configs/curriculum/v39_stage_5_flow1400_10.yaml"
    )

    output = MODULE._write_base(
        curriculum,
        tmp_path / "paired.yaml",
        penetration=0.1,
        control_zone_distance_m=120.0,
    )

    raw = yaml.safe_load(output.read_text(encoding="utf-8"))
    overrides = raw["rule_baseline"]["overrides"]
    assert overrides["request"]["control_zone_distance"] == 120.0
    assert overrides["integration"]["hdv_priority_detection_distance"] == 120.0
    assert overrides["integration"]["hdv_hard_safety_preview_distance_m"] == 120.0


def test_flow800_curriculum_preserves_current_dreamer_learning_contract() -> None:
    curriculum = MODULE._load_curriculum(
        ROOT / "configs/curriculum/v39_stage_4_flow800_10.yaml"
    )

    optimization = curriculum["optimization"]
    coordination = curriculum["coordination"]
    acceptance = curriculum["acceptance"]
    assert curriculum["random_exploration_episode_fraction"] == 0.5
    assert curriculum["random_validation_exploration_episode_fraction"] == 0.5
    assert curriculum["stage_name"].startswith(
        "v104_priority_quantized_one_shot_wait_replan"
    )
    assert curriculum["coordination"][
        "joint_conflict_profile_quantization_guard_seconds"
    ] == pytest.approx(0.2)
    assert optimization["option_advantage_head"] is False
    assert optimization["option_reward_head"] is False
    assert optimization["option_cost_head"] is False
    assert optimization["option_action_semantic_canonicalization"] is True
    assert optimization["option_state_action_interaction"] is False
    assert optimization["causal_option_heads_only_updates"] is False
    assert optimization.get("actor_prediction_heads_only_updates", False) is False
    assert optimization["reward_action_calibration_only_updates"] is True
    assert optimization["world_model_learning_rate"] == 5.0e-5
    assert optimization["world_model_updates"] == 750
    assert optimization["validation_sample_count"] == 1024
    assert optimization["safety_validation_contract_version"] == (
        "cost_hurdle_frozen_reward_calibration_v3"
    )
    assert optimization["safety_priority_fraction"] == 0.25
    assert optimization["positive_cost_loss_weight"] == 8.0
    assert optimization["adaptive_positive_cost_field_weighting"] is False
    assert optimization["option_advantage_loss_weight"] == 5.0
    assert optimization["reward_action_conditioned"] is True
    assert optimization["cost_action_conditioned"] is True
    assert optimization["transition_action_interaction"] is True
    assert optimization["transition_action_architecture"] == (
        "gated_state_baseline_residual_v1"
    )
    assert optimization["delay_regularization"] == 0.15
    assert optimization["counterfactual_incremental_cost"] is False
    assert optimization["causal_option_reward"] is False
    assert optimization["causal_option_advantage_scale"] == 0.0
    assert optimization["causal_preference_ranking_scale"] == 0.0
    assert optimization["option_cost_auxiliary_scale"] == 0.0
    assert coordination["v39_learned_icv_authority_enabled"] is True
    assert coordination["v39_native_free_flow_slot_handoff_enabled"] is False
    assert acceptance["require_paired_evaluation"] is True
    assert acceptance["maximum_mean_icv_time_loss_regression_seconds"] == 0.5
    assert acceptance["maximum_individual_icv_time_loss_regression_seconds"] == 2.0


def test_flow400_curriculum_uses_v101_teacher_free_imagined_learning_contract() -> None:
    curriculum = MODULE._load_curriculum(
        ROOT / "configs/curriculum/v39_stage_3_flow400_10.yaml"
    )

    optimization = curriculum["optimization"]
    coordination = curriculum["coordination"]
    acceptance = curriculum["acceptance"]
    assert curriculum["stage_name"].startswith(
        "v104_priority_quantized_one_shot_wait_replan"
    )
    assert optimization["world_model_updates"] == 750
    assert optimization["actor_updates"] == 100
    assert optimization["actor_imagination_exploration_std"] == 0.25
    assert optimization["cost_head_only_updates"] is False
    assert optimization["reward_action_conditioned"] is True
    assert optimization["cost_action_conditioned"] is True
    assert optimization["transition_action_architecture"] == (
        "gated_state_baseline_residual_v1"
    )
    assert optimization["safety_validation_contract_version"] == "cost_hurdle_v2"
    assert optimization["optimizer_reset_contract_version"] == "objective_aware_v2"
    assert optimization["positive_cost_loss_weight"] == 8.0
    assert optimization["adaptive_positive_cost_field_weighting"] is False
    assert optimization["option_cost_auxiliary_scale"] == 0.0
    assert optimization["option_cost_head"] is False
    assert optimization["option_reward_head"] is False
    assert optimization["option_advantage_head"] is False
    assert optimization["option_state_action_interaction"] is False
    assert optimization["option_action_semantic_canonicalization"] is True
    assert coordination["control_zone_distance_m"] == 100.0
    assert (
        curriculum["episode"]["route_generation"]["spawn_distance_to_stop_line"]
        == 150.0
    )
    assert coordination["v39_learned_icv_authority_enabled"] is True
    assert coordination["v39_native_free_flow_slot_handoff_enabled"] is False
    assert acceptance["paired_acceptance_mode"] == "lowflow_safety_pareto"


def test_flow1400_curriculum_requires_positive_design_flow_efficiency() -> None:
    curriculum = MODULE._load_curriculum(
        ROOT / "configs/curriculum/v39_stage_5_flow1400_10.yaml"
    )

    optimization = curriculum["optimization"]
    acceptance = curriculum["acceptance"]
    assert curriculum["episode"]["target_vehicles_per_hour"] == 1400
    assert curriculum["episode"]["icv_penetration"] == 0.1
    assert acceptance["paired_acceptance_mode"] == (
        "design_flow_efficiency_improvement"
    )
    assert acceptance["minimum_mean_icv_wait_improvement_seconds"] == 0.0
    assert acceptance["minimum_mean_icv_time_loss_improvement_seconds"] > 0.0
    assert acceptance["require_strict_paired_safety_improvement"] is True
    assert acceptance["maximum_individual_icv_wait_regression_seconds"] == 0.5
    assert acceptance["maximum_individual_icv_time_loss_regression_seconds"] == 6.5
    assert optimization["service_denial_regularization"] == 2.0
    assert curriculum["stage_name"].startswith(
        "v104_priority_quantized_one_shot_wait_replan"
    )
    assert optimization["speed_regularization"] == 0.08
    assert optimization["delay_regularization"] == 0.15
    assert optimization["actor_imagination_exploration_std"] == 0.08
    assert optimization["causal_option_reward"] is False
    assert optimization["causal_option_advantage_scale"] == 0.0
    assert optimization["causal_preference_ranking_scale"] == 0.0
    assert optimization["environment_winner_residual_anchor_scale"] == 0.0
    assert curriculum["coordination"]["minimum_pet"] == 2.0
    assert optimization["world_model_updates"] == 500
    assert optimization["actor_updates"] == 100
    assert optimization["cost_head_only_updates"] is False
    assert optimization["reward_action_conditioned"] is True
    assert optimization["cost_action_conditioned"] is True
    assert optimization["transition_action_interaction"] is True
    assert optimization["transition_action_architecture"] == (
        "gated_state_baseline_residual_v1"
    )
    assert optimization["cost_hurdle_head"] is True
    assert optimization["validation_sample_count"] == 1024
    assert (
        curriculum["coordination"]["joint_conflict_profile_minimum_hdv_pet_seconds"]
        == 2.0
    )
    assert optimization["causal_countertrend_priority_fraction"] == 0.04
    assert optimization["causal_boundary_priority_fraction"] == 0.04
    assert (
        optimization["safety_priority_fraction"]
        + optimization["causal_countertrend_priority_fraction"]
        + optimization["causal_boundary_priority_fraction"]
        + optimization["active_action_priority_fraction"]
        <= 1.0
    )
    assert optimization["causal_option_heads_only_updates"] is False
    assert optimization["actor_prediction_heads_only_updates"] is False
    assert optimization["actor_calibration_heads_only_updates"] is False
    assert optimization["reward_action_calibration_only_updates"] is True
    assert optimization["reward_cost_heads_only_updates"] is False
    assert optimization["safety_event_reward_loss_weight"] == 1.0
    assert optimization["safety_priority_fraction"] == 0.25
    assert optimization["positive_cost_loss_weight"] == 8.0
    assert optimization["adaptive_positive_cost_field_weighting"] is False
    assert optimization["world_model_learning_rate"] == 5.0e-6
    assert optimization["delay_logit_temperature"] == 1.0
    assert optimization["speed_logit_temperature"] == 1.0
    assert optimization["delay_residual_bias"] == 0.0
    assert optimization["speed_reduction_bias"] == 0.0
    assert (
        curriculum["coordination"]["v39_native_no_regret_on_rolling_hdv_rollback"]
        is False
    )
    assert curriculum["coordination"]["v39_learned_icv_authority_enabled"] is True
    assert curriculum["coordination"]["v39_conflict_local_execution_enabled"] is False
    assert (
        curriculum["coordination"]["v39_native_free_flow_slot_handoff_enabled"] is False
    )
    assert (
        curriculum["coordination"]["v39_explicit_open_native_capture_enabled"] is False
    )
    assert (
        curriculum["coordination"][
            "v39_explicit_open_native_capture_minimum_duration_seconds"
        ]
        == 0.4
    )
    assert (
        curriculum["coordination"]["v39_forecast_delay_native_capture_enabled"] is False
    )
    assert (
        curriculum["coordination"][
            "v39_forecast_delay_native_capture_minimum_delay_seconds"
        ]
        == 2.0
    )
    assert (
        curriculum["coordination"]["v39_provisional_cumulative_replan_delay_seconds"]
        == 30.0
    )


def test_flow1400_p020_keeps_diagnostic_contrasts_out_of_actor_loss() -> None:
    curriculum = MODULE._load_curriculum(
        ROOT / "configs/curriculum/v39_stage_5_flow1400_20.yaml"
    )
    optimization = curriculum["optimization"]

    assert curriculum["stage_id"] == 7
    assert curriculum["stage_name"].startswith(
        "v104_priority_quantized_one_shot_wait_replan"
    )
    assert curriculum["episode"]["icv_penetration"] == 0.2
    assert optimization["causal_option_heads_only_updates"] is False
    assert optimization["causal_option_reward"] is False
    assert optimization["causal_option_advantage_scale"] == 0.0
    assert optimization["detach_absolute_option_reward_for_actor"] is False
    assert optimization["causal_advantage_sequence_fraction"] == 0.0
    assert optimization["causal_countertrend_sequence_fraction"] == 0.0
    assert optimization["causal_preference_ranking_scale"] == 0.0
    assert optimization["actor_imagination_exploration_std"] == 0.08
    assert optimization["actor_learning_rate"] == 3.0e-5
    assert optimization["initial_cost_multipliers"][4] == 6.0
    assert optimization["reward_action_calibration_only_updates"] is False
    assert optimization["reward_semantics_heads_only_updates"] is False
    assert optimization["reward_head_only_updates"] is True
    assert optimization["option_cost_head"] is False
    assert optimization["option_reward_head"] is False
    assert optimization["option_advantage_head"] is False
    assert (
        curriculum["coordination"]["v39_forecast_delay_native_capture_enabled"] is False
    )
    assert (
        curriculum["coordination"][
            "v39_forecast_delay_native_capture_minimum_wait_seconds"
        ]
        == 10.0
    )
    assert (
        curriculum["coordination"][
            "v39_native_capture_service_order_protection_enabled"
        ]
        is False
    )
    assert curriculum["coordination"]["v39_conflict_local_execution_enabled"] is False
    assert (
        curriculum["coordination"]["v39_native_no_regret_reactivation_distance_m"]
        == 100.0
    )
