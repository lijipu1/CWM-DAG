from __future__ import annotations

from src.training.v39_supervision import (
    aggregate_v39_evaluation,
    select_v39_control_candidate,
    stage_acceptance,
    supervise_v39_plateau,
)


def _summary(wait: float = 1.0) -> dict:
    return {
        "generated_vehicle_count": 10,
        "arrived_vehicle_count": 10,
        "average_waiting_time": wait,
        "maximum_waiting_time": wait,
        "collision_count": 0,
        "teleport_count": 0,
        "deadlock_count": 0,
        "unnecessary_wait_count": 0,
        "maximum_unnecessary_wait_seconds": 0.0,
        "hdv_control_command_count": 0,
        "v39_selected_vehicle_count": 10,
        "v39_committed_vehicle_count": 10,
        "v39_st_graph_rejection_count": 0,
        "v39_shield_intervention_count": 0,
        "v39_command_counts": {"DREAMER_ENTER": 10},
        "measurement_metrics": {"throughput_vph": 200.0},
        "surrogate_safety": {
            "icv_involved_control_relevant_critical_encounter_count": 0
        },
        "dynamics": {
            "icv_harsh_braking_event_count": 0,
            "icv_emergency_deceleration_event_count": 0,
            "icv_high_jerk_sample_count": 0,
            "icv_minimum_acceleration_mps2": 0.0,
        },
    }


def test_v39_plateau_triggers_targeted_actor_search_instead_of_more_same() -> None:
    metrics = aggregate_v39_evaluation((_summary(wait=4.0),))
    decision = supervise_v39_plateau(
        metrics=metrics,
        previous_best_score=metrics.score + 1.0,
        previous_no_improvement_windows=2,
        patience=3,
        minimum_score_improvement=0.5,
        collection_exploration_std=0.08,
        world_model_updates=100,
        actor_updates=100,
        world_model_metrics={
            "active_reward_mae": 0.1,
            "active_reward_mean_calibration_error": 0.05,
            "active_reward_target_mean": 0.5,
            "cost_prediction_mae": 0.1,
        },
        actor_metrics={"actor_entropy": 0.5, "action_standard_deviation": 0.2},
    )

    assert decision.plateau
    assert decision.diagnosis_code == "delay_plateau_expand_policy_search"
    assert decision.next_actor_updates > 100
    assert decision.next_collection_exploration_std > 0.08
    assert decision.no_improvement_windows == 0


def test_v39_stage_zero_rejects_zero_throughput_instead_of_false_acceptance() -> None:
    summary = _summary(wait=34.5)
    summary.update(
        {
            "arrived_vehicle_count": 0,
            "maximum_waiting_time": 66.6,
            "v39_selected_vehicle_count": 100,
            "v39_committed_vehicle_count": 57,
            "v39_st_graph_rejection_count": 43,
        }
    )
    metrics = aggregate_v39_evaluation((summary,))

    accepted, checks = stage_acceptance(0, metrics)

    assert not accepted
    assert not checks["completion_rate_at_least_99_percent"]
    assert not checks["st_graph_rejection_rate_below_5_percent"]


def test_v39_stage_zero_accepts_a_causal_zero_wait_rollout() -> None:
    metrics = aggregate_v39_evaluation((_summary(wait=0.0),))

    accepted, checks = stage_acceptance(0, metrics)

    assert accepted
    assert all(checks.values())


def test_v39_stage_one_rejects_icv_emergency_deceleration() -> None:
    summary = _summary(wait=0.0)
    summary["dynamics"]["icv_emergency_deceleration_event_count"] = 1
    summary["dynamics"]["icv_minimum_acceleration_mps2"] = -4.5
    metrics = aggregate_v39_evaluation((summary,))

    accepted, checks = stage_acceptance(1, metrics)

    assert not accepted
    assert not checks["icv_emergency_deceleration_events_zero"]
    assert metrics.icv_emergency_deceleration_events_per_vehicle == 0.1


def test_v39_shield_rate_uses_vehicle_control_steps_not_commitments() -> None:
    summary = _summary(wait=0.0)
    summary.update(
        {
            "v39_committed_vehicle_count": 2,
            "v39_shield_intervention_count": 1,
            "v39_command_counts": {"DREAMER_ENTER": 99, "SUMO_WAIT": 1},
        }
    )

    metrics = aggregate_v39_evaluation((summary,))

    assert metrics.shield_intervention_opportunity_count == 100
    assert metrics.shield_intervention_rate == 0.01


def test_v39_promotion_rejects_icv_emergency_deceleration_regression() -> None:
    incumbent = aggregate_v39_evaluation((_summary(wait=1.0),))
    candidate_summary = _summary(wait=0.0)
    candidate_summary["dynamics"]["icv_emergency_deceleration_event_count"] = 1
    candidate = aggregate_v39_evaluation((candidate_summary,))

    decision = select_v39_control_candidate(
        candidate=candidate,
        incumbent=incumbent,
        candidate_accepted=False,
    )

    assert not decision.promoted
    assert decision.catastrophic_regression


def test_v39_catastrophic_failure_triggers_immediate_model_remediation() -> None:
    summary = _summary(wait=20.0)
    summary["arrived_vehicle_count"] = 0
    metrics = aggregate_v39_evaluation((summary,))

    decision = supervise_v39_plateau(
        metrics=metrics,
        previous_best_score=None,
        previous_no_improvement_windows=0,
        patience=3,
        minimum_score_improvement=0.5,
        collection_exploration_std=0.08,
        world_model_updates=100,
        actor_updates=100,
        world_model_metrics={
            "active_reward_mae": 0.46,
            "active_reward_mean_calibration_error": 0.45,
            "active_reward_target_mean": 0.56,
            "cost_prediction_mae": 0.01,
        },
        actor_metrics={"actor_entropy": 0.5, "action_standard_deviation": 0.2},
    )

    assert not decision.plateau
    assert decision.improved
    assert decision.diagnosis_code == (
        "world_model_underfit_collect_boundary_actions_and_update"
    )
    assert decision.next_world_model_updates == 200
    assert decision.no_improvement_windows == 0


def test_v39_causal_advantage_ready_prefers_actor_search_over_world_model_loop() -> None:
    metrics = aggregate_v39_evaluation((_summary(wait=1.0),))
    decision = supervise_v39_plateau(
        metrics=metrics,
        previous_best_score=metrics.score + 1.0,
        previous_no_improvement_windows=2,
        patience=3,
        minimum_score_improvement=0.5,
        collection_exploration_std=0.08,
        world_model_updates=250,
        actor_updates=100,
        world_model_metrics={
            "active_reward_mae": 0.54,
            "active_reward_mean_calibration_error": 0.51,
            "active_reward_target_mean": 0.94,
            "cost_prediction_mae": 0.09,
            "option_advantage_prediction_mae": 0.024,
            "option_advantage_prediction_sensitivity": 0.044,
            "option_advantage_target_magnitude": 0.039,
            "option_advantage_sign_accuracy": 0.73,
            "option_reward_active_residual_sensitivity": 0.033,
        },
        actor_metrics={
            "actor_entropy": 0.005,
            "action_standard_deviation": 0.038,
        },
    )

    assert decision.diagnosis_code == (
        "actor_collapse_on_causal_advantage_expand_policy_search"
    )
    assert decision.next_actor_updates == 100
    assert decision.next_world_model_updates == 250
    assert decision.next_collection_exploration_std > 0.08


def test_v39_actor_collapse_does_not_expand_an_existing_update_budget() -> None:
    metrics = aggregate_v39_evaluation((_summary(wait=1.0),))
    decision = supervise_v39_plateau(
        metrics=metrics,
        previous_best_score=metrics.score + 1.0,
        previous_no_improvement_windows=2,
        patience=3,
        minimum_score_improvement=0.5,
        collection_exploration_std=0.08,
        world_model_updates=250,
        actor_updates=400,
        world_model_metrics={
            "active_reward_mae": 0.54,
            "active_reward_mean_calibration_error": 0.51,
            "active_reward_target_mean": 0.94,
            "cost_prediction_mae": 0.09,
            "option_advantage_prediction_mae": 0.024,
            "option_advantage_prediction_sensitivity": 0.044,
            "option_advantage_target_magnitude": 0.039,
            "option_advantage_sign_accuracy": 0.73,
            "option_reward_active_residual_sensitivity": 0.033,
        },
        actor_metrics={
            "actor_entropy": 0.005,
            "action_standard_deviation": 0.038,
        },
    )

    assert decision.next_actor_updates == 200


def test_v39_degenerate_cost_credit_stops_expanding_actor_updates() -> None:
    summary = _summary(wait=1.0)
    summary["dynamics"]["icv_emergency_deceleration_event_count"] = 1
    metrics = aggregate_v39_evaluation((summary,))
    decision = supervise_v39_plateau(
        metrics=metrics,
        previous_best_score=metrics.score + 1.0,
        previous_no_improvement_windows=0,
        patience=3,
        minimum_score_improvement=0.5,
        collection_exploration_std=0.08,
        world_model_updates=250,
        actor_updates=350,
        world_model_metrics={
            "active_reward_mae": 0.1,
            "active_reward_mean_calibration_error": 0.05,
            "active_reward_target_mean": 0.5,
            "cost_prediction_mae": 0.1,
        },
        actor_metrics={
            "actor_entropy": 0.5,
            "action_standard_deviation": 0.2,
            "imagined_cost_by_field_pet_violation": 0.67,
            "imagined_cost_by_field_hdv_disturbance": 0.37,
            "imagined_incremental_cost_return_by_field_pet_violation": 1.0e-5,
            "imagined_incremental_cost_return_by_field_hdv_disturbance": -1.0e-5,
        },
    )

    assert decision.diagnosis_code == "actor_cost_credit_degenerate_review_objective"
    assert decision.next_actor_updates == 200
    assert decision.next_collection_exploration_std < 0.08
    assert decision.evidence["actor_cost_credit_gate"]["cost_credit_degenerate"]


def test_v39_real_environment_gate_rolls_back_collapsed_candidate() -> None:
    incumbent = aggregate_v39_evaluation((_summary(wait=1.0),))
    collapsed_summary = _summary(wait=60.0)
    collapsed_summary.update(
        {
            "arrived_vehicle_count": 2,
            "deadlock_count": 1,
            "training_terminated_early": True,
        }
    )
    candidate = aggregate_v39_evaluation((collapsed_summary,))

    decision = select_v39_control_candidate(
        candidate=candidate,
        incumbent=incumbent,
        candidate_accepted=False,
    )

    assert not decision.promoted
    assert decision.catastrophic_regression
    assert decision.reason == "rollback_catastrophic_real_environment_regression"


def test_v39_real_environment_gate_rolls_back_paired_safety_regression() -> None:
    incumbent = aggregate_v39_evaluation((_summary(wait=1.0),))
    candidate = aggregate_v39_evaluation((_summary(wait=0.5),))

    decision = select_v39_control_candidate(
        candidate=candidate,
        incumbent=incumbent,
        candidate_accepted=False,
        paired_safety_noninferior=False,
    )

    assert not decision.promoted
    assert decision.catastrophic_regression
    assert decision.reason == "rollback_paired_safety_regression"


def test_v39_real_environment_gate_rolls_back_paired_efficiency_regression() -> None:
    incumbent = aggregate_v39_evaluation((_summary(wait=1.0),))
    candidate = aggregate_v39_evaluation((_summary(wait=0.5),))

    decision = select_v39_control_candidate(
        candidate=candidate,
        incumbent=incumbent,
        candidate_accepted=False,
        paired_safety_noninferior=True,
        paired_efficiency_nonregression=False,
    )

    assert not decision.promoted
    assert not decision.catastrophic_regression
    assert decision.reason == "rollback_paired_efficiency_regression"


def test_v39_real_environment_gate_promotes_noninferior_candidate() -> None:
    incumbent = aggregate_v39_evaluation((_summary(wait=1.0),))
    candidate = aggregate_v39_evaluation((_summary(wait=0.8),))

    decision = select_v39_control_candidate(
        candidate=candidate,
        incumbent=incumbent,
        candidate_accepted=False,
    )

    assert decision.promoted
    assert not decision.catastrophic_regression


def test_v39_first_rejected_candidate_is_training_only() -> None:
    candidate = aggregate_v39_evaluation((_summary(wait=1.0),))

    decision = select_v39_control_candidate(
        candidate=candidate,
        incumbent=None,
        candidate_accepted=False,
    )

    assert not decision.promoted
    assert decision.reason == "initial_model_candidate_rejected_keep_training_only"
    assert decision.incumbent_score is None


def test_v39_gate_retains_better_incumbent_when_both_pass_stage() -> None:
    incumbent = aggregate_v39_evaluation((_summary(wait=0.5),))
    candidate = aggregate_v39_evaluation((_summary(wait=0.8),))

    decision = select_v39_control_candidate(
        candidate=candidate,
        incumbent=incumbent,
        candidate_accepted=True,
        incumbent_accepted=True,
    )

    assert not decision.promoted
    assert decision.reason == "retain_higher_scoring_stage_accepted_incumbent"


def test_v39_promotion_normalizes_failures_by_episode_count() -> None:
    failure = _summary(wait=1.0)
    failure["training_terminated_early"] = True
    failure["surrogate_safety"] = {
        "icv_involved_control_relevant_critical_encounter_count": 1
    }
    candidate = aggregate_v39_evaluation((failure,))
    incumbent = aggregate_v39_evaluation((failure, failure))

    decision = select_v39_control_candidate(
        candidate=candidate,
        incumbent=incumbent,
        candidate_accepted=False,
    )

    assert candidate.score == incumbent.score
    assert decision.promoted
    assert not decision.catastrophic_regression


def test_v39_stage_two_rejects_hdv_throughput_hiding_icv_failure() -> None:
    summary = _summary(wait=0.5)
    summary.update(
        {
            "generated_vehicle_count": 100,
            "arrived_vehicle_count": 90,
            "icv_count": 10,
            "icv_arrived_count": 0,
            "icv_average_waiting_time": 40.0,
            "icv_maximum_waiting_time": 80.0,
        }
    )

    metrics = aggregate_v39_evaluation((summary,))
    accepted, checks = stage_acceptance(2, metrics)

    assert not accepted
    assert metrics.icv_completion_rate == 0.0
    assert not checks["icv_completion_rate_at_least_99_percent"]


def test_v39_stage_two_accepts_safe_complete_mixed_traffic() -> None:
    summary = _summary(wait=0.5)
    summary.update(
        {
            "icv_count": 2,
            "icv_arrived_count": 2,
            "icv_average_waiting_time": 1.0,
            "icv_maximum_waiting_time": 3.0,
        }
    )

    metrics = aggregate_v39_evaluation((summary,))
    accepted, checks = stage_acceptance(2, metrics)

    assert accepted
    assert all(checks.values())


def test_v39_stage_two_uses_exact_route_pair_for_incremental_safety() -> None:
    summary = _summary(wait=0.0)
    summary["surrogate_safety"] = {
        "icv_involved_control_relevant_critical_encounter_count": 2
    }
    metrics = aggregate_v39_evaluation((summary,))
    paired = {
        "all_pairs_eligible": True,
        "all_penetrations_safety_noninferior": True,
        "all_pairs_no_regression": True,
    }

    accepted, checks = stage_acceptance(
        2,
        metrics,
        paired_aggregate=paired,
    )

    assert accepted
    assert checks["paired_safety_noninferior"]
    assert checks["paired_efficiency_nonregression"]


def test_v39_stage_two_rejects_paired_efficiency_regression() -> None:
    metrics = aggregate_v39_evaluation((_summary(wait=0.0),))
    paired = {
        "all_pairs_eligible": True,
        "all_penetrations_safety_noninferior": True,
        "all_pairs_no_regression": False,
    }

    accepted, checks = stage_acceptance(
        2,
        metrics,
        paired_aggregate=paired,
    )

    assert not accepted
    assert not checks["paired_efficiency_nonregression"]


def test_v39_stage_two_accepts_bounded_lowflow_safety_pareto_gain() -> None:
    metrics = aggregate_v39_evaluation((_summary(wait=0.0),))
    paired = {
        "all_pairs_eligible": True,
        "all_penetrations_safety_noninferior": True,
        "all_pairs_no_regression": False,
        "all_pairs_completion_noninferior": True,
        "all_pairs_hdv_externality_within_limit": True,
        "penetrations": [
            {
                "native_critical_encounter_count": 2,
                "controlled_critical_encounter_count": 1,
                "native_emergency_deceleration_count": 8,
                "controlled_emergency_deceleration_count": 0,
                "mean_icv_wait_improvement_seconds": 0.0,
                "maximum_icv_wait_regression_seconds": 0.0,
                "mean_icv_time_loss_improvement_seconds": -3.2,
                "maximum_icv_time_loss_regression_seconds": 6.62,
                "mean_throughput_delta_vph": -3.0,
            }
        ],
    }
    thresholds = {
        "paired_acceptance_mode": "lowflow_safety_pareto",
        "maximum_mean_icv_wait_regression_seconds": 0.25,
        "maximum_individual_icv_wait_regression_seconds": 0.5,
        "maximum_mean_icv_time_loss_regression_seconds": 3.5,
        "maximum_individual_icv_time_loss_regression_seconds": 7.0,
        "maximum_mean_throughput_loss_vph": 5.0,
    }

    accepted, checks = stage_acceptance(
        2,
        metrics,
        thresholds,
        paired_aggregate=paired,
    )

    assert accepted
    assert checks["paired_strict_safety_improvement"]
    assert checks["paired_mean_icv_time_loss_regression_bounded"]


def test_v39_stage_three_accepts_only_tightly_bounded_turn_comfort_tradeoff() -> None:
    metrics = aggregate_v39_evaluation((_summary(wait=0.0),))
    paired = {
        "all_pairs_eligible": True,
        "all_penetrations_safety_noninferior": True,
        "all_pairs_no_regression": False,
        "all_pairs_completion_noninferior": True,
        "all_pairs_hdv_externality_within_limit": True,
        "penetrations": [
            {
                "native_critical_encounter_count": 0,
                "controlled_critical_encounter_count": 0,
                "native_emergency_deceleration_count": 11,
                "controlled_emergency_deceleration_count": 0,
                "mean_icv_wait_improvement_seconds": 0.0875,
                "maximum_icv_wait_regression_seconds": 0.0,
                "mean_icv_time_loss_improvement_seconds": -0.025,
                "maximum_icv_time_loss_regression_seconds": 1.68,
                "mean_throughput_delta_vph": 0.0,
            }
        ],
    }
    thresholds = {
        "paired_acceptance_mode": "lowflow_safety_pareto",
        "maximum_mean_icv_wait_regression_seconds": 0.0,
        "maximum_individual_icv_wait_regression_seconds": 0.5,
        "maximum_mean_icv_time_loss_regression_seconds": 0.2,
        "maximum_individual_icv_time_loss_regression_seconds": 2.0,
        "maximum_mean_throughput_loss_vph": 0.0,
    }

    accepted, checks = stage_acceptance(
        3,
        metrics,
        thresholds,
        paired_aggregate=paired,
    )

    assert accepted
    assert checks["paired_strict_safety_improvement"]
    assert checks["paired_mean_icv_time_loss_regression_bounded"]
    assert checks["paired_individual_icv_time_loss_regression_bounded"]

    no_safety_gain = {
        **paired,
        "penetrations": [
            {
                **paired["penetrations"][0],
                "controlled_emergency_deceleration_count": 11,
            }
        ],
    }
    accepted_without_safety_gain, no_gain_checks = stage_acceptance(
        3,
        metrics,
        thresholds,
        paired_aggregate=no_safety_gain,
    )

    assert not accepted_without_safety_gain
    assert not no_gain_checks["paired_strict_safety_improvement"]


def test_v39_lowflow_pareto_requires_exact_route_pair_evidence() -> None:
    metrics = aggregate_v39_evaluation((_summary(wait=0.0),))

    accepted, checks = stage_acceptance(
        2,
        metrics,
        {"paired_acceptance_mode": "lowflow_safety_pareto"},
    )

    assert not accepted
    assert not checks["paired_evaluation_present"]


def test_v39_design_flow_requires_time_gain_with_wait_nonregression() -> None:
    metrics = aggregate_v39_evaluation((_summary(wait=0.0),))
    paired = {
        "all_pairs_eligible": True,
        "all_penetrations_safety_noninferior": True,
        "all_pairs_completion_noninferior": True,
        "all_pairs_hdv_externality_within_limit": True,
        "penetrations": [
            {
                "native_critical_encounter_count": 0,
                "controlled_critical_encounter_count": 0,
                "native_emergency_deceleration_count": 8,
                "controlled_emergency_deceleration_count": 1,
                "mean_icv_wait_improvement_seconds": 0.0,
                "maximum_icv_wait_regression_seconds": 0.0,
                "mean_icv_time_loss_improvement_seconds": 0.20,
                "maximum_icv_time_loss_regression_seconds": 1.0,
                "mean_throughput_delta_vph": 0.0,
            }
        ],
    }
    thresholds = {
        "paired_acceptance_mode": "design_flow_efficiency_improvement",
        "minimum_mean_icv_wait_improvement_seconds": 0.0,
        "minimum_mean_icv_time_loss_improvement_seconds": 0.10,
        "minimum_mean_throughput_delta_vph": 0.0,
        "maximum_individual_icv_wait_regression_seconds": 0.5,
        "maximum_individual_icv_time_loss_regression_seconds": 2.0,
    }

    accepted, checks = stage_acceptance(
        5,
        metrics,
        thresholds,
        paired_aggregate=paired,
    )

    assert accepted
    assert checks["paired_mean_icv_wait_improvement_meets_target"]
    assert checks["paired_mean_icv_time_loss_improvement_meets_target"]
    assert checks["paired_strict_safety_improvement"]

    regressed = {
        **paired,
        "penetrations": [
            {
                **paired["penetrations"][0],
                "mean_icv_time_loss_improvement_seconds": -0.01,
            }
        ],
    }
    rejected, rejected_checks = stage_acceptance(
        5,
        metrics,
        thresholds,
        paired_aggregate=regressed,
    )

    assert not rejected
    assert not rejected_checks[
        "paired_mean_icv_time_loss_improvement_meets_target"
    ]


def test_v39_highflow_accepts_native_relative_safety_pareto_gain() -> None:
    summary = _summary(wait=70.0)
    summary.update(
        {
            "arrived_vehicle_count": 9,
            "icv_count": 6,
            "icv_arrived_count": 5,
            "icv_average_waiting_time": 40.0,
            "icv_maximum_waiting_time": 70.0,
        }
    )
    metrics = aggregate_v39_evaluation((summary,))
    paired = {
        "all_pairs_eligible": True,
        "all_penetrations_safety_noninferior": True,
        "penetrations": [
            {
                "native_critical_encounter_count": 20,
                "controlled_critical_encounter_count": 10,
                "native_emergency_deceleration_count": 80,
                "controlled_emergency_deceleration_count": 10,
                "minimum_completion_rate_ratio": 0.99,
                "mean_all_vehicle_wait_improvement_seconds": -0.4,
                "mean_all_vehicle_time_loss_improvement_seconds": -1.2,
                "mean_hdv_wait_regression_seconds": 1.5,
                "mean_throughput_delta_vph": -10.0,
            }
        ],
    }
    thresholds = {
        "paired_acceptance_mode": "highflow_native_relative_pareto",
        "minimum_safety_reduction_fraction": 0.20,
        "minimum_completion_rate_ratio": 0.98,
        "maximum_mean_all_wait_regression_seconds": 1.0,
        "maximum_mean_all_time_loss_regression_seconds": 2.0,
        "maximum_mean_hdv_wait_regression_seconds": 3.0,
        "maximum_mean_throughput_loss_vph": 28.0,
    }

    accepted, checks = stage_acceptance(
        7,
        metrics,
        thresholds,
        paired_aggregate=paired,
    )

    assert accepted
    assert checks["paired_safety_reduction_meets_target"]
    assert checks["paired_completion_ratio_meets_target"]
    assert checks["paired_mean_all_time_loss_regression_bounded"]
    assert "completion_rate_meets_stage_threshold" not in checks
    assert "icv_maximum_wait_meets_stage_threshold" not in checks


def test_v39_highflow_rejects_completion_collapse_despite_safety_gain() -> None:
    metrics = aggregate_v39_evaluation((_summary(wait=0.0),))
    paired = {
        "all_pairs_eligible": True,
        "all_penetrations_safety_noninferior": True,
        "penetrations": [
            {
                "native_critical_encounter_count": 20,
                "controlled_critical_encounter_count": 1,
                "native_emergency_deceleration_count": 80,
                "controlled_emergency_deceleration_count": 1,
                "minimum_completion_rate_ratio": 0.75,
                "mean_all_vehicle_wait_improvement_seconds": 1.0,
                "mean_all_vehicle_time_loss_improvement_seconds": 1.0,
                "mean_hdv_wait_regression_seconds": 0.0,
                "mean_throughput_delta_vph": 0.0,
            }
        ],
    }

    accepted, checks = stage_acceptance(
        7,
        metrics,
        {
            "paired_acceptance_mode": "highflow_native_relative_pareto",
            "minimum_safety_reduction_fraction": 0.20,
            "minimum_completion_rate_ratio": 0.98,
            "maximum_mean_all_wait_regression_seconds": 1.0,
            "maximum_mean_all_time_loss_regression_seconds": 2.0,
            "maximum_mean_hdv_wait_regression_seconds": 3.0,
            "maximum_mean_throughput_loss_vph": 28.0,
        },
        paired_aggregate=paired,
    )

    assert not accepted
    assert not checks["paired_completion_ratio_meets_target"]


def test_v39_strict_stage_can_require_exact_route_pair_evidence() -> None:
    metrics = aggregate_v39_evaluation((_summary(wait=0.0),))

    accepted, checks = stage_acceptance(
        2,
        metrics,
        {"require_paired_evaluation": True},
    )

    assert not accepted
    assert not checks["paired_evaluation_present"]


def test_v39_stage_two_rejects_unbounded_lowflow_pareto_tradeoff() -> None:
    metrics = aggregate_v39_evaluation((_summary(wait=0.0),))
    paired = {
        "all_pairs_eligible": True,
        "all_penetrations_safety_noninferior": True,
        "all_pairs_completion_noninferior": True,
        "all_pairs_hdv_externality_within_limit": True,
        "penetrations": [
            {
                "native_critical_encounter_count": 2,
                "controlled_critical_encounter_count": 1,
                "native_emergency_deceleration_count": 8,
                "controlled_emergency_deceleration_count": 0,
                "mean_icv_wait_improvement_seconds": 0.0,
                "maximum_icv_wait_regression_seconds": 0.0,
                "mean_icv_time_loss_improvement_seconds": -4.0,
                "maximum_icv_time_loss_regression_seconds": 8.0,
                "mean_throughput_delta_vph": -6.0,
            }
        ],
    }

    accepted, checks = stage_acceptance(
        2,
        metrics,
        {
            "paired_acceptance_mode": "lowflow_safety_pareto",
            "maximum_mean_icv_time_loss_regression_seconds": 3.5,
            "maximum_individual_icv_time_loss_regression_seconds": 7.0,
            "maximum_mean_throughput_loss_vph": 5.0,
        },
        paired_aggregate=paired,
    )

    assert not accepted
    assert not checks["paired_mean_icv_time_loss_regression_bounded"]
    assert not checks["paired_individual_icv_time_loss_regression_bounded"]
    assert not checks["paired_throughput_regression_bounded"]


def test_v39_dense_stage_does_not_advance_on_icv_tail_failure() -> None:
    summary = _summary(wait=1.0)
    summary.update(
        {
            "icv_count": 10,
            "icv_arrived_count": 8,
            "icv_average_waiting_time": 25.0,
            "icv_maximum_waiting_time": 70.0,
        }
    )
    metrics = aggregate_v39_evaluation((summary,))

    accepted, checks = stage_acceptance(
        3,
        metrics,
        {
            "minimum_icv_completion_rate": 0.98,
            "maximum_icv_average_wait_seconds": 10.0,
            "maximum_icv_wait_seconds": 30.0,
        },
    )

    assert not accepted
    assert not checks["icv_completion_rate_meets_stage_threshold"]
    assert not checks["icv_average_wait_meets_stage_threshold"]
    assert not checks["icv_maximum_wait_meets_stage_threshold"]
