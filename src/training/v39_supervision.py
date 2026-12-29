from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence


V39_SUPERVISION_SCHEMA = "v39_fixed_validation_plateau_supervision_v3"


@dataclass(frozen=True)
class V39EvaluationMetrics:
    episode_count: int
    generated_vehicle_count: int
    arrived_vehicle_count: int
    completion_rate: float
    icv_count: int
    icv_arrived_count: int
    icv_completion_rate: float
    icv_average_waiting_time: float
    icv_maximum_waiting_time: float
    throughput_vph: float
    average_waiting_time: float
    maximum_waiting_time: float
    collision_count: int
    teleport_count: int
    deadlock_count: int
    critical_control_encounter_count: int
    icv_harsh_braking_event_count: int
    icv_emergency_deceleration_event_count: int
    icv_high_jerk_sample_count: int
    icv_minimum_acceleration_mps2: float
    icv_harsh_braking_events_per_vehicle: float
    icv_emergency_deceleration_events_per_vehicle: float
    icv_high_jerk_samples_per_vehicle: float
    unnecessary_wait_count: int
    maximum_unnecessary_wait_seconds: float
    st_graph_rejection_rate: float
    shield_intervention_rate: float
    shield_intervention_opportunity_count: int
    selected_commit_rate: float
    hdv_control_command_count: int
    training_terminated_episode_count: int
    score: float


@dataclass(frozen=True)
class V39PlateauDecision:
    plateau: bool
    improved: bool
    best_score: float
    no_improvement_windows: int
    next_collection_exploration_std: float
    next_world_model_updates: int
    next_actor_updates: int
    diagnosis_code: str
    evidence: Mapping[str, Any]


@dataclass(frozen=True)
class V39CandidatePromotion:
    promoted: bool
    reason: str
    incumbent_score: float | None
    candidate_score: float
    score_delta: float | None
    catastrophic_regression: bool


def select_v39_control_candidate(
    *,
    candidate: V39EvaluationMetrics,
    incumbent: V39EvaluationMetrics | None,
    candidate_accepted: bool,
    incumbent_accepted: bool = False,
    score_tolerance: float = 0.5,
    paired_safety_noninferior: bool | None = None,
    paired_efficiency_nonregression: bool | None = None,
) -> V39CandidatePromotion:
    """Gate checkpoint promotion on real SUMO behavior, not imagined return."""
    if score_tolerance < 0.0 or not math.isfinite(score_tolerance):
        raise ValueError("v39 candidate score tolerance is invalid.")
    if incumbent is None:
        promoted = bool(candidate_accepted)
        return V39CandidatePromotion(
            promoted=promoted,
            reason=(
                "initial_model_candidate_passed_stage_acceptance"
                if promoted
                else "initial_model_candidate_rejected_keep_training_only"
            ),
            incumbent_score=None,
            candidate_score=candidate.score,
            score_delta=None,
            catastrophic_regression=False,
        )
    delta = candidate.score - incumbent.score
    candidate_episodes = max(1, candidate.episode_count)
    incumbent_episodes = max(1, incumbent.episode_count)
    catastrophic = bool(
        paired_safety_noninferior is False
        or candidate.completion_rate + 0.02 < incumbent.completion_rate
        or candidate.icv_completion_rate + 0.02 < incumbent.icv_completion_rate
        or candidate.collision_count / candidate_episodes
        > incumbent.collision_count / incumbent_episodes
        or candidate.teleport_count / candidate_episodes
        > incumbent.teleport_count / incumbent_episodes
        or candidate.deadlock_count / candidate_episodes
        > incumbent.deadlock_count / incumbent_episodes
        or candidate.critical_control_encounter_count / candidate_episodes
        > incumbent.critical_control_encounter_count / incumbent_episodes
        or candidate.icv_emergency_deceleration_events_per_vehicle
        > incumbent.icv_emergency_deceleration_events_per_vehicle + 1.0e-9
        or candidate.training_terminated_episode_count / candidate_episodes
        > incumbent.training_terminated_episode_count / incumbent_episodes
    )
    if catastrophic:
        promoted = False
        reason = (
            "rollback_paired_safety_regression"
            if paired_safety_noninferior is False
            else "rollback_catastrophic_real_environment_regression"
        )
    elif incumbent_accepted and not candidate_accepted:
        promoted = False
        reason = "retain_stage_accepted_incumbent"
    elif incumbent_accepted and candidate_accepted and delta < 0.0:
        promoted = False
        reason = "retain_higher_scoring_stage_accepted_incumbent"
    elif candidate_accepted:
        promoted = True
        reason = "candidate_passed_stage_acceptance_without_regression"
    elif paired_efficiency_nonregression is False:
        promoted = False
        reason = "rollback_paired_efficiency_regression"
    elif delta < -score_tolerance:
        promoted = False
        reason = "rollback_real_environment_score_regression"
    else:
        promoted = True
        reason = "candidate_noninferior_in_real_environment"
    return V39CandidatePromotion(
        promoted=promoted,
        reason=reason,
        incumbent_score=incumbent.score,
        candidate_score=candidate.score,
        score_delta=delta,
        catastrophic_regression=catastrophic,
    )


def aggregate_v39_evaluation(
    summaries: Sequence[Mapping[str, Any]],
) -> V39EvaluationMetrics:
    if not summaries:
        raise ValueError("v39 evaluation requires at least one episode summary.")
    generated = sum(int(row.get("generated_vehicle_count", 0)) for row in summaries)
    arrived = sum(int(row.get("arrived_vehicle_count", 0)) for row in summaries)
    icv_count = sum(
        int(row.get("icv_count", row.get("generated_vehicle_count", 0)))
        for row in summaries
    )
    icv_arrived = sum(
        int(row.get("icv_arrived_count", row.get("arrived_vehicle_count", 0)))
        for row in summaries
    )
    weights = [max(1, int(row.get("generated_vehicle_count", 0))) for row in summaries]
    weight_sum = sum(weights)

    def weighted(key: str) -> float:
        return (
            sum(
                float(row.get(key, 0.0) or 0.0) * weight
                for row, weight in zip(summaries, weights, strict=True)
            )
            / weight_sum
        )

    throughput = sum(
        float(row.get("measurement_metrics", {}).get("throughput_vph", 0.0))
        for row in summaries
    ) / len(summaries)
    collision = sum(int(row.get("collision_count", 0)) for row in summaries)
    teleport = sum(int(row.get("teleport_count", 0)) for row in summaries)
    deadlock = sum(int(row.get("deadlock_count", 0)) for row in summaries)
    critical = sum(
        int(
            row.get("surrogate_safety", {}).get(
                "icv_involved_control_relevant_critical_encounter_count", 0
            )
        )
        for row in summaries
    )
    icv_harsh_braking = sum(
        int(row.get("dynamics", {}).get("icv_harsh_braking_event_count", 0))
        for row in summaries
    )
    icv_emergency_deceleration = sum(
        int(row.get("dynamics", {}).get("icv_emergency_deceleration_event_count", 0))
        for row in summaries
    )
    icv_high_jerk = sum(
        int(row.get("dynamics", {}).get("icv_high_jerk_sample_count", 0))
        for row in summaries
    )
    icv_minimum_acceleration = min(
        (
            float(
                row.get("dynamics", {}).get("icv_minimum_acceleration_mps2", 0.0) or 0.0
            )
            for row in summaries
        ),
        default=0.0,
    )
    unnecessary = sum(int(row.get("unnecessary_wait_count", 0)) for row in summaries)
    maximum_wait = max(
        float(row.get("maximum_waiting_time", 0.0) or 0.0) for row in summaries
    )
    maximum_unnecessary = max(
        float(row.get("maximum_unnecessary_wait_seconds", 0.0) or 0.0)
        for row in summaries
    )
    selected = sum(int(row.get("v39_selected_vehicle_count", 0)) for row in summaries)
    committed = sum(int(row.get("v39_committed_vehicle_count", 0)) for row in summaries)
    rejected = sum(int(row.get("v39_st_graph_rejection_count", 0)) for row in summaries)
    shield = sum(int(row.get("v39_shield_intervention_count", 0)) for row in summaries)
    shield_opportunities = sum(
        (
            sum(
                max(0, int(count))
                for count in row.get("v39_command_counts", {}).values()
            )
            if isinstance(row.get("v39_command_counts"), Mapping)
            else max(0, int(row.get("v39_committed_vehicle_count", 0)))
        )
        for row in summaries
    )
    hdv_commands = sum(
        int(row.get("hdv_control_command_count", 0)) for row in summaries
    )
    terminated = sum(
        bool(row.get("training_terminated_early", False)) for row in summaries
    )
    completion = arrived / generated if generated else 0.0
    average_wait = weighted("average_waiting_time")
    icv_average_wait = sum(
        float(
            row.get(
                "icv_average_waiting_time",
                row.get("average_waiting_time", 0.0),
            )
            or 0.0
        )
        * int(row.get("icv_count", row.get("generated_vehicle_count", 0)))
        for row in summaries
    ) / max(1, icv_count)
    icv_maximum_wait = max(
        float(
            row.get(
                "icv_maximum_waiting_time",
                row.get("maximum_waiting_time", 0.0),
            )
            or 0.0
        )
        for row in summaries
    )
    rejection_rate = rejected / max(1, selected)
    # A shield intervention and a controller command are both counted per
    # vehicle-control step. Commitments are counted once per option and cannot
    # be used as the denominator for this temporal intervention frequency.
    shield_rate = shield / max(1, shield_opportunities)
    commit_rate = committed / max(1, selected)
    episode_count = max(1, len(summaries))
    icv_harsh_rate = icv_harsh_braking / max(1, icv_count)
    icv_emergency_rate = icv_emergency_deceleration / max(1, icv_count)
    icv_high_jerk_rate = icv_high_jerk / max(1, icv_count)
    score = (
        100.0 * completion
        + 0.01 * throughput
        - 2.0 * average_wait
        - 0.25 * maximum_wait
        - 50.0 * collision / episode_count
        - 30.0 * teleport / episode_count
        - 30.0 * deadlock / episode_count
        - 25.0 * critical / episode_count
        - 2.0 * icv_harsh_rate
        - 20.0 * icv_emergency_rate
        - 0.1 * icv_high_jerk_rate
        - 5.0 * unnecessary / episode_count
        - 5.0 * maximum_unnecessary
        - 10.0 * rejection_rate
        - 10.0 * shield_rate
        - 10.0 * terminated / episode_count
    )
    values = (
        completion,
        icv_arrived / icv_count if icv_count else 0.0,
        icv_average_wait,
        icv_maximum_wait,
        throughput,
        average_wait,
        maximum_wait,
        maximum_unnecessary,
        rejection_rate,
        shield_rate,
        commit_rate,
        icv_minimum_acceleration,
        icv_harsh_rate,
        icv_emergency_rate,
        icv_high_jerk_rate,
        score,
    )
    if not all(math.isfinite(value) for value in values):
        raise ValueError("v39 evaluation produced non-finite metrics.")
    return V39EvaluationMetrics(
        episode_count=len(summaries),
        generated_vehicle_count=generated,
        arrived_vehicle_count=arrived,
        completion_rate=completion,
        icv_count=icv_count,
        icv_arrived_count=icv_arrived,
        icv_completion_rate=icv_arrived / icv_count if icv_count else 0.0,
        icv_average_waiting_time=icv_average_wait,
        icv_maximum_waiting_time=icv_maximum_wait,
        throughput_vph=throughput,
        average_waiting_time=average_wait,
        maximum_waiting_time=maximum_wait,
        collision_count=collision,
        teleport_count=teleport,
        deadlock_count=deadlock,
        critical_control_encounter_count=critical,
        icv_harsh_braking_event_count=icv_harsh_braking,
        icv_emergency_deceleration_event_count=icv_emergency_deceleration,
        icv_high_jerk_sample_count=icv_high_jerk,
        icv_minimum_acceleration_mps2=icv_minimum_acceleration,
        icv_harsh_braking_events_per_vehicle=icv_harsh_rate,
        icv_emergency_deceleration_events_per_vehicle=icv_emergency_rate,
        icv_high_jerk_samples_per_vehicle=icv_high_jerk_rate,
        unnecessary_wait_count=unnecessary,
        maximum_unnecessary_wait_seconds=maximum_unnecessary,
        st_graph_rejection_rate=rejection_rate,
        shield_intervention_rate=shield_rate,
        shield_intervention_opportunity_count=shield_opportunities,
        selected_commit_rate=commit_rate,
        hdv_control_command_count=hdv_commands,
        training_terminated_episode_count=terminated,
        score=score,
    )


def supervise_v39_plateau(
    *,
    metrics: V39EvaluationMetrics,
    previous_best_score: float | None,
    previous_no_improvement_windows: int,
    patience: int,
    minimum_score_improvement: float,
    collection_exploration_std: float,
    world_model_updates: int,
    actor_updates: int,
    world_model_metrics: Mapping[str, Any],
    actor_metrics: Mapping[str, Any],
) -> V39PlateauDecision:
    if patience < 2 or minimum_score_improvement < 0.0:
        raise ValueError("v39 plateau supervision parameters are invalid.")
    improved = bool(
        previous_best_score is None
        or metrics.score >= previous_best_score + minimum_score_improvement
    )
    best = metrics.score if improved else float(previous_best_score)
    stagnant = 0 if improved else previous_no_improvement_windows + 1
    patience_plateau = stagnant >= patience
    next_exploration = float(collection_exploration_std)
    next_world_updates = int(world_model_updates)
    next_actor_updates = int(actor_updates)
    code = "improving" if improved else "within_patience"
    evidence: dict[str, Any] = {
        "evaluation": asdict(metrics),
        "world_model": dict(world_model_metrics),
        "actor": dict(actor_metrics),
    }
    reward_mae = float(world_model_metrics.get("active_reward_mae", math.inf))
    reward_calibration = float(
        world_model_metrics.get("active_reward_mean_calibration_error", math.inf)
    )
    reward_target_mean = abs(
        float(world_model_metrics.get("active_reward_target_mean", 0.0))
    )
    cost_mae = float(world_model_metrics.get("cost_prediction_mae", math.inf))
    base_world_model_underfit = bool(
        not math.isfinite(reward_mae)
        or not math.isfinite(reward_calibration)
        or not math.isfinite(cost_mae)
        or reward_mae > 0.35
        or reward_calibration > max(0.15, 0.35 * reward_target_mean)
        or cost_mae > 0.25
    )
    # Sparse scene rewards can remain poorly calibrated even after the causal
    # option heads have learned the local action ordering. Once that ordering
    # is measurable, collecting more of the same neutral rows does not repair
    # an Actor collapsed at a residual boundary.
    advantage_keys = (
        "option_advantage_prediction_mae",
        "option_advantage_prediction_sensitivity",
        "option_advantage_target_magnitude",
        "option_advantage_sign_accuracy",
        "option_reward_active_residual_sensitivity",
    )
    causal_values = {
        key: float(world_model_metrics.get(key, math.nan)) for key in advantage_keys
    }
    causal_option_model_ready = bool(
        all(math.isfinite(value) for value in causal_values.values())
        and causal_values["option_advantage_prediction_sensitivity"]
        >= max(
            0.005,
            0.10 * causal_values["option_advantage_target_magnitude"],
        )
        and causal_values["option_advantage_sign_accuracy"] >= 0.55
        and causal_values["option_reward_active_residual_sensitivity"] >= 0.005
    )
    world_model_underfit = bool(
        base_world_model_underfit and not causal_option_model_ready
    )
    catastrophic_control_failure = bool(
        metrics.generated_vehicle_count > 0
        and (
            metrics.completion_rate < 0.5
            or metrics.training_terminated_episode_count > 0
        )
    )
    tail_efficiency_failure = bool(
        metrics.average_waiting_time > 2.0 or metrics.maximum_waiting_time > 10.0
    )
    comfort_safety_failure = metrics.icv_emergency_deceleration_event_count > 0
    remediation_required = bool(
        patience_plateau
        or catastrophic_control_failure
        or comfort_safety_failure
        or (tail_efficiency_failure and world_model_underfit)
    )
    evidence["supervision_trigger"] = {
        "patience_plateau": patience_plateau,
        "catastrophic_control_failure": catastrophic_control_failure,
        "tail_efficiency_failure": tail_efficiency_failure,
        "comfort_safety_failure": comfort_safety_failure,
        "remediation_required": remediation_required,
    }
    if remediation_required:
        actor_entropy = float(actor_metrics.get("actor_entropy", math.inf))
        action_std = float(actor_metrics.get("action_standard_deviation", math.inf))
        safety_failure = bool(
            metrics.collision_count
            or metrics.teleport_count
            or metrics.deadlock_count
            or metrics.critical_control_encounter_count
            or metrics.icv_emergency_deceleration_event_count
            or metrics.shield_intervention_rate > 0.05
        )
        evidence["model_quality_gate"] = {
            "active_reward_mae": reward_mae,
            "active_reward_mean_calibration_error": reward_calibration,
            "active_reward_target_mean_absolute": reward_target_mean,
            "cost_prediction_mae": cost_mae,
            "world_model_underfit": world_model_underfit,
            "base_world_model_underfit": base_world_model_underfit,
            "causal_option_model_ready": causal_option_model_ready,
            "causal_option_metrics": causal_values,
        }
        actor_entropy = float(actor_metrics.get("actor_entropy", math.inf))
        action_std = float(actor_metrics.get("action_standard_deviation", math.inf))
        actor_collapse = bool(
            actor_entropy < 0.15
            or action_std < 0.03
            or metrics.selected_commit_rate < 0.5
        )
        absolute_cost_signal = sum(
            abs(float(actor_metrics.get(f"imagined_cost_by_field_{field}", 0.0)))
            for field in (
                "ttc_violation",
                "pet_violation",
                "hdv_disturbance",
                "icv_harsh_deceleration",
                "shield_intervention",
            )
        )
        actor_cost_signal = sum(
            abs(
                float(
                    actor_metrics.get(
                        f"imagined_incremental_cost_return_by_field_{field}",
                        0.0,
                    )
                )
            )
            for field in (
                "ttc_violation",
                "pet_violation",
                "hdv_disturbance",
                "icv_harsh_deceleration",
                "shield_intervention",
            )
        )
        cost_credit_degenerate = bool(
            absolute_cost_signal >= 0.05
            and actor_cost_signal <= max(1.0e-3, 0.01 * absolute_cost_signal)
        )
        evidence["actor_cost_credit_gate"] = {
            "absolute_cost_signal": absolute_cost_signal,
            "actor_cost_signal": actor_cost_signal,
            "cost_credit_degenerate": cost_credit_degenerate,
        }
        if causal_option_model_ready and actor_collapse:
            code = "actor_collapse_on_causal_advantage_expand_policy_search"
            # A collapsed policy has already shown that more gradient steps on
            # the current replay distribution are harmful.  Expand real-SUMO
            # action coverage first and keep the imagined optimization budget
            # bounded; the 25-step real-environment portfolio can then select
            # the useful pre-collapse window.
            next_actor_updates = min(next_actor_updates, 200)
            next_exploration = min(0.20, next_exploration + 0.04)
        elif world_model_underfit:
            code = "world_model_underfit_collect_boundary_actions_and_update"
            next_world_updates = min(
                500, max(next_world_updates + 75, 2 * next_world_updates)
            )
            next_exploration = min(0.18, next_exploration + 0.02)
        elif catastrophic_control_failure and metrics.selected_commit_rate < 0.5:
            code = "actor_service_failure_expand_exploration_and_actor_updates"
            next_actor_updates = min(
                500, max(next_actor_updates + 75, 2 * next_actor_updates)
            )
            next_exploration = min(0.20, next_exploration + 0.04)
        elif catastrophic_control_failure:
            code = "actor_residual_failure_expand_policy_search"
            next_actor_updates = min(
                500, max(next_actor_updates + 75, 2 * next_actor_updates)
            )
            next_exploration = min(0.18, next_exploration + 0.03)
        elif safety_failure and cost_credit_degenerate:
            code = "actor_cost_credit_degenerate_review_objective"
            next_actor_updates = min(next_actor_updates, 200)
            next_exploration = max(0.02, next_exploration * 0.75)
        elif safety_failure:
            code = "safety_cost_not_resolved_reduce_collection_noise"
            next_world_updates = min(500, next_world_updates + 50)
            next_actor_updates = min(next_actor_updates, 250)
            next_exploration = max(0.02, next_exploration * 0.75)
        elif actor_collapse:
            code = "actor_collapse_expand_real_environment_exploration"
            next_actor_updates = min(next_actor_updates, 200)
            next_exploration = min(0.20, next_exploration + 0.04)
        elif metrics.average_waiting_time > 2.0 or metrics.maximum_waiting_time > 10.0:
            code = "delay_plateau_expand_policy_search"
            next_actor_updates = min(500, next_actor_updates + 50)
            next_exploration = min(0.18, next_exploration + 0.03)
        else:
            code = "unexplained_plateau_require_versioned_representation_review"
        # A remediation starts a fresh patience window. Catastrophic failures
        # do not wait for the ordinary plateau patience to expire.
        stagnant = 0
    return V39PlateauDecision(
        plateau=patience_plateau,
        improved=improved,
        best_score=best,
        no_improvement_windows=stagnant,
        next_collection_exploration_std=next_exploration,
        next_world_model_updates=next_world_updates,
        next_actor_updates=next_actor_updates,
        diagnosis_code=code,
        evidence=evidence,
    )


def stage_acceptance(
    stage_id: int,
    metrics: V39EvaluationMetrics,
    thresholds: Mapping[str, Any] | None = None,
    *,
    paired_aggregate: Mapping[str, Any] | None = None,
) -> tuple[bool, dict[str, bool]]:
    common = {
        "hdv_control_commands_zero": metrics.hdv_control_command_count == 0,
        "collisions_zero": metrics.collision_count == 0,
        "teleports_zero": metrics.teleport_count == 0,
        "deadlocks_zero": metrics.deadlock_count == 0,
        "episodes_not_terminated_early": (
            metrics.training_terminated_episode_count == 0
        ),
    }
    if stage_id == 0:
        checks = {
            **common,
            "episodes_evaluated": metrics.episode_count > 0,
            "traffic_generated": metrics.generated_vehicle_count > 0,
            "model_decisions_executed": metrics.selected_commit_rate > 0.0,
            "completion_rate_at_least_99_percent": metrics.completion_rate >= 0.99,
            "average_wait_below_2_seconds": metrics.average_waiting_time <= 2.0,
            "maximum_wait_below_10_seconds": metrics.maximum_waiting_time <= 10.0,
            "st_graph_rejection_rate_below_5_percent": (
                metrics.st_graph_rejection_rate <= 0.05
            ),
        }
    elif stage_id == 1:
        checks = {
            **common,
            "control_relevant_critical_encounters_zero": (
                metrics.critical_control_encounter_count == 0
            ),
            "icv_emergency_deceleration_events_zero": (
                metrics.icv_emergency_deceleration_event_count == 0
            ),
            "completion_rate_at_least_99_percent": metrics.completion_rate >= 0.99,
            "average_wait_below_2_seconds": metrics.average_waiting_time <= 2.0,
            "maximum_wait_below_10_seconds": metrics.maximum_waiting_time <= 10.0,
            "unnecessary_wait_zero": metrics.unnecessary_wait_count == 0,
            "shield_rate_below_5_percent": metrics.shield_intervention_rate <= 0.05,
        }
    elif stage_id == 2:
        paired_checks = _paired_acceptance_checks(
            paired_aggregate,
            thresholds=thresholds,
        )
        checks = {
            **common,
            "traffic_generated": metrics.generated_vehicle_count > 0,
            "icvs_present": metrics.icv_count > 0,
            "overall_completion_rate_at_least_99_percent": (
                metrics.completion_rate >= 0.99
            ),
            "icv_completion_rate_at_least_99_percent": (
                metrics.icv_completion_rate >= 0.99
            ),
            "icv_average_wait_below_5_seconds": (
                metrics.icv_average_waiting_time <= 5.0
            ),
            "icv_maximum_wait_below_20_seconds": (
                metrics.icv_maximum_waiting_time <= 20.0
            ),
            "icv_emergency_deceleration_events_zero": (
                metrics.icv_emergency_deceleration_event_count == 0
            ),
            **paired_checks,
            "absolute_or_paired_safety_gate": (
                metrics.critical_control_encounter_count == 0
                if paired_aggregate is None
                else paired_checks["paired_safety_noninferior"]
            ),
            "unnecessary_wait_zero": metrics.unnecessary_wait_count == 0,
            "shield_rate_below_10_percent": (metrics.shield_intervention_rate <= 0.10),
        }
    else:
        configured = dict(thresholds or {})
        paired_mode = str(
            configured.get("paired_acceptance_mode", "strict_nonregression")
        )
        native_relative_highflow = paired_mode == "highflow_native_relative_pareto"
        minimum_completion = float(configured.get("minimum_completion_rate", 0.98))
        minimum_icv_completion = float(
            configured.get("minimum_icv_completion_rate", 0.98)
        )
        maximum_icv_average_wait = float(
            configured.get("maximum_icv_average_wait_seconds", 15.0)
        )
        maximum_icv_wait = float(configured.get("maximum_icv_wait_seconds", 60.0))
        maximum_shield_rate = float(
            configured.get("maximum_shield_intervention_rate", 0.10)
        )
        maximum_rejection_rate = float(
            configured.get("maximum_st_graph_rejection_rate", 0.15)
        )
        finite_thresholds = (
            minimum_completion,
            minimum_icv_completion,
            maximum_icv_average_wait,
            maximum_icv_wait,
            maximum_shield_rate,
            maximum_rejection_rate,
        )
        if (
            not all(math.isfinite(value) for value in finite_thresholds)
            or not 0.0 <= minimum_completion <= 1.0
            or not 0.0 <= minimum_icv_completion <= 1.0
            or min(maximum_icv_average_wait, maximum_icv_wait) < 0.0
            or not 0.0 <= maximum_shield_rate <= 1.0
            or not 0.0 <= maximum_rejection_rate <= 1.0
        ):
            raise ValueError("v39 stage acceptance thresholds are invalid.")
        paired_checks = _paired_acceptance_checks(
            paired_aggregate,
            thresholds=thresholds,
        )
        absolute_traffic_checks = (
            {}
            if native_relative_highflow
            else {
                "completion_rate_meets_stage_threshold": (
                    metrics.completion_rate >= minimum_completion
                ),
                "icv_completion_rate_meets_stage_threshold": (
                    metrics.icv_completion_rate >= minimum_icv_completion
                ),
                "icv_average_wait_meets_stage_threshold": (
                    metrics.icv_average_waiting_time <= maximum_icv_average_wait
                ),
                "icv_maximum_wait_meets_stage_threshold": (
                    metrics.icv_maximum_waiting_time <= maximum_icv_wait
                ),
            }
        )
        checks = {
            **common,
            "traffic_generated": metrics.generated_vehicle_count > 0,
            "icvs_present": metrics.icv_count > 0,
            **absolute_traffic_checks,
            **paired_checks,
            "absolute_or_paired_safety_gate": (
                metrics.critical_control_encounter_count == 0
                if paired_aggregate is None
                else paired_checks["paired_safety_noninferior"]
            ),
            "unnecessary_wait_zero": metrics.unnecessary_wait_count == 0,
            "shield_rate_meets_stage_threshold": (
                metrics.shield_intervention_rate <= maximum_shield_rate
            ),
            "st_graph_rejection_rate_meets_stage_threshold": (
                metrics.st_graph_rejection_rate <= maximum_rejection_rate
            ),
        }
    return all(checks.values()), checks


def _paired_acceptance_checks(
    paired_aggregate: Mapping[str, Any] | None,
    *,
    thresholds: Mapping[str, Any] | None = None,
) -> dict[str, bool]:
    configured = dict(thresholds or {})
    mode = str(configured.get("paired_acceptance_mode", "strict_nonregression"))
    if paired_aggregate is None:
        if mode == "lowflow_safety_pareto" or bool(
            configured.get("require_paired_evaluation", False)
        ):
            return {"paired_evaluation_present": False}
        return {}
    common = {
        "paired_all_episodes_eligible": bool(
            paired_aggregate.get("all_pairs_eligible", False)
        ),
        "paired_safety_noninferior": bool(
            paired_aggregate.get("all_penetrations_safety_noninferior", False)
        ),
    }
    if mode == "strict_nonregression":
        return {
            **common,
            "paired_efficiency_nonregression": bool(
                paired_aggregate.get("all_pairs_no_regression", False)
            ),
        }
    penetration_rows = paired_aggregate.get("penetrations", ())
    rows = (
        list(penetration_rows)
        if isinstance(penetration_rows, Sequence)
        and not isinstance(penetration_rows, (str, bytes))
        else []
    )

    def all_rows_at_least(key: str, minimum: float) -> bool:
        return bool(rows) and all(
            float(row.get(key, -math.inf)) >= minimum for row in rows
        )

    def all_rows_at_most(key: str, maximum: float) -> bool:
        return bool(rows) and all(
            float(row.get(key, math.inf)) <= maximum for row in rows
        )

    def all_rows_at_most_with_fallback(
        key: str,
        fallback_key: str,
        maximum: float,
    ) -> bool:
        return bool(rows) and all(
            float(row.get(key, row.get(fallback_key, math.inf))) <= maximum
            for row in rows
        )

    native_safety = sum(
        int(row.get("native_critical_encounter_count", 0))
        + int(row.get("native_emergency_deceleration_count", 0))
        for row in rows
    )
    controlled_safety = sum(
        int(row.get("controlled_critical_encounter_count", 0))
        + int(row.get("controlled_emergency_deceleration_count", 0))
        for row in rows
    )

    if mode == "highflow_native_relative_pareto":
        limits = {
            "minimum_safety_reduction_fraction": float(
                configured.get("minimum_safety_reduction_fraction", 0.0)
            ),
            "minimum_completion_rate_ratio": float(
                configured.get("minimum_completion_rate_ratio", 1.0)
            ),
            "maximum_mean_all_wait_regression_seconds": float(
                configured.get("maximum_mean_all_wait_regression_seconds", 0.0)
            ),
            "maximum_mean_all_time_loss_regression_seconds": float(
                configured.get("maximum_mean_all_time_loss_regression_seconds", 0.0)
            ),
            "maximum_mean_hdv_wait_regression_seconds": float(
                configured.get("maximum_mean_hdv_wait_regression_seconds", 0.0)
            ),
            "maximum_mean_throughput_loss_vph": float(
                configured.get("maximum_mean_throughput_loss_vph", 0.0)
            ),
        }
        if not all(math.isfinite(value) and value >= 0.0 for value in limits.values()):
            raise ValueError(
                "High-flow native-relative Pareto limits must be finite and non-negative."
            )
        if limits["minimum_safety_reduction_fraction"] > 1.0 or not (
            0.0 < limits["minimum_completion_rate_ratio"] <= 1.0
        ):
            raise ValueError(
                "High-flow safety reduction and completion ratio limits are invalid."
            )
        require_strict_safety = configured.get(
            "require_strict_paired_safety_improvement", True
        )
        if not isinstance(require_strict_safety, bool):
            raise ValueError("Strict paired safety requirement must be boolean.")
        safety_reduction_fraction = (
            (native_safety - controlled_safety) / native_safety
            if native_safety > 0
            else (0.0 if controlled_safety == 0 else -math.inf)
        )
        return {
            **common,
            "paired_strict_safety_improvement": bool(
                not require_strict_safety or controlled_safety < native_safety
            ),
            "paired_safety_reduction_meets_target": bool(
                rows
                and safety_reduction_fraction + 1.0e-12
                >= limits["minimum_safety_reduction_fraction"]
            ),
            "paired_completion_ratio_meets_target": all_rows_at_least(
                "minimum_completion_rate_ratio",
                limits["minimum_completion_rate_ratio"],
            ),
            "paired_mean_all_wait_regression_bounded": all_rows_at_least(
                "mean_all_vehicle_wait_improvement_seconds",
                -limits["maximum_mean_all_wait_regression_seconds"],
            ),
            "paired_mean_all_time_loss_regression_bounded": all_rows_at_least(
                "mean_all_vehicle_time_loss_improvement_seconds",
                -limits["maximum_mean_all_time_loss_regression_seconds"],
            ),
            "paired_mean_hdv_wait_regression_bounded": all_rows_at_most(
                "mean_hdv_wait_regression_seconds",
                limits["maximum_mean_hdv_wait_regression_seconds"],
            ),
            "paired_throughput_regression_bounded": all_rows_at_least(
                "mean_throughput_delta_vph",
                -limits["maximum_mean_throughput_loss_vph"],
            ),
        }

    if mode == "design_flow_efficiency_improvement":
        minimums = {
            "mean_wait": float(
                configured.get("minimum_mean_icv_wait_improvement_seconds", 0.0)
            ),
            "mean_time_loss": float(
                configured.get("minimum_mean_icv_time_loss_improvement_seconds", 0.0)
            ),
            "throughput": float(
                configured.get("minimum_mean_throughput_delta_vph", 0.0)
            ),
        }
        maximums = {
            "individual_wait": float(
                configured.get("maximum_individual_icv_wait_regression_seconds", 1.0)
            ),
            "individual_time_loss": float(
                configured.get(
                    "maximum_individual_icv_time_loss_regression_seconds", 2.0
                )
            ),
        }
        if not all(
            math.isfinite(value) and value >= 0.0
            for value in (*minimums.values(), *maximums.values())
        ):
            raise ValueError(
                "Design-flow paired improvement limits must be finite and non-negative."
            )
        require_strict_safety = configured.get(
            "require_strict_paired_safety_improvement", True
        )
        if not isinstance(require_strict_safety, bool):
            raise ValueError("Strict paired safety requirement must be boolean.")
        return {
            **common,
            "paired_strict_safety_improvement": bool(
                not require_strict_safety or controlled_safety < native_safety
            ),
            "paired_completion_noninferior": bool(
                paired_aggregate.get("all_pairs_completion_noninferior", False)
            ),
            "paired_hdv_externality_bounded": bool(
                paired_aggregate.get("all_pairs_hdv_externality_within_limit", False)
            ),
            "paired_mean_icv_wait_improvement_meets_target": all_rows_at_least(
                "mean_icv_wait_improvement_seconds", minimums["mean_wait"]
            ),
            "paired_mean_icv_time_loss_improvement_meets_target": (
                all_rows_at_least(
                    "mean_icv_time_loss_improvement_seconds",
                    minimums["mean_time_loss"],
                )
            ),
            "paired_throughput_improvement_meets_target": all_rows_at_least(
                "mean_throughput_delta_vph", minimums["throughput"]
            ),
            "paired_individual_icv_wait_regression_bounded": (
                all_rows_at_most_with_fallback(
                    "maximum_unjustified_icv_wait_regression_seconds",
                    "maximum_icv_wait_regression_seconds",
                    maximums["individual_wait"],
                )
            ),
            "paired_individual_icv_time_loss_regression_bounded": (
                all_rows_at_most_with_fallback(
                    "maximum_unjustified_icv_time_loss_regression_seconds",
                    "maximum_icv_time_loss_regression_seconds",
                    maximums["individual_time_loss"],
                )
            ),
        }

    if mode != "lowflow_safety_pareto":
        raise ValueError(f"Unsupported paired acceptance mode: {mode}")

    limits = {
        "mean_wait": float(
            configured.get("maximum_mean_icv_wait_regression_seconds", 0.0)
        ),
        "individual_wait": float(
            configured.get("maximum_individual_icv_wait_regression_seconds", 0.0)
        ),
        "mean_time_loss": float(
            configured.get("maximum_mean_icv_time_loss_regression_seconds", 0.0)
        ),
        "individual_time_loss": float(
            configured.get("maximum_individual_icv_time_loss_regression_seconds", 0.0)
        ),
        "throughput": float(configured.get("maximum_mean_throughput_loss_vph", 0.0)),
    }
    if not all(math.isfinite(value) and value >= 0.0 for value in limits.values()):
        raise ValueError(
            "Low-flow paired Pareto limits must be finite and non-negative."
        )
    return {
        **common,
        "paired_strict_safety_improvement": bool(
            rows and controlled_safety < native_safety
        ),
        "paired_completion_noninferior": bool(
            paired_aggregate.get("all_pairs_completion_noninferior", False)
        ),
        "paired_hdv_externality_bounded": bool(
            paired_aggregate.get("all_pairs_hdv_externality_within_limit", False)
        ),
        "paired_mean_icv_wait_regression_bounded": all_rows_at_least(
            "mean_icv_wait_improvement_seconds", -limits["mean_wait"]
        ),
        "paired_individual_icv_wait_regression_bounded": all_rows_at_most(
            "maximum_icv_wait_regression_seconds",
            limits["individual_wait"],
        ),
        "paired_mean_icv_time_loss_regression_bounded": all_rows_at_least(
            "mean_icv_time_loss_improvement_seconds",
            -limits["mean_time_loss"],
        ),
        "paired_individual_icv_time_loss_regression_bounded": all_rows_at_most(
            "maximum_icv_time_loss_regression_seconds",
            limits["individual_time_loss"],
        ),
        "paired_throughput_regression_bounded": all_rows_at_least(
            "mean_throughput_delta_vph", -limits["throughput"]
        ),
    }


def write_v39_diagnosis(
    path: Path,
    *,
    iteration: int,
    stage_id: int,
    decision: V39PlateauDecision,
) -> None:
    payload = {
        "schema_version": V39_SUPERVISION_SCHEMA,
        "iteration": int(iteration),
        "stage_id": int(stage_id),
        **asdict(decision),
    }
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
