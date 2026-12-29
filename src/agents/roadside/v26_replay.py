from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from src.agents.roadside.v26_observation import (
    V26SceneEncoding,
    encode_v26_scene,
)
from src.control.efss_residual import (
    EFSSResult,
    V26_CONTROL_SEMANTICS,
    V26_RESIDUAL_ACTION_SCHEMA,
)
from src.control.joint_coordination import (
    JointCoordinationAction,
    JointCoordinationContext,
    JointCoordinationPlan,
)
from src.control.v26_residual_runtime import V26ProjectionAudit
from src.models.joint_diffusion_wm import (
    JointPlanRiskSceneBuilder,
    encode_joint_plan_embedding,
)
from src.models.vlm_planner import VLMGuidance
from src.rewards.rs_reward import (
    JOINT_RS_COMPONENTS,
    JointRoadsideRewardCalculator,
    JointRoadsideRewardConfig,
)


V26_REPLAY_SCHEMA = (
    "roadside_v38_efss_residual_replay_v30_native_yield_commit_transaction"
)
V26_REPLAY_ACTION_SEMANTICS = (
    "raw_actor_residual_coordinates_inside_kinematic_efss_with_absolute_delay_countdown"
)
V26_EXECUTION_DYNAMICS_CONTRACT = {
    "symmetric_roadside_perception": (
        "icv_and_hdv_observed_to_100m_with_spawn_strictly_outside_control_zone"
    ),
    "hdv_yield_prepare_commit": (
        "yield_label_prepares_order_but_commit_requires_unlabelled_st_pet_plus_live_safety"
    ),
    "pending_hdv_response_motion_rollback": (
        "track_hdv_first_safe_slot_until_every_conditional_yield_response_commits"
    ),
    "pending_hdv_response_native_yield_buffer": (
        "bounded_by_latest_rolling_arrival_and_visible_to_sumo_row_model"
    ),
    "natural_hdv_clearance_response_handshake": (
        "response_required_only_below_reviewed_pet_while_hard_and_live_gates_remain"
    ),
    "invariant_hdv_precedence_transaction": (
        "topology_proved_icv_first_order_is_immutable_while_live_hard_gates_hold"
    ),
    "invariant_native_yield_execution": (
        "exact_static_row_pair_requires_comfortable_stop_or_observed_native_braking"
    ),
    "invariant_native_yield_leader_guard": (
        "safe_moving_longitudinal_leader_allowed_but_minimum_gap_remains_hard"
    ),
    "efss_trajectory_feasible_baseline": (
        "reservation_safe_smooth_arrival_time_with_kinematic_speed_preference"
    ),
    "efss_physical_time_lower_bound": (
        "speed_limited_maximum_acceleration_tmin_not_constant_speed_eta"
    ),
    "stopped_stopline_restart": (
        "stationary_hold_prefix_then_bounded_quintic_release"
    ),
    "conflict_profile_dependency_atomicity": (
        "rollback_unclosed_controlled_predecessor_before_irreversible_boundary"
    ),
    "conflict_profile_approach_tracking": (
        "prepared_transactional_profile_from_upstream_commitment_only_for_override"
    ),
    "conflict_profile_feasible_speed_search": (
        "full_physical_speed_range_minimizes_clearance_time_at_the_required_pet"
    ),
    "pair_specific_conflict_profile_pet": (
        "transactionally_bound_exact_predecessor_pair_only_global_margin_for_all_others"
    ),
    "slot_delay_countdown": (
        "earliest_observed_efss_reference_plus_current_absolute_delay_residual"
    ),
    "unverified_native_fallback_recovery": (
        "stopped_before_line_reacquire_after_cooldown"
    ),
    "moving_irreversible_fallback": "sumo_native_until_entry_or_clearance",
    "recoverable_hdv_conflict_fallback": (
        "controlled_discrete_braking_to_stopline_hold"
    ),
    "recoverable_locked_startup_revalidation": (
        "same_tick_retime_or_revoke_before_grant_audit"
    ),
    "service_debt_commitment_boundary": (
        "unresolved_older_conflict_blocks_irreversible_latch"
    ),
    "service_debt_rollback_boundary": "near_stop_envelope_hold_far_approach_roll",
    "residual_trajectory_tracking": (
        "current_transactional_plan_before_conflict_profile_commitment"
    ),
    "terminal_speed_time_coupling": (
        "quintic_when_exact_else_jerk_limited_cubic_endpoint_tracking"
    ),
}


@dataclass(frozen=True)
class V26ReplayConfig:
    seed: int
    scenario_id: str
    curriculum_stage_id: int
    icv_penetration: float
    target_vehicles_per_hour: float
    planning_horizon_seconds: float
    observation_control_zone_distance_m: float
    observation_position_scale_m: float
    maximum_slot_delay_seconds: float = 8.0
    maximum_speed_reduction_mps: float = 2.0
    maximum_service_priority_residual: float = 0.15
    minimum_effective_slot_delay_seconds: float = 0.2
    minimum_effective_speed_reduction_mps: float = 0.1
    maximum_icvs: int = 32
    action_fields_per_icv: int = 3
    plan_embedding_dimension: int = 128
    emergency_deceleration_mps2: float = -6.1
    post_episode_safety_credit_horizon_seconds: float = 15.0

    def __post_init__(self) -> None:
        if self.seed < 0 or not self.scenario_id:
            raise ValueError("v26 Replay identity is invalid.")
        if not 0.0 <= self.icv_penetration <= 1.0:
            raise ValueError("v26 Replay penetration must be in [0, 1].")
        if (
            min(
                self.target_vehicles_per_hour,
                self.planning_horizon_seconds,
                self.observation_control_zone_distance_m,
                self.observation_position_scale_m,
                self.maximum_slot_delay_seconds,
                self.maximum_speed_reduction_mps,
                self.maximum_service_priority_residual,
                self.minimum_effective_slot_delay_seconds,
                self.minimum_effective_speed_reduction_mps,
                self.maximum_icvs,
                self.action_fields_per_icv,
                self.plan_embedding_dimension,
                self.post_episode_safety_credit_horizon_seconds,
            )
            <= 0.0
        ):
            raise ValueError("v26 Replay dimensions/rates must be positive.")
        if self.action_fields_per_icv != 3:
            raise ValueError("v26 Replay requires exactly three residual fields.")
        if self.maximum_service_priority_residual > 0.5:
            raise ValueError("v26 Replay priority residual bound is invalid.")
        if (
            self.minimum_effective_slot_delay_seconds > self.maximum_slot_delay_seconds
            or self.minimum_effective_speed_reduction_mps
            > self.maximum_speed_reduction_mps
        ):
            raise ValueError("v26 Replay residual resolution exceeds its bound.")
        if self.plan_embedding_dimension < 128:
            raise ValueError("v26 Diffusion plan embedding must be at least 128-D.")
        if self.emergency_deceleration_mps2 >= 0.0:
            raise ValueError("v26 emergency deceleration must be negative.")

    @property
    def action_dimension(self) -> int:
        return self.maximum_icvs * self.action_fields_per_icv


@dataclass
class _PendingTransition:
    source: V26SceneEncoding
    raw_action: np.ndarray
    action_mask: np.ndarray
    request_mask: np.ndarray
    simulation_time: float
    waiting_times: tuple[float, ...]
    predicted_collision_probability: float
    target_retime_seconds: float
    unnecessary_stop_count: int
    scheduled_arrival_delay_seconds: float
    speed_reduction_mps: float
    reward_multipliers: Mapping[str, float]
    shield_intervention_count: int
    transaction_schedule_shift_count: int
    trajectory_coupling_shift_count: int
    trajectory_coupling_shift_seconds: float
    trajectory_terminal_speed_projection_count: int
    trajectory_feasibility_rejection_count: int
    transaction_status: str
    is_first: bool
    joint_plan_embedding: np.ndarray | None = None
    source_agent_condition: np.ndarray | None = None
    source_agent_mask: np.ndarray | None = None
    source_collision_pair_mask: np.ndarray | None = None
    source_agent_ids: np.ndarray | None = None
    source_icv_slot_ids: np.ndarray | None = None
    source_hdv_slot_ids: np.ndarray | None = None


class V26ReplayRecorder:
    """Causal Replay that never stores a shield-rewritten behavior target."""

    def __init__(
        self,
        config: V26ReplayConfig,
        reward_config: JointRoadsideRewardConfig | None = None,
        scene_builder: JointPlanRiskSceneBuilder | None = None,
    ) -> None:
        self.config = config
        self.scene_builder = scene_builder
        self.reward_calculator = JointRoadsideRewardCalculator(
            reward_config
            or JointRoadsideRewardConfig.for_curriculum_stage(
                max(1, config.curriculum_stage_id)
            )
        )
        self.reset()

    def reset(self) -> None:
        self.rows: list[dict[str, Any]] = []
        self.pending: _PendingTransition | None = None
        self.previous_raw_action = np.zeros(self.config.action_dimension, np.float32)
        self.previous_collision_count = 0
        self.seen_passed_vehicle_ids: set[str] = set()
        self.execution_event_counts = {
            "grant_revocation_count": 0,
            "native_fallback_count": 0,
            "tracking_safety_rejection_count": 0,
        }
        self.pending_execution_event_deltas = dict.fromkeys(
            self.execution_event_counts, 0
        )
        self.post_episode_safety_credit_event_count = 0
        self.post_episode_safety_credit_row_count = 0
        self.post_episode_safety_credit_unattributed_event_count = 0
        self.post_episode_safety_credit_source_counts: dict[str, int] = {}
        self.post_episode_safety_credit_unattributed_source_counts: dict[str, int] = {}
        self.finalized = False

    def record_execution_events(
        self,
        *,
        cumulative_grant_revocation_count: int,
        cumulative_native_fallback_count: int,
        cumulative_tracking_safety_rejection_count: int,
    ) -> None:
        current = {
            "grant_revocation_count": int(cumulative_grant_revocation_count),
            "native_fallback_count": int(cumulative_native_fallback_count),
            "tracking_safety_rejection_count": int(
                cumulative_tracking_safety_rejection_count
            ),
        }
        for key, value in current.items():
            previous = self.execution_event_counts[key]
            if value < previous:
                raise ValueError("v26 execution counter moved backwards.")
            self.pending_execution_event_deltas[key] += value - previous
        self.execution_event_counts = current

    def append_v26_decision(
        self,
        *,
        context: JointCoordinationContext,
        raw_residual_action: np.ndarray,
        efss_result: EFSSResult,
        projection_audit: V26ProjectionAudit,
        plan: JointCoordinationPlan,
        executed_action: JointCoordinationAction | None = None,
        passed_vehicle_ids: Sequence[str],
        cumulative_collision_count: int,
        target_retime_seconds: float,
    ) -> None:
        if self.finalized:
            raise RuntimeError("Cannot append to a finalized v26 Replay.")
        scene = context.scene_encoding
        if scene is None:
            raise ValueError("v26 Replay requires a base scene encoding.")
        encoded = encode_v26_scene(
            scene,
            efss_result=efss_result,
            guidance=(
                context.vlm_guidance
                if isinstance(context.vlm_guidance, VLMGuidance)
                else VLMGuidance()
            ),
            diffusion_risk=context.diffusion_risk,
            planning_horizon_seconds=self.config.planning_horizon_seconds,
        )
        raw = np.asarray(raw_residual_action, np.float32).reshape(-1)
        if raw.shape != (self.config.action_dimension,):
            raise ValueError("v26 Replay raw action dimension is invalid.")
        if not np.isfinite(raw).all() or np.any((raw < 0.0) | (raw > 1.0)):
            raise ValueError("v26 Replay raw action is invalid.")
        if cumulative_collision_count < self.previous_collision_count:
            raise ValueError("v26 Replay collision counter moved backwards.")
        passed = {str(item) for item in passed_vehicle_ids}
        if self.pending is not None:
            self._close_pending(
                target=encoded,
                target_simulation_time=context.simulation_time,
                completed_vehicle_count=len(passed - self.seen_passed_vehicle_ids),
                observed_collision_count=(
                    cumulative_collision_count - self.previous_collision_count
                ),
                target_states=context.vehicle_states,
                terminal=False,
            )
        self.seen_passed_vehicle_ids.update(passed)
        self.previous_collision_count = int(cumulative_collision_count)
        efss_ids = set(efss_result.by_vehicle_id())
        request_ids = {request.vehicle_id for request in context.requests}
        action_mask = np.asarray(
            [
                float(vehicle_id is not None and vehicle_id in efss_ids)
                for vehicle_id in context.icv_slot_vehicle_ids
            ],
            np.float32,
        )
        request_mask = np.asarray(
            [
                float(vehicle_id is not None and vehicle_id in request_ids)
                for vehicle_id in context.icv_slot_vehicle_ids
            ],
            np.float32,
        )
        if np.any(action_mask > request_mask):
            raise RuntimeError("v26 action mask exceeds the active request mask.")
        probability = _collision_probability(context.diffusion_risk)
        reward_multipliers = (
            dict(context.vlm_guidance.reward_multipliers)
            if isinstance(context.vlm_guidance, VLMGuidance)
            else {}
        )
        # Physical delay is SUMO-observed stopped waiting. Request age is a
        # fairness signal, not delay: charging it here penalizes an ICV that is
        # still approaching the junction at free-flow speed.
        waiting = tuple(
            max(0.0, float(request.waiting_time)) for request in context.requests
        )
        efss_by_id = efss_result.by_vehicle_id()
        diffusion_fields: dict[str, np.ndarray | None] = {
            "joint_plan_embedding": None,
            "source_agent_condition": None,
            "source_agent_mask": None,
            "source_collision_pair_mask": None,
            "source_agent_ids": None,
            "source_icv_slot_ids": None,
            "source_hdv_slot_ids": None,
        }
        if self.scene_builder is not None:
            if executed_action is None:
                raise ValueError(
                    "v26 Diffusion Replay requires the actually executed action."
                )
            risk_scene = self.scene_builder.build(context, plan, executed_action)
            pair_mask = np.zeros((self.scene_builder.maximum_agents,) * 2, np.uint8)
            for left, right in risk_scene.collision_pairs.astype(int):
                pair_mask[left, right] = 1.0
                pair_mask[right, left] = 1.0
            diffusion_fields = {
                "joint_plan_embedding": np.asarray(
                    encode_joint_plan_embedding(
                        plan,
                        executed_action,
                        dimension=self.config.plan_embedding_dimension,
                        planning_horizon_seconds=(self.config.planning_horizon_seconds),
                    ),
                    np.float16,
                ),
                "source_agent_condition": np.asarray(
                    risk_scene.agent_state, np.float16
                ),
                "source_agent_mask": np.asarray(risk_scene.agent_mask, np.uint8),
                "source_collision_pair_mask": pair_mask,
                "source_agent_ids": np.asarray(
                    [value or "" for value in risk_scene.agent_ids], dtype="U96"
                ),
                "source_icv_slot_ids": np.asarray(
                    [value or "" for value in scene.icv_slot_vehicle_ids],
                    dtype="U96",
                ),
                "source_hdv_slot_ids": np.asarray(
                    [value or "" for value in scene.hdv_slot_vehicle_ids],
                    dtype="U96",
                ),
            }
        self.pending = _PendingTransition(
            source=encoded,
            raw_action=raw.copy(),
            action_mask=action_mask,
            request_mask=request_mask,
            simulation_time=float(context.simulation_time),
            waiting_times=waiting,
            predicted_collision_probability=probability,
            target_retime_seconds=max(0.0, float(target_retime_seconds)),
            unnecessary_stop_count=sum(
                passage.requires_stop and passage.free_flow_earliest_arrival
                for passage in plan.passages
            ),
            scheduled_arrival_delay_seconds=sum(
                max(0.0, passage.scheduled_arrival_delay_seconds)
                for passage in plan.passages
            ),
            speed_reduction_mps=sum(
                max(
                    0.0,
                    efss_by_id[passage.vehicle_id].baseline_entry_speed_mps
                    - passage.target_crossing_speed,
                )
                for passage in plan.passages
                if passage.vehicle_id in efss_by_id
            ),
            reward_multipliers=reward_multipliers,
            shield_intervention_count=(projection_audit.shield_intervention_count),
            transaction_schedule_shift_count=int(
                getattr(projection_audit, "transaction_schedule_shift_count", 0)
            ),
            trajectory_coupling_shift_count=int(
                getattr(projection_audit, "trajectory_coupling_shift_count", 0)
            ),
            trajectory_coupling_shift_seconds=float(
                getattr(projection_audit, "trajectory_coupling_shift_seconds", 0.0)
            ),
            trajectory_terminal_speed_projection_count=int(
                getattr(
                    projection_audit,
                    "trajectory_terminal_speed_projection_count",
                    0,
                )
            ),
            trajectory_feasibility_rejection_count=int(
                getattr(
                    projection_audit,
                    "trajectory_feasibility_rejection_count",
                    0,
                )
            ),
            transaction_status=(projection_audit.transaction_result.status),
            is_first=not self.rows,
            **diffusion_fields,
        )

    def finalize(
        self,
        *,
        cumulative_collision_count: int | None = None,
        terminal_failure_code: str | None = None,
        post_episode_safety_events: Sequence[Mapping[str, Any]] = (),
    ) -> None:
        if self.finalized:
            return
        if self.pending is not None:
            collisions = (
                self.previous_collision_count
                if cumulative_collision_count is None
                else int(cumulative_collision_count)
            )
            if collisions < self.previous_collision_count:
                raise ValueError("v26 terminal collision counter moved backwards.")
            self._close_pending(
                target=self.pending.source,
                target_simulation_time=(self.pending.simulation_time + 0.2),
                completed_vehicle_count=0,
                observed_collision_count=(
                    collisions
                    - self.previous_collision_count
                    + int(bool(terminal_failure_code == "collision"))
                ),
                target_states=(),
                terminal=True,
                terminal_failure=bool(terminal_failure_code == "collision"),
            )
            self.pending = None
        self._apply_post_episode_safety_credit(post_episode_safety_events)
        self.finalized = True

    def _apply_post_episode_safety_credit(
        self, events: Sequence[Mapping[str, Any]]
    ) -> int:
        """Credit geometry-validated risk to the last still-controllable action."""

        assignments: list[tuple[int, str]] = []
        considered = 0
        considered_source_counts: dict[str, int] = {}
        horizon = self.config.post_episode_safety_credit_horizon_seconds
        for event in events:
            if event.get("classification") != "control_relevant":
                continue
            source = str(event.get("source", "geometry_surrogate"))
            try:
                measure_time = float(event["measure_time"])
            except (KeyError, TypeError, ValueError):
                continue
            if not np.isfinite(measure_time):
                continue
            icv_ids = {
                str(vehicle_id)
                for vehicle_id in event.get("icv_ids", ())
                if str(vehicle_id)
            }
            if not icv_ids:
                continue
            considered += 1
            considered_source_counts[source] = (
                considered_source_counts.get(source, 0) + 1
            )
            candidates: list[tuple[float, int]] = []
            for index, row in enumerate(self.rows):
                action_time = float(row["simulation_time"])
                if (
                    action_time > measure_time + 1.0e-6
                    or measure_time - action_time > horizon
                ):
                    continue
                slot_ids = np.asarray(row.get("source_icv_slot_ids", ())).astype(
                    str
                )
                action_mask = np.asarray(
                    row.get("joint_action_mask", ()), np.float32
                ) > 0.5
                if slot_ids.shape != action_mask.shape:
                    continue
                if set(slot_ids[action_mask].tolist()) & icv_ids:
                    candidates.append((action_time, index))
            if candidates:
                assignments.append((max(candidates)[1], source))

        self.post_episode_safety_credit_unattributed_event_count += (
            considered - len(assignments)
        )
        assigned_source_counts: dict[str, int] = {}
        for _row_index, source in assignments:
            assigned_source_counts[source] = assigned_source_counts.get(source, 0) + 1
        for source, count in considered_source_counts.items():
            assigned = assigned_source_counts.get(source, 0)
            self.post_episode_safety_credit_source_counts[source] = (
                self.post_episode_safety_credit_source_counts.get(source, 0)
                + assigned
            )
            self.post_episode_safety_credit_unattributed_source_counts[source] = (
                self.post_episode_safety_credit_unattributed_source_counts.get(
                    source, 0
                )
                + count
                - assigned
            )
        if not assignments:
            return 0
        safety_index = JOINT_RS_COMPONENTS.index("safety")
        raw_penalty = -self.reward_calculator.config.predicted_collision_penalty
        for row_index, _source in assignments:
            row = self.rows[row_index]
            row["reward_components"][safety_index] += raw_penalty
            weighted_penalty = raw_penalty * float(
                row["effective_reward_weights"][safety_index]
            )
            row["reward"] += weighted_penalty
            row["model_reward"] += weighted_penalty
        self.post_episode_safety_credit_event_count += len(assignments)
        self.post_episode_safety_credit_row_count += len(set(assignments))
        return len(assignments)

    def _close_pending(
        self,
        *,
        target: V26SceneEncoding,
        target_simulation_time: float,
        completed_vehicle_count: int,
        observed_collision_count: int,
        target_states: Sequence[Any],
        terminal: bool,
        terminal_failure: bool = False,
    ) -> None:
        pending = self.pending
        if pending is None:
            raise RuntimeError("v26 Replay has no pending transition to close.")
        if target_simulation_time <= pending.simulation_time:
            raise ValueError("v26 Replay target must be strictly causal.")
        emergency_count = sum(
            str(getattr(state, "vehicle_type", "")).upper() == "ICV"
            and float(getattr(state, "acceleration", 0.0))
            <= self.config.emergency_deceleration_mps2
            for state in target_states
        )
        event_deltas = dict(self.pending_execution_event_deltas)
        self.pending_execution_event_deltas = dict.fromkeys(
            self.pending_execution_event_deltas, 0
        )
        breakdown = self.reward_calculator.compute(
            completed_vehicle_count=int(completed_vehicle_count),
            waiting_times=pending.waiting_times,
            maximum_predicted_collision_probability=(
                pending.predicted_collision_probability
            ),
            observed_collision_count=int(observed_collision_count),
            emergency_braking_count=int(emergency_count),
            target_retime_seconds=pending.target_retime_seconds,
            unnecessary_stop_count=pending.unnecessary_stop_count,
            scheduled_arrival_delay_seconds=(pending.scheduled_arrival_delay_seconds),
            speed_reduction_mps=pending.speed_reduction_mps,
            tracking_safety_rejection_count=(
                event_deltas["tracking_safety_rejection_count"]
                + pending.shield_intervention_count
            ),
            grant_revocation_count=event_deltas["grant_revocation_count"],
            native_fallback_count=event_deltas["native_fallback_count"],
            reward_multipliers=pending.reward_multipliers,
        )
        reward = breakdown.total
        if terminal_failure:
            reward -= self.reward_calculator.config.observed_collision_penalty
        analytic_residual_cost = breakdown.effective_weights["delay"] * (
            self.reward_calculator.config.scheduled_arrival_delay_cost_per_second
            * pending.scheduled_arrival_delay_seconds
            + self.reward_calculator.config.speed_reduction_cost_per_mps
            * pending.speed_reduction_mps
        )
        # The RSSM predicts only environmental return. The exact differentiable
        # residual cost is added in imagination, avoiding reward-model
        # exploitation without cloning a projected action.
        model_reward = reward + analytic_residual_cost
        row = {
            "source_observation": pending.source.value.copy(),
            "source_observation_mask": pending.source.valid_mask.copy(),
            "target_observation": target.value.copy(),
            "target_observation_mask": target.valid_mask.copy(),
            "previous_joint_action": self.previous_raw_action.copy(),
            "joint_action": pending.raw_action.copy(),
            "joint_action_mask": pending.action_mask.copy(),
            "request_mask": pending.request_mask.copy(),
            "reward": np.float32(reward),
            "model_reward": np.float32(model_reward),
            "analytic_residual_cost": np.float32(analytic_residual_cost),
            "scheduled_arrival_delay_seconds": np.float32(
                pending.scheduled_arrival_delay_seconds
            ),
            "speed_reduction_mps": np.float32(pending.speed_reduction_mps),
            "reward_components": np.asarray(
                [breakdown.raw[key] for key in JOINT_RS_COMPONENTS], np.float32
            ),
            "effective_reward_weights": np.asarray(
                [breakdown.effective_weights[key] for key in JOINT_RS_COMPONENTS],
                np.float32,
            ),
            "continuation": np.float32(0.0 if terminal else 1.0),
            "is_first": np.bool_(pending.is_first),
            "is_terminal": np.bool_(terminal),
            "simulation_time": np.float32(pending.simulation_time),
            "target_simulation_time": np.float32(target_simulation_time),
            "shield_intervention_count": np.int32(pending.shield_intervention_count),
            "transaction_schedule_shift_count": np.int32(
                pending.transaction_schedule_shift_count
            ),
            "trajectory_coupling_shift_count": np.int32(
                pending.trajectory_coupling_shift_count
            ),
            "trajectory_coupling_shift_seconds": np.float32(
                pending.trajectory_coupling_shift_seconds
            ),
            "trajectory_terminal_speed_projection_count": np.int32(
                pending.trajectory_terminal_speed_projection_count
            ),
            "trajectory_feasibility_rejection_count": np.int32(
                pending.trajectory_feasibility_rejection_count
            ),
            "transaction_status": pending.transaction_status,
        }
        if pending.joint_plan_embedding is not None:
            row.update(
                {
                    "joint_plan_embedding": pending.joint_plan_embedding,
                    "source_agent_condition": pending.source_agent_condition,
                    "source_agent_mask": pending.source_agent_mask,
                    "source_collision_pair_mask": (pending.source_collision_pair_mask),
                    "source_agent_ids": pending.source_agent_ids,
                    "source_icv_slot_ids": pending.source_icv_slot_ids,
                    "source_hdv_slot_ids": pending.source_hdv_slot_ids,
                }
            )
        self.rows.append(row)
        self.previous_raw_action = pending.raw_action.copy()

    def save(self, output_dir: Path) -> dict[str, Any] | None:
        if not self.rows:
            return None
        if not self.finalized:
            raise RuntimeError("v26 Replay must be finalized before saving.")
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        arrays = self._arrays()
        replay_path = output / "roadside_v26_replay.npz"
        np.savez_compressed(replay_path, **arrays)
        digest = hashlib.sha256(replay_path.read_bytes()).hexdigest()
        manifest = {
            "schema_version": V26_REPLAY_SCHEMA,
            "control_semantics": V26_CONTROL_SEMANTICS,
            "observation_schema": str(
                self.rows[0].get(
                    "observation_schema", "roadside_joint_scene_v26_efss_risk_vlm_v1"
                )
            ),
            "observation_control_zone_distance_m": float(
                self.config.observation_control_zone_distance_m
            ),
            "observation_position_scale_m": float(
                self.config.observation_position_scale_m
            ),
            "policy_action_schema": V26_RESIDUAL_ACTION_SCHEMA,
            "action_semantics": V26_REPLAY_ACTION_SEMANTICS,
            "action_key": "joint_action",
            "posterior_action_semantics": "previous_joint_action_t_minus_1",
            "action_alignment": {
                "source_latent": (
                    "posterior(observation_t, previous_joint_action_t_minus_1)"
                )
            },
            "current_action_in_source_latent_count": 0,
            "temporal_alignment": (
                "posterior(target_observation_t_plus_1, joint_action_t)"
            ),
            "world_model_reward_key": "model_reward",
            "post_episode_safety_credit_semantics": (
                "causally_attributed_control_relevant_event_to_last_active_efss_action"
            ),
            "post_episode_safety_credit_horizon_seconds": float(
                self.config.post_episode_safety_credit_horizon_seconds
            ),
            "post_episode_safety_credit_event_count": int(
                self.post_episode_safety_credit_event_count
            ),
            "post_episode_safety_credit_row_count": int(
                self.post_episode_safety_credit_row_count
            ),
            "post_episode_safety_credit_unattributed_event_count": int(
                self.post_episode_safety_credit_unattributed_event_count
            ),
            "post_episode_safety_credit_source_counts": dict(
                sorted(self.post_episode_safety_credit_source_counts.items())
            ),
            "post_episode_safety_credit_unattributed_source_counts": dict(
                sorted(
                    self.post_episode_safety_credit_unattributed_source_counts.items()
                )
            ),
            "trajectory_coupling_shift_count": int(
                arrays["trajectory_coupling_shift_count"].sum()
            ),
            "trajectory_coupling_shift_seconds": float(
                arrays["trajectory_coupling_shift_seconds"].sum()
            ),
            "trajectory_terminal_speed_projection_count": int(
                arrays["trajectory_terminal_speed_projection_count"].sum()
            ),
            "trajectory_feasibility_rejection_count": int(
                arrays["trajectory_feasibility_rejection_count"].sum()
            ),
            "projection_audit_contract": {
                "shield_intervention_count": (
                    "uncommitted_rejected_or_conditionally_infeasible_actor_intents"
                ),
                "transaction_schedule_shift_count": (
                    "normal_st_graph_decoder_shifts_not_safety_penalized"
                ),
                "trajectory_coupling_shift_count": (
                    "implicit_time_shift_prohibited_zero_expected"
                ),
                "trajectory_terminal_speed_projection_count": (
                    "conditional_feasible_set_shield_intervention"
                ),
                "trajectory_feasibility_rejection_count": (
                    "no_quintic_feasible_speed_at_actor_selected_delay"
                ),
            },
            "execution_dynamics_contract": dict(V26_EXECUTION_DYNAMICS_CONTRACT),
            "feasible_action_contract": {
                "priority_baseline": "neutral_with_st_graph_eta_tie_break",
                "neutral_priority_residual_fraction": 0.5,
                "maximum_service_priority_residual": float(
                    self.config.maximum_service_priority_residual
                ),
                "zero_delay_fraction": 0.0,
                "zero_speed_reduction_fraction": 0.0,
                "minimum_effective_slot_delay_seconds": float(
                    self.config.minimum_effective_slot_delay_seconds
                ),
                "minimum_effective_speed_reduction_mps": float(
                    self.config.minimum_effective_speed_reduction_mps
                ),
            },
            "analytic_residual_cost_contract": {
                "maximum_slot_delay_seconds": float(
                    self.config.maximum_slot_delay_seconds
                ),
                "scheduled_delay_cost_per_second": float(
                    self.reward_calculator.config.weights["delay"]
                    * self.reward_calculator.config.scheduled_arrival_delay_cost_per_second
                ),
                "maximum_speed_reduction_mps": float(
                    self.config.maximum_speed_reduction_mps
                ),
                "speed_reduction_cost_per_mps": float(
                    self.reward_calculator.config.weights["delay"]
                    * self.reward_calculator.config.speed_reduction_cost_per_mps
                ),
            },
            "observation_dimension": int(arrays["source_observation"].shape[-1]),
            "action_dimension": int(arrays["joint_action"].shape[-1]),
            "transition_count": len(self.rows),
            "teacher_target_count": 0,
            "projected_action_target_count": 0,
            "raw_actor_action_count": len(self.rows),
            "contains_diffusion_training_fields": bool(
                "joint_plan_embedding" in arrays
            ),
            "plan_embedding_dimension": (
                int(arrays["joint_plan_embedding"].shape[-1])
                if "joint_plan_embedding" in arrays
                else None
            ),
            "maximum_agents": (
                int(arrays["source_agent_mask"].shape[-1])
                if "source_agent_mask" in arrays
                else None
            ),
            "agent_condition_dimension": (
                int(arrays["source_agent_condition"].shape[-1])
                if "source_agent_condition" in arrays
                else None
            ),
            "replay_sha256": digest,
            "seed": self.config.seed,
            "scenario_id": self.config.scenario_id,
            "curriculum_stage_id": self.config.curriculum_stage_id,
        }
        (output / "roadside_v26_replay_manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
        )
        return manifest

    def _arrays(self) -> dict[str, np.ndarray]:
        arrays: dict[str, np.ndarray] = {}
        for key in self.rows[0]:
            arrays[key] = np.asarray([row[key] for row in self.rows])
        count = len(self.rows)
        arrays.update(
            {
                "episode_id": np.zeros(count, np.int32),
                "seed": np.full(count, self.config.seed, np.int32),
                "scenario_id": np.full(count, self.config.scenario_id, dtype="U128"),
                "icv_penetration": np.full(
                    count, self.config.icv_penetration, np.float32
                ),
                "target_vehicles_per_hour": np.full(
                    count, self.config.target_vehicles_per_hour, np.float32
                ),
                "curriculum_stage_id": np.full(
                    count, self.config.curriculum_stage_id, np.int32
                ),
            }
        )
        for key, values in arrays.items():
            if len(values) != count:
                raise RuntimeError(f"v26 Replay field length mismatch: {key}")
            if values.dtype.kind in "fc" and not np.isfinite(values).all():
                raise RuntimeError(f"v26 Replay contains NaN/Inf: {key}")
        if arrays["joint_action"].shape[1] != self.config.action_dimension:
            raise RuntimeError("v26 Replay action dimension changed.")
        if np.any((arrays["joint_action"] < 0.0) | (arrays["joint_action"] > 1.0)):
            raise RuntimeError("v26 Replay action left [0, 1].")
        if np.count_nonzero(arrays["is_first"]) != 1:
            raise RuntimeError("v26 Replay must contain exactly one first row.")
        if not bool(arrays["is_terminal"][-1]):
            raise RuntimeError("v26 Replay final row must be terminal.")
        return arrays


def _collision_probability(risk: Mapping[str, Any] | None) -> float:
    if not risk:
        return 0.0
    value = risk.get(
        "maximum_collision_probability",
        risk.get("predicted_collision_probability", 0.0),
    )
    try:
        probability = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(probability):
        return 0.0
    return float(np.clip(probability, 0.0, 1.0))
