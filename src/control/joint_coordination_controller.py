from __future__ import annotations

from collections import Counter
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
from typing import AbstractSet, Any, Mapping, Sequence
import xml.etree.ElementTree as ET

from src.agents.roadside.joint_observation import (
    JOINT_OBSERVATION_SCHEMA,
    JointObservationConfig,
    JointSceneEncoder,
    JointSceneEncoding,
)
from src.agents.roadside.joint_replay import (
    JointReplayConfig,
    JointReplayRecorder,
)
from src.agents.roadside.v26_replay import V26ReplayConfig, V26ReplayRecorder
from src.baselines.rule_controller import (
    RuleController,
    _comfortable_stop_before_line_possible,
    _icv_requires_physical_conflict_protection,
    _junction_foe_query_distance,
    _native_approach_preserves_next_tick_stop_envelope,
    _predicted_conflict_occupancy,
    _reservation_tracking_target_speed,
    _target_stop_line,
    _window_from_grant,
)
from src.control.joint_coordination import (
    JOINT_COORDINATION_SCHEMA,
    CoordinatedVehiclePassage,
    JointCoordinationAction,
    JointCoordinationConfig,
    JointCoordinationContext,
    JointCoordinationPlan,
    JointCoordinationProjector,
    JointIntentCodec,
    JointIntentProvider,
    PairwiseConflictSchedule,
    TeacherJointIntentProvider,
    abortable_rolling_tracking_contract_satisfied,
    conflict_profile_execution_contract_satisfied,
    continuous_tracking_contract_satisfied,
    deterministic_joint_occupancies,
    live_joint_tracking_risk_requires_hold,
    next_tick_clearance_coast_contract_satisfied,
    no_regret_takeover_rejection_reason,
    projected_joint_action,
    required_stop_staging_hold_required,
    risk_mitigating_tracking_contract_satisfied,
    staged_hdv_follower_schedule_contract_satisfied,
    startup_line_crossing_delay_seconds,
    temporary_joint_fallback_recovery_allowed,
    verified_clear_terminal_acceleration_target_speed,
)
from src.control.spatiotemporal_reservation import ReservationWindow
from src.control.sumo_wait_controller import discrete_stop_before_line_possible
from src.control.efss_residual import V26_CONTROL_SEMANTICS
from src.control.v26_residual_runtime import (
    V26ResidualCoordinationProjector,
    V26ResidualJointIntentProvider,
)
from src.models.joint_diffusion_wm import (
    JointPlanRiskAssessment,
    JointPlanRiskSceneBuilder,
)
from src.models.vlm_planner import VLMGuidance
from src.phase.grant_manager import GRANT_ACTIVE, Grant
from src.phase.icv_request import ICVRequest
from src.rewards.rs_reward import JointRoadsideRewardConfig


JOINT_ROADSIDE_STATE = "joint_spatiotemporal_plan"
JOINT_NATIVE_HDV_SERVICE_ARBITRATION_REASON = (
    "joint_native_hdv_service_sumo_arbitration"
)
JOINT_UNVERIFIED_TRACKING_NATIVE_ARBITRATION_REASON = (
    "joint_unverified_tracking_native_hdv_arbitration"
)
JOINT_STOPPABLE_UNSAFE_COMMITMENT_REPLAN_REASON = (
    "joint_stoppable_unsafe_commitment_replan"
)
JOINT_EMERGENCY_ICV_CONFLICT_HOLD_REASON = "joint_emergency_icv_conflict_hold"
JOINT_FAILED_YIELD_PREVIEW_REPLAN_REASON = "joint_failed_yield_preview_replan"
JOINT_RETIME_BUDGET_NATIVE_ARBITRATION_PREFIX = "reservation_retime_budget"


class JointCoordinationController(RuleController):
    """Roadside joint-trajectory coordinator without virtual-phase arbitration.

    The inherited controller supplies perception, exact SUMO foe queries,
    TTC/PET hard checks, and bounded vehicle actuation. This class replaces its
    complete roadside phase/grant selection path with one joint continuous
    multi-ICV action followed by a hard spatiotemporal projection.
    """

    def __init__(
        self,
        *,
        movement_map: dict[str, Any],
        conflict_matrix: dict[str, Any],
        phase_library: dict[str, Any],
        hdv_rule_config: Any,
        rule_config: dict[str, Any],
        hierarchical_runtime: Any | None = None,
        joint_intent_provider: JointIntentProvider | None = None,
        joint_config: JointCoordinationConfig | None = None,
        joint_guidance_provider: Any | None = None,
        joint_scene_encoder: JointSceneEncoder | None = None,
        joint_risk_backend: Any | None = None,
        joint_replay_recorder: Any | None = None,
    ) -> None:
        coordination = rule_config.get("coordination", {})
        self.joint_control_semantics = str(
            coordination.get("joint_control_semantics", JOINT_COORDINATION_SCHEMA)
        )
        self.v26_residual_control_enabled = bool(
            self.joint_control_semantics == V26_CONTROL_SEMANTICS
        )
        self.joint_intent_provider = joint_intent_provider or (
            V26ResidualJointIntentProvider()
            if self.v26_residual_control_enabled
            else TeacherJointIntentProvider()
        )
        self.joint_config = joint_config or _joint_config_from_rule_config(rule_config)
        self.joint_guidance_provider = joint_guidance_provider
        self.joint_risk_backend = joint_risk_backend
        self.joint_required_stop_staging_buffer_m = float(
            coordination.get("joint_required_stop_staging_buffer_m", 12.0)
        )
        self.joint_required_stop_release_lead_seconds = float(
            coordination.get("joint_required_stop_release_lead_seconds", 0.4)
        )
        self.joint_required_stop_completion_tolerance_m = float(
            coordination.get(
                "joint_required_stop_completion_tolerance_m",
                self.joint_config.stopped_restart_position_tolerance_m,
            )
        )
        if (
            not math.isfinite(self.joint_required_stop_staging_buffer_m)
            or self.joint_required_stop_staging_buffer_m
            < float(rule_config.get("safety", {}).get("stop_line_buffer", 2.0))
            or not math.isfinite(self.joint_required_stop_release_lead_seconds)
            or self.joint_required_stop_release_lead_seconds < 0.0
            or not math.isfinite(self.joint_required_stop_completion_tolerance_m)
            or not 0.0 <= self.joint_required_stop_completion_tolerance_m <= 0.5
        ):
            raise ValueError("Joint required-stop staging bounds are invalid.")
        self.joint_diffusion_mode = str(
            coordination.get("joint_diffusion_mode", "disabled")
        ).lower()
        if self.joint_diffusion_mode not in {"disabled", "shadow", "enforce"}:
            raise ValueError(
                "joint_diffusion_mode must be disabled, shadow, or enforce."
            )
        if self.joint_diffusion_mode != "disabled" and joint_risk_backend is None:
            raise ValueError(
                "Joint Diffusion shadow/enforce mode requires a risk backend."
            )
        if self.joint_diffusion_mode == "enforce" and not bool(
            getattr(joint_risk_backend, "control_approved", False)
        ):
            raise ValueError(
                "Joint Diffusion must be approved before online enforcement."
            )
        self.joint_diffusion_collision_threshold = float(
            coordination.get("joint_diffusion_maximum_collision_probability", 0.2)
        )
        if not 0.0 < self.joint_diffusion_collision_threshold < 1.0:
            raise ValueError("Joint Diffusion collision threshold must be in (0, 1).")
        observation_distance = float(
            rule_config.get("request", {}).get("control_zone_distance", 50.0)
        )
        self.joint_scene_encoder = joint_scene_encoder or JointSceneEncoder(
            JointObservationConfig(
                maximum_icvs=self.joint_config.maximum_controlled_icvs,
                maximum_hdvs=int(
                    rule_config.get("coordination", {}).get(
                        "joint_maximum_observed_hdvs", 32
                    )
                ),
                control_zone_distance_m=observation_distance,
                position_scale_m=observation_distance,
                planning_horizon_seconds=(self.joint_config.planning_horizon_seconds),
            ),
            junction_center=_joint_junction_center(movement_map),
        )
        if (
            self.joint_scene_encoder.config.maximum_icvs
            != self.joint_config.maximum_controlled_icvs
        ):
            raise ValueError("Joint scene ICV slots must match the joint action slots.")
        self.joint_risk_scene_builder = JointPlanRiskSceneBuilder(
            conflict_matrix,
            maximum_agents=(
                self.joint_scene_encoder.config.maximum_icvs
                + self.joint_scene_encoder.config.maximum_hdvs
            ),
            junction_center=self.joint_scene_encoder.junction_center,
            planning_horizon_seconds=self.joint_config.planning_horizon_seconds,
        )
        self.joint_intent_codec = JointIntentCodec(self.joint_config)
        self.joint_replay_recorder = joint_replay_recorder
        if (
            self.joint_replay_recorder is None
            and bool(coordination.get("joint_replay_enabled", False))
            and not self.v26_residual_control_enabled
        ):
            scenario = rule_config.get("scenario_context", {})
            stage_id = int(coordination.get("joint_curriculum_stage_id", 0))
            reward_config = (
                JointRoadsideRewardConfig.for_curriculum_stage(stage_id)
                if stage_id
                else JointRoadsideRewardConfig.default()
            )
            reward_weights = dict(reward_config.weights)
            reward_weights["safety"] *= float(
                coordination.get("joint_reward_safety_multiplier", 1.0)
            )
            reward_weights["delay"] *= float(
                coordination.get("joint_reward_delay_multiplier", 1.0)
            )
            if min(reward_weights.values()) < 0.0 or not all(
                math.isfinite(value) for value in reward_weights.values()
            ):
                raise ValueError("Joint online reward multipliers are invalid.")
            reward_config = replace(reward_config, weights=reward_weights)
            penetration = float(scenario.get("icv_penetration", 0.0))
            seed = int(scenario.get("seed", -1))
            scenario_id = str(
                coordination.get(
                    "joint_replay_scenario_id",
                    f"joint_p{int(round(100 * penetration)):03d}_seed{seed}",
                )
            )
            self.joint_replay_recorder = JointReplayRecorder(
                coordination_config=self.joint_config,
                scene_builder=self.joint_risk_scene_builder,
                replay_config=JointReplayConfig(
                    seed=seed,
                    scenario_id=scenario_id,
                    icv_penetration=penetration,
                    target_vehicles_per_hour=float(
                        scenario.get("target_vehicles_per_hour", 0.0)
                    ),
                    traffic_level=str(scenario.get("traffic_level", "unknown")),
                    observation_control_zone_distance_m=(
                        self.joint_scene_encoder.config.control_zone_distance_m
                    ),
                    observation_position_scale_m=(
                        self.joint_scene_encoder.config.position_scale_m
                    ),
                    curriculum_stage_id=stage_id,
                ),
                reward_config=reward_config,
            )
        elif (
            self.joint_replay_recorder is None
            and bool(coordination.get("joint_replay_enabled", False))
            and self.v26_residual_control_enabled
        ):
            scenario = rule_config.get("scenario_context", {})
            stage_id = int(coordination.get("joint_curriculum_stage_id", 1))
            reward_config = JointRoadsideRewardConfig.for_curriculum_stage(
                max(1, stage_id)
            )
            reward_weights = dict(reward_config.weights)
            reward_weights["safety"] *= float(
                coordination.get("joint_reward_safety_multiplier", 1.0)
            )
            reward_weights["delay"] *= float(
                coordination.get("joint_reward_delay_multiplier", 1.0)
            )
            reward_config = replace(reward_config, weights=reward_weights)
            penetration = float(scenario.get("icv_penetration", 0.0))
            seed = int(scenario.get("seed", -1))
            self.joint_replay_recorder = V26ReplayRecorder(
                V26ReplayConfig(
                    seed=seed,
                    scenario_id=str(
                        coordination.get(
                            "joint_replay_scenario_id",
                            f"v26_p{int(round(100 * penetration)):03d}_seed{seed}",
                        )
                    ),
                    curriculum_stage_id=max(1, stage_id),
                    icv_penetration=penetration,
                    target_vehicles_per_hour=float(
                        scenario.get("target_vehicles_per_hour", 0.0)
                    ),
                    planning_horizon_seconds=(
                        self.joint_config.planning_horizon_seconds
                    ),
                    observation_control_zone_distance_m=(
                        self.joint_scene_encoder.config.control_zone_distance_m
                    ),
                    observation_position_scale_m=(
                        self.joint_scene_encoder.config.position_scale_m
                    ),
                    maximum_slot_delay_seconds=(
                        self.joint_config.maximum_residual_slot_delay_seconds
                    ),
                    maximum_icvs=self.joint_config.maximum_controlled_icvs,
                ),
                reward_config=reward_config,
                scene_builder=self.joint_risk_scene_builder,
            )
        self.joint_projector: Any | None = None
        super().__init__(
            movement_map=movement_map,
            conflict_matrix=conflict_matrix,
            phase_library=phase_library,
            hdv_rule_config=hdv_rule_config,
            rule_config=rule_config,
            # The old categorical phase runtime is deliberately incompatible
            # with the new per-vehicle continuous action schema.
            hierarchical_runtime=None,
        )
        self.joint_projector = (
            V26ResidualCoordinationProjector(
                self.reservation_manager,
                self.joint_config,
            )
            if self.v26_residual_control_enabled
            else JointCoordinationProjector(
                self.reservation_manager,
                self.joint_config,
            )
        )
        bind_projector = getattr(self.joint_intent_provider, "bind_projector", None)
        if callable(bind_projector):
            bind_projector(self.joint_projector)
        bind_risk_scene_builder = getattr(
            self.joint_intent_provider, "bind_risk_scene_builder", None
        )
        if callable(bind_risk_scene_builder):
            bind_risk_scene_builder(self.joint_risk_scene_builder)
        self.grant_manager.max_per_movement = self.joint_config.maximum_controlled_icvs
        self._base_joint_safety_config = self.safety_gate.config
        self._base_joint_reservation_config = self.reservation_manager.config

    def reset(self) -> None:
        super().reset()
        reset = getattr(self.joint_intent_provider, "reset", None)
        if callable(reset):
            reset()
        self.joint_scene_encoder.reset()
        guidance_reset = getattr(self.joint_guidance_provider, "reset", None)
        if callable(guidance_reset):
            guidance_reset()
        risk_reset = getattr(self.joint_risk_backend, "reset", None)
        if callable(risk_reset):
            risk_reset()
        replay_reset = getattr(self.joint_replay_recorder, "reset", None)
        if callable(replay_reset):
            replay_reset()
        # RuleController.__init__ dispatches to this override before the two
        # immutable joint baselines are assigned at the end of our constructor.
        # On that first reset, the freshly constructed base configs are already
        # the correct baselines; later episode resets restore the saved copies.
        base_safety = getattr(
            self, "_base_joint_safety_config", self.safety_gate.config
        )
        base_reservation = getattr(
            self,
            "_base_joint_reservation_config",
            self.reservation_manager.config,
        )
        self.safety_gate.config = base_safety
        self.reservation_manager.config = base_reservation
        self.roadside.current_phase_id = JOINT_ROADSIDE_STATE
        self.current_joint_action: JointCoordinationAction | None = None
        self.current_joint_plan: JointCoordinationPlan | None = None
        self.joint_plan_count = 0
        self.joint_policy_source_counts: Counter[str] = Counter()
        self.joint_planned_vehicle_steps = 0
        self.joint_no_stop_vehicle_steps = 0
        self.joint_continuous_coordination_vehicle_steps = 0
        self.joint_required_stop_vehicle_steps = 0
        self.joint_rejected_vehicle_steps = 0
        self.joint_projection_delays: list[float] = []
        self.joint_minimum_projected_pets: list[float] = []
        self.joint_model_error_count = 0
        self.joint_model_errors: list[dict[str, Any]] = []
        self.joint_replan_changed_vehicle_steps = 0
        self.joint_grant_commitment_vehicle_steps = 0
        self.joint_grant_commitment_vehicle_ids: set[str] = set()
        self.current_joint_grant_commitment_vehicle_ids: frozenset[str] = frozenset()
        self.joint_stopped_hdv_probabilistic_steps = 0
        self.current_probabilistic_hdv_ids: tuple[str, ...] = ()
        self.current_joint_hard_occupancy_ids: frozenset[str] = frozenset()
        self.current_joint_hard_occupancies_by_id: dict[str, ReservationWindow] = {}
        self.joint_live_occupancy_contract_rejection_count = 0
        self.joint_live_occupancy_contract_rejected_vehicle_ids: set[str] = set()
        self.joint_live_occupancy_contract_rejected_pairs: set[tuple[str, str]] = set()
        self.joint_live_occupancy_contract_rejection_samples: list[dict[str, Any]] = []
        self._joint_live_occupancy_contract_rejection_sample_keys: set[
            tuple[float, str, str, str]
        ] = set()
        self.joint_live_priority_override_suppression_steps = 0
        self.joint_live_priority_override_suppression_vehicle_ids: set[str] = set()
        self.joint_natural_clearance_commitment_pairs: set[tuple[str, str]] = set()
        self.current_joint_legal_priority_hdv_ids: frozenset[str] = frozenset()
        self.joint_continuous_tracking_contract_steps = 0
        self.joint_internal_hdv_yield_batches: dict[
            str, tuple[str, frozenset[str]]
        ] = {}
        self.joint_internal_hdv_yield_batch_count = 0
        self.joint_internal_hdv_yield_vehicle_steps = 0
        self.joint_approaching_hdv_yield_pairs: set[tuple[str, str]] = set()
        self.joint_approaching_hdv_yield_pair_lock_count = 0
        self.joint_approaching_hdv_yield_pair_release_count = 0
        self.joint_approaching_hdv_precedence_planning_steps = 0
        self.joint_approaching_hdv_precedence_planning_pairs: set[tuple[str, str]] = (
            set()
        )
        self.joint_conditional_nonblocking_pet_rejection_count = 0
        self.joint_conditional_nonblocking_pet_rejected_vehicle_ids: set[str] = set()
        self.joint_conditional_nonblocking_pet_rejected_pairs: set[tuple[str, str]] = (
            set()
        )
        self.joint_conditional_nonblocking_pet_rejection_samples: list[
            dict[str, Any]
        ] = []
        self._joint_conditional_nonblocking_pet_rejection_sample_keys: set[
            tuple[float, str, str, str]
        ] = set()
        self.joint_natural_stopline_arrival_at: dict[str, float] = {}
        self.joint_natural_stopline_speed_at: dict[str, float] = {}
        self.joint_equal_priority_arrival_precedence_steps = 0
        self.joint_equal_priority_arrival_precedence_pairs: set[tuple[str, str]] = set()
        self.joint_icv_statutory_precedence_steps = 0
        self.joint_icv_statutory_precedence_pairs: set[tuple[str, str]] = set()
        self.joint_icv_statutory_temporal_clearance_steps = 0
        self.joint_icv_statutory_temporal_clearance_pairs: set[tuple[str, str]] = set()
        self.joint_arrival_order_only_yield_pairs: set[tuple[str, str]] = set()
        self.joint_arrival_order_preview_steps = 0
        self.joint_arrival_order_preview_pairs: set[tuple[str, str]] = set()
        self.joint_persistent_priority_claim_steps = 0
        self.joint_persistent_priority_claim_pairs: set[tuple[str, str]] = set()
        self.joint_failed_yield_preview_pairs: set[tuple[str, str]] = set()
        self.joint_failed_yield_preview_pending_since: dict[tuple[str, str], float] = {}
        self.joint_failed_yield_preview_grace_hold_steps = 0
        self.joint_failed_yield_preview_grace_hold_vehicle_ids: set[str] = set()
        self.joint_failed_yield_preview_abort_count = 0
        self.joint_failed_yield_preview_abort_vehicle_ids: set[str] = set()
        self.joint_failed_yield_service_priority_vehicle_ids: set[str] = set()
        self.joint_arrival_order_unconfirmed_block_steps = 0
        self.joint_arrival_order_unconfirmed_block_pairs: set[tuple[str, str]] = set()
        self.joint_conflict_window_pending_response_preview_steps = 0
        self.joint_conflict_window_pending_response_preview_pairs: set[
            tuple[str, str]
        ] = set()
        self.joint_conflict_window_prevalidated_pairs: set[tuple[str, str]] = set()
        self.joint_conflict_window_prevalidated_steps = 0
        self.joint_conflict_window_prevalidated_pair_history: set[tuple[str, str]] = (
            set()
        )
        self.joint_conflict_window_response_required_steps = 0
        self.joint_conflict_window_response_required_pair_history: set[
            tuple[str, str]
        ] = set()
        self.joint_invariant_native_precedence_steps = 0
        self.joint_invariant_native_precedence_pairs: set[tuple[str, str]] = set()
        self.joint_invariant_precedence_commitment_count = 0
        self.joint_invariant_precedence_commitment_vehicle_ids: set[str] = set()
        self.joint_invariant_precedence_commitment_pairs: set[tuple[str, str]] = set()
        self.joint_invariant_precedence_retime_suppression_steps = 0
        self.joint_invariant_precedence_retime_suppression_vehicle_ids: set[str] = set()
        self.joint_invariant_precedence_retime_suppression_pairs: set[
            tuple[str, str]
        ] = set()
        self._joint_invariant_precedence_retime_suppression_samples: set[
            tuple[float, str]
        ] = set()
        self.joint_approaching_hdv_response_started_at: dict[
            tuple[str, str], float
        ] = {}
        self.joint_arrival_precedence_response_required_pairs: set[tuple[str, str]] = (
            set()
        )
        self.joint_approaching_hdv_prepare_response_pairs: set[tuple[str, str]] = set()
        self.joint_approaching_hdv_prepare_response_pair_count = 0
        self.joint_approaching_hdv_response_pairs: set[tuple[str, str]] = set()
        self.joint_approaching_hdv_response_pair_count = 0
        self.joint_arrival_precedence_rolling_hold_steps = 0
        self.joint_arrival_precedence_rolling_hold_vehicle_ids: set[str] = set()
        self.joint_pending_response_fallback_tracking_steps = 0
        self.joint_pending_response_fallback_tracking_vehicle_ids: set[str] = set()
        self.joint_pending_response_fallback_maximum_delay_seconds = 0.0
        self.joint_pending_response_fallback_samples: list[dict[str, Any]] = []
        self.joint_pending_response_native_yield_buffer_evaluation_count = 0
        self.joint_pending_response_native_yield_buffer_vehicle_ids: set[str] = set()
        self.joint_pending_response_native_yield_buffer_maximum_seconds = 0.0
        self._joint_arrival_precedence_rolling_hold_samples: set[tuple[float, str]] = (
            set()
        )
        self.joint_approaching_hdv_restart_gap_rejection_count = 0
        self.joint_approaching_hdv_restart_gap_rejected_pairs: set[tuple[str, str]] = (
            set()
        )
        self.joint_native_fallback_vehicle_ids: set[str] = set()
        self.joint_native_fallback_reason_by_vehicle: dict[str, str] = {}
        self.joint_native_fallback_reason_counts: Counter[str] = Counter()
        self.joint_native_fallback_count = 0
        self.joint_native_fallback_vehicle_steps = 0
        self.joint_native_fallback_recovery_count = 0
        self.joint_native_fallback_recovery_vehicle_ids: set[str] = set()
        self.joint_stoppable_unsafe_commitment_replan_count = 0
        self.joint_stoppable_unsafe_commitment_replan_vehicle_ids: set[str] = set()
        self.joint_emergency_icv_conflict_hold_count = 0
        self.joint_emergency_icv_conflict_hold_vehicle_ids: set[str] = set()
        self.joint_emergency_icv_conflict_hold_pairs: set[tuple[str, str]] = set()
        self.joint_committed_safety_retime_count = 0
        self.joint_committed_safety_retime_seconds = 0.0
        self.joint_committed_safety_retime_vehicle_ids: set[str] = set()
        self.joint_recoverable_locked_revalidation_steps = 0
        self.joint_recoverable_locked_revalidation_vehicle_ids: set[str] = set()
        self._joint_recoverable_locked_revalidation_samples: set[tuple[float, str]] = (
            set()
        )
        self.joint_native_hdv_service_arbitration_count = 0
        self.joint_native_hdv_service_arbitration_vehicle_ids: set[str] = set()
        self.joint_native_hdv_service_statutory_yield_suppression_pairs: set[
            tuple[str, str]
        ] = set()
        self.joint_native_hdv_service_lane_nonconflict_suppression_steps = 0
        self.joint_native_hdv_service_lane_nonconflict_suppression_pairs: set[
            tuple[str, str]
        ] = set()
        self.joint_immediate_commitment_count = 0
        self.joint_immediate_commitment_vehicle_ids: set[str] = set()
        self.joint_atomic_immediate_execution_steps = 0
        self.joint_atomic_immediate_execution_vehicle_ids: set[str] = set()
        self.joint_atomic_startup_soft_replan_suppression_steps = 0
        self.joint_atomic_startup_soft_replan_suppression_vehicle_ids: set[str] = set()
        self._joint_atomic_startup_soft_replan_suppression_samples: set[
            tuple[float, str]
        ] = set()
        self.joint_atomic_startup_hard_rollback_count = 0
        self.joint_atomic_startup_hard_rollback_vehicle_ids: set[str] = set()
        self.joint_clearing_hdv_immediate_commitment_count = 0
        self.joint_clearing_hdv_immediate_commitment_pairs: set[tuple[str, str]] = set()
        self.joint_rolling_gap_commitment_count = 0
        self.joint_rolling_gap_commitment_vehicle_ids: set[str] = set()
        self.joint_tracking_commitment_latched_count = 0
        self.joint_tracking_commitment_vehicle_ids: set[str] = set()
        self.joint_tracking_commitment_safety_rejection_count = 0
        self.joint_tracking_commitment_safety_rejected_vehicle_ids: set[str] = set()
        self.joint_tracking_native_hdv_arbitration_count = 0
        self.joint_tracking_native_hdv_arbitration_vehicle_ids: set[str] = set()
        self.joint_hard_stop_native_fallback_suppression_steps = 0
        self.joint_hard_stop_native_fallback_suppression_vehicle_ids: set[str] = set()
        self.joint_nonblocking_hdv_fallback_suppression_steps = 0
        self.joint_nonblocking_hdv_fallback_suppression_vehicle_ids: set[str] = set()
        self.joint_nonblocking_hdv_fallback_suppression_pairs: set[tuple[str, str]] = (
            set()
        )
        self.joint_profile_hdv_fallback_suppression_steps = 0
        self.joint_profile_hdv_fallback_suppression_vehicle_ids: set[str] = set()
        self.joint_profile_hdv_fallback_suppression_pairs: set[tuple[str, str]] = set()
        self.joint_staged_restart_commitment_latched_count = 0
        self.joint_staged_restart_commitment_vehicle_ids: set[str] = set()
        self.joint_commitment_preview_vehicle_ids: set[str] = set()
        self.joint_commitment_preview_ever_vehicle_ids: set[str] = set()
        self.joint_commitment_preview_vehicle_steps = 0
        self.joint_commitment_preview_hdv_vehicle_steps = 0
        self.joint_commitment_preview_hdv_vehicle_ids: set[str] = set()
        self.joint_service_order_barrier_steps = 0
        self.joint_service_order_barrier_vehicle_ids: set[str] = set()
        self.joint_service_order_inversion_count = 0
        self.current_joint_service_debt_predecessors_by_vehicle: dict[
            str, frozenset[str]
        ] = {}
        self.joint_service_debt_pair_steps = 0
        self.joint_service_debt_pairs: set[tuple[str, str]] = set()
        self.joint_service_debt_rollback_hold_steps = 0
        self.joint_service_debt_rollback_hold_vehicle_ids: set[str] = set()
        self.joint_service_debt_commitment_block_steps = 0
        self.joint_service_debt_commitment_block_vehicle_ids: set[str] = set()
        self.joint_projection_hold_vehicle_steps = 0
        self.joint_projection_hold_vehicle_ids: set[str] = set()
        self.current_joint_projection_native_approach_vehicle_ids: set[str] = set()
        self.joint_projection_native_approach_vehicle_steps = 0
        self.joint_projection_native_approach_vehicle_ids: set[str] = set()
        self._joint_projection_native_approach_samples: set[tuple[float, str]] = set()
        self.joint_live_risk_tracking_hold_steps = 0
        self.joint_live_risk_tracking_hold_vehicle_ids: set[str] = set()
        self.joint_risk_mitigating_tracking_steps = 0
        self.joint_risk_mitigating_tracking_vehicle_ids: set[str] = set()
        self.joint_abortable_rolling_tracking_steps = 0
        self.joint_abortable_rolling_tracking_vehicle_ids: set[str] = set()
        self.joint_no_regret_hdv_retime_coast_steps = 0
        self.joint_no_regret_hdv_retime_coast_vehicle_ids: set[str] = set()
        self.joint_no_regret_hdv_retime_coast_at: dict[str, float] = {}
        self.joint_no_regret_hdv_retime_coast_until: dict[str, float] = {}
        self.joint_no_regret_hdv_retime_coast_samples: list[dict[str, Any]] = []
        self.joint_next_tick_clearance_coast_steps = 0
        self.joint_next_tick_clearance_coast_vehicle_ids: set[str] = set()
        self.joint_next_tick_clearance_coast_at: dict[str, float] = {}
        self.joint_verified_clear_terminal_acceleration_steps = 0
        self.joint_verified_clear_terminal_acceleration_vehicle_ids: set[str] = set()
        self.joint_required_stop_staging_steps = 0
        self.joint_required_stop_staging_vehicle_ids: set[str] = set()
        self.joint_required_stop_completion_hold_steps = 0
        self.joint_required_stop_completion_hold_vehicle_ids: set[str] = set()
        self.joint_required_stop_completed_vehicle_ids: set[str] = set()
        self.joint_required_stop_completed_at: dict[str, float] = {}
        self.joint_stopped_safe_gap_open_since: dict[str, float] = {}
        self.joint_stopped_safe_gap_reclaim_count = 0
        self.joint_stopped_safe_gap_reclaim_vehicle_ids: set[str] = set()
        self.joint_rolling_safe_gap_reclaim_count = 0
        self.joint_rolling_safe_gap_reclaim_vehicle_ids: set[str] = set()
        self.joint_safe_gap_reclaim_rejection_counts: Counter[str] = Counter()
        self.joint_safe_gap_reclaim_rejection_vehicle_ids: dict[str, set[str]] = {}
        self.joint_safe_gap_reclaim_schedule_blockers_by_vehicle: dict[
            str, set[str]
        ] = {}
        self.current_joint_safe_gap_reclaim_schedule_blockers_by_vehicle: dict[
            str, set[str]
        ] = {}
        self.joint_cleared_internal_pair_nonblocking_steps = 0
        self.joint_cleared_internal_pair_nonblocking_pairs: set[tuple[str, str]] = set()
        self.joint_exact_hdv_first_gap_clearance_steps = 0
        self.joint_exact_hdv_first_gap_clearance_vehicle_ids: set[str] = set()
        self.joint_exact_hdv_first_gap_clearance_pairs: set[tuple[str, str]] = set()
        self._joint_exact_hdv_first_gap_clearance_samples: set[tuple[float, str]] = (
            set()
        )
        self.joint_exact_hdv_first_gap_contract_hdv_ids_by_vehicle: dict[
            str, frozenset[str]
        ] = {}
        self.joint_exact_hdv_first_gap_contract_until_by_vehicle: dict[str, float] = {}
        self.joint_exact_hdv_first_gap_priority_override_steps = 0
        self.joint_exact_hdv_first_gap_priority_override_vehicle_ids: set[str] = set()
        self.joint_exact_hdv_first_gap_priority_override_pairs: set[tuple[str, str]] = (
            set()
        )
        self.joint_staged_hdv_follower_prepared_vehicle_ids: set[str] = set()
        self.joint_staged_hdv_follower_contract_plan_by_vehicle: dict[
            str, JointCoordinationPlan
        ] = {}
        self.joint_staged_hdv_follower_contract_hdv_ids_by_vehicle: dict[
            str, frozenset[str]
        ] = {}
        self.joint_staged_hdv_follower_contract_until_by_vehicle: dict[str, float] = {}
        self.joint_staged_hdv_follower_prepare_count = 0
        self.joint_staged_hdv_follower_prepare_vehicle_ids: set[str] = set()
        self.joint_staged_hdv_follower_prepare_events: list[dict[str, Any]] = []
        self.joint_staged_hdv_follower_commit_count = 0
        self.joint_staged_hdv_follower_commit_vehicle_ids: set[str] = set()
        self.joint_staged_hdv_follower_commit_events: list[dict[str, Any]] = []
        self.joint_staged_hdv_follower_rollback_count = 0
        self.joint_staged_hdv_follower_rollback_vehicle_ids: set[str] = set()
        self.joint_staged_hdv_follower_rollback_events: list[dict[str, Any]] = []
        self.joint_staged_hdv_follower_live_contract_steps = 0
        self.joint_staged_hdv_follower_live_contract_vehicle_ids: set[str] = set()
        self.joint_staged_hdv_follower_live_hdv_ids_by_vehicle: dict[
            str, frozenset[str]
        ] = {}
        self.joint_staged_hdv_follower_live_validation_time_by_vehicle: dict[
            str, float
        ] = {}
        self.joint_staged_hdv_follower_priority_override_steps = 0
        self.joint_staged_hdv_follower_priority_override_vehicle_ids: set[str] = set()
        self.joint_staged_hdv_follower_priority_override_pairs: set[tuple[str, str]] = (
            set()
        )
        self.joint_established_hdv_yield_entry_steps = 0
        self.joint_established_hdv_yield_entry_vehicle_ids: set[str] = set()
        self.joint_established_hdv_yield_entry_pairs: set[tuple[str, str]] = set()
        self.joint_established_hdv_yield_rejection_counts: Counter[str] = Counter()
        self.joint_established_hdv_yield_rejection_samples: list[dict[str, Any]] = []
        self.joint_pre_slot_native_arbitration_count = 0
        self.joint_pre_slot_native_arbitration_vehicle_ids: set[str] = set()
        self.joint_prepare_yield_native_arbitration_count = 0
        self.joint_prepare_yield_native_arbitration_vehicle_ids: set[str] = set()
        self.joint_prepare_yield_native_arbitration_pairs: set[tuple[str, str]] = set()
        self.joint_prepare_yield_native_hdv_uncomfortable_rejection_count = 0
        self.joint_prepare_yield_native_speed_discontinuity_rejection_count = 0
        self.joint_mutual_stop_native_arbitration_count = 0
        self.joint_mutual_stop_native_arbitration_vehicle_ids: set[str] = set()
        self.joint_mutual_stop_native_arbitration_pairs: set[tuple[str, str]] = set()
        self.joint_mutual_stop_future_window_rejection_count = 0
        self.joint_mutual_stop_future_window_rejected_pairs: set[tuple[str, str]] = (
            set()
        )
        self.joint_lane_resolved_nonconflict_pair_steps = 0
        self.joint_lane_resolved_nonconflict_pairs: set[tuple[str, str]] = set()
        self.joint_lane_resolved_nonconflict_live_contract_steps = 0
        self.joint_lane_resolved_nonconflict_live_contract_vehicle_ids: set[str] = set()
        self.joint_lane_resolved_nonconflict_live_contract_pairs: set[
            tuple[str, str]
        ] = set()
        self.joint_longitudinal_follower_nonblocking_pair_steps = 0
        self.joint_longitudinal_follower_nonblocking_pairs: set[tuple[str, str]] = set()
        self.joint_conflict_profile_planned_vehicle_steps = 0
        self.joint_conflict_profile_planned_vehicle_ids: set[str] = set()
        self.joint_conflict_profile_execution_steps = 0
        self.joint_conflict_profile_execution_vehicle_ids: set[str] = set()
        self.joint_conflict_profile_live_contract_steps = 0
        self.joint_conflict_profile_live_contract_vehicle_ids: set[str] = set()
        self.joint_natural_clearance_live_contract_steps = 0
        self.joint_natural_clearance_live_contract_vehicle_ids: set[str] = set()
        self.joint_conflict_profile_commitment_latched_count = 0
        self.joint_conflict_profile_commitment_vehicle_ids: set[str] = set()
        self.joint_conflict_profile_dependency_rollback_count = 0
        self.joint_conflict_profile_dependency_rollback_vehicle_ids: set[str] = set()
        self.joint_conflict_profile_dependency_rollback_pairs: set[tuple[str, str]] = (
            set()
        )
        self._joint_conflict_profile_dependency_rollback_samples: set[
            tuple[float, str]
        ] = set()
        self.joint_conflict_profile_contract_plan_by_vehicle: dict[
            str, JointCoordinationPlan
        ] = {}
        self.joint_conflict_profile_priority_override_steps = 0
        self.joint_conflict_profile_priority_override_vehicle_ids: set[str] = set()
        self.joint_conflict_profile_completed_vehicle_ids: set[str] = set()
        self.joint_conflict_speed_profiles: dict[
            str, tuple[float, float, tuple[str, ...]]
        ] = {}
        self.joint_conflict_profile_progress_m: dict[str, float] = {}
        self.joint_conflict_profile_last_observation: dict[
            str, tuple[float, float]
        ] = {}
        self.joint_conflict_profile_inside_vehicle_ids: set[str] = set()
        self.current_joint_scene_encoding: JointSceneEncoding | None = None
        self.current_joint_guidance = VLMGuidance()
        self.joint_vlm_guidance_step_count = 0
        self.joint_vlm_nondefault_step_count = 0
        self.joint_vlm_error_count = 0
        self.joint_vlm_errors: list[dict[str, Any]] = []
        self.joint_effective_collision_threshold_multiplier = 1.0
        self.joint_effective_reward_multipliers: dict[str, float] = {}
        self.current_joint_diffusion_assessment: JointPlanRiskAssessment | None = None
        self.joint_diffusion_assessment_count = 0
        self.joint_diffusion_high_risk_count = 0
        self.joint_diffusion_shadow_high_risk_count = 0
        self.joint_diffusion_fallback_count = 0
        self.joint_diffusion_fallback_vehicle_ids: set[str] = set()
        self.joint_diffusion_error_count = 0
        self.joint_diffusion_errors: list[dict[str, Any]] = []

    def observe(
        self,
        *,
        simulation_time: float,
        vehicle_states: list[Any],
        arrived: list[str],
        teleported: list[str],
        collided: list[str],
        leader_info: dict[str, tuple[str | None, float | None]] | None = None,
    ) -> None:
        previous_states = dict(getattr(self, "state_by_vehicle", {}))
        super().observe(
            simulation_time=simulation_time,
            vehicle_states=vehicle_states,
            arrived=arrived,
            teleported=teleported,
            collided=collided,
            leader_info=leader_info,
        )
        self._refresh_joint_exact_hdv_first_gap_contracts(simulation_time)
        self._refresh_joint_staged_hdv_follower_contracts(simulation_time)
        self._refresh_joint_conflict_speed_profile_progress(
            simulation_time,
            previous_states=previous_states,
        )
        self._record_joint_natural_stopline_arrivals(simulation_time)
        self._refresh_failed_yield_preview_state()
        self._refresh_joint_approaching_hdv_response_pairs(simulation_time)
        self._refresh_joint_required_stop_completions(simulation_time)
        self._refresh_joint_commitment_preview_vehicle_ids()

    def _refresh_joint_exact_hdv_first_gap_contracts(
        self, simulation_time: float
    ) -> None:
        """Expire pair-specific SUMO priority overrides with their entry right."""

        contracts = self.joint_exact_hdv_first_gap_contract_hdv_ids_by_vehicle
        contract_until = self.joint_exact_hdv_first_gap_contract_until_by_vehicle
        for vehicle_id in tuple(contracts):
            state = self.state_by_vehicle.get(vehicle_id)
            entry_right_active = bool(
                self.reservation_entry_right_until.get(vehicle_id, -math.inf)
                > simulation_time + 1.0e-9
                or vehicle_id in self.crossing_commitment_vehicle_ids
            )
            if (
                state is None
                or simulation_time + 1.0e-9 >= contract_until.get(vehicle_id, -math.inf)
                or (not state.inside_target_junction and not entry_right_active)
            ):
                contracts.pop(vehicle_id, None)
                contract_until.pop(vehicle_id, None)

    def _refresh_joint_staged_hdv_follower_contracts(
        self, simulation_time: float
    ) -> None:
        """Retire staged transactions after entry, expiry, or lost ownership."""

        plans = self.joint_staged_hdv_follower_contract_plan_by_vehicle
        hdv_ids = self.joint_staged_hdv_follower_contract_hdv_ids_by_vehicle
        contract_until = self.joint_staged_hdv_follower_contract_until_by_vehicle
        prepared = self.joint_staged_hdv_follower_prepared_vehicle_ids
        live_hdv_ids = self.joint_staged_hdv_follower_live_hdv_ids_by_vehicle
        validation_times = (
            self.joint_staged_hdv_follower_live_validation_time_by_vehicle
        )
        for vehicle_id in tuple(plans):
            state = self.state_by_vehicle.get(vehicle_id)
            owned = bool(
                vehicle_id in prepared
                or vehicle_id in self.execution_right_vehicle_ids
                or vehicle_id in self.crossing_commitment_vehicle_ids
                or vehicle_id in self.crossing_authorized_vehicle_ids
                or self.reservation_entry_right_until.get(vehicle_id, -math.inf)
                > simulation_time + 1.0e-9
            )
            if (
                state is None
                or state.inside_target_junction
                or simulation_time + 1.0e-9 >= contract_until.get(vehicle_id, -math.inf)
                or not owned
            ):
                prepared.discard(vehicle_id)
                plans.pop(vehicle_id, None)
                hdv_ids.pop(vehicle_id, None)
                contract_until.pop(vehicle_id, None)
                live_hdv_ids.pop(vehicle_id, None)
                validation_times.pop(vehicle_id, None)

    def _refresh_joint_conflict_speed_profile_progress(
        self,
        simulation_time: float,
        *,
        previous_states: Mapping[str, Any],
    ) -> None:
        """Track physical distance under a conflict-point speed profile."""

        for vehicle_id in tuple(self.joint_conflict_speed_profiles):
            state = self.state_by_vehicle.get(vehicle_id)
            if state is None:
                self.joint_conflict_speed_profiles.pop(vehicle_id, None)
                self.joint_conflict_profile_progress_m.pop(vehicle_id, None)
                self.joint_conflict_profile_last_observation.pop(vehicle_id, None)
                self.joint_conflict_profile_inside_vehicle_ids.discard(vehicle_id)
                self._clear_joint_conflict_profile_contract(vehicle_id)
                continue
            _, control_distance, _ = self.joint_conflict_speed_profiles[vehicle_id]
            if not state.inside_target_junction:
                if vehicle_id in self.joint_conflict_profile_inside_vehicle_ids:
                    self.joint_conflict_profile_completed_vehicle_ids.add(vehicle_id)
                    self.joint_conflict_speed_profiles.pop(vehicle_id, None)
                    self.joint_conflict_profile_progress_m.pop(vehicle_id, None)
                    self.joint_conflict_profile_last_observation.pop(vehicle_id, None)
                    self.joint_conflict_profile_inside_vehicle_ids.discard(vehicle_id)
                    self._clear_joint_conflict_profile_contract(vehicle_id)
                continue
            previous = previous_states.get(vehicle_id)
            if vehicle_id not in self.joint_conflict_profile_inside_vehicle_ids:
                self.joint_conflict_profile_inside_vehicle_ids.add(vehicle_id)
                progress = max(0.0, float(state.lane_position))
            else:
                previous_time, previous_speed = (
                    self.joint_conflict_profile_last_observation.get(
                        vehicle_id,
                        (float(simulation_time), float(state.speed)),
                    )
                )
                elapsed = max(0.0, float(simulation_time) - previous_time)
                if previous is not None and previous.inside_target_junction:
                    previous_speed = max(0.0, float(previous.speed))
                progress = self.joint_conflict_profile_progress_m.get(vehicle_id, 0.0)
                progress += (
                    0.5 * (previous_speed + max(0.0, float(state.speed))) * elapsed
                )
            self.joint_conflict_profile_progress_m[vehicle_id] = progress
            self.joint_conflict_profile_last_observation[vehicle_id] = (
                float(simulation_time),
                max(0.0, float(state.speed)),
            )
            if progress + 1.0e-9 >= control_distance:
                self.joint_conflict_profile_completed_vehicle_ids.add(vehicle_id)
                self.joint_conflict_speed_profiles.pop(vehicle_id, None)
                self.joint_conflict_profile_progress_m.pop(vehicle_id, None)
                self.joint_conflict_profile_last_observation.pop(vehicle_id, None)
                self.joint_conflict_profile_inside_vehicle_ids.discard(vehicle_id)
                self._clear_joint_conflict_profile_contract(vehicle_id)

    def _clear_joint_conflict_profile_contract(self, vehicle_id: str) -> None:
        """Release a frozen follower contract after its final conflict point."""

        getattr(
            self,
            "joint_conflict_profile_contract_plan_by_vehicle",
            {},
        ).pop(vehicle_id, None)
        getattr(
            self,
            "joint_conflict_profile_commitment_vehicle_ids",
            set(),
        ).discard(vehicle_id)

    def _joint_conflict_profile_contract_plan(
        self, vehicle_id: str
    ) -> JointCoordinationPlan | None:
        """Return the immutable ST-Graph proof owned by a committed profile."""

        committed = vehicle_id in getattr(
            self,
            "joint_conflict_profile_commitment_vehicle_ids",
            set(),
        )
        if committed:
            frozen = getattr(
                self,
                "joint_conflict_profile_contract_plan_by_vehicle",
                {},
            ).get(vehicle_id)
            if frozen is not None:
                return frozen
        return getattr(self, "current_joint_plan", None)

    def _refresh_failed_yield_preview_state(self) -> None:
        """Retain a failed negotiation only while its vehicles remain relevant."""

        self.joint_failed_yield_preview_pairs = {
            pair
            for pair in self.joint_failed_yield_preview_pairs
            if (hdv := self.state_by_vehicle.get(pair[0])) is not None
            and hdv.vehicle_type == "HDV"
            and not hdv.inside_target_junction
            and (icv := self.state_by_vehicle.get(pair[1])) is not None
            and icv.vehicle_type == "ICV"
            and not icv.inside_target_junction
        }
        self.joint_failed_yield_service_priority_vehicle_ids = {
            vehicle_id
            for vehicle_id in self.joint_failed_yield_service_priority_vehicle_ids
            if (state := self.state_by_vehicle.get(vehicle_id)) is not None
            and state.vehicle_type == "ICV"
            and not state.inside_target_junction
        }
        active_vehicle_ids = {
            state.vehicle_id
            for state in self.state_by_vehicle.values()
            if not state.inside_target_junction
        }
        self.joint_failed_yield_preview_pending_since = {
            pair: started_at
            for pair, started_at in self.joint_failed_yield_preview_pending_since.items()
            if pair[0] in active_vehicle_ids and pair[1] in active_vehicle_ids
        }

    def _record_joint_natural_stopline_arrivals(self, simulation_time: float) -> None:
        """Freeze the arrival order before roadside control changes ICV speed."""

        integration = self.rule_config.get("integration", {})
        preview_distance = max(
            float(self.rule_config["request"]["control_zone_distance"]),
            float(
                integration.get(
                    "hdv_hard_safety_preview_distance_m",
                    integration.get("hdv_priority_detection_distance", 60.0),
                )
            ),
        )
        minimum_speed = max(
            0.1,
            float(
                self.rule_config.get("metrics", {}).get("stopped_speed_threshold", 0.1)
            ),
        )
        for state in self.state_by_vehicle.values():
            if state.vehicle_id in self.joint_natural_stopline_arrival_at:
                continue
            distance = self._distance_to_stop_line_for_joint(state)
            if (
                state.inside_target_junction
                or not math.isfinite(distance)
                or distance < 0.0
                or distance > preview_distance + 1.0e-9
            ):
                continue
            speed = max(minimum_speed, float(state.speed))
            self.joint_natural_stopline_arrival_at[state.vehicle_id] = (
                float(simulation_time) + distance / speed
            )
            self.joint_natural_stopline_speed_at[state.vehicle_id] = speed

    def _refresh_joint_approaching_hdv_response_pairs(
        self, simulation_time: float
    ) -> None:
        """Latch physical responses for the current transaction's unsafe pairs."""

        # Response locks are created only while building the current ST
        # transaction, where the exact candidate and fixed HDV conflict windows
        # are both available. A generic stop-line ETA must not turn every future
        # legal-yield relation into a permanent commitment barrier.
        # SUMO's foe-response flag can disappear when an HDV enters an internal
        # connector even though the geometric crossing point is still ahead.
        # Keep the close-arrival negotiation pair alive until the ICV enters or
        # either participant leaves observation.
        active_pairs = {
            pair
            for pair in self.joint_arrival_precedence_response_required_pairs
            if (hdv := self.state_by_vehicle.get(pair[0])) is not None
            and (ego := self.state_by_vehicle.get(pair[1])) is not None
            and not ego.inside_target_junction
        }
        self.joint_arrival_precedence_response_required_pairs.intersection_update(
            active_pairs
        )
        prepare_response_pairs = getattr(
            self, "joint_approaching_hdv_prepare_response_pairs", set()
        )
        prepare_response_pairs.intersection_update(active_pairs)
        self.joint_approaching_hdv_prepare_response_pairs = prepare_response_pairs
        self.joint_approaching_hdv_response_pairs.intersection_update(active_pairs)
        self.joint_approaching_hdv_response_started_at = {
            pair: started_at
            for pair, started_at in self.joint_approaching_hdv_response_started_at.items()
            if pair in active_pairs
        }
        integration = self.rule_config.get("integration", {})
        response_deceleration = float(
            integration.get(
                "joint_approaching_hdv_yield_response_deceleration_mps2",
                self.rule_config.get("metrics", {}).get(
                    "decelerating_acceleration_threshold", -0.5
                ),
            )
        )
        immediate_response_deceleration = float(
            integration.get(
                "joint_approaching_hdv_yield_immediate_response_deceleration_mps2",
                min(-1.0, 2.0 * response_deceleration),
            )
        )
        response_duration = float(
            integration.get(
                "joint_approaching_hdv_yield_response_duration_seconds",
                self.joint_config.control_interval_seconds,
            )
        )
        if (
            not math.isfinite(response_deceleration)
            or response_deceleration > 0.0
            or not math.isfinite(immediate_response_deceleration)
            or immediate_response_deceleration > response_deceleration
            or not math.isfinite(response_duration)
            or response_duration < self.joint_config.control_interval_seconds - 1.0e-9
        ):
            raise ValueError("Approaching-HDV response bounds are invalid.")

        stopped_speed = float(
            self.rule_config.get("metrics", {}).get("stopped_speed_threshold", 0.1)
        )
        for pair in sorted(active_pairs - self.joint_approaching_hdv_response_pairs):
            hdv = self.state_by_vehicle.get(pair[0])
            ego = self.state_by_vehicle.get(pair[1])
            if hdv is None or ego is None or ego.inside_target_junction:
                self.joint_approaching_hdv_response_started_at.pop(pair, None)
                continue
            if float(hdv.speed) <= stopped_speed + 1.0e-9:
                if self._approaching_hdv_is_yielding_before_pair_conflict(
                    ego=ego,
                    other=hdv,
                    libsumo=None,
                ):
                    if pair not in self.joint_approaching_hdv_prepare_response_pairs:
                        self.joint_approaching_hdv_prepare_response_pairs.add(pair)
                        self.joint_approaching_hdv_prepare_response_pair_count = (
                            getattr(
                                self,
                                "joint_approaching_hdv_prepare_response_pair_count",
                                0,
                            )
                            + 1
                        )
                    self.joint_approaching_hdv_response_pairs.add(pair)
                    self.joint_approaching_hdv_response_pair_count += 1
                continue
            # Braking proves only that the HDV has begun the prepare phase. It
            # cannot commit the pair: the exact PET/physical gate may still be
            # closed, and treating one braking sample as a commit leaves the
            # transaction in a state where it can neither execute nor roll back.
            if float(hdv.acceleration) <= immediate_response_deceleration + 1.0e-9:
                if pair not in self.joint_approaching_hdv_prepare_response_pairs:
                    self.joint_approaching_hdv_prepare_response_pairs.add(pair)
                    self.joint_approaching_hdv_prepare_response_pair_count = (
                        getattr(
                            self,
                            "joint_approaching_hdv_prepare_response_pair_count",
                            0,
                        )
                        + 1
                    )
                self.joint_approaching_hdv_response_started_at.pop(pair, None)
                continue
            if float(hdv.acceleration) > response_deceleration + 1.0e-9:
                self.joint_approaching_hdv_response_started_at.pop(pair, None)
                continue
            started_at = self.joint_approaching_hdv_response_started_at.setdefault(
                pair, float(simulation_time)
            )
            if simulation_time + 1.0e-9 >= started_at + response_duration:
                if pair not in self.joint_approaching_hdv_prepare_response_pairs:
                    self.joint_approaching_hdv_prepare_response_pairs.add(pair)
                    self.joint_approaching_hdv_prepare_response_pair_count = (
                        getattr(
                            self,
                            "joint_approaching_hdv_prepare_response_pair_count",
                            0,
                        )
                        + 1
                    )
                self.joint_approaching_hdv_response_started_at.pop(pair, None)

    def _joint_arrival_precedence_response_pending(self, state: Any) -> bool:
        if state.inside_target_junction:
            return False
        return any(
            icv_id == state.vehicle_id
            and pair not in self.joint_approaching_hdv_response_pairs
            and self.state_by_vehicle.get(hdv_id) is not None
            for pair in self.joint_arrival_precedence_response_required_pairs
            for hdv_id, icv_id in (pair,)
        )

    def _joint_hdv_response_handshake_minimum_pet(self) -> float:
        """Return the PET below which an ICV-first plan needs HDV response.

        The safe-gap acceptance margin is deliberately conservative and is a
        useful soft planning preference. It must not, however, turn an already
        separated natural passage into a conditional HDV-yield transaction.
        This threshold is independently configurable and is clamped to the
        live safety floor. The reservation manager's larger PET is scheduling
        headroom for managed pairs, not the legal hard floor for a naturally
        separated ICV/HDV pair.
        """

        coordination = getattr(self, "rule_config", {}).get("coordination", {})
        safety_gate = getattr(self, "safety_gate", None)
        safety_floor = float(
            getattr(getattr(safety_gate, "config", None), "minimum_pet", 0.0)
        )
        configured = float(
            coordination.get(
                "joint_hdv_response_handshake_minimum_pet_seconds",
                coordination.get(
                    "safe_gap_minimum_hdv_pet_seconds",
                    coordination.get("safe_gap_minimum_pet_seconds", 0.0),
                ),
            )
        )
        required_pet = max(safety_floor, configured)
        if not math.isfinite(required_pet) or required_pet < 0.0:
            raise ValueError("HDV response-handshake PET must be non-negative.")
        return required_pet

    def _joint_hdv_tracking_minimum_pet(
        self,
        *,
        vehicle_id: str,
        physical_hdv_ids: AbstractSet[str],
    ) -> float:
        """Return the execution PET; Prepare-time evidence cannot reduce it."""

        del vehicle_id, physical_hdv_ids
        return self._joint_mixed_traffic_execution_minimum_pet()

    def _joint_fixed_occupancy_response_required(
        self,
        *,
        request: ICVRequest,
        occupancy: ReservationWindow,
        ego: Any,
        pair: tuple[str, str],
    ) -> bool:
        """Require a yield handshake when lane-level conflict PET is unresolved."""

        reservation_manager = getattr(self, "reservation_manager", None)
        if reservation_manager is None:
            return False
        hdv = self.state_by_vehicle.get(occupancy.vehicle_id)
        if (
            hdv is not None
            and pair == (str(hdv.vehicle_id), str(ego.vehicle_id))
            and self._joint_invariant_native_hdv_yield_precedence(
                ego=ego,
                hdv=hdv,
            )
        ):
            # A fixed network-priority relation is already enforced by SUMO's
            # native junction logic. Requiring a second observed-response
            # handshake here makes the ICV execute the HDV-first rollback while
            # the HDV simultaneously stops for the ICV, creating mutual wait.
            # The rolling TTC/PET gate and the braking-boundary commit check stay
            # active, so this removes only the contradictory soft handshake.
            self.joint_invariant_native_precedence_steps = (
                getattr(self, "joint_invariant_native_precedence_steps", 0) + 1
            )
            pairs = getattr(
                self,
                "joint_invariant_native_precedence_pairs",
                set(),
            )
            pairs.add(pair)
            self.joint_invariant_native_precedence_pairs = pairs
            return False
        if (
            request.vehicle_id in occupancy.nonblocking_vehicle_ids
            or not reservation_manager.movements_conflict(
                request.movement_id, occupancy.movement_id
            )
        ):
            return False
        previous_plan = getattr(self, "current_joint_plan", None)
        previous_passage = (
            previous_plan.passage_for(request.vehicle_id)
            if previous_plan is not None
            else None
        )
        speed_cap = (
            previous_passage.conflict_profile_speed_cap_mps
            if previous_passage is not None
            else None
        )
        candidate = ReservationWindow(
            vehicle_id=request.vehicle_id,
            movement_id=request.movement_id,
            entry_time=float(request.estimated_arrival_time),
            exit_time=(
                float(request.estimated_arrival_time)
                + self.joint_config.traversal_seconds
            ),
            natural_entry_time=float(request.estimated_arrival_time),
            source="joint_hdv_response_handshake_probe",
            lane_id=request.lane_id,
            predicted_entry_speed_mps=max(0.0, float(ego.speed)),
            conflict_profile_speed_cap_mps=speed_cap,
        )
        required_pet = self._joint_hdv_response_handshake_minimum_pet()
        if not reservation_manager.windows_have_safe_pet(
            candidate,
            occupancy,
            minimum_pet=required_pet,
        ):
            return True
        # Exact shared-point separation is self-executing: it does not depend
        # on the HDV changing speed. Stop-line arrival proximity must not
        # override this stronger lane-resolved evidence.
        return False

    def _joint_invariant_native_hdv_yield_precedence(
        self,
        *,
        ego: Any,
        hdv: Any,
    ) -> bool:
        """Return only topology- or statute-invariant ICV-first relations.

        Dynamic SUMO response flags and frozen arrival order deliberately do not
        qualify. Those relations can change with vehicle motion and therefore
        still require the transactional HDV-response handshake.
        """

        try:
            return bool(
                self._joint_static_approaching_hdv_yield_pair(ego=ego, hdv=hdv)
                or self._joint_opposing_left_turn_hdv_yields_to_straight_icv(
                    ego=ego,
                    hdv=hdv,
                )
                or self._joint_right_side_hdv_yields_to_icv(ego=ego, hdv=hdv)
            )
        except (AttributeError, KeyError, StopIteration, TypeError, ValueError):
            return False

    def _joint_arrival_precedence_response_required(
        self, pair: tuple[str, str]
    ) -> bool:
        # The caller has already validated the lane-resolved pair intervals
        # against the current fixed HDV occupancy. Do not replace that exact
        # result with the older whole-junction occupancy approximation: it can
        # overlap even when both vehicles clear their shared conflict point.
        # Arrival proximity remains an independent reason to require a physical
        # response because small prediction changes can reverse a close order.
        arrivals = self.joint_natural_stopline_arrival_at
        hdv_arrival = arrivals.get(pair[0])
        icv_arrival = arrivals.get(pair[1])
        if hdv_arrival is None or icv_arrival is None:
            return True
        maximum_lead = float(
            self.rule_config.get("coordination", {}).get(
                "joint_equal_priority_arrival_response_maximum_lead_seconds",
                getattr(
                    getattr(self, "hdv_rule_config", None),
                    "minimum_time_gap",
                    2.5,
                ),
            )
        )
        if not math.isfinite(maximum_lead) or maximum_lead < 0.0:
            raise ValueError("Arrival-response maximum lead must be non-negative.")
        lead = float(hdv_arrival) - float(icv_arrival)
        return lead <= maximum_lead + 1.0e-9

    def _joint_commitment_preview_validated_vehicle_ids(self) -> frozenset[str]:
        pending_response_vehicle_ids = {
            icv_id
            for hdv_id, icv_id in self.joint_arrival_precedence_response_required_pairs
            if (hdv_id, icv_id) not in self.joint_approaching_hdv_response_pairs
            and self.state_by_vehicle.get(hdv_id) is not None
        }
        # Legal precedence is not a physical gap. Do not cross the reversible
        # boundary until the native HDV has responded or left observation.
        return frozenset(
            vehicle_id
            for vehicle_id in self.joint_commitment_preview_vehicle_ids
            if (state := self.state_by_vehicle.get(vehicle_id)) is not None
            and not state.inside_target_junction
            and vehicle_id not in pending_response_vehicle_ids
        )

    def _refresh_joint_required_stop_completions(self, simulation_time: float) -> None:
        """Latch a required stop only while that stop plan remains active."""

        plans = [
            plan
            for plan in (
                self.current_joint_plan,
                *getattr(
                    self,
                    "joint_staged_hdv_follower_contract_plan_by_vehicle",
                    {},
                ).values(),
            )
            if plan is not None and plan.all_hard_constraints_satisfied
        ]
        if not plans:
            self.joint_required_stop_completed_vehicle_ids.clear()
            self.joint_required_stop_completed_at.clear()
            return
        active_required_stop_ids = {
            passage.vehicle_id
            for plan in plans
            for passage in plan.passages
            if passage.requires_stop
        }
        self.joint_required_stop_completed_vehicle_ids.intersection_update(
            active_required_stop_ids
        )
        self.joint_required_stop_completed_at = {
            vehicle_id: completed_at
            for vehicle_id, completed_at in self.joint_required_stop_completed_at.items()
            if vehicle_id in active_required_stop_ids
        }
        stopped_speed = float(
            self.rule_config.get("metrics", {}).get("stopped_speed_threshold", 0.1)
        )
        for vehicle_id in active_required_stop_ids:
            state = self.state_by_vehicle.get(vehicle_id)
            if (
                state is not None
                and not state.inside_target_junction
                and float(state.speed) <= stopped_speed + 1.0e-9
                and self._distance_to_stop_line_for_joint(state)
                <= self._joint_required_stop_completion_distance_m() + 1.0e-9
            ):
                self.joint_required_stop_completed_vehicle_ids.add(vehicle_id)
                self.joint_required_stop_completed_at.setdefault(
                    vehicle_id, simulation_time
                )

    def _joint_required_stop_completion_distance_m(self) -> float:
        """Return the numerical completion envelope outside the stop line."""

        return self.joint_required_stop_staging_buffer_m + float(
            getattr(
                self,
                "joint_required_stop_completion_tolerance_m",
                getattr(
                    getattr(self, "joint_config", None),
                    "stopped_restart_position_tolerance_m",
                    0.1,
                ),
            )
        )

    def _refresh_joint_commitment_preview_vehicle_ids(self) -> None:
        """Select no-stop ICVs nearing their irreversible braking boundary."""

        plan = self.current_joint_plan
        coordination = self.rule_config.get("coordination", {})
        lead_seconds = float(
            coordination.get("joint_commitment_preview_lead_seconds", 0.4)
        )
        if not math.isfinite(lead_seconds) or lead_seconds < 0.0:
            raise ValueError("Joint commitment preview lead must be non-negative.")
        stop_line_buffer = float(self.rule_config["safety"]["stop_line_buffer"])
        reaction_seconds = float(
            self.rule_config["timing"]["vehicle_decision_interval"]
        )
        deceleration = self.joint_config.comfortable_deceleration_mps2
        stopped_speed = float(
            self.rule_config.get("metrics", {}).get("stopped_speed_threshold", 0.1)
        )
        # A preview can itself turn a no-stop plan into a stop-required plan.
        # Keep its extended evidence active while the vehicle is still moving;
        # otherwise the next tick drops that evidence, advances the slot, and
        # creates an accelerate/brake feedback loop near the stop line.
        selected = {
            vehicle_id
            for vehicle_id in self.joint_commitment_preview_vehicle_ids
            if (
                (state := self.state_by_vehicle.get(vehicle_id)) is not None
                and state.vehicle_type == "ICV"
                and not state.inside_target_junction
                and float(state.speed) > stopped_speed + 1.0e-9
                and vehicle_id not in self.execution_right_vehicle_ids
                and vehicle_id not in self.crossing_commitment_vehicle_ids
            )
        }
        if plan is None or not plan.all_hard_constraints_satisfied:
            self.joint_commitment_preview_vehicle_ids = selected
            self.joint_commitment_preview_ever_vehicle_ids.update(selected)
            self.joint_commitment_preview_vehicle_steps += len(selected)
            return
        for vehicle_id in self.reservation_approach_vehicle_ids:
            state = self.state_by_vehicle.get(vehicle_id)
            passage = plan.passage_for(vehicle_id)
            if (
                state is None
                or state.inside_target_junction
                or state.vehicle_type != "ICV"
                or vehicle_id in self.crossing_commitment_vehicle_ids
                or passage is None
                or passage.requires_stop
                or passage.latest_no_stop_arrival_time is None
                or passage.target_stopline_time
                > passage.latest_no_stop_arrival_time + 1.0e-9
            ):
                continue
            speed = max(0.0, float(state.speed))
            if speed <= 0.1:
                continue
            boundary_distance = (
                stop_line_buffer
                + speed * (reaction_seconds + lead_seconds)
                + speed * speed / (2.0 * deceleration)
            )
            if (
                self._distance_to_stop_line_for_joint(state)
                <= boundary_distance + 1.0e-9
            ):
                selected.add(vehicle_id)
        self.joint_commitment_preview_vehicle_ids = selected
        self.joint_commitment_preview_ever_vehicle_ids.update(selected)
        self.joint_commitment_preview_vehicle_steps += len(selected)

    def _joint_raw_fixed_occupancies(
        self,
        simulation_time: float,
        *,
        libsumo: Any | None,
        requests: list[ICVRequest],
    ) -> list[ReservationWindow]:
        """Add a pair-specific extended HDV preview only before commitment."""

        fixed = self._fixed_reservation_occupancies(
            simulation_time,
            libsumo=libsumo,
            requests=requests,
            include_all_approaching_hdv=True,
        )
        preview_ids = self.joint_commitment_preview_vehicle_ids & {
            request.vehicle_id for request in requests
        }
        if not preview_ids:
            return fixed
        integration = self.rule_config.get("integration", {})
        base_distance = float(integration.get("hdv_priority_detection_distance", 60.0))
        preview_distance = float(
            integration.get("hdv_hard_safety_preview_distance_m", base_distance)
        )
        if preview_distance <= base_distance + 1.0e-9:
            return fixed
        preview_requests = [
            request for request in requests if request.vehicle_id in preview_ids
        ]
        extended = self._fixed_reservation_occupancies(
            simulation_time,
            libsumo=libsumo,
            requests=preview_requests,
            include_all_approaching_hdv=True,
            approaching_hdv_preview_distance_m=preview_distance,
        )
        existing_ids = {item.vehicle_id for item in fixed}
        nonpreview_request_ids = frozenset(
            request.vehicle_id
            for request in requests
            if request.vehicle_id not in preview_ids
        )
        added_hdv_ids: set[str] = set()
        for occupancy in extended:
            state = self.state_by_vehicle.get(occupancy.vehicle_id)
            if (
                occupancy.vehicle_id in existing_ids
                or state is None
                or state.vehicle_type != "HDV"
                or state.inside_target_junction
                or self._distance_to_stop_line_for_joint(state)
                <= base_distance + 1.0e-9
            ):
                continue
            fixed.append(
                replace(
                    occupancy,
                    nonblocking_vehicle_ids=(
                        occupancy.nonblocking_vehicle_ids | nonpreview_request_ids
                    ),
                )
            )
            existing_ids.add(occupancy.vehicle_id)
            added_hdv_ids.add(occupancy.vehicle_id)
        self.joint_commitment_preview_hdv_vehicle_steps += len(added_hdv_ids)
        self.joint_commitment_preview_hdv_vehicle_ids.update(added_hdv_ids)
        return fixed

    def _latch_joint_tracking_commitments(
        self,
        simulation_time: float,
        *,
        libsumo: Any | None = None,
        preview_validated_vehicle_ids: AbstractSet[str] = frozenset(),
    ) -> None:
        """Latch a tracked slot only while the live entry envelope is still safe."""

        current_plan = self.current_joint_plan
        staged_plans = getattr(
            self, "joint_staged_hdv_follower_contract_plan_by_vehicle", {}
        )
        if (
            current_plan is None or not current_plan.all_hard_constraints_satisfied
        ) and not staged_plans:
            return
        candidate_vehicle_ids = set(self.reservation_approach_vehicle_ids)
        precedence_hold_ids = getattr(
            self, "joint_arrival_precedence_rolling_hold_vehicle_ids", set()
        )
        if current_plan is not None and current_plan.all_hard_constraints_satisfied:
            candidate_vehicle_ids.update(
                vehicle_id
                for vehicle_id in getattr(
                    self, "joint_commitment_preview_vehicle_ids", set()
                )
                if (
                    (
                        (preview_passage := current_plan.passage_for(vehicle_id))
                        is not None
                        and preview_passage.conflict_profile_speed_cap_mps is not None
                    )
                    or vehicle_id in precedence_hold_ids
                )
            )
            candidate_vehicle_ids.update(
                passage.vehicle_id
                for passage in current_plan.passages
                if passage.requires_stop
                and passage.vehicle_id
                in getattr(self, "joint_required_stop_completed_vehicle_ids", set())
            )
        candidate_vehicle_ids.update(staged_plans)
        for vehicle_id in tuple(candidate_vehicle_ids):
            if (
                vehicle_id
                in getattr(self, "joint_commitment_preview_vehicle_ids", set())
                and vehicle_id not in preview_validated_vehicle_ids
                and vehicle_id
                not in getattr(self, "joint_required_stop_completed_vehicle_ids", set())
            ):
                continue
            state = self.state_by_vehicle.get(vehicle_id)
            plan = staged_plans.get(vehicle_id, current_plan)
            if plan is None or not plan.all_hard_constraints_satisfied:
                continue
            passage = plan.passage_for(vehicle_id)
            grant = self.grant_manager.active_grant_for(vehicle_id, simulation_time)
            staged_restart = bool(
                passage is not None
                and passage.requires_stop
                and vehicle_id
                in getattr(
                    self,
                    "joint_required_stop_completed_vehicle_ids",
                    set(),
                )
            )
            executable_no_stop = bool(
                passage is not None
                and not passage.requires_stop
                and passage.latest_no_stop_arrival_time is not None
                and passage.target_stopline_time
                <= passage.latest_no_stop_arrival_time + 1.0e-9
            )
            if (
                state is None
                or state.inside_target_junction
                or state.vehicle_type != "ICV"
                or vehicle_id in self.crossing_commitment_vehicle_ids
                or passage is None
                or not (executable_no_stop or staged_restart)
                or grant is None
                or grant.phase_id != "reservation_timeline"
                or not grant.valid_at(simulation_time)
                or grant.reserved_entry_time is None
            ):
                continue
            if self._joint_service_debt_barrier_active(vehicle_id):
                self.joint_service_debt_commitment_block_steps += 1
                self.joint_service_debt_commitment_block_vehicle_ids.add(vehicle_id)
                continue
            request_manager = getattr(self, "request_manager", None)
            request = None
            staged_transaction_enabled = bool(
                staged_restart
                and getattr(self, "v26_residual_control_enabled", False)
                and self.rule_config.get("coordination", {}).get(
                    "joint_staged_hdv_follower_transaction_enabled", True
                )
            )
            if staged_transaction_enabled:
                request = (
                    request_manager.get(vehicle_id)
                    if request_manager is not None
                    else None
                )
                if request is None:
                    request = self._request_from_state(state, simulation_time)
            staged_follower_prepared = bool(
                staged_transaction_enabled
                and vehicle_id
                in getattr(
                    self, "joint_staged_hdv_follower_prepared_vehicle_ids", set()
                )
            )
            if staged_transaction_enabled and not staged_follower_prepared:
                staged_hdv_ids = self._joint_staged_hdv_follower_prepare_hdv_ids(
                    state=state,
                    request=request,
                    simulation_time=simulation_time,
                    libsumo=libsumo,
                )
                if staged_hdv_ids:
                    self._prepare_joint_staged_hdv_follower_contract(
                        vehicle_id=vehicle_id,
                        hdv_ids=staged_hdv_ids,
                        simulation_time=simulation_time,
                    )
                    staged_follower_prepared = True
            staged_follower_launch_ready = False
            if staged_follower_prepared:
                staging_hold = required_stop_staging_hold_required(
                    passage,
                    simulation_time=simulation_time,
                    distance_to_stop_line_m=max(
                        0.0, self._distance_to_stop_line_for_joint(state)
                    ),
                    speed_mps=max(0.0, float(state.speed)),
                    acceleration_mps2=self.joint_config.maximum_acceleration_mps2,
                    release_lead_seconds=(
                        self.joint_required_stop_release_lead_seconds
                    ),
                )
                if not staging_hold and libsumo is not None:
                    staged_follower_launch_ready = (
                        self._joint_tracking_commitment_live_safety_allows(
                            state=state,
                            simulation_time=simulation_time,
                            libsumo=libsumo,
                        )
                    )
            comfortable_stop_possible = self._joint_atomic_replan_hold_possible(state)
            invariant_precedence_preview = bool(
                vehicle_id
                in getattr(self, "joint_commitment_preview_vehicle_ids", set())
                and any(
                    pair[1] == vehicle_id
                    for pair in (
                        getattr(
                            self,
                            "joint_invariant_native_precedence_pairs",
                            set(),
                        )
                        & getattr(
                            self,
                            "joint_conflict_window_prevalidated_pairs",
                            set(),
                        )
                    )
                )
            )
            if (
                comfortable_stop_possible
                and not (
                    passage.conflict_profile_speed_cap_mps is not None
                    and self._joint_conflict_profile_commitment_boundary_reached(
                        state=state,
                        passage=passage,
                        grant=grant,
                        simulation_time=simulation_time,
                    )
                )
                and not invariant_precedence_preview
                and not staged_follower_launch_ready
            ):
                continue
            if staged_follower_prepared and not staged_follower_launch_ready:
                continue
            distance = max(0.0, self._distance_to_stop_line_for_joint(state))
            speed = (
                max(
                    self.joint_config.minimum_rolling_profile_speed_mps,
                    float(passage.predicted_stopline_speed),
                )
                if passage.conflict_profile_speed_cap_mps is not None
                and passage.predicted_stopline_speed is not None
                else max(
                    self.joint_config.minimum_entry_speed_mps,
                    float(state.speed),
                )
            )
            executable_arrival = simulation_time + distance / speed
            schedule_tolerance = (
                self.joint_config.control_interval_seconds
                + self.joint_config.projection_step_seconds
            )
            if (
                passage.target_stopline_time
                > executable_arrival + schedule_tolerance + 1.0e-9
                or abs(float(grant.reserved_entry_time) - passage.target_stopline_time)
                > schedule_tolerance + 1.0e-9
            ):
                continue
            if not self._joint_tracking_commitment_live_safety_allows(
                state=state,
                simulation_time=simulation_time,
                libsumo=libsumo,
            ):
                self.joint_tracking_commitment_safety_rejection_count += 1
                self.joint_tracking_commitment_safety_rejected_vehicle_ids.add(
                    vehicle_id
                )
                if comfortable_stop_possible:
                    self._revoke_grant_for_atomic_replan(
                        grant,
                        reason=JOINT_STOPPABLE_UNSAFE_COMMITMENT_REPLAN_REASON,
                        simulation_time=simulation_time,
                    )
                    if not self._retain_stoppable_joint_replan_hold(
                        vehicle_id=vehicle_id,
                        simulation_time=simulation_time,
                    ):
                        raise RuntimeError(
                            "A live-contract rollback lost its controlled WAIT hold."
                        )
                    continue
                if self._joint_unverified_tracking_native_arbitration_allowed(
                    state=state,
                    simulation_time=simulation_time,
                    libsumo=libsumo,
                ):
                    self._adopt_joint_unverified_tracking_native_arbitration(
                        vehicle_id=vehicle_id,
                        simulation_time=simulation_time,
                    )
                continue
            if not staged_follower_launch_ready:
                if not self._joint_conditional_nonblocking_entry_pet_safe(
                    request=request,
                    simulation_time=simulation_time,
                    candidate_window=passage.as_window(
                        self.joint_config.traversal_seconds
                    ),
                    boundary="tracking_commitment",
                ):
                    continue
            # The previous tick instructed this ICV to track a verified schedule.
            # Once a comfortable stop is no longer possible, changing its order
            # would force an avoidable hard brake or a stop-line overshoot. This
            # also applies after a required staging stop has actually completed.
            self.execution_right_vehicle_ids.add(vehicle_id)
            self.crossing_commitment_vehicle_ids.add(vehicle_id)
            self.crossing_authorized_vehicle_ids.add(vehicle_id)
            self.reservation_entry_right_until.pop(vehicle_id, None)
            self.crossing_commitment_latched_count += 1
            self.joint_tracking_commitment_latched_count += 1
            self.joint_tracking_commitment_vehicle_ids.add(vehicle_id)
            if passage.conflict_profile_speed_cap_mps is not None:
                self.joint_conflict_profile_commitment_latched_count += 1
                self.joint_conflict_profile_commitment_vehicle_ids.add(vehicle_id)
                self.joint_conflict_profile_contract_plan_by_vehicle[vehicle_id] = plan
            if staged_restart:
                self.joint_staged_restart_commitment_latched_count += 1
                self.joint_staged_restart_commitment_vehicle_ids.add(vehicle_id)
            if staged_follower_launch_ready:
                self.joint_staged_hdv_follower_prepared_vehicle_ids.discard(vehicle_id)
                self.joint_staged_hdv_follower_commit_count += 1
                self.joint_staged_hdv_follower_commit_vehicle_ids.add(vehicle_id)
                events = getattr(self, "joint_staged_hdv_follower_commit_events", None)
                if events is None:
                    events = []
                    self.joint_staged_hdv_follower_commit_events = events
                events.append(
                    {
                        "simulation_time": float(simulation_time),
                        "vehicle_id": vehicle_id,
                        "reason": "launch_live_contract_satisfied",
                        "target_stopline_time": float(passage.target_stopline_time),
                        "hdv_vehicle_ids": sorted(
                            getattr(
                                self,
                                "joint_staged_hdv_follower_contract_hdv_ids_by_vehicle",
                                {},
                            ).get(vehicle_id, frozenset())
                        ),
                    }
                )

    def _joint_service_debt_predecessors(
        self,
        *,
        plan: JointCoordinationPlan,
        requests: Sequence[ICVRequest],
        simulation_time: float,
        statutory_precedence_pairs: AbstractSet[tuple[str, str]] = frozenset(),
    ) -> dict[str, frozenset[str]]:
        """Carry unresolved older service claims across rolling ST solves."""

        request_by_id = {request.vehicle_id: request for request in requests}
        passage_by_id = {passage.vehicle_id: passage for passage in plan.passages}
        physically_resolved = (
            set(getattr(self, "execution_right_vehicle_ids", set()))
            | set(getattr(self, "crossing_commitment_vehicle_ids", set()))
            | set(getattr(self, "crossing_authorized_vehicle_ids", set()))
            | set(
                getattr(self, "joint_staged_hdv_follower_prepared_vehicle_ids", set())
            )
            | {
                vehicle_id
                for vehicle_id, valid_until in getattr(
                    self, "reservation_entry_right_until", {}
                ).items()
                if valid_until > simulation_time
            }
            | {
                passage.vehicle_id
                for passage in plan.passages
                if passage.source == "joint_exact_gap_immediate_commitment"
                and passage.target_stopline_time
                <= simulation_time + self.joint_config.control_interval_seconds
            }
        )
        native_ids = set(getattr(self, "joint_native_fallback_vehicle_ids", set()))
        protected = [
            request
            for request in requests
            if request.downstream_available
            and not request.inside_conflict_zone
            and request.vehicle_id not in physically_resolved
            and request.vehicle_id not in native_ids
            and self._joint_request_has_service_debt(
                request,
                simulation_time=simulation_time,
            )
        ]
        protected.sort(
            key=lambda request: self._joint_service_debt_rank(
                request,
                simulation_time=simulation_time,
            )
        )
        barriers: dict[str, frozenset[str]] = {}
        for candidate_id, candidate_passage in passage_by_id.items():
            candidate = request_by_id.get(candidate_id)
            if (
                candidate is None
                or candidate.inside_conflict_zone
                or candidate_id in physically_resolved
                or candidate_id in native_ids
            ):
                continue
            candidate_rank = self._joint_service_debt_rank(
                candidate,
                simulation_time=simulation_time,
            )
            predecessors: set[str] = set()
            for predecessor in protected:
                predecessor_id = predecessor.vehicle_id
                if predecessor_id == candidate_id:
                    continue
                if (
                    self._joint_service_debt_rank(
                        predecessor,
                        simulation_time=simulation_time,
                    )
                    >= candidate_rank
                ):
                    continue
                # Statutory right-of-way is stronger than the fairness debt.
                if (candidate_id, predecessor_id) in statutory_precedence_pairs:
                    continue
                if not self._joint_service_debt_paths_conflict(
                    candidate=candidate,
                    candidate_passage=candidate_passage,
                    predecessor=predecessor,
                    predecessor_passage=passage_by_id.get(predecessor_id),
                ):
                    continue
                predecessors.add(predecessor_id)
            if predecessors:
                barriers[candidate_id] = frozenset(predecessors)
        return barriers

    def _joint_request_has_service_debt(
        self,
        request: ICVRequest,
        *,
        simulation_time: float,
    ) -> bool:
        return bool(
            request.vehicle_id
            in getattr(self, "joint_failed_yield_service_priority_vehicle_ids", set())
            or request.waiting_time
            >= self.joint_config.service_order_protection_age_seconds - 1.0e-9
            or (
                request.distance_to_stop_line
                <= self.joint_config.service_order_protection_distance_m + 1.0e-9
                and request.service_age_at(simulation_time) + 1.0e-9
                >= self.joint_config.service_order_protection_age_seconds
            )
        )

    @staticmethod
    def _joint_service_debt_rank(
        request: ICVRequest,
        *,
        simulation_time: float,
    ) -> tuple[float, float, float, float, str]:
        return (
            -float(request.waiting_time),
            -float(request.service_age_at(simulation_time)),
            float(request.estimated_arrival_time),
            float(request.request_time),
            request.vehicle_id,
        )

    def _joint_service_debt_paths_conflict(
        self,
        *,
        candidate: ICVRequest,
        candidate_passage: CoordinatedVehiclePassage,
        predecessor: ICVRequest,
        predecessor_passage: CoordinatedVehiclePassage | None,
    ) -> bool:
        same_lane = bool(
            candidate.lane_id
            and predecessor.lane_id
            and candidate.lane_id == predecessor.lane_id
        )
        if same_lane:
            # Physical queue order is stronger than service age.
            return bool(
                predecessor.distance_to_stop_line
                <= candidate.distance_to_stop_line + 1.0e-9
            )
        predecessor_lane = (
            predecessor_passage.lane_id
            if predecessor_passage is not None
            else predecessor.lane_id
        )
        left = ReservationWindow(
            vehicle_id=candidate.vehicle_id,
            movement_id=candidate.movement_id,
            lane_id=candidate_passage.lane_id or candidate.lane_id,
            entry_time=0.0,
            exit_time=self.joint_config.traversal_seconds,
            natural_entry_time=0.0,
            source="joint_service_debt_geometry_probe",
        )
        right = ReservationWindow(
            vehicle_id=predecessor.vehicle_id,
            movement_id=predecessor.movement_id,
            lane_id=predecessor_lane,
            entry_time=0.0,
            exit_time=self.joint_config.traversal_seconds,
            natural_entry_time=0.0,
            source="joint_service_debt_geometry_probe",
        )
        return bool(self.reservation_manager.pair_conflict_intervals(left, right))

    def _joint_service_debt_barrier_active(self, vehicle_id: str) -> bool:
        predecessors = getattr(
            self,
            "current_joint_service_debt_predecessors_by_vehicle",
            {},
        ).get(vehicle_id, ())
        if not predecessors:
            return False
        physically_resolved = (
            set(getattr(self, "execution_right_vehicle_ids", set()))
            | set(getattr(self, "crossing_commitment_vehicle_ids", set()))
            | set(getattr(self, "crossing_authorized_vehicle_ids", set()))
        )
        native_ids = set(getattr(self, "joint_native_fallback_vehicle_ids", set()))
        for predecessor_id in predecessors:
            predecessor = getattr(self, "state_by_vehicle", {}).get(predecessor_id)
            if (
                predecessor is not None
                and not predecessor.inside_target_junction
                and predecessor_id not in physically_resolved
                and predecessor_id not in native_ids
            ):
                return True
        return False

    def _joint_service_debt_rollback_hold_required(self, state: Any) -> bool:
        if not self._joint_service_debt_barrier_active(state.vehicle_id):
            return False
        distance = max(0.0, self._distance_to_stop_line_for_joint(state))
        stopped_speed = float(
            self.rule_config.get("metrics", {}).get("stopped_speed_threshold", 0.1)
        )
        if (
            float(state.speed) <= stopped_speed + 1.0e-9
            and distance <= self.joint_required_stop_staging_buffer_m + 1.0e-9
        ):
            return True
        return not _native_approach_preserves_next_tick_stop_envelope(
            state,
            self.rule_config,
            comfortable_deceleration=(self.joint_config.comfortable_deceleration_mps2),
            maximum_acceleration=self.joint_config.maximum_acceleration_mps2,
        )

    def _joint_conflict_profile_commitment_boundary_reached(
        self,
        *,
        state: Any,
        passage: CoordinatedVehiclePassage,
        grant: Any,
        simulation_time: float,
    ) -> bool:
        """Return whether one more profile command makes a soft stop impossible."""

        if (
            passage.conflict_profile_speed_cap_mps is None
            or passage.conflict_profile_control_distance_m <= 0.0
            or not passage.conflict_profile_predecessor_ids
        ):
            return False
        if isinstance(
            getattr(self, "joint_projector", None),
            V26ResidualCoordinationProjector,
        ):
            request = self._request_from_state(state, simulation_time)
            target_speed = self.joint_projector.target_speed(
                passage,
                request,
                simulation_time=simulation_time,
                current_acceleration_mps2=float(getattr(state, "acceleration", 0.0)),
                conflict_profile_committed=False,
            )
        else:
            target_speed = self._reservation_target_speed(state, grant, simulation_time)
        if target_speed is None:
            return False
        current_speed = max(0.0, float(state.speed))
        next_speed = max(0.0, float(target_speed))
        interval = self.joint_config.control_interval_seconds
        next_distance = max(
            0.0,
            self._distance_to_stop_line_for_joint(state)
            - 0.5 * (current_speed + next_speed) * interval,
        )
        stop_line_buffer = float(self.rule_config["safety"]["stop_line_buffer"])
        available_distance = (
            next_distance - stop_line_buffer
            if next_distance > stop_line_buffer
            else next_distance
        )
        required_distance = next_speed * interval + next_speed * next_speed / (
            2.0 * self.joint_config.comfortable_deceleration_mps2
        )
        return required_distance > available_distance + 1.0e-9

    def _joint_unclosed_conflict_profile_dependencies(
        self,
        *,
        plan: JointCoordinationPlan,
        committed_passages: Sequence[CoordinatedVehiclePassage],
        simulation_time: float,
    ) -> dict[str, frozenset[str]]:
        """Find irreversible profiles that depend on a provisional ICV."""

        committed_ids = {passage.vehicle_id for passage in committed_passages}
        committed_ids.update(getattr(self, "execution_right_vehicle_ids", set()))
        committed_ids.update(getattr(self, "crossing_commitment_vehicle_ids", set()))
        committed_ids.update(getattr(self, "crossing_authorized_vehicle_ids", set()))
        committed_ids.update(
            vehicle_id
            for vehicle_id, valid_until in getattr(
                self, "reservation_entry_right_until", {}
            ).items()
            if valid_until > simulation_time
        )
        committed_ids.update(
            vehicle_id
            for vehicle_id, state in getattr(self, "state_by_vehicle", {}).items()
            if getattr(state, "inside_target_junction", False)
        )

        unclosed: dict[str, frozenset[str]] = {}
        for passage in plan.passages:
            if (
                passage.vehicle_id in committed_ids
                or passage.conflict_profile_speed_cap_mps is None
                or not passage.conflict_profile_predecessor_ids
            ):
                continue
            state = getattr(self, "state_by_vehicle", {}).get(passage.vehicle_id)
            if (
                state is None
                or getattr(state, "inside_target_junction", False)
                or getattr(state, "vehicle_type", None) != "ICV"
            ):
                continue
            grant_manager = getattr(self, "grant_manager", None)
            grant = (
                grant_manager.active_grant_for(passage.vehicle_id, simulation_time)
                if grant_manager is not None
                else None
            )
            comfortable_stop_possible = _comfortable_stop_before_line_possible(
                state,
                self.rule_config,
                comfortable_deceleration=(
                    self.joint_config.comfortable_deceleration_mps2
                ),
            )
            next_command_consumes_rollback = (
                self._joint_conflict_profile_commitment_boundary_reached(
                    state=state,
                    passage=passage,
                    grant=grant,
                    simulation_time=simulation_time,
                )
            )
            if comfortable_stop_possible and not next_command_consumes_rollback:
                continue
            unresolved: set[str] = set()
            for predecessor_id in passage.conflict_profile_predecessor_ids:
                predecessor_passage = plan.passage_for(predecessor_id)
                predecessor_state = getattr(self, "state_by_vehicle", {}).get(
                    predecessor_id
                )
                controlled_predecessor = bool(
                    predecessor_passage is not None
                    or (
                        predecessor_state is not None
                        and getattr(predecessor_state, "vehicle_type", None) == "ICV"
                    )
                )
                if not controlled_predecessor:
                    continue
                if predecessor_id in committed_ids or (
                    predecessor_state is not None
                    and getattr(predecessor_state, "inside_target_junction", False)
                ):
                    continue
                unresolved.add(predecessor_id)
            if unresolved:
                unclosed[passage.vehicle_id] = frozenset(unresolved)
        return unclosed

    def _rollback_unclosed_joint_conflict_profile_dependencies(
        self,
        *,
        action: JointCoordinationAction,
        plan: JointCoordinationPlan,
        requests: Sequence[ICVRequest],
        fixed_occupancies: Sequence[ReservationWindow],
        committed_passages: Sequence[CoordinatedVehiclePassage],
        simulation_time: float,
        service_order_priority_vehicle_ids: AbstractSet[str],
        statutory_precedence_pairs: AbstractSet[tuple[str, str]],
    ) -> JointCoordinationPlan:
        """Rollback a profile before its provisional predecessor can move."""

        if not isinstance(
            getattr(self, "joint_projector", None),
            V26ResidualCoordinationProjector,
        ):
            return plan
        commitment_by_id = {
            passage.vehicle_id: passage for passage in committed_passages
        }
        commitment_by_id.update(
            {
                passage.vehicle_id: passage
                for passage in plan.passages
                if passage.source == "joint_exact_gap_immediate_commitment"
            }
        )
        effective_commitments = tuple(
            sorted(
                commitment_by_id.values(),
                key=lambda passage: (
                    passage.target_stopline_time,
                    passage.vehicle_id,
                ),
            )
        )
        forbidden: set[str] = set()
        maximum_iterations = max(1, len(requests))
        for _ in range(maximum_iterations):
            unclosed = self._joint_unclosed_conflict_profile_dependencies(
                plan=plan,
                committed_passages=effective_commitments,
                simulation_time=simulation_time,
            )
            newly_forbidden = set(unclosed) - forbidden
            if not newly_forbidden:
                break
            forbidden.update(newly_forbidden)
            for vehicle_id in sorted(newly_forbidden):
                sample = (round(float(simulation_time), 6), vehicle_id)
                samples = getattr(
                    self,
                    "_joint_conflict_profile_dependency_rollback_samples",
                    set(),
                )
                if sample not in samples:
                    samples.add(sample)
                    self._joint_conflict_profile_dependency_rollback_samples = samples
                    self.joint_conflict_profile_dependency_rollback_count = (
                        getattr(
                            self,
                            "joint_conflict_profile_dependency_rollback_count",
                            0,
                        )
                        + 1
                    )
                    getattr(
                        self,
                        "joint_conflict_profile_dependency_rollback_vehicle_ids",
                        set(),
                    ).add(vehicle_id)
                    getattr(
                        self,
                        "joint_conflict_profile_dependency_rollback_pairs",
                        set(),
                    ).update(
                        (predecessor_id, vehicle_id)
                        for predecessor_id in unclosed[vehicle_id]
                    )
            plan = self.joint_projector.project(
                action,
                requests=requests,
                fixed_occupancies=fixed_occupancies,
                committed_passages=effective_commitments,
                service_order_exempt_vehicle_ids={
                    passage.vehicle_id for passage in effective_commitments
                },
                service_order_priority_vehicle_ids=set(
                    service_order_priority_vehicle_ids
                ),
                statutory_precedence_pairs=set(statutory_precedence_pairs),
                conflict_profile_forbidden_vehicle_ids=forbidden,
            )
        return plan

    def _joint_tracking_commitment_live_safety_allows(
        self,
        *,
        state: Any,
        simulation_time: float,
        libsumo: Any | None,
    ) -> bool:
        """Keep schedule continuity subordinate to the current hard safety gate."""

        if libsumo is None:
            return False
        request = self.request_manager.get(
            state.vehicle_id
        ) or self._request_from_state(state, simulation_time)
        context = self._safety_context_for(
            state,
            libsumo=libsumo,
            simulation_time=simulation_time,
            immediate_entry_prediction=True,
        )
        safety = self._immediate_entry_safety_decision(
            request=request,
            context=context,
            simulation_time=simulation_time,
        )
        ordinary_live_gate_open = bool(
            context.exact_junction_foes_available
            and safety.allowed
            and request.downstream_available
            and context.downstream_available
            and self._robust_icv_gap_margin_satisfied(context)
            and self._native_hdv_priority_allows_controlled_entry(context)
        )
        if ordinary_live_gate_open:
            return True
        if self._joint_staged_hdv_follower_live_contract_allows(
            state=state,
            request=request,
            context=context,
            safety=safety,
            simulation_time=simulation_time,
        ):
            self.joint_staged_hdv_follower_live_contract_steps += 1
            self.joint_staged_hdv_follower_live_contract_vehicle_ids.add(
                state.vehicle_id
            )
            return True
        lane_nonconflict_contract_open = (
            self._joint_lane_resolved_nonconflict_live_contract_allows(
                state=state,
                request=request,
                context=context,
                safety=safety,
                simulation_time=simulation_time,
                require_current_plan=True,
            )
        )
        if lane_nonconflict_contract_open:
            observed_ids = self._joint_live_conflict_vehicle_ids(context)
            self.joint_lane_resolved_nonconflict_live_contract_steps += 1
            self.joint_lane_resolved_nonconflict_live_contract_vehicle_ids.add(
                state.vehicle_id
            )
            self.joint_lane_resolved_nonconflict_live_contract_pairs.update(
                (other_id, state.vehicle_id) for other_id in observed_ids
            )
            return True
        natural_clearance_contract_open = (
            self._joint_natural_clearance_live_contract_allows(
                state=state,
                request=request,
                context=context,
                safety=safety,
                simulation_time=simulation_time,
            )
        )
        if natural_clearance_contract_open:
            self.joint_natural_clearance_live_contract_steps += 1
            self.joint_natural_clearance_live_contract_vehicle_ids.add(state.vehicle_id)
            return True
        invariant_precedence_contract_open = (
            self._joint_invariant_precedence_commitment_live_contract_allows(
                state=state,
                request=request,
                context=context,
                safety=safety,
                simulation_time=simulation_time,
            )
        )
        if invariant_precedence_contract_open:
            return True
        profile_contract_open = self._joint_conflict_profile_live_contract_allows(
            state=state,
            request=request,
            context=context,
            safety=safety,
            simulation_time=simulation_time,
        )
        if profile_contract_open:
            self.joint_conflict_profile_live_contract_steps = (
                getattr(self, "joint_conflict_profile_live_contract_steps", 0) + 1
            )
            vehicle_ids = getattr(
                self, "joint_conflict_profile_live_contract_vehicle_ids", set()
            )
            vehicle_ids.add(state.vehicle_id)
            self.joint_conflict_profile_live_contract_vehicle_ids = vehicle_ids
        return profile_contract_open

    def _joint_staged_hdv_follower_required_pet(self) -> float:
        coordination = self.rule_config.get("coordination", {})
        required_pet = max(
            float(self.safety_gate.config.minimum_pet),
            float(
                coordination.get(
                    "joint_staged_hdv_follower_minimum_pet_seconds",
                    coordination.get(
                        "joint_exact_hdv_first_gap_minimum_pet_seconds",
                        self.joint_config.minimum_hdv_conflict_profile_pet_seconds,
                    ),
                )
            ),
        )
        if not math.isfinite(required_pet) or required_pet <= 0.0:
            raise ValueError("Staged HDV-follower PET must be finite and positive.")
        return required_pet

    def _joint_mixed_traffic_execution_minimum_pet(self) -> float:
        """Return the immutable HDV/ICV PET used after transaction Prepare."""

        coordination = getattr(self, "rule_config", {}).get("coordination", {})
        safety_config = getattr(getattr(self, "safety_gate", None), "config", None)
        reservation_config = getattr(
            getattr(self, "reservation_manager", None), "config", None
        )
        values = (
            float(getattr(safety_config, "minimum_pet", 0.0)),
            float(getattr(reservation_config, "minimum_pet", 0.0)),
            float(
                getattr(
                    getattr(self, "joint_config", None),
                    "minimum_hdv_conflict_profile_pet_seconds",
                    0.0,
                )
            ),
            float(
                coordination.get(
                    "safe_gap_minimum_hdv_pet_seconds",
                    coordination.get("safe_gap_minimum_pet_seconds", 0.0),
                )
            ),
        )
        required_pet = max(values)
        if not math.isfinite(required_pet) or required_pet <= 0.0:
            raise ValueError("Mixed-traffic execution PET must be finite and positive.")
        return required_pet

    def _joint_live_candidate_window(
        self,
        vehicle_id: str,
        *,
        fallback_plan: JointCoordinationPlan | None = None,
    ) -> ReservationWindow | None:
        """Resolve the current ST row, preferring measured hard occupancy."""

        occupancy = getattr(self, "current_joint_hard_occupancies_by_id", {}).get(
            vehicle_id
        )
        if occupancy is not None:
            return occupancy
        plan = fallback_plan
        if plan is None:
            plan = self._joint_conflict_profile_contract_plan(vehicle_id)
        passage = plan.passage_for(vehicle_id) if plan is not None else None
        if passage is None:
            return None
        return passage.as_window(self.joint_config.traversal_seconds)

    def _record_joint_live_occupancy_contract_rejection(
        self,
        *,
        simulation_time: float,
        vehicle_id: str,
        blocker_id: str,
        boundary: str,
        reason: str,
        ordering: str,
        required_pet: float,
        candidate_window: ReservationWindow | None,
        blocker_window: ReservationWindow | None,
        conflict_intervals: Sequence[
            tuple[tuple[float, float], tuple[float, float]]
        ] = (),
    ) -> None:
        key = (round(float(simulation_time), 6), vehicle_id, blocker_id, reason)
        keys = getattr(
            self, "_joint_live_occupancy_contract_rejection_sample_keys", set()
        )
        if key in keys:
            return
        keys.add(key)
        self._joint_live_occupancy_contract_rejection_sample_keys = keys
        self.joint_live_occupancy_contract_rejection_count = (
            getattr(self, "joint_live_occupancy_contract_rejection_count", 0) + 1
        )
        vehicle_ids = getattr(
            self, "joint_live_occupancy_contract_rejected_vehicle_ids", set()
        )
        vehicle_ids.add(vehicle_id)
        self.joint_live_occupancy_contract_rejected_vehicle_ids = vehicle_ids
        pairs = getattr(self, "joint_live_occupancy_contract_rejected_pairs", set())
        pairs.add((blocker_id, vehicle_id))
        self.joint_live_occupancy_contract_rejected_pairs = pairs
        samples = getattr(self, "joint_live_occupancy_contract_rejection_samples", [])
        if len(samples) < 200:
            samples.append(
                {
                    "simulation_time": float(simulation_time),
                    "vehicle_id": vehicle_id,
                    "blocker_id": blocker_id,
                    "boundary": boundary,
                    "reason": reason,
                    "ordering": ordering,
                    "required_pet_seconds": float(required_pet),
                    "candidate_interval": (
                        [candidate_window.entry_time, candidate_window.exit_time]
                        if candidate_window is not None
                        else None
                    ),
                    "blocker_interval": (
                        [blocker_window.entry_time, blocker_window.exit_time]
                        if blocker_window is not None
                        else None
                    ),
                    "conflict_intervals": [
                        [list(left), list(right)] for left, right in conflict_intervals
                    ],
                }
            )
        self.joint_live_occupancy_contract_rejection_samples = samples

    def _joint_live_occupancy_contract_allows(
        self,
        *,
        vehicle_id: str,
        blocker_vehicle_ids: AbstractSet[str],
        simulation_time: float,
        boundary: str,
        ordering: str,
        candidate_window: ReservationWindow | None = None,
        fallback_plan: JointCoordinationPlan | None = None,
        minimum_pet: float | None = None,
    ) -> bool:
        """Validate a Commit/Execute ST relation against current physical rows.

        ``ordering`` is candidate_before, candidate_after, or either. Labels such
        as ``nonblocking_vehicle_ids`` are deliberately ignored here: they are
        Prepare-time scheduling assumptions and never execution evidence.
        """

        if ordering not in {"candidate_before", "candidate_after", "either"}:
            raise ValueError("Unsupported live occupancy ordering.")
        reservation_manager = getattr(self, "reservation_manager", None)
        if reservation_manager is None:
            return False
        candidate = candidate_window or self._joint_live_candidate_window(
            vehicle_id,
            fallback_plan=fallback_plan,
        )
        base_pet = max(
            float(getattr(reservation_manager.config, "minimum_pet", 0.0)),
            float(
                getattr(
                    getattr(getattr(self, "safety_gate", None), "config", None),
                    "minimum_pet",
                    0.0,
                )
            ),
            float(minimum_pet or 0.0),
        )
        if candidate is None:
            blocker_id = min(blocker_vehicle_ids, default="<missing_live_candidate>")
            self._record_joint_live_occupancy_contract_rejection(
                simulation_time=simulation_time,
                vehicle_id=vehicle_id,
                blocker_id=blocker_id,
                boundary=boundary,
                reason="missing_candidate_occupancy",
                ordering=ordering,
                required_pet=base_pet,
                candidate_window=None,
                blocker_window=None,
            )
            return False

        occupancies = getattr(self, "current_joint_hard_occupancies_by_id", {})
        for blocker_id in sorted(set(blocker_vehicle_ids) - {vehicle_id}):
            blocker = occupancies.get(blocker_id)
            other = getattr(self, "state_by_vehicle", {}).get(blocker_id)
            required_pet = base_pet
            if getattr(other, "vehicle_type", None) == "HDV":
                required_pet = max(
                    required_pet,
                    self._joint_mixed_traffic_execution_minimum_pet(),
                )
            if blocker is None:
                self._record_joint_live_occupancy_contract_rejection(
                    simulation_time=simulation_time,
                    vehicle_id=vehicle_id,
                    blocker_id=blocker_id,
                    boundary=boundary,
                    reason="missing_blocker_occupancy",
                    ordering=ordering,
                    required_pet=required_pet,
                    candidate_window=candidate,
                    blocker_window=None,
                )
                return False
            same_lane = bool(
                candidate.lane_id
                and blocker.lane_id
                and candidate.lane_id == blocker.lane_id
            )
            movements_conflict = reservation_manager.movements_conflict(
                candidate.movement_id,
                blocker.movement_id,
            )
            conflict_intervals = reservation_manager.pair_conflict_intervals(
                candidate,
                blocker,
            )
            reason = ""
            if blocker.blocks_until_vehicle_clears and (
                same_lane or movements_conflict
            ):
                reason = "blocker_must_clear"
            elif same_lane and abs(
                candidate.entry_time - blocker.entry_time
            ) + 1.0e-9 < (reservation_manager.config.same_lane_headway_seconds):
                reason = "same_lane_headway"
            elif movements_conflict and conflict_intervals:
                symmetric_safe = reservation_manager.windows_have_safe_pet(
                    candidate,
                    blocker,
                    minimum_pet=required_pet,
                )
                ordered_safe = bool(
                    ordering == "either"
                    or (
                        ordering == "candidate_before"
                        and all(
                            blocker_interval[0] + 1.0e-9
                            >= candidate_interval[1] + required_pet
                            for candidate_interval, blocker_interval in conflict_intervals
                        )
                    )
                    or (
                        ordering == "candidate_after"
                        and all(
                            candidate_interval[0] + 1.0e-9
                            >= blocker_interval[1] + required_pet
                            for candidate_interval, blocker_interval in conflict_intervals
                        )
                    )
                )
                if not symmetric_safe:
                    reason = "insufficient_live_pet"
                elif not ordered_safe:
                    reason = "live_order_inversion"
            if reason:
                self._record_joint_live_occupancy_contract_rejection(
                    simulation_time=simulation_time,
                    vehicle_id=vehicle_id,
                    blocker_id=blocker_id,
                    boundary=boundary,
                    reason=reason,
                    ordering=ordering,
                    required_pet=required_pet,
                    candidate_window=candidate,
                    blocker_window=blocker,
                    conflict_intervals=conflict_intervals,
                )
                return False
        return True

    def _joint_observed_hdv_ids(self, context: Any) -> frozenset[str]:
        observed_ids = self._joint_live_conflict_vehicle_ids(context)
        if any(
            (state := self.state_by_vehicle.get(vehicle_id)) is None
            or state.vehicle_type != "HDV"
            for vehicle_id in observed_ids
        ):
            return frozenset()
        return frozenset(observed_ids)

    def _joint_staged_hdv_follower_prepare_hdv_ids(
        self,
        *,
        state: Any,
        request: ICVRequest,
        simulation_time: float,
        libsumo: Any | None,
        plan: JointCoordinationPlan | None = None,
    ) -> frozenset[str]:
        """Prepare an immutable HDV-first slot without authorizing motion yet."""

        coordination = self.rule_config.get("coordination", {})
        if (
            libsumo is None
            or not getattr(self, "v26_residual_control_enabled", False)
            or not bool(
                coordination.get("joint_staged_hdv_follower_transaction_enabled", True)
            )
            or state.vehicle_id
            not in getattr(self, "joint_required_stop_completed_vehicle_ids", set())
        ):
            return frozenset()
        completed_at = getattr(self, "joint_required_stop_completed_at", {}).get(
            state.vehicle_id
        )
        if (
            completed_at is None
            or simulation_time + 1.0e-9
            < completed_at + self.joint_config.control_interval_seconds
        ):
            return frozenset()
        plan = self.current_joint_plan if plan is None else plan
        passage = plan.passage_for(state.vehicle_id) if plan is not None else None
        if passage is None or not passage.requires_stop:
            return frozenset()
        if required_stop_staging_hold_required(
            passage,
            simulation_time=simulation_time,
            distance_to_stop_line_m=max(
                0.0, self._distance_to_stop_line_for_joint(state)
            ),
            speed_mps=max(0.0, float(state.speed)),
            acceleration_mps2=self.joint_config.maximum_acceleration_mps2,
            release_lead_seconds=float(
                getattr(self, "joint_required_stop_release_lead_seconds", 0.4)
            ),
            lookahead_seconds=self.joint_config.control_interval_seconds,
        ):
            # Prepare freezes the ICV row and observed native-HDV set exactly one
            # control tick before the physical launch boundary. Earlier freezing
            # turns ordinary HDV prediction drift into rollback/reissue cycles;
            # waiting until the launch tick lets a receding EFSS target move by
            # the same tick forever. Commit/Execute still use zero lookahead.
            return frozenset()
        grant_manager = getattr(self, "grant_manager", None)
        grant = (
            grant_manager.active_grant_for(state.vehicle_id, simulation_time)
            if grant_manager is not None
            else None
        )
        if (
            grant is None
            or grant.reserved_entry_time is None
            or abs(
                float(grant.reserved_entry_time) - float(passage.target_stopline_time)
            )
            > self.joint_config.projection_step_seconds + 1.0e-9
        ):
            # The rolling plan is synchronized into the active Grant later in
            # this decision tick.  Prepare only on the following tick, once both
            # records name the same immutable ST row.
            return frozenset()
        context = self._safety_context_for(
            state,
            libsumo=libsumo,
            simulation_time=simulation_time,
            immediate_entry_prediction=True,
        )
        safety = self._immediate_entry_safety_decision(
            request=request,
            context=context,
            simulation_time=simulation_time,
        )
        allowed_coarse_checks = {
            "conflict_zone_occupied",
            "hdv_rule_conflict",
            "physical_hdv_conflict",
            "hdv_precedence",
            "ttc",
            "pet",
        }
        failed_checks = set(getattr(safety, "failed_checks", ()))
        observed_hdv_ids = self._joint_observed_hdv_ids(context)
        precedence_ids = set(getattr(context, "hdv_precedence_vehicle_ids", ()))
        occupancies = getattr(self, "current_joint_hard_occupancies_by_id", {})
        ttc = getattr(context, "ttc", None)
        if (
            failed_checks - allowed_coarse_checks
            or not getattr(context, "exact_junction_foes_available", False)
            or getattr(context, "native_priority_open", None) is not True
            or not request.downstream_available
            or not getattr(context, "downstream_available", False)
            or getattr(context, "physical_icv_conflict_vehicle_ids", ())
            or not observed_hdv_ids
            or not precedence_ids
            or not precedence_ids <= set(observed_hdv_ids)
            or precedence_ids & set(getattr(self, "emergency_vehicle_ids", set()))
            or self._longitudinal_leader_info(state)[0] is not None
            or (
                ttc is not None
                and float(ttc) + 1.0e-9 < self.safety_gate.config.minimum_ttc
            )
            or any(
                (occupancy := occupancies.get(hdv_id)) is None
                or occupancy.source != "sumo_native_hdv"
                for hdv_id in observed_hdv_ids
            )
        ):
            return frozenset()
        if not staged_hdv_follower_schedule_contract_satisfied(
            plan,
            vehicle_id=state.vehicle_id,
            observed_hdv_ids=observed_hdv_ids,
            hard_occupancy_vehicle_ids=set(occupancies),
            minimum_pet_seconds=self._joint_staged_hdv_follower_required_pet(),
        ):
            return frozenset()
        return observed_hdv_ids

    def _joint_preprojection_staged_follower_requests(
        self,
        requests: Sequence[ICVRequest],
        *,
        simulation_time: float,
    ) -> tuple[ICVRequest, ...]:
        """Recover stopped active grants omitted from the rolling Actor input.

        A controlled replan hold may intentionally remove a stopped ICV from the
        current request set while its previously issued slot is still valid. The
        slot must be prepared before the next Actor projection can replace it.
        """

        active_request_ids = {request.vehicle_id for request in requests}
        completed_ids = set(
            getattr(self, "joint_required_stop_completed_vehicle_ids", set())
        )
        if not completed_ids:
            return ()
        prepared_ids = set(
            getattr(self, "joint_staged_hdv_follower_prepared_vehicle_ids", set())
        )
        physically_committed_ids = (
            set(getattr(self, "execution_right_vehicle_ids", set()))
            | set(getattr(self, "crossing_commitment_vehicle_ids", set()))
            | set(getattr(self, "crossing_authorized_vehicle_ids", set()))
            | set(getattr(self, "sumo_native_arbitration_vehicle_ids", set()))
            | {
                vehicle_id
                for vehicle_id, valid_until in getattr(
                    self, "reservation_entry_right_until", {}
                ).items()
                if valid_until > simulation_time
            }
        )
        stopped_speed = float(
            self.rule_config.get("metrics", {}).get("stopped_speed_threshold", 0.1)
        )
        candidates: list[ICVRequest] = []
        request_manager = getattr(self, "request_manager", None)
        grant_manager = getattr(self, "grant_manager", None)
        if request_manager is None or grant_manager is None:
            return ()
        for vehicle_id in sorted(
            completed_ids - active_request_ids - prepared_ids - physically_committed_ids
        ):
            state = getattr(self, "state_by_vehicle", {}).get(vehicle_id)
            grant = grant_manager.active_grant_for(vehicle_id, simulation_time)
            if (
                state is None
                or state.vehicle_type != "ICV"
                or state.inside_target_junction
                or float(state.speed) > stopped_speed + 1.0e-9
                or self._distance_to_stop_line_for_joint(state)
                > self._joint_required_stop_completion_distance_m() + 1.0e-9
                or vehicle_id
                in getattr(self, "joint_native_fallback_vehicle_ids", set())
                or grant is None
                or grant.phase_id != "reservation_timeline"
                or grant.reserved_entry_time is None
                or grant.reserved_exit_time is None
                or simulation_time
                > float(grant.reserved_entry_time)
                + self.reservation_manager.config.missed_slot_tolerance_seconds
                + 1.0e-9
            ):
                continue
            request = request_manager.get(vehicle_id)
            if request is None:
                request = self._request_from_state(state, simulation_time)
            if request.inside_conflict_zone or request.movement_id != grant.movement_id:
                continue
            candidates.append(request)
        return tuple(candidates)

    def _joint_staged_follower_plan_from_active_grant(
        self,
        *,
        request: ICVRequest,
        simulation_time: float,
        fixed_occupancies: Sequence[ReservationWindow],
    ) -> JointCoordinationPlan | None:
        """Rebuild the exact immutable ST row for a still-valid stopped grant."""

        grant = self.grant_manager.active_grant_for(request.vehicle_id, simulation_time)
        if (
            grant is None
            or grant.reserved_entry_time is None
            or grant.reserved_exit_time is None
            or request.movement_id != grant.movement_id
        ):
            return None
        entry_time = float(grant.reserved_entry_time)
        if (
            not math.isfinite(entry_time)
            or simulation_time
            > entry_time
            + self.reservation_manager.config.missed_slot_tolerance_seconds
            + 1.0e-9
        ):
            return None
        previous = (
            self.current_joint_plan.passage_for(request.vehicle_id)
            if self.current_joint_plan is not None
            else None
        )
        if (
            previous is not None
            and abs(float(previous.target_stopline_time) - entry_time)
            > self.joint_config.projection_step_seconds + 1.0e-9
        ):
            # Prepare freezes one immutable ST row.  A grant which has not yet
            # been synchronized to the rolling plan is still provisional and
            # must remain under the normal atomic replan path for this tick.
            return None
        predicted_speed = getattr(grant, "predicted_entry_speed_mps", None)
        target_speed = (
            float(previous.target_crossing_speed)
            if previous is not None
            else float(
                predicted_speed if predicted_speed is not None else request.speed
            )
        )
        target_speed = min(
            self.joint_config.maximum_entry_speed_mps,
            max(self.joint_config.minimum_entry_speed_mps, target_speed),
        )
        natural_entry = max(
            simulation_time,
            min(entry_time, float(request.estimated_arrival_time)),
        )
        speed_cap = getattr(grant, "conflict_profile_speed_cap_mps", None)
        passage = CoordinatedVehiclePassage(
            vehicle_id=request.vehicle_id,
            movement_id=request.movement_id,
            lane_id=request.lane_id or grant.reserved_lane_id or "",
            target_stopline_time=entry_time,
            target_crossing_speed=target_speed,
            earliest_arrival_time=natural_entry,
            latest_no_stop_arrival_time=None,
            requires_stop=True,
            priority=float(previous.priority) if previous is not None else 1.0,
            projection_delay_seconds=max(0.0, entry_time - natural_entry),
            source="joint_staged_follower_preprojection_prepare",
            predicted_stopline_speed=predicted_speed,
            predicted_stopline_delay_seconds=float(
                getattr(grant, "predicted_entry_delay_seconds", 0.0)
            ),
            conflict_profile_speed_cap_mps=speed_cap,
            conflict_profile_control_distance_m=(
                float(getattr(grant, "conflict_profile_control_distance_m", 0.0))
                if speed_cap is not None
                else 0.0
            ),
            conflict_profile_predecessor_ids=(
                tuple(getattr(grant, "conflict_profile_predecessor_ids", ()))
                if speed_cap is not None
                else ()
            ),
            conflict_profile_minimum_pet_seconds=(
                getattr(grant, "conflict_profile_minimum_pet_seconds", None)
                if speed_cap is not None
                else None
            ),
            scheduled_arrival_delay_seconds=max(0.0, entry_time - natural_entry),
        )
        candidate = passage.as_window(self.joint_config.traversal_seconds)
        schedule: list[PairwiseConflictSchedule] = []
        for blocker in fixed_occupancies:
            if blocker.vehicle_id == request.vehicle_id:
                continue
            same_lane = bool(
                candidate.lane_id
                and blocker.lane_id
                and candidate.lane_id == blocker.lane_id
            )
            movements_conflict = self.reservation_manager.movements_conflict(
                candidate.movement_id, blocker.movement_id
            )
            if blocker.blocks_until_vehicle_clears and (
                same_lane or movements_conflict
            ):
                return None
            if same_lane and abs(candidate.entry_time - blocker.entry_time) + 1.0e-9 < (
                self.reservation_manager.config.same_lane_headway_seconds
            ):
                return None
            blocker_state = getattr(self, "state_by_vehicle", {}).get(
                blocker.vehicle_id
            )
            required_pet = (
                self._joint_staged_hdv_follower_required_pet()
                if blocker_state is not None and blocker_state.vehicle_type == "HDV"
                else None
            )
            if (
                movements_conflict
                and not self.reservation_manager.windows_have_safe_pet(
                    candidate,
                    blocker,
                    minimum_pet=required_pet,
                )
            ):
                return None
            for (
                candidate_interval,
                blocker_interval,
            ) in self.reservation_manager.pair_conflict_intervals(candidate, blocker):
                schedule.append(
                    PairwiseConflictSchedule(
                        first_vehicle_id=blocker.vehicle_id,
                        second_vehicle_id=request.vehicle_id,
                        first_interval=blocker_interval,
                        second_interval=candidate_interval,
                        pet_seconds=max(
                            0.0,
                            max(blocker_interval[0], candidate_interval[0])
                            - min(blocker_interval[1], candidate_interval[1]),
                        ),
                    )
                )
        return JointCoordinationPlan(
            simulation_time=float(simulation_time),
            passages=(passage,),
            rejected_vehicle_ids=(),
            conflict_schedule=tuple(schedule),
            all_hard_constraints_satisfied=True,
            no_stop_vehicle_count=0,
            source="joint_staged_follower_preprojection_prepare",
        )

    def _prepare_joint_staged_followers_before_projection(
        self,
        *,
        candidate_requests: Sequence[ICVRequest],
        fixed_occupancies: Sequence[ReservationWindow],
        simulation_time: float,
        libsumo: Any | None,
    ) -> bool:
        """Atomically freeze omitted active slots before Actor/EFSS projection."""

        if libsumo is None:
            return False
        prepared_any = False
        working_fixed = list(fixed_occupancies)
        for request in candidate_requests:
            state = getattr(self, "state_by_vehicle", {}).get(request.vehicle_id)
            if state is None:
                continue
            plan = self._joint_staged_follower_plan_from_active_grant(
                request=request,
                simulation_time=simulation_time,
                fixed_occupancies=working_fixed,
            )
            if plan is None:
                continue
            hdv_ids = self._joint_staged_hdv_follower_prepare_hdv_ids(
                state=state,
                request=request,
                simulation_time=simulation_time,
                libsumo=libsumo,
                plan=plan,
            )
            if not hdv_ids:
                continue
            self._prepare_joint_staged_hdv_follower_contract(
                vehicle_id=request.vehicle_id,
                hdv_ids=hdv_ids,
                simulation_time=simulation_time,
                plan=plan,
                reason="preprojection_active_grant_omitted_from_actor",
            )
            passage = plan.passage_for(request.vehicle_id)
            if passage is None:
                raise RuntimeError("Prepared staged plan lost its only passage.")
            working_fixed.append(passage.as_window(self.joint_config.traversal_seconds))
            self._publish_joint_hard_occupancies(working_fixed)
            prepared_any = True
        return prepared_any

    def _revalidate_prepared_joint_staged_followers(
        self,
        *,
        fixed_occupancies: Sequence[ReservationWindow],
        simulation_time: float,
        libsumo: Any | None,
    ) -> bool:
        """Rollback a changed Prepare transaction while stopping is still safe."""

        if libsumo is None:
            return False
        changed = False
        prepared_ids = tuple(
            sorted(
                getattr(self, "joint_staged_hdv_follower_prepared_vehicle_ids", set())
            )
        )
        for vehicle_id in prepared_ids:
            state = getattr(self, "state_by_vehicle", {}).get(vehicle_id)
            if state is None or state.inside_target_junction:
                continue
            request = self.request_manager.get(vehicle_id)
            if request is None:
                request = self._request_from_state(state, simulation_time)
            context = self._safety_context_for(
                state,
                libsumo=libsumo,
                simulation_time=simulation_time,
                immediate_entry_prediction=True,
            )
            safety = self._immediate_entry_safety_decision(
                request=request,
                context=context,
                simulation_time=simulation_time,
            )
            if self._joint_staged_hdv_follower_live_contract_allows(
                state=state,
                request=request,
                context=context,
                safety=safety,
                simulation_time=simulation_time,
                fixed_blockers=fixed_occupancies,
            ):
                continue
            self._rollback_joint_staged_hdv_follower_contract(
                vehicle_id=vehicle_id,
                simulation_time=simulation_time,
                reason="preprojection_live_contract_failed",
            )
            if vehicle_id not in getattr(
                self, "joint_staged_hdv_follower_prepared_vehicle_ids", set()
            ):
                changed = True
        return changed

    def _prepare_joint_staged_hdv_follower_contract(
        self,
        *,
        vehicle_id: str,
        hdv_ids: AbstractSet[str],
        simulation_time: float,
        plan: JointCoordinationPlan | None = None,
        reason: str = "rolling_plan",
    ) -> None:
        plan = self.current_joint_plan if plan is None else plan
        passage = plan.passage_for(vehicle_id) if plan is not None else None
        if plan is None or passage is None:
            raise RuntimeError("Staged follower transaction lost its prepared plan.")
        first_prepare = (
            vehicle_id not in self.joint_staged_hdv_follower_prepared_vehicle_ids
        )
        self.joint_staged_hdv_follower_prepared_vehicle_ids.add(vehicle_id)
        self.joint_staged_hdv_follower_contract_plan_by_vehicle[vehicle_id] = plan
        self.joint_staged_hdv_follower_contract_hdv_ids_by_vehicle[vehicle_id] = (
            frozenset(hdv_ids)
        )
        grace = float(self.reservation_manager.config.validity_grace_seconds)
        self.joint_staged_hdv_follower_contract_until_by_vehicle[vehicle_id] = max(
            simulation_time + self.joint_config.control_interval_seconds,
            passage.target_stopline_time + self.joint_config.traversal_seconds + grace,
        )
        if first_prepare:
            self.joint_staged_hdv_follower_prepare_count += 1
            self.joint_staged_hdv_follower_prepare_vehicle_ids.add(vehicle_id)
            events = getattr(self, "joint_staged_hdv_follower_prepare_events", None)
            if events is None:
                events = []
                self.joint_staged_hdv_follower_prepare_events = events
            events.append(
                {
                    "simulation_time": float(simulation_time),
                    "vehicle_id": vehicle_id,
                    "reason": str(reason),
                    "target_stopline_time": float(passage.target_stopline_time),
                    "hdv_vehicle_ids": sorted(str(value) for value in hdv_ids),
                    "plan_source": str(plan.source),
                }
            )

    def _rollback_joint_staged_hdv_follower_contract(
        self,
        *,
        vehicle_id: str,
        simulation_time: float,
        reason: str,
    ) -> bool:
        """Rollback the whole prepared transaction to a controlled stop."""

        plan = getattr(
            self, "joint_staged_hdv_follower_contract_plan_by_vehicle", {}
        ).get(vehicle_id)
        passage = plan.passage_for(vehicle_id) if plan is not None else None
        hdv_ids = getattr(
            self, "joint_staged_hdv_follower_contract_hdv_ids_by_vehicle", {}
        ).get(vehicle_id, frozenset())
        committed = bool(
            vehicle_id in getattr(self, "execution_right_vehicle_ids", set())
            or vehicle_id in getattr(self, "crossing_commitment_vehicle_ids", set())
            or vehicle_id in getattr(self, "crossing_authorized_vehicle_ids", set())
            or getattr(self, "reservation_entry_right_until", {}).get(
                vehicle_id, -math.inf
            )
            > simulation_time + 1.0e-9
        )
        state = getattr(self, "state_by_vehicle", {}).get(vehicle_id)
        if committed and not self._joint_atomic_replan_hold_possible(state):
            return False
        self.joint_staged_hdv_follower_prepared_vehicle_ids.discard(vehicle_id)
        self.joint_staged_hdv_follower_contract_plan_by_vehicle.pop(vehicle_id, None)
        self.joint_staged_hdv_follower_contract_hdv_ids_by_vehicle.pop(vehicle_id, None)
        self.joint_staged_hdv_follower_contract_until_by_vehicle.pop(vehicle_id, None)
        getattr(self, "joint_staged_hdv_follower_live_hdv_ids_by_vehicle", {}).pop(
            vehicle_id, None
        )
        getattr(
            self,
            "joint_staged_hdv_follower_live_validation_time_by_vehicle",
            {},
        ).pop(vehicle_id, None)
        grant = self.grant_manager.active_grant_for(vehicle_id, simulation_time)
        if grant is not None:
            self._revoke_grant_for_atomic_replan(
                grant,
                reason=f"joint_staged_hdv_follower_rollback:{reason}",
                simulation_time=simulation_time,
            )
        getattr(self, "execution_right_vehicle_ids", set()).discard(vehicle_id)
        getattr(self, "crossing_commitment_vehicle_ids", set()).discard(vehicle_id)
        getattr(self, "crossing_authorized_vehicle_ids", set()).discard(vehicle_id)
        getattr(self, "reservation_entry_right_until", {}).pop(vehicle_id, None)
        retained = self._retain_stoppable_joint_replan_hold(
            vehicle_id=vehicle_id,
            simulation_time=simulation_time,
        )
        self.joint_staged_hdv_follower_rollback_count += 1
        self.joint_staged_hdv_follower_rollback_vehicle_ids.add(vehicle_id)
        events = getattr(self, "joint_staged_hdv_follower_rollback_events", None)
        if events is None:
            events = []
            self.joint_staged_hdv_follower_rollback_events = events
        events.append(
            {
                "simulation_time": float(simulation_time),
                "vehicle_id": vehicle_id,
                "reason": str(reason),
                "target_stopline_time": (
                    float(passage.target_stopline_time) if passage is not None else None
                ),
                "hdv_vehicle_ids": sorted(str(value) for value in hdv_ids),
                "controlled_wait_retained": bool(retained),
            }
        )
        return retained

    def _joint_staged_hdv_follower_live_contract_allows(
        self,
        *,
        state: Any,
        request: ICVRequest,
        context: Any,
        safety: Any,
        simulation_time: float,
        fixed_blockers: Sequence[ReservationWindow] = (),
    ) -> bool:
        """Revalidate a prepared slot against current physical hard occupancies."""

        plan = getattr(
            self, "joint_staged_hdv_follower_contract_plan_by_vehicle", {}
        ).get(state.vehicle_id)
        passage = plan.passage_for(state.vehicle_id) if plan is not None else None
        if plan is None or passage is None:
            return False
        allowed_coarse_checks = {
            "conflict_zone_occupied",
            "hdv_rule_conflict",
            "physical_hdv_conflict",
            "hdv_precedence",
            "ttc",
            "pet",
        }
        failed_checks = set(getattr(safety, "failed_checks", ()))
        observed_hdv_ids = self._joint_observed_hdv_ids(context)
        observed_ids = self._joint_live_conflict_vehicle_ids(context)
        ttc = getattr(context, "ttc", None)
        if (
            failed_checks - allowed_coarse_checks
            or not getattr(context, "exact_junction_foes_available", False)
            or not request.downstream_available
            or not getattr(context, "downstream_available", False)
            or getattr(context, "physical_icv_conflict_vehicle_ids", ())
            or observed_ids != set(observed_hdv_ids)
            or self._longitudinal_leader_info(state)[0] is not None
            or (
                ttc is not None
                and float(ttc) + 1.0e-9 < self.safety_gate.config.minimum_ttc
            )
            or simulation_time
            > passage.target_stopline_time
            + self.reservation_manager.config.missed_slot_tolerance_seconds
            + 1.0e-9
        ):
            return False
        occupancies = getattr(self, "current_joint_hard_occupancies_by_id", {})
        blockers_by_id = {
            blocker.vehicle_id: blocker
            for blocker in fixed_blockers
            if blocker.vehicle_id != state.vehicle_id
        }
        for hdv_id in observed_hdv_ids:
            occupancy = occupancies.get(hdv_id)
            if occupancy is None:
                return False
            blockers_by_id.setdefault(hdv_id, occupancy)
        candidate = passage.as_window(self.joint_config.traversal_seconds)
        physical_nonblocking_pairs = (
            set(getattr(self, "joint_lane_resolved_nonconflict_pairs", set()))
            | set(getattr(self, "joint_cleared_internal_pair_nonblocking_pairs", set()))
            | set(getattr(self, "joint_longitudinal_follower_nonblocking_pairs", set()))
        )
        required_pet = self._joint_staged_hdv_follower_required_pet()
        for hdv_id, blocker in blockers_by_id.items():
            hdv = self.state_by_vehicle.get(hdv_id)
            pair = (hdv_id, state.vehicle_id)
            if (
                hdv is None
                or hdv.vehicle_type != "HDV"
                or hdv_id in getattr(self, "emergency_vehicle_ids", set())
            ):
                return False
            if (
                pair in physical_nonblocking_pairs
                or pair[::-1] in physical_nonblocking_pairs
            ):
                continue
            same_lane = bool(
                candidate.lane_id
                and blocker.lane_id
                and candidate.lane_id == blocker.lane_id
            )
            if blocker.blocks_until_vehicle_clears:
                return False
            if same_lane and abs(candidate.entry_time - blocker.entry_time) + 1.0e-9 < (
                self.reservation_manager.config.same_lane_headway_seconds
            ):
                return False
            if not self.reservation_manager.windows_have_safe_pet(
                candidate,
                blocker,
                minimum_pet=required_pet,
            ):
                return False
        live_hdv_ids = getattr(
            self, "joint_staged_hdv_follower_live_hdv_ids_by_vehicle", None
        )
        if live_hdv_ids is None:
            live_hdv_ids = {}
            self.joint_staged_hdv_follower_live_hdv_ids_by_vehicle = live_hdv_ids
        validation_times = getattr(
            self,
            "joint_staged_hdv_follower_live_validation_time_by_vehicle",
            None,
        )
        if validation_times is None:
            validation_times = {}
            self.joint_staged_hdv_follower_live_validation_time_by_vehicle = (
                validation_times
            )
        live_hdv_ids[state.vehicle_id] = frozenset(observed_hdv_ids)
        validation_times[state.vehicle_id] = float(simulation_time)
        return True

    @staticmethod
    def _joint_live_conflict_vehicle_ids(context: Any) -> set[str]:
        return {
            str(vehicle_id)
            for field in (
                "conflicting_vehicle_ids",
                "hdv_conflict_vehicle_ids",
                "physical_hdv_conflict_vehicle_ids",
                "hdv_precedence_vehicle_ids",
                "physical_icv_conflict_vehicle_ids",
            )
            for vehicle_id in getattr(context, field, ())
        }

    def _joint_lane_resolved_nonconflict_live_contract_allows(
        self,
        *,
        state: Any,
        request: ICVRequest,
        context: Any,
        safety: Any,
        simulation_time: float,
        require_current_plan: bool,
    ) -> bool:
        """Let exact disjoint lane geometry dominate a coarse junction PET.

        SUMO's junction-foe row and the generic TTC/PET approximation operate on
        whole movements. They may report an overlap even when the two concrete
        connection lanes have no shared crossing or merge point. The ST planner
        already records those exact pairs as physically nonblocking. Preserve a
        committed no-stop trajectory only while every observed conflict is one of
        those same pairs and all non-spatial hard checks remain valid.
        """

        allowed_coarse_spatial_checks = {
            "conflict_zone_occupied",
            "hdv_rule_conflict",
            "physical_hdv_conflict",
            "hdv_precedence",
            "physical_icv_conflict",
            "ttc",
            "pet",
        }
        failed_checks = set(getattr(safety, "failed_checks", ()))
        observed_ids = self._joint_live_conflict_vehicle_ids(context)
        recorded_pairs = getattr(
            self,
            "joint_lane_resolved_nonconflict_pairs",
            set(),
        )
        if (
            failed_checks - allowed_coarse_spatial_checks
            or not getattr(context, "exact_junction_foes_available", False)
            or not request.downstream_available
            or not getattr(context, "downstream_available", False)
            or not observed_ids
            or self._longitudinal_leader_info(state)[0] is not None
        ):
            return False
        for other_id in observed_ids:
            other = self.state_by_vehicle.get(other_id)
            pair = (other_id, state.vehicle_id)
            if (
                other is None
                or (pair not in recorded_pairs and pair[::-1] not in recorded_pairs)
                or not self._joint_lane_resolved_pair_is_nonconflicting(
                    left=state,
                    right=other,
                )
            ):
                return False
        if not require_current_plan:
            return True
        plan = getattr(self, "current_joint_plan", None)
        passage = plan.passage_for(state.vehicle_id) if plan is not None else None
        return bool(
            plan is not None
            and plan.all_hard_constraints_satisfied
            and passage is not None
            and not passage.requires_stop
            and passage.latest_no_stop_arrival_time is not None
            and passage.target_stopline_time
            <= passage.latest_no_stop_arrival_time + 1.0e-9
            and passage.target_stopline_time
            >= simulation_time - self.joint_config.control_interval_seconds - 1.0e-9
        )

    def _joint_invariant_precedence_commitment_live_contract_allows(
        self,
        *,
        state: Any,
        request: ICVRequest,
        context: Any,
        safety: Any,
        simulation_time: float,
    ) -> bool:
        """Commit a topology-proved ICV-first order before rollback is consumed."""

        failed_checks = set(getattr(safety, "failed_checks", ()))
        allowed_yield_prediction_checks = {
            "conflict_zone_occupied",
            "hdv_rule_conflict",
            "physical_hdv_conflict",
            "hdv_precedence",
            "pet",
        }
        if failed_checks - allowed_yield_prediction_checks:
            return False
        safety_config = getattr(getattr(self, "safety_gate", None), "config", None)
        minimum_ttc = float(getattr(safety_config, "minimum_ttc", 0.0))
        ttc = getattr(context, "ttc", None)
        if ttc is not None and float(ttc) + 1.0e-9 < minimum_ttc:
            return False
        state_by_vehicle = getattr(self, "state_by_vehicle", {})
        observed_hdv_ids = {
            str(vehicle_id)
            for name in (
                "conflicting_vehicle_ids",
                "hdv_conflict_vehicle_ids",
                "physical_hdv_conflict_vehicle_ids",
                "hdv_precedence_vehicle_ids",
            )
            for vehicle_id in getattr(context, name, ())
            if (other := state_by_vehicle.get(str(vehicle_id))) is not None
            and other.vehicle_type == "HDV"
        }
        pairs = {(hdv_id, state.vehicle_id) for hdv_id in observed_hdv_ids}
        prevalidated_pairs = getattr(
            self,
            "joint_conflict_window_prevalidated_pairs",
            set(),
        )
        invariant_pairs = getattr(
            self,
            "joint_invariant_native_precedence_pairs",
            set(),
        )
        response_required_pairs = getattr(
            self,
            "joint_arrival_precedence_response_required_pairs",
            set(),
        )
        hard_occupancies = getattr(
            self,
            "current_joint_hard_occupancies_by_id",
            {},
        )
        plan = getattr(self, "current_joint_plan", None)
        passage = plan.passage_for(state.vehicle_id) if plan is not None else None
        contract_open = bool(
            getattr(context, "exact_junction_foes_available", False)
            and request.downstream_available
            and getattr(context, "downstream_available", False)
            and not getattr(context, "physical_icv_conflict_vehicle_ids", ())
            and pairs
            and not self._sumo_native_leader_blocked(state)
            and pairs <= prevalidated_pairs
            and pairs <= invariant_pairs
            and not pairs & response_required_pairs
            and all(
                (occupancy := hard_occupancies.get(hdv_id)) is not None
                and state.vehicle_id in occupancy.nonblocking_vehicle_ids
                and (hdv := self.state_by_vehicle.get(hdv_id)) is not None
                and hdv.vehicle_type == "HDV"
                and not hdv.inside_target_junction
                and self._joint_invariant_native_hdv_yield_precedence(
                    ego=state,
                    hdv=hdv,
                )
                and self._joint_invariant_native_yield_execution_allows(hdv)
                for hdv_id in observed_hdv_ids
            )
            and plan is not None
            and plan.all_hard_constraints_satisfied
            and passage is not None
            and not passage.requires_stop
            and passage.latest_no_stop_arrival_time is not None
            and passage.target_stopline_time
            <= passage.latest_no_stop_arrival_time + 1.0e-9
            and passage.target_stopline_time
            >= simulation_time - self.joint_config.control_interval_seconds - 1.0e-9
        )
        if not contract_open or not self._joint_live_occupancy_contract_allows(
            vehicle_id=state.vehicle_id,
            blocker_vehicle_ids=observed_hdv_ids,
            simulation_time=simulation_time,
            boundary="invariant_precedence_commit",
            ordering="candidate_before",
            fallback_plan=plan,
        ):
            return False
        committed_pairs = getattr(
            self,
            "joint_invariant_precedence_commitment_pairs",
            set(),
        )
        committed_pairs.update(pairs)
        self.joint_invariant_precedence_commitment_pairs = committed_pairs
        committed_vehicle_ids = getattr(
            self,
            "joint_invariant_precedence_commitment_vehicle_ids",
            set(),
        )
        if state.vehicle_id not in committed_vehicle_ids:
            committed_vehicle_ids.add(state.vehicle_id)
            self.joint_invariant_precedence_commitment_vehicle_ids = (
                committed_vehicle_ids
            )
            self.joint_invariant_precedence_commitment_count = (
                getattr(self, "joint_invariant_precedence_commitment_count", 0) + 1
            )
        return True

    def _joint_natural_clearance_live_contract_allows(
        self,
        *,
        state: Any,
        request: ICVRequest,
        context: Any,
        safety: Any,
        simulation_time: float,
    ) -> bool:
        """Admit an ICV-first slot proved independent of HDV response."""

        observed_hdv_ids = (
            set(getattr(context, "hdv_conflict_vehicle_ids", ()))
            | set(getattr(context, "physical_hdv_conflict_vehicle_ids", ()))
            | set(getattr(context, "hdv_precedence_vehicle_ids", ()))
            | {
                vehicle_id
                for vehicle_id in getattr(context, "conflicting_vehicle_ids", ())
                if (other := self.state_by_vehicle.get(vehicle_id)) is not None
                and other.vehicle_type == "HDV"
            }
        )
        pairs = {(hdv_id, state.vehicle_id) for hdv_id in observed_hdv_ids}
        prevalidated_pairs = getattr(
            self, "joint_conflict_window_prevalidated_pairs", set()
        )
        response_required_pairs = getattr(
            self, "joint_arrival_precedence_response_required_pairs", set()
        )
        plan = getattr(self, "current_joint_plan", None)
        passage = plan.passage_for(state.vehicle_id) if plan is not None else None
        hard_occupancies = getattr(self, "current_joint_hard_occupancies_by_id", {})
        contract_open = bool(
            context.exact_junction_foes_available
            and safety.allowed
            and request.downstream_available
            and context.downstream_available
            and not getattr(context, "physical_icv_conflict_vehicle_ids", ())
            and pairs
            and pairs <= prevalidated_pairs
            and not pairs & response_required_pairs
            and all(
                (occupancy := hard_occupancies.get(hdv_id)) is not None
                and state.vehicle_id in occupancy.nonblocking_vehicle_ids
                for hdv_id in observed_hdv_ids
            )
            and plan is not None
            and plan.all_hard_constraints_satisfied
            and passage is not None
            and not passage.requires_stop
            and passage.latest_no_stop_arrival_time is not None
            and passage.target_stopline_time
            <= passage.latest_no_stop_arrival_time + 1.0e-9
            and passage.target_stopline_time
            >= simulation_time - self.joint_config.control_interval_seconds - 1.0e-9
        )
        if not contract_open or not self._joint_live_occupancy_contract_allows(
            vehicle_id=state.vehicle_id,
            blocker_vehicle_ids=observed_hdv_ids,
            simulation_time=simulation_time,
            boundary="natural_clearance_commit",
            ordering="candidate_before",
            fallback_plan=plan,
        ):
            return False
        committed_pairs = getattr(
            self, "joint_natural_clearance_commitment_pairs", set()
        )
        committed_pairs.update(pairs)
        self.joint_natural_clearance_commitment_pairs = committed_pairs
        return True

    def _joint_conflict_profile_live_contract_allows(
        self,
        *,
        state: Any,
        request: ICVRequest,
        context: Any,
        safety: Any,
        simulation_time: float,
    ) -> bool:
        """Replace a coarse movement mutex only with an exact point schedule."""

        allowed_failed_checks = {
            "conflict_zone_occupied",
            "hdv_rule_conflict",
            "physical_hdv_conflict",
            "physical_icv_conflict",
            "ttc",
            "pet",
            "hdv_precedence",
        }
        failed_checks = tuple(getattr(safety, "failed_checks", ()))
        observed_icv_ids = set(
            getattr(context, "physical_icv_conflict_vehicle_ids", ())
        )
        observed_hdv_ids = (
            set(getattr(context, "hdv_conflict_vehicle_ids", ()))
            | set(getattr(context, "physical_hdv_conflict_vehicle_ids", ()))
            | set(getattr(context, "hdv_precedence_vehicle_ids", ()))
        )
        if (
            not context.exact_junction_foes_available
            or not request.downstream_available
            or not context.downstream_available
            or (not failed_checks and not observed_hdv_ids)
            or not set(failed_checks) <= allowed_failed_checks
        ):
            return False
        contract_plan = self._joint_conflict_profile_contract_plan(state.vehicle_id)
        frozen_contract_satisfied = conflict_profile_execution_contract_satisfied(
            contract_plan,
            vehicle_id=state.vehicle_id,
            simulation_time=simulation_time,
            observed_physical_icv_ids=observed_icv_ids,
            hard_occupancy_vehicle_ids=self.current_joint_hard_occupancy_ids,
            minimum_pet_seconds=(
                self.joint_config.minimum_conflict_profile_pet_seconds
            ),
            observed_physical_hdv_ids=observed_hdv_ids,
            minimum_hdv_pet_seconds=(
                self.joint_config.minimum_hdv_conflict_profile_pet_seconds
            ),
            committed_follower=(
                state.vehicle_id
                in getattr(
                    self,
                    "joint_conflict_profile_commitment_vehicle_ids",
                    set(),
                )
            ),
        )
        if not frozen_contract_satisfied:
            return False
        return self._joint_live_occupancy_contract_allows(
            vehicle_id=state.vehicle_id,
            blocker_vehicle_ids=observed_icv_ids | observed_hdv_ids,
            simulation_time=simulation_time,
            boundary="conflict_profile_execute",
            ordering="candidate_after",
            fallback_plan=contract_plan,
        )

    def _joint_unverified_tracking_native_arbitration_allowed(
        self,
        *,
        state: Any,
        simulation_time: float,
        libsumo: Any | None,
    ) -> bool:
        """Use SUMO ROW only for an HDV-only gap that control cannot lock safely."""

        if (
            libsumo is None
            or not bool(
                self.rule_config.get("coordination", {}).get(
                    "joint_unverified_tracking_native_hdv_arbitration", True
                )
            )
            or not self._ungranted_icv_sumo_native_enabled()
            or self._sumo_native_leader_blocked(state)
        ):
            return False
        request = self.request_manager.get(
            state.vehicle_id
        ) or self._request_from_state(state, simulation_time)
        native_handoff_speed = float(
            self.rule_config.get("integration", {}).get(
                "sumo_native_safe_handoff_speed_threshold", 2.0
            )
        )
        if not math.isfinite(native_handoff_speed) or native_handoff_speed < 0.0:
            raise ValueError("SUMO native handoff speed must be non-negative.")
        if float(getattr(state, "speed", 0.0)) > native_handoff_speed + 1.0e-9:
            return False
        if self._joint_hard_stop_before_line_possible(state):
            self.joint_hard_stop_native_fallback_suppression_steps = (
                getattr(
                    self,
                    "joint_hard_stop_native_fallback_suppression_steps",
                    0,
                )
                + 1
            )
            vehicle_ids = getattr(
                self,
                "joint_hard_stop_native_fallback_suppression_vehicle_ids",
                set(),
            )
            vehicle_ids.add(state.vehicle_id)
            self.joint_hard_stop_native_fallback_suppression_vehicle_ids = vehicle_ids
            return False
        if self._native_handoff_has_conflicting_icv(request):
            return False
        context = self._safety_context_for(
            state,
            libsumo=libsumo,
            simulation_time=simulation_time,
            immediate_entry_prediction=True,
        )
        safety = self._immediate_entry_safety_decision(
            request=request,
            context=context,
            simulation_time=simulation_time,
        )
        if self._joint_transactional_profile_hdv_fallback_suppressed(
            state=state,
            context=context,
            safety=safety,
        ):
            return False
        if self._joint_pair_specific_nonblocking_hdv_fallback_suppressed(
            state=state,
            context=context,
            safety=safety,
        ):
            return False
        conflict_states = tuple(
            other
            for vehicle_id in context.conflicting_vehicle_ids
            if (other := self.state_by_vehicle.get(vehicle_id)) is not None
        )
        native_managed_checks = {
            "leader_gap",
            "conflict_zone_occupied",
            "hdv_rule_conflict",
            "physical_hdv_conflict",
            "hdv_precedence",
            "ttc",
            "pet",
        }
        return bool(
            context.exact_junction_foes_available
            and request.downstream_available
            and context.downstream_available
            and conflict_states
            and all(other.vehicle_type == "HDV" for other in conflict_states)
            and not context.physical_icv_conflict_vehicle_ids
            and (
                safety.allowed
                or (
                    safety.failed_checks
                    and set(safety.failed_checks) <= native_managed_checks
                )
            )
        )

    def _joint_hard_stop_before_line_possible(self, state: Any) -> bool:
        """Match the rollback decision to the actual discrete WAIT actuator."""

        if not getattr(self, "v26_residual_control_enabled", False) or bool(
            getattr(state, "inside_target_junction", False)
        ):
            return False
        coordination = self.rule_config.get("coordination", {})
        line_guard = float(coordination.get("joint_emergency_stop_line_guard_m", 0.1))
        if not math.isfinite(line_guard) or line_guard < 0.0:
            raise ValueError("Joint emergency stop-line guard must be non-negative.")
        return discrete_stop_before_line_possible(
            distance_to_stop_line=self._distance_to_stop_line_for_joint(state),
            current_speed=max(0.0, float(getattr(state, "speed", 0.0))),
            stop_line_buffer=line_guard,
            control_interval=float(self.wait_controller.control_interval),
            deceleration=float(self.wait_controller.comfortable_deceleration),
        )

    def _joint_transactional_profile_hdv_fallback_suppressed(
        self,
        *,
        state: Any,
        context: Any,
        safety: Any,
    ) -> bool:
        """Keep a reversible v26 HDV-following preview under roadside control."""

        plan = getattr(self, "current_joint_plan", None)
        passage = plan.passage_for(state.vehicle_id) if plan is not None else None
        conflict_ids = set(getattr(context, "conflicting_vehicle_ids", ()))
        hard_ids = set(getattr(self, "current_joint_hard_occupancy_ids", ()))
        failed_checks = set(getattr(safety, "failed_checks", ()))
        managed_checks = {
            "leader_gap",
            "conflict_zone_occupied",
            "hdv_rule_conflict",
            "physical_hdv_conflict",
            "hdv_precedence",
            "ttc",
            "pet",
        }
        conflict_states = tuple(
            other
            for vehicle_id in conflict_ids
            if (other := self.state_by_vehicle.get(vehicle_id)) is not None
        )
        if (
            plan is None
            or not plan.all_hard_constraints_satisfied
            or passage is None
            or passage.conflict_profile_speed_cap_mps is None
            or passage.conflict_profile_fallback_entry_time is None
            or not conflict_ids
            or conflict_ids != {other.vehicle_id for other in conflict_states}
            or not all(other.vehicle_type == "HDV" for other in conflict_states)
            or not conflict_ids <= hard_ids
            or getattr(context, "physical_icv_conflict_vehicle_ids", ())
            or not context.exact_junction_foes_available
            or not context.downstream_available
            or (failed_checks and not failed_checks <= managed_checks)
            or not _comfortable_stop_before_line_possible(
                state,
                self.rule_config,
                comfortable_deceleration=(
                    self.joint_config.comfortable_deceleration_mps2
                ),
            )
        ):
            return False
        self.joint_profile_hdv_fallback_suppression_steps += 1
        self.joint_profile_hdv_fallback_suppression_vehicle_ids.add(state.vehicle_id)
        self.joint_profile_hdv_fallback_suppression_pairs.update(
            (vehicle_id, state.vehicle_id) for vehicle_id in sorted(conflict_ids)
        )
        return True

    def _joint_pair_specific_nonblocking_hdv_fallback_suppressed(
        self,
        *,
        state: Any,
        context: Any,
        safety: Any,
    ) -> bool:
        """Keep a provisional pair transaction recoverable under predicted risk.

        A pair-specific nonblocking annotation is not permission to bypass a
        physical HDV. It does prove that the current ST-Graph intentionally
        modeled this still-reversible HDV as yielding to this ICV. A forecast-
        only TTC/PET failure must therefore close entry and retain roadside
        replanning, rather than permanently changing the action contract to
        SUMO native control.
        """

        failed_checks = set(getattr(safety, "failed_checks", ()))
        forecast_only_checks = {"ttc", "pet"}
        conflict_ids = set(getattr(context, "conflicting_vehicle_ids", ()))
        if (
            not conflict_ids
            or not failed_checks
            or not failed_checks <= forecast_only_checks
            or getattr(context, "physical_icv_conflict_vehicle_ids", ())
            or getattr(context, "physical_hdv_conflict_vehicle_ids", ())
            or getattr(context, "hdv_precedence_vehicle_ids", ())
            or getattr(context, "hdv_conflict_vehicle_ids", ())
        ):
            return False
        occupancies = getattr(self, "current_joint_hard_occupancies_by_id", {})
        covered_hdv_ids = {
            vehicle_id
            for vehicle_id in conflict_ids
            if (
                (other := self.state_by_vehicle.get(vehicle_id)) is not None
                and other.vehicle_type == "HDV"
                and (occupancy := occupancies.get(vehicle_id)) is not None
                and state.vehicle_id in occupancy.nonblocking_vehicle_ids
            )
        }
        if conflict_ids != covered_hdv_ids:
            return False
        self.joint_nonblocking_hdv_fallback_suppression_steps += 1
        self.joint_nonblocking_hdv_fallback_suppression_vehicle_ids.add(
            state.vehicle_id
        )
        self.joint_nonblocking_hdv_fallback_suppression_pairs.update(
            (vehicle_id, state.vehicle_id) for vehicle_id in sorted(conflict_ids)
        )
        return True

    def _adopt_joint_unverified_tracking_native_arbitration(
        self,
        *,
        vehicle_id: str,
        simulation_time: float,
    ) -> None:
        if vehicle_id in self.joint_native_fallback_vehicle_ids:
            return
        grant = self.grant_manager.active_grant_for(vehicle_id, simulation_time)
        if grant is not None:
            self._delegate_grant_to_sumo_native(
                grant,
                reason=JOINT_UNVERIFIED_TRACKING_NATIVE_ARBITRATION_REASON,
                simulation_time=simulation_time,
            )
        else:
            self.sumo_native_ungranted_vehicle_ids.add(vehicle_id)
            self.sumo_native_delegated_at[vehicle_id] = float(simulation_time)
        self.reservation_replan_wait_vehicle_ids.discard(vehicle_id)
        self.reservation_replan_not_before.pop(vehicle_id, None)
        self.joint_native_fallback_vehicle_ids.add(vehicle_id)
        self.joint_native_fallback_reason_by_vehicle[vehicle_id] = (
            JOINT_UNVERIFIED_TRACKING_NATIVE_ARBITRATION_REASON
        )
        self.joint_native_fallback_reason_counts[
            JOINT_UNVERIFIED_TRACKING_NATIVE_ARBITRATION_REASON
        ] += 1
        self.joint_native_fallback_count += 1
        self.joint_tracking_native_hdv_arbitration_count += 1
        self.joint_tracking_native_hdv_arbitration_vehicle_ids.add(vehicle_id)
        self.no_regret_deferred_vehicle_ids_ever.add(vehicle_id)

    def _revoke_single_grant_for_atomic_replan(
        self,
        grant: Any,
        *,
        reason: str,
        simulation_time: float,
    ) -> None:
        """Replan a stoppable revoke; delegate only an irreversible approach."""

        super()._revoke_single_grant_for_atomic_replan(
            grant,
            reason=reason,
            simulation_time=simulation_time,
        )
        if not reason.startswith(JOINT_RETIME_BUDGET_NATIVE_ARBITRATION_PREFIX):
            return
        vehicle_id = str(grant.vehicle_id)
        if self._retain_stoppable_joint_replan_hold(
            vehicle_id=vehicle_id,
            simulation_time=simulation_time,
        ):
            return
        self.reservation_replan_wait_vehicle_ids.discard(vehicle_id)
        self.reservation_replan_not_before.pop(vehicle_id, None)
        self.sumo_native_ungranted_vehicle_ids.add(vehicle_id)
        self.sumo_native_delegated_at[vehicle_id] = float(simulation_time)
        if vehicle_id in self.joint_native_fallback_vehicle_ids:
            return
        self.joint_native_fallback_vehicle_ids.add(vehicle_id)
        self.joint_native_fallback_reason_by_vehicle[vehicle_id] = reason
        self.joint_native_fallback_reason_counts[reason] += 1
        self.joint_native_fallback_count += 1
        self.no_regret_deferred_vehicle_ids_ever.add(vehicle_id)

    def _retain_stoppable_joint_replan_hold(
        self,
        *,
        vehicle_id: str,
        simulation_time: float,
    ) -> bool:
        """Keep a safely stoppable revoked ICV under roadside braking authority."""

        state = getattr(self, "state_by_vehicle", {}).get(vehicle_id)
        if not self._joint_atomic_replan_hold_possible(state):
            return False
        coordination = self.rule_config.get("coordination", {})
        hold_seconds = float(
            coordination.get(
                "joint_stoppable_replan_hold_seconds",
                3.0 * self.joint_config.control_interval_seconds,
            )
        )
        if not math.isfinite(hold_seconds) or hold_seconds < 0.0:
            raise ValueError("Joint stoppable replan hold must be non-negative.")
        wait_ids = getattr(self, "reservation_replan_wait_vehicle_ids", set())
        wait_ids.add(vehicle_id)
        self.reservation_replan_wait_vehicle_ids = wait_ids
        not_before = getattr(self, "reservation_replan_not_before", {})
        not_before[vehicle_id] = max(
            float(not_before.get(vehicle_id, -math.inf)),
            float(simulation_time) + hold_seconds,
        )
        self.reservation_replan_not_before = not_before
        getattr(self, "sumo_native_ungranted_vehicle_ids", set()).discard(vehicle_id)
        getattr(self, "sumo_native_delegated_at", {}).pop(vehicle_id, None)
        self.joint_stoppable_unsafe_commitment_replan_count = (
            getattr(self, "joint_stoppable_unsafe_commitment_replan_count", 0) + 1
        )
        vehicle_ids = getattr(
            self,
            "joint_stoppable_unsafe_commitment_replan_vehicle_ids",
            set(),
        )
        vehicle_ids.add(vehicle_id)
        self.joint_stoppable_unsafe_commitment_replan_vehicle_ids = vehicle_ids
        return True

    def _joint_atomic_replan_hold_possible(self, state: Any | None) -> bool:
        """Return whether a revoked transaction can remain under a hard WAIT.

        The rolling planner treats an ICV at or below the stopped-speed
        threshold as physically displaceable.  Requiring a new reaction-distance
        proof for the same stationary vehicle at synchronization time contradicts
        that contract when it is already at the stop line: the vehicle can hold
        its current stop without consuming any additional road.  This predicate
        is the single rollback boundary shared by projection, synchronization,
        and two-phase transaction cleanup.
        """

        if state is None or bool(getattr(state, "inside_target_junction", False)):
            return False
        stopped_speed = float(
            self.rule_config.get("metrics", {}).get("stopped_speed_threshold", 0.1)
        )
        speed = max(0.0, float(getattr(state, "speed", 0.0)))
        if speed <= stopped_speed + 1.0e-9:
            return True
        joint_config = getattr(self, "joint_config", None)
        comfortable_deceleration = (
            float(joint_config.comfortable_deceleration_mps2)
            if joint_config is not None
            else float(self.wait_controller.comfortable_deceleration)
        )
        return _comfortable_stop_before_line_possible(
            state,
            self.rule_config,
            comfortable_deceleration=comfortable_deceleration,
        )

    def _retain_emergency_joint_icv_conflict_hold(
        self,
        *,
        vehicle_id: str,
        blockers: Sequence[ReservationWindow],
        simulation_time: float,
    ) -> None:
        """Fail safely when a stale immutable slot overlaps a managed ICV."""

        minimum_pet = float(self.reservation_manager.config.minimum_pet)
        hold_until = max(
            float(simulation_time) + self.joint_config.control_interval_seconds,
            *(float(blocker.exit_time) + minimum_pet for blocker in blockers),
        )
        wait_ids = getattr(self, "reservation_replan_wait_vehicle_ids", set())
        wait_ids.add(vehicle_id)
        self.reservation_replan_wait_vehicle_ids = wait_ids
        not_before = getattr(self, "reservation_replan_not_before", {})
        not_before[vehicle_id] = max(
            float(not_before.get(vehicle_id, -math.inf)), hold_until
        )
        self.reservation_replan_not_before = not_before
        for attribute in (
            "execution_right_vehicle_ids",
            "crossing_commitment_vehicle_ids",
            "crossing_authorized_vehicle_ids",
            "sumo_native_ungranted_vehicle_ids",
        ):
            getattr(self, attribute, set()).discard(vehicle_id)
        getattr(self, "sumo_native_delegated_at", {}).pop(vehicle_id, None)
        self.joint_emergency_icv_conflict_hold_count = (
            getattr(self, "joint_emergency_icv_conflict_hold_count", 0) + 1
        )
        vehicle_ids = getattr(
            self, "joint_emergency_icv_conflict_hold_vehicle_ids", set()
        )
        vehicle_ids.add(vehicle_id)
        self.joint_emergency_icv_conflict_hold_vehicle_ids = vehicle_ids
        pairs = getattr(self, "joint_emergency_icv_conflict_hold_pairs", set())
        pairs.update((vehicle_id, blocker.vehicle_id) for blocker in blockers)
        self.joint_emergency_icv_conflict_hold_pairs = pairs

    def decide_roadside(
        self, simulation_time: float, *, libsumo: Any | None = None
    ) -> None:
        if (
            simulation_time - self.roadside.last_decision_time + 1.0e-9
            < self.joint_config.control_interval_seconds
        ):
            return
        self.roadside.last_decision_time = simulation_time
        self.phase_decision_count += 1
        self.safe_gap_override_vehicle_ids.clear()
        self.safe_gap_diagnostics_by_vehicle.clear()
        self.safe_gap_non_displaceable_ids_by_vehicle.clear()
        self.sumo_native_deferred_vehicle_ids.clear()
        self.current_joint_safe_gap_reclaim_schedule_blockers_by_vehicle = {}

        # The joint controller replaces roadside selection, but HDVs still use
        # SUMO's native unsignalized-junction rules. Keep the inherited finite
        # service-gap state current before constructing the joint occupancy set.
        self._update_native_hdv_service_protection(simulation_time)
        self._adopt_joint_native_hdv_service_revocations(simulation_time)
        self._release_expired_reservation_replan_waits(simulation_time)
        self._maintain_joint_native_fallbacks(simulation_time)
        self._record_joint_replay_execution_events()

        # Repair a genuinely missed slot before the next learned solve. Active
        # grants are revalidated below against the exact same extended physical
        # occupancy set that the joint projector will enforce.
        self._reconcile_missed_reservations(simulation_time, libsumo=libsumo)

        active_requests, fixed, _ = self._joint_revalidated_projection_inputs(
            simulation_time,
            libsumo=libsumo,
        )
        scene_encoding = self._encode_joint_scene(
            active_requests,
            simulation_time=simulation_time,
        )
        context = JointCoordinationContext(
            simulation_time=simulation_time,
            requests=tuple(active_requests),
            vehicle_states=self._perceived_states(),
            fixed_occupancies=tuple(fixed),
            previous_plan=self.current_joint_plan,
            vlm_guidance=self.current_joint_guidance,
            scene_encoding=scene_encoding,
            icv_slot_vehicle_ids=scene_encoding.icv_slot_vehicle_ids,
            diffusion_risk=(
                self.current_joint_diffusion_assessment.to_audit_dict()
                if self.current_joint_diffusion_assessment is not None
                else None
            ),
        )
        guidance = self._joint_vlm_guidance(context)
        self._apply_joint_vlm_guidance(guidance)

        # VLM guidance may tighten PET/TTC margins in this very decision tick.
        # Rebuild the fixed HDV occupancies and atomically repair/revoke every
        # issued ICV commitment under those new margins before the Actor and
        # hard projector consume the scene. Otherwise a commitment can be safe
        # under the previous margin yet fail the final projection under the new
        # one without receiving the controller's bounded replan treatment.
        active_requests, fixed, deferred_hdv_ids = (
            self._joint_revalidated_projection_inputs(
                simulation_time,
                libsumo=libsumo,
            )
        )
        self.joint_stopped_hdv_probabilistic_steps += len(deferred_hdv_ids)
        scene_encoding = self._encode_joint_scene(
            active_requests,
            simulation_time=simulation_time,
        )
        context = JointCoordinationContext(
            simulation_time=simulation_time,
            requests=tuple(active_requests),
            vehicle_states=self._perceived_states(),
            fixed_occupancies=tuple(fixed),
            previous_plan=self.current_joint_plan,
            vlm_guidance=guidance,
            scene_encoding=scene_encoding,
            icv_slot_vehicle_ids=scene_encoding.icv_slot_vehicle_ids,
            diffusion_risk=(
                self.current_joint_diffusion_assessment.to_audit_dict()
                if self.current_joint_diffusion_assessment is not None
                else None
            ),
        )
        try:
            action = self.joint_intent_provider.select(context)
            if abs(action.simulation_time - simulation_time) > 1.0e-6:
                raise ValueError("Joint policy returned an action for a stale time.")
        except Exception as exc:
            self.joint_model_error_count += 1
            self.joint_model_errors.append(
                {
                    "simulation_time": simulation_time,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            action = self._joint_policy_fallback_action(context)
        if self.joint_projector is None:
            raise RuntimeError("Joint coordination projector is not initialized.")
        grant_commitments = self._active_joint_grant_commitments(
            active_requests,
            simulation_time=simulation_time,
        )
        statutory_precedence_pairs = self._joint_icv_statutory_precedence_pairs(
            active_requests
        )
        self._record_joint_icv_statutory_precedence(statutory_precedence_pairs)
        plan = self.joint_projector.project(
            action,
            requests=active_requests,
            fixed_occupancies=fixed,
            committed_passages=grant_commitments,
            service_order_exempt_vehicle_ids={
                passage.vehicle_id for passage in grant_commitments
            },
            service_order_priority_vehicle_ids=(
                self.joint_failed_yield_service_priority_vehicle_ids
                & {request.vehicle_id for request in active_requests}
            ),
            statutory_precedence_pairs=statutory_precedence_pairs,
        )
        plan, fixed = self._promote_safe_stopline_commitments(
            action=action,
            plan=plan,
            requests=active_requests,
            fixed_occupancies=fixed,
            grant_commitments=grant_commitments,
            simulation_time=simulation_time,
            libsumo=libsumo,
            statutory_precedence_pairs=statutory_precedence_pairs,
        )
        plan = self._rollback_unclosed_joint_conflict_profile_dependencies(
            action=action,
            plan=plan,
            requests=active_requests,
            fixed_occupancies=fixed,
            committed_passages=grant_commitments,
            simulation_time=simulation_time,
            service_order_priority_vehicle_ids=(
                self.joint_failed_yield_service_priority_vehicle_ids
                & {request.vehicle_id for request in active_requests}
            ),
            statutory_precedence_pairs=statutory_precedence_pairs,
        )
        fallback_changed = self._adopt_nonexecutable_joint_passages(
            plan,
            simulation_time=simulation_time,
        )
        if not fallback_changed:
            self.current_joint_diffusion_assessment = self._assess_joint_diffusion_risk(
                context=context,
                action=action,
                plan=plan,
            )
            fallback_changed = self._adopt_joint_diffusion_risk(
                assessment=self.current_joint_diffusion_assessment,
                plan=plan,
                action=action,
                simulation_time=simulation_time,
            )
        # Rebuild immediately so every newly native ICV is represented as a
        # hard occupancy before another controlled ICV receives a grant.
        projection_iterations = 0
        while fallback_changed:
            projection_iterations += 1
            if projection_iterations > self.joint_config.maximum_controlled_icvs:
                raise RuntimeError(
                    "Joint no-regret projection did not converge within the "
                    "controlled fleet bound."
                )
            active_requests, fixed, _ = self._joint_revalidated_projection_inputs(
                simulation_time,
                libsumo=libsumo,
            )
            scene_encoding = self._encode_joint_scene(
                active_requests,
                simulation_time=simulation_time,
            )
            context = JointCoordinationContext(
                simulation_time=simulation_time,
                requests=tuple(active_requests),
                vehicle_states=self._perceived_states(),
                fixed_occupancies=tuple(fixed),
                previous_plan=self.current_joint_plan,
                vlm_guidance=guidance,
                scene_encoding=scene_encoding,
                icv_slot_vehicle_ids=scene_encoding.icv_slot_vehicle_ids,
                diffusion_risk=(
                    self.current_joint_diffusion_assessment.to_audit_dict()
                    if self.current_joint_diffusion_assessment is not None
                    else None
                ),
            )
            try:
                action = self.joint_intent_provider.select(context)
                if abs(action.simulation_time - simulation_time) > 1.0e-6:
                    raise ValueError(
                        "Joint policy returned an action for a stale time."
                    )
            except Exception as exc:
                self.joint_model_error_count += 1
                self.joint_model_errors.append(
                    {
                        "simulation_time": simulation_time,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
                action = self._joint_policy_fallback_action(context)
            grant_commitments = self._active_joint_grant_commitments(
                active_requests,
                simulation_time=simulation_time,
            )
            statutory_precedence_pairs = self._joint_icv_statutory_precedence_pairs(
                active_requests
            )
            self._record_joint_icv_statutory_precedence(statutory_precedence_pairs)
            plan = self.joint_projector.project(
                action,
                requests=active_requests,
                fixed_occupancies=fixed,
                committed_passages=grant_commitments,
                service_order_exempt_vehicle_ids={
                    passage.vehicle_id for passage in grant_commitments
                },
                service_order_priority_vehicle_ids=(
                    self.joint_failed_yield_service_priority_vehicle_ids
                    & {request.vehicle_id for request in active_requests}
                ),
                statutory_precedence_pairs=statutory_precedence_pairs,
            )
            plan, fixed = self._promote_safe_stopline_commitments(
                action=action,
                plan=plan,
                requests=active_requests,
                fixed_occupancies=fixed,
                grant_commitments=grant_commitments,
                simulation_time=simulation_time,
                libsumo=libsumo,
                statutory_precedence_pairs=statutory_precedence_pairs,
            )
            plan = self._rollback_unclosed_joint_conflict_profile_dependencies(
                action=action,
                plan=plan,
                requests=active_requests,
                fixed_occupancies=fixed,
                committed_passages=grant_commitments,
                simulation_time=simulation_time,
                service_order_priority_vehicle_ids=(
                    self.joint_failed_yield_service_priority_vehicle_ids
                    & {request.vehicle_id for request in active_requests}
                ),
                statutory_precedence_pairs=statutory_precedence_pairs,
            )
            fallback_changed = self._adopt_nonexecutable_joint_passages(
                plan,
                simulation_time=simulation_time,
            )
            if not fallback_changed:
                self.current_joint_diffusion_assessment = (
                    self._assess_joint_diffusion_risk(
                        context=context,
                        action=action,
                        plan=plan,
                    )
                )
                fallback_changed = self._adopt_joint_diffusion_risk(
                    assessment=self.current_joint_diffusion_assessment,
                    plan=plan,
                    action=action,
                    simulation_time=simulation_time,
                )
        service_debt_predecessors = self._joint_service_debt_predecessors(
            plan=plan,
            requests=active_requests,
            simulation_time=simulation_time,
            statutory_precedence_pairs=statutory_precedence_pairs,
        )
        self.current_joint_service_debt_predecessors_by_vehicle = (
            service_debt_predecessors
        )
        if service_debt_predecessors:
            plan = replace(
                plan,
                service_order_barrier_vehicle_ids=tuple(
                    sorted(
                        set(plan.service_order_barrier_vehicle_ids)
                        | set(service_debt_predecessors)
                    )
                ),
            )
            current_pairs = {
                (predecessor_id, vehicle_id)
                for vehicle_id, predecessor_ids in service_debt_predecessors.items()
                for predecessor_id in predecessor_ids
            }
            self.joint_service_debt_pair_steps += len(current_pairs)
            self.joint_service_debt_pairs.update(current_pairs)
        # Exact-gap promotion may add pair-specific nonblocking evidence to the
        # fixed side of the transaction. Publish that committed version before
        # grant synchronization and consistency auditing; retaining the
        # pre-promotion copy makes a safe pair look like an unsafe parallel
        # grant even though both execution and the ST graph use ``fixed``.
        self._publish_joint_hard_occupancies(fixed)
        self.current_joint_scene_encoding = scene_encoding
        previous_times = (
            {
                item.vehicle_id: item.target_stopline_time
                for item in self.current_joint_plan.passages
            }
            if self.current_joint_plan is not None
            else {}
        )
        self.joint_replan_changed_vehicle_steps += sum(
            passage.vehicle_id in previous_times
            and abs(passage.target_stopline_time - previous_times[passage.vehicle_id])
            > self.joint_config.projection_step_seconds + 1.0e-9
            for passage in plan.passages
        )
        proposed_action = action
        executed_action = projected_joint_action(proposed_action, plan)
        committed_ids = frozenset(passage.vehicle_id for passage in grant_commitments)
        self.current_joint_grant_commitment_vehicle_ids = committed_ids
        self.joint_grant_commitment_vehicle_steps += len(committed_ids)
        self.joint_grant_commitment_vehicle_ids.update(committed_ids)
        self.current_joint_action = executed_action
        self.current_joint_plan = plan
        self._latch_joint_tracking_commitments(
            simulation_time,
            libsumo=libsumo,
            preview_validated_vehicle_ids=(
                self._joint_commitment_preview_validated_vehicle_ids()
            ),
        )
        self.joint_service_order_barrier_steps += len(
            plan.service_order_barrier_vehicle_ids
        )
        self.joint_service_order_barrier_vehicle_ids.update(
            plan.service_order_barrier_vehicle_ids
        )
        self.joint_service_order_inversion_count += plan.service_order_inversion_count
        commit = getattr(self.joint_intent_provider, "record_executed", None)
        if callable(commit):
            try:
                commit(context, executed_action)
            except Exception as exc:
                self.joint_model_error_count += 1
                self.joint_model_errors.append(
                    {
                        "simulation_time": simulation_time,
                        "stage": "joint_action_commit",
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
        replay_append_v26 = getattr(
            self.joint_replay_recorder, "append_v26_decision", None
        )
        replay_append = getattr(self.joint_replay_recorder, "append_decision", None)
        if callable(replay_append_v26) or callable(replay_append):
            try:
                current_target_times = {
                    item.vehicle_id: item.target_stopline_time for item in plan.passages
                }
                target_retime_seconds = sum(
                    abs(value - previous_times[vehicle_id])
                    for vehicle_id, value in current_target_times.items()
                    if vehicle_id in previous_times
                )
                if callable(replay_append_v26):
                    raw_action = getattr(
                        self.joint_intent_provider, "latest_raw_action", None
                    )
                    actor_efss = getattr(
                        self.joint_intent_provider, "latest_efss_result", None
                    )
                    projection_audit = getattr(
                        self.joint_projector, "latest_audit", None
                    )
                    if (
                        raw_action is None
                        or actor_efss is None
                        or projection_audit is None
                    ):
                        raise RuntimeError(
                            "v26 Replay is missing raw Actor/EFSS/transaction data."
                        )
                    replay_append_v26(
                        context=context,
                        raw_residual_action=raw_action,
                        efss_result=actor_efss,
                        projection_audit=projection_audit,
                        plan=plan,
                        executed_action=executed_action,
                        passed_vehicle_ids=self._joint_passed_vehicle_ids(),
                        cumulative_collision_count=int(
                            self.hard_counters.get("collision_count", 0)
                        ),
                        target_retime_seconds=target_retime_seconds,
                    )
                else:
                    replay_append(
                        context=context,
                        proposed_action=proposed_action,
                        executed_action=executed_action,
                        plan=plan,
                        assessment=self.current_joint_diffusion_assessment,
                        passed_vehicle_ids=self._joint_passed_vehicle_ids(),
                        cumulative_collision_count=int(
                            self.hard_counters.get("collision_count", 0)
                        ),
                        target_retime_seconds=target_retime_seconds,
                    )
            except Exception as exc:
                self.joint_model_error_count += 1
                self.joint_model_errors.append(
                    {
                        "simulation_time": simulation_time,
                        "stage": "joint_replay_append",
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
        grants = self._synchronize_joint_grants(
            plan=plan,
            requests=active_requests,
            fixed_occupancies=fixed,
            simulation_time=simulation_time,
        )
        self._record_joint_replay_execution_events()
        self._record_joint_plan(
            action=proposed_action,
            plan=plan,
            fixed_occupancies=fixed,
        )
        self._record_joint_roadside_decision(
            simulation_time=simulation_time,
            action=proposed_action,
            plan=plan,
            grant_count=len(grants),
        )
        self._count_grant_consistency(simulation_time)

    def _joint_passed_vehicle_ids(self) -> tuple[str, ...]:
        outgoing_edges = {
            str(movement["outgoing_edge"])
            for movement in self.movement_map.get("movements", ())
        }
        return tuple(
            sorted(
                set(self.arrived_vehicle_ids)
                | {
                    state.vehicle_id
                    for state in self.state_by_vehicle.values()
                    if state.edge_id in outgoing_edges
                }
            )
        )

    def _joint_policy_fallback_action(
        self, context: JointCoordinationContext
    ) -> JointCoordinationAction:
        """Fail closed without turning v26 failures into teacher labels."""

        safe_fallback = getattr(self.joint_intent_provider, "safe_fallback", None)
        if callable(safe_fallback):
            return safe_fallback(context)
        return TeacherJointIntentProvider().select(context)

    def save_joint_replay(
        self,
        output_dir: Path,
        *,
        cumulative_collision_count: int | None = None,
        terminal_failure_code: str | None = None,
        post_episode_safety_events: Sequence[Mapping[str, Any]] = (),
    ) -> dict[str, Any] | None:
        self._record_joint_replay_execution_events()
        finalize = getattr(self.joint_replay_recorder, "finalize", None)
        if callable(finalize):
            finalize(
                cumulative_collision_count=cumulative_collision_count,
                terminal_failure_code=terminal_failure_code,
                post_episode_safety_events=post_episode_safety_events,
            )
        save = getattr(self.joint_replay_recorder, "save", None)
        return save(output_dir) if callable(save) else None

    def _record_joint_replay_execution_events(self) -> None:
        record = getattr(self.joint_replay_recorder, "record_execution_events", None)
        if not callable(record):
            return
        record(
            cumulative_grant_revocation_count=sum(
                grant.grant_status == "REVOKED"
                for grant in self.grant_manager.grants.values()
            ),
            cumulative_native_fallback_count=self.joint_native_fallback_count,
            cumulative_tracking_safety_rejection_count=(
                self.joint_tracking_commitment_safety_rejection_count
            ),
        )

    def _encode_joint_scene(
        self,
        requests: list[ICVRequest],
        *,
        simulation_time: float,
    ) -> JointSceneEncoding:
        scenario = self.rule_config.get("scenario_context", {})
        return self.joint_scene_encoder.encode(
            self._perceived_states(),
            simulation_time=simulation_time,
            requests={request.vehicle_id: request for request in requests},
            icv_penetration=float(scenario.get("icv_penetration", 0.0)),
            statutory_priority_hdv_ids=(self.current_joint_legal_priority_hdv_ids),
        )

    def _joint_vlm_guidance(self, context: JointCoordinationContext) -> VLMGuidance:
        provider = self.joint_guidance_provider
        if provider is None:
            return VLMGuidance()
        try:
            guidance = provider(context)
            if not isinstance(guidance, VLMGuidance):
                raise TypeError("Joint guidance provider must return VLMGuidance.")
            self._validate_joint_vlm_guidance(guidance)
        except Exception as exc:
            self.joint_vlm_error_count += 1
            self.joint_vlm_errors.append(
                {
                    "simulation_time": context.simulation_time,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            # The most recently accepted bounded guidance remains active. An
            # endpoint failure can never loosen a previously applied margin.
            return self.current_joint_guidance
        self.joint_vlm_guidance_step_count += 1
        nondefault = bool(
            guidance.minimum_ttc_delta > 0.0
            or guidance.minimum_pet_delta > 0.0
            or guidance.collision_threshold_multiplier < 1.0
            or guidance.reward_multipliers
            or guidance.hazard_codes
        )
        self.joint_vlm_nondefault_step_count += int(nondefault)
        return guidance

    def _apply_joint_vlm_guidance(self, guidance: VLMGuidance) -> None:
        self._validate_joint_vlm_guidance(guidance)

        self.safety_gate.config = replace(
            self._base_joint_safety_config,
            minimum_ttc=(
                self._base_joint_safety_config.minimum_ttc + guidance.minimum_ttc_delta
            ),
            minimum_pet=(
                self._base_joint_safety_config.minimum_pet + guidance.minimum_pet_delta
            ),
        )
        self.reservation_manager.config = replace(
            self._base_joint_reservation_config,
            minimum_pet=(
                self._base_joint_reservation_config.minimum_pet
                + guidance.minimum_pet_delta
            ),
        )
        self.current_joint_guidance = guidance
        self.joint_effective_collision_threshold_multiplier = float(
            guidance.collision_threshold_multiplier
        )
        self.joint_effective_reward_multipliers = {
            str(key): float(value) for key, value in guidance.reward_multipliers.items()
        }

    def _validate_joint_vlm_guidance(self, guidance: VLMGuidance) -> None:
        if not (
            0.0 <= guidance.minimum_ttc_delta <= 1.5
            and 0.0 <= guidance.minimum_pet_delta <= 1.0
            and 0.5 <= guidance.collision_threshold_multiplier <= 1.0
        ):
            raise ValueError("Joint VLM safety guidance is outside reviewed bounds.")
        unknown_rewards = set(guidance.reward_multipliers) - {
            "throughput",
            "delay",
            "safety",
            "smooth_phase",
            "coordination_stability",
        }
        if unknown_rewards or any(
            not 0.8 <= float(value) <= 1.2
            for value in guidance.reward_multipliers.values()
        ):
            raise ValueError("Joint VLM reward guidance is outside reviewed bounds.")

    def _joint_projection_fixed_occupancies(
        self,
        requests: list[ICVRequest],
        *,
        simulation_time: float,
        libsumo: Any | None,
    ) -> tuple[list[ReservationWindow], tuple[str, ...]]:
        """Build the single physical contract used by repair and projection."""

        raw_fixed = self._joint_raw_fixed_occupancies(
            simulation_time,
            libsumo=libsumo,
            requests=requests,
        )
        queue_occluded_hdv_ids = self._joint_queue_occluded_hdv_ids()
        raw_fixed = [
            item for item in raw_fixed if item.vehicle_id not in queue_occluded_hdv_ids
        ]
        legal_priority_hdv_ids = (
            self._joint_legal_priority_hdv_ids(requests, libsumo=libsumo)
            - queue_occluded_hdv_ids
        )
        hard_approaching_hdv_ids = (
            legal_priority_hdv_ids
            | set(self.native_hdv_service_vehicle_ids)
            | {
                state.vehicle_id
                for state in self.state_by_vehicle.values()
                if state.vehicle_type == "HDV"
                and not state.inside_target_junction
                and state.vehicle_id not in queue_occluded_hdv_ids
                and self._joint_hdv_cannot_comfortably_yield(state)
            }
        )
        self._refresh_internal_hdv_yield_batches(requests, libsumo=libsumo)
        # Establish pair-specific SUMO yield evidence before stopped,
        # non-priority HDVs leave the deterministic occupancy set. The live
        # entry verifier uses the same latch as this projection contract.
        raw_fixed = self._annotate_lane_resolved_nonconflicts(
            raw_fixed,
            requests=requests,
        )
        raw_fixed = self._annotate_cleared_internal_pairs(
            raw_fixed,
            requests=requests,
            libsumo=libsumo,
        )
        raw_fixed = self._annotate_longitudinal_follower_nonblockers(
            raw_fixed,
            requests=requests,
        )
        raw_fixed = self._annotate_hdv_yield_pairs(
            raw_fixed,
            requests=requests,
            libsumo=libsumo,
        )
        fixed_tuple, deferred_hdv_ids = deterministic_joint_occupancies(
            raw_fixed,
            vehicle_states=self.state_by_vehicle,
            stopped_speed_threshold=float(
                self.rule_config.get("metrics", {}).get("stopped_speed_threshold", 0.1)
            ),
            hard_approaching_hdv_ids=hard_approaching_hdv_ids,
        )
        fixed = list(fixed_tuple)
        fixed.extend(
            self._locked_joint_occupancies(
                simulation_time,
                excluded_vehicle_ids={item.vehicle_id for item in fixed},
            )
        )
        deferred_hdv_ids = tuple(sorted(set(deferred_hdv_ids) | queue_occluded_hdv_ids))
        self.current_joint_legal_priority_hdv_ids = frozenset(legal_priority_hdv_ids)
        self.current_probabilistic_hdv_ids = deferred_hdv_ids
        self._publish_joint_hard_occupancies(fixed)
        return fixed, deferred_hdv_ids

    def _publish_joint_hard_occupancies(
        self, occupancies: Sequence[ReservationWindow]
    ) -> None:
        """Atomically publish the fixed side of the current ST transaction."""

        self.current_joint_hard_occupancy_ids = frozenset(
            item.vehicle_id for item in occupancies
        )
        self.current_joint_hard_occupancies_by_id = {
            item.vehicle_id: item for item in occupancies
        }

    def _adopt_unsafe_joint_commitment_native_arbitration(
        self,
        requests: Sequence[ICVRequest],
        fixed_occupancies: Sequence[ReservationWindow],
        *,
        simulation_time: float,
        libsumo: Any | None,
    ) -> bool:
        """Repair or safely release a stale commitment before hard projection.

        Rolling revalidation may retain a grant after its bounded retime budget
        is exhausted or once a comfortable stop is no longer available. Keeping
        that grant as a controlled commitment while also retaining the updated
        HDV occupancy makes the hard projector correctly reject the pair. For an
        dynamically executable, first move the slot behind every current fixed
        occupancy.  Otherwise a comfortably stoppable ICV is revoked while it
        remains under roadside wait control.  Only a non-stoppable, HDV-only
        interaction may be handed to verified SUMO arbitration.  Every repair,
        revoke, or fallback remains a causal replay signal for the learned actor.
        """

        commitments = {
            passage.vehicle_id: passage
            for passage in self._active_joint_grant_commitments(
                requests,
                simulation_time=simulation_time,
            )
        }
        adopted = False
        for request in requests:
            state = self.state_by_vehicle.get(request.vehicle_id)
            passage = commitments.get(request.vehicle_id)
            if state is None or state.inside_target_junction or passage is None:
                continue
            committed_window = passage.as_window(self.joint_config.traversal_seconds)
            unsafe_blockers: list[ReservationWindow] = []
            for blocker in fixed_occupancies:
                if blocker.vehicle_id == request.vehicle_id:
                    continue
                same_lane = bool(
                    committed_window.lane_id
                    and blocker.lane_id
                    and committed_window.lane_id == blocker.lane_id
                )
                movements_conflict = self.reservation_manager.movements_conflict(
                    committed_window.movement_id,
                    blocker.movement_id,
                )
                if (
                    (
                        same_lane
                        and abs(committed_window.entry_time - blocker.entry_time)
                        + 1.0e-9
                        < self.reservation_manager.config.same_lane_headway_seconds
                    )
                    or (
                        blocker.blocks_until_vehicle_clears
                        and (same_lane or movements_conflict)
                    )
                    or (
                        movements_conflict
                        and not self.reservation_manager.windows_have_safe_pet(
                            committed_window,
                            blocker,
                        )
                    )
                ):
                    unsafe_blockers.append(blocker)
            if not unsafe_blockers:
                continue
            if self._joint_startup_transaction_hard_safe(
                request=request,
                state=state,
                fixed_blockers=unsafe_blockers,
                simulation_time=simulation_time,
                libsumo=libsumo,
            ):
                sample = (round(float(simulation_time), 6), request.vehicle_id)
                if (
                    sample
                    not in self._joint_atomic_startup_soft_replan_suppression_samples
                ):
                    self._joint_atomic_startup_soft_replan_suppression_samples.add(
                        sample
                    )
                    self.joint_atomic_startup_soft_replan_suppression_steps += 1
                    self.joint_atomic_startup_soft_replan_suppression_vehicle_ids.add(
                        request.vehicle_id
                    )
                continue
            if request.vehicle_id in getattr(
                self, "joint_staged_hdv_follower_contract_plan_by_vehicle", {}
            ) and self._rollback_joint_staged_hdv_follower_contract(
                vehicle_id=request.vehicle_id,
                simulation_time=simulation_time,
                reason="live_hard_occupancy_changed",
            ):
                adopted = True
                continue
            if self._retime_unsafe_joint_commitment(
                request=request,
                state=state,
                fixed_occupancies=fixed_occupancies,
                simulation_time=simulation_time,
            ):
                adopted = True
                continue
            if self._joint_atomic_replan_hold_possible(state):
                grant = self.grant_manager.active_grant_for(
                    request.vehicle_id, simulation_time
                )
                if grant is None:
                    continue
                self._revoke_grant_for_atomic_replan(
                    grant,
                    reason=JOINT_STOPPABLE_UNSAFE_COMMITMENT_REPLAN_REASON,
                    simulation_time=simulation_time,
                )
                if not self._retain_stoppable_joint_replan_hold(
                    vehicle_id=request.vehicle_id,
                    simulation_time=simulation_time,
                ):
                    raise RuntimeError(
                        "A stoppable joint commitment lost its controlled replan hold."
                    )
                adopted = True
                continue
            icv_blockers = [
                blocker
                for blocker in unsafe_blockers
                if (other := self.state_by_vehicle.get(blocker.vehicle_id)) is not None
                and other.vehicle_type == "ICV"
            ]
            if icv_blockers:
                grant = self.grant_manager.active_grant_for(
                    request.vehicle_id, simulation_time
                )
                if grant is None:
                    continue
                # SUMO cannot arbitrate two roadside-managed ICV trajectories.
                # Revoke only this now-unsafe immutable slot, keep the approach
                # under the hard WAIT actuator, and re-enter the rolling solve
                # after the conflicting managed occupancy plus PET has cleared.
                self._revoke_grant_for_atomic_replan(
                    grant,
                    reason=JOINT_EMERGENCY_ICV_CONFLICT_HOLD_REASON,
                    simulation_time=simulation_time,
                )
                self._retain_emergency_joint_icv_conflict_hold(
                    vehicle_id=request.vehicle_id,
                    blockers=icv_blockers,
                    simulation_time=simulation_time,
                )
                adopted = True
                continue
            if any(
                (other := self.state_by_vehicle.get(blocker.vehicle_id)) is None
                or other.vehicle_type != "HDV"
                for blocker in unsafe_blockers
            ):
                # There is no safe native-arbitration escape for an ICV pair.
                # Keeping it in the hard projector makes an unrepairable
                # internal schedule fail closed instead of silently handing
                # either managed vehicle to SUMO.
                continue
            if not self._joint_unverified_tracking_native_arbitration_allowed(
                state=state,
                simulation_time=simulation_time,
                libsumo=libsumo,
            ):
                continue
            self._adopt_joint_unverified_tracking_native_arbitration(
                vehicle_id=request.vehicle_id,
                simulation_time=simulation_time,
            )
            adopted = True
        return adopted

    def _joint_live_committed_invariant_precedence_hdv_ids(
        self,
        *,
        request: ICVRequest,
        state: Any,
        fixed_occupancies: Sequence[ReservationWindow],
        simulation_time: float,
        libsumo: Any | None,
    ) -> frozenset[str]:
        """Revalidate the HDV side of an immutable ICV-first transaction.

        A crossing commitment removes the ICV from the rolling request set. Its
        pair-specific ``nonblocking_vehicle_ids`` annotation therefore disappears
        on the next frame even though the legal order has already committed. Only
        restore that annotation for the exact, previously committed HDV pair and
        only while every live hard condition remains valid. New occupancies remain
        blockers and can still retime or roll back the transaction.
        """

        committed_pairs = getattr(
            self,
            "joint_invariant_precedence_commitment_pairs",
            set(),
        )
        candidate_blockers = [
            blocker
            for blocker in fixed_occupancies
            if (blocker.vehicle_id, request.vehicle_id) in committed_pairs
            and blocker.source == "sumo_native_hdv"
        ]
        if not candidate_blockers or libsumo is None:
            return frozenset()

        context = self._safety_context_for(
            state,
            libsumo=libsumo,
            simulation_time=simulation_time,
            immediate_entry_prediction=True,
        )
        safety = self._immediate_entry_safety_decision(
            request=request,
            context=context,
            simulation_time=simulation_time,
        )
        allowed_yield_prediction_checks = {
            "conflict_zone_occupied",
            "hdv_rule_conflict",
            "physical_hdv_conflict",
            "hdv_precedence",
            "pet",
        }
        failed_checks = set(getattr(safety, "failed_checks", ()))
        minimum_ttc = float(self.safety_gate.config.minimum_ttc)
        ttc = getattr(context, "ttc", None)
        if (
            failed_checks - allowed_yield_prediction_checks
            or not getattr(context, "exact_junction_foes_available", False)
            or not request.downstream_available
            or not getattr(context, "downstream_available", False)
            or getattr(context, "physical_icv_conflict_vehicle_ids", ())
            or self._sumo_native_leader_blocked(state)
            or (ttc is not None and float(ttc) + 1.0e-9 < minimum_ttc)
        ):
            return frozenset()

        nonblocking_ids: set[str] = set()
        for blocker in candidate_blockers:
            hdv = self.state_by_vehicle.get(blocker.vehicle_id)
            if (
                hdv is None
                or hdv.vehicle_type != "HDV"
                or hdv.inside_target_junction
                or not self._joint_invariant_native_hdv_yield_precedence(
                    ego=state,
                    hdv=hdv,
                )
                or not self._joint_invariant_native_yield_execution_allows(hdv)
            ):
                continue
            nonblocking_ids.add(blocker.vehicle_id)

        if not nonblocking_ids:
            return frozenset()
        pairs = {(hdv_id, request.vehicle_id) for hdv_id in nonblocking_ids}
        sample = (round(float(simulation_time), 6), request.vehicle_id)
        samples = getattr(
            self,
            "_joint_invariant_precedence_retime_suppression_samples",
            set(),
        )
        if sample not in samples:
            samples.add(sample)
            self._joint_invariant_precedence_retime_suppression_samples = samples
            self.joint_invariant_precedence_retime_suppression_steps = (
                getattr(
                    self,
                    "joint_invariant_precedence_retime_suppression_steps",
                    0,
                )
                + 1
            )
        vehicle_ids = getattr(
            self,
            "joint_invariant_precedence_retime_suppression_vehicle_ids",
            set(),
        )
        vehicle_ids.add(request.vehicle_id)
        self.joint_invariant_precedence_retime_suppression_vehicle_ids = vehicle_ids
        recorded_pairs = getattr(
            self,
            "joint_invariant_precedence_retime_suppression_pairs",
            set(),
        )
        recorded_pairs.update(pairs)
        self.joint_invariant_precedence_retime_suppression_pairs = recorded_pairs
        return frozenset(nonblocking_ids)

    def _joint_startup_transaction_hard_safe(
        self,
        *,
        request: ICVRequest,
        state: Any,
        fixed_blockers: Sequence[ReservationWindow],
        simulation_time: float,
        libsumo: Any | None,
    ) -> bool:
        """Keep a committed startup slot unless the live hard gate fails.

        The restart PET margin is a Prepare-time feasibility margin. Once the
        exact gap, grant, and actuator have committed, applying that soft margin
        again on every rolling frame can move the slot behind the very HDV that
        was already proven temporally separated. New physical ICV conflicts and
        every ordinary TTC/PET, downstream, leader, and SUMO safety failure still
        fail closed here.
        """

        if (
            libsumo is None
            or getattr(self, "reservation_entry_right_until", {}).get(
                request.vehicle_id, -math.inf
            )
            <= simulation_time + 1.0e-9
            or state.inside_target_junction
            or any(
                (other := self.state_by_vehicle.get(blocker.vehicle_id)) is None
                or other.vehicle_type != "HDV"
                for blocker in fixed_blockers
            )
        ):
            return False
        blocker_ids = {
            blocker.vehicle_id
            for blocker in fixed_blockers
            if blocker.vehicle_id != request.vehicle_id
        }
        profile_plan = self._joint_conflict_profile_contract_plan(request.vehicle_id)
        profile_passage = (
            profile_plan.passage_for(request.vehicle_id)
            if profile_plan is not None
            else None
        )
        candidate_after = bool(
            request.vehicle_id
            in getattr(self, "joint_staged_hdv_follower_contract_plan_by_vehicle", {})
            or (
                profile_passage is not None
                and profile_passage.conflict_profile_speed_cap_mps is not None
            )
        )
        candidate_before = bool(
            any(
                (blocker_id, request.vehicle_id)
                in (
                    getattr(self, "joint_invariant_precedence_commitment_pairs", set())
                    | getattr(self, "joint_natural_clearance_commitment_pairs", set())
                )
                for blocker_id in blocker_ids
            )
        )
        ordering = (
            "candidate_after"
            if candidate_after
            else "candidate_before"
            if candidate_before
            else "either"
        )
        if blocker_ids and not self._joint_live_occupancy_contract_allows(
            vehicle_id=request.vehicle_id,
            blocker_vehicle_ids=blocker_ids,
            simulation_time=simulation_time,
            boundary="startup_execute",
            ordering=ordering,
            fallback_plan=profile_plan,
        ):
            return False
        context = self._safety_context_for(
            state,
            libsumo=libsumo,
            simulation_time=simulation_time,
            immediate_entry_prediction=True,
        )
        safety = self._immediate_entry_safety_decision(
            request=request,
            context=context,
            simulation_time=simulation_time,
        )
        if request.vehicle_id in getattr(
            self, "joint_staged_hdv_follower_contract_plan_by_vehicle", {}
        ):
            return self._joint_staged_hdv_follower_live_contract_allows(
                state=state,
                request=request,
                context=context,
                safety=safety,
                simulation_time=simulation_time,
                fixed_blockers=fixed_blockers,
            )
        return self._joint_startup_live_hard_gate_allows(
            request=request,
            state=state,
            context=context,
            safety=safety,
        )

    def _joint_startup_live_hard_gate_allows(
        self,
        *,
        request: ICVRequest,
        state: Any,
        context: Any,
        safety: Any,
    ) -> bool:
        simulation_time = float(getattr(state, "simulation_time", 0.0))
        if self._joint_staged_hdv_follower_live_contract_allows(
            state=state,
            request=request,
            context=context,
            safety=safety,
            simulation_time=simulation_time,
        ):
            return True
        lane_nonconflict_contract_open = (
            self._joint_lane_resolved_nonconflict_live_contract_allows(
                state=state,
                request=request,
                context=context,
                safety=safety,
                simulation_time=simulation_time,
                require_current_plan=False,
            )
        )
        return bool(
            getattr(safety, "allowed", False) or lane_nonconflict_contract_open
        ) and bool(
            getattr(context, "exact_junction_foes_available", False)
            and request.downstream_available
            and getattr(context, "downstream_available", False)
            and (
                not getattr(context, "physical_icv_conflict_vehicle_ids", ())
                or lane_nonconflict_contract_open
            )
            and self._longitudinal_leader_info(state)[0] is None
        )

    def _release_startup_entry_latch_for_rolling_safety(
        self,
        *,
        state: Any,
        context: Any,
        safety: Any,
    ) -> bool:
        """Apply soft margins before Commit and hard limits after Commit."""

        simulation_time = float(getattr(state, "simulation_time", math.inf))
        request = self.request_manager.get(state.vehicle_id)
        if request is None and math.isfinite(simulation_time):
            request = self._request_from_state(state, simulation_time)
        atomic_startup_active = bool(
            getattr(self, "v26_residual_control_enabled", False)
            and request is not None
            and self.reservation_entry_right_until.get(state.vehicle_id, -math.inf)
            > simulation_time + 1.0e-9
        )
        if atomic_startup_active and self._joint_startup_live_hard_gate_allows(
            request=request,
            state=state,
            context=context,
            safety=safety,
        ):
            return False
        released = super()._release_startup_entry_latch_for_rolling_safety(
            state=state,
            context=context,
            safety=safety,
        )
        if released and atomic_startup_active:
            self.joint_atomic_startup_hard_rollback_count += 1
            self.joint_atomic_startup_hard_rollback_vehicle_ids.add(state.vehicle_id)
        return released

    def _joint_maximum_reservation_retimes(self) -> int:
        coordination = self.rule_config.get("coordination", {})
        return int(
            coordination.get(
                "joint_maximum_reservation_retimes_per_vehicle",
                coordination.get("maximum_reservation_retimes_per_vehicle", 1),
            )
        )

    def _grant_retime_budget_exhausted(self, grant: Grant) -> bool:
        maximum_retimes = self._joint_maximum_reservation_retimes()
        return bool(
            maximum_retimes >= 0 and grant.delay_retime_count >= maximum_retimes
        )

    def _crossing_commitment_required(self, state: Any) -> bool:
        """Freeze v26 entry rights at the executable rollback boundary.

        The v26 wait trajectory uses the configured comfortable deceleration.
        Its transaction must therefore become immutable before that exact
        stopping envelope is exhausted, rather than relying on a stronger
        emergency-deceleration assumption that the executor will not apply.
        """

        if not getattr(self, "v26_residual_control_enabled", False):
            return super()._crossing_commitment_required(state)
        return not self._joint_atomic_replan_hold_possible(state)

    def _grant_is_physically_displaceable(
        self,
        grant: Grant,
        simulation_time: float,
        *,
        enforce_retime_limit: bool = True,
        allow_same_tick_wait: bool = False,
    ) -> bool:
        if grant.vehicle_id in getattr(
            self, "joint_staged_hdv_follower_prepared_vehicle_ids", set()
        ):
            return False
        maximum_retimes = self._joint_maximum_reservation_retimes()
        if (
            enforce_retime_limit
            and maximum_retimes >= 0
            and grant.delay_retime_count >= maximum_retimes
        ):
            return False
        return super()._grant_is_physically_displaceable(
            grant,
            simulation_time,
            enforce_retime_limit=False,
            allow_same_tick_wait=allow_same_tick_wait,
        )

    def _fixed_occupancy_revalidation_owned_by_rolling_planner(
        self,
        grant: Any,
        simulation_time: float,
    ) -> bool:
        """Let the joint hard projector update comfortably stoppable grants.

        The generic reservation repair is needed for frozen grants, but a
        provisional joint grant is rebuilt against the same fixed occupancies
        later in this control tick. Repairing it first spends a finite failure
        budget on normal MPC updates and can trigger an unnecessary SUMO
        handoff before the learned solve runs.
        """

        if grant.vehicle_id in getattr(
            self, "joint_staged_hdv_follower_prepared_vehicle_ids", set()
        ):
            # A prepared two-phase transaction is frozen and has its own live
            # validation/rollback path.  The generic repairer must never retime
            # its grant between Prepare and Commit.
            return True
        if grant.vehicle_id in getattr(
            self, "sumo_native_arbitration_vehicle_ids", set()
        ):
            # SUMO-native arbitration no longer follows the controlled stop-line
            # target. Its measured/predicted conflict occupancy is the immutable
            # side of this ST transaction, so changing only the Grant timestamp
            # would create a paper-safe schedule without changing the trajectory.
            return True
        return self._grant_is_physically_displaceable(
            grant,
            simulation_time,
            enforce_retime_limit=False,
        )

    def _retime_unsafe_joint_commitment(
        self,
        *,
        request: ICVRequest,
        state: Any,
        fixed_occupancies: Sequence[ReservationWindow],
        simulation_time: float,
        invariant_nonblocking_hdv_ids: AbstractSet[str] = frozenset(),
    ) -> bool:
        """Move an issued slot behind changed occupancies when it is executable."""

        grant_manager = getattr(self, "grant_manager", None)
        if grant_manager is None:
            return False
        grant = grant_manager.active_grant_for(request.vehicle_id, simulation_time)
        if (
            grant is None
            or getattr(grant, "reserved_entry_time", None) is None
            or getattr(grant, "reserved_exit_time", None) is None
            or self._grant_retime_budget_exhausted(grant)
        ):
            return False

        del invariant_nonblocking_hdv_ids
        relevant_fixed = [
            blocker
            for blocker in fixed_occupancies
            if blocker.vehicle_id != request.vehicle_id
        ]
        fixed_vehicle_ids = {blocker.vehicle_id for blocker in relevant_fixed}
        active = [
            blocker
            for blocker in self._active_reservation_windows(simulation_time)
            if blocker.vehicle_id != request.vehicle_id
            and blocker.vehicle_id not in fixed_vehicle_ids
        ]
        previous_entry = float(grant.reserved_entry_time)
        new_entry = self.reservation_manager.next_safe_entry(
            movement_id=request.movement_id,
            lane_id=request.lane_id,
            initial_entry=max(
                float(simulation_time),
                float(request.estimated_arrival_time),
                previous_entry,
            ),
            blockers=active + relevant_fixed,
            predicted_entry_speed_mps=grant.predicted_entry_speed_mps,
            predicted_entry_delay_seconds=grant.predicted_entry_delay_seconds,
            conflict_profile_speed_cap_mps=(grant.conflict_profile_speed_cap_mps),
            conflict_profile_predecessor_ids=(grant.conflict_profile_predecessor_ids),
            conflict_profile_minimum_pet_seconds=(
                grant.conflict_profile_minimum_pet_seconds
            ),
        )
        if new_entry <= previous_entry + 1.0e-9:
            return False
        original_entry = (
            float(grant.original_reserved_entry_time)
            if grant.original_reserved_entry_time is not None
            else previous_entry
        )
        if (
            new_entry
            > simulation_time
            + self.reservation_manager.config.planning_horizon_seconds
            + 1.0e-9
            or new_entry
            > original_entry
            + self.reservation_manager.config.maximum_delay_seconds
            + 1.0e-9
            or not self._reservation_retime_is_dynamically_executable(
                state=state,
                entry_time=new_entry,
                simulation_time=simulation_time,
            )
        ):
            return False

        traversal = self.reservation_manager.config.traversal_seconds
        grace = self.reservation_manager.config.validity_grace_seconds
        self._apply_reservation_retime(
            grant,
            entry_time=new_entry,
            exit_time=new_entry + traversal,
            lane_id=request.lane_id,
            simulation_time=simulation_time,
            valid_until=new_entry + traversal + grace,
            predicted_entry_speed_mps=grant.predicted_entry_speed_mps,
            predicted_entry_delay_seconds=grant.predicted_entry_delay_seconds,
            conflict_profile_speed_cap_mps=(grant.conflict_profile_speed_cap_mps),
            conflict_profile_control_distance_m=(
                grant.conflict_profile_control_distance_m
            ),
            conflict_profile_predecessor_ids=(grant.conflict_profile_predecessor_ids),
            conflict_profile_minimum_pet_seconds=(
                grant.conflict_profile_minimum_pet_seconds
            ),
            retime_counter_deadband_seconds=(self.joint_config.projection_step_seconds),
        )
        self.joint_committed_safety_retime_count = (
            getattr(self, "joint_committed_safety_retime_count", 0) + 1
        )
        self.joint_committed_safety_retime_seconds = float(
            getattr(self, "joint_committed_safety_retime_seconds", 0.0)
        ) + (new_entry - previous_entry)
        vehicle_ids = getattr(self, "joint_committed_safety_retime_vehicle_ids", set())
        vehicle_ids.add(request.vehicle_id)
        self.joint_committed_safety_retime_vehicle_ids = vehicle_ids
        return True

    def _joint_revalidated_projection_inputs(
        self,
        simulation_time: float,
        *,
        libsumo: Any | None,
    ) -> tuple[list[ICVRequest], list[ReservationWindow], tuple[str, ...]]:
        """Stabilize request membership after physical grant repair/fallback."""

        maximum_iterations = max(1, self.joint_config.maximum_controlled_icvs + 1)
        for _ in range(maximum_iterations):
            requests = self._joint_control_requests(simulation_time)
            staged_candidates = self._joint_preprojection_staged_follower_requests(
                requests,
                simulation_time=simulation_time,
            )
            occupancy_requests = list(requests)
            occupancy_requests.extend(staged_candidates)
            candidate_fixed, _ = self._joint_projection_fixed_occupancies(
                occupancy_requests,
                simulation_time=simulation_time,
                libsumo=libsumo,
            )
            self._prepare_joint_staged_followers_before_projection(
                candidate_requests=staged_candidates,
                fixed_occupancies=candidate_fixed,
                simulation_time=simulation_time,
                libsumo=libsumo,
            )
            # Rebuild after Prepare so every frozen ICV appears on the fixed side
            # of the same ST transaction consumed by EFSS and the hard projector.
            requests = self._joint_control_requests(simulation_time)
            fixed, deferred_hdv_ids = self._joint_projection_fixed_occupancies(
                requests,
                simulation_time=simulation_time,
                libsumo=libsumo,
            )
            if self._revalidate_prepared_joint_staged_followers(
                fixed_occupancies=fixed,
                simulation_time=simulation_time,
                libsumo=libsumo,
            ):
                continue
            request_ids = tuple(request.vehicle_id for request in requests)
            self._revalidate_active_reservations_against_fixed_occupancies(
                simulation_time,
                libsumo=libsumo,
                fixed_occupancies=fixed,
            )
            revalidation_requests = self._joint_recoverable_locked_commitment_requests(
                requests,
                simulation_time=simulation_time,
            )
            native_handoff_changed = (
                self._adopt_unsafe_joint_commitment_native_arbitration(
                    revalidation_requests,
                    fixed,
                    simulation_time=simulation_time,
                    libsumo=libsumo,
                )
            )
            refreshed_ids = tuple(
                request.vehicle_id
                for request in self._joint_control_requests(simulation_time)
            )
            if not native_handoff_changed and refreshed_ids == request_ids:
                return requests, fixed, deferred_hdv_ids
        raise RuntimeError(
            "Joint physical grant revalidation did not stabilize within the "
            "controlled-fleet bound."
        )

    def _joint_recoverable_locked_commitment_requests(
        self,
        requests: Sequence[ICVRequest],
        *,
        simulation_time: float,
    ) -> list[ICVRequest]:
        """Include abortable startup rights in this tick's atomic revalidation."""

        by_id = {request.vehicle_id: request for request in requests}
        locked_ids = (
            set(getattr(self, "execution_right_vehicle_ids", set()))
            | set(getattr(self, "crossing_commitment_vehicle_ids", set()))
            | set(getattr(self, "crossing_authorized_vehicle_ids", set()))
            | set(
                getattr(self, "joint_staged_hdv_follower_prepared_vehicle_ids", set())
            )
            | {
                vehicle_id
                for vehicle_id, valid_until in getattr(
                    self, "reservation_entry_right_until", {}
                ).items()
                if valid_until > simulation_time
            }
        )
        added_ids: set[str] = set()
        for vehicle_id in sorted(locked_ids - set(by_id)):
            state = getattr(self, "state_by_vehicle", {}).get(vehicle_id)
            grant_manager = getattr(self, "grant_manager", None)
            grant = (
                grant_manager.active_grant_for(vehicle_id, simulation_time)
                if grant_manager is not None
                else None
            )
            if (
                state is None
                or getattr(state, "vehicle_type", None) != "ICV"
                or getattr(state, "inside_target_junction", False)
                or grant is None
                or not _comfortable_stop_before_line_possible(
                    state,
                    self.rule_config,
                    comfortable_deceleration=(
                        self.joint_config.comfortable_deceleration_mps2
                    ),
                )
            ):
                continue
            by_id[vehicle_id] = self._request_from_state(state, simulation_time)
            added_ids.add(vehicle_id)
        samples = {
            (round(float(simulation_time), 6), vehicle_id) for vehicle_id in added_ids
        }
        new_samples = samples - getattr(
            self,
            "_joint_recoverable_locked_revalidation_samples",
            set(),
        )
        seen_samples = getattr(
            self,
            "_joint_recoverable_locked_revalidation_samples",
            set(),
        )
        seen_samples.update(new_samples)
        self._joint_recoverable_locked_revalidation_samples = seen_samples
        self.joint_recoverable_locked_revalidation_steps = getattr(
            self,
            "joint_recoverable_locked_revalidation_steps",
            0,
        ) + len(new_samples)
        vehicle_ids = getattr(
            self,
            "joint_recoverable_locked_revalidation_vehicle_ids",
            set(),
        )
        vehicle_ids.update(added_ids)
        self.joint_recoverable_locked_revalidation_vehicle_ids = vehicle_ids
        return sorted(
            by_id.values(),
            key=lambda request: (
                request.distance_to_stop_line,
                request.request_time,
                request.vehicle_id,
            ),
        )

    def _joint_control_requests(self, simulation_time: float) -> list[ICVRequest]:
        physically_locked = (
            set(self.execution_right_vehicle_ids)
            | set(self.crossing_commitment_vehicle_ids)
            | set(self.crossing_authorized_vehicle_ids)
            | set(
                getattr(self, "joint_staged_hdv_follower_prepared_vehicle_ids", set())
            )
            | set(getattr(self, "sumo_native_arbitration_vehicle_ids", set()))
            | {
                vehicle_id
                for vehicle_id, valid_until in self.reservation_entry_right_until.items()
                if valid_until > simulation_time
            }
        )
        return sorted(
            (
                request
                for request in self.request_manager.active_requests()
                if request.vehicle_id not in physically_locked
                and request.vehicle_id not in self.joint_native_fallback_vehicle_ids
                and request.vehicle_id not in self.reservation_replan_wait_vehicle_ids
                and simulation_time + 1.0e-9
                >= self.reservation_replan_not_before.get(request.vehicle_id, -math.inf)
                and not request.inside_conflict_zone
            ),
            key=lambda request: (
                request.distance_to_stop_line,
                request.request_time,
                request.vehicle_id,
            ),
        )

    def _maintain_joint_native_fallbacks(self, simulation_time: float) -> None:
        """Recover temporary native fallbacks into the next rolling joint solve."""

        coordination = self.rule_config.get("coordination", {})
        stopped_speed = float(
            self.rule_config.get("metrics", {}).get("stopped_speed_threshold", 0.1)
        )
        if not math.isfinite(stopped_speed) or stopped_speed < 0.0:
            raise ValueError("Stopped speed threshold must be finite and non-negative.")
        cooldown = float(
            coordination.get(
                "joint_native_fallback_recovery_cooldown_seconds",
                2.0 * self.joint_config.control_interval_seconds,
            )
        )
        if cooldown < 0.0:
            raise ValueError(
                "joint_native_fallback_recovery_cooldown_seconds must be non-negative."
            )
        physically_locked = (
            set(self.execution_right_vehicle_ids)
            | set(self.crossing_commitment_vehicle_ids)
            | set(self.crossing_authorized_vehicle_ids)
            | set(
                getattr(self, "joint_staged_hdv_follower_prepared_vehicle_ids", set())
            )
            | set(getattr(self, "sumo_native_arbitration_vehicle_ids", set()))
            | {
                vehicle_id
                for vehicle_id, valid_until in self.reservation_entry_right_until.items()
                if valid_until > simulation_time
            }
            | {
                state.vehicle_id
                for state in self.state_by_vehicle.values()
                if state.vehicle_type == "ICV"
                and self._crossing_commitment_required(state)
            }
        )
        for vehicle_id in tuple(self.joint_native_fallback_vehicle_ids):
            state = self.state_by_vehicle.get(vehicle_id)
            if state is None or (
                vehicle_id not in self.request_manager.requests
                and not state.inside_target_junction
            ):
                self.joint_native_fallback_vehicle_ids.discard(vehicle_id)
                self.joint_native_fallback_reason_by_vehicle.pop(vehicle_id, None)
                continue
            fallback_reason = self.joint_native_fallback_reason_by_vehicle.get(
                vehicle_id
            )
            if fallback_reason is not None and fallback_reason.startswith(
                JOINT_RETIME_BUDGET_NATIVE_ARBITRATION_PREFIX
            ):
                # Reacquiring a request whose bounded physical repair budget is
                # already exhausted would reset the grant counter and recreate
                # revoke/reissue oscillation. SUMO completes this one crossing;
                # the failure remains a penalized actor execution event.
                self.sumo_native_ungranted_vehicle_ids.add(vehicle_id)
                self.sumo_native_delegated_at.setdefault(
                    vehicle_id, float(simulation_time)
                )
                continue
            if (
                fallback_reason == JOINT_NATIVE_HDV_SERVICE_ARBITRATION_REASON
                and self._movement_conflicts_protected_native_hdv(
                    state.movement_id,
                    icv_state=state,
                )
            ):
                # The service HDV has an indeterminate SUMO release time. Keep
                # this ICV under native legal arbitration until that finite
                # service interval ends, while the joint solver treats the ICV
                # as a fixed occupancy for every other controlled vehicle.
                self.sumo_native_ungranted_vehicle_ids.add(vehicle_id)
                self.sumo_native_delegated_at.setdefault(
                    vehicle_id, float(simulation_time)
                )
                continue
            if fallback_reason == JOINT_UNVERIFIED_TRACKING_NATIVE_ARBITRATION_REASON:
                # A moving vehicle past the comfortable braking boundary must
                # stay under native ROW arbitration. If SUMO subsequently
                # brings it to a complete stop before the line, that physical
                # commitment no longer exists: keeping it as a fixed native
                # occupancy would remove the same active request from EFSS and
                # create a permanent self-block. Let the ordinary cooldown
                # path reacquire only this safely stopped case.
                safely_stopped_before_entry = bool(
                    not state.inside_target_junction
                    and float(getattr(state, "speed", 0.0)) <= stopped_speed + 1.0e-9
                    and not self._crossing_commitment_required(state)
                )
                if not safely_stopped_before_entry:
                    self.sumo_native_ungranted_vehicle_ids.add(vehicle_id)
                    self.sumo_native_delegated_at.setdefault(
                        vehicle_id, float(simulation_time)
                    )
                    continue
            delegated_at = float(
                self.sumo_native_delegated_at.get(vehicle_id, simulation_time)
            )
            if temporary_joint_fallback_recovery_allowed(
                simulation_time=simulation_time,
                delegated_at=delegated_at,
                cooldown_seconds=cooldown,
                request_active=vehicle_id in self.request_manager.requests,
                inside_target_junction=bool(state.inside_target_junction),
                physically_locked=vehicle_id in physically_locked,
            ):
                self.joint_native_fallback_vehicle_ids.discard(vehicle_id)
                self.joint_native_fallback_reason_by_vehicle.pop(vehicle_id, None)
                self.sumo_native_ungranted_vehicle_ids.discard(vehicle_id)
                self.sumo_native_delegated_at.pop(vehicle_id, None)
                self.wait_controller.constraints.pop(vehicle_id, None)
                self.reservation_replan_wait_vehicle_ids.discard(vehicle_id)
                self.reservation_replan_not_before.pop(vehicle_id, None)
                self.joint_native_fallback_recovery_count += 1
                self.joint_native_fallback_recovery_vehicle_ids.add(vehicle_id)
                continue
            self.sumo_native_ungranted_vehicle_ids.add(vehicle_id)
            self.sumo_native_delegated_at.setdefault(vehicle_id, float(simulation_time))
        self.joint_native_fallback_vehicle_steps += len(
            self.joint_native_fallback_vehicle_ids
        )

    def _adopt_nonexecutable_joint_passages(
        self,
        plan: JointCoordinationPlan,
        *,
        simulation_time: float,
    ) -> bool:
        coordination = self.rule_config.get("coordination", {})
        maximum_target_delay = float(
            coordination.get("joint_no_regret_maximum_target_delay_seconds", 0.6)
        )
        maximum_delay_retimes = int(
            coordination.get("joint_no_regret_maximum_delay_retimes", 2)
        )
        physically_locked = (
            set(self.execution_right_vehicle_ids)
            | set(self.crossing_commitment_vehicle_ids)
            | set(self.crossing_authorized_vehicle_ids)
            | set(
                getattr(self, "joint_staged_hdv_follower_prepared_vehicle_ids", set())
            )
            | {
                vehicle_id
                for vehicle_id, valid_until in self.reservation_entry_right_until.items()
                if valid_until > simulation_time
            }
            | {
                state.vehicle_id
                for state in self.state_by_vehicle.values()
                if state.inside_target_junction
            }
        )
        projection_hold_ids = {
            vehicle_id
            for vehicle_id in plan.rejected_vehicle_ids
            if vehicle_id not in physically_locked
        }
        native_hdv_arbitration_ids = {
            vehicle_id
            for vehicle_id in projection_hold_ids
            if self._joint_native_hdv_service_arbitration_candidate(vehicle_id)
        }
        projection_hold_ids.difference_update(native_hdv_arbitration_ids)
        native_hdv_approach_ids = {
            vehicle_id
            for vehicle_id in projection_hold_ids
            if self._joint_rejected_hdv_native_approach_candidate(vehicle_id)
        }
        projection_hold_ids.difference_update(native_hdv_approach_ids)
        self.current_joint_projection_native_approach_vehicle_ids = set(
            native_hdv_approach_ids
        )
        for vehicle_id in native_hdv_approach_ids:
            # A temporary HDV occupancy can make the finite-horizon projector
            # reject this ICV even though SUMO still has a legal, continuously
            # observed approach. Keep the request in the next 5 Hz solve and
            # remove only the roadside stop command; this is neither an entry
            # grant nor a sticky native-completion handoff.
            self.reservation_replan_wait_vehicle_ids.discard(vehicle_id)
            self.reservation_replan_not_before.pop(vehicle_id, None)
        native_approach_samples = {
            (float(simulation_time), vehicle_id)
            for vehicle_id in native_hdv_approach_ids
        }
        new_native_approach_samples = (
            native_approach_samples - self._joint_projection_native_approach_samples
        )
        self._joint_projection_native_approach_samples.update(native_approach_samples)
        self.joint_projection_native_approach_vehicle_steps += len(
            new_native_approach_samples
        )
        self.joint_projection_native_approach_vehicle_ids.update(
            native_hdv_approach_ids
        )
        new_native_hdv_arbitration_ids = (
            native_hdv_arbitration_ids - self.joint_native_fallback_vehicle_ids
        )
        for vehicle_id in sorted(new_native_hdv_arbitration_ids):
            grant = self.grant_manager.active_grant_for(vehicle_id, simulation_time)
            if grant is not None:
                self._delegate_grant_to_sumo_native(
                    grant,
                    reason=JOINT_NATIVE_HDV_SERVICE_ARBITRATION_REASON,
                    simulation_time=simulation_time,
                )
            else:
                self.sumo_native_ungranted_vehicle_ids.add(vehicle_id)
                self.sumo_native_delegated_at[vehicle_id] = float(simulation_time)
            self.reservation_replan_wait_vehicle_ids.discard(vehicle_id)
            self.reservation_replan_not_before.pop(vehicle_id, None)
            self.joint_native_fallback_vehicle_ids.add(vehicle_id)
            self.joint_native_fallback_reason_by_vehicle[vehicle_id] = (
                JOINT_NATIVE_HDV_SERVICE_ARBITRATION_REASON
            )
            self.joint_native_fallback_reason_counts[
                JOINT_NATIVE_HDV_SERVICE_ARBITRATION_REASON
            ] += 1
            self.joint_native_hdv_service_arbitration_vehicle_ids.add(vehicle_id)
            self.no_regret_deferred_vehicle_ids_ever.add(vehicle_id)
        self.joint_native_hdv_service_arbitration_count += len(
            new_native_hdv_arbitration_ids
        )
        for vehicle_id in projection_hold_ids:
            self.reservation_replan_wait_vehicle_ids.add(vehicle_id)
            self.reservation_replan_not_before[vehicle_id] = float(simulation_time)
            self.sumo_native_ungranted_vehicle_ids.discard(vehicle_id)
            self.sumo_native_delegated_at.pop(vehicle_id, None)
        for passage in plan.passages:
            self.reservation_replan_wait_vehicle_ids.discard(passage.vehicle_id)
            self.reservation_replan_not_before.pop(passage.vehicle_id, None)
        self.joint_projection_hold_vehicle_steps += len(projection_hold_ids)
        self.joint_projection_hold_vehicle_ids.update(projection_hold_ids)

        reasons: dict[str, str] = {}
        native_fallback_for_planned = bool(
            coordination.get("joint_no_regret_native_fallback_enabled", False)
        )
        if native_fallback_for_planned:
            for passage in plan.passages:
                if passage.vehicle_id in physically_locked:
                    continue
                grant = self.grant_manager.active_grant_for(
                    passage.vehicle_id, simulation_time
                )
                reason = no_regret_takeover_rejection_reason(
                    passage,
                    allow_stopline_start=bool(
                        self.state_by_vehicle.get(passage.vehicle_id) is not None
                        and float(self.state_by_vehicle[passage.vehicle_id].speed)
                        <= float(
                            self.rule_config.get("metrics", {}).get(
                                "stopped_speed_threshold", 0.1
                            )
                        )
                        + 1.0e-9
                        and self._distance_to_stop_line_for_joint(
                            self.state_by_vehicle[passage.vehicle_id]
                        )
                        <= self.joint_config.stopline_release_distance_m + 1.0e-9
                        and passage.target_stopline_time
                        <= simulation_time
                        + self.joint_config.control_interval_seconds
                        + 1.0e-9
                    ),
                    original_target_time=(
                        float(grant.original_reserved_entry_time)
                        if grant is not None
                        and grant.original_reserved_entry_time is not None
                        else None
                    ),
                    delay_retime_count=(
                        int(grant.delay_retime_count) if grant is not None else 0
                    ),
                    maximum_target_delay_seconds=maximum_target_delay,
                    maximum_delay_retimes=maximum_delay_retimes,
                )
                if reason is not None:
                    reasons[passage.vehicle_id] = reason

        new_ids = set(reasons) - self.joint_native_fallback_vehicle_ids
        for vehicle_id in sorted(new_ids):
            reason = reasons[vehicle_id]
            grant = self.grant_manager.active_grant_for(vehicle_id, simulation_time)
            if grant is not None:
                self._delegate_grant_to_sumo_native(
                    grant,
                    reason=reason,
                    simulation_time=simulation_time,
                )
            else:
                self.sumo_native_ungranted_vehicle_ids.add(vehicle_id)
                self.sumo_native_delegated_at[vehicle_id] = float(simulation_time)
            self.reservation_replan_wait_vehicle_ids.discard(vehicle_id)
            self.reservation_replan_not_before.pop(vehicle_id, None)
            self.joint_native_fallback_vehicle_ids.add(vehicle_id)
            self.joint_native_fallback_reason_by_vehicle[vehicle_id] = reason
            self.joint_native_fallback_reason_counts[reason] += 1
            self.no_regret_deferred_vehicle_ids_ever.add(vehicle_id)
        self.joint_native_fallback_count += len(new_ids) + len(
            new_native_hdv_arbitration_ids
        )
        return bool(new_ids or new_native_hdv_arbitration_ids)

    def _joint_rejected_hdv_native_approach_candidate(self, vehicle_id: str) -> bool:
        """Keep an HDV-blocked rejected ICV moving without granting entry.

        A hard HDV occupancy may extend beyond the finite planning horizon. In
        that case the joint projector has no passage to issue, but commanding
        WAIT from the perception boundary would turn that rejection into a
        virtual red signal. SUMO can retain longitudinal/right-of-way control
        while the request remains active for the next rolling joint solve.
        """

        enabled = bool(
            self.rule_config.get("coordination", {}).get(
                "joint_rejected_hdv_native_approach", True
            )
        )
        state = self.state_by_vehicle.get(vehicle_id)
        request = self.request_manager.get(vehicle_id)
        if not (
            enabled
            and state is not None
            and request is not None
            and state.vehicle_type == "ICV"
            and not state.inside_target_junction
            and request.downstream_available
            and not self._native_handoff_has_conflicting_icv(request)
        ):
            return False
        if vehicle_id in getattr(
            self,
            "joint_failed_yield_service_priority_vehicle_ids",
            set(),
        ):
            # A failed ICV-first preview has already exercised its reversible
            # approach. Releasing the stop command while the replacement
            # transaction is still rejected creates a native/wait oscillation
            # and can make an approaching HDV emergency-brake. Keep this ICV
            # staged until one exact live gap is atomically committed.
            return False

        relevant_blockers: list[Any] = []
        for blocker_id in self.current_joint_hard_occupancy_ids:
            if blocker_id == vehicle_id:
                continue
            blocker = self.state_by_vehicle.get(blocker_id)
            if blocker is None:
                return False
            same_lane = bool(
                request.lane_id
                and getattr(blocker, "lane_id", "")
                and request.lane_id == blocker.lane_id
            )
            if not same_lane and not self.reservation_manager.movements_conflict(
                request.movement_id, blocker.movement_id
            ):
                continue
            relevant_blockers.append(blocker)

        return bool(relevant_blockers) and all(
            blocker.vehicle_type == "HDV" for blocker in relevant_blockers
        )

    def _joint_native_hdv_service_arbitration_candidate(self, vehicle_id: str) -> bool:
        """Delegate an unschedulable HDV-only ROW pair without a virtual red."""

        enabled = bool(
            self.rule_config.get("coordination", {}).get(
                "joint_native_hdv_service_sumo_arbitration", False
            )
        )
        state = self.state_by_vehicle.get(vehicle_id)
        request = self.request_manager.get(vehicle_id)
        return bool(
            enabled
            and state is not None
            and request is not None
            and state.vehicle_type == "ICV"
            and not state.inside_target_junction
            and request.downstream_available
            and self._protected_native_hdv_conflict_vehicle_ids(
                state.movement_id,
                icv_state=state,
            )
            and not self._native_handoff_has_conflicting_icv(request)
        )

    def _native_hdv_service_recovery_blockers(
        self,
        hdv_movement_id: str,
        *,
        simulation_time: float,
    ) -> tuple[str, ...]:
        """Make one HDV service followed by one transactionally protected ICV turn."""

        inherited = set(
            super()._native_hdv_service_recovery_blockers(
                hdv_movement_id,
                simulation_time=simulation_time,
            )
        )
        if not getattr(self, "v26_residual_control_enabled", False):
            return tuple(sorted(inherited))
        maximum_distance = float(
            self.rule_config.get("coordination", {}).get(
                "native_hdv_service_recovery_debt_maximum_distance_m",
                self.rule_config.get("request", {}).get("control_zone_distance", 80.0),
            )
        )
        if not math.isfinite(maximum_distance) or maximum_distance <= 0.0:
            raise ValueError("Native-HDV recovery debt distance must be positive.")
        native_fallback_ids = set(
            getattr(self, "joint_native_fallback_vehicle_ids", set())
        )
        for vehicle_id in self.native_hdv_service_recovery_vehicle_ids:
            state = self.state_by_vehicle.get(vehicle_id)
            request = self.request_manager.get(vehicle_id)
            downstream_available = bool(
                request.downstream_available
                if request is not None
                else state is not None and self._downstream_available(state)
            )
            if (
                state is None
                or state.vehicle_type != "ICV"
                or state.inside_target_junction
                or vehicle_id in native_fallback_ids
                or not downstream_available
                or self._distance_to_stop_line_for_joint(state)
                > maximum_distance + 1.0e-9
                or not self.reservation_manager.movements_conflict(
                    state.movement_id, hdv_movement_id
                )
            ):
                continue
            inherited.add(vehicle_id)
        return tuple(sorted(inherited))

    def _adopt_joint_native_hdv_service_revocations(
        self, simulation_time: float
    ) -> bool:
        """Complete an explicitly enabled legacy native-service handoff.

        The base service protector revokes an older conflicting ICV grant and
        places that vehicle behind the atomic-replan barrier. That immediately
        removes it from the joint request set, so the later rejected-passage
        fallback cannot observe it. The v26 contract keeps this path disabled:
        a reversible ICV remains behind that barrier until the protected HDV is
        represented as a fixed occupancy in the next transactional solve.
        """

        service_revoked_ids = {
            grant.vehicle_id
            for grant in self.grant_manager.grants.values()
            if grant.revoke_reason == "native_hdv_service_protection"
        }
        candidates = sorted(
            service_revoked_ids
            & set(self.native_hdv_service_recovery_vehicle_ids)
            - set(self.joint_native_fallback_vehicle_ids)
        )
        adopted: list[str] = []
        for vehicle_id in candidates:
            if not self._joint_native_hdv_service_arbitration_candidate(vehicle_id):
                continue
            self.reservation_replan_wait_vehicle_ids.discard(vehicle_id)
            self.reservation_replan_not_before.pop(vehicle_id, None)
            self.sumo_native_ungranted_vehicle_ids.add(vehicle_id)
            self.sumo_native_delegated_at[vehicle_id] = float(simulation_time)
            self.joint_native_fallback_vehicle_ids.add(vehicle_id)
            self.joint_native_fallback_reason_by_vehicle[vehicle_id] = (
                JOINT_NATIVE_HDV_SERVICE_ARBITRATION_REASON
            )
            self.joint_native_fallback_reason_counts[
                JOINT_NATIVE_HDV_SERVICE_ARBITRATION_REASON
            ] += 1
            self.joint_native_hdv_service_arbitration_vehicle_ids.add(vehicle_id)
            self.no_regret_deferred_vehicle_ids_ever.add(vehicle_id)
            self._record_native_hdv_service_event(
                {
                    "simulation_time": float(simulation_time),
                    "vehicle_id": vehicle_id,
                    "action": "adopt_joint_native_arbitration_after_service_revoke",
                }
            )
            adopted.append(vehicle_id)
        self.joint_native_hdv_service_arbitration_count += len(adopted)
        self.joint_native_fallback_count += len(adopted)
        return bool(adopted)

    def _promote_safe_stopline_commitments(
        self,
        *,
        action: JointCoordinationAction,
        plan: JointCoordinationPlan,
        requests: list[ICVRequest],
        fixed_occupancies: list[ReservationWindow],
        grant_commitments: Sequence[CoordinatedVehiclePassage] = (),
        simulation_time: float,
        libsumo: Any | None,
        statutory_precedence_pairs: AbstractSet[tuple[str, str]] = frozenset(),
    ) -> tuple[JointCoordinationPlan, list[ReservationWindow]]:
        """Commit exact safe gaps before a future target becomes a red signal.

        A staged vehicle may be stopped or still rolling.  Rolling candidates
        receive no entry right until every exact live gate below passes; once
        they pass, requiring an additional stop would add delay without adding
        a safety margin.
        """

        if libsumo is None or self.joint_projector is None:
            return plan, fixed_occupancies
        coordination = self.rule_config.get("coordination", {})
        release_distance = float(
            coordination.get(
                "joint_immediate_commitment_distance_m",
                self.joint_config.stopline_release_distance_m,
            )
        )
        # A stop-required vehicle now stages upstream. It must remain eligible
        # for exact-gap promotion throughout the staging envelope, otherwise
        # the safer staging point becomes an unreleasable virtual red. The small
        # tolerance covers SUMO's finite lane-position precision.
        release_distance = max(
            release_distance,
            self.joint_required_stop_staging_buffer_m + 0.5,
        )
        stopped_speed = float(
            self.rule_config.get("metrics", {}).get("stopped_speed_threshold", 0.1)
        )
        if release_distance <= 0.0 or stopped_speed < 0.0:
            raise ValueError("Joint immediate commitment bounds are invalid.")
        request_by_id = {request.vehicle_id: request for request in requests}
        intent_by_id = {intent.vehicle_id: intent for intent in action.intents}
        precedence_by_yield_vehicle: dict[str, set[str]] = {}
        for priority_id, yield_id in statutory_precedence_pairs:
            precedence_by_yield_vehicle.setdefault(yield_id, set()).add(priority_id)
        committed: list[CoordinatedVehiclePassage] = []
        rolling_committed_ids: set[str] = set()
        nonblocking_by_occupancy: dict[str, set[str]] = {}
        ordered = sorted(
            (request for request in requests if request.vehicle_id in intent_by_id),
            key=lambda request: (
                -request.service_age_at(simulation_time),
                float(request.request_time),
                request.vehicle_id,
            ),
        )
        service_debt_predecessors = self._joint_service_debt_predecessors(
            plan=plan,
            requests=requests,
            simulation_time=simulation_time,
            statutory_precedence_pairs=statutory_precedence_pairs,
        )
        for request in ordered:
            passage = plan.passage_for(request.vehicle_id)
            state = self.state_by_vehicle.get(request.vehicle_id)
            priority_passages = tuple(
                priority_passage
                for priority_id in precedence_by_yield_vehicle.get(
                    request.vehicle_id, ()
                )
                if (priority_passage := plan.passage_for(priority_id)) is not None
            )
            if (
                state is None
                or state.inside_target_junction
                or (
                    passage is not None
                    and any(
                        priority_passage.target_stopline_time
                        <= passage.target_stopline_time + 1.0e-9
                        for priority_passage in priority_passages
                    )
                )
                or self._distance_to_stop_line_for_joint(state)
                > release_distance + 1.0e-9
                or (
                    passage is not None
                    and passage.target_stopline_time
                    <= simulation_time
                    + self.joint_config.control_interval_seconds
                    + 1.0e-9
                )
                or request.vehicle_id in service_debt_predecessors
            ):
                continue
            context = self._safety_context_for(
                state,
                libsumo=libsumo,
                simulation_time=simulation_time,
                immediate_entry_prediction=True,
            )
            safety = self._immediate_entry_safety_decision(
                request=request,
                context=context,
                simulation_time=simulation_time,
            )
            commitment_gap_margin_satisfied = (
                self._joint_immediate_commitment_gap_margin_satisfied(
                    state=state,
                    context=context,
                    stopped_speed=stopped_speed,
                    release_distance=release_distance,
                )
            )
            if (
                not context.exact_junction_foes_available
                or not safety.allowed
                or not request.downstream_available
                or not context.downstream_available
                or not commitment_gap_margin_satisfied
                or not self._native_hdv_priority_allows_controlled_entry(context)
                or self._longitudinal_leader_info(state)[0] is not None
            ):
                continue
            rolling_commitment = bool(float(state.speed) > stopped_speed + 1.0e-9)
            immediate = self._immediate_joint_passage(
                request=request,
                intent=intent_by_id[request.vehicle_id],
                passage=passage,
                simulation_time=simulation_time,
            )
            immediate_window = immediate.as_window(self.joint_config.traversal_seconds)
            # Phase 1 and Phase 2 must use the same physical PET contract.
            # Otherwise a conditionally nonblocking HDV can produce an open
            # immediate reservation that the execution boundary must reject
            # forever. A failed prepare check leaves the future safe slot
            # untouched and never enters the transactional commit set.
            if not self._joint_conditional_nonblocking_entry_pet_safe(
                request=request,
                simulation_time=simulation_time,
                boundary="immediate_commitment_prepare",
                candidate_window=immediate_window,
            ):
                continue
            pairwise_safe = True
            for occupancy in fixed_occupancies:
                if immediate.vehicle_id in occupancy.nonblocking_vehicle_ids:
                    continue
                if self._inside_hdv_occupancy_cleared_for_immediate_commitment(
                    occupancy=occupancy,
                    ego=state,
                    libsumo=libsumo,
                ):
                    nonblocking_by_occupancy.setdefault(
                        occupancy.vehicle_id, set()
                    ).add(immediate.vehicle_id)
                    continue
                same_lane = bool(
                    immediate.lane_id
                    and occupancy.lane_id
                    and immediate.lane_id == occupancy.lane_id
                )
                if (
                    not same_lane
                    and self._inside_hdv_occupancy_is_clearing_for_immediate_commitment(
                        occupancy=occupancy,
                        context=context,
                    )
                    and self._joint_clearing_hdv_pet_safe_for_immediate_commitment(
                        candidate_window=immediate_window,
                        occupancy=occupancy,
                    )
                ):
                    # ``blocks_until_vehicle_clears`` is sampled from the
                    # HDV's current low speed. It must not veto an otherwise
                    # atomic exact-gap commit when the HDV is already inside,
                    # accelerating out, and SUMO foe/ROW plus the robust PET
                    # gate prove that the ICV's physical startup occurs later.
                    nonblocking_by_occupancy.setdefault(
                        occupancy.vehicle_id, set()
                    ).add(immediate.vehicle_id)
                    pair = (occupancy.vehicle_id, immediate.vehicle_id)
                    if pair not in self.joint_clearing_hdv_immediate_commitment_pairs:
                        self.joint_clearing_hdv_immediate_commitment_count += 1
                        self.joint_clearing_hdv_immediate_commitment_pairs.add(pair)
                    continue
                if (
                    not same_lane
                    and not occupancy.blocks_until_vehicle_clears
                    and occupancy.vehicle_id in context.conflicting_vehicle_ids
                    and self._joint_clearing_hdv_pet_safe_for_immediate_commitment(
                        candidate_window=immediate_window,
                        occupancy=occupancy,
                    )
                ):
                    # The broad fixed window was produced before this exact
                    # stop-line probe. Current SUMO foe geometry, statutory
                    # priority and robust TTC/PET have all passed above, so it
                    # is authoritative for this pair only. Other ICVs still see
                    # the original occupancy as hard.
                    nonblocking_by_occupancy.setdefault(
                        occupancy.vehicle_id, set()
                    ).add(immediate.vehicle_id)
                    continue
                if same_lane and abs(
                    immediate.target_stopline_time - occupancy.entry_time
                ) + 1.0e-9 < (
                    self.reservation_manager.config.same_lane_headway_seconds
                ):
                    pairwise_safe = False
                    break
                movements_conflict = self.reservation_manager.movements_conflict(
                    immediate.movement_id, occupancy.movement_id
                )
                if movements_conflict and (
                    occupancy.blocks_until_vehicle_clears
                    or not self.reservation_manager.windows_have_safe_pet(
                        immediate_window, occupancy
                    )
                ):
                    pairwise_safe = False
                    break
            if not pairwise_safe:
                continue
            # An immediate live-gap insertion replaces its own issued slot, but
            # it must still remain separated from every *other* issued grant.
            # Checking only commitments promoted in this call can create an
            # unsafe pair when an older grant is already frozen in the rolling
            # plan.
            for other in (*grant_commitments, *committed):
                if other.vehicle_id == immediate.vehicle_id:
                    continue
                other_window = other.as_window(self.joint_config.traversal_seconds)
                same_lane = bool(
                    immediate.lane_id
                    and other.lane_id
                    and immediate.lane_id == other.lane_id
                )
                if same_lane and abs(
                    immediate.target_stopline_time - other.target_stopline_time
                ) + 1.0e-9 < (
                    self.reservation_manager.config.same_lane_headway_seconds
                ):
                    pairwise_safe = False
                    break
                if self.reservation_manager.movements_conflict(
                    immediate.movement_id, other.movement_id
                ) and not self.reservation_manager.windows_have_safe_pet(
                    immediate_window, other_window
                ):
                    pairwise_safe = False
                    break
            if not pairwise_safe:
                continue
            committed.append(immediate)
            if rolling_commitment:
                # A verified gap can open while a staged ICV is still rolling.
                # Committing here avoids an unnecessary stop/start cycle; the
                # comfortable-stop check above preserves an abort path until
                # the exact SUMO foe, priority, TTC/PET and downstream gates
                # have all passed.
                rolling_committed_ids.add(request.vehicle_id)

        if not committed:
            return plan, fixed_occupancies
        annotated_fixed = [
            replace(
                occupancy,
                nonblocking_vehicle_ids=(
                    occupancy.nonblocking_vehicle_ids
                    | frozenset(nonblocking_by_occupancy.get(occupancy.vehicle_id, ()))
                ),
            )
            for occupancy in fixed_occupancies
        ]
        # Immediate live-gap commitments replace the matching reservation, but
        # every other previously issued grant remains fixed. Omitting those
        # baseline commitments here would let this second projection silently
        # re-open them and recreate a moving-horizon authorization.
        combined_by_id = {passage.vehicle_id: passage for passage in grant_commitments}
        combined_by_id.update({passage.vehicle_id: passage for passage in committed})
        combined_commitments = tuple(
            sorted(
                combined_by_id.values(),
                key=lambda passage: (
                    passage.target_stopline_time,
                    passage.vehicle_id,
                ),
            )
        )
        promoted_plan = self.joint_projector.project(
            action,
            requests=requests,
            fixed_occupancies=annotated_fixed,
            committed_passages=combined_commitments,
            # Exact live safety, not request age, decides whether a stopped ICV
            # is executable in this gap. Non-committed requests retain their
            # aged priority on the next base solve but cannot turn this safe
            # immediate commitment into an implicit red signal.
            service_order_exempt_vehicle_ids=(
                set(request_by_id) - {item.vehicle_id for item in committed}
            ),
            service_order_priority_vehicle_ids=(
                getattr(
                    self,
                    "joint_failed_yield_service_priority_vehicle_ids",
                    set(),
                )
                & set(request_by_id)
            ),
            statutory_precedence_pairs=statutory_precedence_pairs,
        )
        promoted_ids = {passage.vehicle_id for passage in committed}
        self.joint_immediate_commitment_count += len(promoted_ids)
        self.joint_immediate_commitment_vehicle_ids.update(promoted_ids)
        self.joint_rolling_gap_commitment_count += len(rolling_committed_ids)
        self.joint_rolling_gap_commitment_vehicle_ids.update(rolling_committed_ids)
        return promoted_plan, annotated_fixed

    def _joint_immediate_commitment_gap_margin_satisfied(
        self,
        *,
        state: Any,
        context: Any,
        stopped_speed: float,
        release_distance: float,
    ) -> bool:
        """Use the reviewed restart margin only for a stable staged ICV."""

        stable_staged_stop = bool(
            float(state.speed) <= stopped_speed + 1.0e-9
            and self._distance_to_stop_line_for_joint(state)
            <= release_distance + 1.0e-9
        )
        if stable_staged_stop:
            # This is the same exact-foe/PET contract used by the execution
            # reclaim path, but the grant and ST-Graph reservation are now
            # committed in this decision instead of waiting one debounce tick.
            return self._verified_native_gap_margin_satisfied(context)
        return self._robust_icv_gap_margin_satisfied(context)

    def _immediate_joint_passage(
        self,
        *,
        request: ICVRequest,
        intent: Any,
        passage: CoordinatedVehiclePassage | None,
        simulation_time: float,
    ) -> CoordinatedVehiclePassage:
        values = {
            "target_stopline_time": float(simulation_time),
            "earliest_arrival_time": float(simulation_time),
            "latest_no_stop_arrival_time": float(simulation_time),
            "requires_stop": True,
            "projection_delay_seconds": 0.0,
            "source": "joint_exact_gap_immediate_commitment",
            # The grant opens now so actuation starts immediately, but a
            # stopped front bumper still needs finite time to reach the line.
            # Conflict-point projection must start from that physical crossing
            # time rather than the command timestamp.
            "predicted_stopline_speed": max(0.0, float(request.speed)),
            "predicted_stopline_delay_seconds": (
                startup_line_crossing_delay_seconds(
                    distance_to_stop_line_m=max(
                        0.0, float(request.distance_to_stop_line)
                    ),
                    speed_mps=max(0.0, float(request.speed)),
                    acceleration_mps2=(self.joint_config.maximum_acceleration_mps2),
                )
            ),
        }
        if passage is not None:
            return replace(passage, **values)
        target_speed = min(
            self.joint_config.maximum_entry_speed_mps,
            max(
                self.joint_config.minimum_entry_speed_mps,
                float(intent.target_crossing_speed),
            ),
        )
        return CoordinatedVehiclePassage(
            vehicle_id=request.vehicle_id,
            movement_id=request.movement_id,
            lane_id=request.lane_id,
            target_crossing_speed=target_speed,
            priority=float(intent.priority),
            **values,
        )

    def _inside_hdv_occupancy_cleared_for_immediate_commitment(
        self,
        *,
        occupancy: ReservationWindow,
        ego: Any,
        libsumo: Any | None,
    ) -> bool:
        """Drop only an inside HDV window proven clear for this exact lane pair."""

        other = self.state_by_vehicle.get(occupancy.vehicle_id)
        return bool(
            other is not None
            and other.vehicle_type == "HDV"
            and other.inside_target_junction
            and self._inside_vehicle_has_cleared_pair_conflict(
                ego=ego,
                other=other,
                libsumo=libsumo,
            )
        )

    def _inside_hdv_occupancy_is_clearing_for_immediate_commitment(
        self,
        *,
        occupancy: ReservationWindow,
        context: Any,
    ) -> bool:
        """Recognize a live, forward-clearing HDV after exact gap validation."""

        other = self.state_by_vehicle.get(occupancy.vehicle_id)
        stopped_speed = float(
            self.rule_config.get("metrics", {}).get("stopped_speed_threshold", 0.1)
        )
        conflicting_ids = set(getattr(context, "conflicting_vehicle_ids", ()))
        physical_hdv_ids = set(
            getattr(context, "physical_hdv_conflict_vehicle_ids", ())
        )
        return bool(
            occupancy.blocks_until_vehicle_clears
            and other is not None
            and other.vehicle_type == "HDV"
            and other.inside_target_junction
            and occupancy.vehicle_id in conflicting_ids
            and occupancy.vehicle_id in physical_hdv_ids
            and float(other.speed) > stopped_speed + 1.0e-9
            and float(other.acceleration) >= -1.0e-9
            and bool(getattr(context, "exact_junction_foes_available", False))
            and getattr(context, "native_priority_open", None) is True
            and occupancy.vehicle_id
            not in set(getattr(context, "hdv_precedence_vehicle_ids", ()))
        )

    def _joint_clearing_hdv_pet_safe_for_immediate_commitment(
        self,
        *,
        candidate_window: ReservationWindow,
        occupancy: ReservationWindow,
    ) -> bool:
        """Apply the execution handshake PET before a prepare-time exemption."""

        return bool(
            self.reservation_manager.windows_have_safe_pet(
                candidate_window,
                occupancy,
                minimum_pet=self._joint_hdv_response_handshake_minimum_pet(),
            )
        )

    def _assess_joint_diffusion_risk(
        self,
        *,
        context: JointCoordinationContext,
        action: JointCoordinationAction,
        plan: JointCoordinationPlan,
    ) -> JointPlanRiskAssessment | None:
        if (
            self.joint_diffusion_mode == "disabled"
            or self.joint_risk_backend is None
            or not plan.passages
        ):
            return None
        self.joint_diffusion_assessment_count += 1
        latent = getattr(self.joint_intent_provider, "latest_latent", None)
        if latent is None:
            self.joint_diffusion_error_count += 1
            error = "Joint Diffusion requires the current Roadside RSSM latent."
            self.joint_diffusion_errors.append(
                {
                    "simulation_time": context.simulation_time,
                    "status": "latent_unavailable",
                    "error": error,
                }
            )
            return JointPlanRiskAssessment(
                status="latent_unavailable",
                collision_probability=1.0,
                raw_collision_probability=1.0,
                per_horizon_collision_probability=(),
                pair_collision_probabilities={},
                vehicle_collision_probabilities={},
                condition_rms_z=float("inf"),
                checkpoint_id=str(
                    getattr(self.joint_risk_backend, "checkpoint_id", "")
                ),
                control_approved=bool(
                    getattr(self.joint_risk_backend, "control_approved", False)
                ),
                error=error,
            )
        try:
            assessment = self.joint_risk_backend.assess(
                rssm_latent=latent,
                context=context,
                action=action,
                plan=plan,
                seed=int(round(context.simulation_time * 1000.0)) + 17041,
            )
            if not isinstance(assessment, JointPlanRiskAssessment):
                raise TypeError(
                    "Joint Diffusion backend returned an invalid assessment."
                )
            if not (
                0.0 <= assessment.collision_probability <= 1.0
                and math.isfinite(assessment.collision_probability)
            ):
                raise ValueError("Joint Diffusion probability is outside [0, 1].")
            return assessment
        except Exception as exc:
            self.joint_diffusion_error_count += 1
            self.joint_diffusion_errors.append(
                {
                    "simulation_time": context.simulation_time,
                    "status": "backend_error",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            return JointPlanRiskAssessment(
                status="backend_error",
                collision_probability=1.0,
                raw_collision_probability=1.0,
                per_horizon_collision_probability=(),
                pair_collision_probabilities={},
                vehicle_collision_probabilities={},
                condition_rms_z=float("inf"),
                checkpoint_id=str(
                    getattr(self.joint_risk_backend, "checkpoint_id", "")
                ),
                control_approved=bool(
                    getattr(self.joint_risk_backend, "control_approved", False)
                ),
                error=f"{type(exc).__name__}: {exc}",
            )

    def _adopt_joint_diffusion_risk(
        self,
        *,
        assessment: JointPlanRiskAssessment | None,
        plan: JointCoordinationPlan,
        action: JointCoordinationAction,
        simulation_time: float,
    ) -> bool:
        if assessment is None:
            return False
        threshold = (
            self.joint_diffusion_collision_threshold
            * self.joint_effective_collision_threshold_multiplier
        )
        high_risk = bool(
            not assessment.valid_prediction
            or assessment.collision_probability > threshold
        )
        if not high_risk:
            return False
        self.joint_diffusion_high_risk_count += 1
        if self.joint_diffusion_mode == "shadow":
            self.joint_diffusion_shadow_high_risk_count += 1
            return False
        if self.joint_diffusion_mode != "enforce":
            return False
        if not assessment.control_approved:
            raise RuntimeError(
                "Unapproved Joint Diffusion assessment reached enforcement."
            )
        selected = assessment.highest_risk_controlled_vehicle_ids(plan, action)
        new_ids = set(selected) - self.joint_native_fallback_vehicle_ids
        if not new_ids:
            return False
        reason = (
            "joint_diffusion_collision_risk"
            if assessment.valid_prediction
            else f"joint_diffusion_{assessment.status}"
        )
        for vehicle_id in sorted(new_ids):
            grant = self.grant_manager.active_grant_for(vehicle_id, simulation_time)
            if grant is not None:
                self._delegate_grant_to_sumo_native(
                    grant,
                    reason=reason,
                    simulation_time=simulation_time,
                )
            else:
                self.sumo_native_ungranted_vehicle_ids.add(vehicle_id)
                self.sumo_native_delegated_at[vehicle_id] = float(simulation_time)
            self.reservation_replan_wait_vehicle_ids.discard(vehicle_id)
            self.reservation_replan_not_before.pop(vehicle_id, None)
            self.joint_native_fallback_vehicle_ids.add(vehicle_id)
            self.joint_native_fallback_reason_by_vehicle[vehicle_id] = reason
            self.joint_native_fallback_reason_counts[reason] += 1
            self.joint_diffusion_fallback_vehicle_ids.add(vehicle_id)
            self.no_regret_deferred_vehicle_ids_ever.add(vehicle_id)
        self.joint_native_fallback_count += len(new_ids)
        self.joint_diffusion_fallback_count += len(new_ids)
        return True

    def _locked_joint_occupancies(
        self,
        simulation_time: float,
        *,
        excluded_vehicle_ids: AbstractSet[str] = frozenset(),
    ) -> list[ReservationWindow]:
        locked_ids = (
            set(self.execution_right_vehicle_ids)
            | set(self.crossing_commitment_vehicle_ids)
            | set(self.crossing_authorized_vehicle_ids)
            | set(
                getattr(self, "joint_staged_hdv_follower_prepared_vehicle_ids", set())
            )
            | {
                vehicle_id
                for vehicle_id, valid_until in self.reservation_entry_right_until.items()
                if valid_until > simulation_time
            }
        ) - set(excluded_vehicle_ids)
        fixed: list[ReservationWindow] = []
        for vehicle_id in sorted(locked_ids):
            staged_plan = getattr(
                self, "joint_staged_hdv_follower_contract_plan_by_vehicle", {}
            ).get(vehicle_id)
            staged_passage = (
                staged_plan.passage_for(vehicle_id) if staged_plan is not None else None
            )
            if staged_passage is not None:
                fixed.append(
                    staged_passage.as_window(self.joint_config.traversal_seconds)
                )
                continue
            grant = self.grant_manager.active_grant_for(vehicle_id, simulation_time)
            if (
                grant is None
                or grant.reserved_entry_time is None
                or grant.reserved_exit_time is None
            ):
                continue
            fixed.append(
                ReservationWindow(
                    vehicle_id=grant.vehicle_id,
                    movement_id=grant.movement_id,
                    entry_time=float(grant.reserved_entry_time),
                    exit_time=float(grant.reserved_exit_time),
                    natural_entry_time=float(grant.reserved_entry_time),
                    source="joint_startup_right_locked",
                    lane_id=grant.reserved_lane_id or "",
                    predicted_entry_speed_mps=grant.predicted_entry_speed_mps,
                    predicted_entry_delay_seconds=(grant.predicted_entry_delay_seconds),
                    conflict_profile_speed_cap_mps=(
                        getattr(grant, "conflict_profile_speed_cap_mps", None)
                    ),
                    conflict_profile_control_distance_m=(
                        getattr(grant, "conflict_profile_control_distance_m", 0.0)
                    ),
                    conflict_profile_predecessor_ids=(
                        tuple(getattr(grant, "conflict_profile_predecessor_ids", ()))
                    ),
                    conflict_profile_minimum_pet_seconds=(
                        getattr(
                            grant,
                            "conflict_profile_minimum_pet_seconds",
                            None,
                        )
                    ),
                )
            )
        return fixed

    def _grant_consistency_window(
        self,
        grant: Any,
        simulation_time: float,
    ) -> ReservationWindow:
        """Audit a locked grant using the occupancy committed by the ST graph.

        Once an ICV has a physical startup/crossing commitment, its measured
        trajectory can lag the original stop-line slot.  The current hard
        occupancy is then the authoritative transaction record used to schedule
        every other vehicle; comparing a later grant with stale issuance
        metadata would incorrectly report a parallel conflict between two safe
        effective windows.
        """

        contract_plan = self._joint_conflict_profile_contract_plan(grant.vehicle_id)
        contract_passage = (
            contract_plan.passage_for(grant.vehicle_id)
            if contract_plan is not None
            else None
        )
        if (
            contract_passage is not None
            and contract_passage.conflict_profile_speed_cap_mps is not None
            and grant.vehicle_id
            in getattr(
                self,
                "joint_conflict_profile_commitment_vehicle_ids",
                set(),
            )
        ):
            return contract_passage.as_window(
                self.reservation_manager.config.traversal_seconds
            )
        occupancy = getattr(self, "current_joint_hard_occupancies_by_id", {}).get(
            grant.vehicle_id
        )
        if occupancy is not None:
            return occupancy
        return super()._grant_consistency_window(grant, simulation_time)

    def _grants_have_safe_reservations(
        self,
        grant_a: Any,
        grant_b: Any,
        *,
        simulation_time: float | None = None,
    ) -> bool:
        """Audit grants against their frozen incoming-lane conflict geometry.

        A physically committed occupancy may carry an internal SUMO lane and an
        explicit conflict interval.  That representation intentionally loses
        the incoming-lane selector used by the movement conflict matrix.  Probe
        the immutable lanes recorded on both grants first so parallel paths of
        otherwise conflicting movements are not reported as unsafe grants.
        Missing or unresolved geometry falls through to the conservative PET
        audit in the base controller.
        """

        profile_pair = bool(
            grant_b.vehicle_id
            in set(getattr(grant_a, "conflict_profile_predecessor_ids", ()))
            or grant_a.vehicle_id
            in set(getattr(grant_b, "conflict_profile_predecessor_ids", ()))
        )
        if profile_pair and super()._grants_have_safe_reservations(
            grant_a,
            grant_b,
            simulation_time=simulation_time,
        ):
            return True

        lane_a = str(getattr(grant_a, "reserved_lane_id", "") or "")
        lane_b = str(getattr(grant_b, "reserved_lane_id", "") or "")
        if lane_a and lane_b:
            traversal = float(self.reservation_manager.config.traversal_seconds)
            left_probe = ReservationWindow(
                vehicle_id=grant_a.vehicle_id,
                movement_id=grant_a.movement_id,
                entry_time=0.0,
                exit_time=traversal,
                natural_entry_time=0.0,
                source="joint_grant_lane_geometry_probe",
                lane_id=lane_a,
            )
            right_probe = ReservationWindow(
                vehicle_id=grant_b.vehicle_id,
                movement_id=grant_b.movement_id,
                entry_time=0.0,
                exit_time=traversal,
                natural_entry_time=0.0,
                source="joint_grant_lane_geometry_probe",
                lane_id=lane_b,
            )
            if not self.reservation_manager.pair_conflict_intervals(
                left_probe, right_probe
            ):
                return True

        # A frozen conflict-profile contract is pair-specific: it proves the
        # follower's order only against the predecessors recorded in that
        # contract. Once the vehicle is physically committed, later vehicles
        # are scheduled against its measured point occupancy in the current
        # ST transaction. Reusing the frozen stop-line trajectory for such a
        # new successor can disagree with the transaction that issued the
        # successor grant and create a false parallel-grant violation. Lane
        # geometry is checked first because an explicit measured interval no
        # longer carries enough information to disprove a movement-level foe.
        current_occupancies = getattr(self, "current_joint_hard_occupancies_by_id", {})
        left_occupancy = current_occupancies.get(grant_a.vehicle_id)
        right_occupancy = current_occupancies.get(grant_b.vehicle_id)
        if not profile_pair and (
            left_occupancy is not None or right_occupancy is not None
        ):
            left = left_occupancy or _window_from_grant(grant_a)
            right = right_occupancy or _window_from_grant(grant_b)
            if (
                left.vehicle_id in right.nonblocking_vehicle_ids
                or right.vehicle_id in left.nonblocking_vehicle_ids
            ):
                return True
            if (
                left.blocks_until_vehicle_clears or right.blocks_until_vehicle_clears
            ) and self.reservation_manager.movements_conflict(
                left.movement_id,
                right.movement_id,
            ):
                return False
            return self.reservation_manager.windows_have_safe_pet(left, right)
        return super()._grants_have_safe_reservations(
            grant_a,
            grant_b,
            simulation_time=simulation_time,
        )

    def _active_joint_grant_commitments(
        self,
        requests: Sequence[ICVRequest],
        *,
        simulation_time: float,
    ) -> tuple[CoordinatedVehiclePassage, ...]:
        """Freeze only physically committed grants in the rolling solve.

        An issued upstream reservation is still a provisional MPC target while
        the vehicle can comfortably stop.  Treating every issued grant as an
        immutable absolute time made a cleared gap unusable and allowed later
        arrivals to create a cascade of safety retimes.  The learned actor and
        hard projector may therefore reschedule a physically displaceable grant;
        crossing/startup rights and non-stoppable approaches remain immutable.
        """

        previous_by_id = (
            {
                passage.vehicle_id: passage
                for passage in self.current_joint_plan.passages
            }
            if self.current_joint_plan is not None
            else {}
        )
        stopped_speed = float(
            self.rule_config.get("metrics", {}).get("stopped_speed_threshold", 0.1)
        )
        commitments: list[CoordinatedVehiclePassage] = []
        for request in requests:
            grant = self.grant_manager.active_grant_for(
                request.vehicle_id, simulation_time
            )
            if (
                grant is None
                or grant.phase_id != "reservation_timeline"
                or grant.reserved_entry_time is None
                or grant.reserved_exit_time is None
            ):
                continue
            # An ST-Graph commit is atomic for one rolling-horizon decision,
            # but an upstream grant remains provisional across decisions while
            # a comfortable stop is still possible. Freezing it here would
            # turn normal MPC replanning into a sequence of per-vehicle repairs
            # and can invert same-lane service order. Physical startup/crossing
            # commitments alone survive as immutable passages.
            if self._grant_is_physically_displaceable(
                grant,
                simulation_time,
                enforce_retime_limit=False,
            ):
                continue
            entry_time = float(grant.reserved_entry_time)
            natural_entry = max(
                simulation_time,
                min(entry_time, float(request.estimated_arrival_time)),
            )
            delay = max(0.0, entry_time - natural_entry)
            previous = previous_by_id.get(request.vehicle_id)
            requires_stop = bool(
                (previous.requires_stop if previous is not None else False)
                or (
                    float(request.speed) <= stopped_speed + 1.0e-9
                    and float(request.distance_to_stop_line)
                    <= self.joint_required_stop_staging_buffer_m + 0.5
                )
            )
            target_speed = min(
                self.joint_config.maximum_entry_speed_mps,
                max(
                    self.joint_config.minimum_entry_speed_mps,
                    (
                        float(previous.target_crossing_speed)
                        if previous is not None
                        else float(
                            grant.predicted_entry_speed_mps
                            if grant.predicted_entry_speed_mps is not None
                            else request.speed
                        )
                    ),
                ),
            )
            latest_no_stop = None
            if not requires_stop:
                latest_no_stop = max(
                    entry_time,
                    (
                        float(previous.latest_no_stop_arrival_time)
                        if previous is not None
                        and previous.latest_no_stop_arrival_time is not None
                        else entry_time
                    ),
                )
            commitments.append(
                CoordinatedVehiclePassage(
                    vehicle_id=request.vehicle_id,
                    movement_id=request.movement_id,
                    # SUMO may select another legal connection lane while the
                    # vehicle approaches the junction. The current request is
                    # the authoritative physical geometry; the unchanged
                    # absolute grant time is reprojected against that lane and
                    # synchronized back to the grant after the plan is safe.
                    lane_id=request.lane_id or grant.reserved_lane_id or "",
                    target_stopline_time=entry_time,
                    target_crossing_speed=target_speed,
                    earliest_arrival_time=natural_entry,
                    latest_no_stop_arrival_time=latest_no_stop,
                    requires_stop=requires_stop,
                    priority=(
                        float(previous.priority) if previous is not None else 1.0
                    ),
                    projection_delay_seconds=delay,
                    source="joint_issued_grant_commitment",
                    predicted_stopline_speed=grant.predicted_entry_speed_mps,
                    predicted_stopline_delay_seconds=float(
                        grant.predicted_entry_delay_seconds
                    ),
                    conflict_profile_speed_cap_mps=(
                        grant.conflict_profile_speed_cap_mps
                    ),
                    conflict_profile_control_distance_m=(
                        grant.conflict_profile_control_distance_m
                    ),
                    conflict_profile_predecessor_ids=(
                        grant.conflict_profile_predecessor_ids
                    ),
                    conflict_profile_minimum_pet_seconds=(
                        grant.conflict_profile_minimum_pet_seconds
                    ),
                    scheduled_arrival_delay_seconds=delay,
                    free_flow_earliest_arrival=bool(
                        previous is not None
                        and previous.free_flow_earliest_arrival
                        and delay <= 1.0e-9
                    ),
                )
            )
        return tuple(
            sorted(
                commitments,
                key=lambda passage: (
                    passage.target_stopline_time,
                    passage.vehicle_id,
                ),
            )
        )

    def _synchronize_joint_grants(
        self,
        *,
        plan: JointCoordinationPlan,
        requests: list[ICVRequest],
        fixed_occupancies: list[ReservationWindow],
        simulation_time: float,
    ) -> list[Any]:
        passage_by_id = {item.vehicle_id: item for item in plan.passages}
        request_by_id = {item.vehicle_id: item for item in requests}
        for passage in plan.passages:
            state = self.state_by_vehicle.get(passage.vehicle_id)
            if passage.conflict_profile_speed_cap_mps is not None:
                self.joint_conflict_speed_profiles[passage.vehicle_id] = (
                    float(passage.conflict_profile_speed_cap_mps),
                    float(passage.conflict_profile_control_distance_m),
                    tuple(passage.conflict_profile_predecessor_ids),
                )
            elif state is None or not state.inside_target_junction:
                self.joint_conflict_speed_profiles.pop(passage.vehicle_id, None)
                self.joint_conflict_profile_progress_m.pop(passage.vehicle_id, None)
                self.joint_conflict_profile_last_observation.pop(
                    passage.vehicle_id, None
                )
                self.joint_conflict_profile_inside_vehicle_ids.discard(
                    passage.vehicle_id
                )
        physically_locked = (
            set(self.execution_right_vehicle_ids)
            | set(self.crossing_commitment_vehicle_ids)
            | set(self.crossing_authorized_vehicle_ids)
            | set(
                getattr(self, "joint_staged_hdv_follower_prepared_vehicle_ids", set())
            )
            | set(getattr(self, "sumo_native_arbitration_vehicle_ids", set()))
            | {
                vehicle_id
                for vehicle_id, valid_until in self.reservation_entry_right_until.items()
                if valid_until > simulation_time
            }
            | {
                state.vehicle_id
                for state in self.state_by_vehicle.values()
                if state.inside_target_junction
            }
        )
        for grant in tuple(self.grant_manager.grants.values()):
            if grant.grant_status != GRANT_ACTIVE:
                continue
            passage = passage_by_id.get(grant.vehicle_id)
            if grant.vehicle_id in physically_locked and passage is None:
                continue
            if passage is None:
                state = self.state_by_vehicle.get(grant.vehicle_id)
                if (
                    grant.vehicle_id in request_by_id
                    and state is not None
                    and not state.inside_target_junction
                ):
                    if not self._joint_atomic_replan_hold_possible(state):
                        raise RuntimeError(
                            "Joint plan omitted an irreversible active grant: "
                            f"{grant.vehicle_id}"
                        )
                    self._revoke_grant_for_atomic_replan(
                        grant,
                        reason="joint_plan_replaced",
                        simulation_time=simulation_time,
                    )
                    if not self._retain_stoppable_joint_replan_hold(
                        vehicle_id=grant.vehicle_id,
                        simulation_time=simulation_time,
                    ):
                        raise RuntimeError(
                            "Joint plan replacement lost its controlled rollback: "
                            f"{grant.vehicle_id}"
                        )
                else:
                    self.grant_manager.revoke(
                        grant.vehicle_id,
                        "joint_plan_replaced",
                    )
                continue
            entry_time = passage.target_stopline_time
            if (
                grant.vehicle_id in self.current_joint_grant_commitment_vehicle_ids
                and grant.reserved_entry_time is not None
                and entry_time
                > float(grant.reserved_entry_time)
                + self.joint_config.projection_step_seconds
                + 1.0e-9
            ):
                raise RuntimeError(
                    "Joint projection postponed an issued grant outside the "
                    f"commitment window: {grant.vehicle_id}"
                )
            self._apply_reservation_retime(
                grant,
                entry_time=entry_time,
                exit_time=(entry_time + self.joint_config.traversal_seconds),
                lane_id=passage.lane_id,
                simulation_time=simulation_time,
                valid_until=(
                    entry_time
                    + self.joint_config.traversal_seconds
                    + self.reservation_manager.config.validity_grace_seconds
                ),
                provisional=(
                    grant.vehicle_id
                    not in self.current_joint_grant_commitment_vehicle_ids
                ),
                predicted_entry_speed_mps=(passage.predicted_stopline_speed),
                predicted_entry_delay_seconds=(
                    passage.predicted_stopline_delay_seconds
                ),
                conflict_profile_speed_cap_mps=(passage.conflict_profile_speed_cap_mps),
                conflict_profile_control_distance_m=(
                    passage.conflict_profile_control_distance_m
                ),
                conflict_profile_predecessor_ids=(
                    passage.conflict_profile_predecessor_ids
                ),
                conflict_profile_minimum_pet_seconds=(
                    passage.conflict_profile_minimum_pet_seconds
                ),
                retime_counter_deadband_seconds=(
                    self.joint_config.projection_step_seconds
                ),
            )
        missing = [
            passage.as_window(self.joint_config.traversal_seconds)
            for passage in plan.passages
            if passage.vehicle_id not in self.joint_native_fallback_vehicle_ids
            if self.grant_manager.active_grant_for(passage.vehicle_id, simulation_time)
            is None
        ]
        grants = self.grant_manager.issue_for_reservations(
            reservations=missing,
            requests=requests,
            vehicle_types=self.vehicle_types,
            simulation_time=simulation_time,
            validity_grace_seconds=(
                self.reservation_manager.config.validity_grace_seconds
            ),
        )
        self.grant_issued_count += len(grants)
        self.reservation_grant_count += len(grants)
        self.reservation_plan_count += 1
        self.reservation_rejected_count += len(plan.rejected_vehicle_ids)
        self.reservation_delays.extend(
            passage.projection_delay_seconds for passage in plan.passages
        )
        self.reservation_safe_conflicting_pair_count += len(plan.conflict_schedule)
        if grants:
            self.granting_decision_count += 1
            self.maximum_grants_per_decision = max(
                self.maximum_grants_per_decision,
                len(grants),
            )
        if len(grants) > 1:
            self.parallel_grant_decision_count += 1
        if len({grant.movement_id for grant in grants}) > 1:
            self.multi_movement_grant_decision_count += 1
        for grant in grants:
            self.rows["grant_log"].append(
                {"simulation_time": simulation_time, **grant.to_dict()}
            )
        return grants

    def _record_joint_plan(
        self,
        *,
        action: JointCoordinationAction,
        plan: JointCoordinationPlan,
        fixed_occupancies: list[ReservationWindow],
    ) -> None:
        intent_by_id = {intent.vehicle_id: intent for intent in action.intents}
        finite_pets = [
            item.pet_seconds
            for item in plan.conflict_schedule
            if math.isfinite(item.pet_seconds)
        ]
        minimum_pet = min(finite_pets, default=None)
        projection_audit = (
            self.joint_projector.latest_audit
            if isinstance(self.joint_projector, V26ResidualCoordinationProjector)
            else None
        )
        common = {
            "simulation_time": plan.simulation_time,
            "schema_version": JOINT_COORDINATION_SCHEMA,
            "policy_source": action.source,
            "no_stop_vehicle_count": plan.no_stop_vehicle_count,
            "planned_vehicle_count": len(plan.passages),
            "rejected_vehicle_ids": _json(plan.rejected_vehicle_ids),
            "efss_rejections": _json(
                [
                    {"vehicle_id": item.vehicle_id, "reason": item.reason}
                    for item in projection_audit.efss_result.rejections
                ]
                if projection_audit is not None
                else []
            ),
            "st_graph_rejections": _json(
                [
                    {"vehicle_id": item.vehicle_id, "reason": item.reason}
                    for item in projection_audit.transaction_result.rejections
                ]
                if projection_audit is not None
                else []
            ),
            "st_graph_status": (
                projection_audit.transaction_result.status
                if projection_audit is not None
                else ""
            ),
            "fixed_occupancy_vehicle_ids": _json(
                sorted({item.vehicle_id for item in fixed_occupancies})
            ),
            "fixed_occupancy_contracts": _json(
                [
                    {
                        "vehicle_id": item.vehicle_id,
                        "movement_id": item.movement_id,
                        "lane_id": item.lane_id,
                        "geometry_lane_id": item.geometry_lane_id,
                        "entry_time": item.entry_time,
                        "exit_time": item.exit_time,
                        "source": item.source,
                        "nonblocking_vehicle_ids": sorted(item.nonblocking_vehicle_ids),
                        "blocks_until_vehicle_clears": (
                            item.blocks_until_vehicle_clears
                        ),
                    }
                    for item in fixed_occupancies
                ]
            ),
            "probabilistic_stopped_hdv_vehicle_ids": _json(
                self.current_probabilistic_hdv_ids
            ),
            "pairwise_conflict_count": len(plan.conflict_schedule),
            "minimum_projected_pet_seconds": minimum_pet,
            "all_hard_constraints_satisfied": (plan.all_hard_constraints_satisfied),
            "service_order_barrier_vehicle_ids": _json(
                plan.service_order_barrier_vehicle_ids
            ),
            "service_order_inversion_count": plan.service_order_inversion_count,
            "joint_diffusion_mode": self.joint_diffusion_mode,
            "joint_diffusion_status": (
                self.current_joint_diffusion_assessment.status
                if self.current_joint_diffusion_assessment is not None
                else "disabled_or_not_evaluated"
            ),
            "joint_diffusion_collision_probability": (
                self.current_joint_diffusion_assessment.collision_probability
                if self.current_joint_diffusion_assessment is not None
                else None
            ),
            "joint_diffusion_effective_threshold": (
                self.joint_diffusion_collision_threshold
                * self.joint_effective_collision_threshold_multiplier
            ),
            "joint_diffusion_vehicle_probabilities": _json(
                self.current_joint_diffusion_assessment.vehicle_collision_probabilities
                if self.current_joint_diffusion_assessment is not None
                else {}
            ),
        }
        passages = plan.passages or (None,)
        for passage in passages:
            intent = (
                intent_by_id.get(passage.vehicle_id) if passage is not None else None
            )
            self.rows["joint_coordination_plans"].append(
                {
                    **common,
                    "vehicle_id": passage.vehicle_id if passage else "",
                    "movement_id": passage.movement_id if passage else "",
                    "lane_id": passage.lane_id if passage else "",
                    "raw_priority": intent.priority if intent else None,
                    "raw_desired_arrival_time": (
                        intent.desired_arrival_time if intent else None
                    ),
                    "raw_target_crossing_speed": (
                        intent.target_crossing_speed if intent else None
                    ),
                    "raw_flexibility": intent.flexibility if intent else None,
                    "target_stopline_time": (
                        passage.target_stopline_time if passage else None
                    ),
                    "target_crossing_speed": (
                        passage.target_crossing_speed if passage else None
                    ),
                    "earliest_arrival_time": (
                        passage.earliest_arrival_time if passage else None
                    ),
                    "latest_no_stop_arrival_time": (
                        passage.latest_no_stop_arrival_time if passage else None
                    ),
                    "requires_stop": passage.requires_stop if passage else None,
                    "projection_delay_seconds": (
                        passage.projection_delay_seconds if passage else None
                    ),
                    "scheduled_arrival_delay_seconds": (
                        passage.scheduled_arrival_delay_seconds if passage else None
                    ),
                    "free_flow_earliest_arrival": (
                        passage.free_flow_earliest_arrival if passage else None
                    ),
                    "predicted_stopline_speed": (
                        passage.predicted_stopline_speed if passage else None
                    ),
                    "predicted_stopline_delay_seconds": (
                        passage.predicted_stopline_delay_seconds if passage else None
                    ),
                    "conflict_profile_speed_cap_mps": (
                        passage.conflict_profile_speed_cap_mps if passage else None
                    ),
                    "conflict_profile_control_distance_m": (
                        passage.conflict_profile_control_distance_m if passage else None
                    ),
                    "conflict_profile_predecessor_ids": _json(
                        passage.conflict_profile_predecessor_ids if passage else ()
                    ),
                    "conflict_profile_minimum_pet_seconds": (
                        passage.conflict_profile_minimum_pet_seconds
                        if passage
                        else None
                    ),
                }
            )
        self.joint_plan_count += 1
        self.joint_policy_source_counts[action.source] += 1
        self.joint_planned_vehicle_steps += len(plan.passages)
        self.joint_no_stop_vehicle_steps += plan.no_stop_vehicle_count
        self.joint_continuous_coordination_vehicle_steps += (
            self._joint_continuously_coordinated_vehicle_count(plan)
        )
        self.joint_required_stop_vehicle_steps += sum(
            item.requires_stop for item in plan.passages
        )
        conflict_profiles = [
            item
            for item in plan.passages
            if item.conflict_profile_speed_cap_mps is not None
        ]
        self.joint_conflict_profile_planned_vehicle_steps += len(conflict_profiles)
        self.joint_conflict_profile_planned_vehicle_ids.update(
            item.vehicle_id for item in conflict_profiles
        )
        self.joint_rejected_vehicle_steps += len(plan.rejected_vehicle_ids)
        self.joint_projection_delays.extend(
            item.projection_delay_seconds for item in plan.passages
        )
        if minimum_pet is not None:
            self.joint_minimum_projected_pets.append(minimum_pet)

    def _record_joint_roadside_decision(
        self,
        *,
        simulation_time: float,
        action: JointCoordinationAction,
        plan: JointCoordinationPlan,
        grant_count: int,
    ) -> None:
        protected_requests = [
            request
            for request in self.request_manager.active_requests()
            if request.distance_to_stop_line
            <= self.joint_config.service_order_protection_distance_m + 1.0e-9
            and request.service_age_at(simulation_time) + 1.0e-9
            >= self.joint_config.service_order_protection_age_seconds
        ]
        protected_request = max(
            protected_requests,
            key=lambda request: (
                request.service_age_at(simulation_time),
                -request.request_time,
                request.vehicle_id,
            ),
            default=None,
        )
        self.rows["phase_decisions"].append(
            {
                "simulation_time": simulation_time,
                "selected_phase_id": JOINT_ROADSIDE_STATE,
                "candidate_scores": "{}",
                "selection_reason": plan.source,
                "current_phase_age": simulation_time,
                "phase_changed": False,
                "grant_count": grant_count,
                "candidate_count": 0,
                "feasible_candidate_count": 0,
                "infeasible_candidate_count": 0,
                "rejection_reasons": _json(
                    {"hard_projection_rejected": len(plan.rejected_vehicle_ids)}
                ),
                "selected_reservation_candidate_id": "",
                "reservation_candidate_features": "{}",
                "reservation_candidate_mask": "{}",
                "reservation_candidate_plans": _json(
                    [asdict(item) for item in plan.passages]
                ),
                "reservation_model_scores": "{}",
                "reservation_model_risks": "{}",
                "reservation_selection_source": action.source,
                "reservation_model_error": "",
                "protected_request_vehicle_id": (
                    protected_request.vehicle_id
                    if protected_request is not None
                    else ""
                ),
                "protected_request_age": (
                    protected_request.service_age_at(simulation_time)
                    if protected_request is not None
                    else 0.0
                ),
                "no_regret_deferred_vehicle_ids": _json(
                    sorted(self.joint_native_fallback_vehicle_ids)
                ),
            }
        )

    def _release_verified_native_gap(
        self,
        *,
        state: Any,
        request: ICVRequest,
        grant: Any | None,
        context: Any,
        immediate_safety: Any,
        simulation_time: float,
    ) -> bool:
        """Reclaim a continuously verified idle gap for a staged joint passage.

        A required-stop passage can miss an earlier native gap while SUMO yields
        to an HDV. Keeping its old future timestamp after that HDV clears creates
        a self-reinforcing stop/replan loop. This execution correction is only
        allowed when the current joint plan still owns the vehicle, no other ICV
        reservation would be displaced, and the exact SUMO foe plus TTC/PET gate
        stays open for the configured debounce interval.
        """

        exact_hdv_first_clearance = self._joint_exact_hdv_first_gap_execution_allowed(
            request=request,
            context=context,
            safety=immediate_safety,
        )
        effective_safety = immediate_safety
        if exact_hdv_first_clearance:
            effective_safety = replace(
                immediate_safety,
                allowed=True,
                failed_checks=(),
                override_action=None,
                decision_trace=tuple(immediate_safety.decision_trace)
                + ("hdv_first_precedence_discharged_by_exact_joint_gap",),
            )

        if not self._joint_stopped_safe_gap_reclaim_candidate(
            state=state,
            request=request,
            grant=grant,
            context=context,
            immediate_safety=effective_safety,
            simulation_time=simulation_time,
        ):
            self.joint_stopped_safe_gap_open_since.pop(state.vehicle_id, None)
            return False

        integration = self.rule_config.get("integration", {})
        rolling_reclaim = self._joint_safe_gap_reclaim_is_rolling(state)
        debounce_key = (
            "joint_rolling_safe_gap_reclaim_seconds"
            if rolling_reclaim
            else "joint_stopped_safe_gap_reclaim_seconds"
        )
        debounce_default = 0.0 if rolling_reclaim else 0.2
        required_open_seconds = float(integration.get(debounce_key, debounce_default))
        if not math.isfinite(required_open_seconds) or required_open_seconds < 0.0:
            raise ValueError(f"{debounce_key} must be non-negative.")
        opened_at = self.joint_stopped_safe_gap_open_since.setdefault(
            state.vehicle_id, simulation_time
        )
        if simulation_time - opened_at + 1.0e-9 < required_open_seconds:
            return False

        released = super()._release_verified_native_gap(
            state=state,
            request=request,
            grant=grant,
            context=context,
            immediate_safety=effective_safety,
            simulation_time=simulation_time,
        )
        self.joint_stopped_safe_gap_open_since.pop(state.vehicle_id, None)
        if released:
            if rolling_reclaim:
                self.joint_rolling_safe_gap_reclaim_count += 1
                self.joint_rolling_safe_gap_reclaim_vehicle_ids.add(state.vehicle_id)
            else:
                self.joint_stopped_safe_gap_reclaim_count += 1
                self.joint_stopped_safe_gap_reclaim_vehicle_ids.add(state.vehicle_id)
            if exact_hdv_first_clearance:
                self._record_joint_exact_hdv_first_gap_clearance(
                    vehicle_id=state.vehicle_id,
                    hdv_vehicle_ids=context.hdv_precedence_vehicle_ids,
                    simulation_time=simulation_time,
                )
        return released

    def _verified_native_gap_priority_authority_allows(self, context: Any) -> bool:
        """Allow a joint-owned release through an exactly verified empty gap.

        SUMO's link-open flag includes static minor-link priority and can remain
        false even when its exact foe query contains no live conflict. The joint
        scheduler may use that otherwise idle gap, but only when every dynamic
        conflict channel is empty. Ordinary rule control retains SUMO authority.
        """

        if context.native_priority_open is True:
            return True
        conflict_fields = (
            "conflicting_vehicle_ids",
            "hdv_conflict_vehicle_ids",
            "physical_hdv_conflict_vehicle_ids",
            "hdv_precedence_vehicle_ids",
            "physical_icv_conflict_vehicle_ids",
        )
        return bool(
            context.native_priority_open is False
            and context.exact_junction_foes_available
            and not getattr(context, "conflict_zone_occupied", False)
            and not any(getattr(context, field, ()) for field in conflict_fields)
        )

    def _joint_exact_hdv_first_gap_execution_allowed(
        self,
        *,
        request: ICVRequest,
        context: Any,
        safety: Any,
    ) -> bool:
        """Discharge an HDV-first order only after its exact conflict gap opens.

        ``hdv_precedence`` records the ordered fact that the HDV was predicted to
        clear first. It is not a permanent veto after SUMO's exact link state and
        the current transactional occupancy both prove that this same ICV may use
        the following temporal gap. Every unrelated hard failure remains closed.
        """

        coordination = self.rule_config.get("coordination", {})
        if not bool(coordination.get("joint_exact_hdv_first_gap_execution", False)):
            return False
        failed_checks = set(getattr(safety, "failed_checks", ()))
        precedence_ids = set(getattr(context, "hdv_precedence_vehicle_ids", ()))
        conflict_ids = set(getattr(context, "conflicting_vehicle_ids", ()))
        if (
            getattr(safety, "allowed", False)
            or failed_checks != {"hdv_precedence"}
            or not precedence_ids
            or conflict_ids != precedence_ids
            or not getattr(context, "exact_junction_foes_available", False)
            or getattr(context, "native_priority_open", None) is not True
            or not request.downstream_available
            or not getattr(context, "downstream_available", False)
            or getattr(context, "physical_icv_conflict_vehicle_ids", ())
            or not set(getattr(context, "hdv_conflict_vehicle_ids", ()))
            <= precedence_ids
            or not set(getattr(context, "physical_hdv_conflict_vehicle_ids", ()))
            <= precedence_ids
            or precedence_ids & set(getattr(self, "emergency_vehicle_ids", set()))
        ):
            return False

        required_pet = float(
            coordination.get(
                "joint_exact_hdv_first_gap_minimum_pet_seconds",
                coordination.get(
                    "safe_gap_minimum_hdv_pet_seconds",
                    self.safety_gate.config.minimum_pet,
                ),
            )
        )
        if (
            not math.isfinite(required_pet)
            or required_pet + 1.0e-9 < self.safety_gate.config.minimum_pet
        ):
            raise ValueError(
                "joint_exact_hdv_first_gap_minimum_pet_seconds must be finite "
                "and no smaller than the hard PET threshold."
            )
        if (
            context.pet is None
            or context.pet + 1.0e-9 < required_pet
            or (
                context.ttc is not None
                and context.ttc + 1.0e-9 < self.safety_gate.config.minimum_ttc
            )
        ):
            return False

        occupancies = getattr(self, "current_joint_hard_occupancies_by_id", {})
        for hdv_id in precedence_ids:
            state = self.state_by_vehicle.get(hdv_id)
            occupancy = occupancies.get(hdv_id)
            if (
                state is None
                or state.vehicle_type != "HDV"
                or occupancy is None
                or occupancy.source != "sumo_native_hdv"
                or occupancy.blocks_until_vehicle_clears
                or request.vehicle_id not in occupancy.nonblocking_vehicle_ids
            ):
                return False
        return True

    def _record_joint_exact_hdv_first_gap_clearance(
        self,
        *,
        vehicle_id: str,
        hdv_vehicle_ids: Sequence[str],
        simulation_time: float,
    ) -> None:
        coordination = self.rule_config.get("coordination", {})
        maximum_duration = float(
            coordination.get(
                "joint_exact_hdv_first_gap_priority_override_max_seconds", 2.0
            )
        )
        if (
            not math.isfinite(maximum_duration)
            or maximum_duration <= 0.0
            or maximum_duration > 3.0
        ):
            raise ValueError(
                "joint_exact_hdv_first_gap_priority_override_max_seconds must "
                "be in (0, 3]."
            )
        contracts = getattr(
            self,
            "joint_exact_hdv_first_gap_contract_hdv_ids_by_vehicle",
            None,
        )
        if contracts is None:
            contracts = {}
            self.joint_exact_hdv_first_gap_contract_hdv_ids_by_vehicle = contracts
        contract_until = getattr(
            self,
            "joint_exact_hdv_first_gap_contract_until_by_vehicle",
            None,
        )
        if contract_until is None:
            contract_until = {}
            self.joint_exact_hdv_first_gap_contract_until_by_vehicle = contract_until
        # Do not widen a live contract when a different HDV appears during
        # startup. A new pair needs a fresh transaction after this one expires.
        contracts.setdefault(vehicle_id, frozenset(hdv_vehicle_ids))
        contract_until.setdefault(vehicle_id, simulation_time + maximum_duration)

        sample = (round(float(simulation_time), 6), vehicle_id)
        if sample in self._joint_exact_hdv_first_gap_clearance_samples:
            return
        self._joint_exact_hdv_first_gap_clearance_samples.add(sample)
        self.joint_exact_hdv_first_gap_clearance_steps += 1
        self.joint_exact_hdv_first_gap_clearance_vehicle_ids.add(vehicle_id)
        self.joint_exact_hdv_first_gap_clearance_pairs.update(
            (hdv_id, vehicle_id) for hdv_id in hdv_vehicle_ids
        )

    def _verified_controlled_gap_safety_decision(
        self,
        *,
        request: ICVRequest,
        context: Any,
        safety: Any,
    ) -> Any:
        state = self.state_by_vehicle.get(request.vehicle_id)
        staged_follower = bool(
            state is not None
            and self._joint_staged_hdv_follower_live_contract_allows(
                state=state,
                request=request,
                context=context,
                safety=safety,
                simulation_time=float(getattr(state, "simulation_time", 0.0)),
            )
        )
        if staged_follower:
            trace = "staged_hdv_follower_exact_st_contract"
        elif self._joint_exact_hdv_first_gap_execution_allowed(
            request=request,
            context=context,
            safety=safety,
        ):
            trace = "hdv_first_precedence_discharged_by_exact_joint_gap"
        elif self._joint_established_hdv_yield_execution_allowed(
            request=request,
            context=context,
            safety=safety,
        ):
            trace = "response_validated_hdv_yield_transaction"
        else:
            return safety
        return replace(
            safety,
            allowed=True,
            failed_checks=(),
            override_action=None,
            decision_trace=tuple(safety.decision_trace) + (trace,),
        )

    def _reservation_entry_gap_is_verified(
        self,
        *,
        request: ICVRequest,
        grant: Any | None,
        slot_open: bool,
        context: Any,
        safety: Any,
        simulation_time: float,
    ) -> bool:
        if self._joint_staged_hdv_follower_entry_gap_is_verified(
            request=request,
            grant=grant,
            slot_open=slot_open,
            context=context,
            safety=safety,
            simulation_time=simulation_time,
        ):
            return True
        if slot_open and not self._joint_conditional_nonblocking_entry_pet_safe(
            request=request,
            simulation_time=simulation_time,
            boundary="reservation_entry",
        ):
            return False
        if self._joint_atomic_immediate_entry_gap_is_verified(
            request=request,
            grant=grant,
            slot_open=slot_open,
            context=context,
            safety=safety,
            simulation_time=simulation_time,
        ):
            self.joint_atomic_immediate_execution_steps += 1
            self.joint_atomic_immediate_execution_vehicle_ids.add(request.vehicle_id)
            return True
        if super()._reservation_entry_gap_is_verified(
            request=request,
            grant=grant,
            slot_open=slot_open,
            context=context,
            safety=safety,
            simulation_time=simulation_time,
        ):
            return True
        exact_hdv_first = self._joint_exact_hdv_first_gap_execution_allowed(
            request=request,
            context=context,
            safety=safety,
        )
        established_hdv_yield_rejection = (
            self._joint_established_hdv_yield_execution_rejection_reason(
                request=request,
                context=context,
                safety=safety,
            )
        )
        established_hdv_yield = established_hdv_yield_rejection is None
        if (
            not exact_hdv_first
            and not established_hdv_yield
            and slot_open
            and getattr(context, "conflicting_vehicle_ids", ())
        ):
            self._record_joint_established_hdv_yield_rejection(
                request=request,
                context=context,
                simulation_time=simulation_time,
                reason=established_hdv_yield_rejection,
            )
        if not exact_hdv_first and not established_hdv_yield:
            return False

        state = self.state_by_vehicle.get(request.vehicle_id)
        plan = self.current_joint_plan
        passage = plan.passage_for(request.vehicle_id) if plan is not None else None
        if (
            state is None
            or state.inside_target_junction
            or plan is None
            or not plan.all_hard_constraints_satisfied
            or passage is None
            or grant is None
            or grant.phase_id != "reservation_timeline"
            or not grant.valid_at(simulation_time)
            or grant.reserved_entry_time is None
            or not slot_open
            or abs(
                float(grant.reserved_entry_time) - float(passage.target_stopline_time)
            )
            > self.joint_config.projection_step_seconds + 1.0e-9
            or self._sumo_native_leader_blocked(state)
            or not self._joint_stopped_safe_gap_schedule_open(
                request=request,
                simulation_time=simulation_time,
            )
        ):
            if established_hdv_yield and slot_open:
                self._record_joint_established_hdv_yield_rejection(
                    request=request,
                    context=context,
                    simulation_time=simulation_time,
                    reason=None,
                )
            return False
        if exact_hdv_first:
            self._record_joint_exact_hdv_first_gap_clearance(
                vehicle_id=request.vehicle_id,
                hdv_vehicle_ids=context.hdv_precedence_vehicle_ids,
                simulation_time=simulation_time,
            )
        else:
            self._record_joint_established_hdv_yield_entry(
                vehicle_id=request.vehicle_id,
                hdv_vehicle_ids=context.conflicting_vehicle_ids,
            )
        return True

    def _joint_staged_hdv_follower_entry_gap_is_verified(
        self,
        *,
        request: ICVRequest,
        grant: Any | None,
        slot_open: bool,
        context: Any,
        safety: Any,
        simulation_time: float,
    ) -> bool:
        state = self.state_by_vehicle.get(request.vehicle_id)
        plan = getattr(
            self, "joint_staged_hdv_follower_contract_plan_by_vehicle", {}
        ).get(request.vehicle_id)
        passage = plan.passage_for(request.vehicle_id) if plan is not None else None
        return bool(
            state is not None
            and passage is not None
            and request.vehicle_id in self.crossing_authorized_vehicle_ids
            and request.vehicle_id in self.crossing_commitment_vehicle_ids
            and grant is not None
            and grant.phase_id == "reservation_timeline"
            and grant.valid_at(simulation_time)
            and grant.reserved_entry_time is not None
            and slot_open
            and abs(float(grant.reserved_entry_time) - passage.target_stopline_time)
            <= self.joint_config.projection_step_seconds + 1.0e-9
            and self._joint_staged_hdv_follower_live_contract_allows(
                state=state,
                request=request,
                context=context,
                safety=safety,
                simulation_time=simulation_time,
            )
        )

    def _joint_atomic_immediate_entry_gap_is_verified(
        self,
        *,
        request: ICVRequest,
        grant: Any | None,
        slot_open: bool,
        context: Any,
        safety: Any,
        simulation_time: float,
    ) -> bool:
        """Validate the execution half of an exact-gap ST transaction."""

        state = self.state_by_vehicle.get(request.vehicle_id)
        plan = self.current_joint_plan
        passage = plan.passage_for(request.vehicle_id) if plan is not None else None
        if (
            state is None
            or plan is None
            or passage is None
            or passage.source != "joint_exact_gap_immediate_commitment"
        ):
            return False
        coordination = self.rule_config.get("coordination", {})
        release_distance = max(
            float(
                coordination.get(
                    "joint_immediate_commitment_distance_m",
                    self.joint_config.stopline_release_distance_m,
                )
            ),
            float(
                getattr(
                    self,
                    "joint_required_stop_staging_buffer_m",
                    self.joint_config.stopline_release_distance_m,
                )
            )
            + 0.5,
        )
        stopped_speed = float(
            self.rule_config.get("metrics", {}).get("stopped_speed_threshold", 0.1)
        )
        return bool(
            state is not None
            and not state.inside_target_junction
            and plan is not None
            and plan.all_hard_constraints_satisfied
            and passage is not None
            and passage.source == "joint_exact_gap_immediate_commitment"
            and passage.target_stopline_time
            <= simulation_time + self.joint_config.control_interval_seconds + 1.0e-9
            and grant is not None
            and grant.phase_id == "reservation_timeline"
            and grant.valid_at(simulation_time)
            and grant.reserved_entry_time is not None
            and slot_open
            and abs(float(grant.reserved_entry_time) - passage.target_stopline_time)
            <= self.joint_config.projection_step_seconds + 1.0e-9
            and bool(getattr(context, "exact_junction_foes_available", False))
            and bool(getattr(safety, "allowed", False))
            and request.downstream_available
            and bool(getattr(context, "downstream_available", False))
            and self._joint_immediate_commitment_gap_margin_satisfied(
                state=state,
                context=context,
                stopped_speed=stopped_speed,
                release_distance=release_distance,
            )
            and self._native_hdv_priority_allows_controlled_entry(context)
            and self._longitudinal_leader_info(state)[0] is None
            and self._joint_stopped_safe_gap_schedule_open(
                request=request,
                simulation_time=simulation_time,
            )
        )

    def _joint_established_hdv_yield_execution_allowed(
        self,
        *,
        request: ICVRequest,
        context: Any,
        safety: Any,
    ) -> bool:
        """Open a slot backed by one atomic ST/yield-response transaction.

        A pair either has a PET-safe window in the current ST transaction or an
        unsafe preview followed by an observed native-HDV response. Requiring
        every visible HDV to stop would serialize unrelated future occupancies
        and recreate a virtual traffic signal. Physical overlap, low TTC, legal
        HDV precedence, emergency priority, or an unvalidated pair still closes
        the gate.
        """

        return (
            self._joint_established_hdv_yield_execution_rejection_reason(
                request=request,
                context=context,
                safety=safety,
            )
            is None
        )

    def _joint_established_hdv_yield_execution_rejection_reason(
        self,
        *,
        request: ICVRequest,
        context: Any,
        safety: Any,
    ) -> str | None:
        failed_checks = set(getattr(safety, "failed_checks", ()))
        conflict_ids = set(getattr(context, "conflicting_vehicle_ids", ()))
        if not conflict_ids:
            return "no_conflicting_vehicles"
        if not getattr(context, "exact_junction_foes_available", False):
            return "exact_foes_unavailable"
        if getattr(context, "conflict_zone_occupied", False):
            return "conflict_zone_occupied"
        if not request.downstream_available or not getattr(
            context, "downstream_available", False
        ):
            return "downstream_unavailable"
        if getattr(context, "physical_hdv_conflict_vehicle_ids", ()):
            return "physical_hdv_conflict"
        if getattr(context, "physical_icv_conflict_vehicle_ids", ()):
            return "physical_icv_conflict"
        if not failed_checks or not failed_checks <= {"hdv_rule_conflict", "pet"}:
            return "unsupported_safety_failure"
        if getattr(context, "hdv_precedence_vehicle_ids", ()):
            return "hdv_has_precedence"
        if (
            getattr(context, "ttc", None) is not None
            and float(context.ttc) + 1.0e-9 < self.safety_gate.config.minimum_ttc
        ):
            return "low_ttc"
        hdv_conflict_ids = set(getattr(context, "hdv_conflict_vehicle_ids", ()))
        if not hdv_conflict_ids <= conflict_ids:
            return "unresolved_hdv_conflict_ids"
        yield_pairs = getattr(self, "joint_approaching_hdv_yield_pairs", set())
        response_required_pairs = getattr(
            self, "joint_arrival_precedence_response_required_pairs", set()
        )
        response_pairs = getattr(self, "joint_approaching_hdv_response_pairs", set())
        prevalidated_pairs = getattr(
            self, "joint_conflict_window_prevalidated_pairs", set()
        )
        hard_occupancies = getattr(self, "current_joint_hard_occupancies_by_id", {})
        for vehicle_id in conflict_ids:
            hdv = self.state_by_vehicle.get(vehicle_id)
            occupancy = hard_occupancies.get(vehicle_id)
            if hdv is None:
                return "conflicting_hdv_state_missing"
            if hdv.vehicle_type != "HDV":
                return "non_hdv_conflicting_vehicle"
            if hdv.inside_target_junction:
                return "hdv_inside_junction"
            if hdv.vehicle_id in getattr(self, "emergency_vehicle_ids", set()):
                return "emergency_hdv"
            pair = (hdv.vehicle_id, request.vehicle_id)
            occupancy_nonblocking = bool(
                occupancy is not None
                and request.vehicle_id in occupancy.nonblocking_vehicle_ids
            )
            if pair not in yield_pairs and not occupancy_nonblocking:
                return "yield_pair_not_latched"
            if occupancy is not None and not occupancy_nonblocking:
                return "hard_occupancy_still_blocking"
            if pair in response_required_pairs and pair not in response_pairs:
                return "hdv_response_pending"
            if not (
                occupancy_nonblocking
                or pair in prevalidated_pairs
                or (pair in response_required_pairs and pair in response_pairs)
            ):
                return "yield_transaction_not_validated"
        return None

    def _record_joint_established_hdv_yield_rejection(
        self,
        *,
        request: ICVRequest,
        context: Any,
        simulation_time: float,
        reason: str | None,
    ) -> None:
        normalized = reason or "open_slot_ownership_rejected"
        counts = getattr(
            self,
            "joint_established_hdv_yield_rejection_counts",
            Counter(),
        )
        counts[normalized] += 1
        self.joint_established_hdv_yield_rejection_counts = counts
        samples = getattr(
            self,
            "joint_established_hdv_yield_rejection_samples",
            [],
        )
        self.joint_established_hdv_yield_rejection_samples = samples
        if len(samples) >= 64:
            return
        samples.append(
            {
                "simulation_time": float(simulation_time),
                "vehicle_id": request.vehicle_id,
                "reason": normalized,
                "conflicting_vehicle_ids": list(context.conflicting_vehicle_ids),
            }
        )

    def _record_joint_established_hdv_yield_entry(
        self,
        *,
        vehicle_id: str,
        hdv_vehicle_ids: Sequence[str],
    ) -> None:
        self.joint_established_hdv_yield_entry_steps += 1
        self.joint_established_hdv_yield_entry_vehicle_ids.add(vehicle_id)
        self.joint_established_hdv_yield_entry_pairs.update(
            (hdv_id, vehicle_id) for hdv_id in hdv_vehicle_ids
        )

    def _joint_stopped_safe_gap_reclaim_candidate(
        self,
        *,
        state: Any,
        request: ICVRequest,
        grant: Any | None,
        context: Any,
        immediate_safety: Any,
        simulation_time: float,
    ) -> bool:
        safe_gap_distance, maximum_speed = self._joint_safe_gap_reclaim_limits()
        if not self._joint_stopped_gap_plan_owned(
            state=state,
            request=request,
            grant=grant,
            context=context,
            immediate_safety=immediate_safety,
            simulation_time=simulation_time,
            maximum_distance=safe_gap_distance,
            maximum_speed=maximum_speed,
        ):
            return False
        return True

    def _joint_safe_gap_reclaim_limits(self) -> tuple[float, float]:
        coordination = self.rule_config.get("coordination", {})
        integration = self.rule_config.get("integration", {})
        maximum_distance = float(
            coordination.get(
                "joint_rolling_safe_gap_reclaim_distance_m",
                coordination.get("safe_gap_advance_distance_m", 3.0),
            )
        )
        maximum_speed = float(
            coordination.get(
                "joint_rolling_safe_gap_reclaim_maximum_speed_mps",
                integration.get("sumo_native_safe_handoff_speed_threshold", 2.0),
            )
        )
        if (
            not math.isfinite(maximum_distance)
            or maximum_distance < 0.0
            or not math.isfinite(maximum_speed)
            or maximum_speed < 0.0
        ):
            raise ValueError("Joint rolling safe-gap reclaim limits are invalid.")
        return maximum_distance, maximum_speed

    def _verified_native_gap_position_allows(self, state: Any) -> bool:
        maximum_distance, maximum_speed = self._joint_safe_gap_reclaim_limits()
        return bool(
            self._distance_to_stop_line_for_joint(state) <= maximum_distance + 1.0e-9
            and float(state.speed) <= maximum_speed + 1.0e-9
        )

    def _joint_safe_gap_reclaim_is_rolling(self, state: Any) -> bool:
        stopped_speed = float(
            self.rule_config.get("metrics", {}).get("stopped_speed_threshold", 0.1)
        )
        stopped_distance = float(
            self.rule_config.get("coordination", {}).get(
                "safe_gap_advance_distance_m", 3.0
            )
        )
        return bool(
            float(state.speed) > stopped_speed + 1.0e-9
            or self._distance_to_stop_line_for_joint(state) > stopped_distance + 1.0e-9
        )

    def _joint_stopped_gap_plan_owned(
        self,
        *,
        state: Any,
        request: ICVRequest,
        grant: Any | None,
        context: Any,
        immediate_safety: Any,
        simulation_time: float,
        maximum_distance: float,
        maximum_speed: float | None = None,
    ) -> bool:
        """Verify that an early gap action remains inside the joint schedule.

        A future no-stop slot may become stale after its HDV blocker clears
        later than predicted.  A still-stoppable, low-speed ICV must be able to
        reclaim the newly verified gap before it reaches the line; otherwise
        the old timestamp creates avoidable rolling delay.  The configured
        distance/speed envelope, live SUMO/TTC/PET checks, and active schedule
        check below retain the abort path.
        """

        reason = self._joint_safe_gap_reclaim_rejection_reason(
            state=state,
            request=request,
            grant=grant,
            context=context,
            immediate_safety=immediate_safety,
            simulation_time=simulation_time,
            maximum_distance=maximum_distance,
            maximum_speed=maximum_speed,
        )
        if reason is not None:
            counts = getattr(self, "joint_safe_gap_reclaim_rejection_counts", Counter())
            counts[reason] += 1
            self.joint_safe_gap_reclaim_rejection_counts = counts
            vehicles = getattr(
                self,
                "joint_safe_gap_reclaim_rejection_vehicle_ids",
                {},
            )
            vehicles.setdefault(reason, set()).add(state.vehicle_id)
            self.joint_safe_gap_reclaim_rejection_vehicle_ids = vehicles
        return reason is None

    def _joint_safe_gap_reclaim_rejection_reason(
        self,
        *,
        state: Any,
        request: ICVRequest,
        grant: Any | None,
        context: Any,
        immediate_safety: Any,
        simulation_time: float,
        maximum_distance: float,
        maximum_speed: float | None = None,
    ) -> str | None:
        """Return the first failed invariant for supervised gap diagnostics."""

        plan = self.current_joint_plan
        passage = plan.passage_for(state.vehicle_id) if plan is not None else None
        integration = self.rule_config.get("integration", {})
        maximum_speed = (
            float(maximum_speed)
            if maximum_speed is not None
            else float(integration.get("sumo_native_safe_handoff_speed_threshold", 2.0))
        )
        if not bool(integration.get("sumo_native_priority_authority", False)):
            return "native_priority_authority_disabled"
        if (
            not math.isfinite(maximum_speed)
            or maximum_speed < 0.0
            or not math.isfinite(maximum_distance)
            or maximum_distance < 0.0
        ):
            return "invalid_reclaim_envelope"
        if plan is None or not plan.all_hard_constraints_satisfied:
            return "joint_plan_unavailable"
        if passage is None:
            return "passage_unavailable"
        if not (
            passage.requires_stop or self._joint_safe_gap_reclaim_is_rolling(state)
        ):
            return "passage_not_reclaimable"
        if (
            grant is None
            or grant.phase_id != "reservation_timeline"
            or not grant.valid_at(simulation_time)
            or grant.reserved_entry_time is None
        ):
            return "active_reservation_unavailable"
        if simulation_time + 1.0e-9 >= float(grant.reserved_entry_time):
            return "reservation_slot_already_open"
        if (
            abs(float(grant.reserved_entry_time) - float(passage.target_stopline_time))
            > self.joint_config.projection_step_seconds + 1.0e-9
        ):
            return "grant_plan_time_mismatch"
        if state.inside_target_junction:
            return "vehicle_already_inside"
        if (
            float(state.speed) > maximum_speed + 1.0e-9
            or self._distance_to_stop_line_for_joint(state) > maximum_distance + 1.0e-9
        ):
            return "outside_stoppable_reclaim_envelope"
        if (
            state.vehicle_id in self.crossing_authorized_vehicle_ids
            or state.vehicle_id in self.execution_right_vehicle_ids
            or state.vehicle_id in self.crossing_commitment_vehicle_ids
            or self.reservation_entry_right_until.get(state.vehicle_id, -math.inf)
            > simulation_time
        ):
            return "entry_already_committed"
        if not request.downstream_available or not context.downstream_available:
            return "downstream_unavailable"
        if not context.exact_junction_foes_available:
            return "exact_foes_unavailable"
        if not self._verified_native_gap_priority_authority_allows(context):
            return "native_priority_closed"
        if not immediate_safety.allowed:
            return "immediate_safety_closed"
        if not self._verified_native_gap_margin_satisfied(context):
            return "robust_gap_margin_closed"
        if not self._joint_safe_gap_physical_icv_pairs_resolved(
            vehicle_id=state.vehicle_id,
            physical_icv_ids=context.physical_icv_conflict_vehicle_ids,
        ):
            return "physical_icv_pair_unresolved"
        if self._longitudinal_leader_info(state)[0] is not None:
            return "longitudinal_leader_present"
        if not self._joint_stopped_safe_gap_schedule_open(
            request=request,
            simulation_time=simulation_time,
        ):
            return "active_schedule_conflict"
        return None

    def _joint_safe_gap_physical_icv_pairs_resolved(
        self,
        *,
        vehicle_id: str,
        physical_icv_ids: Sequence[str],
    ) -> bool:
        """Accept only concrete lane pairs already proven nonconflicting.

        SUMO's broad junction-foe list can contain two movements whose selected
        connection lanes have no common crossing or merge point.  Those pairs
        may share an early gap, while every unknown or genuinely conflicting
        ICV remains blocking.  The active reservation check subsequently
        verifies timing and same-lane headway as a separate invariant.
        """

        resolved_pairs = getattr(self, "joint_lane_resolved_nonconflict_pairs", set())
        return all(
            (other_id, vehicle_id) in resolved_pairs
            or (vehicle_id, other_id) in resolved_pairs
            for other_id in physical_icv_ids
        )

    def _joint_stopped_safe_gap_schedule_open(
        self,
        *,
        request: ICVRequest,
        simulation_time: float,
    ) -> bool:
        """Validate immediate reclaim against the same transactional schedule.

        Fixed occupancies are immutable inputs to the current projection.  They
        must be checked before future ICV reservations because only the latter
        may be atomically displaced.  Omitting this check allowed a vehicle-side
        gap probe to overwrite a correctly delayed joint plan while an HDV still
        occupied a conflicting space-time interval.
        """

        candidate_state = getattr(self, "state_by_vehicle", {}).get(request.vehicle_id)
        immediate = self._joint_native_arbitration_window(
            vehicle_id=request.vehicle_id,
            movement_id=request.movement_id,
            lane_id=request.lane_id,
            state=candidate_state,
            simulation_time=simulation_time,
            source="joint_stopped_safe_gap_reclaim",
        )
        if not self._joint_conditional_nonblocking_entry_pet_safe(
            request=request,
            simulation_time=simulation_time,
            candidate_window=immediate,
            boundary="safe_gap_reclaim",
        ):
            return False
        for occupancy in getattr(
            self, "current_joint_hard_occupancies_by_id", {}
        ).values():
            if occupancy.vehicle_id == request.vehicle_id:
                continue
            if request.vehicle_id in occupancy.nonblocking_vehicle_ids:
                continue
            same_lane = bool(
                request.lane_id
                and occupancy.lane_id
                and request.lane_id == occupancy.lane_id
            )
            movements_conflict = self.reservation_manager.movements_conflict(
                request.movement_id,
                occupancy.movement_id,
            )
            if occupancy.blocks_until_vehicle_clears and (
                same_lane or movements_conflict
            ):
                self._record_joint_safe_gap_schedule_blocker(
                    request.vehicle_id,
                    occupancy.vehicle_id,
                    source=occupancy.source,
                    reason="blocks_until_clear",
                )
                return False
            if same_lane and abs(
                immediate.entry_time - occupancy.entry_time
            ) + 1.0e-9 < (self.reservation_manager.config.same_lane_headway_seconds):
                self._record_joint_safe_gap_schedule_blocker(
                    request.vehicle_id,
                    occupancy.vehicle_id,
                    source=occupancy.source,
                    reason="same_lane_headway",
                )
                return False
            if (
                movements_conflict
                and not self.reservation_manager.windows_have_safe_pet(
                    immediate,
                    occupancy,
                )
            ):
                self._record_joint_safe_gap_schedule_blocker(
                    request.vehicle_id,
                    occupancy.vehicle_id,
                    source=occupancy.source,
                    reason="hard_occupancy_pet",
                )
                return False
        for window in self._active_reservation_windows(simulation_time):
            if window.vehicle_id == request.vehicle_id:
                continue
            effective_window = window
            if window.vehicle_id in getattr(
                self, "sumo_native_arbitration_vehicle_ids", set()
            ):
                other_state = getattr(self, "state_by_vehicle", {}).get(
                    window.vehicle_id
                )
                if other_state is not None:
                    effective_window = self._joint_native_arbitration_window(
                        vehicle_id=window.vehicle_id,
                        movement_id=window.movement_id,
                        lane_id=(
                            str(getattr(other_state, "lane_id", "")) or window.lane_id
                        ),
                        state=other_state,
                        simulation_time=simulation_time,
                        source="sumo_native_icv",
                    )
            movement_overlap = bool(
                self.reservation_manager.movements_conflict(
                    request.movement_id, effective_window.movement_id
                )
                and not self.reservation_manager.windows_have_safe_pet(
                    immediate, effective_window
                )
            )
            same_lane_overlap = bool(
                (
                    request.movement_id == effective_window.movement_id
                    or (request.lane_id and request.lane_id == effective_window.lane_id)
                )
                and abs(immediate.entry_time - effective_window.entry_time) + 1.0e-9
                < self.reservation_manager.config.same_lane_headway_seconds
            )
            if movement_overlap or same_lane_overlap:
                grant = self.grant_manager.active_grant_for(
                    effective_window.vehicle_id, simulation_time
                )
                if grant is None or not self._grant_is_physically_displaceable(
                    grant, simulation_time
                ):
                    self._record_joint_safe_gap_schedule_blocker(
                        request.vehicle_id,
                        effective_window.vehicle_id,
                        source=effective_window.source,
                        reason=(
                            "sumo_native_arbitration_occupancy"
                            if effective_window.vehicle_id
                            in getattr(
                                self, "sumo_native_arbitration_vehicle_ids", set()
                            )
                            else "committed_reservation"
                        ),
                    )
                    return False
                if not self._joint_reclaim_precedes_active_passage(
                    request.vehicle_id,
                    effective_window.vehicle_id,
                ):
                    self._record_joint_safe_gap_schedule_blocker(
                        request.vehicle_id,
                        effective_window.vehicle_id,
                        source=effective_window.source,
                        reason="earlier_joint_passage",
                    )
                    return False
        return True

    def _joint_native_arbitration_window(
        self,
        *,
        vehicle_id: str,
        movement_id: str,
        lane_id: str,
        state: Any | None,
        simulation_time: float,
        source: str,
    ) -> ReservationWindow:
        """Return the trajectory that SUMO will own after a native handoff."""

        if state is None:
            return ReservationWindow(
                vehicle_id=vehicle_id,
                movement_id=movement_id,
                entry_time=simulation_time,
                exit_time=simulation_time + self.joint_config.traversal_seconds,
                natural_entry_time=simulation_time,
                source=source,
                lane_id=lane_id,
            )
        occupancy = _predicted_conflict_occupancy(state, self.rule_config)
        entry_time = simulation_time + occupancy.entry_time
        return ReservationWindow(
            vehicle_id=vehicle_id,
            movement_id=movement_id,
            entry_time=entry_time,
            exit_time=simulation_time + occupancy.exit_time,
            natural_entry_time=entry_time,
            source=source,
            lane_id=lane_id,
            occupancy_is_conflict_interval=True,
        )

    def _joint_reclaim_precedes_active_passage(
        self,
        candidate_vehicle_id: str,
        blocker_vehicle_id: str,
    ) -> bool:
        """Keep native gap reclamation in the current atomic ST-Graph order."""

        plan = getattr(self, "current_joint_plan", None)
        if plan is None:
            return False
        candidate = plan.passage_for(candidate_vehicle_id)
        blocker = plan.passage_for(blocker_vehicle_id)
        if candidate is None or blocker is None:
            return False
        order = {
            passage.vehicle_id: index for index, passage in enumerate(plan.passages)
        }
        candidate_key = (
            float(candidate.target_stopline_time),
            order[candidate_vehicle_id],
        )
        blocker_key = (
            float(blocker.target_stopline_time),
            order[blocker_vehicle_id],
        )
        return candidate_key < blocker_key

    def _joint_conditional_nonblocking_entry_pet_safe(
        self,
        *,
        request: ICVRequest | None,
        simulation_time: float,
        boundary: str,
        candidate_window: ReservationWindow | None = None,
    ) -> bool:
        """Require physical PET before a yielding relation becomes an entry right.

        ``nonblocking_vehicle_ids`` is intentionally used during the prepare phase
        to express an ICV-first order and induce a native HDV yield.  It is not a
        geometric clearance proof.  At the commit boundary, approaching-HDV
        relations must therefore pass the same conflict-point PET calculation with
        that label ignored.  Concrete lane nonconflicts, cleared internal points,
        and longitudinal follower relations remain genuinely nonblocking.
        """

        if request is None and candidate_window is None:
            raise ValueError(
                "Conditional nonblocking validation requires a request or window."
            )
        vehicle_id = (
            request.vehicle_id if request is not None else candidate_window.vehicle_id
        )
        plan = getattr(self, "current_joint_plan", None)
        passage = plan.passage_for(vehicle_id) if plan is not None else None
        if candidate_window is None:
            assert request is not None
            predicted_speed = (
                passage.predicted_stopline_speed if passage is not None else None
            )
            candidate_window = ReservationWindow(
                vehicle_id=request.vehicle_id,
                movement_id=request.movement_id,
                entry_time=simulation_time,
                exit_time=simulation_time + self.joint_config.traversal_seconds,
                natural_entry_time=simulation_time,
                source="joint_conditional_nonblocking_commit_probe",
                lane_id=request.lane_id,
                predicted_entry_speed_mps=predicted_speed,
                conflict_profile_speed_cap_mps=(
                    passage.conflict_profile_speed_cap_mps
                    if passage is not None
                    else None
                ),
                conflict_profile_control_distance_m=(
                    passage.conflict_profile_control_distance_m
                    if passage is not None
                    else 0.0
                ),
                conflict_profile_predecessor_ids=(
                    passage.conflict_profile_predecessor_ids
                    if passage is not None
                    else ()
                ),
                conflict_profile_minimum_pet_seconds=(
                    passage.conflict_profile_minimum_pet_seconds
                    if passage is not None
                    else None
                ),
            )

        physical_nonblocking_pairs = (
            set(getattr(self, "joint_lane_resolved_nonconflict_pairs", set()))
            | set(
                getattr(
                    self,
                    "joint_cleared_internal_pair_nonblocking_pairs",
                    set(),
                )
            )
            | set(
                getattr(
                    self,
                    "joint_longitudinal_follower_nonblocking_pairs",
                    set(),
                )
            )
        )
        conditional_pairs = set(
            getattr(self, "joint_approaching_hdv_yield_pairs", set())
        ) | set(
            getattr(
                self,
                "joint_approaching_hdv_precedence_planning_pairs",
                set(),
            )
        )
        for occupancy in getattr(
            self, "current_joint_hard_occupancies_by_id", {}
        ).values():
            pair = (occupancy.vehicle_id, vehicle_id)
            blocker_state = getattr(self, "state_by_vehicle", {}).get(
                occupancy.vehicle_id
            )
            native_hdv_inside_junction = bool(
                occupancy.source == "sumo_native_hdv"
                and blocker_state is not None
                and getattr(blocker_state, "vehicle_type", None) == "HDV"
                and getattr(blocker_state, "inside_target_junction", False)
            )
            if (
                vehicle_id not in occupancy.nonblocking_vehicle_ids
                or pair in physical_nonblocking_pairs
                or (not native_hdv_inside_junction and pair not in conditional_pairs)
            ):
                continue
            required_pet = self._joint_mixed_traffic_execution_minimum_pet()
            if (
                passage is not None
                and passage.conflict_profile_speed_cap_mps is not None
                and occupancy.vehicle_id in passage.conflict_profile_predecessor_ids
            ):
                required_pet = max(
                    required_pet,
                    (
                        passage.conflict_profile_minimum_pet_seconds
                        if passage.conflict_profile_minimum_pet_seconds is not None
                        else self.joint_config.minimum_conflict_profile_pet_seconds
                    ),
                )
            same_lane = bool(
                candidate_window.lane_id
                and occupancy.lane_id
                and candidate_window.lane_id == occupancy.lane_id
            )
            unsafe = bool(
                occupancy.blocks_until_vehicle_clears
                or (
                    same_lane
                    and abs(candidate_window.entry_time - occupancy.entry_time) + 1.0e-9
                    < self.reservation_manager.config.same_lane_headway_seconds
                )
                or (
                    self.reservation_manager.movements_conflict(
                        candidate_window.movement_id,
                        occupancy.movement_id,
                    )
                    and not self.reservation_manager.windows_have_safe_pet(
                        candidate_window,
                        occupancy,
                        minimum_pet=required_pet,
                    )
                )
            )
            if not unsafe:
                continue
            self._record_joint_conditional_nonblocking_pet_rejection(
                simulation_time=simulation_time,
                vehicle_id=vehicle_id,
                blocker_id=occupancy.vehicle_id,
                boundary=boundary,
                required_pet=required_pet,
                candidate_window=candidate_window,
                blocker_window=occupancy,
            )
            return False
        return True

    def _record_joint_conditional_nonblocking_pet_rejection(
        self,
        *,
        simulation_time: float,
        vehicle_id: str,
        blocker_id: str,
        boundary: str,
        required_pet: float,
        candidate_window: ReservationWindow,
        blocker_window: ReservationWindow,
    ) -> None:
        sample_key = (
            round(float(simulation_time), 6),
            str(vehicle_id),
            str(blocker_id),
            str(boundary),
        )
        keys = getattr(
            self,
            "_joint_conditional_nonblocking_pet_rejection_sample_keys",
            None,
        )
        if keys is None:
            keys = set()
            self._joint_conditional_nonblocking_pet_rejection_sample_keys = keys
        if sample_key in keys:
            return
        keys.add(sample_key)
        self.joint_conditional_nonblocking_pet_rejection_count = (
            getattr(self, "joint_conditional_nonblocking_pet_rejection_count", 0) + 1
        )
        rejected_ids = getattr(
            self,
            "joint_conditional_nonblocking_pet_rejected_vehicle_ids",
            set(),
        )
        rejected_ids.add(str(vehicle_id))
        self.joint_conditional_nonblocking_pet_rejected_vehicle_ids = rejected_ids
        rejected_pairs = getattr(
            self,
            "joint_conditional_nonblocking_pet_rejected_pairs",
            set(),
        )
        rejected_pairs.add((str(blocker_id), str(vehicle_id)))
        self.joint_conditional_nonblocking_pet_rejected_pairs = rejected_pairs
        samples = getattr(
            self,
            "joint_conditional_nonblocking_pet_rejection_samples",
            [],
        )
        self.joint_conditional_nonblocking_pet_rejection_samples = samples
        if len(samples) >= 64:
            return
        intervals = self.reservation_manager.pair_conflict_intervals(
            candidate_window,
            blocker_window,
        )
        samples.append(
            {
                "simulation_time": float(simulation_time),
                "vehicle_id": str(vehicle_id),
                "blocker_id": str(blocker_id),
                "boundary": str(boundary),
                "required_pet_seconds": float(required_pet),
                "candidate_entry_time": float(candidate_window.entry_time),
                "blocker_entry_time": float(blocker_window.entry_time),
                "conflict_intervals": [
                    [list(left), list(right)] for left, right in intervals
                ],
            }
        )

    def _record_joint_safe_gap_schedule_blocker(
        self,
        vehicle_id: str,
        blocker_id: str,
        *,
        source: str,
        reason: str,
    ) -> None:
        blockers = getattr(
            self,
            "joint_safe_gap_reclaim_schedule_blockers_by_vehicle",
            None,
        )
        if blockers is None:
            blockers = {}
            self.joint_safe_gap_reclaim_schedule_blockers_by_vehicle = blockers
        blockers.setdefault(str(vehicle_id), set()).add(
            f"{reason}:{source}:{blocker_id}"
        )
        current = getattr(
            self,
            "current_joint_safe_gap_reclaim_schedule_blockers_by_vehicle",
            None,
        )
        if current is None:
            current = {}
            self.current_joint_safe_gap_reclaim_schedule_blockers_by_vehicle = current
        current.setdefault(str(vehicle_id), set()).add(
            f"{reason}:{source}:{blocker_id}"
        )

    def _verified_native_gap_margin_satisfied(self, context: Any) -> bool:
        """Use a reviewed reclaim margin without weakening the hard safety gate."""

        committed_icv_conflict = any(
            (state := self.state_by_vehicle.get(vehicle_id)) is not None
            and state.vehicle_type == "ICV"
            and _icv_requires_physical_conflict_protection(
                state,
                execution_right_vehicle_ids=self.execution_right_vehicle_ids,
                crossing_commitment_vehicle_ids=self.crossing_commitment_vehicle_ids,
                crossing_authorized_vehicle_ids=self.crossing_authorized_vehicle_ids,
            )
            for vehicle_id in context.conflicting_vehicle_ids
        )
        observed_hdv_conflict = bool(
            context.hdv_conflict_vehicle_ids
            or context.physical_hdv_conflict_vehicle_ids
            or context.hdv_precedence_vehicle_ids
        ) or any(
            (state := self.state_by_vehicle.get(vehicle_id)) is not None
            and state.vehicle_type == "HDV"
            for vehicle_id in context.conflicting_vehicle_ids
        )
        if not committed_icv_conflict and not observed_hdv_conflict:
            return True

        coordination = self.rule_config.get("coordination", {})
        required_pet = max(
            self.safety_gate.config.minimum_pet,
            float(
                coordination.get(
                    "joint_safe_gap_reclaim_minimum_pet_seconds",
                    coordination.get(
                        "safe_gap_minimum_pet_seconds",
                        self.safety_gate.config.minimum_pet + 0.5,
                    ),
                )
            ),
        )
        if observed_hdv_conflict:
            required_pet = max(
                self.safety_gate.config.minimum_pet,
                float(
                    coordination.get(
                        "joint_safe_gap_reclaim_minimum_hdv_pet_seconds",
                        coordination.get(
                            "safe_gap_minimum_hdv_pet_seconds", required_pet
                        ),
                    )
                ),
            )
        return bool(
            context.pet is not None
            and context.pet + 1.0e-9 >= required_pet
            and (
                context.ttc is None
                or context.ttc + 1.0e-9 >= self.safety_gate.config.minimum_ttc
            )
        )

    def _joint_pending_response_fallback_target(
        self,
        state: Any,
        grant: Any | None,
        simulation_time: float,
        *,
        target_speed: float | None,
    ) -> float | None:
        """Track the rollback-safe slot until every conditional HDV responds."""

        if (
            target_speed is None
            or grant is None
            or not self._joint_arrival_precedence_response_pending(state)
        ):
            return target_speed
        fallback_time = self._joint_pending_response_fallback_entry_time(
            state=state,
            grant=grant,
            simulation_time=simulation_time,
        )
        if fallback_time is None:
            return target_speed
        coordination = self.rule_config.get("coordination", {})
        fallback_target = _reservation_tracking_target_speed(
            distance=max(0.0, self._distance_to_stop_line_for_joint(state)),
            current_speed=max(0.0, float(state.speed)),
            remaining_time=fallback_time - simulation_time,
            control_interval=self.joint_config.control_interval_seconds,
            maximum_acceleration=self.joint_config.maximum_acceleration_mps2,
            maximum_deceleration=-abs(
                float(
                    coordination.get(
                        "reservation_tracking_maximum_deceleration_mps2",
                        self.joint_config.comfortable_deceleration_mps2,
                    )
                )
            ),
            speed_limit=13.89,
            minimum_terminal_speed=float(
                coordination.get("reservation_tracking_minimum_entry_speed_mps", 6.0)
            ),
        )
        if fallback_target + 1.0e-9 >= target_speed:
            return target_speed
        self.joint_pending_response_fallback_tracking_steps += 1
        self.joint_pending_response_fallback_tracking_vehicle_ids.add(state.vehicle_id)
        delay = max(0.0, fallback_time - float(grant.reserved_entry_time))
        self.joint_pending_response_fallback_maximum_delay_seconds = max(
            self.joint_pending_response_fallback_maximum_delay_seconds,
            delay,
        )
        if len(self.joint_pending_response_fallback_samples) < 64:
            self.joint_pending_response_fallback_samples.append(
                {
                    "simulation_time": float(simulation_time),
                    "vehicle_id": state.vehicle_id,
                    "optimistic_entry_time": float(grant.reserved_entry_time),
                    "fallback_entry_time": float(fallback_time),
                    "optimistic_target_speed_mps": float(target_speed),
                    "fallback_target_speed_mps": float(fallback_target),
                }
            )
        return fallback_target

    def _joint_pending_response_fallback_entry_time(
        self,
        *,
        state: Any,
        grant: Any,
        simulation_time: float,
    ) -> float | None:
        """Compute the HDV-first rollback branch of a prepared ST transaction."""

        if (
            getattr(state, "inside_target_junction", False)
            or getattr(grant, "reserved_entry_time", None) is None
            or getattr(grant, "phase_id", None) != "reservation_timeline"
            or not grant.valid_at(simulation_time)
        ):
            return None
        required_pairs = getattr(
            self, "joint_arrival_precedence_response_required_pairs", set()
        )
        response_pairs = getattr(self, "joint_approaching_hdv_response_pairs", set())
        pending_hdv_ids = {
            hdv_id
            for hdv_id, icv_id in required_pairs - response_pairs
            if icv_id == state.vehicle_id
        }
        if not pending_hdv_ids:
            return None
        occupancies = getattr(self, "current_joint_hard_occupancies_by_id", {})
        blockers: list[ReservationWindow] = []
        for hdv_id in sorted(pending_hdv_ids):
            occupancy = occupancies.get(hdv_id)
            if occupancy is None:
                return None
            blockers.append(
                replace(
                    occupancy,
                    nonblocking_vehicle_ids=(
                        occupancy.nonblocking_vehicle_ids - {state.vehicle_id}
                    ),
                )
            )
        request = self.request_manager.get(state.vehicle_id)
        plan = getattr(self, "current_joint_plan", None)
        passage = plan.passage_for(state.vehicle_id) if plan is not None else None
        if request is None or passage is None:
            return None
        predicted_speed = passage.predicted_stopline_speed
        if predicted_speed is None:
            predicted_speed = passage.target_crossing_speed
        initial_entry = float(grant.reserved_entry_time)
        fallback = self.reservation_manager.next_safe_entry(
            movement_id=request.movement_id,
            lane_id=request.lane_id,
            initial_entry=initial_entry,
            blockers=blockers,
            candidate_vehicle_id=request.vehicle_id,
            predicted_entry_speed_mps=max(0.0, float(predicted_speed)),
            predicted_entry_delay_seconds=max(
                0.0, float(passage.predicted_stopline_delay_seconds)
            ),
            conflict_profile_speed_cap_mps=passage.conflict_profile_speed_cap_mps,
            conflict_profile_predecessor_ids=(passage.conflict_profile_predecessor_ids),
            conflict_profile_minimum_pet_seconds=(
                passage.conflict_profile_minimum_pet_seconds
            ),
        )
        integration = self.rule_config.get("integration", {})
        native_yield_buffer = float(
            integration.get("joint_pending_response_native_yield_buffer_seconds", 0.0)
        )
        if not math.isfinite(native_yield_buffer) or native_yield_buffer < 0.0:
            raise ValueError("Pending-response native-yield buffer is invalid.")
        unbuffered_fallback = fallback
        if native_yield_buffer > 0.0:
            buffered_fallback = fallback + native_yield_buffer
            if passage.latest_no_stop_arrival_time is not None:
                buffered_fallback = min(
                    buffered_fallback,
                    float(passage.latest_no_stop_arrival_time),
                )
            fallback = max(fallback, buffered_fallback)
        applied_buffer = max(0.0, fallback - unbuffered_fallback)
        if applied_buffer > 1.0e-9:
            self.joint_pending_response_native_yield_buffer_evaluation_count += 1
            self.joint_pending_response_native_yield_buffer_vehicle_ids.add(
                state.vehicle_id
            )
            self.joint_pending_response_native_yield_buffer_maximum_seconds = max(
                self.joint_pending_response_native_yield_buffer_maximum_seconds,
                applied_buffer,
            )
        if fallback <= initial_entry + 1.0e-9:
            return None
        return fallback

    def _authorized_sumo_native_arbitration_allowed(self, **kwargs: Any) -> bool:
        # The ordinary path remains unchanged once the scheduled slot opens.
        if super()._authorized_sumo_native_arbitration_allowed(**kwargs):
            return True
        request = kwargs.get("request")
        grant = kwargs.get("grant")
        immediate_context = kwargs.get("immediate_context") or kwargs.get("context")
        immediate_safety = kwargs.get("safety")
        slot_open = bool(kwargs.get("slot_open", False))
        state = (
            self.state_by_vehicle.get(request.vehicle_id)
            if request is not None
            else None
        )
        if state is None or immediate_context is None or immediate_safety is None:
            return False
        simulation_time = float(state.simulation_time)
        if self._joint_mutual_stop_native_arbitration_allowed(
            state=state,
            request=request,
            grant=grant,
            context=immediate_context,
            safety=immediate_safety,
            simulation_time=simulation_time,
        ):
            hdv_ids = set(immediate_context.hdv_conflict_vehicle_ids)
            self.joint_mutual_stop_native_arbitration_count += 1
            self.joint_mutual_stop_native_arbitration_vehicle_ids.add(state.vehicle_id)
            self.joint_mutual_stop_native_arbitration_pairs.update(
                (hdv_id, state.vehicle_id) for hdv_id in hdv_ids
            )
            return True
        if slot_open:
            return False
        if self._joint_prepare_yield_native_arbitration_allowed(
            state=state,
            request=request,
            grant=grant,
            context=immediate_context,
            safety=immediate_safety,
            simulation_time=simulation_time,
        ):
            self.joint_prepare_yield_native_arbitration_count += 1
            self.joint_prepare_yield_native_arbitration_vehicle_ids.add(
                state.vehicle_id
            )
            self.joint_prepare_yield_native_arbitration_pairs.update(
                (hdv_id, state.vehicle_id)
                for hdv_id in immediate_context.physical_hdv_conflict_vehicle_ids
            )
            return True
        maximum_distance = float(
            self.rule_config.get("integration", {}).get(
                "joint_staged_native_arbitration_distance_m",
                self.joint_required_stop_staging_buffer_m + 0.5,
            )
        )
        allowed = bool(
            self._joint_stopped_gap_plan_owned(
                state=state,
                request=request,
                grant=grant,
                context=immediate_context,
                immediate_safety=immediate_safety,
                simulation_time=simulation_time,
                maximum_distance=maximum_distance,
            )
            and self._joint_native_gap_meets_hard_floor(immediate_context)
        )
        if allowed:
            self.joint_pre_slot_native_arbitration_count += 1
            self.joint_pre_slot_native_arbitration_vehicle_ids.add(state.vehicle_id)
        return allowed

    def _joint_mutual_stop_native_arbitration_allowed(
        self,
        *,
        state: Any,
        request: Any,
        grant: Any,
        context: Any,
        safety: Any,
        simulation_time: float,
    ) -> bool:
        """Break a stationary ICV/HDV ROW tie without granting direct entry.

        A stopped HDV cannot be treated as permanent free space because SUMO
        may restart it as soon as right-of-way changes. Requiring the ICV to be
        PET-safe against that hypothetical restart, however, can leave both
        vehicles waiting indefinitely. In the exact mutual-stop state below,
        the roadside delegates only the final ROW arbitration to SUMO. The ICV
        remains a hard native occupancy for every other joint reservation, and
        direct roadside entry still requires the absolute ST-PET commit gate.
        """

        integration = self.rule_config.get("integration", {})
        if (
            request is None
            or grant is None
            or getattr(grant, "phase_id", None) != "reservation_timeline"
            or not grant.valid_at(simulation_time)
            or not bool(integration.get("sumo_native_priority_authority", False))
            or state.inside_target_junction
            or not getattr(context, "exact_junction_foes_available", False)
            or getattr(context, "conflict_zone_occupied", False)
            or not getattr(request, "downstream_available", False)
            or not getattr(context, "downstream_available", False)
            or getattr(context, "physical_icv_conflict_vehicle_ids", ())
            or getattr(context, "physical_hdv_conflict_vehicle_ids", ())
            or getattr(context, "hdv_precedence_vehicle_ids", ())
            or self._longitudinal_leader_info(state)[0] is not None
            or self._native_handoff_has_conflicting_icv(request)
        ):
            return False

        plan = getattr(self, "current_joint_plan", None)
        passage = plan.passage_for(state.vehicle_id) if plan is not None else None
        if (
            plan is None
            or not plan.all_hard_constraints_satisfied
            or passage is None
            or state.vehicle_id in self.crossing_authorized_vehicle_ids
            or state.vehicle_id in self.execution_right_vehicle_ids
            or state.vehicle_id in self.crossing_commitment_vehicle_ids
        ):
            return False

        stopped_speed = float(
            self.rule_config.get("metrics", {}).get("stopped_speed_threshold", 0.1)
        )
        minimum_hold = float(
            integration.get(
                "joint_mutual_stop_native_arbitration_minimum_hold_seconds",
                2.0 * self.joint_config.control_interval_seconds,
            )
        )
        maximum_icv_distance = float(
            integration.get(
                "joint_staged_native_arbitration_distance_m",
                getattr(self, "joint_required_stop_staging_buffer_m", 12.0) + 0.5,
            )
        )
        maximum_hdv_distance = float(
            integration.get("joint_mutual_stop_hdv_maximum_stopline_distance_m", 3.0)
        )
        if (
            stopped_speed < 0.0
            or not math.isfinite(minimum_hold)
            or minimum_hold < 0.0
            or not math.isfinite(maximum_icv_distance)
            or maximum_icv_distance < 0.0
            or not math.isfinite(maximum_hdv_distance)
            or maximum_hdv_distance < 0.0
        ):
            raise ValueError("Mutual-stop native arbitration bounds are invalid.")
        if (
            float(state.speed) > stopped_speed + 1.0e-9
            or self._distance_to_stop_line_for_joint(state)
            > maximum_icv_distance + 1.0e-9
            or float(getattr(request, "waiting_time", 0.0)) + 1.0e-9 < minimum_hold
        ):
            return False

        failed_checks = set(getattr(safety, "failed_checks", ()))
        if (
            bool(getattr(safety, "allowed", False))
            or not failed_checks
            or not failed_checks <= {"hdv_rule_conflict", "pet"}
            or (
                getattr(context, "ttc", None) is not None
                and float(context.ttc) + 1.0e-9 < self.safety_gate.config.minimum_ttc
            )
        ):
            return False

        conflict_ids = set(getattr(context, "conflicting_vehicle_ids", ()))
        hdv_ids = set(getattr(context, "hdv_conflict_vehicle_ids", ()))
        if not hdv_ids or not hdv_ids <= conflict_ids:
            return False
        yield_pairs = getattr(self, "joint_approaching_hdv_yield_pairs", set())
        maximum_hdv_acceleration = float(
            integration.get(
                "joint_approaching_hdv_yield_maximum_acceleration_mps2", 0.1
            )
        )
        if not math.isfinite(maximum_hdv_acceleration):
            raise ValueError("Mutual-stop HDV acceleration bound is invalid.")
        for hdv_id in hdv_ids:
            hdv = self.state_by_vehicle.get(hdv_id)
            if (
                hdv is None
                or hdv.vehicle_type != "HDV"
                or hdv.inside_target_junction
                or hdv_id in getattr(self, "emergency_vehicle_ids", set())
                or float(hdv.speed) > stopped_speed + 1.0e-9
                or float(hdv.acceleration) > maximum_hdv_acceleration + 1.0e-9
                or self._distance_to_stop_line_for_joint(hdv)
                > maximum_hdv_distance + 1.0e-9
                or float(getattr(hdv, "waiting_time", 0.0)) + 1.0e-9 < minimum_hold
                or (hdv_id, state.vehicle_id) not in yield_pairs
            ):
                return False
        return self._joint_mutual_stop_future_windows_safe(
            state=state,
            request=request,
            simulation_time=simulation_time,
            mutual_stop_hdv_ids=hdv_ids,
        )

    def _joint_mutual_stop_future_windows_safe(
        self,
        *,
        state: Any,
        request: Any,
        simulation_time: float,
        mutual_stop_hdv_ids: AbstractSet[str],
    ) -> bool:
        """Validate a stopped restart against every later hard HDV window."""

        distance = max(0.0, self._distance_to_stop_line_for_joint(state))
        speed = max(0.0, float(state.speed))
        acceleration = self.joint_config.maximum_acceleration_mps2
        line_delay = startup_line_crossing_delay_seconds(
            distance_to_stop_line_m=distance,
            speed_mps=speed,
            acceleration_mps2=acceleration,
        )
        line_speed = min(
            13.89,
            math.sqrt(max(0.0, speed * speed + 2.0 * acceleration * distance)),
        )
        entry_time = simulation_time + line_delay
        candidate = ReservationWindow(
            vehicle_id=request.vehicle_id,
            movement_id=request.movement_id,
            lane_id=request.lane_id,
            entry_time=entry_time,
            exit_time=entry_time + self.joint_config.traversal_seconds,
            natural_entry_time=entry_time,
            predicted_entry_speed_mps=line_speed,
        )
        occupancies = getattr(self, "current_joint_hard_occupancies_by_id", {})
        for hdv_id, occupancy in occupancies.items():
            if hdv_id in mutual_stop_hdv_ids:
                continue
            hdv = self.state_by_vehicle.get(hdv_id)
            if (
                hdv is None
                or hdv.vehicle_type != "HDV"
                or hdv.inside_target_junction
                or not self.reservation_manager.movements_conflict(
                    candidate.movement_id, occupancy.movement_id
                )
            ):
                continue
            if self.reservation_manager.windows_have_safe_pet(
                candidate,
                occupancy,
                minimum_pet=self.reservation_manager.config.minimum_pet,
            ):
                continue
            self.joint_mutual_stop_future_window_rejection_count += 1
            self.joint_mutual_stop_future_window_rejected_pairs.add(
                (hdv_id, state.vehicle_id)
            )
            return False
        return True

    def _joint_prepare_yield_native_arbitration_allowed(
        self,
        *,
        state: Any,
        request: Any,
        grant: Any,
        context: Any,
        safety: Any,
        simulation_time: float,
    ) -> bool:
        """Delegate a prepared legal-yield pair without creating a virtual red.

        The ST graph owns the ICV-first order, while SUMO owns the final
        unsignalized-junction right-of-way decision. This transition is allowed
        only from a still-reversible no-stop plan after every observed HDV has
        both a pair-local nonblocking contract and measured braking evidence.
        New ICV conflicts remain handled by the inherited arbitration rollback.
        """

        if (
            request is None
            or grant is None
            or getattr(grant, "phase_id", None) != "reservation_timeline"
            or not grant.valid_at(simulation_time)
            or state.inside_target_junction
            or not getattr(context, "exact_junction_foes_available", False)
            or not getattr(context, "downstream_available", False)
            or not getattr(request, "downstream_available", False)
            or getattr(context, "physical_icv_conflict_vehicle_ids", ())
            or self._longitudinal_leader_info(state)[0] is not None
            or not _comfortable_stop_before_line_possible(
                state,
                self.rule_config,
                comfortable_deceleration=(
                    self.joint_config.comfortable_deceleration_mps2
                ),
            )
        ):
            return False
        plan = getattr(self, "current_joint_plan", None)
        passage = plan.passage_for(state.vehicle_id) if plan is not None else None
        if (
            plan is None
            or not plan.all_hard_constraints_satisfied
            or passage is None
            or passage.requires_stop
            or passage.latest_no_stop_arrival_time is None
            or passage.target_stopline_time
            > passage.latest_no_stop_arrival_time + 1.0e-9
        ):
            return False
        integration = self.rule_config.get("integration", {})
        maximum_speed_discontinuity = float(
            integration.get(
                "joint_prepare_native_handoff_maximum_speed_discontinuity_mps",
                self.joint_config.maximum_acceleration_mps2
                * self.joint_config.control_interval_seconds,
            )
        )
        if (
            not math.isfinite(maximum_speed_discontinuity)
            or maximum_speed_discontinuity < 0.0
        ):
            raise ValueError("Prepare-native handoff speed bound is invalid.")
        remaining_intervals = max(
            1.0,
            (float(passage.target_stopline_time) - float(simulation_time))
            / self.joint_config.control_interval_seconds,
        )
        maximum_reachable_terminal_speed = (
            float(state.speed) + maximum_speed_discontinuity * remaining_intervals
        )
        if maximum_reachable_terminal_speed + 1.0e-9 < float(
            passage.target_crossing_speed
        ):
            self.joint_prepare_yield_native_speed_discontinuity_rejection_count += 1
            return False

        hdv_ids = frozenset(
            str(vehicle_id)
            for vehicle_id in getattr(context, "physical_hdv_conflict_vehicle_ids", ())
        )
        if not hdv_ids:
            return False
        pairs = {(hdv_id, state.vehicle_id) for hdv_id in hdv_ids}
        if (
            not pairs <= getattr(self, "joint_approaching_hdv_yield_pairs", set())
            or not pairs
            <= getattr(self, "joint_approaching_hdv_prepare_response_pairs", set())
            or pairs & getattr(self, "joint_failed_yield_preview_pairs", set())
        ):
            return False
        response_threshold = float(
            self.rule_config.get("integration", {}).get(
                "joint_approaching_hdv_yield_response_deceleration_mps2", -0.5
            )
        )
        if not math.isfinite(response_threshold) or response_threshold > 0.0:
            raise ValueError("HDV prepare-response threshold is invalid.")
        for hdv_id in hdv_ids:
            hdv = self.state_by_vehicle.get(hdv_id)
            occupancy = getattr(self, "current_joint_hard_occupancies_by_id", {}).get(
                hdv_id
            )
            if (
                hdv is None
                or hdv.vehicle_type != "HDV"
                or hdv.inside_target_junction
                or float(hdv.acceleration) > response_threshold + 1.0e-9
                or self._joint_hdv_cannot_comfortably_yield(
                    hdv,
                    native_response_already_active=True,
                )
                or occupancy is None
                or state.vehicle_id not in occupancy.nonblocking_vehicle_ids
            ):
                if (
                    hdv is not None
                    and hdv.vehicle_type == "HDV"
                    and not hdv.inside_target_junction
                    and self._joint_hdv_cannot_comfortably_yield(
                        hdv,
                        native_response_already_active=True,
                    )
                ):
                    self.joint_prepare_yield_native_hdv_uncomfortable_rejection_count += 1
                return False
        allowed_failed_checks = {
            "conflict_zone_occupied",
            "hdv_rule_conflict",
            "physical_hdv_conflict",
            "hdv_precedence",
            "ttc",
            "pet",
        }
        failed_checks = set(getattr(safety, "failed_checks", ()))
        return bool(failed_checks and failed_checks <= allowed_failed_checks)

    def _joint_native_gap_meets_hard_floor(self, context: Any) -> bool:
        """Accept an exact empty gap or validate a live HDV gap at hard floors.

        ``_exact_native_hdv_gap_meets_hard_floor`` intentionally requires a
        conflicting HDV and an open SUMO priority link.  Reusing it for an
        exact, dynamically empty foe set made the safest possible pre-slot gap
        impossible to reclaim whenever SUMO retained a static minor-link flag.
        The empty-gap branch is still fail-closed on every dynamic conflict;
        non-empty HDV gaps retain the original TTC/PET and statutory checks.
        """

        conflict_fields = (
            "conflicting_vehicle_ids",
            "hdv_conflict_vehicle_ids",
            "physical_hdv_conflict_vehicle_ids",
            "hdv_precedence_vehicle_ids",
            "physical_icv_conflict_vehicle_ids",
        )
        exact_empty_gap = bool(
            getattr(context, "exact_junction_foes_available", False)
            and not getattr(context, "conflict_zone_occupied", False)
            and not any(getattr(context, field, ()) for field in conflict_fields)
        )
        return bool(
            exact_empty_gap or self._exact_native_hdv_gap_meets_hard_floor(context)
        )

    def _native_hdv_service_protects_icv(
        self,
        *,
        hdv_state: Any,
        icv_state: Any,
    ) -> bool:
        """Never turn HDV starvation service into a statutory priority reversal."""

        if not super()._native_hdv_service_protects_icv(
            hdv_state=hdv_state,
            icv_state=icv_state,
        ):
            return False
        if (
            getattr(hdv_state, "vehicle_type", None) == "HDV"
            and getattr(icv_state, "vehicle_type", None) == "ICV"
            and self._joint_lane_resolved_pair_is_nonconflicting(
                left=icv_state,
                right=hdv_state,
            )
        ):
            pair = (hdv_state.vehicle_id, icv_state.vehicle_id)
            self.joint_native_hdv_service_lane_nonconflict_suppression_steps = (
                getattr(
                    self,
                    "joint_native_hdv_service_lane_nonconflict_suppression_steps",
                    0,
                )
                + 1
            )
            pairs = getattr(
                self,
                "joint_native_hdv_service_lane_nonconflict_suppression_pairs",
                set(),
            )
            pairs.add(pair)
            self.joint_native_hdv_service_lane_nonconflict_suppression_pairs = pairs
            self.joint_lane_resolved_nonconflict_pairs.add(pair)
            return False
        if (
            getattr(hdv_state, "vehicle_type", None) != "HDV"
            or getattr(icv_state, "vehicle_type", None) != "ICV"
            or hdv_state.vehicle_id in getattr(self, "emergency_vehicle_ids", set())
            or not self._downstream_available(icv_state)
        ):
            return True
        hdv_yields = bool(
            self._joint_opposing_left_turn_hdv_yields_to_straight_icv(
                ego=icv_state,
                hdv=hdv_state,
            )
            or self._joint_right_side_hdv_yields_to_icv(
                ego=icv_state,
                hdv=hdv_state,
            )
            or self._joint_static_approaching_hdv_yield_pair(
                ego=icv_state,
                hdv=hdv_state,
            )
        )
        if hdv_yields:
            pairs = getattr(
                self,
                "joint_native_hdv_service_statutory_yield_suppression_pairs",
                set(),
            )
            pairs.add((hdv_state.vehicle_id, icv_state.vehicle_id))
            self.joint_native_hdv_service_statutory_yield_suppression_pairs = pairs
        return not hdv_yields

    def _joint_lane_resolved_pair_is_nonconflicting(
        self,
        *,
        left: Any,
        right: Any,
    ) -> bool:
        """Prove that two concrete incoming lanes share no conflict point.

        The movement matrix is intentionally conservative: a movement pair is
        marked conflicting when any of its lane combinations crosses or merges.
        Service/fairness decisions act on concrete vehicles and must therefore
        use the selected incoming lanes. Missing or ambiguous geometry remains
        conflicting through the reservation manager's conservative fallback.
        """

        reservation_manager = getattr(self, "reservation_manager", None)
        if reservation_manager is None:
            return False
        if not reservation_manager.movements_conflict(
            str(left.movement_id), str(right.movement_id)
        ):
            return True
        try:
            left_lane = _target_stop_line(left, self.movement_map)[1]
            right_lane = _target_stop_line(right, self.movement_map)[1]
        except (KeyError, StopIteration, TypeError, ValueError):
            return False
        traversal = float(reservation_manager.config.traversal_seconds)
        left_probe = ReservationWindow(
            vehicle_id=str(left.vehicle_id),
            movement_id=str(left.movement_id),
            entry_time=0.0,
            exit_time=traversal,
            natural_entry_time=0.0,
            source="joint_lane_geometry_probe",
            lane_id=left_lane,
        )
        right_probe = ReservationWindow(
            vehicle_id=str(right.vehicle_id),
            movement_id=str(right.movement_id),
            entry_time=0.0,
            exit_time=traversal,
            natural_entry_time=0.0,
            source="joint_lane_geometry_probe",
            lane_id=right_lane,
        )
        return not reservation_manager.pair_conflict_intervals(left_probe, right_probe)

    def _native_hdv_service_holds_icv(self, state: Any) -> bool:
        # HDVs remain entirely SUMO-native. A finite service gap only delays an
        # uncommitted, comfortably stoppable, conflicting ICV; compatible ICVs
        # and already committed crossings continue concurrently.
        if state.vehicle_id in getattr(
            self, "joint_native_fallback_vehicle_ids", set()
        ):
            # A native-completion vehicle is represented as a fixed occupancy in
            # the rebuilt plan. SUMO, not another roadside stop constraint, now
            # resolves its final legal HDV/ICV right of way.
            self.native_hdv_service_wait_vehicle_ids.discard(state.vehicle_id)
            return False
        return super()._native_hdv_service_holds_icv(state)

    def _ungranted_icv_sumo_native_enabled(self) -> bool:
        # In the joint architecture, no grant means no active longitudinal
        # takeover. SUMO remains the explicit fallback controller.
        return True

    def _ungranted_icv_native_approach_allowed(self, state: Any) -> bool:
        """Keep native cruising reversible under the frozen v26 contract."""

        if not self.v26_residual_control_enabled:
            return super()._ungranted_icv_native_approach_allowed(state)
        if state.inside_target_junction or state.vehicle_id in getattr(
            self, "joint_native_fallback_vehicle_ids", set()
        ):
            return True
        return _native_approach_preserves_next_tick_stop_envelope(
            state,
            self.rule_config,
            comfortable_deceleration=self.wait_controller.comfortable_deceleration,
            maximum_acceleration=max(
                0.0, float(self.rule_config["safety"]["maximum_acceleration"])
            ),
        )

    def _ungranted_conflicting_icv_yield_required(
        self,
        state: Any,
        conflicting_vehicle_ids: tuple[str, ...] | list[str],
    ) -> bool:
        if state.vehicle_id in self.joint_native_fallback_vehicle_ids:
            # The next joint projection treats this vehicle as a hard native
            # occupancy, so controlled ICVs yield around it instead.
            return False
        return super()._ungranted_conflicting_icv_yield_required(
            state, conflicting_vehicle_ids
        )

    def _ungranted_conflicting_hdv_yield_required(
        self,
        state: Any,
        conflicting_vehicle_ids: tuple[str, ...] | list[str],
    ) -> bool:
        if state.vehicle_id in self.joint_native_fallback_vehicle_ids:
            # The vehicle is already governed by SUMO's native unsignalized
            # right-of-way checks; adding a roadside WAIT here would recreate a
            # persistent virtual-red command on top of native arbitration.
            return False
        if state.vehicle_id in getattr(
            self, "current_joint_projection_native_approach_vehicle_ids", set()
        ):
            # Projection rejection is not an entry authorization. With no
            # conflicting ICV, SUMO keeps its ordinary unsignalized HDV yield
            # behavior while the roadside retries the joint solve next frame.
            return False
        return super()._ungranted_conflicting_hdv_yield_required(
            state, conflicting_vehicle_ids
        )

    def _suppress_joint_priority_override_for_live_contract(
        self,
        vehicle_id: str,
    ) -> None:
        self.joint_live_priority_override_suppression_steps = (
            getattr(self, "joint_live_priority_override_suppression_steps", 0) + 1
        )
        vehicle_ids = getattr(
            self, "joint_live_priority_override_suppression_vehicle_ids", set()
        )
        vehicle_ids.add(vehicle_id)
        self.joint_live_priority_override_suppression_vehicle_ids = vehicle_ids

    def _joint_priority_override_live_contract_allows(
        self,
        *,
        state: Any,
        blocker_vehicle_ids: AbstractSet[str],
        simulation_time: float,
        boundary: str,
        ordering: str,
    ) -> bool:
        if not blocker_vehicle_ids:
            return True
        allowed = self._joint_live_occupancy_contract_allows(
            vehicle_id=state.vehicle_id,
            blocker_vehicle_ids=blocker_vehicle_ids,
            simulation_time=simulation_time,
            boundary=boundary,
            ordering=ordering,
            fallback_plan=self._joint_conflict_profile_contract_plan(state.vehicle_id),
        )
        if not allowed:
            self._suppress_joint_priority_override_for_live_contract(state.vehicle_id)
        return allowed

    def _controlled_priority_override_allowed(
        self,
        state: Any,
        *,
        crossing_authorized: bool,
        physical_icv_conflict_vehicle_ids: tuple[str, ...],
        physical_hdv_conflict_vehicle_ids: tuple[str, ...],
    ) -> bool:
        simulation_time = float(getattr(state, "simulation_time", math.inf))
        hard_occupancies = getattr(self, "current_joint_hard_occupancies_by_id", {})
        candidate_window = self._joint_live_candidate_window(state.vehicle_id)
        live_conflicting_hdv_ids: set[str] = set()
        reservation_manager = getattr(self, "reservation_manager", None)
        if candidate_window is not None and reservation_manager is not None:
            for blocker_id, blocker in hard_occupancies.items():
                other = getattr(self, "state_by_vehicle", {}).get(blocker_id)
                if (
                    blocker_id == state.vehicle_id
                    or getattr(other, "vehicle_type", None) != "HDV"
                    or not reservation_manager.movements_conflict(
                        candidate_window.movement_id,
                        blocker.movement_id,
                    )
                ):
                    continue
                if (
                    blocker.blocks_until_vehicle_clears
                    or reservation_manager.pair_conflict_intervals(
                        candidate_window,
                        blocker,
                    )
                ):
                    live_conflicting_hdv_ids.add(blocker_id)
        exact_hdv_contract_ids = set(
            getattr(
                self,
                "joint_exact_hdv_first_gap_contract_hdv_ids_by_vehicle",
                {},
            ).get(state.vehicle_id, ())
        )
        staged_hdv_ids = set(
            getattr(
                self,
                "joint_staged_hdv_follower_contract_hdv_ids_by_vehicle",
                {},
            ).get(state.vehicle_id, ())
        )
        profile = getattr(self, "joint_conflict_speed_profiles", {}).get(
            state.vehicle_id
        )
        profile_predecessor_ids = set(profile[2]) if profile is not None else set()
        execution_right_active = bool(
            getattr(self, "reservation_entry_right_until", {}).get(
                state.vehicle_id, -math.inf
            )
            > simulation_time + 1.0e-9
            or state.vehicle_id
            in getattr(self, "crossing_commitment_vehicle_ids", set())
        )
        live_hdv_ids = live_conflicting_hdv_ids | set(physical_hdv_conflict_vehicle_ids)
        if crossing_authorized and execution_right_active and live_hdv_ids:
            before_pairs = getattr(
                self, "joint_invariant_precedence_commitment_pairs", set()
            ) | getattr(self, "joint_natural_clearance_commitment_pairs", set())
            candidate_after_ids = (
                exact_hdv_contract_ids | staged_hdv_ids | profile_predecessor_ids
            )
            ordering = (
                "candidate_after"
                if live_hdv_ids & candidate_after_ids
                else "candidate_before"
                if all(
                    (hdv_id, state.vehicle_id) in before_pairs
                    for hdv_id in live_hdv_ids
                )
                else "either"
            )
            if not self._joint_priority_override_live_contract_allows(
                state=state,
                blocker_vehicle_ids=live_hdv_ids,
                simulation_time=simulation_time,
                boundary="priority_override",
                ordering=ordering,
            ):
                return False
        exact_hdv_contract_active = bool(
            crossing_authorized
            and not state.inside_target_junction
            and exact_hdv_contract_ids
            and simulation_time + 1.0e-9
            < getattr(
                self,
                "joint_exact_hdv_first_gap_contract_until_by_vehicle",
                {},
            ).get(state.vehicle_id, -math.inf)
            and (
                getattr(self, "reservation_entry_right_until", {}).get(
                    state.vehicle_id, -math.inf
                )
                > simulation_time + 1.0e-9
                or state.vehicle_id
                in getattr(self, "crossing_commitment_vehicle_ids", set())
            )
            and not physical_icv_conflict_vehicle_ids
            and physical_hdv_conflict_vehicle_ids
            and set(physical_hdv_conflict_vehicle_ids) <= exact_hdv_contract_ids
        )
        if exact_hdv_contract_active:
            self.joint_exact_hdv_first_gap_priority_override_steps += 1
            self.joint_exact_hdv_first_gap_priority_override_vehicle_ids.add(
                state.vehicle_id
            )
            self.joint_exact_hdv_first_gap_priority_override_pairs.update(
                (hdv_id, state.vehicle_id)
                for hdv_id in physical_hdv_conflict_vehicle_ids
            )
            return True

        staged_validated_hdv_ids = set(
            getattr(
                self,
                "joint_staged_hdv_follower_live_hdv_ids_by_vehicle",
                {},
            ).get(state.vehicle_id, ())
        )
        staged_validation_time = getattr(
            self,
            "joint_staged_hdv_follower_live_validation_time_by_vehicle",
            {},
        ).get(state.vehicle_id, -math.inf)
        staged_hdv_contract_active = bool(
            crossing_authorized
            and not state.inside_target_junction
            and state.vehicle_id
            in getattr(self, "joint_staged_hdv_follower_contract_plan_by_vehicle", {})
            and state.vehicle_id
            in getattr(self, "crossing_commitment_vehicle_ids", set())
            and abs(float(staged_validation_time) - simulation_time) <= 1.0e-9
            and not physical_icv_conflict_vehicle_ids
            and physical_hdv_conflict_vehicle_ids
            and set(physical_hdv_conflict_vehicle_ids) <= staged_validated_hdv_ids
        )
        if staged_hdv_contract_active:
            self.joint_staged_hdv_follower_priority_override_steps = (
                getattr(
                    self,
                    "joint_staged_hdv_follower_priority_override_steps",
                    0,
                )
                + 1
            )
            vehicle_ids = getattr(
                self,
                "joint_staged_hdv_follower_priority_override_vehicle_ids",
                set(),
            )
            vehicle_ids.add(state.vehicle_id)
            self.joint_staged_hdv_follower_priority_override_vehicle_ids = vehicle_ids
            pairs = getattr(
                self,
                "joint_staged_hdv_follower_priority_override_pairs",
                set(),
            )
            pairs.update(
                (hdv_id, state.vehicle_id)
                for hdv_id in physical_hdv_conflict_vehicle_ids
            )
            self.joint_staged_hdv_follower_priority_override_pairs = pairs
            return True

        profile_icv_override = bool(
            crossing_authorized
            and not state.inside_target_junction
            and state.vehicle_id
            in getattr(self, "joint_conflict_profile_commitment_vehicle_ids", set())
            and physical_icv_conflict_vehicle_ids
            and set(physical_icv_conflict_vehicle_ids) <= profile_predecessor_ids
            and not physical_hdv_conflict_vehicle_ids
        )
        profile_hdv_override = bool(
            crossing_authorized
            and not state.inside_target_junction
            and state.vehicle_id
            in getattr(self, "joint_conflict_profile_commitment_vehicle_ids", set())
            and physical_hdv_conflict_vehicle_ids
            and (
                set(physical_icv_conflict_vehicle_ids)
                | set(physical_hdv_conflict_vehicle_ids)
            )
            <= profile_predecessor_ids
            and conflict_profile_execution_contract_satisfied(
                self._joint_conflict_profile_contract_plan(state.vehicle_id),
                vehicle_id=state.vehicle_id,
                simulation_time=simulation_time,
                observed_physical_icv_ids=physical_icv_conflict_vehicle_ids,
                hard_occupancy_vehicle_ids=getattr(
                    self, "current_joint_hard_occupancy_ids", frozenset()
                ),
                minimum_pet_seconds=(
                    self.joint_config.minimum_conflict_profile_pet_seconds
                ),
                observed_physical_hdv_ids=physical_hdv_conflict_vehicle_ids,
                minimum_hdv_pet_seconds=(
                    self.joint_config.minimum_hdv_conflict_profile_pet_seconds
                ),
                committed_follower=True,
            )
        )
        if profile_icv_override or profile_hdv_override:
            profile_blocker_ids = set(physical_icv_conflict_vehicle_ids) | set(
                physical_hdv_conflict_vehicle_ids
            )
            if not self._joint_priority_override_live_contract_allows(
                state=state,
                blocker_vehicle_ids=profile_blocker_ids,
                simulation_time=simulation_time,
                boundary="conflict_profile_priority_override",
                ordering="candidate_after",
            ):
                return False
            self.joint_conflict_profile_priority_override_steps += 1
            self.joint_conflict_profile_priority_override_vehicle_ids.add(
                state.vehicle_id
            )
            return True
        # The exceptions above cover only a transactionally discharged HDV-first
        # pair or ICV predecessors whose exact point schedule was verified before
        # commitment. Every new HDV and every unplanned ICV remains under the
        # inherited SUMO priority authority.
        return super()._controlled_priority_override_allowed(
            state,
            crossing_authorized=crossing_authorized,
            physical_icv_conflict_vehicle_ids=(physical_icv_conflict_vehicle_ids),
            physical_hdv_conflict_vehicle_ids=(physical_hdv_conflict_vehicle_ids),
        )

    def _reservation_target_speed(
        self,
        state: Any,
        grant: Any | None,
        simulation_time: float,
    ) -> float | None:
        target_speed = super()._reservation_target_speed(state, grant, simulation_time)
        contract_plan = self._joint_conflict_profile_contract_plan(state.vehicle_id)
        if (
            target_speed is not None
            and getattr(self, "v26_residual_control_enabled", False)
            and isinstance(
                getattr(self, "joint_projector", None),
                V26ResidualCoordinationProjector,
            )
            and contract_plan is not None
        ):
            passage = contract_plan.passage_for(state.vehicle_id)
            # A request keeps persistent service debt, but its kinematic fields
            # are only a snapshot.  Committed vehicles may leave the active
            # request set while still approaching the stop line, so trajectory
            # tracking must rebuild those fields from the current SUMO state.
            request = self._request_from_state(state, simulation_time)
            if passage is not None:
                target_speed = self.joint_projector.target_speed(
                    passage,
                    request,
                    simulation_time=simulation_time,
                    current_acceleration_mps2=float(
                        getattr(state, "acceleration", 0.0)
                    ),
                    conflict_profile_committed=(
                        state.vehicle_id
                        in getattr(
                            self,
                            "joint_conflict_profile_commitment_vehicle_ids",
                            set(),
                        )
                    ),
                )
        if (
            target_speed is not None
            and abs(
                getattr(self, "joint_no_regret_hdv_retime_coast_at", {}).get(
                    state.vehicle_id, -math.inf
                )
                - simulation_time
            )
            <= 1.0e-9
        ):
            target_speed = max(float(target_speed), float(state.speed))
        target_speed = self._verified_clear_terminal_acceleration_target(
            state=state,
            grant=grant,
            simulation_time=simulation_time,
            target_speed=target_speed,
        )
        target_speed = self._joint_pending_response_fallback_target(
            state,
            grant,
            simulation_time,
            target_speed=target_speed,
        )
        if (
            target_speed is not None
            and getattr(self, "joint_next_tick_clearance_coast_at", {}).get(
                state.vehicle_id
            )
            == simulation_time
        ):
            return min(float(target_speed), max(0.0, float(state.speed)))
        if target_speed is None or not self._joint_arrival_precedence_response_pending(
            state
        ):
            return target_speed
        # A frozen arrival order is a planning relation, not evidence that the
        # native HDV has reacted to it.  Limit the rolling ICV's acceleration
        # demand until SUMO's HDV trajectory shows a sustained yield response.
        # Deceleration commands remain unchanged, and the verified no-stop
        # commitment may still latch at the physical braking boundary.
        integration = self.rule_config.get("integration", {})
        maximum_acceleration = float(
            integration.get(
                "joint_arrival_precedence_pending_maximum_acceleration_mps2",
                2.0,
            )
        )
        if not math.isfinite(maximum_acceleration) or maximum_acceleration < 0.0:
            raise ValueError(
                "Pending arrival-precedence acceleration must be non-negative."
            )
        bounded_target = min(
            float(target_speed),
            max(0.0, float(state.speed))
            + maximum_acceleration * self.joint_config.control_interval_seconds,
        )
        if bounded_target < float(target_speed) - 1.0e-9:
            sample = (round(float(simulation_time), 6), state.vehicle_id)
            if sample not in self._joint_arrival_precedence_rolling_hold_samples:
                self._joint_arrival_precedence_rolling_hold_samples.add(sample)
                self.joint_arrival_precedence_rolling_hold_steps += 1
                self.joint_arrival_precedence_rolling_hold_vehicle_ids.add(
                    state.vehicle_id
                )
        return bounded_target

    def _verified_clear_terminal_acceleration_target(
        self,
        *,
        state: Any,
        grant: Any | None,
        simulation_time: float,
        target_speed: float | None,
    ) -> float | None:
        control_row = next(
            (
                row
                for row in getattr(self, "_current_control_rows", ())
                if row.get("vehicle_id") == state.vehicle_id
            ),
            {},
        )
        if (
            target_speed is None
            or grant is None
            or grant.reserved_entry_time is None
            or getattr(state, "inside_target_junction", False)
            or not control_row
        ):
            return target_speed
        observed_conflict_ids: set[str] = set()
        for field in (
            "immediate_entry_conflicting_vehicle_ids",
            "immediate_entry_hdv_conflict_vehicle_ids",
            "immediate_entry_unavoidable_icv_conflict_vehicle_ids",
            "immediate_entry_physical_hdv_conflict_vehicle_ids",
            "immediate_entry_hdv_precedence_vehicle_ids",
        ):
            value = control_row.get(field, ())
            if isinstance(value, str):
                value = json.loads(value)
            observed_conflict_ids.update(str(item) for item in value or ())
        verified_target = verified_clear_terminal_acceleration_target_speed(
            base_target_speed_mps=target_speed,
            current_speed_mps=max(0.0, float(state.speed)),
            speed_limit_mps=13.89,
            maximum_acceleration_mps2=(self.joint_config.maximum_acceleration_mps2),
            control_interval_seconds=self.joint_config.control_interval_seconds,
            simulation_time=simulation_time,
            reserved_entry_time=float(grant.reserved_entry_time),
            distance_to_stop_line_m=max(
                0.0, self._distance_to_stop_line_for_joint(state)
            ),
            stop_line_buffer_m=float(self.rule_config["safety"]["stop_line_buffer"]),
            crossing_authorized=bool(control_row.get("crossing_authorized", False)),
            safety_allowed=bool(control_row.get("safety_allowed", False)),
            immediate_entry_safe=bool(control_row.get("immediate_entry_safe", False)),
            exact_junction_foes_available=bool(
                control_row.get("immediate_entry_exact_junction_foes_available", False)
            ),
            native_priority_open=(
                control_row.get("immediate_entry_native_priority_open") is True
            ),
            reservation_slot_open=bool(control_row.get("reservation_slot_open", False)),
            observed_conflict_vehicle_ids=observed_conflict_ids,
            conflict_profile_active=(grant.conflict_profile_speed_cap_mps is not None),
        )
        if (
            target_speed is not None
            and verified_target is not None
            and verified_target > target_speed + 1.0e-9
        ):
            self.joint_verified_clear_terminal_acceleration_steps = (
                getattr(self, "joint_verified_clear_terminal_acceleration_steps", 0) + 1
            )
            vehicle_ids = getattr(
                self,
                "joint_verified_clear_terminal_acceleration_vehicle_ids",
                set(),
            )
            vehicle_ids.add(state.vehicle_id)
            self.joint_verified_clear_terminal_acceleration_vehicle_ids = vehicle_ids
        return verified_target

    def execute(self, libsumo: Any, simulation_time: float) -> None:
        """Execute base commands, then retain planned speed through conflict points."""

        super().execute(libsumo, simulation_time)
        control_modes = {
            str(row.get("vehicle_id", "")): str(row.get("control_mode", ""))
            for row in self._current_control_rows
        }
        for vehicle_id, (speed_cap, control_distance, _) in tuple(
            self.joint_conflict_speed_profiles.items()
        ):
            state = self.state_by_vehicle.get(vehicle_id)
            if (
                state is None
                or not state.inside_target_junction
                or control_modes.get(vehicle_id) not in {"RULE_ENTER", "DREAMER_ENTER"}
                or self.joint_conflict_profile_progress_m.get(vehicle_id, 0.0) + 1.0e-9
                >= control_distance
            ):
                continue
            try:
                libsumo.vehicle.slowDown(
                    vehicle_id,
                    float(speed_cap),
                    self.timing.vehicle_decision_interval,
                )
            except Exception:
                continue
            self.joint_conflict_profile_execution_steps += 1
            self.joint_conflict_profile_execution_vehicle_ids.add(vehicle_id)

    def _abort_failed_yield_preview(
        self,
        *,
        state: Any,
        grant: Any,
        simulation_time: float,
        conflicting_hdv_ids: AbstractSet[str],
    ) -> None:
        """Atomically replace a failed ICV-first preview with a safe replan."""

        state_by_vehicle = getattr(self, "state_by_vehicle", {})
        pairs = {
            (hdv_id, state.vehicle_id)
            for hdv_id in conflicting_hdv_ids
            if (hdv := state_by_vehicle.get(hdv_id)) is not None
            and hdv.vehicle_type == "HDV"
        }
        if not pairs:
            return
        failed_pairs = getattr(self, "joint_failed_yield_preview_pairs", set())
        failed_pairs.update(pairs)
        self.joint_failed_yield_preview_pairs = failed_pairs
        service_priority_ids = getattr(
            self,
            "joint_failed_yield_service_priority_vehicle_ids",
            set(),
        )
        service_priority_ids.add(state.vehicle_id)
        self.joint_failed_yield_service_priority_vehicle_ids = service_priority_ids
        abort_ids = getattr(
            self,
            "joint_failed_yield_preview_abort_vehicle_ids",
            set(),
        )
        first_vehicle_abort = state.vehicle_id not in abort_ids
        if first_vehicle_abort:
            abort_ids.add(state.vehicle_id)
            self.joint_failed_yield_preview_abort_vehicle_ids = abort_ids
            self.joint_failed_yield_preview_abort_count = (
                getattr(self, "joint_failed_yield_preview_abort_count", 0) + 1
            )
        for pair in pairs:
            getattr(self, "joint_approaching_hdv_yield_pairs", set()).discard(pair)
            getattr(self, "joint_arrival_order_only_yield_pairs", set()).discard(pair)
            getattr(
                self,
                "joint_arrival_precedence_response_required_pairs",
                set(),
            ).discard(pair)
            getattr(self, "joint_approaching_hdv_response_pairs", set()).discard(pair)
            getattr(
                self,
                "joint_approaching_hdv_prepare_response_pairs",
                set(),
            ).discard(pair)
            getattr(self, "joint_approaching_hdv_response_started_at", {}).pop(
                pair,
                None,
            )
            getattr(self, "joint_failed_yield_preview_pending_since", {}).pop(
                pair,
                None,
            )

        # Revoke only on the first observed failure and only while the command
        # remains physically reversible. The next roadside tick will project a
        # required-stop/late-gap passage with explicit service priority.
        grant_manager = getattr(self, "grant_manager", None)
        active_grant = (
            grant_manager.active_grant_for(state.vehicle_id, simulation_time)
            if grant_manager is not None
            else None
        )
        if (
            not first_vehicle_abort
            or active_grant is None
            or active_grant is not grant
            or not self._grant_is_physically_displaceable(
                active_grant,
                simulation_time,
                enforce_retime_limit=False,
            )
        ):
            return
        self._revoke_grant_for_atomic_replan(
            active_grant,
            reason=JOINT_FAILED_YIELD_PREVIEW_REPLAN_REASON,
            simulation_time=simulation_time,
        )

    def _joint_failed_yield_preview_grace_active(
        self,
        *,
        vehicle_id: str,
        unresponsive_hdv_ids: AbstractSet[str],
        simulation_time: float,
    ) -> bool:
        """Allow bounded observation time before declaring an HDV yield failed."""

        grace_seconds = float(
            self.rule_config.get("coordination", {}).get(
                "joint_failed_yield_preview_response_grace_seconds",
                2.0 * self.joint_config.control_interval_seconds,
            )
        )
        if not math.isfinite(grace_seconds) or grace_seconds < 0.0:
            raise ValueError("Failed-yield preview grace must be non-negative.")
        active_pairs = {(hdv_id, vehicle_id) for hdv_id in unresponsive_hdv_ids}
        pending = getattr(self, "joint_failed_yield_preview_pending_since", {})
        pending = {
            pair: started_at
            for pair, started_at in pending.items()
            if pair[1] != vehicle_id or pair in active_pairs
        }
        for pair in active_pairs:
            pending.setdefault(pair, float(simulation_time))
        self.joint_failed_yield_preview_pending_since = pending
        return bool(
            active_pairs
            and any(
                simulation_time + 1.0e-9 < started_at + grace_seconds
                for pair, started_at in pending.items()
                if pair in active_pairs
            )
        )

    def _reservation_approach_tracking_allowed(
        self,
        *,
        state: Any,
        grant: Any,
        simulation_time: float,
        safety: Any,
        slot_open: bool,
        context: Any | None = None,
    ) -> bool:
        plan = getattr(
            self, "joint_staged_hdv_follower_contract_plan_by_vehicle", {}
        ).get(state.vehicle_id, self.current_joint_plan)
        passage = plan.passage_for(state.vehicle_id) if plan is not None else None
        if self._joint_service_debt_rollback_hold_required(state):
            self.joint_service_debt_rollback_hold_steps += 1
            self.joint_service_debt_rollback_hold_vehicle_ids.add(state.vehicle_id)
            return False
        if passage is not None and passage.requires_stop:
            distance_to_stop_line = max(
                0.0, self._distance_to_stop_line_for_joint(state)
            )
            stopped_speed = float(
                self.rule_config.get("metrics", {}).get("stopped_speed_threshold", 0.1)
            )
            if (
                float(state.speed) <= stopped_speed + 1.0e-9
                and distance_to_stop_line
                <= self._joint_required_stop_completion_distance_m() + 1.0e-9
            ):
                self.joint_required_stop_completed_vehicle_ids.add(state.vehicle_id)
                self.joint_required_stop_completed_at.setdefault(
                    state.vehicle_id, simulation_time
                )
            completed_at = self.joint_required_stop_completed_at.get(state.vehicle_id)
            if (
                distance_to_stop_line
                <= self._joint_required_stop_completion_distance_m() + 1.0e-9
                and (
                    state.vehicle_id
                    not in self.joint_required_stop_completed_vehicle_ids
                    or completed_at is None
                    or simulation_time
                    < completed_at + self.joint_config.control_interval_seconds - 1.0e-9
                )
            ):
                self.joint_required_stop_completion_hold_steps += 1
                self.joint_required_stop_completion_hold_vehicle_ids.add(
                    state.vehicle_id
                )
                return False
        if passage is not None and required_stop_staging_hold_required(
            passage,
            simulation_time=simulation_time,
            distance_to_stop_line_m=max(
                0.0, self._distance_to_stop_line_for_joint(state)
            ),
            speed_mps=max(0.0, float(state.speed)),
            acceleration_mps2=self.joint_config.maximum_acceleration_mps2,
            release_lead_seconds=(self.joint_required_stop_release_lead_seconds),
        ):
            return False
        if context is not None and state.vehicle_id in getattr(
            self, "joint_staged_hdv_follower_contract_plan_by_vehicle", {}
        ):
            request = self.request_manager.get(
                state.vehicle_id
            ) or self._request_from_state(state, simulation_time)
            if self._joint_staged_hdv_follower_live_contract_allows(
                state=state,
                request=request,
                context=context,
                safety=safety,
                simulation_time=simulation_time,
            ):
                self.joint_staged_hdv_follower_live_contract_steps += 1
                self.joint_staged_hdv_follower_live_contract_vehicle_ids.add(
                    state.vehicle_id
                )
                return True
        # Legal ICV-first precedence does not prove that the HDV has already
        # opened the physical TTC/PET margin. Keep every observed physical HDV
        # in the live tracking gate; the pair may still proceed while the gap is
        # safe, but a closing gap can no longer be hidden by a precedence latch.
        uncovered_physical_hdv_ids = (
            set(getattr(context, "physical_hdv_conflict_vehicle_ids", ()))
            if context is not None
            else set()
        )
        has_uncovered_hdv_conflict = bool(uncovered_physical_hdv_ids)
        coordination = self.rule_config.get("coordination", {})
        minimum_tracking_ttc = self.safety_gate.config.minimum_ttc
        minimum_tracking_pet = self.safety_gate.config.minimum_pet
        if has_uncovered_hdv_conflict:
            minimum_tracking_ttc = max(
                minimum_tracking_ttc,
                float(coordination.get("joint_tracking_minimum_hdv_ttc_seconds", 3.0)),
            )
            minimum_tracking_pet = self._joint_hdv_tracking_minimum_pet(
                vehicle_id=state.vehicle_id,
                physical_hdv_ids=uncovered_physical_hdv_ids,
            )
        live_risk_requires_hold = bool(
            context is not None
            and live_joint_tracking_risk_requires_hold(
                exact_conflict_evidence=bool(context.exact_junction_foes_available),
                has_physical_conflict=bool(
                    context.physical_icv_conflict_vehicle_ids
                    or uncovered_physical_hdv_ids
                ),
                ttc=context.ttc,
                pet=context.pet,
                minimum_ttc=minimum_tracking_ttc,
                minimum_pet=minimum_tracking_pet,
            )
        )
        tracking_conflict_ids = tuple(
            sorted(
                set(
                    getattr(context, "physical_icv_conflict_vehicle_ids", ())
                    if context is not None
                    else ()
                )
                | uncovered_physical_hdv_ids
            )
        )
        base_tracking_allowed = super()._reservation_approach_tracking_allowed(
            state=state,
            grant=grant,
            simulation_time=simulation_time,
            safety=safety,
            slot_open=slot_open,
            context=context,
        )
        if live_risk_requires_hold:
            self.joint_live_risk_tracking_hold_steps += 1
            self.joint_live_risk_tracking_hold_vehicle_ids.add(state.vehicle_id)
            if state.vehicle_id in getattr(
                self,
                "joint_commitment_preview_vehicle_ids",
                set(),
            ):
                required_pairs = getattr(
                    self,
                    "joint_arrival_precedence_response_required_pairs",
                    set(),
                )
                observed_pairs = getattr(
                    self,
                    "joint_approaching_hdv_response_pairs",
                    set(),
                )
                unresponsive_hdv_ids = frozenset(uncovered_physical_hdv_ids) & {
                    pair[0]
                    for pair in required_pairs - observed_pairs
                    if pair[1] == state.vehicle_id
                }
                if self._joint_failed_yield_preview_grace_active(
                    vehicle_id=state.vehicle_id,
                    unresponsive_hdv_ids=unresponsive_hdv_ids,
                    simulation_time=simulation_time,
                ):
                    # Apply one or two reversible braking commands while SUMO's
                    # HDV response becomes observable at 5 Hz. Entry authority
                    # remains closed throughout this bounded handshake.
                    self.joint_failed_yield_preview_grace_hold_steps += 1
                    self.joint_failed_yield_preview_grace_hold_vehicle_ids.add(
                        state.vehicle_id
                    )
                    return False
                if unresponsive_hdv_ids:
                    self._abort_failed_yield_preview(
                        state=state,
                        grant=grant,
                        simulation_time=simulation_time,
                        conflicting_hdv_ids=unresponsive_hdv_ids,
                    )
                    return False
            target_speed = self._reservation_target_speed(
                state,
                grant,
                simulation_time,
            )
            no_regret_hdv_retime_coast = self._joint_no_regret_hdv_retime_coast_allowed(
                state=state,
                grant=grant,
                context=context,
                safety=safety,
                target_speed=target_speed,
            )
            if no_regret_hdv_retime_coast:
                target_speed = max(float(state.speed), float(target_speed or 0.0))
                previous_coast_at = self.joint_no_regret_hdv_retime_coast_at.get(
                    state.vehicle_id
                )
                self.joint_no_regret_hdv_retime_coast_at[state.vehicle_id] = (
                    simulation_time
                )
                if previous_coast_at != simulation_time:
                    self.joint_no_regret_hdv_retime_coast_steps += 1
                    self.joint_no_regret_hdv_retime_coast_vehicle_ids.add(
                        state.vehicle_id
                    )
                    if len(self.joint_no_regret_hdv_retime_coast_samples) < 100:
                        self.joint_no_regret_hdv_retime_coast_samples.append(
                            {
                                "simulation_time": float(simulation_time),
                                "vehicle_id": state.vehicle_id,
                                "distance_to_stop_line_m": float(
                                    self._distance_to_stop_line_for_joint(state)
                                ),
                                "speed_mps": float(state.speed),
                                "schedule_shift_seconds": float(
                                    grant.reserved_entry_time
                                    - grant.original_reserved_entry_time
                                ),
                            }
                        )
            risk_mitigating = bool(
                base_tracking_allowed
                and context is not None
                and risk_mitigating_tracking_contract_satisfied(
                    self.current_joint_plan,
                    vehicle_id=state.vehicle_id,
                    simulation_time=simulation_time,
                    control_interval_seconds=(
                        self.joint_config.control_interval_seconds
                    ),
                    current_speed_mps=float(state.speed),
                    target_speed_mps=target_speed,
                    observed_conflict_vehicle_ids=tracking_conflict_ids,
                    hard_occupancy_vehicle_ids=(self.current_joint_hard_occupancy_ids),
                )
            )
            abortable_rolling = bool(
                base_tracking_allowed
                and context is not None
                and abortable_rolling_tracking_contract_satisfied(
                    self.current_joint_plan,
                    vehicle_id=state.vehicle_id,
                    simulation_time=simulation_time,
                    control_interval_seconds=(
                        self.joint_config.control_interval_seconds
                    ),
                    distance_to_stop_line_m=max(
                        0.0, self._distance_to_stop_line_for_joint(state)
                    ),
                    current_speed_mps=float(state.speed),
                    target_speed_mps=target_speed,
                    stop_line_buffer_m=float(
                        self.rule_config["safety"]["stop_line_buffer"]
                    ),
                    comfortable_deceleration_mps2=(
                        self.joint_config.comfortable_deceleration_mps2
                    ),
                    observed_conflict_vehicle_ids=tracking_conflict_ids,
                    hard_occupancy_vehicle_ids=(self.current_joint_hard_occupancy_ids),
                )
            )
            distance_to_stop_line = self._distance_to_stop_line_for_joint(state)
            next_tick_clearance_coast = bool(
                context is not None
                and math.isfinite(distance_to_stop_line)
                and next_tick_clearance_coast_contract_satisfied(
                    self.current_joint_plan,
                    vehicle_id=state.vehicle_id,
                    simulation_time=simulation_time,
                    control_interval_seconds=(
                        self.joint_config.control_interval_seconds
                    ),
                    distance_to_stop_line_m=max(0.0, distance_to_stop_line),
                    current_speed_mps=float(state.speed),
                    requested_target_speed_mps=target_speed,
                    maximum_acceleration_mps2=(
                        self.joint_config.maximum_acceleration_mps2
                    ),
                    observed_conflict_vehicle_ids=tracking_conflict_ids,
                    hard_occupancies_by_id=getattr(
                        self, "current_joint_hard_occupancies_by_id", {}
                    ),
                )
            )
            self.joint_risk_mitigating_tracking_steps += int(risk_mitigating)
            if risk_mitigating:
                self.joint_risk_mitigating_tracking_vehicle_ids.add(state.vehicle_id)
            self.joint_abortable_rolling_tracking_steps += int(abortable_rolling)
            if abortable_rolling:
                self.joint_abortable_rolling_tracking_vehicle_ids.add(state.vehicle_id)
            self.joint_next_tick_clearance_coast_steps = getattr(
                self, "joint_next_tick_clearance_coast_steps", 0
            ) + int(next_tick_clearance_coast)
            coast_vehicle_ids = getattr(
                self, "joint_next_tick_clearance_coast_vehicle_ids", set()
            )
            if next_tick_clearance_coast:
                coast_vehicle_ids.add(state.vehicle_id)
                coast_at = getattr(self, "joint_next_tick_clearance_coast_at", {})
                coast_at[state.vehicle_id] = simulation_time
                self.joint_next_tick_clearance_coast_at = coast_at
            self.joint_next_tick_clearance_coast_vehicle_ids = coast_vehicle_ids
            return risk_mitigating or abortable_rolling or next_tick_clearance_coast
        if base_tracking_allowed:
            return True
        if (
            grant is None
            or grant.phase_id != "reservation_timeline"
            or not grant.valid_at(simulation_time)
            or slot_open
            or state.inside_target_junction
            or self.current_joint_plan is None
            or self.current_joint_plan.passage_for(state.vehicle_id) is None
        ):
            return False
        if self._crossing_commitment_required(state):
            # A valid no-stop schedule is latched by observe() before roadside
            # replanning. If it was not eligible for that immutable contract,
            # this fallback must not keep moving beyond the hard-braking bound.
            return False
        # Receding-horizon tracking must continue at the braking boundary and
        # within the final stop-line buffer. Otherwise SUMO_WAIT stops the ICV,
        # the next projection shifts its kinematic earliest-arrival forward,
        # and the target becomes impossible to catch. Entry authority remains
        # closed until the slot opens and the exact rolling gate approves it.
        if not self._downstream_available(state):
            return False
        if safety.allowed:
            return True
        transient_checks = {
            "conflict_zone_occupied",
            "hdv_rule_conflict",
            "physical_hdv_conflict",
            "hdv_precedence",
            "physical_icv_conflict",
            "ttc",
            "pet",
        }
        if (
            not safety.failed_checks
            or not set(safety.failed_checks) <= transient_checks
        ):
            return False
        conflict_ids = (
            tracking_conflict_ids
            if context is not None
            else tuple(safety.conflicting_vehicle_ids)
        )
        covered = continuous_tracking_contract_satisfied(
            self.current_joint_plan,
            vehicle_id=state.vehicle_id,
            simulation_time=simulation_time,
            observed_conflict_vehicle_ids=conflict_ids,
            hard_occupancy_vehicle_ids=self.current_joint_hard_occupancy_ids,
        )
        self.joint_continuous_tracking_contract_steps += int(covered)
        return covered

    def _joint_no_regret_hdv_retime_coast_allowed(
        self,
        *,
        state: Any,
        grant: Any,
        context: Any,
        safety: Any,
        target_speed: float | None,
    ) -> bool:
        """Keep a tiny HDV-induced retime from destroying a native open gap.

        A sub-second rolling-MPC correction can move an otherwise free-flow ICV
        behind a later HDV platoon. For an HDV-only, still-reversible approach,
        preserve current speed for this tick and let the next exact-foe update
        either recover the slot or hand the pair to SUMO ROW arbitration.
        """

        coordination = self.rule_config.get("coordination", {})
        if not bool(coordination.get("joint_no_regret_hdv_retime_coast_enabled", True)):
            return False
        maximum_shift = float(
            coordination.get(
                "joint_no_regret_hdv_retime_coast_maximum_shift_seconds", 0.5
            )
        )
        initiation_maximum_shift = float(
            coordination.get(
                "joint_no_regret_hdv_retime_coast_initiation_maximum_shift_seconds",
                0.2,
            )
        )
        minimum_distance = float(
            coordination.get(
                "joint_no_regret_hdv_retime_coast_minimum_distance_m", 50.0
            )
        )
        maximum_distance = float(
            coordination.get(
                "joint_no_regret_hdv_retime_coast_maximum_distance_m", 65.0
            )
        )
        minimum_speed = float(
            coordination.get("joint_no_regret_hdv_retime_coast_minimum_speed_mps", 13.8)
        )
        latch_seconds = float(
            coordination.get("joint_no_regret_hdv_retime_coast_latch_seconds", 2.0)
        )
        bounded_values = (
            maximum_shift,
            initiation_maximum_shift,
            minimum_distance,
            maximum_distance,
            minimum_speed,
            latch_seconds,
        )
        if (
            not all(math.isfinite(value) for value in bounded_values)
            or min(bounded_values) < 0.0
            or initiation_maximum_shift > maximum_shift
            or minimum_distance > maximum_distance
            or latch_seconds <= 0.0
        ):
            raise ValueError("Joint no-regret HDV retime-coast bounds are invalid.")
        original_entry = getattr(grant, "original_reserved_entry_time", None)
        reserved_entry = getattr(grant, "reserved_entry_time", None)
        if original_entry is None or reserved_entry is None or target_speed is None:
            return False
        schedule_shift = float(reserved_entry) - float(original_entry)
        failed_checks = set(getattr(safety, "failed_checks", ()))
        native_managed_checks = {
            "leader_gap",
            "conflict_zone_occupied",
            "hdv_rule_conflict",
            "physical_hdv_conflict",
            "hdv_precedence",
            "ttc",
            "pet",
        }
        conflict_ids = set(getattr(context, "conflicting_vehicle_ids", ()))
        conflict_states = [self.state_by_vehicle.get(item) for item in conflict_ids]
        simulation_time = float(getattr(state, "simulation_time", math.inf))
        distance_to_stop_line = self._distance_to_stop_line_for_joint(state)
        active_until = getattr(self, "joint_no_regret_hdv_retime_coast_until", {}).get(
            state.vehicle_id, -math.inf
        )
        contract_active = simulation_time + 1.0e-9 < active_until
        initiation_allowed = bool(
            not contract_active
            and schedule_shift <= initiation_maximum_shift + 1.0e-9
            and minimum_distance - 1.0e-9
            <= distance_to_stop_line
            <= maximum_distance + 1.0e-9
            and float(state.speed) + 1.0e-9 >= minimum_speed
        )
        common_contract = bool(
            state.vehicle_type == "ICV"
            and not state.inside_target_junction
            and math.isfinite(float(target_speed))
            and float(target_speed) + 1.0e-9 < float(state.speed)
            and schedule_shift > 1.0e-9
            and schedule_shift <= maximum_shift + 1.0e-9
            and failed_checks
            and failed_checks <= native_managed_checks
            and getattr(context, "exact_junction_foes_available", False)
            and getattr(context, "downstream_available", False)
            and not getattr(context, "physical_icv_conflict_vehicle_ids", ())
            and conflict_ids
            and all(
                other is not None and other.vehicle_type == "HDV"
                for other in conflict_states
            )
            and not self._sumo_native_leader_blocked(state)
            and _comfortable_stop_before_line_possible(
                state,
                self.rule_config,
                comfortable_deceleration=(
                    self.joint_config.comfortable_deceleration_mps2
                ),
            )
        )
        allowed = bool(common_contract and (contract_active or initiation_allowed))
        active_contracts = getattr(self, "joint_no_regret_hdv_retime_coast_until", None)
        if active_contracts is None:
            active_contracts = {}
            self.joint_no_regret_hdv_retime_coast_until = active_contracts
        if allowed and initiation_allowed:
            active_contracts[state.vehicle_id] = simulation_time + latch_seconds
        elif contract_active and not allowed:
            active_contracts.pop(state.vehicle_id, None)
        return allowed

    def _wait_stop_line_buffer(
        self,
        *,
        state: Any,
        control_row: dict[str, Any],
        simulation_time: float,
    ) -> float:
        base = super()._wait_stop_line_buffer(
            state=state,
            control_row=control_row,
            simulation_time=simulation_time,
        )
        passage = (
            self.current_joint_plan.passage_for(state.vehicle_id)
            if self.current_joint_plan is not None
            else None
        )
        atomic_replan_hold = bool(
            control_row.get("transition_reason") == "reservation_atomic_replan_wait"
            or state.vehicle_id in self.reservation_replan_wait_vehicle_ids
        )
        if state.inside_target_junction or (
            (passage is None or not passage.requires_stop) and not atomic_replan_hold
        ):
            return base
        self.joint_required_stop_staging_steps += 1
        self.joint_required_stop_staging_vehicle_ids.add(state.vehicle_id)
        return max(base, self.joint_required_stop_staging_buffer_m)

    def _joint_legal_priority_hdv_ids(
        self,
        requests: list[ICVRequest],
        *,
        libsumo: Any | None,
    ) -> set[str]:
        """Read SUMO's exact ego-yield flag for every controlled ICV."""

        if libsumo is None:
            return set()
        detection_distance = float(
            self.rule_config.get("integration", {}).get(
                "hdv_priority_detection_distance", 60.0
            )
        )
        query_distance = _junction_foe_query_distance(
            self.rule_config,
            detection_distance,
        )
        hard: set[str] = set()
        for request in requests:
            try:
                foes = libsumo.vehicle.getJunctionFoes(
                    request.vehicle_id,
                    query_distance,
                )
            except Exception:
                continue
            for foe in foes:
                if len(foe) < 9 or not bool(foe[7]):
                    continue
                vehicle_id = str(foe[0])
                state = self.state_by_vehicle.get(vehicle_id)
                ego = self.state_by_vehicle.get(request.vehicle_id)
                if (
                    state is not None
                    and state.vehicle_type == "HDV"
                    and (
                        state.inside_target_junction
                        or self._distance_to_stop_line_for_joint(state)
                        <= detection_distance + 1.0e-9
                    )
                    and not self._hdv_is_causally_blocked_for_conflict_prediction(state)
                ):
                    if (
                        ego is not None
                        and not state.inside_target_junction
                        and (
                            self._joint_opposing_left_turn_hdv_yields_to_straight_icv(
                                ego=ego,
                                hdv=state,
                            )
                            or self._joint_right_side_hdv_yields_to_icv(
                                ego=ego,
                                hdv=state,
                            )
                        )
                    ):
                        # SUMO response flags are state dependent: after the
                        # Roadside slows an ICV, getJunctionFoes can temporarily
                        # ask that vehicle to respond. That must not reverse a
                        # statutory turn or right-before-left relation and turn
                        # the yielding HDV into an indefinite hard blocker.
                        continue
                    hard.add(vehicle_id)
        return hard

    def _joint_queue_occluded_hdv_ids(self) -> set[str]:
        return {
            state.vehicle_id
            for state in self.state_by_vehicle.values()
            if self._hdv_is_causally_blocked_for_conflict_prediction(state)
        }

    def _hdv_conflict_prediction_revalidation_horizon_seconds(
        self, state: Any
    ) -> float:
        """Cover one bounded HDV state transition in the transactional fixed set."""

        if state.vehicle_type != "HDV":
            return 0.0
        horizon = float(
            self.rule_config.get("coordination", {}).get(
                "joint_hdv_prediction_revalidation_horizon_seconds",
                0.0,
            )
        )
        if not math.isfinite(horizon) or horizon < 0.0:
            raise ValueError(
                "Joint HDV prediction revalidation horizon must be finite and "
                "non-negative."
            )
        return horizon

    def _hdv_is_causally_blocked_for_conflict_prediction(self, state: Any) -> bool:
        """Return whether a nearby longitudinal leader bounds this HDV's arrival."""

        if state.vehicle_type != "HDV" or state.inside_target_junction:
            return False
        leader_id, leader_gap = self._longitudinal_leader_info(state)
        maximum_gap = float(
            self.rule_config.get("coordination", {}).get(
                "joint_queue_causal_hdv_maximum_leader_gap_m", 12.0
            )
        )
        if maximum_gap < 0.0:
            raise ValueError(
                "joint_queue_causal_hdv_maximum_leader_gap_m must be non-negative"
            )
        if (
            not leader_id
            or leader_gap is None
            or float(leader_gap) < 0.0
            or float(leader_gap) > maximum_gap + 1.0e-9
        ):
            return False
        leader = self.state_by_vehicle.get(leader_id)
        if leader is None:
            return False
        # An outgoing leader no longer constrains conflict-point arrival. An
        # incoming or internal leader is a physical ordering constraint, even
        # when the follower itself has statutory priority against another stream.
        leader_distance = getattr(leader, "distance_to_stop_line", None)
        if not leader.inside_target_junction and leader_distance is None:
            return False
        if leader.inside_target_junction:
            return True
        follower_distance = getattr(state, "distance_to_stop_line", None)
        return bool(
            follower_distance is not None
            and float(leader_distance) + 1.0e-6 < float(follower_distance)
        )

    def _annotate_lane_resolved_nonconflicts(
        self,
        occupancies: list[ReservationWindow],
        *,
        requests: list[ICVRequest],
    ) -> list[ReservationWindow]:
        """Preserve lane geometry before fixed occupancies become time intervals.

        Vehicles are generated on extended upstream edges, while the conflict
        matrix is keyed by the final incoming lanes. A fixed HDV occupancy is an
        explicit time interval and therefore cannot by itself recover that lane
        relation inside the reservation manager. Mark only request/occupancy
        pairs for which the matrix resolves to zero applicable crossing or merge
        points; missing or ambiguous geometry remains blocking.
        """

        annotated: list[ReservationWindow] = []
        traversal = self.joint_config.traversal_seconds
        for occupancy in occupancies:
            other = self.state_by_vehicle.get(occupancy.vehicle_id)
            if other is None:
                annotated.append(occupancy)
                continue
            try:
                other_lane = _target_stop_line(other, self.movement_map)[1]
            except (KeyError, StopIteration, TypeError, ValueError):
                annotated.append(occupancy)
                continue
            occupancy = replace(occupancy, geometry_lane_id=other_lane)
            lane_nonblocking_ids: set[str] = set()
            for request in requests:
                if (
                    request.vehicle_id == occupancy.vehicle_id
                    or not self.reservation_manager.movements_conflict(
                        request.movement_id, occupancy.movement_id
                    )
                ):
                    continue
                request_window = ReservationWindow(
                    vehicle_id=request.vehicle_id,
                    movement_id=request.movement_id,
                    entry_time=0.0,
                    exit_time=traversal,
                    natural_entry_time=0.0,
                    source="joint_lane_geometry_probe",
                    lane_id=request.lane_id,
                )
                occupancy_window = ReservationWindow(
                    vehicle_id=occupancy.vehicle_id,
                    movement_id=occupancy.movement_id,
                    entry_time=0.0,
                    exit_time=traversal,
                    natural_entry_time=0.0,
                    source="joint_lane_geometry_probe",
                    lane_id=other_lane,
                )
                if not self.reservation_manager.pair_conflict_intervals(
                    request_window, occupancy_window
                ):
                    lane_nonblocking_ids.add(request.vehicle_id)
                    self.joint_lane_resolved_nonconflict_pairs.add(
                        (occupancy.vehicle_id, request.vehicle_id)
                    )
            self.joint_lane_resolved_nonconflict_pair_steps += len(lane_nonblocking_ids)
            annotated.append(
                replace(
                    occupancy,
                    nonblocking_vehicle_ids=(
                        occupancy.nonblocking_vehicle_ids
                        | frozenset(lane_nonblocking_ids)
                    ),
                )
                if lane_nonblocking_ids
                else occupancy
            )
        return annotated

    def _annotate_cleared_internal_pairs(
        self,
        occupancies: list[ReservationWindow],
        *,
        requests: list[ICVRequest],
        libsumo: Any | None,
    ) -> list[ReservationWindow]:
        """Make a unioned internal occupancy pair-specific after point clearance.

        ``_fixed_reservation_occupancies`` conservatively unions one internal
        vehicle's intervals across all active requests. That union must remain
        hard for requests whose concrete conflict point is ahead, but it must
        not block a different request after the vehicle's rear has already
        cleared their shared point. The geometry proof below is fail-closed.
        """

        annotated: list[ReservationWindow] = []
        for occupancy in occupancies:
            other = self.state_by_vehicle.get(occupancy.vehicle_id)
            if other is None or not other.inside_target_junction:
                annotated.append(occupancy)
                continue
            cleared_ids = {
                request.vehicle_id
                for request in requests
                if request.vehicle_id != occupancy.vehicle_id
                and self.reservation_manager.movements_conflict(
                    request.movement_id, occupancy.movement_id
                )
                and (ego := self.state_by_vehicle.get(request.vehicle_id)) is not None
                and self._inside_vehicle_has_cleared_pair_conflict(
                    ego=ego,
                    other=other,
                    libsumo=libsumo,
                )
            }
            if cleared_ids:
                self.joint_cleared_internal_pair_nonblocking_steps += len(cleared_ids)
                self.joint_cleared_internal_pair_nonblocking_pairs.update(
                    (occupancy.vehicle_id, vehicle_id) for vehicle_id in cleared_ids
                )
                occupancy = replace(
                    occupancy,
                    nonblocking_vehicle_ids=(
                        occupancy.nonblocking_vehicle_ids | frozenset(cleared_ids)
                    ),
                )
            annotated.append(occupancy)
        return annotated

    def _annotate_longitudinal_follower_nonblockers(
        self,
        occupancies: list[ReservationWindow],
        *,
        requests: list[ICVRequest],
    ) -> list[ReservationWindow]:
        """Prevent a physical follower from being scheduled ahead of its leader.

        Fixed native occupancies are unordered future predictions. The generic
        reservation manager conservatively treats every same-lane fixed window
        as a predecessor, including a native vehicle physically behind the
        controlled ICV. On a concrete incoming lane that reverses longitudinal
        order and can create an endless stream of later arrivals ahead of a
        stopped ICV. Mark only the leading request as nonblocked by that exact
        follower; the follower remains a hard occupancy for every other path.
        """

        minimum_gap = float(
            self.rule_config.get("coordination", {}).get(
                "joint_longitudinal_order_minimum_gap_m",
                1.0,
            )
        )
        if not math.isfinite(minimum_gap) or minimum_gap < 0.0:
            raise ValueError(
                "Longitudinal-order minimum gap must be finite and non-negative."
            )
        annotated: list[ReservationWindow] = []
        for occupancy in occupancies:
            follower = self.state_by_vehicle.get(occupancy.vehicle_id)
            if follower is None or follower.inside_target_junction:
                annotated.append(occupancy)
                continue
            follower_distance = getattr(follower, "distance_to_stop_line", None)
            try:
                follower_distance = float(follower_distance)
                follower_stop_line = _target_stop_line(follower, self.movement_map)
            except (KeyError, StopIteration, TypeError, ValueError):
                annotated.append(occupancy)
                continue
            if not math.isfinite(follower_distance):
                annotated.append(occupancy)
                continue
            nonblocking_ids: set[str] = set()
            for request in requests:
                if request.vehicle_id == occupancy.vehicle_id:
                    continue
                try:
                    request_distance = float(request.distance_to_stop_line)
                    request_stop_line = _target_stop_line(request, self.movement_map)
                except (KeyError, StopIteration, TypeError, ValueError):
                    continue
                if (
                    not math.isfinite(request_distance)
                    or follower_stop_line != request_stop_line
                    or follower_distance <= request_distance + minimum_gap + 1.0e-9
                ):
                    continue
                nonblocking_ids.add(request.vehicle_id)
                self.joint_longitudinal_follower_nonblocking_pairs.add(
                    (occupancy.vehicle_id, request.vehicle_id)
                )
            self.joint_longitudinal_follower_nonblocking_pair_steps += len(
                nonblocking_ids
            )
            annotated.append(
                replace(
                    occupancy,
                    nonblocking_vehicle_ids=(
                        occupancy.nonblocking_vehicle_ids | frozenset(nonblocking_ids)
                    ),
                )
                if nonblocking_ids
                else occupancy
            )
        return annotated

    def _annotate_hdv_yield_pairs(
        self,
        occupancies: list[ReservationWindow],
        *,
        requests: list[ICVRequest],
        libsumo: Any | None,
    ) -> list[ReservationWindow]:
        request_ids = {request.vehicle_id for request in requests}
        retained_pairs = {
            pair
            for pair in self.joint_approaching_hdv_yield_pairs
            if (
                pair[1] in request_ids
                or (
                    (icv := self.state_by_vehicle.get(pair[1])) is not None
                    and icv.vehicle_type == "ICV"
                    and (
                        icv.inside_target_junction
                        or pair[1] in self.execution_right_vehicle_ids
                        or pair[1] in self.crossing_commitment_vehicle_ids
                        or pair[1] in self.crossing_authorized_vehicle_ids
                    )
                )
            )
            and (hdv := self.state_by_vehicle.get(pair[0])) is not None
            and hdv.vehicle_type == "HDV"
            and not hdv.inside_target_junction
        }
        self.joint_approaching_hdv_yield_pair_release_count += len(
            self.joint_approaching_hdv_yield_pairs - retained_pairs
        )
        self.joint_approaching_hdv_yield_pairs = retained_pairs
        arrival_order_only_pairs = getattr(
            self, "joint_arrival_order_only_yield_pairs", set()
        )
        arrival_order_only_pairs.intersection_update(retained_pairs)
        self.joint_arrival_order_only_yield_pairs = arrival_order_only_pairs
        response_required_pairs: set[tuple[str, str]] = set()
        prevalidated_pairs: set[tuple[str, str]] = set()
        response_pairs = getattr(self, "joint_approaching_hdv_response_pairs", set())
        response_started_at = getattr(
            self, "joint_approaching_hdv_response_started_at", {}
        )
        annotated: list[ReservationWindow] = []
        for occupancy in occupancies:
            hdv = self.state_by_vehicle.get(occupancy.vehicle_id)
            if hdv is None or hdv.vehicle_type != "HDV":
                annotated.append(occupancy)
                continue
            yielding_to_ids: set[str] = set()
            for request in requests:
                ego = self.state_by_vehicle.get(request.vehicle_id)
                if ego is None:
                    continue
                if hdv.inside_target_junction:
                    pair_allows_icv = self._joint_internal_hdv_yields_to_icv(
                        ego=ego,
                        hdv=hdv,
                        libsumo=libsumo,
                    )
                else:
                    pair_allows_icv = self._joint_approaching_hdv_precedence_allows_icv(
                        ego=ego,
                        hdv=hdv,
                        libsumo=libsumo,
                    )
                    pair = (hdv.vehicle_id, ego.vehicle_id)
                    physical_yield_established = bool(
                        pair_allows_icv
                        and self._approaching_hdv_is_yielding_before_pair_conflict(
                            ego=ego,
                            other=hdv,
                            libsumo=libsumo,
                        )
                    )
                    if pair_allows_icv and pair in getattr(
                        self, "joint_failed_yield_preview_pairs", set()
                    ):
                        if physical_yield_established:
                            getattr(
                                self,
                                "joint_failed_yield_preview_pairs",
                                set(),
                            ).discard(pair)
                        else:
                            # The prediction has already failed once at the
                            # rolling TTC/PET gate. Do not keep treating the
                            # same legal relation as physical free space until
                            # SUMO dynamics prove the HDV has actually yielded.
                            pair_allows_icv = False
                    response_required = bool(
                        pair_allows_icv
                        and self._joint_fixed_occupancy_response_required(
                            request=request,
                            occupancy=occupancy,
                            ego=ego,
                            pair=pair,
                        )
                    )
                    if pair_allows_icv and response_required:
                        response_required_pairs.add(pair)
                        self.joint_conflict_window_response_required_steps = (
                            getattr(
                                self,
                                "joint_conflict_window_response_required_steps",
                                0,
                            )
                            + 1
                        )
                        response_history = getattr(
                            self,
                            "joint_conflict_window_response_required_pair_history",
                            set(),
                        )
                        response_history.add(pair)
                        self.joint_conflict_window_response_required_pair_history = (
                            response_history
                        )
                        response_confirmed = bool(
                            physical_yield_established or pair in response_pairs
                        )
                        if physical_yield_established and pair not in response_pairs:
                            prepare_pairs = getattr(
                                self,
                                "joint_approaching_hdv_prepare_response_pairs",
                                set(),
                            )
                            if pair not in prepare_pairs:
                                prepare_pairs.add(pair)
                                self.joint_approaching_hdv_prepare_response_pair_count = (
                                    getattr(
                                        self,
                                        "joint_approaching_hdv_prepare_response_pair_count",
                                        0,
                                    )
                                    + 1
                                )
                            self.joint_approaching_hdv_prepare_response_pairs = (
                                prepare_pairs
                            )
                            response_pairs.add(pair)
                            response_started_at.pop(pair, None)
                            self.joint_approaching_hdv_response_pair_count = (
                                getattr(
                                    self,
                                    "joint_approaching_hdv_response_pair_count",
                                    0,
                                )
                                + 1
                            )
                        if not response_confirmed:
                            # Phase 1 (prepare): remove the constant-speed HDV
                            # occupancy so SUMO can observe the ICV-first intent
                            # and produce a physical yield response.  The pair
                            # remains response-pending, therefore the separate
                            # commitment gate cannot let the ICV cross the
                            # reversible boundary until that response is seen.
                            self.joint_conflict_window_pending_response_preview_steps = (
                                getattr(
                                    self,
                                    "joint_conflict_window_pending_response_preview_steps",
                                    0,
                                )
                                + 1
                            )
                            preview_pairs = getattr(
                                self,
                                "joint_conflict_window_pending_response_preview_pairs",
                                set(),
                            )
                            preview_pairs.add(pair)
                            self.joint_conflict_window_pending_response_preview_pairs = preview_pairs
                    elif pair_allows_icv:
                        prevalidated_pairs.add(pair)
                        self.joint_conflict_window_prevalidated_steps = (
                            getattr(
                                self,
                                "joint_conflict_window_prevalidated_steps",
                                0,
                            )
                            + 1
                        )
                        prevalidated_history = getattr(
                            self,
                            "joint_conflict_window_prevalidated_pair_history",
                            set(),
                        )
                        prevalidated_history.add(pair)
                        self.joint_conflict_window_prevalidated_pair_history = (
                            prevalidated_history
                        )
                    if (
                        pair_allows_icv
                        and pair in self.joint_arrival_order_only_yield_pairs
                        and not physical_yield_established
                    ):
                        if self._joint_arrival_order_preview_allows_nonblocking(
                            ego=ego,
                            hdv=hdv,
                        ):
                            self.joint_arrival_order_preview_steps = (
                                getattr(
                                    self,
                                    "joint_arrival_order_preview_steps",
                                    0,
                                )
                                + 1
                            )
                            preview_pairs = getattr(
                                self,
                                "joint_arrival_order_preview_pairs",
                                set(),
                            )
                            preview_pairs.add(pair)
                            self.joint_arrival_order_preview_pairs = preview_pairs
                        else:
                            pair_allows_icv = False
                            self.joint_arrival_order_unconfirmed_block_steps = (
                                getattr(
                                    self,
                                    "joint_arrival_order_unconfirmed_block_steps",
                                    0,
                                )
                                + 1
                            )
                            blocked_pairs = getattr(
                                self,
                                "joint_arrival_order_unconfirmed_block_pairs",
                                set(),
                            )
                            blocked_pairs.add(pair)
                            self.joint_arrival_order_unconfirmed_block_pairs = (
                                blocked_pairs
                            )
                    if pair_allows_icv:
                        self.joint_approaching_hdv_precedence_planning_steps = (
                            getattr(
                                self,
                                "joint_approaching_hdv_precedence_planning_steps",
                                0,
                            )
                            + 1
                        )
                        planning_pairs = getattr(
                            self,
                            "joint_approaching_hdv_precedence_planning_pairs",
                            set(),
                        )
                        planning_pairs.add(pair)
                        self.joint_approaching_hdv_precedence_planning_pairs = (
                            planning_pairs
                        )
                if pair_allows_icv:
                    yielding_to_ids.add(request.vehicle_id)
            yielding_to = frozenset(yielding_to_ids)
            stopped_inside = bool(
                hdv.inside_target_junction
                and float(hdv.speed)
                <= float(
                    self.rule_config.get("integration", {}).get(
                        "joint_internal_hdv_yield_speed_threshold_mps", 0.5
                    )
                )
            )
            annotated.append(
                replace(
                    occupancy,
                    nonblocking_vehicle_ids=(
                        occupancy.nonblocking_vehicle_ids | yielding_to
                    ),
                    blocks_until_vehicle_clears=bool(
                        occupancy.blocks_until_vehicle_clears or stopped_inside
                    ),
                )
                if yielding_to or stopped_inside
                else occupancy
            )
        self.joint_arrival_precedence_response_required_pairs = response_required_pairs
        self.joint_conflict_window_prevalidated_pairs = prevalidated_pairs
        self.joint_approaching_hdv_response_started_at = {
            pair: started_at
            for pair, started_at in response_started_at.items()
            if pair in response_required_pairs
        }
        response_pairs.intersection_update(response_required_pairs)
        self.joint_approaching_hdv_response_pairs = response_pairs
        return annotated

    def _joint_arrival_order_preview_allows_nonblocking(
        self,
        *,
        ego: Any,
        hdv: Any,
    ) -> bool:
        """Admit an abortable ICV-first plan before the HDV visibly reacts.

        Requiring physical HDV deceleration before planning the ICV first makes
        both vehicles yield: the scheduler slows the ICV behind a constant-speed
        HDV prediction, while SUMO slows that HDV for the naturally earlier ICV.
        This preview breaks that circular dependency only while the ICV's frozen
        first-arrival order is current and the native HDV can still yield at the
        reviewed comfortable rate. SUMO right-of-way and the rolling TTC/PET
        gate remain active during execution.
        """

        pair = (hdv.vehicle_id, ego.vehicle_id)
        if (
            pair
            not in getattr(
                self,
                "joint_equal_priority_arrival_precedence_pairs",
                set(),
            )
            or hdv.inside_target_junction
            or ego.inside_target_junction
        ):
            return False
        previous_plan = getattr(self, "current_joint_plan", None)
        previous_passage = (
            previous_plan.passage_for(ego.vehicle_id)
            if previous_plan is not None
            else None
        )
        if self._joint_hdv_cannot_comfortably_yield(hdv):
            return False

        stopped_speed = float(
            self.rule_config.get("metrics", {}).get("stopped_speed_threshold", 0.1)
        )
        persistent_claim = bool(
            float(ego.speed) <= stopped_speed + 1.0e-9
            or (previous_passage is not None and previous_passage.requires_stop)
        )
        if persistent_claim:
            # The pair has already been proven ICV-first and remains physically
            # reversible: a stopped/required-stop ICV can still be held before
            # the line, while the approaching HDV can yield comfortably. Do not
            # let the controller's own temporary stop erase that precedence and
            # place every subsequently observed HDV ahead of the ICV forever.
            self.joint_persistent_priority_claim_steps = (
                getattr(self, "joint_persistent_priority_claim_steps", 0) + 1
            )
            claim_pairs = getattr(self, "joint_persistent_priority_claim_pairs", set())
            claim_pairs.add(pair)
            self.joint_persistent_priority_claim_pairs = claim_pairs
        return True

    def _joint_approaching_hdv_yields_to_icv(
        self,
        *,
        ego: Any,
        hdv: Any,
        libsumo: Any | None,
    ) -> bool:
        """Prove an approaching HDV has physically established an ICV yield.

        The legal relation is latched pair-wise as soon as SUMO or the network
        proves it. A moving HDV remains a physical occupancy until its actual
        speed and acceleration show that the yield has begun. This prevents a
        legal priority prediction from being mistaken for an already-open
        conflict-point gap.
        """

        if not self._joint_approaching_hdv_precedence_allows_icv(
            ego=ego,
            hdv=hdv,
            libsumo=libsumo,
        ):
            return False
        return self._approaching_hdv_is_yielding_before_pair_conflict(
            ego=ego,
            other=hdv,
            libsumo=libsumo,
        )

    def _joint_approaching_hdv_precedence_allows_icv(
        self,
        *,
        ego: Any,
        hdv: Any,
        libsumo: Any | None,
    ) -> bool:
        """Prove and latch a candidate ICV-first planning order.

        A legal yield is useful before the HDV has physically stopped: otherwise
        a constant-speed preview turns the major-road ICV's native open priority
        into a virtual red.  The pair is admitted only while the HDV can still
        yield comfortably.  Once admitted, the order is retained while the ICV
        executes; the live TTC/PET gate and SUMO junction authority remain active.
        """

        pair = (hdv.vehicle_id, ego.vehicle_id)
        arrival_order_only_pairs = getattr(
            self, "joint_arrival_order_only_yield_pairs", set()
        )
        self.joint_arrival_order_only_yield_pairs = arrival_order_only_pairs
        if (
            libsumo is None
            or ego.vehicle_type != "ICV"
            or hdv.vehicle_type != "HDV"
            or hdv.inside_target_junction
            or (
                hdv.vehicle_id in self.native_hdv_service_activated_vehicle_ids
                and self._native_hdv_service_protects_icv(
                    hdv_state=hdv,
                    icv_state=ego,
                )
            )
            or hdv.vehicle_id in self.emergency_vehicle_ids
            or not self._downstream_available(ego)
        ):
            self.joint_approaching_hdv_yield_pairs.discard(pair)
            self.joint_arrival_order_only_yield_pairs.discard(pair)
            return False
        detection_distance = float(
            self.rule_config.get("integration", {}).get(
                "hdv_priority_detection_distance", 60.0
            )
        )
        detection_distance = max(
            detection_distance,
            float(
                self.rule_config.get("integration", {}).get(
                    "hdv_hard_safety_preview_distance_m", detection_distance
                )
            ),
        )
        if self._distance_to_stop_line_for_joint(hdv) > detection_distance + 1.0e-9:
            return False
        try:
            foes = libsumo.vehicle.getJunctionFoes(
                ego.vehicle_id,
                _junction_foe_query_distance(
                    self.rule_config,
                    detection_distance,
                ),
            )
        except Exception:
            return False
        foe = next(
            (
                tuple(item)
                for item in foes
                if len(item) >= 9 and str(item[0]) == hdv.vehicle_id
            ),
            None,
        )
        exact_yield = bool(foe is not None and not bool(foe[7]) and bool(foe[8]))
        static_yield = bool(
            foe is None
            and self._joint_static_approaching_hdv_yield_pair(
                ego=ego,
                hdv=hdv,
            )
        )
        statutory_turn_yield = (
            self._joint_opposing_left_turn_hdv_yields_to_straight_icv(
                ego=ego,
                hdv=hdv,
            )
        )
        statutory_right_yield = self._joint_right_side_hdv_yields_to_icv(
            ego=ego,
            hdv=hdv,
        )
        arrival_order_yield = self._joint_equal_priority_arrival_order_allows_icv(
            ego=ego,
            hdv=hdv,
        )
        native_response_already_active = bool(
            exact_yield or static_yield or statutory_turn_yield or statutory_right_yield
        )
        arrival_order_only = bool(
            arrival_order_yield
            and not exact_yield
            and not static_yield
            and not statutory_turn_yield
            and not statutory_right_yield
        )
        if (
            not exact_yield
            and not static_yield
            and not statutory_turn_yield
            and not statutory_right_yield
            and not arrival_order_yield
        ):
            if pair in self.joint_approaching_hdv_yield_pairs:
                self.joint_approaching_hdv_yield_pairs.remove(pair)
                self.joint_approaching_hdv_yield_pair_release_count += 1
            self.joint_arrival_order_only_yield_pairs.discard(pair)
            return False
        # SUMO field 7 is egoResponse and field 8 is foeResponse. Only an
        # unambiguous ICV-first relation may relax this one planning pair.
        if pair in self.joint_approaching_hdv_yield_pairs:
            if arrival_order_only:
                self.joint_arrival_order_only_yield_pairs.add(pair)
            else:
                self.joint_arrival_order_only_yield_pairs.discard(pair)
            stopped_threshold = float(
                self.rule_config.get("metrics", {}).get("stopped_speed_threshold", 0.1)
            )
            ego_speed = getattr(ego, "speed", None)
            ego_missed_order = bool(
                ego_speed is not None
                and float(ego_speed) <= stopped_threshold + 1.0e-9
                and ego.vehicle_id
                not in getattr(self, "execution_right_vehicle_ids", set())
                and ego.vehicle_id
                not in getattr(self, "crossing_commitment_vehicle_ids", set())
            )
            if ego_missed_order and self._joint_hdv_cannot_comfortably_yield(
                hdv,
                native_response_already_active=native_response_already_active,
            ):
                # A pair lock records an executable ICV-first order, not a
                # permanent virtual priority. If the ICV has since stopped
                # behind another conflict and this HDV can no longer yield
                # comfortably, the old order has been missed. Release it so
                # the next hard projection schedules the ICV after the HDV.
                self.joint_approaching_hdv_yield_pairs.remove(pair)
                self.joint_arrival_order_only_yield_pairs.discard(pair)
                self.joint_approaching_hdv_yield_pair_release_count += 1
                return False
            return True
        if self._joint_hdv_cannot_comfortably_yield(
            hdv,
            native_response_already_active=native_response_already_active,
        ):
            return False
        if arrival_order_yield:
            self.joint_equal_priority_arrival_precedence_steps = (
                getattr(
                    self,
                    "joint_equal_priority_arrival_precedence_steps",
                    0,
                )
                + 1
            )
            arrival_pairs = getattr(
                self,
                "joint_equal_priority_arrival_precedence_pairs",
                set(),
            )
            arrival_pairs.add(pair)
            self.joint_equal_priority_arrival_precedence_pairs = arrival_pairs
        self.joint_approaching_hdv_yield_pairs.add(pair)
        if arrival_order_only:
            self.joint_arrival_order_only_yield_pairs.add(pair)
        else:
            self.joint_arrival_order_only_yield_pairs.discard(pair)
        self.joint_approaching_hdv_yield_pair_lock_count += 1
        return True

    def _joint_opposing_left_turn_hdv_yields_to_straight_icv(
        self,
        *,
        ego: Any,
        hdv: Any,
    ) -> bool:
        """Apply the invariant opposing left-turn-yields-to-straight rule."""

        if not hasattr(self, "movement_map") or not hasattr(self, "conflict_matrix"):
            return False
        ego_movement = self._joint_movement(str(getattr(ego, "movement_id", "")))
        hdv_movement = self._joint_movement(str(getattr(hdv, "movement_id", "")))
        if ego_movement is None or hdv_movement is None:
            return False
        ego_approach = str(ego_movement.get("approach", ""))
        hdv_approach = str(hdv_movement.get("approach", ""))
        opposite = {"N": "S", "S": "N", "E": "W", "W": "E"}
        if (
            str(ego_movement.get("turn", "")) != "S"
            or str(hdv_movement.get("turn", "")) != "L"
            or opposite.get(ego_approach) != hdv_approach
        ):
            return False
        rows = self.conflict_matrix.get("matrix", self.conflict_matrix)
        relation = rows.get(str(ego.movement_id), {}).get(str(hdv.movement_id), {})
        return bool(relation.get("conflict", False))

    def _joint_icv_statutory_precedence_pairs(
        self,
        requests: Sequence[ICVRequest],
    ) -> frozenset[tuple[str, str]]:
        """Return pair-local legal order for near-simultaneous ICV conflicts.

        The first id in each pair has precedence over the second.  Natural
        stop-line arrivals are frozen before roadside speed control begins, so
        slowing one ICV cannot dynamically reverse the legal order.  Ordinary
        vehicles only keep precedence inside SUMO's configured unsignalized
        time gap. Lane-resolved natural conflict intervals distinguish a real
        yield interaction from an earlier vehicle that clears before the
        priority vehicle reaches their shared point. Emergency priority is
        unconditional.
        """

        requests_by_id = {request.vehicle_id: request for request in requests}
        request_ids = sorted(requests_by_id)
        minimum_time_gap = float(
            getattr(getattr(self, "hdv_rule_config", None), "minimum_time_gap", 2.5)
        )
        if not math.isfinite(minimum_time_gap) or minimum_time_gap < 0.0:
            raise ValueError("ICV statutory precedence time gap is invalid.")
        frozen_arrivals = getattr(self, "joint_natural_stopline_arrival_at", {})
        emergency_ids = getattr(self, "emergency_vehicle_ids", set())
        pairs: set[tuple[str, str]] = set()

        for index, first_id in enumerate(request_ids):
            first = requests_by_id[first_id]
            for second_id in request_ids[index + 1 :]:
                second = requests_by_id[second_id]
                if not self.reservation_manager.movements_conflict(
                    first.movement_id, second.movement_id
                ):
                    continue
                first_rank = self._joint_icv_statutory_precedence_rank(
                    priority=first,
                    yielding=second,
                    priority_is_emergency=first_id in emergency_ids,
                    yielding_is_emergency=second_id in emergency_ids,
                )
                second_rank = self._joint_icv_statutory_precedence_rank(
                    priority=second,
                    yielding=first,
                    priority_is_emergency=second_id in emergency_ids,
                    yielding_is_emergency=first_id in emergency_ids,
                )
                if first_rank <= 0 and second_rank <= 0:
                    continue
                if first_rank == second_rank:
                    first_arrival = float(
                        frozen_arrivals.get(first_id, first.estimated_arrival_time)
                    )
                    second_arrival = float(
                        frozen_arrivals.get(second_id, second.estimated_arrival_time)
                    )
                    priority, yielding, rank = (
                        (first, second, first_rank)
                        if (first_arrival, first_id) <= (second_arrival, second_id)
                        else (second, first, second_rank)
                    )
                elif first_rank > second_rank:
                    priority, yielding, rank = first, second, first_rank
                else:
                    priority, yielding, rank = second, first, second_rank

                priority_arrival = float(
                    frozen_arrivals.get(
                        priority.vehicle_id, priority.estimated_arrival_time
                    )
                )
                yielding_arrival = float(
                    frozen_arrivals.get(
                        yielding.vehicle_id, yielding.estimated_arrival_time
                    )
                )
                if not all(
                    math.isfinite(value)
                    for value in (priority_arrival, yielding_arrival)
                ):
                    continue
                emergency_priority = rank >= 4
                if not emergency_priority and (
                    priority_arrival > yielding_arrival + minimum_time_gap + 1.0e-9
                    or self._joint_icv_natural_conflict_clearance_precedes(
                        priority=priority,
                        yielding=yielding,
                        priority_arrival=priority_arrival,
                        yielding_arrival=yielding_arrival,
                    )
                ):
                    pair = (priority.vehicle_id, yielding.vehicle_id)
                    self.joint_icv_statutory_temporal_clearance_steps = (
                        getattr(
                            self,
                            "joint_icv_statutory_temporal_clearance_steps",
                            0,
                        )
                        + 1
                    )
                    clearance_pairs = getattr(
                        self,
                        "joint_icv_statutory_temporal_clearance_pairs",
                        set(),
                    )
                    clearance_pairs.add(pair)
                    self.joint_icv_statutory_temporal_clearance_pairs = clearance_pairs
                    continue
                pairs.add((priority.vehicle_id, yielding.vehicle_id))
        return frozenset(pairs)

    def _joint_icv_natural_conflict_clearance_precedes(
        self,
        *,
        priority: ICVRequest,
        yielding: ICVRequest,
        priority_arrival: float,
        yielding_arrival: float,
    ) -> bool:
        """Prove that the yielding ICV naturally clears before priority arrives."""

        speeds = getattr(self, "joint_natural_stopline_speed_at", {})
        priority_speed = max(
            0.1, float(speeds.get(priority.vehicle_id, priority.speed))
        )
        yielding_speed = max(
            0.1, float(speeds.get(yielding.vehicle_id, yielding.speed))
        )
        traversal = self.joint_config.traversal_seconds
        priority_window = ReservationWindow(
            vehicle_id=priority.vehicle_id,
            movement_id=priority.movement_id,
            entry_time=priority_arrival,
            exit_time=priority_arrival + traversal,
            natural_entry_time=priority_arrival,
            lane_id=priority.lane_id,
            predicted_entry_speed_mps=priority_speed,
        )
        yielding_window = ReservationWindow(
            vehicle_id=yielding.vehicle_id,
            movement_id=yielding.movement_id,
            entry_time=yielding_arrival,
            exit_time=yielding_arrival + traversal,
            natural_entry_time=yielding_arrival,
            lane_id=yielding.lane_id,
            predicted_entry_speed_mps=yielding_speed,
        )
        intervals = self.reservation_manager.pair_conflict_intervals(
            yielding_window, priority_window
        )
        if not intervals:
            return True
        minimum_pet = self.joint_config.minimum_statutory_clearance_pet_seconds
        return all(
            priority_interval[0] + 1.0e-9 >= yielding_interval[1] + minimum_pet
            for yielding_interval, priority_interval in intervals
        )

    def _joint_icv_statutory_precedence_rank(
        self,
        *,
        priority: ICVRequest,
        yielding: ICVRequest,
        priority_is_emergency: bool,
        yielding_is_emergency: bool,
    ) -> int:
        if priority_is_emergency != yielding_is_emergency:
            return 4 if priority_is_emergency else 0
        state_by_vehicle = getattr(self, "state_by_vehicle", {})
        priority_state = state_by_vehicle.get(priority.vehicle_id, priority)
        yielding_state = state_by_vehicle.get(yielding.vehicle_id, yielding)
        if self._joint_static_approaching_hdv_yield_pair(
            ego=priority_state,
            hdv=yielding_state,
        ):
            return 3
        if self._joint_opposing_left_turn_hdv_yields_to_straight_icv(
            ego=priority_state,
            hdv=yielding_state,
        ):
            return 2
        if self._joint_right_side_hdv_yields_to_icv(
            ego=priority_state,
            hdv=yielding_state,
        ):
            return 1
        return 0

    def _record_joint_icv_statutory_precedence(
        self,
        pairs: AbstractSet[tuple[str, str]],
    ) -> None:
        self.joint_icv_statutory_precedence_steps += len(pairs)
        self.joint_icv_statutory_precedence_pairs.update(pairs)

    def _joint_right_side_hdv_yields_to_icv(
        self,
        *,
        ego: Any,
        hdv: Any,
    ) -> bool:
        """Apply right-before-left on two concrete minor-link trajectories."""

        if not hasattr(self, "movement_map") or not hasattr(self, "conflict_matrix"):
            return False
        if (
            self._joint_connection_priority_state(ego) != "m"
            or self._joint_connection_priority_state(hdv) != "m"
        ):
            return False
        ego_movement = self._joint_movement(str(getattr(ego, "movement_id", "")))
        hdv_movement = self._joint_movement(str(getattr(hdv, "movement_id", "")))
        if ego_movement is None or hdv_movement is None:
            return False
        hdv_approach = str(hdv_movement.get("approach", ""))
        right_side_approach = {"N": "W", "W": "S", "S": "E", "E": "N"}
        if str(ego_movement.get("approach", "")) != right_side_approach.get(
            hdv_approach
        ):
            return False
        try:
            ego_lane = _target_stop_line(ego, self.movement_map)[1]
            hdv_lane = _target_stop_line(hdv, self.movement_map)[1]
        except (KeyError, StopIteration, TypeError, ValueError):
            return False
        rows = self.conflict_matrix.get("matrix", self.conflict_matrix)
        relation = rows.get(str(ego.movement_id), {}).get(str(hdv.movement_id), {})
        evidence = relation.get("geometry_evidence", {})
        points = tuple(evidence.get("crossing_points", ())) + tuple(
            evidence.get("merge_points", ())
        )
        return bool(
            relation.get("conflict", False)
            and any(
                (
                    not point.get("incoming_lanes_a")
                    or ego_lane
                    in {str(value) for value in point.get("incoming_lanes_a", ())}
                )
                and (
                    not point.get("incoming_lanes_b")
                    or hdv_lane
                    in {str(value) for value in point.get("incoming_lanes_b", ())}
                )
                for point in points
            )
        )

    def _joint_equal_priority_arrival_order_allows_icv(
        self,
        *,
        ego: Any,
        hdv: Any,
    ) -> bool:
        """Preserve first-arrival order between two minor unsignalized links.

        SUMO's live response flags depend on the vehicles' current speeds. Once
        roadside control slows an ICV for an older conflict, using that flag as
        immutable legal priority lets every newly arriving HDV move ahead of
        it. The frozen natural arrival estimate prevents that feedback loop.
        """

        ego_state = self._joint_connection_priority_state(ego)
        hdv_state = self._joint_connection_priority_state(hdv)
        if ego_state != "m" or hdv_state != "m":
            return False
        arrivals = getattr(self, "joint_natural_stopline_arrival_at", {})
        ego_arrival = arrivals.get(ego.vehicle_id)
        hdv_arrival = arrivals.get(hdv.vehicle_id)
        if (
            ego_arrival is None
            or hdv_arrival is None
            or not math.isfinite(float(ego_arrival))
            or not math.isfinite(float(hdv_arrival))
        ):
            return False
        coordination = self.rule_config.get("coordination", {})
        minimum_lead = float(
            coordination.get(
                "joint_equal_priority_arrival_minimum_lead_seconds",
                2.0 * self.joint_config.control_interval_seconds,
            )
        )
        if not math.isfinite(minimum_lead) or minimum_lead < 0.0:
            raise ValueError(
                "Equal-priority arrival minimum lead must be non-negative."
            )
        lead = float(hdv_arrival) - float(ego_arrival)
        if lead + 1.0e-9 < minimum_lead:
            return False

        movement_priority = getattr(
            getattr(self, "hdv_rule_config", None),
            "movement_priority",
            {"L": 1, "R": 2, "S": 3},
        )
        ego_turn = str(getattr(ego, "turn", ego.movement_id.rsplit("_", 1)[-1]))
        hdv_turn = str(getattr(hdv, "turn", hdv.movement_id.rsplit("_", 1)[-1]))
        priority_gap = float(
            getattr(getattr(self, "hdv_rule_config", None), "minimum_time_gap", 2.5)
        )
        if not math.isfinite(priority_gap) or priority_gap < 0.0:
            raise ValueError("HDV priority time gap must be non-negative.")
        if (
            int(movement_priority.get(hdv_turn, 0))
            > int(movement_priority.get(ego_turn, 0))
            and lead < priority_gap - 1.0e-9
        ):
            # A nearly simultaneous straight/right movement retains statutory
            # precedence over a turning ICV even when its ETA is slightly later.
            return False
        return True

    def _joint_connection_priority_state(self, state: Any) -> str | None:
        if not hasattr(self, "movement_map"):
            return None
        movement = self._joint_movement(state.movement_id)
        if movement is None:
            return None
        try:
            incoming_lane = _target_stop_line(state, self.movement_map)[1]
        except (KeyError, StopIteration, TypeError, ValueError):
            return None
        matches = [
            str(item.get("state", ""))
            for item in movement.get("connection_lanes", ())
            if str(item.get("from_lane", "")) == incoming_lane
        ]
        return matches[0] if len(matches) == 1 else None

    def _joint_static_approaching_hdv_yield_pair(
        self,
        *,
        ego: Any,
        hdv: Any,
    ) -> bool:
        """Resolve a missing SUMO foe row from concrete network link priority."""

        ego_movement = self._joint_movement(ego.movement_id)
        hdv_movement = self._joint_movement(hdv.movement_id)
        if ego_movement is None or hdv_movement is None:
            return False
        try:
            ego_lane = _target_stop_line(ego, self.movement_map)[1]
            hdv_lane = _target_stop_line(hdv, self.movement_map)[1]
        except (KeyError, StopIteration, TypeError, ValueError):
            return False
        ego_connections = [
            item
            for item in ego_movement.get("connection_lanes", ())
            if str(item.get("from_lane", "")) == ego_lane
        ]
        hdv_connections = [
            item
            for item in hdv_movement.get("connection_lanes", ())
            if str(item.get("from_lane", "")) == hdv_lane
        ]
        if len(ego_connections) != 1 or len(hdv_connections) != 1:
            return False
        if (
            str(ego_connections[0].get("state", "")) != "M"
            or str(hdv_connections[0].get("state", "")) != "m"
        ):
            return False
        rows = self.conflict_matrix.get("matrix", self.conflict_matrix)
        evidence = (
            rows.get(ego.movement_id, {})
            .get(hdv.movement_id, {})
            .get("geometry_evidence", {})
        )
        points = tuple(evidence.get("crossing_points", ())) + tuple(
            evidence.get("merge_points", ())
        )
        return any(
            (
                not point.get("incoming_lanes_a")
                or ego_lane
                in {str(value) for value in point.get("incoming_lanes_a", ())}
            )
            and (
                not point.get("incoming_lanes_b")
                or hdv_lane
                in {str(value) for value in point.get("incoming_lanes_b", ())}
            )
            for point in points
        )

    def _refresh_internal_hdv_yield_batches(
        self,
        requests: list[ICVRequest],
        *,
        libsumo: Any | None,
    ) -> None:
        activation_speed = float(
            self.rule_config.get("integration", {}).get(
                "joint_internal_hdv_yield_speed_threshold_mps", 0.5
            )
        )
        maximum_acceleration = float(
            self.rule_config.get("integration", {}).get(
                "joint_internal_hdv_yield_maximum_acceleration_mps2", 0.1
            )
        )
        maximum_distance = float(
            self.rule_config.get("coordination", {}).get(
                "joint_internal_hdv_yield_batch_distance_m", 12.0
            )
        )
        maximum_size = int(
            self.rule_config.get("coordination", {}).get(
                "joint_internal_hdv_yield_batch_size", 3
            )
        )
        if maximum_distance < 0.0 or maximum_size < 1 or maximum_acceleration < 0.0:
            raise ValueError("Internal HDV yield batch bounds are invalid")

        for vehicle_id, (lane_id, _) in tuple(
            self.joint_internal_hdv_yield_batches.items()
        ):
            state = self.state_by_vehicle.get(vehicle_id)
            if (
                state is None
                or not state.inside_target_junction
                or state.lane_id != lane_id
            ):
                self.joint_internal_hdv_yield_batches.pop(vehicle_id, None)

        for hdv in self.state_by_vehicle.values():
            if (
                hdv.vehicle_type != "HDV"
                or not hdv.inside_target_junction
                or float(hdv.speed) > activation_speed
                or float(hdv.acceleration) > maximum_acceleration
                or hdv.vehicle_id in self.native_hdv_service_activated_vehicle_ids
                or hdv.vehicle_id in self.joint_internal_hdv_yield_batches
            ):
                continue
            candidates = sorted(
                (
                    request
                    for request in requests
                    if request.distance_to_stop_line <= maximum_distance + 1.0e-9
                    and request.downstream_available
                    and (ego := self.state_by_vehicle.get(request.vehicle_id))
                    is not None
                    and self._joint_static_internal_hdv_yield_pair(
                        ego=ego,
                        hdv=hdv,
                        libsumo=libsumo,
                    )
                ),
                key=lambda item: (
                    item.distance_to_stop_line,
                    item.request_time,
                    item.vehicle_id,
                ),
            )[:maximum_size]
            vehicle_ids = frozenset(item.vehicle_id for item in candidates)
            # Store an empty batch too: vehicles arriving after the HDV stopped
            # must not continuously extend its yielding obligation.
            self.joint_internal_hdv_yield_batches[hdv.vehicle_id] = (
                hdv.lane_id,
                vehicle_ids,
            )
            if vehicle_ids:
                self.joint_internal_hdv_yield_batch_count += 1
        self.joint_internal_hdv_yield_vehicle_steps += sum(
            len(vehicle_ids)
            for _, vehicle_ids in self.joint_internal_hdv_yield_batches.values()
        )

    def _inside_hdv_is_yielding_before_pair_conflict(
        self,
        *,
        ego: Any,
        other: Any,
        libsumo: Any | None,
    ) -> bool:
        return self._joint_internal_hdv_yields_to_icv(
            ego=ego,
            hdv=other,
            libsumo=libsumo,
        )

    def _planned_inside_icv_pair_release_allowed(
        self,
        *,
        ego: Any,
        other: Any,
        simulation_time: float,
    ) -> bool:
        """Prove a fresh entry is covered by the current joint pair schedule."""

        plan = self.current_joint_plan
        if (
            plan is None
            or not plan.all_hard_constraints_satisfied
            or abs(float(plan.simulation_time) - simulation_time)
            > self.joint_config.control_interval_seconds + 1.0e-9
        ):
            return False
        passage = plan.passage_for(ego.vehicle_id)
        if (
            passage is None
            or passage.target_stopline_time
            > simulation_time + self.joint_config.control_interval_seconds + 1.0e-9
        ):
            return False
        pair_rows = tuple(
            row
            for row in plan.conflict_schedule
            if {row.first_vehicle_id, row.second_vehicle_id}
            == {ego.vehicle_id, other.vehicle_id}
        )
        return bool(
            pair_rows
            and min(row.pet_seconds for row in pair_rows) + 1.0e-9
            >= self.reservation_manager.config.minimum_pet
        )

    def _joint_internal_hdv_yields_to_icv(
        self,
        *,
        ego: Any,
        hdv: Any,
        libsumo: Any | None,
    ) -> bool:
        """Prove that a stopped minor-link HDV is waiting before this pair's point."""

        if (
            libsumo is None
            or ego.vehicle_type != "ICV"
            or hdv.vehicle_type != "HDV"
            or not hdv.inside_target_junction
            or hdv.vehicle_id in self.native_hdv_service_activated_vehicle_ids
            or hdv.vehicle_id in self.emergency_vehicle_ids
            or float(hdv.speed)
            > float(
                self.rule_config.get("integration", {}).get(
                    "joint_internal_hdv_yield_speed_threshold_mps", 0.5
                )
            )
            or float(hdv.acceleration)
            > float(
                self.rule_config.get("integration", {}).get(
                    "joint_internal_hdv_yield_maximum_acceleration_mps2", 0.1
                )
            )
            or not self._downstream_available(ego)
        ):
            return False
        batch = self.joint_internal_hdv_yield_batches.get(hdv.vehicle_id)
        if batch is None or ego.vehicle_id not in batch[1]:
            return False
        return self._joint_static_internal_hdv_yield_pair(
            ego=ego,
            hdv=hdv,
            libsumo=libsumo,
        )

    def _joint_static_internal_hdv_yield_pair(
        self,
        *,
        ego: Any,
        hdv: Any,
        libsumo: Any | None,
    ) -> bool:
        if libsumo is None:
            return False
        ego_movement = self._joint_movement(ego.movement_id)
        hdv_movement = self._joint_movement(hdv.movement_id)
        if ego_movement is None or hdv_movement is None:
            return False
        ego_states = {
            str(item.get("state", ""))
            for item in ego_movement.get("connection_lanes", ())
        }
        hdv_connections = [
            item
            for item in hdv_movement.get("connection_lanes", ())
            if hdv.lane_id in {str(value) for value in item.get("internal_lanes", ())}
        ]
        if ego_states != {"M"} or len(hdv_connections) != 1:
            return False
        if str(hdv_connections[0].get("state", "")) != "m":
            return False

        rows = self.conflict_matrix.get("matrix", self.conflict_matrix)
        evidence = (
            rows.get(ego.movement_id, {})
            .get(hdv.movement_id, {})
            .get("geometry_evidence", {})
        )
        points = tuple(evidence.get("crossing_points", ())) + tuple(
            evidence.get("merge_points", ())
        )
        if not points:
            return False
        ego_target_lanes = {
            str(item.get("from_lane", ""))
            for item in ego_movement.get("connection_lanes", ())
            if item.get("from_lane")
        }
        if ego.lane_id in ego_target_lanes:
            ego_target_lanes = {ego.lane_id}
        applicable = [
            point
            for point in points
            if (
                not point.get("incoming_lanes_a")
                or ego_target_lanes
                & {str(value) for value in point.get("incoming_lanes_a", ())}
            )
        ]
        if not applicable:
            return False
        minimum_clearance = float(
            self.rule_config.get("safety", {}).get(
                "conflict_point_clearance_buffer_m", 1.0
            )
        )
        try:
            remaining_distances = [
                self._joint_remaining_hdv_distance_to_conflict_point(
                    hdv=hdv,
                    movement=hdv_movement,
                    point=point,
                    libsumo=libsumo,
                )
                for point in applicable
            ]
        except (AttributeError, KeyError, TypeError, ValueError):
            return False
        return bool(
            remaining_distances
            and all(value >= minimum_clearance for value in remaining_distances)
        )

    def _joint_remaining_hdv_distance_to_conflict_point(
        self,
        *,
        hdv: Any,
        movement: dict[str, Any],
        point: dict[str, Any],
        libsumo: Any,
    ) -> float:
        movement_lanes = {str(value) for value in movement.get("internal_lanes", ())}
        point_lanes = [
            str(value)
            for value in (point.get("lane_a"), point.get("lane_b"))
            if str(value) in movement_lanes
        ]
        if len(point_lanes) != 1:
            raise ValueError("Pair conflict point does not resolve to one HDV lane")
        point_lane = point_lanes[0]
        paths = [
            tuple(str(value) for value in item.get("internal_lanes", ()))
            for item in movement.get("connection_lanes", ())
            if hdv.lane_id in item.get("internal_lanes", ())
            and point_lane in item.get("internal_lanes", ())
        ]
        if len(paths) != 1:
            raise ValueError("HDV internal path is ambiguous")
        path = paths[0]
        current_progress = sum(
            self._sumo_lane_length(libsumo, lane_id)
            for lane_id in path[: path.index(hdv.lane_id)]
        ) + float(hdv.lane_position)
        point_progress = sum(
            self._sumo_lane_length(libsumo, lane_id)
            for lane_id in path[: path.index(point_lane)]
        ) + self._joint_point_progress_on_lane(
            libsumo,
            point_lane,
            (float(point["x"]), float(point["y"])),
        )
        return point_progress - current_progress

    def _joint_point_progress_on_lane(
        self,
        libsumo: Any,
        lane_id: str,
        point: tuple[float, float],
    ) -> float:
        shape = self._sumo_lane_shape(libsumo, lane_id)
        best_distance = math.inf
        best_progress = 0.0
        traversed = 0.0
        for (x1, y1), (x2, y2) in zip(shape, shape[1:], strict=False):
            dx, dy = x2 - x1, y2 - y1
            length_squared = dx * dx + dy * dy
            length = math.sqrt(length_squared)
            if length_squared <= 1.0e-12:
                continue
            fraction = max(
                0.0,
                min(
                    1.0,
                    ((point[0] - x1) * dx + (point[1] - y1) * dy) / length_squared,
                ),
            )
            px, py = x1 + fraction * dx, y1 + fraction * dy
            distance = (point[0] - px) ** 2 + (point[1] - py) ** 2
            if distance < best_distance:
                best_distance = distance
                best_progress = traversed + fraction * length
            traversed += length
        if not math.isfinite(best_distance):
            raise ValueError("Conflict lane has no usable geometry")
        return best_progress

    def _joint_movement(self, movement_id: str) -> dict[str, Any] | None:
        return next(
            (
                item
                for item in self.movement_map.get("movements", ())
                if item.get("movement") == movement_id
            ),
            None,
        )

    def _joint_hdv_cannot_comfortably_yield(
        self,
        state: Any,
        *,
        native_response_already_active: bool = False,
    ) -> bool:
        """Identify approaching HDVs that may not safely stop before the line.

        Every moving HDV is represented in the rolling joint schedule. This
        predicate additionally keeps a stopped/near-stopped HDV hard when its
        current dynamics or statutory priority make releasing it unsafe.
        """

        distance = max(0.0, float(self._distance_to_stop_line_for_joint(state)))
        speed = max(0.0, float(state.speed))
        stopped_speed = float(
            self.rule_config.get("metrics", {}).get("stopped_speed_threshold", 0.1)
        )
        if speed <= stopped_speed + 1.0e-9:
            # A vehicle already stationary before the line has completed the
            # yield manoeuvre. The buffer term below is relevant to a moving
            # HDV's ability to stop, not evidence that a stopped HDV cannot wait.
            return False
        integration = self.rule_config.get("integration", {})
        reaction = (
            0.0
            if native_response_already_active
            else float(integration.get("hdv_reaction_time_seconds", 1.0))
        )
        deceleration = max(
            0.1,
            float(
                integration.get(
                    "joint_hdv_yield_comfortable_deceleration_mps2",
                    min(
                        3.0,
                        float(integration.get("hdv_comfortable_deceleration", 4.2)),
                    ),
                )
            ),
        )
        buffer = float(integration.get("hdv_physical_yield_buffer_m", 2.0))
        required = reaction * speed + speed * speed / (2.0 * deceleration) + buffer
        return distance <= required + 1.0e-9

    def _joint_invariant_native_yield_execution_allows(self, state: Any) -> bool:
        """Validate execution of a topology-proved native HDV yield.

        A native SUMO response can become physically committed only after the
        HDV has crossed the conservative comfortable-stopping boundary.  At
        that point, rejecting the already validated ICV-first order makes both
        vehicles wait for one another.  Preserve the order only when the HDV
        can still stop comfortably or its measured acceleration proves that
        SUMO's native yield response is already active.  Callers remain
        responsible for the exact-pair, statutory-priority, TTC, and downstream
        hard checks.
        """

        if not self._joint_hdv_cannot_comfortably_yield(
            state,
            native_response_already_active=True,
        ):
            return True
        response_threshold = float(
            getattr(self, "rule_config", {})
            .get("integration", {})
            .get("joint_approaching_hdv_yield_response_deceleration_mps2", -0.5)
        )
        acceleration = float(getattr(state, "acceleration", 0.0))
        if (
            not math.isfinite(response_threshold)
            or response_threshold > 0.0
            or not math.isfinite(acceleration)
        ):
            if not math.isfinite(response_threshold) or response_threshold > 0.0:
                raise ValueError("HDV native-yield response threshold is invalid.")
            return False
        return acceleration <= response_threshold + 1.0e-9

    def _approaching_hdv_is_yielding_before_pair_conflict(
        self,
        *,
        ego: Any,
        other: Any,
        libsumo: Any | None,
    ) -> bool:
        """Release one live pair after its native HDV has stopped to yield."""

        del libsumo
        stopped_speed = float(
            self.rule_config.get("metrics", {}).get("stopped_speed_threshold", 0.1)
        )
        maximum_acceleration = float(
            self.rule_config.get("integration", {}).get(
                "joint_approaching_hdv_yield_maximum_acceleration_mps2",
                0.1,
            )
        )
        established_yield = bool(
            (other.vehicle_id, ego.vehicle_id) in self.joint_approaching_hdv_yield_pairs
            and not other.inside_target_junction
            and float(other.speed) <= stopped_speed + 1.0e-9
            and float(other.acceleration) <= maximum_acceleration + 1.0e-9
        )
        if not established_yield:
            return False

        # A stopped HDV can restart as soon as SUMO's native arbitration
        # changes. Treating the instantaneous stop as a permanent yield made
        # it disappear from both the hard projection and the live TTC/PET
        # gate. Release this pair only when the ICV clears before a worst-case
        # HDV restart with the scheduler's mixed-traffic PET headroom.
        try:
            ego_occupancy = _predicted_conflict_occupancy(ego, self.rule_config)
            hdv_restart_occupancy = _predicted_conflict_occupancy(
                other, self.rule_config
            )
        except (AttributeError, KeyError, TypeError, ValueError):
            restart_gap_safe = False
        else:
            coordination = self.rule_config.get("coordination", {})
            required_pet = max(
                float(coordination.get("minimum_pet", 0.0)),
                float(
                    coordination.get(
                        "safe_gap_minimum_hdv_pet_seconds",
                        coordination.get("safe_gap_minimum_pet_seconds", 0.0),
                    )
                ),
            )
            if not math.isfinite(required_pet) or required_pet < 0.0:
                raise ValueError("Stopped-HDV restart PET must be non-negative.")
            restart_gap_safe = bool(
                ego_occupancy.exit_time + required_pet
                <= hdv_restart_occupancy.entry_time + 1.0e-9
            )
        if not restart_gap_safe:
            pair = (other.vehicle_id, ego.vehicle_id)
            self.joint_approaching_hdv_restart_gap_rejection_count += 1
            self.joint_approaching_hdv_restart_gap_rejected_pairs.add(pair)
        return restart_gap_safe

    def _distance_to_stop_line_for_joint(self, state: Any) -> float:
        measured = getattr(state, "distance_to_stop_line", None)
        if measured is not None:
            return float(measured)
        # A missing distance on an internal lane is already handled as an
        # inside hard occupancy before this helper is called.
        return float("inf")

    def _joint_continuously_coordinated_vehicle_count(
        self,
        plan: JointCoordinationPlan,
    ) -> int:
        """Count vehicles executing a continuous schedule in this joint plan."""

        stopped_speed = float(
            self.rule_config.get("metrics", {}).get("stopped_speed_threshold", 0.1)
        )
        completed_stop_ids = getattr(
            self,
            "joint_required_stop_completed_vehicle_ids",
            set(),
        )
        staged_commitment_ids = getattr(
            self,
            "joint_staged_restart_commitment_vehicle_ids",
            set(),
        ) & getattr(self, "crossing_commitment_vehicle_ids", set())
        count = 0
        for passage in plan.passages:
            if not passage.requires_stop:
                count += 1
                continue
            state = self.state_by_vehicle.get(passage.vehicle_id)
            if (
                state is not None
                and not state.inside_target_junction
                and float(state.speed) > stopped_speed + 1.0e-9
                and (
                    passage.vehicle_id in completed_stop_ids
                    or passage.vehicle_id in staged_commitment_ids
                )
            ):
                # The legal staging stop has already happened. This vehicle is
                # now moving under an executable timeline; counting it as
                # another static stop would understate continuous coordination.
                count += 1
        return count

    def collect_metrics(self) -> dict[str, Any]:
        metrics = super().collect_metrics()
        planned = max(self.joint_planned_vehicle_steps, 1)
        policy_audit = getattr(self.joint_intent_provider, "audit", None)
        risk_audit = getattr(self.joint_risk_backend, "audit", None)
        metrics.update(
            {
                "controller_architecture": "joint_multi_icv_spatiotemporal_v1",
                "joint_action_schema": JOINT_COORDINATION_SCHEMA,
                "joint_observation_schema": JOINT_OBSERVATION_SCHEMA,
                "joint_plan_count": self.joint_plan_count,
                "joint_policy_source_counts": dict(self.joint_policy_source_counts),
                "joint_planned_vehicle_steps": self.joint_planned_vehicle_steps,
                "joint_no_stop_vehicle_steps": self.joint_no_stop_vehicle_steps,
                "joint_continuous_coordination_vehicle_steps": (
                    self.joint_continuous_coordination_vehicle_steps
                ),
                "joint_post_stop_continuous_vehicle_steps": (
                    self.joint_continuous_coordination_vehicle_steps
                    - self.joint_no_stop_vehicle_steps
                ),
                "joint_required_stop_vehicle_steps": (
                    self.joint_required_stop_vehicle_steps
                ),
                "joint_no_stop_plan_rate": (self.joint_no_stop_vehicle_steps / planned),
                "joint_continuous_coordination_rate": (
                    self.joint_continuous_coordination_vehicle_steps / planned
                ),
                "joint_required_stop_plan_rate": (
                    self.joint_required_stop_vehicle_steps / planned
                ),
                "joint_conflict_profile_planned_vehicle_steps": (
                    self.joint_conflict_profile_planned_vehicle_steps
                ),
                "joint_conflict_profile_planned_vehicle_ids": sorted(
                    self.joint_conflict_profile_planned_vehicle_ids
                ),
                "joint_conflict_profile_execution_steps": (
                    self.joint_conflict_profile_execution_steps
                ),
                "joint_conflict_profile_execution_vehicle_ids": sorted(
                    self.joint_conflict_profile_execution_vehicle_ids
                ),
                "joint_conflict_profile_live_contract_steps": (
                    self.joint_conflict_profile_live_contract_steps
                ),
                "joint_conflict_profile_live_contract_vehicle_ids": sorted(
                    self.joint_conflict_profile_live_contract_vehicle_ids
                ),
                "joint_natural_clearance_live_contract_steps": (
                    self.joint_natural_clearance_live_contract_steps
                ),
                "joint_natural_clearance_live_contract_vehicle_ids": sorted(
                    self.joint_natural_clearance_live_contract_vehicle_ids
                ),
                "joint_natural_clearance_commitment_pairs": [
                    list(pair)
                    for pair in sorted(self.joint_natural_clearance_commitment_pairs)
                ],
                "joint_live_occupancy_contract_rejection_count": (
                    self.joint_live_occupancy_contract_rejection_count
                ),
                "joint_live_occupancy_contract_rejected_vehicle_ids": sorted(
                    self.joint_live_occupancy_contract_rejected_vehicle_ids
                ),
                "joint_live_occupancy_contract_rejected_pairs": [
                    list(pair)
                    for pair in sorted(
                        self.joint_live_occupancy_contract_rejected_pairs
                    )
                ],
                "joint_live_occupancy_contract_rejection_samples": (
                    self.joint_live_occupancy_contract_rejection_samples
                ),
                "joint_live_priority_override_suppression_steps": (
                    self.joint_live_priority_override_suppression_steps
                ),
                "joint_live_priority_override_suppression_vehicle_ids": sorted(
                    self.joint_live_priority_override_suppression_vehicle_ids
                ),
                "joint_conflict_profile_commitment_latched_count": (
                    self.joint_conflict_profile_commitment_latched_count
                ),
                "joint_conflict_profile_commitment_vehicle_ids": sorted(
                    self.joint_conflict_profile_commitment_vehicle_ids
                ),
                "joint_conflict_profile_dependency_rollback_count": (
                    self.joint_conflict_profile_dependency_rollback_count
                ),
                "joint_conflict_profile_dependency_rollback_vehicle_ids": sorted(
                    self.joint_conflict_profile_dependency_rollback_vehicle_ids
                ),
                "joint_conflict_profile_dependency_rollback_pairs": [
                    list(pair)
                    for pair in sorted(
                        self.joint_conflict_profile_dependency_rollback_pairs
                    )
                ],
                "joint_conflict_profile_priority_override_steps": (
                    self.joint_conflict_profile_priority_override_steps
                ),
                "joint_conflict_profile_priority_override_vehicle_ids": sorted(
                    self.joint_conflict_profile_priority_override_vehicle_ids
                ),
                "joint_conflict_profile_completed_vehicle_ids": sorted(
                    self.joint_conflict_profile_completed_vehicle_ids
                ),
                "joint_conflict_profile_active": {
                    vehicle_id: {
                        "speed_cap_mps": profile[0],
                        "control_distance_m": profile[1],
                        "predecessor_ids": list(profile[2]),
                        "progress_m": self.joint_conflict_profile_progress_m.get(
                            vehicle_id, 0.0
                        ),
                    }
                    for vehicle_id, profile in sorted(
                        self.joint_conflict_speed_profiles.items()
                    )
                },
                "joint_profile_hdv_fallback_suppression_steps": (
                    self.joint_profile_hdv_fallback_suppression_steps
                ),
                "joint_profile_hdv_fallback_suppression_vehicle_ids": sorted(
                    self.joint_profile_hdv_fallback_suppression_vehicle_ids
                ),
                "joint_profile_hdv_fallback_suppression_pairs": [
                    list(pair)
                    for pair in sorted(
                        self.joint_profile_hdv_fallback_suppression_pairs
                    )
                ],
                "joint_rejected_vehicle_steps": self.joint_rejected_vehicle_steps,
                "joint_mean_projection_delay_seconds": (
                    sum(self.joint_projection_delays)
                    / len(self.joint_projection_delays)
                    if self.joint_projection_delays
                    else 0.0
                ),
                "joint_maximum_projection_delay_seconds": max(
                    self.joint_projection_delays,
                    default=0.0,
                ),
                "joint_minimum_projected_pet_seconds": min(
                    self.joint_minimum_projected_pets,
                    default=None,
                ),
                "joint_replan_changed_vehicle_steps": (
                    self.joint_replan_changed_vehicle_steps
                ),
                "joint_grant_commitment_vehicle_steps": (
                    self.joint_grant_commitment_vehicle_steps
                ),
                "joint_grant_commitment_vehicle_ids": sorted(
                    self.joint_grant_commitment_vehicle_ids
                ),
                "joint_stopped_hdv_probabilistic_steps": (
                    self.joint_stopped_hdv_probabilistic_steps
                ),
                "joint_internal_hdv_yield_batch_count": (
                    self.joint_internal_hdv_yield_batch_count
                ),
                "joint_internal_hdv_yield_vehicle_steps": (
                    self.joint_internal_hdv_yield_vehicle_steps
                ),
                "joint_approaching_hdv_yield_pair_lock_count": (
                    self.joint_approaching_hdv_yield_pair_lock_count
                ),
                "joint_approaching_hdv_yield_pair_release_count": (
                    self.joint_approaching_hdv_yield_pair_release_count
                ),
                "joint_approaching_hdv_precedence_planning_steps": (
                    self.joint_approaching_hdv_precedence_planning_steps
                ),
                "joint_approaching_hdv_precedence_planning_pairs": [
                    list(pair)
                    for pair in sorted(
                        self.joint_approaching_hdv_precedence_planning_pairs
                    )
                ],
                "joint_equal_priority_arrival_precedence_steps": (
                    self.joint_equal_priority_arrival_precedence_steps
                ),
                "joint_equal_priority_arrival_precedence_pairs": [
                    list(pair)
                    for pair in sorted(
                        self.joint_equal_priority_arrival_precedence_pairs
                    )
                ],
                "joint_icv_statutory_precedence_steps": (
                    self.joint_icv_statutory_precedence_steps
                ),
                "joint_icv_statutory_precedence_pairs": [
                    list(pair)
                    for pair in sorted(self.joint_icv_statutory_precedence_pairs)
                ],
                "joint_icv_statutory_temporal_clearance_steps": (
                    self.joint_icv_statutory_temporal_clearance_steps
                ),
                "joint_icv_statutory_temporal_clearance_pairs": [
                    list(pair)
                    for pair in sorted(
                        self.joint_icv_statutory_temporal_clearance_pairs
                    )
                ],
                "joint_arrival_order_only_yield_pairs": [
                    list(pair)
                    for pair in sorted(self.joint_arrival_order_only_yield_pairs)
                ],
                "joint_arrival_order_preview_steps": (
                    self.joint_arrival_order_preview_steps
                ),
                "joint_arrival_order_preview_pairs": [
                    list(pair)
                    for pair in sorted(self.joint_arrival_order_preview_pairs)
                ],
                "joint_persistent_priority_claim_steps": (
                    self.joint_persistent_priority_claim_steps
                ),
                "joint_persistent_priority_claim_pairs": [
                    list(pair)
                    for pair in sorted(self.joint_persistent_priority_claim_pairs)
                ],
                "joint_failed_yield_preview_pairs": [
                    list(pair) for pair in sorted(self.joint_failed_yield_preview_pairs)
                ],
                "joint_failed_yield_preview_abort_count": (
                    self.joint_failed_yield_preview_abort_count
                ),
                "joint_failed_yield_preview_grace_hold_steps": (
                    self.joint_failed_yield_preview_grace_hold_steps
                ),
                "joint_failed_yield_preview_grace_hold_vehicle_ids": sorted(
                    self.joint_failed_yield_preview_grace_hold_vehicle_ids
                ),
                "joint_failed_yield_preview_abort_vehicle_ids": sorted(
                    self.joint_failed_yield_preview_abort_vehicle_ids
                ),
                "joint_failed_yield_service_priority_vehicle_ids": sorted(
                    self.joint_failed_yield_service_priority_vehicle_ids
                ),
                "joint_arrival_order_unconfirmed_block_steps": (
                    self.joint_arrival_order_unconfirmed_block_steps
                ),
                "joint_arrival_order_unconfirmed_block_pairs": [
                    list(pair)
                    for pair in sorted(self.joint_arrival_order_unconfirmed_block_pairs)
                ],
                "joint_conflict_window_pending_response_preview_steps": (
                    self.joint_conflict_window_pending_response_preview_steps
                ),
                "joint_conflict_window_pending_response_preview_pairs": [
                    list(pair)
                    for pair in sorted(
                        self.joint_conflict_window_pending_response_preview_pairs
                    )
                ],
                "joint_conflict_window_prevalidated_pairs": [
                    list(pair)
                    for pair in sorted(self.joint_conflict_window_prevalidated_pairs)
                ],
                "joint_conflict_window_prevalidated_steps": (
                    self.joint_conflict_window_prevalidated_steps
                ),
                "joint_conflict_window_prevalidated_pair_history": [
                    list(pair)
                    for pair in sorted(
                        self.joint_conflict_window_prevalidated_pair_history
                    )
                ],
                "joint_conflict_window_response_required_steps": (
                    self.joint_conflict_window_response_required_steps
                ),
                "joint_conflict_window_response_required_pair_history": [
                    list(pair)
                    for pair in sorted(
                        self.joint_conflict_window_response_required_pair_history
                    )
                ],
                "joint_invariant_native_precedence_steps": (
                    self.joint_invariant_native_precedence_steps
                ),
                "joint_invariant_native_precedence_pairs": [
                    list(pair)
                    for pair in sorted(self.joint_invariant_native_precedence_pairs)
                ],
                "joint_invariant_precedence_commitment_count": (
                    self.joint_invariant_precedence_commitment_count
                ),
                "joint_invariant_precedence_commitment_vehicle_ids": sorted(
                    self.joint_invariant_precedence_commitment_vehicle_ids
                ),
                "joint_invariant_precedence_commitment_pairs": [
                    list(pair)
                    for pair in sorted(self.joint_invariant_precedence_commitment_pairs)
                ],
                "joint_invariant_precedence_retime_suppression_steps": (
                    self.joint_invariant_precedence_retime_suppression_steps
                ),
                "joint_invariant_precedence_retime_suppression_vehicle_ids": sorted(
                    self.joint_invariant_precedence_retime_suppression_vehicle_ids
                ),
                "joint_invariant_precedence_retime_suppression_pairs": [
                    list(pair)
                    for pair in sorted(
                        self.joint_invariant_precedence_retime_suppression_pairs
                    )
                ],
                "joint_approaching_hdv_response_pair_count": (
                    self.joint_approaching_hdv_response_pair_count
                ),
                "joint_approaching_hdv_prepare_response_pair_count": (
                    self.joint_approaching_hdv_prepare_response_pair_count
                ),
                "joint_approaching_hdv_prepare_response_pairs": [
                    list(pair)
                    for pair in sorted(
                        self.joint_approaching_hdv_prepare_response_pairs
                    )
                ],
                "joint_arrival_precedence_response_required_pairs": [
                    list(pair)
                    for pair in sorted(
                        self.joint_arrival_precedence_response_required_pairs
                    )
                ],
                "joint_approaching_hdv_response_pairs": [
                    list(pair)
                    for pair in sorted(self.joint_approaching_hdv_response_pairs)
                ],
                "joint_arrival_precedence_rolling_hold_steps": (
                    self.joint_arrival_precedence_rolling_hold_steps
                ),
                "joint_arrival_precedence_rolling_hold_vehicle_ids": sorted(
                    self.joint_arrival_precedence_rolling_hold_vehicle_ids
                ),
                "joint_pending_response_fallback_tracking_steps": (
                    self.joint_pending_response_fallback_tracking_steps
                ),
                "joint_pending_response_fallback_tracking_vehicle_ids": sorted(
                    self.joint_pending_response_fallback_tracking_vehicle_ids
                ),
                "joint_pending_response_fallback_maximum_delay_seconds": (
                    self.joint_pending_response_fallback_maximum_delay_seconds
                ),
                "joint_pending_response_fallback_samples": list(
                    self.joint_pending_response_fallback_samples
                ),
                "joint_pending_response_native_yield_buffer_evaluation_count": (
                    self.joint_pending_response_native_yield_buffer_evaluation_count
                ),
                "joint_pending_response_native_yield_buffer_vehicle_ids": sorted(
                    self.joint_pending_response_native_yield_buffer_vehicle_ids
                ),
                "joint_pending_response_native_yield_buffer_maximum_seconds": (
                    self.joint_pending_response_native_yield_buffer_maximum_seconds
                ),
                "joint_approaching_hdv_restart_gap_rejection_count": (
                    self.joint_approaching_hdv_restart_gap_rejection_count
                ),
                "joint_approaching_hdv_restart_gap_rejected_pairs": [
                    list(pair)
                    for pair in sorted(
                        self.joint_approaching_hdv_restart_gap_rejected_pairs
                    )
                ],
                "joint_active_approaching_hdv_yield_pair_count": len(
                    self.joint_approaching_hdv_yield_pairs
                ),
                "joint_continuous_tracking_contract_steps": (
                    self.joint_continuous_tracking_contract_steps
                ),
                "joint_native_fallback_count": self.joint_native_fallback_count,
                "joint_native_fallback_vehicle_steps": (
                    self.joint_native_fallback_vehicle_steps
                ),
                "joint_native_fallback_recovery_count": (
                    self.joint_native_fallback_recovery_count
                ),
                "joint_native_fallback_recovery_vehicle_ids": sorted(
                    self.joint_native_fallback_recovery_vehicle_ids
                ),
                "joint_stoppable_unsafe_commitment_replan_count": (
                    self.joint_stoppable_unsafe_commitment_replan_count
                ),
                "joint_stoppable_unsafe_commitment_replan_vehicle_ids": sorted(
                    self.joint_stoppable_unsafe_commitment_replan_vehicle_ids
                ),
                "joint_emergency_icv_conflict_hold_count": (
                    self.joint_emergency_icv_conflict_hold_count
                ),
                "joint_emergency_icv_conflict_hold_vehicle_ids": sorted(
                    self.joint_emergency_icv_conflict_hold_vehicle_ids
                ),
                "joint_emergency_icv_conflict_hold_pairs": [
                    list(pair)
                    for pair in sorted(self.joint_emergency_icv_conflict_hold_pairs)
                ],
                "joint_committed_safety_retime_count": (
                    self.joint_committed_safety_retime_count
                ),
                "joint_committed_safety_retime_seconds": (
                    self.joint_committed_safety_retime_seconds
                ),
                "joint_committed_safety_retime_vehicle_ids": sorted(
                    self.joint_committed_safety_retime_vehicle_ids
                ),
                "joint_recoverable_locked_revalidation_steps": (
                    self.joint_recoverable_locked_revalidation_steps
                ),
                "joint_recoverable_locked_revalidation_vehicle_ids": sorted(
                    self.joint_recoverable_locked_revalidation_vehicle_ids
                ),
                "joint_immediate_commitment_count": (
                    self.joint_immediate_commitment_count
                ),
                "joint_immediate_commitment_vehicle_ids": sorted(
                    self.joint_immediate_commitment_vehicle_ids
                ),
                "joint_atomic_immediate_execution_steps": (
                    self.joint_atomic_immediate_execution_steps
                ),
                "joint_atomic_immediate_execution_vehicle_ids": sorted(
                    self.joint_atomic_immediate_execution_vehicle_ids
                ),
                "joint_atomic_startup_soft_replan_suppression_steps": (
                    self.joint_atomic_startup_soft_replan_suppression_steps
                ),
                "joint_atomic_startup_soft_replan_suppression_vehicle_ids": sorted(
                    self.joint_atomic_startup_soft_replan_suppression_vehicle_ids
                ),
                "joint_atomic_startup_hard_rollback_count": (
                    self.joint_atomic_startup_hard_rollback_count
                ),
                "joint_atomic_startup_hard_rollback_vehicle_ids": sorted(
                    self.joint_atomic_startup_hard_rollback_vehicle_ids
                ),
                "joint_clearing_hdv_immediate_commitment_count": (
                    self.joint_clearing_hdv_immediate_commitment_count
                ),
                "joint_clearing_hdv_immediate_commitment_pairs": [
                    list(pair)
                    for pair in sorted(
                        self.joint_clearing_hdv_immediate_commitment_pairs
                    )
                ],
                "joint_rolling_gap_commitment_count": (
                    self.joint_rolling_gap_commitment_count
                ),
                "joint_rolling_gap_commitment_vehicle_ids": sorted(
                    self.joint_rolling_gap_commitment_vehicle_ids
                ),
                "joint_tracking_commitment_latched_count": (
                    self.joint_tracking_commitment_latched_count
                ),
                "joint_tracking_commitment_vehicle_ids": sorted(
                    self.joint_tracking_commitment_vehicle_ids
                ),
                "joint_tracking_commitment_safety_rejection_count": (
                    self.joint_tracking_commitment_safety_rejection_count
                ),
                "joint_tracking_commitment_safety_rejected_vehicle_ids": sorted(
                    self.joint_tracking_commitment_safety_rejected_vehicle_ids
                ),
                "joint_conditional_nonblocking_pet_rejection_count": (
                    self.joint_conditional_nonblocking_pet_rejection_count
                ),
                "joint_conditional_nonblocking_pet_rejected_vehicle_ids": sorted(
                    self.joint_conditional_nonblocking_pet_rejected_vehicle_ids
                ),
                "joint_conditional_nonblocking_pet_rejected_pairs": [
                    list(pair)
                    for pair in sorted(
                        self.joint_conditional_nonblocking_pet_rejected_pairs
                    )
                ],
                "joint_conditional_nonblocking_pet_rejection_samples": (
                    self.joint_conditional_nonblocking_pet_rejection_samples
                ),
                "joint_tracking_native_hdv_arbitration_count": (
                    self.joint_tracking_native_hdv_arbitration_count
                ),
                "joint_tracking_native_hdv_arbitration_vehicle_ids": sorted(
                    self.joint_tracking_native_hdv_arbitration_vehicle_ids
                ),
                "joint_hard_stop_native_fallback_suppression_steps": (
                    self.joint_hard_stop_native_fallback_suppression_steps
                ),
                "joint_hard_stop_native_fallback_suppression_vehicle_ids": sorted(
                    self.joint_hard_stop_native_fallback_suppression_vehicle_ids
                ),
                "joint_nonblocking_hdv_fallback_suppression_steps": (
                    self.joint_nonblocking_hdv_fallback_suppression_steps
                ),
                "joint_nonblocking_hdv_fallback_suppression_vehicle_ids": sorted(
                    self.joint_nonblocking_hdv_fallback_suppression_vehicle_ids
                ),
                "joint_nonblocking_hdv_fallback_suppression_pairs": [
                    list(pair)
                    for pair in sorted(
                        self.joint_nonblocking_hdv_fallback_suppression_pairs
                    )
                ],
                "joint_staged_restart_commitment_latched_count": (
                    self.joint_staged_restart_commitment_latched_count
                ),
                "joint_staged_restart_commitment_vehicle_ids": sorted(
                    self.joint_staged_restart_commitment_vehicle_ids
                ),
                "joint_commitment_preview_vehicle_steps": (
                    self.joint_commitment_preview_vehicle_steps
                ),
                "joint_commitment_preview_vehicle_ids": sorted(
                    self.joint_commitment_preview_ever_vehicle_ids
                ),
                "joint_commitment_preview_hdv_vehicle_steps": (
                    self.joint_commitment_preview_hdv_vehicle_steps
                ),
                "joint_commitment_preview_hdv_vehicle_ids": sorted(
                    self.joint_commitment_preview_hdv_vehicle_ids
                ),
                "joint_service_order_barrier_steps": (
                    self.joint_service_order_barrier_steps
                ),
                "joint_service_order_barrier_vehicle_ids": sorted(
                    self.joint_service_order_barrier_vehicle_ids
                ),
                "joint_service_order_inversion_count": (
                    self.joint_service_order_inversion_count
                ),
                "joint_service_debt_pair_steps": self.joint_service_debt_pair_steps,
                "joint_service_debt_pairs": [
                    list(pair) for pair in sorted(self.joint_service_debt_pairs)
                ],
                "joint_service_debt_rollback_hold_steps": (
                    self.joint_service_debt_rollback_hold_steps
                ),
                "joint_service_debt_rollback_hold_vehicle_ids": sorted(
                    self.joint_service_debt_rollback_hold_vehicle_ids
                ),
                "joint_service_debt_commitment_block_steps": (
                    self.joint_service_debt_commitment_block_steps
                ),
                "joint_service_debt_commitment_block_vehicle_ids": sorted(
                    self.joint_service_debt_commitment_block_vehicle_ids
                ),
                "joint_projection_hold_vehicle_steps": (
                    self.joint_projection_hold_vehicle_steps
                ),
                "joint_projection_hold_vehicle_ids": sorted(
                    self.joint_projection_hold_vehicle_ids
                ),
                "joint_projection_native_approach_vehicle_steps": (
                    self.joint_projection_native_approach_vehicle_steps
                ),
                "joint_projection_native_approach_vehicle_ids": sorted(
                    self.joint_projection_native_approach_vehicle_ids
                ),
                "joint_live_risk_tracking_hold_steps": (
                    self.joint_live_risk_tracking_hold_steps
                ),
                "joint_live_risk_tracking_hold_vehicle_ids": sorted(
                    self.joint_live_risk_tracking_hold_vehicle_ids
                ),
                "joint_risk_mitigating_tracking_steps": (
                    self.joint_risk_mitigating_tracking_steps
                ),
                "joint_risk_mitigating_tracking_vehicle_ids": sorted(
                    self.joint_risk_mitigating_tracking_vehicle_ids
                ),
                "joint_abortable_rolling_tracking_steps": (
                    self.joint_abortable_rolling_tracking_steps
                ),
                "joint_abortable_rolling_tracking_vehicle_ids": sorted(
                    self.joint_abortable_rolling_tracking_vehicle_ids
                ),
                "joint_no_regret_hdv_retime_coast_steps": (
                    self.joint_no_regret_hdv_retime_coast_steps
                ),
                "joint_no_regret_hdv_retime_coast_vehicle_ids": sorted(
                    self.joint_no_regret_hdv_retime_coast_vehicle_ids
                ),
                "joint_no_regret_hdv_retime_coast_samples": list(
                    self.joint_no_regret_hdv_retime_coast_samples
                ),
                "joint_next_tick_clearance_coast_steps": (
                    self.joint_next_tick_clearance_coast_steps
                ),
                "joint_next_tick_clearance_coast_vehicle_ids": sorted(
                    self.joint_next_tick_clearance_coast_vehicle_ids
                ),
                "joint_verified_clear_terminal_acceleration_steps": (
                    self.joint_verified_clear_terminal_acceleration_steps
                ),
                "joint_verified_clear_terminal_acceleration_vehicle_ids": sorted(
                    self.joint_verified_clear_terminal_acceleration_vehicle_ids
                ),
                "joint_required_stop_staging_steps": (
                    self.joint_required_stop_staging_steps
                ),
                "joint_required_stop_staging_vehicle_ids": sorted(
                    self.joint_required_stop_staging_vehicle_ids
                ),
                "joint_required_stop_completion_hold_steps": (
                    self.joint_required_stop_completion_hold_steps
                ),
                "joint_required_stop_completion_hold_vehicle_ids": sorted(
                    self.joint_required_stop_completion_hold_vehicle_ids
                ),
                "joint_required_stop_completed_vehicle_ids": sorted(
                    self.joint_required_stop_completed_vehicle_ids
                ),
                "joint_staged_hdv_follower_prepare_count": (
                    self.joint_staged_hdv_follower_prepare_count
                ),
                "joint_staged_hdv_follower_prepare_vehicle_ids": sorted(
                    self.joint_staged_hdv_follower_prepare_vehicle_ids
                ),
                "joint_staged_hdv_follower_prepare_events": list(
                    self.joint_staged_hdv_follower_prepare_events
                ),
                "joint_staged_hdv_follower_commit_count": (
                    self.joint_staged_hdv_follower_commit_count
                ),
                "joint_staged_hdv_follower_commit_vehicle_ids": sorted(
                    self.joint_staged_hdv_follower_commit_vehicle_ids
                ),
                "joint_staged_hdv_follower_commit_events": list(
                    self.joint_staged_hdv_follower_commit_events
                ),
                "joint_staged_hdv_follower_rollback_count": (
                    self.joint_staged_hdv_follower_rollback_count
                ),
                "joint_staged_hdv_follower_rollback_vehicle_ids": sorted(
                    self.joint_staged_hdv_follower_rollback_vehicle_ids
                ),
                "joint_staged_hdv_follower_rollback_events": list(
                    self.joint_staged_hdv_follower_rollback_events
                ),
                "joint_staged_hdv_follower_live_contract_steps": (
                    self.joint_staged_hdv_follower_live_contract_steps
                ),
                "joint_staged_hdv_follower_live_contract_vehicle_ids": sorted(
                    self.joint_staged_hdv_follower_live_contract_vehicle_ids
                ),
                "joint_staged_hdv_follower_priority_override_steps": (
                    self.joint_staged_hdv_follower_priority_override_steps
                ),
                "joint_staged_hdv_follower_priority_override_vehicle_ids": sorted(
                    self.joint_staged_hdv_follower_priority_override_vehicle_ids
                ),
                "joint_staged_hdv_follower_priority_override_pairs": [
                    list(pair)
                    for pair in sorted(
                        self.joint_staged_hdv_follower_priority_override_pairs
                    )
                ],
                "joint_stopped_safe_gap_reclaim_count": (
                    self.joint_stopped_safe_gap_reclaim_count
                ),
                "joint_stopped_safe_gap_reclaim_vehicle_ids": sorted(
                    self.joint_stopped_safe_gap_reclaim_vehicle_ids
                ),
                "joint_rolling_safe_gap_reclaim_count": (
                    self.joint_rolling_safe_gap_reclaim_count
                ),
                "joint_rolling_safe_gap_reclaim_vehicle_ids": sorted(
                    self.joint_rolling_safe_gap_reclaim_vehicle_ids
                ),
                "joint_safe_gap_reclaim_rejection_counts": dict(
                    self.joint_safe_gap_reclaim_rejection_counts
                ),
                "joint_safe_gap_reclaim_rejection_vehicle_ids": {
                    reason: sorted(vehicle_ids)
                    for reason, vehicle_ids in sorted(
                        self.joint_safe_gap_reclaim_rejection_vehicle_ids.items()
                    )
                },
                "joint_safe_gap_reclaim_schedule_blockers_by_vehicle": {
                    vehicle_id: sorted(blockers)
                    for vehicle_id, blockers in sorted(
                        self.joint_safe_gap_reclaim_schedule_blockers_by_vehicle.items()
                    )
                },
                "joint_cleared_internal_pair_nonblocking_steps": (
                    self.joint_cleared_internal_pair_nonblocking_steps
                ),
                "joint_cleared_internal_pair_nonblocking_pairs": [
                    list(pair)
                    for pair in sorted(
                        self.joint_cleared_internal_pair_nonblocking_pairs
                    )
                ],
                "joint_exact_hdv_first_gap_clearance_steps": (
                    self.joint_exact_hdv_first_gap_clearance_steps
                ),
                "joint_exact_hdv_first_gap_clearance_vehicle_ids": sorted(
                    self.joint_exact_hdv_first_gap_clearance_vehicle_ids
                ),
                "joint_exact_hdv_first_gap_clearance_pairs": [
                    list(pair)
                    for pair in sorted(self.joint_exact_hdv_first_gap_clearance_pairs)
                ],
                "joint_exact_hdv_first_gap_priority_override_steps": (
                    self.joint_exact_hdv_first_gap_priority_override_steps
                ),
                "joint_exact_hdv_first_gap_priority_override_vehicle_ids": sorted(
                    self.joint_exact_hdv_first_gap_priority_override_vehicle_ids
                ),
                "joint_exact_hdv_first_gap_priority_override_pairs": [
                    list(pair)
                    for pair in sorted(
                        self.joint_exact_hdv_first_gap_priority_override_pairs
                    )
                ],
                "joint_established_hdv_yield_entry_steps": (
                    self.joint_established_hdv_yield_entry_steps
                ),
                "joint_established_hdv_yield_entry_vehicle_ids": sorted(
                    self.joint_established_hdv_yield_entry_vehicle_ids
                ),
                "joint_established_hdv_yield_entry_pairs": [
                    list(pair)
                    for pair in sorted(self.joint_established_hdv_yield_entry_pairs)
                ],
                "joint_established_hdv_yield_rejection_counts": dict(
                    self.joint_established_hdv_yield_rejection_counts
                ),
                "joint_established_hdv_yield_rejection_samples": list(
                    self.joint_established_hdv_yield_rejection_samples
                ),
                "joint_pre_slot_native_arbitration_count": (
                    self.joint_pre_slot_native_arbitration_count
                ),
                "joint_pre_slot_native_arbitration_vehicle_ids": sorted(
                    self.joint_pre_slot_native_arbitration_vehicle_ids
                ),
                "joint_prepare_yield_native_arbitration_count": (
                    self.joint_prepare_yield_native_arbitration_count
                ),
                "joint_prepare_yield_native_arbitration_vehicle_ids": sorted(
                    self.joint_prepare_yield_native_arbitration_vehicle_ids
                ),
                "joint_prepare_yield_native_arbitration_pairs": [
                    list(pair)
                    for pair in sorted(
                        self.joint_prepare_yield_native_arbitration_pairs
                    )
                ],
                "joint_prepare_yield_native_hdv_uncomfortable_rejection_count": (
                    self.joint_prepare_yield_native_hdv_uncomfortable_rejection_count
                ),
                "joint_prepare_yield_native_speed_discontinuity_rejection_count": (
                    self.joint_prepare_yield_native_speed_discontinuity_rejection_count
                ),
                "joint_mutual_stop_native_arbitration_count": (
                    self.joint_mutual_stop_native_arbitration_count
                ),
                "joint_mutual_stop_native_arbitration_vehicle_ids": sorted(
                    self.joint_mutual_stop_native_arbitration_vehicle_ids
                ),
                "joint_mutual_stop_native_arbitration_pairs": [
                    list(pair)
                    for pair in sorted(self.joint_mutual_stop_native_arbitration_pairs)
                ],
                "joint_mutual_stop_future_window_rejection_count": (
                    self.joint_mutual_stop_future_window_rejection_count
                ),
                "joint_mutual_stop_future_window_rejected_pairs": [
                    list(pair)
                    for pair in sorted(
                        self.joint_mutual_stop_future_window_rejected_pairs
                    )
                ],
                "joint_lane_resolved_nonconflict_pair_steps": (
                    self.joint_lane_resolved_nonconflict_pair_steps
                ),
                "joint_lane_resolved_nonconflict_pairs": [
                    list(pair)
                    for pair in sorted(self.joint_lane_resolved_nonconflict_pairs)
                ],
                "joint_lane_resolved_nonconflict_live_contract_steps": (
                    self.joint_lane_resolved_nonconflict_live_contract_steps
                ),
                "joint_lane_resolved_nonconflict_live_contract_vehicle_ids": sorted(
                    self.joint_lane_resolved_nonconflict_live_contract_vehicle_ids
                ),
                "joint_lane_resolved_nonconflict_live_contract_pairs": [
                    list(pair)
                    for pair in sorted(
                        self.joint_lane_resolved_nonconflict_live_contract_pairs
                    )
                ],
                "joint_longitudinal_follower_nonblocking_pair_steps": (
                    self.joint_longitudinal_follower_nonblocking_pair_steps
                ),
                "joint_longitudinal_follower_nonblocking_pairs": [
                    list(pair)
                    for pair in sorted(
                        self.joint_longitudinal_follower_nonblocking_pairs
                    )
                ],
                "joint_native_fallback_reason_counts": dict(
                    self.joint_native_fallback_reason_counts
                ),
                "joint_native_fallback_vehicle_ids": sorted(
                    self.joint_native_fallback_reason_by_vehicle
                ),
                "joint_native_hdv_service_arbitration_count": (
                    self.joint_native_hdv_service_arbitration_count
                ),
                "joint_native_hdv_service_arbitration_vehicle_ids": sorted(
                    self.joint_native_hdv_service_arbitration_vehicle_ids
                ),
                "joint_native_hdv_service_statutory_yield_suppression_pairs": [
                    list(pair)
                    for pair in sorted(
                        self.joint_native_hdv_service_statutory_yield_suppression_pairs
                    )
                ],
                "joint_native_hdv_service_lane_nonconflict_suppression_steps": (
                    self.joint_native_hdv_service_lane_nonconflict_suppression_steps
                ),
                "joint_native_hdv_service_lane_nonconflict_suppression_pairs": [
                    list(pair)
                    for pair in sorted(
                        self.joint_native_hdv_service_lane_nonconflict_suppression_pairs
                    )
                ],
                "joint_observation_dimension": (
                    self.joint_scene_encoder.config.observation_dimension
                ),
                "joint_action_dimension": self.joint_intent_codec.action_dimension,
                "joint_vlm_guidance_step_count": (self.joint_vlm_guidance_step_count),
                "joint_vlm_nondefault_step_count": (
                    self.joint_vlm_nondefault_step_count
                ),
                "joint_vlm_error_count": self.joint_vlm_error_count,
                "joint_vlm_errors": list(self.joint_vlm_errors),
                "joint_effective_collision_threshold_multiplier": (
                    self.joint_effective_collision_threshold_multiplier
                ),
                "joint_effective_reward_multipliers": dict(
                    self.joint_effective_reward_multipliers
                ),
                "joint_diffusion_mode": self.joint_diffusion_mode,
                "joint_diffusion_base_collision_threshold": (
                    self.joint_diffusion_collision_threshold
                ),
                "joint_diffusion_effective_collision_threshold": (
                    self.joint_diffusion_collision_threshold
                    * self.joint_effective_collision_threshold_multiplier
                ),
                "joint_diffusion_assessment_count": (
                    self.joint_diffusion_assessment_count
                ),
                "joint_diffusion_high_risk_count": (
                    self.joint_diffusion_high_risk_count
                ),
                "joint_diffusion_shadow_high_risk_count": (
                    self.joint_diffusion_shadow_high_risk_count
                ),
                "joint_diffusion_fallback_count": (self.joint_diffusion_fallback_count),
                "joint_diffusion_fallback_vehicle_ids": sorted(
                    self.joint_diffusion_fallback_vehicle_ids
                ),
                "joint_diffusion_error_count": self.joint_diffusion_error_count,
                "joint_diffusion_errors": list(self.joint_diffusion_errors),
                "joint_diffusion_last_assessment": (
                    self.current_joint_diffusion_assessment.to_audit_dict()
                    if self.current_joint_diffusion_assessment is not None
                    else None
                ),
                "joint_diffusion_backend_audit": (
                    dict(risk_audit()) if callable(risk_audit) else {}
                ),
                "joint_model_error_count": self.joint_model_error_count,
                "joint_model_errors": list(self.joint_model_errors),
                "joint_control_semantics": self.joint_control_semantics,
                "v26_residual_control_enabled": self.v26_residual_control_enabled,
                "v26_projection_audit": (
                    {
                        "transaction_status": (
                            self.joint_projector.latest_audit.transaction_result.status
                        ),
                        "transaction_committed": (
                            self.joint_projector.latest_audit.transaction_result.committed
                        ),
                        "shield_intervention_count": (
                            self.joint_projector.latest_audit.shield_intervention_count
                        ),
                        "shield_intervention_rate": (
                            self.joint_projector.latest_audit.shield_intervention_rate
                        ),
                        "efss_rejection_count": len(
                            self.joint_projector.latest_audit.efss_result.rejections
                        ),
                        "trajectory_coupling_shift_count": (
                            self.joint_projector.latest_audit.trajectory_coupling_shift_count
                        ),
                        "trajectory_coupling_shift_seconds": (
                            self.joint_projector.latest_audit.trajectory_coupling_shift_seconds
                        ),
                        "trajectory_terminal_speed_projection_count": (
                            self.joint_projector.latest_audit.trajectory_terminal_speed_projection_count
                        ),
                        "trajectory_feasibility_rejection_count": (
                            self.joint_projector.latest_audit.trajectory_feasibility_rejection_count
                        ),
                    }
                    if isinstance(
                        self.joint_projector, V26ResidualCoordinationProjector
                    )
                    and self.joint_projector.latest_audit is not None
                    else None
                ),
                "joint_policy_audit": (
                    dict(policy_audit()) if callable(policy_audit) else {}
                ),
            }
        )
        return metrics


def _joint_config_from_rule_config(
    rule_config: dict[str, Any],
) -> JointCoordinationConfig:
    coordination = rule_config.get("coordination", {})
    safety = rule_config.get("safety", {})
    minimum_conflict_profile_pet = float(
        coordination.get(
            "joint_conflict_profile_minimum_pet_seconds",
            coordination.get("minimum_pet", 2.7),
        )
    )
    reservation_minimum_pet = float(coordination.get("minimum_pet", 2.7))
    safe_gap_minimum_hdv_pet = float(
        coordination.get(
            "safe_gap_minimum_hdv_pet_seconds",
            reservation_minimum_pet,
        )
    )
    minimum_hdv_conflict_profile_pet = max(
        float(
            coordination.get(
                "joint_conflict_profile_minimum_hdv_pet_seconds",
                reservation_minimum_pet,
            )
        ),
        minimum_conflict_profile_pet,
        reservation_minimum_pet,
        safe_gap_minimum_hdv_pet,
    )
    minimum_leading_hdv_conflict_profile_pet = max(
        float(
            coordination.get(
                "joint_conflict_profile_minimum_leading_hdv_pet_seconds",
                safety.get("minimum_pet", minimum_conflict_profile_pet),
            )
        ),
        minimum_conflict_profile_pet,
        float(safety.get("minimum_pet", minimum_conflict_profile_pet)),
    )
    return JointCoordinationConfig(
        maximum_controlled_icvs=int(
            coordination.get("joint_maximum_controlled_icvs", 32)
        ),
        planning_horizon_seconds=float(
            coordination.get("planning_horizon_seconds", 12.0)
        ),
        projection_step_seconds=float(
            coordination.get("joint_projection_step_seconds", 0.1)
        ),
        traversal_seconds=float(coordination.get("traversal_seconds", 6.5)),
        minimum_entry_speed_mps=float(
            coordination.get("reservation_tracking_minimum_entry_speed_mps", 6.0)
        ),
        maximum_entry_speed_mps=float(
            coordination.get("joint_maximum_entry_speed_mps", 13.89)
        ),
        maximum_acceleration_mps2=float(
            coordination.get(
                "conflict_prediction_acceleration_mps2",
                min(2.6, float(safety.get("maximum_acceleration", 3.0))),
            )
        ),
        comfortable_deceleration_mps2=float(
            coordination.get("reservation_tracking_maximum_deceleration_mps2", 3.0)
        ),
        control_interval_seconds=float(
            rule_config.get("timing", {}).get("roadside_decision_interval", 0.2)
        ),
        stopline_release_distance_m=max(
            float(coordination.get("joint_stopline_release_distance_m", 1.0)),
            float(safety.get("stop_line_buffer", 2.0)),
            float(coordination.get("joint_required_stop_staging_buffer_m", 0.0)),
        ),
        stopped_restart_speed_threshold_mps=float(
            coordination.get("joint_stopped_restart_speed_threshold_mps", 0.1)
        ),
        stopped_restart_position_tolerance_m=float(
            coordination.get("joint_required_stop_completion_tolerance_m", 0.1)
        ),
        stopped_restart_minimum_terminal_speed_mps=float(
            coordination.get("joint_stopped_restart_minimum_terminal_speed_mps", 0.05)
        ),
        maximum_stopped_restart_profile_seconds=float(
            coordination.get("joint_maximum_stopped_restart_profile_seconds", 4.0)
        ),
        stopped_restart_hdv_prediction_guard_seconds=float(
            coordination.get(
                "joint_stopped_restart_hdv_prediction_guard_seconds",
                0.0,
            )
        ),
        service_order_protection_age_seconds=float(
            coordination.get(
                "joint_service_order_protection_age_seconds",
                4.0,
            )
        ),
        service_order_protection_distance_m=float(
            coordination.get(
                "joint_service_order_protection_distance_m",
                coordination.get("joint_immediate_commitment_distance_m", 3.0),
            )
        ),
        free_flow_earliest_arrival=bool(
            coordination.get("joint_free_flow_earliest_arrival", True)
        ),
        conflict_point_profile_enabled=bool(
            coordination.get("joint_conflict_point_profile_enabled", False)
        ),
        minimum_conflict_profile_speed_mps=float(
            coordination.get("joint_conflict_profile_minimum_speed_mps", 3.0)
        ),
        maximum_conflict_profile_speed_mps=float(
            coordination.get("joint_conflict_profile_maximum_speed_mps", 5.0)
        ),
        conflict_profile_speed_step_mps=float(
            coordination.get("joint_conflict_profile_speed_step_mps", 0.5)
        ),
        minimum_rolling_profile_speed_mps=float(
            coordination.get("joint_conflict_profile_minimum_rolling_speed_mps", 0.5)
        ),
        maximum_conflict_profile_delay_seconds=float(
            coordination.get("joint_conflict_profile_maximum_delay_seconds", 8.0)
        ),
        maximum_residual_slot_delay_seconds=float(
            coordination.get("joint_residual_maximum_slot_delay_seconds", 8.0)
        ),
        minimum_conflict_profile_pet_seconds=minimum_conflict_profile_pet,
        minimum_hdv_conflict_profile_pet_seconds=(minimum_hdv_conflict_profile_pet),
        minimum_leading_hdv_conflict_profile_pet_seconds=(
            minimum_leading_hdv_conflict_profile_pet
        ),
        conflict_profile_quantization_guard_seconds=float(
            coordination.get(
                "joint_conflict_profile_quantization_guard_seconds",
                0.0,
            )
        ),
        minimum_statutory_clearance_pet_seconds=float(
            coordination.get(
                "joint_statutory_precedence_minimum_clearance_pet_seconds",
                2.5,
            )
        ),
    )


def _joint_junction_center(
    movement_map: dict[str, Any],
) -> tuple[float, float]:
    source = Path(str(movement_map.get("source", "")))
    junction_id = str(
        movement_map.get("sumo_junction_id")
        or movement_map.get("target_opendrive_junction_id")
        or ""
    )
    if source.is_file() and junction_id:
        for _event, element in ET.iterparse(source, events=("end",)):
            if element.tag == "junction" and element.attrib.get("id") == junction_id:
                return float(element.attrib["x"]), float(element.attrib["y"])
            element.clear()
    # Synthetic unit-test maps can omit network provenance. Position features
    # remain finite, while formal SUMO maps must resolve the network center.
    return 0.0, 0.0


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))
