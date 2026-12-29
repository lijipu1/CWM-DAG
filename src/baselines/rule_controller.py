from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import math
from typing import Any, Sequence

from src.conflict.movement_conflict_matrix import conflicting_movements
from src.control.control_mode import ControlMode, TacticalAction
from src.control.dreamer_motion_controller import DreamerMotionController
from src.control.hierarchical_runtime import (
    HierarchicalRuntime,
    RuntimeReservationContext,
    RuntimeRoadsideContext,
    RuntimeVehicleContext,
)
from src.control.icv_gate import ControlDecision, ICVGate
from src.control.rule_motion_proxy import RuleMotionProxy
from src.control.rule_tactical_policy import RuleTacticalPolicy, TacticalDecision
from src.control.safety_gate import (
    SafetyContext,
    SafetyDecision,
    SafetyGate,
    SafetyGateConfig,
)
from src.control.sumo_wait_controller import SUMOWaitController
from src.control.spatiotemporal_reservation import (
    ReservationConfig,
    ReservationOrdering,
    ReservationPlan,
    ReservationPlanCandidate,
    ReservationWindow,
    SpatiotemporalReservationManager,
)
from src.env.state_reader import VehicleState
from src.env.safety_checker import (
    ConflictOccupancy,
    KinematicState,
    constant_velocity_ttc,
    post_encroachment_time,
)
from src.phase.candidate_generator import CandidateGenerator
from src.phase.grant_manager import Grant, GrantManager
from src.phase.icv_request import ICVRequest
from src.phase.request_manager import RequestManager
from src.phase.rule_phase_selector import RulePhaseSelector
from src.rules.hdv_law_policy import HDVDecision, HDVLawPolicy
from src.rules.hdv_rule_executor import HDVRuleExecutor
from src.rules.hdv_state import HDVState
from src.rules.rule_config import HDVRuleConfig


HARD_COUNTER_KEYS = (
    "unauthorized_stopline_crossing_count",
    "wait_vehicle_motion_proxy_call_count",
    "wait_motion_action_leakage_count",
    "invalid_grant_count",
    "expired_grant_enter_count",
    "conflicting_parallel_grant_count",
    "safety_gate_bypass_count",
    "wrong_control_mode_count",
    "hdv_received_icv_grant_count",
    "inside_vehicle_returned_to_wait_count",
    "phase_hold_violation_count",
    "clearance_violation_count",
    "duplicate_active_grant_count",
    "collision_count",
    "teleport_count",
    "deadlock_count",
    "hierarchical_invalid_phase_count",
    "emergency_priority_violation_count",
    "unsafe_icv_speed_mode_count",
)

ENTER_CONTROL_MODES = {ControlMode.RULE_ENTER, ControlMode.DREAMER_ENTER}

# Keep SUMO's car-following, acceleration, deceleration, speed-limit and
# red-light checks.  A committed ST reservation disables right-of-way braking
# both before (bit 3) and inside (inverted bit 5) the junction.  SUMO documents
# 55 as the complete "disable right of way check" mode; using 23 leaves the
# inside-junction check enabled and can stop an already committed ICV mid-turn.
SUMO_NATIVE_SPEED_MODE = 0b001_1111
SUMO_RESERVED_PRIORITY_SPEED_MODE = 0b011_0111


@dataclass(frozen=True)
class RuleTiming:
    simulation_step: float
    vehicle_decision_interval: float
    roadside_decision_interval: float
    minimum_phase_hold: float
    clearance_duration: float
    grant_validity_duration: float

    def validate(self) -> None:
        if self.simulation_step <= 0:
            raise ValueError("simulation_step must be positive.")
        for name in (
            "vehicle_decision_interval",
            "roadside_decision_interval",
            "minimum_phase_hold",
            "clearance_duration",
            "grant_validity_duration",
        ):
            value = getattr(self, name)
            if value < 0:
                raise ValueError(f"{name} must be non-negative.")
            if (
                value
                and abs(
                    (value / self.simulation_step) - round(value / self.simulation_step)
                )
                > 1e-9
            ):
                raise ValueError(
                    f"{name} must be an integer multiple of simulation_step."
                )


@dataclass
class RoadsideDecisionState:
    current_phase_id: str = "phase_clearance"
    phase_started_at: float = 0.0
    last_decision_time: float = -1.0e9
    clearance_until: float = 0.0
    previous_service_phase_id: str | None = None
    phase_switch_count: int = 0
    phase_time: Counter[str] = field(default_factory=Counter)


class RuleController:
    def __init__(
        self,
        *,
        movement_map: dict[str, Any],
        conflict_matrix: dict[str, Any],
        phase_library: dict[str, Any],
        hdv_rule_config: HDVRuleConfig,
        rule_config: dict[str, Any],
        hierarchical_runtime: HierarchicalRuntime | None = None,
    ):
        self.movement_map = movement_map
        self.conflict_matrix = conflict_matrix
        self.phase_library = phase_library
        self.hdv_rule_config = hdv_rule_config
        self.rule_config = rule_config
        self.hierarchical_runtime = hierarchical_runtime
        self._lane_shape_cache: dict[str, tuple[tuple[float, float], ...]] = {}
        self._lane_length_cache: dict[str, float] = {}
        coordination = rule_config.get("coordination", {})
        self.coordination_mode = str(coordination.get("mode", "virtual_phase"))
        if self.coordination_mode not in {
            "virtual_phase",
            "spatiotemporal_reservation",
            "hybrid_reservation",
        }:
            raise ValueError(
                "coordination.mode must be virtual_phase, spatiotemporal_reservation, "
                "or hybrid_reservation"
            )
        self.reservation_ordering: ReservationOrdering = str(
            coordination.get("reservation_ordering", "earliest_arrival")
        )  # type: ignore[assignment]
        if self.reservation_ordering not in {
            "earliest_arrival",
            "longest_wait",
            "movement_batch",
            "phase_prior",
        }:
            raise ValueError("coordination.reservation_ordering is invalid")
        self.control_zone_distance = float(
            rule_config["request"]["control_zone_distance"]
        )
        self.hdv_execution_mode = str(
            rule_config.get("integration", {}).get(
                "hdv_execution_mode", "policy_override"
            )
        )
        if self.hdv_execution_mode not in {"policy_override", "sumo_native"}:
            raise ValueError(
                "integration.hdv_execution_mode must be policy_override or sumo_native"
            )
        self.timing = _load_timing(rule_config)
        self.phase_lookup = {
            phase["phase_id"]: phase for phase in phase_library["phases"]
        }
        self.vehicle_types: dict[str, str] = {}
        self.state_by_vehicle: dict[str, VehicleState] = {}
        self.leader_info_by_vehicle: dict[str, tuple[str | None, float | None]] = {}
        self.hdv_policy = HDVLawPolicy(hdv_rule_config, conflict_matrix)
        self.hdv_executor = HDVRuleExecutor()
        self.request_manager = RequestManager()
        self.candidate_generator = CandidateGenerator(
            conflict_matrix,
            block_hdv_immediate_conflicts=bool(
                rule_config.get("integration", {}).get(
                    "block_hdv_immediate_conflicts_in_candidates", True
                )
            ),
            block_hdv_inside_conflicts=bool(
                rule_config.get("integration", {}).get(
                    "block_hdv_inside_conflicts_in_candidates", True
                )
            ),
        )
        self.phase_selector = RulePhaseSelector(_selection_weights(rule_config))
        self.reservation_manager = SpatiotemporalReservationManager(
            conflict_matrix,
            ReservationConfig(
                minimum_pet=float(
                    coordination.get(
                        "minimum_pet", rule_config["safety"]["minimum_pet"]
                    )
                ),
                traversal_seconds=float(coordination.get("traversal_seconds", 1.8)),
                maximum_delay_seconds=float(
                    coordination.get("maximum_delay_seconds", 12.0)
                ),
                maximum_new_reservations=int(
                    coordination.get("maximum_new_reservations", 8)
                ),
                validity_grace_seconds=float(
                    coordination.get("validity_grace_seconds", 3.0)
                ),
                planning_horizon_seconds=float(
                    coordination.get("planning_horizon_seconds", 8.0)
                ),
                missed_slot_tolerance_seconds=float(
                    coordination.get("missed_slot_tolerance_seconds", 1.0)
                ),
                entry_lateness_tolerance_seconds=(
                    float(coordination["entry_lateness_tolerance_seconds"])
                    if coordination.get("entry_lateness_tolerance_seconds") is not None
                    else None
                ),
                same_lane_headway_seconds=float(
                    coordination.get("same_lane_headway_seconds", 0.8)
                ),
                conflict_entry_offset_seconds=float(
                    coordination.get("conflict_entry_offset_seconds", 0.0)
                ),
                conflict_occupancy_seconds=(
                    float(coordination["conflict_occupancy_seconds"])
                    if coordination.get("conflict_occupancy_seconds") is not None
                    else None
                ),
                conflict_point_path_distance_m=(
                    float(coordination["conflict_point_path_distance_m"])
                    if coordination.get("conflict_point_path_distance_m") is not None
                    else None
                ),
                conflict_prediction_acceleration_mps2=float(
                    coordination.get("conflict_prediction_acceleration_mps2", 2.6)
                ),
                conflict_prediction_speed_limit_mps=float(
                    coordination.get("conflict_prediction_speed_limit_mps", 13.89)
                ),
                conflict_vehicle_length_m=float(
                    coordination.get("conflict_vehicle_length_m", 5.0)
                ),
                full_merge_interval_lock=bool(
                    coordination.get("full_merge_interval_lock", False)
                ),
                conflict_clearance_buffer_m=float(
                    rule_config.get("safety", {}).get(
                        "conflict_point_clearance_buffer_m", 1.0
                    )
                ),
                minimum_conflict_occupancy_seconds=float(
                    rule_config.get("integration", {}).get(
                        "minimum_conflict_occupancy_seconds", 1.0
                    )
                ),
            ),
        )
        self.grant_manager = GrantManager(
            validity_seconds=self.timing.grant_validity_duration,
            max_per_movement=int(
                rule_config["grant"]["max_vehicles_per_movement_per_cycle"]
            ),
        )
        self.tactical_policy = RuleTacticalPolicy(
            minimum_grant_remaining_time=0.5,
            minimum_leader_gap=float(rule_config["safety"]["minimum_leader_gap"]),
            delegate_leader_gap_to_sumo=bool(
                rule_config.get("integration", {}).get(
                    "sumo_native_longitudinal_safety", False
                )
            ),
            predictive_conflict_zone_release=bool(
                rule_config.get("integration", {}).get(
                    "predictive_conflict_zone_release", False
                )
            ),
            minimum_pet=float(rule_config["safety"]["minimum_pet"]),
        )
        self.safety_gate = SafetyGate(SafetyGateConfig.from_rule_config(rule_config))
        self.icv_gate = ICVGate()
        self.wait_controller = SUMOWaitController(
            stop_line_buffer=float(rule_config["safety"]["stop_line_buffer"]),
            stop_duration=float(rule_config["safety"].get("wait_stop_duration", 5.0)),
            mode=str(
                rule_config.get("integration", {}).get(
                    "icv_wait_control_mode", "scheduled_stop"
                )
            ),
            control_interval=self.timing.vehicle_decision_interval,
            comfortable_deceleration=min(
                abs(float(rule_config["safety"]["maximum_deceleration"])),
                float(
                    rule_config.get("integration", {}).get(
                        "icv_wait_comfortable_deceleration_mps2", 3.0
                    )
                ),
                3.0,
            ),
        )
        self.motion_proxy = RuleMotionProxy()
        self.dreamer_motion_controller = DreamerMotionController(
            decision_interval=self.timing.vehicle_decision_interval,
            maximum_acceleration=float(rule_config["safety"]["maximum_acceleration"]),
            maximum_deceleration=float(rule_config["safety"]["maximum_deceleration"]),
        )
        self.reset()

    def reset(self) -> None:
        if self.hierarchical_runtime is not None:
            reset = getattr(self.hierarchical_runtime, "reset", None)
            if callable(reset):
                reset()
        self.request_manager.reset()
        self.grant_manager.reset()
        self.hdv_executor = HDVRuleExecutor()
        self.roadside = RoadsideDecisionState()
        self.state_by_vehicle = {}
        self.leader_info_by_vehicle = {}
        self.vehicle_types = {}
        self.control_zone_first_seen_at: dict[str, float] = {}
        self.native_hdv_stop_since: dict[str, float] = {}
        self.native_hdv_service_vehicle_ids: set[str] = set()
        self.native_hdv_service_activated_at: dict[str, float] = {}
        self.native_hdv_service_activated_vehicle_ids: set[str] = set()
        self.native_hdv_service_wait_vehicle_ids: set[str] = set()
        self.native_hdv_service_recovery_vehicle_ids: set[str] = set()
        self.native_hdv_service_recovery_remaining_by_vehicle: dict[str, int] = {}
        self.native_hdv_service_recovery_deferred_hdv_ids: set[str] = set()
        self.rolling_joint_replan_last_time = -math.inf
        self.rolling_joint_replan_request_ids: frozenset[str] = frozenset()
        self.previous_control_modes: dict[str, ControlMode | None] = {}
        self.execution_right_vehicle_ids: set[str] = set()
        self.reservation_entry_right_until: dict[str, float] = {}
        self.crossing_commitment_vehicle_ids: set[str] = set()
        self.reservation_approach_vehicle_ids: set[str] = set()
        self.crossing_authorized_vehicle_ids: set[str] = set()
        self.sumo_native_arbitration_vehicle_ids: set[str] = set()
        self.sumo_native_ungranted_vehicle_ids: set[str] = set()
        self.sumo_native_delegated_at: dict[str, float] = {}
        self.sumo_native_reacquired_vehicle_ids: set[str] = set()
        self.reservation_replan_wait_vehicle_ids: set[str] = set()
        self.reservation_replan_not_before: dict[str, float] = {}
        self.sumo_native_clearance_vehicle_ids: set[str] = set()
        self.sumo_native_deferred_vehicle_ids: set[str] = set()
        self.no_regret_deferred_vehicle_ids_ever: set[str] = set()
        self.proactive_native_approach_vehicle_ids: set[str] = set()
        self.recent_turn_braking_vehicle_ids: set[str] = set()
        self.sumo_native_safe_open_since: dict[str, float] = {}
        self.safe_gap_override_vehicle_ids: set[str] = set()
        self.safe_gap_diagnostics_by_vehicle: dict[str, dict[str, Any]] = {}
        self.safe_gap_non_displaceable_ids_by_vehicle: dict[str, tuple[str, ...]] = {}
        self.junction_priority_override_vehicle_ids: set[str] = set()
        self.junction_priority_override_suppressed_step_count = 0
        self.junction_priority_override_suppressed_vehicle_ids: set[str] = set()
        self.native_longitudinal_stabilization_vehicle_ids: set[str] = set()
        self.protected_request_vehicle_id = ""
        self.protected_request_movement_id = ""
        self.protected_request_age = 0.0
        self.crossing_commitment_latched_count = 0
        self.stopped_preentry_commitment_release_count = 0
        self.reservation_execution_right_latched_count = 0
        self.unauthorized_inside_vehicle_ids: set[str] = set()
        self.arrived_vehicle_ids: set[str] = set()
        self.hard_counters = {key: 0 for key in HARD_COUNTER_KEYS}
        self.hdv_action_counts: Counter[str] = Counter()
        self.icv_mode_counts: Counter[str] = Counter()
        self.phase_decision_count = 0
        self.candidate_counts: list[int] = []
        self.feasible_candidate_counts: list[int] = []
        self.grant_issued_count = 0
        self.grant_consumed_count = 0
        self.granting_decision_count = 0
        self.parallel_grant_decision_count = 0
        self.multi_movement_grant_decision_count = 0
        self.maximum_grants_per_decision = 0
        self.clearance_decision_count = 0
        self.grant_expired_count = 0
        self.grant_revoked_count = 0
        self.grant_to_enter_times: list[float] = []
        self.grant_wait_durations: list[float] = []
        self.enter_safety_denial_count = 0
        self.wait_to_enter_count = 0
        self.enter_to_wait_count = 0
        self.hdv_dynamics_counts: Counter[str] = Counter()
        self.leader_detected_count = 0
        self.following_state_count = 0
        self.stopped_at_rule_constraint_count = 0
        self.stopped_by_leader_count = 0
        self.stopped_by_congestion_count = 0
        self.rows: dict[str, list[dict[str, Any]]] = {
            "hdv_rule_decisions": [],
            "icv_requests": [],
            "candidate_phases": [],
            "phase_decisions": [],
            "joint_coordination_plans": [],
            "grant_log": [],
            "tactical_decisions": [],
            "control_modes": [],
            "safety_decisions": [],
        }
        self._current_hdv_decision_rows: list[dict[str, Any]] = []
        self._current_control_rows: list[dict[str, Any]] = []
        self.last_effective_service_time = 0.0
        self.deadlock_events: list[dict[str, Any]] = []
        self.grant_consistency_events: list[dict[str, Any]] = []
        self.hierarchical_model_error_count = 0
        self.hierarchical_model_decision_count = 0
        self.dreamer_roadside_execution_count = 0
        self.dreamer_reservation_execution_count = 0
        self.dreamer_reservation_abstention_count = 0
        self.dreamer_vehicle_decision_count = 0
        self.hierarchical_motion_fallback_count = 0
        self.hdv_control_command_count = 0
        self.reservation_plan_count = 0
        self.reservation_grant_count = 0
        self.reservation_safe_conflicting_pair_count = 0
        self.reservation_rejected_count = 0
        self.reservation_delays: list[float] = []
        self.reservation_missed_slot_count = 0
        self.reservation_retime_count = 0
        self.rolling_joint_replan_count = 0
        self.rolling_joint_replan_retime_count = 0
        self.rolling_joint_replan_rejected_count = 0
        self.reservation_deferred_retime_count = 0
        self.reservation_consistency_retime_count = 0
        self.reservation_same_lane_cascade_revoke_count = 0
        self.reservation_same_lane_cascade_events: list[dict[str, Any]] = []
        self.reservation_fixed_occupancy_retime_count = 0
        self.reservation_fixed_occupancy_revoke_count = 0
        self.reservation_fixed_occupancy_unavoidable_count = 0
        self.invalid_exact_foe_occupancy_fallback_count = 0
        self.native_hdv_service_activation_count = 0
        self.native_hdv_service_conflicting_grant_revoke_count = 0
        self.native_hdv_service_decision_count = 0
        self.native_hdv_service_recovery_deferral_count = 0
        self.native_hdv_service_recovery_promotion_count = 0
        self.native_hdv_service_recovery_promoted_vehicle_ids: set[str] = set()
        self.native_hdv_service_events: list[dict[str, Any]] = []
        self.reservation_fixed_occupancy_revalidation_events: list[dict[str, Any]] = []
        self.reservation_fixed_occupancy_revalidated_pairs: set[tuple[str, str]] = set()
        self.reservation_retime_budget_delegated_vehicle_ids: set[str] = set()
        self.safe_gap_advance_count = 0
        self.safe_gap_insertion_count = 0
        self.safe_gap_schedule_displacement_count = 0
        self.safe_gap_direct_control_vehicle_ids: set[str] = set()
        self.verified_native_gap_release_count = 0
        self.starvation_preemption_count = 0
        self.sumo_native_arbitration_count = 0
        self.sumo_native_leader_blocked_release_count = 0
        self.sumo_native_wait_following_step_count = 0
        self.sumo_native_wait_following_vehicle_ids: set[str] = set()
        self.sumo_native_safe_handoff_count = 0
        self.sumo_native_arbitration_icv_revoke_count = 0
        self.sumo_native_junction_entry_handoff_count = 0
        self.sumo_native_ungranted_step_count = 0
        self.sumo_native_ungranted_crossing_count = 0
        self.ungranted_native_last_safe_stop_step_count = 0
        self.ungranted_native_last_safe_stop_vehicle_ids: set[str] = set()
        self.ungranted_icv_conflict_yield_step_count = 0
        self.ungranted_icv_conflict_yield_vehicle_ids: set[str] = set()
        self.ungranted_hdv_conflict_yield_step_count = 0
        self.ungranted_hdv_conflict_yield_vehicle_ids: set[str] = set()
        self.sumo_native_clearance_entry_count = 0
        self.sumo_native_clearance_override_step_count = 0
        self.sumo_native_reacquire_count = 0
        self.no_regret_deferred_vehicle_count = 0
        self.no_regret_candidate_rejection_count = 0
        self.no_regret_deferred_delays: list[float] = []
        self.no_regret_wait_budget_release_vehicle_ids: set[str] = set()
        self.safe_gap_preemptions_by_vehicle: Counter[str] = Counter()
        self.reservation_candidate_selection_counts: Counter[str] = Counter()
        self.hierarchical_model_errors: list[dict[str, Any]] = []
        self.emergency_vehicle_ids: set[str] = set()
        self.unsafe_speed_mode_vehicle_ids: set[str] = set()

    def observe(
        self,
        *,
        simulation_time: float,
        vehicle_states: list[VehicleState],
        arrived: list[str],
        teleported: list[str],
        collided: list[str],
        leader_info: dict[str, tuple[str | None, float | None]] | None = None,
    ) -> None:
        self.hard_counters["teleport_count"] += len(teleported)
        self.hard_counters["collision_count"] += len(collided)
        self.arrived_vehicle_ids.update(arrived)
        for vehicle_id in arrived:
            self.request_manager.requests.pop(vehicle_id, None)
            self.execution_right_vehicle_ids.discard(vehicle_id)
            self.reservation_entry_right_until.pop(vehicle_id, None)
            self.crossing_commitment_vehicle_ids.discard(vehicle_id)
            self.reservation_approach_vehicle_ids.discard(vehicle_id)
            self.crossing_authorized_vehicle_ids.discard(vehicle_id)
            self.sumo_native_arbitration_vehicle_ids.discard(vehicle_id)
            self.sumo_native_ungranted_vehicle_ids.discard(vehicle_id)
            self.sumo_native_delegated_at.pop(vehicle_id, None)
            self.sumo_native_reacquired_vehicle_ids.discard(vehicle_id)
            self.reservation_replan_wait_vehicle_ids.discard(vehicle_id)
            self.reservation_replan_not_before.pop(vehicle_id, None)
            self.sumo_native_clearance_vehicle_ids.discard(vehicle_id)
            self.sumo_native_deferred_vehicle_ids.discard(vehicle_id)
            self.proactive_native_approach_vehicle_ids.discard(vehicle_id)
            self.recent_turn_braking_vehicle_ids.discard(vehicle_id)
            self.sumo_native_safe_open_since.pop(vehicle_id, None)
            self.junction_priority_override_vehicle_ids.discard(vehicle_id)
            self.native_longitudinal_stabilization_vehicle_ids.discard(vehicle_id)
            self.native_hdv_stop_since.pop(vehicle_id, None)
            self.native_hdv_service_vehicle_ids.discard(vehicle_id)
            self.native_hdv_service_activated_at.pop(vehicle_id, None)
            self.native_hdv_service_wait_vehicle_ids.discard(vehicle_id)
            self.native_hdv_service_recovery_vehicle_ids.discard(vehicle_id)
            self.native_hdv_service_recovery_remaining_by_vehicle.pop(vehicle_id, None)
            self.native_hdv_service_recovery_deferred_hdv_ids.discard(vehicle_id)
            self.wait_controller.constraints.pop(vehicle_id, None)
        self.state_by_vehicle = {state.vehicle_id: state for state in vehicle_states}
        self.leader_info_by_vehicle = leader_info or {}
        self._update_native_hdv_stop_tracking(simulation_time)
        self.vehicle_types.update(
            {state.vehicle_id: state.vehicle_type for state in vehicle_states}
        )
        for state in vehicle_states:
            if _inside_control_zone(state, self.movement_map, self.rule_config):
                self.control_zone_first_seen_at.setdefault(
                    state.vehicle_id, float(simulation_time)
                )
        turn_braking_distance = float(
            self.rule_config.get("integration", {}).get(
                "turn_braking_native_lock_distance_m", 20.0
            )
        )
        turn_braking_deceleration = float(
            self.rule_config.get("integration", {}).get(
                "turn_braking_native_lock_deceleration_mps2", -3.0
            )
        )
        for state in vehicle_states:
            if (
                state.vehicle_type == "ICV"
                and state.turn != "S"
                and not state.inside_target_junction
                and _distance_to_stop_line(state, self.rule_config)
                <= turn_braking_distance
                and state.acceleration <= turn_braking_deceleration
            ):
                self.recent_turn_braking_vehicle_ids.add(state.vehicle_id)
        self._record_hdv_dynamics(vehicle_states)
        stopped_speed_threshold = float(
            self.rule_config.get("metrics", {}).get("stopped_speed_threshold", 0.1)
        )
        for state in vehicle_states:
            if (
                state.vehicle_type == "ICV"
                and state.vehicle_id in self.crossing_commitment_vehicle_ids
                and not state.inside_target_junction
                and float(state.speed) <= stopped_speed_threshold + 1.0e-9
                and _distance_to_stop_line(state, self.rule_config) > 1.0e-3
            ):
                # A rolling denial can still stop a vehicle that was previously
                # inside the calculated braking boundary. Once it is physically
                # stationary before the line, that old commitment is recoverable
                # and must not bypass a newly observed hard-safety conflict.
                self.execution_right_vehicle_ids.discard(state.vehicle_id)
                self.crossing_commitment_vehicle_ids.discard(state.vehicle_id)
                self.crossing_authorized_vehicle_ids.discard(state.vehicle_id)
                self.reservation_entry_right_until.pop(state.vehicle_id, None)
                self.stopped_preentry_commitment_release_count += 1
        for state in vehicle_states:
            if (
                state.vehicle_type == "ICV"
                and self.previous_control_modes.get(state.vehicle_id)
                in ENTER_CONTROL_MODES
                and state.vehicle_id in self.crossing_authorized_vehicle_ids
                and self._crossing_commitment_required(state)
                and state.vehicle_id not in self.crossing_commitment_vehicle_ids
            ):
                # Once an authorized vehicle cannot physically stop before the
                # line, revoking ENTER would create an unavoidable late crossing.
                self.execution_right_vehicle_ids.add(state.vehicle_id)
                self.crossing_commitment_vehicle_ids.add(state.vehicle_id)
                self.crossing_commitment_latched_count += 1
        for vehicle_id, valid_until in tuple(
            self.reservation_entry_right_until.items()
        ):
            state = self.state_by_vehicle.get(vehicle_id)
            if (
                state is None
                or state.inside_target_junction
                or vehicle_id in self.crossing_commitment_vehicle_ids
            ):
                self.reservation_entry_right_until.pop(vehicle_id, None)
                continue
            if simulation_time + 1.0e-9 >= valid_until:
                self.reservation_entry_right_until.pop(vehicle_id, None)
                self.execution_right_vehicle_ids.discard(vehicle_id)
                self.crossing_authorized_vehicle_ids.discard(vehicle_id)
        active_ids = set(self.state_by_vehicle)
        passed_ids = set(self.arrived_vehicle_ids) | {
            state.vehicle_id
            for state in vehicle_states
            if _is_outgoing_or_past_target(state, self.movement_map)
        }
        for vehicle_id in passed_ids:
            self.execution_right_vehicle_ids.discard(vehicle_id)
            self.reservation_entry_right_until.pop(vehicle_id, None)
            self.crossing_commitment_vehicle_ids.discard(vehicle_id)
            self.reservation_approach_vehicle_ids.discard(vehicle_id)
            self.crossing_authorized_vehicle_ids.discard(vehicle_id)
            self.sumo_native_arbitration_vehicle_ids.discard(vehicle_id)
            self.sumo_native_ungranted_vehicle_ids.discard(vehicle_id)
            self.sumo_native_delegated_at.pop(vehicle_id, None)
            self.sumo_native_reacquired_vehicle_ids.discard(vehicle_id)
            self.reservation_replan_wait_vehicle_ids.discard(vehicle_id)
            self.reservation_replan_not_before.pop(vehicle_id, None)
            self.sumo_native_clearance_vehicle_ids.discard(vehicle_id)
            self.sumo_native_deferred_vehicle_ids.discard(vehicle_id)
            self.sumo_native_safe_open_since.pop(vehicle_id, None)
            self.native_hdv_stop_since.pop(vehicle_id, None)
            self.native_hdv_service_vehicle_ids.discard(vehicle_id)
            self.native_hdv_service_activated_at.pop(vehicle_id, None)
            self.native_hdv_service_wait_vehicle_ids.discard(vehicle_id)
            self.native_hdv_service_recovery_vehicle_ids.discard(vehicle_id)
            self.native_hdv_service_recovery_remaining_by_vehicle.pop(vehicle_id, None)
            self.native_hdv_service_recovery_deferred_hdv_ids.discard(vehicle_id)
        self.request_manager.remove_departed_or_passed(
            active_vehicle_ids=active_ids,
            passed_target_vehicle_ids=passed_ids,
        )
        inside_ids = {
            state.vehicle_id for state in vehicle_states if state.inside_target_junction
        }
        self.request_manager.remove_inside_conflict_zone(inside_ids)
        for state in vehicle_states:
            if state.vehicle_type == "ICV" and state.inside_target_junction:
                self._advance_native_hdv_service_recovery_batch(
                    state=state,
                    simulation_time=simulation_time,
                )
                authorized_handoff = (
                    self._handoff_authorized_native_arbitration_on_entry(state)
                )
                grant = self.grant_manager.active_grant_for(
                    state.vehicle_id, simulation_time
                )
                previously_authorized = bool(
                    authorized_handoff
                    or state.vehicle_id in self.crossing_authorized_vehicle_ids
                    or state.vehicle_id in self.execution_right_vehicle_ids
                )
                native_fallback_crossing = bool(
                    self._ungranted_icv_sumo_native_enabled()
                    and self.previous_control_modes.get(state.vehicle_id)
                    is ControlMode.SUMO_NATIVE
                )
                if (
                    not authorized_handoff
                    and native_fallback_crossing
                    and state.vehicle_id not in self.sumo_native_clearance_vehicle_ids
                ):
                    # SUMO admitted this ungranted ICV through a legal native
                    # gap. Retain only its junction-clearing right so it cannot
                    # be stopped again on an internal lane.
                    self.sumo_native_clearance_vehicle_ids.add(state.vehicle_id)
                    self.sumo_native_clearance_entry_count += 1
                if previously_authorized:
                    self.execution_right_vehicle_ids.add(state.vehicle_id)
                elif not native_fallback_crossing:
                    # An active future reservation is not stop-line authority.
                    # If a denied WAIT vehicle overshoots, retain SUMO's full
                    # junction arbitration while it clears and expose the
                    # violation to the hard acceptance gate.
                    if state.vehicle_id not in self.unauthorized_inside_vehicle_ids:
                        self.hard_counters["unauthorized_stopline_crossing_count"] += 1
                        self.unauthorized_inside_vehicle_ids.add(state.vehicle_id)
                    self.sumo_native_clearance_vehicle_ids.add(state.vehicle_id)
                    self.sumo_native_ungranted_vehicle_ids.add(state.vehicle_id)
                    self.sumo_native_clearance_entry_count += 1
                if grant is not None:
                    self.grant_to_enter_times.append(
                        max(0.0, simulation_time - grant.issued_time)
                    )
                    self.grant_wait_durations.append(
                        max(0.0, simulation_time - grant.issued_time)
                    )
                    self.grant_manager.consume(state.vehicle_id, simulation_time)
                    self.grant_consumed_count += 1
        for state in vehicle_states:
            if state.vehicle_type != "ICV":
                continue
            if state.vehicle_id in self.execution_right_vehicle_ids:
                continue
            if state.inside_target_junction:
                continue
            if not _inside_control_zone(state, self.movement_map, self.rule_config):
                continue
            request = self._request_from_state(state, simulation_time)
            self.request_manager.submit(vehicle_type="ICV", request=request)
            self.rows["icv_requests"].append(
                {
                    "simulation_time": simulation_time,
                    "vehicle_id": state.vehicle_id,
                    "movement_id": state.movement_id,
                    "approach": state.approach,
                    "turn": state.turn,
                    "lane_id": state.lane_id,
                    "distance_to_stop_line": request.distance_to_stop_line,
                    "speed": request.speed,
                    "request_time": request.request_time,
                    "waiting_time": request.waiting_time,
                    "service_age": request.service_age_at(simulation_time),
                    "estimated_arrival_time": request.estimated_arrival_time,
                    "downstream_available": request.downstream_available,
                    "inside_conflict_zone": request.inside_conflict_zone,
                    "previous_grant_id": request.previous_grant_id,
                    "request_status": "active",
                }
            )

    def decide_roadside(
        self, simulation_time: float, *, libsumo: Any | None = None
    ) -> None:
        if (
            simulation_time - self.roadside.last_decision_time + 1e-9
            < self.timing.roadside_decision_interval
        ):
            return
        self.roadside.last_decision_time = simulation_time
        self.safe_gap_override_vehicle_ids.clear()
        self.safe_gap_diagnostics_by_vehicle.clear()
        self.safe_gap_non_displaceable_ids_by_vehicle.clear()
        self.sumo_native_deferred_vehicle_ids.clear()
        self.phase_decision_count += 1
        self._update_native_hdv_service_protection(simulation_time)
        self._release_expired_reservation_replan_waits(simulation_time)
        active_requests = self.request_manager.active_requests()
        self._release_exhausted_control_wait_budgets(active_requests, simulation_time)
        self._reacquire_waiting_native_handoff(active_requests, simulation_time)
        priority_boost_age = float(
            self.rule_config["grant"].get("maximum_wait_before_priority_boost", 20.0)
        )
        stopped_speed_threshold = float(
            self.rule_config.get("metrics", {}).get("stopped_speed_threshold", 0.1)
        )
        overdue_requests = [
            request
            for request in active_requests
            if request.vehicle_id not in self.sumo_native_ungranted_vehicle_ids
            # Request age starts at the perception boundary, so it is not wait
            # time.  Treating it as wait time preempted normally moving ICVs
            # just before their slot and created revoke/reissue oscillations.
            if float(request.waiting_time) >= priority_boost_age
            or (
                float(request.speed) <= stopped_speed_threshold + 1.0e-9
                and simulation_time - float(request.request_time) >= priority_boost_age
            )
        ]
        protected_request = min(
            overdue_requests,
            key=lambda request: (float(request.request_time), request.vehicle_id),
            default=None,
        )
        if (
            self.coordination_mode == "spatiotemporal_reservation"
            and protected_request is not None
        ):
            self.protected_request_vehicle_id = protected_request.vehicle_id
            self.protected_request_movement_id = protected_request.movement_id
            self.protected_request_age = max(
                0.0, simulation_time - float(protected_request.request_time)
            )
        else:
            self.protected_request_vehicle_id = ""
            self.protected_request_movement_id = ""
            self.protected_request_age = 0.0
        selected_reservation_candidate_id = ""
        reservation_candidate_features: dict[str, tuple[float, ...]] = {}
        reservation_candidate_mask: dict[str, bool] = {}
        reservation_candidate_plans: dict[str, list[dict[str, Any]]] = {}
        reservation_model_scores: dict[str, float] = {}
        reservation_model_risks: dict[str, float | None] = {}
        reservation_selection_source = "configured_reservation_ordering"
        reservation_model_error = ""
        no_regret_deferred_vehicle_ids: tuple[str, ...] = ()
        occupied_movements = {
            state.movement_id
            for state in self.state_by_vehicle.values()
            if state.inside_target_junction
            or state.vehicle_id in self.crossing_commitment_vehicle_ids
        }
        hdv_states = self._hdv_states(simulation_time)
        reservation_mode = self.coordination_mode == "spatiotemporal_reservation"
        reservation_enabled = self.coordination_mode in {
            "spatiotemporal_reservation",
            "hybrid_reservation",
        }
        if reservation_enabled:
            self._revalidate_active_reservations_against_fixed_occupancies(
                simulation_time,
                libsumo=libsumo,
            )
            self._reconcile_missed_reservations(simulation_time, libsumo=libsumo)
        clearance_active = (
            simulation_time < self.roadside.clearance_until and not reservation_mode
        )
        candidates = self.candidate_generator.generate(
            requests=active_requests,
            phase_library=self.phase_library,
            hdv_states=hdv_states,
            occupied_movements=occupied_movements,
            current_phase_id=(
                None if reservation_mode else self.roadside.current_phase_id
            ),
            current_phase_age=simulation_time - self.roadside.phase_started_at,
            minimum_hold_time=(
                0.0 if reservation_mode else self.timing.minimum_phase_hold
            ),
            clearance_required=clearance_active,
        )
        self.candidate_counts.append(len(candidates))
        feasible_count = sum(1 for candidate in candidates if candidate.feasible)
        self.feasible_candidate_counts.append(feasible_count)
        rejection_summary = _candidate_rejection_summary(
            candidates,
            active_request_count=len(active_requests),
            clearance_active=clearance_active,
        )
        for candidate in candidates:
            self.rows["candidate_phases"].append(
                {
                    "simulation_time": simulation_time,
                    "phase_id": candidate.phase_id,
                    "movement_ids": _json(candidate.movement_ids),
                    "requested_vehicle_ids": _json(candidate.requested_vehicle_ids),
                    "rejected_vehicle_ids": _json(candidate.rejected_vehicle_ids),
                    "rejection_reasons": _json(candidate.rejection_reasons),
                    "related_hdv_ids": _json(candidate.related_hdv_ids),
                    "occupied_conflict_zones": _json(candidate.occupied_conflict_zones),
                    "downstream_status": _json(candidate.downstream_status),
                    "feasible": candidate.feasible,
                    "normalized_rejection_reasons": _json(
                        _normalized_rejection_reasons(
                            candidate.rejection_reasons.values()
                        )
                    ),
                }
            )
        if clearance_active:
            selected_phase_id = "phase_clearance"
            scores = {candidate.phase_id: 0.0 for candidate in candidates}
            selection_reason = "clearance_active"
            phase_changed = self.roadside.current_phase_id != selected_phase_id
            # Keep the causal Roadside RSSM clock at 1 Hz during mandatory clearance.
            # The hard clearance decision remains authoritative and is never replaced.
            if self.hierarchical_runtime is not None:
                try:
                    runtime_decision = self.hierarchical_runtime.select_roadside(
                        RuntimeRoadsideContext(
                            simulation_time=simulation_time,
                            rule_selected_phase_id=selected_phase_id,
                            candidates=tuple(candidates),
                            requests=tuple(active_requests),
                            hdv_states=tuple(hdv_states),
                            occupied_movements=occupied_movements,
                            current_phase_id=self.roadside.current_phase_id,
                            current_phase_age=simulation_time
                            - self.roadside.phase_started_at,
                            minimum_hold_time=self.timing.minimum_phase_hold,
                            clearance_required=True,
                            vehicle_states=self._perceived_states(),
                        )
                    )
                    self.hierarchical_model_decision_count += 1
                    if runtime_decision.source.startswith("dreamerv3"):
                        self.dreamer_roadside_execution_count += 1
                    if runtime_decision.model_error is not None:
                        self.hierarchical_model_error_count += 1
                except Exception as exc:
                    self.hierarchical_model_error_count += 1
                    self.hierarchical_model_errors.append(
                        {
                            "kind": "roadside_clearance",
                            "simulation_time": simulation_time,
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    )
        else:
            selection = self.phase_selector.select(
                candidates=candidates,
                requests=active_requests,
                current_phase_id=self.roadside.current_phase_id,
                current_phase_age=simulation_time - self.roadside.phase_started_at,
            )
            selected_phase_id = selection.selected_phase_id
            scores = selection.candidate_scores
            selection_reason = selection.selection_reason
            phase_changed = selection.phase_changed
            if self.hierarchical_runtime is not None:
                rule_selected_phase_id = selected_phase_id
                try:
                    runtime_decision = self.hierarchical_runtime.select_roadside(
                        RuntimeRoadsideContext(
                            simulation_time=simulation_time,
                            rule_selected_phase_id=rule_selected_phase_id,
                            candidates=tuple(candidates),
                            requests=tuple(active_requests),
                            hdv_states=tuple(hdv_states),
                            occupied_movements=occupied_movements,
                            current_phase_id=self.roadside.current_phase_id,
                            current_phase_age=simulation_time
                            - self.roadside.phase_started_at,
                            minimum_hold_time=self.timing.minimum_phase_hold,
                            clearance_required=clearance_active,
                            vehicle_states=self._perceived_states(),
                        )
                    )
                    self.hierarchical_model_decision_count += 1
                    if runtime_decision.source.startswith("dreamerv3"):
                        self.dreamer_roadside_execution_count += 1
                    candidate_by_id = {
                        candidate.phase_id: candidate for candidate in candidates
                    }
                    runtime_candidate = candidate_by_id.get(
                        runtime_decision.selected_phase_id
                    )
                    if runtime_decision.model_error is not None:
                        self.hierarchical_model_error_count += 1
                    elif runtime_candidate is None or not runtime_candidate.feasible:
                        self.hard_counters["hierarchical_invalid_phase_count"] += 1
                    else:
                        selected_phase_id = runtime_decision.selected_phase_id
                        selection_reason = runtime_decision.source
                        phase_changed = (
                            selected_phase_id != self.roadside.current_phase_id
                        )
                        if runtime_decision.source.startswith("dreamerv3"):
                            scores = runtime_decision.scores
                except Exception as exc:
                    self.hierarchical_model_error_count += 1
                    self.hierarchical_model_errors.append(
                        {
                            "kind": "roadside",
                            "simulation_time": simulation_time,
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    )
                    selected_phase_id = rule_selected_phase_id
            if (
                not active_requests
                and self.roadside.current_phase_id != "phase_clearance"
            ):
                selected_phase_id = self.roadside.current_phase_id
                selection_reason = "idle_hold_current_service_phase"
                phase_changed = False
            current_age = simulation_time - self.roadside.phase_started_at
            if (
                not reservation_mode
                and selected_phase_id != self.roadside.current_phase_id
                and self.roadside.current_phase_id != "phase_clearance"
                and current_age < self.timing.minimum_phase_hold
            ):
                selected_phase_id = self.roadside.current_phase_id
                selection_reason = "minimum_phase_hold_active"
                phase_changed = False
            if (
                not reservation_mode
                and selected_phase_id != self.roadside.current_phase_id
                and self.roadside.current_phase_id != "phase_clearance"
                and simulation_time - self.roadside.phase_started_at
                < self.timing.minimum_phase_hold
            ):
                self.hard_counters["phase_hold_violation_count"] += 1
            if (
                not reservation_mode
                and selected_phase_id != self.roadside.current_phase_id
                and self.roadside.current_phase_id != "phase_clearance"
                and self.timing.clearance_duration > 0
                and self._phase_transition_requires_clearance(
                    self.roadside.current_phase_id, selected_phase_id
                )
            ):
                selected_phase_id = "phase_clearance"
                selection_reason = "insert_clearance_before_phase_switch"
                self.roadside.clearance_until = (
                    simulation_time + self.timing.clearance_duration
                )
        if selected_phase_id != self.roadside.current_phase_id:
            self.roadside.phase_switch_count += 1
            self.roadside.current_phase_id = selected_phase_id
            self.roadside.phase_started_at = simulation_time
        if reservation_mode:
            active_reservations = self._active_reservation_windows(simulation_time)
            request_candidates = [
                request
                for request in active_requests
                if self.grant_manager.active_grant_for(
                    request.vehicle_id, simulation_time
                )
                is None
                and request.vehicle_id not in self.sumo_native_ungranted_vehicle_ids
                and request.vehicle_id not in self.sumo_native_deferred_vehicle_ids
                and not (
                    request.vehicle_id in self.reservation_replan_wait_vehicle_ids
                    and self._movement_conflicts_protected_native_hdv(
                        request.movement_id,
                        icv_state=self.state_by_vehicle.get(request.vehicle_id),
                    )
                )
                and simulation_time + 1.0e-9
                >= self.reservation_replan_not_before.get(request.vehicle_id, -math.inf)
                and not (
                    protected_request is not None
                    and protected_request.vehicle_id
                    in self.safe_gap_override_vehicle_ids
                    and _movement_conflicts(
                        self.conflict_matrix,
                        request.movement_id,
                        protected_request.movement_id,
                    )
                )
                and not self._reservation_request_has_close_leader(request)
            ]
            rolling_replan_grants: dict[str, Grant] = {}
            rolling_joint_replan = self._rolling_joint_replan_due(
                active_requests, simulation_time
            )
            if rolling_joint_replan:
                rolling_replan_grants = self._rolling_joint_replan_grants(
                    active_requests, simulation_time
                )
                rolling_ids = set(rolling_replan_grants)
                active_reservations = [
                    window
                    for window in active_reservations
                    if window.vehicle_id not in rolling_ids
                ]
                request_by_vehicle = {
                    request.vehicle_id: request for request in active_requests
                }
                existing_candidate_ids = {
                    request.vehicle_id for request in request_candidates
                }
                request_candidates.extend(
                    request_by_vehicle[vehicle_id]
                    for vehicle_id in sorted(rolling_ids)
                    if vehicle_id in request_by_vehicle
                    and vehicle_id not in existing_candidate_ids
                )
            plan_candidates: tuple[ReservationPlanCandidate, ...] = ()
            bypassed_this_decision: dict[str, float | None] = {}
            while request_candidates:
                fixed_occupancies = self._fixed_reservation_occupancies(
                    simulation_time,
                    libsumo=libsumo,
                    requests=request_candidates,
                    include_all_approaching_hdv=bool(
                        self.rule_config.get("integration", {}).get(
                            "reservation_include_all_approaching_hdv", False
                        )
                    ),
                )
                generated_candidates = self.reservation_manager.candidate_plans(
                    requests=request_candidates,
                    simulation_time=simulation_time,
                    active_reservations=active_reservations,
                    fixed_occupancies=fixed_occupancies,
                    maximum_reservations=(
                        max(
                            self.reservation_manager.config.maximum_new_reservations,
                            len(request_candidates),
                        )
                        if rolling_joint_replan
                        else None
                    ),
                )
                plan_candidates, bypass_delays = (
                    self._filter_no_regret_reservation_candidates(
                        requests=request_candidates,
                        candidates=generated_candidates,
                        simulation_time=simulation_time,
                        libsumo=libsumo,
                    )
                )
                if not bypass_delays:
                    break
                bypassed_this_decision.update(bypass_delays)
                bypass_ids = set(bypass_delays)
                self.sumo_native_deferred_vehicle_ids.update(bypass_ids)
                request_candidates = [
                    request
                    for request in request_candidates
                    if request.vehicle_id not in bypass_ids
                ]
            if rolling_joint_replan and rolling_replan_grants:
                plan_candidates = tuple(
                    candidate
                    for candidate in plan_candidates
                    if self._rolling_joint_candidate_is_executable(
                        candidate,
                        rolling_replan_grants=rolling_replan_grants,
                        simulation_time=simulation_time,
                    )
                )
            if bypassed_this_decision:
                new_bypass_ids = set(bypassed_this_decision).difference(
                    self.no_regret_deferred_vehicle_ids_ever
                )
                self.no_regret_deferred_vehicle_ids_ever.update(new_bypass_ids)
                self.sumo_native_deferred_vehicle_ids.update(bypassed_this_decision)
                self.no_regret_deferred_vehicle_count += len(new_bypass_ids)
                self.no_regret_deferred_delays.extend(
                    float(delay)
                    for vehicle_id, delay in bypassed_this_decision.items()
                    if vehicle_id in new_bypass_ids and delay is not None
                )
                no_regret_deferred_vehicle_ids = tuple(sorted(bypassed_this_decision))
            selected_plan_candidate = self._select_configured_reservation_candidate(
                plan_candidates,
                preferred_ordering=(
                    "longest_wait" if protected_request is not None else None
                ),
            )
            (
                selected_plan_candidate,
                reservation_model_scores,
                reservation_model_risks,
                reservation_selection_source,
                reservation_model_error,
            ) = self._runtime_reservation_selection(
                simulation_time, plan_candidates, selected_plan_candidate
            )
            if (
                selected_plan_candidate is not None
                and rolling_joint_replan
                and rolling_replan_grants
                and not self._apply_rolling_joint_replan(
                    selected_plan_candidate,
                    rolling_replan_grants=rolling_replan_grants,
                    simulation_time=simulation_time,
                )
            ):
                selected_plan_candidate = None
                self.rolling_joint_replan_rejected_count += 1
            plan = (
                selected_plan_candidate.plan
                if selected_plan_candidate is not None
                else ReservationPlan((), (), 0.0, 0)
            )
            selected_reservation_candidate_id = (
                selected_plan_candidate.candidate_id
                if selected_plan_candidate is not None
                else ""
            )
            reservation_candidate_features = {
                item.candidate_id: item.feature_vector for item in plan_candidates
            }
            reservation_candidate_mask = {
                item.candidate_id: item.feasible for item in plan_candidates
            }
            reservation_candidate_plans = {
                item.candidate_id: _reservation_plan_rows(item)
                for item in plan_candidates
            }
            grants = self.grant_manager.issue_for_reservations(
                reservations=list(plan.reservations),
                requests=active_requests,
                vehicle_types=self.vehicle_types,
                simulation_time=simulation_time,
                validity_grace_seconds=(
                    self.reservation_manager.config.validity_grace_seconds
                ),
            )
            issued_vehicle_ids = {grant.vehicle_id for grant in grants}
            self.proactive_native_approach_vehicle_ids.difference_update(
                issued_vehicle_ids
            )
            request_by_vehicle = {
                request.vehicle_id: request for request in active_requests
            }
            coordination = self.rule_config.get("coordination", {})
            maximum_proactive_delay = float(
                coordination.get("no_regret_maximum_proactive_delay_seconds", 0.0)
            )
            maximum_proactive_distance = float(
                coordination.get("no_regret_maximum_proactive_distance_m", 40.0)
            )
            minimum_proactive_speed = float(
                coordination.get("no_regret_minimum_speed_mps", 1.0)
            )
            maximum_proactive_wait = float(
                coordination.get("no_regret_maximum_waiting_seconds", 0.5)
            )
            native_approach_until_slot = bool(
                coordination.get("no_regret_native_approach_until_slot", False)
            )
            for reservation in plan.reservations:
                request = request_by_vehicle.get(reservation.vehicle_id)
                if (
                    native_approach_until_slot
                    and reservation.vehicle_id in issued_vehicle_ids
                    and request is not None
                    and reservation.delay_seconds <= maximum_proactive_delay + 1.0e-9
                    and request.distance_to_stop_line
                    <= maximum_proactive_distance + 1.0e-9
                    and request.speed >= minimum_proactive_speed
                    and request.waiting_time <= maximum_proactive_wait + 1.0e-9
                ):
                    self.proactive_native_approach_vehicle_ids.add(
                        reservation.vehicle_id
                    )
            self.reservation_plan_count += 1
            self.reservation_grant_count += len(grants)
            self.reservation_safe_conflicting_pair_count += (
                plan.safe_conflicting_pair_count
            )
            self.reservation_rejected_count += len(plan.rejected_vehicle_ids)
            self.reservation_delays.extend(
                reservation.delay_seconds for reservation in plan.reservations
            )
            selection_reason = (
                f"spatiotemporal_reservation_plan;phase_prior={selected_phase_id}"
            )
            safe_gap_grants = self._issue_safe_gap_insertions(
                requests=active_requests,
                simulation_time=simulation_time,
                libsumo=libsumo,
            )
            if safe_gap_grants:
                grants.extend(safe_gap_grants)
                self.reservation_grant_count += len(safe_gap_grants)
                self.reservation_plan_count += 1
                self.reservation_delays.extend(0.0 for _ in safe_gap_grants)
                selection_reason = (
                    f"{selection_reason};safe_gap_insertions={len(safe_gap_grants)}"
                )
            rejection_summary["grant_constraint"] += len(plan.rejected_vehicle_ids)
        else:
            selected_phase = self.phase_lookup[selected_phase_id]
            grantable_requests, grant_constraint_count = (
                self._requests_without_active_grant_conflict(
                    active_requests, simulation_time
                )
            )
            rejection_summary["grant_constraint"] += grant_constraint_count
            grants = self.grant_manager.issue_for_phase(
                phase=selected_phase,
                requests=grantable_requests,
                vehicle_types=self.vehicle_types,
                simulation_time=simulation_time,
            )
            if self.coordination_mode == "hybrid_reservation":
                self._stamp_phase_grant_windows(
                    grants, active_requests, simulation_time
                )
                plan_candidates = self._opportunistic_reservation_candidates(
                    selected_phase=selected_phase,
                    active_requests=active_requests,
                    simulation_time=simulation_time,
                )
                selected_plan_candidate = self._select_configured_reservation_candidate(
                    plan_candidates
                )
                (
                    selected_plan_candidate,
                    reservation_model_scores,
                    reservation_model_risks,
                    reservation_selection_source,
                    reservation_model_error,
                ) = self._runtime_reservation_selection(
                    simulation_time, plan_candidates, selected_plan_candidate
                )
                selected_reservation_candidate_id = (
                    selected_plan_candidate.candidate_id
                    if selected_plan_candidate is not None
                    else ""
                )
                reservation_candidate_features = {
                    item.candidate_id: item.feature_vector for item in plan_candidates
                }
                reservation_candidate_mask = {
                    item.candidate_id: item.feasible for item in plan_candidates
                }
                reservation_candidate_plans = {
                    item.candidate_id: _reservation_plan_rows(item)
                    for item in plan_candidates
                }
                extra_grants, rejected_count, safe_pair_count, delays = (
                    self._issue_opportunistic_reservations(
                        selected_phase=selected_phase,
                        active_requests=active_requests,
                        simulation_time=simulation_time,
                        plan=(
                            selected_plan_candidate.plan
                            if selected_plan_candidate is not None
                            else ReservationPlan((), (), 0.0, 0)
                        ),
                    )
                )
                grants.extend(extra_grants)
                self.reservation_plan_count += int(
                    selected_phase_id != "phase_clearance"
                )
                self.reservation_grant_count += len(extra_grants)
                self.reservation_safe_conflicting_pair_count += safe_pair_count
                self.reservation_rejected_count += rejected_count
                self.reservation_delays.extend(delays)
                rejection_summary["grant_constraint"] += rejected_count
                if extra_grants:
                    selection_reason = (
                        f"{selection_reason};opportunistic_reservations="
                        f"{len(extra_grants)}"
                    )
        if selected_reservation_candidate_id:
            self.reservation_candidate_selection_counts[
                selected_reservation_candidate_id
            ] += 1
        if selected_phase_id == "phase_clearance" and not reservation_mode:
            self.clearance_decision_count += 1
        if grants:
            self.granting_decision_count += 1
            self.maximum_grants_per_decision = max(
                self.maximum_grants_per_decision, len(grants)
            )
        if len(grants) > 1:
            self.parallel_grant_decision_count += 1
        if len({grant.movement_id for grant in grants}) > 1:
            self.multi_movement_grant_decision_count += 1
        if selected_phase_id == "phase_clearance" and grants and not reservation_mode:
            self.hard_counters["clearance_violation_count"] += len(grants)
        if reservation_mode:
            self._stabilize_active_reservations(simulation_time)
        self.grant_issued_count += len(grants)
        for grant in grants:
            if self.vehicle_types.get(grant.vehicle_id) == "HDV":
                self.hard_counters["hdv_received_icv_grant_count"] += 1
            if self.vehicle_types.get(grant.vehicle_id) != "ICV":
                self.hard_counters["invalid_grant_count"] += 1
            self.rows["grant_log"].append(
                {"simulation_time": simulation_time, **grant.to_dict()}
            )
        self._count_grant_consistency(simulation_time)
        self.rows["phase_decisions"].append(
            {
                "simulation_time": simulation_time,
                "selected_phase_id": selected_phase_id,
                "candidate_scores": _json(scores),
                "selection_reason": selection_reason,
                "current_phase_age": simulation_time - self.roadside.phase_started_at,
                "phase_changed": phase_changed,
                "grant_count": len(grants),
                "candidate_count": len(candidates),
                "feasible_candidate_count": feasible_count,
                "infeasible_candidate_count": len(candidates) - feasible_count,
                "rejection_reasons": _json(rejection_summary),
                "selected_reservation_candidate_id": selected_reservation_candidate_id,
                "reservation_candidate_features": _json(reservation_candidate_features),
                "reservation_candidate_mask": _json(reservation_candidate_mask),
                "reservation_candidate_plans": _json(reservation_candidate_plans),
                "reservation_model_scores": _json(reservation_model_scores),
                "reservation_model_risks": _json(reservation_model_risks),
                "reservation_selection_source": reservation_selection_source,
                "reservation_model_error": reservation_model_error,
                "protected_request_vehicle_id": (
                    protected_request.vehicle_id if protected_request else ""
                ),
                "protected_request_age": (
                    simulation_time - float(protected_request.request_time)
                    if protected_request
                    else 0.0
                ),
                "no_regret_deferred_vehicle_ids": _json(no_regret_deferred_vehicle_ids),
            }
        )

    def decide_vehicles(
        self, simulation_time: float, *, libsumo: Any | None = None
    ) -> None:
        self._current_hdv_decision_rows = []
        self._current_control_rows = []
        for hdv_state in self._hdv_states(simulation_time):
            state = self.state_by_vehicle[hdv_state.vehicle_id]
            decision = self.hdv_policy.decide(
                hdv_state, self._other_hdv_states(hdv_state, simulation_time)
            )
            if (
                not hdv_state.emergency_priority
                and not hdv_state.inside_conflict_zone
                and decision.action == "PROCEED"
                and any(
                    other.emergency_priority
                    and other.movement_id
                    in conflicting_movements(
                        self.conflict_matrix, hdv_state.movement_id
                    )
                    and other.distance_to_conflict_zone
                    <= self.hdv_rule_config.approach_detection_distance
                    for other in self._other_hdv_states(hdv_state, simulation_time)
                )
            ):
                self.hard_counters["emergency_priority_violation_count"] += 1
            self.hdv_action_counts[decision.action] += 1
            row = {
                "simulation_time": simulation_time,
                "vehicle_id": state.vehicle_id,
                "movement_id": state.movement_id,
                "current_action": decision.action,
                "reason_code": decision.reason_code,
                "conflicting_vehicle_ids": _json(decision.conflicting_vehicle_ids),
                "conflict_zones": _json(decision.target_conflict_zones),
                "distance_to_stop_line": hdv_state.distance_to_stop_line,
                "inside_conflict_zone": hdv_state.inside_conflict_zone,
                "downstream_available": hdv_state.downstream_available,
                "rule_trace": _json(decision.rule_trace),
            }
            self.rows["hdv_rule_decisions"].append(row)
            self._current_hdv_decision_rows.append(row)
        for state in sorted(
            self.state_by_vehicle.values(), key=lambda item: item.vehicle_id
        ):
            if state.vehicle_type != "ICV":
                continue
            if not (
                state.vehicle_id in self.request_manager.requests
                or state.vehicle_id in self.execution_right_vehicle_ids
                or state.inside_target_junction
            ):
                continue
            self._handoff_authorized_native_arbitration_on_entry(state)
            request = self.request_manager.get(
                state.vehicle_id
            ) or self._request_from_state(state, simulation_time)
            grant = self.grant_manager.active_grant_for(
                state.vehicle_id, simulation_time
            )
            native_hdv_service_hold = self._native_hdv_service_holds_icv(state)
            native_ungranted_execution = bool(
                grant is None
                and self._ungranted_icv_sumo_native_enabled()
                and state.vehicle_id in self.sumo_native_ungranted_vehicle_ids
                and not native_hdv_service_hold
            )
            native_ungranted_approach_allowed = bool(
                grant is None
                and self._ungranted_icv_sumo_native_enabled()
                and self._ungranted_icv_native_approach_allowed(state)
            )
            execution_right = state.vehicle_id in self.execution_right_vehicle_ids
            startup_entry_right = bool(
                self.reservation_entry_right_until.get(state.vehicle_id, -math.inf)
                > simulation_time
            )
            retained_entry_right = execution_right or startup_entry_right
            if state.inside_target_junction and not execution_right and grant is None:
                native_fallback_crossing = bool(
                    self._ungranted_icv_sumo_native_enabled()
                    and (
                        self.previous_control_modes.get(state.vehicle_id)
                        is ControlMode.SUMO_NATIVE
                        or state.vehicle_id in self.sumo_native_clearance_vehicle_ids
                    )
                )
                if native_fallback_crossing:
                    self.sumo_native_ungranted_crossing_count += 1
                    self.sumo_native_ungranted_vehicle_ids.add(state.vehicle_id)
                    native_ungranted_execution = True
                elif state.vehicle_id not in self.unauthorized_inside_vehicle_ids:
                    self.hard_counters["unauthorized_stopline_crossing_count"] += 1
                    self.unauthorized_inside_vehicle_ids.add(state.vehicle_id)
                if not native_fallback_crossing:
                    execution_right = True
                    self.execution_right_vehicle_ids.add(state.vehicle_id)
            context = self._safety_context_for(
                state, libsumo=libsumo, simulation_time=simulation_time
            )
            tactical = (
                TacticalDecision(
                    tactical_action=TacticalAction.ENTER,
                    reason_code="execution_right_retained",
                    safety_checks={"execution_right": True},
                    grant_remaining_time=0.0,
                    conflicting_vehicle_ids=(),
                    downstream_available=True,
                )
                if retained_entry_right or state.inside_target_junction
                else self.tactical_policy.decide(
                    request=request,
                    grant=grant,
                    simulation_time=simulation_time,
                    context=context,
                )
            )
            safety = (
                SafetyDecision(
                    allowed=True,
                    failed_checks=(),
                    conflicting_vehicle_ids=(),
                    conflict_zones=(),
                    override_action=None,
                    decision_trace=("execution_right_retained",),
                )
                if retained_entry_right or state.inside_target_junction
                else self.safety_gate.evaluate(
                    request=request,
                    grant=grant,
                    simulation_time=simulation_time,
                    context=context,
                )
            )
            grant_valid = (
                retained_entry_right
                or state.inside_target_junction
                or self.grant_manager.g_i(state.vehicle_id, simulation_time) == 1
            )
            immediate_entry_safety = safety
            immediate_entry_context = context
            if not state.inside_target_junction:
                immediate_entry_context = self._safety_context_for(
                    state,
                    libsumo=libsumo,
                    simulation_time=simulation_time,
                    immediate_entry_prediction=True,
                )
                immediate_entry_safety = self._immediate_entry_safety_decision(
                    request=request,
                    context=immediate_entry_context,
                    simulation_time=simulation_time,
                )
            if (
                startup_entry_right
                and not execution_right
                and self._release_startup_entry_latch_for_rolling_safety(
                    state=state,
                    context=immediate_entry_context,
                    safety=immediate_entry_safety,
                )
            ):
                startup_entry_right = False
                retained_entry_right = False
                tactical = self.tactical_policy.decide(
                    request=request,
                    grant=grant,
                    simulation_time=simulation_time,
                    context=context,
                )
                safety = self.safety_gate.evaluate(
                    request=request,
                    grant=grant,
                    simulation_time=simulation_time,
                    context=context,
                )
                grant_valid = (
                    self.grant_manager.g_i(state.vehicle_id, simulation_time) == 1
                )
            unavoidable_icv_conflict_vehicle_ids = (
                _unavoidable_icv_conflict_vehicle_ids(
                    immediate_entry_context.conflicting_vehicle_ids,
                    state_by_vehicle=self.state_by_vehicle,
                    crossing_commitment_vehicle_ids=(
                        self.crossing_commitment_vehicle_ids
                    ),
                    execution_right_vehicle_ids=(self.execution_right_vehicle_ids),
                    crossing_authorized_vehicle_ids=(
                        self.crossing_authorized_vehicle_ids
                    ),
                    rule_config=self.rule_config,
                )
            )
            physical_hdv_conflict_vehicle_ids = _physical_hdv_conflict_vehicle_ids(
                immediate_entry_context.conflicting_vehicle_ids,
                state_by_vehicle=self.state_by_vehicle,
                rule_config=self.rule_config,
            )
            ungranted_conflicting_icv_yield = bool(
                grant is None
                and not retained_entry_right
                and self._ungranted_conflicting_icv_yield_required(
                    state,
                    unavoidable_icv_conflict_vehicle_ids,
                )
            )
            ungranted_conflicting_hdv_yield = bool(
                grant is None
                and not retained_entry_right
                and self._ungranted_conflicting_hdv_yield_required(
                    state,
                    physical_hdv_conflict_vehicle_ids,
                )
            )
            if ungranted_conflicting_icv_yield or ungranted_conflicting_hdv_yield:
                # A previous native handoff must not bypass a newly observed
                # physical conflict while a comfortable stop remains possible.
                self.sumo_native_ungranted_vehicle_ids.discard(state.vehicle_id)
                self.sumo_native_delegated_at.pop(state.vehicle_id, None)
                native_ungranted_execution = False
            verified_native_gap_release = bool(
                not native_hdv_service_hold
                and self._release_verified_native_gap(
                    state=state,
                    request=request,
                    grant=grant,
                    context=immediate_entry_context,
                    immediate_safety=immediate_entry_safety,
                    simulation_time=simulation_time,
                )
            )
            reservation_slot_open = self._reservation_slot_command_open(
                grant,
                state,
                simulation_time,
            )
            scheduled_slot_verified = self._reservation_entry_gap_is_verified(
                request=request,
                grant=grant,
                slot_open=reservation_slot_open,
                context=immediate_entry_context,
                safety=immediate_entry_safety,
                simulation_time=simulation_time,
            )
            sumo_native_arbitration = self._sumo_native_arbitration_active(
                state=state,
                grant=grant,
                simulation_time=simulation_time,
            )
            if sumo_native_arbitration:
                sumo_native_arbitration = not (
                    self._revoke_stoppable_native_arbitration_for_icv_conflict(
                        state=state,
                        context=immediate_entry_context,
                    )
                )
            verified_controlled_gap = bool(
                not native_hdv_service_hold
                and (
                    verified_native_gap_release
                    or scheduled_slot_verified
                    or (
                        state.vehicle_id in self.safe_gap_override_vehicle_ids
                        and immediate_entry_safety.allowed
                        and self._robust_icv_gap_margin_satisfied(
                            immediate_entry_context
                        )
                        and self._native_hdv_priority_allows_controlled_entry(
                            immediate_entry_context
                        )
                        and request.downstream_available
                        and immediate_entry_context.downstream_available
                    )
                )
            )
            if verified_controlled_gap:
                if sumo_native_arbitration:
                    self.sumo_native_safe_handoff_count += 1
                self.sumo_native_arbitration_vehicle_ids.discard(state.vehicle_id)
                self.sumo_native_safe_open_since.pop(state.vehicle_id, None)
                self.safe_gap_direct_control_vehicle_ids.add(state.vehicle_id)
                sumo_native_arbitration = False
                reservation_slot_open = True
                context = immediate_entry_context
                safety = self._verified_controlled_gap_safety_decision(
                    request=request,
                    context=immediate_entry_context,
                    safety=immediate_entry_safety,
                )
                tactical = TacticalDecision(
                    tactical_action=TacticalAction.ENTER,
                    reason_code="verified_safe_gap_direct_control",
                    safety_checks={"verified_safe_gap": True},
                    grant_remaining_time=max(
                        0.0,
                        float(grant.valid_until) - simulation_time
                        if grant is not None
                        else 0.0,
                    ),
                    conflicting_vehicle_ids=(),
                    downstream_available=request.downstream_available,
                )
            if (
                not verified_controlled_gap
                and not sumo_native_arbitration
                and not native_hdv_service_hold
                and self._authorized_sumo_native_arbitration_allowed(
                    request=request,
                    grant=grant,
                    context=context,
                    immediate_context=immediate_entry_context,
                    safety=immediate_entry_safety,
                    slot_open=reservation_slot_open,
                )
            ):
                self.sumo_native_arbitration_vehicle_ids.add(state.vehicle_id)
                self.sumo_native_arbitration_count += 1
                sumo_native_arbitration = True
            sumo_native_safe_open_duration = 0.0
            if sumo_native_arbitration:
                sumo_native_safe_open_duration = (
                    self._update_sumo_native_safe_open_duration(
                        state=state,
                        grant=grant,
                        simulation_time=simulation_time,
                        slot_open=reservation_slot_open,
                        safety=safety,
                        immediate_entry_safety=immediate_entry_safety,
                        immediate_entry_context=immediate_entry_context,
                    )
                )
                if self._sumo_native_safe_handoff_ready(
                    state=state,
                    grant=grant,
                    simulation_time=simulation_time,
                    slot_open=reservation_slot_open,
                    safe_open_duration=sumo_native_safe_open_duration,
                ) and self._retime_native_safe_handoff(
                    state=state,
                    request=request,
                    grant=grant,
                    simulation_time=simulation_time,
                ):
                    self.sumo_native_arbitration_vehicle_ids.discard(state.vehicle_id)
                    self.sumo_native_safe_open_since.pop(state.vehicle_id, None)
                    self.sumo_native_safe_handoff_count += 1
                    sumo_native_arbitration = False
                    reservation_slot_open = True
                    context = immediate_entry_context
                    safety = immediate_entry_safety
                    tactical = TacticalDecision(
                        tactical_action=TacticalAction.ENTER,
                        reason_code="verified_native_gap_handoff",
                        safety_checks={"verified_native_gap": True},
                        grant_remaining_time=max(
                            0.0, float(grant.valid_until) - simulation_time
                        ),
                        conflicting_vehicle_ids=(),
                        downstream_available=request.downstream_available,
                    )
            else:
                self.sumo_native_safe_open_since.pop(state.vehicle_id, None)
            if sumo_native_arbitration and grant is not None:
                self._maintain_sumo_native_grant(
                    state=state,
                    grant=grant,
                    simulation_time=simulation_time,
                )
            proactive_native_approach = bool(
                not retained_entry_right
                and not native_hdv_service_hold
                and not state.inside_target_junction
                and state.vehicle_id in self.proactive_native_approach_vehicle_ids
                and grant is not None
                and grant.phase_id == "reservation_timeline"
                and grant.valid_at(simulation_time)
                and not reservation_slot_open
            )
            reservation_approach_tracking = (
                not retained_entry_right
                and not native_hdv_service_hold
                and not sumo_native_arbitration
                and not proactive_native_approach
                and self._reservation_approach_tracking_allowed(
                    state=state,
                    grant=grant,
                    simulation_time=simulation_time,
                    safety=safety,
                    slot_open=reservation_slot_open,
                    context=immediate_entry_context,
                )
            )
            reservation_slot_hold = bool(
                not retained_entry_right
                and grant is not None
                and grant.phase_id == "reservation_timeline"
                and grant.valid_at(simulation_time)
                and not reservation_slot_open
                and not reservation_approach_tracking
                and not sumo_native_arbitration
                and not proactive_native_approach
            )
            reservation_entry_hold = bool(
                not retained_entry_right
                and grant is not None
                and grant.phase_id == "reservation_timeline"
                and grant.valid_at(simulation_time)
                and reservation_slot_open
                and not verified_controlled_gap
                and not sumo_native_arbitration
            )
            if native_hdv_service_hold:
                decision = ControlDecision(
                    vehicle_id=state.vehicle_id,
                    control_mode=ControlMode.SUMO_WAIT,
                    previous_control_mode=self.previous_control_modes.get(
                        state.vehicle_id
                    ),
                    grant_valid=False,
                    tactical_action=TacticalAction.WAIT,
                    safety_allowed=False,
                    stop_constraint_active=True,
                    transition_reason="native_hdv_service_protection",
                )
            elif sumo_native_arbitration or proactive_native_approach:
                decision = ControlDecision(
                    vehicle_id=state.vehicle_id,
                    control_mode=ControlMode.SUMO_NATIVE,
                    previous_control_mode=self.previous_control_modes.get(
                        state.vehicle_id
                    ),
                    grant_valid=True,
                    tactical_action=TacticalAction.WAIT,
                    safety_allowed=safety.allowed,
                    stop_constraint_active=False,
                    transition_reason=(
                        "authorized_sumo_native_gap_arbitration"
                        if sumo_native_arbitration
                        else "proactive_reservation_native_approach"
                    ),
                )
            elif reservation_approach_tracking:
                decision = ControlDecision(
                    vehicle_id=state.vehicle_id,
                    control_mode=ControlMode.RULE_ENTER,
                    previous_control_mode=self.previous_control_modes.get(
                        state.vehicle_id
                    ),
                    grant_valid=True,
                    tactical_action=tactical.tactical_action,
                    safety_allowed=False,
                    stop_constraint_active=False,
                    transition_reason="reservation_approach_tracking",
                )
            elif reservation_slot_hold:
                decision = ControlDecision(
                    vehicle_id=state.vehicle_id,
                    control_mode=ControlMode.SUMO_WAIT,
                    previous_control_mode=self.previous_control_modes.get(
                        state.vehicle_id
                    ),
                    grant_valid=True,
                    tactical_action=TacticalAction.WAIT,
                    safety_allowed=safety.allowed,
                    stop_constraint_active=True,
                    transition_reason="reservation_slot_not_open",
                )
            elif reservation_entry_hold:
                decision = ControlDecision(
                    vehicle_id=state.vehicle_id,
                    control_mode=ControlMode.SUMO_WAIT,
                    previous_control_mode=self.previous_control_modes.get(
                        state.vehicle_id
                    ),
                    grant_valid=True,
                    tactical_action=TacticalAction.WAIT,
                    safety_allowed=False,
                    stop_constraint_active=True,
                    transition_reason="reservation_entry_gap_not_verified",
                )
            elif ungranted_conflicting_icv_yield:
                decision = ControlDecision(
                    vehicle_id=state.vehicle_id,
                    control_mode=ControlMode.SUMO_WAIT,
                    previous_control_mode=self.previous_control_modes.get(
                        state.vehicle_id
                    ),
                    grant_valid=False,
                    tactical_action=TacticalAction.WAIT,
                    safety_allowed=False,
                    stop_constraint_active=True,
                    transition_reason="ungranted_conflicting_icv_controlled_yield",
                )
                self.ungranted_icv_conflict_yield_step_count += 1
                self.ungranted_icv_conflict_yield_vehicle_ids.add(state.vehicle_id)
            elif ungranted_conflicting_hdv_yield:
                decision = ControlDecision(
                    vehicle_id=state.vehicle_id,
                    control_mode=ControlMode.SUMO_WAIT,
                    previous_control_mode=self.previous_control_modes.get(
                        state.vehicle_id
                    ),
                    grant_valid=False,
                    tactical_action=TacticalAction.WAIT,
                    safety_allowed=False,
                    stop_constraint_active=True,
                    transition_reason="ungranted_conflicting_hdv_safety_hold",
                )
                self.ungranted_hdv_conflict_yield_step_count += 1
                self.ungranted_hdv_conflict_yield_vehicle_ids.add(state.vehicle_id)
            elif (
                state.vehicle_id in self.reservation_replan_wait_vehicle_ids
                and not state.inside_target_junction
            ):
                decision = ControlDecision(
                    vehicle_id=state.vehicle_id,
                    control_mode=ControlMode.SUMO_WAIT,
                    previous_control_mode=self.previous_control_modes.get(
                        state.vehicle_id
                    ),
                    grant_valid=False,
                    tactical_action=TacticalAction.WAIT,
                    safety_allowed=False,
                    stop_constraint_active=True,
                    transition_reason="reservation_atomic_replan_wait",
                )
            else:
                decision = self.icv_gate.decide(
                    vehicle_id=state.vehicle_id,
                    grant_valid=grant_valid,
                    tactical_decision=tactical,
                    safety_decision=safety,
                    inside_conflict_zone=state.inside_target_junction,
                    previous_control_mode=self.previous_control_modes.get(
                        state.vehicle_id
                    ),
                )
            if native_ungranted_execution and native_ungranted_approach_allowed:
                decision = ControlDecision(
                    vehicle_id=state.vehicle_id,
                    control_mode=ControlMode.SUMO_NATIVE,
                    previous_control_mode=self.previous_control_modes.get(
                        state.vehicle_id
                    ),
                    grant_valid=False,
                    tactical_action=None,
                    safety_allowed=False,
                    stop_constraint_active=False,
                    transition_reason="g_i_zero_sumo_native_execution",
                )
                self.sumo_native_ungranted_step_count += 1
            elif (
                not grant_valid
                and not state.inside_target_junction
                and self._ungranted_icv_sumo_native_enabled()
                and state.vehicle_id not in self.reservation_replan_wait_vehicle_ids
                and not native_hdv_service_hold
                and not ungranted_conflicting_icv_yield
                and not ungranted_conflicting_hdv_yield
                and native_ungranted_approach_allowed
            ):
                decision = ControlDecision(
                    vehicle_id=state.vehicle_id,
                    control_mode=ControlMode.SUMO_NATIVE,
                    previous_control_mode=self.previous_control_modes.get(
                        state.vehicle_id
                    ),
                    grant_valid=False,
                    tactical_action=None,
                    safety_allowed=False,
                    stop_constraint_active=False,
                    transition_reason="g_i_zero_sumo_native_fallback",
                )
                self.sumo_native_ungranted_step_count += 1
            elif (
                not grant_valid
                and not state.inside_target_junction
                and self._ungranted_icv_sumo_native_enabled()
                and not native_ungranted_approach_allowed
                and state.vehicle_id not in self.reservation_replan_wait_vehicle_ids
                and not native_hdv_service_hold
                and not ungranted_conflicting_icv_yield
                and not ungranted_conflicting_hdv_yield
            ):
                decision = ControlDecision(
                    vehicle_id=state.vehicle_id,
                    control_mode=ControlMode.SUMO_WAIT,
                    previous_control_mode=self.previous_control_modes.get(
                        state.vehicle_id
                    ),
                    grant_valid=False,
                    tactical_action=TacticalAction.WAIT,
                    safety_allowed=False,
                    stop_constraint_active=True,
                    transition_reason="g_i_zero_last_safe_stop_envelope",
                )
                self.ungranted_native_last_safe_stop_step_count += 1
                self.ungranted_native_last_safe_stop_vehicle_ids.add(state.vehicle_id)
            elif grant_valid:
                self.sumo_native_ungranted_vehicle_ids.discard(state.vehicle_id)
                self.sumo_native_delegated_at.pop(state.vehicle_id, None)
                self.reservation_replan_wait_vehicle_ids.discard(state.vehicle_id)
                self.reservation_replan_not_before.pop(state.vehicle_id, None)
            if (
                self.hierarchical_runtime is not None
                and decision.control_mode is not ControlMode.SUMO_NATIVE
                and not native_hdv_service_hold
                and not sumo_native_arbitration
                and not reservation_approach_tracking
                and not reservation_slot_hold
                and not reservation_entry_hold
            ):
                try:
                    runtime_decision = self.hierarchical_runtime.select_vehicle(
                        RuntimeVehicleContext(
                            simulation_time=simulation_time,
                            state=state,
                            rule_control_mode=decision.control_mode.value,
                            request=request,
                            grant=grant,
                            execution_right=(
                                retained_entry_right or state.inside_target_junction
                            ),
                            safety_context=context,
                            current_states=self._perceived_states(),
                            leader_id=self._longitudinal_leader_info(state)[0],
                            leader_gap=self._longitudinal_leader_info(state)[1],
                            leader_speed=(
                                self.state_by_vehicle[
                                    self._longitudinal_leader_info(state)[0]
                                ].speed
                                if self._longitudinal_leader_info(state)[0]
                                in self.state_by_vehicle
                                else None
                            ),
                            current_phase_age=max(
                                0.0, simulation_time - self.roadside.phase_started_at
                            ),
                        )
                    )
                    self.hierarchical_model_decision_count += 1
                    if runtime_decision.source.startswith("dreamerv3"):
                        self.dreamer_vehicle_decision_count += 1
                    if runtime_decision.model_error is not None:
                        self.hierarchical_model_error_count += 1
                    elif (
                        runtime_decision.executed_control_mode
                        == ControlMode.DREAMER_ENTER.value
                    ):
                        tactical = TacticalDecision(
                            tactical_action=TacticalAction.ENTER,
                            reason_code=runtime_decision.source,
                            safety_checks={"hierarchical_runtime": True},
                            grant_remaining_time=max(
                                0.0,
                                (grant.valid_until - simulation_time) if grant else 0.0,
                            ),
                            conflicting_vehicle_ids=(),
                            downstream_available=request.downstream_available,
                        )
                        safety = self.safety_gate.evaluate(
                            request=request,
                            grant=grant,
                            simulation_time=simulation_time,
                            context=context,
                        )
                        decision = self.icv_gate.decide(
                            vehicle_id=state.vehicle_id,
                            grant_valid=grant_valid,
                            tactical_decision=tactical,
                            safety_decision=safety,
                            inside_conflict_zone=state.inside_target_junction,
                            previous_control_mode=self.previous_control_modes.get(
                                state.vehicle_id
                            ),
                            enter_control_mode=ControlMode.DREAMER_ENTER,
                            motion_action=runtime_decision.motion_action,
                        )
                    elif (
                        runtime_decision.executed_control_mode
                        == ControlMode.SUMO_WAIT.value
                    ):
                        tactical = TacticalDecision(
                            tactical_action=(
                                TacticalAction(runtime_decision.tactical_action)
                                if runtime_decision.tactical_action
                                else TacticalAction.WAIT
                            ),
                            reason_code=runtime_decision.source,
                            safety_checks={"hierarchical_runtime": True},
                            grant_remaining_time=max(
                                0.0,
                                (grant.valid_until - simulation_time) if grant else 0.0,
                            ),
                            conflicting_vehicle_ids=(),
                            downstream_available=request.downstream_available,
                        )
                        safety = runtime_decision.safety_decision or safety
                        decision = self.icv_gate.decide(
                            vehicle_id=state.vehicle_id,
                            grant_valid=grant_valid,
                            tactical_decision=tactical,
                            safety_decision=safety,
                            inside_conflict_zone=state.inside_target_junction,
                            previous_control_mode=self.previous_control_modes.get(
                                state.vehicle_id
                            ),
                        )
                except Exception as exc:
                    self.hierarchical_model_error_count += 1
                    self.hierarchical_model_errors.append(
                        {
                            "kind": "vehicle",
                            "simulation_time": simulation_time,
                            "vehicle_id": state.vehicle_id,
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    )
            if (
                decision.control_mode is ControlMode.DREAMER_ENTER
                and not decision.motion_action
            ):
                self.hierarchical_model_error_count += 1
                decision = self.icv_gate.decide(
                    vehicle_id=state.vehicle_id,
                    grant_valid=grant_valid,
                    tactical_decision=tactical,
                    safety_decision=safety,
                    inside_conflict_zone=state.inside_target_junction,
                    previous_control_mode=ControlMode.RULE_ENTER,
                )
            if self._release_recoverable_entry_latch(state, decision):
                startup_entry_right = False
                retained_entry_right = execution_right
            if (
                state.inside_target_junction
                and self.previous_control_modes.get(state.vehicle_id)
                in ENTER_CONTROL_MODES
                and decision.control_mode == ControlMode.SUMO_WAIT
            ):
                self.hard_counters["inside_vehicle_returned_to_wait_count"] += 1
            if reservation_approach_tracking:
                self.reservation_approach_vehicle_ids.add(state.vehicle_id)
            else:
                self.reservation_approach_vehicle_ids.discard(state.vehicle_id)
            crossing_authorized = bool(
                retained_entry_right
                or (
                    state.inside_target_junction
                    and state.vehicle_id not in self.sumo_native_clearance_vehicle_ids
                )
                or (
                    decision.control_mode in ENTER_CONTROL_MODES
                    and not reservation_approach_tracking
                    and safety.allowed
                    and (
                        grant is None
                        or grant.phase_id != "reservation_timeline"
                        or reservation_slot_open
                    )
                )
            )
            if crossing_authorized:
                self.crossing_authorized_vehicle_ids.add(state.vehicle_id)
                if (
                    not execution_right
                    and not state.inside_target_junction
                    and grant is not None
                    and grant.valid_at(simulation_time)
                ):
                    reservation_entry_started = bool(
                        grant.phase_id == "reservation_timeline"
                        and reservation_slot_open
                        and not startup_entry_right
                        and decision.control_mode in ENTER_CONTROL_MODES
                        and safety.allowed
                        and self._reservation_startup_latch_allowed(state)
                    )
                    physical_commitment = self._crossing_commitment_required(state)
                    if physical_commitment:
                        self.execution_right_vehicle_ids.add(state.vehicle_id)
                    if reservation_entry_started:
                        # Keep local entry permission long enough to prevent a
                        # one-step slot replan from stopping a starting vehicle.
                        startup_duration = min(
                            3.0,
                            max(
                                0.6,
                                _accelerating_travel_time(
                                    _distance_to_stop_line(state, self.rule_config),
                                    speed=state.speed,
                                    acceleration=2.6,
                                )
                                + 0.4,
                            ),
                        )
                        self.reservation_entry_right_until[state.vehicle_id] = (
                            simulation_time + startup_duration
                        )
                        self.reservation_execution_right_latched_count += 1
                    if physical_commitment:
                        self.crossing_commitment_vehicle_ids.add(state.vehicle_id)
                        self.crossing_commitment_latched_count += 1
            else:
                self.crossing_authorized_vehicle_ids.discard(state.vehicle_id)
            if tactical.tactical_action == TacticalAction.ENTER and not safety.allowed:
                self.enter_safety_denial_count += 1
            if (
                tactical.tactical_action == TacticalAction.ENTER
                and not safety.allowed
                and decision.control_mode in ENTER_CONTROL_MODES
                and crossing_authorized
            ):
                self.hard_counters["safety_gate_bypass_count"] += 1
            if (
                grant is not None
                and not grant.valid_at(simulation_time)
                and decision.control_mode in ENTER_CONTROL_MODES
            ):
                self.hard_counters["expired_grant_enter_count"] += 1
            if (
                self.previous_control_modes.get(state.vehicle_id)
                == ControlMode.SUMO_WAIT
                and decision.control_mode in ENTER_CONTROL_MODES
            ):
                self.wait_to_enter_count += 1
            if (
                self.previous_control_modes.get(state.vehicle_id) in ENTER_CONTROL_MODES
                and decision.control_mode == ControlMode.SUMO_WAIT
            ):
                self.enter_to_wait_count += 1
            self.icv_mode_counts[decision.control_mode.value] += 1
            if (
                decision.control_mode in ENTER_CONTROL_MODES
                and state.inside_target_junction
            ):
                self.execution_right_vehicle_ids.add(state.vehicle_id)
            if state.inside_target_junction:
                self.request_manager.requests.pop(state.vehicle_id, None)
            self.rows["tactical_decisions"].append(
                {
                    "simulation_time": simulation_time,
                    "vehicle_id": state.vehicle_id,
                    "movement_id": state.movement_id,
                    **tactical.to_dict(),
                }
            )
            self.rows["safety_decisions"].append(
                {
                    "simulation_time": simulation_time,
                    "vehicle_id": state.vehicle_id,
                    "allowed": safety.allowed,
                    "failed_checks": _json(safety.failed_checks),
                    "conflicting_vehicle_ids": _json(safety.conflicting_vehicle_ids),
                    "conflict_zones": _json(safety.conflict_zones),
                    "hdv_conflict_vehicle_ids": _json(context.hdv_conflict_vehicle_ids),
                    "ttc": context.ttc,
                    "pet": context.pet,
                    "native_priority_open": context.native_priority_open,
                    "exact_junction_foes_available": (
                        context.exact_junction_foes_available
                    ),
                    "override_action": safety.override_action,
                    "decision_trace": _json(safety.decision_trace),
                }
            )
            # Protection is a scheduling preference, not a virtual red light.
            starvation_guard_blocked = False
            control_row = {
                "simulation_time": simulation_time,
                "vehicle_id": state.vehicle_id,
                "vehicle_type": state.vehicle_type,
                "movement_id": state.movement_id,
                "distance_to_stop_line": request.distance_to_stop_line,
                "speed": state.speed,
                "request_waiting_time": request.waiting_time,
                "leader_id": self._longitudinal_leader_info(state)[0] or "",
                "leader_gap": self._longitudinal_leader_info(state)[1],
                "request_status": "active"
                if request.vehicle_id in self.request_manager.requests
                else "execution_right_or_removed",
                "selected_phase_id": self.roadside.current_phase_id,
                "grant_id": grant.grant_id if grant else "",
                "grant_valid": decision.grant_valid,
                "grant_issued_time": grant.issued_time if grant else None,
                "grant_reserved_entry_time": (
                    grant.reserved_entry_time if grant else None
                ),
                "grant_original_reserved_entry_time": (
                    grant.original_reserved_entry_time if grant else None
                ),
                "grant_retime_count": grant.retime_count if grant else 0,
                "grant_delay_retime_count": (grant.delay_retime_count if grant else 0),
                "grant_advance_retime_count": (
                    grant.advance_retime_count if grant else 0
                ),
                "grant_schedule_shift_seconds": (
                    max(
                        0.0,
                        float(grant.reserved_entry_time)
                        - float(grant.original_reserved_entry_time),
                    )
                    if grant is not None
                    and grant.reserved_entry_time is not None
                    and grant.original_reserved_entry_time is not None
                    else 0.0
                ),
                "tactical_action": (
                    decision.tactical_action.value
                    if decision.tactical_action is not None
                    else ""
                ),
                "control_mode": decision.control_mode.value,
                "previous_control_mode": self.previous_control_modes.get(
                    state.vehicle_id
                ).value
                if self.previous_control_modes.get(state.vehicle_id)
                else "",
                "safety_allowed": decision.safety_allowed,
                "immediate_entry_safe": immediate_entry_safety.allowed,
                "immediate_entry_failed_checks": _json(
                    immediate_entry_safety.failed_checks
                ),
                "immediate_entry_conflicting_vehicle_ids": _json(
                    immediate_entry_context.conflicting_vehicle_ids
                ),
                "immediate_entry_hdv_conflict_vehicle_ids": _json(
                    immediate_entry_context.hdv_conflict_vehicle_ids
                ),
                "immediate_entry_unavoidable_icv_conflict_vehicle_ids": _json(
                    unavoidable_icv_conflict_vehicle_ids
                ),
                "immediate_entry_physical_icv_conflict_vehicle_ids": _json(
                    immediate_entry_context.physical_icv_conflict_vehicle_ids
                ),
                "immediate_entry_physical_hdv_conflict_vehicle_ids": _json(
                    physical_hdv_conflict_vehicle_ids
                ),
                "immediate_entry_hdv_precedence_vehicle_ids": _json(
                    immediate_entry_context.hdv_precedence_vehicle_ids
                ),
                "native_hdv_service_conflict_vehicle_ids": _json(
                    self._protected_native_hdv_conflict_vehicle_ids(
                        state.movement_id,
                        icv_state=state,
                    )
                ),
                "immediate_entry_ttc": immediate_entry_context.ttc,
                "immediate_entry_pet": immediate_entry_context.pet,
                "immediate_entry_native_priority_open": (
                    immediate_entry_context.native_priority_open
                ),
                "immediate_entry_exact_junction_foes_available": (
                    immediate_entry_context.exact_junction_foes_available
                ),
                "safe_gap_status": self.safe_gap_diagnostics_by_vehicle.get(
                    state.vehicle_id, {}
                ).get("status", "not_evaluated"),
                "safe_gap_rejection_reasons": _json(
                    self.safe_gap_diagnostics_by_vehicle.get(state.vehicle_id, {}).get(
                        "rejection_reasons", ()
                    )
                ),
                "safe_gap_conflicting_vehicle_ids": _json(
                    self.safe_gap_diagnostics_by_vehicle.get(state.vehicle_id, {}).get(
                        "conflicting_vehicle_ids", ()
                    )
                ),
                "safe_gap_hdv_conflict_vehicle_ids": _json(
                    self.safe_gap_diagnostics_by_vehicle.get(state.vehicle_id, {}).get(
                        "hdv_conflict_vehicle_ids", ()
                    )
                ),
                "safe_gap_non_displaceable_icv_conflict_vehicle_ids": _json(
                    self.safe_gap_non_displaceable_ids_by_vehicle.get(
                        state.vehicle_id, ()
                    )
                ),
                "immediate_entry_future_schedule_blockers": _json(
                    sorted(
                        getattr(
                            self,
                            "current_joint_safe_gap_reclaim_schedule_blockers_by_vehicle",
                            {},
                        ).get(state.vehicle_id, ())
                    )
                ),
                "service_debt_predecessor_vehicle_ids": _json(
                    sorted(
                        getattr(
                            self,
                            "current_joint_service_debt_predecessors_by_vehicle",
                            {},
                        ).get(state.vehicle_id, ())
                    )
                ),
                "safe_gap_ttc": self.safe_gap_diagnostics_by_vehicle.get(
                    state.vehicle_id, {}
                ).get("ttc"),
                "safe_gap_pet": self.safe_gap_diagnostics_by_vehicle.get(
                    state.vehicle_id, {}
                ).get("pet"),
                "stop_constraint_active": decision.stop_constraint_active,
                "inside_conflict_zone": state.inside_target_junction,
                "transition_reason": decision.transition_reason,
                "reservation_approach_tracking": reservation_approach_tracking,
                "reservation_slot_open": reservation_slot_open,
                "reservation_entry_gap_verified": verified_controlled_gap,
                "sumo_native_arbitration": sumo_native_arbitration,
                "sumo_native_safe_open_duration": (sumo_native_safe_open_duration),
                "crossing_authorized": crossing_authorized,
                "junction_priority_override": False,
                "starvation_guard_blocked": starvation_guard_blocked,
                "starvation_guard_vehicle_id": (
                    self.protected_request_vehicle_id
                    if starvation_guard_blocked
                    else ""
                ),
                "starvation_guard_age": (
                    self.protected_request_age if starvation_guard_blocked else 0.0
                ),
                "motion_action": decision.motion_action or "",
            }
            self.rows["control_modes"].append(control_row)
            self._current_control_rows.append(control_row)
            self.previous_control_modes[state.vehicle_id] = decision.control_mode

    def execute(self, libsumo: Any, simulation_time: float) -> None:
        for vehicle_id in tuple(self.junction_priority_override_vehicle_ids):
            state = self.state_by_vehicle.get(vehicle_id)
            if state is None:
                self.junction_priority_override_vehicle_ids.discard(vehicle_id)
            elif _is_outgoing_or_past_target(state, self.movement_map):
                self._set_icv_junction_priority_override(
                    libsumo, vehicle_id, enabled=False
                )
        hdv_states = {
            state.vehicle_id: state for state in self._hdv_states(simulation_time)
        }
        for row in (
            ()
            if self.hdv_execution_mode == "sumo_native"
            else self._current_hdv_decision_rows
        ):
            vehicle_id = row["vehicle_id"]
            hdv_state = hdv_states.get(vehicle_id)
            if hdv_state is None:
                continue
            decision = HDVDecision(
                action=row["current_action"],
                reason_code=row["reason_code"],
                conflicting_vehicle_ids=tuple(
                    _from_json(row["conflicting_vehicle_ids"])
                ),
                conflicting_movements=tuple(),
                target_conflict_zones=tuple(_from_json(row["conflict_zones"])),
                stop_required=row["current_action"] in {"YIELD", "STOP"},
                rule_trace=tuple(_from_json(row["rule_trace"])),
            )
            if (
                decision.action == "YIELD"
                and hdv_state.distance_to_stop_line
                > _integration_distance(
                    self.rule_config, "hdv_stop_application_distance", 12.0
                )
            ):
                self.hdv_executor.release(libsumo, vehicle_id)
                self.hdv_control_command_count += 1
            else:
                self.hdv_executor.apply(libsumo, hdv_state, decision)
                self.hdv_control_command_count += 1
        before_calls = self.motion_proxy.call_count
        for row in self._current_control_rows:
            vehicle_id = row["vehicle_id"]
            state = self.state_by_vehicle.get(vehicle_id)
            if state is None or state.vehicle_type != "ICV":
                continue
            if row["control_mode"] == ControlMode.SUMO_NATIVE.value:
                native_clearance = self._native_clearance_priority_override_allowed(
                    state,
                    libsumo=libsumo,
                    simulation_time=simulation_time,
                )
                self.sumo_native_clearance_override_step_count += int(native_clearance)
                self._set_icv_junction_priority_override(
                    libsumo, vehicle_id, enabled=native_clearance
                )
                self.wait_controller.release(libsumo, vehicle_id)
                try:
                    libsumo.vehicle.setSpeed(vehicle_id, -1.0)
                except Exception:
                    pass
            elif row["control_mode"] == ControlMode.SUMO_WAIT.value:
                self._set_icv_junction_priority_override(
                    libsumo, vehicle_id, enabled=False
                )
                stop_edge, stop_lane = _target_stop_line(state, self.movement_map)
                stop_line_buffer = self._wait_stop_line_buffer(
                    state=state,
                    control_row=row,
                    simulation_time=simulation_time,
                )
                if self._native_longitudinal_wait_following_allowed(
                    state=state,
                    stop_line_buffer=stop_line_buffer,
                ):
                    # Keep the roadside junction authority closed while SUMO
                    # handles only the physical same-lane queue. Re-establish
                    # the stop command before the staging point ceases to be
                    # comfortably reachable.
                    self.wait_controller.release(libsumo, vehicle_id)
                    try:
                        libsumo.vehicle.setSpeed(vehicle_id, -1.0)
                    except Exception:
                        pass
                    self.sumo_native_wait_following_step_count += 1
                    self.sumo_native_wait_following_vehicle_ids.add(vehicle_id)
                else:
                    self.wait_controller.apply_wait(
                        libsumo,
                        vehicle_id=vehicle_id,
                        edge_id=stop_edge,
                        lane_id=stop_lane,
                        distance_to_stop_line=_distance_to_stop_line(
                            state, self.rule_config
                        ),
                        stop_line_buffer=stop_line_buffer,
                    )
            elif row["control_mode"] == ControlMode.RULE_ENTER.value:
                crossing_authorized = bool(row.get("crossing_authorized", False))
                priority_override = self._controlled_priority_override_allowed(
                    state,
                    crossing_authorized=crossing_authorized,
                    physical_icv_conflict_vehicle_ids=tuple(
                        _from_json(
                            row.get(
                                "immediate_entry_physical_icv_conflict_vehicle_ids",
                                "[]",
                            )
                        )
                    ),
                    physical_hdv_conflict_vehicle_ids=tuple(
                        _from_json(
                            row.get(
                                "immediate_entry_physical_hdv_conflict_vehicle_ids",
                                "[]",
                            )
                        )
                    ),
                )
                row["junction_priority_override"] = priority_override
                self._set_icv_junction_priority_override(
                    libsumo, vehicle_id, enabled=priority_override
                )
                if not self._sumo_safety_authority_enabled(
                    libsumo,
                    vehicle_id,
                    allow_junction_priority_override=priority_override,
                ):
                    self._apply_unsafe_speed_mode_fallback(libsumo, state)
                    continue
                self.wait_controller.release(libsumo, vehicle_id)
                grant = self.grant_manager.active_grant_for(vehicle_id, simulation_time)
                self.motion_proxy.apply(
                    libsumo,
                    vehicle_id=vehicle_id,
                    grant_valid=True,
                    tactical_enter=True,
                    safety_enter_allowed=True,
                    speed_limit=13.89,
                    downstream_available=True,
                    leader_gap=None,
                    minimum_leader_gap=float(
                        self.rule_config["safety"]["minimum_leader_gap"]
                    ),
                    target_speed=self._reservation_target_speed(
                        state, grant, simulation_time
                    ),
                    control_interval=self.timing.vehicle_decision_interval,
                )
            elif row["control_mode"] == ControlMode.DREAMER_ENTER.value:
                crossing_authorized = bool(row.get("crossing_authorized", False))
                priority_override = self._controlled_priority_override_allowed(
                    state,
                    crossing_authorized=crossing_authorized,
                    physical_icv_conflict_vehicle_ids=tuple(
                        _from_json(
                            row.get(
                                "immediate_entry_physical_icv_conflict_vehicle_ids",
                                "[]",
                            )
                        )
                    ),
                    physical_hdv_conflict_vehicle_ids=tuple(
                        _from_json(
                            row.get(
                                "immediate_entry_physical_hdv_conflict_vehicle_ids",
                                "[]",
                            )
                        )
                    ),
                )
                row["junction_priority_override"] = priority_override
                self._set_icv_junction_priority_override(
                    libsumo, vehicle_id, enabled=priority_override
                )
                if not self._sumo_safety_authority_enabled(
                    libsumo,
                    vehicle_id,
                    allow_junction_priority_override=priority_override,
                ):
                    self._apply_unsafe_speed_mode_fallback(libsumo, state)
                    continue
                self.wait_controller.release(libsumo, vehicle_id)
                stabilization_distance = float(
                    self.rule_config.get("integration", {}).get(
                        "sumo_native_longitudinal_stabilization_distance_m",
                        12.0,
                    )
                )
                stabilization_deceleration = float(
                    self.rule_config.get("metrics", {}).get(
                        "decelerating_acceleration_threshold", -0.5
                    )
                )
                minimum_entry_speed = float(
                    self.rule_config.get("integration", {}).get(
                        "sumo_native_minimum_entry_speed_mps", 6.0
                    )
                )
                if state.inside_target_junction or (
                    _distance_to_stop_line(state, self.rule_config)
                    <= stabilization_distance
                    and state.acceleration <= stabilization_deceleration
                ):
                    self.native_longitudinal_stabilization_vehicle_ids.add(vehicle_id)
                if (
                    vehicle_id in self.native_longitudinal_stabilization_vehicle_ids
                    and bool(
                        self.rule_config.get("integration", {}).get(
                            "sumo_native_inside_longitudinal", True
                        )
                    )
                ):
                    if (
                        not state.inside_target_junction
                        and state.speed <= minimum_entry_speed + 1.0e-9
                    ):
                        self.native_longitudinal_stabilization_vehicle_ids.discard(
                            vehicle_id
                        )
                    else:
                        try:
                            if state.inside_target_junction:
                                # Keep the crossing authorization while SUMO
                                # handles internal curvature and car following.
                                libsumo.vehicle.setSpeed(vehicle_id, -1.0)
                            else:
                                # Preserve the deceleration already in progress
                                # across the priority-mode handoff, without
                                # reducing below a traversable entry speed.
                                continued_deceleration = max(
                                    float(
                                        self.rule_config["safety"][
                                            "maximum_deceleration"
                                        ]
                                    ),
                                    min(
                                        stabilization_deceleration,
                                        float(state.acceleration),
                                    ),
                                )
                                target_speed = max(
                                    minimum_entry_speed,
                                    float(state.speed)
                                    + continued_deceleration
                                    * self.timing.vehicle_decision_interval,
                                )
                                libsumo.vehicle.slowDown(
                                    vehicle_id,
                                    target_speed,
                                    self.timing.vehicle_decision_interval,
                                )
                        except Exception:
                            try:
                                libsumo.vehicle.setSpeed(vehicle_id, -1.0)
                            except Exception:
                                pass
                        continue
                context = self._safety_context_for(
                    state, libsumo=libsumo, simulation_time=simulation_time
                )
                reservation_reference_speed = self._reservation_target_speed(
                    state,
                    self.grant_manager.active_grant_for(vehicle_id, simulation_time),
                    simulation_time,
                )
                result = self.dreamer_motion_controller.apply(
                    libsumo,
                    vehicle_id=vehicle_id,
                    motion_action=row["motion_action"],
                    speed_limit=context.speed_limit,
                    downstream_available=context.downstream_available,
                    leader_gap=context.leader_gap,
                    minimum_leader_gap=float(
                        self.rule_config["safety"]["minimum_leader_gap"]
                    ),
                    delegate_leader_gap_to_sumo=bool(
                        self.rule_config.get("integration", {}).get(
                            "sumo_native_longitudinal_safety", False
                        )
                    ),
                    reference_speed=reservation_reference_speed,
                )
                if result.fallback_required:
                    self.hierarchical_motion_fallback_count += 1
                    if state.inside_target_junction:
                        self.wait_controller.release(libsumo, vehicle_id)
                        self.motion_proxy.apply(
                            libsumo,
                            vehicle_id=vehicle_id,
                            grant_valid=True,
                            tactical_enter=True,
                            safety_enter_allowed=True,
                            speed_limit=context.speed_limit,
                            downstream_available=True,
                            leader_gap=None,
                        )
                    else:
                        self.wait_controller.apply_wait(
                            libsumo,
                            vehicle_id=vehicle_id,
                            edge_id=state.edge_id,
                            lane_id=state.lane_id,
                            distance_to_stop_line=_distance_to_stop_line(
                                state, self.rule_config
                            ),
                        )
        wait_rows = [
            row
            for row in self._current_control_rows
            if row["control_mode"] == ControlMode.SUMO_WAIT.value
        ]
        if wait_rows and self.motion_proxy.call_count > before_calls + (
            len(self._current_control_rows) - len(wait_rows)
        ):
            self.hard_counters["wait_vehicle_motion_proxy_call_count"] += 1

    def collect_metrics(self) -> dict[str, Any]:
        active_grants = [
            grant
            for grant in self.grant_manager.grants.values()
            if grant.grant_status == "ACTIVE"
        ]
        self.grant_expired_count = sum(
            1
            for grant in self.grant_manager.grants.values()
            if grant.grant_status == "EXPIRED"
        )
        self.grant_revoked_count = sum(
            1
            for grant in self.grant_manager.grants.values()
            if grant.grant_status == "REVOKED"
        )
        self.rows["grant_log"] = [
            {"simulation_time": grant.issued_time, **grant.to_dict()}
            for grant in sorted(
                self.grant_manager.grants.values(), key=lambda item: item.grant_id
            )
        ]
        runtime_audit: dict[str, Any] = {}
        audit = getattr(self.hierarchical_runtime, "audit", None)
        if not callable(audit):
            overlay = getattr(self.hierarchical_runtime, "overlay", None)
            audit = getattr(overlay, "audit", None)
        if callable(audit):
            runtime_audit = dict(audit())
        return {
            "phase_switch_count": self.roadside.phase_switch_count,
            "phase_utilization": dict(self.roadside.phase_time),
            "clearance_decision_count": self.clearance_decision_count,
            "clearance_decision_fraction": (
                self.clearance_decision_count / self.phase_decision_count
                if self.phase_decision_count
                else 0.0
            ),
            "grant_issued_count": self.grant_issued_count,
            "grant_consumed_count": self.grant_consumed_count,
            "grant_expired_count": self.grant_expired_count,
            "grant_revoked_count": self.grant_revoked_count,
            "active_end_grant_count": len(active_grants),
            "grant_utilization_rate": self.grant_consumed_count
            / self.grant_issued_count
            if self.grant_issued_count
            else 0.0,
            "grant_expiration_rate": self.grant_expired_count / self.grant_issued_count
            if self.grant_issued_count
            else 0.0,
            "grant_revocation_rate": self.grant_revoked_count / self.grant_issued_count
            if self.grant_issued_count
            else 0.0,
            "granting_decision_count": self.granting_decision_count,
            "parallel_grant_decision_count": self.parallel_grant_decision_count,
            "multi_movement_grant_decision_count": self.multi_movement_grant_decision_count,
            "maximum_grants_per_decision": self.maximum_grants_per_decision,
            "mean_grants_per_granting_decision": (
                self.grant_issued_count / self.granting_decision_count
                if self.granting_decision_count
                else 0.0
            ),
            "average_grant_to_enter_time": sum(self.grant_to_enter_times)
            / len(self.grant_to_enter_times)
            if self.grant_to_enter_times
            else 0.0,
            "average_grant_wait_duration": sum(self.grant_wait_durations)
            / len(self.grant_wait_durations)
            if self.grant_wait_durations
            else 0.0,
            "active_grant_count": len(active_grants),
            "average_candidate_count": sum(self.candidate_counts)
            / len(self.candidate_counts)
            if self.candidate_counts
            else 0.0,
            "average_feasible_candidate_count": sum(self.feasible_candidate_counts)
            / len(self.feasible_candidate_counts)
            if self.feasible_candidate_counts
            else 0.0,
            "hdv_action_counts": {
                action: self.hdv_action_counts.get(action, 0)
                for action in ("PROCEED", "YIELD", "STOP", "FOLLOW")
            },
            "icv_control_mode_counts": dict(self.icv_mode_counts),
            "wait_to_enter_count": self.wait_to_enter_count,
            "enter_to_wait_count": self.enter_to_wait_count,
            "enter_safety_denial_count": self.enter_safety_denial_count,
            "grant_safety_denial_count": self.enter_safety_denial_count,
            "hdv_dynamics_counts": {
                state: self.hdv_dynamics_counts.get(state, 0)
                for state in ("FREE_DRIVING", "FOLLOWING", "STOPPED", "DECELERATING")
            },
            "leader_detected_count": self.leader_detected_count,
            "following_state_count": self.following_state_count,
            "rule_follow_count": self.hdv_action_counts.get("FOLLOW", 0),
            "stopped_at_rule_constraint_count": self.stopped_at_rule_constraint_count,
            "stopped_by_leader_count": self.stopped_by_leader_count,
            "stopped_by_congestion_count": self.stopped_by_congestion_count,
            "hard_counters": dict(self.hard_counters),
            "deadlock_events": self.deadlock_events,
            "grant_consistency_events": self.grant_consistency_events,
            "hierarchical_model_error_count": self.hierarchical_model_error_count,
            "hierarchical_model_errors": list(self.hierarchical_model_errors),
            "hierarchical_model_decision_count": self.hierarchical_model_decision_count,
            "dreamer_roadside_execution_count": self.dreamer_roadside_execution_count,
            "dreamer_reservation_execution_count": (
                self.dreamer_reservation_execution_count
            ),
            "dreamer_reservation_abstention_count": (
                self.dreamer_reservation_abstention_count
            ),
            "dreamer_vehicle_decision_count": self.dreamer_vehicle_decision_count,
            "diffusion_risk_evaluation_count": int(
                runtime_audit.get("diffusion_risk_evaluation_count", 0)
            ),
            "hierarchical_runtime_audit": runtime_audit,
            "dreamer_motion_call_count": self.dreamer_motion_controller.call_count,
            "hierarchical_motion_fallback_count": self.hierarchical_motion_fallback_count,
            "hdv_execution_mode": self.hdv_execution_mode,
            "hdv_control_command_count": self.hdv_control_command_count,
            "control_zone_distance": self.control_zone_distance,
            "coordination_mode": self.coordination_mode,
            "reservation_plan_count": self.reservation_plan_count,
            "reservation_grant_count": self.reservation_grant_count,
            "reservation_safe_conflicting_pair_count": (
                self.reservation_safe_conflicting_pair_count
            ),
            "reservation_rejected_count": self.reservation_rejected_count,
            "average_reservation_delay_seconds": (
                sum(self.reservation_delays) / len(self.reservation_delays)
                if self.reservation_delays
                else 0.0
            ),
            "maximum_reservation_delay_seconds": max(
                self.reservation_delays, default=0.0
            ),
            "reservation_missed_slot_count": self.reservation_missed_slot_count,
            "reservation_retime_count": self.reservation_retime_count,
            "rolling_joint_replan_count": self.rolling_joint_replan_count,
            "rolling_joint_replan_retime_count": (
                self.rolling_joint_replan_retime_count
            ),
            "rolling_joint_replan_rejected_count": (
                self.rolling_joint_replan_rejected_count
            ),
            "reservation_deferred_retime_count": (
                self.reservation_deferred_retime_count
            ),
            "reservation_consistency_retime_count": (
                self.reservation_consistency_retime_count
            ),
            "reservation_same_lane_cascade_revoke_count": (
                self.reservation_same_lane_cascade_revoke_count
            ),
            "reservation_same_lane_cascade_events": list(
                self.reservation_same_lane_cascade_events
            ),
            "reservation_fixed_occupancy_retime_count": (
                self.reservation_fixed_occupancy_retime_count
            ),
            "reservation_fixed_occupancy_revoke_count": (
                self.reservation_fixed_occupancy_revoke_count
            ),
            "reservation_fixed_occupancy_unavoidable_count": (
                self.reservation_fixed_occupancy_unavoidable_count
            ),
            "invalid_exact_foe_occupancy_fallback_count": (
                self.invalid_exact_foe_occupancy_fallback_count
            ),
            "native_hdv_service_activation_count": (
                self.native_hdv_service_activation_count
            ),
            "native_hdv_service_activated_vehicle_ids": sorted(
                self.native_hdv_service_activated_vehicle_ids
            ),
            "native_hdv_service_conflicting_grant_revoke_count": (
                self.native_hdv_service_conflicting_grant_revoke_count
            ),
            "native_hdv_service_recovery_deferral_count": (
                self.native_hdv_service_recovery_deferral_count
            ),
            "native_hdv_service_recovery_vehicle_ids": sorted(
                self.native_hdv_service_recovery_vehicle_ids
            ),
            "native_hdv_service_recovery_promotion_count": (
                self.native_hdv_service_recovery_promotion_count
            ),
            "native_hdv_service_recovery_promoted_vehicle_ids": sorted(
                self.native_hdv_service_recovery_promoted_vehicle_ids
            ),
            "native_hdv_service_decision_count": self.native_hdv_service_decision_count,
            "native_hdv_service_events": list(self.native_hdv_service_events),
            "reservation_fixed_occupancy_revalidation_events": list(
                self.reservation_fixed_occupancy_revalidation_events
            ),
            "reservation_retime_budget_delegation_count": len(
                self.reservation_retime_budget_delegated_vehicle_ids
            ),
            "reservation_retime_budget_delegated_vehicle_ids": sorted(
                self.reservation_retime_budget_delegated_vehicle_ids
            ),
            "safe_gap_advance_count": self.safe_gap_advance_count,
            "safe_gap_insertion_count": self.safe_gap_insertion_count,
            "safe_gap_schedule_displacement_count": (
                self.safe_gap_schedule_displacement_count
            ),
            "safe_gap_direct_control_vehicle_count": len(
                self.safe_gap_direct_control_vehicle_ids
            ),
            "verified_native_gap_release_count": (
                self.verified_native_gap_release_count
            ),
            "starvation_preemption_count": self.starvation_preemption_count,
            "sumo_native_arbitration_count": (self.sumo_native_arbitration_count),
            "sumo_native_leader_blocked_release_count": (
                self.sumo_native_leader_blocked_release_count
            ),
            "sumo_native_wait_following_step_count": (
                self.sumo_native_wait_following_step_count
            ),
            "sumo_native_wait_following_vehicle_count": len(
                self.sumo_native_wait_following_vehicle_ids
            ),
            "sumo_native_wait_following_vehicle_ids": sorted(
                self.sumo_native_wait_following_vehicle_ids
            ),
            "sumo_native_safe_handoff_count": (self.sumo_native_safe_handoff_count),
            "sumo_native_arbitration_icv_revoke_count": (
                self.sumo_native_arbitration_icv_revoke_count
            ),
            "sumo_native_junction_entry_handoff_count": (
                self.sumo_native_junction_entry_handoff_count
            ),
            "sumo_native_ungranted_step_count": (self.sumo_native_ungranted_step_count),
            "sumo_native_ungranted_crossing_count": (
                self.sumo_native_ungranted_crossing_count
            ),
            "ungranted_native_last_safe_stop_step_count": (
                self.ungranted_native_last_safe_stop_step_count
            ),
            "ungranted_native_last_safe_stop_vehicle_ids": sorted(
                self.ungranted_native_last_safe_stop_vehicle_ids
            ),
            "ungranted_icv_conflict_yield_step_count": (
                self.ungranted_icv_conflict_yield_step_count
            ),
            "ungranted_icv_conflict_yield_vehicle_ids": sorted(
                self.ungranted_icv_conflict_yield_vehicle_ids
            ),
            "ungranted_hdv_conflict_yield_step_count": (
                self.ungranted_hdv_conflict_yield_step_count
            ),
            "ungranted_hdv_conflict_yield_vehicle_ids": sorted(
                self.ungranted_hdv_conflict_yield_vehicle_ids
            ),
            "sumo_native_clearance_entry_count": (
                self.sumo_native_clearance_entry_count
            ),
            "sumo_native_clearance_override_step_count": (
                self.sumo_native_clearance_override_step_count
            ),
            "junction_priority_override_suppressed_step_count": (
                self.junction_priority_override_suppressed_step_count
            ),
            "junction_priority_override_suppressed_vehicle_ids": sorted(
                self.junction_priority_override_suppressed_vehicle_ids
            ),
            "sumo_native_reacquire_count": self.sumo_native_reacquire_count,
            "sumo_native_reacquired_vehicle_ids": sorted(
                self.sumo_native_reacquired_vehicle_ids
            ),
            "no_regret_deferred_vehicle_count": (self.no_regret_deferred_vehicle_count),
            "no_regret_candidate_rejection_count": (
                self.no_regret_candidate_rejection_count
            ),
            "no_regret_wait_budget_release_count": len(
                self.no_regret_wait_budget_release_vehicle_ids
            ),
            "no_regret_wait_budget_release_vehicle_ids": sorted(
                self.no_regret_wait_budget_release_vehicle_ids
            ),
            "average_no_regret_deferred_delay_seconds": (
                sum(self.no_regret_deferred_delays)
                / len(self.no_regret_deferred_delays)
                if self.no_regret_deferred_delays
                else 0.0
            ),
            "maximum_no_regret_deferred_delay_seconds": max(
                self.no_regret_deferred_delays, default=0.0
            ),
            "retimed_grant_count": sum(
                grant.retime_count > 0 for grant in self.grant_manager.grants.values()
            ),
            "maximum_grant_retime_count": max(
                (grant.retime_count for grant in self.grant_manager.grants.values()),
                default=0,
            ),
            "maximum_grant_delay_retime_count": max(
                (
                    grant.delay_retime_count
                    for grant in self.grant_manager.grants.values()
                ),
                default=0,
            ),
            "maximum_grant_advance_retime_count": max(
                (
                    grant.advance_retime_count
                    for grant in self.grant_manager.grants.values()
                ),
                default=0,
            ),
            "crossing_commitment_latched_count": (
                self.crossing_commitment_latched_count
            ),
            "stopped_preentry_commitment_release_count": (
                self.stopped_preentry_commitment_release_count
            ),
            "reservation_execution_right_latched_count": (
                self.reservation_execution_right_latched_count
            ),
            "reservation_candidate_selection_counts": dict(
                self.reservation_candidate_selection_counts
            ),
        }

    def finalize(self, simulation_time: float) -> None:
        self.grant_manager.expire(simulation_time)

    def _phase_transition_requires_clearance(
        self, current_phase_id: str, next_phase_id: str
    ) -> bool:
        current = set(self.phase_lookup[current_phase_id]["movement_ids"])
        upcoming = set(self.phase_lookup[next_phase_id]["movement_ids"])
        if not current or not upcoming:
            return False
        return any(
            next_movement
            in conflicting_movements(self.conflict_matrix, current_movement)
            for current_movement in current
            for next_movement in upcoming
        )

    def close(self) -> None:
        self.wait_controller.constraints.clear()
        self.execution_right_vehicle_ids.clear()

    def tick_phase_time(self, simulation_step: float) -> None:
        self.roadside.phase_time[self.roadside.current_phase_id] += float(
            simulation_step
        )

    def intersection_control_speeds(self) -> tuple[float, ...]:
        return tuple(
            float(state.speed)
            for state in self.state_by_vehicle.values()
            if _inside_control_zone(state, self.movement_map, self.rule_config)
        )

    def _perceived_states(self) -> tuple[VehicleState, ...]:
        return tuple(
            state
            for state in self.state_by_vehicle.values()
            if _inside_control_zone(state, self.movement_map, self.rule_config)
        )

    def _request_from_state(
        self, state: VehicleState, simulation_time: float
    ) -> ICVRequest:
        previous = self.request_manager.get(state.vehicle_id)
        request_time = (
            previous.request_time if previous is not None else simulation_time
        )
        previous_grant_id = previous.previous_grant_id if previous is not None else None
        reservation_lane_id = _target_stop_line(state, self.movement_map)[1]
        return ICVRequest(
            vehicle_id=state.vehicle_id,
            movement_id=state.movement_id,
            approach=state.approach,
            turn=state.turn,
            lane_id=reservation_lane_id,
            distance_to_stop_line=_distance_to_stop_line(state, self.rule_config),
            speed=state.speed,
            request_time=request_time,
            waiting_time=state.waiting_time,
            estimated_arrival_time=simulation_time
            + (
                _accelerating_travel_time(
                    _distance_to_stop_line(state, self.rule_config),
                    speed=float(state.speed),
                    acceleration=2.6,
                    speed_limit=13.89,
                )
                if state.vehicle_type == "ICV"
                else _distance_to_stop_line(state, self.rule_config)
                / max(state.speed, 0.1)
            ),
            downstream_available=self._downstream_available(state),
            inside_conflict_zone=state.inside_target_junction,
            previous_grant_id=previous_grant_id,
            acceleration=state.acceleration,
        )

    def _hdv_states(self, simulation_time: float) -> list[HDVState]:
        return [
            HDVState(
                vehicle_id=state.vehicle_id,
                movement_id=state.movement_id,
                approach=state.approach,
                turn=state.turn,
                edge_id=state.edge_id,
                lane_id=state.lane_id,
                speed=state.speed,
                acceleration=state.acceleration,
                distance_to_stop_line=_distance_to_stop_line(state, self.rule_config),
                distance_to_conflict_zone=_distance_to_stop_line(
                    state, self.rule_config
                ),
                inside_conflict_zone=state.inside_target_junction,
                leader_id=self.leader_info_by_vehicle.get(
                    state.vehicle_id, (None, None)
                )[0],
                leader_gap=self.leader_info_by_vehicle.get(
                    state.vehicle_id, (None, None)
                )[1],
                waiting_time=state.waiting_time,
                arrival_sequence=_arrival_sequence(state, simulation_time),
                downstream_available=True,
                emergency_priority=state.vehicle_id in self.emergency_vehicle_ids,
            )
            for state in self.state_by_vehicle.values()
            if state.vehicle_type == "HDV"
            and _inside_control_zone(state, self.movement_map, self.rule_config)
        ]

    def _other_hdv_states(
        self, ego: HDVState, simulation_time: float
    ) -> list[HDVState]:
        immediate_distance = _integration_distance(
            self.rule_config, "hdv_priority_detection_distance", 12.0
        )
        return [
            state
            for state in self._hdv_states(simulation_time)
            if state.vehicle_id != ego.vehicle_id
            and (
                state.inside_conflict_zone
                or state.distance_to_conflict_zone <= immediate_distance
            )
        ]

    def _safety_context_for(
        self,
        state: VehicleState,
        *,
        libsumo: Any | None = None,
        simulation_time: float = 0.0,
        immediate_entry_prediction: bool = False,
        ignored_icv_grant_ids: frozenset[str] = frozenset(),
    ) -> SafetyContext:
        conflict_ids = []
        conflict_zones = []
        priority_detection_distance = _integration_distance(
            self.rule_config, "hdv_priority_detection_distance", 50.0
        )
        hard_safety_preview_distance = _hard_hdv_safety_preview_distance(
            state, self.rule_config
        )
        # getJunctionFoes measures along the upcoming junction path rather than
        # only to the stop line. Query far enough to cover the configured
        # roadside preview at the stop line, then retain the explicit
        # stop-line-distance filter below as the actual sensing boundary.
        junction_foe_query_distance = _junction_foe_query_distance(
            self.rule_config,
            hard_safety_preview_distance,
        )
        junction_foes = _sumo_junction_foe_records(
            libsumo, state.vehicle_id, junction_foe_query_distance
        )
        priority_foe_ids = (
            None
            if junction_foes is None
            else frozenset(
                vehicle_id for vehicle_id, foe in junction_foes.items() if bool(foe[7])
            )
        )
        fallback_immediate_distance = _integration_distance(
            self.rule_config, "hdv_immediate_conflict_distance", 12.0
        )
        ttc_values: list[float] = []
        pet_values: list[float] = []
        hdv_precedence_ids: set[str] = set()
        spatiotemporally_separated_icv_ids: set[str] = set()
        predictive_conflict_release = bool(
            self.rule_config.get("integration", {}).get(
                "predictive_conflict_zone_release", False
            )
        )
        active_ego_grant = self.grant_manager.active_grant_for(
            state.vehicle_id, simulation_time
        )
        ego_grant = active_ego_grant
        if immediate_entry_prediction:
            ego_grant = None
        for other in self.state_by_vehicle.values():
            if other.vehicle_id == state.vehicle_id:
                continue
            if other.vehicle_type == "HDV" and _is_outgoing_or_past_target(
                other, self.movement_map
            ):
                # ``state_by_vehicle`` contains the complete SUMO scene. A
                # native HDV on this junction's outgoing edge has already
                # cleared every target conflict point and must not remain a
                # TTC/PET foe. Managed ICVs retain their execution/grant based
                # pair-clearance semantics until the controller releases them.
                continue
            other_grant = self.grant_manager.active_grant_for(
                other.vehicle_id, simulation_time
            )
            if other.vehicle_id in ignored_icv_grant_ids:
                other_grant = None
            if (
                other.vehicle_type != "HDV"
                and other.vehicle_id not in self.sumo_native_ungranted_vehicle_ids
                and other.vehicle_id not in self.sumo_native_deferred_vehicle_ids
                and not _icv_requires_physical_conflict_protection(
                    other,
                    execution_right_vehicle_ids=self.execution_right_vehicle_ids,
                    crossing_commitment_vehicle_ids=(
                        self.crossing_commitment_vehicle_ids
                    ),
                    crossing_authorized_vehicle_ids=(
                        self.crossing_authorized_vehicle_ids
                    ),
                )
                and not (
                    self.previous_control_modes.get(other.vehicle_id)
                    is ControlMode.SUMO_NATIVE
                    and self._crossing_commitment_required(other)
                )
            ):
                continue
            if (
                other.vehicle_type == "HDV"
                and self._hdv_is_causally_blocked_for_conflict_prediction(other)
            ):
                # A longitudinal follower cannot reach the junction conflict
                # point before its observed leader. Joint coordination models
                # the leader first and re-introduces this HDV as soon as it
                # becomes the queue head; treating both as independent
                # immediate occupancies creates a circular all-way hold.
                continue
            if other.vehicle_type == "HDV" and not other.inside_target_junction:
                maximum_distance = (
                    hard_safety_preview_distance
                    if priority_foe_ids is not None
                    else fallback_immediate_distance
                )
                other_distance = _distance_to_stop_line(other, self.rule_config)
                if other_distance > maximum_distance:
                    continue
                if (
                    other_distance > priority_detection_distance + 1.0e-9
                    and priority_foe_ids is not None
                    and other.vehicle_id not in priority_foe_ids
                    and not _hdv_requires_immediate_physical_protection(
                        other, self.rule_config
                    )
                ):
                    # The 60-80 m extension protects a slow left-turn startup
                    # from a native-priority HDV. A distant HDV that SUMO says
                    # must yield remains native and must not become a virtual
                    # red through a constant-speed worst-case prediction.
                    continue
                if (
                    priority_foe_ids is not None
                    and other.vehicle_id not in priority_foe_ids
                    and other.vehicle_id in junction_foes
                    and float(other.speed)
                    <= float(
                        self.rule_config.get("metrics", {}).get(
                            "stopped_speed_threshold", 0.1
                        )
                    )
                    and not _hdv_requires_immediate_physical_protection(
                        other, self.rule_config
                    )
                ):
                    continue
            if other.movement_id in conflicting_movements(
                self.conflict_matrix, state.movement_id
            ):
                if (
                    other.inside_target_junction
                    and self._inside_vehicle_has_cleared_pair_conflict(
                        ego=state,
                        other=other,
                        libsumo=libsumo,
                    )
                ):
                    # The concrete SUMO connection is authoritative for both
                    # native and managed vehicles.  A broad movement-level foe
                    # must not recreate a conflict after the selected lane pair
                    # is proven disjoint or the inside vehicle has cleared it.
                    continue
                if (
                    other.vehicle_type == "HDV"
                    and other.inside_target_junction
                    and self._inside_hdv_is_yielding_before_pair_conflict(
                        ego=state,
                        other=other,
                        libsumo=libsumo,
                    )
                ):
                    continue
                if (
                    other.vehicle_type == "HDV"
                    and not other.inside_target_junction
                    and self._approaching_hdv_is_yielding_before_pair_conflict(
                        ego=state,
                        other=other,
                        libsumo=libsumo,
                    )
                ):
                    continue
                conflict_ids.append(other.vehicle_id)
                conflict_zones.append(f"{state.movement_id}:{other.movement_id}")
                # Legal priority determines which HDVs become hard rule foes,
                # but every approaching HDV remains part of the physical
                # TTC/PET check. A vehicle that should yield may still be too
                # close or too fast to do so without emergency braking.
                pair_ttc = constant_velocity_ttc(
                    _kinematic_state(state),
                    _kinematic_state(other),
                    horizon_seconds=20.0,
                )
                if pair_ttc is not None:
                    ttc_values.append(pair_ttc)
                exact_foe = (
                    junction_foes.get(other.vehicle_id)
                    if junction_foes is not None
                    else None
                )
                managed_reservation_pair = bool(
                    active_ego_grant is not None
                    and active_ego_grant.phase_id == "reservation_timeline"
                    and other.vehicle_type == "ICV"
                    and other.vehicle_id not in self.sumo_native_ungranted_vehicle_ids
                    and other.vehicle_id not in self.sumo_native_deferred_vehicle_ids
                    and other.vehicle_id not in self.sumo_native_clearance_vehicle_ids
                    and (
                        other_grant is not None
                        or other.vehicle_id in self.execution_right_vehicle_ids
                        or other.vehicle_id in self.crossing_commitment_vehicle_ids
                        or other.vehicle_id in self.crossing_authorized_vehicle_ids
                    )
                )
                realtime_pair_pet = None
                if (
                    junction_foes is not None
                    and exact_foe is None
                    and managed_reservation_pair
                ):
                    realtime_pair_pet = self._realtime_pair_conflict_pet(
                        ego=state,
                        other=other,
                        ego_grant=active_ego_grant,
                        other_grant=(
                            other_grant
                            or self._latest_consumed_reservation_grant(other.vehicle_id)
                        ),
                        libsumo=libsumo,
                    )
                if exact_foe is not None:
                    ego_occupancy = _junction_foe_conflict_occupancy(
                        exact_foe,
                        state,
                        self.rule_config,
                        ego=True,
                    )
                    other_occupancy = _junction_foe_conflict_occupancy(
                        exact_foe,
                        other,
                        self.rule_config,
                    )
                elif realtime_pair_pet is None:
                    ego_occupancy = _grant_or_predicted_occupancy(
                        state,
                        ego_grant,
                        simulation_time,
                        self.rule_config,
                    )
                    other_occupancy = _grant_or_predicted_occupancy(
                        other,
                        other_grant,
                        simulation_time,
                        self.rule_config,
                    )
                pair_pet = (
                    float(realtime_pair_pet)
                    if realtime_pair_pet is not None
                    else post_encroachment_time(
                        ego_occupancy,
                        other_occupancy,
                    )
                )
                pet_values.append(pair_pet)
                if (
                    exact_foe is not None
                    and other.vehicle_type == "HDV"
                    and _hdv_requires_immediate_physical_protection(
                        other, self.rule_config
                    )
                    and other_occupancy.exit_time <= ego_occupancy.entry_time + 1.0e-9
                ):
                    # SUMO's pair distances carry order; PET alone does not.
                    # Preserve an already-unavoidable HDV-first passage rather
                    # than treating its positive separation as permission for
                    # a stopped ICV to reverse the order.
                    hdv_precedence_ids.add(other.vehicle_id)
                pair_conflict_point_cleared = (
                    self._inside_vehicle_has_cleared_pair_conflict(
                        ego=state,
                        other=other,
                        libsumo=libsumo,
                    )
                )
                robust_pet = max(
                    self.safety_gate.config.minimum_pet,
                    float(
                        self.rule_config.get("coordination", {}).get(
                            "safe_gap_minimum_pet_seconds",
                            self.safety_gate.config.minimum_pet,
                        )
                    ),
                )
                # A fresh entry needs uncertainty headroom above the hard PET
                # floor.  Once that entry has been approved, preserve the short
                # startup commitment down to the hard floor so small prediction
                # changes caused by the ego acceleration cannot alternate ENTER
                # and WAIT every control step.  TTC and the hard PET check below
                # remain active throughout the latch.
                startup_entry_committed = bool(
                    self.reservation_entry_right_until.get(state.vehicle_id, -math.inf)
                    > simulation_time
                )
                pair_release_pet = (
                    self.safety_gate.config.minimum_pet
                    if startup_entry_committed
                    else robust_pet
                )
                exact_pair_is_separated = bool(
                    exact_foe is not None
                    and managed_reservation_pair
                    and pair_pet + 1.0e-9 >= pair_release_pet
                    and (
                        pair_ttc is None
                        or pair_ttc + 1.0e-9 >= self.safety_gate.config.minimum_ttc
                    )
                )
                realtime_pair_is_separated = bool(
                    realtime_pair_pet is not None
                    and managed_reservation_pair
                    and pair_pet + 1.0e-9 >= pair_release_pet
                    and (
                        pair_ttc is None
                        or pair_ttc + 1.0e-9 >= self.safety_gate.config.minimum_ttc
                    )
                )
                pair_paths_are_nonconflicting = bool(
                    realtime_pair_pet is not None and math.isinf(realtime_pair_pet)
                )
                if (
                    predictive_conflict_release
                    and other.vehicle_type == "ICV"
                    and (
                        pair_conflict_point_cleared
                        or pair_paths_are_nonconflicting
                        or (
                            (
                                not other.inside_target_junction
                                or startup_entry_committed
                                or self._planned_inside_icv_pair_release_allowed(
                                    ego=state,
                                    other=other,
                                    simulation_time=simulation_time,
                                )
                            )
                            and (exact_pair_is_separated or realtime_pair_is_separated)
                        )
                    )
                    and (
                        pair_conflict_point_cleared
                        or pair_paths_are_nonconflicting
                        or (
                            pair_pet + 1.0e-9 >= self.safety_gate.config.minimum_pet
                            and (
                                pair_ttc is None
                                or pair_ttc + 1.0e-9
                                >= self.safety_gate.config.minimum_ttc
                            )
                        )
                    )
                ):
                    # Concrete connection geometry is authoritative when the
                    # other vehicle's rear has cleared every applicable point,
                    # or when the two selected lanes have no common point.
                    # SUMO may retain a broader movement-level foe record for
                    # several frames; its aggregate PET must not resurrect a
                    # lane-resolved conflict that no longer exists.
                    spatiotemporally_separated_icv_ids.add(other.vehicle_id)
        downstream_available = self._downstream_available(state)
        hard_hdv_ids = tuple(
            sorted(
                vid
                for vid in conflict_ids
                if self.state_by_vehicle.get(vid)
                and self.state_by_vehicle[vid].vehicle_type == "HDV"
                and (
                    self.state_by_vehicle[vid].inside_target_junction
                    or priority_foe_ids is None
                    or vid in priority_foe_ids
                    or _distance_to_stop_line(
                        self.state_by_vehicle[vid], self.rule_config
                    )
                    <= fallback_immediate_distance
                )
            )
        )
        physical_hdv_ids = _physical_hdv_conflict_vehicle_ids(
            tuple(conflict_ids),
            state_by_vehicle=self.state_by_vehicle,
            rule_config=self.rule_config,
        )
        physical_icv_candidates = set(
            _unavoidable_icv_conflict_vehicle_ids(
                tuple(conflict_ids),
                state_by_vehicle=self.state_by_vehicle,
                crossing_commitment_vehicle_ids=(self.crossing_commitment_vehicle_ids),
                execution_right_vehicle_ids=(self.execution_right_vehicle_ids),
                crossing_authorized_vehicle_ids=(self.crossing_authorized_vehicle_ids),
                rule_config=self.rule_config,
            )
        )
        physical_icv_candidates.update(
            vehicle_id
            for vehicle_id in conflict_ids
            if (
                self.state_by_vehicle.get(vehicle_id) is not None
                and self.state_by_vehicle[vehicle_id].vehicle_type == "ICV"
                and self.previous_control_modes.get(vehicle_id)
                is ControlMode.SUMO_NATIVE
                and self._crossing_commitment_required(
                    self.state_by_vehicle[vehicle_id]
                )
            )
        )
        physical_icv_ids = tuple(
            vehicle_id
            for vehicle_id in sorted(physical_icv_candidates)
            if vehicle_id not in spatiotemporally_separated_icv_ids
        )
        return SafetyContext(
            leader_gap=self._longitudinal_leader_info(state)[1],
            conflict_zone_occupied=any(
                self.state_by_vehicle[vid].inside_target_junction
                for vid in conflict_ids
                if vid in self.state_by_vehicle
            ),
            conflicting_vehicle_ids=tuple(sorted(conflict_ids)),
            hdv_conflict_vehicle_ids=hard_hdv_ids,
            physical_hdv_conflict_vehicle_ids=physical_hdv_ids,
            hdv_precedence_vehicle_ids=tuple(sorted(hdv_precedence_ids)),
            physical_icv_conflict_vehicle_ids=physical_icv_ids,
            conflict_zones=tuple(sorted(conflict_zones)),
            downstream_available=downstream_available,
            ttc=min(ttc_values) if ttc_values else None,
            pet=min(pet_values) if pet_values else None,
            speed_limit=13.89,
            acceleration=state.acceleration,
            native_priority_open=_sumo_native_priority_open(libsumo, state.vehicle_id),
            exact_junction_foes_available=junction_foes is not None,
        )

    def _inside_hdv_is_yielding_before_pair_conflict(
        self,
        *,
        ego: VehicleState,
        other: VehicleState,
        libsumo: Any | None,
    ) -> bool:
        """Extension hook for pair-specific internal HDV yield handling."""

        return False

    def _approaching_hdv_is_yielding_before_pair_conflict(
        self,
        *,
        ego: VehicleState,
        other: VehicleState,
        libsumo: Any | None,
    ) -> bool:
        """Extension hook for an approaching HDV already stopped to yield."""

        del ego, other, libsumo
        return False

    def _hdv_is_causally_blocked_for_conflict_prediction(
        self, state: VehicleState
    ) -> bool:
        """Extension hook for queue-causal HDV prediction.

        Scalar phase/reservation baselines keep their conservative independent
        HDV occupancies. The joint controller overrides this hook because its
        rolling solve explicitly schedules the observed queue head.
        """

        del state
        return False

    def _hdv_conflict_prediction_revalidation_horizon_seconds(
        self, state: VehicleState
    ) -> float:
        """Return the reachable-set horizon used by fixed HDV occupancies.

        Scalar baselines retain their historical point prediction. Joint control
        overrides this hook because a two-phase ST transaction must remain valid
        through its next roadside validation tick.
        """

        del state
        return 0.0

    def _planned_inside_icv_pair_release_allowed(
        self,
        *,
        ego: VehicleState,
        other: VehicleState,
        simulation_time: float,
    ) -> bool:
        """Allow subclasses to prove an inside-ICV pair is jointly scheduled.

        The default remains fail-closed. A scalar reservation controller may
        not start a fresh ICV while a conflicting ICV is still inside merely
        because one-step kinematics predict a sufficient PET. A joint
        coordinator can override this only when the same pair is represented
        by its current hard-projected plan; the live TTC/PET checks surrounding
        this hook remain mandatory.
        """

        del ego, other, simulation_time
        return False

    def _latest_consumed_reservation_grant(self, vehicle_id: str) -> Grant | None:
        grants = [
            grant
            for grant in self.grant_manager.grants.values()
            if grant.vehicle_id == vehicle_id
            and grant.phase_id == "reservation_timeline"
            and grant.grant_status == "CONSUMED"
            and grant.reserved_lane_id
        ]
        return max(
            grants,
            key=lambda grant: (
                float(grant.consumed_time or -math.inf),
                float(grant.issued_time),
                grant.grant_id,
            ),
            default=None,
        )

    def _realtime_pair_conflict_pet(
        self,
        *,
        ego: VehicleState,
        other: VehicleState,
        ego_grant: Grant | None,
        other_grant: Grant | None,
        libsumo: Any | None,
    ) -> float | None:
        """Recompute managed-pair PET at lane-specific mapped conflict points."""

        if (
            libsumo is None
            or ego_grant is None
            or other_grant is None
            or not ego_grant.reserved_lane_id
            or not other_grant.reserved_lane_id
        ):
            return None
        rows = self.conflict_matrix.get("matrix", self.conflict_matrix)
        relation = rows.get(ego.movement_id, {}).get(other.movement_id, {})
        evidence = relation.get("geometry_evidence", {})
        points = tuple(evidence.get("crossing_points", ())) + tuple(
            evidence.get("merge_points", ())
        )
        applicable: list[dict[str, Any]] = []
        lane_pair_is_explicit = bool(points)
        lane_pair_has_conflict = False
        seen: set[tuple[Any, ...]] = set()
        for point in points:
            ego_lanes = tuple(str(value) for value in point.get("incoming_lanes_a", ()))
            other_lanes = tuple(
                str(value) for value in point.get("incoming_lanes_b", ())
            )
            if not ego_lanes or not other_lanes:
                lane_pair_is_explicit = False
            if ego_lanes and ego_grant.reserved_lane_id not in ego_lanes:
                continue
            if other_lanes and other_grant.reserved_lane_id not in other_lanes:
                continue
            lane_pair_has_conflict = True
            if not isinstance(
                point.get("distance_from_stop_line_a_m"), (int, float)
            ) or not isinstance(point.get("distance_from_stop_line_b_m"), (int, float)):
                continue
            if not point.get("lane_a") or not point.get("lane_b"):
                continue
            signature = (
                point.get("distance_from_stop_line_a_m"),
                point.get("distance_from_stop_line_b_m"),
                point.get("lane_a"),
                point.get("lane_b"),
            )
            if signature in seen:
                continue
            seen.add(signature)
            applicable.append(point)
        if not applicable:
            # A movement-level relation may combine multiple incoming lanes.
            # When every mapped point names both incoming lanes and none applies
            # to the two reserved lanes, those concrete paths are nonconflicting.
            # Incomplete geometry remains fail-closed via ``None``.
            if lane_pair_is_explicit and not lane_pair_has_conflict:
                return math.inf
            return None

        pet_values: list[float] = []
        for point in applicable:
            ego_occupancy = self._realtime_conflict_point_occupancy(
                state=ego,
                point_distance=point.get("distance_from_stop_line_a_m"),
                point_lane=str(point.get("lane_a", "")),
                libsumo=libsumo,
            )
            other_occupancy = self._realtime_conflict_point_occupancy(
                state=other,
                point_distance=point.get("distance_from_stop_line_b_m"),
                point_lane=str(point.get("lane_b", "")),
                libsumo=libsumo,
            )
            if ego_occupancy is None or other_occupancy is None:
                return None
            pet_values.append(post_encroachment_time(ego_occupancy, other_occupancy))
        return min(pet_values) if pet_values else None

    def _realtime_conflict_point_occupancy(
        self,
        *,
        state: VehicleState,
        point_distance: Any,
        point_lane: str,
        libsumo: Any,
    ) -> ConflictOccupancy | None:
        if not isinstance(point_distance, (int, float)) or not point_lane:
            return None
        if _is_outgoing_or_past_target(state, self.movement_map):
            return ConflictOccupancy(0.0, 0.0)
        remaining_to_point = float(point_distance)
        if state.inside_target_junction:
            movement = next(
                (
                    item
                    for item in self.movement_map.get("movements", ())
                    if item.get("movement") == state.movement_id
                ),
                None,
            )
            if movement is None:
                return None
            internal_path = _movement_internal_path(
                movement,
                current_lane_id=state.lane_id,
                point_lane_id=point_lane,
            )
            if internal_path is None:
                return None
            try:
                current_progress = sum(
                    self._sumo_lane_length(libsumo, lane_id)
                    for lane_id in internal_path[: internal_path.index(state.lane_id)]
                ) + float(state.lane_position)
            except (AttributeError, TypeError, ValueError):
                return None
            remaining_to_point -= current_progress
        else:
            remaining_to_point += _distance_to_stop_line(state, self.rule_config)
        try:
            vehicle_length = float(libsumo.vehicle.getLength(state.vehicle_id))
        except (AttributeError, TypeError, ValueError):
            return None
        clearance_buffer = float(
            self.rule_config["safety"].get("conflict_point_clearance_buffer_m", 1.0)
        )
        clearance_distance = remaining_to_point + vehicle_length + clearance_buffer
        if clearance_distance <= 1.0e-9:
            return ConflictOccupancy(0.0, 0.0)
        acceleration = 2.6 if state.vehicle_type == "ICV" else 1.5
        entry_time = (
            0.0
            if remaining_to_point <= 1.0e-9
            else _accelerating_travel_time(
                remaining_to_point,
                speed=float(state.speed),
                acceleration=acceleration,
                speed_limit=13.89,
            )
        )
        exit_time = _accelerating_travel_time(
            max(0.0, clearance_distance),
            speed=float(state.speed),
            acceleration=acceleration,
            speed_limit=13.89,
        )
        return ConflictOccupancy(entry_time, max(entry_time, exit_time))

    def _inside_pair_fixed_conflict_occupancies(
        self,
        *,
        request: ICVRequest,
        other: VehicleState,
        libsumo: Any | None,
    ) -> tuple[ConflictOccupancy, ...] | None:
        """Resolve an inside vehicle onto this request's remaining conflict points.

        SUMO can stop reporting an internal vehicle through ``getJunctionFoes``
        before that vehicle's rear has cleared every mapped conflict point.  A
        movement-level fallback interval is not sufficient here: it starts at
        the current frame and can expire before the vehicle reaches a later
        crossing point.  Bind the vehicle to its actual internal connection and
        return the lane-specific future intervals.  ``None`` means the geometry
        could not be proved and callers must remain fail-closed; an empty tuple
        means the concrete lane pair is nonconflicting or already cleared.
        """

        if libsumo is None or not other.inside_target_junction:
            return None
        rows = self.conflict_matrix.get("matrix", self.conflict_matrix)
        relation = rows.get(request.movement_id, {}).get(other.movement_id, {})
        evidence = relation.get("geometry_evidence", {})
        conflict_points = tuple(evidence.get("crossing_points", ())) + tuple(
            evidence.get("merge_points", ())
        )
        if not conflict_points:
            return None

        ego_movement = next(
            (
                item
                for item in self.movement_map.get("movements", ())
                if item.get("movement") == request.movement_id
            ),
            None,
        )
        other_movement = next(
            (
                item
                for item in self.movement_map.get("movements", ())
                if item.get("movement") == other.movement_id
            ),
            None,
        )
        if ego_movement is None or other_movement is None:
            return None
        ego_connections = [
            connection
            for connection in ego_movement.get("connection_lanes", ())
            if str(connection.get("from_lane", "")) == request.lane_id
        ]
        other_connections = [
            connection
            for connection in other_movement.get("connection_lanes", ())
            if other.lane_id
            in tuple(str(value) for value in connection.get("internal_lanes", ()))
        ]
        if not ego_connections or len(other_connections) != 1:
            return None
        other_connection = other_connections[0]
        other_path = tuple(
            str(value) for value in other_connection.get("internal_lanes", ())
        )
        if other.lane_id not in other_path:
            return None

        if relation.get("movement_a") == request.movement_id:
            ego_side, other_side = "a", "b"
        elif relation.get("movement_b") == request.movement_id:
            ego_side, other_side = "b", "a"
        else:
            return None
        ego_from_lanes = {
            str(connection.get("from_lane", "")) for connection in ego_connections
        }
        ego_internal_paths = [
            {str(value) for value in connection.get("internal_lanes", ())}
            for connection in ego_connections
        ]
        ego_to_lanes = {
            str(connection.get("to_lane", "")) for connection in ego_connections
        }
        other_from_lane = str(other_connection.get("from_lane", ""))
        other_to_lane = str(other_connection.get("to_lane", ""))
        applicable_distances: list[float] = []
        resolved_points = 0
        for point in conflict_points:
            distance = point.get(f"distance_from_stop_line_{other_side}_m")
            if not isinstance(distance, (int, float)):
                continue
            ego_incoming = {
                str(value) for value in point.get(f"incoming_lanes_{ego_side}", ())
            }
            other_incoming = {
                str(value) for value in point.get(f"incoming_lanes_{other_side}", ())
            }
            point_ego_lane = str(point.get(f"lane_{ego_side}", ""))
            point_other_lane = str(point.get(f"lane_{other_side}", ""))
            outgoing_lane = str(point.get("outgoing_lane", ""))
            if outgoing_lane:
                resolved_points += 1
                if other_to_lane == outgoing_lane and outgoing_lane in ego_to_lanes:
                    applicable_distances.append(float(distance))
                continue
            if not point_other_lane and not other_incoming:
                continue
            resolved_points += 1
            ego_matches = bool(
                (not ego_incoming or ego_incoming & ego_from_lanes)
                and (
                    not point_ego_lane
                    or any(point_ego_lane in path for path in ego_internal_paths)
                )
            )
            other_matches = bool(
                (not point_other_lane or point_other_lane in other_path)
                and (not other_incoming or other_from_lane in other_incoming)
            )
            if ego_matches and other_matches:
                applicable_distances.append(float(distance))
        if resolved_points == 0:
            return None
        if not applicable_distances:
            return ()

        try:
            current_progress = sum(
                self._sumo_lane_length(libsumo, lane_id)
                for lane_id in other_path[: other_path.index(other.lane_id)]
            ) + float(other.lane_position)
            vehicle_length = float(libsumo.vehicle.getLength(other.vehicle_id))
        except (AttributeError, KeyError, TypeError, ValueError):
            return None
        clearance_buffer = float(
            self.rule_config["safety"].get("conflict_point_clearance_buffer_m", 1.0)
        )
        acceleration = 2.6 if other.vehicle_type == "ICV" else 1.5
        occupancies: list[ConflictOccupancy] = []
        for distance in sorted(set(applicable_distances)):
            remaining_to_point = distance - current_progress
            clearance_distance = remaining_to_point + vehicle_length + clearance_buffer
            if clearance_distance <= 1.0e-9:
                continue
            entry_time = (
                0.0
                if remaining_to_point <= 1.0e-9
                else _accelerating_travel_time(
                    remaining_to_point,
                    speed=float(other.speed),
                    acceleration=acceleration,
                    speed_limit=13.89,
                )
            )
            exit_time = _accelerating_travel_time(
                max(0.0, clearance_distance),
                speed=float(other.speed),
                acceleration=acceleration,
                speed_limit=13.89,
            )
            occupancies.append(
                ConflictOccupancy(entry_time, max(entry_time, exit_time))
            )
        return tuple(occupancies)

    def _inside_vehicle_has_cleared_pair_conflict(
        self,
        *,
        ego: VehicleState,
        other: VehicleState,
        libsumo: Any | None,
    ) -> bool:
        """Confirm the inside vehicle's rear cleared its lane-resolved pair points.

        Movement-level conflict matrices intentionally over-approximate all lane
        alternatives. Once a vehicle is on an internal lane, bind the relation
        to its actual SUMO connection. A parallel internal path with no pair
        point is nonconflicting; an applicable point is cleared only after the
        rear bumper plus a configured buffer passes its path distance.
        """
        if libsumo is None or not other.inside_target_junction:
            return False

        rows = self.conflict_matrix.get("matrix", self.conflict_matrix)
        relation = rows.get(ego.movement_id, {}).get(other.movement_id, {})
        evidence = relation.get("geometry_evidence", {})
        conflict_points = tuple(evidence.get("crossing_points", ())) + tuple(
            evidence.get("merge_points", ())
        )
        other_movement = next(
            (
                item
                for item in self.movement_map.get("movements", ())
                if item.get("movement") == other.movement_id
            ),
            None,
        )
        ego_movement = next(
            (
                item
                for item in self.movement_map.get("movements", ())
                if item.get("movement") == ego.movement_id
            ),
            None,
        )
        if ego_movement is None or other_movement is None or not conflict_points:
            return False

        other_connections = [
            connection
            for connection in other_movement.get("connection_lanes", ())
            if other.lane_id
            in tuple(str(value) for value in connection.get("internal_lanes", ()))
        ]
        ego_connection_lane_ids = {ego.lane_id}
        try:
            _, target_incoming_lane = _target_stop_line(ego, self.movement_map)
        except (KeyError, StopIteration, TypeError, ValueError):
            target_incoming_lane = ""
        if target_incoming_lane:
            # An approaching vehicle can still be on an upstream edge.  Bind
            # its geometry to the final incoming lane selected for this
            # movement, which is the same lane used by reservation planning.
            ego_connection_lane_ids.add(target_incoming_lane)
        ego_connections = [
            connection
            for connection in ego_movement.get("connection_lanes", ())
            if (
                str(connection.get("from_lane", "")) in ego_connection_lane_ids
                or bool(
                    ego_connection_lane_ids
                    & {str(value) for value in connection.get("internal_lanes", ())}
                )
            )
        ]
        if len(other_connections) != 1 or not ego_connections:
            return self._legacy_inside_vehicle_has_cleared_pair_conflict(
                ego_movement_id=ego.movement_id,
                other=other,
                conflict_points=tuple(evidence.get("crossing_points", ())),
                other_movement=other_movement,
                libsumo=libsumo,
            )
        other_connection = other_connections[0]
        other_path = tuple(
            str(value) for value in other_connection.get("internal_lanes", ())
        )
        if other.lane_id not in other_path:
            return False

        if relation.get("movement_a") == ego.movement_id:
            ego_side, other_side = "a", "b"
        elif relation.get("movement_b") == ego.movement_id:
            ego_side, other_side = "b", "a"
        else:
            return False
        other_from_lane = str(other_connection.get("from_lane", ""))
        other_to_lane = str(other_connection.get("to_lane", ""))
        ego_from_lanes = {
            str(connection.get("from_lane", "")) for connection in ego_connections
        }
        ego_to_lanes = {
            str(connection.get("to_lane", "")) for connection in ego_connections
        }
        applicable_distances: list[float] = []
        resolved_points = 0
        for point in conflict_points:
            distance_key = f"distance_from_stop_line_{other_side}_m"
            distance = point.get(distance_key)
            if not isinstance(distance, (int, float)):
                continue
            ego_incoming = {
                str(value) for value in point.get(f"incoming_lanes_{ego_side}", ())
            }
            other_incoming = {
                str(value) for value in point.get(f"incoming_lanes_{other_side}", ())
            }
            point_other_lane = str(point.get(f"lane_{other_side}", ""))
            outgoing_lane = str(point.get("outgoing_lane", ""))
            if outgoing_lane:
                resolved_points += 1
                if other_to_lane == outgoing_lane and outgoing_lane in ego_to_lanes:
                    applicable_distances.append(float(distance))
                continue
            if not point_other_lane and not other_incoming:
                continue
            resolved_points += 1
            ego_matches = not ego_incoming or bool(ego_incoming & ego_from_lanes)
            other_matches = bool(
                (point_other_lane and point_other_lane in other_path)
                or (other_incoming and other_from_lane in other_incoming)
            )
            if ego_matches and other_matches:
                applicable_distances.append(float(distance))

        if resolved_points == 0:
            return False
        if not applicable_distances:
            return True

        try:
            vehicle_length = float(libsumo.vehicle.getLength(other.vehicle_id))
            clearance_buffer = float(
                self.rule_config["safety"].get("conflict_point_clearance_buffer_m", 1.0)
            )
            current_progress = sum(
                self._sumo_lane_length(libsumo, path_lane)
                for path_lane in other_path[: other_path.index(other.lane_id)]
            ) + float(other.lane_position)
        except (AttributeError, KeyError, TypeError, ValueError):
            return False
        return all(
            current_progress + 1.0e-9 >= distance + vehicle_length + clearance_buffer
            for distance in applicable_distances
        )

    def _legacy_inside_vehicle_has_cleared_pair_conflict(
        self,
        *,
        ego_movement_id: str,
        other: VehicleState,
        conflict_points: tuple[dict[str, Any], ...],
        other_movement: dict[str, Any],
        libsumo: Any,
    ) -> bool:
        """Fallback for legacy/synthetic scenes without an incoming-lane binding."""

        pair_points: list[tuple[str, float, float]] = []
        movement_internal_lanes = {
            str(lane) for lane in other_movement.get("internal_lanes", ())
        }
        for point in conflict_points:
            matching_lanes = [
                str(lane_id)
                for lane_id in (point.get("lane_a"), point.get("lane_b"))
                if lane_id in movement_internal_lanes
            ]
            if len(matching_lanes) != 1:
                return False
            x, y = point.get("x"), point.get("y")
            if not isinstance(x, (int, float)) or not isinstance(y, (int, float)):
                return False
            pair_points.append((matching_lanes[0], float(x), float(y)))
        if not pair_points:
            return False
        try:
            vehicle_length = float(libsumo.vehicle.getLength(other.vehicle_id))
            clearance_buffer = float(
                self.rule_config["safety"].get("conflict_point_clearance_buffer_m", 1.0)
            )
            cleared: list[bool] = []
            for lane_id, x, y in pair_points:
                internal_path = _movement_internal_path(
                    other_movement,
                    current_lane_id=other.lane_id,
                    point_lane_id=lane_id,
                )
                if internal_path is None:
                    return False
                current_progress = sum(
                    self._sumo_lane_length(libsumo, path_lane)
                    for path_lane in internal_path[: internal_path.index(other.lane_id)]
                ) + float(other.lane_position)
                required_progress = (
                    sum(
                        self._sumo_lane_length(libsumo, path_lane)
                        for path_lane in internal_path[: internal_path.index(lane_id)]
                    )
                    + _project_point_onto_polyline_distance(
                        self._sumo_lane_shape(libsumo, lane_id), (x, y)
                    )
                    + vehicle_length
                    + clearance_buffer
                )
                cleared.append(current_progress + 1.0e-9 >= required_progress)
        except (AttributeError, KeyError, TypeError, ValueError):
            return False
        del ego_movement_id
        return bool(cleared and all(cleared))

    def _sumo_lane_shape(
        self, libsumo: Any, lane_id: str
    ) -> tuple[tuple[float, float], ...]:
        shape = self._lane_shape_cache.get(lane_id)
        if shape is None:
            shape = tuple(
                (float(x), float(y)) for x, y in libsumo.lane.getShape(lane_id)
            )
            if len(shape) < 2:
                raise ValueError(f"SUMO lane {lane_id!r} has no usable shape")
            self._lane_shape_cache[lane_id] = shape
        return shape

    def _sumo_lane_length(self, libsumo: Any, lane_id: str) -> float:
        length = self._lane_length_cache.get(lane_id)
        if length is None:
            try:
                length = float(libsumo.lane.getLength(lane_id))
            except (AttributeError, TypeError, ValueError):
                shape = self._sumo_lane_shape(libsumo, lane_id)
                length = sum(
                    math.hypot(x2 - x1, y2 - y1)
                    for (x1, y1), (x2, y2) in zip(shape, shape[1:], strict=False)
                )
            if length <= 0.0:
                raise ValueError(f"SUMO lane {lane_id!r} has invalid length")
            self._lane_length_cache[lane_id] = length
        return length

    def _immediate_entry_safety_decision(
        self,
        *,
        request: ICVRequest,
        context: SafetyContext,
        simulation_time: float,
    ) -> SafetyDecision:
        probe_grant = Grant(
            grant_id=f"immediate_entry_probe_{request.vehicle_id}",
            vehicle_id=request.vehicle_id,
            movement_id=request.movement_id,
            phase_id="immediate_entry_probe",
            issued_time=simulation_time,
            valid_from=simulation_time,
            valid_until=simulation_time + self.timing.vehicle_decision_interval,
        )
        return self.safety_gate.evaluate(
            request=request,
            grant=probe_grant,
            simulation_time=simulation_time,
            context=context,
        )

    def _downstream_available(self, state: VehicleState) -> bool:
        movement = next(
            (
                item
                for item in self.movement_map.get("movements", ())
                if item.get("movement") == state.movement_id
            ),
            None,
        )
        if movement is None:
            return False
        outgoing_edge = str(movement.get("outgoing_edge", ""))
        target_lanes = _movement_target_exit_lanes(movement)
        positions = [
            float(other.lane_position)
            + max(0.0, float(other.speed))
            * float(
                self.rule_config["safety"].get("downstream_projection_seconds", 1.0)
            )
            for other in self.state_by_vehicle.values()
            if other.vehicle_id != state.vehicle_id
            and other.edge_id == outgoing_edge
            and (not target_lanes or other.lane_id in target_lanes)
        ]
        nearest_space = min(positions) if positions else 120.0
        return nearest_space >= float(
            self.rule_config["safety"].get("downstream_min_space", 8.0)
        )

    def _sumo_safety_authority_enabled(
        self,
        libsumo: Any,
        vehicle_id: str,
        *,
        allow_junction_priority_override: bool = False,
    ) -> bool:
        try:
            speed_mode = int(libsumo.vehicle.getSpeedMode(vehicle_id))
        except Exception:
            return True
        required_bits = (
            SUMO_RESERVED_PRIORITY_SPEED_MODE
            if allow_junction_priority_override
            else SUMO_NATIVE_SPEED_MODE
        )
        return speed_mode & required_bits == required_bits

    def _set_icv_junction_priority_override(
        self, libsumo: Any, vehicle_id: str, *, enabled: bool
    ) -> None:
        desired_mode = (
            SUMO_RESERVED_PRIORITY_SPEED_MODE
            if enabled
            else SUMO_NATIVE_SPEED_MODE
        )
        try:
            current_mode = int(libsumo.vehicle.getSpeedMode(vehicle_id))
            if current_mode != desired_mode:
                libsumo.vehicle.setSpeedMode(vehicle_id, desired_mode)
        except Exception:
            return
        if enabled:
            self.junction_priority_override_vehicle_ids.add(vehicle_id)
        else:
            self.junction_priority_override_vehicle_ids.discard(vehicle_id)

    def _controlled_priority_override_allowed(
        self,
        state: VehicleState,
        *,
        crossing_authorized: bool,
        physical_icv_conflict_vehicle_ids: tuple[str, ...],
        physical_hdv_conflict_vehicle_ids: tuple[str, ...],
    ) -> bool:
        """Keep SUMO arbitration for every physically unresolved conflict."""

        if not crossing_authorized:
            return False
        if state.inside_target_junction:
            # Never re-enable a junction stop while the vehicle is already
            # traversing an internal lane.
            return True
        suppress = bool(
            physical_icv_conflict_vehicle_ids or physical_hdv_conflict_vehicle_ids
        )
        if suppress:
            self.junction_priority_override_suppressed_step_count += 1
            self.junction_priority_override_suppressed_vehicle_ids.add(state.vehicle_id)
        return not suppress

    def _native_clearance_priority_override_allowed(
        self,
        state: VehicleState,
        *,
        libsumo: Any,
        simulation_time: float,
    ) -> bool:
        """Use priority override only to clear a genuinely stalled native ICV.

        A normally moving vehicle already admitted by SUMO keeps SUMO's full
        junction arbitration. Removing the priority bit as soon as it enters
        can force a conflicting native vehicle into emergency braking. The
        override is therefore an anti-stall recovery action, guarded by the
        same rolling physical-conflict checks as controlled entry.
        """

        if (
            not state.inside_target_junction
            or state.vehicle_id not in self.sumo_native_clearance_vehicle_ids
        ):
            return False
        stopped_threshold = float(
            self.rule_config.get("metrics", {}).get("stopped_speed_threshold", 0.1)
        )
        activation_speed = float(
            self.rule_config.get("integration", {}).get(
                "sumo_native_clearance_override_speed_threshold_mps",
                max(1.0, stopped_threshold),
            )
        )
        if float(state.speed) > activation_speed + 1.0e-9:
            return False
        context = self._safety_context_for(
            state,
            libsumo=libsumo,
            simulation_time=simulation_time,
            immediate_entry_prediction=True,
        )
        return not bool(
            context.physical_icv_conflict_vehicle_ids
            or context.physical_hdv_conflict_vehicle_ids
        )

    def _apply_unsafe_speed_mode_fallback(
        self, libsumo: Any, state: VehicleState
    ) -> None:
        if state.vehicle_id not in self.unsafe_speed_mode_vehicle_ids:
            self.hard_counters["unsafe_icv_speed_mode_count"] += 1
            self.unsafe_speed_mode_vehicle_ids.add(state.vehicle_id)
        stop_edge, stop_lane = _target_stop_line(state, self.movement_map)
        self.wait_controller.apply_wait(
            libsumo,
            vehicle_id=state.vehicle_id,
            edge_id=stop_edge,
            lane_id=stop_lane,
            distance_to_stop_line=_distance_to_stop_line(state, self.rule_config),
        )

    def _wait_stop_line_buffer(
        self,
        *,
        state: VehicleState,
        control_row: dict[str, Any],
        simulation_time: float,
    ) -> float:
        """Return the longitudinal WAIT buffer for one execution decision."""

        del state, control_row, simulation_time
        return float(self.wait_controller.stop_line_buffer)

    def _native_longitudinal_wait_following_allowed(
        self,
        *,
        state: VehicleState,
        stop_line_buffer: float,
    ) -> bool:
        """Delegate a reversible queued approach to SUMO car following."""

        leader_id, leader_gap = self._longitudinal_leader_info(state)
        if not leader_id or leader_gap is None or float(leader_gap) < 0.0:
            return False
        leader = self.state_by_vehicle.get(leader_id)
        if leader is None or float(leader.speed) >= float(state.speed) - 1.0e-9:
            return False
        distance = max(0.0, _distance_to_stop_line(state, self.rule_config))
        speed = max(0.0, float(state.speed))
        available = max(0.0, distance - float(stop_line_buffer))
        reaction = speed * self.timing.vehicle_decision_interval
        braking = speed * speed / (2.0 * self.wait_controller.comfortable_deceleration)
        return bool(reaction + braking <= available + 1.0e-9)

    def _record_hdv_dynamics(self, vehicle_states: list[VehicleState]) -> None:
        for state in vehicle_states:
            if state.vehicle_type != "HDV":
                continue
            leader_id, leader_gap = self.leader_info_by_vehicle.get(
                state.vehicle_id, (None, None)
            )
            if leader_id:
                self.leader_detected_count += 1
            if state.speed < float(
                self.rule_config["metrics"]["stopped_speed_threshold"]
            ):
                self.hdv_dynamics_counts["STOPPED"] += 1
                if leader_id:
                    self.stopped_by_leader_count += 1
                else:
                    self.stopped_by_congestion_count += 1
                if self.wait_controller.stop_constraint_active(state.vehicle_id):
                    self.stopped_at_rule_constraint_count += 1
            elif (
                leader_id
                and leader_gap is not None
                and leader_gap
                <= float(self.rule_config["metrics"]["following_gap_threshold"])
            ):
                self.hdv_dynamics_counts["FOLLOWING"] += 1
                self.following_state_count += 1
            elif state.acceleration <= float(
                self.rule_config["metrics"]["decelerating_acceleration_threshold"]
            ):
                self.hdv_dynamics_counts["DECELERATING"] += 1
            else:
                self.hdv_dynamics_counts["FREE_DRIVING"] += 1

    def _stabilize_active_reservations(self, simulation_time: float) -> None:
        active = [
            grant
            for grant in self.grant_manager.grants.values()
            if grant.valid_at(simulation_time)
            and grant.reserved_entry_time is not None
            and grant.reserved_exit_time is not None
        ]
        maximum_repairs = max(1, len(active) * len(active) * 2)
        grace = self.reservation_manager.config.validity_grace_seconds
        traversal = self.reservation_manager.config.traversal_seconds
        for _ in range(maximum_repairs):
            violation: tuple[Grant, Grant] | None = None
            for index, left in enumerate(active):
                for right in active[index + 1 :]:
                    if _movement_conflicts(
                        self.conflict_matrix,
                        left.movement_id,
                        right.movement_id,
                    ) and not self._grants_have_safe_reservations(left, right):
                        violation = (left, right)
                        break
                if violation is not None:
                    break
            if violation is None:
                return
            movable = [
                grant
                for grant in violation
                if self._grant_is_physically_displaceable(
                    grant,
                    simulation_time,
                )
            ]
            if not movable:
                newest = max(
                    violation,
                    key=lambda item: (
                        float(item.issued_time),
                        item.vehicle_id,
                    ),
                )
                if self._grant_is_physically_displaceable(
                    newest,
                    simulation_time,
                    enforce_retime_limit=False,
                ):
                    self._revoke_grant_for_atomic_replan(
                        newest,
                        reason="reservation_retime_budget_conflict",
                        simulation_time=simulation_time,
                    )
                    active.remove(newest)
                    continue
                return
            grant = max(
                movable,
                key=lambda item: (
                    float(item.issued_time),
                    float(item.reserved_entry_time or simulation_time),
                    item.vehicle_id,
                ),
            )
            blockers = [
                _window_from_grant(other)
                for other in active
                if other.vehicle_id != grant.vehicle_id
            ]
            new_entry = self.reservation_manager.next_safe_entry(
                movement_id=grant.movement_id,
                lane_id=grant.reserved_lane_id or "",
                initial_entry=max(
                    simulation_time,
                    float(grant.reserved_entry_time or simulation_time),
                ),
                blockers=blockers,
            )
            previous_entry = float(grant.reserved_entry_time or simulation_time)
            if new_entry <= previous_entry + 1.0e-9:
                return
            changed = self._apply_reservation_retime(
                grant,
                entry_time=new_entry,
                exit_time=new_entry + traversal,
                lane_id=grant.reserved_lane_id or "",
                simulation_time=simulation_time,
                valid_until=new_entry + traversal + grace,
            )
            self.reservation_consistency_retime_count += int(changed)

    def _revalidate_active_reservations_against_fixed_occupancies(
        self,
        simulation_time: float,
        *,
        libsumo: Any | None = None,
        fixed_occupancies: Sequence[ReservationWindow] | None = None,
    ) -> None:
        """Repair an uncommitted slot when a physical trajectory changes."""

        integration = self.rule_config.get("integration", {})
        if not bool(integration.get("rolling_fixed_occupancy_revalidation", True)):
            return
        coordination = self.rule_config.get("coordination", {})
        retime_deadband = float(
            coordination.get("reservation_fixed_occupancy_retime_deadband_seconds", 0.0)
        )
        if not math.isfinite(retime_deadband) or retime_deadband < 0.0:
            raise ValueError(
                "reservation_fixed_occupancy_retime_deadband_seconds must be "
                "finite and non-negative"
            )
        grace = self.reservation_manager.config.validity_grace_seconds
        traversal = self.reservation_manager.config.traversal_seconds
        grants = sorted(
            (
                grant
                for grant in self.grant_manager.grants.values()
                if grant.valid_at(simulation_time)
                and grant.phase_id == "reservation_timeline"
                and grant.reserved_entry_time is not None
                and grant.reserved_exit_time is not None
            ),
            key=_reservation_priority_key,
        )
        repaired_active_schedule = False
        for grant in grants:
            state = self.state_by_vehicle.get(grant.vehicle_id)
            if state is None or state.inside_target_junction:
                continue
            if self._fixed_occupancy_revalidation_owned_by_rolling_planner(
                grant,
                simulation_time,
            ):
                continue
            request = self.request_manager.get(grant.vehicle_id)
            if request is None:
                request = self._request_from_state(state, simulation_time)
            fixed = (
                [
                    window
                    for window in fixed_occupancies
                    if window.vehicle_id != grant.vehicle_id
                ]
                if fixed_occupancies is not None
                else self._fixed_reservation_occupancies(
                    simulation_time,
                    libsumo=libsumo,
                    requests=[request],
                    include_all_approaching_hdv=True,
                )
            )
            current = _window_from_grant(grant)
            unsafe_fixed = [
                window
                for window in fixed
                if grant.vehicle_id not in window.nonblocking_vehicle_ids
                and (
                    (
                        bool(current.lane_id)
                        and bool(window.lane_id)
                        and current.lane_id == window.lane_id
                        and abs(current.entry_time - window.entry_time) + 1.0e-9
                        < self.reservation_manager.config.same_lane_headway_seconds
                    )
                    or (
                        _movement_conflicts(
                            self.conflict_matrix,
                            current.movement_id,
                            window.movement_id,
                        )
                        and (
                            window.blocks_until_vehicle_clears
                            or not self.reservation_manager.windows_have_safe_pet(
                                current, window
                            )
                        )
                    )
                )
            ]
            if not unsafe_fixed:
                continue

            previously_revalidated = all(
                (grant.grant_id, window.vehicle_id)
                in self.reservation_fixed_occupancy_revalidated_pairs
                for window in unsafe_fixed
            )
            self.reservation_fixed_occupancy_revalidated_pairs.update(
                (grant.grant_id, window.vehicle_id) for window in unsafe_fixed
            )

            event: dict[str, Any] = {
                "simulation_time": float(simulation_time),
                "vehicle_id": grant.vehicle_id,
                "movement_id": grant.movement_id,
                "previous_entry_time": float(grant.reserved_entry_time),
                "fixed_blocker_vehicle_ids": sorted(
                    window.vehicle_id for window in unsafe_fixed
                ),
                "fixed_blocker_sources": sorted(
                    {window.source for window in unsafe_fixed}
                ),
            }
            physical_icv_blocker = any(
                (blocker_state := self.state_by_vehicle.get(window.vehicle_id))
                is not None
                and blocker_state.vehicle_type == "ICV"
                for window in unsafe_fixed
            )
            event["physical_icv_blocker"] = physical_icv_blocker
            irrevocably_committed = bool(
                state.vehicle_id in self.execution_right_vehicle_ids
                or state.vehicle_id in self.crossing_commitment_vehicle_ids
                or state.vehicle_id in self.crossing_authorized_vehicle_ids
                or self._crossing_commitment_required(state)
            )
            if irrevocably_committed:
                if previously_revalidated:
                    continue
                self.reservation_fixed_occupancy_unavoidable_count += 1
                event["action"] = "retain_physically_committed_reservation"
                self._record_fixed_occupancy_revalidation_event(event)
                continue

            if (
                self._grant_retime_budget_exhausted(grant)
                and not previously_revalidated
            ):
                comfortably_displaceable = self._grant_is_physically_displaceable(
                    grant,
                    simulation_time,
                    enforce_retime_limit=False,
                )
                same_tick_wait_displaceable = self._grant_is_physically_displaceable(
                    grant,
                    simulation_time,
                    enforce_retime_limit=False,
                    allow_same_tick_wait=True,
                )
                if comfortably_displaceable or same_tick_wait_displaceable:
                    revoke_reason = (
                        "reservation_fixed_icv_conflict_atomic_replan"
                        if physical_icv_blocker
                        else "reservation_retime_budget_fixed_occupancy_conflict"
                    )
                    self._revoke_grant_for_atomic_replan(
                        grant,
                        reason=revoke_reason,
                        simulation_time=simulation_time,
                    )
                    self.reservation_fixed_occupancy_revoke_count += 1
                    event["action"] = "revoke_after_fixed_occupancy_retime_budget"
                    event["same_tick_wait_replan"] = bool(
                        same_tick_wait_displaceable and not comfortably_displaceable
                    )
                else:
                    self.reservation_fixed_occupancy_unavoidable_count += 1
                    event["action"] = (
                        "retain_non_displaceable_after_fixed_occupancy_retime_budget"
                    )
                self._record_fixed_occupancy_revalidation_event(event)
                continue

            active = self._fixed_revalidation_active_reservation_windows(
                grant,
                simulation_time,
            )
            new_entry = self.reservation_manager.next_safe_entry(
                movement_id=request.movement_id,
                lane_id=request.lane_id,
                initial_entry=max(
                    float(simulation_time),
                    float(request.estimated_arrival_time),
                    float(grant.reserved_entry_time),
                ),
                blockers=active + fixed,
            )
            event["replanned_entry_time"] = float(new_entry)
            original_entry = (
                float(grant.original_reserved_entry_time)
                if grant.original_reserved_entry_time is not None
                else float(grant.reserved_entry_time)
            )
            within_planning_horizon = bool(
                new_entry
                <= simulation_time
                + self.reservation_manager.config.planning_horizon_seconds
                + 1.0e-9
            )
            within_maximum_delay = bool(
                new_entry
                <= original_entry
                + self.reservation_manager.config.maximum_delay_seconds
                + 1.0e-9
            )
            event["within_planning_horizon"] = within_planning_horizon
            event["within_maximum_delay"] = within_maximum_delay
            if (
                within_planning_horizon
                and within_maximum_delay
                and self._reservation_retime_is_dynamically_executable(
                    state=state,
                    entry_time=new_entry,
                    simulation_time=simulation_time,
                )
            ):
                changed = self._apply_reservation_retime(
                    grant,
                    entry_time=new_entry,
                    exit_time=new_entry + traversal,
                    lane_id=request.lane_id,
                    simulation_time=simulation_time,
                    valid_until=new_entry + traversal + grace,
                    retime_counter_deadband_seconds=retime_deadband,
                    consume_retime_budget=not previously_revalidated,
                )
                if changed:
                    repaired_active_schedule = True
                    self.reservation_fixed_occupancy_retime_count += 1
                    event["action"] = "retime_behind_fixed_occupancy"
                    self._record_fixed_occupancy_revalidation_event(event)
                continue

            comfortably_displaceable = self._grant_is_physically_displaceable(
                grant,
                simulation_time,
                enforce_retime_limit=False,
            )
            same_tick_wait_displaceable = self._grant_is_physically_displaceable(
                grant,
                simulation_time,
                enforce_retime_limit=False,
                allow_same_tick_wait=True,
            )
            if comfortably_displaceable or same_tick_wait_displaceable:
                revoke_reason = (
                    "rolling_fixed_icv_conflict_atomic_replan"
                    if physical_icv_blocker
                    else "rolling_fixed_occupancy_conflict"
                )
                self._revoke_grant_for_atomic_replan(
                    grant,
                    reason=revoke_reason,
                    simulation_time=simulation_time,
                )
                self.reservation_fixed_occupancy_revoke_count += 1
                event["action"] = "revoke_for_atomic_replan"
                event["same_tick_wait_replan"] = bool(
                    same_tick_wait_displaceable and not comfortably_displaceable
                )
            else:
                self.reservation_fixed_occupancy_unavoidable_count += 1
                event["action"] = "retain_no_executable_retime_or_stop"
            self._record_fixed_occupancy_revalidation_event(event)
        if repaired_active_schedule:
            # The fixed-occupancy repair preserves an older grant ahead of any
            # younger, still-displaceable grant. Restore pairwise consistency
            # by moving those younger grants after the repaired physical slot.
            self._stabilize_active_reservations(simulation_time)

    def _fixed_occupancy_revalidation_owned_by_rolling_planner(
        self,
        grant: Grant,
        simulation_time: float,
    ) -> bool:
        """Return whether the active planner will replace this provisional slot."""

        return False

    def _fixed_revalidation_active_reservation_windows(
        self,
        grant: Grant,
        simulation_time: float,
    ) -> list[ReservationWindow]:
        """Keep only immutable or earlier active grants as repair blockers."""

        current_priority = _reservation_priority_key(grant)
        active_grant_by_vehicle = {
            other.vehicle_id: other
            for other in self.grant_manager.grants.values()
            if other.valid_at(simulation_time)
            and other.reserved_entry_time is not None
            and other.reserved_exit_time is not None
        }
        retained: list[ReservationWindow] = []
        for window in self._active_reservation_windows(simulation_time):
            if window.vehicle_id == grant.vehicle_id:
                continue
            other = active_grant_by_vehicle.get(window.vehicle_id)
            if (
                other is None
                or _reservation_priority_key(other) <= current_priority
                or not self._grant_is_physically_displaceable(
                    other,
                    simulation_time,
                    enforce_retime_limit=False,
                )
            ):
                retained.append(window)
        return retained

    def _update_native_hdv_stop_tracking(self, simulation_time: float) -> None:
        """Track head-of-lane native HDVs without issuing any HDV command."""

        active_ids = set(self.state_by_vehicle)
        for vehicle_id in tuple(self.native_hdv_stop_since):
            if vehicle_id not in active_ids:
                self.native_hdv_stop_since.pop(vehicle_id, None)
        for vehicle_id in tuple(self.native_hdv_service_vehicle_ids):
            state = self.state_by_vehicle.get(vehicle_id)
            if (
                state is None
                or state.inside_target_junction
                or _is_outgoing_or_past_target(state, self.movement_map)
            ):
                self.native_hdv_service_vehicle_ids.discard(vehicle_id)
                self.native_hdv_service_activated_at.pop(vehicle_id, None)
                self.native_hdv_stop_since.pop(vehicle_id, None)
                self._record_native_hdv_service_event(
                    {
                        "simulation_time": float(simulation_time),
                        "vehicle_id": vehicle_id,
                        "action": (
                            "release_after_native_entry"
                            if state is not None and state.inside_target_junction
                            else "release_after_native_service"
                        ),
                    }
                )

        stopline_distance = float(
            self.rule_config.get("coordination", {}).get(
                "native_hdv_service_stopline_distance_m", 1.0
            )
        )
        stopped_speed = float(
            self.rule_config.get("metrics", {}).get("stopped_speed_threshold", 0.1)
        )
        for state in self.state_by_vehicle.values():
            if state.vehicle_type != "HDV":
                continue
            if state.vehicle_id in self.native_hdv_service_vehicle_ids:
                continue
            leader_id, _ = self._longitudinal_leader_info(state)
            stopped_head = bool(
                not state.inside_target_junction
                and _inside_control_zone(state, self.movement_map, self.rule_config)
                and _distance_to_stop_line(state, self.rule_config)
                <= stopline_distance + 1.0e-9
                and float(state.speed) <= stopped_speed + 1.0e-9
                and leader_id is None
                and self._downstream_available(state)
            )
            if stopped_head:
                self.native_hdv_stop_since.setdefault(
                    state.vehicle_id, float(simulation_time)
                )
            else:
                self.native_hdv_stop_since.pop(state.vehicle_id, None)
                if state.vehicle_id not in self.native_hdv_service_vehicle_ids:
                    self.native_hdv_service_recovery_deferred_hdv_ids.discard(
                        state.vehicle_id
                    )

    def _update_native_hdv_service_protection(self, simulation_time: float) -> None:
        """Create a finite ICV-only gap so a waiting HDV can use SUMO priority."""

        coordination = self.rule_config.get("coordination", {})
        if not bool(coordination.get("native_hdv_service_protection", True)):
            self.native_hdv_service_vehicle_ids.clear()
            self.native_hdv_service_activated_at.clear()
            self.native_hdv_service_recovery_vehicle_ids.clear()
            self.native_hdv_service_recovery_remaining_by_vehicle.clear()
            self.native_hdv_service_recovery_deferred_hdv_ids.clear()
            return
        wait_threshold = float(
            coordination.get("native_hdv_service_wait_threshold_seconds", 4.0)
        )
        if wait_threshold <= 0.0:
            raise ValueError(
                "native_hdv_service_wait_threshold_seconds must be positive"
            )
        for vehicle_id, stopped_since in tuple(self.native_hdv_stop_since.items()):
            state = self.state_by_vehicle.get(vehicle_id)
            if state is None or state.vehicle_type != "HDV":
                continue
            stopped_duration = max(
                float(state.waiting_time), float(simulation_time) - stopped_since
            )
            if stopped_duration + 1.0e-9 < wait_threshold:
                continue
            if vehicle_id not in self.native_hdv_service_vehicle_ids:
                recovery_blockers = self._native_hdv_service_recovery_blockers(
                    state.movement_id,
                    simulation_time=simulation_time,
                )
                if recovery_blockers:
                    if (
                        vehicle_id
                        not in self.native_hdv_service_recovery_deferred_hdv_ids
                    ):
                        self.native_hdv_service_recovery_deferred_hdv_ids.add(
                            vehicle_id
                        )
                        self.native_hdv_service_recovery_deferral_count += 1
                        self._record_native_hdv_service_event(
                            {
                                "simulation_time": float(simulation_time),
                                "vehicle_id": vehicle_id,
                                "movement_id": state.movement_id,
                                "recovery_icv_vehicle_ids": list(recovery_blockers),
                                "action": "defer_service_for_icv_recovery",
                            }
                        )
                    continue
                self.native_hdv_service_vehicle_ids.add(vehicle_id)
                self.native_hdv_service_activated_at[vehicle_id] = float(
                    simulation_time
                )
                self.native_hdv_service_recovery_deferred_hdv_ids.discard(vehicle_id)
                if vehicle_id not in self.native_hdv_service_activated_vehicle_ids:
                    self.native_hdv_service_activated_vehicle_ids.add(vehicle_id)
                    self.native_hdv_service_activation_count += 1
                self._record_native_hdv_service_event(
                    {
                        "simulation_time": float(simulation_time),
                        "vehicle_id": vehicle_id,
                        "movement_id": state.movement_id,
                        "waiting_time": float(state.waiting_time),
                        "stopped_duration": float(stopped_duration),
                        "action": "activate_native_hdv_service",
                    }
                )

        if not self.native_hdv_service_vehicle_ids:
            return
        self.native_hdv_service_decision_count += 1
        for grant in tuple(self.grant_manager.grants.values()):
            protected_hdv_ids = self._protected_native_hdv_conflict_vehicle_ids(
                grant.movement_id,
                icv_state=self.state_by_vehicle.get(grant.vehicle_id),
            )
            if (
                not grant.valid_at(simulation_time)
                or grant.phase_id != "reservation_timeline"
                or not protected_hdv_ids
                # Revoke only reservations that existed when this service gap
                # was activated. New reservations are planned around the HDV
                # fixed occupancy and must remain executable behind it.
                or not any(
                    float(grant.issued_time)
                    <= self.native_hdv_service_activated_at.get(hdv_id, math.inf)
                    + 1.0e-9
                    for hdv_id in protected_hdv_ids
                )
                or not self._grant_is_physically_displaceable(
                    grant,
                    simulation_time,
                    enforce_retime_limit=False,
                )
            ):
                continue
            self._revoke_grant_for_atomic_replan(
                grant,
                reason="native_hdv_service_protection",
                simulation_time=simulation_time,
            )
            self.native_hdv_service_recovery_vehicle_ids.add(grant.vehicle_id)
            recovery_batch_size = int(
                coordination.get("native_hdv_service_recovery_batch_size", 3)
            )
            if recovery_batch_size <= 0:
                raise ValueError(
                    "native_hdv_service_recovery_batch_size must be positive"
                )
            self.native_hdv_service_recovery_remaining_by_vehicle[grant.vehicle_id] = (
                max(
                    self.native_hdv_service_recovery_remaining_by_vehicle.get(
                        grant.vehicle_id, 0
                    ),
                    recovery_batch_size - 1,
                )
            )
            self.native_hdv_service_conflicting_grant_revoke_count += 1
            self._record_native_hdv_service_event(
                {
                    "simulation_time": float(simulation_time),
                    "vehicle_id": grant.vehicle_id,
                    "movement_id": grant.movement_id,
                    "protected_hdv_vehicle_ids": sorted(protected_hdv_ids),
                    "action": "revoke_conflicting_icv_grant",
                }
            )

    def _movement_conflicts_protected_native_hdv(
        self,
        movement_id: str,
        *,
        icv_state: VehicleState | None = None,
    ) -> bool:
        return bool(
            self._protected_native_hdv_conflict_vehicle_ids(
                movement_id,
                icv_state=icv_state,
            )
        )

    def _native_hdv_service_recovery_blockers(
        self,
        hdv_movement_id: str,
        *,
        simulation_time: float,
    ) -> tuple[str, ...]:
        maximum_window = float(
            self.rule_config.get("coordination", {}).get(
                "native_hdv_service_recovery_window_seconds", 4.0
            )
        )
        if maximum_window <= 0.0:
            raise ValueError(
                "native_hdv_service_recovery_window_seconds must be positive"
            )

        def has_executable_recovery_right(vehicle_id: str) -> bool:
            if (
                vehicle_id in self.execution_right_vehicle_ids
                or vehicle_id in self.crossing_commitment_vehicle_ids
                or vehicle_id in self.crossing_authorized_vehicle_ids
            ):
                return True
            grant = self.grant_manager.active_grant_for(vehicle_id, simulation_time)
            return bool(
                grant is not None
                and grant.phase_id == "reservation_timeline"
                and grant.reserved_entry_time is not None
                and float(grant.reserved_entry_time)
                <= float(simulation_time) + maximum_window + 1.0e-9
            )

        return tuple(
            sorted(
                vehicle_id
                for vehicle_id in self.native_hdv_service_recovery_vehicle_ids
                if (state := self.state_by_vehicle.get(vehicle_id)) is not None
                and state.vehicle_type == "ICV"
                and not state.inside_target_junction
                and _inside_control_zone(state, self.movement_map, self.rule_config)
                and _movement_conflicts(
                    self.conflict_matrix,
                    state.movement_id,
                    hdv_movement_id,
                )
                and has_executable_recovery_right(vehicle_id)
            )
        )

    def _advance_native_hdv_service_recovery_batch(
        self,
        *,
        state: VehicleState,
        simulation_time: float,
    ) -> None:
        """Pass a bounded recovery right to a compact same-stream follower."""

        if state.vehicle_id not in self.native_hdv_service_recovery_vehicle_ids:
            return
        remaining = self.native_hdv_service_recovery_remaining_by_vehicle.pop(
            state.vehicle_id, 0
        )
        self.native_hdv_service_recovery_vehicle_ids.discard(state.vehicle_id)
        if remaining <= 0:
            return
        maximum_gap = float(
            self.rule_config.get("coordination", {}).get(
                "native_hdv_service_recovery_follower_gap_m", 12.0
            )
        )
        if maximum_gap <= 0.0:
            raise ValueError(
                "native_hdv_service_recovery_follower_gap_m must be positive"
            )
        followers: list[tuple[float, VehicleState]] = []
        for other in self.state_by_vehicle.values():
            if (
                other.vehicle_type != "ICV"
                or other.inside_target_junction
                or other.movement_id != state.movement_id
                or not _inside_control_zone(other, self.movement_map, self.rule_config)
            ):
                continue
            leader_id, leader_gap = self.leader_info_by_vehicle.get(
                other.vehicle_id, (None, None)
            )
            if (
                leader_id == state.vehicle_id
                and leader_gap is not None
                and 0.0 <= float(leader_gap) <= maximum_gap + 1.0e-9
            ):
                followers.append((float(leader_gap), other))
        if not followers:
            return
        _, follower = min(
            followers,
            key=lambda item: (
                item[0],
                _distance_to_stop_line(item[1], self.rule_config),
                item[1].vehicle_id,
            ),
        )
        self.native_hdv_service_recovery_vehicle_ids.add(follower.vehicle_id)
        self.native_hdv_service_recovery_remaining_by_vehicle[follower.vehicle_id] = (
            max(
                self.native_hdv_service_recovery_remaining_by_vehicle.get(
                    follower.vehicle_id, 0
                ),
                remaining - 1,
            )
        )
        self.native_hdv_service_recovery_promoted_vehicle_ids.add(follower.vehicle_id)
        self.native_hdv_service_recovery_promotion_count += 1
        self._record_native_hdv_service_event(
            {
                "simulation_time": float(simulation_time),
                "vehicle_id": state.vehicle_id,
                "movement_id": state.movement_id,
                "follower_vehicle_id": follower.vehicle_id,
                "follower_gap_m": float(
                    self.leader_info_by_vehicle[follower.vehicle_id][1]
                ),
                "remaining_batch_vehicles": remaining - 1,
                "action": "promote_compact_icv_recovery_follower",
            }
        )

    def _protected_native_hdv_conflict_vehicle_ids(
        self,
        movement_id: str,
        *,
        icv_state: VehicleState | None = None,
    ) -> tuple[str, ...]:
        return tuple(
            sorted(
                vehicle_id
                for vehicle_id in self.native_hdv_service_vehicle_ids
                if (state := self.state_by_vehicle.get(vehicle_id)) is not None
                and _movement_conflicts(
                    self.conflict_matrix, movement_id, state.movement_id
                )
                and (
                    icv_state is None
                    or self._native_hdv_service_protects_icv(
                        hdv_state=state,
                        icv_state=icv_state,
                    )
                )
            )
        )

    def _native_hdv_service_protects_icv(
        self,
        *,
        hdv_state: VehicleState,
        icv_state: VehicleState,
    ) -> bool:
        """Allow subclasses to preserve pair-specific statutory priority."""

        return True

    def _native_hdv_service_holds_icv(self, state: VehicleState) -> bool:
        protected = self._movement_conflicts_protected_native_hdv(
            state.movement_id,
            icv_state=state,
        )
        if not protected or state.inside_target_junction:
            self.native_hdv_service_wait_vehicle_ids.discard(state.vehicle_id)
            return False
        # Once accepted, keep the finite service hold through the braking
        # trajectory.  Re-evaluating stop feasibility while decelerating can
        # otherwise reopen the same conflicting stream before the HDV enters.
        if state.vehicle_id in self.native_hdv_service_wait_vehicle_ids:
            return True
        uncommitted = bool(
            state.vehicle_id not in self.execution_right_vehicle_ids
            and state.vehicle_id not in self.crossing_commitment_vehicle_ids
            and state.vehicle_id not in self.crossing_authorized_vehicle_ids
            and not self._crossing_commitment_required(state)
        )
        if not uncommitted:
            self.native_hdv_service_wait_vehicle_ids.discard(state.vehicle_id)
            return False
        if not _comfortable_stop_before_line_possible(
            state,
            self.rule_config,
            comfortable_deceleration=self.wait_controller.comfortable_deceleration,
        ):
            return False
        self.native_hdv_service_wait_vehicle_ids.add(state.vehicle_id)
        return True

    def _release_expired_reservation_replan_waits(self, simulation_time: float) -> None:
        for vehicle_id in tuple(self.reservation_replan_wait_vehicle_ids):
            if simulation_time + 1.0e-9 < self.reservation_replan_not_before.get(
                vehicle_id, -math.inf
            ):
                continue
            state = self.state_by_vehicle.get(vehicle_id)
            if (
                state is not None
                and not state.inside_target_junction
                and self._movement_conflicts_protected_native_hdv(
                    state.movement_id,
                    icv_state=state,
                )
            ):
                # A service-protection revoke is a latched roadside hold, not a
                # one-tick native handoff. SUMO does not know the controller's
                # cross-stream reservations and may otherwise accelerate the
                # ICV into the protected HDV gap as soon as the initial stop
                # constraint expires.
                continue
            self.reservation_replan_wait_vehicle_ids.discard(vehicle_id)
            self.reservation_replan_not_before.pop(vehicle_id, None)

    def _record_native_hdv_service_event(self, event: dict[str, Any]) -> None:
        if len(self.native_hdv_service_events) < 200:
            self.native_hdv_service_events.append(event)

    def _reservation_retime_is_dynamically_executable(
        self,
        *,
        state: VehicleState,
        entry_time: float,
        simulation_time: float,
    ) -> bool:
        remaining_time = float(entry_time) - float(simulation_time)
        if remaining_time <= self.timing.vehicle_decision_interval + 1.0e-9:
            return False
        distance = max(0.0, _distance_to_stop_line(state, self.rule_config))
        speed = max(0.0, float(state.speed))
        required_acceleration = (
            2.0
            * (distance - speed * remaining_time)
            / (remaining_time * remaining_time)
        )
        maximum_deceleration = float(
            self.rule_config.get("coordination", {}).get(
                "reservation_tracking_maximum_deceleration_mps2",
                self.wait_controller.comfortable_deceleration,
            )
        )
        if maximum_deceleration <= 0.0:
            raise ValueError(
                "reservation_tracking_maximum_deceleration_mps2 must be positive"
            )
        return bool(
            required_acceleration >= -maximum_deceleration - 1.0e-9
            and required_acceleration
            <= float(self.rule_config["safety"]["maximum_acceleration"]) + 1.0e-9
        )

    def _rolling_joint_replan_due(
        self,
        requests: list[ICVRequest],
        simulation_time: float,
    ) -> bool:
        coordination = self.rule_config.get("coordination", {})
        if not bool(coordination.get("rolling_joint_replan_enabled", False)):
            return False
        interval = float(coordination.get("rolling_joint_replan_interval_seconds", 1.0))
        if interval <= 0.0:
            raise ValueError("rolling_joint_replan_interval_seconds must be positive")
        request_ids = frozenset(
            request.vehicle_id
            for request in requests
            if request.downstream_available and not request.inside_conflict_zone
        )
        due = bool(
            request_ids != self.rolling_joint_replan_request_ids
            or simulation_time + 1.0e-9
            >= self.rolling_joint_replan_last_time + interval
        )
        if due:
            self.rolling_joint_replan_last_time = float(simulation_time)
            self.rolling_joint_replan_request_ids = request_ids
        return due

    def _rolling_joint_replan_grants(
        self,
        requests: list[ICVRequest],
        simulation_time: float,
    ) -> dict[str, Grant]:
        """Return only provisional slots that can still be changed comfortably."""

        request_ids = {request.vehicle_id for request in requests}
        earliest_variable_entry = (
            simulation_time + self.timing.vehicle_decision_interval
        )
        grants: dict[str, Grant] = {}
        for grant in self.grant_manager.grants.values():
            if (
                grant.vehicle_id not in request_ids
                or grant.phase_id != "reservation_timeline"
                or not grant.valid_at(simulation_time)
                or grant.reserved_entry_time is None
                or grant.reserved_exit_time is None
                or float(grant.reserved_entry_time) <= earliest_variable_entry + 1.0e-9
                or grant.vehicle_id in self.sumo_native_arbitration_vehicle_ids
                or grant.vehicle_id in self.sumo_native_ungranted_vehicle_ids
                or grant.vehicle_id in self.sumo_native_deferred_vehicle_ids
                or grant.vehicle_id in self.reservation_replan_wait_vehicle_ids
                or not self._grant_is_physically_displaceable(
                    grant,
                    simulation_time,
                    enforce_retime_limit=False,
                )
            ):
                continue
            grants[grant.vehicle_id] = grant
        return grants

    def _rolling_joint_candidate_is_executable(
        self,
        candidate: ReservationPlanCandidate,
        *,
        rolling_replan_grants: dict[str, Grant],
        simulation_time: float,
    ) -> bool:
        if not candidate.feasible:
            return False
        reservations = {
            reservation.vehicle_id: reservation
            for reservation in candidate.plan.reservations
        }
        if not set(rolling_replan_grants).issubset(reservations):
            return False
        for vehicle_id, grant in rolling_replan_grants.items():
            reservation = reservations[vehicle_id]
            state = self.state_by_vehicle.get(vehicle_id)
            if (
                state is None
                or reservation.movement_id != grant.movement_id
                or (
                    grant.reserved_lane_id
                    and reservation.lane_id
                    and reservation.lane_id != grant.reserved_lane_id
                )
                or not self._grant_is_physically_displaceable(
                    grant,
                    simulation_time,
                    enforce_retime_limit=False,
                )
                or not self._reservation_retime_is_dynamically_executable(
                    state=state,
                    entry_time=reservation.entry_time,
                    simulation_time=simulation_time,
                )
            ):
                return False
        return True

    def _apply_rolling_joint_replan(
        self,
        candidate: ReservationPlanCandidate,
        *,
        rolling_replan_grants: dict[str, Grant],
        simulation_time: float,
    ) -> bool:
        """Atomically validate, then update every still-variable existing slot."""

        if not self._rolling_joint_candidate_is_executable(
            candidate,
            rolling_replan_grants=rolling_replan_grants,
            simulation_time=simulation_time,
        ):
            return False
        reservations = {
            reservation.vehicle_id: reservation
            for reservation in candidate.plan.reservations
        }
        grace = self.reservation_manager.config.validity_grace_seconds
        changed_count = 0
        for vehicle_id in sorted(rolling_replan_grants):
            grant = rolling_replan_grants[vehicle_id]
            reservation = reservations[vehicle_id]
            changed_count += int(
                self._apply_reservation_retime(
                    grant,
                    entry_time=reservation.entry_time,
                    exit_time=reservation.exit_time,
                    lane_id=reservation.lane_id,
                    simulation_time=simulation_time,
                    valid_until=reservation.exit_time + grace,
                    provisional=True,
                )
            )
        self.rolling_joint_replan_count += 1
        self.rolling_joint_replan_retime_count += changed_count
        return True

    def _record_fixed_occupancy_revalidation_event(self, event: dict[str, Any]) -> None:
        if len(self.reservation_fixed_occupancy_revalidation_events) < 200:
            self.reservation_fixed_occupancy_revalidation_events.append(event)

    def _count_grant_consistency(self, simulation_time: float) -> None:
        active = [
            grant
            for grant in self.grant_manager.grants.values()
            if grant.valid_at(simulation_time)
        ]
        by_vehicle = Counter(grant.vehicle_id for grant in active)
        self.hard_counters["duplicate_active_grant_count"] += sum(
            count - 1 for count in by_vehicle.values() if count > 1
        )
        for index, grant_a in enumerate(active):
            for grant_b in active[index + 1 :]:
                if _movement_conflicts(
                    self.conflict_matrix, grant_a.movement_id, grant_b.movement_id
                ):
                    if not self._grants_have_safe_reservations(
                        grant_a,
                        grant_b,
                        simulation_time=simulation_time,
                    ):
                        self.hard_counters["conflicting_parallel_grant_count"] += 1
                        if len(self.grant_consistency_events) < 100:
                            effective_a = self._grant_consistency_window(
                                grant_a, simulation_time
                            )
                            effective_b = self._grant_consistency_window(
                                grant_b, simulation_time
                            )
                            self.grant_consistency_events.append(
                                {
                                    "simulation_time": simulation_time,
                                    "grant_a": grant_a.to_dict(),
                                    "grant_b": grant_b.to_dict(),
                                    "effective_window_a": _reservation_window_dict(
                                        effective_a
                                    ),
                                    "effective_window_b": _reservation_window_dict(
                                        effective_b
                                    ),
                                }
                            )

    def _grant_consistency_window(
        self,
        grant: Grant,
        simulation_time: float,
    ) -> ReservationWindow:
        """Return the occupancy represented by an active grant for auditing."""

        del simulation_time
        contract_plan_getter = getattr(
            self, "_joint_conflict_profile_contract_plan", None
        )
        if callable(contract_plan_getter):
            plan = contract_plan_getter(grant.vehicle_id)
            passage = plan.passage_for(grant.vehicle_id) if plan is not None else None
            if (
                passage is not None
                and passage.conflict_profile_speed_cap_mps is not None
                and grant.vehicle_id
                in getattr(
                    self,
                    "joint_conflict_profile_commitment_vehicle_ids",
                    set(),
                )
            ):
                # A committed follower owns one frozen, lane-resolved point
                # schedule. Its generic whole-junction occupancy is not the
                # pairwise conflict interval and must not replace that same
                # transaction during consistency auditing.
                return passage.as_window(
                    self.reservation_manager.config.traversal_seconds
                )
        return _window_from_grant(grant)

    def _grants_have_safe_reservations(
        self,
        grant_a: Grant,
        grant_b: Grant,
        *,
        simulation_time: float | None = None,
    ) -> bool:
        if None in (
            grant_a.reserved_entry_time,
            grant_a.reserved_exit_time,
            grant_b.reserved_entry_time,
            grant_b.reserved_exit_time,
        ):
            return False
        contract_plan_getter = getattr(
            self, "_joint_conflict_profile_contract_plan", None
        )
        if callable(contract_plan_getter):
            for follower, predecessor in ((grant_a, grant_b), (grant_b, grant_a)):
                if predecessor.vehicle_id not in set(
                    follower.conflict_profile_predecessor_ids
                ):
                    continue
                plan = contract_plan_getter(follower.vehicle_id)
                passage = (
                    plan.passage_for(follower.vehicle_id) if plan is not None else None
                )
                pair_rows = (
                    ()
                    if plan is None
                    else tuple(
                        row
                        for row in plan.conflict_schedule
                        if {row.first_vehicle_id, row.second_vehicle_id}
                        == {follower.vehicle_id, predecessor.vehicle_id}
                    )
                )
                if (
                    passage is None
                    or passage.conflict_profile_speed_cap_mps is None
                    or not pair_rows
                ):
                    continue
                required_pet = self.reservation_manager.config.minimum_pet
                safely_ordered = True
                for row in pair_rows:
                    if row.first_vehicle_id == follower.vehicle_id:
                        follower_interval = row.first_interval
                        predecessor_interval = row.second_interval
                    else:
                        follower_interval = row.second_interval
                        predecessor_interval = row.first_interval
                    if (
                        follower_interval[0] + 1.0e-9
                        < predecessor_interval[1] + required_pet
                    ):
                        safely_ordered = False
                        break
                if safely_ordered:
                    return True
        left = (
            _window_from_grant(grant_a)
            if simulation_time is None
            else self._grant_consistency_window(grant_a, simulation_time)
        )
        right = (
            _window_from_grant(grant_b)
            if simulation_time is None
            else self._grant_consistency_window(grant_b, simulation_time)
        )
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

    def _active_reservation_windows(
        self, simulation_time: float
    ) -> list[ReservationWindow]:
        windows: list[ReservationWindow] = []
        for grant in self.grant_manager.grants.values():
            if (
                not grant.valid_at(simulation_time)
                or grant.reserved_entry_time is None
                or grant.reserved_exit_time is None
            ):
                continue
            state = self.state_by_vehicle.get(grant.vehicle_id)
            if (
                state is not None
                and not state.inside_target_junction
                and simulation_time > float(grant.reserved_exit_time)
            ):
                occupancy = _predicted_conflict_occupancy(state, self.rule_config)
                windows.append(
                    ReservationWindow(
                        vehicle_id=grant.vehicle_id,
                        movement_id=grant.movement_id,
                        entry_time=simulation_time + occupancy.entry_time,
                        exit_time=simulation_time + occupancy.exit_time,
                        natural_entry_time=simulation_time + occupancy.entry_time,
                        source="active_grant_repredicted",
                        lane_id=grant.reserved_lane_id or state.lane_id,
                        occupancy_is_conflict_interval=True,
                    )
                )
            else:
                windows.append(_window_from_grant(grant))
        return windows

    def _fixed_reservation_occupancies(
        self,
        simulation_time: float,
        *,
        libsumo: Any | None = None,
        requests: list[ICVRequest] | None = None,
        include_all_approaching_hdv: bool = False,
        approaching_hdv_preview_distance_m: float | None = None,
    ) -> list[ReservationWindow]:
        fixed: list[ReservationWindow] = []
        scheduled_request_ids = {request.vehicle_id for request in (requests or ())}
        configured_hdv_preview = _integration_distance(
            self.rule_config,
            "hdv_priority_detection_distance",
            50.0,
        )
        hdv_preview_distance = (
            configured_hdv_preview
            if approaching_hdv_preview_distance_m is None
            else max(
                configured_hdv_preview,
                float(approaching_hdv_preview_distance_m),
            )
        )
        if not math.isfinite(hdv_preview_distance) or hdv_preview_distance < 0.0:
            raise ValueError("Approaching HDV preview distance must be finite.")
        request_foe_records = {
            request.vehicle_id: _sumo_junction_foe_records(
                libsumo,
                request.vehicle_id,
                _junction_foe_query_distance(
                    self.rule_config,
                    hdv_preview_distance,
                ),
            )
            for request in (requests or ())
        }
        for state in self.state_by_vehicle.values():
            if state.vehicle_type == "HDV" or (
                state.vehicle_type == "ICV"
                and (
                    state.inside_target_junction
                    or state.vehicle_id in self.crossing_commitment_vehicle_ids
                    or state.vehicle_id in self.sumo_native_arbitration_vehicle_ids
                    or (
                        self.previous_control_modes.get(state.vehicle_id)
                        is ControlMode.SUMO_NATIVE
                        and self._crossing_commitment_required(state)
                    )
                    or (
                        state.vehicle_id not in scheduled_request_ids
                        and (
                            state.vehicle_id in self.sumo_native_ungranted_vehicle_ids
                            or state.vehicle_id in self.sumo_native_deferred_vehicle_ids
                        )
                    )
                )
            ):
                inside_control_zone = _inside_control_zone(
                    state, self.movement_map, self.rule_config
                )
                inside_joint_hdv_preview = bool(
                    include_all_approaching_hdv
                    and state.vehicle_type == "HDV"
                    and not state.inside_target_junction
                    and _on_target_approach_route(state, self.movement_map)
                    and _distance_to_stop_line(state, self.rule_config)
                    <= max(
                        float(self.rule_config["request"]["control_zone_distance"]),
                        hdv_preview_distance,
                    )
                    + 1.0e-9
                )
                if not inside_control_zone and not inside_joint_hdv_preview:
                    continue
                is_legal_priority_foe = state.inside_target_junction
                exact_occupancies: list[ConflictOccupancy] = []
                mapped_inside_occupancies: list[ConflictOccupancy] = []
                mapped_inside_pair_count = 0
                cleared_inside_pair_count = 0
                unresolved_inside_pair_count = 0
                for request in requests or ():
                    if not _movement_conflicts(
                        self.conflict_matrix,
                        request.movement_id,
                        state.movement_id,
                    ):
                        continue
                    foe_records = request_foe_records.get(request.vehicle_id)
                    foe_record = (
                        foe_records.get(state.vehicle_id)
                        if foe_records is not None
                        else None
                    )
                    if state.vehicle_type == "HDV" and not state.inside_target_junction:
                        if foe_records is None:
                            is_legal_priority_foe = bool(
                                is_legal_priority_foe
                                or _distance_to_stop_line(state, self.rule_config)
                                <= _integration_distance(
                                    self.rule_config,
                                    "hdv_immediate_conflict_distance",
                                    12.0,
                                )
                            )
                        else:
                            is_legal_priority_foe = bool(
                                is_legal_priority_foe
                                or (foe_record is not None and foe_record[7])
                            )
                    if foe_record is not None:
                        exact_occupancy = _junction_foe_conflict_occupancy(
                            foe_record,
                            state,
                            self.rule_config,
                            revalidation_horizon_seconds=(
                                self._hdv_conflict_prediction_revalidation_horizon_seconds(
                                    state
                                )
                            ),
                        )
                        exact_occupancies.append(exact_occupancy)
                    else:
                        exact_occupancy = None
                    if state.inside_target_junction and (
                        exact_occupancy is None
                        or not _exact_conflict_occupancy_is_plausible(
                            exact_occupancy, self.rule_config
                        )
                    ):
                        mapped = self._inside_pair_fixed_conflict_occupancies(
                            request=request,
                            other=state,
                            libsumo=libsumo,
                        )
                        if mapped is None:
                            unresolved_inside_pair_count += 1
                        else:
                            mapped_inside_pair_count += 1
                            if not mapped:
                                cleared_inside_pair_count += 1
                            mapped_inside_occupancies.extend(mapped)
                if state.vehicle_type == "HDV" and not state.inside_target_junction:
                    if not is_legal_priority_foe and not include_all_approaching_hdv:
                        # Phase control can rely on legal priority. Reservation
                        # control opts into scheduling around every uncontrolled
                        # HDV trajectory visible inside the perception zone.
                        continue
                valid_exact_occupancies = [
                    item
                    for item in exact_occupancies
                    if _exact_conflict_occupancy_is_plausible(item, self.rule_config)
                ]
                self.invalid_exact_foe_occupancy_fallback_count += len(
                    exact_occupancies
                ) - len(valid_exact_occupancies)
                valid_mapped_occupancies = [
                    item
                    for item in mapped_inside_occupancies
                    if _exact_conflict_occupancy_is_plausible(item, self.rule_config)
                ]
                if (
                    state.inside_target_junction
                    and mapped_inside_pair_count > 0
                    and cleared_inside_pair_count == mapped_inside_pair_count
                    and unresolved_inside_pair_count == 0
                    and not valid_exact_occupancies
                ):
                    # Every concrete request path is either nonconflicting or
                    # has already been cleared by the inside vehicle's rear.
                    continue
                resolved_occupancies = (
                    valid_exact_occupancies + valid_mapped_occupancies
                )
                occupancy = (
                    ConflictOccupancy(
                        min(item.entry_time for item in resolved_occupancies),
                        max(item.exit_time for item in resolved_occupancies),
                    )
                    if resolved_occupancies
                    else _predicted_conflict_occupancy(
                        state,
                        self.rule_config,
                        revalidation_horizon_seconds=(
                            self._hdv_conflict_prediction_revalidation_horizon_seconds(
                                state
                            )
                        ),
                    )
                )
                fixed.append(
                    ReservationWindow(
                        vehicle_id=state.vehicle_id,
                        movement_id=state.movement_id,
                        entry_time=simulation_time + occupancy.entry_time,
                        exit_time=simulation_time + occupancy.exit_time,
                        natural_entry_time=simulation_time + occupancy.entry_time,
                        source=(
                            "sumo_native_hdv"
                            if state.vehicle_type == "HDV"
                            else (
                                "icv_inside_intersection"
                                if state.inside_target_junction
                                else (
                                    "icv_crossing_commitment"
                                    if state.vehicle_id
                                    in self.crossing_commitment_vehicle_ids
                                    else (
                                        "sumo_native_deferred_icv"
                                        if state.vehicle_id
                                        in self.sumo_native_deferred_vehicle_ids
                                        else "sumo_native_icv"
                                    )
                                )
                            )
                        ),
                        lane_id=state.lane_id,
                        occupancy_is_conflict_interval=True,
                        blocks_until_vehicle_clears=bool(
                            state.inside_target_junction
                            and unresolved_inside_pair_count > 0
                        ),
                    )
                )
        return fixed

    def _issue_safe_gap_insertions(
        self,
        *,
        requests: list[ICVRequest],
        simulation_time: float,
        libsumo: Any | None = None,
    ) -> list[Grant]:
        """Insert stop-line vehicles ahead of later reservations when PET permits."""

        safe_gap_distance = float(
            self.rule_config.get("coordination", {}).get(
                "safe_gap_advance_distance_m", 3.0
            )
        )
        eligible = sorted(
            (
                request
                for request in requests
                if request.vehicle_id in self.state_by_vehicle
                and request.vehicle_id not in self.sumo_native_ungranted_vehicle_ids
                and simulation_time + 1.0e-9
                >= self.reservation_replan_not_before.get(request.vehicle_id, -math.inf)
                and not self._movement_conflicts_protected_native_hdv(
                    request.movement_id,
                    icv_state=self.state_by_vehicle.get(request.vehicle_id),
                )
                and not request.inside_conflict_zone
                and request.distance_to_stop_line <= safe_gap_distance
                and not self._reservation_request_has_close_leader(request)
            ),
            key=lambda request: (
                -float(request.waiting_time),
                float(request.request_time),
                float(request.distance_to_stop_line),
                request.vehicle_id,
            ),
        )
        if not eligible:
            return []

        active_windows = self._safe_gap_active_reservation_windows(simulation_time)
        inserted: list[Grant] = []
        traversal = self.reservation_manager.config.traversal_seconds
        grace = self.reservation_manager.config.validity_grace_seconds
        for request in eligible:
            state = self.state_by_vehicle[request.vehicle_id]
            existing_grant = self.grant_manager.active_grant_for(
                request.vehicle_id, simulation_time
            )
            if existing_grant is not None and (
                existing_grant.reserved_entry_time is None
                or simulation_time + 1.0e-9 >= float(existing_grant.reserved_entry_time)
            ):
                # An open slot needs no speculative override. The rolling hard
                # gate remains authoritative until the vehicle actually enters.
                continue
            context = self._safety_context_for(
                state,
                libsumo=libsumo,
                simulation_time=simulation_time,
                immediate_entry_prediction=True,
            )
            immediate_decision = self._immediate_entry_safety_decision(
                request=request,
                context=context,
                simulation_time=simulation_time,
            )
            robust_gap = self._robust_icv_gap_margin_satisfied(context)
            if not immediate_decision.allowed or not robust_gap:
                self.safe_gap_diagnostics_by_vehicle[request.vehicle_id] = {
                    "status": (
                        "realtime_safety_rejected"
                        if not immediate_decision.allowed
                        else "robust_icv_gap_margin_rejected"
                    ),
                    "rejection_reasons": (
                        immediate_decision.failed_checks
                        if not immediate_decision.allowed
                        else ("robust_icv_gap_margin",)
                    ),
                    "conflicting_vehicle_ids": context.conflicting_vehicle_ids,
                    "hdv_conflict_vehicle_ids": context.hdv_conflict_vehicle_ids,
                    "ttc": context.ttc,
                    "pet": context.pet,
                }
                continue
            reservation = ReservationWindow(
                vehicle_id=request.vehicle_id,
                movement_id=request.movement_id,
                entry_time=simulation_time,
                exit_time=simulation_time + traversal,
                natural_entry_time=simulation_time,
                source="safe_gap_insertion",
                lane_id=request.lane_id,
            )
            fixed_occupancies = self._fixed_reservation_occupancies(
                simulation_time,
                libsumo=libsumo,
                requests=[request],
            )
            plan = ReservationPlan((reservation,), (), 0.0, 0)
            other_active_windows = [
                window
                for window in active_windows
                if window.vehicle_id != request.vehicle_id
            ]
            validation = self.reservation_manager.validate_plan(
                plan,
                requests=[request],
                active_reservations=other_active_windows,
                fixed_occupancies=fixed_occupancies,
            )
            concurrent_immediate_conflict_ids = tuple(
                sorted(
                    {
                        window.vehicle_id
                        for window in other_active_windows
                        if window.vehicle_id != request.vehicle_id
                        and window.entry_time
                        <= simulation_time + self.timing.simulation_step / 2.0
                        and window.exit_time > simulation_time
                        and _movement_conflicts(
                            self.conflict_matrix,
                            request.movement_id,
                            window.movement_id,
                        )
                        and self._safe_gap_window_is_execution_committed(
                            window.vehicle_id
                        )
                    }
                )
            )
            concurrent_immediate_conflict = bool(concurrent_immediate_conflict_ids)
            rejection_reasons = set(validation.rejection_reasons)
            schedule_displacement_allowed = bool(
                rejection_reasons
                and rejection_reasons
                <= {"minimum_pet_violation", "same_lane_headway_violation"}
                and (
                    "minimum_pet_violation" not in rejection_reasons
                    or context.exact_junction_foes_available
                )
                and not concurrent_immediate_conflict
            )
            displaced_vehicle_ids: tuple[str, ...] = ()
            if not validation.allowed and schedule_displacement_allowed:
                displaced = self._displace_conflicting_future_grants(
                    request=request,
                    reservation=reservation,
                    active_windows=other_active_windows,
                    simulation_time=simulation_time,
                )
                if displaced is None:
                    schedule_displacement_allowed = False
                else:
                    displaced_vehicle_ids = displaced
                    displaced_set = set(displaced)
                    other_active_windows = [
                        window
                        for window in other_active_windows
                        if window.vehicle_id not in displaced_set
                    ]
            if not validation.allowed and not schedule_displacement_allowed:
                if concurrent_immediate_conflict_ids:
                    self.safe_gap_non_displaceable_ids_by_vehicle[
                        request.vehicle_id
                    ] = concurrent_immediate_conflict_ids
                self.safe_gap_diagnostics_by_vehicle[request.vehicle_id] = {
                    "status": "reservation_validation_rejected",
                    "rejection_reasons": validation.rejection_reasons,
                }
                continue
            if existing_grant is not None:
                self._apply_reservation_retime(
                    existing_grant,
                    entry_time=simulation_time,
                    exit_time=reservation.exit_time,
                    lane_id=request.lane_id,
                    simulation_time=simulation_time,
                    valid_until=reservation.exit_time + grace,
                )
                self.safe_gap_override_vehicle_ids.add(request.vehicle_id)
                self.safe_gap_advance_count += 1
                active_windows = other_active_windows + [reservation]
                self.safe_gap_diagnostics_by_vehicle[request.vehicle_id] = {
                    "status": "existing_grant_opened",
                    "rejection_reasons": (),
                    "displaced_vehicle_ids": displaced_vehicle_ids,
                }
                continue
            issued = self.grant_manager.issue_for_reservations(
                reservations=[reservation],
                requests=[request],
                vehicle_types=self.vehicle_types,
                simulation_time=simulation_time,
                validity_grace_seconds=grace,
            )
            if not issued:
                self.safe_gap_diagnostics_by_vehicle[request.vehicle_id] = {
                    "status": "grant_issue_rejected",
                    "rejection_reasons": ("grant_manager_constraint",),
                }
                continue
            grant = issued[0]
            inserted.append(grant)
            active_windows.append(reservation)
            self.safe_gap_override_vehicle_ids.add(request.vehicle_id)
            self.safe_gap_insertion_count += 1
            self.safe_gap_diagnostics_by_vehicle[request.vehicle_id] = {
                "status": "new_grant_inserted",
                "rejection_reasons": (),
                "displaced_vehicle_ids": displaced_vehicle_ids,
            }
        return inserted

    def _release_verified_native_gap(
        self,
        *,
        state: VehicleState,
        request: ICVRequest,
        grant: Grant | None,
        context: SafetyContext,
        immediate_safety: SafetyDecision,
        simulation_time: float,
    ) -> bool:
        """Advance a stale future slot when SUMO and the hard gate agree now."""

        if not bool(
            self.rule_config.get("integration", {}).get(
                "sumo_native_priority_authority", False
            )
        ):
            return False
        retained_controlled_entry = bool(
            state.vehicle_id in self.crossing_authorized_vehicle_ids
            or state.vehicle_id in self.execution_right_vehicle_ids
            or self.reservation_entry_right_until.get(state.vehicle_id, -math.inf)
            > simulation_time
        )
        if (
            retained_controlled_entry
            or grant is None
            or grant.phase_id != "reservation_timeline"
            or not grant.valid_at(simulation_time)
            or grant.reserved_entry_time is None
            or simulation_time + 1.0e-9 >= float(grant.reserved_entry_time)
            or state.inside_target_junction
            or not self._verified_native_gap_position_allows(state)
            or not request.downstream_available
            or not context.downstream_available
            or not context.exact_junction_foes_available
            or not self._verified_native_gap_priority_authority_allows(context)
            or not immediate_safety.allowed
            or not self._verified_native_gap_margin_satisfied(context)
            or self._longitudinal_leader_info(state)[0] is not None
        ):
            return False

        immediate = ReservationWindow(
            vehicle_id=request.vehicle_id,
            movement_id=request.movement_id,
            entry_time=simulation_time,
            exit_time=(
                simulation_time + self.reservation_manager.config.traversal_seconds
            ),
            natural_entry_time=simulation_time,
            source="verified_native_gap_release",
            lane_id=request.lane_id,
        )
        active_windows = [
            window
            for window in self._active_reservation_windows(simulation_time)
            if window.vehicle_id != request.vehicle_id
        ]
        displaced = self._displace_conflicting_future_grants(
            request=request,
            reservation=immediate,
            active_windows=active_windows,
            simulation_time=simulation_time,
        )
        if displaced is None:
            return False

        self._apply_reservation_retime(
            grant,
            entry_time=simulation_time,
            exit_time=immediate.exit_time,
            lane_id=request.lane_id,
            simulation_time=simulation_time,
            valid_until=(
                immediate.exit_time
                + self.reservation_manager.config.validity_grace_seconds
            ),
        )
        self.safe_gap_override_vehicle_ids.add(request.vehicle_id)
        self.safe_gap_advance_count += 1
        self.verified_native_gap_release_count += 1
        self.safe_gap_diagnostics_by_vehicle[request.vehicle_id] = {
            "status": "verified_native_gap_release",
            "rejection_reasons": (),
            "displaced_vehicle_ids": displaced,
        }
        return True

    def _verified_native_gap_priority_authority_allows(
        self, context: SafetyContext
    ) -> bool:
        """Keep ordinary verified-gap releases subordinate to SUMO priority."""

        return context.native_priority_open is True

    def _verified_native_gap_margin_satisfied(self, context: SafetyContext) -> bool:
        """Return the risk margin required for advancing a future slot."""

        return self._robust_icv_gap_margin_satisfied(context)

    def _verified_native_gap_position_allows(self, state: VehicleState) -> bool:
        safe_gap_distance = float(
            self.rule_config.get("coordination", {}).get(
                "safe_gap_advance_distance_m", 3.0
            )
        )
        return _distance_to_stop_line(state, self.rule_config) <= safe_gap_distance

    def _safe_gap_window_is_execution_committed(self, vehicle_id: str) -> bool:
        state = self.state_by_vehicle.get(vehicle_id)
        if state is None:
            return False
        return bool(
            vehicle_id in self.safe_gap_override_vehicle_ids
            or vehicle_id in self.execution_right_vehicle_ids
            or vehicle_id in self.crossing_authorized_vehicle_ids
            or vehicle_id in self.crossing_commitment_vehicle_ids
            or state.inside_target_junction
            or self._crossing_commitment_required(state)
        )

    def _safe_gap_active_reservation_windows(
        self, simulation_time: float
    ) -> list[ReservationWindow]:
        windows = [
            window
            for window in self._active_reservation_windows(simulation_time)
            if window.vehicle_id not in self.safe_gap_override_vehicle_ids
        ]
        traversal = self.reservation_manager.config.traversal_seconds
        for vehicle_id in sorted(self.safe_gap_override_vehicle_ids):
            state = self.state_by_vehicle.get(vehicle_id)
            if state is None:
                continue
            windows.append(
                ReservationWindow(
                    vehicle_id=vehicle_id,
                    movement_id=state.movement_id,
                    entry_time=simulation_time,
                    exit_time=simulation_time + traversal,
                    natural_entry_time=simulation_time,
                    source="safe_gap_insertion",
                    lane_id=state.lane_id,
                )
            )
        return windows

    def _safe_gap_schedule_allows(
        self,
        *,
        request: ICVRequest,
        context: SafetyContext,
        simulation_time: float,
        libsumo: Any | None,
    ) -> bool:
        traversal = self.reservation_manager.config.traversal_seconds
        reservation = ReservationWindow(
            vehicle_id=request.vehicle_id,
            movement_id=request.movement_id,
            entry_time=simulation_time,
            exit_time=simulation_time + traversal,
            natural_entry_time=simulation_time,
            source="safe_gap_insertion",
            lane_id=request.lane_id,
        )
        other_windows = [
            window
            for window in self._safe_gap_active_reservation_windows(simulation_time)
            if window.vehicle_id != request.vehicle_id
        ]
        validation = self.reservation_manager.validate_plan(
            ReservationPlan((reservation,), (), 0.0, 0),
            requests=[request],
            active_reservations=other_windows,
            fixed_occupancies=self._fixed_reservation_occupancies(
                simulation_time,
                libsumo=libsumo,
                requests=[request],
            ),
        )
        return validation.allowed

    def _displace_conflicting_future_grants(
        self,
        *,
        request: ICVRequest,
        reservation: ReservationWindow,
        active_windows: list[ReservationWindow],
        simulation_time: float,
    ) -> tuple[str, ...] | None:
        blocker_grants: list[Grant] = []
        non_displaceable_ids: list[str] = []
        for window in active_windows:
            movement_overlap = bool(
                _movement_conflicts(
                    self.conflict_matrix,
                    request.movement_id,
                    window.movement_id,
                )
                and not self.reservation_manager.windows_have_safe_pet(
                    reservation, window
                )
            )
            same_lane_overlap = bool(
                (
                    request.movement_id == window.movement_id
                    or (request.lane_id and request.lane_id == window.lane_id)
                )
                and abs(reservation.entry_time - window.entry_time) + 1.0e-9
                < self.reservation_manager.config.same_lane_headway_seconds
            )
            if not movement_overlap and not same_lane_overlap:
                continue
            grant = self.grant_manager.active_grant_for(
                window.vehicle_id, simulation_time
            )
            if grant is None or not self._grant_is_physically_displaceable(
                grant, simulation_time
            ):
                non_displaceable_ids.append(window.vehicle_id)
                continue
            blocker_grants.append(grant)
        if non_displaceable_ids:
            self.safe_gap_non_displaceable_ids_by_vehicle[request.vehicle_id] = tuple(
                sorted(set(non_displaceable_ids))
            )
            return None
        displaced_ids = tuple(sorted({grant.vehicle_id for grant in blocker_grants}))
        traversal = self.reservation_manager.config.traversal_seconds
        grace = self.reservation_manager.config.validity_grace_seconds
        displaced_set = set(displaced_ids)
        retained_windows = [
            window
            for window in active_windows
            if window.vehicle_id not in displaced_set
        ]
        retained_windows.append(reservation)
        for grant in sorted(
            blocker_grants,
            key=lambda item: (
                float(item.reserved_entry_time or simulation_time),
                item.vehicle_id,
            ),
        ):
            new_entry = self.reservation_manager.next_safe_entry(
                movement_id=grant.movement_id,
                lane_id=grant.reserved_lane_id or "",
                initial_entry=max(
                    simulation_time,
                    float(grant.reserved_entry_time or simulation_time),
                ),
                blockers=retained_windows,
            )
            self._apply_reservation_retime(
                grant,
                entry_time=new_entry,
                exit_time=new_entry + traversal,
                lane_id=grant.reserved_lane_id or "",
                simulation_time=simulation_time,
                valid_until=new_entry + traversal + grace,
            )
            self.safe_gap_schedule_displacement_count += 1
            retained_windows.append(_window_from_grant(grant))
        return displaced_ids

    def _crossing_commitment_required(self, state: VehicleState) -> bool:
        """Return the controller-specific point-of-no-return contract."""

        return _crossing_commitment_required(state, self.rule_config)

    def _grant_is_physically_displaceable(
        self,
        grant: Grant,
        simulation_time: float,
        *,
        enforce_retime_limit: bool = True,
        allow_same_tick_wait: bool = False,
    ) -> bool:
        maximum_retimes = int(
            self.rule_config.get("coordination", {}).get(
                "maximum_reservation_retimes_per_vehicle", 1
            )
        )
        if (
            enforce_retime_limit
            and maximum_retimes >= 0
            and grant.delay_retime_count >= maximum_retimes
        ):
            return False
        state = self.state_by_vehicle.get(grant.vehicle_id)
        if state is None:
            return False
        if (
            state.inside_target_junction
            or (
                state.vehicle_id in self.sumo_native_arbitration_vehicle_ids
                and not self._sumo_native_leader_blocked(state)
            )
            or state.vehicle_id in self.execution_right_vehicle_ids
            or state.vehicle_id in self.crossing_commitment_vehicle_ids
            or state.vehicle_id in self.crossing_authorized_vehicle_ids
            or self._crossing_commitment_required(state)
        ):
            return False
        if float(state.speed) <= float(
            self.rule_config.get("metrics", {}).get("stopped_speed_threshold", 0.1)
        ):
            return True
        if grant.reserved_entry_time is None:
            return False
        if (
            simulation_time + 1.0e-9 >= float(grant.reserved_entry_time)
            and not allow_same_tick_wait
        ):
            return False
        if _comfortable_stop_before_line_possible(
            state,
            self.rule_config,
            comfortable_deceleration=self.wait_controller.comfortable_deceleration,
        ):
            return True
        if not allow_same_tick_wait:
            return False
        # Rolling revalidation happens before vehicle actuation in the same
        # control frame. The kinematic WAIT command therefore starts braking
        # immediately and does not need the extra one-frame reaction allowance
        # used by the general anticipatory test above.
        distance = max(0.0, _distance_to_stop_line(state, self.rule_config))
        stop_line_buffer = float(self.rule_config["safety"]["stop_line_buffer"])
        available_distance = max(0.0, distance - stop_line_buffer - 0.01)
        braking_distance = float(state.speed) ** 2 / (
            2.0 * self.wait_controller.comfortable_deceleration
        )
        if braking_distance <= available_distance + 1.0e-9:
            return True
        # A newly observed hard occupancy takes precedence over preserving the
        # preferred upstream staging buffer. If the slot is already open, an
        # immediate WAIT may still stop the bumper before the legal stop line.
        physical_distance = max(0.0, distance - 0.01)
        return braking_distance <= physical_distance + 1.0e-9

    def _immediate_schedule_blocker_grants(
        self,
        *,
        request: ICVRequest,
        simulation_time: float,
    ) -> list[Grant]:
        immediate_exit = (
            simulation_time + self.reservation_manager.config.traversal_seconds
        )
        minimum_pet = self.reservation_manager.config.minimum_pet
        blockers: list[Grant] = []
        for window in self._active_reservation_windows(simulation_time):
            if window.vehicle_id == request.vehicle_id or not _movement_conflicts(
                self.conflict_matrix,
                request.movement_id,
                window.movement_id,
            ):
                continue
            pet_separated = bool(
                immediate_exit + minimum_pet <= window.entry_time + 1.0e-9
                or window.exit_time + minimum_pet <= simulation_time + 1.0e-9
            )
            if pet_separated:
                continue
            grant = self.grant_manager.active_grant_for(
                window.vehicle_id, simulation_time
            )
            if grant is not None:
                blockers.append(grant)
        return sorted(blockers, key=lambda item: item.vehicle_id)

    def _grant_is_safely_preemptable(
        self, grant: Grant, simulation_time: float
    ) -> bool:
        maximum_preemptions = int(
            self.rule_config.get("coordination", {}).get(
                "maximum_safe_gap_preemptions_per_vehicle", 1
            )
        )
        if (
            maximum_preemptions >= 0
            and self.safe_gap_preemptions_by_vehicle[grant.vehicle_id]
            >= maximum_preemptions
        ):
            return False
        state = self.state_by_vehicle.get(grant.vehicle_id)
        if state is None or (
            state.inside_target_junction
            or state.vehicle_id in self.crossing_commitment_vehicle_ids
            or self._crossing_commitment_required(state)
        ):
            return False
        priority_boost_age = float(
            self.rule_config.get("grant", {}).get(
                "maximum_wait_before_priority_boost", 20.0
            )
        )
        request = self.request_manager.get(grant.vehicle_id)
        if request is not None and (
            simulation_time - float(request.request_time) >= priority_boost_age
        ):
            return False
        stopped_threshold = float(
            self.rule_config.get("metrics", {}).get("stopped_speed_threshold", 0.1)
        )
        if float(state.speed) <= stopped_threshold:
            return True
        return bool(
            grant.reserved_entry_time is not None
            and simulation_time + 1.0e-9 < float(grant.reserved_entry_time)
            and _comfortable_stop_before_line_possible(
                state,
                self.rule_config,
                comfortable_deceleration=4.5,
            )
        )

    def _reconcile_missed_reservations(
        self, simulation_time: float, *, libsumo: Any | None = None
    ) -> None:
        """Retime a delayed vehicle in place before revoking its authority."""

        tolerance = self.reservation_manager.config.missed_slot_tolerance_seconds
        entry_tolerance = (
            self.reservation_manager.config.entry_lateness_tolerance_seconds
        )
        grace = self.reservation_manager.config.validity_grace_seconds
        for grant in list(self.grant_manager.grants.values()):
            if (
                not grant.valid_at(simulation_time)
                or grant.reserved_entry_time is None
                or grant.phase_id != "reservation_timeline"
            ):
                continue
            state = self.state_by_vehicle.get(grant.vehicle_id)
            if (
                state is None
                or state.inside_target_junction
                or self.reservation_entry_right_until.get(grant.vehicle_id, -math.inf)
                > simulation_time
            ):
                continue
            if grant.vehicle_id in self.sumo_native_arbitration_vehicle_ids:
                native_lateness = float(
                    self.rule_config.get("integration", {}).get(
                        "sumo_native_arbitration_max_lateness_seconds",
                        entry_tolerance if entry_tolerance is not None else 12.0,
                    )
                )
                if (
                    entry_tolerance is not None
                    and simulation_time
                    > float(grant.reserved_entry_time) + native_lateness
                ):
                    self.grant_manager.revoke(
                        grant.vehicle_id,
                        "reservation_slot_delegated_to_sumo_native",
                    )
                    self.sumo_native_arbitration_vehicle_ids.discard(grant.vehicle_id)
                    self.sumo_native_safe_open_since.pop(grant.vehicle_id, None)
                    self.sumo_native_ungranted_vehicle_ids.add(grant.vehicle_id)
                    self.sumo_native_delegated_at[grant.vehicle_id] = float(
                        simulation_time
                    )
                    self.reservation_missed_slot_count += 1
                continue
            reserved_exit = (
                float(grant.reserved_exit_time)
                if grant.reserved_exit_time is not None
                else float(grant.reserved_entry_time)
            )
            entry_missed = bool(
                entry_tolerance is not None
                and grant.vehicle_id not in self.crossing_commitment_vehicle_ids
                and simulation_time > float(grant.reserved_entry_time) + entry_tolerance
            )
            slot_missed = simulation_time > reserved_exit + tolerance
            priority_refresh = bool(
                grant.vehicle_id == self.protected_request_vehicle_id
                and float(grant.reserved_entry_time)
                > simulation_time + self.timing.roadside_decision_interval
            )
            request = self.request_manager.get(grant.vehicle_id)
            if request is None:
                request = self._request_from_state(state, simulation_time)
            safe_gap_distance = float(
                self.rule_config.get("coordination", {}).get(
                    "safe_gap_advance_distance_m", 3.0
                )
            )
            if _distance_to_stop_line(state, self.rule_config) <= safe_gap_distance:
                context = self._safety_context_for(
                    state,
                    libsumo=libsumo,
                    simulation_time=simulation_time,
                    immediate_entry_prediction=True,
                )
                safe_decision = self.safety_gate.evaluate(
                    request=request,
                    grant=grant,
                    simulation_time=simulation_time,
                    context=context,
                )
                if (
                    not safe_decision.allowed
                    and grant.vehicle_id == self.protected_request_vehicle_id
                ):
                    blocker_grants = [
                        other_grant
                        for other_id in context.conflicting_vehicle_ids
                        if (
                            self.state_by_vehicle.get(other_id) is not None
                            and self.state_by_vehicle[other_id].vehicle_type == "ICV"
                        )
                        for other_grant in [
                            self.grant_manager.active_grant_for(
                                other_id, simulation_time
                            )
                        ]
                        if other_grant is not None
                        and other_grant.vehicle_id != grant.vehicle_id
                    ]
                    if blocker_grants and all(
                        self._grant_is_safely_preemptable(other, simulation_time)
                        for other in blocker_grants
                    ):
                        ignored_ids = frozenset(
                            other.vehicle_id for other in blocker_grants
                        )
                        simulated_context = self._safety_context_for(
                            state,
                            libsumo=libsumo,
                            simulation_time=simulation_time,
                            immediate_entry_prediction=True,
                            ignored_icv_grant_ids=ignored_ids,
                        )
                        simulated_decision = self.safety_gate.evaluate(
                            request=request,
                            grant=grant,
                            simulation_time=simulation_time,
                            context=simulated_context,
                        )
                        if simulated_decision.allowed:
                            for other in blocker_grants:
                                self._revoke_grant_for_atomic_replan(
                                    other,
                                    reason="safe_gap_priority_preemption",
                                    simulation_time=simulation_time,
                                )
                                self.safe_gap_preemptions_by_vehicle[
                                    other.vehicle_id
                                ] += 1
                                self.starvation_preemption_count += 1
                            safe_decision = simulated_decision
                schedule_allowed = bool(
                    safe_decision.allowed
                    and self._safe_gap_schedule_allows(
                        request=request,
                        context=context,
                        simulation_time=simulation_time,
                        libsumo=libsumo,
                    )
                )
                if (
                    safe_decision.allowed
                    and not schedule_allowed
                    and grant.vehicle_id == self.protected_request_vehicle_id
                ):
                    schedule_blockers = self._immediate_schedule_blocker_grants(
                        request=request,
                        simulation_time=simulation_time,
                    )
                    if schedule_blockers and all(
                        self._grant_is_safely_preemptable(other, simulation_time)
                        for other in schedule_blockers
                    ):
                        for other in schedule_blockers:
                            self._revoke_grant_for_atomic_replan(
                                other,
                                reason="safe_gap_priority_preemption",
                                simulation_time=simulation_time,
                            )
                            self.safe_gap_preemptions_by_vehicle[other.vehicle_id] += 1
                            self.starvation_preemption_count += 1
                        schedule_allowed = self._safe_gap_schedule_allows(
                            request=request,
                            context=context,
                            simulation_time=simulation_time,
                            libsumo=libsumo,
                        )
                if safe_decision.allowed and schedule_allowed:
                    # Immediate execution is committed later by the globally
                    # wait-sorted safe-gap transaction.
                    continue
            if not entry_missed and not slot_missed and not priority_refresh:
                continue
            if self._grant_retime_budget_exhausted(grant):
                if entry_missed or slot_missed:
                    if self._grant_is_physically_displaceable(
                        grant,
                        simulation_time,
                        enforce_retime_limit=False,
                    ):
                        self._revoke_grant_for_atomic_replan(
                            grant,
                            reason="reservation_retime_budget_exhausted",
                            simulation_time=simulation_time,
                        )
                        self.reservation_missed_slot_count += 1
                    continue
                # A priority refresh may only improve an unfrozen schedule.
                # Replanning a frozen future slot on every 0.2 s tick caused
                # an earlier/later oscillation and unbounded retime counts.
                continue
            active = [
                window
                for window in self._active_reservation_windows(simulation_time)
                if window.vehicle_id != grant.vehicle_id
            ]
            fixed = self._fixed_reservation_occupancies(
                simulation_time,
                libsumo=libsumo,
                requests=[request],
                include_all_approaching_hdv=True,
            )
            priority_repair = None
            if entry_missed or slot_missed:
                priority_repair = self._priority_preserving_reservation_repair(
                    grant=grant,
                    request=request,
                    active_windows=active,
                    fixed_occupancies=fixed,
                    simulation_time=simulation_time,
                )
            if priority_repair is not None:
                self._apply_reservation_retime(
                    grant,
                    entry_time=priority_repair.entry_time,
                    exit_time=priority_repair.exit_time,
                    lane_id=request.lane_id,
                    simulation_time=simulation_time,
                    valid_until=priority_repair.exit_time + grace,
                )
                continue
            plan = self.reservation_manager.plan(
                requests=[request],
                simulation_time=simulation_time,
                active_reservations=active,
                fixed_occupancies=fixed,
                ordering="longest_wait",
            )
            reservation = next(
                (
                    item
                    for item in plan.reservations
                    if item.vehicle_id == grant.vehicle_id
                ),
                None,
            )
            if reservation is not None:
                if (
                    priority_refresh
                    and not entry_missed
                    and not slot_missed
                    and float(reservation.entry_time)
                    >= float(grant.reserved_entry_time)
                    - self.timing.simulation_step / 2.0
                ):
                    continue
                self._apply_reservation_retime(
                    grant,
                    entry_time=float(reservation.entry_time),
                    exit_time=float(reservation.exit_time),
                    lane_id=request.lane_id,
                    simulation_time=simulation_time,
                    valid_until=float(reservation.exit_time) + grace,
                )
                continue

            if request.downstream_available:
                deferred_entry = self._deferred_reservation_entry(
                    request=request,
                    simulation_time=simulation_time,
                    blockers=active + fixed,
                )
                if deferred_entry is not None:
                    changed = self._apply_reservation_retime(
                        grant,
                        entry_time=deferred_entry,
                        exit_time=(
                            deferred_entry
                            + self.reservation_manager.config.traversal_seconds
                        ),
                        lane_id=request.lane_id,
                        simulation_time=simulation_time,
                        valid_until=(
                            deferred_entry
                            + self.reservation_manager.config.traversal_seconds
                            + grace
                        ),
                    )
                    self.reservation_deferred_retime_count += int(changed)
                    continue
                if self._grant_is_physically_displaceable(
                    grant,
                    simulation_time,
                    enforce_retime_limit=False,
                ):
                    self._revoke_grant_for_atomic_replan(
                        grant,
                        reason="reservation_no_bounded_repair",
                        simulation_time=simulation_time,
                    )
                    self.reservation_missed_slot_count += int(
                        entry_missed or slot_missed
                    )
                continue

            if priority_refresh and not entry_missed and not slot_missed:
                continue

            self.grant_manager.revoke(
                grant.vehicle_id,
                (
                    "reservation_entry_missed"
                    if entry_missed
                    else "reservation_slot_missed"
                ),
            )
            self.reservation_missed_slot_count += 1

    def _grant_retime_budget_exhausted(self, grant: Grant) -> bool:
        maximum_retimes = int(
            self.rule_config.get("coordination", {}).get(
                "maximum_reservation_retimes_per_vehicle", 1
            )
        )
        return bool(
            maximum_retimes >= 0 and grant.delay_retime_count >= maximum_retimes
        )

    def _grant_can_delegate_to_native(
        self, grant: Grant, simulation_time: float
    ) -> bool:
        state = self.state_by_vehicle.get(grant.vehicle_id)
        if (
            state is None
            or state.inside_target_junction
            or state.vehicle_id in self.execution_right_vehicle_ids
            or state.vehicle_id in self.crossing_commitment_vehicle_ids
            or self._crossing_commitment_required(state)
        ):
            return False
        request = self.request_manager.get(grant.vehicle_id)
        if request is None:
            request = self._request_from_state(state, simulation_time)
        return not self._native_handoff_has_conflicting_icv(request)

    def _delegate_grant_to_sumo_native(
        self,
        grant: Grant,
        *,
        reason: str,
        simulation_time: float | None = None,
    ) -> None:
        self.grant_manager.revoke(grant.vehicle_id, reason)
        self.sumo_native_arbitration_vehicle_ids.discard(grant.vehicle_id)
        self.sumo_native_safe_open_since.pop(grant.vehicle_id, None)
        self.safe_gap_override_vehicle_ids.discard(grant.vehicle_id)
        self.reservation_entry_right_until.pop(grant.vehicle_id, None)
        self.crossing_authorized_vehicle_ids.discard(grant.vehicle_id)
        self.sumo_native_ungranted_vehicle_ids.add(grant.vehicle_id)
        if simulation_time is not None:
            self.sumo_native_delegated_at[grant.vehicle_id] = float(simulation_time)
        if reason.startswith("reservation_retime_budget"):
            self.reservation_retime_budget_delegated_vehicle_ids.add(grant.vehicle_id)

    def _revoke_grant_for_atomic_replan(
        self,
        grant: Grant,
        *,
        reason: str,
        simulation_time: float,
    ) -> None:
        """Revoke a stale slot without opening an unmanaged conflicting gap."""

        predecessor_state = self.state_by_vehicle.get(grant.vehicle_id)
        follower_grants: list[Grant] = []
        if predecessor_state is not None and grant.reserved_lane_id:
            predecessor_distance = _distance_to_stop_line(
                predecessor_state, self.rule_config
            )
            follower_grants = sorted(
                (
                    other
                    for other in self.grant_manager.grants.values()
                    if other.grant_id != grant.grant_id
                    and other.valid_at(simulation_time)
                    and other.phase_id == "reservation_timeline"
                    and other.reserved_lane_id == grant.reserved_lane_id
                    and (state := self.state_by_vehicle.get(other.vehicle_id))
                    is not None
                    and not state.inside_target_junction
                    and _distance_to_stop_line(state, self.rule_config)
                    > predecessor_distance + 1.0e-6
                    and self._grant_is_physically_displaceable(
                        other,
                        simulation_time,
                        enforce_retime_limit=False,
                    )
                ),
                key=lambda item: (
                    _distance_to_stop_line(
                        self.state_by_vehicle[item.vehicle_id], self.rule_config
                    ),
                    item.vehicle_id,
                ),
            )
        self._revoke_single_grant_for_atomic_replan(
            grant,
            reason=reason,
            simulation_time=simulation_time,
        )
        for follower in follower_grants:
            self._revoke_single_grant_for_atomic_replan(
                follower,
                reason="same_lane_predecessor_atomic_replan",
                simulation_time=simulation_time,
            )
            self.reservation_same_lane_cascade_revoke_count += 1
            if len(self.reservation_same_lane_cascade_events) < 200:
                self.reservation_same_lane_cascade_events.append(
                    {
                        "simulation_time": float(simulation_time),
                        "predecessor_vehicle_id": grant.vehicle_id,
                        "predecessor_reason": reason,
                        "follower_vehicle_id": follower.vehicle_id,
                        "reserved_lane_id": grant.reserved_lane_id,
                        "action": "cascade_revoke_same_lane_follower",
                    }
                )

    def _revoke_single_grant_for_atomic_replan(
        self,
        grant: Grant,
        *,
        reason: str,
        simulation_time: float,
    ) -> None:
        self.grant_manager.revoke(grant.vehicle_id, reason)
        self.sumo_native_arbitration_vehicle_ids.discard(grant.vehicle_id)
        self.sumo_native_safe_open_since.pop(grant.vehicle_id, None)
        self.safe_gap_override_vehicle_ids.discard(grant.vehicle_id)
        self.reservation_entry_right_until.pop(grant.vehicle_id, None)
        self.crossing_authorized_vehicle_ids.discard(grant.vehicle_id)
        self.reservation_replan_wait_vehicle_ids.add(grant.vehicle_id)
        self.reservation_replan_not_before[grant.vehicle_id] = (
            float(simulation_time) + self.timing.roadside_decision_interval
        )
        if reason.startswith("reservation_retime_budget"):
            self.reservation_retime_budget_delegated_vehicle_ids.add(grant.vehicle_id)

    def _release_recoverable_entry_latch(
        self, state: VehicleState, decision: ControlDecision
    ) -> bool:
        if (
            decision.control_mode is not ControlMode.SUMO_WAIT
            or state.inside_target_junction
            or self._crossing_commitment_required(state)
        ):
            return False
        # A short startup latch prevents one-frame oscillation, but it is not
        # an irrevocable crossing right. If the rolling hard gate safely stops
        # the ICV before the line, it must stop blocking conflicting streams.
        released = (
            self.reservation_entry_right_until.pop(state.vehicle_id, None) is not None
        )
        if released:
            self.crossing_authorized_vehicle_ids.discard(state.vehicle_id)
        return released

    def _release_startup_entry_latch_for_rolling_safety(
        self,
        *,
        state: VehicleState,
        context: SafetyContext,
        safety: SafetyDecision,
    ) -> bool:
        """Withdraw a short startup right when a newly observed foe can be yielded to."""

        rolling_gap_safe = bool(
            safety.allowed
            and self._verified_native_gap_margin_satisfied(context)
            and self._native_hdv_priority_allows_controlled_entry(context)
        )
        if (
            state.vehicle_id not in self.reservation_entry_right_until
            or state.inside_target_junction
            or self._crossing_commitment_required(state)
            or not _comfortable_stop_before_line_possible(
                state,
                self.rule_config,
                comfortable_deceleration=self.wait_controller.comfortable_deceleration,
            )
            or rolling_gap_safe
        ):
            return False
        self.reservation_entry_right_until.pop(state.vehicle_id, None)
        self.crossing_authorized_vehicle_ids.discard(state.vehicle_id)
        return True

    def _apply_reservation_retime(
        self,
        grant: Grant,
        *,
        entry_time: float,
        exit_time: float,
        lane_id: str,
        simulation_time: float,
        valid_until: float,
        provisional: bool = False,
        predicted_entry_speed_mps: float | None = None,
        predicted_entry_delay_seconds: float = 0.0,
        conflict_profile_speed_cap_mps: float | None = None,
        conflict_profile_control_distance_m: float = 0.0,
        conflict_profile_predecessor_ids: tuple[str, ...] = (),
        conflict_profile_minimum_pet_seconds: float | None = None,
        retime_counter_deadband_seconds: float = 0.0,
        consume_retime_budget: bool = True,
    ) -> bool:
        if (
            not math.isfinite(retime_counter_deadband_seconds)
            or retime_counter_deadband_seconds < 0.0
        ):
            raise ValueError(
                "retime_counter_deadband_seconds must be finite and non-negative"
            )
        unchanged = bool(
            grant.reserved_entry_time is not None
            and grant.reserved_exit_time is not None
            and abs(float(grant.reserved_entry_time) - entry_time) <= 1.0e-9
            and abs(float(grant.reserved_exit_time) - exit_time) <= 1.0e-9
            and (grant.reserved_lane_id or "") == lane_id
        )
        grant.valid_until = max(float(grant.valid_until), valid_until)
        # Prediction metadata is refreshed with the rolling state, but it does
        # not constitute a schedule retime and must not spend the retime budget.
        grant.predicted_entry_speed_mps = predicted_entry_speed_mps
        grant.predicted_entry_delay_seconds = float(predicted_entry_delay_seconds)
        grant.conflict_profile_speed_cap_mps = conflict_profile_speed_cap_mps
        grant.conflict_profile_control_distance_m = float(
            conflict_profile_control_distance_m
        )
        grant.conflict_profile_predecessor_ids = tuple(conflict_profile_predecessor_ids)
        grant.conflict_profile_minimum_pet_seconds = (
            conflict_profile_minimum_pet_seconds
        )
        if unchanged:
            return False
        previous_entry_time = grant.reserved_entry_time
        previous_exit_time = grant.reserved_exit_time
        previous_lane_id = grant.reserved_lane_id or ""
        grant.reserved_entry_time = entry_time
        grant.reserved_exit_time = exit_time
        grant.reserved_lane_id = lane_id
        if provisional:
            grant.last_retime_time = simulation_time
            return True
        if not consume_retime_budget:
            # A rolling prediction update for the same physical blocker is one
            # repair episode, not a new policy failure. Keep the exact schedule
            # current without exhausting the finite distinct-repair budget.
            grant.last_retime_time = simulation_time
            return True
        material_retime = bool(
            previous_entry_time is None
            or previous_exit_time is None
            or previous_lane_id != lane_id
            or abs(float(previous_entry_time) - entry_time)
            > retime_counter_deadband_seconds + 1.0e-9
            or abs(float(previous_exit_time) - exit_time)
            > retime_counter_deadband_seconds + 1.0e-9
        )
        if not material_retime:
            # Rolling projection still owns the exact executable schedule.
            # Sub-grid updates are written through, but do not consume the
            # finite repair budget or create artificial retime churn.
            return False
        grant.last_retime_time = simulation_time
        grant.retime_count += 1
        if previous_entry_time is not None:
            if entry_time > float(previous_entry_time) + 1.0e-9:
                grant.delay_retime_count += 1
            elif entry_time < float(previous_entry_time) - 1.0e-9:
                grant.advance_retime_count += 1
        self.reservation_retime_count += 1
        return True

    def _priority_preserving_reservation_repair(
        self,
        *,
        grant: Grant,
        request: ICVRequest,
        active_windows: list[ReservationWindow],
        fixed_occupancies: list[ReservationWindow],
        simulation_time: float,
    ) -> ReservationWindow | None:
        """Repair a missed slot without moving it behind later reservations."""

        target_priority = _reservation_priority_key(grant)
        retained_blockers = list(fixed_occupancies)
        for window in active_windows:
            other = self.grant_manager.active_grant_for(
                window.vehicle_id, simulation_time
            )
            if (
                other is None
                or _reservation_priority_key(other) <= target_priority
                or not self._grant_is_physically_displaceable(other, simulation_time)
            ):
                retained_blockers.append(window)

        entry = self.reservation_manager.next_safe_entry(
            movement_id=request.movement_id,
            lane_id=request.lane_id,
            initial_entry=max(
                simulation_time,
                float(request.estimated_arrival_time),
            ),
            blockers=retained_blockers,
        )
        if (
            entry - simulation_time
            > self.reservation_manager.config.maximum_delay_seconds + 1.0e-9
        ):
            return None
        reservation = ReservationWindow(
            vehicle_id=request.vehicle_id,
            movement_id=request.movement_id,
            entry_time=entry,
            exit_time=(entry + self.reservation_manager.config.traversal_seconds),
            natural_entry_time=float(request.estimated_arrival_time),
            source="priority_preserving_missed_slot_repair",
            lane_id=request.lane_id,
        )
        displaced = self._displace_conflicting_future_grants(
            request=request,
            reservation=reservation,
            active_windows=active_windows,
            simulation_time=simulation_time,
        )
        return reservation if displaced is not None else None

    def _deferred_reservation_entry(
        self,
        *,
        request: ICVRequest,
        simulation_time: float,
        blockers: list[ReservationWindow],
    ) -> float | None:
        entry = self.reservation_manager.next_safe_entry(
            movement_id=request.movement_id,
            lane_id=request.lane_id,
            initial_entry=(
                simulation_time
                + max(
                    self.timing.roadside_decision_interval,
                    self.timing.simulation_step,
                )
            ),
            blockers=(
                window for window in blockers if window.vehicle_id != request.vehicle_id
            ),
        )
        natural_entry = max(
            float(simulation_time), float(request.estimated_arrival_time)
        )
        if (
            entry - simulation_time
            > self.reservation_manager.config.planning_horizon_seconds + 1.0e-9
            or entry - natural_entry
            > self.reservation_manager.config.maximum_delay_seconds + 1.0e-9
        ):
            return None
        return entry

    def _revoke_missed_reservations(self, simulation_time: float) -> None:
        tolerance = self.reservation_manager.config.missed_slot_tolerance_seconds
        entry_tolerance = (
            self.reservation_manager.config.entry_lateness_tolerance_seconds
        )
        for grant in list(self.grant_manager.grants.values()):
            if (
                not grant.valid_at(simulation_time)
                or grant.reserved_entry_time is None
                or grant.phase_id != "reservation_timeline"
                or grant.vehicle_id in self.sumo_native_arbitration_vehicle_ids
            ):
                continue
            state = self.state_by_vehicle.get(grant.vehicle_id)
            if state is None or state.inside_target_junction:
                continue
            reserved_exit = (
                float(grant.reserved_exit_time)
                if grant.reserved_exit_time is not None
                else float(grant.reserved_entry_time)
            )
            entry_missed = bool(
                entry_tolerance is not None
                and grant.vehicle_id not in self.crossing_commitment_vehicle_ids
                and simulation_time > float(grant.reserved_entry_time) + entry_tolerance
            )
            if entry_missed or simulation_time > reserved_exit + tolerance:
                self.grant_manager.revoke(
                    grant.vehicle_id,
                    (
                        "reservation_entry_missed"
                        if entry_missed
                        else "reservation_slot_missed"
                    ),
                )
                self.reservation_missed_slot_count += 1

    def _stamp_phase_grant_windows(
        self,
        grants: list[Grant],
        requests: list[ICVRequest],
        simulation_time: float,
    ) -> None:
        requests_by_id = {request.vehicle_id: request for request in requests}
        lane_last_entry: dict[str, float] = {
            window.lane_id: window.entry_time
            for window in self._active_reservation_windows(simulation_time)
            if window.lane_id
        }
        headway = self.reservation_manager.config.same_lane_headway_seconds
        traversal = self.reservation_manager.config.traversal_seconds
        for grant in grants:
            request = requests_by_id.get(grant.vehicle_id)
            if request is None:
                continue
            entry = max(simulation_time, float(request.estimated_arrival_time))
            if request.lane_id in lane_last_entry:
                entry = max(entry, lane_last_entry[request.lane_id] + headway)
            lane_last_entry[request.lane_id] = entry
            grant.reserved_entry_time = entry
            grant.reserved_exit_time = entry + traversal
            grant.reserved_lane_id = request.lane_id

    def _issue_opportunistic_reservations(
        self,
        *,
        selected_phase: dict[str, Any],
        active_requests: list[ICVRequest],
        simulation_time: float,
        plan: ReservationPlan | None = None,
    ) -> tuple[list[Grant], int, int, list[float]]:
        if selected_phase["phase_id"] == "phase_clearance":
            return [], 0, 0, []
        selected_movements = set(selected_phase["movement_ids"])
        requests = [
            request
            for request in active_requests
            if request.movement_id not in selected_movements
            and self.grant_manager.active_grant_for(request.vehicle_id, simulation_time)
            is None
        ]
        if plan is None:
            plan = self.reservation_manager.plan(
                requests=requests,
                simulation_time=simulation_time,
                active_reservations=self._active_reservation_windows(simulation_time),
                fixed_occupancies=self._fixed_reservation_occupancies(simulation_time),
                ordering=self.reservation_ordering,
                phase_prior_movements=selected_phase["movement_ids"],
            )
        grants = self.grant_manager.issue_for_reservations(
            reservations=list(plan.reservations),
            requests=active_requests,
            vehicle_types=self.vehicle_types,
            simulation_time=simulation_time,
            validity_grace_seconds=(
                self.reservation_manager.config.validity_grace_seconds
            ),
        )
        return (
            grants,
            len(plan.rejected_vehicle_ids),
            plan.safe_conflicting_pair_count,
            [reservation.delay_seconds for reservation in plan.reservations],
        )

    def _opportunistic_reservation_candidates(
        self,
        *,
        selected_phase: dict[str, Any],
        active_requests: list[ICVRequest],
        simulation_time: float,
    ) -> tuple[ReservationPlanCandidate, ...]:
        if selected_phase["phase_id"] == "phase_clearance":
            return ()
        selected_movements = set(selected_phase["movement_ids"])
        requests = [
            request
            for request in active_requests
            if request.movement_id not in selected_movements
            and self.grant_manager.active_grant_for(request.vehicle_id, simulation_time)
            is None
        ]
        return self.reservation_manager.candidate_plans(
            requests=requests,
            simulation_time=simulation_time,
            active_reservations=self._active_reservation_windows(simulation_time),
            fixed_occupancies=self._fixed_reservation_occupancies(simulation_time),
            phase_prior_movements=selected_phase["movement_ids"],
        )

    def _select_configured_reservation_candidate(
        self,
        candidates: tuple[ReservationPlanCandidate, ...],
        *,
        preferred_ordering: ReservationOrdering | None = None,
    ) -> ReservationPlanCandidate | None:
        feasible = [item for item in candidates if item.feasible]
        ordering = preferred_ordering or self.reservation_ordering
        return next(
            (item for item in feasible if item.ordering == ordering),
            feasible[0] if feasible else None,
        )

    def _filter_no_regret_reservation_candidates(
        self,
        *,
        requests: list[ICVRequest],
        candidates: tuple[ReservationPlanCandidate, ...],
        simulation_time: float,
        libsumo: Any | None,
    ) -> tuple[
        tuple[ReservationPlanCandidate, ...],
        dict[str, float | None],
    ]:
        """Keep only proactive slots that do not delay a native-moving ICV."""

        coordination = self.rule_config.get("coordination", {})
        if not bool(coordination.get("no_regret_late_binding", False)):
            return candidates, {}
        if self._full_icv_reservation_mode():
            return candidates, {}
        eligible = {
            request.vehicle_id: request
            for request in requests
            if self._no_regret_native_opportunity(
                request=request,
                simulation_time=simulation_time,
                libsumo=libsumo,
            )
        }
        if not eligible:
            return candidates, {}

        maximum_delay = float(
            coordination.get("no_regret_maximum_proactive_delay_seconds", 0.0)
        )
        if maximum_delay < 0.0:
            raise ValueError(
                "no_regret_maximum_proactive_delay_seconds must be non-negative"
            )
        maximum_proactive_distance = float(
            coordination.get("no_regret_maximum_proactive_distance_m", 40.0)
        )
        if maximum_proactive_distance <= 0.0:
            raise ValueError("no_regret_maximum_proactive_distance_m must be positive")
        minimum_delays: dict[str, float | None] = {
            vehicle_id: None for vehicle_id in eligible
        }
        admissible_vehicle_ids: set[str] = set()
        for candidate in candidates:
            reservation_by_vehicle = {
                reservation.vehicle_id: reservation
                for reservation in candidate.plan.reservations
            }
            for vehicle_id in eligible:
                reservation = reservation_by_vehicle.get(vehicle_id)
                if reservation is None:
                    continue
                delay = float(reservation.delay_seconds)
                previous = minimum_delays[vehicle_id]
                minimum_delays[vehicle_id] = (
                    delay if previous is None else min(previous, delay)
                )
                if self._no_regret_reservation_is_admissible(
                    request=eligible[vehicle_id],
                    reservation=reservation,
                    simulation_time=simulation_time,
                    maximum_delay=maximum_delay,
                    maximum_proactive_distance=maximum_proactive_distance,
                ):
                    admissible_vehicle_ids.add(vehicle_id)
        bypass_delays = {
            vehicle_id: delay
            for vehicle_id, delay in minimum_delays.items()
            if vehicle_id not in admissible_vehicle_ids
        }
        if bypass_delays:
            self.no_regret_candidate_rejection_count += len(candidates)
            return (), bypass_delays

        filtered: list[ReservationPlanCandidate] = []
        for candidate in candidates:
            reservation_by_vehicle = {
                reservation.vehicle_id: reservation
                for reservation in candidate.plan.reservations
            }
            if all(
                (reservation := reservation_by_vehicle.get(vehicle_id)) is not None
                and self._no_regret_reservation_is_admissible(
                    request=eligible[vehicle_id],
                    reservation=reservation,
                    simulation_time=simulation_time,
                    maximum_delay=maximum_delay,
                    maximum_proactive_distance=maximum_proactive_distance,
                )
                for vehicle_id in eligible
            ):
                filtered.append(candidate)
        self.no_regret_candidate_rejection_count += len(candidates) - len(filtered)
        return tuple(filtered), {}

    def _no_regret_reservation_is_admissible(
        self,
        *,
        request: ICVRequest,
        reservation: ReservationWindow,
        simulation_time: float,
        maximum_delay: float,
        maximum_proactive_distance: float,
    ) -> bool:
        if (
            reservation.delay_seconds <= maximum_delay + 1.0e-9
            and request.distance_to_stop_line <= maximum_proactive_distance + 1.0e-9
        ):
            return True
        return self._coordinated_yield_reservation_is_executable(
            request=request,
            reservation=reservation,
            simulation_time=simulation_time,
        )

    def _coordinated_yield_reservation_is_executable(
        self,
        *,
        request: ICVRequest,
        reservation: ReservationWindow,
        simulation_time: float,
    ) -> bool:
        """Allow a smooth yield behind an earlier, already controlled slot."""

        coordination = self.rule_config.get("coordination", {})
        if not bool(coordination.get("no_regret_coordinated_yield_enabled", True)):
            return False
        remaining_time = float(reservation.entry_time) - simulation_time
        if remaining_time <= self.timing.vehicle_decision_interval:
            return False
        distance = max(0.0, float(request.distance_to_stop_line))
        speed = max(0.0, float(request.speed))
        required_acceleration = (
            2.0
            * (distance - speed * remaining_time)
            / (remaining_time * remaining_time)
        )
        maximum_deceleration = float(
            coordination.get("no_regret_maximum_coordinated_deceleration_mps2", 3.0)
        )
        if maximum_deceleration <= 0.0:
            raise ValueError(
                "no_regret_maximum_coordinated_deceleration_mps2 must be positive"
            )
        if (
            required_acceleration < -maximum_deceleration - 1.0e-9
            or required_acceleration
            > float(self.rule_config["safety"]["maximum_acceleration"]) + 1.0e-9
        ):
            return False

        blockers = [
            window
            for window in self._active_reservation_windows(simulation_time)
            if window.vehicle_id != request.vehicle_id
            and window.vehicle_id not in self.sumo_native_arbitration_vehicle_ids
            and window.vehicle_id not in self.sumo_native_ungranted_vehicle_ids
            and window.vehicle_id not in self.sumo_native_deferred_vehicle_ids
            and _movement_conflicts(
                self.conflict_matrix,
                request.movement_id,
                window.movement_id,
            )
            and window.entry_time <= reservation.entry_time + 1.0e-9
        ]
        if not blockers:
            return False
        earliest_controlled_entry = self.reservation_manager.next_safe_entry(
            movement_id=request.movement_id,
            lane_id=request.lane_id,
            initial_entry=float(reservation.natural_entry_time),
            blockers=blockers,
        )
        tolerance = self.timing.roadside_decision_interval + 1.0e-9
        return bool(
            earliest_controlled_entry > float(reservation.natural_entry_time) + 1.0e-9
            and abs(float(reservation.entry_time) - earliest_controlled_entry)
            <= tolerance
        )

    def _release_exhausted_control_wait_budgets(
        self,
        requests: list[ICVRequest],
        simulation_time: float,
    ) -> None:
        """Return a delayed ICV to SUMO before control adds a long stop."""

        # In dense ICV traffic, handing one delayed reservation back to SUMO
        # inserts an unmanaged trajectory into every other ICV's schedule. The
        # starvation/safe-gap logic retains priority while consistency repair
        # handles a genuinely missed slot, so the low-penetration handoff is not
        # applicable in full-reservation mode.
        if self._full_icv_reservation_mode():
            return
        coordination = self.rule_config.get("coordination", {})
        raw_budget = coordination.get("no_regret_controlled_wait_budget_seconds")
        if raw_budget is None:
            return
        budget = float(raw_budget)
        if budget <= 0.0:
            raise ValueError(
                "no_regret_controlled_wait_budget_seconds must be positive"
            )
        stopline_distance = float(coordination.get("safe_gap_advance_distance_m", 3.0))
        ordered_requests = sorted(
            requests,
            key=lambda request: (
                -float(request.waiting_time),
                float(request.request_time),
                request.vehicle_id,
            ),
        )
        for request in ordered_requests:
            grant = self.grant_manager.active_grant_for(
                request.vehicle_id, simulation_time
            )
            state = self.state_by_vehicle.get(request.vehicle_id)
            if (
                grant is None
                or grant.phase_id != "reservation_timeline"
                or state is None
                or state.inside_target_junction
                or request.vehicle_id in self.execution_right_vehicle_ids
                or request.vehicle_id in self.crossing_commitment_vehicle_ids
                or request.vehicle_id in self.sumo_native_arbitration_vehicle_ids
                or self._crossing_commitment_required(state)
                or float(request.waiting_time) + 1.0e-9 < budget
                or simulation_time - float(grant.issued_time) + 1.0e-9 < budget
                or _distance_to_stop_line(state, self.rule_config) > stopline_distance
                or self._native_handoff_has_conflicting_icv(request)
            ):
                continue
            self.grant_manager.revoke(
                request.vehicle_id,
                "no_regret_controlled_wait_budget_exhausted",
            )
            self.sumo_native_ungranted_vehicle_ids.add(request.vehicle_id)
            self.sumo_native_delegated_at[request.vehicle_id] = float(simulation_time)
            self.sumo_native_safe_open_since.pop(request.vehicle_id, None)
            self.safe_gap_override_vehicle_ids.discard(request.vehicle_id)
            self.wait_controller.constraints.pop(request.vehicle_id, None)
            self.no_regret_wait_budget_release_vehicle_ids.add(request.vehicle_id)

    def _reacquire_waiting_native_handoff(
        self,
        requests: list[ICVRequest],
        simulation_time: float,
    ) -> None:
        """Return one roadside-delegated, stopped ICV to reservation planning."""

        coordination = self.rule_config.get("coordination", {})
        cooldown = float(
            coordination.get("sumo_native_reacquire_cooldown_seconds", 3.0)
        )
        minimum_wait = float(
            coordination.get("sumo_native_reacquire_wait_seconds", 3.0)
        )
        stopline_distance = float(coordination.get("safe_gap_advance_distance_m", 3.0))
        stopped_threshold = float(
            self.rule_config.get("metrics", {}).get("stopped_speed_threshold", 0.1)
        )
        candidates = []
        for request in requests:
            vehicle_id = request.vehicle_id
            state = self.state_by_vehicle.get(vehicle_id)
            delegated_at = self.sumo_native_delegated_at.get(vehicle_id)
            if (
                state is None
                or delegated_at is None
                or vehicle_id not in self.sumo_native_ungranted_vehicle_ids
                or vehicle_id in self.sumo_native_reacquired_vehicle_ids
                or state.inside_target_junction
                or float(state.speed) > stopped_threshold + 1.0e-9
                or float(request.waiting_time) + 1.0e-9 < minimum_wait
                or simulation_time - delegated_at + 1.0e-9 < cooldown
                or _distance_to_stop_line(state, self.rule_config)
                > stopline_distance + 1.0e-9
            ):
                continue
            candidates.append(request)
        if not candidates:
            return
        selected = min(
            candidates,
            key=lambda request: (
                -float(request.waiting_time),
                float(request.request_time),
                request.vehicle_id,
            ),
        )
        self.sumo_native_ungranted_vehicle_ids.discard(selected.vehicle_id)
        self.sumo_native_delegated_at.pop(selected.vehicle_id, None)
        self.sumo_native_reacquired_vehicle_ids.add(selected.vehicle_id)
        self.reservation_replan_wait_vehicle_ids.add(selected.vehicle_id)
        self.sumo_native_reacquire_count += 1

    def _native_handoff_has_conflicting_icv(self, request: ICVRequest) -> bool:
        """Keep a handoff out of any committed or unmanaged ICV conflict."""

        for vehicle_id, other in self.state_by_vehicle.items():
            if (
                vehicle_id == request.vehicle_id
                or other is None
                or other.vehicle_type != "ICV"
                or other.movement_id == request.movement_id
                or not _movement_conflicts(
                    self.conflict_matrix,
                    request.movement_id,
                    other.movement_id,
                )
            ):
                continue
            if (
                vehicle_id in self.sumo_native_ungranted_vehicle_ids
                or vehicle_id in self.sumo_native_deferred_vehicle_ids
                or _icv_requires_physical_conflict_protection(
                    other,
                    execution_right_vehicle_ids=self.execution_right_vehicle_ids,
                    crossing_commitment_vehicle_ids=(
                        self.crossing_commitment_vehicle_ids
                    ),
                    crossing_authorized_vehicle_ids=(
                        self.crossing_authorized_vehicle_ids
                    ),
                )
                or (
                    self.previous_control_modes.get(vehicle_id)
                    is ControlMode.SUMO_NATIVE
                    and self._crossing_commitment_required(other)
                )
            ):
                return True
        return False

    def _no_regret_native_opportunity(
        self,
        *,
        request: ICVRequest,
        simulation_time: float,
        libsumo: Any | None,
    ) -> bool:
        if self._full_icv_reservation_mode():
            return False
        coordination = self.rule_config.get("coordination", {})
        state = self.state_by_vehicle.get(request.vehicle_id)
        moving_unqueued = bool(
            float(request.speed)
            >= float(coordination.get("no_regret_minimum_speed_mps", 1.0))
            and float(request.waiting_time)
            <= float(coordination.get("no_regret_maximum_waiting_seconds", 0.5))
        )
        if (
            state is None
            or libsumo is None
            or not self._ungranted_icv_sumo_native_enabled()
            or request.inside_conflict_zone
            or not request.downstream_available
            or request.vehicle_id == self.protected_request_vehicle_id
            or self._reservation_request_has_close_leader(request)
        ):
            return False
        # SUMO remains the continuous safety authority during deferral. Exact
        # junction-foe support is required so every controlled reservation can
        # schedule around this vehicle's continuously updated native trajectory.
        exact_foes_available = (
            _sumo_junction_foe_records(
                libsumo,
                request.vehicle_id,
                _integration_distance(
                    self.rule_config, "hdv_priority_detection_distance", 50.0
                ),
            )
            is not None
        )
        return bool(
            exact_foes_available
            and (
                moving_unqueued
                or _sumo_native_priority_open(libsumo, request.vehicle_id) is True
            )
        )

    def _runtime_reservation_selection(
        self,
        simulation_time: float,
        candidates: tuple[ReservationPlanCandidate, ...],
        configured: ReservationPlanCandidate | None,
    ) -> tuple[
        ReservationPlanCandidate | None,
        dict[str, float],
        dict[str, float | None],
        str,
        str,
    ]:
        select = getattr(self.hierarchical_runtime, "select_reservation", None)
        if configured is None or not candidates or not callable(select):
            return configured, {}, {}, "configured_reservation_ordering", ""
        try:
            decision = select(
                RuntimeReservationContext(
                    simulation_time=float(simulation_time),
                    rule_selected_candidate_id=configured.candidate_id,
                    candidates=candidates,
                )
            )
        except Exception as exc:
            self.hierarchical_model_error_count += 1
            error = f"{type(exc).__name__}: {exc}"
            self.hierarchical_model_errors.append(
                {
                    "kind": "reservation",
                    "simulation_time": simulation_time,
                    "error": error,
                }
            )
            return configured, {}, {}, "configured_reservation_ordering", error
        if decision.model_error is not None:
            self.hierarchical_model_error_count += 1
            self.hierarchical_model_errors.append(
                {
                    "kind": "reservation",
                    "simulation_time": simulation_time,
                    "error": decision.model_error,
                }
            )
            return (
                configured,
                dict(decision.scores),
                dict(decision.collision_probabilities),
                "configured_reservation_ordering",
                decision.model_error,
            )
        candidate_by_id = {
            item.candidate_id: item for item in candidates if item.feasible
        }
        if (
            decision.selected_candidate_id is None
            and "reservation_diffusion_abstain" in str(decision.source)
        ):
            self.dreamer_reservation_abstention_count += 1
            return (
                None,
                dict(decision.scores),
                dict(decision.collision_probabilities),
                str(decision.source),
                "",
            )
        selected = candidate_by_id.get(decision.selected_candidate_id)
        if selected is None:
            self.hard_counters["hierarchical_invalid_phase_count"] += 1
            return (
                configured,
                dict(decision.scores),
                dict(decision.collision_probabilities),
                "configured_reservation_ordering",
                "runtime_selected_infeasible_or_unknown_reservation_candidate",
            )
        if decision.source.startswith("dreamerv3"):
            self.dreamer_reservation_execution_count += 1
        return (
            selected,
            dict(decision.scores),
            dict(decision.collision_probabilities),
            str(decision.source),
            "",
        )

    def _reservation_target_speed(
        self,
        state: VehicleState,
        grant: Grant | None,
        simulation_time: float,
    ) -> float | None:
        if (
            self.coordination_mode
            not in {"spatiotemporal_reservation", "hybrid_reservation"}
            or grant is None
            or grant.reserved_entry_time is None
            or grant.phase_id != "reservation_timeline"
            or state.inside_target_junction
        ):
            return None
        speed_limit = 13.89
        immediate_release = state.vehicle_id in self.safe_gap_override_vehicle_ids
        remaining_time = (
            0.0
            if immediate_release
            else float(grant.reserved_entry_time) - simulation_time
        )
        current_speed = max(0.0, float(state.speed))
        target = _reservation_tracking_target_speed(
            distance=_distance_to_stop_line(state, self.rule_config),
            current_speed=current_speed,
            remaining_time=remaining_time,
            control_interval=self.timing.vehicle_decision_interval,
            maximum_acceleration=float(
                self.rule_config["safety"]["maximum_acceleration"]
            ),
            maximum_deceleration=-abs(
                float(
                    self.rule_config.get("coordination", {}).get(
                        "reservation_tracking_maximum_deceleration_mps2",
                        self.wait_controller.comfortable_deceleration,
                    )
                )
            ),
            speed_limit=speed_limit,
            minimum_terminal_speed=float(
                self.rule_config.get("coordination", {}).get(
                    "reservation_tracking_minimum_entry_speed_mps",
                    self.rule_config.get("integration", {}).get(
                        "sumo_native_minimum_entry_speed_mps", 6.0
                    ),
                )
            ),
            target_terminal_speed=(
                grant.predicted_entry_speed_mps
                if grant.conflict_profile_speed_cap_mps is not None
                else None
            ),
        )
        if (
            (
                immediate_release
                or simulation_time + 1.0e-9 >= float(grant.reserved_entry_time)
            )
            and grant.conflict_profile_speed_cap_mps is None
            and _distance_to_stop_line(state, self.rule_config)
            <= float(self.rule_config["safety"]["stop_line_buffer"])
        ):
            crossing_speed = _conflict_occupancy_distance(self.rule_config) / max(
                self.reservation_manager.config.traversal_seconds, 1.0e-6
            )
            acceleration_limited_speed = (
                current_speed
                + float(self.rule_config["safety"]["maximum_acceleration"])
                * self.timing.vehicle_decision_interval
            )
            target = max(
                target,
                min(speed_limit, crossing_speed, acceleration_limited_speed),
            )
        return target

    def _authorized_sumo_native_arbitration_allowed(
        self,
        *,
        request: ICVRequest,
        grant: Grant | None,
        context: SafetyContext,
        immediate_context: SafetyContext | None = None,
        safety: SafetyDecision,
        slot_open: bool,
    ) -> bool:
        if request.vehicle_id in self.crossing_authorized_vehicle_ids:
            return False
        if not bool(
            self.rule_config.get("integration", {}).get(
                "sumo_native_priority_authority", False
            )
        ):
            return False
        # SUMO may arbitrate an authorized ICV against native HDV priority, but it
        # must never arbitrate against another committed ICV.  The latter is owned
        # by the roadside reservation and safety layers; delegating it to SUMO can
        # let both ICVs enter the same conflict zone under separate control modes.
        immediate_context = immediate_context or context
        if (
            context.hdv_precedence_vehicle_ids
            or immediate_context.hdv_precedence_vehicle_ids
        ):
            return False
        exact_hdv_hard_gap = self._exact_native_hdv_gap_meets_hard_floor(
            immediate_context
        )
        if (
            context.physical_icv_conflict_vehicle_ids
            or immediate_context.physical_icv_conflict_vehicle_ids
            or (
                (
                    context.physical_hdv_conflict_vehicle_ids
                    or immediate_context.physical_hdv_conflict_vehicle_ids
                )
                and not exact_hdv_hard_gap
            )
            or not self._robust_icv_gap_margin_satisfied(immediate_context)
        ):
            return False
        native_managed_checks = {
            "leader_gap",
            "conflict_zone_occupied",
            "hdv_rule_conflict",
            "physical_hdv_conflict",
            "hdv_precedence",
            "ttc",
            "pet",
        }
        takeover_deceleration_threshold = float(
            self.rule_config.get("integration", {}).get(
                "sumo_native_takeover_deceleration_threshold", -3.0
            )
        )
        native_motion_in_progress = bool(
            request.vehicle_id in self.recent_turn_braking_vehicle_ids
            or (
                context.acceleration <= takeover_deceleration_threshold
                and request.vehicle_id not in self.proactive_native_approach_vehicle_ids
                and self.previous_control_modes.get(
                    request.vehicle_id, ControlMode.SUMO_NATIVE
                )
                is ControlMode.SUMO_NATIVE
            )
        )
        low_speed_exact_hdv_start = bool(
            exact_hdv_hard_gap
            and float(request.speed)
            <= float(
                self.rule_config.get("integration", {}).get(
                    "sumo_native_safe_handoff_speed_threshold", 2.0
                )
            )
        )
        return bool(
            grant is not None
            and grant.phase_id == "reservation_timeline"
            and slot_open
            and request.downstream_available
            and immediate_context.downstream_available
            and immediate_context.exact_junction_foes_available
            and (
                (
                    safety.allowed
                    and (
                        (
                            immediate_context.native_priority_open is True
                            and self.previous_control_modes.get(
                                request.vehicle_id,
                                ControlMode.SUMO_NATIVE,
                            )
                            is ControlMode.SUMO_NATIVE
                        )
                        or native_motion_in_progress
                        or low_speed_exact_hdv_start
                    )
                )
                or (
                    not safety.allowed
                    and safety.failed_checks
                    and set(safety.failed_checks) <= native_managed_checks
                )
            )
        )

    def _exact_native_hdv_gap_meets_hard_floor(self, context: SafetyContext) -> bool:
        """Accept a SUMO-owned HDV gap only at the statutory TTC/PET floor."""

        conflicting_hdvs = [
            state
            for vehicle_id in context.conflicting_vehicle_ids
            if (state := self.state_by_vehicle.get(vehicle_id)) is not None
            and state.vehicle_type == "HDV"
        ]
        committed_icv_conflict = bool(context.physical_icv_conflict_vehicle_ids) or any(
            (state := self.state_by_vehicle.get(vehicle_id)) is not None
            and state.vehicle_type == "ICV"
            and _icv_requires_physical_conflict_protection(
                state,
                execution_right_vehicle_ids=self.execution_right_vehicle_ids,
                crossing_commitment_vehicle_ids=(self.crossing_commitment_vehicle_ids),
                crossing_authorized_vehicle_ids=(self.crossing_authorized_vehicle_ids),
            )
            for vehicle_id in context.conflicting_vehicle_ids
        )
        return bool(
            conflicting_hdvs
            and not committed_icv_conflict
            and not context.physical_icv_conflict_vehicle_ids
            and not context.hdv_precedence_vehicle_ids
            and not any(state.inside_target_junction for state in conflicting_hdvs)
            and context.exact_junction_foes_available
            and context.native_priority_open is True
            and context.pet is not None
            and context.pet + 1.0e-9 >= self.safety_gate.config.minimum_pet
            and (
                context.ttc is None
                or context.ttc + 1.0e-9 >= self.safety_gate.config.minimum_ttc
            )
        )

    def _robust_icv_gap_margin_satisfied(self, context: SafetyContext) -> bool:
        """Require prediction headroom against committed ICVs and observed HDVs."""

        committed_icv_conflict = any(
            (state := self.state_by_vehicle.get(vehicle_id)) is not None
            and state.vehicle_type == "ICV"
            and _icv_requires_physical_conflict_protection(
                state,
                execution_right_vehicle_ids=self.execution_right_vehicle_ids,
                crossing_commitment_vehicle_ids=(self.crossing_commitment_vehicle_ids),
                crossing_authorized_vehicle_ids=(self.crossing_authorized_vehicle_ids),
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
        required_pet = max(
            self.safety_gate.config.minimum_pet,
            float(
                self.rule_config.get("coordination", {}).get(
                    "safe_gap_minimum_pet_seconds",
                    self.safety_gate.config.minimum_pet + 0.5,
                )
            ),
        )
        if observed_hdv_conflict:
            required_pet = max(
                required_pet,
                float(
                    self.rule_config.get("coordination", {}).get(
                        "safe_gap_minimum_hdv_pet_seconds", required_pet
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

    def _native_hdv_priority_allows_controlled_entry(
        self, context: SafetyContext
    ) -> bool:
        """Require SUMO right-of-way only when a conflicting HDV is observed."""

        conflicting_hdv = any(
            (state := self.state_by_vehicle.get(vehicle_id)) is not None
            and state.vehicle_type == "HDV"
            for vehicle_id in context.conflicting_vehicle_ids
        )
        return bool(
            not context.hdv_precedence_vehicle_ids
            and (not conflicting_hdv or context.native_priority_open is True)
        )

    def _ungranted_icv_sumo_native_enabled(self) -> bool:
        return bool(
            self.rule_config.get("integration", {}).get(
                "ungranted_icv_sumo_native", False
            )
        )

    def _ungranted_icv_native_approach_allowed(self, state: VehicleState) -> bool:
        """Whether an ungranted ICV may remain under native longitudinal control.

        The legacy controller preserves its historical native-fallback contract.
        Architectures that promise a roadside stop-line authority can override
        this hook with a prospective braking-envelope check.
        """

        del state
        return True

    def _ungranted_conflicting_icv_yield_required(
        self,
        state: VehicleState,
        conflicting_vehicle_ids: tuple[str, ...] | list[str],
    ) -> bool:
        """Preserve a stop for an unscheduled ICV facing committed ICV traffic."""

        coordination = self.rule_config.get("coordination", {})
        return bool(
            self.coordination_mode
            in {"spatiotemporal_reservation", "hybrid_reservation"}
            and coordination.get("ungranted_conflicting_icv_controlled_yield", True)
            and conflicting_vehicle_ids
            and not state.inside_target_junction
            and _comfortable_stop_before_line_possible(
                state,
                self.rule_config,
                comfortable_deceleration=(
                    self.wait_controller.comfortable_deceleration
                ),
            )
        )

    def _ungranted_conflicting_hdv_yield_required(
        self,
        state: VehicleState,
        conflicting_vehicle_ids: tuple[str, ...] | list[str],
    ) -> bool:
        """Keep an unscheduled ICV stopped while a physical HDV conflict clears."""

        coordination = self.rule_config.get("coordination", {})
        return bool(
            self.coordination_mode
            in {"spatiotemporal_reservation", "hybrid_reservation"}
            and coordination.get("ungranted_conflicting_hdv_controlled_yield", True)
            and conflicting_vehicle_ids
            and not state.inside_target_junction
            and _comfortable_stop_before_line_possible(
                state,
                self.rule_config,
                comfortable_deceleration=(
                    self.wait_controller.comfortable_deceleration
                ),
            )
        )

    def _full_icv_reservation_mode(self) -> bool:
        coordination = self.rule_config.get("coordination", {})
        raw_threshold = coordination.get("full_reservation_minimum_icv_penetration")
        if raw_threshold is None:
            return False
        threshold = float(raw_threshold)
        if not 0.0 <= threshold <= 1.0:
            raise ValueError(
                "full_reservation_minimum_icv_penetration must be in [0, 1]"
            )
        scenario_context = self.rule_config.get("scenario_context", {})
        if not isinstance(scenario_context, dict):
            raise ValueError("scenario_context must be a mapping")
        penetration = scenario_context.get("icv_penetration")
        return bool(
            penetration is not None and float(penetration) + 1.0e-9 >= threshold
        )

    def _revoke_stoppable_native_arbitration_for_icv_conflict(
        self,
        *,
        state: VehicleState,
        context: SafetyContext,
    ) -> bool:
        """Close a temporary SUMO handoff when a new ICV conflict appears."""

        protected_icv_conflict = bool(context.physical_icv_conflict_vehicle_ids) or any(
            (other := self.state_by_vehicle.get(vehicle_id)) is not None
            and other.vehicle_type == "ICV"
            and _icv_requires_physical_conflict_protection(
                other,
                execution_right_vehicle_ids=self.execution_right_vehicle_ids,
                crossing_commitment_vehicle_ids=(self.crossing_commitment_vehicle_ids),
                crossing_authorized_vehicle_ids=(self.crossing_authorized_vehicle_ids),
            )
            for vehicle_id in context.conflicting_vehicle_ids
        )

        if (
            state.vehicle_id not in self.sumo_native_arbitration_vehicle_ids
            or state.inside_target_junction
            or state.vehicle_id in self.crossing_commitment_vehicle_ids
            or self._crossing_commitment_required(state)
            or not _comfortable_stop_before_line_possible(
                state,
                self.rule_config,
                comfortable_deceleration=(
                    self.wait_controller.comfortable_deceleration
                ),
            )
            or not protected_icv_conflict
        ):
            return False
        self.sumo_native_arbitration_vehicle_ids.discard(state.vehicle_id)
        self.sumo_native_safe_open_since.pop(state.vehicle_id, None)
        self.sumo_native_arbitration_icv_revoke_count += 1
        return True

    def _sumo_native_arbitration_active(
        self,
        *,
        state: VehicleState,
        grant: Grant | None,
        simulation_time: float,
    ) -> bool:
        if state.vehicle_id not in self.sumo_native_arbitration_vehicle_ids:
            return False
        if state.inside_target_junction:
            self._handoff_authorized_native_arbitration_on_entry(state)
            return False
        if grant is not None and grant.valid_at(simulation_time):
            return True
        self.sumo_native_arbitration_vehicle_ids.discard(state.vehicle_id)
        return False

    def _handoff_authorized_native_arbitration_on_entry(
        self, state: VehicleState
    ) -> bool:
        """Restore continuous model control once authorized SUMO arbitration enters."""

        if (
            state.vehicle_type != "ICV"
            or not state.inside_target_junction
            or state.vehicle_id not in self.sumo_native_arbitration_vehicle_ids
        ):
            return False
        self.sumo_native_arbitration_vehicle_ids.discard(state.vehicle_id)
        self.sumo_native_safe_open_since.pop(state.vehicle_id, None)
        self.execution_right_vehicle_ids.add(state.vehicle_id)
        self.crossing_authorized_vehicle_ids.add(state.vehicle_id)
        self.sumo_native_junction_entry_handoff_count += 1
        return True

    def _maintain_sumo_native_grant(
        self,
        *,
        state: VehicleState,
        grant: Grant,
        simulation_time: float,
    ) -> None:
        can_stop_before_line = _comfortable_stop_before_line_possible(
            state,
            self.rule_config,
            comfortable_deceleration=self.wait_controller.comfortable_deceleration,
        )
        if (
            not state.inside_target_junction
            and self._sumo_native_leader_blocked(state)
            and can_stop_before_line
        ):
            release_time = simulation_time + self.timing.vehicle_decision_interval
            if float(grant.valid_until) > release_time + 1.0e-9:
                grant.valid_until = release_time
                self.sumo_native_leader_blocked_release_count += 1
            return
        grant.valid_until = max(
            float(grant.valid_until),
            simulation_time + self.reservation_manager.config.validity_grace_seconds,
        )

    def _retime_native_safe_handoff(
        self,
        *,
        state: VehicleState,
        request: ICVRequest,
        grant: Grant,
        simulation_time: float,
    ) -> bool:
        """Convert a continuously verified native gap into an executable slot."""

        immediate = ReservationWindow(
            vehicle_id=request.vehicle_id,
            movement_id=request.movement_id,
            entry_time=simulation_time,
            exit_time=(
                simulation_time + self.reservation_manager.config.traversal_seconds
            ),
            natural_entry_time=simulation_time,
            source="verified_native_gap_handoff",
            lane_id=request.lane_id,
        )
        active_windows = [
            window
            for window in self._active_reservation_windows(simulation_time)
            if window.vehicle_id != request.vehicle_id
        ]
        displaced = self._displace_conflicting_future_grants(
            request=request,
            reservation=immediate,
            active_windows=active_windows,
            simulation_time=simulation_time,
        )
        if displaced is None:
            return False
        self._apply_reservation_retime(
            grant,
            entry_time=simulation_time,
            exit_time=immediate.exit_time,
            lane_id=request.lane_id,
            simulation_time=simulation_time,
            valid_until=(
                immediate.exit_time
                + self.reservation_manager.config.validity_grace_seconds
            ),
        )
        self.safe_gap_override_vehicle_ids.add(state.vehicle_id)
        self.safe_gap_diagnostics_by_vehicle[state.vehicle_id] = {
            "status": "verified_native_gap_handoff",
            "rejection_reasons": (),
            "displaced_vehicle_ids": displaced,
        }
        return True

    def _sumo_native_leader_blocked(self, state: VehicleState) -> bool:
        leader_id, leader_gap = self._longitudinal_leader_info(state)
        return bool(
            leader_id
            and leader_gap is not None
            and float(leader_gap)
            <= float(self.rule_config["safety"]["minimum_leader_gap"])
        )

    def _longitudinal_leader_info(
        self, state: VehicleState
    ) -> tuple[str | None, float | None]:
        """Exclude SUMO junction foes reported through ``getLeader``.

        On an internal junction link SUMO may expose a conflicting stream as the
        apparent leader. Only a vehicle on the same movement or physical lane is
        a longitudinal queue leader for reservation release and car following.
        Missing state remains conservative because the leader may be just beyond
        the roadside perception boundary.
        """

        leader_id, leader_gap = self.leader_info_by_vehicle.get(
            state.vehicle_id, (None, None)
        )
        if not leader_id:
            return None, None
        leader = self.state_by_vehicle.get(leader_id)
        if leader is None:
            return leader_id, leader_gap
        same_movement = bool(
            state.movement_id
            and leader.movement_id
            and state.movement_id == leader.movement_id
        )
        same_lane = bool(
            state.edge_id == leader.edge_id and state.lane_id == leader.lane_id
        )
        if same_movement or same_lane:
            return leader_id, leader_gap
        return None, None

    def _update_sumo_native_safe_open_duration(
        self,
        *,
        state: VehicleState,
        grant: Grant | None,
        simulation_time: float,
        slot_open: bool,
        safety: SafetyDecision,
        immediate_entry_safety: SafetyDecision,
        immediate_entry_context: SafetyContext,
    ) -> float:
        eligible = bool(
            grant is not None
            and grant.valid_at(simulation_time)
            and slot_open
            and not state.inside_target_junction
            and state.speed
            <= float(
                self.rule_config.get("integration", {}).get(
                    "sumo_native_safe_handoff_speed_threshold", 0.1
                )
            )
            and safety.allowed
            and immediate_entry_safety.allowed
            and self._robust_icv_gap_margin_satisfied(immediate_entry_context)
            and immediate_entry_context.exact_junction_foes_available
            and immediate_entry_context.native_priority_open is True
            and self._longitudinal_leader_info(state)[0] is None
        )
        if not eligible:
            self.sumo_native_safe_open_since.pop(state.vehicle_id, None)
            return 0.0
        opened_at = self.sumo_native_safe_open_since.setdefault(
            state.vehicle_id, simulation_time
        )
        return max(0.0, simulation_time - opened_at)

    def _sumo_native_safe_handoff_ready(
        self,
        *,
        state: VehicleState,
        grant: Grant | None,
        simulation_time: float,
        slot_open: bool,
        safe_open_duration: float,
    ) -> bool:
        threshold = float(
            self.rule_config.get("integration", {}).get(
                "sumo_native_safe_open_handoff_seconds", 0.6
            )
        )
        return bool(
            threshold > 0.0
            and safe_open_duration + 1.0e-9 >= threshold
            and grant is not None
            and grant.valid_at(simulation_time)
            and slot_open
            and not state.inside_target_junction
        )

    def _reservation_request_has_close_leader(self, request: ICVRequest) -> bool:
        state = self.state_by_vehicle.get(request.vehicle_id)
        return bool(state is not None and self._sumo_native_leader_blocked(state))

    def _reservation_startup_latch_allowed(self, state: VehicleState) -> bool:
        """Latch entry only at the stop line with no blocking queue leader."""

        maximum_distance = float(
            self.rule_config.get("coordination", {}).get(
                "reservation_entry_latch_distance_m",
                self.rule_config.get("coordination", {}).get(
                    "safe_gap_advance_distance_m", 3.0
                ),
            )
        )
        if maximum_distance < 0.0:
            raise ValueError("reservation_entry_latch_distance_m must be non-negative")
        return bool(
            _distance_to_stop_line(state, self.rule_config) <= maximum_distance + 1.0e-9
            and not self._sumo_native_leader_blocked(state)
        )

    def _reservation_approach_tracking_allowed(
        self,
        *,
        state: VehicleState,
        grant: Grant | None,
        simulation_time: float,
        safety: SafetyDecision,
        slot_open: bool,
        context: SafetyContext | None = None,
    ) -> bool:
        """Allow scheduled approach motion without granting crossing authority."""

        distance_to_line = _distance_to_stop_line(state, self.rule_config)
        minimum_stop_margin = float(
            self.rule_config.get("coordination", {}).get(
                "reservation_tracking_minimum_stop_margin_m", 0.5
            )
        )
        if minimum_stop_margin < 0.0:
            raise ValueError(
                "reservation_tracking_minimum_stop_margin_m must be non-negative"
            )
        conflict_hold_distance = float(
            self.rule_config.get("coordination", {}).get(
                "reservation_tracking_conflict_hold_distance_m", 3.0
            )
        )
        if conflict_hold_distance < 0.0:
            raise ValueError(
                "reservation_tracking_conflict_hold_distance_m must be non-negative"
            )
        if (
            self.coordination_mode
            not in {"spatiotemporal_reservation", "hybrid_reservation"}
            or grant is None
            or grant.phase_id != "reservation_timeline"
            or not grant.valid_at(simulation_time)
            or state.inside_target_junction
            or distance_to_line <= minimum_stop_margin
        ):
            return False
        transient_conflict_checks = {
            "conflict_zone_occupied",
            "hdv_rule_conflict",
            "physical_hdv_conflict",
            "hdv_precedence",
            "physical_icv_conflict",
            "ttc",
            "pet",
        }
        if slot_open:
            return False
        # A future slot is not crossing authority.  Keep enough distance to
        # execute a comfortable stop on every control tick, even while the
        # current conflict snapshot is clear.  Otherwise a newly observed HDV
        # can turn the next WAIT command into an impossible late brake.
        if not _comfortable_stop_before_line_possible(
            state,
            self.rule_config,
            comfortable_deceleration=self.wait_controller.comfortable_deceleration,
        ):
            return False
        if safety.allowed:
            return True
        if distance_to_line <= conflict_hold_distance + 1.0e-9:
            return False
        if (
            not safety.failed_checks
            or not set(safety.failed_checks) <= transient_conflict_checks
        ):
            return False
        # A future reservation controls arrival time, not current entry.
        # Transient conflicts may therefore be approached while the rolling
        # immediate-entry gate remains authoritative and a stop stays feasible.
        return True

    def _reservation_slot_open(
        self, grant: Grant | None, simulation_time: float
    ) -> bool:
        return bool(
            grant is not None
            and grant.phase_id == "reservation_timeline"
            and grant.reserved_entry_time is not None
            and (
                grant.vehicle_id in self.safe_gap_override_vehicle_ids
                or simulation_time + 1.0e-9 >= float(grant.reserved_entry_time)
            )
        )

    def _reservation_slot_command_open(
        self,
        grant: Grant | None,
        state: VehicleState,
        simulation_time: float,
    ) -> bool:
        """Open a command one tick early only when it cannot cross early."""

        if self._reservation_slot_open(grant, simulation_time):
            return True
        if (
            grant is None
            or grant.phase_id != "reservation_timeline"
            or grant.reserved_entry_time is None
            or not grant.valid_at(simulation_time)
        ):
            return False
        control_interval = self.timing.vehicle_decision_interval
        entry_time = float(grant.reserved_entry_time)
        if entry_time > simulation_time + control_interval + 1.0e-9:
            return False
        earliest_crossing_time = simulation_time + _accelerating_travel_time(
            _distance_to_stop_line(state, self.rule_config),
            speed=float(state.speed),
            acceleration=float(self.rule_config["safety"]["maximum_acceleration"]),
            speed_limit=13.89,
        )
        return bool(earliest_crossing_time + 1.0e-9 >= entry_time)

    def _reservation_entry_gap_is_verified(
        self,
        *,
        request: ICVRequest,
        grant: Grant | None,
        slot_open: bool,
        context: SafetyContext,
        safety: SafetyDecision,
        simulation_time: float,
    ) -> bool:
        """Authorize a scheduled crossing only from current exact conflict evidence."""

        if (
            grant is None
            or grant.phase_id != "reservation_timeline"
            or not grant.valid_at(simulation_time)
            or not slot_open
            or not context.exact_junction_foes_available
            or not safety.allowed
            or not request.downstream_available
            or not context.downstream_available
            or not self._robust_icv_gap_margin_satisfied(context)
        ):
            return False
        return self._native_hdv_priority_allows_controlled_entry(context)

    def _verified_controlled_gap_safety_decision(
        self,
        *,
        request: ICVRequest,
        context: SafetyContext,
        safety: SafetyDecision,
    ) -> SafetyDecision:
        """Return the safety evidence consumed by the vehicle control gate."""

        del request, context
        return safety

    def _requests_without_active_grant_conflict(
        self,
        requests: list[ICVRequest],
        simulation_time: float,
    ) -> tuple[list[ICVRequest], int]:
        active_grants = [
            grant
            for grant in self.grant_manager.grants.values()
            if grant.valid_at(simulation_time)
        ]
        grantable: list[ICVRequest] = []
        blocked_count = 0
        for request in requests:
            blocked = any(
                grant.vehicle_id != request.vehicle_id
                and _movement_conflicts(
                    self.conflict_matrix,
                    request.movement_id,
                    grant.movement_id,
                )
                for grant in active_grants
            )
            if blocked:
                blocked_count += 1
            else:
                grantable.append(request)
        return grantable, blocked_count


def _reservation_plan_rows(
    candidate: ReservationPlanCandidate,
) -> list[dict[str, Any]]:
    return [
        {
            "vehicle_id": item.vehicle_id,
            "movement_id": item.movement_id,
            "lane_id": item.lane_id,
            "entry_time": item.entry_time,
            "exit_time": item.exit_time,
            "natural_entry_time": item.natural_entry_time,
        }
        for item in candidate.plan.reservations
    ]


def _kinematic_state(state: VehicleState) -> KinematicState:
    direction = {
        "E": (-1.0, 0.0),
        "W": (1.0, 0.0),
        "N": (0.0, -1.0),
        "S": (0.0, 1.0),
    }.get(state.approach, (0.0, 0.0))
    return KinematicState(
        x=float(state.x),
        y=float(state.y),
        velocity_x=float(state.speed) * direction[0],
        velocity_y=float(state.speed) * direction[1],
    )


def _predicted_conflict_occupancy(
    state: VehicleState,
    rule_config: dict[str, Any],
    *,
    revalidation_horizon_seconds: float = 0.0,
) -> ConflictOccupancy:
    distance = _distance_to_stop_line(state, rule_config)
    coordination = rule_config.get("coordination", {})
    conflict_entry_distance = float(coordination.get("conflict_entry_distance_m", 0.0))
    conflict_exit_distance = float(
        coordination.get(
            "conflict_exit_distance_m",
            conflict_entry_distance + _conflict_occupancy_distance(rule_config),
        )
    )
    crossing_duration = float(
        coordination.get(
            "conflict_occupancy_seconds",
            coordination.get("traversal_seconds", 1.8),
        )
    )
    if state.inside_target_junction:
        return ConflictOccupancy(0.0, crossing_duration)
    if state.vehicle_type == "ICV":
        entry = _accelerating_travel_time(
            distance + conflict_entry_distance,
            speed=float(state.speed),
            acceleration=2.6,
            speed_limit=13.89,
        )
        exit_time = _accelerating_travel_time(
            distance + conflict_exit_distance,
            speed=float(state.speed),
            acceleration=2.6,
            speed_limit=13.89,
        )
        return ConflictOccupancy(entry, max(entry + 1.0, exit_time))
    integration = rule_config.get("integration", {})
    prediction_acceleration = float(integration.get("hdv_prediction_acceleration", 1.5))
    entry = _accelerating_travel_time(
        distance + conflict_entry_distance,
        speed=float(state.speed),
        acceleration=prediction_acceleration,
        speed_limit=13.89,
    )
    exit_time = _accelerating_travel_time(
        distance + conflict_exit_distance,
        speed=float(state.speed),
        acceleration=prediction_acceleration,
        speed_limit=13.89,
    )
    robust_exit_time = _hdv_revalidation_envelope_travel_time(
        distance + conflict_exit_distance,
        speed=float(state.speed),
        prediction_acceleration=prediction_acceleration,
        speed_limit=13.89,
        revalidation_horizon_seconds=revalidation_horizon_seconds,
        rule_config=rule_config,
    )
    return ConflictOccupancy(
        entry,
        max(entry + 1.0, exit_time, robust_exit_time),
    )


def _grant_or_predicted_occupancy(
    state: VehicleState,
    grant: Grant | None,
    simulation_time: float,
    rule_config: dict[str, Any],
) -> ConflictOccupancy:
    if (
        grant is not None
        and grant.reserved_entry_time is not None
        and grant.reserved_exit_time is not None
    ):
        coordination = rule_config.get("coordination", {})
        conflict_entry = float(grant.reserved_entry_time) + float(
            coordination.get("conflict_entry_offset_seconds", 0.0)
        )
        conflict_exit = conflict_entry + float(
            coordination.get(
                "conflict_occupancy_seconds",
                coordination.get("traversal_seconds", 1.8),
            )
        )
        if simulation_time <= conflict_exit:
            return ConflictOccupancy(
                max(0.0, conflict_entry - simulation_time),
                max(0.0, conflict_exit - simulation_time),
            )
    return _predicted_conflict_occupancy(state, rule_config)


def _conflict_occupancy_distance(rule_config: dict[str, Any]) -> float:
    return max(
        1.0,
        float(
            rule_config.get("coordination", {}).get(
                "conflict_occupancy_distance_m", 12.0
            )
        ),
    )


def _reservation_priority_key(
    grant: Grant,
) -> tuple[float, float, str]:
    original_entry = grant.original_reserved_entry_time
    if original_entry is None:
        original_entry = grant.reserved_entry_time
    return (
        float(original_entry if original_entry is not None else math.inf),
        float(grant.issued_time),
        grant.vehicle_id,
    )


def _window_from_grant(grant: Grant) -> ReservationWindow:
    if grant.reserved_entry_time is None or grant.reserved_exit_time is None:
        raise ValueError("grant has no reservation window")
    return ReservationWindow(
        vehicle_id=grant.vehicle_id,
        movement_id=grant.movement_id,
        entry_time=float(grant.reserved_entry_time),
        exit_time=float(grant.reserved_exit_time),
        natural_entry_time=float(grant.reserved_entry_time),
        source="active_icv_grant",
        lane_id=grant.reserved_lane_id or "",
        predicted_entry_speed_mps=grant.predicted_entry_speed_mps,
        predicted_entry_delay_seconds=grant.predicted_entry_delay_seconds,
        conflict_profile_speed_cap_mps=grant.conflict_profile_speed_cap_mps,
        conflict_profile_control_distance_m=(grant.conflict_profile_control_distance_m),
        conflict_profile_predecessor_ids=(grant.conflict_profile_predecessor_ids),
        conflict_profile_minimum_pet_seconds=(
            grant.conflict_profile_minimum_pet_seconds
        ),
    )


def _reservation_window_dict(window: ReservationWindow) -> dict[str, Any]:
    return {
        "vehicle_id": window.vehicle_id,
        "movement_id": window.movement_id,
        "lane_id": window.lane_id,
        "entry_time": window.entry_time,
        "exit_time": window.exit_time,
        "natural_entry_time": window.natural_entry_time,
        "source": window.source,
        "occupancy_is_conflict_interval": window.occupancy_is_conflict_interval,
        "nonblocking_vehicle_ids": sorted(window.nonblocking_vehicle_ids),
        "blocks_until_vehicle_clears": window.blocks_until_vehicle_clears,
    }


def _accelerating_travel_time(
    distance: float,
    *,
    speed: float,
    acceleration: float,
    speed_limit: float | None = None,
) -> float:
    distance = max(0.0, float(distance))
    speed = max(0.0, float(speed))
    acceleration = max(1e-6, float(acceleration))
    if distance <= 1.0e-9:
        return 0.0
    if speed_limit is not None:
        speed_limit = max(1.0e-6, float(speed_limit))
        if speed >= speed_limit - 1.0e-9:
            return distance / max(speed, 1.0e-6)
        acceleration_time = (speed_limit - speed) / acceleration
        acceleration_distance = (
            speed * acceleration_time
            + 0.5 * acceleration * acceleration_time * acceleration_time
        )
        if distance > acceleration_distance:
            return acceleration_time + (distance - acceleration_distance) / speed_limit
    return max(
        0.0,
        (math.sqrt(speed * speed + 2.0 * acceleration * distance) - speed)
        / acceleration,
    )


def _reservation_tracking_target_speed(
    *,
    distance: float,
    current_speed: float,
    remaining_time: float,
    control_interval: float,
    maximum_acceleration: float,
    maximum_deceleration: float,
    speed_limit: float,
    minimum_terminal_speed: float = 0.0,
    target_terminal_speed: float | None = None,
) -> float:
    """Track an entry time without unnecessarily planning a stop at the line."""

    distance = max(0.0, float(distance))
    current_speed = max(0.0, float(current_speed))
    remaining_time = max(float(control_interval), float(remaining_time))
    required_acceleration = (
        2.0
        * (distance - current_speed * remaining_time)
        / (remaining_time * remaining_time)
    )
    minimum_terminal_speed = min(
        float(speed_limit), max(0.0, float(minimum_terminal_speed))
    )
    constant_acceleration_terminal_speed = (
        current_speed + required_acceleration * remaining_time
    )
    # The cubic time-scaling initial acceleration satisfies both the remaining
    # distance and a terminal speed. The unconstrained terminal speed preserves
    # ordinary constant-speed arrivals; the floor only raises trajectories that
    # would otherwise stop. Applying this continuously avoids formula-switch
    # oscillation in the receding-horizon controller.
    if target_terminal_speed is None:
        feasible_terminal_speed = min(
            2.0 * distance / remaining_time,
            max(minimum_terminal_speed, constant_acceleration_terminal_speed),
        )
    else:
        if not math.isfinite(target_terminal_speed) or target_terminal_speed < 0.0:
            raise ValueError("target_terminal_speed must be finite and non-negative")
        feasible_terminal_speed = min(
            2.0 * distance / remaining_time,
            max(0.0, float(target_terminal_speed)),
        )
    feasible_terminal_speed = min(float(speed_limit), max(0.0, feasible_terminal_speed))
    required_acceleration = (
        6.0 * distance / (remaining_time * remaining_time)
        - (4.0 * current_speed + 2.0 * feasible_terminal_speed) / remaining_time
    )
    bounded_acceleration = min(
        float(maximum_acceleration),
        max(float(maximum_deceleration), required_acceleration),
    )
    return min(
        float(speed_limit),
        max(
            0.0,
            current_speed + bounded_acceleration * float(control_interval),
        ),
    )


def _load_timing(rule_config: dict[str, Any]) -> RuleTiming:
    timing = rule_config["timing"]
    loaded = RuleTiming(
        simulation_step=float(timing["simulation_step"]),
        vehicle_decision_interval=float(timing["vehicle_decision_interval"]),
        roadside_decision_interval=float(timing["roadside_decision_interval"]),
        minimum_phase_hold=float(timing["minimum_phase_hold"]),
        clearance_duration=float(timing["clearance_duration"]),
        grant_validity_duration=float(timing["grant_validity_duration"]),
    )
    loaded.validate()
    return loaded


def _selection_weights(rule_config: dict[str, Any]) -> dict[str, float]:
    scoring = rule_config["phase_scoring_weights"]
    return {
        "service_count": float(scoring["served_vehicle_count"]),
        "total_wait": float(scoring["total_waiting_time"]),
        "longest_wait": float(scoring["maximum_direction_wait"]),
        "hdv_interference_penalty": float(scoring["hdv_disturbance"]),
        "phase_switch_penalty": float(scoring["phase_switch_cost"]),
        "downstream_block_penalty": float(scoring["downstream_space"]),
    }


def _integration_distance(
    rule_config: dict[str, Any], key: str, default: float
) -> float:
    integration = rule_config.get("integration", {})
    if not isinstance(integration, dict):
        return default
    return float(integration.get(key, default))


def _junction_foe_query_distance(
    rule_config: dict[str, Any], stopline_preview_distance: float
) -> float:
    """Convert a stop-line preview radius to SUMO's junction-path distance."""

    conflict_path_distance = float(
        rule_config.get("coordination", {}).get("conflict_entry_distance_m", 0.0)
    )
    return max(0.0, float(stopline_preview_distance)) + max(0.0, conflict_path_distance)


def _hard_hdv_safety_preview_distance(
    state: VehicleState, rule_config: dict[str, Any]
) -> float:
    """Return the hard HDV preview without expanding the learned state zone."""

    base_distance = _integration_distance(
        rule_config, "hdv_priority_detection_distance", 50.0
    )
    integration = rule_config.get("integration", {})
    extended_distance = float(
        integration.get("hdv_hard_safety_preview_distance_m", base_distance)
    )
    stopline_distance = float(
        integration.get("hdv_hard_safety_preview_stopline_distance_m", 3.0)
    )
    speed_threshold = float(
        integration.get("hdv_hard_safety_preview_speed_threshold_mps", 2.0)
    )
    slow_left_startup = bool(
        state.vehicle_type == "ICV"
        and state.turn == "L"
        and not state.inside_target_junction
        and _distance_to_stop_line(state, rule_config) <= stopline_distance + 1.0e-9
        and float(state.speed) <= speed_threshold + 1.0e-9
    )
    return max(base_distance, extended_distance) if slow_left_startup else base_distance


def _movement_conflicts(
    conflict_matrix: dict[str, Any], movement_a: str, movement_b: str
) -> bool:
    if movement_a == movement_b:
        return False
    return bool(conflict_matrix["matrix"][movement_a][movement_b].get("conflict"))


def _project_point_onto_polyline_distance(
    shape: tuple[tuple[float, float], ...],
    point: tuple[float, float],
) -> float:
    """Return arc-length position of the nearest projection on a lane shape."""
    best_distance_squared = math.inf
    best_progress = 0.0
    traversed = 0.0
    px, py = point
    for (x1, y1), (x2, y2) in zip(shape, shape[1:], strict=False):
        dx = x2 - x1
        dy = y2 - y1
        segment_length_squared = dx * dx + dy * dy
        segment_length = math.sqrt(segment_length_squared)
        if segment_length_squared <= 1.0e-12:
            continue
        projection = max(
            0.0,
            min(1.0, ((px - x1) * dx + (py - y1) * dy) / segment_length_squared),
        )
        projected_x = x1 + projection * dx
        projected_y = y1 + projection * dy
        distance_squared = (px - projected_x) ** 2 + (py - projected_y) ** 2
        if distance_squared < best_distance_squared:
            best_distance_squared = distance_squared
            best_progress = traversed + projection * segment_length
        traversed += segment_length
    if not math.isfinite(best_distance_squared):
        raise ValueError("Cannot project onto an empty lane shape")
    return best_progress


def _candidate_rejection_summary(
    candidates: list[Any], *, active_request_count: int, clearance_active: bool
) -> dict[str, int]:
    summary = {
        "internal_movement_conflict": 0,
        "occupied_conflict_zone": 0,
        "predicted_hdv_conflict": 0,
        "downstream_blocked": 0,
        "minimum_phase_hold": 0,
        "clearance_active": 0,
        "TTC_failed": 0,
        "PET_failed": 0,
        "no_active_request": 0,
        "grant_constraint": 0,
    }
    if active_request_count == 0:
        summary["no_active_request"] += 1
    if clearance_active:
        summary["clearance_active"] += 1
    for candidate in candidates:
        if candidate.feasible:
            continue
        for reason in _normalized_rejection_reasons(
            candidate.rejection_reasons.values()
        ):
            summary[reason] = summary.get(reason, 0) + 1
    return summary


def _normalized_rejection_reasons(reasons: Any) -> list[str]:
    normalized: list[str] = []
    for reason in reasons:
        mapped = {
            "occupied_conflict_zone": "occupied_conflict_zone",
            "hdv_immediate_conflict": "predicted_hdv_conflict",
            "downstream_blocked": "downstream_blocked",
            "minimum_hold_time": "minimum_phase_hold",
            "clearance_required": "clearance_active",
            "grant_constraint": "grant_constraint",
            "TTC_failed": "TTC_failed",
            "PET_failed": "PET_failed",
        }.get(str(reason))
        if mapped is not None and mapped not in normalized:
            normalized.append(mapped)
    return normalized


def _on_target_incoming_edge(state: VehicleState, movement_map: dict[str, Any]) -> bool:
    incoming_edges = {
        movement["incoming_edge"] for movement in movement_map["movements"]
    }
    return state.edge_id in incoming_edges


def _on_target_approach_route(
    state: VehicleState, movement_map: dict[str, Any]
) -> bool:
    """Return whether an observed vehicle is still approaching the target junction."""

    measured_distance = getattr(state, "distance_to_stop_line", None)
    if (
        measured_distance is None
        or state.inside_target_junction
        or _is_outgoing_or_past_target(state, movement_map)
    ):
        return False
    try:
        distance = float(measured_distance)
    except (TypeError, ValueError):
        return False
    if not math.isfinite(distance) or distance < 0.0:
        return False
    return any(
        movement["movement"] == state.movement_id
        for movement in movement_map["movements"]
    )


def _target_stop_line(
    state: VehicleState, movement_map: dict[str, Any]
) -> tuple[str, str]:
    movement = next(
        item
        for item in movement_map["movements"]
        if item["movement"] == state.movement_id
    )
    allowed_lanes = [
        str(connection["from_lane"])
        for connection in movement.get("connection_lanes", ())
        if connection.get("from_lane")
    ]
    if not allowed_lanes:
        raise ValueError(f"Movement {state.movement_id} has no target stop lane")
    current_lane_id = str(state.lane_id)
    internal_origins = {
        str(connection["from_lane"])
        for connection in movement.get("connection_lanes", ())
        if connection.get("from_lane")
        and current_lane_id
        in {str(value) for value in connection.get("internal_lanes", ())}
    }
    if len(internal_origins) == 1:
        # Internal lane indices are local to the junction and do not reliably
        # equal incoming-lane indices. The connection path is authoritative.
        return str(movement["incoming_edge"]), internal_origins.pop()
    try:
        current_index = int(current_lane_id.rsplit("_", 1)[1])
    except (IndexError, ValueError):
        current_index = 0
    stop_lane = min(
        allowed_lanes,
        key=lambda lane_id: abs(int(lane_id.rsplit("_", 1)[1]) - current_index),
    )
    return str(movement["incoming_edge"]), stop_lane


def _movement_internal_path(
    movement: dict[str, Any],
    *,
    current_lane_id: str,
    point_lane_id: str,
) -> tuple[str, ...] | None:
    """Return one ordered connection path without joining parallel alternatives."""

    matches: list[tuple[str, ...]] = []
    for connection in movement.get("connection_lanes", ()):
        path = tuple(str(value) for value in connection.get("internal_lanes", ()))
        if current_lane_id in path and point_lane_id in path and path not in matches:
            matches.append(path)
    return matches[0] if len(matches) == 1 else None


def _is_outgoing_or_past_target(
    state: VehicleState, movement_map: dict[str, Any]
) -> bool:
    outgoing_edges = {
        movement["outgoing_edge"] for movement in movement_map["movements"]
    }
    return state.edge_id in outgoing_edges


def _distance_to_stop_line(state: VehicleState, rule_config: dict[str, Any]) -> float:
    measured = getattr(state, "distance_to_stop_line", None)
    if measured is not None:
        return max(0.0, float(measured))
    control_zone = float(rule_config["request"]["control_zone_distance"])
    if state.inside_target_junction:
        return 0.0
    return max(0.0, control_zone - state.lane_position)


def _movement_target_exit_lanes(movement: dict[str, Any]) -> frozenset[str]:
    """Return only lanes reachable through this movement's junction connections."""
    connection_lanes = movement.get("connection_lanes", ())
    connected = frozenset(
        str(item.get("to_lane", ""))
        for item in connection_lanes
        if isinstance(item, dict) and item.get("to_lane")
    )
    if connected:
        return connected
    return frozenset(str(lane) for lane in movement.get("outgoing_lanes", ()) if lane)


def _crossing_commitment_required(
    state: VehicleState, rule_config: dict[str, Any]
) -> bool:
    """Return whether a moving, authorized ICV must retain crossing authority."""

    if state.inside_target_junction:
        return True
    speed = max(0.0, float(state.speed))
    if speed <= 0.1:
        return False
    maximum_deceleration = abs(float(rule_config["safety"]["maximum_deceleration"]))
    if maximum_deceleration <= 0.0:
        raise ValueError("maximum_deceleration must be negative and non-zero")
    reaction_distance = speed * float(
        rule_config["timing"]["vehicle_decision_interval"]
    )
    braking_distance = speed * speed / (2.0 * maximum_deceleration)
    required_distance = reaction_distance + braking_distance
    return _distance_to_stop_line(state, rule_config) <= required_distance


def _unavoidable_icv_conflict_vehicle_ids(
    conflicting_vehicle_ids: tuple[str, ...] | list[str],
    *,
    state_by_vehicle: dict[str, VehicleState],
    crossing_commitment_vehicle_ids: set[str],
    execution_right_vehicle_ids: set[str],
    crossing_authorized_vehicle_ids: set[str],
    rule_config: dict[str, Any],
) -> tuple[str, ...]:
    """Return conflicting ICVs that cannot safely surrender the current gap."""

    unavoidable: list[str] = []
    for vehicle_id in conflicting_vehicle_ids:
        state = state_by_vehicle.get(vehicle_id)
        if state is None or state.vehicle_type != "ICV":
            continue
        if (
            state.inside_target_junction
            or vehicle_id in crossing_commitment_vehicle_ids
            or vehicle_id in execution_right_vehicle_ids
            or vehicle_id in crossing_authorized_vehicle_ids
            or _crossing_commitment_required(state, rule_config)
        ):
            unavoidable.append(vehicle_id)
    return tuple(sorted(set(unavoidable)))


def _icv_requires_physical_conflict_protection(
    state: VehicleState,
    *,
    execution_right_vehicle_ids: set[str],
    crossing_commitment_vehicle_ids: set[str],
    crossing_authorized_vehicle_ids: set[str],
) -> bool:
    """Return whether an ICV is physically entering, not merely reserved."""

    return bool(
        state.inside_target_junction
        or state.vehicle_id in execution_right_vehicle_ids
        or state.vehicle_id in crossing_commitment_vehicle_ids
        or state.vehicle_id in crossing_authorized_vehicle_ids
    )


def _physical_hdv_conflict_vehicle_ids(
    conflicting_vehicle_ids: tuple[str, ...] | list[str],
    *,
    state_by_vehicle: dict[str, VehicleState],
    rule_config: dict[str, Any],
) -> tuple[str, ...]:
    """Return HDV conflicts that remain hard due to current vehicle dynamics."""

    physical: list[str] = []
    for vehicle_id in conflicting_vehicle_ids:
        state = state_by_vehicle.get(vehicle_id)
        if state is None or state.vehicle_type != "HDV":
            continue
        if state.inside_target_junction or _hdv_requires_immediate_physical_protection(
            state, rule_config
        ):
            physical.append(vehicle_id)
    return tuple(sorted(set(physical)))


def _comfortable_stop_before_line_possible(
    state: VehicleState,
    rule_config: dict[str, Any],
    *,
    comfortable_deceleration: float,
) -> bool:
    if comfortable_deceleration <= 0.0:
        raise ValueError("comfortable_deceleration must be positive")
    speed = max(0.0, float(state.speed))
    distance_to_line = max(0.0, _distance_to_stop_line(state, rule_config))
    stop_line_buffer = float(rule_config["safety"]["stop_line_buffer"])
    # Preserve the preferred buffer while it is available. Once a vehicle is
    # already inside that buffer, its true remaining distance is still usable
    # for a recoverable stop before the line.
    available_distance = (
        distance_to_line - stop_line_buffer
        if distance_to_line > stop_line_buffer
        else distance_to_line
    )
    reaction_distance = speed * float(
        rule_config["timing"]["vehicle_decision_interval"]
    )
    braking_distance = speed * speed / (2.0 * comfortable_deceleration)
    return reaction_distance + braking_distance <= available_distance + 1.0e-9


def _native_approach_preserves_next_tick_stop_envelope(
    state: VehicleState,
    rule_config: dict[str, Any],
    *,
    comfortable_deceleration: float,
    maximum_acceleration: float,
) -> bool:
    """Prove that one native-control tick cannot consume the last safe stop.

    SUMO is free to accelerate during a native handoff. The guard therefore
    propagates the worst admissible acceleration for one decision interval and
    checks that a comfortable stop, including the next reaction interval, is
    still feasible from that future state.
    """

    if comfortable_deceleration <= 0.0 or maximum_acceleration < 0.0:
        raise ValueError("Native-approach acceleration bounds are invalid")
    interval = float(rule_config["timing"]["vehicle_decision_interval"])
    if interval <= 0.0:
        raise ValueError("vehicle_decision_interval must be positive")
    speed = max(0.0, float(state.speed))
    distance_to_line = max(0.0, _distance_to_stop_line(state, rule_config))
    next_speed = speed + maximum_acceleration * interval
    next_distance = max(
        0.0,
        distance_to_line - 0.5 * (speed + next_speed) * interval,
    )
    stop_line_buffer = float(rule_config["safety"]["stop_line_buffer"])
    available_distance = (
        next_distance - stop_line_buffer
        if next_distance > stop_line_buffer
        else next_distance
    )
    reaction_distance = next_speed * interval
    braking_distance = next_speed * next_speed / (2.0 * comfortable_deceleration)
    return reaction_distance + braking_distance <= available_distance + 1.0e-9


def _inside_control_zone(
    state: VehicleState, movement_map: dict[str, Any], rule_config: dict[str, Any]
) -> bool:
    if state.inside_target_junction:
        return True
    measured = getattr(state, "distance_to_stop_line", None)
    if measured is not None:
        return (
            0.0
            <= float(measured)
            <= float(rule_config["request"]["control_zone_distance"])
        )
    return _on_target_incoming_edge(state, movement_map)


def _arrival_sequence(state: VehicleState, simulation_time: float) -> int:
    return int(max(0.0, simulation_time - state.waiting_time) * 1000) + sum(
        ord(char) for char in state.vehicle_id
    )


def _sumo_native_priority_open(libsumo: Any | None, vehicle_id: str) -> bool | None:
    if libsumo is None:
        return None
    try:
        links = libsumo.vehicle.getNextLinks(vehicle_id)
    except Exception:
        return None
    if not links:
        return None
    link = links[0]
    for name in ("isOpen", "opened"):
        if hasattr(link, name):
            return bool(getattr(link, name))
    if isinstance(link, dict):
        for name in ("isOpen", "opened", "open"):
            if name in link:
                return bool(link[name])
    try:
        return bool(link[3])
    except (IndexError, TypeError):
        return None


def _hdv_requires_immediate_physical_protection(
    state: VehicleState, rule_config: dict[str, Any]
) -> bool:
    integration = rule_config.get("integration", {})
    reaction_seconds = float(integration.get("hdv_reaction_time_seconds", 1.0))
    comfortable_deceleration = max(
        0.1, float(integration.get("hdv_comfortable_deceleration", 4.2))
    )
    buffer = float(integration.get("hdv_physical_yield_buffer_m", 2.0))
    speed = max(0.0, float(state.speed))
    if speed <= 0.1:
        return False
    required_distance = (
        reaction_seconds * speed
        + speed * speed / (2.0 * comfortable_deceleration)
        + buffer
    )
    immediate_distance = _integration_distance(
        rule_config, "hdv_immediate_conflict_distance", 12.0
    )
    return _distance_to_stop_line(state, rule_config) <= max(
        immediate_distance, required_distance
    )


def _sumo_priority_foe_ids(
    libsumo: Any | None,
    vehicle_id: str,
    detection_distance: float,
) -> frozenset[str] | None:
    foes = _sumo_junction_foe_records(libsumo, vehicle_id, detection_distance)
    if foes is None:
        return None
    # SUMO field 7 is egoResponse: ego must react/yield to this foe.
    return frozenset(foe_id for foe_id, foe in foes.items() if bool(foe[7]))


def _sumo_junction_foe_records(
    libsumo: Any | None,
    vehicle_id: str,
    detection_distance: float,
) -> dict[str, tuple[Any, ...]] | None:
    if libsumo is None:
        return None
    try:
        foes = libsumo.vehicle.getJunctionFoes(vehicle_id, float(detection_distance))
    except Exception:
        return None
    return {str(foe[0]): tuple(foe) for foe in foes if len(foe) >= 9 and str(foe[0])}


def _junction_foe_conflict_occupancy(
    foe: tuple[Any, ...],
    state: VehicleState,
    rule_config: dict[str, Any],
    *,
    ego: bool = False,
    revalidation_horizon_seconds: float = 0.0,
) -> ConflictOccupancy:
    """Predict occupancy at SUMO's exact conflict point for one foe pair."""

    entry_index, exit_index = (1, 3) if ego else (2, 4)
    entry_distance = max(0.0, float(foe[entry_index]))
    exit_distance = max(entry_distance, float(foe[exit_index]))
    integration = rule_config.get("integration", {})
    acceleration = (
        2.6
        if state.vehicle_type == "ICV"
        else float(integration.get("hdv_prediction_acceleration", 1.5))
    )
    entry_time = (
        0.0
        if entry_distance <= 1e-6
        else _accelerating_travel_time(
            entry_distance,
            speed=float(state.speed),
            acceleration=acceleration,
            speed_limit=13.89,
        )
    )
    exit_time = _accelerating_travel_time(
        exit_distance,
        speed=float(state.speed),
        acceleration=acceleration,
        speed_limit=13.89,
    )
    if state.vehicle_type == "HDV":
        exit_time = max(
            exit_time,
            _hdv_revalidation_envelope_travel_time(
                exit_distance,
                speed=float(state.speed),
                prediction_acceleration=acceleration,
                speed_limit=13.89,
                revalidation_horizon_seconds=revalidation_horizon_seconds,
                rule_config=rule_config,
            ),
        )
    minimum_occupancy = float(
        integration.get("minimum_conflict_occupancy_seconds", 1.0)
    )
    return ConflictOccupancy(
        entry_time,
        max(entry_time + minimum_occupancy, exit_time),
    )


def _hdv_revalidation_envelope_travel_time(
    distance: float,
    *,
    speed: float,
    prediction_acceleration: float,
    speed_limit: float,
    revalidation_horizon_seconds: float,
    rule_config: dict[str, Any],
) -> float:
    """Latest next-tick re-prediction under bounded HDV braking.

    The ordinary predictor is intentionally kept as the earliest boundary. For
    the fixed side of a two-phase ST transaction, this companion bound applies
    the configured maximum comfortable braking for one validation horizon and
    then resumes the same predictor. The resulting interval therefore contains
    both the current point prediction and every one-tick braking re-prediction.
    """

    horizon = float(revalidation_horizon_seconds)
    if not math.isfinite(horizon) or horizon < 0.0:
        raise ValueError("HDV revalidation horizon must be finite and non-negative.")
    nominal = _accelerating_travel_time(
        distance,
        speed=speed,
        acceleration=prediction_acceleration,
        speed_limit=speed_limit,
    )
    if horizon <= 0.0 or distance <= 1.0e-9:
        return nominal

    integration = rule_config.get("integration", {})
    deceleration = float(
        integration.get(
            "hdv_prediction_revalidation_deceleration_mps2",
            integration.get("hdv_comfortable_deceleration", 4.2),
        )
    )
    if not math.isfinite(deceleration) or deceleration <= 0.0:
        raise ValueError("HDV revalidation deceleration must be finite and positive.")

    distance = max(0.0, float(distance))
    speed = max(0.0, float(speed))
    braking_seconds = min(horizon, speed / deceleration)
    braking_distance = max(
        0.0,
        speed * braking_seconds
        - 0.5 * deceleration * braking_seconds * braking_seconds,
    )
    if distance <= braking_distance + 1.0e-9 and speed > 0.0:
        discriminant = max(0.0, speed * speed - 2.0 * deceleration * distance)
        return (speed - math.sqrt(discriminant)) / deceleration

    speed_after_braking = max(0.0, speed - deceleration * braking_seconds)
    remaining_distance = max(0.0, distance - braking_distance)
    return horizon + _accelerating_travel_time(
        remaining_distance,
        speed=speed_after_braking,
        acceleration=prediction_acceleration,
        speed_limit=speed_limit,
    )


def _exact_conflict_occupancy_is_plausible(
    occupancy: ConflictOccupancy,
    rule_config: dict[str, Any],
) -> bool:
    """Reject foe records that cannot describe the configured target junction."""

    entry_time = float(occupancy.entry_time)
    exit_time = float(occupancy.exit_time)
    duration = exit_time - entry_time
    coordination = rule_config.get("coordination", {})
    maximum_duration = float(coordination.get("traversal_seconds", 1.8))
    maximum_entry_time = float(coordination.get("planning_horizon_seconds", 8.0))
    return bool(
        math.isfinite(entry_time)
        and math.isfinite(exit_time)
        and entry_time >= 0.0
        and duration >= 0.0
        and duration <= maximum_duration + 1.0e-9
        and entry_time <= maximum_entry_time + 1.0e-9
    )


def _json(value: Any) -> str:
    import json

    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _from_json(value: str) -> Any:
    import json

    if not value:
        return []
    return json.loads(value)
