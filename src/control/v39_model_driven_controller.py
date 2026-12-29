from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import AbstractSet, Any, Callable, Mapping, Protocol, Sequence

import numpy as np

from src.agents.roadside.joint_observation import (
    JointObservationConfig,
    JointSceneEncoder,
)
from src.agents.roadside.v39_observation import (
    V39SceneEncoding,
    encode_v39_scene,
)
from src.agents.roadside.v39_replay import (
    V39DecisionEvents,
    V39ReplayConfig,
    V39ReplayRecorder,
)
from src.baselines.rule_controller import (
    RuleController,
    _inside_control_zone,
    _is_outgoing_or_past_target,
)
from src.control.control_mode import ControlMode
from src.control.efss_residual import (
    EFSSResult,
    ResidualCoordinationAction,
    ResidualVehicleIntent,
)
from src.control.jerk_limited_s_curve import (
    ArrivalProfile,
    build_jerk_continuous_arrival_profile,
    build_jerk_continuous_or_stop_restart_arrival_profile,
    fastest_feasible_jerk_limited_arrival_profile,
    minimum_jerk_limited_arrival_duration,
    slowest_feasible_jerk_limited_arrival_profile,
)
from src.control.joint_coordination import (
    JointCoordinationConfig,
    _is_reliable_native_hdv_conflict_profile_blocker,
)
from src.control.joint_coordination_controller import (
    _joint_config_from_rule_config,
    _joint_junction_center,
)
from src.control.smooth_trajectory import (
    QuinticLongitudinalPlanner,
    SmoothTrajectoryConfig,
)
from src.control.spatiotemporal_reservation import (
    ReservationWindow,
    SpatiotemporalReservationManager,
)
from src.control.transactional_st_graph import (
    PreparedResidualPassage,
    STGraphConflictProfileProposal,
    STGraphCommitResult,
    STGraphRejection,
    TransactionalSTGraph,
    TransactionalSTGraphConfig,
)
from src.control.v26_residual_runtime import (
    TrajectoryFeasibleActionAudit,
    V26ResidualCoordinationProjector,
)
from src.control.v39_contract import (
    V39ActionConfig,
    V39DecodedAction,
    V39FeasibleResidualCodec,
    retain_feasible_actor_slots,
)
from src.env.state_reader import VehicleState
from src.models.vlm_planner import VLMGuidance
from src.phase.icv_request import ICVRequest


_LIVE_TTC_SHIELD_FLOOR_SECONDS = 1.5


class V39PolicyBackend(Protocol):
    def select(
        self,
        encoding: V39SceneEncoding,
        *,
        active_slot_mask: np.ndarray,
        simulation_time: float,
    ) -> np.ndarray: ...

    def reset(self) -> None: ...

    def audit(self) -> Mapping[str, Any]: ...


class V39EFSSBaselinePolicyBackend:
    """Deterministic zero-residual policy for model-contribution ablations.

    This backend deliberately keeps the complete v39 control stack in place:
    EFSS feasibility, learned-authority request admission, transactional
    ST-Graph ordering, commitments, shields, and trajectory execution are all
    unchanged.  Only the learned residual is removed, which isolates whether
    the Dreamer policy adds value beyond the deterministic safety scheduler.
    """

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.select_count = 0
        self.active_vehicle_step_count = 0

    def select(
        self,
        encoding: V39SceneEncoding,
        *,
        active_slot_mask: np.ndarray,
        simulation_time: float,
    ) -> np.ndarray:
        now = float(simulation_time)
        if not math.isfinite(now) or now < 0.0:
            raise ValueError("v39 EFSS baseline time must be finite and non-negative.")
        active = np.asarray(active_slot_mask, np.float32).reshape(-1)
        if active.shape != (len(encoding.icv_slot_vehicle_ids),):
            raise ValueError("v39 EFSS baseline slot dimensions are inconsistent.")
        if not np.isfinite(active).all():
            raise ValueError("v39 EFSS baseline active mask contains NaN or Inf.")
        rows = np.zeros((active.size, 4), np.float32)
        # Serve every EFSS-feasible active request. Equal priorities leave
        # deterministic physical/service-age ordering to the ST-Graph.
        rows[:, 0] = np.where(active > 0.5, 1.0, 0.0)
        rows[:, 1] = np.where(active > 0.5, 0.5, 0.0)
        self.select_count += 1
        self.active_vehicle_step_count += int(np.count_nonzero(active > 0.5))
        return rows.reshape(-1)

    def audit(self) -> Mapping[str, Any]:
        return {
            "policy": "v39_deterministic_efss_zero_residual_ablation",
            "select_count": self.select_count,
            "active_vehicle_step_count": self.active_vehicle_step_count,
            "teacher_action_count": 0,
            "learned_residual_enabled": False,
        }


@dataclass(frozen=True)
class _NativeHDVPriorityRelations:
    """Exact SUMO right-of-way relations observed for controlled ICVs."""

    observed_icv_ids: frozenset[str] = frozenset()
    foe_pairs: frozenset[tuple[str, str]] = frozenset()
    hdv_yield_pairs: frozenset[tuple[str, str]] = frozenset()
    icv_yield_pairs: frozenset[tuple[str, str]] = frozenset()
    exact_hdv_yield_pairs: frozenset[tuple[str, str]] = frozenset()
    exact_icv_yield_pairs: frozenset[tuple[str, str]] = frozenset()
    static_fallback_hdv_yield_pairs: frozenset[tuple[str, str]] = frozenset()
    static_fallback_icv_yield_pairs: frozenset[tuple[str, str]] = frozenset()
    observed_hdv_link_ids: frozenset[str] = frozenset()
    explicitly_closed_hdv_ids: frozenset[str] = frozenset()
    observed_icv_link_ids: frozenset[str] = frozenset()
    explicitly_open_icv_ids: frozenset[str] = frozenset()
    explicitly_clear_icv_ids: frozenset[str] = frozenset()


_ROLLING_NATIVE_HDV_SOURCES = frozenset(
    {"sumo_native_hdv", "sumo_native_hdv_approach_prediction"}
)
_UNRELIABLE_INTERNAL_QUEUE_SOURCES = frozenset(
    {"sumo_native_hdv", "icv_inside_intersection"}
)
_NATIVE_NO_REGRET_ICV_SOURCE = "sumo_native_icv_no_regret_approach_prediction"
_V39_EXTERNAL_PROVISIONAL_INFEASIBILITY_REASONS = frozenset(
    {
        "downstream_blocked",
        "fixed_occupancy_blocks_until_clear",
        "outside_efss_horizon",
        "no_trajectory_feasible_slot_within_horizon",
        "no_joint_reservation_trajectory_slot_within_horizon",
    }
)


def _v39_cohort_replan_requests(
    all_requests: Sequence[ICVRequest],
    *,
    committed_vehicle_ids: AbstractSet[str],
    transaction_locked_vehicle_ids: AbstractSet[str],
    provisional_passages: Mapping[str, PreparedResidualPassage],
    native_no_regret_vehicle_ids: AbstractSet[str],
    deferred_new_vehicle_ids: AbstractSet[str],
    anchored_vehicle_ids: AbstractSet[str] = frozenset(),
    overlaps_provisional: Callable[[ICVRequest, PreparedResidualPassage], bool],
    transaction_locked_passages: (Mapping[str, PreparedResidualPassage] | None) = None,
    conflicts_provisional: (
        Callable[[ICVRequest, PreparedResidualPassage], bool] | None
    ) = None,
    forced_reopen_vehicle_ids: AbstractSet[str] = frozenset(),
    isolated_forced_reopen_vehicle_ids: AbstractSet[str] = frozenset(),
) -> tuple[tuple[ICVRequest, ...], frozenset[str]]:
    """Open reversible slots atomically when the controllable cohort changes.

    A provisional passage is only a prepared transaction, not a committed
    reservation.  It may stay fixed while the candidate cohort is unchanged,
    which prevents receding-horizon timing drift.  Once a new controllable ICV
    appears, every still-reversible passage must participate in the same Actor
    and ST-Graph solve so the policy can change their relative service order.
    """

    forced_reopen = frozenset(forced_reopen_vehicle_ids)
    isolated_forced_reopen = frozenset(isolated_forced_reopen_vehicle_ids)
    if not isolated_forced_reopen.issubset(forced_reopen):
        raise ValueError("Isolated forced-reopen ids must also be forced ids.")
    eligible_requests = tuple(
        request
        for request in all_requests
        if request.vehicle_id not in committed_vehicle_ids
        and request.vehicle_id not in native_no_regret_vehicle_ids
    )
    eligible_ids = {request.vehicle_id for request in eligible_requests}
    forced_requests = tuple(
        request for request in eligible_requests if request.vehicle_id in forced_reopen
    )
    expanding_forced_requests = tuple(
        request
        for request in forced_requests
        if request.vehicle_id not in isolated_forced_reopen
    )
    forced_locked_cohort_ids = frozenset(
        vehicle_id
        for vehicle_id, passage in (transaction_locked_passages or {}).items()
        if vehicle_id in eligible_ids
        and any(
            overlaps_provisional(request, passage)
            or (
                conflicts_provisional is not None
                and conflicts_provisional(request, passage)
            )
            for request in expanding_forced_requests
        )
    )
    candidates = tuple(
        request
        for request in eligible_requests
        if request.vehicle_id not in transaction_locked_vehicle_ids
        or request.vehicle_id in forced_reopen
        or request.vehicle_id in forced_locked_cohort_ids
    )
    candidate_ids = {request.vehicle_id for request in candidates}
    active_reversible = {
        vehicle_id: passage
        for vehicle_id, passage in provisional_passages.items()
        if vehicle_id in candidate_ids
    }
    active_reversible.update(
        {
            vehicle_id: passage
            for vehicle_id, passage in (transaction_locked_passages or {}).items()
            if vehicle_id in forced_locked_cohort_ids or vehicle_id in forced_reopen
        }
    )
    new_requests = tuple(
        request for request in candidates if request.vehicle_id not in active_reversible
    )
    # A released transaction still owns reservation continuity even when its
    # previous prepare attempt was deferred.  Excluding it from the trigger set
    # leaves a younger reversible successor fixed in the ST graph, so the older
    # ICV is deterministically rescheduled behind that successor on every tick.
    # Keep fresh one-shot deferral for genuinely new traffic, but reopen the
    # conflicting reversible cohort until an anchored request is atomically
    # reinstalled or handed off.
    triggering_new_requests = tuple(
        request
        for request in new_requests
        if request.vehicle_id not in deferred_new_vehicle_ids
        or request.vehicle_id in anchored_vehicle_ids
    )
    reopened_ids = frozenset(
        vehicle_id
        for vehicle_id, passage in active_reversible.items()
        if any(
            overlaps_provisional(request, passage)
            or (
                request.vehicle_id in anchored_vehicle_ids
                and conflicts_provisional is not None
                and conflicts_provisional(request, passage)
            )
            for request in triggering_new_requests
        )
    )
    forced_cohort_ids = frozenset(
        vehicle_id
        for vehicle_id, passage in active_reversible.items()
        if vehicle_id in forced_reopen
        or any(
            overlaps_provisional(request, passage)
            or (
                conflicts_provisional is not None
                and conflicts_provisional(request, passage)
            )
            for request in expanding_forced_requests
        )
    )
    reopened_ids = reopened_ids | forced_cohort_ids | (forced_reopen & candidate_ids)
    requested_ids = {
        *(request.vehicle_id for request in new_requests),
        *reopened_ids,
    }
    return (
        tuple(request for request in candidates if request.vehicle_id in requested_ids),
        reopened_ids,
    )


def _v39_wait_service_replan_request_ids(
    requests: Sequence[ICVRequest],
    *,
    service_order_protection_age_seconds: float,
    completed_vehicle_ids: AbstractSet[str],
) -> frozenset[str]:
    """Return newly service-protected stopped requests exactly once.

    A stopped request may need one atomic replan when its service debt first
    crosses the protection threshold, for example to remove an Actor delay or
    restore its relative service claim.  Reopening the successfully replaced
    passage on every subsequent control tick turns its absolute entry time
    into ``now + restart_duration`` and makes the target mechanically
    unreachable.  The caller records an id only after the replacement commits,
    so a failed transaction remains eligible to retry.
    """

    protection_age = float(service_order_protection_age_seconds)
    if not math.isfinite(protection_age) or protection_age <= 0.0:
        raise ValueError("v39 service-order protection age must be positive.")
    completed = frozenset(completed_vehicle_ids)
    return frozenset(
        request.vehicle_id
        for request in requests
        if request.vehicle_id not in completed
        and request.downstream_available
        and not request.inside_conflict_zone
        and request.waiting_time >= protection_age - 1.0e-9
        and request.speed <= 0.1 + 1.0e-9
    )


def _v39_force_earliest_service_vehicle_ids(
    requests: Sequence[ICVRequest],
    *,
    service_order_protection_age_seconds: float,
    rollback_service_priority_vehicle_ids: AbstractSet[str],
) -> frozenset[str]:
    """Remove optional Actor delay from overdue or safety-replanned service.

    A rolling-HDV revalidation may legitimately cancel an unsafe absolute
    slot.  It must not, however, give the Actor another complete residual
    delay budget on every replacement.  Keep that vehicle at the current EFSS
    boundary until it leaves the control problem; hard ST windows can still
    move the boundary later, so this changes efficiency preference rather than
    weakening any safety constraint.
    """

    protection_age = float(service_order_protection_age_seconds)
    if not math.isfinite(protection_age) or protection_age <= 0.0:
        raise ValueError("v39 service-order protection age must be positive.")
    rollback_ids = frozenset(rollback_service_priority_vehicle_ids)
    return frozenset(
        request.vehicle_id
        for request in requests
        if request.downstream_available
        and not request.inside_conflict_zone
        and (
            request.vehicle_id in rollback_ids
            or (
                request.waiting_time >= protection_age - 1.0e-9
                and request.speed <= 0.1 + 1.0e-9
            )
        )
    )


_V39_TRANSIENT_SERVICE_RECOVERY_REJECTIONS = frozenset(
    {
        "no_trajectory_feasible_slot_within_horizon",
        "no_joint_reservation_trajectory_slot_within_horizon",
    }
)


def _v39_transient_service_recovery_deferrals(
    action: ResidualCoordinationAction,
    *,
    requests: Sequence[ICVRequest],
    efss_result: EFSSResult,
    service_priority_vehicle_ids: AbstractSet[str],
    state_by_vehicle: Mapping[str, VehicleState],
    reservation_manager: SpatiotemporalReservationManager,
    maximum_service_distance_m: float,
    comfortable_deceleration_mps2: float,
    control_interval_seconds: float,
) -> tuple[frozenset[str], frozenset[str]]:
    """Defer only reversible conflicts during a near-line service restart.

    A safety rollback can leave a vehicle in the final braking sample where
    neither the rolling trajectory nor the stopped-restart trajectory is yet
    feasible.  Accepting a younger conflicting option in that single sample
    permanently inverts the order: on the next sample the stopped vehicle is
    feasible again, but the younger option is already transaction locked.

    Keep the recovery barrier pair-local and physical.  It applies only to an
    established service claimant near the line, only for the two explicitly
    transient trajectory rejection reasons, and never defers another vehicle
    that has already crossed its comfortable stopping boundary.
    """

    values = (
        float(maximum_service_distance_m),
        float(comfortable_deceleration_mps2),
        float(control_interval_seconds),
    )
    if not all(math.isfinite(value) and value > 0.0 for value in values):
        raise ValueError("v39 transient service-recovery bounds must be positive.")
    request_by_id = {request.vehicle_id: request for request in requests}
    rejection_by_id = {
        rejection.vehicle_id: rejection.reason for rejection in efss_result.rejections
    }
    service_ids = frozenset(
        vehicle_id
        for vehicle_id in service_priority_vehicle_ids
        if (
            (request := request_by_id.get(vehicle_id)) is not None
            and request.downstream_available
            and not request.inside_conflict_zone
            and request.distance_to_stop_line <= values[0] + 1.0e-9
            and rejection_by_id.get(vehicle_id)
            in _V39_TRANSIENT_SERVICE_RECOVERY_REJECTIONS
        )
    )
    if not service_ids:
        return frozenset(), frozenset()

    deferred: set[str] = set()
    for intent in action.intents:
        candidate_id = intent.vehicle_id
        if candidate_id in service_ids:
            continue
        candidate = request_by_id.get(candidate_id)
        candidate_state = state_by_vehicle.get(candidate_id)
        if (
            candidate is None
            or candidate_state is None
            or candidate.inside_conflict_zone
            or not candidate.downstream_available
            or candidate_state.inside_target_junction
            or _approach_is_physically_irreversible(
                candidate_state,
                braking_deceleration_mps2=values[1],
            )
        ):
            continue
        for service_id in service_ids:
            service = request_by_id[service_id]
            if (
                candidate.estimated_arrival_time + values[2] + 1.0e-9
                < service.estimated_arrival_time
            ):
                continue
            if reservation_manager.same_entry_stream(
                service.movement_id,
                service.lane_id,
                candidate.movement_id,
                candidate.lane_id,
            ) or reservation_manager.movements_conflict(
                service.movement_id, candidate.movement_id
            ):
                deferred.add(candidate_id)
                break
    return service_ids, frozenset(deferred)


def _v39_provisional_continuity_violations(
    prepared_passages: Sequence[PreparedResidualPassage],
    *,
    protected_vehicle_ids: AbstractSet[str],
    required_vehicle_ids: AbstractSet[str],
    previous_passages: Mapping[str, PreparedResidualPassage],
    anchor_entry_times: Mapping[str, float],
    minimum_safe_entry_times: Mapping[str, float],
    maximum_cumulative_delay_seconds: float,
) -> frozenset[str]:
    """Reject policy-induced retreat while allowing unavoidable safety delay."""

    return frozenset(
        _v39_provisional_continuity_violation_details(
            prepared_passages,
            protected_vehicle_ids=protected_vehicle_ids,
            required_vehicle_ids=required_vehicle_ids,
            previous_passages=previous_passages,
            anchor_entry_times=anchor_entry_times,
            minimum_safe_entry_times=minimum_safe_entry_times,
            maximum_cumulative_delay_seconds=maximum_cumulative_delay_seconds,
        )
    )


def _v39_externally_infeasible_continuity_ids(
    *,
    required_vehicle_ids: AbstractSet[str],
    continuity_candidate_vehicle_ids: AbstractSet[str],
    efss_rejection_reasons: Mapping[str, str],
    trajectory_rejected_vehicle_ids: AbstractSet[str],
) -> frozenset[str]:
    """Identify preserved anchors that cannot join the current transaction."""

    candidates = set(required_vehicle_ids).intersection(
        continuity_candidate_vehicle_ids
    )
    return frozenset(
        vehicle_id
        for vehicle_id in candidates
        if vehicle_id in trajectory_rejected_vehicle_ids
        or efss_rejection_reasons.get(vehicle_id)
        in _V39_EXTERNAL_PROVISIONAL_INFEASIBILITY_REASONS
    )


def _v39_provisional_continuity_violation_details(
    prepared_passages: Sequence[PreparedResidualPassage],
    *,
    protected_vehicle_ids: AbstractSet[str],
    required_vehicle_ids: AbstractSet[str],
    previous_passages: Mapping[str, PreparedResidualPassage],
    anchor_entry_times: Mapping[str, float],
    minimum_safe_entry_times: Mapping[str, float],
    maximum_cumulative_delay_seconds: float,
) -> dict[str, dict[str, float | str]]:
    """Explain every failed reservation-continuity invariant."""

    prepared_by_id = {passage.vehicle_id: passage for passage in prepared_passages}
    violations: dict[str, dict[str, float | str]] = {}
    for vehicle_id in protected_vehicle_ids:
        passage = prepared_by_id.get(vehicle_id)
        previous = previous_passages.get(vehicle_id)
        if passage is None:
            if vehicle_id in required_vehicle_ids:
                violations[vehicle_id] = {"reason": "required_passage_missing"}
            continue
        fallback_anchor = previous.entry_time if previous is not None else math.inf
        anchor = float(anchor_entry_times.get(vehicle_id, fallback_anchor))
        if not math.isfinite(anchor):
            violations[vehicle_id] = {"reason": "nonfinite_anchor"}
            continue
        minimum_safe_entry = float(minimum_safe_entry_times.get(vehicle_id, anchor))
        latest_policy_entry = max(
            anchor + maximum_cumulative_delay_seconds,
            minimum_safe_entry,
        )
        if passage.entry_time > latest_policy_entry + 1.0e-9:
            violations[vehicle_id] = {
                "reason": "policy_delay_bound_exceeded",
                "anchor_entry_time": anchor,
                "minimum_safe_entry_time": minimum_safe_entry,
                "latest_policy_entry_time": latest_policy_entry,
                "prepared_entry_time": float(passage.entry_time),
                "overrun_seconds": float(passage.entry_time - latest_policy_entry),
            }
    return violations


def _v39_cohort_rollback_result(
    *,
    transaction_id: str,
    base_version: int,
    new_vehicle_ids: AbstractSet[str],
    existing_rejections: Sequence[STGraphRejection],
    status: str,
) -> STGraphCommitResult:
    """Return a fail-closed result while preserving the old provisional cohort."""

    rejection_by_id = {
        rejection.vehicle_id: rejection
        for rejection in existing_rejections
        if rejection.vehicle_id in new_vehicle_ids
    }
    for vehicle_id in new_vehicle_ids:
        rejection_by_id.setdefault(
            vehicle_id,
            STGraphRejection(vehicle_id, status),
        )
    return STGraphCommitResult(
        transaction_id=transaction_id,
        committed=False,
        new_version=base_version,
        passages=(),
        rejections=tuple(
            rejection_by_id[vehicle_id] for vehicle_id in sorted(rejection_by_id)
        ),
        violations=(),
        stopping_profiles=(),
        status=status,
    )


def _is_rolling_native_hdv_window(window: ReservationWindow) -> bool:
    return bool(
        window.source in _ROLLING_NATIVE_HDV_SOURCES
        and not window.blocks_until_vehicle_clears
    )


def _same_lane_following_icv_ids(
    states: Mapping[str, VehicleState],
    hdv: VehicleState,
    *,
    minimum_following_gap_m: float = 0.5,
) -> frozenset[str]:
    """Return ICVs that physically follow an HDV on the same movement/lane.

    A same-lane leader is not a cross-traffic reservation owner.  SUMO's
    native car-following model already enforces the longitudinal gap, so
    representing the leader as a blocking conflict makes the roadside revoke
    an otherwise valid ICV slot whenever the leader's ETA is refreshed.
    The relation is deliberately restricted to the exact lane and movement;
    adjacent lanes and any crossing movement remain hard safety candidates.
    """

    if hdv.vehicle_type != "HDV" or hdv.inside_target_junction:
        return frozenset()
    hdv_distance = hdv.distance_to_stop_line
    if hdv_distance is None or not math.isfinite(float(hdv_distance)):
        return frozenset()
    gap = max(0.0, float(minimum_following_gap_m))
    followers = {
        state.vehicle_id
        for state in states.values()
        if state.vehicle_type == "ICV"
        and not state.inside_target_junction
        and state.movement_id == hdv.movement_id
        and state.lane_id == hdv.lane_id
        and state.distance_to_stop_line is not None
        and math.isfinite(float(state.distance_to_stop_line))
        and float(state.distance_to_stop_line) > float(hdv_distance) + gap
    }
    return frozenset(followers)


def _v39_same_stream_leader_native_follow_required(
    state: VehicleState,
    leader: VehicleState | None,
    passage: PreparedResidualPassage,
    *,
    leader_gap_m: float | None,
    ego_geometry_lane_id: str,
    leader_geometry_lane_id: str,
    simulation_time: float,
    control_interval_seconds: float,
    comfortable_deceleration_mps2: float,
    stop_line_buffer_m: float,
    maximum_leader_gap_m: float,
    exact_link_observed: bool,
    exact_link_open: bool,
) -> bool:
    """Defer longitudinal profiling while a same-stream HDV blocks the path.

    The Actor cannot execute an open-road arrival curve through a physical
    leader. SUMO keeps car-following and the discrete lane choice for this
    reversible tick; the accepted roadside passage and all crossing windows
    remain present for the next atomic solve.
    """

    values = (
        float(simulation_time),
        float(control_interval_seconds),
        float(comfortable_deceleration_mps2),
        float(stop_line_buffer_m),
        float(maximum_leader_gap_m),
    )
    if (
        not all(math.isfinite(value) for value in values)
        or values[0] < 0.0
        or min(values[1], values[2], values[4]) <= 0.0
        or values[3] < 0.0
    ):
        raise ValueError("v141 same-stream leader bounds are invalid.")
    if leader_gap_m is None or not math.isfinite(float(leader_gap_m)):
        return False
    if float(leader_gap_m) < 0.0 or float(leader_gap_m) > values[4] + 1.0e-9:
        return False
    if (
        leader is None
        or leader.vehicle_type != "HDV"
        or state.inside_target_junction
        or leader.inside_target_junction
        or state.movement_id != leader.movement_id
        or not ego_geometry_lane_id
        or ego_geometry_lane_id != leader_geometry_lane_id
        or not exact_link_observed
        or not exact_link_open
        or passage.entry_time
        <= float(simulation_time) + float(control_interval_seconds) + 1.0e-9
        or passage.conflict_profile_predecessor_ids
        or passage.conflict_profile_successor_ids
    ):
        return False
    return not _approach_is_physically_irreversible(
        state,
        braking_deceleration_mps2=comfortable_deceleration_mps2,
    )


def _v39_queue_blocked_request_ids(
    requests: Sequence[ICVRequest],
    occupancies: Sequence[ReservationWindow],
) -> frozenset[str]:
    """Identify ICV arrivals hidden behind a slow internal queue head.

    A same-stream internal vehicle is not a crossing conflict, so it is
    correctly nonblocking in the geometric ST graph. It is nevertheless a
    longitudinal predecessor. When its geometry-based clearance prediction
    has already failed (the conservative ``blocks_until_vehicle_clears``
    source), assigning the following ICV an absolute stop-line time can make
    the Actor rank an unexecutable queue behind free cross traffic. Defer only
    the exact incoming lane/movement pair until the measured queue head starts
    a reliable clearance trajectory or leaves the junction.
    """

    blocked: set[str] = set()
    for occupancy in occupancies:
        geometry_lane_id = str(occupancy.geometry_lane_id or "")
        if (
            not occupancy.blocks_until_vehicle_clears
            or occupancy.source not in _UNRELIABLE_INTERNAL_QUEUE_SOURCES
            or not geometry_lane_id
        ):
            continue
        blocked.update(
            request.vehicle_id
            for request in requests
            if request.vehicle_id != occupancy.vehicle_id
            and request.movement_id == occupancy.movement_id
            and request.lane_id == geometry_lane_id
            and request.downstream_available
            and not request.inside_conflict_zone
        )
    return frozenset(blocked)


def _sumo_movement_internal_speed_caps(
    libsumo: Any | None,
    movement_map: Mapping[str, Any],
) -> dict[str, float]:
    """Read network bounds and derive each movement's internal entry speed.

    The Chongqing network assigns left-turn internal lanes a straight-road
    ``maxSpeed`` near 14 m/s, while SUMO's native junction model brakes to the
    curvature-feasible speed only at the stop line. A roadside speed override
    otherwise reaches the internal lane too fast and triggers an emergency
    brake.  A turn has a spatial speed profile, however, so using its global
    minimum at the stop line also creates unnecessary delay.  Use the first
    value of a backward-reachable curvature profile here; the internal
    executor follows the rest of that profile after entry.  Straight and
    right-turn behavior keeps the validated network-speed contract.
    """

    if libsumo is None or not hasattr(libsumo, "lane"):
        return {}
    result: dict[str, float] = {}
    for movement in movement_map.get("movements", ()):
        movement_id = str(movement.get("movement", ""))
        turn = str(movement.get("turn", "")).upper()
        speeds: list[float] = []
        for connection in movement.get("connection_lanes", ()):
            internal_lanes = tuple(
                str(lane_id)
                for lane_id in connection.get("internal_lanes", ())
                if lane_id
            )
            if not internal_lanes:
                continue
            if turn == "L":
                composite = _composite_internal_lane_shape(
                    libsumo,
                    internal_lanes,
                )
                if composite is not None:
                    shape, _offsets, maximum_speed = composite
                    spatial_profile = _polyline_curvature_speed_profile(
                        shape,
                        maximum_speed_mps=maximum_speed,
                    )
                    if spatial_profile:
                        speeds.append(spatial_profile[0][1])
                        continue
            for lane_id in internal_lanes:
                try:
                    speed = float(libsumo.lane.getMaxSpeed(lane_id))
                except Exception:
                    continue
                if np.isfinite(speed) and speed > 0.0:
                    speeds.append(speed)
        if movement_id and speeds:
            result[movement_id] = min(speeds)
    return result


def _polyline_curvature_speed_cap(
    shape: Sequence[Sequence[float]],
    *,
    comfortable_lateral_acceleration_mps2: float = 2.5,
    minimum_turn_speed_mps: float = 4.0,
) -> float | None:
    """Return a curvature-limited speed using three-point circle estimates."""

    if comfortable_lateral_acceleration_mps2 <= 0.0 or minimum_turn_speed_mps <= 0.0:
        raise ValueError("Curvature speed limits must be positive.")
    points = tuple((float(point[0]), float(point[1])) for point in shape)
    maximum_curvature = 0.0
    for first, middle, last in zip(points, points[1:], points[2:], strict=False):
        first_leg = math.dist(first, middle)
        second_leg = math.dist(middle, last)
        chord = math.dist(first, last)
        if min(first_leg, second_leg, chord) <= 1.0e-6:
            continue
        cross = abs(
            (middle[0] - first[0]) * (last[1] - first[1])
            - (middle[1] - first[1]) * (last[0] - first[0])
        )
        curvature = 2.0 * cross / (first_leg * second_leg * chord)
        maximum_curvature = max(maximum_curvature, curvature)
    if maximum_curvature <= 1.0e-6:
        return None
    return max(
        minimum_turn_speed_mps,
        math.sqrt(comfortable_lateral_acceleration_mps2 / maximum_curvature),
    )


def _polyline_curvature_speed_profile(
    shape: Sequence[Sequence[float]],
    *,
    maximum_speed_mps: float,
    comfortable_lateral_acceleration_mps2: float = 2.5,
    comfortable_longitudinal_acceleration_mps2: float = 2.6,
    comfortable_longitudinal_deceleration_mps2: float = 2.8,
    minimum_turn_speed_mps: float = 4.0,
) -> tuple[tuple[float, float], ...]:
    """Build a spatial turn-speed envelope at the polyline vertices.

    Three-point curvature gives the local lateral-acceleration bound.  A
    backward pass then lowers upstream speeds wherever the next tighter curve
    cannot be reached with comfortable longitudinal braking.  The resulting
    profile is an entry-to-exit contract rather than one global turn cap.
    """

    values = (
        float(maximum_speed_mps),
        float(comfortable_lateral_acceleration_mps2),
        float(comfortable_longitudinal_acceleration_mps2),
        float(comfortable_longitudinal_deceleration_mps2),
        float(minimum_turn_speed_mps),
    )
    if not all(math.isfinite(value) and value > 0.0 for value in values):
        raise ValueError("Curvature speed-profile bounds must be positive.")
    points = tuple((float(point[0]), float(point[1])) for point in shape)
    if len(points) < 2:
        return ()
    distances = [0.0]
    for left, right in zip(points, points[1:], strict=False):
        distances.append(distances[-1] + math.dist(left, right))
    if distances[-1] <= 1.0e-6:
        return ()

    caps = [values[0]] * len(points)
    curved_indices: list[int] = []
    for index, (first, middle, last) in enumerate(
        zip(points, points[1:], points[2:], strict=False),
        start=1,
    ):
        first_leg = math.dist(first, middle)
        second_leg = math.dist(middle, last)
        chord = math.dist(first, last)
        if min(first_leg, second_leg, chord) <= 1.0e-6:
            continue
        cross = abs(
            (middle[0] - first[0]) * (last[1] - first[1])
            - (middle[1] - first[1]) * (last[0] - first[0])
        )
        curvature = 2.0 * cross / (first_leg * second_leg * chord)
        if curvature <= 1.0e-6:
            continue
        caps[index] = min(
            values[0],
            max(values[4], math.sqrt(values[1] / curvature)),
        )
        curved_indices.append(index)
    if curved_indices:
        caps[0] = caps[curved_indices[0]]

    for index in range(len(caps) - 2, -1, -1):
        segment_length = max(0.0, distances[index + 1] - distances[index])
        reachable_speed = math.sqrt(
            caps[index + 1] * caps[index + 1] + 2.0 * values[3] * segment_length
        )
        caps[index] = min(caps[index], reachable_speed)
    for index in range(1, len(caps)):
        segment_length = max(0.0, distances[index] - distances[index - 1])
        reachable_speed = math.sqrt(
            caps[index - 1] * caps[index - 1] + 2.0 * values[2] * segment_length
        )
        caps[index] = min(caps[index], reachable_speed)
    return tuple(
        (float(distance), float(cap))
        for distance, cap in zip(distances, caps, strict=True)
    )


def _spatial_speed_profile_target(
    profile: Sequence[tuple[float, float]],
    *,
    progress_m: float,
) -> float | None:
    """Interpolate a conservative speed target from a spatial profile."""

    if not profile:
        return None
    progress = float(progress_m)
    if not math.isfinite(progress) or progress < 0.0:
        raise ValueError("Spatial speed-profile progress must be non-negative.")
    if progress <= float(profile[0][0]) + 1.0e-9:
        return float(profile[0][1])
    for (left_distance, left_speed), (right_distance, right_speed) in zip(
        profile,
        profile[1:],
        strict=False,
    ):
        if progress > float(right_distance) + 1.0e-9:
            continue
        span = max(1.0e-9, float(right_distance) - float(left_distance))
        fraction = min(
            1.0,
            max(0.0, (progress - float(left_distance)) / span),
        )
        return float(left_speed) + fraction * (float(right_speed) - float(left_speed))
    return float(profile[-1][1])


def _sumo_internal_curve_speed_target(
    libsumo: Any | None,
    state: VehicleState,
    *,
    maximum_speed_mps: float,
    comfortable_longitudinal_deceleration_mps2: float,
    movement_map: Mapping[str, Any] | None = None,
) -> float:
    """Return the current lane-position target for a controlled left turn."""

    fallback = float(maximum_speed_mps)
    if not math.isfinite(fallback) or fallback <= 0.0:
        raise ValueError("Internal curve maximum speed must be positive.")
    if state.turn.upper() != "L" or libsumo is None or not hasattr(libsumo, "lane"):
        return fallback
    shape: Sequence[Sequence[float]] = ()
    progress = max(0.0, float(state.lane_position))
    lane_maximum = fallback
    movement_id = str(getattr(state, "movement_id", ""))
    if movement_map is not None and movement_id:
        for movement in movement_map.get("movements", ()):
            if str(movement.get("movement", "")) != movement_id:
                continue
            for connection in movement.get("connection_lanes", ()):
                internal_lanes = tuple(
                    str(lane_id)
                    for lane_id in connection.get("internal_lanes", ())
                    if lane_id
                )
                if state.lane_id not in internal_lanes:
                    continue
                composite = _composite_internal_lane_shape(libsumo, internal_lanes)
                if composite is not None:
                    shape, offsets, lane_maximum = composite
                    progress += offsets[state.lane_id]
                break
            if shape:
                break
    if not shape:
        try:
            lane_maximum = float(libsumo.lane.getMaxSpeed(state.lane_id))
            shape = libsumo.lane.getShape(state.lane_id)
        except Exception:
            return fallback
    if not math.isfinite(lane_maximum) or lane_maximum <= 0.0:
        return fallback
    profile = _polyline_curvature_speed_profile(
        shape,
        maximum_speed_mps=min(fallback, lane_maximum),
        comfortable_longitudinal_deceleration_mps2=(
            comfortable_longitudinal_deceleration_mps2
        ),
    )
    target = _spatial_speed_profile_target(
        profile,
        progress_m=progress,
    )
    if target is None:
        return min(fallback, lane_maximum)
    speed_factor = 1.0
    vehicle_maximum = fallback
    if hasattr(libsumo, "vehicle"):
        try:
            speed_factor = float(libsumo.vehicle.getSpeedFactor(state.vehicle_id))
            vehicle_maximum = float(libsumo.vehicle.getMaxSpeed(state.vehicle_id))
        except Exception:
            speed_factor = 1.0
            vehicle_maximum = fallback
    if not math.isfinite(speed_factor) or speed_factor <= 0.0:
        speed_factor = 1.0
    if not math.isfinite(vehicle_maximum) or vehicle_maximum <= 0.0:
        vehicle_maximum = fallback
    driver_desired_speed = min(
        vehicle_maximum,
        max(0.0, lane_maximum * speed_factor),
    )
    return min(fallback, driver_desired_speed, max(0.0, target))


def _composite_internal_lane_shape(
    libsumo: Any,
    internal_lanes: Sequence[str],
) -> (
    tuple[
        tuple[tuple[float, float], ...],
        dict[str, float],
        float,
    ]
    | None
):
    """Join one movement's ordered internal lanes into one spatial contract."""

    points: list[tuple[float, float]] = []
    offsets: dict[str, float] = {}
    maximum_speeds: list[float] = []
    distance = 0.0
    for lane_id in internal_lanes:
        try:
            lane_shape = tuple(
                (float(point[0]), float(point[1]))
                for point in libsumo.lane.getShape(lane_id)
            )
            lane_maximum = float(libsumo.lane.getMaxSpeed(lane_id))
        except Exception:
            return None
        if len(lane_shape) < 2 or not math.isfinite(lane_maximum) or lane_maximum <= 0:
            return None
        offsets[str(lane_id)] = distance
        if points and math.dist(points[-1], lane_shape[0]) <= 1.0e-3:
            points.extend(lane_shape[1:])
        else:
            points.extend(lane_shape)
        distance += sum(
            math.dist(left, right)
            for left, right in zip(lane_shape, lane_shape[1:], strict=False)
        )
        maximum_speeds.append(lane_maximum)
    if len(points) < 2 or not maximum_speeds:
        return None
    return tuple(points), offsets, min(maximum_speeds)


def _cap_efss_entry_speeds(
    efss: EFSSResult,
    movement_speed_caps: Mapping[str, float],
    *,
    vehicle_speed_caps: Mapping[str, float] | None = None,
) -> tuple[EFSSResult, int]:
    count = 0
    slots = []
    vehicle_caps = vehicle_speed_caps or {}
    for slot in efss.slots:
        cap = vehicle_caps.get(
            slot.vehicle_id, movement_speed_caps.get(slot.movement_id)
        )
        if cap is None or slot.baseline_entry_speed_mps <= cap + 1.0e-9:
            slots.append(slot)
            continue
        slots.append(replace(slot, baseline_entry_speed_mps=float(cap)))
        count += 1
    return replace(efss, slots=tuple(slots)), count


def _bound_anchored_efss_replan_delays(
    efss: EFSSResult,
    *,
    anchor_entry_times: Mapping[str, float],
    maximum_cumulative_delay_seconds: float,
) -> tuple[EFSSResult, int, float]:
    """Keep Actor residuals inside an established reservation's time set.

    The earliest EFSS time already contains immutable HDV and occupancy safety
    constraints.  An old reservation may therefore move beyond its original
    anchor when safety requires it, but the Actor must not add another full
    residual horizon on every replan.  Contracting ``latest_entry_time`` makes
    the feasible-set action correct before decoding instead of repeatedly
    rejecting an otherwise safe transaction after projection.
    """

    maximum_delay = float(maximum_cumulative_delay_seconds)
    if not math.isfinite(maximum_delay) or maximum_delay < 0.0:
        raise ValueError("v39 anchored EFSS delay bound is invalid.")
    bounded_slots = []
    bounded_count = 0
    contraction_seconds = 0.0
    for slot in efss.slots:
        raw_anchor = anchor_entry_times.get(slot.vehicle_id)
        if raw_anchor is None:
            bounded_slots.append(slot)
            continue
        anchor = float(raw_anchor)
        if not math.isfinite(anchor) or anchor < 0.0:
            raise ValueError("v39 reservation anchor is invalid.")
        bounded_latest = min(
            slot.latest_entry_time,
            max(slot.earliest_entry_time, anchor + maximum_delay),
        )
        if bounded_latest < slot.latest_entry_time - 1.0e-9:
            bounded_count += 1
            contraction_seconds += slot.latest_entry_time - bounded_latest
            bounded_slots.append(replace(slot, latest_entry_time=float(bounded_latest)))
        else:
            bounded_slots.append(slot)
    return (
        replace(efss, slots=tuple(bounded_slots)),
        bounded_count,
        float(contraction_seconds),
    )


def _refine_rolling_efss_with_jerk_limited_arrivals(
    efss: EFSSResult,
    *,
    requests: Sequence[ICVRequest],
    fixed_occupancies: Sequence[ReservationWindow],
    reservation_manager: SpatiotemporalReservationManager,
    maximum_acceleration_mps2: float,
    comfortable_deceleration_mps2: float,
    maximum_jerk_mps3: float,
    control_interval_seconds: float,
    minimum_entry_speed_mps: float,
    maximum_initial_deceleration_mps2: float | None = None,
) -> tuple[EFSSResult, int]:
    """Tighten conservative rolling EFSS bounds with the executed S-curve.

    The generic v26 EFSS uses a quintic with zero terminal acceleration as a
    conservative trajectory witness.  v39 executes a bounded S-curve instead,
    so keeping the quintic timestamp after applying a turn-speed cap can delay a
    rolling vehicle even when an earlier S-curve is physically feasible.  Any
    tightened timestamp is checked again against the same fixed ST occupancies.
    Stopped vehicles retain the stricter restart contract.
    """

    limits = (
        maximum_acceleration_mps2,
        comfortable_deceleration_mps2,
        maximum_jerk_mps3,
        control_interval_seconds,
        minimum_entry_speed_mps,
    )
    if not all(math.isfinite(float(value)) and value > 0.0 for value in limits):
        raise ValueError("v39 rolling EFSS dynamic limits must be positive.")
    request_by_id = {request.vehicle_id: request for request in requests}
    refined_slots = []
    refinement_count = 0
    for slot in efss.slots:
        request = request_by_id.get(slot.vehicle_id)
        if request is None or request.speed <= 0.5:
            refined_slots.append(slot)
            continue
        minimum_duration = minimum_jerk_limited_arrival_duration(
            distance_m=request.distance_to_stop_line,
            initial_speed_mps=request.speed,
            target_speed_mps=slot.baseline_entry_speed_mps,
            maximum_acceleration_mps2=maximum_acceleration_mps2,
            maximum_deceleration_mps2=comfortable_deceleration_mps2,
            maximum_jerk_mps3=maximum_jerk_mps3,
        )
        physical_entry = slot.trajectory_earliest_entry_time or slot.earliest_entry_time
        candidate = slot.earliest_entry_time
        profile = None
        if minimum_duration is not None:
            physical_entry = efss.simulation_time + minimum_duration
            candidate = reservation_manager.next_safe_entry(
                movement_id=request.movement_id,
                lane_id=request.lane_id,
                initial_entry=physical_entry,
                blockers=fixed_occupancies,
                candidate_vehicle_id=request.vehicle_id,
                predicted_entry_speed_mps=slot.baseline_entry_speed_mps,
            )
            while candidate + 1.0e-9 < slot.earliest_entry_time:
                profile = build_jerk_continuous_arrival_profile(
                    start_time_seconds=efss.simulation_time,
                    duration_seconds=max(
                        control_interval_seconds,
                        candidate - efss.simulation_time,
                    ),
                    distance_m=request.distance_to_stop_line,
                    initial_speed_mps=request.speed,
                    initial_acceleration_mps2=request.acceleration,
                    target_speed_mps=slot.baseline_entry_speed_mps,
                    maximum_acceleration_mps2=maximum_acceleration_mps2,
                    maximum_deceleration_mps2=comfortable_deceleration_mps2,
                    maximum_jerk_mps3=maximum_jerk_mps3,
                    maximum_initial_deceleration_mps2=(
                        maximum_initial_deceleration_mps2
                    ),
                )
                if profile is not None:
                    break
                candidate += control_interval_seconds
                candidate = reservation_manager.next_safe_entry(
                    movement_id=request.movement_id,
                    lane_id=request.lane_id,
                    initial_entry=candidate,
                    blockers=fixed_occupancies,
                    candidate_vehicle_id=request.vehicle_id,
                    predicted_entry_speed_mps=slot.baseline_entry_speed_mps,
                )
        refined_slot = slot
        changed = False
        if profile is not None and candidate + 1.0e-9 < slot.earliest_entry_time:
            window_seconds = max(0.0, slot.latest_entry_time - slot.earliest_entry_time)
            refined_slot = replace(
                slot,
                earliest_entry_time=candidate,
                latest_entry_time=candidate + window_seconds,
                trajectory_earliest_entry_time=physical_entry,
            )
            changed = True

        executable_profile = fastest_feasible_jerk_limited_arrival_profile(
            start_time_seconds=efss.simulation_time,
            duration_seconds=max(
                control_interval_seconds,
                refined_slot.earliest_entry_time - efss.simulation_time,
            ),
            distance_m=request.distance_to_stop_line,
            initial_speed_mps=request.speed,
            initial_acceleration_mps2=request.acceleration,
            maximum_target_speed_mps=refined_slot.baseline_entry_speed_mps,
            minimum_target_speed_mps=min(
                refined_slot.baseline_entry_speed_mps,
                minimum_entry_speed_mps,
            ),
            maximum_acceleration_mps2=maximum_acceleration_mps2,
            maximum_deceleration_mps2=comfortable_deceleration_mps2,
            maximum_jerk_mps3=maximum_jerk_mps3,
            maximum_initial_deceleration_mps2=(maximum_initial_deceleration_mps2),
        )
        if executable_profile is not None and (
            executable_profile.target_speed_mps < refined_slot.baseline_entry_speed_mps
        ):
            refined_slot = replace(
                refined_slot,
                baseline_entry_speed_mps=executable_profile.target_speed_mps,
            )
            changed = True
        refined_slots.append(refined_slot)
        refinement_count += int(changed)
    return replace(efss, slots=tuple(refined_slots)), refinement_count


def _recover_rolling_s_curve_efss_slots(
    trajectory_efss: EFSSResult,
    *,
    reservation_efss: EFSSResult,
    requests: Sequence[ICVRequest],
    fixed_occupancies: Sequence[ReservationWindow],
    reservation_manager: SpatiotemporalReservationManager,
    planning_horizon_seconds: float,
    maximum_acceleration_mps2: float,
    comfortable_deceleration_mps2: float,
    maximum_jerk_mps3: float,
    control_interval_seconds: float,
    minimum_entry_speed_mps: float,
    maximum_initial_deceleration_mps2: float | None = None,
) -> tuple[EFSSResult, tuple[str, ...]]:
    """Recover exact non-stopping S-curves rejected by the quintic witness.

    The generic EFSS uses one quintic with fixed zero terminal acceleration. It
    is deliberately conservative, but after an atomic slot rollback that curve
    can be empty even though v39's actual two-transition S-curve executor has a
    bounded speed-valley solution. Only exact profiles that pass the same live
    ST reservation query are restored; stop-and-restart cases remain with the
    conservative fallback.
    """

    limits = (
        planning_horizon_seconds,
        maximum_acceleration_mps2,
        comfortable_deceleration_mps2,
        maximum_jerk_mps3,
        control_interval_seconds,
        minimum_entry_speed_mps,
    )
    if not all(math.isfinite(float(value)) and value > 0.0 for value in limits):
        raise ValueError("v39 S-curve EFSS recovery limits must be positive.")
    if abs(trajectory_efss.simulation_time - reservation_efss.simulation_time) > 1e-9:
        raise ValueError("v39 EFSS recovery snapshots must share one time.")

    now = float(reservation_efss.simulation_time)
    horizon_end = now + float(planning_horizon_seconds)
    request_by_id = {request.vehicle_id: request for request in requests}
    slot_by_id = trajectory_efss.by_vehicle_id()
    recovered_ids: list[str] = []
    for baseline in reservation_efss.slots:
        if baseline.vehicle_id in slot_by_id:
            continue
        request = request_by_id.get(baseline.vehicle_id)
        if request is None or request.speed <= 0.5:
            continue
        candidate = max(now + control_interval_seconds, baseline.earliest_entry_time)
        accepted_profile: ArrivalProfile | None = None
        while candidate <= horizon_end + 1.0e-9:
            candidate = reservation_manager.next_safe_entry(
                movement_id=request.movement_id,
                lane_id=request.lane_id,
                initial_entry=candidate,
                blockers=fixed_occupancies,
                candidate_vehicle_id=request.vehicle_id,
                predicted_entry_speed_mps=baseline.baseline_entry_speed_mps,
            )
            if candidate > horizon_end + 1.0e-9:
                break
            profile = fastest_feasible_jerk_limited_arrival_profile(
                start_time_seconds=now,
                duration_seconds=max(control_interval_seconds, candidate - now),
                distance_m=request.distance_to_stop_line,
                initial_speed_mps=request.speed,
                initial_acceleration_mps2=request.acceleration,
                maximum_target_speed_mps=baseline.baseline_entry_speed_mps,
                minimum_target_speed_mps=min(
                    baseline.baseline_entry_speed_mps,
                    minimum_entry_speed_mps,
                ),
                maximum_acceleration_mps2=maximum_acceleration_mps2,
                maximum_deceleration_mps2=comfortable_deceleration_mps2,
                maximum_jerk_mps3=maximum_jerk_mps3,
                allow_stop_restart=baseline.requires_stop,
                maximum_initial_deceleration_mps2=(maximum_initial_deceleration_mps2),
            )
            if profile is None:
                candidate += control_interval_seconds
                continue
            verified_entry = reservation_manager.next_safe_entry(
                movement_id=request.movement_id,
                lane_id=request.lane_id,
                initial_entry=candidate,
                blockers=fixed_occupancies,
                candidate_vehicle_id=request.vehicle_id,
                predicted_entry_speed_mps=profile.target_speed_mps,
            )
            if verified_entry > candidate + 1.0e-9:
                candidate = verified_entry
                continue
            accepted_profile = profile
            break
        if accepted_profile is None:
            continue
        residual_window = max(
            0.0, baseline.latest_entry_time - baseline.earliest_entry_time
        )
        physical_duration = minimum_jerk_limited_arrival_duration(
            distance_m=request.distance_to_stop_line,
            initial_speed_mps=request.speed,
            target_speed_mps=accepted_profile.target_speed_mps,
            maximum_acceleration_mps2=maximum_acceleration_mps2,
            maximum_deceleration_mps2=comfortable_deceleration_mps2,
            maximum_jerk_mps3=maximum_jerk_mps3,
        )
        physical_entry = (
            candidate
            if physical_duration is None
            else min(candidate, now + physical_duration)
        )
        slot_by_id[baseline.vehicle_id] = replace(
            baseline,
            earliest_entry_time=float(candidate),
            latest_entry_time=float(min(horizon_end, candidate + residual_window)),
            baseline_entry_speed_mps=float(accepted_profile.target_speed_mps),
            trajectory_earliest_entry_time=float(physical_entry),
        )
        recovered_ids.append(baseline.vehicle_id)

    recovered = frozenset(recovered_ids)
    ordered_slots = tuple(
        slot_by_id[slot.vehicle_id]
        for slot in reservation_efss.slots
        if slot.vehicle_id in slot_by_id
    )
    rejections = tuple(
        rejection
        for rejection in trajectory_efss.rejections
        if rejection.vehicle_id not in recovered
    )
    return (
        replace(trajectory_efss, slots=ordered_slots, rejections=rejections),
        tuple(recovered_ids),
    )


def _exact_jerk_continuous_speed_interval(
    request: ICVRequest,
    *,
    simulation_time: float,
    entry_time: float,
    minimum_target_speed_mps: float,
    maximum_target_speed_mps: float,
    maximum_acceleration_mps2: float,
    comfortable_deceleration_mps2: float,
    maximum_jerk_mps3: float,
) -> tuple[float, float] | None:
    """Return the terminal-speed interval accepted by the actual executor."""

    common = {
        "start_time_seconds": float(simulation_time),
        "duration_seconds": max(1.0e-6, float(entry_time) - float(simulation_time)),
        "distance_m": float(request.distance_to_stop_line),
        "initial_speed_mps": float(request.speed),
        "initial_acceleration_mps2": float(request.acceleration),
        "maximum_target_speed_mps": float(maximum_target_speed_mps),
        "minimum_target_speed_mps": float(minimum_target_speed_mps),
        "maximum_acceleration_mps2": float(maximum_acceleration_mps2),
        "maximum_deceleration_mps2": float(comfortable_deceleration_mps2),
        "maximum_jerk_mps3": float(maximum_jerk_mps3),
    }
    fastest = fastest_feasible_jerk_limited_arrival_profile(**common)
    if fastest is None:
        return None
    slowest = slowest_feasible_jerk_limited_arrival_profile(**common) or fastest
    return float(slowest.target_speed_mps), float(fastest.target_speed_mps)


def _recover_native_conflict_profile_efss_slots(
    trajectory_efss: EFSSResult,
    *,
    physical_efss: EFSSResult,
    requests: Sequence[ICVRequest],
    fixed_occupancies: Sequence[ReservationWindow],
    residual_projector: V26ResidualCoordinationProjector,
    maximum_entry_speed_by_vehicle: Mapping[str, float],
    maximum_acceleration_mps2: float,
    comfortable_deceleration_mps2: float,
    maximum_jerk_mps3: float,
    libsumo: Any | None = None,
    movement_map: Mapping[str, Any] | None = None,
    recovery_audit: dict[str, dict[str, float | str]] | None = None,
) -> tuple[EFSSResult, tuple[str, ...], tuple[str, ...]]:
    """Restore lane-resolved profiles hidden by the coarse stop-line EFSS.

    A full-movement EFSS can place an ICV after an HDV's complete junction
    traversal and then reject that late stop-line target as kinematically
    unreachable.  The same pair can still overlap the junction safely when a
    rolling profile separates their concrete conflict-point intervals.  Probe
    that narrower feasible set here so the vehicle remains visible to the
    Actor; the transactional graph and executable S-curve validator remain the
    final authority.
    """

    snapshots = (
        trajectory_efss.simulation_time,
        physical_efss.simulation_time,
    )
    if (
        not all(math.isfinite(float(value)) for value in snapshots)
        or abs(snapshots[0] - snapshots[1]) > 1.0e-9
    ):
        raise ValueError("v39 conflict-profile EFSS snapshots must share one time.")
    positive_limits = (
        maximum_acceleration_mps2,
        comfortable_deceleration_mps2,
        maximum_jerk_mps3,
    )
    if not all(
        math.isfinite(float(value)) and value > 0.0 for value in positive_limits
    ):
        raise ValueError("v39 conflict-profile EFSS limits must be positive.")

    request_by_id = {request.vehicle_id: request for request in requests}
    slot_by_id = trajectory_efss.by_vehicle_id()
    missing_requests = tuple(
        request_by_id[slot.vehicle_id]
        for slot in physical_efss.slots
        if slot.vehicle_id not in slot_by_id
        and slot.vehicle_id in request_by_id
        and not request_by_id[slot.vehicle_id].inside_conflict_zone
    )
    if not missing_requests:
        return trajectory_efss, (), ()
    manager = residual_projector.reservation_manager
    profile_projector = residual_projector.conflict_profile_projector
    profile_fixed: list[ReservationWindow] = []
    resolved_upstream_ids: list[str] = []
    for blocker in fixed_occupancies:
        resolved = blocker
        if (
            not blocker.geometry_lane_id
            and blocker.source == "sumo_native_hdv_approach_prediction"
            and any(
                manager.movements_conflict(request.movement_id, blocker.movement_id)
                for request in missing_requests
            )
            and movement_map is not None
        ):
            geometry_lane_id = _sumo_approach_geometry_lane_id(
                libsumo,
                movement_map,
                vehicle_id=blocker.vehicle_id,
                movement_id=blocker.movement_id,
                lane_id=blocker.lane_id,
            )
            if geometry_lane_id:
                resolved = replace(blocker, geometry_lane_id=geometry_lane_id)
                resolved_upstream_ids.append(blocker.vehicle_id)
        profile_fixed.append(resolved)
    fixed_profiles = tuple(profile_fixed)
    recovered_ids: list[str] = []
    horizon_end = (
        float(physical_efss.simulation_time)
        + residual_projector.config.planning_horizon_seconds
    )
    for physical_slot in physical_efss.slots:
        vehicle_id = physical_slot.vehicle_id
        if vehicle_id in slot_by_id:
            continue
        request = request_by_id.get(vehicle_id)
        if request is None or request.inside_conflict_zone:
            continue
        native_blockers = tuple(
            blocker
            for blocker in fixed_profiles
            if blocker.vehicle_id != vehicle_id
            and vehicle_id not in blocker.nonblocking_vehicle_ids
            and _is_reliable_native_hdv_conflict_profile_blocker(blocker)
            and manager.movements_conflict(request.movement_id, blocker.movement_id)
            and manager.pair_conflict_intervals(
                ReservationWindow(
                    vehicle_id=vehicle_id,
                    movement_id=request.movement_id,
                    lane_id=request.lane_id,
                    entry_time=physical_slot.earliest_entry_time,
                    exit_time=(
                        physical_slot.earliest_entry_time
                        + residual_projector.config.traversal_seconds
                    ),
                    natural_entry_time=physical_slot.natural_entry_time,
                    predicted_entry_speed_mps=(physical_slot.baseline_entry_speed_mps),
                ),
                blocker,
            )
        )
        if not native_blockers:
            if recovery_audit is not None:
                recovery_audit[vehicle_id] = {
                    "reason": "no_lane_resolved_native_blocker"
                }
            continue
        maximum_entry_speed = maximum_entry_speed_by_vehicle.get(vehicle_id)
        profile_maximum_speed = (
            residual_projector.config.maximum_conflict_profile_speed_mps
            if maximum_entry_speed is None
            else min(
                residual_projector.config.maximum_conflict_profile_speed_mps,
                float(maximum_entry_speed),
            )
        )

        def exact_speed_interval(entry_time: float) -> tuple[float, float] | None:
            return _exact_jerk_continuous_speed_interval(
                request,
                simulation_time=float(physical_efss.simulation_time),
                entry_time=float(entry_time),
                minimum_target_speed_mps=min(
                    residual_projector.config.minimum_conflict_profile_speed_mps,
                    profile_maximum_speed,
                ),
                maximum_target_speed_mps=profile_maximum_speed,
                maximum_acceleration_mps2=maximum_acceleration_mps2,
                comfortable_deceleration_mps2=comfortable_deceleration_mps2,
                maximum_jerk_mps3=maximum_jerk_mps3,
            )

        profile = profile_projector.conflict_profile_proposal(
            request,
            planning_time=float(physical_efss.simulation_time),
            earliest=physical_slot.earliest_entry_time,
            blockers=fixed_profiles,
            planned=(),
            native_hdv_predecessor_ids=frozenset(
                blocker.vehicle_id for blocker in native_blockers
            ),
            minimum_pet_seconds=(
                residual_projector.config.minimum_conflict_profile_pet_seconds
            ),
            maximum_entry_speed_mps=maximum_entry_speed,
            trajectory_speed_interval_at_entry=exact_speed_interval,
        )
        if profile is None:
            if recovery_audit is not None:
                recovery_audit[vehicle_id] = {"reason": "no_feasible_conflict_profile"}
            continue
        if profile.entry_time > horizon_end + 1.0e-9:
            if recovery_audit is not None:
                recovery_audit[vehicle_id] = {
                    "reason": "conflict_profile_outside_horizon",
                    "entry_time": float(profile.entry_time),
                }
            continue
        fallback_entry = manager.next_safe_entry(
            movement_id=request.movement_id,
            lane_id=request.lane_id,
            initial_entry=physical_slot.earliest_entry_time,
            blockers=fixed_profiles,
            candidate_vehicle_id=vehicle_id,
            predicted_entry_speed_mps=physical_slot.baseline_entry_speed_mps,
        )
        # A profile may deliberately delay the vehicle beyond the earliest
        # full-junction fallback (the point-level profile is the safer,
        # executable option).  The proposal contract nevertheless requires
        # its fallback to be no earlier than the profile: otherwise a later
        # fallback re-entry could silently reopen the unsafe interval.  Lift
        # the fallback to the profile and revalidate that exact timestamp
        # against the same immutable blocker snapshot.  If the lifted time is
        # not itself safe, discard the optional profile; the caller will use
        # the ordinary EFSS/replan hold instead of raising from a dataclass
        # invariant.
        fallback_entry = max(float(fallback_entry), float(profile.entry_time))
        verified_fallback_entry = manager.next_safe_entry(
            movement_id=request.movement_id,
            lane_id=request.lane_id,
            initial_entry=fallback_entry,
            blockers=fixed_profiles,
            candidate_vehicle_id=vehicle_id,
            predicted_entry_speed_mps=physical_slot.baseline_entry_speed_mps,
        )
        if abs(float(verified_fallback_entry) - float(fallback_entry)) > 1.0e-6:
            if recovery_audit is not None:
                recovery_audit[vehicle_id] = {
                    "reason": "fallback_entry_not_atomically_safe",
                    "entry_time": float(profile.entry_time),
                    "fallback_entry_time": float(fallback_entry),
                    "verified_fallback_entry_time": float(verified_fallback_entry),
                }
            continue
        native_predecessors = set(profile.predecessor_ids) & {
            blocker.vehicle_id for blocker in native_blockers
        }
        execution_pet = (
            manager.config.minimum_pet
            if native_predecessors
            else profile.minimum_pet_seconds
        )
        proposal = STGraphConflictProfileProposal(
            vehicle_id=vehicle_id,
            entry_time=profile.entry_time,
            entry_speed_mps=profile.entry_speed_mps,
            speed_cap_mps=profile.speed_cap_mps,
            control_distance_m=profile.control_distance_m,
            predecessor_ids=profile.predecessor_ids,
            minimum_pet_seconds=profile.minimum_pet_seconds,
            fallback_entry_time=fallback_entry,
            execution_minimum_pet_seconds=execution_pet,
            successor_ids=profile.successor_ids,
            successor_minimum_pet_seconds=(
                profile.successor_minimum_pet_seconds if profile.successor_ids else None
            ),
            successor_execution_minimum_pet_seconds=(
                residual_projector.config.minimum_leading_hdv_conflict_profile_pet_seconds
                if profile.successor_ids
                else None
            ),
            maximum_entry_speed_mps=maximum_entry_speed,
        )
        executable, _profiles = _executable_conflict_profile_proposals(
            {vehicle_id: proposal},
            requests=(request,),
            simulation_time=float(physical_efss.simulation_time),
            maximum_acceleration_mps2=maximum_acceleration_mps2,
            comfortable_deceleration_mps2=comfortable_deceleration_mps2,
            maximum_jerk_mps3=maximum_jerk_mps3,
        )
        if vehicle_id not in executable:
            if recovery_audit is not None:
                recovery_audit[vehicle_id] = {
                    "reason": "conflict_profile_trajectory_unreachable",
                    "entry_time": float(profile.entry_time),
                    "entry_speed_mps": float(profile.entry_speed_mps),
                    "speed_cap_mps": float(profile.speed_cap_mps),
                    "control_distance_m": float(profile.control_distance_m),
                    "distance_to_stop_line_m": float(request.distance_to_stop_line),
                    "current_speed_mps": float(request.speed),
                    "current_acceleration_mps2": float(request.acceleration),
                }
            continue
        residual_window = max(
            0.0,
            physical_slot.latest_entry_time - physical_slot.earliest_entry_time,
        )
        slot_by_id[vehicle_id] = replace(
            physical_slot,
            earliest_entry_time=float(profile.entry_time),
            latest_entry_time=float(
                min(horizon_end, profile.entry_time + residual_window)
            ),
            baseline_entry_speed_mps=float(profile.entry_speed_mps),
            trajectory_earliest_entry_time=float(profile.entry_time),
        )
        recovered_ids.append(vehicle_id)
        if recovery_audit is not None:
            recovery_audit[vehicle_id] = {
                "reason": "recovered",
                "entry_time": float(profile.entry_time),
                "entry_speed_mps": float(profile.entry_speed_mps),
            }

    recovered = frozenset(recovered_ids)
    physical_order = {
        slot.vehicle_id: index for index, slot in enumerate(physical_efss.slots)
    }
    ordered_slots = tuple(
        sorted(
            slot_by_id.values(),
            key=lambda slot: (
                physical_order.get(slot.vehicle_id, len(physical_order)),
                slot.earliest_entry_time,
                slot.vehicle_id,
            ),
        )
    )
    rejections = tuple(
        rejection
        for rejection in trajectory_efss.rejections
        if rejection.vehicle_id not in recovered
    )
    return (
        replace(trajectory_efss, slots=ordered_slots, rejections=rejections),
        tuple(recovered_ids),
        tuple(resolved_upstream_ids),
    )


def _sumo_efss_vehicle_speed_caps(
    libsumo: Any | None,
    efss: EFSSResult,
    movement_speed_caps: Mapping[str, float],
    *,
    physical_curvature_movement_ids: AbstractSet[str] = frozenset(),
) -> dict[str, float]:
    """Combine driver preference with network or physical movement bounds."""

    if libsumo is None or not hasattr(libsumo, "vehicle"):
        return {}
    result: dict[str, float] = {}
    for slot in efss.slots:
        movement_cap = movement_speed_caps.get(slot.movement_id)
        if movement_cap is None:
            continue
        try:
            speed_factor = float(libsumo.vehicle.getSpeedFactor(slot.vehicle_id))
            maximum_speed = float(libsumo.vehicle.getMaxSpeed(slot.vehicle_id))
        except Exception:
            continue
        if not (
            np.isfinite(speed_factor)
            and speed_factor > 0.0
            and np.isfinite(maximum_speed)
            and maximum_speed > 0.0
        ):
            continue
        if slot.movement_id in physical_curvature_movement_ids:
            result[slot.vehicle_id] = min(
                float(movement_cap),
                maximum_speed * speed_factor,
                maximum_speed,
            )
        else:
            result[slot.vehicle_id] = min(
                float(movement_cap) * speed_factor,
                maximum_speed,
            )
    return result


def _sumo_native_hdv_priority_relations(
    libsumo: Any | None,
    *,
    states: Mapping[str, VehicleState],
    detection_distance_m: float,
    movement_map: Mapping[str, Any] | None = None,
) -> _NativeHDVPriorityRelations:
    """Read pair-local HDV/ICV priority from both approaches.

    ``getJunctionFoes`` is relative to the queried vehicle's next junction.
    An ICV may still be separated from the target junction by connector edges
    while an HDV is already at its stop line, so querying only the ICV silently
    misses SUMO's explicit HDV-yields response bits.
    """

    if detection_distance_m <= 0.0:
        return _NativeHDVPriorityRelations()

    def within_detection_range(state: VehicleState) -> bool:
        if state.inside_target_junction:
            return True
        distance = getattr(state, "distance_to_stop_line", None)
        # Synthetic tests and partial observations without a distance remain
        # fail-closed. A real finite state beyond the roadside perception
        # boundary must not become a current junction-priority blocker merely
        # because SUMO exposes it through a long upstream route continuation.
        if distance is None:
            return True
        try:
            value = float(distance)
        except (TypeError, ValueError):
            return True
        return bool(not math.isfinite(value) or value <= detection_distance_m + 1.0e-9)

    priority_states = {
        vehicle_id: state
        for vehicle_id, state in states.items()
        if within_detection_range(state)
    }
    hdv_ids = {
        vehicle_id
        for vehicle_id, state in priority_states.items()
        if state.vehicle_type == "HDV"
    }
    observed_icv_ids: set[str] = set()
    foe_pairs: set[tuple[str, str]] = set()
    icv_ids = {
        vehicle_id
        for vehicle_id, state in priority_states.items()
        if state.vehicle_type == "ICV" and not state.inside_target_junction
    }
    hdv_yield_evidence: set[tuple[str, str]] = set()
    icv_yield_evidence: set[tuple[str, str]] = set()
    observed_hdv_link_ids: set[str] = set()
    explicitly_closed_hdv_ids: set[str] = set()
    observed_icv_link_ids: set[str] = set()
    explicitly_open_icv_ids: set[str] = set()
    explicitly_clear_icv_ids: set[str] = set()

    def record(
        pair: tuple[str, str], *, hdv_must_respond: bool, icv_must_respond: bool
    ) -> None:
        foe_pairs.add(pair)
        observed_icv_ids.add(pair[1])
        if hdv_must_respond and not icv_must_respond:
            hdv_yield_evidence.add(pair)
        elif icv_must_respond and not hdv_must_respond:
            icv_yield_evidence.add(pair)

    for icv_id, state in priority_states.items():
        if state.vehicle_type != "ICV" or state.inside_target_junction:
            continue
        if libsumo is None:
            continue
        link_status = _sumo_next_link_status(libsumo, icv_id)
        if link_status is not None:
            link_open, link_has_foe = link_status
            observed_icv_link_ids.add(icv_id)
            if link_open:
                explicitly_open_icv_ids.add(icv_id)
                if link_has_foe is False:
                    explicitly_clear_icv_ids.add(icv_id)
        try:
            foes = libsumo.vehicle.getJunctionFoes(icv_id, float(detection_distance_m))
        except Exception:
            continue
        observed_icv_ids.add(icv_id)
        for foe in foes:
            try:
                foe_id = str(foe[0])
                ego_must_respond = bool(foe[7])
                foe_must_respond = bool(foe[8])
            except (IndexError, TypeError):
                continue
            if foe_id not in hdv_ids:
                continue
            pair = (foe_id, icv_id)
            record(
                pair,
                hdv_must_respond=foe_must_respond,
                icv_must_respond=ego_must_respond,
            )
    for hdv_id in hdv_ids:
        if libsumo is None:
            continue
        link_status = _sumo_next_link_status(libsumo, hdv_id)
        if link_status is not None:
            link_open, _link_has_foe = link_status
            observed_hdv_link_ids.add(hdv_id)
            if not link_open:
                explicitly_closed_hdv_ids.add(hdv_id)
        try:
            foes = libsumo.vehicle.getJunctionFoes(hdv_id, float(detection_distance_m))
        except Exception:
            continue
        for foe in foes:
            try:
                foe_id = str(foe[0])
                ego_must_respond = bool(foe[7])
                foe_must_respond = bool(foe[8])
            except (IndexError, TypeError):
                continue
            if foe_id not in icv_ids:
                continue
            record(
                (hdv_id, foe_id),
                hdv_must_respond=ego_must_respond,
                icv_must_respond=foe_must_respond,
            )
    # Exact contradictory evidence, missing response bits, and mutual response
    # remain fail-closed. Only an uncontested SUMO HDV-yields relation may make
    # that HDV window nonblocking for the corresponding ICV.
    exact_hdv_yield_pairs = hdv_yield_evidence - icv_yield_evidence
    exact_icv_yield_pairs = icv_yield_evidence - hdv_yield_evidence
    static_hdv_yield_candidates = _sumo_static_hdv_yield_pairs(
        states=priority_states,
        movement_map=movement_map,
    )
    static_icv_yield_candidates = _sumo_static_icv_yield_pairs(
        states=priority_states,
        movement_map=movement_map,
    )
    # Vehicle-level response bits are dynamic and always outrank the static
    # request matrix. Static priority fills only the far-range observation gap.
    static_fallback_hdv_yield_pairs = static_hdv_yield_candidates - foe_pairs
    static_fallback_icv_yield_pairs = static_icv_yield_candidates - foe_pairs
    hdv_yield_pairs = exact_hdv_yield_pairs | static_fallback_hdv_yield_pairs
    icv_yield_pairs = (
        foe_pairs - exact_hdv_yield_pairs
    ) | static_fallback_icv_yield_pairs
    return _NativeHDVPriorityRelations(
        observed_icv_ids=frozenset(observed_icv_ids),
        foe_pairs=frozenset(foe_pairs),
        hdv_yield_pairs=frozenset(hdv_yield_pairs),
        icv_yield_pairs=frozenset(icv_yield_pairs),
        exact_hdv_yield_pairs=frozenset(exact_hdv_yield_pairs),
        exact_icv_yield_pairs=frozenset(exact_icv_yield_pairs),
        static_fallback_hdv_yield_pairs=frozenset(static_fallback_hdv_yield_pairs),
        static_fallback_icv_yield_pairs=frozenset(static_fallback_icv_yield_pairs),
        observed_hdv_link_ids=frozenset(observed_hdv_link_ids),
        explicitly_closed_hdv_ids=frozenset(explicitly_closed_hdv_ids),
        observed_icv_link_ids=frozenset(observed_icv_link_ids),
        explicitly_open_icv_ids=frozenset(explicitly_open_icv_ids),
        explicitly_clear_icv_ids=frozenset(explicitly_clear_icv_ids),
    )


def _sumo_next_link_status(
    libsumo: Any, vehicle_id: str
) -> tuple[bool, bool | None] | None:
    """Return SUMO's explicit opened/foe state without guessing.

    An unsignalized priority vehicle can be statutorily first in one pair while
    SUMO is holding it for a different foe.  The closed connection is the only
    authoritative evidence used by the stopped-HDV handoff below; unavailable
    or malformed responses remain fail-closed.
    """

    try:
        links = libsumo.vehicle.getNextLinks(vehicle_id)
    except Exception:
        return None
    if not links:
        return None
    link = links[0]
    opened: bool | None = None
    has_foe: bool | None = None
    for name in ("isOpen", "opened"):
        if hasattr(link, name):
            opened = bool(getattr(link, name))
            break
    for name in ("hasFoe", "foe"):
        if hasattr(link, name):
            has_foe = bool(getattr(link, name))
            break
    if isinstance(link, Mapping):
        for name in ("isOpen", "opened", "open"):
            if name in link:
                opened = bool(link[name])
                break
        for name in ("hasFoe", "foe"):
            if name in link:
                has_foe = bool(link[name])
                break
    if opened is None:
        try:
            # Both TraCI's decoder and libsumo 1.27 return
            # (lane, priority, opened, foe, via, state, direction, length).
            # Older test doubles followed the stale public type docstring
            # (lane, via, priority, opened, foe, ...). Distinguish the two by
            # the second field instead of interpreting ``foe`` as ``opened``.
            legacy_via_second = isinstance(link[1], str)
            opened = bool(link[3] if legacy_via_second else link[2])
        except (IndexError, TypeError):
            return None
    if has_foe is None:
        try:
            legacy_via_second = isinstance(link[1], str)
            has_foe = bool(link[4] if legacy_via_second else link[3])
        except (IndexError, TypeError):
            has_foe = None
    return opened, has_foe


def _sumo_next_link_open(libsumo: Any, vehicle_id: str) -> bool | None:
    status = _sumo_next_link_status(libsumo, vehicle_id)
    if status is None:
        return None
    return status[0]


def _sumo_static_hdv_yield_pairs(
    *,
    states: Mapping[str, VehicleState],
    movement_map: Mapping[str, Any] | None,
) -> frozenset[tuple[str, str]]:
    """Resolve far-range HDV yields from the verified SUMO network contract."""

    if movement_map is None:
        return frozenset()
    contract = movement_map.get("sumo_priority_contract")
    if (
        not isinstance(contract, Mapping)
        or contract.get("schema_version") != "sumo_movement_priority_contract_v1"
        or contract.get("source") != "sumo_junction_request_response_matrix"
        or str(contract.get("junction_id")) != str(movement_map.get("sumo_junction_id"))
    ):
        return frozenset()
    known_movements = {
        str(movement.get("movement"))
        for movement in movement_map.get("movements", ())
        if isinstance(movement, Mapping) and movement.get("connectivity_verified")
    }
    relations: set[tuple[str, str]] = set()
    for item in contract.get("priority_relations", ()):
        if not isinstance(item, Mapping):
            continue
        priority = str(item.get("priority_movement", ""))
        yielding = str(item.get("yielding_movement", ""))
        if priority in known_movements and yielding in known_movements:
            relations.add((priority, yielding))
    # A malformed bidirectional relation is ambiguous and therefore unusable.
    relations = {
        relation
        for relation in relations
        if (relation[1], relation[0]) not in relations
    }
    hdvs = {
        vehicle_id: state
        for vehicle_id, state in states.items()
        if state.vehicle_type == "HDV"
    }
    icvs = {
        vehicle_id: state
        for vehicle_id, state in states.items()
        if state.vehicle_type == "ICV" and not state.inside_target_junction
    }
    return frozenset(
        (hdv_id, icv_id)
        for hdv_id, hdv in hdvs.items()
        for icv_id, icv in icvs.items()
        if (str(icv.movement_id), str(hdv.movement_id)) in relations
    )


def _sumo_static_icv_yield_pairs(
    *,
    states: Mapping[str, VehicleState],
    movement_map: Mapping[str, Any] | None,
) -> frozenset[tuple[str, str]]:
    """Resolve far-range ICV yields from the verified SUMO network contract."""

    if movement_map is None:
        return frozenset()
    contract = movement_map.get("sumo_priority_contract")
    if (
        not isinstance(contract, Mapping)
        or contract.get("schema_version") != "sumo_movement_priority_contract_v1"
        or contract.get("source") != "sumo_junction_request_response_matrix"
        or str(contract.get("junction_id")) != str(movement_map.get("sumo_junction_id"))
    ):
        return frozenset()
    known_movements = {
        str(movement.get("movement"))
        for movement in movement_map.get("movements", ())
        if isinstance(movement, Mapping) and movement.get("connectivity_verified")
    }
    relations = {
        (str(item.get("priority_movement", "")), str(item.get("yielding_movement", "")))
        for item in contract.get("priority_relations", ())
        if isinstance(item, Mapping)
        and str(item.get("priority_movement", "")) in known_movements
        and str(item.get("yielding_movement", "")) in known_movements
    }
    relations = {
        relation
        for relation in relations
        if (relation[1], relation[0]) not in relations
    }
    hdvs = {
        vehicle_id: state
        for vehicle_id, state in states.items()
        if state.vehicle_type == "HDV"
    }
    icvs = {
        vehicle_id: state
        for vehicle_id, state in states.items()
        if state.vehicle_type == "ICV" and not state.inside_target_junction
    }
    return frozenset(
        (hdv_id, icv_id)
        for hdv_id, hdv in hdvs.items()
        for icv_id, icv in icvs.items()
        if (str(hdv.movement_id), str(icv.movement_id)) in relations
    )


def _v39_native_icv_priority_tie_precedence_pairs(
    requests: Sequence[ICVRequest],
    action: ResidualCoordinationAction,
    *,
    movement_map: Mapping[str, Any] | None,
    reservation_manager: SpatiotemporalReservationManager,
    simulation_time: float,
    maximum_priority_arrival_lag_seconds: float,
    actor_override_margin: float,
    service_order_protection_age_seconds: float,
    service_order_protection_distance_m: float,
    turn_hierarchy_only: bool = False,
    service_order_priority_vehicle_ids: AbstractSet[str] = frozenset(),
) -> frozenset[tuple[str, str]]:
    """Use SUMO right-of-way as the residual policy's close-arrival baseline.

    Connected vehicles may be reordered by the roadside controller, so the
    native movement priority is not an unconditional legal constraint. It is
    nevertheless the strongest available counterfactual for two unserved ICVs
    that reach a conflict at nearly the same time. Ignoring it lets a tiny
    Actor rank difference swap an entire native service opportunity: the
    selected ICV then waits for the same HDV stream and the displaced ICV can
    lose the following gap as well.

    The relation is deliberately only a tie break. A materially earlier
    yielding movement, a sufficiently strong Actor preference, or an existing
    service-debt claim remains free to override the native order. The ST graph
    still proves all lane/PET constraints after this preference is applied.
    """

    values = (
        float(simulation_time),
        float(maximum_priority_arrival_lag_seconds),
        float(actor_override_margin),
        float(service_order_protection_age_seconds),
        float(service_order_protection_distance_m),
    )
    if (
        not all(math.isfinite(value) for value in values)
        or values[0] < 0.0
        or values[1] < 0.0
        or not 0.0 <= values[2] <= 1.0
        or values[3] <= 0.0
        or values[4] < 0.0
    ):
        raise ValueError("v108 native-ICV priority tie bounds are invalid.")
    if movement_map is None:
        return frozenset()
    contract = movement_map.get("sumo_priority_contract")
    if (
        not isinstance(contract, Mapping)
        or contract.get("schema_version") != "sumo_movement_priority_contract_v1"
        or contract.get("source") != "sumo_junction_request_response_matrix"
        or str(contract.get("junction_id"))
        != str(movement_map.get("sumo_junction_id"))
    ):
        return frozenset()
    known_movements = {
        str(movement.get("movement"))
        for movement in movement_map.get("movements", ())
        if isinstance(movement, Mapping) and movement.get("connectivity_verified")
    }
    movement_relations = {
        (str(item.get("priority_movement", "")), str(item.get("yielding_movement", "")))
        for item in contract.get("priority_relations", ())
        if isinstance(item, Mapping)
        and str(item.get("priority_movement", "")) in known_movements
        and str(item.get("yielding_movement", "")) in known_movements
    }
    movement_relations = {
        relation
        for relation in movement_relations
        if (relation[1], relation[0]) not in movement_relations
    }
    if not movement_relations:
        return frozenset()
    turn_by_movement = {
        str(movement.get("movement")): str(movement.get("turn", "")).upper()
        for movement in movement_map.get("movements", ())
        if isinstance(movement, Mapping)
    }

    request_by_id = {
        request.vehicle_id: request
        for request in requests
        if request.downstream_available and not request.inside_conflict_zone
    }
    priority_by_id = {
        intent.vehicle_id: float(intent.service_priority)
        for intent in action.intents
        if intent.vehicle_id in request_by_id
    }
    eligible_ids = set(request_by_id) & set(priority_by_id)
    protected_ids = frozenset(service_order_priority_vehicle_ids)

    def hard_service_protected(request: ICVRequest) -> bool:
        service_age = request.service_age_at(values[0])
        return bool(
            request.waiting_time >= values[3] - 1.0e-9
            or (
                request.distance_to_stop_line <= values[4] + 1.0e-9
                and service_age >= values[3] - 1.0e-9
            )
            or (
                # A forecast-driven rollback removes optional Actor delay, but
                # is not by itself a permanent cross-approach service right.
                # Otherwise one early technical replan can defeat SUMO's
                # native close-arrival order for the rest of the approach and
                # transfer an entire traffic gap to a left turn.  Promote the
                # rollback claim to hard precedence only after it has aged
                # into real service debt.  PET/ST-graph constraints remain
                # authoritative in both cases.
                request.vehicle_id in protected_ids
                and service_age >= values[3] - 1.0e-9
            )
        )

    pairs: set[tuple[str, str]] = set()
    for priority_id in eligible_ids:
        priority_request = request_by_id[priority_id]
        for yielding_id in eligible_ids.difference({priority_id}):
            yielding_request = request_by_id[yielding_id]
            if (
                (
                    str(priority_request.movement_id),
                    str(yielding_request.movement_id),
                )
                not in movement_relations
                or not reservation_manager.movements_conflict(
                    priority_request.movement_id,
                    yielding_request.movement_id,
                )
            ):
                continue
            if turn_hierarchy_only and not (
                turn_by_movement.get(str(yielding_request.movement_id)) == "L"
                and turn_by_movement.get(str(priority_request.movement_id)) != "L"
            ):
                continue
            priority_arrival = max(
                values[0], float(priority_request.estimated_arrival_time)
            )
            yielding_arrival = max(
                values[0], float(yielding_request.estimated_arrival_time)
            )
            if priority_arrival > yielding_arrival + values[1] + 1.0e-9:
                continue
            # A soft learned/service preference must not reverse an already
            # physical native order at the junction mouth. Doing so holds the
            # rolling priority ICV for a stopped contender, after which the
            # next HDV stream can strand the displaced vehicle for an entire
            # cycle. This is a commitment boundary, not a global restoration
            # of native priority: outside the shared near-line region the
            # Actor and service-debt rules remain free to reorder the pair.
            physical_native_order_locked = bool(
                priority_request.distance_to_stop_line
                <= values[4] + 1.0e-9
                and yielding_request.distance_to_stop_line
                <= values[4] + 1.0e-9
                and priority_request.speed > 0.1 + 1.0e-9
            )
            if (
                hard_service_protected(yielding_request)
                and not physical_native_order_locked
            ):
                continue
            if (
                priority_by_id[yielding_id]
                >= priority_by_id[priority_id] + values[2] - 1.0e-9
                and not physical_native_order_locked
            ):
                continue
            pairs.add((priority_id, yielding_id))
    return frozenset(pairs)


def _v39_native_icv_priority_replan_vehicle_ids(
    precedence_pairs: AbstractSet[tuple[str, str]],
    *,
    accepted_passages: Mapping[str, PreparedResidualPassage],
    committed_vehicle_ids: AbstractSet[str],
) -> frozenset[str]:
    """Reopen a reversible yielding slot when a priority contender appears."""

    committed = frozenset(committed_vehicle_ids)
    reopen: set[str] = set()
    for priority_id, yielding_id in precedence_pairs:
        yielding = accepted_passages.get(yielding_id)
        if yielding is None or yielding_id in committed:
            continue
        priority = accepted_passages.get(priority_id)
        if priority_id in committed:
            continue
        if priority is None or (
            float(priority.entry_time) > float(yielding.entry_time) + 1.0e-9
        ):
            reopen.update((priority_id, yielding_id))
    return frozenset(reopen)


def _v39_kinetic_progress_precedence_pairs(
    requests: Sequence[ICVRequest],
    action: ResidualCoordinationAction,
    *,
    reservation_manager: SpatiotemporalReservationManager,
    simulation_time: float,
    native_progress_vehicle_ids: AbstractSet[str],
    transaction_locked_vehicle_ids: AbstractSet[str] = frozenset(),
    committed_vehicle_ids: AbstractSet[str] = frozenset(),
    existing_precedence_pairs: AbstractSet[tuple[str, str]] = frozenset(),
    comfortable_deceleration_mps2: float = 2.8,
    stop_line_buffer_m: float = 0.5,
    minimum_progress_speed_mps: float = 10.0,
    minimum_speed_advantage_mps: float = 4.0,
    maximum_arrival_lag_seconds: float = 2.0,
    maximum_stopping_margin_m: float = 15.0,
    maximum_yielding_wait_seconds: float = 0.5,
    maximum_actor_priority_disadvantage: float = 0.12,
    service_order_protection_age_seconds: float = 4.0,
    service_order_protection_distance_m: float = 3.0,
) -> frozenset[tuple[str, str]]:
    """Protect a rolling ICV from an avoidable full stop in a close tie.

    The Actor remains the normal service-order authority.  This pair-local
    preference applies only when its choice would brake a materially faster
    SUMO-progressing ICV near the comfortable stopping boundary for a slower,
    still-reversible ICV with a nearly identical natural arrival.  The result
    is only an ST-graph ordering edge: every fixed occupancy, trajectory
    feasibility check, TTC shield, and PET constraint remains authoritative.
    """

    values = (
        float(simulation_time),
        float(comfortable_deceleration_mps2),
        float(stop_line_buffer_m),
        float(minimum_progress_speed_mps),
        float(minimum_speed_advantage_mps),
        float(maximum_arrival_lag_seconds),
        float(maximum_stopping_margin_m),
        float(maximum_yielding_wait_seconds),
        float(maximum_actor_priority_disadvantage),
        float(service_order_protection_age_seconds),
        float(service_order_protection_distance_m),
    )
    if (
        not all(math.isfinite(value) for value in values)
        or values[0] < 0.0
        or values[1] <= 0.0
        or min(values[2:]) < 0.0
        or values[8] > 1.0
        or values[9] <= 0.0
    ):
        raise ValueError("v124 kinetic-progress precedence bounds are invalid.")

    intent_by_id = {
        intent.vehicle_id: intent
        for intent in action.intents
    }
    unavailable = frozenset(transaction_locked_vehicle_ids) | frozenset(
        committed_vehicle_ids
    )
    request_by_id = {
        request.vehicle_id: request
        for request in requests
        if request.vehicle_id in intent_by_id
        and request.vehicle_id not in unavailable
        and request.downstream_available
        and not request.inside_conflict_zone
    }
    native_progress_ids = frozenset(native_progress_vehicle_ids)
    edges = set(existing_precedence_pairs)
    selected: set[tuple[str, str]] = set()

    def stopping_margin(request: ICVRequest) -> float:
        return (
            float(request.distance_to_stop_line)
            - values[2]
            - float(request.speed) ** 2 / (2.0 * values[1])
        )

    def service_protected(request: ICVRequest) -> bool:
        return bool(
            request.waiting_time >= values[9] - 1.0e-9
            or (
                request.distance_to_stop_line <= values[10] + 1.0e-9
                and request.service_age_at(values[0]) >= values[9] - 1.0e-9
            )
        )

    def would_create_cycle(priority_id: str, yielding_id: str) -> bool:
        adjacency: dict[str, set[str]] = {}
        for left, right in edges | selected:
            adjacency.setdefault(left, set()).add(right)
        pending = [yielding_id]
        visited: set[str] = set()
        while pending:
            current = pending.pop()
            if current == priority_id:
                return True
            if current in visited:
                continue
            visited.add(current)
            pending.extend(adjacency.get(current, ()))
        return False

    for progress in sorted(request_by_id.values(), key=lambda item: item.vehicle_id):
        if (
            progress.vehicle_id not in native_progress_ids
            or float(progress.speed) < values[3] - 1.0e-9
            or float(progress.waiting_time) > values[7] + 1.0e-9
        ):
            continue
        progress_margin = stopping_margin(progress)
        if progress_margin < -1.0e-9 or progress_margin > values[6] + 1.0e-9:
            continue
        progress_priority = float(
            intent_by_id[progress.vehicle_id].service_priority
        )
        for yielding in sorted(
            request_by_id.values(), key=lambda item: item.vehicle_id
        ):
            if yielding.vehicle_id == progress.vehicle_id:
                continue
            if (
                float(progress.speed)
                < float(yielding.speed) + values[4] - 1.0e-9
                or float(yielding.waiting_time) > values[7] + 1.0e-9
                or service_protected(yielding)
                or stopping_margin(yielding) < -1.0e-9
                or float(progress.estimated_arrival_time)
                > float(yielding.estimated_arrival_time) + values[5] + 1.0e-9
                or float(intent_by_id[yielding.vehicle_id].service_priority)
                > progress_priority + values[8] + 1.0e-9
                or not reservation_manager.movements_conflict(
                    progress.movement_id, yielding.movement_id
                )
            ):
                continue
            pair = (progress.vehicle_id, yielding.vehicle_id)
            if (
                (yielding.vehicle_id, progress.vehicle_id) in edges
                or would_create_cycle(*pair)
            ):
                continue
            selected.add(pair)
    return frozenset(selected)


def _v39_bounded_work_conserving_precedence_pairs(
    requests: Sequence[ICVRequest],
    action: ResidualCoordinationAction,
    *,
    efss_by_vehicle: Mapping[str, Any],
    state_by_vehicle: Mapping[str, VehicleState],
    reservation_manager: SpatiotemporalReservationManager,
    simulation_time: float,
    rollback_count_by_vehicle: Mapping[str, int],
    rollback_service_priority_vehicle_ids: AbstractSet[str],
    transaction_locked_vehicle_ids: AbstractSet[str] = frozenset(),
    committed_vehicle_ids: AbstractSet[str] = frozenset(),
    used_claimant_vehicle_ids: AbstractSet[str] = frozenset(),
    eligible_claimant_vehicle_ids: AbstractSet[str] | None = None,
    existing_precedence_pairs: AbstractSet[tuple[str, str]] = frozenset(),
    minimum_claimant_wait_seconds: float = 4.0,
    minimum_claimant_rollback_count: int = 3,
    maximum_claimant_speed_mps: float = 0.1,
    maximum_claimant_distance_m: float = 1.5,
    minimum_claimant_efss_delay_seconds: float = 1.0,
    minimum_candidate_speed_mps: float = 4.0,
    maximum_candidate_wait_seconds: float = 0.5,
    maximum_candidate_efss_delay_seconds: float = 0.2,
    maximum_candidate_arrival_horizon_seconds: float = 10.0,
    minimum_actor_priority_advantage: float = 0.02,
    maximum_candidate_rollback_count: int = 0,
    rejection_audit: list[dict[str, object]] | None = None,
) -> frozenset[tuple[str, str]]:
    """Let one executable rolling ICV use a gap an unstable claim cannot use.

    A stopped ICV keeps its service debt after a forecast-driven rollback, but
    that relative claim is not proof that its next absolute slot can execute.
    When the same claim has failed repeatedly and its current EFSS is delayed
    by external traffic, serialising a physically unblocked rolling ICV behind
    it wastes the rolling vehicle's native gap without serving the claimant.

    This helper restores the learned Actor order for exactly one such rolling
    contender.  The caller latches the claimant after a successful atomic
    transaction, so a stream of younger vehicles cannot repeatedly leapfrog
    it.  The resulting pair is still only an ordering edge: the ST graph, PET,
    lane order, transaction locks, and live shields remain authoritative.
    """

    numeric_values = (
        float(simulation_time),
        float(minimum_claimant_wait_seconds),
        float(maximum_claimant_speed_mps),
        float(maximum_claimant_distance_m),
        float(minimum_claimant_efss_delay_seconds),
        float(minimum_candidate_speed_mps),
        float(maximum_candidate_wait_seconds),
        float(maximum_candidate_efss_delay_seconds),
        float(maximum_candidate_arrival_horizon_seconds),
        float(minimum_actor_priority_advantage),
    )
    if (
        not all(math.isfinite(value) for value in numeric_values)
        or numeric_values[0] < 0.0
        or min(numeric_values[1:]) < 0.0
        or int(minimum_claimant_rollback_count) <= 0
        or int(maximum_candidate_rollback_count) < 0
        or numeric_values[-1] > 1.0
    ):
        raise ValueError("v112 work-conserving bypass bounds are invalid.")

    request_by_id = {
        request.vehicle_id: request
        for request in requests
        if request.downstream_available and not request.inside_conflict_zone
    }
    intent_by_id = {
        intent.vehicle_id: intent
        for intent in action.intents
        if intent.vehicle_id in request_by_id
    }
    active_ids = set(request_by_id) & set(intent_by_id) & set(efss_by_vehicle)
    locked_ids = frozenset(transaction_locked_vehicle_ids) | frozenset(
        committed_vehicle_ids
    )
    service_ids = frozenset(rollback_service_priority_vehicle_ids)
    used_claimants = frozenset(used_claimant_vehicle_ids)
    eligible_claimants = (
        None
        if eligible_claimant_vehicle_ids is None
        else frozenset(eligible_claimant_vehicle_ids)
    )
    existing = frozenset(existing_precedence_pairs)

    claimants: list[str] = []
    for claimant_id in active_ids:
        request = request_by_id[claimant_id]
        state = state_by_vehicle.get(claimant_id)
        slot = efss_by_vehicle[claimant_id]
        claimant_rejections: list[str] = []
        if eligible_claimants is not None and claimant_id not in eligible_claimants:
            claimant_rejections.append("unverified_parallel_lane_blockage")
        if claimant_id not in service_ids:
            claimant_rejections.append("not_service_priority")
        if claimant_id in used_claimants:
            claimant_rejections.append("bypass_budget_or_active_token")
        if claimant_id in locked_ids:
            claimant_rejections.append("transaction_locked")
        if state is None:
            claimant_rejections.append("missing_state")
        else:
            if state.inside_target_junction:
                claimant_rejections.append("inside_junction")
            if state.distance_to_stop_line is None:
                claimant_rejections.append("missing_distance")
            if (
                int(rollback_count_by_vehicle.get(claimant_id, 0))
                < int(minimum_claimant_rollback_count)
            ):
                claimant_rejections.append("insufficient_rollbacks")
            if (
                max(float(request.waiting_time), float(state.waiting_time))
                + 1.0e-9
                < numeric_values[1]
            ):
                claimant_rejections.append("insufficient_wait")
            if max(0.0, float(state.speed)) > numeric_values[2] + 1.0e-9:
                claimant_rejections.append("still_moving")
            if (
                state.distance_to_stop_line is not None
                and max(0.0, float(state.distance_to_stop_line))
                > numeric_values[3] + 1.0e-9
            ):
                claimant_rejections.append("too_far_from_stopline")
        if (
            float(slot.earliest_entry_time)
            < float(slot.natural_entry_time) + numeric_values[4] - 1.0e-9
        ):
            claimant_rejections.append("insufficient_efss_delay")
        if claimant_rejections:
            if rejection_audit is not None and len(rejection_audit) < 512:
                rejection_audit.append(
                    {
                        "simulation_time": numeric_values[0],
                        "role": "claimant",
                        "vehicle_id": claimant_id,
                        "reasons": claimant_rejections,
                    }
                )
            continue
        claimants.append(claimant_id)

    selected_pairs: set[tuple[str, str]] = set()
    selected_candidates: set[str] = set()
    for claimant_id in sorted(
        claimants,
        key=lambda vehicle_id: (
            -max(
                float(request_by_id[vehicle_id].waiting_time),
                float(state_by_vehicle[vehicle_id].waiting_time),
            ),
            -int(rollback_count_by_vehicle.get(vehicle_id, 0)),
            float(request_by_id[vehicle_id].request_time),
            vehicle_id,
        ),
    ):
        claimant = request_by_id[claimant_id]
        claimant_priority = float(intent_by_id[claimant_id].service_priority)
        candidates: list[str] = []
        for candidate_id in active_ids.difference({claimant_id}):
            candidate = request_by_id[candidate_id]
            candidate_state = state_by_vehicle.get(candidate_id)
            candidate_slot = efss_by_vehicle[candidate_id]
            candidate_rejections: list[str] = []
            if candidate_id in selected_candidates:
                candidate_rejections.append("already_selected")
            if candidate_id in locked_ids:
                candidate_rejections.append("transaction_locked")
            if candidate_state is None:
                candidate_rejections.append("missing_state")
            else:
                if candidate_state.inside_target_junction:
                    candidate_rejections.append("inside_junction")
                if candidate_state.distance_to_stop_line is None:
                    candidate_rejections.append("missing_distance")
                if (
                    max(0.0, float(candidate_state.speed)) + 1.0e-9
                    < numeric_values[5]
                ):
                    candidate_rejections.append("too_slow")
                if (
                    max(
                        float(candidate.waiting_time),
                        float(candidate_state.waiting_time),
                    )
                    > numeric_values[6] + 1.0e-9
                ):
                    candidate_rejections.append("candidate_waiting")
            if (
                int(rollback_count_by_vehicle.get(candidate_id, 0))
                > int(maximum_candidate_rollback_count)
            ):
                candidate_rejections.append("too_many_rollbacks")
            if (
                float(candidate.request_time)
                <= float(claimant.request_time) + 1.0e-9
            ):
                candidate_rejections.append("not_younger")
            if bool(candidate_slot.requires_stop):
                candidate_rejections.append("requires_stop")
            if (
                float(candidate_slot.earliest_entry_time)
                > float(candidate_slot.natural_entry_time)
                + numeric_values[7]
                + 1.0e-9
            ):
                candidate_rejections.append("candidate_efss_delayed")
            if (
                float(candidate_slot.natural_entry_time)
                > numeric_values[0] + numeric_values[8] + 1.0e-9
            ):
                candidate_rejections.append("outside_arrival_horizon")
            if (
                float(intent_by_id[candidate_id].service_priority)
                < claimant_priority + numeric_values[9] - 1.0e-9
            ):
                candidate_rejections.append("actor_priority_insufficient")
            if reservation_manager.same_entry_stream(
                claimant.movement_id,
                claimant.lane_id,
                candidate.movement_id,
                candidate.lane_id,
            ):
                candidate_rejections.append("same_entry_stream")
            if not reservation_manager.movements_conflict(
                claimant.movement_id, candidate.movement_id
            ):
                candidate_rejections.append("nonconflicting_movement")
            if (claimant_id, candidate_id) in existing:
                candidate_rejections.append("reverse_precedence_exists")
            if candidate_rejections:
                if rejection_audit is not None and len(rejection_audit) < 512:
                    rejection_audit.append(
                        {
                            "simulation_time": numeric_values[0],
                            "role": "candidate",
                            "vehicle_id": candidate_id,
                            "claimant_vehicle_id": claimant_id,
                            "reasons": candidate_rejections,
                        }
                    )
                continue
            candidates.append(candidate_id)
        if not candidates:
            continue
        selected = min(
            candidates,
            key=lambda vehicle_id: (
                float(efss_by_vehicle[vehicle_id].natural_entry_time),
                -float(intent_by_id[vehicle_id].service_priority),
                float(request_by_id[vehicle_id].request_time),
                vehicle_id,
            ),
        )
        selected_pairs.add((selected, claimant_id))
        selected_candidates.add(selected)
    return frozenset(selected_pairs)


def _inside_hdv_priority_nonblocking_icv_ids(
    *,
    hdv_id: str,
    native_hdv_yield_pairs: AbstractSet[tuple[str, str]],
    exact_hdv_yield_pairs: AbstractSet[tuple[str, str]] = frozenset(),
    pair_conflict_occupancies: Mapping[str, Sequence[Any] | None],
    pair_has_downstream_merge: Mapping[str, bool] | None = None,
    control_interval_seconds: float,
) -> frozenset[str]:
    """Release an internal HDV only with measured pair-local clearance.

    SUMO's yield/response relation is a legal ordering observation made before
    entry.  It cannot prove that a moving HDV already inside the junction will
    stop before a later crossing or downstream merge point.  Therefore an exact
    yield flag may affect crossing-point scheduling only while there is enough
    time to revalidate it. A downstream merge is different: SUMO's junction
    response bit does not guarantee safe longitudinal insertion on the shared
    outgoing lane, so only measured pair-local clearance may release it.
    """

    interval = float(control_interval_seconds)
    if not math.isfinite(interval) or interval <= 0.0:
        raise ValueError("Inside-HDV priority interval must be finite and positive.")
    merge_by_icv = pair_has_downstream_merge or {}
    result: set[str] = set()
    for pair_hdv_id, icv_id in native_hdv_yield_pairs:
        if pair_hdv_id != hdv_id or icv_id not in pair_conflict_occupancies:
            continue
        occupancies = pair_conflict_occupancies[icv_id]
        if occupancies is None:
            continue
        if not occupancies:
            result.add(icv_id)
            continue
        pair = (hdv_id, icv_id)
        if pair not in exact_hdv_yield_pairs or merge_by_icv.get(icv_id, False):
            continue
        try:
            earliest_occupancy = min(float(row.entry_time) for row in occupancies)
        except (AttributeError, TypeError, ValueError):
            continue
        if (
            math.isfinite(earliest_occupancy)
            and earliest_occupancy > 2.0 * interval + 1.0e-9
        ):
            result.add(icv_id)
    return frozenset(result)


def _sumo_native_hdv_yield_pairs(
    libsumo: Any | None,
    *,
    states: Mapping[str, VehicleState],
    detection_distance_m: float,
    movement_map: Mapping[str, Any] | None = None,
) -> frozenset[tuple[str, str]]:
    """Return (HDV, ICV) pairs where SUMO requires only the HDV to respond.

    SUMO's junction-foe response bits encode the network's current statutory
    priority relation.  A yielded HDV remains under SUMO control and collision
    avoidance; this relation only prevents its naive rolling ETA window from
    recursively delaying the ICV that has priority over it.
    """

    return _sumo_native_hdv_priority_relations(
        libsumo,
        states=states,
        detection_distance_m=detection_distance_m,
        movement_map=movement_map,
    ).hdv_yield_pairs


@dataclass(frozen=True)
class V39RandomPolicyConfig:
    seed: int
    service_probability: float = 0.65
    efss_boundary_probability: float = 0.35
    denied_action_hold_seconds: float = 2.0
    residual_exploration_mode: str = "product_uniform"

    def __post_init__(self) -> None:
        if (
            self.seed < 0
            or not 0.0 < self.service_probability < 1.0
            or not 0.0 <= self.efss_boundary_probability <= 1.0
            or self.denied_action_hold_seconds <= 0.0
            or self.residual_exploration_mode
            not in {"product_uniform", "stratified_grid"}
        ):
            raise ValueError("v39 random policy configuration is invalid.")


class V39RandomPolicyBackend:
    """Unsupervised feasible-set exploration used only before an Actor exists."""

    def __init__(self, config: V39RandomPolicyConfig) -> None:
        self.config = config
        self.reset()

    def reset(self) -> None:
        self.rng = np.random.default_rng(self.config.seed)
        self.select_count = 0
        self.sampled_vehicle_count = 0
        self.efss_boundary_vehicle_count = 0
        self.denied_action_resample_count = 0
        self._action_by_vehicle: dict[str, np.ndarray] = {}
        self._sampled_at_by_vehicle: dict[str, float] = {}

    def select(
        self,
        encoding: V39SceneEncoding,
        *,
        active_slot_mask: np.ndarray,
        simulation_time: float,
    ) -> np.ndarray:
        now = float(simulation_time)
        maximum_icvs = len(active_slot_mask)
        slot_ids = tuple(encoding.icv_slot_vehicle_ids)
        if len(slot_ids) != maximum_icvs:
            raise ValueError("v39 random policy slot dimensions are inconsistent.")
        active = np.asarray(active_slot_mask, np.float32)
        active_ids = {
            vehicle_id
            for vehicle_id, is_active in zip(slot_ids, active, strict=True)
            if vehicle_id is not None and is_active > 0.5
        }
        self._action_by_vehicle = {
            vehicle_id: action
            for vehicle_id, action in self._action_by_vehicle.items()
            if vehicle_id in active_ids
        }
        self._sampled_at_by_vehicle = {
            vehicle_id: sampled_at
            for vehicle_id, sampled_at in self._sampled_at_by_vehicle.items()
            if vehicle_id in active_ids
        }
        rows = np.zeros((maximum_icvs, 4), np.float32)
        for slot, (vehicle_id, is_active) in enumerate(
            zip(slot_ids, active, strict=True)
        ):
            if vehicle_id is None or is_active <= 0.5:
                continue
            action = self._action_by_vehicle.get(vehicle_id)
            sampled_at = self._sampled_at_by_vehicle.get(vehicle_id, now)
            if (
                action is not None
                and action[0] < 0.5
                and now - sampled_at + 1.0e-9 >= self.config.denied_action_hold_seconds
            ):
                action = None
                self.denied_action_resample_count += 1
            if action is None:
                action = self._sample_vehicle_action()
                self._action_by_vehicle[vehicle_id] = action
                self._sampled_at_by_vehicle[vehicle_id] = now
            rows[slot] = action
        self.select_count += 1
        return rows.reshape(-1)

    def _sample_vehicle_action(self) -> np.ndarray:
        self.sampled_vehicle_count += 1
        if self.rng.random() < self.config.efss_boundary_probability:
            self.efss_boundary_vehicle_count += 1
            return np.asarray((1.0, self.rng.random(), 0.0, 0.0), np.float32)
        action = self.rng.random(4, dtype=np.float32)
        if self.config.residual_exploration_mode == "stratified_grid":
            # Cover the two-dimensional residual response surface instead of
            # repeatedly collapsing both fields toward zero. The seed phase
            # prevents every episode from visiting the same bins first.
            bins = ((0.0, 0.2), (0.2, 0.6), (0.6, 1.0))
            grid_index = (self.sampled_vehicle_count - 1 + self.config.seed) % 9
            delay_bin = bins[grid_index % 3]
            speed_bin = bins[grid_index // 3]
            action[2] = self.rng.uniform(*delay_bin)
            action[3] = self.rng.uniform(*speed_bin)
        else:
            # Keep full support while concentrating legacy exploration near
            # the earliest feasible slot.
            action[2:4] *= self.rng.random(2, dtype=np.float32)
        action[0] = (
            0.75 if self.rng.random() < self.config.service_probability else 0.25
        )
        return action

    def audit(self) -> Mapping[str, Any]:
        return {
            "policy": "persistent_feasible_set_exploration_without_teacher",
            "seed": self.config.seed,
            "service_probability": self.config.service_probability,
            "efss_boundary_probability": self.config.efss_boundary_probability,
            "denied_action_hold_seconds": self.config.denied_action_hold_seconds,
            "select_count": self.select_count,
            "sampled_vehicle_count": self.sampled_vehicle_count,
            "efss_boundary_vehicle_count": self.efss_boundary_vehicle_count,
            "denied_action_resample_count": self.denied_action_resample_count,
            "residual_exploration_distribution": (
                "stratified_low_mid_high_grid"
                if self.config.residual_exploration_mode == "stratified_grid"
                else "product_of_two_uniforms"
            ),
            "residual_exploration_mode": self.config.residual_exploration_mode,
            "temporally_persistent_per_vehicle_actions": True,
            "teacher_action_count": 0,
        }


@dataclass(frozen=True)
class _VehicleCommand:
    state: VehicleState
    control_mode: ControlMode
    target_speed_mps: float | None
    wait: bool
    safety_allowed: bool
    reason: str
    minimum_ttc_seconds: float | None
    minimum_pet_seconds: float | None
    junction_priority_override: bool


def _approach_is_physically_irreversible(
    state: VehicleState,
    *,
    braking_deceleration_mps2: float,
    minimum_moving_speed_mps: float = 0.1,
) -> bool:
    """Return whether the supplied braking bound cannot stop before the line.

    The trajectory stop-line buffer is intentionally absent here. It defines
    where a reversible approach should stage, not where a reservation becomes
    physically irrevocable. Reusing that buffer as a commitment margin caused
    slowly staging vehicles to become committed while still outside the
    junction, preventing rollback when an HDV forecast became real occupancy.
    """

    speed = max(0.0, float(state.speed))
    if speed <= minimum_moving_speed_mps:
        return False
    distance = max(0.0, float(state.distance_to_stop_line or 0.0))
    stopping_distance = (
        speed * speed / (2.0 * max(1.0, float(braking_deceleration_mps2)))
    )
    return distance <= stopping_distance + 1.0e-9


def _live_ttc_shield_required(
    state: VehicleState,
    *,
    live_ttc_seconds: float | None,
    ttc_floor_seconds: float,
    preview_seconds: float,
    comfortable_deceleration_mps2: float,
    stop_line_buffer_m: float,
) -> bool:
    """Activate the final shield while a comfortable stop is still reachable."""

    values = (
        float(ttc_floor_seconds),
        float(preview_seconds),
        float(comfortable_deceleration_mps2),
        float(stop_line_buffer_m),
    )
    if (
        live_ttc_seconds is None
        or not math.isfinite(float(live_ttc_seconds))
        or not all(math.isfinite(value) for value in values)
        or min(values[:3]) <= 0.0
        or values[3] < 0.0
        or float(live_ttc_seconds) + 1.0e-9 >= values[0]
    ):
        return False
    distance = max(0.0, float(state.distance_to_stop_line or 0.0))
    speed = max(0.0, float(state.speed))
    stopping_distance = speed * speed / (2.0 * values[2])
    activation_distance = stopping_distance + speed * values[1] + values[3]
    return bool(distance <= activation_distance + 1.0e-9)


def _passage_ready_for_transaction_lock(
    state: VehicleState,
    passage: PreparedResidualPassage,
    *,
    simulation_time: float,
    immediate_commitment_distance_m: float,
    transaction_lock_horizon_seconds: float,
    comfortable_deceleration_mps2: float,
    stop_line_buffer_m: float,
    profile_control_start_time: float | None = None,
    control_interval_seconds: float = 0.0,
) -> bool:
    """Lock a rolling slot before its accepted trajectory affects the vehicle.

    A provisional slot may be replanned while the vehicle remains on its
    unmodified, comfortably stoppable approach.  Once an exact arrival profile
    reaches its control boundary, however, the reservation and trajectory are
    one atomic contract: allowing a cohort replan after that boundary replaces
    a trajectory whose prefix has already been executed.  Promote one control
    tick before the boundary so the ST lock is committed before the first speed
    command is issued.
    """

    if min(immediate_commitment_distance_m, transaction_lock_horizon_seconds) <= 0.0:
        raise ValueError("v39 transaction-lock boundaries must be positive.")
    if (
        not math.isfinite(float(control_interval_seconds))
        or float(control_interval_seconds) < 0.0
        or (
            profile_control_start_time is not None
            and (
                not math.isfinite(float(profile_control_start_time))
                or float(profile_control_start_time) < 0.0
            )
        )
    ):
        raise ValueError("v39 trajectory-lock boundary is invalid.")
    if state.inside_target_junction or _approach_is_physically_irreversible(
        state,
        braking_deceleration_mps2=comfortable_deceleration_mps2,
    ):
        return True
    if (
        profile_control_start_time is not None
        and float(profile_control_start_time)
        <= float(simulation_time) + float(control_interval_seconds) + 1.0e-9
    ):
        return True
    distance = max(0.0, float(state.distance_to_stop_line or 0.0))
    return bool(
        distance <= immediate_commitment_distance_m + 1.0e-9
        or passage.entry_time
        <= simulation_time + transaction_lock_horizon_seconds + 1.0e-9
    )


def _passage_requires_precommit_revalidation(
    state: VehicleState,
    passage: PreparedResidualPassage,
    *,
    simulation_time: float,
    control_interval_seconds: float,
    immediate_commitment_distance_m: float,
    transaction_lock_horizon_seconds: float,
    comfortable_deceleration_mps2: float,
    maximum_acceleration_mps2: float,
    stop_line_buffer_m: float,
) -> bool:
    """Revalidate before the next actuator tick can cross the lock boundary."""

    if _passage_ready_for_transaction_lock(
        state,
        passage,
        simulation_time=simulation_time,
        immediate_commitment_distance_m=immediate_commitment_distance_m,
        transaction_lock_horizon_seconds=transaction_lock_horizon_seconds,
        comfortable_deceleration_mps2=comfortable_deceleration_mps2,
        stop_line_buffer_m=stop_line_buffer_m,
    ):
        return True
    values = (
        float(simulation_time),
        float(control_interval_seconds),
        float(maximum_acceleration_mps2),
    )
    if not all(math.isfinite(value) for value in values) or min(values[1:]) <= 0.0:
        raise ValueError("v93 precommit lookahead bounds must be finite and positive.")
    speed = max(0.0, float(state.speed))
    next_speed = speed + values[2] * values[1]
    distance = max(0.0, float(state.distance_to_stop_line or 0.0))
    next_distance = max(0.0, distance - 0.5 * (speed + next_speed) * values[1])
    next_stopping_distance = (
        next_speed * next_speed / (2.0 * max(1.0, float(comfortable_deceleration_mps2)))
    )
    return bool(
        next_distance <= immediate_commitment_distance_m + 1.0e-9
        or next_distance <= next_stopping_distance + 1.0e-9
        or passage.entry_time
        <= (values[0] + values[1] + float(transaction_lock_horizon_seconds) + 1.0e-9)
    )


def _provisional_stopping_speed_cap(
    state: VehicleState,
    *,
    comfortable_deceleration_mps2: float,
    stop_line_buffer_m: float,
) -> float:
    """Keep a provisional approach inside a comfortable stopping envelope."""

    if comfortable_deceleration_mps2 <= 0.0 or stop_line_buffer_m < 0.0:
        raise ValueError("v39 provisional stopping bounds are invalid.")
    available = max(
        0.0,
        float(state.distance_to_stop_line or 0.0) - float(stop_line_buffer_m),
    )
    return math.sqrt(2.0 * float(comfortable_deceleration_mps2) * available)


def _jerk_aware_stopping_speed_cap(
    state: VehicleState,
    *,
    comfortable_deceleration_mps2: float,
    maximum_jerk_mps3: float,
    control_interval_seconds: float,
    stop_line_buffer_m: float,
) -> float:
    """Keep an unresolved-lane approach stoppable while braking ramps in."""

    values = (
        float(comfortable_deceleration_mps2),
        float(maximum_jerk_mps3),
        float(control_interval_seconds),
        float(stop_line_buffer_m),
        float(state.acceleration),
    )
    if (
        not all(math.isfinite(value) for value in values)
        or min(values[:3]) <= 0.0
        or values[3] < 0.0
    ):
        raise ValueError("v77 route-alignment stopping bounds are invalid.")
    deceleration, jerk, interval, buffer, acceleration = values
    available = max(
        0.0,
        float(state.distance_to_stop_line or 0.0) - buffer,
    )
    clipped_acceleration = min(
        deceleration,
        max(-deceleration, acceleration),
    )
    braking_ramp_seconds = (
        max(
            0.0,
            (clipped_acceleration + deceleration) / jerk,
        )
        + interval
    )
    offset = deceleration * braking_ramp_seconds
    return max(
        0.0,
        math.sqrt(offset * offset + 2.0 * deceleration * available) - offset,
    )


def _jerk_limited_approach_speed_target(
    state: VehicleState,
    desired_speed_mps: float,
    *,
    control_interval_seconds: float,
    maximum_acceleration_mps2: float,
    comfortable_deceleration_mps2: float,
    maximum_jerk_mps3: float,
    speed_limit_mps: float,
) -> float:
    """Move one control tick toward a physical speed cap without an accel jump."""

    values = (
        float(desired_speed_mps),
        float(control_interval_seconds),
        float(maximum_acceleration_mps2),
        float(comfortable_deceleration_mps2),
        float(maximum_jerk_mps3),
        float(speed_limit_mps),
        float(state.speed),
        float(state.acceleration),
    )
    if (
        not all(math.isfinite(value) for value in values)
        or values[0] < 0.0
        or min(values[1:6]) <= 0.0
    ):
        raise ValueError("v77 route-alignment speed values are invalid.")
    desired, interval, maximum_acceleration, deceleration, jerk, limit = values[:6]
    speed = max(0.0, values[6])
    current_acceleration = min(
        maximum_acceleration,
        max(-deceleration, values[7]),
    )
    requested_acceleration = min(
        maximum_acceleration,
        max(-deceleration, (min(limit, desired) - speed) / interval),
    )
    jerk_step = jerk * interval
    acceleration = min(
        current_acceleration + jerk_step,
        max(current_acceleration - jerk_step, requested_acceleration),
    )
    target = max(0.0, min(limit, speed + acceleration * interval))
    if desired >= speed:
        return min(target, desired)
    return max(target, desired)


def _provisional_approach_speed_target(
    state: VehicleState,
    *,
    speed_limit_mps: float,
    maximum_acceleration_mps2: float,
    comfortable_deceleration_mps2: float,
    control_interval_seconds: float,
    stop_line_buffer_m: float,
    planned_speed_mps: float | None = None,
) -> float:
    """Track a provisional plan while preserving a comfortable stopping option."""

    if (
        min(
            speed_limit_mps,
            maximum_acceleration_mps2,
            comfortable_deceleration_mps2,
            control_interval_seconds,
        )
        <= 0.0
    ):
        raise ValueError("v39 provisional approach bounds must be positive.")
    acceleration_limited = max(0.0, float(state.speed)) + (
        float(maximum_acceleration_mps2) * float(control_interval_seconds)
    )
    target = min(
        float(speed_limit_mps),
        acceleration_limited,
        _provisional_stopping_speed_cap(
            state,
            comfortable_deceleration_mps2=comfortable_deceleration_mps2,
            stop_line_buffer_m=stop_line_buffer_m,
        ),
    )
    if planned_speed_mps is not None:
        if not math.isfinite(float(planned_speed_mps)) or planned_speed_mps < 0.0:
            raise ValueError(
                "v39 provisional planned speed must be finite and non-negative."
            )
        target = min(target, float(planned_speed_mps))
    return target


def _map_stoppable_free_flow_action(
    action: ResidualCoordinationAction,
    *,
    requests: Sequence[ICVRequest],
    efss_result: EFSSResult,
    fallback_projector: V26ResidualCoordinationProjector,
    maximum_speed_reduction_mps: float,
    minimum_entry_speed_mps: float,
    maximum_acceleration_mps2: float,
    comfortable_deceleration_mps2: float,
    maximum_jerk_mps3: float,
    speed_reduction_fractions: Mapping[str, float] | None = None,
    maximum_initial_deceleration_mps2: float | None = None,
) -> tuple[
    ResidualCoordinationAction,
    TrajectoryFeasibleActionAudit,
    dict[str, ArrivalProfile],
]:
    """Decode rolling residuals directly inside the joint physical feasible set."""

    request_by_id = {request.vehicle_id: request for request in requests}
    efss_by_id = efss_result.by_vehicle_id()
    feasible = []
    profiles: dict[str, ArrivalProfile] = {}
    rejected: list[str] = []
    contraction_count = 0
    shift_count = 0
    shift_seconds = 0.0
    control_interval = float(fallback_projector.config.control_interval_seconds)
    if not math.isfinite(control_interval) or control_interval <= 0.0:
        raise ValueError("v39 joint feasible decoder interval must be positive.")
    for intent in action.intents:
        request = request_by_id.get(intent.vehicle_id)
        baseline = efss_by_id.get(intent.vehicle_id)
        if request is None or baseline is None:
            rejected.append(intent.vehicle_id)
            continue
        maximum_target_speed = float(baseline.baseline_entry_speed_mps)
        minimum_target_speed = max(
            min(float(minimum_entry_speed_mps), maximum_target_speed),
            maximum_target_speed - float(maximum_speed_reduction_mps),
        )
        if speed_reduction_fractions is not None and (
            intent.vehicle_id in speed_reduction_fractions
        ):
            speed_fraction = float(speed_reduction_fractions[intent.vehicle_id])
        else:
            speed_span = max(0.0, maximum_target_speed - minimum_target_speed)
            speed_fraction = (
                0.0
                if speed_span <= 1.0e-9
                else (maximum_target_speed - intent.target_entry_speed_mps) / speed_span
            )
        if not math.isfinite(speed_fraction):
            rejected.append(intent.vehicle_id)
            continue
        speed_fraction = min(1.0, max(0.0, speed_fraction))

        minimum_duration = minimum_jerk_limited_arrival_duration(
            distance_m=request.distance_to_stop_line,
            initial_speed_mps=request.speed,
            target_speed_mps=maximum_target_speed,
            maximum_acceleration_mps2=maximum_acceleration_mps2,
            maximum_deceleration_mps2=comfortable_deceleration_mps2,
            maximum_jerk_mps3=maximum_jerk_mps3,
        )
        requested_entry = min(
            baseline.latest_entry_time,
            max(baseline.earliest_entry_time, intent.target_entry_time),
        )
        candidate_entry = requested_entry
        profile: ArrivalProfile | None = None
        used_endpoint_fallback = False
        first_attempt = True
        while candidate_entry <= baseline.latest_entry_time + 1.0e-9:
            duration = max(1.0e-6, candidate_entry - action.simulation_time)
            fastest = fastest_feasible_jerk_limited_arrival_profile(
                start_time_seconds=action.simulation_time,
                duration_seconds=duration,
                distance_m=request.distance_to_stop_line,
                initial_speed_mps=request.speed,
                initial_acceleration_mps2=request.acceleration,
                maximum_target_speed_mps=maximum_target_speed,
                minimum_target_speed_mps=minimum_target_speed,
                maximum_acceleration_mps2=maximum_acceleration_mps2,
                maximum_deceleration_mps2=comfortable_deceleration_mps2,
                maximum_jerk_mps3=maximum_jerk_mps3,
                allow_stop_restart=baseline.requires_stop,
                maximum_initial_deceleration_mps2=(maximum_initial_deceleration_mps2),
            )
            if fastest is not None:
                slowest = slowest_feasible_jerk_limited_arrival_profile(
                    start_time_seconds=action.simulation_time,
                    duration_seconds=duration,
                    distance_m=request.distance_to_stop_line,
                    initial_speed_mps=request.speed,
                    initial_acceleration_mps2=request.acceleration,
                    maximum_target_speed_mps=maximum_target_speed,
                    minimum_target_speed_mps=minimum_target_speed,
                    maximum_acceleration_mps2=maximum_acceleration_mps2,
                    maximum_deceleration_mps2=comfortable_deceleration_mps2,
                    maximum_jerk_mps3=maximum_jerk_mps3,
                    allow_stop_restart=baseline.requires_stop,
                    maximum_initial_deceleration_mps2=(
                        maximum_initial_deceleration_mps2
                    ),
                )
                if slowest is None:
                    slowest = fastest
                target_speed = fastest.target_speed_mps - speed_fraction * (
                    fastest.target_speed_mps - slowest.target_speed_mps
                )
                builder = (
                    build_jerk_continuous_or_stop_restart_arrival_profile
                    if baseline.requires_stop
                    else build_jerk_continuous_arrival_profile
                )
                profile = builder(
                    start_time_seconds=action.simulation_time,
                    duration_seconds=duration,
                    distance_m=request.distance_to_stop_line,
                    initial_speed_mps=request.speed,
                    initial_acceleration_mps2=request.acceleration,
                    target_speed_mps=target_speed,
                    maximum_acceleration_mps2=maximum_acceleration_mps2,
                    maximum_deceleration_mps2=comfortable_deceleration_mps2,
                    maximum_jerk_mps3=maximum_jerk_mps3,
                    maximum_initial_deceleration_mps2=(
                        maximum_initial_deceleration_mps2
                    ),
                )
                if profile is None:
                    profile = fastest if speed_fraction <= 0.5 else slowest
                    target_speed = profile.target_speed_mps
                    used_endpoint_fallback = True
                break
            if first_attempt and minimum_duration is not None:
                candidate_entry = max(
                    candidate_entry + control_interval,
                    action.simulation_time + minimum_duration,
                )
                first_attempt = False
            else:
                candidate_entry += control_interval
                first_attempt = False
        if profile is not None:
            entry_shift = max(0.0, candidate_entry - requested_entry)
            shift_count += int(entry_shift > 1.0e-9)
            shift_seconds += entry_shift
            contraction_count += int(used_endpoint_fallback)
            feasible_intent = replace(
                intent,
                slot_delay_seconds=max(
                    0.0, candidate_entry - baseline.earliest_entry_time
                ),
                speed_residual_mps=(target_speed - baseline.baseline_entry_speed_mps),
                target_entry_time=candidate_entry,
                target_entry_speed_mps=target_speed,
            )
            feasible.append(feasible_intent)
            profiles[intent.vehicle_id] = profile
            continue
        if request.speed > 0.5:
            # A rolling passage is atomic only when the same trajectory that
            # proved its arrival time can be executed.  The legacy projector
            # can preserve the endpoint numerically while its receding cubic
            # fallback crosses the stop line early; fail closed and let the
            # controller install the stoppable replan hold instead.
            rejected.append(intent.vehicle_id)
            continue
        fallback_action, fallback_audit = (
            fallback_projector.map_action_into_trajectory_feasible_set(
                replace(action, intents=(intent,)),
                requests=(request,),
                efss_result=EFSSResult(
                    simulation_time=efss_result.simulation_time,
                    slots=(baseline,),
                    rejections=(),
                ),
                maximum_speed_reduction_mps=maximum_speed_reduction_mps,
                minimum_entry_speed_mps=minimum_entry_speed_mps,
            )
        )
        feasible.extend(fallback_action.intents)
        rejected.extend(fallback_audit.rejected_vehicle_ids)
        contraction_count += fallback_audit.speed_range_contraction_count
        shift_count += fallback_audit.entry_time_shift_count
        shift_seconds += fallback_audit.entry_time_shift_seconds
    audit = TrajectoryFeasibleActionAudit(
        requested_vehicle_count=len(action.intents),
        feasible_vehicle_count=len(feasible),
        speed_range_contraction_count=contraction_count,
        entry_time_shift_count=shift_count,
        entry_time_shift_seconds=shift_seconds,
        rejected_vehicle_ids=tuple(rejected),
    )
    return replace(action, intents=tuple(feasible)), audit, profiles


def _executable_conflict_profile_proposals(
    proposals: Mapping[str, STGraphConflictProfileProposal],
    *,
    requests: Sequence[ICVRequest],
    simulation_time: float,
    maximum_acceleration_mps2: float,
    comfortable_deceleration_mps2: float,
    maximum_jerk_mps3: float,
    stopped_restart_entry_feasible: Callable[..., bool] | None = None,
) -> tuple[
    dict[str, STGraphConflictProfileProposal],
    dict[str, ArrivalProfile],
]:
    """Keep only profiles tracked by the rolling or stopped-restart executor."""

    request_by_id = {request.vehicle_id: request for request in requests}
    executable: dict[str, STGraphConflictProfileProposal] = {}
    trajectories: dict[str, ArrivalProfile] = {}
    for vehicle_id, proposal in proposals.items():
        request = request_by_id.get(vehicle_id)
        if request is None:
            continue
        profile = build_jerk_continuous_arrival_profile(
            start_time_seconds=simulation_time,
            duration_seconds=max(1.0e-6, proposal.entry_time - simulation_time),
            distance_m=request.distance_to_stop_line,
            initial_speed_mps=request.speed,
            initial_acceleration_mps2=request.acceleration,
            target_speed_mps=proposal.entry_speed_mps,
            maximum_acceleration_mps2=maximum_acceleration_mps2,
            maximum_deceleration_mps2=comfortable_deceleration_mps2,
            maximum_jerk_mps3=maximum_jerk_mps3,
        )
        if profile is None:
            if stopped_restart_entry_feasible is not None and bool(
                stopped_restart_entry_feasible(
                    request,
                    entry_time=proposal.entry_time,
                    simulation_time=simulation_time,
                    entry_speed_mps=proposal.entry_speed_mps,
                )
            ):
                # A stopped vehicle may hold before an exact quintic/cubic
                # restart suffix.  It has no rolling ArrivalProfile to bind;
                # the immutable ST passage is executed by v26 ``target_speed``.
                executable[vehicle_id] = proposal
            continue
        if (
            abs(profile.arrival_time_seconds - proposal.entry_time) > 1.0e-6
            or abs(profile.target_speed_mps - proposal.entry_speed_mps) > 1.0e-6
        ):
            continue
        executable[vehicle_id] = proposal
        trajectories[vehicle_id] = profile
    return executable, trajectories


def _passage_slot_is_open(
    passage: PreparedResidualPassage | None,
    *,
    simulation_time: float,
    control_interval: float,
) -> bool:
    return bool(
        passage is not None
        and passage.entry_time <= simulation_time + control_interval + 1.0e-9
    )


def _planned_slot_wait_required(
    state: VehicleState,
    passage: PreparedResidualPassage,
    *,
    simulation_time: float,
    control_interval: float,
    stop_line_buffer_m: float,
    comfortable_deceleration_mps2: float,
    profile_control_start_time: float | None = None,
) -> bool:
    """Stage at the line until an executable arrival profile must begin.

    ``passage.entry_time`` is the requested stop-line arrival time, not the
    actuator release time.  A stopped vehicle with an accepted S-curve must
    therefore begin tracking at the profile's control start while crossing
    authority remains closed until the slot itself opens.
    """

    if profile_control_start_time is not None and (
        not math.isfinite(float(profile_control_start_time))
        or float(profile_control_start_time) < 0.0
    ):
        raise ValueError("v39 profile-control start time is invalid.")

    if _passage_slot_is_open(
        passage,
        simulation_time=simulation_time,
        control_interval=control_interval,
    ):
        return False
    physical_earliest = getattr(passage, "physical_earliest_entry_time", None)
    if (
        physical_earliest is not None
        and math.isfinite(float(physical_earliest))
        and float(state.speed) <= 0.1 + 1.0e-9
        and passage.entry_time
        <= float(physical_earliest) + float(control_interval) + 1.0e-9
    ):
        # The EFSS baseline already represents the earliest reachable restart
        # from this stopped state.  Waiting for the slot itself would make the
        # baseline move forward every tick and create a self-sustaining queue.
        return False
    if (
        profile_control_start_time is not None
        and float(profile_control_start_time)
        <= float(simulation_time) + float(control_interval) + 1.0e-9
    ):
        return False
    if _approach_is_physically_irreversible(
        state,
        braking_deceleration_mps2=comfortable_deceleration_mps2,
    ):
        # A one-tick WAIT cannot prevent crossing here; it only injects an
        # emergency brake and invalidates the slot-speed prediction. Continue
        # the already locked, bounded trajectory and retain the live Shield.
        return False
    distance = max(0.0, float(state.distance_to_stop_line or 0.0))
    next_tick_distance = max(0.0, float(state.speed)) * float(control_interval)
    return distance <= next_tick_distance + max(0.5, float(stop_line_buffer_m))


def _future_slot_stop_staging_required(
    state: VehicleState,
    passage: PreparedResidualPassage,
    *,
    simulation_time: float,
    control_interval: float,
    comfortable_deceleration_mps2: float,
    stop_line_buffer_m: float,
) -> bool:
    if _passage_slot_is_open(
        passage,
        simulation_time=simulation_time,
        control_interval=control_interval,
    ):
        return False
    physical_earliest = getattr(passage, "physical_earliest_entry_time", None)
    if (
        physical_earliest is not None
        and math.isfinite(float(physical_earliest))
        and float(state.speed) <= 0.1 + 1.0e-9
        and passage.entry_time
        <= float(physical_earliest) + float(control_interval) + 1.0e-9
    ):
        # A stopped vehicle must start its feasible restart profile before the
        # entry tick; otherwise recomputing EFSS after each wait shifts the
        # target indefinitely even when no blocker remains.
        return False
    values = (
        float(control_interval),
        float(comfortable_deceleration_mps2),
        float(stop_line_buffer_m),
    )
    if not all(math.isfinite(value) for value in values) or min(values[:2]) <= 0.0:
        raise ValueError("v39 future-slot staging bounds are invalid.")
    if values[2] < 0.0:
        raise ValueError("v39 future-slot staging buffer is invalid.")
    speed = max(0.0, float(state.speed))
    distance = max(0.0, float(state.distance_to_stop_line or 0.0))
    stopping_time = speed / values[1]
    stopping_distance = speed * speed / (2.0 * values[1])
    slot_gap = max(0.0, float(passage.entry_time) - float(simulation_time))
    return bool(
        slot_gap > stopping_time + values[0] + 1.0e-9
        and distance <= stopping_distance + speed * values[0] + values[2] + 1.0e-9
    )


def _future_slot_stopping_target(
    state: VehicleState,
    passage: PreparedResidualPassage,
    *,
    simulation_time: float,
    control_interval: float,
    speed_limit_mps: float,
    maximum_acceleration_mps2: float,
    comfortable_deceleration_mps2: float,
    stop_line_buffer_m: float,
    desired_target_speed_mps: float,
    exact_profile_tracking: bool = False,
    minimum_release_speed_mps: float = 0.5,
    release_distance_m: float = 1.0,
) -> float:
    """Keep a future slot reachable without entering it before its ETA.

    The caller decides whether the exact profile is already binding.  This
    function preserves that requested target while adding the acceleration and
    comfortable-stopping upper bounds.  Once the slot is open, or the vehicle
    is already physically irreversible, only the legal speed limit remains.
    """

    values = (
        float(control_interval),
        float(speed_limit_mps),
        float(maximum_acceleration_mps2),
        float(comfortable_deceleration_mps2),
        float(stop_line_buffer_m),
        float(desired_target_speed_mps),
        float(minimum_release_speed_mps),
        float(release_distance_m),
    )
    if (
        not all(math.isfinite(value) for value in values)
        or min(values[:4]) <= 0.0
        or values[4] < 0.0
        or values[5] < 0.0
        or values[6] <= 0.0
        or values[7] < 0.0
    ):
        raise ValueError("v39 future-slot stopping target bounds are invalid.")
    if _passage_slot_is_open(
        passage,
        simulation_time=simulation_time,
        control_interval=control_interval,
    ):
        # A stopped vehicle can inherit a nearly-zero terminal speed after a
        # sequence of safe retimings.  Once the transactional slot is open,
        # retaining that stale endpoint creates a permanent WAIT->ENTER
        # transition with no physical motion.  Give only a stopped vehicle
        # already at the line a bounded restart command; live TTC/PET checks
        # still gate the command in the caller.
        near_stop_line = max(float(stop_line_buffer_m), float(release_distance_m))
        if (
            float(state.speed) <= 0.1 + 1.0e-9
            and float(state.distance_to_stop_line or 0.0) <= near_stop_line + 1.0e-9
        ):
            return min(
                values[1],
                max(values[5], values[6]),
            )
        return min(values[1], values[5])
    if _approach_is_physically_irreversible(
        state,
        braking_deceleration_mps2=comfortable_deceleration_mps2,
    ):
        return min(values[1], values[5])
    safe_cap = _provisional_stopping_speed_cap(
        state,
        comfortable_deceleration_mps2=comfortable_deceleration_mps2,
        stop_line_buffer_m=stop_line_buffer_m,
    )
    acceleration_limited = max(0.0, float(state.speed)) + (
        maximum_acceleration_mps2 * control_interval
    )
    if exact_profile_tracking:
        # Tracking an accepted arrival profile before its ETA is not early
        # crossing authority. Permit only a one-step command that cannot reach
        # the line, then re-evaluate the live Shield and atomic slot next tick.
        distance = max(0.0, float(state.distance_to_stop_line or 0.0))
        commanded_step_distance = (
            max(
                max(0.0, float(state.speed)),
                min(acceleration_limited, desired_target_speed_mps),
            )
            * control_interval
        )
        if distance > commanded_step_distance + 1.0e-9:
            return min(
                speed_limit_mps,
                acceleration_limited,
                desired_target_speed_mps,
            )
    return min(
        speed_limit_mps,
        acceleration_limited,
        safe_cap,
        desired_target_speed_mps,
    )


def _slot_profile_tracking_required(
    passage: PreparedResidualPassage,
    *,
    simulation_time: float,
    tracking_horizon_seconds: float,
    profile_control_start_time: float | None = None,
    control_interval_seconds: float = 0.0,
) -> bool:
    """Bind a provisional trajectory before its first non-coasting command.

    A provisional ST window is advisory and may be rolled back when a new HDV
    becomes observable.  Making its full S-curve binding merely because the
    tentative window is delayed, or because it carries a conflict profile,
    turns every ETA update into a moving speed target.  The vehicle then crawls
    for tens of metres while later HDVs repeatedly take its place.  Before the
    final horizon the executor therefore uses only the comfortable stopping
    envelope; exact trajectory tracking belongs to a transaction lock.

    ``profile_control_start_time`` is the first instant at which the accepted
    trajectory changes vehicle motion. It is therefore an atomic transaction
    boundary: deferring past it can make the same entry-time endpoint
    unreachable while the ST graph still treats that endpoint as reserved.
    """

    values = (
        float(passage.entry_time),
        float(passage.physical_earliest_entry_time),
        float(simulation_time),
        float(tracking_horizon_seconds),
    )
    if not all(math.isfinite(value) for value in values) or min(values) < 0.0:
        raise ValueError("v39 slot-profile tracking values are invalid.")
    if (
        not math.isfinite(float(control_interval_seconds))
        or float(control_interval_seconds) < 0.0
        or (
            profile_control_start_time is not None
            and (
                not math.isfinite(float(profile_control_start_time))
                or float(profile_control_start_time) < 0.0
            )
        )
    ):
        raise ValueError("v39 profile-control boundary is invalid.")
    slot_remaining = max(0.0, values[0] - values[2])
    control_start_due = bool(
        profile_control_start_time is not None
        and float(profile_control_start_time)
        <= values[2] + float(control_interval_seconds) + 1.0e-9
    )
    return bool(control_start_due or slot_remaining <= values[3] + 1.0e-9)


def _rebased_provisional_arrival_profile(
    state: VehicleState,
    passage: PreparedResidualPassage,
    *,
    simulation_time: float,
    target_speed_mps: float,
    maximum_acceleration_mps2: float,
    comfortable_deceleration_mps2: float,
    maximum_jerk_mps3: float,
    maximum_initial_deceleration_mps2: float | None = None,
) -> ArrivalProfile | None:
    """Build the exact remaining trajectory when an advisory slot becomes binding."""

    values = (
        float(simulation_time),
        float(passage.entry_time),
        float(target_speed_mps),
        float(maximum_acceleration_mps2),
        float(comfortable_deceleration_mps2),
        float(maximum_jerk_mps3),
    )
    if not all(math.isfinite(value) for value in values):
        raise ValueError("v41 provisional profile values must be finite.")
    if min(values[0], values[2]) < 0.0 or min(values[3:]) <= 0.0:
        raise ValueError("v41 provisional profile bounds are invalid.")
    duration = values[1] - values[0]
    if (
        duration <= 0.0
        or state.distance_to_stop_line is None
        or float(state.distance_to_stop_line) < 0.0
    ):
        return None
    return build_jerk_continuous_arrival_profile(
        start_time_seconds=values[0],
        duration_seconds=duration,
        distance_m=max(0.0, float(state.distance_to_stop_line)),
        initial_speed_mps=max(0.0, float(state.speed)),
        initial_acceleration_mps2=float(state.acceleration),
        target_speed_mps=values[2],
        maximum_acceleration_mps2=values[3],
        maximum_deceleration_mps2=values[4],
        maximum_jerk_mps3=values[5],
        maximum_initial_deceleration_mps2=maximum_initial_deceleration_mps2,
    )


def _provisional_profile_viability_binding_required(
    state: VehicleState,
    passage: PreparedResidualPassage,
    *,
    simulation_time: float,
    target_speed_mps: float,
    control_interval_seconds: float,
    speed_limit_mps: float,
    maximum_acceleration_mps2: float,
    comfortable_deceleration_mps2: float,
    maximum_jerk_mps3: float,
    stop_line_buffer_m: float,
) -> bool:
    """Bind before one more untracked tick makes the assigned slot unreachable."""

    values = (
        float(simulation_time),
        float(target_speed_mps),
        float(control_interval_seconds),
        float(speed_limit_mps),
        float(maximum_acceleration_mps2),
        float(comfortable_deceleration_mps2),
        float(maximum_jerk_mps3),
        float(stop_line_buffer_m),
    )
    if not all(math.isfinite(value) for value in values):
        raise ValueError("v41 profile-viability values must be finite.")
    if min(values[:2]) < 0.0 or min(values[2:7]) <= 0.0 or values[7] < 0.0:
        raise ValueError("v41 profile-viability bounds are invalid.")
    if state.distance_to_stop_line is None:
        return True
    next_time = values[0] + values[2]
    if next_time + 1.0e-9 >= float(passage.entry_time):
        return True
    untracked_target = _provisional_approach_speed_target(
        state,
        speed_limit_mps=values[3],
        maximum_acceleration_mps2=values[4],
        comfortable_deceleration_mps2=values[5],
        control_interval_seconds=values[2],
        stop_line_buffer_m=values[7],
    )
    current_speed = max(0.0, float(state.speed))
    next_speed = max(
        0.0,
        current_speed - values[5] * values[2],
        untracked_target,
    )
    next_speed = min(
        values[3],
        current_speed + values[4] * values[2],
        next_speed,
    )
    next_distance = max(
        0.0,
        float(state.distance_to_stop_line)
        - 0.5 * (current_speed + next_speed) * values[2],
    )
    next_acceleration = (next_speed - current_speed) / values[2]
    hypothetical_state = replace(
        state,
        simulation_time=next_time,
        distance_to_stop_line=next_distance,
        speed=next_speed,
        acceleration=next_acceleration,
    )
    return (
        _rebased_provisional_arrival_profile(
            hypothetical_state,
            passage,
            simulation_time=next_time,
            target_speed_mps=values[1],
            maximum_acceleration_mps2=values[4],
            comfortable_deceleration_mps2=values[5],
            maximum_jerk_mps3=values[6],
        )
        is None
    )


def _provisional_profile_binding_reason(
    state: VehicleState,
    passage: PreparedResidualPassage,
    profile: ArrivalProfile,
    *,
    simulation_time: float,
    tracking_horizon_seconds: float,
    control_interval_seconds: float,
    speed_limit_mps: float,
    maximum_acceleration_mps2: float,
    comfortable_deceleration_mps2: float,
    maximum_jerk_mps3: float,
    stop_line_buffer_m: float,
) -> str | None:
    """Return why an accepted provisional slot must become executable now.

    A provisional slot remains reversible while its unmodified approach can
    still join the accepted profile.  It must become one atomic trajectory/ST
    transaction before another free-flow control tick would make that profile
    unreachable.  This applies equally to ICV- and HDV-conditioned slots: the
    latter are still revalidated against every new native observation, but
    deferring their trajectory binding until the final horizon creates an
    avoidable stop-and-restart cycle.
    """

    if (
        profile.control_start_time_seconds
        <= float(simulation_time) + float(control_interval_seconds) + 1.0e-9
    ):
        return "profile_control_start_boundary"
    if _slot_profile_tracking_required(
        passage,
        simulation_time=simulation_time,
        tracking_horizon_seconds=tracking_horizon_seconds,
        profile_control_start_time=profile.control_start_time_seconds,
        control_interval_seconds=control_interval_seconds,
    ):
        return "final_tracking_horizon"
    if _provisional_profile_viability_binding_required(
        state,
        passage,
        simulation_time=simulation_time,
        target_speed_mps=profile.target_speed_mps,
        control_interval_seconds=control_interval_seconds,
        speed_limit_mps=speed_limit_mps,
        maximum_acceleration_mps2=maximum_acceleration_mps2,
        comfortable_deceleration_mps2=comfortable_deceleration_mps2,
        maximum_jerk_mps3=maximum_jerk_mps3,
        stop_line_buffer_m=stop_line_buffer_m,
    ):
        return "endpoint_viability_boundary"
    return None


def _reserved_slot_priority_override_allowed(
    *,
    vehicle_id: str,
    passage: PreparedResidualPassage | None,
    simulation_time: float,
    control_interval: float,
    transaction_locked_vehicle_ids: AbstractSet[str],
    native_priority: _NativeHDVPriorityRelations,
    hard_window_conflict: bool,
    hard_window_conflicting_vehicle_ids: AbstractSet[str] = frozenset(),
    atomically_resolved_hdv_ids: AbstractSet[str] = frozenset(),
    explicit_open_transaction_hdv_ids: AbstractSet[str] = frozenset(),
    imminent_native_precedence_hdv_ids: AbstractSet[str] = frozenset(),
    distance_to_stop_line_m: float | None = None,
    current_speed_mps: float = 0.0,
    maximum_acceleration_mps2: float = 2.6,
    rejection_audit: list[str] | None = None,
) -> bool:
    """Suppress SUMO junction braking without granting an early crossing.

    SUMO observes lane entry on a discrete simulation tick and applies a
    speed-mode change on the following tick.  A continuously planned entry can
    therefore be reported up to half a control interval away from its nearest
    executable SUMO tick.  Include that quantization tolerance only in the
    priority-mode release check; the ST reservation and all HDV precedence
    checks above remain unchanged.
    """

    def reject(reason: str) -> bool:
        if rejection_audit is not None:
            rejection_audit.append(reason)
        return False

    if passage is None:
        return reject("missing_passage")
    if vehicle_id not in transaction_locked_vehicle_ids:
        return reject("not_transaction_locked")
    if vehicle_id not in native_priority.observed_icv_ids:
        return reject("native_foes_not_observed")
    slot_open = _passage_slot_is_open(
        passage,
        simulation_time=simulation_time,
        control_interval=1.5 * float(control_interval),
    )
    precedence_pairs = {
        pair for pair in native_priority.icv_yield_pairs if pair[1] == vehicle_id
    }
    precedence_hdv_ids = {
        hdv_id for hdv_id, _icv_id in precedence_pairs
    }
    verified_handoff_ids = set(explicit_open_transaction_hdv_ids) & (
        precedence_hdv_ids
    )
    explicit_open_transaction_handoff = bool(
        slot_open
        and vehicle_id in native_priority.observed_icv_link_ids
        and vehicle_id in native_priority.explicitly_open_icv_ids
        and verified_handoff_ids
        and verified_handoff_ids.issubset(atomically_resolved_hdv_ids)
    )
    hard_conflict_ids = set(hard_window_conflicting_vehicle_ids)
    profile_dependencies = set(passage.conflict_profile_predecessor_ids) | set(
        passage.conflict_profile_successor_ids
    )
    profile_resolves_hard_conflict = bool(
        hard_conflict_ids
        and hard_conflict_ids.issubset(profile_dependencies)
        and hard_conflict_ids.issubset(atomically_resolved_hdv_ids)
    )
    live_open_resolves_hard_conflict = bool(
        explicit_open_transaction_handoff
        and hard_conflict_ids
        and hard_conflict_ids.issubset(verified_handoff_ids)
        and hard_conflict_ids.issubset(atomically_resolved_hdv_ids)
    )
    if hard_window_conflict and not (
        profile_resolves_hard_conflict or live_open_resolves_hard_conflict
    ):
        return reject("unresolved_hard_window_conflict")
    imminent_unverified_precedence_ids = (
        precedence_hdv_ids & set(imminent_native_precedence_hdv_ids)
    ).difference(verified_handoff_ids)
    # A temporal prediction may safely order separated vehicles, but cannot
    # be promoted to a junction-priority override when the predicted HDV is
    # already within one short arrival horizon and has not actually yielded.
    # This pair-local guard preserves rolling trajectory execution elsewhere.
    if imminent_unverified_precedence_ids:
        return reject("imminent_unverified_native_precedence")
    unresolved_precedence_ids = {
        hdv_id
        for hdv_id, _icv_id in precedence_pairs
        if hdv_id not in atomically_resolved_hdv_ids
    }
    # SUMO's current link-open bit alone is an instantaneous permission, not a
    # trajectory guarantee. It may resolve the remaining live precedence set
    # only when every conflicting HDV also belongs to the pair-local verified
    # open transaction and the reserved entry tick is open. The caller has
    # already passed the live TTC/PET shield and re-evaluates this every tick.
    if unresolved_precedence_ids and not explicit_open_transaction_handoff:
        return reject("unresolved_native_precedence")
    if slot_open:
        return True
    if distance_to_stop_line_m is None:
        return reject("missing_stopline_distance")
    values = (
        float(distance_to_stop_line_m),
        float(current_speed_mps),
        float(maximum_acceleration_mps2),
        float(control_interval),
    )
    if any(not np.isfinite(value) for value in values) or min(values) < 0.0:
        return reject("invalid_approach_kinematics")
    maximum_next_tick_travel = (
        values[1] * values[3] + 0.5 * values[2] * values[3] * values[3]
    )
    # This is approach tracking, not crossing authority. Re-evaluate every
    # control tick and retain the native junction stop as soon as the line can
    # be reached before the atomic slot opens.
    if values[0] <= maximum_next_tick_travel + 1.0e-9:
        # Crossing before the reserved entry time would invalidate the
        # transaction even when SUMO's instantaneous link is open.  Keep the
        # native right-of-way arbiter for this last approach tick; the caller
        # still applies the bounded target speed and live TTC/PET shield.
        if not slot_open:
            return reject("could_cross_before_slot")
        # The vehicle is already physically irreversible.  If SUMO's exact
        # link observation is explicitly open, revoking the previously
        # validated priority on this last discrete tick creates a native
        # right-of-way handoff at the junction mouth and can trigger an
        # emergency brake immediately after entry.  Keep continuity only for
        # this open-link case; a closed/unknown link remains fail-closed.
        if vehicle_id in native_priority.explicitly_open_icv_ids:
            return True
        return reject("could_cross_before_slot")
    return True


def _inside_priority_continuity_allowed(
    *,
    vehicle_id: str,
    passage: PreparedResidualPassage | None,
    previously_overridden_vehicle_ids: AbstractSet[str],
    transaction_locked_vehicle_ids: AbstractSet[str],
    unresolved_internal_conflict_vehicle_ids: AbstractSet[str] = frozenset(),
) -> bool:
    """Retain a validated right-of-way until the ICV leaves the junction.

    The approach override is enabled only after the current SUMO foe relation,
    statutory precedence, hard occupancies, and atomic reservation lock pass.
    Revoking that legal right a few frames after entry makes SUMO brake the ICV
    inside the connector and invalidates the ST-Graph's conflict-point timing.
    The caller invokes this helper only for an internal vehicle; ``execute``
    restores native SUMO mode as soon as it reaches the outgoing edge. A newly
    observed internal occupancy may invalidate the stale longitudinal profile,
    but it cannot revoke a right-of-way transaction after the ICV has crossed
    the stop line. SUMO still owns safe-speed and collision checks in that
    case; only its junction-priority bit remains disabled until clearance.
    """

    del unresolved_internal_conflict_vehicle_ids

    return bool(
        passage is not None
        and vehicle_id in previously_overridden_vehicle_ids
        and vehicle_id in transaction_locked_vehicle_ids
    )


def _explicit_open_native_capture_ready(
    *,
    link_open: bool,
    slot_open: bool,
    downstream_available: bool,
    distance_to_stop_line_m: float,
    speed_mps: float,
    open_duration_seconds: float,
    minimum_open_duration_seconds: float,
    maximum_distance_m: float,
    minimum_speed_mps: float,
    maximum_speed_mps: float,
    has_longitudinal_leader: bool,
    has_conflicting_icv: bool,
) -> bool:
    values = (
        distance_to_stop_line_m,
        speed_mps,
        open_duration_seconds,
        minimum_open_duration_seconds,
        maximum_distance_m,
        minimum_speed_mps,
        maximum_speed_mps,
    )
    if not all(math.isfinite(float(value)) and float(value) >= 0.0 for value in values):
        raise ValueError("v100 explicit-open capture bounds must be finite.")
    return bool(
        link_open
        and not slot_open
        and downstream_available
        and distance_to_stop_line_m <= maximum_distance_m + 1.0e-9
        and speed_mps + 1.0e-9 >= minimum_speed_mps
        and speed_mps <= maximum_speed_mps + 1.0e-9
        and open_duration_seconds + 1.0e-9 >= minimum_open_duration_seconds
        and not has_longitudinal_leader
        and not has_conflicting_icv
    )


def _v39_mixed_traffic_recovery_enabled(
    *,
    configured: bool,
    icv_penetration: float,
    maximum_icv_penetration: float,
) -> bool:
    values = (float(icv_penetration), float(maximum_icv_penetration))
    if not all(math.isfinite(value) and 0.0 <= value <= 1.0 for value in values):
        raise ValueError("v138 mixed-traffic recovery penetration is invalid.")
    return bool(configured and values[0] <= values[1] + 1.0e-9)


def _v39_actor_churn_efss_fallback_required(
    *,
    configured: bool,
    already_active: bool,
    icv_penetration: float,
    minimum_icv_penetration: float,
    transaction_lock_rollback_count: int,
    minimum_transaction_lock_rollback_count: int,
) -> bool:
    penetrations = (float(icv_penetration), float(minimum_icv_penetration))
    if not all(
        math.isfinite(value) and 0.0 <= value <= 1.0 for value in penetrations
    ):
        raise ValueError("v140 Actor-churn fallback penetration is invalid.")
    if (
        int(transaction_lock_rollback_count) < 0
        or int(minimum_transaction_lock_rollback_count) <= 0
    ):
        raise ValueError("v140 Actor-churn fallback rollback bound is invalid.")
    return bool(
        configured
        and (
            already_active
            or (
                penetrations[0] + 1.0e-9 >= penetrations[1]
                and int(transaction_lock_rollback_count)
                >= int(minimum_transaction_lock_rollback_count)
            )
        )
    )


def _v39_exact_link_open_ttc_override_allowed(
    *,
    configured: bool,
    exact_link_observed: bool,
    exact_link_open: bool,
) -> bool:
    """Prefer SUMO's exact open-link arbitration to a coarse ETA TTC veto."""

    return bool(configured and exact_link_observed and exact_link_open)


def _forecast_delay_native_capture_ready(
    *,
    schedule_delay_seconds: float,
    minimum_schedule_delay_seconds: float,
    distance_to_stop_line_m: float,
    maximum_distance_m: float,
    downstream_available: bool,
    physically_irreversible: bool,
    has_learned_icv_leader: bool,
    has_irreversible_icv_conflict: bool,
    minimum_pet_seconds: float,
    required_pet_seconds: float,
    waiting_time_seconds: float,
    minimum_waiting_time_seconds: float,
) -> bool:
    values = (
        schedule_delay_seconds,
        minimum_schedule_delay_seconds,
        distance_to_stop_line_m,
        maximum_distance_m,
        minimum_pet_seconds,
        required_pet_seconds,
        waiting_time_seconds,
        minimum_waiting_time_seconds,
    )
    if not all(math.isfinite(float(value)) and float(value) >= 0.0 for value in values):
        raise ValueError("v100 forecast-delay capture bounds must be finite.")
    return bool(
        schedule_delay_seconds + 1.0e-9 >= minimum_schedule_delay_seconds
        and distance_to_stop_line_m <= maximum_distance_m + 1.0e-9
        and downstream_available
        and not physically_irreversible
        and not has_learned_icv_leader
        and not has_irreversible_icv_conflict
        and (
            minimum_pet_seconds <= 1.0e-9
            or minimum_pet_seconds + 1.0e-9 >= required_pet_seconds
        )
        and waiting_time_seconds + 1.0e-9 >= minimum_waiting_time_seconds
    )


def _stable_internal_occupancy_interval(
    *,
    first_inside_time: float,
    simulation_time: float,
    traversal_seconds: float,
    control_interval: float,
) -> tuple[float, float]:
    """Keep an observed internal occupancy anchored instead of rolling forever."""

    entered = min(float(first_inside_time), float(simulation_time))
    exit_time = max(
        entered + float(traversal_seconds),
        float(simulation_time) + float(control_interval),
    )
    return entered, exit_time


def _apply_internal_conflict_profile_speed(
    libsumo: Any,
    *,
    vehicle_id: str,
    passage: PreparedResidualPassage | None,
    progress_m: float,
    control_interval_seconds: float,
) -> bool:
    """Execute a pair-local speed contract through its final conflict point."""

    if passage is None or passage.conflict_profile_speed_cap_mps is None:
        return False
    values = (
        float(progress_m),
        float(passage.conflict_profile_control_distance_m),
        float(passage.conflict_profile_speed_cap_mps),
        float(control_interval_seconds),
    )
    if (
        not all(math.isfinite(value) for value in values)
        or values[0] < 0.0
        or min(values[1:]) <= 0.0
        or values[0] + 1.0e-9 >= values[1]
    ):
        return False
    try:
        libsumo.vehicle.slowDown(vehicle_id, values[2], values[3])
    except Exception:
        return False
    return True


def _v39_conflict_profile_cap_active(
    passage: PreparedResidualPassage | None,
    *,
    progress_m: float,
    state_by_vehicle: Mapping[str, VehicleState],
    movement_map: Mapping[str, Any],
    active_window_vehicle_ids: AbstractSet[str] = frozenset(),
) -> bool:
    """Keep a pair-local cap only while one of its dependencies is live.

    The conflict profile is a reservation witness, not a full-junction speed
    limit.  Once every predecessor/successor used to construct that witness is
    measured on an outgoing edge (or has disappeared together with its rolling
    window), SUMO's native longitudinal controller can safely accelerate the
    ICV.  This preserves the reservation and live shield while avoiding a stale
    cap that would otherwise remain until the nominal control distance expires.
    """

    if passage is None or passage.conflict_profile_speed_cap_mps is None:
        return False
    values = (
        float(progress_m),
        float(passage.conflict_profile_control_distance_m),
    )
    if not all(math.isfinite(value) for value in values) or min(values) < 0.0:
        raise ValueError("v39 conflict-profile progress values are invalid.")
    if values[1] <= 0.0 or values[0] + 1.0e-9 >= values[1]:
        return False
    dependency_ids = set(passage.conflict_profile_predecessor_ids) | set(
        passage.conflict_profile_successor_ids
    )
    if not dependency_ids:
        return False
    for dependency_id in dependency_ids:
        dependency = state_by_vehicle.get(dependency_id)
        if dependency is None:
            # A forecast can outlive the vehicle observation for one tick. Keep
            # the cap until that forecast is retired from the current snapshot.
            if dependency_id in active_window_vehicle_ids:
                return True
            continue
        if not _is_outgoing_or_past_target(dependency, movement_map):
            return True
    return False


def _v39_internal_speed_contract_required(
    passage: PreparedResidualPassage | None,
    *,
    profile_cap_active: bool,
) -> bool:
    """Keep model speed ownership only for a still-live pair-local contract."""

    return bool(
        passage is not None
        and passage.conflict_profile_speed_cap_mps is not None
        and profile_cap_active
    )


def _unexpected_internal_conflict_vehicle_ids(
    passage: PreparedResidualPassage | None,
    *,
    unresolved_vehicle_ids: AbstractSet[str],
    profile_cap_active: bool,
) -> frozenset[str]:
    """Keep native fallback only for conflicts outside the committed profile.

    A conflict-profile passage is a two-sided ST transaction: its speed cap and
    predecessor/successor IDs jointly prove the pair-local PET. Switching to
    unrestricted SUMO speed when one dependency enters the junction invalidates
    that proof at exactly the point where it must remain active. Dependencies
    covered by a live cap therefore stay under the committed speed contract;
    any newly observed vehicle outside that set remains fail-closed under
    SUMO's native safety controller.
    """

    unresolved = frozenset(str(value) for value in unresolved_vehicle_ids)
    if not _v39_internal_speed_contract_required(
        passage,
        profile_cap_active=profile_cap_active,
    ):
        return unresolved
    assert passage is not None
    dependencies = frozenset(passage.conflict_profile_predecessor_ids) | frozenset(
        passage.conflict_profile_successor_ids
    )
    return frozenset(unresolved.difference(dependencies))


def _internal_geometry_lane_id(
    movement_map: Mapping[str, Any],
    *,
    movement_id: str,
    internal_lane_id: str,
) -> str:
    """Recover the incoming lane that owns an observed internal SUMO lane."""

    movement = next(
        (
            item
            for item in movement_map.get("movements", ())
            if str(item.get("movement", "")) == movement_id
        ),
        None,
    )
    if movement is None:
        return ""
    matches = {
        str(connection.get("from_lane", ""))
        for connection in movement.get("connection_lanes", ())
        if connection.get("from_lane")
        and internal_lane_id
        in {str(value) for value in connection.get("internal_lanes", ())}
    }
    return matches.pop() if len(matches) == 1 else ""


def _approach_geometry_lane_id(
    movement_map: Mapping[str, Any],
    *,
    movement_id: str,
    lane_id: str,
) -> str:
    """Map an upstream SUMO lane to the canonical conflict-point lane.

    Vehicles can spend several seconds on an upstream edge before reaching
    the movement's incoming edge (for example ``16_1`` before ``-23_3``).
    Leaving that lane unresolved makes the reservation manager fall back to a
    full-junction occupancy interval and needlessly delays crossing traffic.
    Single-connection movements have an unambiguous canonical lane; for
    multi-connection movements we only map an exact lane match and otherwise
    retain the conservative fallback.
    """

    movement = next(
        (
            item
            for item in movement_map.get("movements", ())
            if str(item.get("movement", "")) == movement_id
        ),
        None,
    )
    if movement is None:
        return ""
    connections = tuple(movement.get("connection_lanes", ()))
    if len(connections) == 1:
        value = connections[0].get("from_lane")
        return str(value) if value else ""
    incoming_lanes = {
        str(value) for value in movement.get("incoming_lanes", ()) if value
    }
    return lane_id if lane_id in incoming_lanes else ""


def _conservative_multilane_request(
    request: ICVRequest,
    state: VehicleState | None,
    movement_map: Mapping[str, Any],
    *,
    enabled: bool,
    libsumo: Any | None = None,
) -> ICVRequest:
    if not enabled or state is None:
        return request
    movement = next(
        (
            item
            for item in movement_map.get("movements", ())
            if str(item.get("movement", "")) == request.movement_id
        ),
        None,
    )
    if movement is None:
        return request
    connection_lanes = {
        str(connection.get("from_lane", ""))
        for connection in movement.get("connection_lanes", ())
        if connection.get("from_lane")
    }
    if len(connection_lanes) <= 1:
        return request
    current_lane = str(state.lane_id)
    resolved_by_sumo = _sumo_approach_geometry_lane_id(
        libsumo,
        movement_map,
        vehicle_id=request.vehicle_id,
        movement_id=request.movement_id,
        lane_id=current_lane,
    )
    # Upstream lane indices are not stable across connector edges. Until SUMO
    # reaches a concrete target-junction from_lane, retain every lane-specific
    # conflict point instead of guessing one connection from the current index.
    resolved_lane = resolved_by_sumo or current_lane
    return (
        request
        if request.lane_id == resolved_lane
        else replace(request, lane_id=resolved_lane)
    )


def _v39_current_lane_is_movement_entry_lane(
    movement_map: Mapping[str, Any], *, movement_id: str, lane_id: str
) -> bool:
    """Return whether SUMO's current lane has a legal movement connection.

    A reservation is meaningful only after SUMO has selected one of the
    movement's concrete ``from_lane`` connections.  Upstream connector lanes
    and an incorrect parallel lane must remain under native route/lane-change
    control; forcing a longitudinal slot there can strand the vehicle at the
    stop line because no link exists for the requested turn.
    """

    movement = next(
        (
            item
            for item in movement_map.get("movements", ())
            if str(item.get("movement", "")) == movement_id
        ),
        None,
    )
    if movement is None or not lane_id:
        return False
    connected_lanes = {
        str(connection.get("from_lane", ""))
        for connection in movement.get("connection_lanes", ())
        if connection.get("from_lane")
    }
    return lane_id in connected_lanes


def _v39_stalled_parallel_lane_native_choice_ids(
    states: Mapping[str, VehicleState],
    movement_map: Mapping[str, Any],
    *,
    rollback_count_by_vehicle: Mapping[str, int],
    minimum_waiting_time_seconds: float,
    minimum_rollback_count: int,
    maximum_speed_mps: float,
    maximum_stopline_distance_m: float,
    maximum_follower_distance_m: float,
    minimum_follower_speed_mps: float,
) -> frozenset[str]:
    """Release only a genuinely queue-blocking ICV to native lane choice.

    A global lane freeze preserves ST geometry but can pin a repeatedly
    rolled-back stopped ICV in one of several equivalent through lanes. When
    another connected vehicle of the same movement is approaching, SUMO may
    safely move the stopped vehicle to the parallel legal entry lane. The
    existing lane-alignment transaction then rebinds or replans the passage.
    """

    values = (
        float(minimum_waiting_time_seconds),
        float(maximum_speed_mps),
        float(maximum_stopline_distance_m),
        float(maximum_follower_distance_m),
        float(minimum_follower_speed_mps),
    )
    if (
        not all(math.isfinite(value) and value >= 0.0 for value in values)
        or int(minimum_rollback_count) <= 0
        or values[2] <= 0.0
        or values[3] <= values[2]
    ):
        raise ValueError("v133 adaptive native lane-choice bounds are invalid.")
    parallel_movements = {
        str(movement.get("movement", ""))
        for movement in movement_map.get("movements", ())
        if isinstance(movement, Mapping)
        and len(
            {
                str(connection.get("from_lane", ""))
                for connection in movement.get("connection_lanes", ())
                if connection.get("from_lane")
            }
        )
        >= 2
    }
    selected: set[str] = set()
    for vehicle_id, state in states.items():
        distance = state.distance_to_stop_line
        if (
            state.vehicle_type != "ICV"
            or state.inside_target_junction
            or state.movement_id not in parallel_movements
            or distance is None
            or max(0.0, float(distance)) > values[2] + 1.0e-9
            or max(0.0, float(state.speed)) > values[1] + 1.0e-9
            or max(0.0, float(state.waiting_time)) + 1.0e-9 < values[0]
            or int(rollback_count_by_vehicle.get(vehicle_id, 0))
            < int(minimum_rollback_count)
        ):
            continue
        has_approaching_follower = any(
            other_id != vehicle_id
            and other.vehicle_type == "ICV"
            and not other.inside_target_junction
            and other.movement_id == state.movement_id
            and other.distance_to_stop_line is not None
            and float(other.distance_to_stop_line) > float(distance) + 1.0e-9
            and float(other.distance_to_stop_line) <= values[3] + 1.0e-9
            and max(0.0, float(other.speed)) >= values[4] - 1.0e-9
            for other_id, other in states.items()
        )
        if has_approaching_follower:
            selected.add(vehicle_id)
    return frozenset(selected)


def _v39_passage_lane_alignment_resolved(
    movement_map: Mapping[str, Any],
    *,
    movement_id: str,
    current_lane_id: str,
    passage_lane_id: str,
) -> bool:
    """Accept a route-resolved passage before its entry edge is reached.

    SUMO can expose the future connection lane through its route/best-lane
    continuation while the vehicle is still on an upstream edge.  Once that
    lane has been written into the atomic passage, waiting for the current lane
    ID to equal it needlessly invalidates the arrival profile near the line.
    If the vehicle later reaches a different concrete connection, alignment is
    unresolved again and the transaction is rebuilt from measured geometry.
    """

    movement = next(
        (
            item
            for item in movement_map.get("movements", ())
            if str(item.get("movement", "")) == movement_id
        ),
        None,
    )
    incoming_lanes = (
        {str(value) for value in movement.get("incoming_lanes", ()) if value}
        if movement is not None
        else set()
    )
    passage_resolved = _v39_current_lane_is_movement_entry_lane(
        movement_map,
        movement_id=movement_id,
        lane_id=passage_lane_id,
    )
    current_resolved = _v39_current_lane_is_movement_entry_lane(
        movement_map,
        movement_id=movement_id,
        lane_id=current_lane_id,
    )
    if passage_resolved:
        if current_resolved:
            return current_lane_id == passage_lane_id
        return current_lane_id not in incoming_lanes
    return current_resolved


def _v39_unresolved_lane_open_slot_native_handoff_allowed(
    passage: PreparedResidualPassage,
    *,
    simulation_time: float,
    control_interval: float,
) -> bool:
    """Transfer a dependency-free open slot to SUMO on its measured lane.

    An upstream best-lane prediction can differ from SUMO's final lane change
    even though both lanes serve the same movement. Once the reserved time is
    already open, stopping for a fresh lane-specific plan adds no safety: the
    old passage has no remaining dependency to preserve and SUMO has the exact
    connection. ICV/HDV dependencies remain atomic and cannot use this path.
    The caller must latch this as a no-regret ownership handoff; a one-tick
    fallback would discard the passage and then brake for a redundant replan.
    """

    return bool(
        _passage_slot_is_open(
            passage,
            simulation_time=simulation_time,
            control_interval=control_interval,
        )
        and not passage.conflict_profile_predecessor_ids
        and not passage.conflict_profile_successor_ids
        and passage.conflict_profile_speed_cap_mps is None
    )


def _v39_native_gap_emergency_transition_detected(
    state: VehicleState,
    *,
    previous_control_mode: ControlMode | None,
    emergency_deceleration_magnitude_mps2: float,
    minimum_transition_speed_mps: float,
) -> bool:
    """Identify a dynamically material learned-to-native emergency brake."""

    threshold = float(emergency_deceleration_magnitude_mps2)
    minimum_speed = float(minimum_transition_speed_mps)
    if not math.isfinite(threshold) or threshold <= 0.0:
        raise ValueError("v39 emergency chatter threshold must be positive.")
    if not math.isfinite(minimum_speed) or minimum_speed < 0.0:
        raise ValueError("v39 emergency chatter minimum speed must be nonnegative.")
    return bool(
        not state.inside_target_junction
        and previous_control_mode is ControlMode.DREAMER_ENTER
        and max(0.0, float(state.speed)) >= minimum_speed - 1.0e-9
        and float(state.acceleration) <= -threshold + 1.0e-9
    )


def _v39_native_gap_emergency_chatter_handoff_required(
    state: VehicleState,
    *,
    simulation_time: float,
    previous_control_mode: ControlMode | None,
    previous_emergency_transition_time: float | None,
    emergency_deceleration_magnitude_mps2: float,
    minimum_transition_speed_mps: float,
    repetition_window_seconds: float,
) -> bool:
    """End learned/native ownership chattering after a repeated hard brake.

    This predicate is applied only after the native-gap transaction has proved
    that no learned ICV window overlaps the vehicle's natural passage.  A
    second learned-to-native emergency transition in a bounded interval is
    evidence of ownership chattering rather than an isolated SUMO junction
    brake. The caller converts the vehicle to a hard native occupancy rather
    than weakening any safety threshold.
    """

    now = float(simulation_time)
    window = float(repetition_window_seconds)
    previous_time = (
        None
        if previous_emergency_transition_time is None
        else float(previous_emergency_transition_time)
    )
    if (
        not math.isfinite(now)
        or now < 0.0
        or not math.isfinite(window)
        or window <= 0.0
        or (
            previous_time is not None
            and (not math.isfinite(previous_time) or previous_time > now + 1.0e-9)
        )
    ):
        raise ValueError("v39 emergency chatter timing must be valid.")
    return bool(
        previous_time is not None
        and now > previous_time + 1.0e-9
        and now - previous_time <= window + 1.0e-9
        and _v39_native_gap_emergency_transition_detected(
            state,
            previous_control_mode=previous_control_mode,
            emergency_deceleration_magnitude_mps2=(
                emergency_deceleration_magnitude_mps2
            ),
            minimum_transition_speed_mps=minimum_transition_speed_mps,
        )
    )


def _v39_native_gap_emergency_learned_continuity_required(
    request: ICVRequest,
    passage: PreparedResidualPassage,
    *,
    simulation_time: float,
    control_interval: float,
    maximum_slot_lead_seconds: float,
    maximum_natural_delay_seconds: float,
) -> bool:
    """Keep a still-executable near-term slot under continuous roadside control.

    Repeated learned/native emergency transitions are ownership chatter, but
    they do not all justify abandoning the learned passage. If the measured
    vehicle can still reach a clean, near-term slot with only a small delay
    relative to its current natural arrival, the slot remains executable. In
    that case the safe resolution is continuous roadside tracking; a stale or
    queued passage still uses the existing atomic native handoff.
    """

    now = float(simulation_time)
    interval = float(control_interval)
    maximum_lead = float(maximum_slot_lead_seconds)
    maximum_delay = float(maximum_natural_delay_seconds)
    if (
        not math.isfinite(now)
        or now < 0.0
        or not math.isfinite(interval)
        or interval <= 0.0
        or not math.isfinite(maximum_lead)
        or maximum_lead <= interval
        or not math.isfinite(maximum_delay)
        or maximum_delay < 0.0
    ):
        raise ValueError("v39 emergency learned-continuity timing is invalid.")
    if (
        request.vehicle_id != passage.vehicle_id
        or request.inside_conflict_zone
        or not request.downstream_available
        or float(request.waiting_time) > 0.1 + 1.0e-9
        or passage.conflict_profile_predecessor_ids
        or passage.conflict_profile_successor_ids
        or passage.conflict_profile_speed_cap_mps is not None
    ):
        return False
    slot_lead = float(passage.entry_time) - now
    natural_entry = max(
        now + interval,
        float(request.estimated_arrival_time),
    )
    natural_delay = float(passage.entry_time) - natural_entry
    return bool(
        math.isfinite(slot_lead)
        and math.isfinite(natural_delay)
        and slot_lead > interval + 1.0e-9
        and slot_lead <= maximum_lead + 1.0e-9
        and natural_delay >= -interval - 1.0e-9
        and natural_delay <= maximum_delay + 1.0e-9
    )


def _v39_open_slot_measured_lane_rebind(
    passage: PreparedResidualPassage,
    state: VehicleState,
    *,
    simulation_time: float,
    control_interval: float,
    movement_map: Mapping[str, Any],
    reservation_manager: SpatiotemporalReservationManager,
    blockers: Sequence[ReservationWindow],
) -> PreparedResidualPassage | None:
    """Atomically validate the final SUMO lane for an already-open slot."""

    if (
        state.inside_target_junction
        or not state.lane_id
        or state.lane_id == passage.lane_id
        or not _v39_current_lane_is_movement_entry_lane(
            movement_map,
            movement_id=state.movement_id,
            lane_id=state.lane_id,
        )
        or not _passage_slot_is_open(
            passage,
            simulation_time=simulation_time,
            control_interval=control_interval,
        )
        or passage.conflict_profile_predecessor_ids
        or passage.conflict_profile_successor_ids
        or passage.conflict_profile_speed_cap_mps is not None
    ):
        return None
    candidate_entry = float(simulation_time) + float(control_interval)
    if not all(
        math.isfinite(value) and value >= 0.0
        for value in (candidate_entry, float(control_interval))
    ) or control_interval <= 0.0:
        raise ValueError("v118 measured-lane rebind timing is invalid.")
    other_windows = tuple(
        window for window in blockers if window.vehicle_id != state.vehicle_id
    )
    verified_entry = reservation_manager.next_safe_entry(
        movement_id=passage.movement_id,
        lane_id=state.lane_id,
        initial_entry=candidate_entry,
        blockers=other_windows,
        candidate_vehicle_id=state.vehicle_id,
        predicted_entry_speed_mps=passage.predicted_entry_speed_mps,
    )
    if verified_entry > candidate_entry + 1.0e-9:
        return None
    return replace(passage, lane_id=state.lane_id)


def _sumo_approach_geometry_lane_id(
    libsumo: Any | None,
    movement_map: Mapping[str, Any],
    *,
    vehicle_id: str,
    movement_id: str,
    lane_id: str,
) -> str:
    """Resolve an upstream vehicle's concrete target-junction entry lane.

    A vehicle can still be on a connector edge when roadside planning begins.
    For movements with multiple target connections, SUMO already exposes the
    selected lane through both ``getNextLinks`` and the current best-lane
    continuation.  Accept the lane only when all available evidence reduces to
    one movement-compatible target; ambiguity remains conservative.
    """

    direct = _approach_geometry_lane_id(
        movement_map, movement_id=movement_id, lane_id=lane_id
    )
    if direct or libsumo is None or not vehicle_id:
        return direct
    movement = next(
        (
            item
            for item in movement_map.get("movements", ())
            if str(item.get("movement", "")) == movement_id
        ),
        None,
    )
    if movement is None:
        return ""
    target_lanes = {
        str(connection.get("from_lane"))
        for connection in movement.get("connection_lanes", ())
        if connection.get("from_lane")
    }
    if not target_lanes:
        return ""
    candidates: set[str] = set()
    try:
        for link in libsumo.vehicle.getNextLinks(vehicle_id):
            approached_lane = (
                str(link.get("approachedLane", link.get("lane", "")))
                if isinstance(link, Mapping)
                else str(link[0])
            )
            if approached_lane in target_lanes:
                candidates.add(approached_lane)
    except (AttributeError, IndexError, KeyError, TypeError):
        pass
    try:
        current_lane = str(libsumo.vehicle.getLaneID(vehicle_id))
        for row in libsumo.vehicle.getBestLanes(vehicle_id):
            best_lane = (
                str(row.get("laneID", row.get("lane", "")))
                if isinstance(row, Mapping)
                else str(row[0])
            )
            if best_lane != current_lane:
                continue
            continuation = (
                row.get("continuationLanes", row.get("continuation", ()))
                if isinstance(row, Mapping)
                else row[5]
            )
            candidates.update(
                str(value) for value in continuation if str(value) in target_lanes
            )
    except (AttributeError, IndexError, KeyError, TypeError):
        pass
    return next(iter(candidates)) if len(candidates) == 1 else ""


def _native_hdv_stopline_prediction(
    *,
    distance_m: float,
    current_speed_mps: float,
    movement_speed_cap_mps: float,
    comfortable_deceleration_mps2: float,
) -> tuple[float, float]:
    """Predict a native HDV's turn-aware stop-line arrival time and speed.

    SUMO applies the internal-lane speed limit as a turning vehicle reaches the
    junction.  A constant-speed extrapolation therefore predicts a fast left or
    right turn too early and makes an otherwise atomic ICV slot retreat on every
    observation.  This profile coasts until the latest comfortable braking point
    and then reaches the movement cap at the line.  It is deterministic and uses
    only state SUMO already exposes to the roadside controller.
    """

    values = (
        float(distance_m),
        float(current_speed_mps),
        float(movement_speed_cap_mps),
        float(comfortable_deceleration_mps2),
    )
    if not all(math.isfinite(value) for value in values):
        raise ValueError("Native HDV stop-line prediction values must be finite.")
    distance, speed, cap, deceleration = values
    if distance < 0.0 or speed < 0.0 or cap <= 0.0 or deceleration <= 0.0:
        raise ValueError("Native HDV stop-line prediction bounds are invalid.")
    if distance <= 1.0e-9:
        return 0.0, speed
    if speed <= 0.5:
        return distance / 0.5, speed
    target_speed = min(speed, cap)
    if target_speed >= speed - 1.0e-9:
        return distance / speed, speed
    braking_distance = max(
        0.0,
        (speed * speed - target_speed * target_speed) / (2.0 * deceleration),
    )
    if distance + 1.0e-9 >= braking_distance:
        coast_distance = max(0.0, distance - braking_distance)
        travel_time = coast_distance / speed + (speed - target_speed) / deceleration
        return travel_time, target_speed
    entry_speed = math.sqrt(max(0.0, speed * speed - 2.0 * deceleration * distance))
    return (speed - entry_speed) / deceleration, entry_speed


def _observed_internal_occupancy_window(
    state: VehicleState,
    *,
    movement_map: Mapping[str, Any],
    first_inside_time: float,
    entry_speed_mps: float,
    simulation_time: float,
    traversal_seconds: float,
    control_interval: float,
    maximum_acceleration_mps2: float = 2.6,
    committed_passage: PreparedResidualPassage | None = None,
) -> ReservationWindow:
    """Represent a live internal vehicle at conflict-point resolution."""

    if not state.inside_target_junction:
        raise ValueError("Observed internal occupancy requires an internal vehicle.")
    if committed_passage is not None and (
        committed_passage.vehicle_id != state.vehicle_id
        or committed_passage.movement_id != state.movement_id
    ):
        raise ValueError("Internal occupancy passage does not match the vehicle.")
    entry, exit_time = _stable_internal_occupancy_interval(
        first_inside_time=first_inside_time,
        simulation_time=simulation_time,
        traversal_seconds=traversal_seconds,
        control_interval=control_interval,
    )
    entry_speed = max(0.0, float(entry_speed_mps))
    geometry_lane_id = _internal_geometry_lane_id(
        movement_map,
        movement_id=state.movement_id,
        internal_lane_id=state.lane_id,
    )
    profile_speed_cap = (
        committed_passage.conflict_profile_speed_cap_mps
        if committed_passage is not None
        else None
    )
    elapsed_inside = max(0.0, float(simulation_time) - float(entry))
    expected_profile_speed = (
        min(
            float(profile_speed_cap),
            entry_speed
            + float(maximum_acceleration_mps2) * elapsed_inside,
        )
        if profile_speed_cap is not None
        else 0.0
    )
    tracking_tolerance = max(
        0.1,
        float(maximum_acceleration_mps2) * float(control_interval),
    )
    committed_profile_geometry_valid = bool(
        state.vehicle_type == "ICV"
        and committed_passage is not None
        and profile_speed_cap is not None
        and geometry_lane_id
        and entry_speed > 0.0
        and float(profile_speed_cap) + 1.0e-9 >= entry_speed
        and float(state.speed) + tracking_tolerance + 1.0e-9
        >= expected_profile_speed
    )
    geometry_prediction_valid = bool(
        geometry_lane_id
        and (
            (
                entry_speed >= 1.0
                and float(state.speed) + 1.0e-9 >= 0.5 * entry_speed
            )
            or committed_profile_geometry_valid
        )
        and simulation_time <= entry + traversal_seconds + 1.0e-9
    )
    if geometry_prediction_valid:
        source = (
            "sumo_native_hdv_internal_geometry"
            if state.vehicle_type == "HDV"
            else "icv_internal_geometry"
        )
    else:
        source = (
            "sumo_native_hdv"
            if state.vehicle_type == "HDV"
            else "icv_inside_intersection"
        )
    return ReservationWindow(
        vehicle_id=state.vehicle_id,
        movement_id=state.movement_id,
        lane_id=state.lane_id,
        entry_time=entry,
        exit_time=exit_time,
        natural_entry_time=entry,
        source=source,
        blocks_until_vehicle_clears=True,
        predicted_entry_speed_mps=entry_speed,
        # Keep the exact incoming connection even when a slow internal vehicle
        # requires the conservative full-occupancy timing fallback.  The lane
        # identity can still prove that a concrete ICV pair has no applicable
        # point, or that the vehicle's rear has already cleared that point.
        geometry_lane_id=geometry_lane_id,
        # Preserve the committed pair-local speed witness after the vehicle
        # crosses the stop line. Replacing it with an unconstrained accelerating
        # prediction makes the live snapshot contradict the transaction that
        # the actuator is still executing and can revoke the companion ICV's
        # right-of-way one tick before entry.
        conflict_profile_speed_cap_mps=(
            committed_passage.conflict_profile_speed_cap_mps
            if committed_passage is not None
            else None
        ),
        conflict_profile_control_distance_m=(
            committed_passage.conflict_profile_control_distance_m
            if committed_passage is not None
            else 0.0
        ),
        conflict_profile_predecessor_ids=(
            committed_passage.conflict_profile_predecessor_ids
            if committed_passage is not None
            else ()
        ),
        conflict_profile_minimum_pet_seconds=(
            committed_passage.conflict_profile_minimum_pet_seconds
            if committed_passage is not None
            else None
        ),
        conflict_profile_successor_ids=(
            committed_passage.conflict_profile_successor_ids
            if committed_passage is not None
            else ()
        ),
        conflict_profile_successor_minimum_pet_seconds=(
            committed_passage.conflict_profile_successor_minimum_pet_seconds
            if committed_passage is not None
            else None
        ),
    )


def _passage_has_hard_window_conflict(
    passage: PreparedResidualPassage,
    fixed_windows: Sequence[ReservationWindow],
    *,
    reservation_manager: Any,
) -> bool:
    """Revalidate one accepted passage against the current hard ST snapshot."""

    candidate = passage.as_window()
    for blocker in fixed_windows:
        if blocker.vehicle_id == passage.vehicle_id:
            continue
        if (
            passage.vehicle_id in blocker.nonblocking_vehicle_ids
            or blocker.vehicle_id in candidate.nonblocking_vehicle_ids
        ):
            continue
        same_lane = bool(
            candidate.lane_id
            and blocker.lane_id
            and candidate.lane_id == blocker.lane_id
        )
        if (
            same_lane
            and abs(candidate.entry_time - blocker.entry_time) + 1.0e-9
            < reservation_manager.config.same_lane_headway_seconds
        ):
            return True
        if reservation_manager.movements_conflict(
            candidate.movement_id, blocker.movement_id
        ) and not reservation_manager.windows_have_safe_pet(candidate, blocker):
            return True
    return False


def _atomically_resolved_hdv_st_window_ids(
    passage: PreparedResidualPassage,
    fixed_windows: Sequence[ReservationWindow],
    *,
    state_by_vehicle: Mapping[str, VehicleState],
    reservation_manager: Any,
) -> frozenset[str]:
    """Return native HDVs already separated by the current atomic ST graph.

    SUMO's junction foe bit is movement-level and may remain closed even when
    the lane-resolved ST transaction proves that two vehicles use the shared
    conflict point at PET-safe times.  Treat only the exact, geometry-resolved
    HDV windows included in the current transaction snapshot as resolved.  A
    rolling prediction with missing lane geometry, or any window that still
    overlaps the accepted passage, remains under native right-of-way control.
    """

    resolved: set[str] = set()
    for blocker in fixed_windows:
        if blocker.vehicle_id == passage.vehicle_id:
            continue
        state = state_by_vehicle.get(blocker.vehicle_id)
        if state is None or state.vehicle_type != "HDV":
            continue
        if not _is_reliable_native_hdv_conflict_profile_blocker(blocker):
            continue
        if _passage_has_hard_window_conflict(
            passage,
            (blocker,),
            reservation_manager=reservation_manager,
        ):
            continue
        resolved.add(blocker.vehicle_id)
    return frozenset(resolved)


def _unresolved_internal_conflicting_vehicle_ids(
    passage: PreparedResidualPassage,
    fixed_windows: Sequence[ReservationWindow],
    *,
    state_by_vehicle: Mapping[str, VehicleState],
    reservation_manager: Any,
    measured_cleared_pairs: AbstractSet[tuple[str, str]] = frozenset(),
    guard_icv_internal_geometry: bool = False,
) -> frozenset[str]:
    """Return live internal occupancies that forbid a priority override.

    A future slot may be safe under the ST-Graph prediction while an HDV is
    currently stopped before the pair's conflict point.  That is sufficient to
    keep approaching under SUMO's native right-of-way authority, but it is not
    sufficient evidence for disabling that authority.  Only measured
    pair-local ``nonblocking_vehicle_ids`` can release an internal occupancy.
    """

    candidate = passage.as_window()
    unresolved: set[str] = set()
    for blocker in fixed_windows:
        if blocker.vehicle_id == passage.vehicle_id:
            continue
        if (blocker.vehicle_id, passage.vehicle_id) in measured_cleared_pairs:
            # Clearing a concrete pair-local conflict point is monotonic for
            # the current traversal.  Preserve that measured fact when the ICV
            # crosses the stop line and disappears from the approach request
            # set; otherwise the same HDV is spuriously promoted back to a
            # full-junction blocker for one or more internal ticks.
            continue
        other = state_by_vehicle.get(blocker.vehicle_id)
        if other is None or not other.inside_target_junction:
            continue
        if (
            passage.vehicle_id in blocker.nonblocking_vehicle_ids
            or blocker.vehicle_id in candidate.nonblocking_vehicle_ids
        ):
            continue
        if not reservation_manager.movements_conflict(
            candidate.movement_id, blocker.movement_id
        ):
            continue
        geometry_prediction_is_authoritative = bool(
            (
                blocker.source == "sumo_native_hdv_internal_geometry"
                or (
                    blocker.source == "icv_internal_geometry"
                    and not guard_icv_internal_geometry
                )
            )
            and blocker.geometry_lane_id
            and not _passage_has_hard_window_conflict(
                passage,
                (blocker,),
                reservation_manager=reservation_manager,
            )
        )
        if geometry_prediction_is_authoritative:
            # The transaction is separated at the concrete pair-local conflict
            # point. Requiring the predecessor to leave every internal lane
            # would collapse spatial coordination back into full-junction phases.
            continue
        unresolved.add(blocker.vehicle_id)
    return frozenset(unresolved)


def _hard_st_scheduling_windows(
    windows: Sequence[ReservationWindow],
    *,
    simulation_time: float | None = None,
    native_no_regret_hard_horizon_seconds: float | None = None,
) -> tuple[ReservationWindow, ...]:
    """Separate physical commitments from uncertain rolling HDV forecasts.

    A SUMO-native HDV that has not entered the junction is a stochastic actor,
    not an atomic reservation owner.  Reclassifying every update of its rolling
    ETA as a hard conflict makes an accepted ICV slot retreat indefinitely.  Its
    state remains in the model observation and live SUMO right-of-way checks;
    only actual internal occupancy and already accepted ICV commitments lock the
    ST graph.
    """

    if simulation_time is not None and not math.isfinite(float(simulation_time)):
        raise ValueError("v39 hard-window simulation time must be finite.")
    if native_no_regret_hard_horizon_seconds is not None and (
        not math.isfinite(float(native_no_regret_hard_horizon_seconds))
        or float(native_no_regret_hard_horizon_seconds) < 0.0
    ):
        raise ValueError("v39 native ICV hard-window horizon is invalid.")
    result: list[ReservationWindow] = []
    for window in windows:
        if _is_rolling_native_hdv_window(window):
            continue
        # A handoff to SUMO transfers longitudinal/right-of-way ownership.  It
        # does not make a far-away approach vehicle an immutable reservation
        # for every learned ICV.  Keep only a short near-entry horizon hard;
        # the live SUMO arbiter and TTC shield remain authoritative farther
        # upstream.  ``None`` preserves the legacy all-hard behavior for
        # callers that have not opted into the bounded handoff contract.
        if (
            simulation_time is not None
            and native_no_regret_hard_horizon_seconds is not None
            and window.source == _NATIVE_NO_REGRET_ICV_SOURCE
            and window.entry_time
            > float(simulation_time)
            + float(native_no_regret_hard_horizon_seconds)
            + 1.0e-9
        ):
            continue
        result.append(window)
    return tuple(result)


def _statutory_priority_rolling_hdv_windows(
    windows: Sequence[ReservationWindow],
    *,
    icv_yield_pairs: AbstractSet[tuple[str, str]],
    active_icv_ids: AbstractSet[str],
) -> tuple[ReservationWindow, ...]:
    """Add only rolling HDVs that a currently active ICV must legally yield to.

    A generic HDV ETA remains a stochastic observation and cannot own an
    atomic lock.  SUMO's exact response relation is different: excluding a
    priority HDV from the initial feasible set produces a slot that the native
    junction logic will correctly refuse to execute.  Per-window nonblocking
    ICV ids and conflict-point geometry still preserve safe spatial overlap.
    """

    priority_hdv_ids = {
        str(hdv_id)
        for hdv_id, icv_id in icv_yield_pairs
        if str(icv_id) in active_icv_ids
    }
    return tuple(
        window
        for window in windows
        if _is_rolling_native_hdv_window(window)
        and window.vehicle_id in priority_hdv_ids
    )


def _merge_only_conflict_pair(
    reservation_manager: SpatiotemporalReservationManager,
    *,
    left_movement_id: str,
    right_movement_id: str,
) -> bool:
    """Return whether a conflict relation is an outgoing-lane merge only.

    The network extractor can report the same physical point in both
    ``crossing_points`` and ``merge_points``. That is still a genuine
    trajectory crossing; treating it as a mere downstream headway can let two
    vehicles enter the point together. A reduced headway is therefore allowed
    only when the relation has no simultaneous merge-point evidence.
    """

    relation = reservation_manager.conflict_matrix.get(left_movement_id, {}).get(
        right_movement_id, {}
    )
    evidence = relation.get("geometry_evidence", {})
    crossing_points = tuple(evidence.get("crossing_points", ()))
    merge_points = tuple(evidence.get("merge_points", ()))
    if crossing_points and merge_points:
        return False
    points = crossing_points + merge_points
    outgoing_lanes = {
        str(point.get("outgoing_lane", ""))
        for point in points
        if isinstance(point, Mapping)
    }
    return bool(points and outgoing_lanes == {next(iter(outgoing_lanes), "")}) and (
        "" not in outgoing_lanes
    )


def _temporal_gap_order(
    candidate: ReservationWindow,
    blocker: ReservationWindow,
    *,
    reservation_manager: SpatiotemporalReservationManager,
    candidate_leading_minimum_gap_seconds: float,
    blocker_leading_minimum_gap_seconds: float,
) -> str | None:
    """Classify a pair only when every shared point has one safe order."""

    intervals = reservation_manager.pair_conflict_intervals(candidate, blocker)
    if not intervals:
        return "nonconflicting"
    candidate_leading_gap = float(candidate_leading_minimum_gap_seconds)
    blocker_leading_gap = float(blocker_leading_minimum_gap_seconds)
    if not all(
        math.isfinite(gap) and gap >= 0.0
        for gap in (candidate_leading_gap, blocker_leading_gap)
    ):
        raise ValueError("Temporal gap minima must be finite and non-negative.")
    candidate_leads = all(
        candidate_interval[1] + candidate_leading_gap <= blocker_interval[0] + 1.0e-9
        for candidate_interval, blocker_interval in intervals
    )
    blocker_leads = all(
        blocker_interval[1] + blocker_leading_gap <= candidate_interval[0] + 1.0e-9
        for candidate_interval, blocker_interval in intervals
    )
    if candidate_leads and not blocker_leads:
        return "candidate_leads"
    if blocker_leads and not candidate_leads:
        return "blocker_leads"
    return None


def _statutory_priority_windows_with_temporal_filter(
    windows: Sequence[ReservationWindow],
    *,
    icv_yield_pairs: AbstractSet[tuple[str, str]],
    active_icv_ids: AbstractSet[str],
    states: Mapping[str, VehicleState] | None = None,
    requests: Sequence[ICVRequest] = (),
    reservation_manager: SpatiotemporalReservationManager | None = None,
    simulation_time: float | None = None,
    commitment_distance_m: float = 30.0,
    commitment_horizon_seconds: float = 2.0,
    merge_headway_seconds: float = 0.8,
    minimum_temporal_pet_seconds: float = 1.5,
    minimum_candidate_leading_hdv_pet_seconds: float | None = None,
) -> tuple[
    tuple[ReservationWindow, ...],
    frozenset[tuple[str, str]],
    frozenset[tuple[str, str]],
]:
    """Build the statutory HDV view without turning rolling forecasts red.

    The legacy helper intentionally remains fail-closed when no live context is
    supplied.  The v73 controller supplies live states and requests and uses a
    two-level contract:

    * a rolling HDV forecast is a hard graph owner only inside the near
      commitment boundary (or its predicted conflict point is imminent);
    * an exact lane-resolved temporal order releases that pair locally.  A
      common outgoing lane uses the SUMO longitudinal headway; a genuine
      crossing keeps the configured PET floor.

    The returned pair sets are audit/authority evidence, not a global priority
    override.  Every released pair is still checked by the live shield.
    """

    priority_pairs = {
        (str(hdv_id), str(icv_id))
        for hdv_id, icv_id in icv_yield_pairs
        if str(icv_id) in active_icv_ids
    }
    if states is None or reservation_manager is None or simulation_time is None:
        return (
            _statutory_priority_rolling_hdv_windows(
                windows,
                icv_yield_pairs=icv_yield_pairs,
                active_icv_ids=active_icv_ids,
            ),
            frozenset(),
            frozenset(),
        )
    candidate_leading_hdv_pet = (
        float(minimum_temporal_pet_seconds)
        if minimum_candidate_leading_hdv_pet_seconds is None
        else float(minimum_candidate_leading_hdv_pet_seconds)
    )
    values = (
        float(simulation_time),
        float(commitment_distance_m),
        float(commitment_horizon_seconds),
        float(merge_headway_seconds),
        float(minimum_temporal_pet_seconds),
        candidate_leading_hdv_pet,
    )
    if (
        not all(math.isfinite(value) for value in values)
        or values[0] < 0.0
        or min(values[1:]) < 0.0
    ):
        raise ValueError("v73 statutory temporal-filter bounds are invalid.")
    request_by_id = {
        request.vehicle_id: request
        for request in requests
        if request.vehicle_id in active_icv_ids
        and request.downstream_available
        and not request.inside_conflict_zone
    }
    release_pairs: set[tuple[str, str]] = set()
    deferred_pairs: set[tuple[str, str]] = set()
    selected: list[ReservationWindow] = []
    for window in windows:
        if not _is_rolling_native_hdv_window(window):
            continue
        pair_ids = sorted(
            pair for pair in priority_pairs if pair[0] == window.vehicle_id
        )
        if not pair_ids:
            continue
        retained = False
        nonblocking_ids = set(window.nonblocking_vehicle_ids)
        hdv_state = states.get(window.vehicle_id)
        for hdv_id, icv_id in pair_ids:
            request = request_by_id.get(icv_id)
            icv_state = states.get(icv_id)
            if request is None or hdv_state is None or icv_state is None:
                retained = True
                continue
            candidate_entry = max(values[0], float(request.estimated_arrival_time))
            candidate = ReservationWindow(
                vehicle_id=icv_id,
                movement_id=request.movement_id,
                lane_id=request.lane_id,
                entry_time=candidate_entry,
                exit_time=(
                    candidate_entry + reservation_manager.config.traversal_seconds
                ),
                natural_entry_time=float(request.estimated_arrival_time),
                source="v73_native_temporal_gap_probe",
                predicted_entry_speed_mps=max(0.5, float(request.speed)),
            )
            merge_only = _merge_only_conflict_pair(
                reservation_manager,
                left_movement_id=request.movement_id,
                right_movement_id=window.movement_id,
            )
            blocker_leading_gap = (
                values[3]
                if merge_only
                else max(values[4], reservation_manager.config.minimum_pet)
            )
            candidate_leading_gap = values[3] if merge_only else values[5]
            order = _temporal_gap_order(
                candidate,
                window,
                reservation_manager=reservation_manager,
                candidate_leading_minimum_gap_seconds=candidate_leading_gap,
                blocker_leading_minimum_gap_seconds=blocker_leading_gap,
            )
            if order in {"candidate_leads", "blocker_leads", "nonconflicting"}:
                nonblocking_ids.add(icv_id)
                release_pairs.add((hdv_id, icv_id))
                continue
            hdv_distance = hdv_state.distance_to_stop_line
            icv_distance = icv_state.distance_to_stop_line
            near_commitment = bool(
                (
                    hdv_distance is not None
                    and math.isfinite(float(hdv_distance))
                    and float(hdv_distance) <= values[1] + 1.0e-9
                )
                or (
                    icv_distance is not None
                    and math.isfinite(float(icv_distance))
                    and float(icv_distance) <= values[1] + 1.0e-9
                )
                or float(window.entry_time) - values[0] <= values[2] + 1.0e-9
                or candidate_entry - values[0] <= values[2] + 1.0e-9
            )
            if near_commitment:
                retained = True
            else:
                deferred_pairs.add((hdv_id, icv_id))
        if retained or nonblocking_ids:
            selected.append(
                replace(
                    window,
                    nonblocking_vehicle_ids=frozenset(nonblocking_ids),
                )
            )
    return tuple(selected), frozenset(release_pairs), frozenset(deferred_pairs)


def _yielding_hdv_gap_critical_windows(
    windows: Sequence[ReservationWindow],
    *,
    requests: Sequence[ICVRequest],
    hdv_yield_pairs: AbstractSet[tuple[str, str]],
    verified_open_pairs: AbstractSet[tuple[str, str]],
    reservation_manager: SpatiotemporalReservationManager,
    simulation_time: float,
    traversal_seconds: float,
    maximum_entry_speed_mps: float,
    maximum_acceleration_mps2: float,
    movement_entry_speed_caps: Mapping[str, float] | None = None,
    transactional_preview_pairs: AbstractSet[tuple[str, str]] = frozenset(),
) -> tuple[
    tuple[ReservationWindow, ...],
    tuple[ReservationWindow, ...],
    frozenset[tuple[str, str]],
]:
    """Keep right-of-way preference separate from collision-free gap safety.

    SUMO's junction request matrix already arbitrates ordinary crossing
    priority.  At a later downstream merge, preserve the natural conflict-point
    order without delegating collision avoidance to emergency braking.  Every
    unsafe overlapping pair enters the hard transaction view unless the pair is
    owned by an explicit, still-reversible HDV-response transaction.  Such a
    preview is not crossing authority: the live TTC/PET gate and the response
    handshake remain active until SUMO's physical response is observed.  A
    failed preview is removed from ``transactional_preview_pairs`` and returns
    to the ordinary HDV-first hard schedule on the next atomic solve.
    """

    values = (
        float(simulation_time),
        float(traversal_seconds),
        float(maximum_entry_speed_mps),
        float(maximum_acceleration_mps2),
    )
    if not all(math.isfinite(value) for value in values):
        raise ValueError("v57 yielding-HDV gap values must be finite.")
    now, traversal, maximum_speed, maximum_acceleration = values
    if now < 0.0 or min(traversal, maximum_speed, maximum_acceleration) <= 0.0:
        raise ValueError("v57 yielding-HDV gap bounds are invalid.")

    request_by_id = {
        request.vehicle_id: request
        for request in requests
        if request.downstream_available and not request.inside_conflict_zone
    }
    rolling_by_id = {
        window.vehicle_id: window
        for window in windows
        if _is_rolling_native_hdv_window(window)
    }
    critical_by_hdv: dict[str, set[str]] = {}
    critical_pairs: set[tuple[str, str]] = set()
    for hdv_id, icv_id in sorted(hdv_yield_pairs):
        pair = (str(hdv_id), str(icv_id))
        if pair in verified_open_pairs:
            continue
        request = request_by_id.get(pair[1])
        hdv_window = rolling_by_id.get(pair[0])
        if request is None or hdv_window is None:
            continue
        if not reservation_manager.movements_have_merge_conflict(
            request.movement_id, hdv_window.movement_id
        ):
            continue
        reachable_speed = math.sqrt(
            max(
                0.0,
                float(request.speed) ** 2
                + 2.0 * maximum_acceleration * float(request.distance_to_stop_line),
            )
        )
        predicted_speed = min(maximum_speed, reachable_speed)
        movement_cap = (movement_entry_speed_caps or {}).get(request.movement_id)
        if movement_cap is not None:
            predicted_speed = min(predicted_speed, max(0.0, float(movement_cap)))
        candidate_entry = max(now, float(request.estimated_arrival_time))
        candidate = ReservationWindow(
            vehicle_id=request.vehicle_id,
            movement_id=request.movement_id,
            lane_id=request.lane_id,
            entry_time=candidate_entry,
            exit_time=candidate_entry + traversal,
            natural_entry_time=candidate_entry,
            source="v57_yielding_hdv_gap_candidate",
            predicted_entry_speed_mps=predicted_speed,
        )
        if reservation_manager.windows_have_safe_pet(candidate, hdv_window):
            continue
        if pair in transactional_preview_pairs:
            continue
        critical_by_hdv.setdefault(pair[0], set()).add(pair[1])
        critical_pairs.add(pair)

    annotated = tuple(
        replace(
            window,
            nonblocking_vehicle_ids=(
                frozenset(window.nonblocking_vehicle_ids)
                - frozenset(critical_by_hdv.get(window.vehicle_id, ()))
            ),
        )
        if window.vehicle_id in critical_by_hdv
        else window
        for window in windows
    )
    critical_windows = tuple(
        window
        for window in annotated
        if _is_rolling_native_hdv_window(window)
        and window.vehicle_id in critical_by_hdv
    )
    return annotated, critical_windows, frozenset(critical_pairs)


def _v39_hdv_yield_preview_reversible(
    *,
    hdv: Any,
    icv: Any,
    commit_distance_m: float,
    hdv_commit_distance_m: float,
    comfortable_deceleration_mps2: float,
    hdv_comfortable_deceleration_mps2: float,
    stop_line_buffer_m: float,
) -> bool:
    """Return whether an ICV-first HDV-yield preview can still be revoked.

    This is deliberately a kinematic boundary, not a priority decision.  A
    preview lets the ICV continue under SUMO's native right-of-way negotiation
    while it remains stoppable.  The ICV commit distance is an advisory
    planning boundary, not a red-line trigger: an ICV may be inside that
    distance and still safely take an ICV-first slot when the priority HDV is
    far enough away to brake before the conflict point.  The response
    transaction is revoked only when the ICV is physically irreversible or the
    HDV can no longer respond before the stop line.
    """

    values = (
        float(commit_distance_m),
        float(hdv_commit_distance_m),
        float(comfortable_deceleration_mps2),
        float(hdv_comfortable_deceleration_mps2),
        float(stop_line_buffer_m),
    )
    if (
        not all(math.isfinite(value) for value in values)
        or min(values[:4]) <= 0.0
        or values[4] < 0.0
    ):
        raise ValueError("v39 HDV-yield preview bounds are invalid.")
    if bool(getattr(hdv, "inside_target_junction", False)) or bool(
        getattr(icv, "inside_target_junction", False)
    ):
        return False
    hdv_distance = max(0.0, float(getattr(hdv, "distance_to_stop_line", 0.0) or 0.0))
    hdv_speed = max(0.0, float(getattr(hdv, "speed", 0.0)))
    # ``commit_distance_m`` is retained in the contract and validated above,
    # but it must not become a distance-triggered virtual red.  The physical
    # irreversibility check below is the actual ICV boundary.
    _ = values[0]
    if hdv_distance <= values[1] + 1.0e-9:
        return False
    if _approach_is_physically_irreversible(
        icv,
        braking_deceleration_mps2=values[2],
    ):
        return False
    # Assume the native response can begin on this tick (reaction time is
    # handled by the bounded handshake).  If even that response cannot stop the
    # HDV before the line, holding an ICV-first preview would be unsafe.
    hdv_stopping_distance = hdv_speed * hdv_speed / (2.0 * values[3])
    return hdv_distance > hdv_stopping_distance + values[4] + 1.0e-9


def _conditionally_nonblocking_verified_native_gap_windows(
    windows: Sequence[ReservationWindow],
    *,
    states: Mapping[str, VehicleState],
    requests: Sequence[ICVRequest],
    native_priority: _NativeHDVPriorityRelations,
    active_icv_ids: AbstractSet[str],
    reservation_manager: SpatiotemporalReservationManager,
    simulation_time: float,
    traversal_seconds: float,
    maximum_icv_acceleration_mps2: float,
    maximum_icv_entry_speed_mps: float,
    minimum_leading_hdv_pet_seconds: float,
    maximum_hdv_speed_mps: float,
    maximum_hdv_stopline_distance_m: float,
    maximum_icv_speed_mps: float,
    maximum_icv_stopline_distance_m: float,
    transaction_ready_icv_ids: AbstractSet[str] = frozenset(),
) -> tuple[
    tuple[ReservationWindow, ...],
    frozenset[tuple[str, str]],
    frozenset[tuple[str, str]],
]:
    """Expose a pair-local gap only with explicit live SUMO evidence.

    This is a transactional handoff, not a priority-rule override. The HDV
    remains represented in the hard ST graph and is nonblocking only for one
    low-speed ICV. A stopped, explicitly closed HDV may hand off its unused
    right. A stopped HDV may also be released when SUMO explicitly reports the
    observed ICV foe's next connection open; unlike a moving forecast, this is
    live evidence that SUMO is holding the stationary foe for the current gap.
    A moving HDV still requires both open-link evidence and a kinematic restart
    trajectory that clears every shared conflict point before the HDV by the
    leading PET. Internal, unobserved, ambiguous, or merely instantaneously open
    moving relations remain hard constraints. The third return value identifies
    continuity-only pairs whose already prepared ICV passage must be preserved
    rather than reopened for a new optimization transaction.
    """

    limits = (
        float(maximum_hdv_speed_mps),
        float(maximum_hdv_stopline_distance_m),
        float(maximum_icv_speed_mps),
        float(maximum_icv_stopline_distance_m),
    )
    if not all(math.isfinite(value) and value >= 0.0 for value in limits):
        raise ValueError("v39 stopped-HDV handoff limits must be non-negative.")
    physical_values = (
        float(simulation_time),
        float(traversal_seconds),
        float(maximum_icv_acceleration_mps2),
        float(maximum_icv_entry_speed_mps),
        float(minimum_leading_hdv_pet_seconds),
    )
    if (
        not all(math.isfinite(value) for value in physical_values)
        or physical_values[0] < 0.0
        or min(physical_values[1:]) <= 0.0
    ):
        raise ValueError("v64 verified-gap trajectory values are invalid.")
    exact_pairs = set(native_priority.exact_icv_yield_pairs)
    observed_foe_pairs = (
        set(native_priority.foe_pairs)
        | set(native_priority.exact_hdv_yield_pairs)
        | exact_pairs
    )
    closed_hdv_ids = set(native_priority.explicitly_closed_hdv_ids)
    open_icv_ids = set(native_priority.explicitly_open_icv_ids)
    request_by_id = {request.vehicle_id: request for request in requests}
    rolling_by_id = {
        window.vehicle_id: window
        for window in windows
        if _is_rolling_native_hdv_window(window)
    }
    eligible_pairs: set[tuple[str, str]] = set()
    transaction_continuity_pairs: set[tuple[str, str]] = set()
    for hdv_id, icv_id in exact_pairs | observed_foe_pairs:
        if icv_id not in active_icv_ids:
            continue
        hdv = states.get(hdv_id)
        icv = states.get(icv_id)
        if hdv is None or icv is None:
            continue
        if (
            hdv.vehicle_type != "HDV"
            or icv.vehicle_type != "ICV"
            or hdv.inside_target_junction
            or icv.inside_target_junction
        ):
            continue
        hdv_distance = hdv.distance_to_stop_line
        icv_distance = icv.distance_to_stop_line
        if hdv_distance is None or icv_distance is None:
            continue
        icv_within_release_distance = bool(
            max(0.0, float(icv_distance)) <= limits[3] + 1.0e-9
        )
        icv_service_ready = bool(
            max(0.0, float(icv.speed)) <= limits[2] + 1.0e-9
            and icv_within_release_distance
        )
        stopped_hdv_at_line = bool(
            max(0.0, float(hdv.speed)) <= limits[0] + 1.0e-9
            and max(0.0, float(hdv_distance)) <= limits[1] + 1.0e-9
        )
        stopped_closed_hdv = bool(hdv_id in closed_hdv_ids and stopped_hdv_at_line)
        # Preserve an already prepared continuous approach when the native
        # right-of-way relation says this HDV yields and its observed stop proves
        # that response.  The caller admits only passages at the transaction-lock
        # boundary, so this cannot create a new rule-generated trajectory or make
        # a far speculative reservation irrevocable.
        stopped_priority_yield_continuity = bool(
            (hdv_id, icv_id) in native_priority.hdv_yield_pairs
            and icv_id in transaction_ready_icv_ids
            and stopped_hdv_at_line
        )
        explicitly_open_pair = bool(
            icv_id in open_icv_ids and (hdv_id, icv_id) in observed_foe_pairs
        )
        stopped_explicit_open_gap = bool(explicitly_open_pair and stopped_hdv_at_line)
        stopped_explicit_open_continuity = bool(
            stopped_explicit_open_gap and icv_id in transaction_ready_icv_ids
        )
        request = request_by_id.get(icv_id)
        hdv_window = rolling_by_id.get(hdv_id)
        verified_leading_gap = False
        if explicitly_open_pair and request is not None and hdv_window is not None:
            distance = max(0.0, float(icv_distance))
            speed = max(0.0, float(icv.speed))
            acceleration = physical_values[2]
            line_speed = min(
                physical_values[3],
                math.sqrt(max(0.0, speed * speed + 2.0 * acceleration * distance)),
            )
            line_delay = (
                0.0 if distance <= 1.0e-9 else (line_speed - speed) / acceleration
            )
            candidate = ReservationWindow(
                vehicle_id=icv_id,
                movement_id=request.movement_id,
                lane_id=request.lane_id,
                entry_time=physical_values[0] + max(0.0, line_delay),
                exit_time=(
                    physical_values[0] + max(0.0, line_delay) + physical_values[1]
                ),
                natural_entry_time=physical_values[0],
                source="v64_verified_open_gap_restart_probe",
                predicted_entry_speed_mps=max(1.0e-6, line_speed),
            )
            intervals = reservation_manager.pair_conflict_intervals(
                candidate, hdv_window
            )
            verified_leading_gap = bool(intervals) and all(
                icv_interval[1] + physical_values[4] <= hdv_interval[0] + 1.0e-9
                for icv_interval, hdv_interval in intervals
            )
        # A stopped foe still requires the low-speed service-ready contract.
        # A moving foe is different: ``verified_leading_gap`` already proves
        # every shared conflict-point interval with the live rolling state.
        # Requiring the ICV to slow below the stopped-vehicle threshold first
        # destroys that safe gap and deterministically creates stop-and-go
        # control. Keep the release local to the configured stop-line band;
        # a farther advisory gap remains reversible soft-risk context.
        if (
            stopped_priority_yield_continuity
            or (icv_service_ready and (stopped_closed_hdv or stopped_explicit_open_gap))
            or (icv_within_release_distance and verified_leading_gap)
        ):
            eligible_pairs.add((hdv_id, icv_id))
        if stopped_priority_yield_continuity or stopped_explicit_open_continuity:
            transaction_continuity_pairs.add((hdv_id, icv_id))

    by_hdv: dict[str, set[str]] = {}
    for hdv_id, icv_id in eligible_pairs:
        by_hdv.setdefault(hdv_id, set()).add(icv_id)
    annotated = tuple(
        replace(
            window,
            nonblocking_vehicle_ids=(
                frozenset(window.nonblocking_vehicle_ids)
                | frozenset(by_hdv.get(window.vehicle_id, ()))
            ),
        )
        if _is_rolling_native_hdv_window(window) and window.vehicle_id in by_hdv
        else window
        for window in windows
    )
    return (
        annotated,
        frozenset(eligible_pairs),
        frozenset(transaction_continuity_pairs),
    )


def _explicit_open_service_ready_soft_hdv_windows(
    windows: Sequence[ReservationWindow],
    *,
    states: Mapping[str, VehicleState],
    native_priority: _NativeHDVPriorityRelations,
    active_icv_ids: AbstractSet[str],
    maximum_icv_speed_mps: float,
    maximum_icv_stopline_distance_m: float,
    transaction_locked_icv_ids: AbstractSet[str] = frozenset(),
    transaction_lock_distance_m: float | None = None,
    comfortable_deceleration_mps2: float = 2.8,
    maximum_stopped_hdv_speed_mps: float = 0.15,
    maximum_stopped_hdv_distance_m: float = 0.5,
    verified_moving_hdv_response_pairs: AbstractSet[tuple[str, str]] = frozenset(),
) -> tuple[tuple[ReservationWindow, ...], frozenset[tuple[str, str]]]:
    """Expose SUMO's current legal gap only to the learned soft-risk layer.

    Internal occupancy never enters this path.  An approaching native HDV is
    removed from one service-ready ICV's EFSS hard set only while SUMO reports
    that exact ICV connection open.  The raw rolling window remains available
    to the model and live TTC/PET shield.  Closing the connection on the next
    tick removes the annotation and atomically revalidates the passage.
    """

    lock_distance = (
        float(maximum_icv_stopline_distance_m)
        if transaction_lock_distance_m is None
        else float(transaction_lock_distance_m)
    )
    limits = (
        float(maximum_icv_speed_mps),
        float(maximum_icv_stopline_distance_m),
        lock_distance,
        float(comfortable_deceleration_mps2),
        float(maximum_stopped_hdv_speed_mps),
        float(maximum_stopped_hdv_distance_m),
    )
    if (
        not all(math.isfinite(value) and value >= 0.0 for value in limits)
        or limits[3] <= 0.0
    ):
        raise ValueError("v82 explicit-open soft-gap limits must be non-negative.")
    open_service_ready_ids: set[str] = set()
    for vehicle_id in active_icv_ids:
        state = states.get(vehicle_id)
        if not (
            vehicle_id in native_priority.observed_icv_link_ids
            and vehicle_id in native_priority.explicitly_open_icv_ids
            and state is not None
            and state.vehicle_type == "ICV"
            and not state.inside_target_junction
            and state.distance_to_stop_line is not None
        ):
            continue
        speed = max(0.0, float(state.speed))
        distance = max(0.0, float(state.distance_to_stop_line))
        legacy_service_ready = bool(
            speed <= limits[0] + 1.0e-9 and distance <= limits[1] + 1.0e-9
        )
        transaction_service_ready = bool(
            vehicle_id in transaction_locked_icv_ids
            and distance <= limits[2] + 1.0e-9
            and (
                speed <= limits[0] + 1.0e-9
                or _approach_is_physically_irreversible(
                    state,
                    braking_deceleration_mps2=limits[3],
                )
            )
        )
        if legacy_service_ready or transaction_service_ready:
            open_service_ready_ids.add(vehicle_id)
    eligible_pairs = {
        (hdv_id, icv_id)
        for hdv_id, icv_id in native_priority.icv_yield_pairs
        if icv_id in open_service_ready_ids
        and (
            (hdv_id, icv_id) in verified_moving_hdv_response_pairs
            or (
                (hdv_state := states.get(hdv_id)) is not None
                and hdv_state.vehicle_type == "HDV"
                and not hdv_state.inside_target_junction
                and hdv_state.distance_to_stop_line is not None
                and max(0.0, float(hdv_state.speed)) <= limits[4] + 1.0e-9
                and max(0.0, float(hdv_state.distance_to_stop_line))
                <= limits[5] + 1.0e-9
            )
        )
        and any(
            window.vehicle_id == hdv_id and _is_rolling_native_hdv_window(window)
            for window in windows
        )
    }
    by_hdv: dict[str, set[str]] = {}
    for hdv_id, icv_id in eligible_pairs:
        by_hdv.setdefault(hdv_id, set()).add(icv_id)
    annotated = tuple(
        replace(
            window,
            nonblocking_vehicle_ids=(
                frozenset(window.nonblocking_vehicle_ids)
                | frozenset(by_hdv.get(window.vehicle_id, ()))
            ),
        )
        if _is_rolling_native_hdv_window(window) and window.vehicle_id in by_hdv
        else window
        for window in windows
    )
    return annotated, frozenset(eligible_pairs)


def _starvation_native_handoff_candidate_ids(
    requests: Sequence[ICVRequest],
    *,
    states: Mapping[str, VehicleState],
    native_priority: _NativeHDVPriorityRelations,
    rollback_count_by_vehicle: Mapping[str, int],
    existing_native_vehicle_ids: AbstractSet[str],
    minimum_waiting_time_seconds: float,
    minimum_rollback_count: int,
    maximum_speed_mps: float,
    maximum_stopline_distance_m: float,
) -> frozenset[str]:
    """Select repeatedly failed ICVs for the native SUMO Wait contract."""

    limits = (
        float(minimum_waiting_time_seconds),
        float(maximum_speed_mps),
        float(maximum_stopline_distance_m),
    )
    if (
        not all(math.isfinite(value) and value >= 0.0 for value in limits)
        or int(minimum_rollback_count) <= 0
    ):
        raise ValueError("v93 starvation-handoff bounds are invalid.")
    candidates: set[str] = set()
    for request in requests:
        vehicle_id = request.vehicle_id
        state = states.get(vehicle_id)
        if (
            vehicle_id in existing_native_vehicle_ids
            or vehicle_id not in native_priority.observed_icv_link_ids
            or state is None
            or state.vehicle_type != "ICV"
            or state.inside_target_junction
            or not request.downstream_available
            or state.distance_to_stop_line is None
        ):
            continue
        if (
            max(float(request.waiting_time), float(state.waiting_time)) + 1.0e-9
            < limits[0]
            or int(rollback_count_by_vehicle.get(vehicle_id, 0))
            < int(minimum_rollback_count)
            or max(0.0, float(state.speed)) > limits[1] + 1.0e-9
            or max(0.0, float(state.distance_to_stop_line)) > limits[2] + 1.0e-9
        ):
            continue
        candidates.add(vehicle_id)
    return frozenset(sorted(candidates))


def _verified_native_gap_replan_vehicle_ids(
    eligible_pairs: AbstractSet[tuple[str, str]],
    *,
    accepted_vehicle_ids: AbstractSet[str],
    committed_vehicle_ids: AbstractSet[str],
    locked_vehicle_ids: AbstractSet[str],
) -> frozenset[str]:
    """Request one atomic replan for each newly verified native gap.

    Once the resulting passage is accepted, its timestamp is part of the
    transaction and must not be regenerated from ``now`` on every roadside
    tick.  Revalidation drops the passage and its lock marker if later traffic
    makes that timestamp unsafe.
    """

    return frozenset(
        icv_id
        for _hdv_id, icv_id in eligible_pairs
        if icv_id in accepted_vehicle_ids
        and icv_id not in committed_vehicle_ids
        and icv_id not in locked_vehicle_ids
    )


class V39ModelDrivenController(RuleController):
    """Model-owned ICV coordination with a minimal physical safety boundary."""

    def __init__(
        self,
        *,
        movement_map: dict[str, Any],
        conflict_matrix: dict[str, Any],
        phase_library: dict[str, Any],
        hdv_rule_config: Any,
        rule_config: dict[str, Any],
        hierarchical_runtime: Any | None = None,
        policy_backend: V39PolicyBackend,
        replay_config: V39ReplayConfig,
        action_config: V39ActionConfig | None = None,
        joint_config: JointCoordinationConfig | None = None,
        vlm_guidance_provider: Any | None = None,
        diffusion_risk_provider: Any | None = None,
    ) -> None:
        del hierarchical_runtime
        self.policy_backend = policy_backend
        self.replay_config = replay_config
        self.action_config = action_config or V39ActionConfig(
            maximum_icvs=replay_config.maximum_icvs
        )
        self.joint_config = joint_config or _joint_config_from_rule_config(rule_config)
        if self.joint_config.maximum_controlled_icvs != self.action_config.maximum_icvs:
            raise ValueError("v39 action and coordination slot counts differ.")
        self.vlm_guidance_provider = vlm_guidance_provider
        self.diffusion_risk_provider = diffusion_risk_provider
        super().__init__(
            movement_map=movement_map,
            conflict_matrix=conflict_matrix,
            phase_library=phase_library,
            hdv_rule_config=hdv_rule_config,
            rule_config=rule_config,
            hierarchical_runtime=None,
        )
        if self.hdv_execution_mode != "sumo_native":
            raise ValueError("v39 requires HDVs to remain under SUMO native control.")
        configured_ttc_floor = rule_config.get("coordination", {}).get(
            "v39_live_ttc_shield_floor_seconds", _LIVE_TTC_SHIELD_FLOOR_SECONDS
        )
        self._v39_live_ttc_shield_floor_seconds = float(configured_ttc_floor)
        if not math.isfinite(self._v39_live_ttc_shield_floor_seconds) or (
            self._v39_live_ttc_shield_floor_seconds
            < _LIVE_TTC_SHIELD_FLOOR_SECONDS
        ):
            raise ValueError(
                "v39 live TTC shield floor must be finite and at least 1.5 seconds."
            )
        observation_distance = float(rule_config["request"]["control_zone_distance"])
        self.scene_encoder = JointSceneEncoder(
            JointObservationConfig(
                maximum_icvs=self.action_config.maximum_icvs,
                maximum_hdvs=int(
                    rule_config.get("coordination", {}).get(
                        "joint_maximum_observed_hdvs", 32
                    )
                ),
                control_zone_distance_m=observation_distance,
                position_scale_m=observation_distance,
                planning_horizon_seconds=self.joint_config.planning_horizon_seconds,
            ),
            junction_center=_joint_junction_center(movement_map),
        )
        self.efss_projector = V26ResidualCoordinationProjector(
            self.reservation_manager,
            self.joint_config,
            allow_future_after_dynamic_occupancy=True,
            trajectory_maximum_deceleration_mps2=(
                self.joint_config.comfortable_deceleration_mps2
            ),
            # The Actor's direct delay residual remains bounded by
            # V39ActionConfig. EFSS needs the complete planning window so the
            # atomic decoder can place lower-ranked vehicles after conflicts.
            efss_maximum_slot_delay_seconds=(
                self.joint_config.planning_horizon_seconds
            ),
        )
        self.codec = V39FeasibleResidualCodec(self.action_config)
        coordination = rule_config.get("coordination", {})
        self._v39_mixed_traffic_recovery_maximum_icv_penetration = float(
            coordination.get(
                "v39_mixed_traffic_recovery_maximum_icv_penetration",
                1.0,
            )
        )
        # Native-gap, stalled-lane, and bounded-bypass recovery require a
        # material HDV population that can create exogenous blockage. Under
        # extreme ICV dominance they repeatedly dissolve a useful joint
        # reservation, creating service tails and combinatorial replans.
        _v39_mixed_traffic_recovery_enabled(
            configured=True,
            icv_penetration=replay_config.icv_penetration,
            maximum_icv_penetration=(
                self._v39_mixed_traffic_recovery_maximum_icv_penetration
            ),
        )
        self._v39_actor_churn_efss_fallback_enabled = bool(
            coordination.get("v39_actor_churn_efss_fallback_enabled", False)
        )
        self._v39_actor_churn_efss_fallback_minimum_icv_penetration = float(
            coordination.get(
                "v39_actor_churn_efss_fallback_minimum_icv_penetration",
                0.8,
            )
        )
        self._v39_actor_churn_efss_fallback_minimum_rollback_count = int(
            coordination.get(
                "v39_actor_churn_efss_fallback_minimum_rollback_count",
                128,
            )
        )
        _v39_actor_churn_efss_fallback_required(
            configured=self._v39_actor_churn_efss_fallback_enabled,
            already_active=False,
            icv_penetration=replay_config.icv_penetration,
            minimum_icv_penetration=(
                self._v39_actor_churn_efss_fallback_minimum_icv_penetration
            ),
            transaction_lock_rollback_count=0,
            minimum_transaction_lock_rollback_count=(
                self._v39_actor_churn_efss_fallback_minimum_rollback_count
            ),
        )
        self._v39_actor_churn_efss_fallback_backend = V39EFSSBaselinePolicyBackend()
        self._v39_internal_conflict_hold_ttc_seconds = float(
            coordination.get("v39_internal_conflict_hold_ttc_seconds", 0.5)
        )
        self._v39_internal_icv_geometry_guard_enabled = bool(
            coordination.get("v39_internal_icv_geometry_guard_enabled", False)
            or replay_config.icv_penetration
            >= float(
                coordination.get(
                    "v39_internal_icv_geometry_guard_min_penetration", 0.8
                )
            )
        )
        self._v39_internal_icv_geometry_guard_min_penetration = float(
            coordination.get("v39_internal_icv_geometry_guard_min_penetration", 0.8)
        )
        if not (
            math.isfinite(self._v39_internal_icv_geometry_guard_min_penetration)
            and 0.0 <= self._v39_internal_icv_geometry_guard_min_penetration <= 1.0
        ):
            raise ValueError("v39 internal ICV guard penetration threshold is invalid.")
        if not math.isfinite(self._v39_internal_conflict_hold_ttc_seconds) or (
            self._v39_internal_conflict_hold_ttc_seconds <= 0.0
        ):
            raise ValueError("v39 internal conflict hold TTC must be positive.")
        self.trajectory_planner = QuinticLongitudinalPlanner(
            SmoothTrajectoryConfig(
                control_interval_seconds=self.timing.vehicle_decision_interval,
                maximum_acceleration_mps2=self.joint_config.maximum_acceleration_mps2,
                maximum_deceleration_mps2=(
                    self.joint_config.comfortable_deceleration_mps2
                ),
                maximum_jerk_mps3=float(coordination.get("v39_maximum_jerk_mps3", 4.0)),
                speed_limit_mps=self.joint_config.maximum_entry_speed_mps,
            )
        )
        self._maximum_recoverable_initial_deceleration_mps2 = max(
            self.joint_config.comfortable_deceleration_mps2,
            abs(float(rule_config.get("safety", {}).get("maximum_deceleration", -6.0))),
        )
        if not math.isfinite(self._maximum_recoverable_initial_deceleration_mps2):
            raise ValueError("v39 recoverable initial deceleration must be finite.")
        self.replay_recorder = V39ReplayRecorder(replay_config)
        self.wait_controller.mode = "kinematic_stop"
        self.wait_controller.stop_line_buffer = max(
            0.5, float(rule_config["safety"]["stop_line_buffer"])
        )
        # In the learning contract, every controllable ICV is an Actor/EFSS
        # participant as soon as it enters the roadside zone.  SUMO-native
        # ownership remains available only for explicit route-resolution or
        # fail-safe handoffs; it is not the default for an isolated ICV.
        self._learned_icv_authority_enabled = bool(
            coordination.get("v39_learned_icv_authority_enabled", False)
        )
        self._conflict_local_execution_enabled = bool(
            coordination.get("v39_conflict_local_execution_enabled", False)
        )
        self._native_capture_service_order_protection_enabled = bool(
            coordination.get(
                "v39_native_capture_service_order_protection_enabled", False
            )
        )
        self._junction_priority_override_enabled = bool(
            coordination.get("v39_junction_priority_override_enabled", True)
        )
        self._priority_override_unverified_hdv_arrival_horizon_seconds = float(
            coordination.get(
                "v39_priority_override_unverified_hdv_arrival_horizon_seconds",
                1.5,
            )
        )
        if (
            not math.isfinite(
                self._priority_override_unverified_hdv_arrival_horizon_seconds
            )
            or self._priority_override_unverified_hdv_arrival_horizon_seconds <= 0.0
        ):
            raise ValueError(
                "v39 unverified-HDV priority arrival horizon must be positive."
            )
        self._internal_target_speed_hold_enabled = bool(
            coordination.get("v39_internal_target_speed_hold_enabled", False)
        )
        self._conservative_multilane_geometry_enabled = bool(
            coordination.get("v39_conservative_multilane_geometry_enabled", False)
        )
        self._future_slot_stop_staging_enabled = bool(
            coordination.get("v39_future_slot_stop_staging_enabled", False)
        )
        # Near the physical commitment boundary, a future roadside slot must
        # not become a virtual traffic light when only SUMO-owned traffic is
        # involved.  This bounded executor delegates one tick to SUMO's native
        # right-of-way logic while retaining the roadside reservation and all
        # ICV-ICV atomic exclusions.
        self._native_gap_tick_arbitration_enabled = bool(
            coordination.get("v39_native_gap_tick_arbitration_enabled", False)
        )
        self._same_stream_leader_native_follow_configured = bool(
            coordination.get(
                "v39_same_stream_leader_native_follow_enabled",
                False,
            )
        )
        self._same_stream_leader_native_follow_maximum_icv_penetration = float(
            coordination.get(
                "v39_same_stream_leader_native_follow_maximum_icv_penetration",
                1.0,
            )
        )
        self._same_stream_leader_native_follow_enabled = (
            _v39_mixed_traffic_recovery_enabled(
                configured=self._same_stream_leader_native_follow_configured,
                icv_penetration=replay_config.icv_penetration,
                maximum_icv_penetration=(
                    self._same_stream_leader_native_follow_maximum_icv_penetration
                ),
            )
        )
        self._same_stream_leader_native_follow_maximum_gap_m = float(
            coordination.get(
                "v39_same_stream_leader_native_follow_maximum_gap_m",
                15.0,
            )
        )
        if (
            not math.isfinite(
                self._same_stream_leader_native_follow_maximum_gap_m
            )
            or self._same_stream_leader_native_follow_maximum_gap_m <= 0.0
        ):
            raise ValueError(
                "v39 same-stream leader native-follow gap must be positive."
            )
        self._native_gap_exact_link_ttc_override_enabled = bool(
            coordination.get(
                "v39_native_gap_exact_link_ttc_override_enabled",
                False,
            )
        )
        self._native_gap_tick_arbitration_distance_m = float(
            coordination.get("v39_native_gap_tick_arbitration_distance_m", 2.0)
        )
        if (
            not math.isfinite(self._native_gap_tick_arbitration_distance_m)
            or self._native_gap_tick_arbitration_distance_m <= 0.0
        ):
            raise ValueError("v39 native-gap arbitration distance must be positive.")
        self._native_gap_emergency_handoff_deceleration_mps2 = float(
            coordination.get(
                "v39_native_gap_emergency_handoff_deceleration_mps2", 4.4
            )
        )
        if (
            not math.isfinite(
                self._native_gap_emergency_handoff_deceleration_mps2
            )
            or self._native_gap_emergency_handoff_deceleration_mps2 <= 0.0
        ):
            raise ValueError(
                "v39 native-gap emergency handoff deceleration must be positive."
            )
        self._native_gap_emergency_handoff_minimum_speed_mps = float(
            coordination.get(
                "v39_native_gap_emergency_handoff_minimum_speed_mps", 4.0
            )
        )
        if (
            not math.isfinite(
                self._native_gap_emergency_handoff_minimum_speed_mps
            )
            or self._native_gap_emergency_handoff_minimum_speed_mps < 0.0
        ):
            raise ValueError(
                "v39 native-gap emergency handoff minimum speed must be "
                "nonnegative."
            )
        self._native_gap_emergency_handoff_repetition_window_seconds = float(
            coordination.get(
                "v39_native_gap_emergency_handoff_repetition_window_seconds", 3.0
            )
        )
        if (
            not math.isfinite(
                self._native_gap_emergency_handoff_repetition_window_seconds
            )
            or self._native_gap_emergency_handoff_repetition_window_seconds <= 0.0
        ):
            raise ValueError(
                "v39 native-gap emergency handoff repetition window must be "
                "positive."
            )
        self._native_gap_emergency_learned_continuity_maximum_slot_lead_seconds = (
            float(
                coordination.get(
                    "v39_native_gap_emergency_learned_continuity_maximum_slot_lead_seconds",
                    5.0,
                )
            )
        )
        if (
            not math.isfinite(
                self._native_gap_emergency_learned_continuity_maximum_slot_lead_seconds
            )
            or self._native_gap_emergency_learned_continuity_maximum_slot_lead_seconds
            <= self.timing.vehicle_decision_interval
        ):
            raise ValueError(
                "v39 emergency learned-continuity slot lead must exceed the "
                "vehicle decision interval."
            )
        self._native_gap_emergency_learned_continuity_maximum_natural_delay_seconds = (
            float(
                coordination.get(
                    "v39_native_gap_emergency_learned_continuity_maximum_natural_delay_seconds",
                    2.5,
                )
            )
        )
        if (
            not math.isfinite(
                self._native_gap_emergency_learned_continuity_maximum_natural_delay_seconds
            )
            or self._native_gap_emergency_learned_continuity_maximum_natural_delay_seconds
            < 0.0
        ):
            raise ValueError(
                "v39 emergency learned-continuity natural delay must be "
                "nonnegative."
            )
        self._no_stop_progress_execution_enabled = bool(
            coordination.get("v39_no_stop_progress_execution_enabled", False)
        )
        self._transient_service_recovery_barrier_enabled = bool(
            coordination.get(
                "v39_transient_service_recovery_barrier_enabled", False
            )
        )
        self._transient_service_recovery_barrier_distance_m = float(
            coordination.get(
                "v39_transient_service_recovery_barrier_distance_m", 3.0
            )
        )
        if (
            not math.isfinite(
                self._transient_service_recovery_barrier_distance_m
            )
            or self._transient_service_recovery_barrier_distance_m <= 0.0
        ):
            raise ValueError(
                "v39 transient service-recovery distance must be positive."
            )
        configured_arrival_band = coordination.get(
            "v39_work_conserving_arrival_band_seconds"
        )
        self._work_conserving_arrival_band_seconds = (
            None
            if configured_arrival_band is None
            else float(configured_arrival_band)
        )
        if self._work_conserving_arrival_band_seconds is not None and (
            not math.isfinite(self._work_conserving_arrival_band_seconds)
            or self._work_conserving_arrival_band_seconds <= 0.0
        ):
            raise ValueError("v39 work-conserving arrival band must be positive.")
        self._kinetic_progress_precedence_enabled = bool(
            coordination.get("v39_kinetic_progress_precedence_enabled", False)
        )
        self._kinetic_progress_minimum_speed_mps = float(
            coordination.get("v39_kinetic_progress_minimum_speed_mps", 10.0)
        )
        self._kinetic_progress_minimum_speed_advantage_mps = float(
            coordination.get(
                "v39_kinetic_progress_minimum_speed_advantage_mps", 4.0
            )
        )
        self._kinetic_progress_maximum_arrival_lag_seconds = float(
            coordination.get(
                "v39_kinetic_progress_maximum_arrival_lag_seconds", 2.0
            )
        )
        self._kinetic_progress_maximum_stopping_margin_m = float(
            coordination.get(
                "v39_kinetic_progress_maximum_stopping_margin_m", 15.0
            )
        )
        self._kinetic_progress_maximum_yielding_wait_seconds = float(
            coordination.get(
                "v39_kinetic_progress_maximum_yielding_wait_seconds", 0.5
            )
        )
        self._kinetic_progress_maximum_actor_priority_disadvantage = float(
            coordination.get(
                "v39_kinetic_progress_maximum_actor_priority_disadvantage", 0.12
            )
        )
        kinetic_progress_values = (
            self._kinetic_progress_minimum_speed_mps,
            self._kinetic_progress_minimum_speed_advantage_mps,
            self._kinetic_progress_maximum_arrival_lag_seconds,
            self._kinetic_progress_maximum_stopping_margin_m,
            self._kinetic_progress_maximum_yielding_wait_seconds,
            self._kinetic_progress_maximum_actor_priority_disadvantage,
        )
        if (
            not all(
                math.isfinite(value) and value >= 0.0
                for value in kinetic_progress_values
            )
            or self._kinetic_progress_minimum_speed_mps <= 0.0
            or self._kinetic_progress_minimum_speed_advantage_mps <= 0.0
            or self._kinetic_progress_maximum_arrival_lag_seconds <= 0.0
            or self._kinetic_progress_maximum_stopping_margin_m <= 0.0
            or self._kinetic_progress_maximum_actor_priority_disadvantage > 1.0
        ):
            raise ValueError("v124 kinetic-progress precedence config is invalid.")
        self._bounded_work_conserving_bypass_enabled = (
            _v39_mixed_traffic_recovery_enabled(
                configured=bool(
                    coordination.get(
                        "v39_bounded_work_conserving_bypass_enabled", False
                    )
                ),
                icv_penetration=replay_config.icv_penetration,
                maximum_icv_penetration=(
                    self._v39_mixed_traffic_recovery_maximum_icv_penetration
                ),
            )
        )
        self._bounded_work_conserving_require_parallel_lane_evidence = bool(
            coordination.get(
                "v39_bounded_work_conserving_require_parallel_lane_evidence",
                False,
            )
        )
        self._bounded_work_conserving_minimum_rollback_count = int(
            coordination.get(
                "v39_bounded_work_conserving_minimum_rollback_count", 3
            )
        )
        self._bounded_work_conserving_maximum_bypasses_per_claimant = int(
            coordination.get(
                "v39_bounded_work_conserving_maximum_bypasses_per_claimant", 3
            )
        )
        self._bounded_work_conserving_maximum_candidate_rollback_count = int(
            coordination.get(
                "v39_bounded_work_conserving_maximum_candidate_rollback_count",
                0,
            )
        )
        self._bounded_work_conserving_maximum_claimant_distance_m = float(
            coordination.get(
                "v39_bounded_work_conserving_maximum_claimant_distance_m", 1.5
            )
        )
        self._bounded_work_conserving_minimum_claimant_efss_delay_seconds = float(
            coordination.get(
                "v39_bounded_work_conserving_minimum_claimant_efss_delay_seconds",
                1.0,
            )
        )
        self._bounded_work_conserving_minimum_candidate_speed_mps = float(
            coordination.get(
                "v39_bounded_work_conserving_minimum_candidate_speed_mps", 4.0
            )
        )
        self._bounded_work_conserving_maximum_candidate_wait_seconds = float(
            coordination.get(
                "v39_bounded_work_conserving_maximum_candidate_wait_seconds", 0.5
            )
        )
        self._bounded_work_conserving_maximum_candidate_efss_delay_seconds = float(
            coordination.get(
                "v39_bounded_work_conserving_maximum_candidate_efss_delay_seconds",
                self.timing.vehicle_decision_interval,
            )
        )
        self._bounded_work_conserving_candidate_arrival_horizon_seconds = float(
            coordination.get(
                "v39_bounded_work_conserving_candidate_arrival_horizon_seconds",
                10.0,
            )
        )
        self._bounded_work_conserving_minimum_actor_priority_advantage = float(
            coordination.get(
                "v39_bounded_work_conserving_minimum_actor_priority_advantage",
                0.02,
            )
        )
        bounded_work_conserving_values = (
            self._bounded_work_conserving_maximum_claimant_distance_m,
            self._bounded_work_conserving_minimum_claimant_efss_delay_seconds,
            self._bounded_work_conserving_minimum_candidate_speed_mps,
            self._bounded_work_conserving_maximum_candidate_wait_seconds,
            self._bounded_work_conserving_maximum_candidate_efss_delay_seconds,
            self._bounded_work_conserving_candidate_arrival_horizon_seconds,
            self._bounded_work_conserving_minimum_actor_priority_advantage,
        )
        if (
            self._bounded_work_conserving_minimum_rollback_count <= 0
            or self._bounded_work_conserving_maximum_bypasses_per_claimant <= 0
            or self._bounded_work_conserving_maximum_candidate_rollback_count < 0
            or not all(
                math.isfinite(value) and value >= 0.0
                for value in bounded_work_conserving_values
            )
            or self._bounded_work_conserving_candidate_arrival_horizon_seconds
            <= 0.0
            or self._bounded_work_conserving_minimum_actor_priority_advantage > 1.0
        ):
            raise ValueError("v131 bounded work-conserving config is invalid.")
        self._native_icv_priority_tie_break_enabled = bool(
            coordination.get("v39_native_icv_priority_tie_break_enabled", False)
        )
        self._native_icv_priority_maximum_arrival_lag_seconds = float(
            coordination.get(
                "v39_native_icv_priority_maximum_arrival_lag_seconds", 1.0
            )
        )
        self._native_icv_priority_actor_override_margin = float(
            coordination.get("v39_native_icv_priority_actor_override_margin", 0.1)
        )
        self._native_icv_priority_turn_hierarchy_only = bool(
            coordination.get("v39_native_icv_priority_turn_hierarchy_only", False)
        )
        if (
            not math.isfinite(
                self._native_icv_priority_maximum_arrival_lag_seconds
            )
            or self._native_icv_priority_maximum_arrival_lag_seconds < 0.0
            or not math.isfinite(self._native_icv_priority_actor_override_margin)
            or not 0.0 <= self._native_icv_priority_actor_override_margin <= 1.0
        ):
            raise ValueError("v108 native-ICV priority tie config is invalid.")
        # Rolling native HDV predictions remain observations until they enter
        # a short physical commitment boundary. Pair-local temporal ordering
        # lets an ICV use a safe gap without creating a junction-wide phase.
        self._v39_priority_commitment_distance_m = float(
            coordination.get("v39_statutory_priority_commitment_distance_m", 30.0)
        )
        self._v39_priority_commitment_horizon_seconds = float(
            coordination.get("v39_statutory_priority_commitment_horizon_seconds", 2.0)
        )
        self._v39_native_merge_headway_seconds = float(
            coordination.get(
                "v39_native_merge_headway_seconds",
                coordination.get("same_lane_headway_seconds", 0.8),
            )
        )
        self._v39_native_temporal_gap_pet_seconds = float(
            coordination.get(
                "v39_native_temporal_gap_pet_seconds",
                self.reservation_manager.config.minimum_pet,
            )
        )
        self._v39_icv_lane_change_mode = int(
            coordination.get("v39_icv_lane_change_mode", 512)
        )
        self._v39_icv_lane_change_restore_mode = int(
            coordination.get("v39_icv_lane_change_restore_mode", 1621)
        )
        self._v39_stalled_parallel_lane_native_choice_enabled = (
            _v39_mixed_traffic_recovery_enabled(
                configured=bool(
                    coordination.get(
                        "v39_stalled_parallel_lane_native_choice_enabled", False
                    )
                ),
                icv_penetration=replay_config.icv_penetration,
                maximum_icv_penetration=(
                    self._v39_mixed_traffic_recovery_maximum_icv_penetration
                ),
            )
        )
        self._v39_stalled_parallel_lane_minimum_wait_seconds = float(
            coordination.get(
                "v39_stalled_parallel_lane_minimum_wait_seconds", 4.0
            )
        )
        self._v39_stalled_parallel_lane_minimum_rollback_count = int(
            coordination.get(
                "v39_stalled_parallel_lane_minimum_rollback_count", 3
            )
        )
        self._v39_stalled_parallel_lane_maximum_speed_mps = float(
            coordination.get(
                "v39_stalled_parallel_lane_maximum_speed_mps", 0.1
            )
        )
        self._v39_stalled_parallel_lane_maximum_distance_m = float(
            coordination.get(
                "v39_stalled_parallel_lane_maximum_distance_m", 1.5
            )
        )
        self._v39_stalled_parallel_lane_follower_distance_m = float(
            coordination.get(
                "v39_stalled_parallel_lane_follower_distance_m", 400.0
            )
        )
        self._v39_stalled_parallel_lane_minimum_follower_speed_mps = float(
            coordination.get(
                "v39_stalled_parallel_lane_minimum_follower_speed_mps", 4.0
            )
        )
        self._transaction_lock_distance_m = float(
            coordination.get("joint_immediate_commitment_distance_m", 12.5)
        )
        self._transaction_lock_horizon_seconds = float(
            coordination.get("v39_transaction_lock_horizon_seconds", 3.0)
        )
        self._stoppable_replan_hold_seconds = float(
            coordination.get(
                "joint_stoppable_replan_hold_seconds",
                3.0 * self.timing.vehicle_decision_interval,
            )
        )
        # A provisional slot is allowed to change when a rolling HDV
        # observation becomes concrete.  Keep its exact arrival profile for
        # only the final short approach window; before that, the vehicle uses
        # the physical stopping envelope and retains free-flow progress.
        self._provisional_profile_tracking_horizon_seconds = float(
            coordination.get(
                "v39_provisional_profile_tracking_horizon_seconds",
                2.0,
            )
        )
        self._native_no_regret_on_rolling_hdv_rollback = bool(
            coordination.get(
                "v39_native_no_regret_on_rolling_hdv_rollback",
                False,
            )
        )
        # A future slot is an advisory coordination plan until the vehicle is
        # close enough for its atomic crossing contract to matter.  If the
        # plan would otherwise park an ICV at the line while only a rolling
        # HDV forecast blocks it, SUMO's native junction arbitration can make
        # the pair-local right-of-way decision without discarding safety.
        self._native_advisory_slot_handoff_enabled = bool(
            coordination.get("v39_native_advisory_slot_handoff_enabled", False)
        )
        self._native_advisory_slot_handoff_distance_m = float(
            coordination.get("v39_native_advisory_slot_handoff_distance_m", 2.0)
        )
        self._explicit_open_native_capture_enabled = (
            _v39_mixed_traffic_recovery_enabled(
                configured=bool(
                    coordination.get(
                        "v39_explicit_open_native_capture_enabled", False
                    )
                ),
                icv_penetration=replay_config.icv_penetration,
                maximum_icv_penetration=(
                    self._v39_mixed_traffic_recovery_maximum_icv_penetration
                ),
            )
        )
        self._explicit_open_native_capture_replan_reversible_locks = bool(
            coordination.get(
                "v39_explicit_open_native_capture_replan_reversible_locks",
                False,
            )
        )
        self._explicit_open_native_capture_distance_m = float(
            coordination.get("v39_explicit_open_native_capture_distance_m", 6.5)
        )
        self._explicit_open_native_capture_minimum_speed_mps = float(
            coordination.get("v39_explicit_open_native_capture_minimum_speed_mps", 0.0)
        )
        self._explicit_open_native_capture_maximum_speed_mps = float(
            coordination.get("v39_explicit_open_native_capture_maximum_speed_mps", 5.0)
        )
        self._explicit_open_native_capture_minimum_duration_seconds = float(
            coordination.get(
                "v39_explicit_open_native_capture_minimum_duration_seconds", 0.4
            )
        )
        self._explicit_open_native_capture_minimum_projection_delay_seconds = float(
            coordination.get(
                "v39_explicit_open_native_capture_minimum_projection_delay_seconds",
                0.0,
            )
        )
        self._explicit_open_native_capture_since: dict[str, float] = {}
        self._explicit_open_native_capture_vehicle_ids: set[str] = set()
        self._forecast_delay_native_capture_enabled = bool(
            coordination.get("v39_forecast_delay_native_capture_enabled", False)
        )
        self._forecast_delay_native_capture_minimum_delay_seconds = float(
            coordination.get(
                "v39_forecast_delay_native_capture_minimum_delay_seconds", 2.0
            )
        )
        self._forecast_delay_native_capture_maximum_distance_m = float(
            coordination.get(
                "v39_forecast_delay_native_capture_maximum_distance_m", 60.0
            )
        )
        self._forecast_delay_native_capture_minimum_wait_seconds = float(
            coordination.get(
                "v39_forecast_delay_native_capture_minimum_wait_seconds", 0.0
            )
        )
        # If a provisional slot is invalidated only by other SUMO-owned ICVs,
        # the native junction arbiter can resolve that local encounter without
        # inserting a controller-owned stop.  HDV or learned reservations still
        # keep the fail-closed replan path.
        self._native_replan_on_native_icv_conflict = bool(
            coordination.get("v39_native_replan_on_native_icv_conflict", True)
        )
        # A reservation without a concrete ICV-ICV dependency is advisory.
        # SUMO's native car-following/right-of-way path is the lower-latency
        # executor for that free-flow case; the learned trajectory layer is
        # reserved for an actual cooperative conflict.
        self._native_free_flow_slot_handoff_enabled = bool(
            coordination.get("v39_native_free_flow_slot_handoff_enabled", False)
        )
        # Native-handoff ICVs remain hard blockers only for the short interval
        # in which their predicted entry is imminent.  Upstream vehicles are
        # still visible to the RSSM and SUMO, but must not serialize the whole
        # junction while they are far from the conflict point.
        self._native_no_regret_hard_horizon_seconds = float(
            coordination.get("v39_native_no_regret_hard_horizon_seconds", 1.5)
        )
        # A native handoff is advisory while an ICV is upstream.  Once it
        # reaches this near-junction boundary, return ownership to the learned
        # roadside cohort so the policy can coordinate the actual entry.
        self._native_no_regret_reactivation_distance_m = float(
            coordination.get(
                "v39_native_no_regret_reactivation_distance_m",
                self._v39_priority_commitment_distance_m,
            )
        )
        self._provisional_cumulative_replan_delay_seconds = float(
            coordination.get(
                "v39_provisional_cumulative_replan_delay_seconds",
                self.joint_config.planning_horizon_seconds,
            )
        )
        self._stopped_hdv_handoff_enabled = bool(
            coordination.get("v39_stopped_hdv_handoff_enabled", True)
        )
        self._stopped_hdv_handoff_limits = (
            float(
                coordination.get("v39_stopped_hdv_handoff_maximum_hdv_speed_mps", 0.15)
            ),
            float(
                coordination.get("v39_stopped_hdv_handoff_maximum_hdv_distance_m", 0.5)
            ),
            float(
                coordination.get("v39_stopped_hdv_handoff_maximum_icv_speed_mps", 0.5)
            ),
            float(
                coordination.get("v39_stopped_hdv_handoff_maximum_icv_distance_m", 1.5)
            ),
        )
        self._starvation_native_handoff_enabled = bool(
            coordination.get("v39_starvation_native_handoff_enabled", True)
        )
        self._starvation_native_handoff_minimum_wait_seconds = float(
            coordination.get("v39_starvation_native_handoff_minimum_wait_seconds", 6.0)
        )
        self._starvation_native_handoff_minimum_rollback_count = int(
            coordination.get("v39_starvation_native_handoff_minimum_rollback_count", 3)
        )
        self._starvation_native_handoff_maximum_speed_mps = float(
            coordination.get("v39_starvation_native_handoff_maximum_speed_mps", 0.5)
        )
        self._starvation_native_handoff_maximum_distance_m = float(
            coordination.get(
                "v39_starvation_native_handoff_maximum_distance_m",
                self._stopped_hdv_handoff_limits[3]
                + self.wait_controller.stop_line_buffer,
            )
        )
        # Legal ICV-first relations use a bounded HDV-response transaction.
        # This suppresses only a rolling forecast while the ICV remains
        # reversibly stoppable; live TTC/PET and SUMO remain authoritative.
        self._v39_yield_response_preview_enabled = bool(
            coordination.get("v39_yield_response_preview_enabled", True)
        )
        self._v39_yield_response_preview_commit_distance_m = float(
            coordination.get("v39_yield_response_preview_commit_distance_m", 28.0)
        )
        self._v39_yield_response_preview_hdv_commit_distance_m = float(
            coordination.get("v39_yield_response_preview_hdv_commit_distance_m", 2.0)
        )
        self._v39_yield_response_preview_hdv_deceleration_mps2 = float(
            coordination.get(
                "v39_yield_response_preview_hdv_deceleration_mps2",
                coordination.get("hdv_comfortable_deceleration", 4.2),
            )
        )
        self._v39_yield_response_preview_response_threshold_mps2 = float(
            coordination.get("v39_yield_response_preview_response_threshold_mps2", -0.5)
        )
        self._v39_yield_response_preview_response_duration_seconds = float(
            coordination.get(
                "v39_yield_response_preview_response_duration_seconds",
                self.timing.vehicle_decision_interval,
            )
        )
        if (
            min(
                self._transaction_lock_distance_m,
                self._transaction_lock_horizon_seconds,
            )
            <= 0.0
        ):
            raise ValueError("v39 two-stage reservation boundaries must be positive.")
        if (
            not math.isfinite(self._v39_priority_commitment_distance_m)
            or self._v39_priority_commitment_distance_m < 0.0
            or not math.isfinite(self._v39_priority_commitment_horizon_seconds)
            or self._v39_priority_commitment_horizon_seconds < 0.0
            or not math.isfinite(self._v39_native_merge_headway_seconds)
            or self._v39_native_merge_headway_seconds < 0.0
            or not math.isfinite(self._v39_native_temporal_gap_pet_seconds)
            or self._v39_native_temporal_gap_pet_seconds < 0.0
            or not 0 <= self._v39_icv_lane_change_mode <= 65535
            or not 0 <= self._v39_icv_lane_change_restore_mode <= 65535
            or not math.isfinite(
                self._v39_stalled_parallel_lane_minimum_wait_seconds
            )
            or self._v39_stalled_parallel_lane_minimum_wait_seconds < 0.0
            or self._v39_stalled_parallel_lane_minimum_rollback_count <= 0
            or not math.isfinite(
                self._v39_stalled_parallel_lane_maximum_speed_mps
            )
            or self._v39_stalled_parallel_lane_maximum_speed_mps < 0.0
            or not math.isfinite(
                self._v39_stalled_parallel_lane_maximum_distance_m
            )
            or self._v39_stalled_parallel_lane_maximum_distance_m <= 0.0
            or not math.isfinite(
                self._v39_stalled_parallel_lane_follower_distance_m
            )
            or self._v39_stalled_parallel_lane_follower_distance_m
            <= self._v39_stalled_parallel_lane_maximum_distance_m
            or not math.isfinite(
                self._v39_stalled_parallel_lane_minimum_follower_speed_mps
            )
            or self._v39_stalled_parallel_lane_minimum_follower_speed_mps < 0.0
        ):
            raise ValueError(
                "v39 temporal priority bounds must be finite and non-negative."
            )
        if (
            not math.isfinite(self._stoppable_replan_hold_seconds)
            or self._stoppable_replan_hold_seconds < 0.0
        ):
            raise ValueError("v39 replan hold must be finite and non-negative.")
        if (
            not math.isfinite(self._provisional_profile_tracking_horizon_seconds)
            or self._provisional_profile_tracking_horizon_seconds < 0.0
        ):
            raise ValueError(
                "v39 provisional profile horizon must be finite and non-negative."
            )
        if (
            not math.isfinite(self._provisional_cumulative_replan_delay_seconds)
            or self._provisional_cumulative_replan_delay_seconds < 0.0
        ):
            raise ValueError(
                "v39 provisional cumulative replan delay must be finite and "
                "non-negative."
            )
        if (
            not math.isfinite(self._native_advisory_slot_handoff_distance_m)
            or self._native_advisory_slot_handoff_distance_m < 0.0
        ):
            raise ValueError(
                "v39 native advisory handoff distance must be finite and non-negative."
            )
        if not all(
            math.isfinite(value) and value >= 0.0
            for value in (
                self._explicit_open_native_capture_distance_m,
                self._explicit_open_native_capture_minimum_speed_mps,
                self._explicit_open_native_capture_maximum_speed_mps,
                self._explicit_open_native_capture_minimum_duration_seconds,
                self._explicit_open_native_capture_minimum_projection_delay_seconds,
                self._forecast_delay_native_capture_minimum_delay_seconds,
                self._forecast_delay_native_capture_maximum_distance_m,
                self._forecast_delay_native_capture_minimum_wait_seconds,
            )
        ):
            raise ValueError(
                "v100 explicit-open native capture bounds must be finite and "
                "non-negative."
            )
        if (
            not math.isfinite(self._native_no_regret_hard_horizon_seconds)
            or self._native_no_regret_hard_horizon_seconds < 0.0
        ):
            raise ValueError(
                "v39 native ICV hard-window horizon must be finite and non-negative."
            )
        if (
            not math.isfinite(self._native_no_regret_reactivation_distance_m)
            or self._native_no_regret_reactivation_distance_m < 0.0
        ):
            raise ValueError(
                "v39 native ICV reactivation distance must be finite and non-negative."
            )
        if not all(
            math.isfinite(value) and value >= 0.0
            for value in self._stopped_hdv_handoff_limits
        ):
            raise ValueError(
                "v39 stopped-HDV handoff limits must be finite and non-negative."
            )
        if (
            not all(
                math.isfinite(value) and value >= 0.0
                for value in (
                    self._starvation_native_handoff_minimum_wait_seconds,
                    self._starvation_native_handoff_maximum_speed_mps,
                    self._starvation_native_handoff_maximum_distance_m,
                )
            )
            or self._starvation_native_handoff_minimum_rollback_count <= 0
        ):
            raise ValueError("v39 starvation native-handoff limits are invalid.")
        if (
            not math.isfinite(self._v39_yield_response_preview_commit_distance_m)
            or self._v39_yield_response_preview_commit_distance_m <= 0.0
            or not math.isfinite(self._v39_yield_response_preview_hdv_commit_distance_m)
            or self._v39_yield_response_preview_hdv_commit_distance_m < 0.0
            or not math.isfinite(self._v39_yield_response_preview_hdv_deceleration_mps2)
            or self._v39_yield_response_preview_hdv_deceleration_mps2 <= 0.0
            or not math.isfinite(
                self._v39_yield_response_preview_response_threshold_mps2
            )
            or self._v39_yield_response_preview_response_threshold_mps2 > 0.0
            or not math.isfinite(
                self._v39_yield_response_preview_response_duration_seconds
            )
            or self._v39_yield_response_preview_response_duration_seconds
            < self.timing.vehicle_decision_interval - 1.0e-9
        ):
            raise ValueError("v39 HDV-yield response preview bounds are invalid.")
        if self._stopped_hdv_handoff_enabled and self._stopped_hdv_handoff_limits[
            3
        ] + 1.0e-9 < float(self.wait_controller.stop_line_buffer):
            raise ValueError(
                "v39 verified-gap ICV distance must cover the stop-line buffer."
            )
        self._initialize_v39_state()

    def _initialize_v39_state(self) -> None:
        self.scene_encoder.reset()
        reset = getattr(self.policy_backend, "reset", None)
        if callable(reset):
            reset()
        self._v39_actor_churn_efss_fallback_backend.reset()
        self.replay_recorder.reset()
        self._latest_encoding: V39SceneEncoding | None = None
        self._latest_decoded: V39DecodedAction | None = None
        self._latest_commit: STGraphCommitResult | None = None
        self._latest_fixed_windows: tuple[ReservationWindow, ...] = ()
        self._latest_soft_hdv_windows: tuple[ReservationWindow, ...] = ()
        self._latest_v39_queue_blocked_request_ids: frozenset[str] = frozenset()
        self._latest_slot_ids: tuple[str | None, ...] = ()
        self._latest_service_age: dict[str, float] = {}
        self._commands: list[_VehicleCommand] = []
        self._accepted_passages: dict[str, PreparedResidualPassage] = {}
        self._committed_passages: dict[str, PreparedResidualPassage] = {}
        self._provisional_passages: dict[str, PreparedResidualPassage] = {}
        self._provisional_anchor_entry_times: dict[str, float] = {}
        self._cohort_replan_deferred_vehicle_ids: set[str] = set()
        # A passage planned while SUMO was still on an upstream/ambiguous lane
        # is only a provisional geometry hypothesis.  When the concrete
        # movement-entry lane appears, the old hypothesis must be retired
        # before the next actor/graph solve; otherwise its timestamp can be
        # physically missed while the vehicle was handed to native routing.
        self._v39_route_lane_unresolved_vehicle_ids: set[str] = set()
        self._v39_route_lane_replan_required_vehicle_ids: set[str] = set()
        self._trajectory_profiles: dict[str, ArrivalProfile] = {}
        self._provisional_profile_bound_vehicle_ids: set[str] = set()
        self._provisional_observed_hdv_ids: dict[str, frozenset[str]] = {}
        self._transaction_observed_hdv_ids: dict[str, frozenset[str]] = {}
        self._required_replan_hdv_ids: dict[str, frozenset[str]] = {}
        self._externally_invalidated_anchor_vehicle_ids: set[str] = set()
        # A revoked provisional slot must not hand the vehicle from a hard
        # stop straight back to SUMO's native arbitration.  Keep a small
        # controller-owned marker so the vehicle follows a smooth stopping
        # envelope until the next transactional solve installs a replacement
        # slot.  This is a safety handoff, not a policy target.
        self._replan_safe_approach_vehicle_ids: set[str] = set()
        self._replan_hold_until_by_vehicle: dict[str, float] = {}
        # A rolling, unconnected HDV forecast cannot own an atomic ST lock. If
        # it invalidates a reversible ICV option, finish this junction under
        # SUMO's native right-of-way instead of repeatedly granting and
        # revoking the same vehicle. The failed option remains in replay and
        # therefore keeps a direct teacher-free learning signal.
        self._native_no_regret_vehicle_ids: set[str] = set()
        self._v39_native_no_regret_priority_vehicle_ids: set[str] = set()
        self._starvation_native_handoff_vehicle_ids: set[str] = set()
        self._rollback_count_by_vehicle: Counter[str] = Counter()
        # A safety rollback invalidates an absolute timestamp, not the learned
        # decision to serve that vehicle. Preserve only the relative service
        # claim so a younger reversible reservation cannot repeatedly leapfrog
        # the failed request while HDV observations change.
        self._rollback_service_priority_vehicle_ids: set[str] = set()
        # Only one executable rolling contender may pass a repeatedly
        # invalidated stopped claim at a time. Once that contender clears, the
        # live scene may spend another bounded token; the cumulative cap keeps
        # the old request from being starved by a continuous arrival stream.
        self._bounded_work_conserving_bypass_by_claimant: dict[str, str] = {}
        self._bounded_work_conserving_bypass_count_by_claimant: Counter[str] = (
            Counter()
        )
        # Service debt may reopen one reversible option once.  Keep the latch
        # for the vehicle's complete approach lifecycle so SUMO creep or a
        # still-stopped replacement cannot recreate a receding-horizon target.
        self._wait_service_replan_completed_vehicle_ids: set[str] = set()
        # This set is recomputed from the live scene on every roadside tick.
        # Free-flow handoff remains available, but a real mixed-traffic
        # conflict or an accrued service debt gives the Actor stable ownership
        # until it has installed an executable passage.
        self._v39_coordination_required_vehicle_ids: set[str] = set()
        self._transaction_locked_passages: dict[str, PreparedResidualPassage] = {}
        self._verified_native_gap_locked_vehicle_ids: set[str] = set()
        self._latest_verified_native_gap_pairs: frozenset[tuple[str, str]] = frozenset()
        self._inside_since_by_vehicle: dict[str, float] = {}
        self._inside_entry_speed_by_vehicle: dict[str, float] = {}
        self._conflict_profile_progress_m: dict[str, float] = {}
        self._conflict_profile_last_observation: dict[str, tuple[float, float]] = {}
        self._conflict_profile_inside_vehicle_ids: set[str] = set()
        self._passed_vehicle_ids: set[str] = set()
        self._last_observation_time = 0.0
        self._last_recorded_decision_time: float | None = None
        self.v39_st_graph_rejection_count = 0
        self.v39_shield_intervention_count = 0
        self.v39_illegal_action_count = 0
        self.v39_model_decision_count = 0
        self.v39_selected_vehicle_count = 0
        self.v39_committed_vehicle_count = 0
        self.v39_policy_failure_count = 0
        self.v39_slot_anchor_reuse_count = 0
        self.v39_expired_slot_rollback_count = 0
        self.v39_expired_slot_rollback_vehicle_ids: set[str] = set()
        self.v39_same_stream_dependency_rollback_count = 0
        self.v39_same_stream_dependency_rollback_vehicle_ids: set[str] = set()
        self.v39_transaction_dependency_rollback_count = 0
        self.v39_transaction_dependency_rollback_vehicle_ids: set[str] = set()
        self.v39_starvation_native_handoff_count = 0
        self.v39_starvation_native_handoff_vehicle_ids: set[str] = set()
        self.v39_irreversible_missed_slot_vehicle_ids: set[str] = set()
        self.v39_native_hdv_yield_pair_observation_count = 0
        self.v39_native_hdv_yield_pairs: set[tuple[str, str]] = set()
        self.v39_static_hdv_yield_pair_fallback_count = 0
        self.v39_static_hdv_yield_pairs: set[tuple[str, str]] = set()
        self.v39_statutory_priority_hdv_window_step_count = 0
        self.v39_statutory_priority_hdv_window_vehicle_ids: set[str] = set()
        self.v39_native_temporal_gap_pair_step_count = 0
        self.v39_native_temporal_gap_pairs: set[tuple[str, str]] = set()
        self.v39_deferred_statutory_priority_pair_step_count = 0
        self.v39_deferred_statutory_priority_pairs: set[tuple[str, str]] = set()
        self.v39_icv_lane_change_mode_application_count = 0
        self.v39_icv_lane_change_mode_restore_count = 0
        self.v39_route_lane_native_handoff_step_count = 0
        self.v39_route_lane_native_handoff_vehicle_ids: set[str] = set()
        self._v39_monotonic_open_slot_lane_handoff_vehicle_ids: set[str] = set()
        self.v39_open_slot_measured_lane_rebind_count = 0
        self.v39_open_slot_measured_lane_rebind_vehicle_ids: set[str] = set()
        # Route/lane selection remains SUMO-owned, but longitudinal approach
        # must still respect the accepted ST slot while that selection is
        # unresolved.  Otherwise a vehicle can reach the stop line at free
        # flow and make a later reservation retime physically impossible.
        self.v39_route_lane_speed_guard_step_count = 0
        self.v39_route_lane_speed_guard_vehicle_ids: set[str] = set()
        self.v39_route_lane_replan_count = 0
        self.v39_route_lane_replan_vehicle_ids: set[str] = set()
        self.v39_yielding_hdv_gap_window_step_count = 0
        self.v39_yielding_hdv_gap_window_vehicle_ids: set[str] = set()
        self.v39_yielding_hdv_gap_critical_pair_step_count = 0
        self.v39_yielding_hdv_gap_critical_pairs: set[tuple[str, str]] = set()
        self.v39_inside_hdv_priority_nonblocking_pair_step_count = 0
        self.v39_inside_hdv_priority_nonblocking_pairs: set[tuple[str, str]] = set()
        self.v39_queue_causal_deferral_step_count = 0
        self.v39_queue_causal_deferral_vehicle_ids: set[str] = set()
        self.v39_queue_causal_native_follow_step_count = 0
        self.v39_queue_causal_native_follow_vehicle_ids: set[str] = set()
        self.v39_same_stream_leader_native_follow_step_count = 0
        self.v39_same_stream_leader_native_follow_vehicle_ids: set[str] = set()
        self.v39_same_stream_leader_profile_release_count = 0
        self.v39_cleared_internal_pair_nonblocking_step_count = 0
        self.v39_cleared_internal_pair_nonblocking_pairs: set[tuple[str, str]] = set()
        self.v39_stopped_hdv_handoff_pair_step_count = 0
        self.v39_stopped_hdv_handoff_pairs: set[tuple[str, str]] = set()
        self.v39_transaction_ready_yield_continuity_pair_step_count = 0
        self.v39_transaction_ready_yield_continuity_pairs: set[tuple[str, str]] = set()
        self.v39_explicit_open_soft_gap_pair_step_count = 0
        self.v39_explicit_open_soft_gap_pairs: set[tuple[str, str]] = set()
        self._latest_explicit_open_soft_gap_pairs: frozenset[tuple[str, str]] = (
            frozenset()
        )
        self.v39_stopped_hdv_handoff_replan_count = 0
        self.v39_stopped_hdv_handoff_replan_vehicle_ids: set[str] = set()
        self._latest_native_hdv_priority = _NativeHDVPriorityRelations()
        self._latest_native_hdv_yield_pairs: frozenset[tuple[str, str]] = frozenset()
        self._v39_yield_response_preview_pairs: set[tuple[str, str]] = set()
        self._v39_yield_response_committed_pairs: set[tuple[str, str]] = set()
        self._v39_yield_response_pending_since: dict[tuple[str, str], float] = {}
        self._v39_yield_response_started_at: dict[tuple[str, str], float] = {}
        self._latest_v39_yield_response_preview_pairs: frozenset[tuple[str, str]] = (
            frozenset()
        )
        self._latest_v39_yield_response_committed_pairs: frozenset[tuple[str, str]] = (
            frozenset()
        )
        self.v39_yield_response_preview_pair_step_count = 0
        self.v39_yield_response_preview_pairs: set[tuple[str, str]] = set()
        self.v39_yield_response_commit_count = 0
        self.v39_yield_response_commit_pairs: set[tuple[str, str]] = set()
        self.v39_yield_response_preview_abort_count = 0
        self.v39_yield_response_preview_abort_pairs: set[tuple[str, str]] = set()
        self._latest_native_temporal_gap_pairs: frozenset[tuple[str, str]] = frozenset()
        self._latest_deferred_statutory_priority_pairs: frozenset[tuple[str, str]] = (
            frozenset()
        )
        self._icv_lane_change_mode_applied_vehicle_ids: set[str] = set()
        self._icv_lane_change_mode_by_vehicle: dict[str, int] = {}
        self.v39_stalled_parallel_lane_native_choice_step_count = 0
        self.v39_stalled_parallel_lane_native_choice_vehicle_ids: set[str] = set()
        self.v39_planned_slot_wait_step_count = 0
        self.v39_planned_slot_wait_vehicle_ids: set[str] = set()
        self.v39_native_gap_tick_arbitration_step_count = 0
        self.v39_native_gap_tick_arbitration_vehicle_ids: set[str] = set()
        self.v39_native_gap_exact_link_ttc_override_step_count = 0
        self.v39_native_gap_exact_link_ttc_override_vehicle_ids: set[str] = set()
        self.v39_native_gap_tick_arbitration_rejection_reasons: Counter[str] = (
            Counter()
        )
        self._v39_monotonic_native_gap_emergency_handoff_vehicle_ids: set[
            str
        ] = set()
        self._v39_monotonic_native_gap_emergency_learned_continuity_vehicle_ids: set[
            str
        ] = set()
        self._v39_native_gap_emergency_transition_time_by_vehicle: dict[
            str, float
        ] = {}
        self.v39_native_gap_emergency_handoff_count = 0
        self.v39_native_gap_emergency_handoff_vehicle_ids: set[str] = set()
        self.v39_native_gap_emergency_learned_continuity_count = 0
        self.v39_native_gap_emergency_learned_continuity_vehicle_ids: set[
            str
        ] = set()
        self.v39_no_stop_progress_execution_step_count = 0
        self.v39_no_stop_progress_execution_vehicle_ids: set[str] = set()
        self.v39_native_icv_priority_tie_pair_step_count = 0
        self.v39_native_icv_priority_tie_pairs: set[tuple[str, str]] = set()
        self.v39_native_icv_priority_tie_replan_count = 0
        self.v39_native_icv_priority_tie_replan_vehicle_ids: set[str] = set()
        self.v39_replan_safe_approach_step_count = 0
        self.v39_native_replan_native_icv_handoff_count = 0
        self.v39_native_replan_native_icv_handoff_vehicle_ids: set[str] = set()
        self.v39_junction_priority_override_step_count = 0
        self.v39_imminent_unverified_hdv_priority_rejection_step_count = 0
        self.v39_imminent_unverified_hdv_priority_rejection_pairs: set[
            tuple[str, str]
        ] = set()
        self.v39_non_crossing_approach_override_step_count = 0
        self.v39_priority_override_rejection_samples: list[dict[str, Any]] = []
        self.v39_priority_override_latest_rejection_by_vehicle: dict[
            str, dict[str, Any]
        ] = {}
        self.v39_movement_speed_cap_application_count = 0
        self.v39_s_curve_efss_refinement_count = 0
        self.v39_s_curve_efss_recovery_count = 0
        self.v39_s_curve_efss_recovery_vehicle_ids: set[str] = set()
        self.v39_native_conflict_profile_efss_recovery_count = 0
        self.v39_native_conflict_profile_efss_recovery_vehicle_ids: set[str] = set()
        self.v39_native_conflict_profile_efss_audit_reasons: Counter[str] = Counter()
        self.v39_native_conflict_profile_efss_audit_samples: list[
            dict[str, float | str]
        ] = []
        self.v39_sumo_upstream_geometry_lane_resolution_count = 0
        self.v39_sumo_upstream_geometry_lane_resolution_vehicle_ids: set[str] = set()
        self.v39_sumo_upstream_hdv_geometry_lane_resolution_count = 0
        self.v39_sumo_upstream_hdv_geometry_lane_resolution_vehicle_ids: set[str] = (
            set()
        )
        self._latest_movement_entry_speed_caps: dict[str, float] = {}
        self._latest_vehicle_entry_speed_caps: dict[str, float] = {}
        self.v39_junction_priority_override_vehicle_ids: set[str] = set()
        self.v39_transaction_lock_rollback_count = 0
        self.v39_transaction_lock_rollback_vehicle_ids: set[str] = set()
        self._latest_transaction_lock_rollback_count = 0
        self._v39_actor_churn_efss_fallback_active = False
        self.v39_actor_churn_efss_fallback_activation_count = 0
        self.v39_actor_churn_efss_fallback_activation_time: float | None = None
        self.v39_actor_churn_efss_fallback_step_count = 0
        self.v39_provisional_acceptance_count = 0
        self.v39_provisional_promotion_count = 0
        self.v39_provisional_rollback_count = 0
        self.v39_provisional_rollback_vehicle_ids: set[str] = set()
        self.v39_rollback_service_priority_activation_count = 0
        self.v39_rollback_service_priority_vehicle_ids: set[str] = set()
        self.v39_rollback_service_priority_lock_count = 0
        self.v39_rollback_service_reinstall_samples: list[dict[str, object]] = []
        self.v39_bounded_work_conserving_bypass_activation_count = 0
        self.v39_bounded_work_conserving_bypass_pair_step_count = 0
        self.v39_bounded_work_conserving_bypass_pairs: set[
            tuple[str, str]
        ] = set()
        self.v39_bounded_work_conserving_bypass_samples: list[
            dict[str, object]
        ] = []
        self.v39_bounded_work_conserving_rejection_samples: list[
            dict[str, object]
        ] = []
        self.v39_kinetic_progress_precedence_pair_step_count = 0
        self.v39_kinetic_progress_precedence_pairs: set[
            tuple[str, str]
        ] = set()
        self.v39_transient_service_recovery_barrier_step_count = 0
        self.v39_transient_service_recovery_barrier_vehicle_ids: set[str] = set()
        self.v39_transient_service_recovery_deferred_vehicle_ids: set[str] = set()
        self.v39_wait_service_replan_count = 0
        self.v39_wait_service_replan_vehicle_ids: set[str] = set()
        self.v39_provisional_forced_commit_count = 0
        self.v39_provisional_forced_commit_vehicle_ids: set[str] = set()
        self.v39_provisional_cohort_replan_count = 0
        self.v39_provisional_cohort_replan_vehicle_ids: set[str] = set()
        self.v39_provisional_cohort_continuity_rollback_count = 0
        self.v39_provisional_cohort_continuity_rollback_vehicle_ids: set[str] = set()
        self.v39_external_anchor_deferral_count = 0
        self.v39_external_anchor_deferral_vehicle_ids: set[str] = set()
        self.v39_provisional_continuity_violation_reasons: Counter[str] = Counter()
        self.v39_provisional_continuity_maximum_overrun_seconds = 0.0
        self.v39_provisional_continuity_violation_samples: list[
            dict[str, float | str]
        ] = []
        self._latest_provisional_rollback_count = 0
        self.v39_provisional_stopping_envelope_step_count = 0
        self.v39_provisional_stopping_envelope_vehicle_ids: set[str] = set()
        self.v39_provisional_free_flow_approach_step_count = 0
        self.v39_provisional_free_flow_approach_vehicle_ids: set[str] = set()
        self.v39_provisional_profile_deferred_step_count = 0
        self.v39_provisional_profile_deferred_vehicle_ids: set[str] = set()
        self.v39_provisional_profile_viability_binding_count = 0
        self.v39_provisional_profile_viability_binding_vehicle_ids: set[str] = set()
        self.v39_provisional_profile_rebase_failure_count = 0
        self.v39_s_curve_profile_acceptance_count = 0
        self.v39_conflict_profile_proposal_count = 0
        self.v39_executable_conflict_profile_proposal_count = 0
        self.v39_committed_conflict_profile_count = 0
        self.v39_internal_conflict_profile_execution_step_count = 0
        self.v39_internal_conflict_profile_execution_vehicle_ids: set[str] = set()
        self.v39_internal_conflict_profile_release_step_count = 0
        self.v39_internal_conflict_profile_release_vehicle_ids: set[str] = set()
        self.v39_internal_native_speed_release_step_count = 0
        self.v39_internal_native_speed_release_vehicle_ids: set[str] = set()
        self.v39_inside_priority_continuity_step_count = 0
        self.v39_inside_priority_continuity_vehicle_ids: set[str] = set()
        self.v39_inside_native_conflict_guard_step_count = 0
        self.v39_inside_native_conflict_guard_vehicle_ids: set[str] = set()
        self.v39_internal_conflict_safety_hold_step_count = 0
        self.v39_internal_conflict_safety_hold_vehicle_ids: set[str] = set()
        self.v39_internal_profile_dependency_resolution_step_count = 0
        self.v39_internal_profile_dependency_resolution_vehicle_ids: set[str] = set()
        self.v39_inside_atomic_priority_guard_step_count = 0
        self.v39_inside_atomic_priority_guard_vehicle_ids: set[str] = set()
        self.v39_internal_target_speed_hold_step_count = 0
        self.v39_internal_target_speed_hold_vehicle_ids: set[str] = set()
        self.v39_future_slot_stop_staging_step_count = 0
        self.v39_future_slot_stop_staging_vehicle_ids: set[str] = set()
        self.v39_inside_measured_clearance_continuity_step_count = 0
        self.v39_inside_measured_clearance_continuity_vehicle_ids: set[str] = set()
        self.v39_s_curve_tracking_step_count = 0
        self.v39_s_curve_tracking_vehicle_ids: set[str] = set()
        self.v39_quintic_fallback_acceptance_count = 0
        self.v39_replan_hold_step_count = 0
        self.v39_native_fallback_step_count = 0
        self.v39_native_fallback_vehicle_ids: set[str] = set()
        self.v39_native_no_regret_fallback_count = 0
        self.v39_native_no_regret_fallback_vehicle_ids: set[str] = set()
        self.v39_native_no_regret_occupancy_step_count = 0
        self.v39_native_no_regret_occupancy_vehicle_ids: set[str] = set()
        self.v39_native_no_regret_reactivation_count = 0
        self.v39_native_no_regret_reactivation_vehicle_ids: set[str] = set()
        self.v39_coordination_required_vehicle_step_count = 0
        self.v39_coordination_required_vehicle_ids: set[str] = set()
        self.v39_native_advisory_handoff_count = 0
        self.v39_explicit_open_native_capture_count = 0
        self.v39_explicit_open_native_capture_vehicle_ids: set[str] = set()
        self.v39_forecast_delay_native_capture_count = 0
        self.v39_forecast_delay_native_capture_vehicle_ids: set[str] = set()
        self.v39_native_advisory_handoff_vehicle_ids: set[str] = set()
        self.v39_native_free_flow_handoff_count = 0
        self.v39_native_free_flow_handoff_vehicle_ids: set[str] = set()
        self.v39_isolated_native_handoff_count = 0
        self.v39_isolated_native_handoff_vehicle_ids: set[str] = set()
        self.v39_soft_hdv_occupancy_observation_count = 0
        self.v39_trajectory_speed_range_contraction_count = 0
        self.v39_trajectory_entry_time_shift_count = 0
        self.v39_trajectory_entry_time_shift_seconds = 0.0
        self.v39_trajectory_feasibility_rejection_count = 0
        self.v39_anchor_delay_bound_count = 0
        self.v39_anchor_delay_bound_contraction_seconds = 0.0
        self._latest_trajectory_action_audit = TrajectoryFeasibleActionAudit(
            requested_vehicle_count=0,
            feasible_vehicle_count=0,
            speed_range_contraction_count=0,
            entry_time_shift_count=0,
            entry_time_shift_seconds=0.0,
            rejected_vehicle_ids=(),
        )
        self.v39_command_counts: Counter[str] = Counter()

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
        previous_states = dict(self.state_by_vehicle)
        self.hard_counters["teleport_count"] += len(teleported)
        self.hard_counters["collision_count"] += len(collided)
        self.arrived_vehicle_ids.update(arrived)
        self.state_by_vehicle = {state.vehicle_id: state for state in vehicle_states}
        self.leader_info_by_vehicle = leader_info or {}
        self.vehicle_types.update(
            {state.vehicle_id: state.vehicle_type for state in vehicle_states}
        )
        self._last_observation_time = float(simulation_time)
        active_ids = set(self.state_by_vehicle)
        passed = set(arrived) | {
            state.vehicle_id
            for state in vehicle_states
            if _is_outgoing_or_past_target(state, self.movement_map)
        }
        self._passed_vehicle_ids.update(passed)
        self.request_manager.remove_departed_or_passed(
            active_vehicle_ids=active_ids,
            passed_target_vehicle_ids=passed,
        )
        inside_ids = {
            state.vehicle_id for state in vehicle_states if state.inside_target_junction
        }
        for vehicle_id in inside_ids:
            if vehicle_id not in self._inside_since_by_vehicle:
                self._inside_since_by_vehicle[vehicle_id] = float(simulation_time)
                self._inside_entry_speed_by_vehicle[vehicle_id] = max(
                    0.0, float(self.state_by_vehicle[vehicle_id].speed)
                )
        for vehicle_id in tuple(self._inside_since_by_vehicle):
            if vehicle_id not in inside_ids:
                self._inside_since_by_vehicle.pop(vehicle_id, None)
                self._inside_entry_speed_by_vehicle.pop(vehicle_id, None)
        self._refresh_internal_conflict_profile_progress(
            simulation_time,
            previous_states=previous_states,
        )
        self.request_manager.remove_inside_conflict_zone(inside_ids)
        for vehicle_id in passed:
            self._accepted_passages.pop(vehicle_id, None)
            self._committed_passages.pop(vehicle_id, None)
            self._provisional_passages.pop(vehicle_id, None)
            self._provisional_profile_bound_vehicle_ids.discard(vehicle_id)
            self._provisional_anchor_entry_times.pop(vehicle_id, None)
            self._cohort_replan_deferred_vehicle_ids.discard(vehicle_id)
            self._provisional_observed_hdv_ids.pop(vehicle_id, None)
            self._transaction_observed_hdv_ids.pop(vehicle_id, None)
            self._required_replan_hdv_ids.pop(vehicle_id, None)
            self._externally_invalidated_anchor_vehicle_ids.discard(vehicle_id)
            self._replan_hold_until_by_vehicle.pop(vehicle_id, None)
            self._native_no_regret_vehicle_ids.discard(vehicle_id)
            self._starvation_native_handoff_vehicle_ids.discard(vehicle_id)
            self._explicit_open_native_capture_vehicle_ids.discard(vehicle_id)
            self._explicit_open_native_capture_since.pop(vehicle_id, None)
            self._transaction_locked_passages.pop(vehicle_id, None)
            self._inside_since_by_vehicle.pop(vehicle_id, None)
            self._inside_entry_speed_by_vehicle.pop(vehicle_id, None)
            self._conflict_profile_progress_m.pop(vehicle_id, None)
            self._conflict_profile_last_observation.pop(vehicle_id, None)
            self._conflict_profile_inside_vehicle_ids.discard(vehicle_id)
            self.wait_controller.constraints.pop(vehicle_id, None)
        for vehicle_id in tuple(self._explicit_open_native_capture_since):
            if vehicle_id not in active_ids:
                self._explicit_open_native_capture_since.pop(vehicle_id, None)
        for state in vehicle_states:
            if _inside_control_zone(state, self.movement_map, self.rule_config):
                self.control_zone_first_seen_at.setdefault(
                    state.vehicle_id, float(simulation_time)
                )
            if (
                state.vehicle_type == "ICV"
                and not state.inside_target_junction
                and state.vehicle_id not in passed
                and _inside_control_zone(state, self.movement_map, self.rule_config)
            ):
                request = self._request_from_state(state, simulation_time)
                self.request_manager.submit(vehicle_type="ICV", request=request)
                self.rows["icv_requests"].append(
                    {
                        "simulation_time": simulation_time,
                        "vehicle_id": request.vehicle_id,
                        "movement_id": request.movement_id,
                        "approach": request.approach,
                        "turn": request.turn,
                        "lane_id": request.lane_id,
                        "distance_to_stop_line": request.distance_to_stop_line,
                        "speed": request.speed,
                        "request_time": request.request_time,
                        "waiting_time": request.waiting_time,
                        "service_age": request.service_age_at(simulation_time),
                        "estimated_arrival_time": request.estimated_arrival_time,
                        "downstream_available": request.downstream_available,
                        "inside_conflict_zone": False,
                        "previous_grant_id": "",
                        "request_status": "active",
                    }
                )
        self._refresh_commitment_boundary(simulation_time)

    def _update_v39_yield_response_state(
        self,
        simulation_time: float,
        *,
        native_priority: _NativeHDVPriorityRelations,
    ) -> None:
        """Advance the bounded native-HDV response transaction.

        ``hdv_yield_pairs`` is legal-priority evidence, not proof that the HDV
        has already yielded.  While an ICV remains comfortably stoppable, keep
        the pair in a reversible PREPARE set so it can approach and SUMO can
        react.  A measured braking/stopped response is COMMIT; crossing the
        kinematic boundary without that response is ROLLBACK.
        """

        if not self._v39_yield_response_preview_enabled:
            self._v39_yield_response_preview_pairs.clear()
            self._v39_yield_response_committed_pairs.clear()
            self._v39_yield_response_pending_since.clear()
            self._v39_yield_response_started_at.clear()
            self._latest_v39_yield_response_preview_pairs = frozenset()
            self._latest_v39_yield_response_committed_pairs = frozenset()
            return

        coordination = self.rule_config.get("coordination", {})
        stopped_speed = float(
            self.rule_config.get("metrics", {}).get("stopped_speed_threshold", 0.1)
        )
        response_threshold = self._v39_yield_response_preview_response_threshold_mps2
        response_duration = self._v39_yield_response_preview_response_duration_seconds
        preview_pairs = self._v39_yield_response_preview_pairs
        committed_pairs = self._v39_yield_response_committed_pairs
        pending_since = self._v39_yield_response_pending_since
        started_at = self._v39_yield_response_started_at
        candidate_pairs = set(native_priority.exact_hdv_yield_pairs)
        if bool(
            coordination.get("v39_yield_response_preview_static_fallback_enabled", True)
        ):
            candidate_pairs.update(native_priority.static_fallback_hdv_yield_pairs)

        known_pairs = set(candidate_pairs) | set(preview_pairs) | set(committed_pairs)
        for pair in tuple(known_pairs):
            hdv = self.state_by_vehicle.get(pair[0])
            icv = self.state_by_vehicle.get(pair[1])
            if (
                pair not in candidate_pairs
                or hdv is None
                or icv is None
                or hdv.vehicle_type != "HDV"
                or icv.vehicle_type != "ICV"
                or hdv.inside_target_junction
                or icv.inside_target_junction
            ):
                preview_pairs.discard(pair)
                committed_pairs.discard(pair)
                pending_since.pop(pair, None)
                started_at.pop(pair, None)

        for pair in sorted(candidate_pairs):
            hdv = self.state_by_vehicle.get(pair[0])
            icv = self.state_by_vehicle.get(pair[1])
            if hdv is None or icv is None:
                continue
            if not self.reservation_manager.movements_have_merge_conflict(
                icv.movement_id, hdv.movement_id
            ):
                preview_pairs.discard(pair)
                pending_since.pop(pair, None)
                started_at.pop(pair, None)
                continue
            if pair in committed_pairs:
                preview_pairs.discard(pair)
                continue

            observed_response = bool(
                float(hdv.speed) <= stopped_speed + 1.0e-9
                or float(hdv.acceleration) <= response_threshold + 1.0e-9
            )
            if observed_response:
                response_started = started_at.setdefault(pair, float(simulation_time))
                if simulation_time + 1.0e-9 >= response_started + response_duration:
                    committed_pairs.add(pair)
                    preview_pairs.discard(pair)
                    pending_since.pop(pair, None)
                    started_at.pop(pair, None)
                    self.v39_yield_response_commit_count += 1
                    self.v39_yield_response_commit_pairs.add(pair)
                    continue
                # A response has begun but has not reached the commit dwell
                # yet. Keep the pair in PREPARE for this bounded transaction
                # window.  Without this branch the kinematic stop-line test
                # below can abort the preview on the first braking frame,
                # even though SUMO is already responding and the next tick
                # would have committed the legal ICV-first handoff.
                hdv_distance = max(
                    0.0,
                    float(getattr(hdv, "distance_to_stop_line", 0.0) or 0.0),
                )
                if hdv_distance > (
                    self._v39_yield_response_preview_hdv_commit_distance_m
                    + self.wait_controller.stop_line_buffer
                    + 1.0e-9
                ):
                    pending_since.setdefault(pair, float(simulation_time))
                    preview_pairs.add(pair)
                    continue
            else:
                started_at.pop(pair, None)

            reversible = _v39_hdv_yield_preview_reversible(
                hdv=hdv,
                icv=icv,
                commit_distance_m=self._v39_yield_response_preview_commit_distance_m,
                hdv_commit_distance_m=(
                    self._v39_yield_response_preview_hdv_commit_distance_m
                ),
                comfortable_deceleration_mps2=self.joint_config.comfortable_deceleration_mps2,
                hdv_comfortable_deceleration_mps2=(
                    self._v39_yield_response_preview_hdv_deceleration_mps2
                ),
                stop_line_buffer_m=self.wait_controller.stop_line_buffer,
            )
            if reversible:
                if pair not in preview_pairs:
                    pending_since.setdefault(pair, float(simulation_time))
                preview_pairs.add(pair)
            elif pair in preview_pairs:
                preview_pairs.discard(pair)
                pending_since.pop(pair, None)
                self.v39_yield_response_preview_abort_count += 1
                self.v39_yield_response_preview_abort_pairs.add(pair)

        self._latest_v39_yield_response_preview_pairs = frozenset(preview_pairs)
        self._latest_v39_yield_response_committed_pairs = frozenset(committed_pairs)
        self.v39_yield_response_preview_pair_step_count += len(preview_pairs)
        self.v39_yield_response_preview_pairs.update(preview_pairs)

    def decide_roadside(
        self, simulation_time: float, *, libsumo: Any | None = None
    ) -> None:
        if (
            simulation_time - self.roadside.last_decision_time + 1.0e-9
            < self.timing.roadside_decision_interval
        ):
            return
        self.roadside.last_decision_time = float(simulation_time)
        # A reservation made before SUMO resolved the concrete incoming lane
        # is not an executable contract.  Retire it atomically at the first
        # resolved-lane observation and let this same roadside tick rebuild the
        # cohort from the current geometry.  This is intentionally done before
        # taking ``all_requests`` so the ST graph never sees a stale window.
        previously_unresolved = set(
            getattr(self, "_v39_route_lane_unresolved_vehicle_ids", set())
        )
        currently_unresolved = {
            vehicle_id
            for vehicle_id, passage in self._accepted_passages.items()
            if (state := self.state_by_vehicle.get(vehicle_id)) is not None
            and not state.inside_target_junction
            and not _v39_passage_lane_alignment_resolved(
                self.movement_map,
                movement_id=state.movement_id,
                current_lane_id=state.lane_id,
                passage_lane_id=passage.lane_id,
            )
            and passage is not None
        }
        resolved_lane_vehicle_ids = previously_unresolved.difference(
            currently_unresolved
        )
        for vehicle_id in sorted(resolved_lane_vehicle_ids):
            if vehicle_id not in self._accepted_passages:
                continue
            state = self.state_by_vehicle.get(vehicle_id)
            if state is None or state.inside_target_junction:
                continue
            if _approach_is_physically_irreversible(
                state,
                braking_deceleration_mps2=(
                    self.joint_config.comfortable_deceleration_mps2
                ),
            ):
                # Once the vehicle cannot stop before the line, withdrawing
                # its ownership would create an unowned vehicle inside the
                # junction.  Transfer the complete crossing to SUMO's native
                # right-of-way exactly once; following vehicles are solved
                # against that handoff on this same roadside tick.
                self._activate_native_no_regret_handoff(
                    vehicle_id,
                    replan_conflicting_icvs=True,
                    # Route resolution only transfers longitudinal ownership
                    # to SUMO. It must never grant an ICV a junction-priority
                    # override: a native HDV may already own a downstream
                    # merge point even when the ICV is physically irreversible
                    # at the stop line. SUMO's speedMode=31 remains the final
                    # right-of-way authority for that handoff.
                    grant_priority=False,
                )
            else:
                # Do not preserve the old anchor: it belongs to the unresolved
                # lane geometry and would bias the fresh solve back to the
                # stale entry time.  _drop_passage also clears the bound
                # S-curve.
                self._drop_passage(vehicle_id, preserve_anchor=False)
                self._v39_route_lane_replan_required_vehicle_ids.add(vehicle_id)
            self.v39_route_lane_replan_count += 1
            self.v39_route_lane_replan_vehicle_ids.add(vehicle_id)
        if resolved_lane_vehicle_ids:
            self._sync_accepted_passages()
        self._v39_route_lane_unresolved_vehicle_ids = {
            vehicle_id
            for vehicle_id in currently_unresolved
            if vehicle_id in self._accepted_passages
        }
        all_requests = tuple(
            _conservative_multilane_request(
                request,
                self.state_by_vehicle.get(request.vehicle_id),
                self.movement_map,
                enabled=self._conservative_multilane_geometry_enabled,
                libsumo=libsumo,
            )
            for request in self.request_manager.active_requests()
        )
        if (
            self._native_free_flow_slot_handoff_enabled
            and float(self.replay_config.icv_penetration)
            <= self._native_free_flow_handoff_max_penetration + 1.0e-9
        ):
            # In the low-penetration band the learned controller must not
            # alter native ICV longitudinal behavior.  Release every
            # reversible ICV passage before Actor execution; SUMO's native
            # arbiter and the existing safety gate remain authoritative.
            for request in all_requests:
                state = self.state_by_vehicle.get(request.vehicle_id)
                if state is not None and not state.inside_target_junction:
                    self._activate_native_no_regret_handoff(request.vehicle_id)
            self._sync_accepted_passages()
        native_priority = _sumo_native_hdv_priority_relations(
            libsumo,
            states=self.state_by_vehicle,
            detection_distance_m=float(
                self.rule_config.get("integration", {}).get(
                    "hdv_priority_detection_distance", 100.0
                )
            ),
            movement_map=self.movement_map,
        )
        native_hdv_yield_pairs = native_priority.hdv_yield_pairs
        self._latest_native_hdv_priority = native_priority
        self._latest_native_hdv_yield_pairs = native_hdv_yield_pairs
        if self._starvation_native_handoff_enabled:
            starvation_candidates = _starvation_native_handoff_candidate_ids(
                all_requests,
                states=self.state_by_vehicle,
                native_priority=native_priority,
                rollback_count_by_vehicle=self._rollback_count_by_vehicle,
                existing_native_vehicle_ids=self._native_no_regret_vehicle_ids,
                minimum_waiting_time_seconds=(
                    self._starvation_native_handoff_minimum_wait_seconds
                ),
                minimum_rollback_count=(
                    self._starvation_native_handoff_minimum_rollback_count
                ),
                maximum_speed_mps=(self._starvation_native_handoff_maximum_speed_mps),
                maximum_stopline_distance_m=(
                    self._starvation_native_handoff_maximum_distance_m
                ),
            )
            for vehicle_id in sorted(starvation_candidates):
                if not self._starvation_native_handoff_atomically_allowed(vehicle_id):
                    continue
                self._activate_native_no_regret_handoff(
                    vehicle_id,
                    replan_conflicting_icvs=True,
                    grant_priority=False,
                )
                self._starvation_native_handoff_vehicle_ids.add(vehicle_id)
                self.v39_starvation_native_handoff_vehicle_ids.add(vehicle_id)
                self.v39_starvation_native_handoff_count += 1
            if starvation_candidates:
                self._sync_accepted_passages()
        self._update_v39_yield_response_state(
            simulation_time,
            native_priority=native_priority,
        )
        self.v39_native_hdv_yield_pair_observation_count += len(native_hdv_yield_pairs)
        self.v39_native_hdv_yield_pairs.update(native_hdv_yield_pairs)
        static_fallback_pairs = native_priority.static_fallback_hdv_yield_pairs
        self.v39_static_hdv_yield_pair_fallback_count += len(static_fallback_pairs)
        self.v39_static_hdv_yield_pairs.update(static_fallback_pairs)
        movement_speed_caps = _sumo_movement_internal_speed_caps(
            libsumo, self.movement_map
        )
        observed_occupancies = self._fixed_occupancies(
            simulation_time,
            native_hdv_yield_pairs=native_hdv_yield_pairs,
            exact_hdv_yield_pairs=native_priority.exact_hdv_yield_pairs,
            movement_entry_speed_caps=movement_speed_caps,
            libsumo=libsumo,
            requests=all_requests,
        )
        queue_blocked_request_ids = frozenset(
            vehicle_id
            for vehicle_id in _v39_queue_blocked_request_ids(
                all_requests,
                observed_occupancies,
            )
            if vehicle_id not in self._committed_passages
            and (
                (state := self.state_by_vehicle.get(vehicle_id)) is not None
                and not state.inside_target_junction
                and not _approach_is_physically_irreversible(
                    state,
                    braking_deceleration_mps2=(
                        self.joint_config.comfortable_deceleration_mps2
                    ),
                )
            )
        )
        self._latest_v39_queue_blocked_request_ids = queue_blocked_request_ids
        self.v39_queue_causal_deferral_step_count += len(queue_blocked_request_ids)
        self.v39_queue_causal_deferral_vehicle_ids.update(
            queue_blocked_request_ids
        )
        stopped_hdv_handoff_pairs: frozenset[tuple[str, str]] = frozenset()
        transaction_ready_yield_continuity_pairs: frozenset[tuple[str, str]] = (
            frozenset()
        )
        if self._stopped_hdv_handoff_enabled:
            transaction_ready_icv_ids = frozenset(
                vehicle_id
                for vehicle_id, passage in self._accepted_passages.items()
                if (state := self.state_by_vehicle.get(vehicle_id)) is not None
                and self._passage_ready_for_transaction_lock(
                    state,
                    passage,
                    simulation_time=simulation_time,
                )
            )
            (
                observed_occupancies,
                stopped_hdv_handoff_pairs,
                transaction_ready_yield_continuity_pairs,
            ) = _conditionally_nonblocking_verified_native_gap_windows(
                observed_occupancies,
                states=self.state_by_vehicle,
                requests=all_requests,
                native_priority=native_priority,
                active_icv_ids=frozenset(
                    request.vehicle_id for request in all_requests
                ),
                reservation_manager=self.reservation_manager,
                simulation_time=simulation_time,
                traversal_seconds=self.joint_config.traversal_seconds,
                maximum_icv_acceleration_mps2=(
                    self.joint_config.maximum_acceleration_mps2
                ),
                maximum_icv_entry_speed_mps=(self.joint_config.maximum_entry_speed_mps),
                minimum_leading_hdv_pet_seconds=(
                    self.joint_config.minimum_leading_hdv_conflict_profile_pet_seconds
                ),
                maximum_hdv_speed_mps=self._stopped_hdv_handoff_limits[0],
                maximum_hdv_stopline_distance_m=(self._stopped_hdv_handoff_limits[1]),
                maximum_icv_speed_mps=self._stopped_hdv_handoff_limits[2],
                maximum_icv_stopline_distance_m=(self._stopped_hdv_handoff_limits[3]),
                transaction_ready_icv_ids=transaction_ready_icv_ids,
            )
        self._latest_verified_native_gap_pairs = stopped_hdv_handoff_pairs
        self.v39_stopped_hdv_handoff_pair_step_count += len(stopped_hdv_handoff_pairs)
        self.v39_stopped_hdv_handoff_pairs.update(stopped_hdv_handoff_pairs)
        self.v39_transaction_ready_yield_continuity_pair_step_count += len(
            transaction_ready_yield_continuity_pairs
        )
        self.v39_transaction_ready_yield_continuity_pairs.update(
            transaction_ready_yield_continuity_pairs
        )
        (
            observed_occupancies,
            yielding_gap_hdv,
            yielding_gap_pairs,
        ) = _yielding_hdv_gap_critical_windows(
            observed_occupancies,
            requests=all_requests,
            hdv_yield_pairs=native_hdv_yield_pairs,
            verified_open_pairs=(
                stopped_hdv_handoff_pairs
                | self._latest_v39_yield_response_committed_pairs
            ),
            reservation_manager=self.reservation_manager,
            simulation_time=simulation_time,
            traversal_seconds=self.joint_config.traversal_seconds,
            maximum_entry_speed_mps=self.joint_config.maximum_entry_speed_mps,
            maximum_acceleration_mps2=self.joint_config.maximum_acceleration_mps2,
            movement_entry_speed_caps=movement_speed_caps,
            transactional_preview_pairs=(self._latest_v39_yield_response_preview_pairs),
        )
        self.v39_yielding_hdv_gap_window_step_count += len(yielding_gap_hdv)
        self.v39_yielding_hdv_gap_window_vehicle_ids.update(
            window.vehicle_id for window in yielding_gap_hdv
        )
        self.v39_yielding_hdv_gap_critical_pair_step_count += len(yielding_gap_pairs)
        self.v39_yielding_hdv_gap_critical_pairs.update(yielding_gap_pairs)
        hard_fixed = _hard_st_scheduling_windows(
            observed_occupancies,
            simulation_time=simulation_time,
            native_no_regret_hard_horizon_seconds=(
                self._native_no_regret_hard_horizon_seconds
            ),
        )
        coordination_required_ids = self._coordination_required_request_ids(
            all_requests,
            simulation_time=simulation_time,
            observed_occupancies=observed_occupancies,
        )
        self._v39_coordination_required_vehicle_ids = set(coordination_required_ids)
        self.v39_coordination_required_vehicle_step_count += len(
            coordination_required_ids
        )
        self.v39_coordination_required_vehicle_ids.update(coordination_required_ids)
        self._reactivate_imminent_native_handoffs(
            all_requests,
            simulation_time=simulation_time,
            hard_fixed=hard_fixed,
            required_vehicle_ids=coordination_required_ids,
        )
        self._handoff_isolated_requests_to_native(
            all_requests,
            hard_fixed=hard_fixed,
            native_priority=native_priority,
            simulation_time=simulation_time,
        )
        soft_hdv = tuple(
            window for window in observed_occupancies if window not in hard_fixed
        )
        actor_soft_hdv, explicit_open_soft_gap_pairs = (
            _explicit_open_service_ready_soft_hdv_windows(
                soft_hdv,
                states=self.state_by_vehicle,
                native_priority=native_priority,
                active_icv_ids=frozenset(
                    request.vehicle_id for request in all_requests
                ),
                maximum_icv_speed_mps=self._stopped_hdv_handoff_limits[2],
                maximum_icv_stopline_distance_m=(self._stopped_hdv_handoff_limits[3]),
                transaction_locked_icv_ids=(
                    set(self._transaction_locked_passages)
                    | set(self._committed_passages)
                ),
                transaction_lock_distance_m=self._transaction_lock_distance_m,
                comfortable_deceleration_mps2=(
                    self.joint_config.comfortable_deceleration_mps2
                ),
                maximum_stopped_hdv_speed_mps=(self._stopped_hdv_handoff_limits[0]),
                maximum_stopped_hdv_distance_m=(self._stopped_hdv_handoff_limits[1]),
                verified_moving_hdv_response_pairs=(
                    self._latest_v39_yield_response_committed_pairs
                ),
            )
        )
        self._latest_explicit_open_soft_gap_pairs = explicit_open_soft_gap_pairs
        self.v39_explicit_open_soft_gap_pair_step_count += len(
            explicit_open_soft_gap_pairs
        )
        self.v39_explicit_open_soft_gap_pairs.update(explicit_open_soft_gap_pairs)
        (
            statutory_priority_hdv,
            temporal_gap_pairs,
            deferred_priority_pairs,
        ) = _statutory_priority_windows_with_temporal_filter(
            actor_soft_hdv,
            icv_yield_pairs=native_priority.icv_yield_pairs,
            active_icv_ids=frozenset(request.vehicle_id for request in all_requests),
            states=self.state_by_vehicle,
            requests=all_requests,
            reservation_manager=self.reservation_manager,
            simulation_time=simulation_time,
            commitment_distance_m=max(
                self._v39_priority_commitment_distance_m,
                self._transaction_lock_distance_m,
            ),
            commitment_horizon_seconds=max(
                self._v39_priority_commitment_horizon_seconds,
                self._transaction_lock_horizon_seconds,
            ),
            merge_headway_seconds=self._v39_native_merge_headway_seconds,
            minimum_temporal_pet_seconds=self._v39_native_temporal_gap_pet_seconds,
            minimum_candidate_leading_hdv_pet_seconds=(
                self.joint_config.minimum_leading_hdv_conflict_profile_pet_seconds
            ),
        )
        self._latest_native_temporal_gap_pairs = temporal_gap_pairs
        self._latest_deferred_statutory_priority_pairs = deferred_priority_pairs
        self.v39_native_temporal_gap_pair_step_count += len(temporal_gap_pairs)
        self.v39_native_temporal_gap_pairs.update(temporal_gap_pairs)
        self.v39_deferred_statutory_priority_pair_step_count += len(
            deferred_priority_pairs
        )
        self.v39_deferred_statutory_priority_pairs.update(deferred_priority_pairs)
        self.v39_statutory_priority_hdv_window_step_count += len(statutory_priority_hdv)
        self.v39_statutory_priority_hdv_window_vehicle_ids.update(
            window.vehicle_id for window in statutory_priority_hdv
        )
        self._latest_soft_hdv_windows = soft_hdv
        self.v39_soft_hdv_occupancy_observation_count += len(soft_hdv)
        transaction_hard_windows = tuple(
            {
                window.vehicle_id: window
                for window in (
                    *hard_fixed,
                    *statutory_priority_hdv,
                    *yielding_gap_hdv,
                )
            }.values()
        )
        self._revalidate_transaction_locks(
            simulation_time,
            fixed_windows=transaction_hard_windows,
        )
        self._revalidate_provisional_passages(
            simulation_time,
            fixed_windows=observed_occupancies,
        )
        self._promote_revalidated_provisional_passages(simulation_time)
        stopped_hdv_handoff_replan_ids = _verified_native_gap_replan_vehicle_ids(
            stopped_hdv_handoff_pairs.difference(
                transaction_ready_yield_continuity_pairs
            ),
            accepted_vehicle_ids=set(self._accepted_passages),
            committed_vehicle_ids=set(self._committed_passages),
            locked_vehicle_ids=self._verified_native_gap_locked_vehicle_ids,
        )
        explicit_open_replan_ids = _verified_native_gap_replan_vehicle_ids(
            explicit_open_soft_gap_pairs,
            accepted_vehicle_ids=set(self._accepted_passages),
            committed_vehicle_ids=set(self._committed_passages),
            locked_vehicle_ids=self._verified_native_gap_locked_vehicle_ids,
        )
        live_gap_replan_ids = stopped_hdv_handoff_replan_ids | explicit_open_replan_ids
        waiting_replan_ids = _v39_wait_service_replan_request_ids(
            all_requests,
            service_order_protection_age_seconds=(
                self.joint_config.service_order_protection_age_seconds
            ),
            completed_vehicle_ids=(
                self._wait_service_replan_completed_vehicle_ids
            ),
        )
        self.v39_stopped_hdv_handoff_replan_count += len(stopped_hdv_handoff_replan_ids)
        self.v39_stopped_hdv_handoff_replan_vehicle_ids.update(
            stopped_hdv_handoff_replan_ids
        )
        if self._native_icv_priority_tie_break_enabled:
            # A just-arrived priority ICV is not yet present in the Actor
            # cohort when an older, reversible yielding passage already owns
            # the gap. Build a neutral residual view over all live requests so
            # the contradictory passage is reopened exactly once; the real
            # Actor then evaluates both vehicles together below.
            neutral_priority_action = ResidualCoordinationAction(
                simulation_time=float(simulation_time),
                intents=tuple(
                    ResidualVehicleIntent(
                        vehicle_id=request.vehicle_id,
                        service_priority=float(
                            self._accepted_passages.get(
                                request.vehicle_id,
                                SimpleNamespace(service_priority=0.5),
                            ).service_priority
                        ),
                        slot_delay_seconds=0.0,
                        speed_residual_mps=0.0,
                        target_entry_time=float(request.estimated_arrival_time),
                        target_entry_speed_mps=max(0.5, float(request.speed)),
                    )
                    for request in all_requests
                ),
                source="v109_aged_rollback_native_priority_replan_probe",
            )
            native_icv_priority_candidate_pairs = (
                _v39_native_icv_priority_tie_precedence_pairs(
                    all_requests,
                    neutral_priority_action,
                    movement_map=self.movement_map,
                    reservation_manager=self.reservation_manager,
                    simulation_time=simulation_time,
                    maximum_priority_arrival_lag_seconds=(
                        self._native_icv_priority_maximum_arrival_lag_seconds
                    ),
                    actor_override_margin=(
                        self._native_icv_priority_actor_override_margin
                    ),
                    service_order_protection_age_seconds=(
                        self.joint_config.service_order_protection_age_seconds
                    ),
                    service_order_protection_distance_m=(
                        self.joint_config.service_order_protection_distance_m
                    ),
                    turn_hierarchy_only=(
                        self._native_icv_priority_turn_hierarchy_only
                    ),
                    service_order_priority_vehicle_ids=(
                        self._rollback_service_priority_vehicle_ids
                    ),
                )
            )
            native_icv_priority_replan_ids = (
                _v39_native_icv_priority_replan_vehicle_ids(
                    native_icv_priority_candidate_pairs,
                    accepted_passages=self._accepted_passages,
                    committed_vehicle_ids=self._committed_passages,
                )
            )
        else:
            native_icv_priority_replan_ids = frozenset()
        self.v39_native_icv_priority_tie_replan_count += len(
            native_icv_priority_replan_ids
        )
        self.v39_native_icv_priority_tie_replan_vehicle_ids.update(
            native_icv_priority_replan_ids
        )
        requests, reopened_provisional_ids = _v39_cohort_replan_requests(
            all_requests,
            committed_vehicle_ids=set(self._committed_passages),
            transaction_locked_vehicle_ids=set(self._transaction_locked_passages),
            provisional_passages=self._provisional_passages,
            native_no_regret_vehicle_ids=self._native_no_regret_vehicle_ids,
            deferred_new_vehicle_ids=self._cohort_replan_deferred_vehicle_ids,
            anchored_vehicle_ids=(
                frozenset(self._provisional_anchor_entry_times)
                | frozenset(self._rollback_service_priority_vehicle_ids)
            ),
            transaction_locked_passages=self._transaction_locked_passages,
            overlaps_provisional=lambda request, passage: (
                self._request_natural_window_conflicts_provisional(
                    request,
                    passage,
                    simulation_time=simulation_time,
                )
            ),
            conflicts_provisional=lambda request, passage: bool(
                self.reservation_manager.same_entry_stream(
                    request.movement_id,
                    request.lane_id,
                    passage.movement_id,
                    passage.lane_id,
                )
                or self.reservation_manager.movements_conflict(
                    request.movement_id,
                    passage.movement_id,
                )
            ),
            forced_reopen_vehicle_ids=(
                live_gap_replan_ids
                | waiting_replan_ids
                | native_icv_priority_replan_ids
                | queue_blocked_request_ids
            ),
            isolated_forced_reopen_vehicle_ids=queue_blocked_request_ids,
        )
        # A queue-blocked request remains visible to the scene encoder and the
        # live safety layer, but it is not an executable Actor/ST-graph option
        # in this snapshot. Its reversible old passage is included in
        # ``reopened_provisional_ids`` above so the same atomic commit can let
        # genuinely reachable cross traffic use the released interval.
        requests = tuple(
            request
            for request in requests
            if request.vehicle_id not in queue_blocked_request_ids
        )
        reopen_provisional = bool(reopened_provisional_ids)
        new_request_ids = {request.vehicle_id for request in requests}.difference(
            reopened_provisional_ids
        )
        if reopen_provisional:
            self.v39_provisional_cohort_replan_count += 1
            self.v39_provisional_cohort_replan_vehicle_ids.update(
                reopened_provisional_ids
            )
        required_replan_hdv_ids = {
            hdv_id
            for request in requests
            for hdv_id in self._required_replan_hdv_ids.get(request.vehicle_id, ())
        }
        replan_hdv = tuple(
            window
            for window in actor_soft_hdv
            if window.vehicle_id in required_replan_hdv_ids
        )
        # Rolling HDVs remain model/risk observations. They enter EFSS only for
        # statutory precedence, a concrete pair-local unsafe yielding gap, or
        # a rollback replan. This preserves concurrent movements without
        # discarding a transaction dependency before its replacement commits.
        fixed = self._with_reserved_windows(
            (
                *hard_fixed,
                *statutory_priority_hdv,
                *replan_hdv,
                *yielding_gap_hdv,
            ),
            excluded_provisional_vehicle_ids=reopened_provisional_ids,
        )
        reservation_efss = self.efss_projector.compute_reservation_efss(
            requests=requests,
            simulation_time=simulation_time,
            fixed_occupancies=fixed,
        )
        efss = self.efss_projector.compute_efss(
            requests=requests,
            simulation_time=simulation_time,
            fixed_occupancies=fixed,
        )
        physical_curvature_movement_ids = frozenset(
            str(movement.get("movement", ""))
            for movement in self.movement_map.get("movements", ())
            if str(movement.get("turn", "")).upper() == "L"
        )
        vehicle_speed_caps = _sumo_efss_vehicle_speed_caps(
            libsumo,
            reservation_efss,
            movement_speed_caps,
            physical_curvature_movement_ids=physical_curvature_movement_ids,
        )
        physical_efss = self.efss_projector.compute_efss(
            requests=requests,
            simulation_time=simulation_time,
            fixed_occupancies=(),
        )
        vehicle_speed_caps.update(
            _sumo_efss_vehicle_speed_caps(
                libsumo,
                physical_efss,
                movement_speed_caps,
                physical_curvature_movement_ids=(physical_curvature_movement_ids),
            )
        )
        reservation_efss, _ = _cap_efss_entry_speeds(
            reservation_efss,
            movement_speed_caps,
            vehicle_speed_caps=vehicle_speed_caps,
        )
        efss, speed_cap_count = _cap_efss_entry_speeds(
            efss,
            movement_speed_caps,
            vehicle_speed_caps=vehicle_speed_caps,
        )
        physical_efss, _ = _cap_efss_entry_speeds(
            physical_efss,
            movement_speed_caps,
            vehicle_speed_caps=vehicle_speed_caps,
        )
        efss, recovered_s_curve_vehicle_ids = _recover_rolling_s_curve_efss_slots(
            efss,
            reservation_efss=reservation_efss,
            requests=requests,
            fixed_occupancies=fixed,
            reservation_manager=self.reservation_manager,
            planning_horizon_seconds=self.joint_config.planning_horizon_seconds,
            maximum_acceleration_mps2=self.joint_config.maximum_acceleration_mps2,
            comfortable_deceleration_mps2=(
                self.joint_config.comfortable_deceleration_mps2
            ),
            maximum_jerk_mps3=self.trajectory_planner.config.maximum_jerk_mps3,
            control_interval_seconds=self.timing.vehicle_decision_interval,
            minimum_entry_speed_mps=self.action_config.minimum_entry_speed_mps,
            maximum_initial_deceleration_mps2=(
                self._maximum_recoverable_initial_deceleration_mps2
            ),
        )
        efss, s_curve_refinement_count = (
            _refine_rolling_efss_with_jerk_limited_arrivals(
                efss,
                requests=requests,
                fixed_occupancies=fixed,
                reservation_manager=self.reservation_manager,
                maximum_acceleration_mps2=(self.joint_config.maximum_acceleration_mps2),
                comfortable_deceleration_mps2=(
                    self.joint_config.comfortable_deceleration_mps2
                ),
                maximum_jerk_mps3=(self.trajectory_planner.config.maximum_jerk_mps3),
                control_interval_seconds=self.timing.vehicle_decision_interval,
                minimum_entry_speed_mps=self.action_config.minimum_entry_speed_mps,
                maximum_initial_deceleration_mps2=(
                    self._maximum_recoverable_initial_deceleration_mps2
                ),
            )
        )
        native_profile_recovery_audit: dict[str, dict[str, float | str]] = {}
        (
            efss,
            native_profile_recovered_vehicle_ids,
            native_profile_upstream_lane_vehicle_ids,
        ) = _recover_native_conflict_profile_efss_slots(
            efss,
            physical_efss=physical_efss,
            requests=requests,
            fixed_occupancies=fixed,
            residual_projector=self.efss_projector,
            maximum_entry_speed_by_vehicle=vehicle_speed_caps,
            maximum_acceleration_mps2=(self.joint_config.maximum_acceleration_mps2),
            comfortable_deceleration_mps2=(
                self.joint_config.comfortable_deceleration_mps2
            ),
            maximum_jerk_mps3=self.trajectory_planner.config.maximum_jerk_mps3,
            libsumo=libsumo,
            movement_map=self.movement_map,
            recovery_audit=native_profile_recovery_audit,
        )
        (
            efss,
            anchor_delay_bound_count,
            anchor_delay_contraction_seconds,
        ) = _bound_anchored_efss_replan_delays(
            efss,
            anchor_entry_times=self._provisional_anchor_entry_times,
            maximum_cumulative_delay_seconds=(
                self._provisional_cumulative_replan_delay_seconds
            ),
        )
        self._latest_movement_entry_speed_caps = movement_speed_caps
        self._latest_vehicle_entry_speed_caps = vehicle_speed_caps
        self.v39_movement_speed_cap_application_count += speed_cap_count
        self.v39_s_curve_efss_refinement_count += s_curve_refinement_count
        self.v39_s_curve_efss_recovery_count += len(recovered_s_curve_vehicle_ids)
        self.v39_s_curve_efss_recovery_vehicle_ids.update(recovered_s_curve_vehicle_ids)
        self.v39_native_conflict_profile_efss_recovery_count += len(
            native_profile_recovered_vehicle_ids
        )
        self.v39_native_conflict_profile_efss_recovery_vehicle_ids.update(
            native_profile_recovered_vehicle_ids
        )
        for vehicle_id, audit in native_profile_recovery_audit.items():
            reason = str(audit["reason"])
            self.v39_native_conflict_profile_efss_audit_reasons[reason] += 1
            if (
                reason != "recovered"
                and len(self.v39_native_conflict_profile_efss_audit_samples) < 64
            ):
                self.v39_native_conflict_profile_efss_audit_samples.append(
                    {
                        "simulation_time": float(simulation_time),
                        "vehicle_id": vehicle_id,
                        **audit,
                    }
                )
        self.v39_sumo_upstream_geometry_lane_resolution_count += len(
            native_profile_upstream_lane_vehicle_ids
        )
        self.v39_sumo_upstream_geometry_lane_resolution_vehicle_ids.update(
            native_profile_upstream_lane_vehicle_ids
        )
        self.v39_anchor_delay_bound_count += anchor_delay_bound_count
        self.v39_anchor_delay_bound_contraction_seconds += (
            anchor_delay_contraction_seconds
        )
        service_age = {
            request.vehicle_id: request.service_age_at(simulation_time)
            for request in self.request_manager.active_requests()
        }
        base_scene = self.scene_encoder.encode(
            tuple(self.state_by_vehicle.values()),
            simulation_time=simulation_time,
            requests={request.vehicle_id: request for request in requests},
            icv_penetration=self.replay_config.icv_penetration,
        )
        guidance = self._guidance(simulation_time, base_scene)
        diffusion_risk = self._diffusion_risk(simulation_time, base_scene)
        encoding = encode_v39_scene(
            base_scene,
            efss_result=efss,
            guidance=guidance,
            diffusion_risk=diffusion_risk,
            planning_horizon_seconds=self.joint_config.planning_horizon_seconds,
        )
        active_mask = np.asarray(
            [
                float(vehicle_id is not None and vehicle_id in efss.by_vehicle_id())
                for vehicle_id in encoding.icv_slot_vehicle_ids
            ],
            np.float32,
        )
        fallback_required = _v39_actor_churn_efss_fallback_required(
            configured=(
                self._v39_actor_churn_efss_fallback_enabled
                and not isinstance(
                    self.policy_backend,
                    V39EFSSBaselinePolicyBackend,
                )
            ),
            already_active=self._v39_actor_churn_efss_fallback_active,
            icv_penetration=self.replay_config.icv_penetration,
            minimum_icv_penetration=(
                self._v39_actor_churn_efss_fallback_minimum_icv_penetration
            ),
            transaction_lock_rollback_count=self.v39_transaction_lock_rollback_count,
            minimum_transaction_lock_rollback_count=(
                self._v39_actor_churn_efss_fallback_minimum_rollback_count
            ),
        )
        if fallback_required and not self._v39_actor_churn_efss_fallback_active:
            self._v39_actor_churn_efss_fallback_active = True
            self.v39_actor_churn_efss_fallback_activation_count += 1
            self.v39_actor_churn_efss_fallback_activation_time = float(
                simulation_time
            )
        if self._v39_actor_churn_efss_fallback_active:
            raw_action = self._v39_actor_churn_efss_fallback_backend.select(
                encoding,
                active_slot_mask=active_mask,
                simulation_time=simulation_time,
            )
            decoded_source = "v39_actor_churn_efss_fallback"
            self.v39_actor_churn_efss_fallback_step_count += 1
        else:
            raw_action = self.policy_backend.select(
                encoding,
                active_slot_mask=active_mask,
                simulation_time=simulation_time,
            )
            decoded_source = "v39_roadside_actor"
        force_earliest_vehicle_ids = _v39_force_earliest_service_vehicle_ids(
            requests,
            service_order_protection_age_seconds=(
                self.joint_config.service_order_protection_age_seconds
            ),
            rollback_service_priority_vehicle_ids=(
                self._rollback_service_priority_vehicle_ids
            ),
        )
        decoded = self.codec.decode(
            raw_action,
            slot_vehicle_ids=encoding.icv_slot_vehicle_ids,
            efss_result=efss,
            simulation_time=simulation_time,
            source=decoded_source,
            required_vehicle_ids={
                request.vehicle_id
                for request in requests
                if request.vehicle_id in self._provisional_anchor_entry_times
            }
            | set(self._v39_route_lane_replan_required_vehicle_ids)
            | set(self._v39_coordination_required_vehicle_ids)
            | set(self._rollback_service_priority_vehicle_ids),
            force_earliest_vehicle_ids=force_earliest_vehicle_ids,
        )
        (
            trajectory_feasible_action,
            trajectory_audit,
            candidate_profiles,
        ) = _map_stoppable_free_flow_action(
            decoded.residual_action,
            requests=requests,
            efss_result=efss,
            fallback_projector=self.efss_projector,
            maximum_speed_reduction_mps=(
                self.action_config.maximum_speed_reduction_mps
            ),
            minimum_entry_speed_mps=self.action_config.minimum_entry_speed_mps,
            maximum_acceleration_mps2=(self.joint_config.maximum_acceleration_mps2),
            comfortable_deceleration_mps2=(
                self.joint_config.comfortable_deceleration_mps2
            ),
            maximum_jerk_mps3=self.trajectory_planner.config.maximum_jerk_mps3,
            speed_reduction_fractions=decoded.speed_reduction_fractions,
            maximum_initial_deceleration_mps2=(
                self._maximum_recoverable_initial_deceleration_mps2
            ),
        )
        transactional_action, retained_count = retain_feasible_actor_slots(
            trajectory_feasible_action,
            previous_passages=(
                {
                    vehicle_id: passage
                    for vehicle_id, passage in self._accepted_passages.items()
                    if vehicle_id not in reopened_provisional_ids
                }
            ),
            efss_result=efss,
            simulation_time=simulation_time,
        )
        if self._transient_service_recovery_barrier_enabled:
            (
                transient_service_recovery_ids,
                transient_service_recovery_deferred_ids,
            ) = _v39_transient_service_recovery_deferrals(
                transactional_action,
                requests=requests,
                efss_result=efss,
                service_priority_vehicle_ids=(
                    self._rollback_service_priority_vehicle_ids
                ),
                state_by_vehicle=self.state_by_vehicle,
                reservation_manager=self.reservation_manager,
                maximum_service_distance_m=(
                    self._transient_service_recovery_barrier_distance_m
                ),
                comfortable_deceleration_mps2=(
                    self.joint_config.comfortable_deceleration_mps2
                ),
                control_interval_seconds=self.timing.vehicle_decision_interval,
            )
        else:
            transient_service_recovery_ids = frozenset()
            transient_service_recovery_deferred_ids = frozenset()
        if transient_service_recovery_deferred_ids:
            # This is a one-snapshot ordering barrier, not a new reservation.
            # Deferred intents remain active requests and are reconsidered on
            # the next roadside tick, after the service claimant has reached a
            # stopped-restart-feasible state.
            transactional_action = replace(
                transactional_action,
                intents=tuple(
                    intent
                    for intent in transactional_action.intents
                    if intent.vehicle_id
                    not in transient_service_recovery_deferred_ids
                ),
            )
            self.v39_transient_service_recovery_barrier_step_count += 1
            self.v39_transient_service_recovery_barrier_vehicle_ids.update(
                transient_service_recovery_ids
            )
            self.v39_transient_service_recovery_deferred_vehicle_ids.update(
                transient_service_recovery_deferred_ids
            )
        protected_anchor_ids = frozenset(
            request.vehicle_id
            for request in requests
            if request.vehicle_id in self._provisional_anchor_entry_times
        )
        native_icv_priority_pairs = (
            _v39_native_icv_priority_tie_precedence_pairs(
                requests,
                transactional_action,
                movement_map=self.movement_map,
                reservation_manager=self.reservation_manager,
                simulation_time=simulation_time,
                maximum_priority_arrival_lag_seconds=(
                    self._native_icv_priority_maximum_arrival_lag_seconds
                ),
                actor_override_margin=(
                    self._native_icv_priority_actor_override_margin
                ),
                service_order_protection_age_seconds=(
                    self.joint_config.service_order_protection_age_seconds
                ),
                service_order_protection_distance_m=(
                    self.joint_config.service_order_protection_distance_m
                ),
                turn_hierarchy_only=(
                    self._native_icv_priority_turn_hierarchy_only
                ),
                service_order_priority_vehicle_ids=(
                    self._rollback_service_priority_vehicle_ids
                ),
            )
            if self._native_icv_priority_tie_break_enabled
            else frozenset()
        )
        self.v39_native_icv_priority_tie_pair_step_count += len(
            native_icv_priority_pairs
        )
        self.v39_native_icv_priority_tie_pairs.update(native_icv_priority_pairs)
        active_intent_ids = {
            intent.vehicle_id for intent in transactional_action.intents
        }
        persisted_work_conserving_pairs = frozenset(
            (candidate_id, claimant_id)
            for claimant_id, candidate_id in (
                self._bounded_work_conserving_bypass_by_claimant.items()
            )
            if candidate_id in active_intent_ids and claimant_id in active_intent_ids
        )
        # A persisted atomic lifecycle edge is stronger than the later native
        # close-arrival tie probe.  Remove only its exact reverse to avoid a
        # preference cycle; all physical/statutory HDV constraints are outside
        # this ICV tie relation and remain untouched.
        schedule_native_icv_priority_pairs = frozenset(
            pair
            for pair in native_icv_priority_pairs
            if (pair[1], pair[0]) not in persisted_work_conserving_pairs
        )
        if self._bounded_work_conserving_bypass_enabled:
            verified_stalled_parallel_lane_claimant_ids = (
                _v39_stalled_parallel_lane_native_choice_ids(
                    self.state_by_vehicle,
                    self.movement_map,
                    rollback_count_by_vehicle=self._rollback_count_by_vehicle,
                    minimum_waiting_time_seconds=(
                        self._v39_stalled_parallel_lane_minimum_wait_seconds
                    ),
                    minimum_rollback_count=(
                        self._v39_stalled_parallel_lane_minimum_rollback_count
                    ),
                    maximum_speed_mps=(
                        self._v39_stalled_parallel_lane_maximum_speed_mps
                    ),
                    maximum_stopline_distance_m=(
                        self._v39_stalled_parallel_lane_maximum_distance_m
                    ),
                    maximum_follower_distance_m=(
                        self._v39_stalled_parallel_lane_follower_distance_m
                    ),
                    minimum_follower_speed_mps=(
                        self._v39_stalled_parallel_lane_minimum_follower_speed_mps
                    ),
                )
                if self._bounded_work_conserving_require_parallel_lane_evidence
                else None
            )
            new_work_conserving_pairs = (
                _v39_bounded_work_conserving_precedence_pairs(
                    requests,
                    transactional_action,
                    efss_by_vehicle=efss.by_vehicle_id(),
                    state_by_vehicle=self.state_by_vehicle,
                    reservation_manager=self.reservation_manager,
                    simulation_time=simulation_time,
                    rollback_count_by_vehicle=self._rollback_count_by_vehicle,
                    rollback_service_priority_vehicle_ids=(
                        self._rollback_service_priority_vehicle_ids
                    ),
                    transaction_locked_vehicle_ids=(
                        set(self._transaction_locked_passages).difference(
                            reopened_provisional_ids
                        )
                    ),
                    committed_vehicle_ids=set(self._committed_passages),
                    used_claimant_vehicle_ids=(
                        set(self._bounded_work_conserving_bypass_by_claimant)
                        | {
                            claimant_id
                            for claimant_id, bypass_count in (
                                self._bounded_work_conserving_bypass_count_by_claimant.items()
                            )
                            if bypass_count
                            >= self._bounded_work_conserving_maximum_bypasses_per_claimant
                        }
                    ),
                    eligible_claimant_vehicle_ids=(
                        verified_stalled_parallel_lane_claimant_ids
                    ),
                    existing_precedence_pairs=(
                        schedule_native_icv_priority_pairs
                        | persisted_work_conserving_pairs
                    ),
                    minimum_claimant_wait_seconds=(
                        self.joint_config.service_order_protection_age_seconds
                    ),
                    minimum_claimant_rollback_count=(
                        self._bounded_work_conserving_minimum_rollback_count
                    ),
                    maximum_claimant_speed_mps=0.1,
                    maximum_claimant_distance_m=(
                        self._bounded_work_conserving_maximum_claimant_distance_m
                    ),
                    minimum_claimant_efss_delay_seconds=(
                        self._bounded_work_conserving_minimum_claimant_efss_delay_seconds
                    ),
                    minimum_candidate_speed_mps=(
                        self._bounded_work_conserving_minimum_candidate_speed_mps
                    ),
                    maximum_candidate_wait_seconds=(
                        self._bounded_work_conserving_maximum_candidate_wait_seconds
                    ),
                    maximum_candidate_efss_delay_seconds=(
                        self._bounded_work_conserving_maximum_candidate_efss_delay_seconds
                    ),
                    maximum_candidate_arrival_horizon_seconds=(
                        self._bounded_work_conserving_candidate_arrival_horizon_seconds
                    ),
                    minimum_actor_priority_advantage=(
                        self._bounded_work_conserving_minimum_actor_priority_advantage
                    ),
                    maximum_candidate_rollback_count=(
                        self._bounded_work_conserving_maximum_candidate_rollback_count
                    ),
                    rejection_audit=(
                        self.v39_bounded_work_conserving_rejection_samples
                    ),
                )
            )
        else:
            new_work_conserving_pairs = frozenset()
        work_conserving_pairs = (
            persisted_work_conserving_pairs | new_work_conserving_pairs
        )
        existing_icv_precedence_pairs = (
            schedule_native_icv_priority_pairs | work_conserving_pairs
        )
        kinetic_progress_pairs = (
            _v39_kinetic_progress_precedence_pairs(
                requests,
                transactional_action,
                reservation_manager=self.reservation_manager,
                simulation_time=simulation_time,
                native_progress_vehicle_ids=frozenset(
                    vehicle_id
                    for vehicle_id, mode in self.previous_control_modes.items()
                    if mode is ControlMode.SUMO_NATIVE
                ),
                transaction_locked_vehicle_ids=(
                    set(self._transaction_locked_passages).difference(
                        reopened_provisional_ids
                    )
                ),
                committed_vehicle_ids=set(self._committed_passages),
                existing_precedence_pairs=existing_icv_precedence_pairs,
                comfortable_deceleration_mps2=(
                    self.joint_config.comfortable_deceleration_mps2
                ),
                stop_line_buffer_m=self.wait_controller.stop_line_buffer,
                minimum_progress_speed_mps=(
                    self._kinetic_progress_minimum_speed_mps
                ),
                minimum_speed_advantage_mps=(
                    self._kinetic_progress_minimum_speed_advantage_mps
                ),
                maximum_arrival_lag_seconds=(
                    self._kinetic_progress_maximum_arrival_lag_seconds
                ),
                maximum_stopping_margin_m=(
                    self._kinetic_progress_maximum_stopping_margin_m
                ),
                maximum_yielding_wait_seconds=(
                    self._kinetic_progress_maximum_yielding_wait_seconds
                ),
                maximum_actor_priority_disadvantage=(
                    self._kinetic_progress_maximum_actor_priority_disadvantage
                ),
                service_order_protection_age_seconds=(
                    self.joint_config.service_order_protection_age_seconds
                ),
                service_order_protection_distance_m=(
                    self.joint_config.service_order_protection_distance_m
                ),
            )
            if self._kinetic_progress_precedence_enabled
            else frozenset()
        )
        effective_icv_precedence_pairs = (
            existing_icv_precedence_pairs | kinetic_progress_pairs
        )
        self.v39_bounded_work_conserving_bypass_pair_step_count += len(
            work_conserving_pairs
        )
        self.v39_bounded_work_conserving_bypass_pairs.update(
            work_conserving_pairs
        )
        self.v39_kinetic_progress_precedence_pair_step_count += len(
            kinetic_progress_pairs
        )
        self.v39_kinetic_progress_precedence_pairs.update(
            kinetic_progress_pairs
        )
        graph = TransactionalSTGraph(
            self.reservation_manager,
            TransactionalSTGraphConfig(
                traversal_seconds=self.joint_config.traversal_seconds,
                planning_horizon_seconds=self.joint_config.planning_horizon_seconds,
                maximum_schedule_delay_seconds=(
                    self.efss_projector.efss_config.maximum_slot_delay_seconds
                ),
                maximum_entries=self.action_config.maximum_icvs,
                control_interval_seconds=self.timing.vehicle_decision_interval,
                comfortable_deceleration_mps2=(
                    self.joint_config.comfortable_deceleration_mps2
                ),
                maximum_deceleration_mps2=4.5,
                stopline_buffer_m=self.wait_controller.stop_line_buffer,
                # Priority is a scheduling preference, not an absolute-time
                # command. The graph assigns earliest feasible slots in Actor
                # order and commits the complete cohort atomically.
                strict_actor_timing=False,
                enforce_service_order_protection=True,
                work_conserving_arrival_band_seconds=(
                    self._work_conserving_arrival_band_seconds
                ),
            ),
        )
        committed_windows = tuple(self._committed_reservation_windows(simulation_time))
        proposed_conflict_profiles = self.efss_projector.conflict_profile_proposals(
            graph=graph,
            action=transactional_action,
            requests=requests,
            efss_by_vehicle=efss.by_vehicle_id(),
            external_windows=fixed,
            committed_windows=committed_windows,
            statutory_precedence_pairs=effective_icv_precedence_pairs,
            # Far provisional passages are reversible. Explicitly protecting
            # every old anchor erased learned order; the graph still enforces
            # statutory/same-lane order and its age/distance starvation barrier.
            service_order_priority_vehicle_ids=frozenset(
                self._rollback_service_priority_vehicle_ids
            ),
            forbidden_vehicle_ids=frozenset(),
            maximum_entry_speed_by_vehicle={
                request.vehicle_id: cap
                for request in requests
                if (
                    cap := vehicle_speed_caps.get(
                        request.vehicle_id,
                        movement_speed_caps.get(request.movement_id),
                    )
                )
                is not None
            },
        )
        conflict_profile_proposals, conflict_profile_trajectories = (
            _executable_conflict_profile_proposals(
                proposed_conflict_profiles,
                requests=requests,
                simulation_time=simulation_time,
                maximum_acceleration_mps2=(
                    self.trajectory_planner.config.maximum_acceleration_mps2
                ),
                comfortable_deceleration_mps2=(
                    self.joint_config.comfortable_deceleration_mps2
                ),
                maximum_jerk_mps3=(self.trajectory_planner.config.maximum_jerk_mps3),
                stopped_restart_entry_feasible=(
                    self.efss_projector.stopped_restart_entry_is_trajectory_feasible
                ),
            )
        )
        candidate_profiles.update(conflict_profile_trajectories)
        self.v39_conflict_profile_proposal_count += len(proposed_conflict_profiles)
        self.v39_executable_conflict_profile_proposal_count += len(
            conflict_profile_proposals
        )
        transaction = graph.prepare(
            action=transactional_action,
            requests=requests,
            efss_by_vehicle=efss.by_vehicle_id(),
            fixed_windows=fixed,
            committed_windows=committed_windows,
            statutory_precedence_pairs=effective_icv_precedence_pairs,
            service_order_priority_vehicle_ids=frozenset(
                self._rollback_service_priority_vehicle_ids
            ),
            conflict_profile_proposals=conflict_profile_proposals,
        )
        if len(self.v39_rollback_service_reinstall_samples) < 256:
            all_request_ids = {request.vehicle_id for request in all_requests}
            cohort_request_ids = {request.vehicle_id for request in requests}
            decoded_ids = {
                intent.vehicle_id for intent in decoded.residual_action.intents
            }
            trajectory_ids = {
                intent.vehicle_id
                for intent in trajectory_feasible_action.intents
            }
            transactional_ids = {
                intent.vehicle_id for intent in transactional_action.intents
            }
            prepared_ids = {
                passage.vehicle_id for passage in transaction.prepared_passages
            }
            rejection_by_id = {
                rejection.vehicle_id: rejection.reason
                for rejection in transaction.rejections
            }
            efss_rejection_by_id_for_audit = {
                rejection.vehicle_id: rejection.reason
                for rejection in efss.rejections
            }
            for vehicle_id in sorted(self._rollback_service_priority_vehicle_ids):
                if vehicle_id not in all_request_ids:
                    continue
                if (
                    vehicle_id in self._accepted_passages
                    and vehicle_id not in cohort_request_ids
                    and vehicle_id not in reopened_provisional_ids
                ):
                    continue
                self.v39_rollback_service_reinstall_samples.append(
                    {
                        "simulation_time": float(simulation_time),
                        "vehicle_id": vehicle_id,
                        "cohort_request": vehicle_id in cohort_request_ids,
                        "reopened_for_transaction": (
                            vehicle_id in reopened_provisional_ids
                        ),
                        "decoded_intent": vehicle_id in decoded_ids,
                        "trajectory_intent": vehicle_id in trajectory_ids,
                        "transactional_intent": vehicle_id in transactional_ids,
                        "prepared_passage": vehicle_id in prepared_ids,
                        "efss_rejection_reason": efss_rejection_by_id_for_audit.get(
                            vehicle_id, ""
                        ),
                        "transaction_rejection_reason": rejection_by_id.get(
                            vehicle_id, ""
                        ),
                        "stored_provisional": vehicle_id in self._provisional_passages,
                        "stored_transaction_locked": (
                            vehicle_id in self._transaction_locked_passages
                        ),
                        "stored_committed": vehicle_id in self._committed_passages,
                    }
                )
                if len(self.v39_rollback_service_reinstall_samples) >= 256:
                    break
        released_anchor_ids = protected_anchor_ids.difference(
            self._provisional_passages
        )
        fresh_request_ids = new_request_ids.difference(protected_anchor_ids)
        required_continuity_ids = set(
            reopened_provisional_ids if fresh_request_ids or released_anchor_ids else ()
        )
        if released_anchor_ids:
            request_by_id = {request.vehicle_id: request for request in requests}
            required_continuity_ids.add(
                min(
                    released_anchor_ids,
                    key=lambda vehicle_id: (
                        request_by_id[vehicle_id].request_time,
                        request_by_id[vehicle_id].distance_to_stop_line,
                        vehicle_id,
                    ),
                )
            )
        efss_rejection_by_id = {
            rejection.vehicle_id: rejection.reason for rejection in efss.rejections
        }
        externally_infeasible_continuity_ids = (
            _v39_externally_infeasible_continuity_ids(
                required_vehicle_ids=required_continuity_ids,
                continuity_candidate_vehicle_ids=(
                    set(reopened_provisional_ids)
                    | set(released_anchor_ids).intersection(
                        self._externally_invalidated_anchor_vehicle_ids
                    )
                ),
                efss_rejection_reasons=efss_rejection_by_id,
                trajectory_rejected_vehicle_ids=frozenset(
                    trajectory_audit.rejected_vehicle_ids
                ),
            )
        )
        required_continuity_ids.difference_update(externally_infeasible_continuity_ids)
        continuity_violation_details = _v39_provisional_continuity_violation_details(
            transaction.prepared_passages,
            protected_vehicle_ids=protected_anchor_ids,
            required_vehicle_ids=required_continuity_ids,
            previous_passages=self._provisional_passages,
            anchor_entry_times=self._provisional_anchor_entry_times,
            minimum_safe_entry_times={
                vehicle_id: slot.earliest_entry_time
                for vehicle_id, slot in efss.by_vehicle_id().items()
            },
            maximum_cumulative_delay_seconds=(
                self._provisional_cumulative_replan_delay_seconds
            ),
        )
        decoded_intent_ids = {
            intent.vehicle_id for intent in decoded.residual_action.intents
        }
        trajectory_intent_ids = {
            intent.vehicle_id for intent in trajectory_feasible_action.intents
        }
        transactional_intent_ids = {
            intent.vehicle_id for intent in transactional_action.intents
        }
        transaction_rejection_by_id = {
            rejection.vehicle_id: rejection.reason
            for rejection in transaction.rejections
        }
        for vehicle_id, detail in continuity_violation_details.items():
            detail.update(
                {
                    "efss_rejection_reason": efss_rejection_by_id.get(vehicle_id, ""),
                    "decoded_intent_present": str(vehicle_id in decoded_intent_ids),
                    "trajectory_intent_present": str(
                        vehicle_id in trajectory_intent_ids
                    ),
                    "transactional_intent_present": str(
                        vehicle_id in transactional_intent_ids
                    ),
                    "transaction_rejection_reason": transaction_rejection_by_id.get(
                        vehicle_id, ""
                    ),
                    "reopened_for_transaction": str(
                        vehicle_id in reopened_provisional_ids
                    ),
                    "stored_as_provisional": str(
                        vehicle_id in self._provisional_passages
                    ),
                    "stored_as_transaction_locked": str(
                        vehicle_id in self._transaction_locked_passages
                    ),
                    "stored_as_committed": str(vehicle_id in self._committed_passages),
                    "released_anchor": str(vehicle_id in released_anchor_ids),
                }
            )
        continuity_violations = frozenset(continuity_violation_details)
        if continuity_violations:
            commit = _v39_cohort_rollback_result(
                transaction_id=transaction.transaction_id,
                base_version=transaction.base_version,
                new_vehicle_ids=new_request_ids,
                existing_rejections=transaction.rejections,
                status="provisional_continuity_rollback",
            )
            self._cohort_replan_deferred_vehicle_ids.update(new_request_ids)
            self.v39_provisional_cohort_continuity_rollback_count += 1
            self.v39_provisional_cohort_continuity_rollback_vehicle_ids.update(
                continuity_violations
            )
            for vehicle_id, detail in continuity_violation_details.items():
                reason = str(detail["reason"])
                self.v39_provisional_continuity_violation_reasons[reason] += 1
                overrun = float(detail.get("overrun_seconds", 0.0))
                self.v39_provisional_continuity_maximum_overrun_seconds = max(
                    self.v39_provisional_continuity_maximum_overrun_seconds,
                    overrun,
                )
                if len(self.v39_provisional_continuity_violation_samples) < 32:
                    self.v39_provisional_continuity_violation_samples.append(
                        {
                            "simulation_time": float(simulation_time),
                            "vehicle_id": vehicle_id,
                            **detail,
                        }
                    )
        else:
            commit = graph.commit(transaction)
            if reopen_provisional and not commit.committed:
                commit = _v39_cohort_rollback_result(
                    transaction_id=transaction.transaction_id,
                    base_version=transaction.base_version,
                    new_vehicle_ids=new_request_ids,
                    existing_rejections=commit.rejections,
                    status="provisional_atomic_commit_rollback",
                )
                self._cohort_replan_deferred_vehicle_ids.update(new_request_ids)
        if commit.committed and externally_infeasible_continuity_ids:
            self.v39_external_anchor_deferral_count += len(
                externally_infeasible_continuity_ids
            )
            self.v39_external_anchor_deferral_vehicle_ids.update(
                externally_infeasible_continuity_ids
            )
        for rejection in commit.rejections:
            self._start_stoppable_replan_hold(
                rejection.vehicle_id, simulation_time=simulation_time
            )
        accepted = {passage.vehicle_id: passage for passage in commit.passages}
        if commit.committed and new_work_conserving_pairs:
            request_by_id_for_bypass = {
                request.vehicle_id: request for request in requests
            }
            intent_by_id_for_bypass = {
                intent.vehicle_id: intent
                for intent in transactional_action.intents
            }
            efss_by_id_for_bypass = efss.by_vehicle_id()
            for candidate_id, claimant_id in sorted(new_work_conserving_pairs):
                if (
                    candidate_id not in accepted
                    or claimant_id
                    in self._bounded_work_conserving_bypass_by_claimant
                ):
                    continue
                self._bounded_work_conserving_bypass_by_claimant[
                    claimant_id
                ] = candidate_id
                self._bounded_work_conserving_bypass_count_by_claimant[
                    claimant_id
                ] += 1
                self.v39_bounded_work_conserving_bypass_activation_count += 1
                if len(self.v39_bounded_work_conserving_bypass_samples) < 64:
                    claimant_request = request_by_id_for_bypass[claimant_id]
                    candidate_slot = efss_by_id_for_bypass[candidate_id]
                    claimant_slot = efss_by_id_for_bypass[claimant_id]
                    self.v39_bounded_work_conserving_bypass_samples.append(
                        {
                            "simulation_time": float(simulation_time),
                            "candidate_vehicle_id": candidate_id,
                            "claimant_vehicle_id": claimant_id,
                            "claimant_waiting_time_seconds": float(
                                claimant_request.waiting_time
                            ),
                            "claimant_rollback_count": int(
                                self._rollback_count_by_vehicle.get(claimant_id, 0)
                            ),
                            "claimant_efss_delay_seconds": max(
                                0.0,
                                float(claimant_slot.earliest_entry_time)
                                - float(claimant_slot.natural_entry_time),
                            ),
                            "candidate_efss_delay_seconds": max(
                                0.0,
                                float(candidate_slot.earliest_entry_time)
                                - float(candidate_slot.natural_entry_time),
                            ),
                            "candidate_priority": float(
                                intent_by_id_for_bypass[
                                    candidate_id
                                ].service_priority
                            ),
                            "claimant_priority": float(
                                intent_by_id_for_bypass[
                                    claimant_id
                                ].service_priority
                            ),
                        }
                    )
        completed_wait_service_replan_ids = set(waiting_replan_ids).intersection(
            accepted
        )
        if commit.committed and completed_wait_service_replan_ids:
            self._wait_service_replan_completed_vehicle_ids.update(
                completed_wait_service_replan_ids
            )
            self.v39_wait_service_replan_count += len(
                completed_wait_service_replan_ids
            )
            self.v39_wait_service_replan_vehicle_ids.update(
                completed_wait_service_replan_ids
            )
        if reopen_provisional and commit.committed:
            # The ST-Graph commit succeeded against a snapshot that deliberately
            # excluded the old reversible windows.  Replace that cohort only
            # now, after validation, so preparation failures cannot partially
            # mutate controller state.
            for vehicle_id in reopened_provisional_ids:
                self._provisional_passages.pop(vehicle_id, None)
                self._provisional_profile_bound_vehicle_ids.discard(vehicle_id)
                self._provisional_observed_hdv_ids.pop(vehicle_id, None)
                self._transaction_locked_passages.pop(vehicle_id, None)
                self._transaction_observed_hdv_ids.pop(vehicle_id, None)
                self._accepted_passages.pop(vehicle_id, None)
                self._trajectory_profiles.pop(vehicle_id, None)
                if vehicle_id not in accepted:
                    # A successful cohort transaction has deliberately ended
                    # this reversible option.  Keeping its old continuity
                    # anchor would let the displaced vehicle reopen the new
                    # winner on the next tick, producing an A/B/A/B eviction
                    # loop.  The request remains active and may obtain a fresh
                    # option against the now-atomic winner, but it no longer
                    # owns the superseded ordering contract.
                    self._provisional_anchor_entry_times.pop(vehicle_id, None)
                    self._externally_invalidated_anchor_vehicle_ids.discard(vehicle_id)
                    if vehicle_id in queue_blocked_request_ids:
                        # This option is absent because its physical queue head
                        # is still inside, not because another Actor option won
                        # the interval. Let it become a fresh candidate as soon
                        # as measured queue clearance returns; its longitudinal
                        # motion stays under SUMO meanwhile.
                        self._replan_safe_approach_vehicle_ids.discard(vehicle_id)
                        self._replan_hold_until_by_vehicle.pop(vehicle_id, None)
                        self._cohort_replan_deferred_vehicle_ids.discard(vehicle_id)
                    else:
                        self._start_stoppable_replan_hold(
                            vehicle_id, simulation_time=simulation_time
                        )
                        self._cohort_replan_deferred_vehicle_ids.add(vehicle_id)
        for vehicle_id, passage in accepted.items():
            self._externally_invalidated_anchor_vehicle_ids.discard(vehicle_id)
            self._cohort_replan_deferred_vehicle_ids.discard(vehicle_id)
            self._required_replan_hdv_ids.pop(vehicle_id, None)
            self._v39_route_lane_replan_required_vehicle_ids.discard(vehicle_id)
            self._replan_safe_approach_vehicle_ids.discard(vehicle_id)
            self._replan_hold_until_by_vehicle.pop(vehicle_id, None)
            state = self.state_by_vehicle.get(vehicle_id)
            profile = candidate_profiles.get(vehicle_id)
            if profile is not None and (
                abs(profile.arrival_time_seconds - passage.entry_time) > 1.0e-6
                or abs(profile.target_speed_mps - passage.target_entry_speed_mps)
                > 1.0e-6
            ):
                profile = None
            if profile is not None:
                self._trajectory_profiles[vehicle_id] = profile
                self.v39_s_curve_profile_acceptance_count += 1
            else:
                self._trajectory_profiles.pop(vehicle_id, None)
                self.v39_quintic_fallback_acceptance_count += 1
            self.v39_committed_conflict_profile_count += int(
                passage.conflict_profile_speed_cap_mps is not None
            )
            self._provisional_anchor_entry_times.setdefault(
                vehicle_id, passage.entry_time
            )
            if state is not None and self._passage_ready_for_transaction_lock(
                state,
                passage,
                simulation_time=simulation_time,
                profile=profile,
            ):
                self._transaction_locked_passages[vehicle_id] = passage
                self._transaction_observed_hdv_ids[vehicle_id] = frozenset(
                    window.vehicle_id for window in soft_hdv
                )
                if _approach_is_physically_irreversible(
                    state,
                    braking_deceleration_mps2=(
                        self.joint_config.comfortable_deceleration_mps2
                    ),
                ):
                    self._committed_passages[vehicle_id] = passage
            else:
                self._provisional_passages[vehicle_id] = passage
                self._provisional_observed_hdv_ids[vehicle_id] = frozenset(
                    window.vehicle_id for window in soft_hdv
                )
                self.v39_provisional_acceptance_count += 1
            if vehicle_id in live_gap_replan_ids:
                self._verified_native_gap_locked_vehicle_ids.add(vehicle_id)
        self._sync_accepted_passages()
        self._v39_route_lane_unresolved_vehicle_ids = {
            vehicle_id
            for vehicle_id in self._accepted_passages
            if (state := self.state_by_vehicle.get(vehicle_id)) is not None
            and not state.inside_target_junction
            and not _v39_passage_lane_alignment_resolved(
                self.movement_map,
                movement_id=state.movement_id,
                current_lane_id=state.lane_id,
                passage_lane_id=self._accepted_passages[vehicle_id].lane_id,
            )
        }
        self._latest_encoding = encoding
        self._latest_decoded = decoded
        self._latest_commit = commit
        self._latest_fixed_windows = fixed
        self._latest_slot_ids = encoding.icv_slot_vehicle_ids
        self._latest_service_age = service_age
        self._latest_trajectory_action_audit = trajectory_audit
        self.v39_model_decision_count += 1
        self.v39_selected_vehicle_count += int(decoded.selected_slot_mask.sum())
        self.v39_committed_vehicle_count += len(commit.passages)
        self.v39_st_graph_rejection_count += len(commit.rejections)
        self.v39_slot_anchor_reuse_count += retained_count
        self.v39_trajectory_speed_range_contraction_count += (
            trajectory_audit.speed_range_contraction_count
        )
        self.v39_trajectory_entry_time_shift_count += (
            trajectory_audit.entry_time_shift_count
        )
        self.v39_trajectory_entry_time_shift_seconds += (
            trajectory_audit.entry_time_shift_seconds
        )
        self.v39_trajectory_feasibility_rejection_count += len(
            trajectory_audit.rejected_vehicle_ids
        )
        self.v39_policy_failure_count += int(
            bool(
                commit.rejections
                or commit.violations
                or self._latest_transaction_lock_rollback_count
                or self._latest_provisional_rollback_count
            )
        )
        self.phase_decision_count += 1
        self.roadside.current_phase_id = "v39_model_driven"
        self._log_plan(simulation_time, decoded, commit, fixed)

    def decide_vehicles(
        self, simulation_time: float, *, libsumo: Any | None = None
    ) -> None:
        self._commands = []
        self._current_control_rows = []
        self._live_conflict_ids_by_vehicle: dict[str, tuple[str, ...]] = {}
        if self._latest_encoding is None or self._latest_decoded is None:
            return
        minimum_ttc: float | None = None
        minimum_pet = self._minimum_schedule_pet()
        shield_count = 0
        illegal_count = 0

        for state in self.state_by_vehicle.values():
            if state.vehicle_type != "ICV":
                continue
            if not (
                state.inside_target_junction
                or _inside_control_zone(state, self.movement_map, self.rule_config)
            ):
                continue
            passage = self._accepted_passages.get(state.vehicle_id)
            native_no_regret = state.vehicle_id in self._native_no_regret_vehicle_ids
            route_lane_unresolved = bool(
                passage is not None
                and not state.inside_target_junction
                and not _v39_passage_lane_alignment_resolved(
                    self.movement_map,
                    movement_id=state.movement_id,
                    current_lane_id=state.lane_id,
                    passage_lane_id=passage.lane_id,
                )
            )
            if route_lane_unresolved and passage is not None:
                lane_rebind_blockers = {
                    window.vehicle_id: window for window in self._latest_fixed_windows
                }
                lane_rebind_blockers.update(
                    {
                        other_id: other.as_window()
                        for other_id, other in self._accepted_passages.items()
                        if other_id != state.vehicle_id
                    }
                )
                rebound_passage = _v39_open_slot_measured_lane_rebind(
                    passage,
                    state,
                    simulation_time=simulation_time,
                    control_interval=self.timing.vehicle_decision_interval,
                    movement_map=self.movement_map,
                    reservation_manager=self.reservation_manager,
                    blockers=tuple(lane_rebind_blockers.values()),
                )
                if rebound_passage is not None:
                    for passage_store in (
                        self._provisional_passages,
                        self._transaction_locked_passages,
                        self._committed_passages,
                    ):
                        if state.vehicle_id in passage_store:
                            passage_store[state.vehicle_id] = rebound_passage
                    self._accepted_passages[state.vehicle_id] = rebound_passage
                    self._v39_route_lane_unresolved_vehicle_ids.discard(
                        state.vehicle_id
                    )
                    self.v39_open_slot_measured_lane_rebind_count += 1
                    self.v39_open_slot_measured_lane_rebind_vehicle_ids.add(
                        state.vehicle_id
                    )
                    passage = rebound_passage
                    route_lane_unresolved = False
            same_stream_leader_native_follow = False
            if (
                self._same_stream_leader_native_follow_enabled
                and passage is not None
            ):
                leader_id, leader_gap = self.leader_info_by_vehicle.get(
                    state.vehicle_id,
                    (None, None),
                )
                leader_state = (
                    self.state_by_vehicle.get(leader_id) if leader_id else None
                )
                same_stream_leader_native_follow = (
                    _v39_same_stream_leader_native_follow_required(
                        state,
                        leader_state,
                        passage,
                        leader_gap_m=leader_gap,
                        # The accepted passage already carries the canonical
                        # incoming lane.  ``state.lane_id`` can still be an
                        # upstream connector (for example ``-29_1`` before
                        # ``-54_1``), which is deliberately unresolved for a
                        # multi-lane movement and would hide the physical
                        # same-stream leader this guard is meant to handle.
                        ego_geometry_lane_id=str(passage.lane_id or ""),
                        leader_geometry_lane_id=(
                            _approach_geometry_lane_id(
                                self.movement_map,
                                movement_id=leader_state.movement_id,
                                lane_id=leader_state.lane_id,
                            )
                            if leader_state is not None
                            else ""
                        ),
                        simulation_time=simulation_time,
                        control_interval_seconds=(
                            self.timing.vehicle_decision_interval
                        ),
                        comfortable_deceleration_mps2=(
                            self.joint_config.comfortable_deceleration_mps2
                        ),
                        stop_line_buffer_m=self.wait_controller.stop_line_buffer,
                        maximum_leader_gap_m=(
                            self._same_stream_leader_native_follow_maximum_gap_m
                        ),
                        exact_link_observed=(
                            state.vehicle_id
                            in self._latest_native_hdv_priority.observed_icv_link_ids
                        ),
                        exact_link_open=(
                            state.vehicle_id
                            in self._latest_native_hdv_priority.explicitly_open_icv_ids
                        ),
                    )
                )
            if state.vehicle_id in self._latest_v39_queue_blocked_request_ids:
                # The preceding internal vehicle owns the longitudinal gap.
                # Keep car-following with SUMO while the roadside reallocates
                # crossing capacity to physically reachable ICVs. This is a
                # live, reversible deferral rather than a permanent handoff.
                self.v39_queue_causal_native_follow_step_count += 1
                self.v39_queue_causal_native_follow_vehicle_ids.add(
                    state.vehicle_id
                )
                command = _VehicleCommand(
                    state=state,
                    control_mode=ControlMode.SUMO_NATIVE,
                    target_speed_mps=None,
                    wait=False,
                    safety_allowed=True,
                    reason="roadside_queue_causal_native_follow",
                    minimum_ttc_seconds=None,
                    minimum_pet_seconds=minimum_pet,
                    junction_priority_override=False,
                )
            elif native_no_regret:
                # A no-regret handoff is an ownership transfer, not a one-tick
                # fallback. Keep SUMO's right-of-way and longitudinal control
                # through the entire junction instead of silently reclaiming
                # the vehicle as soon as it enters an internal lane.
                command = _VehicleCommand(
                    state=state,
                    control_mode=ControlMode.SUMO_NATIVE,
                    target_speed_mps=None,
                    wait=False,
                    safety_allowed=True,
                    reason="native_no_regret_junction_handoff",
                    minimum_ttc_seconds=None,
                    minimum_pet_seconds=minimum_pet,
                    junction_priority_override=(
                        state.vehicle_id
                        in self._v39_native_no_regret_priority_vehicle_ids
                    ),
                )
            elif passage is not None and self._native_free_flow_slot_handoff_allowed(
                state,
                passage,
                simulation_time=simulation_time,
            ):
                # The slot has no learned ICV-ICV dependency.  Keep the
                # advisory plan in Replay, but do not impose its delayed ETA on
                # SUMO's native free-flow trajectory.
                self._activate_native_no_regret_handoff(state.vehicle_id)
                self.v39_native_free_flow_handoff_count += 1
                self.v39_native_free_flow_handoff_vehicle_ids.add(state.vehicle_id)
                command = _VehicleCommand(
                    state=state,
                    control_mode=ControlMode.SUMO_NATIVE,
                    target_speed_mps=None,
                    wait=False,
                    safety_allowed=True,
                    reason="native_free_flow_slot_handoff",
                    minimum_ttc_seconds=None,
                    minimum_pet_seconds=minimum_pet,
                    junction_priority_override=False,
                )
            elif same_stream_leader_native_follow:
                # An open-road S-curve is not executable through a physical
                # HDV leader.  A one-tick deferral is insufficient: as soon as
                # SUMO completes an evasive lane change the leader relation
                # disappears and the stale delayed curve immediately brakes
                # the ICV again.  Transfer the dependency-free passage to the
                # existing native-occupancy contract.  A later genuine
                # ICV-ICV conflict can still reactivate roadside ownership.
                if self._trajectory_profiles.pop(state.vehicle_id, None) is not None:
                    self.v39_same_stream_leader_profile_release_count += 1
                self._provisional_profile_bound_vehicle_ids.discard(
                    state.vehicle_id
                )
                self._activate_native_no_regret_handoff(state.vehicle_id)
                self.v39_same_stream_leader_native_follow_step_count += 1
                self.v39_same_stream_leader_native_follow_vehicle_ids.add(
                    state.vehicle_id
                )
                command = _VehicleCommand(
                    state=state,
                    control_mode=ControlMode.SUMO_NATIVE,
                    target_speed_mps=None,
                    wait=False,
                    safety_allowed=True,
                    reason="roadside_same_stream_leader_native_follow",
                    minimum_ttc_seconds=None,
                    minimum_pet_seconds=minimum_pet,
                    junction_priority_override=False,
                )
            elif route_lane_unresolved:
                # SUMO retains the discrete lane choice, while v77 keeps the
                # learned longitudinal contract active. The movement speed
                # bound and Actor residual are lane-independent; a jerk-aware
                # stopping envelope prevents a late lane resolution from
                # forcing an irreversible native handoff near the stop line.
                entry_speed_cap = self._latest_vehicle_entry_speed_caps.get(
                    state.vehicle_id,
                    self._latest_movement_entry_speed_caps.get(
                        state.movement_id,
                        self.trajectory_planner.config.speed_limit_mps,
                    ),
                )
                desired_target_speed = min(
                    self.trajectory_planner.config.speed_limit_mps,
                    float(passage.target_entry_speed_mps),
                    float(entry_speed_cap),
                )
                target_speed = _future_slot_stopping_target(
                    state,
                    passage,
                    simulation_time=simulation_time,
                    control_interval=self.timing.vehicle_decision_interval,
                    speed_limit_mps=self.trajectory_planner.config.speed_limit_mps,
                    maximum_acceleration_mps2=(
                        self.trajectory_planner.config.maximum_acceleration_mps2
                    ),
                    comfortable_deceleration_mps2=(
                        self.joint_config.comfortable_deceleration_mps2
                    ),
                    stop_line_buffer_m=self.wait_controller.stop_line_buffer,
                    desired_target_speed_mps=desired_target_speed,
                    exact_profile_tracking=False,
                )
                learned_route_control = bool(self._learned_icv_authority_enabled)
                if learned_route_control:
                    target_speed = min(
                        target_speed,
                        _jerk_aware_stopping_speed_cap(
                            state,
                            comfortable_deceleration_mps2=(
                                self.joint_config.comfortable_deceleration_mps2
                            ),
                            maximum_jerk_mps3=(
                                self.trajectory_planner.config.maximum_jerk_mps3
                            ),
                            control_interval_seconds=(
                                self.timing.vehicle_decision_interval
                            ),
                            stop_line_buffer_m=self.wait_controller.stop_line_buffer,
                        ),
                    )
                    target_speed = _jerk_limited_approach_speed_target(
                        state,
                        target_speed,
                        control_interval_seconds=(
                            self.timing.vehicle_decision_interval
                        ),
                        maximum_acceleration_mps2=(
                            self.trajectory_planner.config.maximum_acceleration_mps2
                        ),
                        comfortable_deceleration_mps2=(
                            self.joint_config.comfortable_deceleration_mps2
                        ),
                        maximum_jerk_mps3=(
                            self.trajectory_planner.config.maximum_jerk_mps3
                        ),
                        speed_limit_mps=(
                            self.trajectory_planner.config.speed_limit_mps
                        ),
                    )
                open_slot_lane_handoff = (
                    _v39_unresolved_lane_open_slot_native_handoff_allowed(
                        passage,
                        simulation_time=simulation_time,
                        control_interval=self.timing.vehicle_decision_interval,
                    )
                )
                route_lane_native_follow = bool(open_slot_lane_handoff)
                if open_slot_lane_handoff:
                    # The reserved slot is already open and carries no live
                    # predecessor, successor, or speed-cap dependency.  Make
                    # this an ownership transfer through the junction rather
                    # than reclaiming the vehicle on the next control tick and
                    # forcing it to stop while rebuilding the same passage.
                    self._v39_monotonic_open_slot_lane_handoff_vehicle_ids.add(
                        state.vehicle_id
                    )
                    self._activate_native_no_regret_handoff(state.vehicle_id)
                if (
                    not route_lane_native_follow
                    and not learned_route_control
                    and float(state.speed) > 0.5
                ):
                    route_lane_native_follow = bool(
                        target_speed + 1.0e-9 < max(0.0, float(state.speed))
                    )
                    natural_eta = max(
                        0.0,
                        float(state.distance_to_stop_line or 0.0),
                    ) / max(0.5, float(state.speed))
                    slot_gap = float(passage.entry_time) - float(simulation_time)
                    # If SUMO's unmodified trajectory would reach the line no
                    # earlier than the accepted slot (within one control tick),
                    # there is no reason to synthesize a speed target while
                    # the incoming connection is unresolved.
                    route_lane_native_follow = bool(
                        route_lane_native_follow
                        or slot_gap <= self.timing.vehicle_decision_interval + 1.0e-9
                        or natural_eta + self.timing.vehicle_decision_interval + 1.0e-9
                        >= slot_gap
                    )
                if route_lane_native_follow:
                    self.v39_route_lane_native_handoff_step_count += 1
                    self.v39_route_lane_native_handoff_vehicle_ids.add(state.vehicle_id)
                else:
                    self.v39_route_lane_speed_guard_step_count += 1
                    self.v39_route_lane_speed_guard_vehicle_ids.add(state.vehicle_id)
                command = _VehicleCommand(
                    state=state,
                    control_mode=(
                        ControlMode.SUMO_NATIVE
                        if route_lane_native_follow
                        else ControlMode.DREAMER_ENTER
                    ),
                    target_speed_mps=(
                        None if route_lane_native_follow else target_speed
                    ),
                    wait=False,
                    safety_allowed=True,
                    reason=(
                        "route_lane_alignment_open_slot_native_handoff"
                        if open_slot_lane_handoff
                        else (
                            "route_lane_alignment_native_braking_handoff"
                            if route_lane_native_follow
                            else (
                                "route_lane_alignment_jerk_limited_speed_guard"
                                if learned_route_control
                                else "route_lane_alignment_speed_guard"
                            )
                        )
                    ),
                    minimum_ttc_seconds=None,
                    minimum_pet_seconds=minimum_pet,
                    junction_priority_override=False,
                )
            elif state.inside_target_junction:
                unresolved_without_persistent_clearance = (
                    _unresolved_internal_conflicting_vehicle_ids(
                        passage,
                        self._latest_fixed_windows,
                        state_by_vehicle=self.state_by_vehicle,
                        reservation_manager=self.reservation_manager,
                        guard_icv_internal_geometry=(
                            self._v39_internal_icv_geometry_guard_enabled
                        ),
                    )
                    if passage is not None
                    else frozenset()
                )
                unresolved_internal_vehicle_ids = (
                    _unresolved_internal_conflicting_vehicle_ids(
                        passage,
                        self._latest_fixed_windows,
                        state_by_vehicle=self.state_by_vehicle,
                        reservation_manager=self.reservation_manager,
                        measured_cleared_pairs=(
                            self.v39_cleared_internal_pair_nonblocking_pairs
                        ),
                    )
                    if passage is not None
                    else frozenset()
                )
                persistent_clearance_applied = bool(
                    unresolved_without_persistent_clearance.difference(
                        unresolved_internal_vehicle_ids
                    )
                )
                self.v39_inside_measured_clearance_continuity_step_count += int(
                    persistent_clearance_applied
                )
                if persistent_clearance_applied:
                    self.v39_inside_measured_clearance_continuity_vehicle_ids.add(
                        state.vehicle_id
                    )
                priority_continuity = _inside_priority_continuity_allowed(
                    vehicle_id=state.vehicle_id,
                    passage=passage,
                    previously_overridden_vehicle_ids=(
                        self.junction_priority_override_vehicle_ids
                    ),
                    transaction_locked_vehicle_ids=set(
                        self._transaction_locked_passages
                    )
                    | set(self._committed_passages),
                    unresolved_internal_conflict_vehicle_ids=(
                        unresolved_internal_vehicle_ids
                    ),
                )
                priority_continuity = bool(
                    self._junction_priority_override_enabled and priority_continuity
                )
                self.v39_inside_priority_continuity_step_count += int(
                    priority_continuity
                )
                if priority_continuity:
                    self.v39_inside_priority_continuity_vehicle_ids.add(
                        state.vehicle_id
                    )
                profile_cap_active = self._internal_conflict_profile_cap_active(
                    passage,
                    vehicle_id=state.vehicle_id,
                )
                speed_contract_required = _v39_internal_speed_contract_required(
                    passage,
                    profile_cap_active=profile_cap_active,
                )
                live_ttc = (
                    self._live_conflict_time_gap(
                        state,
                        passage,
                        simulation_time,
                    )
                    if passage is not None
                    else None
                )
                unexpected_internal_vehicle_ids = (
                    _unexpected_internal_conflict_vehicle_ids(
                        passage,
                        unresolved_vehicle_ids=unresolved_internal_vehicle_ids,
                        profile_cap_active=profile_cap_active,
                    )
                )
                profile_resolved_vehicle_ids = frozenset(
                    unresolved_internal_vehicle_ids.difference(
                        unexpected_internal_vehicle_ids
                    )
                )
                if profile_resolved_vehicle_ids:
                    self.v39_internal_profile_dependency_resolution_step_count += 1
                    self.v39_internal_profile_dependency_resolution_vehicle_ids.add(
                        state.vehicle_id
                    )
                native_conflict_guard = bool(unexpected_internal_vehicle_ids)
                self.v39_inside_native_conflict_guard_step_count += int(
                    native_conflict_guard
                )
                atomic_priority_guard = bool(
                    priority_continuity and native_conflict_guard
                )
                self.v39_inside_atomic_priority_guard_step_count += int(
                    atomic_priority_guard
                )
                if atomic_priority_guard:
                    self.v39_inside_atomic_priority_guard_vehicle_ids.add(
                        state.vehicle_id
                    )
                internal_target_speed = None
                internal_native_speed_release = False
                if native_conflict_guard:
                    # An unexpected internal occupancy invalidates the stale
                    # profile. Return to SUMO's complete safety authority,
                    # including right-of-way checks inside the junction.
                    internal_native_speed_release = True
                if not native_conflict_guard:
                    target_speed_hold = bool(
                        self._internal_target_speed_hold_enabled
                        and passage is not None
                        and passage.target_entry_speed_mps
                        < self.trajectory_planner.config.speed_limit_mps - 1.0e-6
                    )
                    if not speed_contract_required and target_speed_hold:
                        internal_speed_cap = _sumo_internal_curve_speed_target(
                            libsumo,
                            state,
                            maximum_speed_mps=(
                                self.trajectory_planner.config.speed_limit_mps
                            ),
                            comfortable_longitudinal_deceleration_mps2=(
                                self.joint_config.comfortable_deceleration_mps2
                            ),
                            movement_map=self.movement_map,
                        )
                        desired_internal_speed = min(
                            float(internal_speed_cap),
                            float(passage.target_entry_speed_mps),
                        )
                        internal_target_speed = _jerk_limited_approach_speed_target(
                            state,
                            desired_internal_speed,
                            control_interval_seconds=(
                                self.timing.vehicle_decision_interval
                            ),
                            maximum_acceleration_mps2=(
                                self.trajectory_planner.config.maximum_acceleration_mps2
                            ),
                            comfortable_deceleration_mps2=(
                                self.joint_config.comfortable_deceleration_mps2
                            ),
                            maximum_jerk_mps3=(
                                self.trajectory_planner.config.maximum_jerk_mps3
                            ),
                            speed_limit_mps=(
                                self.trajectory_planner.config.speed_limit_mps
                            ),
                        )
                        self.v39_internal_target_speed_hold_step_count += 1
                        self.v39_internal_target_speed_hold_vehicle_ids.add(
                            state.vehicle_id
                        )
                    elif not speed_contract_required:
                        # The measured predecessor/successor has already left
                        # the junction, or this passage never carried a
                        # pair-local speed contract. The reservation remains
                        # in force while SUMO executes the exact internal-lane
                        # speed and curvature model.
                        if (
                            passage is not None
                            and passage.conflict_profile_speed_cap_mps is not None
                        ):
                            self.v39_internal_conflict_profile_release_step_count += 1
                            self.v39_internal_conflict_profile_release_vehicle_ids.add(
                                state.vehicle_id
                            )
                        else:
                            self.v39_internal_native_speed_release_step_count += 1
                            self.v39_internal_native_speed_release_vehicle_ids.add(
                                state.vehicle_id
                            )
                        internal_native_speed_release = True
                        internal_target_speed = None
                    else:
                        internal_speed_cap = _sumo_internal_curve_speed_target(
                            libsumo,
                            state,
                            maximum_speed_mps=(
                                self.trajectory_planner.config.speed_limit_mps
                            ),
                            comfortable_longitudinal_deceleration_mps2=(
                                self.joint_config.comfortable_deceleration_mps2
                            ),
                            movement_map=self.movement_map,
                        )
                        # ``target_entry_speed_mps`` constrains only the
                        # stop-line crossing. Pair-local conflict profiles are
                        # applied separately in execute(); while a live
                        # dependency remains, retain the curvature-aware
                        # target as a smooth fallback between profile ticks.
                        desired_internal_speed = float(internal_speed_cap)
                        internal_target_speed = _jerk_limited_approach_speed_target(
                            state,
                            desired_internal_speed,
                            control_interval_seconds=(
                                self.timing.vehicle_decision_interval
                            ),
                            maximum_acceleration_mps2=(
                                self.trajectory_planner.config.maximum_acceleration_mps2
                            ),
                            comfortable_deceleration_mps2=(
                                self.joint_config.comfortable_deceleration_mps2
                            ),
                            maximum_jerk_mps3=(
                                self.trajectory_planner.config.maximum_jerk_mps3
                            ),
                            speed_limit_mps=(
                                self.trajectory_planner.config.speed_limit_mps
                            ),
                        )
                command = _VehicleCommand(
                    state=state,
                    control_mode=(
                        ControlMode.SUMO_NATIVE
                        if native_conflict_guard
                        else ControlMode.DREAMER_ENTER
                    ),
                    target_speed_mps=internal_target_speed,
                    wait=False,
                    safety_allowed=True,
                    reason=(
                        "committed_junction_native_safety_release"
                        if native_conflict_guard
                        else (
                            "committed_junction_native_speed_release"
                            if internal_native_speed_release
                            else (
                                "committed_internal_conflict_profile"
                                if speed_contract_required
                                else "committed_junction_clearance"
                            )
                        )
                    ),
                    minimum_ttc_seconds=None,
                    minimum_pet_seconds=minimum_pet,
                    # Preserve the legally and atomically validated right for
                    # the complete internal traversal. Native mode is restored
                    # immediately on the outgoing edge in execute().
                    junction_priority_override=(
                        priority_continuity and not native_conflict_guard
                    ),
                )
            elif passage is None:
                hold_until = self._replan_hold_until_by_vehicle.get(
                    state.vehicle_id, -math.inf
                )
                replan_hold = simulation_time + 1.0e-9 < hold_until
                safe_replan_approach = (
                    state.vehicle_id in self._replan_safe_approach_vehicle_ids
                )
                if safe_replan_approach:
                    # Keep the kinematic WAIT actuator active until a new
                    # transactional slot is installed.  In kinematic mode it
                    # uses a bounded braking envelope, so this is a smooth
                    # safety handoff rather than the former hard WAIT followed
                    # by an abrupt SUMO_NATIVE release.
                    if self._native_replan_handoff_allowed(
                        state,
                        simulation_time=simulation_time,
                    ):
                        self._activate_native_no_regret_handoff(state.vehicle_id)
                        self.v39_native_advisory_handoff_count += 1
                        self.v39_native_advisory_handoff_vehicle_ids.add(
                            state.vehicle_id
                        )
                        command = _VehicleCommand(
                            state=state,
                            control_mode=ControlMode.SUMO_NATIVE,
                            target_speed_mps=None,
                            wait=False,
                            safety_allowed=True,
                            reason="native_replan_advisory_handoff",
                            minimum_ttc_seconds=None,
                            minimum_pet_seconds=minimum_pet,
                            junction_priority_override=False,
                        )
                    else:
                        self.v39_replan_safe_approach_step_count += 1
                        command = _VehicleCommand(
                            state=state,
                            control_mode=ControlMode.SUMO_WAIT,
                            target_speed_mps=None,
                            wait=True,
                            safety_allowed=True,
                            reason="transaction_replan_safe_approach",
                            minimum_ttc_seconds=None,
                            minimum_pet_seconds=minimum_pet,
                            junction_priority_override=False,
                        )
                elif replan_hold:
                    self.v39_replan_hold_step_count += 1
                    command = _VehicleCommand(
                        state=state,
                        control_mode=ControlMode.SUMO_WAIT,
                        target_speed_mps=None,
                        wait=True,
                        safety_allowed=True,
                        reason="transaction_replan_hold",
                        minimum_ttc_seconds=None,
                        minimum_pet_seconds=minimum_pet,
                        junction_priority_override=False,
                    )
                else:
                    self._replan_hold_until_by_vehicle.pop(state.vehicle_id, None)
                    if self._learned_icv_authority_enabled:
                        # A transaction can be absent for one roadside tick
                        # while a route lane resolves or a provisional slot is
                        # rebuilt. Keep longitudinal ownership continuous and
                        # remain comfortably stoppable; releasing to SUMO here
                        # creates an acceleration jump that the Actor neither
                        # selected nor observes as its own action.
                        stopping_cap = _jerk_aware_stopping_speed_cap(
                            state,
                            comfortable_deceleration_mps2=(
                                self.joint_config.comfortable_deceleration_mps2
                            ),
                            maximum_jerk_mps3=(
                                self.trajectory_planner.config.maximum_jerk_mps3
                            ),
                            control_interval_seconds=(
                                self.timing.vehicle_decision_interval
                            ),
                            stop_line_buffer_m=self.wait_controller.stop_line_buffer,
                        )
                        target_speed = _jerk_limited_approach_speed_target(
                            state,
                            min(
                                self.trajectory_planner.config.speed_limit_mps,
                                stopping_cap,
                            ),
                            control_interval_seconds=(
                                self.timing.vehicle_decision_interval
                            ),
                            maximum_acceleration_mps2=(
                                self.trajectory_planner.config.maximum_acceleration_mps2
                            ),
                            comfortable_deceleration_mps2=(
                                self.joint_config.comfortable_deceleration_mps2
                            ),
                            maximum_jerk_mps3=(
                                self.trajectory_planner.config.maximum_jerk_mps3
                            ),
                            speed_limit_mps=(
                                self.trajectory_planner.config.speed_limit_mps
                            ),
                        )
                        command = _VehicleCommand(
                            state=state,
                            control_mode=ControlMode.DREAMER_ENTER,
                            target_speed_mps=target_speed,
                            wait=False,
                            safety_allowed=True,
                            reason="learned_authority_replan_stopping_envelope",
                            minimum_ttc_seconds=None,
                            minimum_pet_seconds=minimum_pet,
                            junction_priority_override=False,
                        )
                    else:
                        self.v39_native_fallback_step_count += 1
                        self.v39_native_fallback_vehicle_ids.add(state.vehicle_id)
                        command = _VehicleCommand(
                            state=state,
                            control_mode=ControlMode.SUMO_NATIVE,
                            target_speed_mps=None,
                            wait=False,
                            safety_allowed=True,
                            reason="sumo_native_ungranted_fallback",
                            minimum_ttc_seconds=None,
                            minimum_pet_seconds=minimum_pet,
                            junction_priority_override=False,
                        )
            else:
                provisional = state.vehicle_id in self._provisional_passages
                profile = self._trajectory_profiles.get(state.vehicle_id)
                profile_previously_bound = bool(
                    profile is not None
                    and state.vehicle_id in self._provisional_profile_bound_vehicle_ids
                )
                profile_tracking_required = bool(
                    profile is not None
                    and (not provisional or profile_previously_bound)
                )
                if provisional and profile is not None and not profile_previously_bound:
                    profile_binding_reason = _provisional_profile_binding_reason(
                        state,
                        passage,
                        profile,
                        simulation_time=simulation_time,
                        tracking_horizon_seconds=(
                            self._provisional_profile_tracking_horizon_seconds
                        ),
                        control_interval_seconds=(
                            self.timing.vehicle_decision_interval
                        ),
                        speed_limit_mps=(
                            self.trajectory_planner.config.speed_limit_mps
                        ),
                        maximum_acceleration_mps2=(
                            self.trajectory_planner.config.maximum_acceleration_mps2
                        ),
                        comfortable_deceleration_mps2=(
                            self.joint_config.comfortable_deceleration_mps2
                        ),
                        maximum_jerk_mps3=(
                            self.trajectory_planner.config.maximum_jerk_mps3
                        ),
                        stop_line_buffer_m=self.wait_controller.stop_line_buffer,
                    )
                    profile_binding_required = profile_binding_reason is not None
                else:
                    profile_binding_required = False
                profile_binding_failed = False
                profile_binding_native_handoff = False
                if profile_binding_required:
                    # Binding and ST ownership are one transaction.  Executing
                    # a rebased profile for one tick while leaving the passage
                    # provisional lets the next roadside solve invalidate a
                    # trajectory prefix that has already affected the vehicle.
                    # _promote_to_transaction_lock performs the live-state
                    # rebase first and mutates ownership only after it succeeds.
                    promoted = self._promote_to_transaction_lock(
                        state.vehicle_id,
                        passage,
                        simulation_time=simulation_time,
                    )
                    if promoted:
                        profile = self._trajectory_profiles[state.vehicle_id]
                        provisional = False
                        profile_tracking_required = True
                    else:
                        # An exact profile may become unreachable after SUMO
                        # has applied a native acceleration update.  Keep the
                        # reversible passage and fall back to its bounded
                        # stopping envelope for this tick; the next roadside
                        # solve can replace the stale profile atomically.  Do
                        # not turn a profile-construction failure into a hard
                        # STOP or revoke the whole ICV cohort.
                        profile_binding_failed = False
                        profile = None
                        profile_tracking_required = False
                        self._trajectory_profiles.pop(state.vehicle_id, None)
                        self._provisional_profile_bound_vehicle_ids.discard(
                            state.vehicle_id
                        )
                live_ttc = self._live_conflict_time_gap(
                    state,
                    passage,
                    simulation_time,
                )
                if live_ttc is not None:
                    minimum_ttc = (
                        live_ttc if minimum_ttc is None else min(minimum_ttc, live_ttc)
                    )
                shield_reason = self._shield_rejection_reason(
                    state,
                    passage,
                    simulation_time=simulation_time,
                    live_ttc=live_ttc,
                )
                native_gap_tick_arbitration = (
                    self._native_gap_tick_arbitration_allowed(
                        state,
                        passage,
                        simulation_time=simulation_time,
                        live_ttc=live_ttc,
                    )
                )
                native_gap_exact_link_ttc_override = bool(
                    native_gap_tick_arbitration
                    and shield_reason == "shield_live_ttc_floor"
                    and _v39_exact_link_open_ttc_override_allowed(
                        configured=(
                            self._native_gap_exact_link_ttc_override_enabled
                        ),
                        exact_link_observed=(
                            state.vehicle_id
                            in self._latest_native_hdv_priority.observed_icv_link_ids
                        ),
                        exact_link_open=(
                            state.vehicle_id
                            in self._latest_native_hdv_priority.explicitly_open_icv_ids
                        ),
                    )
                )
                stopline_release_candidate = bool(
                    max(0.0, float(state.speed)) <= 0.1 + 1.0e-9
                    and max(0.0, float(state.distance_to_stop_line or 0.0))
                    <= 1.0 + 1.0e-9
                    and live_ttc is None
                    and not self._live_conflict_ids_by_vehicle.get(
                        state.vehicle_id, ()
                    )
                    and not any(
                        icv_id == state.vehicle_id
                        for _hdv_id, icv_id in (
                            self._latest_native_hdv_priority.icv_yield_pairs
                        )
                    )
                )
                if stopline_release_candidate and profile is not None:
                    # A profile whose control start is still in the future can
                    # otherwise leave a stopped ICV at the line while EFSS is
                    # recomputed every tick.  No live conflict remains, so
                    # restart from the physical passage trajectory instead of
                    # waiting for an obsolete profile prefix.
                    self._trajectory_profiles.pop(state.vehicle_id, None)
                    profile = None
                    profile_tracking_required = False
                if profile_binding_native_handoff:
                    command = _VehicleCommand(
                        state=state,
                        control_mode=ControlMode.SUMO_NATIVE,
                        target_speed_mps=None,
                        wait=False,
                        safety_allowed=True,
                        reason="native_profile_rebase_handoff",
                        minimum_ttc_seconds=live_ttc,
                        minimum_pet_seconds=minimum_pet,
                        junction_priority_override=False,
                    )
                elif profile_binding_failed:
                    shield_count += 1
                    command = _VehicleCommand(
                        state=state,
                        control_mode=ControlMode.SUMO_WAIT,
                        target_speed_mps=None,
                        wait=True,
                        safety_allowed=False,
                        reason="provisional_profile_atomic_rebase_failed",
                        minimum_ttc_seconds=live_ttc,
                        minimum_pet_seconds=minimum_pet,
                        junction_priority_override=False,
                    )
                elif native_gap_tick_arbitration:
                    # Keep the learned reservation for the next roadside
                    # solve, but do not execute its delayed ETA as a red light
                    # against SUMO-owned traffic. Native speed mode retains
                    # car-following, foe priority, and collision avoidance;
                    # the admission gate below excludes every overlapping ICV
                    # transaction before this one-tick delegation is allowed.
                    self.v39_native_gap_tick_arbitration_step_count += 1
                    self.v39_native_gap_tick_arbitration_vehicle_ids.add(
                        state.vehicle_id
                    )
                    if native_gap_exact_link_ttc_override:
                        self.v39_native_gap_exact_link_ttc_override_step_count += 1
                        self.v39_native_gap_exact_link_ttc_override_vehicle_ids.add(
                            state.vehicle_id
                        )
                    request = self.request_manager.get(state.vehicle_id)
                    if request is None:
                        raise RuntimeError(
                            "v39 native-gap arbitration lost its admitted request."
                        )
                    previous_emergency_transition_time = (
                        self._v39_native_gap_emergency_transition_time_by_vehicle.get(
                            state.vehicle_id
                        )
                    )
                    emergency_transition = (
                        _v39_native_gap_emergency_transition_detected(
                            state,
                            previous_control_mode=self.previous_control_modes.get(
                                state.vehicle_id
                            ),
                            emergency_deceleration_magnitude_mps2=(
                                self._native_gap_emergency_handoff_deceleration_mps2
                            ),
                            minimum_transition_speed_mps=(
                                self._native_gap_emergency_handoff_minimum_speed_mps
                            ),
                        )
                    )
                    repeated_emergency_chatter = (
                        _v39_native_gap_emergency_chatter_handoff_required(
                            state,
                            simulation_time=simulation_time,
                            previous_control_mode=self.previous_control_modes.get(
                                state.vehicle_id
                            ),
                            previous_emergency_transition_time=(
                                previous_emergency_transition_time
                            ),
                            emergency_deceleration_magnitude_mps2=(
                                self._native_gap_emergency_handoff_deceleration_mps2
                            ),
                            minimum_transition_speed_mps=(
                                self._native_gap_emergency_handoff_minimum_speed_mps
                            ),
                            repetition_window_seconds=(
                                self._native_gap_emergency_handoff_repetition_window_seconds
                            ),
                        )
                    )
                    learned_chatter_continuity = bool(
                        repeated_emergency_chatter
                        and _v39_native_gap_emergency_learned_continuity_required(
                            request,
                            passage,
                            simulation_time=simulation_time,
                            control_interval=float(
                                self.timing.vehicle_decision_interval
                            ),
                            maximum_slot_lead_seconds=(
                                self._native_gap_emergency_learned_continuity_maximum_slot_lead_seconds
                            ),
                            maximum_natural_delay_seconds=(
                                self._native_gap_emergency_learned_continuity_maximum_natural_delay_seconds
                            ),
                        )
                    )
                    emergency_chatter_handoff = bool(
                        repeated_emergency_chatter
                        and not learned_chatter_continuity
                    )
                    if emergency_transition:
                        self._v39_native_gap_emergency_transition_time_by_vehicle[
                            state.vehicle_id
                        ] = float(simulation_time)
                    if learned_chatter_continuity:
                        # The current tick has already entered SUMO's safe
                        # arbitration path. Arm continuous learned execution
                        # from the next tick; the ordinary live TTC, PET,
                        # hard-window and priority gates still run every tick.
                        self._v39_monotonic_native_gap_emergency_learned_continuity_vehicle_ids.add(
                            state.vehicle_id
                        )
                        self.v39_native_gap_emergency_learned_continuity_count += 1
                        self.v39_native_gap_emergency_learned_continuity_vehicle_ids.add(
                            state.vehicle_id
                        )
                    elif emergency_chatter_handoff:
                        # Native-gap admission has already proved that this
                        # natural passage overlaps no learned ICV transaction.
                        # Publish the vehicle as a hard SUMO occupancy from the
                        # next graph tick and forbid another learned/native
                        # ownership oscillation on the same approach.
                        self._v39_monotonic_native_gap_emergency_handoff_vehicle_ids.add(
                            state.vehicle_id
                        )
                        self._activate_native_no_regret_handoff(state.vehicle_id)
                        self.v39_native_gap_emergency_handoff_count += 1
                        self.v39_native_gap_emergency_handoff_vehicle_ids.add(
                            state.vehicle_id
                        )
                    command = _VehicleCommand(
                        state=state,
                        control_mode=ControlMode.SUMO_NATIVE,
                        target_speed_mps=None,
                        wait=False,
                        safety_allowed=True,
                        reason=(
                            "roadside_native_gap_emergency_chatter_handoff"
                            if emergency_chatter_handoff
                            else (
                                "roadside_native_gap_emergency_chatter_learned_continuity_arm"
                                if learned_chatter_continuity
                                else "roadside_native_gap_tick_arbitration"
                            )
                        ),
                        minimum_ttc_seconds=live_ttc,
                        minimum_pet_seconds=minimum_pet,
                        junction_priority_override=False,
                    )
                elif shield_reason is not None:
                    shield_count += 1
                    command = _VehicleCommand(
                        state=state,
                        control_mode=ControlMode.SUMO_WAIT,
                        target_speed_mps=None,
                        wait=True,
                        safety_allowed=False,
                        reason=shield_reason,
                        minimum_ttc_seconds=live_ttc,
                        minimum_pet_seconds=minimum_pet,
                        junction_priority_override=False,
                    )
                elif self._explicit_open_native_capture_allowed(
                    state,
                    passage,
                    simulation_time=simulation_time,
                ):
                    self._activate_native_no_regret_handoff(
                        state.vehicle_id,
                        replan_conflicting_icvs=True,
                    )
                    self._explicit_open_native_capture_vehicle_ids.add(state.vehicle_id)
                    self._explicit_open_native_capture_since.pop(state.vehicle_id, None)
                    self.v39_explicit_open_native_capture_count += 1
                    self.v39_explicit_open_native_capture_vehicle_ids.add(
                        state.vehicle_id
                    )
                    command = _VehicleCommand(
                        state=state,
                        control_mode=ControlMode.SUMO_NATIVE,
                        target_speed_mps=None,
                        wait=False,
                        safety_allowed=True,
                        reason="explicit_open_atomic_native_capture",
                        minimum_ttc_seconds=live_ttc,
                        minimum_pet_seconds=minimum_pet,
                        junction_priority_override=False,
                    )
                elif self._forecast_delay_native_capture_allowed(
                    state,
                    passage,
                    minimum_pet_seconds=minimum_pet,
                ):
                    self._activate_native_no_regret_handoff(
                        state.vehicle_id,
                        replan_conflicting_icvs=True,
                    )
                    self._explicit_open_native_capture_vehicle_ids.add(state.vehicle_id)
                    self._explicit_open_native_capture_since.pop(state.vehicle_id, None)
                    self.v39_forecast_delay_native_capture_count += 1
                    self.v39_forecast_delay_native_capture_vehicle_ids.add(
                        state.vehicle_id
                    )
                    command = _VehicleCommand(
                        state=state,
                        control_mode=ControlMode.SUMO_NATIVE,
                        target_speed_mps=None,
                        wait=False,
                        safety_allowed=True,
                        reason="forecast_delay_atomic_native_capture",
                        minimum_ttc_seconds=live_ttc,
                        minimum_pet_seconds=minimum_pet,
                        junction_priority_override=False,
                    )
                elif not stopline_release_candidate and self._future_slot_stop_staging_enabled and (
                    _future_slot_stop_staging_required(
                        state,
                        passage,
                        simulation_time=simulation_time,
                        control_interval=self.timing.vehicle_decision_interval,
                        comfortable_deceleration_mps2=(
                            self.joint_config.comfortable_deceleration_mps2
                        ),
                        stop_line_buffer_m=self.wait_controller.stop_line_buffer,
                    )
                ):
                    self.v39_future_slot_stop_staging_step_count += 1
                    self.v39_future_slot_stop_staging_vehicle_ids.add(state.vehicle_id)
                    command = _VehicleCommand(
                        state=state,
                        control_mode=ControlMode.SUMO_WAIT,
                        target_speed_mps=None,
                        wait=True,
                        safety_allowed=True,
                        reason="future_slot_kinematic_staging",
                        minimum_ttc_seconds=live_ttc,
                        minimum_pet_seconds=minimum_pet,
                        junction_priority_override=False,
                    )
                elif not stopline_release_candidate and _planned_slot_wait_required(
                    state,
                    passage,
                    simulation_time=simulation_time,
                    control_interval=self.timing.vehicle_decision_interval,
                    stop_line_buffer_m=self.wait_controller.stop_line_buffer,
                    comfortable_deceleration_mps2=(
                        self.joint_config.comfortable_deceleration_mps2
                    ),
                    profile_control_start_time=(
                        profile.control_start_time_seconds
                        if profile_tracking_required and profile is not None
                        else None
                    ),
                ):
                    if self._native_advisory_slot_handoff_allowed(
                        state,
                        passage,
                        simulation_time=simulation_time,
                        live_ttc=live_ttc,
                    ):
                        # Transfer ownership as one operation.  The passage is
                        # removed and the native ICV remains a hard occupancy
                        # in the next graph snapshot, so another ICV cannot be
                        # scheduled through it while SUMO arbitrates this gap.
                        self._activate_native_no_regret_handoff(state.vehicle_id)
                        self.v39_native_advisory_handoff_count += 1
                        self.v39_native_advisory_handoff_vehicle_ids.add(
                            state.vehicle_id
                        )
                        command = _VehicleCommand(
                            state=state,
                            control_mode=ControlMode.SUMO_NATIVE,
                            target_speed_mps=None,
                            wait=False,
                            safety_allowed=True,
                            reason="native_advisory_slot_handoff",
                            minimum_ttc_seconds=live_ttc,
                            minimum_pet_seconds=minimum_pet,
                            junction_priority_override=False,
                        )
                    else:
                        self.v39_planned_slot_wait_step_count += 1
                        self.v39_planned_slot_wait_vehicle_ids.add(state.vehicle_id)
                        command = _VehicleCommand(
                            state=state,
                            control_mode=ControlMode.SUMO_WAIT,
                            target_speed_mps=None,
                            wait=True,
                            safety_allowed=True,
                            reason="actor_slot_pending",
                            minimum_ttc_seconds=live_ttc,
                            minimum_pet_seconds=minimum_pet,
                            junction_priority_override=False,
                        )
                else:
                    if provisional:
                        stoppable_target = min(
                            _provisional_approach_speed_target(
                                state,
                                speed_limit_mps=(
                                    self.trajectory_planner.config.speed_limit_mps
                                ),
                                maximum_acceleration_mps2=(
                                    self.trajectory_planner.config.maximum_acceleration_mps2
                                ),
                                comfortable_deceleration_mps2=(
                                    self.joint_config.comfortable_deceleration_mps2
                                ),
                                control_interval_seconds=(
                                    self.timing.vehicle_decision_interval
                                ),
                                stop_line_buffer_m=self.wait_controller.stop_line_buffer,
                            ),
                            _jerk_aware_stopping_speed_cap(
                                state,
                                comfortable_deceleration_mps2=(
                                    self.joint_config.comfortable_deceleration_mps2
                                ),
                                maximum_jerk_mps3=(
                                    self.trajectory_planner.config.maximum_jerk_mps3
                                ),
                                control_interval_seconds=(
                                    self.timing.vehicle_decision_interval
                                ),
                                stop_line_buffer_m=self.wait_controller.stop_line_buffer,
                            ),
                        )
                        planned_speed = None
                        if profile is not None:
                            if profile_tracking_required:
                                planned_speed = profile.speed_at(
                                    simulation_time
                                    + self.timing.vehicle_decision_interval
                                )
                            else:
                                # The slot may be revoked by a newly observed
                                # HDV.  Do not spend the full approach horizon
                                # crawling to an ETA that is not yet stable.
                                self.v39_provisional_profile_deferred_step_count += 1
                                self.v39_provisional_profile_deferred_vehicle_ids.add(
                                    state.vehicle_id
                                )
                        desired_target = (
                            planned_speed
                            if planned_speed is not None
                            else self.trajectory_planner.config.speed_limit_mps
                        )
                        target_speed = _future_slot_stopping_target(
                            state,
                            passage,
                            simulation_time=simulation_time,
                            control_interval=(self.timing.vehicle_decision_interval),
                            speed_limit_mps=(
                                self.trajectory_planner.config.speed_limit_mps
                            ),
                            maximum_acceleration_mps2=(
                                self.trajectory_planner.config.maximum_acceleration_mps2
                            ),
                            comfortable_deceleration_mps2=(
                                self.joint_config.comfortable_deceleration_mps2
                            ),
                            stop_line_buffer_m=self.wait_controller.stop_line_buffer,
                            desired_target_speed_mps=desired_target,
                            exact_profile_tracking=bool(
                                profile is not None and planned_speed is not None
                            ),
                        )
                        unconstrained_target = min(
                            self.trajectory_planner.config.speed_limit_mps,
                            max(0.0, float(state.speed))
                            + self.trajectory_planner.config.maximum_acceleration_mps2
                            * self.timing.vehicle_decision_interval,
                        )
                        if stoppable_target + 1.0e-9 < unconstrained_target:
                            self.v39_provisional_stopping_envelope_step_count += 1
                            self.v39_provisional_stopping_envelope_vehicle_ids.add(
                                state.vehicle_id
                            )
                        self.v39_provisional_free_flow_approach_step_count += 1
                        self.v39_provisional_free_flow_approach_vehicle_ids.add(
                            state.vehicle_id
                        )
                        if profile is not None and planned_speed is not None:
                            execution_mode = "stoppable_s_curve_approach"
                            self.v39_s_curve_tracking_step_count += 1
                            self.v39_s_curve_tracking_vehicle_ids.add(state.vehicle_id)
                        else:
                            execution_mode = "stoppable_free_flow_approach"
                    else:
                        if profile is not None:
                            target_speed = profile.speed_at(
                                simulation_time + self.timing.vehicle_decision_interval
                            )
                            execution_mode = "jerk_limited_s_curve_tracking"
                            self.v39_s_curve_tracking_step_count += 1
                            self.v39_s_curve_tracking_vehicle_ids.add(state.vehicle_id)
                        else:
                            trajectory = self.trajectory_planner.command(
                                distance_to_entry_m=max(
                                    0.0, float(state.distance_to_stop_line or 0.0)
                                ),
                                current_speed_mps=state.speed,
                                current_acceleration_mps2=state.acceleration,
                                remaining_time_seconds=max(
                                    self.timing.vehicle_decision_interval,
                                    passage.entry_time - simulation_time,
                                ),
                                target_entry_speed_mps=(passage.target_entry_speed_mps),
                            )
                            target_speed = float(trajectory.target_speed_mps)
                            execution_mode = trajectory.execution_mode
                        target_speed = _future_slot_stopping_target(
                            state,
                            passage,
                            simulation_time=simulation_time,
                            control_interval=(self.timing.vehicle_decision_interval),
                            speed_limit_mps=(
                                self.trajectory_planner.config.speed_limit_mps
                            ),
                            maximum_acceleration_mps2=(
                                self.trajectory_planner.config.maximum_acceleration_mps2
                            ),
                            comfortable_deceleration_mps2=(
                                self.joint_config.comfortable_deceleration_mps2
                            ),
                            stop_line_buffer_m=self.wait_controller.stop_line_buffer,
                            desired_target_speed_mps=target_speed,
                            exact_profile_tracking=(profile is not None),
                        )
                    priority_override_rejections: list[str] = []
                    hard_window_conflicting_vehicle_ids = frozenset(
                        window.vehicle_id
                        for window in self._latest_fixed_windows
                        if _passage_has_hard_window_conflict(
                            passage,
                            (window,),
                            reservation_manager=self.reservation_manager,
                        )
                    )
                    unresolved_internal_vehicle_ids = (
                        _unresolved_internal_conflicting_vehicle_ids(
                            passage,
                            self._latest_fixed_windows,
                            state_by_vehicle=self.state_by_vehicle,
                            reservation_manager=self.reservation_manager,
                            guard_icv_internal_geometry=(
                                self._v39_internal_icv_geometry_guard_enabled
                            ),
                        )
                    )
                    hard_window_conflicting_vehicle_ids |= (
                        unresolved_internal_vehicle_ids
                    )
                    profile_dependency_ids = set(
                        passage.conflict_profile_predecessor_ids
                    ) | set(passage.conflict_profile_successor_ids)
                    atomically_resolved_approaching_hdv_ids = (
                        frozenset(
                            vehicle_id
                            for vehicle_id in profile_dependency_ids
                            if vehicle_id in self.state_by_vehicle
                            and self.state_by_vehicle[vehicle_id].vehicle_type == "HDV"
                            and not self.state_by_vehicle[
                                vehicle_id
                            ].inside_target_junction
                        )
                        | frozenset(
                            hdv_id
                            for hdv_id, icv_id in self._latest_verified_native_gap_pairs
                            if icv_id == state.vehicle_id
                        )
                        | frozenset(
                            hdv_id
                            for hdv_id, icv_id in self._latest_native_temporal_gap_pairs
                            if icv_id == state.vehicle_id
                        )
                        | frozenset(
                            hdv_id
                            for hdv_id, icv_id in self._latest_explicit_open_soft_gap_pairs
                            if icv_id == state.vehicle_id
                        )
                        | frozenset(
                            hdv_id
                            for hdv_id, icv_id in self._latest_v39_yield_response_committed_pairs
                            if icv_id == state.vehicle_id
                        )
                        | _atomically_resolved_hdv_st_window_ids(
                            passage,
                            self._latest_fixed_windows,
                            state_by_vehicle=self.state_by_vehicle,
                            reservation_manager=self.reservation_manager,
                        )
                    )
                    imminent_native_precedence_hdv_ids = frozenset(
                        hdv_id
                        for hdv_id, icv_id in (
                            self._latest_native_hdv_priority.icv_yield_pairs
                        )
                        if icv_id == state.vehicle_id
                        and (hdv_state := self.state_by_vehicle.get(hdv_id))
                        is not None
                        and hdv_state.vehicle_type == "HDV"
                        and not hdv_state.inside_target_junction
                        and hdv_state.distance_to_stop_line is not None
                        and float(hdv_state.speed) > 0.1 + 1.0e-9
                        and max(0.0, float(hdv_state.distance_to_stop_line))
                        / max(0.1, float(hdv_state.speed))
                        <= self._priority_override_unverified_hdv_arrival_horizon_seconds
                        + 1.0e-9
                    )
                    priority_override = _reserved_slot_priority_override_allowed(
                        vehicle_id=state.vehicle_id,
                        passage=passage,
                        simulation_time=simulation_time,
                        control_interval=self.timing.vehicle_decision_interval,
                        transaction_locked_vehicle_ids=set(
                            self._transaction_locked_passages
                        )
                        | set(self._committed_passages),
                        native_priority=self._latest_native_hdv_priority,
                        hard_window_conflict=bool(hard_window_conflicting_vehicle_ids),
                        hard_window_conflicting_vehicle_ids=(
                            hard_window_conflicting_vehicle_ids
                        ),
                        atomically_resolved_hdv_ids=(
                            atomically_resolved_approaching_hdv_ids
                        ),
                        explicit_open_transaction_hdv_ids=frozenset(
                            hdv_id
                            for hdv_id, icv_id in (
                                self._latest_verified_native_gap_pairs
                                | self._latest_explicit_open_soft_gap_pairs
                                | self._latest_v39_yield_response_committed_pairs
                            )
                            if icv_id == state.vehicle_id
                        ),
                        imminent_native_precedence_hdv_ids=(
                            imminent_native_precedence_hdv_ids
                        ),
                        distance_to_stop_line_m=max(
                            0.0, float(state.distance_to_stop_line or 0.0)
                        ),
                        current_speed_mps=max(0.0, float(state.speed)),
                        maximum_acceleration_mps2=(
                            self.trajectory_planner.config.maximum_acceleration_mps2
                        ),
                        rejection_audit=priority_override_rejections,
                    )
                    priority_override = bool(
                        self._junction_priority_override_enabled and priority_override
                    )
                    if (
                        priority_override_rejections
                        and priority_override_rejections[-1]
                        == "imminent_unverified_native_precedence"
                    ):
                        self.v39_imminent_unverified_hdv_priority_rejection_step_count += 1
                        self.v39_imminent_unverified_hdv_priority_rejection_pairs.update(
                            (hdv_id, state.vehicle_id)
                            for hdv_id in imminent_native_precedence_hdv_ids
                        )
                    no_stop_progress_execution = bool(
                        self._no_stop_progress_execution_enabled
                        and priority_override
                        and not _passage_slot_is_open(
                            passage,
                            simulation_time=simulation_time,
                            control_interval=self.timing.vehicle_decision_interval,
                        )
                        and not passage.conflict_profile_predecessor_ids
                        and not passage.conflict_profile_successor_ids
                    )
                    if no_stop_progress_execution:
                        # Before the vehicle can reach the line, a future ETA
                        # is an advisory scheduling target rather than a reason
                        # to shed kinetic progress.  The priority gate above
                        # proves that this tick cannot cross the stop line and
                        # that no unresolved hard window exists.  Advance at
                        # the acceleration/route-speed envelope, then recheck
                        # the exact SUMO link and live Shield next tick.
                        entry_speed_cap = self._latest_vehicle_entry_speed_caps.get(
                            state.vehicle_id,
                            self._latest_movement_entry_speed_caps.get(
                                state.movement_id,
                                self.trajectory_planner.config.speed_limit_mps,
                            ),
                        )
                        progress_target = min(
                            self.trajectory_planner.config.speed_limit_mps,
                            float(entry_speed_cap),
                            max(0.0, float(state.speed))
                            + self.trajectory_planner.config.maximum_acceleration_mps2
                            * self.timing.vehicle_decision_interval,
                        )
                        target_speed = max(target_speed, progress_target)
                        self.v39_no_stop_progress_execution_step_count += 1
                        self.v39_no_stop_progress_execution_vehicle_ids.add(
                            state.vehicle_id
                        )
                    slot_stopline_hold = bool(
                        not _passage_slot_is_open(
                            passage,
                            simulation_time=simulation_time,
                            control_interval=self.timing.vehicle_decision_interval,
                        )
                        and _approach_is_physically_irreversible(
                            state,
                            braking_deceleration_mps2=(
                                self.joint_config.comfortable_deceleration_mps2
                            ),
                        )
                        and bool(
                            hard_window_conflicting_vehicle_ids
                            or any(
                                icv_id == state.vehicle_id
                                for _hdv_id, icv_id in (
                                    self._latest_native_hdv_priority.icv_yield_pairs
                                )
                            )
                        )
                    )
                    if priority_override_rejections:
                        self.v39_priority_override_rejection_samples.append(
                            {
                                "simulation_time": float(simulation_time),
                                "vehicle_id": state.vehicle_id,
                                "reason": priority_override_rejections[-1],
                                "slot_open": _passage_slot_is_open(
                                    passage,
                                    simulation_time=simulation_time,
                                    control_interval=(
                                        self.timing.vehicle_decision_interval
                                    ),
                                ),
                                "native_link_open": bool(
                                    state.vehicle_id
                                    in self._latest_native_hdv_priority.explicitly_open_icv_ids
                                ),
                                "native_link_clear": bool(
                                    state.vehicle_id
                                    in self._latest_native_hdv_priority.explicitly_clear_icv_ids
                                ),
                                "hard_conflict_ids": sorted(
                                    hard_window_conflicting_vehicle_ids
                                ),
                                "atomically_resolved_hdv_ids": sorted(
                                    atomically_resolved_approaching_hdv_ids
                                ),
                                "explicit_open_transaction_hdv_ids": sorted(
                                    hdv_id
                                    for hdv_id, icv_id in (
                                        self._latest_verified_native_gap_pairs
                                        | self._latest_explicit_open_soft_gap_pairs
                                        | self._latest_v39_yield_response_committed_pairs
                                    )
                                    if icv_id == state.vehicle_id
                                ),
                                "imminent_native_precedence_hdv_ids": sorted(
                                    imminent_native_precedence_hdv_ids
                                ),
                                "profile_dependency_ids": sorted(
                                    profile_dependency_ids
                                ),
                            }
                        )
                        if len(self.v39_priority_override_rejection_samples) > 128:
                            self.v39_priority_override_rejection_samples.pop(0)
                        self.v39_priority_override_latest_rejection_by_vehicle[
                            state.vehicle_id
                        ] = self.v39_priority_override_rejection_samples[-1]
                    self.v39_junction_priority_override_step_count += int(
                        priority_override
                    )
                    self.v39_non_crossing_approach_override_step_count += int(
                        priority_override
                        and not _passage_slot_is_open(
                            passage,
                            simulation_time=simulation_time,
                            control_interval=(self.timing.vehicle_decision_interval),
                        )
                    )
                    if priority_override:
                        self.v39_junction_priority_override_vehicle_ids.add(
                            state.vehicle_id
                        )
                    priority_audit_suffix = (
                        ""
                        if priority_override or not priority_override_rejections
                        else f":priority_{priority_override_rejections[-1]}"
                    )
                    if slot_stopline_hold:
                        # Preserve the atomic ST contract at the final
                        # discrete step.  Without this hold, a smooth target
                        # speed could carry an ICV across the line several
                        # seconds before its reserved entry window, while a
                        # native HDV still has statutory priority.
                        self.v39_planned_slot_wait_step_count += 1
                        self.v39_planned_slot_wait_vehicle_ids.add(state.vehicle_id)
                        command = _VehicleCommand(
                            state=state,
                            control_mode=ControlMode.SUMO_WAIT,
                            target_speed_mps=None,
                            wait=True,
                            safety_allowed=True,
                            reason="reserved_slot_stopline_hold",
                            minimum_ttc_seconds=live_ttc,
                            minimum_pet_seconds=minimum_pet,
                            junction_priority_override=False,
                        )
                    else:
                        command = _VehicleCommand(
                            state=state,
                            control_mode=ControlMode.DREAMER_ENTER,
                            target_speed_mps=target_speed,
                            wait=False,
                            safety_allowed=True,
                            reason=(
                                f"actor_{'provisional_' if provisional else ''}slot_"
                                f"{execution_mode}{priority_audit_suffix}"
                            ),
                            minimum_ttc_seconds=live_ttc,
                            minimum_pet_seconds=minimum_pet,
                            junction_priority_override=priority_override,
                        )
            self._commands.append(command)
            self._append_control_row(simulation_time, command, passage)
            self.v39_command_counts[command.control_mode.value] += 1
        self.v39_shield_intervention_count += shield_count
        self.v39_illegal_action_count += illegal_count
        self.v39_policy_failure_count += int(shield_count > 0 or illegal_count > 0)
        if self._last_recorded_decision_time != simulation_time:
            committed_ids = tuple(
                passage.vehicle_id
                for passage in (
                    self._latest_commit.passages if self._latest_commit else ()
                )
            )
            executed = self.codec.executed_vector(
                self._latest_decoded,
                committed_vehicle_ids=committed_ids,
                slot_vehicle_ids=self._latest_slot_ids,
            )
            self.replay_recorder.append_decision(
                encoding=self._latest_encoding,
                raw_action=self._latest_decoded.raw_action,
                model_action=self._latest_decoded.model_action,
                executed_action=executed,
                active_slot_mask=self._latest_decoded.active_slot_mask,
                selected_slot_mask=self._latest_decoded.selected_slot_mask,
                simulation_time=simulation_time,
                vehicle_states=tuple(self.state_by_vehicle.values()),
                service_age_by_vehicle=self._latest_service_age,
                passed_vehicle_ids=tuple(self._passed_vehicle_ids),
                cumulative_collision_count=self.hard_counters["collision_count"],
                events=V39DecisionEvents(
                    st_graph_rejection_count=(
                        len(self._latest_commit.rejections)
                        + self._latest_transaction_lock_rollback_count
                        + self._latest_provisional_rollback_count
                        if self._latest_commit is not None
                        else (
                            self._latest_transaction_lock_rollback_count
                            + self._latest_provisional_rollback_count
                        )
                    ),
                    shield_intervention_count=shield_count,
                    illegal_action_count=illegal_count,
                    minimum_ttc_seconds=minimum_ttc,
                    minimum_pet_seconds=minimum_pet,
                    maximum_drac_mps2=0.0,
                ),
            )
            self._last_recorded_decision_time = float(simulation_time)

    def _release_v39_wait_constraints(self, libsumo: Any, vehicle_id: str) -> None:
        """Release both v39 and legacy gate ownership before controlled entry.

        ``RuleController`` can leave its default ``icv_gate`` constraint in
        the shared kinematic wait controller while v39 owns the vehicle.  A
        v39-only release then changes the logged mode to ENTER but leaves the
        SUMO actuator stopped.  Releasing both owners is safe here because
        this helper is called only after the v39 live shield has accepted the
        entry/internal-clearance command; unsafe fallback paths retain both
        constraints.
        """

        self.wait_controller.release(libsumo, vehicle_id, owner="v39_actor_wait")
        self.wait_controller.release(libsumo, vehicle_id, owner="icv_gate")

    def execute(self, libsumo: Any, simulation_time: float) -> None:
        del simulation_time
        # SUMO may change an approaching ICV's lane while the ST reservation
        # is already bound to a concrete incoming connection.  Freeze
        # voluntary lane changes inside the roadside control zone (mode 512
        # retains collision avoidance) and restore the native mode after the
        # vehicle leaves the junction.  This keeps the planned conflict-point
        # geometry and the executed route identical.
        adaptive_native_lane_choice_ids = (
            _v39_stalled_parallel_lane_native_choice_ids(
                self.state_by_vehicle,
                self.movement_map,
                rollback_count_by_vehicle=self._rollback_count_by_vehicle,
                minimum_waiting_time_seconds=(
                    self._v39_stalled_parallel_lane_minimum_wait_seconds
                ),
                minimum_rollback_count=(
                    self._v39_stalled_parallel_lane_minimum_rollback_count
                ),
                maximum_speed_mps=(
                    self._v39_stalled_parallel_lane_maximum_speed_mps
                ),
                maximum_stopline_distance_m=(
                    self._v39_stalled_parallel_lane_maximum_distance_m
                ),
                maximum_follower_distance_m=(
                    self._v39_stalled_parallel_lane_follower_distance_m
                ),
                minimum_follower_speed_mps=(
                    self._v39_stalled_parallel_lane_minimum_follower_speed_mps
                ),
            )
            if self._v39_stalled_parallel_lane_native_choice_enabled
            else frozenset()
        )
        self.v39_stalled_parallel_lane_native_choice_step_count += len(
            adaptive_native_lane_choice_ids
        )
        self.v39_stalled_parallel_lane_native_choice_vehicle_ids.update(
            adaptive_native_lane_choice_ids
        )
        active_lane_control_ids = {
            command.state.vehicle_id
            for command in self._commands
            if command.state.vehicle_type == "ICV"
            # ``native_no_regret`` is an ownership transfer.  Keeping the
            # v39 lane-change lock active after the transfer changes SUMO's
            # junction arbitration even though the command is labelled
            # SUMO_NATIVE.  Native handoff vehicles must remain completely
            # under SUMO until they leave the control zone.
            and not (
                command.control_mode is ControlMode.SUMO_NATIVE
                and command.state.vehicle_id in self._native_no_regret_vehicle_ids
            )
            and (
                command.state.inside_target_junction
                or _inside_control_zone(
                    command.state, self.movement_map, self.rule_config
                )
            )
            and not _is_outgoing_or_past_target(command.state, self.movement_map)
            and _v39_current_lane_is_movement_entry_lane(
                self.movement_map,
                movement_id=command.state.movement_id,
                lane_id=command.state.lane_id,
            )
        }
        for vehicle_id in tuple(self._icv_lane_change_mode_applied_vehicle_ids):
            if vehicle_id in active_lane_control_ids:
                continue
            try:
                libsumo.vehicle.setLaneChangeMode(
                    vehicle_id, self._v39_icv_lane_change_restore_mode
                )
                self.v39_icv_lane_change_mode_restore_count += 1
            except Exception:
                pass
            self._icv_lane_change_mode_applied_vehicle_ids.discard(vehicle_id)
            self._icv_lane_change_mode_by_vehicle.pop(vehicle_id, None)
        for vehicle_id in tuple(self.junction_priority_override_vehicle_ids):
            state = self.state_by_vehicle.get(vehicle_id)
            if state is None or _is_outgoing_or_past_target(state, self.movement_map):
                self._set_icv_junction_priority_override(
                    libsumo, vehicle_id, enabled=False
                )
                self._v39_native_no_regret_priority_vehicle_ids.discard(vehicle_id)
        for command in self._commands:
            state = command.state
            native_handoff_owned = bool(
                state.vehicle_type == "ICV"
                and command.control_mode is ControlMode.SUMO_NATIVE
                and state.vehicle_id in self._native_no_regret_vehicle_ids
            )
            if native_handoff_owned:
                # Restore any actuator state left by the previous learned
                # command before returning to SUMO.  Do not apply a lane lock,
                # speed target, or priority override on subsequent ticks.
                if state.vehicle_id in self.junction_priority_override_vehicle_ids:
                    self._set_icv_junction_priority_override(
                        libsumo, state.vehicle_id, enabled=False
                    )
                self._release_v39_wait_constraints(libsumo, state.vehicle_id)
                if not self._sumo_safety_authority_enabled(libsumo, state.vehicle_id):
                    self._set_icv_junction_priority_override(
                        libsumo, state.vehicle_id, enabled=False
                    )
                try:
                    libsumo.vehicle.setSpeed(state.vehicle_id, -1.0)
                except Exception:
                    pass
                continue
            if (
                state.vehicle_type == "ICV"
                and state.vehicle_id in active_lane_control_ids
            ):
                desired_lane_change_mode = (
                    self._v39_icv_lane_change_restore_mode
                    if state.vehicle_id in adaptive_native_lane_choice_ids
                    else self._v39_icv_lane_change_mode
                )
                if self._icv_lane_change_mode_by_vehicle.get(
                    state.vehicle_id
                ) != desired_lane_change_mode:
                    try:
                        libsumo.vehicle.setLaneChangeMode(
                            state.vehicle_id, desired_lane_change_mode
                        )
                        self.v39_icv_lane_change_mode_application_count += 1
                        self._icv_lane_change_mode_applied_vehicle_ids.add(
                            state.vehicle_id
                        )
                        self._icv_lane_change_mode_by_vehicle[
                            state.vehicle_id
                        ] = desired_lane_change_mode
                    except Exception:
                        pass
            self._set_icv_junction_priority_override(
                libsumo,
                state.vehicle_id,
                enabled=command.junction_priority_override,
            )
            if not self._sumo_safety_authority_enabled(
                libsumo,
                state.vehicle_id,
                allow_junction_priority_override=(command.junction_priority_override),
            ):
                self._apply_unsafe_speed_mode_fallback(libsumo, state)
                continue
            if state.inside_target_junction:
                self._release_v39_wait_constraints(libsumo, state.vehicle_id)
                if command.control_mode is ControlMode.SUMO_NATIVE:
                    # An unexpected live internal occupancy invalidates the
                    # stale longitudinal profile, so SUMO resumes safe-speed
                    # control. A right-of-way transaction already committed at
                    # the stop line remains monotonic through the connector via
                    # ``command.junction_priority_override``.
                    try:
                        libsumo.vehicle.setSpeed(state.vehicle_id, -1.0)
                    except Exception:
                        pass
                    continue
                passage = self._accepted_passages.get(state.vehicle_id)
                profile_cap_active = self._internal_conflict_profile_cap_active(
                    passage,
                    vehicle_id=state.vehicle_id,
                )
                if profile_cap_active and _apply_internal_conflict_profile_speed(
                    libsumo,
                    vehicle_id=state.vehicle_id,
                    passage=passage,
                    progress_m=self._conflict_profile_progress_m.get(
                        state.vehicle_id, 0.0
                    ),
                    control_interval_seconds=self.timing.vehicle_decision_interval,
                ):
                    self.v39_internal_conflict_profile_execution_step_count += 1
                    self.v39_internal_conflict_profile_execution_vehicle_ids.add(
                        state.vehicle_id
                    )
                    continue
                if command.target_speed_mps is not None:
                    try:
                        libsumo.vehicle.slowDown(
                            state.vehicle_id,
                            max(0.0, float(command.target_speed_mps)),
                            self.timing.vehicle_decision_interval,
                        )
                    except Exception:
                        pass
                    continue
                try:
                    libsumo.vehicle.setSpeed(state.vehicle_id, -1.0)
                except Exception:
                    pass
                continue
            if command.wait:
                self.wait_controller.apply_wait(
                    libsumo,
                    vehicle_id=state.vehicle_id,
                    edge_id=state.edge_id,
                    lane_id=state.lane_id,
                    distance_to_stop_line=max(
                        0.0, float(state.distance_to_stop_line or 0.0)
                    ),
                    owner="v39_actor_wait",
                )
                continue
            self._release_v39_wait_constraints(libsumo, state.vehicle_id)
            if command.control_mode is ControlMode.SUMO_NATIVE:
                try:
                    libsumo.vehicle.setSpeed(state.vehicle_id, -1.0)
                except Exception:
                    pass
                continue
            if command.target_speed_mps is not None:
                try:
                    libsumo.vehicle.slowDown(
                        state.vehicle_id,
                        max(0.0, float(command.target_speed_mps)),
                        self.timing.vehicle_decision_interval,
                    )
                except Exception:
                    pass

    def save_joint_replay(
        self,
        output_dir: Path,
        *,
        cumulative_collision_count: int,
        terminal_failure_code: str | None = None,
        post_episode_safety_events: Sequence[Mapping[str, Any]] = (),
    ) -> dict[str, Any] | None:
        if self._latest_encoding is None:
            return None
        self.replay_recorder.finalize(
            final_encoding=self._latest_encoding,
            final_states=tuple(self.state_by_vehicle.values()),
            final_simulation_time=self._last_observation_time,
            passed_vehicle_ids=tuple(self._passed_vehicle_ids),
            cumulative_collision_count=cumulative_collision_count,
            terminal_failure_code=terminal_failure_code,
            post_episode_safety_events=post_episode_safety_events,
        )
        return self.replay_recorder.save(Path(output_dir) / "v39_replay")

    def collect_metrics(self) -> dict[str, Any]:
        metrics = super().collect_metrics()
        audit = getattr(self.policy_backend, "audit", None)
        # System-2 providers are deliberately read-only, but their execution
        # must be visible in the episode evidence.  Without this audit the
        # CSVs can say ``shadow/available`` while the JSON summary gives no
        # way to distinguish an active provider from a configured-but-unused
        # one.
        vlm_audit_fn = getattr(self.vlm_guidance_provider, "audit", None)
        diffusion_audit_fn = getattr(self.diffusion_risk_provider, "audit", None)

        def _provider_audit(
            provider: Any | None, audit_fn: Any,
        ) -> dict[str, Any]:
            if provider is None:
                return {
                    "configured": False,
                    "provider": None,
                }
            if not callable(audit_fn):
                return {
                    "configured": True,
                    "provider": type(provider).__name__,
                    "audit_available": False,
                }
            try:
                value = audit_fn()
            except Exception as exc:  # pragma: no cover - defensive evidence path
                return {
                    "configured": True,
                    "provider": type(provider).__name__,
                    "audit_available": True,
                    "audit_error": f"{type(exc).__name__}: {exc}",
                }
            if not isinstance(value, Mapping):
                return {
                    "configured": True,
                    "provider": type(provider).__name__,
                    "audit_available": True,
                    "audit_error": "provider audit must return a mapping",
                }
            return {
                "configured": True,
                "provider": type(provider).__name__,
                "audit_available": True,
                **dict(value),
            }

        vlm_provider_audit = _provider_audit(
            self.vlm_guidance_provider, vlm_audit_fn
        )
        diffusion_provider_audit = _provider_audit(
            self.diffusion_risk_provider, diffusion_audit_fn
        )
        metrics.update(
            {
                "v39_model_decision_count": self.v39_model_decision_count,
                "v39_selected_vehicle_count": self.v39_selected_vehicle_count,
                "v39_committed_vehicle_count": self.v39_committed_vehicle_count,
                "v39_st_graph_rejection_count": (self.v39_st_graph_rejection_count),
                "v39_shield_intervention_count": (self.v39_shield_intervention_count),
                "v39_illegal_action_count": self.v39_illegal_action_count,
                "v39_policy_failure_count": self.v39_policy_failure_count,
                "v39_slot_anchor_reuse_count": self.v39_slot_anchor_reuse_count,
                "v39_service_priority_quantization_step": (
                    self.action_config.service_priority_quantization_step
                ),
                "v39_expired_slot_rollback_count": (
                    self.v39_expired_slot_rollback_count
                ),
                "v39_expired_slot_rollback_vehicle_ids": sorted(
                    self.v39_expired_slot_rollback_vehicle_ids
                ),
                "v39_same_stream_dependency_rollback_count": (
                    self.v39_same_stream_dependency_rollback_count
                ),
                "v39_same_stream_dependency_rollback_vehicle_ids": sorted(
                    self.v39_same_stream_dependency_rollback_vehicle_ids
                ),
                "v39_transaction_dependency_rollback_count": (
                    self.v39_transaction_dependency_rollback_count
                ),
                "v39_transaction_dependency_rollback_vehicle_ids": sorted(
                    self.v39_transaction_dependency_rollback_vehicle_ids
                ),
                "v39_rollback_count_by_vehicle": dict(
                    sorted(self._rollback_count_by_vehicle.items())
                ),
                "v39_active_rollback_service_priority_vehicle_ids": sorted(
                    self._rollback_service_priority_vehicle_ids
                ),
                "v39_rollback_service_priority_activation_count": (
                    self.v39_rollback_service_priority_activation_count
                ),
                "v39_rollback_service_priority_vehicle_ids": sorted(
                    self.v39_rollback_service_priority_vehicle_ids
                ),
                "v39_rollback_service_priority_lock_count": (
                    self.v39_rollback_service_priority_lock_count
                ),
                "v39_rollback_service_reinstall_samples": list(
                    self.v39_rollback_service_reinstall_samples
                ),
                "v39_transient_service_recovery_barrier_enabled": (
                    self._transient_service_recovery_barrier_enabled
                ),
                "v39_transient_service_recovery_barrier_distance_m": (
                    self._transient_service_recovery_barrier_distance_m
                ),
                "v39_transient_service_recovery_barrier_step_count": (
                    self.v39_transient_service_recovery_barrier_step_count
                ),
                "v39_transient_service_recovery_barrier_vehicle_ids": sorted(
                    self.v39_transient_service_recovery_barrier_vehicle_ids
                ),
                "v39_transient_service_recovery_deferred_vehicle_ids": sorted(
                    self.v39_transient_service_recovery_deferred_vehicle_ids
                ),
                "v39_work_conserving_arrival_band_seconds": (
                    self._work_conserving_arrival_band_seconds
                ),
                "v39_kinetic_progress_precedence_enabled": (
                    self._kinetic_progress_precedence_enabled
                ),
                "v39_kinetic_progress_minimum_speed_mps": (
                    self._kinetic_progress_minimum_speed_mps
                ),
                "v39_kinetic_progress_minimum_speed_advantage_mps": (
                    self._kinetic_progress_minimum_speed_advantage_mps
                ),
                "v39_kinetic_progress_maximum_arrival_lag_seconds": (
                    self._kinetic_progress_maximum_arrival_lag_seconds
                ),
                "v39_kinetic_progress_maximum_stopping_margin_m": (
                    self._kinetic_progress_maximum_stopping_margin_m
                ),
                "v39_kinetic_progress_maximum_yielding_wait_seconds": (
                    self._kinetic_progress_maximum_yielding_wait_seconds
                ),
                "v39_kinetic_progress_maximum_actor_priority_disadvantage": (
                    self._kinetic_progress_maximum_actor_priority_disadvantage
                ),
                "v39_kinetic_progress_precedence_pair_step_count": (
                    self.v39_kinetic_progress_precedence_pair_step_count
                ),
                "v39_kinetic_progress_precedence_pairs": [
                    {
                        "progress_vehicle_id": priority_id,
                        "yielding_vehicle_id": yielding_id,
                    }
                    for priority_id, yielding_id in sorted(
                        self.v39_kinetic_progress_precedence_pairs
                    )
                ],
                "v39_bounded_work_conserving_bypass_enabled": (
                    self._bounded_work_conserving_bypass_enabled
                ),
                "v39_mixed_traffic_recovery_maximum_icv_penetration": (
                    self._v39_mixed_traffic_recovery_maximum_icv_penetration
                ),
                "v39_actor_churn_efss_fallback_enabled": (
                    self._v39_actor_churn_efss_fallback_enabled
                ),
                "v39_actor_churn_efss_fallback_minimum_icv_penetration": (
                    self._v39_actor_churn_efss_fallback_minimum_icv_penetration
                ),
                "v39_actor_churn_efss_fallback_minimum_rollback_count": (
                    self._v39_actor_churn_efss_fallback_minimum_rollback_count
                ),
                "v39_actor_churn_efss_fallback_active": (
                    self._v39_actor_churn_efss_fallback_active
                ),
                "v39_actor_churn_efss_fallback_activation_count": (
                    self.v39_actor_churn_efss_fallback_activation_count
                ),
                "v39_actor_churn_efss_fallback_activation_time": (
                    self.v39_actor_churn_efss_fallback_activation_time
                ),
                "v39_actor_churn_efss_fallback_step_count": (
                    self.v39_actor_churn_efss_fallback_step_count
                ),
                "v39_actor_churn_efss_fallback_backend_audit": dict(
                    self._v39_actor_churn_efss_fallback_backend.audit()
                ),
                "v39_bounded_work_conserving_require_parallel_lane_evidence": (
                    self._bounded_work_conserving_require_parallel_lane_evidence
                ),
                "v39_bounded_work_conserving_minimum_rollback_count": (
                    self._bounded_work_conserving_minimum_rollback_count
                ),
                "v39_bounded_work_conserving_maximum_bypasses_per_claimant": (
                    self._bounded_work_conserving_maximum_bypasses_per_claimant
                ),
                "v39_bounded_work_conserving_maximum_candidate_rollback_count": (
                    self._bounded_work_conserving_maximum_candidate_rollback_count
                ),
                "v39_bounded_work_conserving_maximum_claimant_distance_m": (
                    self._bounded_work_conserving_maximum_claimant_distance_m
                ),
                "v39_bounded_work_conserving_minimum_claimant_efss_delay_seconds": (
                    self._bounded_work_conserving_minimum_claimant_efss_delay_seconds
                ),
                "v39_bounded_work_conserving_minimum_candidate_speed_mps": (
                    self._bounded_work_conserving_minimum_candidate_speed_mps
                ),
                "v39_bounded_work_conserving_maximum_candidate_wait_seconds": (
                    self._bounded_work_conserving_maximum_candidate_wait_seconds
                ),
                "v39_bounded_work_conserving_maximum_candidate_efss_delay_seconds": (
                    self._bounded_work_conserving_maximum_candidate_efss_delay_seconds
                ),
                "v39_bounded_work_conserving_candidate_arrival_horizon_seconds": (
                    self._bounded_work_conserving_candidate_arrival_horizon_seconds
                ),
                "v39_bounded_work_conserving_minimum_actor_priority_advantage": (
                    self._bounded_work_conserving_minimum_actor_priority_advantage
                ),
                "v39_bounded_work_conserving_bypass_activation_count": (
                    self.v39_bounded_work_conserving_bypass_activation_count
                ),
                "v39_bounded_work_conserving_bypass_pair_step_count": (
                    self.v39_bounded_work_conserving_bypass_pair_step_count
                ),
                "v39_bounded_work_conserving_bypass_pairs": [
                    {
                        "candidate_vehicle_id": candidate_id,
                        "claimant_vehicle_id": claimant_id,
                    }
                    for candidate_id, claimant_id in sorted(
                        self.v39_bounded_work_conserving_bypass_pairs
                    )
                ],
                "v39_active_bounded_work_conserving_bypass_by_claimant": dict(
                    sorted(
                        self._bounded_work_conserving_bypass_by_claimant.items()
                    )
                ),
                "v39_bounded_work_conserving_bypass_count_by_claimant": dict(
                    sorted(
                        self._bounded_work_conserving_bypass_count_by_claimant.items()
                    )
                ),
                "v39_bounded_work_conserving_bypass_samples": list(
                    self.v39_bounded_work_conserving_bypass_samples
                ),
                "v39_bounded_work_conserving_rejection_samples": list(
                    self.v39_bounded_work_conserving_rejection_samples
                ),
                "v39_native_icv_priority_tie_break_enabled": (
                    self._native_icv_priority_tie_break_enabled
                ),
                "v39_native_icv_priority_maximum_arrival_lag_seconds": (
                    self._native_icv_priority_maximum_arrival_lag_seconds
                ),
                "v39_native_icv_priority_actor_override_margin": (
                    self._native_icv_priority_actor_override_margin
                ),
                "v39_native_icv_priority_turn_hierarchy_only": (
                    self._native_icv_priority_turn_hierarchy_only
                ),
                "v39_native_icv_priority_tie_pair_step_count": (
                    self.v39_native_icv_priority_tie_pair_step_count
                ),
                "v39_native_icv_priority_tie_pairs": [
                    {
                        "priority_icv_id": priority_id,
                        "yielding_icv_id": yielding_id,
                    }
                    for priority_id, yielding_id in sorted(
                        self.v39_native_icv_priority_tie_pairs
                    )
                ],
                "v39_native_icv_priority_tie_replan_count": (
                    self.v39_native_icv_priority_tie_replan_count
                ),
                "v39_native_icv_priority_tie_replan_vehicle_ids": sorted(
                    self.v39_native_icv_priority_tie_replan_vehicle_ids
                ),
                "v39_wait_service_replan_count": (
                    self.v39_wait_service_replan_count
                ),
                "v39_wait_service_replan_vehicle_ids": sorted(
                    self.v39_wait_service_replan_vehicle_ids
                ),
                "v39_starvation_native_handoff_enabled": (
                    self._starvation_native_handoff_enabled
                ),
                "v39_starvation_native_handoff_count": (
                    self.v39_starvation_native_handoff_count
                ),
                "v39_starvation_native_handoff_vehicle_ids": sorted(
                    self.v39_starvation_native_handoff_vehicle_ids
                ),
                "v39_irreversible_missed_slot_vehicle_ids": sorted(
                    self.v39_irreversible_missed_slot_vehicle_ids
                ),
                "v39_native_hdv_yield_pair_observation_count": (
                    self.v39_native_hdv_yield_pair_observation_count
                ),
                "v39_native_hdv_yield_pairs": [
                    {"hdv_id": hdv_id, "icv_id": icv_id}
                    for hdv_id, icv_id in sorted(self.v39_native_hdv_yield_pairs)
                ],
                "v39_yield_response_preview_pair_step_count": (
                    self.v39_yield_response_preview_pair_step_count
                ),
                "v39_yield_response_preview_pairs": [
                    {"hdv_id": hdv_id, "icv_id": icv_id}
                    for hdv_id, icv_id in sorted(self.v39_yield_response_preview_pairs)
                ],
                "v39_yield_response_commit_count": self.v39_yield_response_commit_count,
                "v39_yield_response_commit_pairs": [
                    {"hdv_id": hdv_id, "icv_id": icv_id}
                    for hdv_id, icv_id in sorted(self.v39_yield_response_commit_pairs)
                ],
                "v39_yield_response_preview_abort_count": (
                    self.v39_yield_response_preview_abort_count
                ),
                "v39_yield_response_preview_abort_pairs": [
                    {"hdv_id": hdv_id, "icv_id": icv_id}
                    for hdv_id, icv_id in sorted(
                        self.v39_yield_response_preview_abort_pairs
                    )
                ],
                "v39_static_hdv_yield_pair_fallback_count": (
                    self.v39_static_hdv_yield_pair_fallback_count
                ),
                "v39_static_hdv_yield_pairs": [
                    {"hdv_id": hdv_id, "icv_id": icv_id}
                    for hdv_id, icv_id in sorted(self.v39_static_hdv_yield_pairs)
                ],
                "v39_statutory_priority_hdv_window_step_count": (
                    self.v39_statutory_priority_hdv_window_step_count
                ),
                "v39_statutory_priority_hdv_window_vehicle_ids": sorted(
                    self.v39_statutory_priority_hdv_window_vehicle_ids
                ),
                "v39_native_temporal_gap_pair_step_count": (
                    self.v39_native_temporal_gap_pair_step_count
                ),
                "v39_native_temporal_gap_pairs": [
                    {"hdv_id": hdv_id, "icv_id": icv_id}
                    for hdv_id, icv_id in sorted(self.v39_native_temporal_gap_pairs)
                ],
                "v39_deferred_statutory_priority_pair_step_count": (
                    self.v39_deferred_statutory_priority_pair_step_count
                ),
                "v39_deferred_statutory_priority_pairs": [
                    {"hdv_id": hdv_id, "icv_id": icv_id}
                    for hdv_id, icv_id in sorted(
                        self.v39_deferred_statutory_priority_pairs
                    )
                ],
                "v39_priority_commitment_distance_m": (
                    self._v39_priority_commitment_distance_m
                ),
                "v39_priority_commitment_horizon_seconds": (
                    self._v39_priority_commitment_horizon_seconds
                ),
                "v39_native_merge_headway_seconds": (
                    self._v39_native_merge_headway_seconds
                ),
                "v39_native_temporal_gap_pet_seconds": (
                    self._v39_native_temporal_gap_pet_seconds
                ),
                "v39_icv_lane_change_mode": self._v39_icv_lane_change_mode,
                "v39_icv_lane_change_restore_mode": (
                    self._v39_icv_lane_change_restore_mode
                ),
                "v39_icv_lane_change_mode_application_count": (
                    self.v39_icv_lane_change_mode_application_count
                ),
                "v39_icv_lane_change_mode_restore_count": (
                    self.v39_icv_lane_change_mode_restore_count
                ),
                "v39_stalled_parallel_lane_native_choice_enabled": (
                    self._v39_stalled_parallel_lane_native_choice_enabled
                ),
                "v39_stalled_parallel_lane_minimum_wait_seconds": (
                    self._v39_stalled_parallel_lane_minimum_wait_seconds
                ),
                "v39_stalled_parallel_lane_minimum_rollback_count": (
                    self._v39_stalled_parallel_lane_minimum_rollback_count
                ),
                "v39_stalled_parallel_lane_maximum_speed_mps": (
                    self._v39_stalled_parallel_lane_maximum_speed_mps
                ),
                "v39_stalled_parallel_lane_maximum_distance_m": (
                    self._v39_stalled_parallel_lane_maximum_distance_m
                ),
                "v39_stalled_parallel_lane_follower_distance_m": (
                    self._v39_stalled_parallel_lane_follower_distance_m
                ),
                "v39_stalled_parallel_lane_minimum_follower_speed_mps": (
                    self._v39_stalled_parallel_lane_minimum_follower_speed_mps
                ),
                "v39_stalled_parallel_lane_native_choice_step_count": (
                    self.v39_stalled_parallel_lane_native_choice_step_count
                ),
                "v39_stalled_parallel_lane_native_choice_vehicle_ids": sorted(
                    self.v39_stalled_parallel_lane_native_choice_vehicle_ids
                ),
                "v39_route_lane_native_handoff_step_count": (
                    self.v39_route_lane_native_handoff_step_count
                ),
                "v39_route_lane_native_handoff_vehicle_ids": sorted(
                    self.v39_route_lane_native_handoff_vehicle_ids
                ),
                "v39_monotonic_open_slot_lane_handoff_vehicle_ids": sorted(
                    self._v39_monotonic_open_slot_lane_handoff_vehicle_ids
                ),
                "v39_open_slot_measured_lane_rebind_count": (
                    self.v39_open_slot_measured_lane_rebind_count
                ),
                "v39_open_slot_measured_lane_rebind_vehicle_ids": sorted(
                    self.v39_open_slot_measured_lane_rebind_vehicle_ids
                ),
                "v39_route_lane_speed_guard_step_count": (
                    self.v39_route_lane_speed_guard_step_count
                ),
                "v39_route_lane_speed_guard_vehicle_ids": sorted(
                    self.v39_route_lane_speed_guard_vehicle_ids
                ),
                "v39_yielding_hdv_gap_window_step_count": (
                    self.v39_yielding_hdv_gap_window_step_count
                ),
                "v39_yielding_hdv_gap_window_vehicle_ids": sorted(
                    self.v39_yielding_hdv_gap_window_vehicle_ids
                ),
                "v39_yielding_hdv_gap_critical_pair_step_count": (
                    self.v39_yielding_hdv_gap_critical_pair_step_count
                ),
                "v39_yielding_hdv_gap_critical_pairs": [
                    {"hdv_id": hdv_id, "icv_id": icv_id}
                    for hdv_id, icv_id in sorted(
                        self.v39_yielding_hdv_gap_critical_pairs
                    )
                ],
                "v39_inside_hdv_priority_nonblocking_pair_step_count": (
                    self.v39_inside_hdv_priority_nonblocking_pair_step_count
                ),
                "v39_inside_hdv_priority_nonblocking_pairs": [
                    {"hdv_id": hdv_id, "icv_id": icv_id}
                    for hdv_id, icv_id in sorted(
                        self.v39_inside_hdv_priority_nonblocking_pairs
                    )
                ],
                "v39_queue_causal_deferral_step_count": (
                    self.v39_queue_causal_deferral_step_count
                ),
                "v39_queue_causal_deferral_vehicle_ids": sorted(
                    self.v39_queue_causal_deferral_vehicle_ids
                ),
                "v39_queue_causal_native_follow_step_count": (
                    self.v39_queue_causal_native_follow_step_count
                ),
                "v39_queue_causal_native_follow_vehicle_ids": sorted(
                    self.v39_queue_causal_native_follow_vehicle_ids
                ),
                "v39_same_stream_leader_native_follow_enabled": (
                    self._same_stream_leader_native_follow_enabled
                ),
                "v39_same_stream_leader_native_follow_configured": (
                    self._same_stream_leader_native_follow_configured
                ),
                "v39_same_stream_leader_native_follow_maximum_icv_penetration": (
                    self._same_stream_leader_native_follow_maximum_icv_penetration
                ),
                "v39_same_stream_leader_native_follow_maximum_gap_m": (
                    self._same_stream_leader_native_follow_maximum_gap_m
                ),
                "v39_same_stream_leader_native_follow_step_count": (
                    self.v39_same_stream_leader_native_follow_step_count
                ),
                "v39_same_stream_leader_native_follow_vehicle_ids": sorted(
                    self.v39_same_stream_leader_native_follow_vehicle_ids
                ),
                "v39_same_stream_leader_profile_release_count": (
                    self.v39_same_stream_leader_profile_release_count
                ),
                "v39_cleared_internal_pair_nonblocking_step_count": (
                    self.v39_cleared_internal_pair_nonblocking_step_count
                ),
                "v39_cleared_internal_pair_nonblocking_pairs": [
                    {"inside_vehicle_id": inside_id, "icv_id": icv_id}
                    for inside_id, icv_id in sorted(
                        self.v39_cleared_internal_pair_nonblocking_pairs
                    )
                ],
                "v39_stopped_hdv_handoff_pair_step_count": (
                    self.v39_stopped_hdv_handoff_pair_step_count
                ),
                "v39_stopped_hdv_handoff_pairs": [
                    {"hdv_id": hdv_id, "icv_id": icv_id}
                    for hdv_id, icv_id in sorted(self.v39_stopped_hdv_handoff_pairs)
                ],
                "v39_transaction_ready_yield_continuity_pair_step_count": (
                    self.v39_transaction_ready_yield_continuity_pair_step_count
                ),
                "v39_transaction_ready_yield_continuity_pairs": [
                    {"hdv_id": hdv_id, "icv_id": icv_id}
                    for hdv_id, icv_id in sorted(
                        self.v39_transaction_ready_yield_continuity_pairs
                    )
                ],
                "v39_explicit_open_soft_gap_pair_step_count": (
                    self.v39_explicit_open_soft_gap_pair_step_count
                ),
                "v39_explicit_open_soft_gap_pairs": [
                    {"hdv_id": hdv_id, "icv_id": icv_id}
                    for hdv_id, icv_id in sorted(self.v39_explicit_open_soft_gap_pairs)
                ],
                "v39_stopped_hdv_handoff_replan_count": (
                    self.v39_stopped_hdv_handoff_replan_count
                ),
                "v39_stopped_hdv_handoff_replan_vehicle_ids": sorted(
                    self.v39_stopped_hdv_handoff_replan_vehicle_ids
                ),
                "v39_verified_native_gap_locked_vehicle_ids": sorted(
                    self._verified_native_gap_locked_vehicle_ids
                ),
                "v39_planned_slot_wait_step_count": (
                    self.v39_planned_slot_wait_step_count
                ),
                "v39_planned_slot_wait_vehicle_ids": sorted(
                    self.v39_planned_slot_wait_vehicle_ids
                ),
                "v39_native_gap_tick_arbitration_enabled": (
                    self._native_gap_tick_arbitration_enabled
                ),
                "v39_native_gap_exact_link_ttc_override_enabled": (
                    self._native_gap_exact_link_ttc_override_enabled
                ),
                "v39_native_gap_tick_arbitration_distance_m": (
                    self._native_gap_tick_arbitration_distance_m
                ),
                "v39_native_gap_tick_arbitration_step_count": (
                    self.v39_native_gap_tick_arbitration_step_count
                ),
                "v39_native_gap_tick_arbitration_vehicle_ids": sorted(
                    self.v39_native_gap_tick_arbitration_vehicle_ids
                ),
                "v39_native_gap_exact_link_ttc_override_step_count": (
                    self.v39_native_gap_exact_link_ttc_override_step_count
                ),
                "v39_native_gap_exact_link_ttc_override_vehicle_ids": sorted(
                    self.v39_native_gap_exact_link_ttc_override_vehicle_ids
                ),
                "v39_native_gap_tick_arbitration_rejection_reasons": dict(
                    sorted(
                        self.v39_native_gap_tick_arbitration_rejection_reasons.items()
                    )
                ),
                "v39_native_gap_emergency_handoff_deceleration_mps2": (
                    self._native_gap_emergency_handoff_deceleration_mps2
                ),
                "v39_native_gap_emergency_handoff_minimum_speed_mps": (
                    self._native_gap_emergency_handoff_minimum_speed_mps
                ),
                "v39_native_gap_emergency_handoff_repetition_window_seconds": (
                    self._native_gap_emergency_handoff_repetition_window_seconds
                ),
                "v39_native_gap_emergency_learned_continuity_maximum_slot_lead_seconds": (
                    self._native_gap_emergency_learned_continuity_maximum_slot_lead_seconds
                ),
                "v39_native_gap_emergency_learned_continuity_maximum_natural_delay_seconds": (
                    self._native_gap_emergency_learned_continuity_maximum_natural_delay_seconds
                ),
                "v39_native_gap_emergency_handoff_count": (
                    self.v39_native_gap_emergency_handoff_count
                ),
                "v39_native_gap_emergency_handoff_vehicle_ids": sorted(
                    self.v39_native_gap_emergency_handoff_vehicle_ids
                ),
                "v39_native_gap_emergency_learned_continuity_count": (
                    self.v39_native_gap_emergency_learned_continuity_count
                ),
                "v39_native_gap_emergency_learned_continuity_vehicle_ids": sorted(
                    self.v39_native_gap_emergency_learned_continuity_vehicle_ids
                ),
                "v39_no_stop_progress_execution_enabled": (
                    self._no_stop_progress_execution_enabled
                ),
                "v39_no_stop_progress_execution_step_count": (
                    self.v39_no_stop_progress_execution_step_count
                ),
                "v39_no_stop_progress_execution_vehicle_ids": sorted(
                    self.v39_no_stop_progress_execution_vehicle_ids
                ),
                "v39_junction_priority_override_step_count": (
                    self.v39_junction_priority_override_step_count
                ),
                "v39_imminent_unverified_hdv_priority_rejection_step_count": (
                    self.v39_imminent_unverified_hdv_priority_rejection_step_count
                ),
                "v39_imminent_unverified_hdv_priority_rejection_pairs": [
                    {"hdv_id": hdv_id, "icv_id": icv_id}
                    for hdv_id, icv_id in sorted(
                        self.v39_imminent_unverified_hdv_priority_rejection_pairs
                    )
                ],
                "v39_priority_override_rejection_samples": list(
                    self.v39_priority_override_rejection_samples
                ),
                "v39_priority_override_latest_rejection_by_vehicle": dict(
                    sorted(
                        self.v39_priority_override_latest_rejection_by_vehicle.items()
                    )
                ),
                "v39_non_crossing_approach_override_step_count": (
                    self.v39_non_crossing_approach_override_step_count
                ),
                "v39_movement_speed_cap_application_count": (
                    self.v39_movement_speed_cap_application_count
                ),
                "v39_s_curve_efss_refinement_count": (
                    self.v39_s_curve_efss_refinement_count
                ),
                "v39_s_curve_efss_recovery_count": (
                    self.v39_s_curve_efss_recovery_count
                ),
                "v39_s_curve_efss_recovery_vehicle_ids": sorted(
                    self.v39_s_curve_efss_recovery_vehicle_ids
                ),
                "v39_native_conflict_profile_efss_recovery_count": (
                    self.v39_native_conflict_profile_efss_recovery_count
                ),
                "v39_native_conflict_profile_efss_recovery_vehicle_ids": sorted(
                    self.v39_native_conflict_profile_efss_recovery_vehicle_ids
                ),
                "v39_native_conflict_profile_efss_audit_reasons": dict(
                    self.v39_native_conflict_profile_efss_audit_reasons
                ),
                "v39_native_conflict_profile_efss_audit_samples": list(
                    self.v39_native_conflict_profile_efss_audit_samples
                ),
                "v39_sumo_upstream_geometry_lane_resolution_count": (
                    self.v39_sumo_upstream_geometry_lane_resolution_count
                ),
                "v39_sumo_upstream_geometry_lane_resolution_vehicle_ids": sorted(
                    self.v39_sumo_upstream_geometry_lane_resolution_vehicle_ids
                ),
                "v39_sumo_upstream_hdv_geometry_lane_resolution_count": (
                    self.v39_sumo_upstream_hdv_geometry_lane_resolution_count
                ),
                "v39_sumo_upstream_hdv_geometry_lane_resolution_vehicle_ids": sorted(
                    self.v39_sumo_upstream_hdv_geometry_lane_resolution_vehicle_ids
                ),
                "v39_movement_entry_speed_caps_mps": dict(
                    self._latest_movement_entry_speed_caps
                ),
                "v39_vehicle_entry_speed_caps_mps": dict(
                    self._latest_vehicle_entry_speed_caps
                ),
                "v39_junction_priority_override_vehicle_ids": sorted(
                    self.v39_junction_priority_override_vehicle_ids
                ),
                "v39_transaction_lock_rollback_count": (
                    self.v39_transaction_lock_rollback_count
                ),
                "v39_transaction_lock_rollback_vehicle_ids": sorted(
                    self.v39_transaction_lock_rollback_vehicle_ids
                ),
                "v39_provisional_acceptance_count": (
                    self.v39_provisional_acceptance_count
                ),
                "v39_provisional_promotion_count": (
                    self.v39_provisional_promotion_count
                ),
                "v39_provisional_rollback_count": (self.v39_provisional_rollback_count),
                "v39_provisional_rollback_vehicle_ids": sorted(
                    self.v39_provisional_rollback_vehicle_ids
                ),
                "v39_provisional_forced_commit_count": (
                    self.v39_provisional_forced_commit_count
                ),
                "v39_provisional_forced_commit_vehicle_ids": sorted(
                    self.v39_provisional_forced_commit_vehicle_ids
                ),
                "v39_provisional_cohort_replan_count": (
                    self.v39_provisional_cohort_replan_count
                ),
                "v39_provisional_cohort_replan_vehicle_ids": sorted(
                    self.v39_provisional_cohort_replan_vehicle_ids
                ),
                "v39_provisional_cumulative_replan_delay_seconds": (
                    self._provisional_cumulative_replan_delay_seconds
                ),
                "v39_provisional_cohort_continuity_rollback_count": (
                    self.v39_provisional_cohort_continuity_rollback_count
                ),
                "v39_provisional_cohort_continuity_rollback_vehicle_ids": sorted(
                    self.v39_provisional_cohort_continuity_rollback_vehicle_ids
                ),
                "v39_external_anchor_deferral_count": (
                    self.v39_external_anchor_deferral_count
                ),
                "v39_external_anchor_deferral_vehicle_ids": sorted(
                    self.v39_external_anchor_deferral_vehicle_ids
                ),
                "v39_provisional_continuity_violation_reasons": dict(
                    self.v39_provisional_continuity_violation_reasons
                ),
                "v39_provisional_continuity_maximum_overrun_seconds": (
                    self.v39_provisional_continuity_maximum_overrun_seconds
                ),
                "v39_provisional_continuity_violation_samples": list(
                    self.v39_provisional_continuity_violation_samples
                ),
                "v39_provisional_stopping_envelope_step_count": (
                    self.v39_provisional_stopping_envelope_step_count
                ),
                "v39_provisional_stopping_envelope_vehicle_ids": sorted(
                    self.v39_provisional_stopping_envelope_vehicle_ids
                ),
                "v39_provisional_free_flow_approach_step_count": (
                    self.v39_provisional_free_flow_approach_step_count
                ),
                "v39_provisional_free_flow_approach_vehicle_ids": sorted(
                    self.v39_provisional_free_flow_approach_vehicle_ids
                ),
                "v39_provisional_profile_tracking_horizon_seconds": (
                    self._provisional_profile_tracking_horizon_seconds
                ),
                "v39_provisional_profile_deferred_step_count": (
                    self.v39_provisional_profile_deferred_step_count
                ),
                "v39_provisional_profile_deferred_vehicle_ids": sorted(
                    self.v39_provisional_profile_deferred_vehicle_ids
                ),
                "v39_provisional_profile_viability_binding_count": (
                    self.v39_provisional_profile_viability_binding_count
                ),
                "v39_provisional_profile_viability_binding_vehicle_ids": sorted(
                    self.v39_provisional_profile_viability_binding_vehicle_ids
                ),
                "v39_provisional_profile_rebase_failure_count": (
                    self.v39_provisional_profile_rebase_failure_count
                ),
                "v39_s_curve_profile_acceptance_count": (
                    self.v39_s_curve_profile_acceptance_count
                ),
                "v39_conflict_profile_proposal_count": (
                    self.v39_conflict_profile_proposal_count
                ),
                "v39_executable_conflict_profile_proposal_count": (
                    self.v39_executable_conflict_profile_proposal_count
                ),
                "v39_committed_conflict_profile_count": (
                    self.v39_committed_conflict_profile_count
                ),
                "v39_internal_conflict_profile_execution_step_count": (
                    self.v39_internal_conflict_profile_execution_step_count
                ),
                "v39_internal_conflict_profile_execution_vehicle_ids": sorted(
                    self.v39_internal_conflict_profile_execution_vehicle_ids
                ),
                "v39_internal_conflict_profile_release_step_count": (
                    self.v39_internal_conflict_profile_release_step_count
                ),
                "v39_internal_conflict_profile_release_vehicle_ids": sorted(
                    self.v39_internal_conflict_profile_release_vehicle_ids
                ),
                "v39_internal_native_speed_release_step_count": (
                    self.v39_internal_native_speed_release_step_count
                ),
                "v39_internal_native_speed_release_vehicle_ids": sorted(
                    self.v39_internal_native_speed_release_vehicle_ids
                ),
                "v39_inside_priority_continuity_step_count": (
                    self.v39_inside_priority_continuity_step_count
                ),
                "v39_inside_priority_continuity_vehicle_ids": sorted(
                    self.v39_inside_priority_continuity_vehicle_ids
                ),
                "v39_inside_native_conflict_guard_step_count": (
                    self.v39_inside_native_conflict_guard_step_count
                ),
                "v39_inside_native_conflict_guard_vehicle_ids": sorted(
                    self.v39_inside_native_conflict_guard_vehicle_ids
                ),
                "v39_internal_conflict_safety_hold_step_count": (
                    self.v39_internal_conflict_safety_hold_step_count
                ),
                "v39_internal_conflict_safety_hold_vehicle_ids": sorted(
                    self.v39_internal_conflict_safety_hold_vehicle_ids
                ),
                "v39_internal_conflict_hold_ttc_seconds": (
                    self._v39_internal_conflict_hold_ttc_seconds
                ),
                "v39_internal_icv_geometry_guard_enabled": (
                    self._v39_internal_icv_geometry_guard_enabled
                ),
                "v39_internal_icv_geometry_guard_min_penetration": (
                    self._v39_internal_icv_geometry_guard_min_penetration
                ),
                "v39_internal_profile_dependency_resolution_step_count": (
                    self.v39_internal_profile_dependency_resolution_step_count
                ),
                "v39_internal_profile_dependency_resolution_vehicle_ids": sorted(
                    self.v39_internal_profile_dependency_resolution_vehicle_ids
                ),
                "v39_inside_atomic_priority_guard_step_count": (
                    self.v39_inside_atomic_priority_guard_step_count
                ),
                "v39_inside_atomic_priority_guard_vehicle_ids": sorted(
                    self.v39_inside_atomic_priority_guard_vehicle_ids
                ),
                "v39_internal_target_speed_hold_enabled": (
                    self._internal_target_speed_hold_enabled
                ),
                "v39_conservative_multilane_geometry_enabled": (
                    self._conservative_multilane_geometry_enabled
                ),
                "v39_future_slot_stop_staging_enabled": (
                    self._future_slot_stop_staging_enabled
                ),
                "v39_future_slot_stop_staging_step_count": (
                    self.v39_future_slot_stop_staging_step_count
                ),
                "v39_future_slot_stop_staging_vehicle_ids": sorted(
                    self.v39_future_slot_stop_staging_vehicle_ids
                ),
                "v39_internal_target_speed_hold_step_count": (
                    self.v39_internal_target_speed_hold_step_count
                ),
                "v39_internal_target_speed_hold_vehicle_ids": sorted(
                    self.v39_internal_target_speed_hold_vehicle_ids
                ),
                "v39_inside_measured_clearance_continuity_step_count": (
                    self.v39_inside_measured_clearance_continuity_step_count
                ),
                "v39_inside_measured_clearance_continuity_vehicle_ids": sorted(
                    self.v39_inside_measured_clearance_continuity_vehicle_ids
                ),
                "v39_s_curve_tracking_step_count": (
                    self.v39_s_curve_tracking_step_count
                ),
                "v39_s_curve_tracking_vehicle_ids": sorted(
                    self.v39_s_curve_tracking_vehicle_ids
                ),
                "v39_quintic_fallback_acceptance_count": (
                    self.v39_quintic_fallback_acceptance_count
                ),
                "v39_replan_hold_step_count": self.v39_replan_hold_step_count,
                "v39_replan_safe_approach_step_count": (
                    self.v39_replan_safe_approach_step_count
                ),
                "v39_native_replan_native_icv_handoff_count": (
                    self.v39_native_replan_native_icv_handoff_count
                ),
                "v39_native_replan_native_icv_handoff_vehicle_ids": sorted(
                    self.v39_native_replan_native_icv_handoff_vehicle_ids
                ),
                "v39_native_fallback_step_count": (self.v39_native_fallback_step_count),
                "v39_native_fallback_vehicle_ids": sorted(
                    self.v39_native_fallback_vehicle_ids
                ),
                "v39_native_no_regret_fallback_count": (
                    self.v39_native_no_regret_fallback_count
                ),
                "v39_native_no_regret_fallback_vehicle_ids": sorted(
                    self.v39_native_no_regret_fallback_vehicle_ids
                ),
                "v39_active_native_no_regret_vehicle_count": len(
                    self._native_no_regret_vehicle_ids
                ),
                "v39_native_no_regret_occupancy_step_count": (
                    self.v39_native_no_regret_occupancy_step_count
                ),
                "v39_native_no_regret_occupancy_vehicle_ids": sorted(
                    self.v39_native_no_regret_occupancy_vehicle_ids
                ),
                "v39_native_advisory_slot_handoff_enabled": (
                    self._native_advisory_slot_handoff_enabled
                ),
                "v39_native_advisory_slot_handoff_distance_m": (
                    self._native_advisory_slot_handoff_distance_m
                ),
                "v39_explicit_open_native_capture_enabled": (
                    self._explicit_open_native_capture_enabled
                ),
                "v39_explicit_open_native_capture_replan_reversible_locks": (
                    self._explicit_open_native_capture_replan_reversible_locks
                ),
                "v39_explicit_open_native_capture_distance_m": (
                    self._explicit_open_native_capture_distance_m
                ),
                "v39_explicit_open_native_capture_minimum_speed_mps": (
                    self._explicit_open_native_capture_minimum_speed_mps
                ),
                "v39_explicit_open_native_capture_maximum_speed_mps": (
                    self._explicit_open_native_capture_maximum_speed_mps
                ),
                "v39_explicit_open_native_capture_minimum_duration_seconds": (
                    self._explicit_open_native_capture_minimum_duration_seconds
                ),
                "v39_explicit_open_native_capture_minimum_projection_delay_seconds": (
                    self._explicit_open_native_capture_minimum_projection_delay_seconds
                ),
                "v39_forecast_delay_native_capture_enabled": (
                    self._forecast_delay_native_capture_enabled
                ),
                "v39_forecast_delay_native_capture_minimum_delay_seconds": (
                    self._forecast_delay_native_capture_minimum_delay_seconds
                ),
                "v39_forecast_delay_native_capture_maximum_distance_m": (
                    self._forecast_delay_native_capture_maximum_distance_m
                ),
                "v39_forecast_delay_native_capture_minimum_wait_seconds": (
                    self._forecast_delay_native_capture_minimum_wait_seconds
                ),
                "v39_native_replan_on_native_icv_conflict": (
                    self._native_replan_on_native_icv_conflict
                ),
                "v39_native_free_flow_slot_handoff_enabled": (
                    self._native_free_flow_slot_handoff_enabled
                ),
                "v39_learned_icv_authority_enabled": (
                    self._learned_icv_authority_enabled
                ),
                "v39_conflict_local_execution_enabled": (
                    self._conflict_local_execution_enabled
                ),
                "v39_native_capture_service_order_protection_enabled": (
                    self._native_capture_service_order_protection_enabled
                ),
                "v39_junction_priority_override_enabled": (
                    self._junction_priority_override_enabled
                ),
                "v39_priority_override_unverified_hdv_arrival_horizon_seconds": (
                    self._priority_override_unverified_hdv_arrival_horizon_seconds
                ),
                "v39_native_free_flow_handoff_count": (
                    self.v39_native_free_flow_handoff_count
                ),
                "v39_native_free_flow_handoff_vehicle_ids": sorted(
                    self.v39_native_free_flow_handoff_vehicle_ids
                ),
                "v39_native_no_regret_hard_horizon_seconds": (
                    self._native_no_regret_hard_horizon_seconds
                ),
                "v39_native_no_regret_reactivation_distance_m": (
                    self._native_no_regret_reactivation_distance_m
                ),
                "v39_native_no_regret_reactivation_count": (
                    self.v39_native_no_regret_reactivation_count
                ),
                "v39_native_no_regret_reactivation_vehicle_ids": sorted(
                    self.v39_native_no_regret_reactivation_vehicle_ids
                ),
                "v39_coordination_required_vehicle_step_count": (
                    self.v39_coordination_required_vehicle_step_count
                ),
                "v39_coordination_required_vehicle_ids": sorted(
                    self.v39_coordination_required_vehicle_ids
                ),
                "v39_native_advisory_handoff_count": (
                    self.v39_native_advisory_handoff_count
                ),
                "v39_native_advisory_handoff_vehicle_ids": sorted(
                    self.v39_native_advisory_handoff_vehicle_ids
                ),
                "v39_explicit_open_native_capture_count": (
                    self.v39_explicit_open_native_capture_count
                ),
                "v39_explicit_open_native_capture_vehicle_ids": sorted(
                    self.v39_explicit_open_native_capture_vehicle_ids
                ),
                "v39_forecast_delay_native_capture_count": (
                    self.v39_forecast_delay_native_capture_count
                ),
                "v39_forecast_delay_native_capture_vehicle_ids": sorted(
                    self.v39_forecast_delay_native_capture_vehicle_ids
                ),
                "v39_isolated_native_handoff_count": (
                    self.v39_isolated_native_handoff_count
                ),
                "v39_isolated_native_handoff_vehicle_ids": sorted(
                    self.v39_isolated_native_handoff_vehicle_ids
                ),
                "v39_active_provisional_vehicle_count": len(self._provisional_passages),
                "v39_active_transaction_lock_vehicle_count": len(
                    self._transaction_locked_passages
                ),
                "v39_pending_hdv_conditioned_replan_vehicle_count": len(
                    self._required_replan_hdv_ids
                ),
                "v39_soft_hdv_occupancy_observation_count": (
                    self.v39_soft_hdv_occupancy_observation_count
                ),
                "v39_trajectory_speed_range_contraction_count": (
                    self.v39_trajectory_speed_range_contraction_count
                ),
                "v39_trajectory_entry_time_shift_count": (
                    self.v39_trajectory_entry_time_shift_count
                ),
                "v39_trajectory_entry_time_shift_seconds": (
                    self.v39_trajectory_entry_time_shift_seconds
                ),
                "v39_trajectory_feasibility_rejection_count": (
                    self.v39_trajectory_feasibility_rejection_count
                ),
                "v39_anchor_delay_bound_count": self.v39_anchor_delay_bound_count,
                "v39_anchor_delay_bound_contraction_seconds": (
                    self.v39_anchor_delay_bound_contraction_seconds
                ),
                "v39_command_counts": dict(self.v39_command_counts),
                "v39_policy_audit": dict(audit()) if callable(audit) else {},
                "v39_vlm_provider_audit": vlm_provider_audit,
                "v39_diffusion_shadow_audit": diffusion_provider_audit,
                "v39_system2_provider_audit": {
                    "vlm": vlm_provider_audit,
                    "diffusion": diffusion_provider_audit,
                },
                "hdv_control_command_count": 0,
            }
        )
        return metrics

    def close(self) -> None:
        super().close()
        self._commands.clear()

    def _refresh_internal_conflict_profile_progress(
        self,
        simulation_time: float,
        *,
        previous_states: Mapping[str, VehicleState],
    ) -> None:
        """Track distance travelled while an internal speed profile is active."""

        for vehicle_id in tuple(self._conflict_profile_progress_m):
            passage = self._accepted_passages.get(vehicle_id)
            state = self.state_by_vehicle.get(vehicle_id)
            if (
                passage is None
                or passage.conflict_profile_speed_cap_mps is None
                or state is None
                or not state.inside_target_junction
            ):
                self._conflict_profile_progress_m.pop(vehicle_id, None)
                self._conflict_profile_last_observation.pop(vehicle_id, None)
                self._conflict_profile_inside_vehicle_ids.discard(vehicle_id)
        for vehicle_id, passage in self._accepted_passages.items():
            if passage.conflict_profile_speed_cap_mps is None:
                continue
            state = self.state_by_vehicle.get(vehicle_id)
            if state is None or not state.inside_target_junction:
                continue
            if vehicle_id not in self._conflict_profile_inside_vehicle_ids:
                self._conflict_profile_inside_vehicle_ids.add(vehicle_id)
                progress = max(0.0, float(state.lane_position))
            else:
                previous_time, previous_speed = (
                    self._conflict_profile_last_observation.get(
                        vehicle_id,
                        (float(simulation_time), max(0.0, float(state.speed))),
                    )
                )
                previous = previous_states.get(vehicle_id)
                if previous is not None and previous.inside_target_junction:
                    previous_speed = max(0.0, float(previous.speed))
                elapsed = max(0.0, float(simulation_time) - previous_time)
                progress = self._conflict_profile_progress_m.get(vehicle_id, 0.0)
                progress += (
                    0.5 * (previous_speed + max(0.0, float(state.speed))) * elapsed
                )
            self._conflict_profile_progress_m[vehicle_id] = progress
            self._conflict_profile_last_observation[vehicle_id] = (
                float(simulation_time),
                max(0.0, float(state.speed)),
            )

    def _internal_conflict_profile_cap_active(
        self,
        passage: PreparedResidualPassage | None,
        *,
        vehicle_id: str,
    ) -> bool:
        """Return whether the current ICV still needs its profile speed cap."""

        return _v39_conflict_profile_cap_active(
            passage,
            progress_m=self._conflict_profile_progress_m.get(vehicle_id, 0.0),
            state_by_vehicle=self.state_by_vehicle,
            movement_map=self.movement_map,
            active_window_vehicle_ids={
                window.vehicle_id
                for window in getattr(self, "_latest_fixed_windows", ())
            },
        )

    def _refresh_commitment_boundary(self, simulation_time: float) -> None:
        active = set(self.state_by_vehicle)
        self._replan_hold_until_by_vehicle = {
            vehicle_id: hold_until
            for vehicle_id, hold_until in self._replan_hold_until_by_vehicle.items()
            if vehicle_id in active and vehicle_id not in self._passed_vehicle_ids
        }
        safe_approach_ids = getattr(self, "_replan_safe_approach_vehicle_ids", set())
        safe_approach_ids.intersection_update(
            active.difference(self._passed_vehicle_ids)
        )
        self._replan_safe_approach_vehicle_ids = safe_approach_ids
        monotonic_lane_handoff_ids = getattr(
            self, "_v39_monotonic_open_slot_lane_handoff_vehicle_ids", set()
        )
        monotonic_lane_handoff_ids.intersection_update(
            active.difference(self._passed_vehicle_ids)
        )
        self._v39_monotonic_open_slot_lane_handoff_vehicle_ids = (
            monotonic_lane_handoff_ids
        )
        monotonic_emergency_handoff_ids = getattr(
            self,
            "_v39_monotonic_native_gap_emergency_handoff_vehicle_ids",
            set(),
        )
        monotonic_emergency_handoff_ids.intersection_update(
            active.difference(self._passed_vehicle_ids)
        )
        self._v39_monotonic_native_gap_emergency_handoff_vehicle_ids = (
            monotonic_emergency_handoff_ids
        )
        monotonic_emergency_learned_ids = getattr(
            self,
            "_v39_monotonic_native_gap_emergency_learned_continuity_vehicle_ids",
            set(),
        )
        monotonic_emergency_learned_ids.intersection_update(
            active.difference(self._passed_vehicle_ids)
        )
        self._v39_monotonic_native_gap_emergency_learned_continuity_vehicle_ids = (
            monotonic_emergency_learned_ids
        )
        emergency_transition_times = getattr(
            self,
            "_v39_native_gap_emergency_transition_time_by_vehicle",
            {},
        )
        self._v39_native_gap_emergency_transition_time_by_vehicle = {
            vehicle_id: transition_time
            for vehicle_id, transition_time in emergency_transition_times.items()
            if vehicle_id in active and vehicle_id not in self._passed_vehicle_ids
        }
        self._required_replan_hdv_ids = {
            vehicle_id: hdv_ids
            for vehicle_id, hdv_ids in self._required_replan_hdv_ids.items()
            if vehicle_id in active and vehicle_id not in self._passed_vehicle_ids
        }
        self._native_no_regret_vehicle_ids.intersection_update(
            active.difference(self._passed_vehicle_ids)
        )
        rollback_priority_ids = getattr(
            self, "_rollback_service_priority_vehicle_ids", set()
        )
        rollback_priority_ids.intersection_update(
            active.difference(self._passed_vehicle_ids)
        )
        self._rollback_service_priority_vehicle_ids = rollback_priority_ids
        bypass_by_claimant = getattr(
            self, "_bounded_work_conserving_bypass_by_claimant", {}
        )
        self._bounded_work_conserving_bypass_by_claimant = {
            claimant_id: candidate_id
            for claimant_id, candidate_id in bypass_by_claimant.items()
            if claimant_id in active
            and claimant_id not in self._passed_vehicle_ids
            and candidate_id in active
            and candidate_id not in self._passed_vehicle_ids
        }
        bypass_count_by_claimant = getattr(
            self, "_bounded_work_conserving_bypass_count_by_claimant", Counter()
        )
        self._bounded_work_conserving_bypass_count_by_claimant = Counter(
            {
                claimant_id: bypass_count
                for claimant_id, bypass_count in bypass_count_by_claimant.items()
                if claimant_id in active
                and claimant_id not in self._passed_vehicle_ids
            }
        )
        wait_replan_completed_ids = getattr(
            self, "_wait_service_replan_completed_vehicle_ids", set()
        )
        wait_replan_completed_ids.intersection_update(
            active.difference(self._passed_vehicle_ids)
        )
        self._wait_service_replan_completed_vehicle_ids = wait_replan_completed_ids
        self._cohort_replan_deferred_vehicle_ids.intersection_update(
            active.difference(self._passed_vehicle_ids)
        )
        self._provisional_profile_bound_vehicle_ids.intersection_update(
            active.difference(self._passed_vehicle_ids)
        )
        for passages in (
            self._provisional_passages,
            self._transaction_locked_passages,
            self._committed_passages,
        ):
            for vehicle_id in tuple(passages):
                if vehicle_id not in active or vehicle_id in self._passed_vehicle_ids:
                    passages.pop(vehicle_id, None)
                    self._provisional_observed_hdv_ids.pop(vehicle_id, None)
                    self._transaction_observed_hdv_ids.pop(vehicle_id, None)
        for vehicle_id, passage in tuple(self._accepted_passages.items()):
            if vehicle_id not in self._accepted_passages:
                # A leading same-stream rollback may have atomically removed
                # this dependent passage earlier in the snapshot iteration.
                continue
            state = self.state_by_vehicle.get(vehicle_id)
            if state is None or vehicle_id in self._passed_vehicle_ids:
                continue
            irreversible = bool(
                state.inside_target_junction
                or _approach_is_physically_irreversible(
                    state,
                    braking_deceleration_mps2=(
                        self.joint_config.comfortable_deceleration_mps2
                    ),
                )
            )
            if not irreversible:
                # Commitment is a physical state, not a historical flag.  A
                # vehicle that SUMO has stopped outside the junction is again
                # reversible and must be eligible for the next atomic cohort
                # solve; otherwise a missed/late option can own the approach
                # indefinitely while later ICVs keep receiving slots.
                self._committed_passages.pop(vehicle_id, None)
            missed = passage.entry_time < (
                simulation_time
                - self.reservation_manager.config.missed_slot_tolerance_seconds
            )
            if missed and not irreversible:
                self._start_stoppable_replan_hold(
                    vehicle_id, simulation_time=simulation_time
                )
                self._drop_passage(vehicle_id)
                self.v39_expired_slot_rollback_count += 1
                self.v39_expired_slot_rollback_vehicle_ids.add(vehicle_id)
                self._record_v39_rollback(vehicle_id)
                continue
            if irreversible:
                promoted = self._promote_to_transaction_lock(
                    vehicle_id,
                    passage,
                    simulation_time=simulation_time,
                )
                if promoted:
                    self._committed_passages[vehicle_id] = passage
                if promoted and missed:
                    self.v39_irreversible_missed_slot_vehicle_ids.add(vehicle_id)
        self._sync_accepted_passages()

    def _revalidate_transaction_locks(
        self,
        simulation_time: float,
        *,
        fixed_windows: Sequence[ReservationWindow],
    ) -> None:
        """Atomically retain accepted slots or roll them back while stoppable."""

        self._latest_transaction_lock_rollback_count = 0
        tolerance = self.reservation_manager.config.missed_slot_tolerance_seconds
        for vehicle_id, passage in tuple(self._transaction_locked_passages.items()):
            if vehicle_id not in self._transaction_locked_passages:
                continue
            state = self.state_by_vehicle.get(vehicle_id)
            if state is None or vehicle_id in self._passed_vehicle_ids:
                self._drop_passage(vehicle_id)
                continue
            if state.inside_target_junction:
                continue
            request = self.request_manager.get(vehicle_id)
            downstream_blocked = bool(
                request is not None and not request.downstream_available
            )
            missed = passage.entry_time < simulation_time - tolerance
            conflicting_windows = tuple(
                window
                for window in fixed_windows
                if _passage_has_hard_window_conflict(
                    passage,
                    (window,),
                    reservation_manager=self.reservation_manager,
                )
            )
            hard_conflict = bool(conflicting_windows)
            if not (downstream_blocked or missed or hard_conflict):
                continue
            irreversible = _approach_is_physically_irreversible(
                state,
                braking_deceleration_mps2=(
                    self.joint_config.comfortable_deceleration_mps2
                ),
            )
            if irreversible:
                self._committed_passages[vehicle_id] = passage
                continue
            replan_hdv_ids = frozenset(
                window.vehicle_id
                for window in conflicting_windows
                if _is_rolling_native_hdv_window(window)
            )
            rolling_hdv_only = bool(
                replan_hdv_ids
                and len(replan_hdv_ids) == len(conflicting_windows)
                and not downstream_blocked
                and not missed
            )
            native_handoff = bool(
                rolling_hdv_only
                and getattr(
                    self,
                    "_native_no_regret_on_rolling_hdv_rollback",
                    False,
                )
            )
            if native_handoff:
                self._activate_native_no_regret_handoff(vehicle_id)
            else:
                self._start_stoppable_replan_hold(
                    vehicle_id, simulation_time=simulation_time
                )
                # A rolling prediction invalidates the slot, not the vehicle's
                # accumulated service claim.  Preserve the first absolute
                # anchor only for this forecast-driven case; downstream, missed
                # and measured-occupancy failures remain complete aborts.  EFSS
                # is still free to move the replacement later when safety
                # requires it.
                self._drop_passage(
                    vehicle_id,
                    preserve_anchor=rolling_hdv_only,
                )
            if replan_hdv_ids and not native_handoff:
                self._required_replan_hdv_ids[vehicle_id] = replan_hdv_ids
            self.v39_transaction_lock_rollback_count += 1
            self._latest_transaction_lock_rollback_count += 1
            self.v39_transaction_lock_rollback_vehicle_ids.add(vehicle_id)
            self._record_v39_rollback(
                vehicle_id, preserve_service_claim=not native_handoff
            )
        self._sync_accepted_passages()

    def _revalidate_provisional_passages(
        self,
        simulation_time: float,
        *,
        fixed_windows: Sequence[ReservationWindow],
    ) -> None:
        """Rollback a far slot when the latest observed occupancy invalidates it."""

        self._latest_provisional_rollback_count = 0
        tolerance = self.reservation_manager.config.missed_slot_tolerance_seconds
        for vehicle_id, passage in tuple(self._provisional_passages.items()):
            if vehicle_id not in self._provisional_passages:
                continue
            state = self.state_by_vehicle.get(vehicle_id)
            if state is None or vehicle_id in self._passed_vehicle_ids:
                self._drop_passage(vehicle_id)
                continue
            request = self.request_manager.get(vehicle_id)
            downstream_blocked = bool(
                request is not None and not request.downstream_available
            )
            missed = passage.entry_time < simulation_time - tolerance
            observed_soft_hdv = tuple(
                window
                for window in fixed_windows
                if _is_rolling_native_hdv_window(window)
            )
            known_hdv_ids = self._provisional_observed_hdv_ids.get(
                vehicle_id, frozenset()
            )
            near_transaction_boundary = _passage_requires_precommit_revalidation(
                state,
                passage,
                simulation_time=simulation_time,
                control_interval_seconds=self.joint_config.control_interval_seconds,
                immediate_commitment_distance_m=self._transaction_lock_distance_m,
                transaction_lock_horizon_seconds=(
                    self._transaction_lock_horizon_seconds
                ),
                comfortable_deceleration_mps2=(
                    self.joint_config.comfortable_deceleration_mps2
                ),
                maximum_acceleration_mps2=(self.joint_config.maximum_acceleration_mps2),
                stop_line_buffer_m=self.wait_controller.stop_line_buffer,
            )
            revalidation_windows = tuple(
                window
                for window in fixed_windows
                if window not in observed_soft_hdv
                or near_transaction_boundary
                or window.vehicle_id not in known_hdv_ids
            )
            conflicting_windows = tuple(
                window
                for window in revalidation_windows
                if _passage_has_hard_window_conflict(
                    passage,
                    (window,),
                    reservation_manager=self.reservation_manager,
                )
            )
            observed_conflict = bool(conflicting_windows)
            if not (downstream_blocked or missed or observed_conflict):
                self._provisional_observed_hdv_ids[vehicle_id] = frozenset(
                    window.vehicle_id for window in observed_soft_hdv
                )
                continue
            irreversible = bool(
                state.inside_target_junction
                or _approach_is_physically_irreversible(
                    state,
                    braking_deceleration_mps2=(
                        self.joint_config.comfortable_deceleration_mps2
                    ),
                )
            )
            if irreversible:
                promoted = self._promote_to_transaction_lock(
                    vehicle_id,
                    passage,
                    simulation_time=simulation_time,
                )
                if promoted:
                    self._committed_passages[vehicle_id] = passage
                    self.v39_provisional_forced_commit_count += 1
                    self.v39_provisional_forced_commit_vehicle_ids.add(vehicle_id)
                continue
            replan_hdv_ids = frozenset(
                window.vehicle_id
                for window in conflicting_windows
                if _is_rolling_native_hdv_window(window)
            )
            rolling_hdv_only = bool(
                replan_hdv_ids
                and len(replan_hdv_ids) == len(conflicting_windows)
                and not downstream_blocked
                and not missed
            )
            native_handoff = bool(
                rolling_hdv_only
                and getattr(
                    self,
                    "_native_no_regret_on_rolling_hdv_rollback",
                    False,
                )
            )
            if native_handoff:
                self._activate_native_no_regret_handoff(vehicle_id)
            else:
                self._start_stoppable_replan_hold(
                    vehicle_id, simulation_time=simulation_time
                )
                self._drop_passage(
                    vehicle_id,
                    preserve_anchor=rolling_hdv_only,
                )
            if replan_hdv_ids and not native_handoff:
                self._required_replan_hdv_ids[vehicle_id] = replan_hdv_ids
            self.v39_provisional_rollback_count += 1
            self._latest_provisional_rollback_count += 1
            self.v39_provisional_rollback_vehicle_ids.add(vehicle_id)
            self._record_v39_rollback(
                vehicle_id, preserve_service_claim=not native_handoff
            )
        self._sync_accepted_passages()

    def _promote_revalidated_provisional_passages(self, simulation_time: float) -> None:
        for vehicle_id, passage in tuple(self._provisional_passages.items()):
            state = self.state_by_vehicle.get(vehicle_id)
            if state is None:
                continue
            if not self._passage_ready_for_transaction_lock(
                state, passage, simulation_time=simulation_time
            ):
                continue
            promoted = self._promote_to_transaction_lock(
                vehicle_id,
                passage,
                simulation_time=simulation_time,
            )
            if promoted and (
                state.inside_target_junction
                or _approach_is_physically_irreversible(
                    state,
                    braking_deceleration_mps2=(
                        self.joint_config.comfortable_deceleration_mps2
                    ),
                )
            ):
                self._committed_passages[vehicle_id] = passage
        self._sync_accepted_passages()

    def _record_v39_rollback(
        self, vehicle_id: str, *, preserve_service_claim: bool = True
    ) -> None:
        counts = getattr(self, "_rollback_count_by_vehicle", None)
        if counts is None:
            counts = Counter()
            self._rollback_count_by_vehicle = counts
        counts[vehicle_id] += 1
        if not preserve_service_claim:
            return
        priority_ids = getattr(self, "_rollback_service_priority_vehicle_ids", None)
        if priority_ids is None:
            priority_ids = set()
            self._rollback_service_priority_vehicle_ids = priority_ids
        is_new = vehicle_id not in priority_ids
        priority_ids.add(vehicle_id)
        audit_ids = getattr(self, "v39_rollback_service_priority_vehicle_ids", None)
        if audit_ids is None:
            audit_ids = set()
            self.v39_rollback_service_priority_vehicle_ids = audit_ids
        audit_ids.add(vehicle_id)
        self.v39_rollback_service_priority_activation_count = int(
            getattr(self, "v39_rollback_service_priority_activation_count", 0)
        ) + int(is_new)

    def _passage_ready_for_transaction_lock(
        self,
        state: VehicleState,
        passage: PreparedResidualPassage,
        *,
        simulation_time: float,
        profile: ArrivalProfile | None = None,
    ) -> bool:
        if profile is None:
            profile = getattr(self, "_trajectory_profiles", {}).get(state.vehicle_id)
        control_interval = float(
            getattr(
                getattr(self, "timing", None),
                "vehicle_decision_interval",
                0.0,
            )
        )
        return _passage_ready_for_transaction_lock(
            state,
            passage,
            simulation_time=simulation_time,
            immediate_commitment_distance_m=self._transaction_lock_distance_m,
            transaction_lock_horizon_seconds=(self._transaction_lock_horizon_seconds),
            comfortable_deceleration_mps2=(
                self.joint_config.comfortable_deceleration_mps2
            ),
            stop_line_buffer_m=self.wait_controller.stop_line_buffer,
            profile_control_start_time=(
                profile.control_start_time_seconds if profile is not None else None
            ),
            control_interval_seconds=control_interval,
        )

    def _promote_to_transaction_lock(
        self,
        vehicle_id: str,
        passage: PreparedResidualPassage,
        *,
        simulation_time: float | None = None,
    ) -> bool:
        was_provisional = vehicle_id in self._provisional_passages
        profiles = getattr(self, "_trajectory_profiles", {})
        bound_ids = getattr(self, "_provisional_profile_bound_vehicle_ids", set())
        profile = profiles.get(vehicle_id)
        if (
            was_provisional
            and profile is not None
            and vehicle_id not in bound_ids
            and simulation_time is not None
        ):
            state = self.state_by_vehicle.get(vehicle_id)
            rebased = (
                _rebased_provisional_arrival_profile(
                    state,
                    passage,
                    simulation_time=simulation_time,
                    target_speed_mps=profile.target_speed_mps,
                    maximum_acceleration_mps2=(
                        self.trajectory_planner.config.maximum_acceleration_mps2
                    ),
                    comfortable_deceleration_mps2=(
                        self.joint_config.comfortable_deceleration_mps2
                    ),
                    maximum_jerk_mps3=(
                        self.trajectory_planner.config.maximum_jerk_mps3
                    ),
                    maximum_initial_deceleration_mps2=(
                        getattr(
                            self,
                            "_maximum_recoverable_initial_deceleration_mps2",
                            self.joint_config.comfortable_deceleration_mps2,
                        )
                    ),
                )
                if state is not None
                else None
            )
            if rebased is not None:
                profiles[vehicle_id] = rebased
                bound_ids.add(vehicle_id)
                self.v39_provisional_profile_viability_binding_count = (
                    int(
                        getattr(
                            self,
                            "v39_provisional_profile_viability_binding_count",
                            0,
                        )
                    )
                    + 1
                )
                getattr(
                    self,
                    "v39_provisional_profile_viability_binding_vehicle_ids",
                    set(),
                ).add(vehicle_id)
            else:
                # Transaction preparation is atomic: an arrival-time action
                # without an executable trajectory cannot be committed. Keep
                # the provisional occupancy until the caller rolls it back or
                # prepares a fresh slot; never expose a locked slot whose
                # longitudinal controller has different timing semantics.
                self.v39_provisional_profile_rebase_failure_count = (
                    int(
                        getattr(self, "v39_provisional_profile_rebase_failure_count", 0)
                    )
                    + 1
                )
                return False
        getattr(self, "_replan_safe_approach_vehicle_ids", set()).discard(vehicle_id)
        observed_hdv_ids = self._provisional_observed_hdv_ids.get(
            vehicle_id, frozenset()
        )
        if self._provisional_passages.pop(vehicle_id, None) is not None:
            self.v39_provisional_promotion_count += 1
        self._provisional_observed_hdv_ids.pop(vehicle_id, None)
        self._transaction_locked_passages[vehicle_id] = passage
        self._transaction_observed_hdv_ids[vehicle_id] = observed_hdv_ids
        rollback_priority_ids = getattr(
            self, "_rollback_service_priority_vehicle_ids", set()
        )
        if was_provisional and vehicle_id in rollback_priority_ids:
            # Locking one replacement does not repay the delay created by the
            # rollback.  Retain the service deadline through subsequent HDV
            # forecast revisions and clear it only when the vehicle exits (or
            # ownership is atomically handed back to SUMO).
            self.v39_rollback_service_priority_lock_count = (
                int(getattr(self, "v39_rollback_service_priority_lock_count", 0)) + 1
            )
        return True

    def _drop_passage(self, vehicle_id: str, *, preserve_anchor: bool = False) -> None:
        passage = self._accepted_passages.get(vehicle_id)
        same_stream_dependent_ids: set[str] = set()
        transaction_dependent_ids: set[str] = set()
        if passage is not None:
            same_stream_dependent_ids = {
                other_id
                for other_id, other in self._accepted_passages.items()
                if other_id != vehicle_id
                and other_id not in self._committed_passages
                and other.entry_time + 1.0e-9 >= passage.entry_time
                and self.reservation_manager.same_entry_stream(
                    passage.movement_id,
                    passage.lane_id,
                    other.movement_id,
                    other.lane_id,
                )
            }
            rollback_ids = {vehicle_id, *same_stream_dependent_ids}
            changed = True
            while changed:
                changed = False
                for other_id, other in self._accepted_passages.items():
                    if (
                        other_id in rollback_ids
                        or other_id in self._committed_passages
                        or not rollback_ids.intersection(
                            other.transaction_predecessor_ids
                        )
                    ):
                        continue
                    transaction_dependent_ids.add(other_id)
                    rollback_ids.add(other_id)
                    changed = True
        dependent_ids = tuple(
            sorted(
                same_stream_dependent_ids | transaction_dependent_ids,
                key=lambda other_id: (
                    self._accepted_passages[other_id].entry_time,
                    other_id,
                ),
            )
        )
        externally_invalidated = getattr(
            self, "_externally_invalidated_anchor_vehicle_ids", None
        )
        if externally_invalidated is None:
            externally_invalidated = set()
            self._externally_invalidated_anchor_vehicle_ids = externally_invalidated
        for dropped_id in (vehicle_id, *dependent_ids):
            self._provisional_passages.pop(dropped_id, None)
            if not preserve_anchor:
                getattr(self, "_provisional_anchor_entry_times", {}).pop(
                    dropped_id, None
                )
                externally_invalidated.discard(dropped_id)
            else:
                externally_invalidated.add(dropped_id)
            self._provisional_observed_hdv_ids.pop(dropped_id, None)
            self._transaction_observed_hdv_ids.pop(dropped_id, None)
            self._required_replan_hdv_ids.pop(dropped_id, None)
            self._transaction_locked_passages.pop(dropped_id, None)
            self._committed_passages.pop(dropped_id, None)
            self._accepted_passages.pop(dropped_id, None)
            getattr(self, "_trajectory_profiles", {}).pop(dropped_id, None)
            getattr(self, "_provisional_profile_bound_vehicle_ids", set()).discard(
                dropped_id
            )
            getattr(self, "_verified_native_gap_locked_vehicle_ids", set()).discard(
                dropped_id
            )
        if same_stream_dependent_ids:
            self.v39_same_stream_dependency_rollback_count = int(
                getattr(self, "v39_same_stream_dependency_rollback_count", 0)
            ) + len(same_stream_dependent_ids)
            audit_ids = getattr(
                self,
                "v39_same_stream_dependency_rollback_vehicle_ids",
                None,
            )
            if audit_ids is None:
                audit_ids = set()
                self.v39_same_stream_dependency_rollback_vehicle_ids = audit_ids
            audit_ids.update(same_stream_dependent_ids)
        if transaction_dependent_ids:
            self.v39_transaction_dependency_rollback_count = int(
                getattr(self, "v39_transaction_dependency_rollback_count", 0)
            ) + len(transaction_dependent_ids)
            audit_ids = getattr(
                self,
                "v39_transaction_dependency_rollback_vehicle_ids",
                None,
            )
            if audit_ids is None:
                audit_ids = set()
                self.v39_transaction_dependency_rollback_vehicle_ids = audit_ids
            audit_ids.update(transaction_dependent_ids)

    def _activate_native_no_regret_handoff(
        self,
        vehicle_id: str,
        *,
        replan_conflicting_icvs: bool = False,
        grant_priority: bool = False,
    ) -> None:
        """Atomically end an unstable option and restore native right-of-way.

        A route-resolution handoff can occur while another ICV still carries a
        provisional crossing window that conflicts with the vehicle being
        handed off.  In that case the conflicting approach window is revoked
        in the same transaction and marked mandatory for the next graph solve;
        otherwise SUMO may let both vehicles reach the conflict point under
        two independent native decisions.
        """

        passage = self._accepted_passages.get(vehicle_id)
        conflicting_ids: list[str] = []
        if replan_conflicting_icvs and passage is not None:
            for other_id, other in tuple(self._accepted_passages.items()):
                if other_id == vehicle_id:
                    continue
                other_state = self.state_by_vehicle.get(other_id)
                if other_state is None or other_state.inside_target_junction:
                    continue
                if self.reservation_manager.same_entry_stream(
                    passage.movement_id,
                    passage.lane_id,
                    other.movement_id,
                    other.lane_id,
                ) or self.reservation_manager.movements_conflict(
                    passage.movement_id, other.movement_id
                ):
                    conflicting_ids.append(other_id)
        for other_id in conflicting_ids:
            self._drop_passage(other_id, preserve_anchor=False)
            self._v39_route_lane_replan_required_vehicle_ids.add(other_id)
        self._drop_passage(vehicle_id)
        getattr(self, "_rollback_service_priority_vehicle_ids", set()).discard(
            vehicle_id
        )
        self._replan_hold_until_by_vehicle.pop(vehicle_id, None)
        getattr(self, "_replan_safe_approach_vehicle_ids", set()).discard(vehicle_id)
        native_ids = getattr(self, "_native_no_regret_vehicle_ids", None)
        if native_ids is None:
            native_ids = set()
            self._native_no_regret_vehicle_ids = native_ids
        audit_ids = getattr(self, "v39_native_no_regret_fallback_vehicle_ids", None)
        if audit_ids is None:
            audit_ids = set()
            self.v39_native_no_regret_fallback_vehicle_ids = audit_ids
        is_new = vehicle_id not in audit_ids
        native_ids.add(vehicle_id)
        audit_ids.add(vehicle_id)
        if grant_priority:
            self._v39_native_no_regret_priority_vehicle_ids.add(vehicle_id)
        self.v39_native_no_regret_fallback_count = int(
            getattr(self, "v39_native_no_regret_fallback_count", 0)
        ) + int(is_new)

    def _starvation_native_handoff_atomically_allowed(self, vehicle_id: str) -> bool:
        """Reject fallback if it would revoke an irreversible ICV contract."""

        passage = self._accepted_passages.get(vehicle_id)
        if passage is None:
            return False
        for other_id, other in self._accepted_passages.items():
            if other_id == vehicle_id:
                continue
            if not (
                self.reservation_manager.same_entry_stream(
                    passage.movement_id,
                    passage.lane_id,
                    other.movement_id,
                    other.lane_id,
                )
                or self.reservation_manager.movements_conflict(
                    passage.movement_id, other.movement_id
                )
            ):
                continue
            other_state = self.state_by_vehicle.get(other_id)
            if (
                other_id in self._transaction_locked_passages
                or other_id in self._committed_passages
                or (other_state is not None and other_state.inside_target_junction)
            ):
                return False
        return True

    def _start_stoppable_replan_hold(
        self, vehicle_id: str, *, simulation_time: float
    ) -> None:
        state = self.state_by_vehicle.get(vehicle_id)
        if (
            state is None
            or state.inside_target_junction
            or _approach_is_physically_irreversible(
                state,
                braking_deceleration_mps2=(
                    self.joint_config.comfortable_deceleration_mps2
                ),
            )
        ):
            return
        self._replan_hold_until_by_vehicle[vehicle_id] = max(
            self._replan_hold_until_by_vehicle.get(vehicle_id, -math.inf),
            float(simulation_time) + self._stoppable_replan_hold_seconds,
        )
        safe_approach_ids = getattr(self, "_replan_safe_approach_vehicle_ids", None)
        if safe_approach_ids is None:
            safe_approach_ids = set()
            self._replan_safe_approach_vehicle_ids = safe_approach_ids
        safe_approach_ids.add(vehicle_id)

    def _sync_accepted_passages(self) -> None:
        self._provisional_observed_hdv_ids = {
            vehicle_id: ids
            for vehicle_id, ids in self._provisional_observed_hdv_ids.items()
            if vehicle_id in self._provisional_passages
        }
        self._transaction_observed_hdv_ids = {
            vehicle_id: ids
            for vehicle_id, ids in self._transaction_observed_hdv_ids.items()
            if vehicle_id in self._transaction_locked_passages
            or vehicle_id in self._committed_passages
        }
        self._accepted_passages = {
            **self._provisional_passages,
            **self._transaction_locked_passages,
            **self._committed_passages,
        }
        self._trajectory_profiles = {
            vehicle_id: profile
            for vehicle_id, profile in getattr(self, "_trajectory_profiles", {}).items()
            if vehicle_id in self._accepted_passages
        }
        bound_profile_ids = getattr(
            self, "_provisional_profile_bound_vehicle_ids", set()
        )
        bound_profile_ids.intersection_update(self._accepted_passages)
        self._provisional_profile_bound_vehicle_ids = bound_profile_ids
        verified_gap_ids = getattr(
            self, "_verified_native_gap_locked_vehicle_ids", None
        )
        if verified_gap_ids is None:
            verified_gap_ids = set()
            self._verified_native_gap_locked_vehicle_ids = verified_gap_ids
        verified_gap_ids.intersection_update(self._accepted_passages)
        anchor_entry_times = getattr(self, "_provisional_anchor_entry_times", {})
        active_vehicle_ids = set(getattr(self, "state_by_vehicle", {}))
        self._provisional_anchor_entry_times = {
            vehicle_id: entry_time
            for vehicle_id, entry_time in anchor_entry_times.items()
            if vehicle_id in active_vehicle_ids
            and vehicle_id not in self._passed_vehicle_ids
            and vehicle_id not in self._native_no_regret_vehicle_ids
        }

    def _with_reserved_windows(
        self,
        dynamic_fixed: Sequence[ReservationWindow],
        *,
        excluded_provisional_vehicle_ids: AbstractSet[str] = frozenset(),
    ) -> tuple[ReservationWindow, ...]:
        windows = list(dynamic_fixed)
        reserved_passages = {
            **{
                vehicle_id: passage
                for vehicle_id, passage in self._provisional_passages.items()
                if vehicle_id not in excluded_provisional_vehicle_ids
            },
            **{
                vehicle_id: passage
                for vehicle_id, passage in self._transaction_locked_passages.items()
                if vehicle_id not in excluded_provisional_vehicle_ids
            },
        }
        windows.extend(
            passage.as_window()
            for vehicle_id, passage in reserved_passages.items()
            if vehicle_id not in self._committed_passages
        )
        by_id = {window.vehicle_id: window for window in windows}
        return tuple(
            sorted(
                by_id.values(),
                key=lambda item: (item.entry_time, item.vehicle_id),
            )
        )

    def _request_natural_window_conflicts_provisional(
        self,
        request: ICVRequest,
        passage: PreparedResidualPassage,
        *,
        simulation_time: float,
    ) -> bool:
        natural_entry = max(
            float(simulation_time),
            float(request.estimated_arrival_time),
        )
        natural_window = ReservationWindow(
            vehicle_id=request.vehicle_id,
            movement_id=request.movement_id,
            lane_id=request.lane_id,
            entry_time=natural_entry,
            exit_time=natural_entry + self.joint_config.traversal_seconds,
            natural_entry_time=natural_entry,
            predicted_entry_speed_mps=max(0.0, float(request.speed)),
            source="v39_new_candidate_natural_arrival",
        )
        return _passage_has_hard_window_conflict(
            passage,
            (natural_window,),
            reservation_manager=self.reservation_manager,
        )

    def _annotate_cleared_internal_pairs(
        self,
        occupancies: Sequence[ReservationWindow],
        *,
        requests: Sequence[ICVRequest],
        libsumo: Any | None,
    ) -> list[ReservationWindow]:
        """Release only lane-resolved conflict points already physically clear.

        A slow vehicle inside the junction retains a conservative unioned hard
        occupancy.  That union must not, however, behave like an all-red phase
        for an ICV whose concrete shared point is behind the internal vehicle's
        rear bumper.  The inherited SUMO-geometry check is fail-closed: missing
        lane/path/length evidence leaves the pair blocking.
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
                self.v39_cleared_internal_pair_nonblocking_step_count += len(
                    cleared_ids
                )
                self.v39_cleared_internal_pair_nonblocking_pairs.update(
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

    def _fixed_occupancies(
        self,
        simulation_time: float,
        *,
        native_hdv_yield_pairs: AbstractSet[tuple[str, str]] = frozenset(),
        exact_hdv_yield_pairs: AbstractSet[tuple[str, str]] = frozenset(),
        movement_entry_speed_caps: Mapping[str, float] | None = None,
        libsumo: Any | None = None,
        requests: Sequence[ICVRequest] = (),
    ) -> tuple[ReservationWindow, ...]:
        windows: list[ReservationWindow] = []
        horizon_end = simulation_time + self.joint_config.planning_horizon_seconds
        for state in self.state_by_vehicle.values():
            native_no_regret_icv = bool(
                state.vehicle_type == "ICV"
                and state.vehicle_id in self._native_no_regret_vehicle_ids
            )
            if (
                state.vehicle_type == "ICV"
                and not state.inside_target_junction
                and not native_no_regret_icv
            ):
                continue
            if (
                state.vehicle_id in self._committed_passages
                and not state.inside_target_junction
            ):
                continue
            if not (
                state.inside_target_junction
                or _inside_control_zone(state, self.movement_map, self.rule_config)
            ):
                continue
            distance = max(0.0, float(state.distance_to_stop_line or 0.0))
            if state.inside_target_junction:
                window = _observed_internal_occupancy_window(
                    state,
                    movement_map=self.movement_map,
                    first_inside_time=self._inside_since_by_vehicle.get(
                        state.vehicle_id, simulation_time
                    ),
                    entry_speed_mps=self._inside_entry_speed_by_vehicle.get(
                        state.vehicle_id, max(0.0, float(state.speed))
                    ),
                    simulation_time=simulation_time,
                    traversal_seconds=self.joint_config.traversal_seconds,
                    control_interval=self.timing.vehicle_decision_interval,
                    maximum_acceleration_mps2=(
                        self.joint_config.maximum_acceleration_mps2
                    ),
                    committed_passage=self._accepted_passages.get(state.vehicle_id),
                )
                if state.vehicle_type == "HDV":
                    request_by_id = {
                        request.vehicle_id: request for request in requests
                    }
                    candidate_icv_ids = {
                        icv_id
                        for hdv_id, icv_id in native_hdv_yield_pairs
                        if hdv_id == state.vehicle_id and icv_id in request_by_id
                    }
                    pair_occupancies = {
                        icv_id: self._inside_pair_fixed_conflict_occupancies(
                            request=request_by_id[icv_id],
                            other=state,
                            libsumo=libsumo,
                        )
                        for icv_id in candidate_icv_ids
                    }
                    conflict_rows = self.conflict_matrix.get(
                        "matrix", self.conflict_matrix
                    )
                    pair_has_downstream_merge = {
                        icv_id: bool(
                            conflict_rows.get(request_by_id[icv_id].movement_id, {})
                            .get(state.movement_id, {})
                            .get("geometry_evidence", {})
                            .get("merge_points", ())
                        )
                        for icv_id in candidate_icv_ids
                    }
                    nonblocking = _inside_hdv_priority_nonblocking_icv_ids(
                        hdv_id=state.vehicle_id,
                        native_hdv_yield_pairs=native_hdv_yield_pairs,
                        exact_hdv_yield_pairs=exact_hdv_yield_pairs,
                        pair_conflict_occupancies=pair_occupancies,
                        pair_has_downstream_merge=pair_has_downstream_merge,
                        control_interval_seconds=(
                            self.timing.vehicle_decision_interval
                        ),
                    )
                    if nonblocking:
                        window = replace(
                            window,
                            nonblocking_vehicle_ids=(
                                window.nonblocking_vehicle_ids | nonblocking
                            ),
                        )
                        pairs = {(state.vehicle_id, icv_id) for icv_id in nonblocking}
                        self.v39_inside_hdv_priority_nonblocking_pair_step_count += len(
                            pairs
                        )
                        self.v39_inside_hdv_priority_nonblocking_pairs.update(pairs)
                windows.append(window)
                continue
            current_speed = max(0.0, float(state.speed))
            entry_offset = distance / max(0.5, current_speed)
            entry_speed = current_speed
            movement_cap = (movement_entry_speed_caps or {}).get(state.movement_id)
            if movement_cap is not None:
                entry_offset, entry_speed = _native_hdv_stopline_prediction(
                    distance_m=distance,
                    current_speed_mps=current_speed,
                    movement_speed_cap_mps=float(movement_cap),
                    comfortable_deceleration_mps2=float(
                        self.rule_config.get("integration", {}).get(
                            "hdv_comfortable_deceleration", 4.2
                        )
                    ),
                )
            entry = simulation_time + entry_offset
            if entry > horizon_end:
                continue
            exit_time = entry + self.joint_config.traversal_seconds
            blocks_until_clear = False
            source = (
                _NATIVE_NO_REGRET_ICV_SOURCE
                if native_no_regret_icv
                else "sumo_native_hdv_approach_prediction"
            )
            if native_no_regret_icv:
                # Control ownership has transferred to SUMO, but occupancy
                # ownership must remain atomic.  Omitting this approach from
                # the ST graph lets a managed ICV receive a conflicting slot;
                # the live shield then stops that ICV while SUMO stops the
                # handed-off one, creating a cross-domain deadlock.
                self.v39_native_no_regret_occupancy_step_count += 1
                self.v39_native_no_regret_occupancy_vehicle_ids.add(state.vehicle_id)
            static_geometry_lane_id = _approach_geometry_lane_id(
                self.movement_map,
                movement_id=state.movement_id,
                lane_id=state.lane_id,
            )
            geometry_lane_id = static_geometry_lane_id
            if state.vehicle_type == "HDV" and not geometry_lane_id:
                geometry_lane_id = _sumo_approach_geometry_lane_id(
                    libsumo,
                    self.movement_map,
                    vehicle_id=state.vehicle_id,
                    movement_id=state.movement_id,
                    lane_id=state.lane_id,
                )
                if geometry_lane_id:
                    self.v39_sumo_upstream_hdv_geometry_lane_resolution_count += 1
                    self.v39_sumo_upstream_hdv_geometry_lane_resolution_vehicle_ids.add(
                        state.vehicle_id
                    )
            windows.append(
                ReservationWindow(
                    vehicle_id=state.vehicle_id,
                    movement_id=state.movement_id,
                    lane_id=state.lane_id,
                    entry_time=entry,
                    exit_time=exit_time,
                    natural_entry_time=entry,
                    source=source,
                    nonblocking_vehicle_ids=frozenset(
                        icv_id
                        for hdv_id, icv_id in native_hdv_yield_pairs
                        if hdv_id == state.vehicle_id
                        and not state.inside_target_junction
                    ),
                    blocks_until_vehicle_clears=blocks_until_clear,
                    predicted_entry_speed_mps=entry_speed,
                    geometry_lane_id=geometry_lane_id,
                )
            )
        windows.extend(self._committed_reservation_windows(simulation_time))
        # Same-lane HDVs are longitudinal leaders, not crossing blockers.  Add
        # the physically following ICVs to the HDV window's nonblocking set so
        # a rolling ETA update cannot revoke their slot.  SUMO still owns the
        # actual car-following gap on that lane.
        state_by_id = self.state_by_vehicle
        windows = [
            replace(
                window,
                nonblocking_vehicle_ids=(
                    frozenset(window.nonblocking_vehicle_ids)
                    | _same_lane_following_icv_ids(
                        state_by_id,
                        state_by_id[window.vehicle_id],
                    )
                ),
            )
            if (
                _is_rolling_native_hdv_window(window)
                and window.vehicle_id in state_by_id
            )
            else window
            for window in windows
        ]
        windows = self._annotate_cleared_internal_pairs(
            windows,
            requests=requests,
            libsumo=libsumo,
        )
        by_id = {window.vehicle_id: window for window in windows}
        return tuple(
            sorted(
                by_id.values(),
                key=lambda item: (item.entry_time, item.vehicle_id),
            )
        )

    def _handoff_isolated_requests_to_native(
        self,
        requests: Sequence[ICVRequest],
        *,
        hard_fixed: Sequence[ReservationWindow],
        native_priority: _NativeHDVPriorityRelations,
        simulation_time: float,
    ) -> frozenset[str]:
        """Return conflict-free, upstream requests to SUMO.

        The learned policy owns conflict-local coordination.  An isolated ICV
        with a naturally safe crossing should keep SUMO's native trajectory;
        turning it into an S-curve reservation only adds delay and can create
        a cross-domain queue.  Requests at a fairness/commitment boundary or
        with a confirmed HDV/ICV conflict remain in the learned cohort.
        """

        # Under learned ICV authority, every ICV in the roadside sensing zone
        # is an Actor/EFSS decision variable.  This helper is retained for the
        # legacy conflict-local mode; applying it here would silently transfer
        # isolated ICVs to SUMO at the zone boundary and can strand them behind
        # a continuous HDV priority stream.
        if getattr(self, "_learned_icv_authority_enabled", False) and not getattr(
            self, "_conflict_local_execution_enabled", False
        ):
            return frozenset()

        request_list = tuple(
            request
            for request in requests
            if request.downstream_available
            and not request.inside_conflict_zone
            and request.vehicle_id not in self._accepted_passages
            and request.vehicle_id not in self._native_no_regret_vehicle_ids
        )
        if not request_list:
            return frozenset()

        def natural_window(request: ICVRequest) -> ReservationWindow:
            entry = max(float(simulation_time), float(request.estimated_arrival_time))
            return ReservationWindow(
                vehicle_id=request.vehicle_id,
                movement_id=request.movement_id,
                lane_id=request.lane_id,
                entry_time=entry,
                exit_time=entry + self.joint_config.traversal_seconds,
                natural_entry_time=entry,
                source="v39_isolated_native_candidate",
                predicted_entry_speed_mps=max(0.5, float(request.speed)),
            )

        candidate_windows = {
            request.vehicle_id: natural_window(request) for request in request_list
        }
        statutory_icv_ids = {
            str(icv_id) for _hdv_id, icv_id in native_priority.icv_yield_pairs
        }
        keep: set[str] = set()
        protection_age = float(self.joint_config.service_order_protection_age_seconds)
        for request in request_list:
            vehicle_id = request.vehicle_id
            service_age = request.service_age_at(simulation_time)
            if (
                service_age + 1.0e-9 >= protection_age
                or request.waiting_time + 1.0e-9 >= protection_age
                or request.distance_to_stop_line + 1.0e-9
                <= self._v39_priority_commitment_distance_m
                or (
                    vehicle_id in statutory_icv_ids
                    and not self._conflict_local_execution_enabled
                )
                or vehicle_id in self._v39_route_lane_replan_required_vehicle_ids
                or vehicle_id
                in getattr(self, "_v39_coordination_required_vehicle_ids", set())
            ):
                keep.add(vehicle_id)
                continue
            candidate = candidate_windows[vehicle_id]
            has_conflict = any(
                other.vehicle_id != vehicle_id
                and (
                    self.reservation_manager.same_entry_stream(
                        candidate.movement_id,
                        candidate.lane_id,
                        other.movement_id,
                        other.lane_id,
                    )
                    or (
                        self.reservation_manager.movements_conflict(
                            candidate.movement_id, other.movement_id
                        )
                        and not self.reservation_manager.windows_have_safe_pet(
                            candidate,
                            candidate_windows[other.vehicle_id],
                        )
                    )
                )
                for other in request_list
            )
            if not has_conflict:
                has_conflict = any(
                    not self.reservation_manager.windows_have_safe_pet(
                        candidate, blocker
                    )
                    for blocker in hard_fixed
                    if blocker.vehicle_id != vehicle_id
                    and not (
                        self._conflict_local_execution_enabled
                        and self.vehicle_types.get(blocker.vehicle_id) == "HDV"
                    )
                )
            if has_conflict:
                keep.add(vehicle_id)

        handoff = frozenset(
            request.vehicle_id
            for request in request_list
            if request.vehicle_id not in keep
        )
        for vehicle_id in sorted(handoff):
            self._activate_native_no_regret_handoff(vehicle_id)
        self.v39_isolated_native_handoff_count += len(handoff)
        self.v39_isolated_native_handoff_vehicle_ids.update(handoff)
        return handoff

    def _coordination_required_request_ids(
        self,
        requests: Sequence[ICVRequest],
        *,
        simulation_time: float,
        observed_occupancies: Sequence[ReservationWindow] = (),
    ) -> frozenset[str]:
        """Identify the conflict-local actions that must reach the executor.

        When learned ICV authority is enabled, every request in the configured
        roadside zone participates in the Actor/EFSS transaction.  Otherwise,
        native handoff remains a free-flow optimization and only an ICV conflict
        or accumulated service debt reactivates learned ownership.  Rolling HDV
        predictions always remain model/risk observations and EFSS precedence
        inputs; HDV longitudinal control itself stays with SUMO.
        """

        now = float(simulation_time)
        if not math.isfinite(now) or now < 0.0:
            raise ValueError("v39 coordination time must be finite and non-negative.")
        del observed_occupancies
        threshold = float(self._native_no_regret_reactivation_distance_m)
        protection_age = float(
            getattr(self.joint_config, "service_order_protection_age_seconds", 4.0)
        )
        request_list = tuple(
            request
            for request in requests
            if not request.inside_conflict_zone
            and request.downstream_available
            and request.distance_to_stop_line <= threshold + 1.0e-9
        )
        if not request_list:
            return frozenset()
        if getattr(self, "_learned_icv_authority_enabled", False) and not getattr(
            self, "_conflict_local_execution_enabled", False
        ):
            return frozenset(request.vehicle_id for request in request_list)

        def natural_window(request: ICVRequest) -> ReservationWindow:
            entry = max(now, float(request.estimated_arrival_time))
            return ReservationWindow(
                vehicle_id=request.vehicle_id,
                movement_id=request.movement_id,
                lane_id=request.lane_id,
                entry_time=entry,
                exit_time=entry + self.joint_config.traversal_seconds,
                natural_entry_time=entry,
                source="v39_coordination_required_candidate",
                predicted_entry_speed_mps=max(0.5, float(request.speed)),
            )

        candidates = {
            request.vehicle_id: natural_window(request) for request in request_list
        }
        required: set[str] = set()
        for request in request_list:
            candidate = candidates[request.vehicle_id]
            service_debt = bool(
                request.waiting_time + 1.0e-9 >= protection_age
                or (
                    request.speed <= 0.5 + 1.0e-9
                    and request.service_age_at(now) + 1.0e-9 >= protection_age
                )
            )
            icv_conflict = any(
                other.vehicle_id != request.vehicle_id
                and not self.reservation_manager.same_entry_stream(
                    candidate.movement_id,
                    candidate.lane_id,
                    other.movement_id,
                    other.lane_id,
                )
                and self.reservation_manager.movements_conflict(
                    candidate.movement_id, other.movement_id
                )
                and not self.reservation_manager.windows_have_safe_pet(
                    candidate, candidates[other.vehicle_id]
                )
                for other in request_list
            )
            if service_debt or icv_conflict:
                required.add(request.vehicle_id)
        return frozenset(required)

    def _reactivate_imminent_native_handoffs(
        self,
        requests: Sequence[ICVRequest],
        *,
        simulation_time: float,
        hard_fixed: Sequence[ReservationWindow] = (),
        required_vehicle_ids: AbstractSet[str] | None = None,
    ) -> frozenset[str]:
        """Return conflict-local native handoffs to the learned cohort.

        ``_native_no_regret_vehicle_ids`` represents actuator ownership, not a
        permanent vehicle class.  Keeping an ID in that set forever silently
        bypasses the roadside Actor for the rest of the approach.  Re-entry is
        allowed only before the vehicle becomes physically irreversible *and*
        when the current scene contains a genuine ICV-ICV scheduling conflict.
        A rolling HDV forecast is deliberately not a reactivation trigger:
        HDVs remain under SUMO's native right-of-way arbiter, and reclaiming an
        ICV for an HDV-only forecast would turn that forecast into an implicit
        red phase.  A conflict-free vehicle must stay with SUMO; handing it to
        an S-curve/reservation executor near the line adds delay without a
        coordination benefit.  SUMO remains the owner of an already-committed
        or inside-junction vehicle.
        """

        threshold = float(self._native_no_regret_reactivation_distance_m)
        request_by_id = {
            request.vehicle_id: request
            for request in requests
            if request.vehicle_id in self._native_no_regret_vehicle_ids
            and not request.inside_conflict_zone
        }
        if not request_by_id:
            return frozenset()

        def natural_window(request: ICVRequest) -> ReservationWindow:
            entry = max(float(simulation_time), float(request.estimated_arrival_time))
            return ReservationWindow(
                vehicle_id=request.vehicle_id,
                movement_id=request.movement_id,
                lane_id=request.lane_id,
                entry_time=entry,
                exit_time=entry + self.joint_config.traversal_seconds,
                natural_entry_time=entry,
                source="v39_native_reactivation_candidate",
                predicted_entry_speed_mps=max(0.5, float(request.speed)),
            )

        candidate_windows = {
            request.vehicle_id: natural_window(request)
            for request in requests
            if not request.inside_conflict_zone
        }

        def has_coordination_conflict(request: ICVRequest) -> bool:
            candidate = candidate_windows.get(request.vehicle_id)
            if candidate is None:
                return False
            for other in requests:
                if other.vehicle_id == request.vehicle_id or other.inside_conflict_zone:
                    continue
                other_window = candidate_windows.get(other.vehicle_id)
                if other_window is None:
                    continue
                if self.reservation_manager.movements_conflict(
                    candidate.movement_id, other.movement_id
                ) and not self.reservation_manager.windows_have_safe_pet(
                    candidate, other_window
                ):
                    return True
            # ``hard_fixed`` contains measured/forecast HDV occupancies as
            # well as native ICV handoffs.  HDV-only conflicts are intentionally
            # left to SUMO; an ICV-ICV conflict is already visible in
            # ``requests`` above and is the only learned reactivation trigger.
            return False

        reactivated: set[str] = set()
        for vehicle_id, request in request_by_id.items():
            if vehicle_id in getattr(
                self, "_starvation_native_handoff_vehicle_ids", set()
            ) or vehicle_id in getattr(
                self, "_explicit_open_native_capture_vehicle_ids", set()
            ) or vehicle_id in getattr(
                self,
                "_v39_monotonic_open_slot_lane_handoff_vehicle_ids",
                set(),
            ) or vehicle_id in getattr(
                self,
                "_v39_monotonic_native_gap_emergency_handoff_vehicle_ids",
                set(),
            ):
                continue
            state = self.state_by_vehicle.get(vehicle_id)
            if state is None or state.inside_target_junction:
                continue
            if _approach_is_physically_irreversible(
                state,
                braking_deceleration_mps2=(
                    self.joint_config.comfortable_deceleration_mps2
                ),
            ):
                continue
            if request.distance_to_stop_line > threshold + 1.0e-9:
                continue
            coordination_required = (
                has_coordination_conflict(request)
                if required_vehicle_ids is None
                else request.vehicle_id in required_vehicle_ids
            )
            if not coordination_required:
                # Preserve native free-flow ownership.  The previous
                # distance-only rule repeatedly toggled these vehicles back
                # into and out of the learned cohort every roadside tick.
                continue
            self._native_no_regret_vehicle_ids.discard(vehicle_id)
            self._v39_native_no_regret_priority_vehicle_ids.discard(vehicle_id)
            reactivated.add(vehicle_id)
        if reactivated:
            self.v39_native_no_regret_reactivation_count += len(reactivated)
            self.v39_native_no_regret_reactivation_vehicle_ids.update(reactivated)
        return frozenset(sorted(reactivated))

    def _committed_reservation_windows(
        self, simulation_time: float
    ) -> tuple[ReservationWindow, ...]:
        tolerance = self.reservation_manager.config.missed_slot_tolerance_seconds
        windows: list[ReservationWindow] = []
        for passage in self._committed_passages.values():
            state = self.state_by_vehicle.get(passage.vehicle_id)
            if state is not None and state.inside_target_junction:
                # Live internal occupancy is emitted by _fixed_occupancies with
                # measured lane geometry; retaining the stale approach passage
                # here would create a duplicate full-junction blocker.
                continue
            window = passage.as_window()
            if passage.entry_time < simulation_time - tolerance:
                window = replace(
                    window,
                    entry_time=simulation_time,
                    exit_time=(simulation_time + self.joint_config.traversal_seconds),
                    natural_entry_time=simulation_time,
                    source="v39_irreversible_missed_commitment",
                    blocks_until_vehicle_clears=True,
                )
            windows.append(window)
        return tuple(windows)

    def _guidance(self, simulation_time: float, scene: Any) -> VLMGuidance:
        if self.vlm_guidance_provider is None:
            return VLMGuidance()
        selector = getattr(self.vlm_guidance_provider, "select", None)
        if callable(selector):
            value = selector(simulation_time=simulation_time, scene=scene)
        elif callable(self.vlm_guidance_provider):
            # EpisodeVLMGuidanceCoordinator is a callable context provider,
            # while legacy v39 providers expose ``select``. Accept both at the
            # boundary so the slow System-2 contract is shared by training,
            # shadow, and online runtimes.
            value = self.vlm_guidance_provider(
                SimpleNamespace(
                    simulation_time=float(simulation_time),
                    vehicle_states=tuple(self.state_by_vehicle.values()),
                    candidates=(),
                    current_phase_id="v39_model_driven",
                    clearance_required=False,
                    scene=scene,
                )
            )
        else:
            raise TypeError("v39 VLM provider must expose select() or be callable.")
        if not isinstance(value, VLMGuidance):
            raise TypeError("v39 VLM provider must return VLMGuidance.")
        return value

    def _diffusion_risk(
        self, simulation_time: float, scene: Any
    ) -> Mapping[str, Any] | None:
        if self.diffusion_risk_provider is None:
            return None
        updater = getattr(self.diffusion_risk_provider, "update", None)
        if callable(updater):
            updater(tuple(self.state_by_vehicle.values()))
        return self.diffusion_risk_provider.predict(
            simulation_time=simulation_time, scene=scene
        )

    def _minimum_schedule_pet(self) -> float | None:
        if self._latest_commit is None:
            return None
        windows = [
            *(passage.as_window() for passage in self._latest_commit.passages),
            *self._latest_fixed_windows,
        ]
        minimum: float | None = None
        for index, left in enumerate(windows):
            for right in windows[index + 1 :]:
                if (
                    left.vehicle_id in right.nonblocking_vehicle_ids
                    or right.vehicle_id in left.nonblocking_vehicle_ids
                ):
                    continue
                if not self.reservation_manager.movements_conflict(
                    left.movement_id, right.movement_id
                ):
                    continue
                for (
                    left_interval,
                    right_interval,
                ) in self.reservation_manager.pair_conflict_intervals(left, right):
                    if left_interval[1] <= right_interval[0]:
                        value = right_interval[0] - left_interval[1]
                    elif right_interval[1] <= left_interval[0]:
                        value = left_interval[0] - right_interval[1]
                    else:
                        value = 0.0
                    minimum = value if minimum is None else min(minimum, value)
        return minimum

    def _live_conflict_time_gap(
        self,
        state: VehicleState,
        passage: PreparedResidualPassage,
        simulation_time: float,
    ) -> float | None:
        """Return a stop-line gap only for conflicts outside the atomic ST plan."""

        ego_distance = max(0.0, float(state.distance_to_stop_line or 0.0))
        ego_eta = ego_distance / max(0.5, state.speed)
        candidate_window = passage.as_window()
        minimum: float | None = None
        minimum_vehicle_ids: list[str] = []
        configured_detection_distance = getattr(self, "rule_config", {}).get(
            "request", {}
        ).get("control_zone_distance", math.inf)
        try:
            detection_distance = float(configured_detection_distance)
        except (TypeError, ValueError):
            detection_distance = math.inf
        if not math.isfinite(detection_distance) or detection_distance <= 0.0:
            detection_distance = math.inf
        for other in self.state_by_vehicle.values():
            if other.vehicle_id == state.vehicle_id:
                continue
            if other.vehicle_id in getattr(self, "_passed_vehicle_ids", frozenset()):
                continue
            if getattr(
                other, "edge_id", None
            ) is not None and _is_outgoing_or_past_target(other, self.movement_map):
                # SUMO keeps a vehicle observable after it has entered the
                # outgoing edge.  Its distance-to-stop-line is then None,
                # which previously collapsed to zero and created a permanent
                # false TTC conflict for an approaching ICV.
                continue
            if not other.inside_target_junction:
                other_distance = getattr(other, "distance_to_stop_line", None)
                if other_distance is not None:
                    try:
                        if (
                            math.isfinite(float(other_distance))
                            and float(other_distance) > detection_distance + 1.0e-9
                        ):
                            # Vehicles outside the roadside sensing zone remain
                            # future observations; they cannot veto a current
                            # slot through a movement-level ETA surrogate.
                            continue
                    except (TypeError, ValueError):
                        pass
            if not self.reservation_manager.movements_conflict(
                state.movement_id, other.movement_id
            ):
                continue
            if (
                getattr(other, "vehicle_type", "") == "HDV"
                and not other.inside_target_junction
                and (other.vehicle_id, state.vehicle_id)
                in getattr(self, "_latest_native_hdv_yield_pairs", frozenset())
            ):
                # SUMO's pair-local response bits (or the verified static
                # request matrix before those bits are observable) require
                # this approaching HDV to yield to the ICV. A stop-line ETA
                # difference is not a collision TTC for that legal relation;
                # braking the priority vehicle recreates the very conflict
                # SUMO is already resolving. Internal occupancies remain
                # fail-closed and are checked by the point-level ST contract.
                continue
            if (
                getattr(other, "vehicle_type", "") == "ICV"
                and not other.inside_target_junction
                and other.vehicle_id
                in getattr(self, "_replan_safe_approach_vehicle_ids", set())
            ):
                # A rolled-back ICV enters this set only while it is still
                # physically stoppable; the actuator then retains an explicit
                # kinematic WAIT until a replacement transaction is installed.
                # Treating its unconstrained stop-line ETA as a second TTC
                # veto makes both the accepted vehicle and its controlled
                # yielder stop, contradicting the roadside ownership state.
                # Internal vehicles never use this exemption, and the normal
                # hard-window/PET checks resume as soon as a new passage is
                # committed for the yielding ICV.
                continue
            other_passage = self._accepted_passages.get(other.vehicle_id)
            other_window = (
                other_passage.as_window() if other_passage is not None else None
            )
            if other_window is None:
                other_window = next(
                    (
                        window
                        for window in self._latest_fixed_windows
                        if window.vehicle_id == other.vehicle_id
                    ),
                    None,
                )
            if other_window is None:
                other_window = next(
                    (
                        window
                        for window in getattr(self, "_latest_soft_hdv_windows", ())
                        if window.vehicle_id == other.vehicle_id
                    ),
                    None,
                )
            if other_window is not None and (
                state.vehicle_id in other_window.nonblocking_vehicle_ids
                or other.vehicle_id in candidate_window.nonblocking_vehicle_ids
            ):
                # The same pair-local evidence was already validated when the
                # atomic ST transaction was prepared: either SUMO opened the
                # current approach gap or concrete lane geometry proved the
                # internal vehicle had cleared this ICV's shared point.  A
                # second movement-level ETA check must not contradict it.
                continue
            if (
                other_window is not None
                and self.reservation_manager.windows_have_safe_pet(
                    candidate_window,
                    other_window,
                    minimum_pet=1.5,
                )
            ):
                # The 2.7 s reservation margin is a planning preference.  The
                # independent 1.5 s point-level floor is the final Shield. Once
                # the ST intervals pass that floor, a stop-line ETA difference
                # is not a collision TTC. For an internal HDV this permits a
                # smooth approach only: the priority-override gate separately
                # retains SUMO's native authority until measured pair-local
                # clearance proves that the physical occupancy is resolved.
                continue
            if other.inside_target_junction:
                gap = 0.0
            else:
                other_distance = max(0.0, float(other.distance_to_stop_line or 0.0))
                other_eta = other_distance / max(0.5, other.speed)
                gap = abs(ego_eta - other_eta)
            if minimum is None or gap + 1.0e-9 < minimum:
                minimum = gap
                minimum_vehicle_ids = [other.vehicle_id]
            elif abs(gap - minimum) <= 1.0e-9:
                minimum_vehicle_ids.append(other.vehicle_id)
        conflict_ids_by_vehicle = getattr(self, "_live_conflict_ids_by_vehicle", None)
        if conflict_ids_by_vehicle is None:
            conflict_ids_by_vehicle = {}
            self._live_conflict_ids_by_vehicle = conflict_ids_by_vehicle
        conflict_ids_by_vehicle[state.vehicle_id] = tuple(sorted(minimum_vehicle_ids))
        del simulation_time
        return minimum

    def _shield_rejection_reason(
        self,
        state: VehicleState,
        passage: PreparedResidualPassage,
        *,
        simulation_time: float,
        live_ttc: float | None,
    ) -> str | None:
        request = self.request_manager.get(state.vehicle_id)
        if request is not None and not request.downstream_available:
            return "shield_downstream_blocked"
        missed = passage.entry_time < (
            simulation_time
            - self.reservation_manager.config.missed_slot_tolerance_seconds
        )
        if missed and not _approach_is_physically_irreversible(
            state,
            braking_deceleration_mps2=(self.joint_config.comfortable_deceleration_mps2),
        ):
            return "shield_missed_actor_slot"
        if passage is not None and _live_ttc_shield_required(
            state,
            live_ttc_seconds=live_ttc,
            ttc_floor_seconds=getattr(
                self,
                "_v39_live_ttc_shield_floor_seconds",
                _LIVE_TTC_SHIELD_FLOOR_SECONDS,
            ),
            preview_seconds=1.5,
            comfortable_deceleration_mps2=(
                self.joint_config.comfortable_deceleration_mps2
            ),
            stop_line_buffer_m=self.wait_controller.stop_line_buffer,
        ):
            return "shield_live_ttc_floor"
        return None

    def _native_capture_has_learned_icv_leader(self, state: VehicleState) -> bool:
        leader_id = self._longitudinal_leader_info(state)[0]
        if not leader_id:
            return False
        leader_state = self.state_by_vehicle.get(leader_id)
        return bool(
            leader_state is None
            or (
                leader_state.vehicle_type == "ICV"
                and leader_id not in self._native_no_regret_vehicle_ids
            )
        )

    def _native_capture_has_irreversible_icv_conflict(
        self,
        state: VehicleState,
        passage: PreparedResidualPassage,
    ) -> bool:
        vehicle_id = state.vehicle_id
        # A transaction lock means that an executable trajectory has begun;
        # it does not make a vehicle physically irreversible.  When the
        # explicitly-open capture path is configured to replan reversible
        # locks, only a committed crossing is intrinsically non-revocable.
        # The physical stopping-envelope test below remains mandatory.
        locked_icv_ids = set(self._committed_passages)
        if not getattr(
            self,
            "_explicit_open_native_capture_replan_reversible_locks",
            False,
        ):
            locked_icv_ids.update(self._transaction_locked_passages)

        def irreversible(other_id: str, other_state: VehicleState) -> bool:
            return bool(
                other_id in locked_icv_ids
                or _approach_is_physically_irreversible(
                    other_state,
                    braking_deceleration_mps2=(
                        self.joint_config.comfortable_deceleration_mps2
                    ),
                )
            )

        for other_id, other_state in self.state_by_vehicle.items():
            if (
                other_id == vehicle_id
                or other_state.vehicle_type != "ICV"
                or other_state.inside_target_junction
                or _is_outgoing_or_past_target(other_state, self.movement_map)
            ):
                continue
            if not self.reservation_manager.movements_conflict(
                passage.movement_id, other_state.movement_id
            ):
                continue
            if irreversible(other_id, other_state):
                return True
            if self._native_capture_service_order_protection_enabled:
                ego_request = self.request_manager.get(vehicle_id)
                other_request = self.request_manager.get(other_id)
                protection_age = float(
                    self.joint_config.service_order_protection_age_seconds
                )
                other_protected = bool(
                    other_request is not None
                    and (
                        other_request.waiting_time + 1.0e-9 >= protection_age
                        or (
                            other_request.distance_to_stop_line <= 3.0 + 1.0e-9
                            and other_request.service_age_at(
                                self._last_observation_time
                            )
                            + 1.0e-9
                            >= protection_age
                        )
                    )
                )
                if other_protected and (
                    ego_request is None
                    or other_request.request_time + 1.0e-9 < ego_request.request_time
                ):
                    return True
        dependency_ids = (
            set(getattr(passage, "transaction_predecessor_ids", ()))
            | set(passage.conflict_profile_predecessor_ids)
            | set(passage.conflict_profile_successor_ids)
        )
        return any(
            self.vehicle_types.get(other_id) == "ICV"
            and (
                (other_state := self.state_by_vehicle.get(other_id)) is not None
                and not other_state.inside_target_junction
                and not _is_outgoing_or_past_target(other_state, self.movement_map)
                and irreversible(other_id, other_state)
            )
            for other_id in dependency_ids
        )

    def _native_gap_tick_arbitration_allowed(
        self,
        state: VehicleState,
        passage: PreparedResidualPassage,
        *,
        simulation_time: float,
        live_ttc: float | None,
    ) -> bool:
        """Use SUMO for one near-boundary tick without abandoning roadside control.

        The roadside remains the owner of ICV-ICV ordering. SUMO may execute
        an advisory one-sided approach slot, but a two-sided conflict profile
        is a narrow gap rather than an ETA hint. It must remain continuously
        roadside-owned; otherwise native acceleration can consume the gap's
        braking margin and end in a stop-line brake.
        """

        if not getattr(self, "_native_gap_tick_arbitration_enabled", False):
            return False
        reasons = getattr(
            self,
            "v39_native_gap_tick_arbitration_rejection_reasons",
            None,
        )
        if reasons is None:
            reasons = Counter()
            self.v39_native_gap_tick_arbitration_rejection_reasons = reasons

        def reject(reason: str) -> bool:
            reasons[reason] += 1
            return False

        if state.inside_target_junction:
            return reject("inside_junction")
        request = self.request_manager.get(state.vehicle_id)
        if request is None or not request.downstream_available:
            return reject("missing_or_downstream_blocked_request")
        if state.vehicle_id in getattr(
            self,
            "_v39_monotonic_native_gap_emergency_learned_continuity_vehicle_ids",
            set(),
        ):
            return reject("emergency_chatter_learned_continuity")
        if (
            passage.conflict_profile_predecessor_ids
            and passage.conflict_profile_successor_ids
        ):
            return reject("two_sided_conflict_profile_transaction")
        transaction_successor_ids = {
            other_id
            for other_id, other_passage in self._accepted_passages.items()
            if other_id != state.vehicle_id
            and state.vehicle_id
            in getattr(other_passage, "transaction_predecessor_ids", ())
        }
        if (
            transaction_successor_ids
            and state.vehicle_id
            in getattr(self, "junction_priority_override_vehicle_ids", set())
        ):
            # The preceding control tick established a live, fully validated
            # approach priority transaction, and another accepted ICV passage
            # actually depends on this predecessor meeting its slot. Keep
            # learned execution for one revalidation tick. A failed live
            # revalidation clears the override in execute(), so a merely
            # predicted dependency can never manufacture enduring right-of-way.
            return reject("validated_dependency_approach_continuity")
        control_interval = float(self.timing.vehicle_decision_interval)
        if _passage_slot_is_open(
            passage,
            simulation_time=simulation_time,
            control_interval=control_interval,
        ):
            return reject("slot_open")
        distance = max(0.0, float(state.distance_to_stop_line or 0.0))
        if (
            distance
            > getattr(self, "_native_gap_tick_arbitration_distance_m", 2.0)
            + 1.0e-9
            and not _approach_is_physically_irreversible(
                state,
                braking_deceleration_mps2=(
                    self.joint_config.comfortable_deceleration_mps2
                ),
            )
        ):
            return reject("upstream_reversible")
        if state.vehicle_id not in (
            self._latest_native_hdv_priority.observed_icv_link_ids
        ):
            return reject("native_link_unobserved")
        exact_link_ttc_override = _v39_exact_link_open_ttc_override_allowed(
            configured=getattr(
                self,
                "_native_gap_exact_link_ttc_override_enabled",
                False,
            ),
            exact_link_observed=True,
            exact_link_open=(
                state.vehicle_id
                in self._latest_native_hdv_priority.explicitly_open_icv_ids
            ),
        )
        if _live_ttc_shield_required(
            state,
            live_ttc_seconds=live_ttc,
            ttc_floor_seconds=getattr(
                self,
                "_v39_live_ttc_shield_floor_seconds",
                _LIVE_TTC_SHIELD_FLOOR_SECONDS,
            ),
            preview_seconds=1.5,
            comfortable_deceleration_mps2=(
                self.joint_config.comfortable_deceleration_mps2
            ),
            stop_line_buffer_m=self.wait_controller.stop_line_buffer,
        ) and not exact_link_ttc_override:
            return reject("live_ttc_shield")

        natural_entry = max(
            float(simulation_time) + control_interval,
            float(request.estimated_arrival_time),
        )
        if not math.isfinite(natural_entry):
            return reject("nonfinite_natural_entry")
        natural_passage = replace(
            passage,
            entry_time=natural_entry,
            exit_time=natural_entry + self.joint_config.traversal_seconds,
            target_entry_speed_mps=max(0.1, float(state.speed)),
            predicted_entry_speed_mps=max(0.1, float(state.speed)),
            conflict_profile_speed_cap_mps=None,
            conflict_profile_control_distance_m=0.0,
            conflict_profile_predecessor_ids=(),
            conflict_profile_minimum_pet_seconds=None,
            conflict_profile_planning_minimum_pet_seconds=None,
            conflict_profile_successor_ids=(),
            conflict_profile_successor_minimum_pet_seconds=None,
            conflict_profile_successor_planning_minimum_pet_seconds=None,
            conflict_profile_fallback_entry_time=None,
        )

        # An ICV controlled by another transaction may use SUMO priority
        # override.  Never delegate through its reserved or measured window.
        icv_windows: dict[str, ReservationWindow] = {}
        for other_id, other_passage in self._accepted_passages.items():
            if other_id == state.vehicle_id:
                continue
            other_state = self.state_by_vehicle.get(other_id)
            if other_state is not None and other_state.vehicle_type == "ICV":
                icv_windows[other_id] = other_passage.as_window()
        for window in getattr(self, "_latest_fixed_windows", ()):
            if window.vehicle_id == state.vehicle_id:
                continue
            other_state = self.state_by_vehicle.get(window.vehicle_id)
            if other_state is not None and other_state.vehicle_type == "ICV":
                icv_windows[window.vehicle_id] = window
        if _passage_has_hard_window_conflict(
            natural_passage,
            tuple(icv_windows.values()),
            reservation_manager=self.reservation_manager,
        ):
            return reject("overlapping_icv_transaction")
        return True

    def _explicit_open_native_capture_allowed(
        self,
        state: VehicleState,
        passage: PreparedResidualPassage,
        *,
        simulation_time: float,
    ) -> bool:
        """Capture a current SUMO-open gap instead of chasing a future ETA.

        This is a complete, bounded ownership transaction near the stop line.
        SUMO keeps its native speed mode and right-of-way checks; the roadside
        publishes the handed-off ICV as a hard occupancy until it exits. Any
        crossing ICV in the live cohort keeps the operation fail-closed.
        """

        vehicle_id = state.vehicle_id
        if not self._explicit_open_native_capture_enabled:
            self._explicit_open_native_capture_since.pop(vehicle_id, None)
            return False
        # ``decoder_shift_seconds`` is the delay actually introduced by the
        # learned residual/ST projection.  ``entry_time - physical_earliest``
        # also contains natural trajectory and retained-anchor time, which
        # falsely classified an undelayed approach as a model-made red phase.
        projection_delay = max(0.0, float(passage.decoder_shift_seconds))
        if (
            projection_delay + 1.0e-9
            < self._explicit_open_native_capture_minimum_projection_delay_seconds
        ):
            self._explicit_open_native_capture_since.pop(vehicle_id, None)
            return False
        request = self.request_manager.get(vehicle_id)
        downstream_available = bool(
            request is not None and request.downstream_available
        )
        link_open = bool(
            vehicle_id in self._latest_native_hdv_priority.explicitly_open_icv_ids
        )
        slot_open = _passage_slot_is_open(
            passage,
            simulation_time=simulation_time,
            control_interval=self.timing.vehicle_decision_interval,
        )
        has_longitudinal_leader = self._native_capture_has_learned_icv_leader(state)
        has_conflicting_icv = self._native_capture_has_irreversible_icv_conflict(
            state, passage
        )
        distance = max(0.0, float(state.distance_to_stop_line or 0.0))
        speed = max(0.0, float(state.speed))
        preeligible = _explicit_open_native_capture_ready(
            link_open=link_open,
            slot_open=slot_open,
            downstream_available=downstream_available,
            distance_to_stop_line_m=distance,
            speed_mps=speed,
            open_duration_seconds=0.0,
            minimum_open_duration_seconds=0.0,
            maximum_distance_m=self._explicit_open_native_capture_distance_m,
            minimum_speed_mps=(self._explicit_open_native_capture_minimum_speed_mps),
            maximum_speed_mps=(self._explicit_open_native_capture_maximum_speed_mps),
            has_longitudinal_leader=has_longitudinal_leader,
            has_conflicting_icv=has_conflicting_icv,
        )
        if not preeligible:
            self._explicit_open_native_capture_since.pop(vehicle_id, None)
            return False
        opened_at = self._explicit_open_native_capture_since.setdefault(
            vehicle_id, float(simulation_time)
        )
        return _explicit_open_native_capture_ready(
            link_open=True,
            slot_open=False,
            downstream_available=True,
            distance_to_stop_line_m=distance,
            speed_mps=speed,
            open_duration_seconds=max(0.0, float(simulation_time) - opened_at),
            minimum_open_duration_seconds=(
                self._explicit_open_native_capture_minimum_duration_seconds
            ),
            maximum_distance_m=self._explicit_open_native_capture_distance_m,
            minimum_speed_mps=(self._explicit_open_native_capture_minimum_speed_mps),
            maximum_speed_mps=(self._explicit_open_native_capture_maximum_speed_mps),
            has_longitudinal_leader=False,
            has_conflicting_icv=False,
        )

    def _forecast_delay_native_capture_allowed(
        self,
        state: VehicleState,
        passage: PreparedResidualPassage,
        *,
        minimum_pet_seconds: float | None,
    ) -> bool:
        """Escape an HDV-forecast slot that became a virtual red phase."""

        if not self._forecast_delay_native_capture_enabled:
            return False
        request = self.request_manager.get(state.vehicle_id)
        downstream_available = bool(
            request is not None and request.downstream_available
        )
        estimated_arrival = (
            float(request.estimated_arrival_time)
            if request is not None
            else float(passage.natural_entry_time)
        )
        schedule_delay = max(0.0, float(passage.entry_time) - estimated_arrival)
        return _forecast_delay_native_capture_ready(
            schedule_delay_seconds=schedule_delay,
            minimum_schedule_delay_seconds=(
                self._forecast_delay_native_capture_minimum_delay_seconds
            ),
            distance_to_stop_line_m=max(0.0, float(state.distance_to_stop_line or 0.0)),
            maximum_distance_m=(self._forecast_delay_native_capture_maximum_distance_m),
            downstream_available=downstream_available,
            physically_irreversible=_approach_is_physically_irreversible(
                state,
                braking_deceleration_mps2=(
                    self.joint_config.comfortable_deceleration_mps2
                ),
            ),
            has_learned_icv_leader=(self._native_capture_has_learned_icv_leader(state)),
            has_irreversible_icv_conflict=(
                self._native_capture_has_irreversible_icv_conflict(state, passage)
            ),
            minimum_pet_seconds=(
                0.0
                if minimum_pet_seconds is None
                else max(0.0, float(minimum_pet_seconds))
            ),
            required_pet_seconds=float(
                self.rule_config.get("coordination", {}).get(
                    "minimum_pet",
                    self.joint_config.minimum_hdv_conflict_profile_pet_seconds,
                )
            ),
            waiting_time_seconds=(
                max(0.0, float(request.waiting_time)) if request is not None else 0.0
            ),
            minimum_waiting_time_seconds=(
                self._forecast_delay_native_capture_minimum_wait_seconds
            ),
        )

    def _native_advisory_slot_handoff_allowed(
        self,
        state: VehicleState,
        passage: PreparedResidualPassage,
        *,
        simulation_time: float,
        live_ttc: float | None,
    ) -> bool:
        """Check whether SUMO may own a stalled future-slot approach.

        A roadside slot is not itself a reason to hold a vehicle at the line.
        This handoff is deliberately narrow: the slot must still be in the
        future, the vehicle must be at the staging boundary, and every hard
        occupancy (internal traffic, committed ICVs, and native-handoff ICVs)
        must remain conflict-free.  Rolling HDV ETA forecasts are excluded
        from that hard set because SUMO is the authority that resolves their
        instantaneous right-of-way.  The live TTC shield remains fail-closed.
        """

        if not getattr(self, "_native_advisory_slot_handoff_enabled", False):
            return False
        if state.inside_target_junction:
            return False
        if state.vehicle_id in getattr(self, "_committed_passages", {}):
            # Once the vehicle is physically committed, the transactional
            # passage must be completed by the v39 executor.
            return False
        request = self.request_manager.get(state.vehicle_id)
        if request is not None and not request.downstream_available:
            return False
        if state.vehicle_id in getattr(
            self, "_v39_coordination_required_vehicle_ids", set()
        ):
            return False
        control_interval = float(self.timing.vehicle_decision_interval)
        if not math.isfinite(control_interval) or control_interval <= 0.0:
            return False
        if passage.entry_time <= simulation_time + control_interval + 1.0e-9:
            return False
        distance = max(0.0, float(state.distance_to_stop_line or 0.0))
        if distance > self._native_advisory_slot_handoff_distance_m + 1.0e-9:
            return False
        if passage is not None and _live_ttc_shield_required(
            state,
            live_ttc_seconds=live_ttc,
            ttc_floor_seconds=getattr(
                self,
                "_v39_live_ttc_shield_floor_seconds",
                _LIVE_TTC_SHIELD_FLOOR_SECONDS,
            ),
            preview_seconds=1.5,
            comfortable_deceleration_mps2=(
                self.joint_config.comfortable_deceleration_mps2
            ),
            stop_line_buffer_m=self.wait_controller.stop_line_buffer,
        ):
            return False

        # The latest fixed snapshot contains measured internal occupancies and
        # committed reservation windows.  Remove only rolling native HDV
        # predictions; they are observations, not locks.
        blockers_by_id: dict[str, ReservationWindow] = {}
        for window in _hard_st_scheduling_windows(
            getattr(self, "_latest_fixed_windows", ()),
            simulation_time=simulation_time,
            native_no_regret_hard_horizon_seconds=(
                getattr(self, "_native_no_regret_hard_horizon_seconds", None)
            ),
        ):
            if window.vehicle_id != state.vehicle_id:
                blockers_by_id[window.vehicle_id] = window

        # Provisional/transaction-locked ICVs are not necessarily present in
        # ``_latest_fixed_windows``. Include them explicitly so handing one
        # vehicle to SUMO cannot invalidate another ICV's atomic reservation.
        for other_id, other_passage in getattr(self, "_accepted_passages", {}).items():
            if other_id == state.vehicle_id:
                continue
            other_state = self.state_by_vehicle.get(other_id)
            if other_state is None or other_state.vehicle_type != "ICV":
                continue
            blockers_by_id.setdefault(other_id, other_passage.as_window())

        blockers: list[ReservationWindow] = []
        for blocker in blockers_by_id.values():
            if blocker.source == _NATIVE_NO_REGRET_ICV_SOURCE:
                native_state = self.state_by_vehicle.get(blocker.vehicle_id)
                # Two stopped, SUMO-owned approaches can be left to the same
                # native junction arbiter. Treating the stopped approach as a
                # permanent ST lock would recreate a one-vehicle phase even
                # though neither vehicle has entered the junction. A moving
                # native ICV remains hard, so this exception cannot authorize
                # a blind crossing through an active native passage.
                if (
                    native_state is not None
                    and not native_state.inside_target_junction
                    and max(0.0, float(native_state.speed)) <= 0.5 + 1.0e-9
                    and max(
                        0.0,
                        float(native_state.distance_to_stop_line or 0.0),
                    )
                    <= self._native_advisory_slot_handoff_distance_m + 1.0e-9
                ):
                    continue
            blockers.append(blocker)
        if _passage_has_hard_window_conflict(
            passage,
            blockers,
            reservation_manager=self.reservation_manager,
        ):
            return False
        return True

    def _native_replan_handoff_allowed(
        self,
        state: VehicleState,
        *,
        simulation_time: float,
        allow_replan_conflicting_icvs: bool = False,
        allow_rolling_hdv_forecasts: bool = False,
    ) -> bool:
        """Check a no-passage rollback before applying a braking hold.

        Revalidation may remove a provisional passage after a new occupancy is
        observed.  The vehicle is then still a normal SUMO approach vehicle;
        parking it solely because the old option disappeared is unnecessary
        when the only blockers are stochastic HDV forecasts or stopped ICVs
        already owned by SUMO.  Construct a read-only natural-arrival window
        and apply the same hard ST conflict test used for an accepted slot.
        """

        if (
            not getattr(self, "_native_advisory_slot_handoff_enabled", False)
            and not allow_replan_conflicting_icvs
        ):
            return False
        if state.inside_target_junction:
            return False
        request = self.request_manager.get(state.vehicle_id)
        if request is not None and not request.downstream_available:
            return False
        if (
            state.vehicle_id
            in getattr(self, "_v39_coordination_required_vehicle_ids", set())
            and not allow_replan_conflicting_icvs
        ):
            return False
        speed = max(0.0, float(state.speed))
        distance = max(0.0, float(state.distance_to_stop_line or 0.0))
        if not math.isfinite(speed) or not math.isfinite(distance):
            return False
        if distance <= 0.0 and speed <= 0.1:
            return False
        entry_time = float(simulation_time) + distance / max(0.5, speed)
        candidate = ReservationWindow(
            vehicle_id=state.vehicle_id,
            movement_id=state.movement_id,
            lane_id=state.lane_id,
            entry_time=entry_time,
            exit_time=entry_time + self.joint_config.traversal_seconds,
            natural_entry_time=entry_time,
            source="v39_native_replan_advisory_candidate",
            blocks_until_vehicle_clears=False,
            predicted_entry_speed_mps=speed,
            geometry_lane_id=_approach_geometry_lane_id(
                self.movement_map,
                movement_id=state.movement_id,
                lane_id=state.lane_id,
            ),
        )
        # The learned profile failed because the live SUMO actuator state is
        # already outside that curve's reachable set.  Keep the final TTC
        # shield active while allowing rolling HDV forecasts to remain
        # advisory for this emergency ownership transfer.
        passage = self._accepted_passages.get(state.vehicle_id)
        live_ttc = (
            self._live_conflict_time_gap(state, passage, simulation_time)
            if passage is not None
            else None
        )
        if passage is not None and _live_ttc_shield_required(
            state,
            live_ttc_seconds=live_ttc,
            ttc_floor_seconds=getattr(
                self,
                "_v39_live_ttc_shield_floor_seconds",
                _LIVE_TTC_SHIELD_FLOOR_SECONDS,
            ),
            preview_seconds=1.5,
            comfortable_deceleration_mps2=(
                self.joint_config.comfortable_deceleration_mps2
            ),
            stop_line_buffer_m=self.wait_controller.stop_line_buffer,
        ):
            return False
        blockers_by_id: dict[str, ReservationWindow] = {}
        for blocker in _hard_st_scheduling_windows(
            getattr(self, "_latest_fixed_windows", ()),
            simulation_time=simulation_time,
            native_no_regret_hard_horizon_seconds=(
                getattr(self, "_native_no_regret_hard_horizon_seconds", None)
            ),
        ):
            if blocker.vehicle_id != state.vehicle_id:
                blockers_by_id[blocker.vehicle_id] = blocker
        native_icv_conflict_seen = False
        for blocker in blockers_by_id.values():
            if allow_rolling_hdv_forecasts and _is_rolling_native_hdv_window(blocker):
                # This is a forecast, not an observed occupancy. SUMO will
                # reevaluate the actual foe relation after the handoff; all
                # internal and committed windows remain hard below.
                continue
            if blocker.source == _NATIVE_NO_REGRET_ICV_SOURCE:
                native_state = self.state_by_vehicle.get(blocker.vehicle_id)
                if (
                    native_state is not None
                    and not native_state.inside_target_junction
                    and max(0.0, float(native_state.speed)) <= 0.5 + 1.0e-9
                    and max(
                        0.0,
                        float(native_state.distance_to_stop_line or 0.0),
                    )
                    <= self._native_advisory_slot_handoff_distance_m + 1.0e-9
                ):
                    continue
            if not _passage_has_hard_window_conflict(
                PreparedResidualPassage(
                    vehicle_id=candidate.vehicle_id,
                    movement_id=candidate.movement_id,
                    lane_id=candidate.lane_id,
                    entry_time=candidate.entry_time,
                    exit_time=candidate.exit_time,
                    target_entry_speed_mps=max(0.5, speed),
                    efss_earliest_entry_time=candidate.entry_time,
                    physical_earliest_entry_time=candidate.entry_time,
                    requested_delay_seconds=0.0,
                    decoder_shift_seconds=0.0,
                    service_priority=0.0,
                ),
                (blocker,),
                reservation_manager=self.reservation_manager,
            ):
                continue
            blocker_state = self.state_by_vehicle.get(blocker.vehicle_id)
            if (
                allow_replan_conflicting_icvs
                and blocker_state is not None
                and blocker_state.vehicle_type == "ICV"
                and blocker.vehicle_id in self._provisional_passages
            ):
                # A provisional ICV option has not affected its actuator yet.
                # The caller may revoke it in the same native-handoff
                # transaction; committed/transaction-locked ICVs remain hard
                # blockers and continue to fail closed.
                native_icv_conflict_seen = True
                continue
            if (
                getattr(self, "_native_replan_on_native_icv_conflict", True)
                and blocker.source == _NATIVE_NO_REGRET_ICV_SOURCE
                and blocker_state is not None
                and blocker_state.vehicle_type == "ICV"
                and distance + 1.0e-9
                >= getattr(self, "_v39_priority_commitment_distance_m", float("inf"))
            ):
                # Both vehicles are owned by SUMO.  Keep this pair out of the
                # learned reservation transaction and let SUMO's native
                # junction arbiter resolve their legal gap atomically.
                native_icv_conflict_seen = True
                continue
            return False
        # Provisional and transaction-locked ICVs are not all represented in
        # the fixed snapshot. They remain hard blockers for this ownership
        # transfer unless their movement is spatially non-conflicting.
        for other_id, other_passage in getattr(self, "_accepted_passages", {}).items():
            if other_id == state.vehicle_id:
                continue
            other_state = self.state_by_vehicle.get(other_id)
            if other_state is None or other_state.vehicle_type != "ICV":
                continue
            if not _passage_has_hard_window_conflict(
                PreparedResidualPassage(
                    vehicle_id=candidate.vehicle_id,
                    movement_id=candidate.movement_id,
                    lane_id=candidate.lane_id,
                    entry_time=candidate.entry_time,
                    exit_time=candidate.exit_time,
                    target_entry_speed_mps=max(0.5, speed),
                    efss_earliest_entry_time=candidate.entry_time,
                    physical_earliest_entry_time=candidate.entry_time,
                    requested_delay_seconds=0.0,
                    decoder_shift_seconds=0.0,
                    service_priority=0.0,
                ),
                (other_passage.as_window(),),
                reservation_manager=self.reservation_manager,
            ):
                continue
            if (
                allow_replan_conflicting_icvs
                and other_id in self._provisional_passages
                and other_id not in self._transaction_locked_passages
                and other_id not in self._committed_passages
            ):
                native_icv_conflict_seen = True
                continue
            if (
                getattr(self, "_native_replan_on_native_icv_conflict", True)
                and other_id in self._native_no_regret_vehicle_ids
                and other_state is not None
                and other_state.vehicle_type == "ICV"
                and distance + 1.0e-9
                >= getattr(self, "_v39_priority_commitment_distance_m", float("inf"))
            ):
                native_icv_conflict_seen = True
                continue
            return False
        if native_icv_conflict_seen:
            self.v39_native_replan_native_icv_handoff_count = (
                int(getattr(self, "v39_native_replan_native_icv_handoff_count", 0)) + 1
            )
            handoff_ids = getattr(
                self, "v39_native_replan_native_icv_handoff_vehicle_ids", None
            )
            if handoff_ids is None:
                handoff_ids = set()
                self.v39_native_replan_native_icv_handoff_vehicle_ids = handoff_ids
            handoff_ids.add(state.vehicle_id)
        return True

    def _native_free_flow_slot_handoff_allowed(
        self,
        state: VehicleState,
        passage: PreparedResidualPassage,
        *,
        simulation_time: float,
    ) -> bool:
        """Return whether an advisory slot may be released to SUMO.

        The Actor can produce a valid EFSS slot even when no two controllable
        ICV trajectories actually intersect.  Applying that slot's delayed
        arrival profile is counterproductive: it serializes a free-flow ICV
        behind rolling HDV forecasts or SUMO-owned ICVs.  This gate keeps
        explicit learned conflict profiles under v39, while delegating all
        other approaches to SUMO's native safety authority.
        """

        if not self._native_free_flow_slot_handoff_enabled:
            return False
        if state.inside_target_junction or state.vehicle_id in self._committed_passages:
            return False
        request = self.request_manager.get(state.vehicle_id)
        if request is not None and not request.downstream_available:
            return False
        if state.vehicle_id in getattr(
            self, "_v39_coordination_required_vehicle_ids", set()
        ):
            return False
        if _approach_is_physically_irreversible(
            state,
            braking_deceleration_mps2=self.joint_config.comfortable_deceleration_mps2,
        ):
            return False
        # A conflict profile is the explicit evidence that the Actor solved a
        # crossing dependency.  Do not release such a passage to SUMO.
        if (
            passage.conflict_profile_predecessor_ids
            or passage.conflict_profile_successor_ids
        ):
            return False
        live_ttc = self._live_conflict_time_gap(
            state,
            passage,
            simulation_time,
        )
        if _live_ttc_shield_required(
            state,
            live_ttc_seconds=live_ttc,
            ttc_floor_seconds=getattr(
                self,
                "_v39_live_ttc_shield_floor_seconds",
                _LIVE_TTC_SHIELD_FLOOR_SECONDS,
            ),
            preview_seconds=1.5,
            comfortable_deceleration_mps2=self.joint_config.comfortable_deceleration_mps2,
            stop_line_buffer_m=self.wait_controller.stop_line_buffer,
        ):
            return False

        def blocker_is_native(blocker: ReservationWindow) -> bool:
            if blocker.source == _NATIVE_NO_REGRET_ICV_SOURCE:
                return True
            if _is_rolling_native_hdv_window(blocker):
                return True
            return False

        def is_same_lane_predecessor(
            *,
            vehicle_id: str,
            movement_id: str,
            lane_id: str,
            entry_time: float,
        ) -> bool:
            """Identify a longitudinal leader, not a crossing dependency."""

            if not lane_id or lane_id != state.lane_id:
                return False
            if movement_id != state.movement_id:
                return False
            other_state = self.state_by_vehicle.get(vehicle_id)
            if other_state is not None:
                if other_state.inside_target_junction:
                    return True
                other_distance = other_state.distance_to_stop_line
                ego_distance = state.distance_to_stop_line
                if other_distance is not None and ego_distance is not None:
                    try:
                        if math.isfinite(float(other_distance)) and math.isfinite(
                            float(ego_distance)
                        ):
                            return float(other_distance) <= float(ego_distance) + 1.0e-9
                    except (TypeError, ValueError):
                        pass
            # When SUMO has already moved the leader onto an internal lane,
            # its entry time is the remaining ordering evidence.
            return float(entry_time) <= float(passage.entry_time) + 1.0e-9

        # Measured internal occupancy and learned/committed ICV passages remain
        # hard.  Rolling HDVs and native-owned ICVs are deliberately delegated
        # to SUMO, which has the exact instantaneous foe relation.
        for blocker in getattr(self, "_latest_fixed_windows", ()):
            if blocker.vehicle_id == state.vehicle_id:
                continue
            if not _passage_has_hard_window_conflict(
                passage,
                (blocker,),
                reservation_manager=self.reservation_manager,
            ):
                continue
            if blocker_is_native(blocker) or is_same_lane_predecessor(
                vehicle_id=blocker.vehicle_id,
                movement_id=blocker.movement_id,
                lane_id=blocker.lane_id,
                entry_time=blocker.entry_time,
            ):
                continue
            return False
        for other_id, other_passage in getattr(self, "_accepted_passages", {}).items():
            if other_id == state.vehicle_id:
                continue
            if other_id in self._native_no_regret_vehicle_ids:
                continue
            if is_same_lane_predecessor(
                vehicle_id=other_id,
                movement_id=other_passage.movement_id,
                lane_id=other_passage.lane_id,
                entry_time=other_passage.entry_time,
            ):
                continue
            if _passage_has_hard_window_conflict(
                passage,
                (other_passage.as_window(),),
                reservation_manager=self.reservation_manager,
            ):
                return False
        return True

    def _append_control_row(
        self,
        simulation_time: float,
        command: _VehicleCommand,
        passage: PreparedResidualPassage | None,
    ) -> None:
        state = command.state
        previous = self.previous_control_modes.get(state.vehicle_id)
        self.previous_control_modes[state.vehicle_id] = command.control_mode
        self.icv_mode_counts[command.control_mode.value] += 1
        if (
            previous is ControlMode.SUMO_WAIT
            and command.control_mode is ControlMode.DREAMER_ENTER
        ):
            self.wait_to_enter_count += 1
        if (
            previous is ControlMode.DREAMER_ENTER
            and command.control_mode is ControlMode.SUMO_WAIT
        ):
            self.enter_to_wait_count += 1
        failed = [] if command.safety_allowed else [command.reason]
        slot_open = _passage_slot_is_open(
            passage,
            simulation_time=simulation_time,
            control_interval=self.timing.vehicle_decision_interval,
        )
        immediate_entry_safe = bool(
            command.safety_allowed and (state.inside_target_junction or slot_open)
        )
        leader_id, leader_gap = self.leader_info_by_vehicle.get(
            state.vehicle_id, (None, None)
        )
        live_conflict_ids = self._live_conflict_ids_by_vehicle.get(state.vehicle_id, ())
        live_hdv_conflict_ids = tuple(
            vehicle_id
            for vehicle_id in live_conflict_ids
            if getattr(self.state_by_vehicle.get(vehicle_id), "vehicle_type", "")
            == "HDV"
        )
        native_priority = getattr(
            self,
            "_latest_native_hdv_priority",
            _NativeHDVPriorityRelations(),
        )
        native_precedence_ids = tuple(
            sorted(
                hdv_id
                for hdv_id, icv_id in native_priority.icv_yield_pairs
                if icv_id == state.vehicle_id
            )
        )
        exact_foes_available = bool(
            state.vehicle_id in native_priority.observed_icv_ids
        )
        static_priority_available = any(
            icv_id == state.vehicle_id
            for _hdv_id, icv_id in native_priority.static_fallback_hdv_yield_pairs
        )
        native_link_observed = bool(
            state.vehicle_id in native_priority.observed_icv_link_ids
        )
        native_priority_open = bool(
            state.vehicle_id in native_priority.explicitly_open_icv_ids
            if native_link_observed
            else (
                (exact_foes_available or static_priority_available)
                and not native_precedence_ids
            )
        )
        native_priority_resolved = bool(
            native_priority_open or command.junction_priority_override
        )
        encoded_live_conflicts = json.dumps(live_conflict_ids)
        encoded_live_hdv_conflicts = json.dumps(live_hdv_conflict_ids)
        encoded_native_precedence = json.dumps(native_precedence_ids)
        row = {
            "simulation_time": simulation_time,
            "vehicle_id": state.vehicle_id,
            "vehicle_type": state.vehicle_type,
            "movement_id": state.movement_id,
            "distance_to_stop_line": max(
                0.0, float(state.distance_to_stop_line or 0.0)
            ),
            "speed": state.speed,
            "request_waiting_time": state.waiting_time,
            "leader_id": leader_id or "",
            "leader_gap": "" if leader_gap is None else leader_gap,
            "request_status": "committed" if passage else "waiting",
            "selected_phase_id": "v39_model_driven",
            "grant_id": "",
            "grant_valid": bool(passage),
            "grant_issued_time": "",
            "grant_reserved_entry_time": (
                passage.entry_time if passage is not None else ""
            ),
            "grant_original_reserved_entry_time": "",
            "grant_retime_count": 0,
            "grant_delay_retime_count": 0,
            "grant_advance_retime_count": 0,
            "grant_schedule_shift_seconds": 0.0,
            "tactical_action": "ENTER" if not command.wait else "WAIT",
            "control_mode": command.control_mode.value,
            "previous_control_mode": previous.value if previous else "",
            "safety_allowed": command.safety_allowed,
            "immediate_entry_safe": immediate_entry_safe,
            "immediate_entry_failed_checks": json.dumps(failed),
            "immediate_entry_conflicting_vehicle_ids": encoded_live_conflicts,
            "immediate_entry_hdv_conflict_vehicle_ids": (encoded_live_hdv_conflicts),
            "immediate_entry_unavoidable_icv_conflict_vehicle_ids": "[]",
            "immediate_entry_physical_hdv_conflict_vehicle_ids": (
                encoded_live_hdv_conflicts
            ),
            "immediate_entry_hdv_precedence_vehicle_ids": (encoded_native_precedence),
            "native_hdv_service_conflict_vehicle_ids": encoded_native_precedence,
            "immediate_entry_ttc": command.minimum_ttc_seconds or "",
            "immediate_entry_pet": command.minimum_pet_seconds or "",
            "immediate_entry_ttc_floor_seconds": getattr(
                self,
                "_v39_live_ttc_shield_floor_seconds",
                _LIVE_TTC_SHIELD_FLOOR_SECONDS,
            ),
            "immediate_entry_pet_floor_seconds": self._minimum_schedule_pet(),
            "immediate_entry_native_priority_open": native_priority_open,
            "immediate_entry_exact_junction_foes_available": (exact_foes_available),
            "safe_gap_status": "v39_transactional",
            "safe_gap_rejection_reasons": json.dumps(failed),
            "safe_gap_conflicting_vehicle_ids": encoded_live_conflicts,
            "safe_gap_hdv_conflict_vehicle_ids": encoded_live_hdv_conflicts,
            "safe_gap_non_displaceable_icv_conflict_vehicle_ids": "[]",
            "safe_gap_ttc": command.minimum_ttc_seconds or "",
            "safe_gap_pet": command.minimum_pet_seconds or "",
            "stop_constraint_active": command.wait,
            "inside_conflict_zone": state.inside_target_junction,
            "transition_reason": command.reason,
            "reservation_approach_tracking": bool(
                passage and not state.inside_target_junction
            ),
            "reservation_slot_open": slot_open,
            "reservation_entry_gap_verified": command.safety_allowed,
            "sumo_native_arbitration": False,
            "sumo_native_safe_open_duration": 0.0,
            "crossing_authorized": bool(
                passage and immediate_entry_safe and native_priority_resolved
            ),
            "junction_priority_override": command.junction_priority_override,
            "starvation_guard_blocked": False,
            "starvation_guard_vehicle_id": "",
            "starvation_guard_age": 0.0,
            "motion_action": (
                "STOP"
                if command.wait
                else ("TRACK_SLOT" if command.target_speed_mps is not None else "")
            ),
        }
        self._current_control_rows.append(row)
        self.rows["control_modes"].append(row)
        self.rows["safety_decisions"].append(
            {
                "simulation_time": simulation_time,
                "vehicle_id": state.vehicle_id,
                "allowed": command.safety_allowed,
                "failed_checks": json.dumps(failed),
                "conflicting_vehicle_ids": encoded_live_conflicts,
                "conflict_zones": "[]",
                "hdv_conflict_vehicle_ids": encoded_live_hdv_conflicts,
                "ttc": command.minimum_ttc_seconds or "",
                "pet": command.minimum_pet_seconds or "",
                "ttc_floor_seconds": getattr(
                    self,
                    "_v39_live_ttc_shield_floor_seconds",
                    _LIVE_TTC_SHIELD_FLOOR_SECONDS,
                ),
                "pet_floor_seconds": self._minimum_schedule_pet(),
                "native_priority_open": native_priority_open,
                "exact_junction_foes_available": exact_foes_available,
                "override_action": "STOP" if command.wait else "",
                "decision_trace": command.reason,
            }
        )

    def _log_plan(
        self,
        simulation_time: float,
        decoded: V39DecodedAction,
        commit: STGraphCommitResult,
        fixed: Sequence[ReservationWindow],
    ) -> None:
        rejected = [row.vehicle_id for row in commit.rejections]
        rejection_reasons = [row.reason for row in commit.rejections]
        passages = commit.passages or ()
        raw_intents = {
            intent.vehicle_id: intent for intent in decoded.residual_action.intents
        }
        for passage in passages:
            raw_intent = raw_intents.get(passage.vehicle_id)
            self.rows["joint_coordination_plans"].append(
                {
                    "simulation_time": simulation_time,
                    "schema_version": (
                        "v39_strict_actor_transaction_v13_bidirectional_dependencies"
                    ),
                    "policy_source": decoded.residual_action.source,
                    "vehicle_id": passage.vehicle_id,
                    "movement_id": passage.movement_id,
                    "lane_id": passage.lane_id,
                    "raw_priority": passage.service_priority,
                    "raw_desired_arrival_time": (
                        raw_intent.target_entry_time
                        if raw_intent is not None
                        else passage.entry_time
                    ),
                    "raw_target_crossing_speed": (
                        raw_intent.target_entry_speed_mps
                        if raw_intent is not None
                        else passage.target_entry_speed_mps
                    ),
                    "raw_flexibility": 0.0,
                    "target_stopline_time": passage.entry_time,
                    "target_crossing_speed": passage.target_entry_speed_mps,
                    "earliest_arrival_time": (
                        passage.physical_earliest_entry_time
                        if passage.conflict_profile_speed_cap_mps is not None
                        else passage.efss_earliest_entry_time
                    ),
                    "latest_no_stop_arrival_time": "",
                    "requires_stop": False,
                    "projection_delay_seconds": passage.decoder_shift_seconds,
                    "scheduled_arrival_delay_seconds": passage.requested_delay_seconds,
                    "free_flow_earliest_arrival": bool(
                        passage.requested_delay_seconds <= 1.0e-9
                    ),
                    "predicted_stopline_speed": (
                        passage.predicted_entry_speed_mps
                        if passage.predicted_entry_speed_mps is not None
                        else ""
                    ),
                    "conflict_profile_speed_cap_mps": (
                        passage.conflict_profile_speed_cap_mps
                        if passage.conflict_profile_speed_cap_mps is not None
                        else ""
                    ),
                    "conflict_profile_control_distance_m": (
                        passage.conflict_profile_control_distance_m
                        if passage.conflict_profile_speed_cap_mps is not None
                        else ""
                    ),
                    "conflict_profile_predecessor_ids": (
                        json.dumps(passage.conflict_profile_predecessor_ids)
                        if passage.conflict_profile_predecessor_ids
                        else ""
                    ),
                    "conflict_profile_minimum_pet_seconds": (
                        passage.conflict_profile_minimum_pet_seconds
                        if passage.conflict_profile_minimum_pet_seconds is not None
                        else ""
                    ),
                    "conflict_profile_successor_ids": (
                        json.dumps(passage.conflict_profile_successor_ids)
                        if passage.conflict_profile_successor_ids
                        else ""
                    ),
                    "conflict_profile_successor_minimum_pet_seconds": (
                        passage.conflict_profile_successor_minimum_pet_seconds
                        if passage.conflict_profile_successor_minimum_pet_seconds
                        is not None
                        else ""
                    ),
                    "conflict_profile_planning_minimum_pet_seconds": (
                        passage.conflict_profile_planning_minimum_pet_seconds
                        if passage.conflict_profile_planning_minimum_pet_seconds
                        is not None
                        else ""
                    ),
                    "conflict_profile_successor_planning_minimum_pet_seconds": (
                        passage.conflict_profile_successor_planning_minimum_pet_seconds
                        if passage.conflict_profile_successor_planning_minimum_pet_seconds
                        is not None
                        else ""
                    ),
                    "no_stop_vehicle_count": len(passages),
                    "planned_vehicle_count": len(passages),
                    "rejected_vehicle_ids": json.dumps(rejected),
                    "efss_rejections": "[]",
                    "st_graph_rejections": json.dumps(rejection_reasons),
                    "st_graph_status": commit.status,
                    "fixed_occupancy_vehicle_ids": json.dumps(
                        [row.vehicle_id for row in fixed]
                    ),
                    "fixed_occupancy_contracts": json.dumps(
                        [
                            {
                                "vehicle_id": row.vehicle_id,
                                "movement_id": row.movement_id,
                                "lane_id": row.lane_id,
                                "entry_time": row.entry_time,
                                "exit_time": row.exit_time,
                                "natural_entry_time": row.natural_entry_time,
                                "predicted_entry_speed_mps": (
                                    row.predicted_entry_speed_mps
                                ),
                                "geometry_lane_id": row.geometry_lane_id,
                                "blocks_until_vehicle_clears": (
                                    row.blocks_until_vehicle_clears
                                ),
                                "nonblocking_vehicle_ids": sorted(
                                    row.nonblocking_vehicle_ids
                                ),
                                "conflict_profile_speed_cap_mps": (
                                    row.conflict_profile_speed_cap_mps
                                ),
                                "conflict_profile_control_distance_m": (
                                    row.conflict_profile_control_distance_m
                                ),
                                "conflict_profile_predecessor_ids": list(
                                    row.conflict_profile_predecessor_ids
                                ),
                                "conflict_profile_minimum_pet_seconds": (
                                    row.conflict_profile_minimum_pet_seconds
                                ),
                                "conflict_profile_successor_ids": list(
                                    row.conflict_profile_successor_ids
                                ),
                                "conflict_profile_successor_minimum_pet_seconds": (
                                    row.conflict_profile_successor_minimum_pet_seconds
                                ),
                                "source": row.source,
                            }
                            for row in fixed
                        ]
                    ),
                    "probabilistic_stopped_hdv_vehicle_ids": "[]",
                    "pairwise_conflict_count": 0,
                    "minimum_projected_pet_seconds": self._minimum_schedule_pet() or "",
                    "all_hard_constraints_satisfied": commit.committed,
                    "service_order_barrier_vehicle_ids": "[]",
                    "service_order_inversion_count": 0,
                    "joint_diffusion_mode": (
                        "shadow"
                        if self.diffusion_risk_provider is not None
                        else "disabled"
                    ),
                    "joint_diffusion_status": "available"
                    if self.diffusion_risk_provider
                    else "disabled",
                    "joint_diffusion_collision_probability": "",
                    "joint_diffusion_effective_threshold": "",
                    "joint_diffusion_vehicle_probabilities": "{}",
                }
            )
        self.rows["phase_decisions"].append(
            {
                "simulation_time": simulation_time,
                "selected_phase_id": "v39_model_driven",
                "candidate_scores": "{}",
                "selection_reason": "roadside_actor_strict_transaction",
                "current_phase_age": 0.0,
                "phase_changed": False,
                "grant_count": len(passages),
                "candidate_count": int(decoded.active_slot_mask.sum()),
                "feasible_candidate_count": len(passages),
                "infeasible_candidate_count": len(rejected),
                "rejection_reasons": json.dumps(rejection_reasons),
                "selected_reservation_candidate_id": "",
                "reservation_candidate_features": "{}",
                "reservation_candidate_mask": "{}",
                "reservation_candidate_plans": "{}",
                "reservation_model_scores": "{}",
                "reservation_model_risks": "{}",
                "reservation_selection_source": "v39_actor",
                "reservation_model_error": "",
                "protected_request_vehicle_id": "",
                "protected_request_age": 0.0,
                "no_regret_deferred_vehicle_ids": "[]",
            }
        )
