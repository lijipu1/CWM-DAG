from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.control.control_mode import ControlMode
from src.control.efss_residual import (
    EarliestFeasibleSafeSlot,
    EFSSConfig,
    EFSSRejection,
    EFSSResult,
    ResidualCoordinationAction,
    ResidualVehicleIntent,
    compute_earliest_feasible_safe_slots,
)
from src.control.joint_coordination import JointCoordinationConfig
from src.control.spatiotemporal_reservation import (
    ReservationConfig,
    ReservationWindow,
    SpatiotemporalReservationManager,
)
from src.control.transactional_st_graph import (
    PreparedResidualPassage,
    STGraphConflictProfileProposal,
    TransactionalSTGraph,
    TransactionalSTGraphConfig,
)
from src.control.v39_contract import (
    V39ActionConfig,
    V39FeasibleResidualCodec,
    quantize_v39_service_priority,
    retain_feasible_actor_slots,
)
from src.control.v39_model_driven_controller import (
    _NativeHDVPriorityRelations,
    V39EFSSBaselinePolicyBackend,
    V39ModelDrivenController,
    V39RandomPolicyBackend,
    V39RandomPolicyConfig,
    _apply_internal_conflict_profile_speed,
    _atomically_resolved_hdv_st_window_ids,
    _approach_is_physically_irreversible,
    _approach_geometry_lane_id,
    _bound_anchored_efss_replan_delays,
    _hard_st_scheduling_windows,
    _inside_hdv_priority_nonblocking_icv_ids,
    _inside_priority_continuity_allowed,
    _explicit_open_native_capture_ready,
    _forecast_delay_native_capture_ready,
    _v39_actor_churn_efss_fallback_required,
    _v39_exact_link_open_ttc_override_allowed,
    _v39_mixed_traffic_recovery_enabled,
    _jerk_aware_stopping_speed_cap,
    _jerk_limited_approach_speed_target,
    _v39_passage_lane_alignment_resolved,
    _v39_native_gap_emergency_chatter_handoff_required,
    _v39_native_gap_emergency_learned_continuity_required,
    _v39_stalled_parallel_lane_native_choice_ids,
    _v39_unresolved_lane_open_slot_native_handoff_allowed,
    _v39_open_slot_measured_lane_rebind,
    _live_ttc_shield_required,
    _cap_efss_entry_speeds,
    _conditionally_nonblocking_verified_native_gap_windows,
    _conservative_multilane_request,
    _explicit_open_service_ready_soft_hdv_windows,
    _executable_conflict_profile_proposals,
    _future_slot_stopping_target,
    _internal_geometry_lane_id,
    _map_stoppable_free_flow_action,
    _native_hdv_stopline_prediction,
    _is_rolling_native_hdv_window,
    _observed_internal_occupancy_window,
    _passage_has_hard_window_conflict,
    _passage_ready_for_transaction_lock,
    _passage_requires_precommit_revalidation,
    _passage_slot_is_open,
    _polyline_curvature_speed_cap,
    _polyline_curvature_speed_profile,
    _planned_slot_wait_required,
    _future_slot_stop_staging_required,
    _provisional_approach_speed_target,
    _provisional_profile_viability_binding_required,
    _provisional_profile_binding_reason,
    _provisional_stopping_speed_cap,
    _rebased_provisional_arrival_profile,
    _refine_rolling_efss_with_jerk_limited_arrivals,
    _recover_native_conflict_profile_efss_slots,
    _recover_rolling_s_curve_efss_slots,
    _reserved_slot_priority_override_allowed,
    _same_lane_following_icv_ids,
    _v39_same_stream_leader_native_follow_required,
    _sumo_next_link_status,
    _slot_profile_tracking_required,
    _statutory_priority_rolling_hdv_windows,
    _merge_only_conflict_pair,
    _statutory_priority_windows_with_temporal_filter,
    _starvation_native_handoff_candidate_ids,
    _yielding_hdv_gap_critical_windows,
    _stable_internal_occupancy_interval,
    _sumo_approach_geometry_lane_id,
    _sumo_native_hdv_priority_relations,
    _sumo_native_hdv_yield_pairs,
    _sumo_static_hdv_yield_pairs,
    _sumo_efss_vehicle_speed_caps,
    _sumo_internal_curve_speed_target,
    _sumo_movement_internal_speed_caps,
    _v39_current_lane_is_movement_entry_lane,
    _v39_hdv_yield_preview_reversible,
    _v39_conflict_profile_cap_active,
    _v39_internal_speed_contract_required,
    _unexpected_internal_conflict_vehicle_ids,
    _unresolved_internal_conflicting_vehicle_ids,
    _v39_externally_infeasible_continuity_ids,
    _v39_provisional_continuity_violations,
    _v39_cohort_replan_requests,
    _v39_bounded_work_conserving_precedence_pairs,
    _v39_force_earliest_service_vehicle_ids,
    _v39_kinetic_progress_precedence_pairs,
    _v39_queue_blocked_request_ids,
    _v39_native_icv_priority_tie_precedence_pairs,
    _v39_native_icv_priority_replan_vehicle_ids,
    _v39_transient_service_recovery_deferrals,
    _v39_wait_service_replan_request_ids,
    _verified_native_gap_replan_vehicle_ids,
)
from src.control.v26_residual_runtime import V26ResidualCoordinationProjector
from src.env.state_reader import VehicleState
from src.models.vlm_planner import VLMGuidance
from src.phase.icv_request import ICVRequest


def test_v39_efss_baseline_serves_active_slots_with_zero_residual() -> None:
    policy = V39EFSSBaselinePolicyBackend()
    encoding = SimpleNamespace(icv_slot_vehicle_ids=("icv_a", None, "icv_b"))

    action = policy.select(
        encoding,
        active_slot_mask=np.asarray((1.0, 0.0, 1.0), np.float32),
        simulation_time=10.0,
    ).reshape(3, 4)

    np.testing.assert_array_equal(action[:, 0], np.asarray((1.0, 0.0, 1.0)))
    np.testing.assert_array_equal(action[:, 1], np.asarray((0.5, 0.0, 0.5)))
    np.testing.assert_array_equal(action[:, 2:], np.zeros((3, 2)))
    assert policy.audit()["learned_residual_enabled"] is False


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _manager() -> SpatiotemporalReservationManager:
    return SpatiotemporalReservationManager(
        {
            "matrix": {
                "E_S": {"S_S": {"conflict": True}},
                "S_S": {"E_S": {"conflict": True}},
            }
        },
        ReservationConfig(
            minimum_pet=2.7,
            traversal_seconds=6.5,
            planning_horizon_seconds=30.0,
            maximum_delay_seconds=8.0,
            same_lane_headway_seconds=0.8,
        ),
    )


def _merge_manager() -> SpatiotemporalReservationManager:
    return SpatiotemporalReservationManager(
        {
            "matrix": {
                "E_S": {
                    "S_S": {
                        "conflict": True,
                        "conflict_types": ["trajectory_crossing", "merge"],
                    }
                },
                "S_S": {
                    "E_S": {
                        "conflict": True,
                        "conflict_types": ["trajectory_crossing", "merge"],
                    }
                },
            }
        },
        ReservationConfig(
            minimum_pet=2.7,
            traversal_seconds=6.5,
            planning_horizon_seconds=30.0,
            maximum_delay_seconds=8.0,
            same_lane_headway_seconds=0.8,
        ),
    )


def _request(vehicle_id: str, movement: str, lane: str) -> ICVRequest:
    approach, turn = movement.split("_")
    return ICVRequest(
        vehicle_id=vehicle_id,
        movement_id=movement,
        approach=approach,
        turn=turn,
        lane_id=lane,
        distance_to_stop_line=20.0,
        speed=6.0,
        request_time=0.0,
        waiting_time=0.0,
        estimated_arrival_time=3.0,
        downstream_available=True,
        inside_conflict_zone=False,
    )


def test_v93_yield_preview_does_not_turn_icv_commit_distance_into_virtual_red() -> None:
    """A stoppable ICV may keep an ICV-first preview inside 28 m.

    The HDV response boundary is governed by physical reversibility and the
    HDV stopping envelope, not by an arbitrary stop-line distance threshold.
    """

    icv = SimpleNamespace(
        inside_target_junction=False,
        distance_to_stop_line=20.0,
        speed=8.0,
    )
    hdv = SimpleNamespace(
        inside_target_junction=False,
        distance_to_stop_line=70.0,
        speed=13.0,
    )

    assert _v39_hdv_yield_preview_reversible(
        hdv=hdv,
        icv=icv,
        commit_distance_m=28.0,
        hdv_commit_distance_m=2.0,
        comfortable_deceleration_mps2=2.1,
        hdv_comfortable_deceleration_mps2=4.2,
        stop_line_buffer_m=0.5,
    )


def test_v93_yield_preview_rolls_back_when_icv_is_physically_irreversible() -> None:
    icv = SimpleNamespace(
        inside_target_junction=False,
        distance_to_stop_line=8.0,
        speed=8.0,
    )
    hdv = SimpleNamespace(
        inside_target_junction=False,
        distance_to_stop_line=70.0,
        speed=13.0,
    )

    assert not _v39_hdv_yield_preview_reversible(
        hdv=hdv,
        icv=icv,
        commit_distance_m=28.0,
        hdv_commit_distance_m=2.0,
        comfortable_deceleration_mps2=2.1,
        hdv_comfortable_deceleration_mps2=4.2,
        stop_line_buffer_m=0.5,
    )


def test_v39_new_candidate_atomically_reopens_reversible_cohort() -> None:
    first = _request("first", "E_S", "east")
    second = _request("second", "S_S", "south")
    locked = _request("locked", "E_S", "east_1")

    unchanged, unchanged_reopen = _v39_cohort_replan_requests(
        (first, locked),
        committed_vehicle_ids=frozenset(),
        transaction_locked_vehicle_ids={"locked"},
        provisional_passages={"first": SimpleNamespace()},
        native_no_regret_vehicle_ids=frozenset(),
        deferred_new_vehicle_ids=frozenset(),
        overlaps_provisional=lambda _request, _passage: True,
    )
    reopened, should_reopen = _v39_cohort_replan_requests(
        (first, second, locked),
        committed_vehicle_ids=frozenset(),
        transaction_locked_vehicle_ids={"locked"},
        provisional_passages={"first": SimpleNamespace()},
        native_no_regret_vehicle_ids=frozenset(),
        deferred_new_vehicle_ids=frozenset(),
        overlaps_provisional=lambda _request, _passage: True,
    )

    assert unchanged == ()
    assert unchanged_reopen == frozenset()
    assert tuple(request.vehicle_id for request in reopened) == ("first", "second")
    assert should_reopen == frozenset({"first"})


def test_v39_stopped_hdv_handoff_reopens_locked_vehicle_and_conflict_cohort() -> None:
    locked = _request("locked", "E_S", "east")
    conflicting = _request("conflicting", "S_S", "south")
    unrelated = _request("unrelated", "E_S", "east_1")

    requested, reopened = _v39_cohort_replan_requests(
        (locked, conflicting, unrelated),
        committed_vehicle_ids=frozenset(),
        transaction_locked_vehicle_ids={"locked"},
        provisional_passages={
            "conflicting": SimpleNamespace(),
            "unrelated": SimpleNamespace(),
        },
        native_no_regret_vehicle_ids=frozenset(),
        deferred_new_vehicle_ids=frozenset(),
        overlaps_provisional=lambda _request, _passage: False,
        conflicts_provisional=lambda request, _passage: (
            request.vehicle_id == "locked"
        ),
        forced_reopen_vehicle_ids={"locked"},
    )

    assert tuple(request.vehicle_id for request in requested) == (
        "locked",
        "conflicting",
        "unrelated",
    )
    assert reopened == frozenset({"locked", "conflicting", "unrelated"})


def test_v39_queue_deferral_reopens_only_blocked_option() -> None:
    blocked = _request("blocked", "W_L", "west")
    reachable = _request("reachable", "N_S", "north")
    blocked_passage = SimpleNamespace(
        movement_id=blocked.movement_id,
        lane_id=blocked.lane_id,
    )
    reachable_passage = SimpleNamespace(
        movement_id=reachable.movement_id,
        lane_id=reachable.lane_id,
    )

    requested, reopened = _v39_cohort_replan_requests(
        (blocked, reachable),
        committed_vehicle_ids=frozenset(),
        transaction_locked_vehicle_ids={"blocked", "reachable"},
        provisional_passages={},
        transaction_locked_passages={
            "blocked": blocked_passage,
            "reachable": reachable_passage,
        },
        native_no_regret_vehicle_ids=frozenset(),
        deferred_new_vehicle_ids=frozenset(),
        overlaps_provisional=lambda _request, _passage: False,
        conflicts_provisional=lambda _request, _passage: True,
        forced_reopen_vehicle_ids={"blocked"},
        isolated_forced_reopen_vehicle_ids={"blocked"},
    )

    assert tuple(request.vehicle_id for request in requested) == ("blocked",)
    assert reopened == frozenset({"blocked"})


def test_v39_forced_replan_reopens_same_stream_across_lane_segments() -> None:
    manager = _manager()
    leader = _request("leader", "N_L", "-30_3")
    follower = _request("follower", "N_L", "-19_3")
    leader_passage = SimpleNamespace(
        movement_id=leader.movement_id,
        lane_id=leader.lane_id,
    )
    follower_passage = SimpleNamespace(
        movement_id=follower.movement_id,
        lane_id=follower.lane_id,
    )

    requested, reopened = _v39_cohort_replan_requests(
        (leader, follower),
        committed_vehicle_ids=frozenset(),
        transaction_locked_vehicle_ids={"follower"},
        provisional_passages={"leader": leader_passage},
        transaction_locked_passages={"follower": follower_passage},
        native_no_regret_vehicle_ids=frozenset(),
        deferred_new_vehicle_ids=frozenset(),
        overlaps_provisional=lambda _request, _passage: False,
        conflicts_provisional=lambda request, passage: bool(
            manager.same_entry_stream(
                request.movement_id,
                request.lane_id,
                passage.movement_id,
                passage.lane_id,
            )
            or manager.movements_conflict(
                request.movement_id,
                passage.movement_id,
            )
        ),
        forced_reopen_vehicle_ids={"leader"},
    )

    assert tuple(request.vehicle_id for request in requested) == (
        "leader",
        "follower",
    )
    assert reopened == frozenset({"leader", "follower"})


def test_v103_wait_service_replan_is_latched_after_successful_replacement() -> None:
    waiting = replace(_request("waiting", "E_S", "east"), speed=0.0, waiting_time=5.0)
    moving = replace(_request("moving", "S_S", "south"), waiting_time=5.0)

    first = _v39_wait_service_replan_request_ids(
        (waiting, moving),
        service_order_protection_age_seconds=4.0,
        completed_vehicle_ids=frozenset(),
    )
    after_success = _v39_wait_service_replan_request_ids(
        (waiting, moving),
        service_order_protection_age_seconds=4.0,
        completed_vehicle_ids=first,
    )

    assert first == frozenset({"waiting"})
    assert not after_success


def test_v105_safety_rollback_keeps_earliest_service_while_vehicle_is_moving() -> None:
    replanned = replace(
        _request("replanned", "E_S", "east"),
        speed=8.0,
        waiting_time=0.0,
    )
    overdue = replace(
        _request("overdue", "S_S", "south"),
        speed=0.0,
        waiting_time=5.0,
    )
    blocked = replace(
        _request("blocked", "N_S", "north"),
        downstream_available=False,
    )

    forced = _v39_force_earliest_service_vehicle_ids(
        (replanned, overdue, blocked),
        service_order_protection_age_seconds=4.0,
        rollback_service_priority_vehicle_ids={"replanned", "blocked"},
    )

    assert forced == frozenset({"replanned", "overdue"})


def test_v106_transient_service_recovery_defers_only_reversible_conflicts() -> None:
    manager = _manager()
    service = replace(
        _request("service", "E_S", "east"),
        distance_to_stop_line=0.1,
        speed=0.0,
        estimated_arrival_time=10.2,
    )
    conflict = replace(
        _request("conflict", "S_S", "south"),
        distance_to_stop_line=30.0,
        speed=5.0,
        estimated_arrival_time=16.0,
    )
    concurrent = replace(
        _request("concurrent", "W_S", "west"),
        distance_to_stop_line=30.0,
        speed=5.0,
        estimated_arrival_time=16.0,
    )
    irreversible = replace(
        _request("irreversible", "N_S", "north"),
        distance_to_stop_line=1.0,
        speed=10.0,
        estimated_arrival_time=10.1,
    )
    action = ResidualCoordinationAction(
        simulation_time=10.0,
        intents=tuple(
            ResidualVehicleIntent(
                vehicle_id=request.vehicle_id,
                service_priority=0.5,
                slot_delay_seconds=0.0,
                speed_residual_mps=0.0,
                target_entry_time=request.estimated_arrival_time,
                target_entry_speed_mps=max(0.5, request.speed),
            )
            for request in (conflict, concurrent, irreversible)
        ),
        source="v106_recovery_test",
    )
    efss = EFSSResult(
        simulation_time=10.0,
        slots=(),
        rejections=(
            EFSSRejection(
                "service", "no_trajectory_feasible_slot_within_horizon"
            ),
        ),
    )
    states = {
        request.vehicle_id: SimpleNamespace(
            speed=request.speed,
            distance_to_stop_line=request.distance_to_stop_line,
            inside_target_junction=False,
        )
        for request in (service, conflict, concurrent, irreversible)
    }

    service_ids, deferred_ids = _v39_transient_service_recovery_deferrals(
        action,
        requests=(service, conflict, concurrent, irreversible),
        efss_result=efss,
        service_priority_vehicle_ids={"service"},
        state_by_vehicle=states,
        reservation_manager=manager,
        maximum_service_distance_m=3.0,
        comfortable_deceleration_mps2=2.8,
        control_interval_seconds=0.2,
    )

    assert service_ids == frozenset({"service"})
    assert deferred_ids == frozenset({"conflict"})


def test_v106_service_recovery_ignores_nontransient_efss_failure() -> None:
    manager = _manager()
    service = replace(
        _request("service", "E_S", "east"),
        distance_to_stop_line=0.1,
        speed=0.0,
    )
    conflict = _request("conflict", "S_S", "south")
    action = ResidualCoordinationAction(
        simulation_time=10.0,
        intents=(
            ResidualVehicleIntent(
                vehicle_id="conflict",
                service_priority=0.5,
                slot_delay_seconds=0.0,
                speed_residual_mps=0.0,
                target_entry_time=15.0,
                target_entry_speed_mps=8.0,
            ),
        ),
        source="v106_recovery_test",
    )

    service_ids, deferred_ids = _v39_transient_service_recovery_deferrals(
        action,
        requests=(service, conflict),
        efss_result=EFSSResult(
            simulation_time=10.0,
            slots=(),
            rejections=(EFSSRejection("service", "downstream_blocked"),),
        ),
        service_priority_vehicle_ids={"service"},
        state_by_vehicle={
            "service": SimpleNamespace(
                speed=0.0,
                distance_to_stop_line=0.1,
                inside_target_junction=False,
            ),
            "conflict": SimpleNamespace(
                speed=conflict.speed,
                distance_to_stop_line=conflict.distance_to_stop_line,
                inside_target_junction=False,
            ),
        },
        reservation_manager=manager,
        maximum_service_distance_m=3.0,
        comfortable_deceleration_mps2=2.8,
        control_interval_seconds=0.2,
    )

    assert not service_ids
    assert not deferred_ids


def test_v106_work_conserving_band_precedes_late_soft_service_claim() -> None:
    manager = _manager()
    early = replace(
        _request("early", "S_S", "south"),
        estimated_arrival_time=3.0,
        distance_to_stop_line=30.0,
    )
    late = replace(
        _request("late", "E_S", "east"),
        estimated_arrival_time=10.0,
        distance_to_stop_line=100.0,
    )
    intents = (
        ResidualVehicleIntent("early", 0.0, 0.0, 0.0, 3.0, 8.0),
        ResidualVehicleIntent("late", 1.0, 0.0, 0.0, 10.0, 8.0),
    )
    graph = TransactionalSTGraph(
        manager,
        TransactionalSTGraphConfig(
            work_conserving_arrival_band_seconds=2.0,
        ),
    )

    ordered = graph.ordered_intents(
        intents,
        simulation_time=0.0,
        request_by_id={"early": early, "late": late},
        service_order_priority_vehicle_ids={"late"},
    )

    assert [intent.vehicle_id for intent in ordered] == ["early", "late"]


def test_v106_work_conserving_band_retains_actor_order_for_close_arrivals() -> None:
    manager = _manager()
    early = replace(
        _request("early", "S_S", "south"),
        estimated_arrival_time=3.0,
        distance_to_stop_line=30.0,
    )
    preferred = replace(
        _request("preferred", "E_S", "east"),
        estimated_arrival_time=4.0,
        distance_to_stop_line=35.0,
    )
    intents = (
        ResidualVehicleIntent("early", 0.0, 0.0, 0.0, 3.0, 8.0),
        ResidualVehicleIntent("preferred", 1.0, 0.0, 0.0, 4.0, 8.0),
    )
    graph = TransactionalSTGraph(
        manager,
        TransactionalSTGraphConfig(
            work_conserving_arrival_band_seconds=2.0,
        ),
    )

    ordered = graph.ordered_intents(
        intents,
        simulation_time=0.0,
        request_by_id={"early": early, "preferred": preferred},
    )

    assert [intent.vehicle_id for intent in ordered] == ["preferred", "early"]


def test_v124_kinetic_progress_precedes_slower_reversible_close_arrival() -> None:
    manager = _manager()
    progress = replace(
        _request("progress", "E_S", "east"),
        distance_to_stop_line=47.17,
        speed=13.89,
        request_time=21.4,
        estimated_arrival_time=32.80,
    )
    yielding = replace(
        _request("yielding", "S_S", "south"),
        distance_to_stop_line=15.11,
        speed=6.35,
        request_time=16.8,
        estimated_arrival_time=31.15,
    )

    def pairs(
        *,
        progress_request: ICVRequest = progress,
        yielding_request: ICVRequest = yielding,
        yielding_priority: float = 0.56,
        native_ids: set[str] | frozenset[str] = frozenset({"progress"}),
        existing: set[tuple[str, str]] | frozenset[tuple[str, str]] = frozenset(),
    ) -> frozenset[tuple[str, str]]:
        action = ResidualCoordinationAction(
            simulation_time=29.4,
            intents=(
                ResidualVehicleIntent(
                    "progress", 0.46, 0.0, 0.0, 32.80, 13.89
                ),
                ResidualVehicleIntent(
                    "yielding", yielding_priority, 0.0, 0.0, 31.15, 6.35
                ),
            ),
            source="v124_test",
        )
        return _v39_kinetic_progress_precedence_pairs(
            (progress_request, yielding_request),
            action,
            reservation_manager=manager,
            simulation_time=29.4,
            native_progress_vehicle_ids=native_ids,
            existing_precedence_pairs=existing,
        )

    assert pairs() == frozenset({("progress", "yielding")})
    assert not pairs(native_ids=frozenset())
    assert not pairs(yielding_request=replace(yielding, waiting_time=4.0))
    assert not pairs(
        progress_request=replace(progress, estimated_arrival_time=33.3)
    )
    assert not pairs(yielding_priority=0.59)
    assert not pairs(progress_request=replace(progress, distance_to_stop_line=70.0))
    assert not pairs(existing=frozenset({("yielding", "progress")}))


def test_v112_one_free_flow_icv_may_precede_unexecutable_rollback_claim() -> None:
    manager = _manager()
    claimant = replace(
        _request("claimant", "S_S", "south"),
        distance_to_stop_line=0.1,
        speed=0.0,
        request_time=70.0,
        waiting_time=5.6,
        estimated_arrival_time=94.2,
    )
    rolling = replace(
        _request("rolling", "E_S", "east"),
        distance_to_stop_line=123.0,
        speed=13.0,
        request_time=91.8,
        waiting_time=0.0,
        estimated_arrival_time=102.5,
    )
    action = ResidualCoordinationAction(
        simulation_time=93.6,
        intents=(
            ResidualVehicleIntent("claimant", 0.48, 0.0, 0.0, 99.2, 0.5),
            ResidualVehicleIntent("rolling", 0.52, 0.0, 0.0, 102.5, 13.0),
        ),
        source="v112_test",
    )
    slots = {
        "claimant": EarliestFeasibleSafeSlot(
            "claimant",
            "S_S",
            "south",
            99.2,
            107.2,
            0.5,
            94.2,
            True,
        ),
        "rolling": EarliestFeasibleSafeSlot(
            "rolling",
            "E_S",
            "east",
            102.5,
            110.5,
            13.0,
            102.5,
            False,
        ),
    }
    states = {
        "claimant": SimpleNamespace(
            waiting_time=5.6,
            speed=0.0,
            distance_to_stop_line=0.1,
            inside_target_junction=False,
        ),
        "rolling": SimpleNamespace(
            waiting_time=0.0,
            speed=13.0,
            distance_to_stop_line=123.0,
            inside_target_junction=False,
        ),
    }

    pairs = _v39_bounded_work_conserving_precedence_pairs(
        (claimant, rolling),
        action,
        efss_by_vehicle=slots,
        state_by_vehicle=states,
        reservation_manager=manager,
        simulation_time=93.6,
        rollback_count_by_vehicle={"claimant": 9},
        rollback_service_priority_vehicle_ids={"claimant"},
    )

    assert pairs == frozenset({("rolling", "claimant")})
    ordered = TransactionalSTGraph(manager).ordered_intents(
        action.intents,
        simulation_time=93.6,
        request_by_id={"claimant": claimant, "rolling": rolling},
        statutory_precedence_pairs=pairs,
        service_order_priority_vehicle_ids={"claimant"},
    )
    assert [intent.vehicle_id for intent in ordered] == ["rolling", "claimant"]


def test_v112_work_conserving_bypass_is_bounded_and_requires_a_real_gap() -> None:
    manager = _manager()
    claimant = replace(
        _request("claimant", "S_S", "south"),
        distance_to_stop_line=0.1,
        speed=0.0,
        request_time=70.0,
        waiting_time=5.6,
        estimated_arrival_time=94.2,
    )
    rolling = replace(
        _request("rolling", "E_S", "east"),
        distance_to_stop_line=123.0,
        speed=13.0,
        request_time=91.8,
        estimated_arrival_time=102.5,
    )
    action = ResidualCoordinationAction(
        simulation_time=93.6,
        intents=(
            ResidualVehicleIntent("claimant", 0.48, 0.0, 0.0, 99.2, 0.5),
            ResidualVehicleIntent("rolling", 0.52, 0.0, 0.0, 102.5, 13.0),
        ),
        source="v112_test",
    )
    claimant_slot = EarliestFeasibleSafeSlot(
        "claimant", "S_S", "south", 99.2, 107.2, 0.5, 94.2, True
    )
    delayed_rolling_slot = EarliestFeasibleSafeSlot(
        "rolling", "E_S", "east", 103.0, 111.0, 13.0, 102.5, False
    )
    states = {
        "claimant": SimpleNamespace(
            waiting_time=5.6,
            speed=0.0,
            distance_to_stop_line=0.1,
            inside_target_junction=False,
        ),
        "rolling": SimpleNamespace(
            waiting_time=0.0,
            speed=13.0,
            distance_to_stop_line=123.0,
            inside_target_junction=False,
        ),
    }
    kwargs = dict(
        efss_by_vehicle={
            "claimant": claimant_slot,
            "rolling": delayed_rolling_slot,
        },
        state_by_vehicle=states,
        reservation_manager=manager,
        simulation_time=93.6,
        rollback_count_by_vehicle={"claimant": 9},
        rollback_service_priority_vehicle_ids={"claimant"},
    )

    assert not _v39_bounded_work_conserving_precedence_pairs(
        (claimant, rolling), action, **kwargs
    )
    kwargs["efss_by_vehicle"] = {
        "claimant": claimant_slot,
        "rolling": replace(
            delayed_rolling_slot,
            earliest_entry_time=102.5,
        ),
    }
    kwargs["rollback_count_by_vehicle"] = {"claimant": 9, "rolling": 1}
    assert not _v39_bounded_work_conserving_precedence_pairs(
        (claimant, rolling), action, **kwargs
    )
    assert _v39_bounded_work_conserving_precedence_pairs(
        (claimant, rolling),
        action,
        maximum_candidate_rollback_count=1,
        **kwargs,
    ) == frozenset({("rolling", "claimant")})
    assert not _v39_bounded_work_conserving_precedence_pairs(
        (claimant, rolling),
        action,
        eligible_claimant_vehicle_ids=frozenset(),
        maximum_candidate_rollback_count=1,
        **kwargs,
    )
    assert _v39_bounded_work_conserving_precedence_pairs(
        (claimant, rolling),
        action,
        eligible_claimant_vehicle_ids={"claimant"},
        maximum_candidate_rollback_count=1,
        **kwargs,
    ) == frozenset({("rolling", "claimant")})
    assert not _v39_bounded_work_conserving_precedence_pairs(
        (claimant, rolling),
        action,
        minimum_claimant_efss_delay_seconds=6.0,
        maximum_candidate_rollback_count=1,
        **kwargs,
    )
    assert not _v39_bounded_work_conserving_precedence_pairs(
        (claimant, rolling),
        action,
        used_claimant_vehicle_ids={"claimant"},
        maximum_candidate_rollback_count=1,
        **kwargs,
    )
    assert not _v39_bounded_work_conserving_precedence_pairs(
        (claimant, rolling),
        action,
        existing_precedence_pairs={("claimant", "rolling")},
        maximum_candidate_rollback_count=1,
        **kwargs,
    )


def test_v108_native_icv_priority_is_only_a_residual_close_arrival_tie_break() -> None:
    movement_map = {
        "sumo_junction_id": "82",
        "movements": (
            {
                "movement": "N_S",
                "turn": "S",
                "connectivity_verified": True,
            },
            {
                "movement": "S_L",
                "turn": "L",
                "connectivity_verified": True,
            },
        ),
        "sumo_priority_contract": {
            "schema_version": "sumo_movement_priority_contract_v1",
            "source": "sumo_junction_request_response_matrix",
            "junction_id": "82",
            "priority_relations": (
                {
                    "priority_movement": "N_S",
                    "yielding_movement": "S_L",
                },
            ),
        },
    }
    manager = SpatiotemporalReservationManager(
        {
            "matrix": {
                "N_S": {"S_L": {"conflict": True}},
                "S_L": {"N_S": {"conflict": True}},
            }
        }
    )
    native_priority = replace(
        _request("native_priority", "N_S", "north"),
        estimated_arrival_time=10.9,
    )
    yielding = replace(
        _request("yielding", "S_L", "south"),
        estimated_arrival_time=10.0,
    )

    def pairs(
        *,
        priority_score: float = 0.48,
        yielding_score: float = 0.52,
        priority_request: ICVRequest = native_priority,
        yielding_request: ICVRequest = yielding,
    ) -> frozenset[tuple[str, str]]:
        action = ResidualCoordinationAction(
            simulation_time=7.0,
            intents=(
                ResidualVehicleIntent(
                    priority_request.vehicle_id,
                    priority_score,
                    0.0,
                    0.0,
                    priority_request.estimated_arrival_time,
                    priority_request.speed,
                ),
                ResidualVehicleIntent(
                    yielding_request.vehicle_id,
                    yielding_score,
                    0.0,
                    0.0,
                    yielding_request.estimated_arrival_time,
                    yielding_request.speed,
                ),
            ),
            source="v108_test",
        )
        return _v39_native_icv_priority_tie_precedence_pairs(
            (priority_request, yielding_request),
            action,
            movement_map=movement_map,
            reservation_manager=manager,
            simulation_time=7.0,
            maximum_priority_arrival_lag_seconds=1.0,
            actor_override_margin=0.1,
            service_order_protection_age_seconds=4.0,
            service_order_protection_distance_m=3.0,
            turn_hierarchy_only=True,
        )

    assert pairs() == frozenset({("native_priority", "yielding")})
    assert not pairs(yielding_score=0.60)
    assert not pairs(
        yielding_request=replace(yielding, estimated_arrival_time=9.8)
    )
    assert not pairs(yielding_request=replace(yielding, waiting_time=4.0))
    assert not pairs(yielding_request=replace(yielding, waiting_time=4.0))

    committed_priority = replace(
        native_priority,
        distance_to_stop_line=2.0,
        speed=3.0,
    )
    committed_yielding = replace(
        yielding,
        distance_to_stop_line=0.1,
        speed=0.0,
        waiting_time=4.0,
    )
    committed_action = ResidualCoordinationAction(
        simulation_time=7.0,
        intents=(
            ResidualVehicleIntent(
                committed_priority.vehicle_id,
                0.48,
                0.0,
                0.0,
                committed_priority.estimated_arrival_time,
                committed_priority.speed,
            ),
            ResidualVehicleIntent(
                committed_yielding.vehicle_id,
                0.60,
                0.0,
                0.0,
                committed_yielding.estimated_arrival_time,
                0.3,
            ),
        ),
        source="v117_physical_order_lock_test",
    )
    assert _v39_native_icv_priority_tie_precedence_pairs(
        (committed_priority, committed_yielding),
        committed_action,
        movement_map=movement_map,
        reservation_manager=manager,
        simulation_time=7.0,
        maximum_priority_arrival_lag_seconds=1.0,
        actor_override_margin=0.1,
        service_order_protection_age_seconds=4.0,
        service_order_protection_distance_m=3.0,
        turn_hierarchy_only=True,
    ) == frozenset({("native_priority", "yielding")})

    young_rollback = replace(yielding, request_time=6.0)
    young_rollback_action = ResidualCoordinationAction(
        simulation_time=7.0,
        intents=(
            ResidualVehicleIntent(
                native_priority.vehicle_id,
                0.48,
                0.0,
                0.0,
                native_priority.estimated_arrival_time,
                native_priority.speed,
            ),
            ResidualVehicleIntent(
                young_rollback.vehicle_id,
                0.52,
                0.0,
                0.0,
                young_rollback.estimated_arrival_time,
                young_rollback.speed,
            ),
        ),
        source="v109_test",
    )
    assert _v39_native_icv_priority_tie_precedence_pairs(
        (native_priority, young_rollback),
        young_rollback_action,
        movement_map=movement_map,
        reservation_manager=manager,
        simulation_time=7.0,
        maximum_priority_arrival_lag_seconds=1.0,
        actor_override_margin=0.1,
        service_order_protection_age_seconds=4.0,
        service_order_protection_distance_m=3.0,
        turn_hierarchy_only=True,
        service_order_priority_vehicle_ids={"yielding"},
    ) == frozenset({("native_priority", "yielding")})
    assert not _v39_native_icv_priority_tie_precedence_pairs(
        (native_priority, yielding),
        ResidualCoordinationAction(
            simulation_time=7.0,
            intents=young_rollback_action.intents,
            source="v109_test",
        ),
        movement_map=movement_map,
        reservation_manager=manager,
        simulation_time=7.0,
        maximum_priority_arrival_lag_seconds=1.0,
        actor_override_margin=0.1,
        service_order_protection_age_seconds=4.0,
        service_order_protection_distance_m=3.0,
        turn_hierarchy_only=True,
        service_order_priority_vehicle_ids={"yielding"},
    )

    yielding_passage = PreparedResidualPassage(
        vehicle_id="yielding",
        movement_id="S_L",
        lane_id="south",
        entry_time=10.0,
        exit_time=16.5,
        target_entry_speed_mps=6.0,
        efss_earliest_entry_time=10.0,
        physical_earliest_entry_time=10.0,
        requested_delay_seconds=0.0,
        decoder_shift_seconds=0.0,
        service_priority=0.52,
    )
    assert _v39_native_icv_priority_replan_vehicle_ids(
        {("native_priority", "yielding")},
        accepted_passages={"yielding": yielding_passage},
        committed_vehicle_ids=frozenset(),
    ) == frozenset({"native_priority", "yielding"})
    assert not _v39_native_icv_priority_replan_vehicle_ids(
        {("native_priority", "yielding")},
        accepted_passages={"yielding": yielding_passage},
        committed_vehicle_ids={"yielding"},
    )


def test_v39_verified_native_gap_is_replanned_once_until_invalidated() -> None:
    pairs = frozenset({("hdv", "icv")})

    assert _verified_native_gap_replan_vehicle_ids(
        pairs,
        accepted_vehicle_ids={"icv"},
        committed_vehicle_ids=frozenset(),
        locked_vehicle_ids=frozenset(),
    ) == frozenset({"icv"})
    assert not _verified_native_gap_replan_vehicle_ids(
        pairs,
        accepted_vehicle_ids={"icv"},
        committed_vehicle_ids=frozenset(),
        locked_vehicle_ids={"icv"},
    )
    assert not _verified_native_gap_replan_vehicle_ids(
        pairs,
        accepted_vehicle_ids={"icv"},
        committed_vehicle_ids={"icv"},
        locked_vehicle_ids=frozenset(),
    )


def test_v39_released_anchor_keeps_reopening_reversible_successor() -> None:
    released = _request("released", "S_S", "south")
    successor = _request("successor", "W_S", "west")

    requested, reopened = _v39_cohort_replan_requests(
        (released, successor),
        committed_vehicle_ids=frozenset(),
        transaction_locked_vehicle_ids=frozenset(),
        provisional_passages={"successor": SimpleNamespace()},
        native_no_regret_vehicle_ids=frozenset(),
        deferred_new_vehicle_ids={"released"},
        anchored_vehicle_ids={"released"},
        overlaps_provisional=lambda request, _passage: (
            request.vehicle_id == "released"
        ),
    )

    assert tuple(request.vehicle_id for request in requested) == (
        "released",
        "successor",
    )
    assert reopened == frozenset({"successor"})

    requested, reopened = _v39_cohort_replan_requests(
        (released, successor),
        committed_vehicle_ids=frozenset(),
        transaction_locked_vehicle_ids=frozenset(),
        provisional_passages={"successor": SimpleNamespace()},
        native_no_regret_vehicle_ids=frozenset(),
        deferred_new_vehicle_ids={"released"},
        anchored_vehicle_ids={"released"},
        overlaps_provisional=lambda _request, _passage: False,
        conflicts_provisional=lambda request, _passage: (
            request.vehicle_id == "released"
        ),
    )

    assert tuple(request.vehicle_id for request in requested) == (
        "released",
        "successor",
    )
    assert reopened == frozenset({"successor"})

    # Once a successful atomic replacement deliberately displaces the old
    # successor, its continuity anchor is ended.  The still-active request is
    # considered again, but its deferred option cannot evict the new winner.
    requested, reopened = _v39_cohort_replan_requests(
        (released, successor),
        committed_vehicle_ids=frozenset(),
        transaction_locked_vehicle_ids=frozenset(),
        provisional_passages={"released": SimpleNamespace()},
        native_no_regret_vehicle_ids=frozenset(),
        deferred_new_vehicle_ids={"successor"},
        anchored_vehicle_ids={"released"},
        overlaps_provisional=lambda request, _passage: (
            request.vehicle_id == "successor"
        ),
    )

    assert tuple(request.vehicle_id for request in requested) == ("successor",)
    assert reopened == frozenset()


def test_v39_reopened_provisional_is_not_a_hard_transaction_window() -> None:
    provisional = PreparedResidualPassage(
        vehicle_id="provisional",
        movement_id="E_S",
        lane_id="east",
        entry_time=10.0,
        exit_time=16.5,
        target_entry_speed_mps=8.0,
        efss_earliest_entry_time=10.0,
        physical_earliest_entry_time=9.0,
        requested_delay_seconds=0.0,
        decoder_shift_seconds=0.0,
        service_priority=0.8,
    )
    locked = replace(
        provisional,
        vehicle_id="locked",
        movement_id="S_S",
        lane_id="south",
        entry_time=18.0,
        exit_time=24.5,
    )
    controller = object.__new__(V39ModelDrivenController)
    controller._provisional_passages = {"provisional": provisional}
    controller._transaction_locked_passages = {"locked": locked}
    controller._committed_passages = {}

    stable = controller._with_reserved_windows(())
    reopened = controller._with_reserved_windows(
        (), excluded_provisional_vehicle_ids={"provisional"}
    )
    reopened_locked = controller._with_reserved_windows(
        (), excluded_provisional_vehicle_ids={"locked"}
    )

    assert {window.vehicle_id for window in stable} == {"provisional", "locked"}
    assert {window.vehicle_id for window in reopened} == {"locked"}
    assert {window.vehicle_id for window in reopened_locked} == {"provisional"}


def test_v39_replan_cannot_accumulate_unbounded_delay_or_drop_old_slot() -> None:
    original = PreparedResidualPassage(
        vehicle_id="old",
        movement_id="E_S",
        lane_id="east",
        entry_time=10.0,
        exit_time=16.5,
        target_entry_speed_mps=8.0,
        efss_earliest_entry_time=10.0,
        physical_earliest_entry_time=9.0,
        requested_delay_seconds=0.0,
        decoder_shift_seconds=0.0,
        service_priority=0.8,
    )
    bounded = replace(original, entry_time=12.5, exit_time=19.0)
    excessive = replace(original, entry_time=13.1, exit_time=19.6)

    assert not _v39_provisional_continuity_violations(
        (bounded,),
        protected_vehicle_ids={"old"},
        required_vehicle_ids={"old"},
        previous_passages={"old": original},
        anchor_entry_times={"old": 10.0},
        minimum_safe_entry_times={"old": 10.0},
        maximum_cumulative_delay_seconds=3.0,
    )
    assert _v39_provisional_continuity_violations(
        (excessive,),
        protected_vehicle_ids={"old"},
        required_vehicle_ids={"old"},
        previous_passages={"old": original},
        anchor_entry_times={"old": 10.0},
        minimum_safe_entry_times={"old": 10.0},
        maximum_cumulative_delay_seconds=3.0,
    ) == {"old"}

    # An external occupancy may move EFSS beyond the policy drift cap.  That
    # unavoidable safety delay is valid, while any additional Actor delay is
    # still rejected.
    safety_shifted = replace(original, entry_time=15.0, exit_time=21.5)
    policy_shifted = replace(original, entry_time=15.1, exit_time=21.6)
    assert not _v39_provisional_continuity_violations(
        (safety_shifted,),
        protected_vehicle_ids={"old"},
        required_vehicle_ids={"old"},
        previous_passages={},
        anchor_entry_times={"old": 10.0},
        minimum_safe_entry_times={"old": 15.0},
        maximum_cumulative_delay_seconds=3.0,
    )
    assert _v39_provisional_continuity_violations(
        (policy_shifted,),
        protected_vehicle_ids={"old"},
        required_vehicle_ids={"old"},
        previous_passages={},
        anchor_entry_times={"old": 10.0},
        minimum_safe_entry_times={"old": 15.0},
        maximum_cumulative_delay_seconds=3.0,
    ) == {"old"}
    assert _v39_provisional_continuity_violations(
        (),
        protected_vehicle_ids={"old"},
        required_vehicle_ids={"old"},
        previous_passages={"old": original},
        anchor_entry_times={"old": 10.0},
        minimum_safe_entry_times={"old": 10.0},
        maximum_cumulative_delay_seconds=3.0,
    ) == {"old"}


def test_v55_defers_only_externally_infeasible_continuity_candidates() -> None:
    deferred = _v39_externally_infeasible_continuity_ids(
        required_vehicle_ids={"hdv_blocked", "trajectory_blocked", "actor_denied"},
        continuity_candidate_vehicle_ids={
            "hdv_blocked",
            "trajectory_blocked",
            "actor_denied",
            "not_required",
        },
        efss_rejection_reasons={
            "hdv_blocked": "no_joint_reservation_trajectory_slot_within_horizon",
            "actor_denied": "actor_slot_pending",
            "not_required": "outside_efss_horizon",
        },
        trajectory_rejected_vehicle_ids={"trajectory_blocked"},
    )

    assert deferred == {"hdv_blocked", "trajectory_blocked"}


def test_v39_required_commitment_keeps_actor_residual_below_service_threshold() -> None:
    manager = _manager()
    request = _request("old", "E_S", "east")
    efss = compute_earliest_feasible_safe_slots(
        requests=(request,),
        simulation_time=0.0,
        fixed_occupancies=(),
        reservation_manager=manager,
        config=EFSSConfig(maximum_controlled_icvs=32),
    )
    action = np.zeros(128, np.float32)
    action[:4] = (0.1, 0.7, 0.25, 0.2)

    decoded = V39FeasibleResidualCodec().decode(
        action,
        slot_vehicle_ids=("old", *(None for _ in range(31))),
        efss_result=efss,
        simulation_time=0.0,
        source="test_actor",
        required_vehicle_ids={"old"},
    )

    assert decoded.service_scores["old"] == pytest.approx(0.1)
    assert decoded.selected_slot_mask[0] == 1.0
    assert decoded.residual_action.intents[0].service_priority == pytest.approx(0.7)


def test_v39_anchored_efss_bounds_policy_delay_but_not_safety_delay() -> None:
    slot = EarliestFeasibleSafeSlot(
        vehicle_id="old",
        movement_id="E_S",
        lane_id="east",
        earliest_entry_time=15.0,
        latest_entry_time=23.0,
        baseline_entry_speed_mps=8.0,
        natural_entry_time=11.0,
        requires_stop=False,
    )
    efss = EFSSResult(simulation_time=8.0, slots=(slot,), rejections=())

    bounded, count, contraction = _bound_anchored_efss_replan_delays(
        efss,
        anchor_entry_times={"old": 10.0},
        maximum_cumulative_delay_seconds=3.0,
    )

    # Safety has already moved earliest past anchor + 3 s, so the residual set
    # collapses to that safe instant rather than becoming infeasible.
    assert bounded.slots[0].earliest_entry_time == 15.0
    assert bounded.slots[0].latest_entry_time == 15.0
    assert count == 1
    assert contraction == pytest.approx(8.0)


def test_v39_atomic_replan_serves_older_anchor_before_later_conflict() -> None:
    manager = _manager()
    old = _request("old", "E_S", "east")
    later = ICVRequest(
        **{
            **_request("later", "S_S", "south").__dict__,
            "request_time": 4.0,
        }
    )
    requests = (old, later)
    efss = compute_earliest_feasible_safe_slots(
        requests=requests,
        simulation_time=5.0,
        fixed_occupancies=(),
        reservation_manager=manager,
        config=EFSSConfig(maximum_controlled_icvs=32),
    )
    slots = efss.by_vehicle_id()
    action = ResidualCoordinationAction(
        simulation_time=5.0,
        intents=(
            ResidualVehicleIntent(
                vehicle_id="later",
                service_priority=1.0,
                slot_delay_seconds=0.0,
                speed_residual_mps=0.0,
                target_entry_time=slots["later"].earliest_entry_time,
                target_entry_speed_mps=slots["later"].baseline_entry_speed_mps,
            ),
            ResidualVehicleIntent(
                vehicle_id="old",
                service_priority=0.0,
                slot_delay_seconds=0.0,
                speed_residual_mps=0.0,
                target_entry_time=slots["old"].earliest_entry_time,
                target_entry_speed_mps=slots["old"].baseline_entry_speed_mps,
            ),
        ),
        source="adversarial_actor",
    )
    graph = TransactionalSTGraph(
        manager,
        TransactionalSTGraphConfig(
            strict_actor_timing=True,
            enforce_service_order_protection=True,
        ),
    )

    transaction = graph.prepare(
        action=action,
        requests=requests,
        efss_by_vehicle=slots,
        service_order_priority_vehicle_ids={"old", "later"},
    )

    assert [passage.vehicle_id for passage in transaction.prepared_passages] == ["old"]
    assert [(row.vehicle_id, row.reason) for row in transaction.rejections] == [
        ("later", "actor_slot_conflict_rejected")
    ]


def test_v96_predecessor_rollback_atomically_removes_reversible_successor() -> None:
    manager = _manager()
    old = _request("old", "E_S", "east")
    later = _request("later", "S_S", "south")
    slots = {
        request.vehicle_id: EarliestFeasibleSafeSlot(
            vehicle_id=request.vehicle_id,
            movement_id=request.movement_id,
            lane_id=request.lane_id,
            earliest_entry_time=3.0,
            latest_entry_time=30.0,
            baseline_entry_speed_mps=8.0,
            natural_entry_time=3.0,
            requires_stop=False,
        )
        for request in (old, later)
    }
    action = ResidualCoordinationAction(
        simulation_time=0.0,
        intents=tuple(
            ResidualVehicleIntent(
                vehicle_id=vehicle_id,
                service_priority=priority,
                slot_delay_seconds=0.0,
                speed_residual_mps=0.0,
                target_entry_time=3.0,
                target_entry_speed_mps=8.0,
            )
            for vehicle_id, priority in (("old", 1.0), ("later", 0.0))
        ),
        source="test_actor",
    )
    graph = TransactionalSTGraph(
        manager,
        TransactionalSTGraphConfig(maximum_schedule_delay_seconds=30.0),
    )
    transaction = graph.prepare(
        action=action,
        requests=(old, later),
        efss_by_vehicle=slots,
    )
    passages = {
        passage.vehicle_id: passage for passage in transaction.prepared_passages
    }

    assert passages["later"].transaction_predecessor_ids == ("old",)

    controller = object.__new__(V39ModelDrivenController)
    controller.reservation_manager = manager
    controller._accepted_passages = dict(passages)
    controller._provisional_passages = {"old": passages["old"]}
    controller._transaction_locked_passages = {"later": passages["later"]}
    controller._committed_passages = {}
    controller._provisional_anchor_entry_times = {}
    controller._provisional_observed_hdv_ids = {}
    controller._transaction_observed_hdv_ids = {}
    controller._required_replan_hdv_ids = {}
    controller._trajectory_profiles = {}
    controller._provisional_profile_bound_vehicle_ids = set()
    controller._verified_native_gap_locked_vehicle_ids = set()
    controller._externally_invalidated_anchor_vehicle_ids = set()
    controller.v39_same_stream_dependency_rollback_count = 0
    controller.v39_same_stream_dependency_rollback_vehicle_ids = set()
    controller.v39_transaction_dependency_rollback_count = 0
    controller.v39_transaction_dependency_rollback_vehicle_ids = set()

    controller._drop_passage("old")

    assert not controller._accepted_passages
    assert not controller._transaction_locked_passages
    assert controller.v39_same_stream_dependency_rollback_count == 0
    assert controller.v39_transaction_dependency_rollback_count == 1
    assert controller.v39_transaction_dependency_rollback_vehicle_ids == {"later"}


def test_v39_codec_masks_slots_and_keeps_residuals_inside_efss() -> None:
    manager = _manager()
    request = _request("icv", "E_S", "east")
    efss = compute_earliest_feasible_safe_slots(
        requests=(request,),
        simulation_time=0.0,
        fixed_occupancies=(),
        reservation_manager=manager,
        config=EFSSConfig(maximum_controlled_icvs=32),
    )
    action = np.zeros(128, np.float32)
    action[:4] = (0.9, 0.69498695, 0.5, 0.25)
    decoded = V39FeasibleResidualCodec(V39ActionConfig()).decode(
        action,
        slot_vehicle_ids=("icv", *(None for _ in range(31))),
        efss_result=efss,
        simulation_time=0.0,
        source="test_actor",
    )

    assert decoded.raw_action.shape == (128,)
    assert decoded.raw_action[1] == pytest.approx(0.69498695)
    assert decoded.model_action[1] == pytest.approx(0.7)
    assert decoded.active_slot_mask.sum() == 1
    assert decoded.selected_slot_mask.sum() == 1
    intent = decoded.residual_action.intents[0]
    slot = efss.slots[0]
    assert (
        slot.earliest_entry_time <= intent.target_entry_time <= slot.latest_entry_time
    )
    assert intent.target_entry_speed_mps <= slot.baseline_entry_speed_mps
    assert intent.service_priority == pytest.approx(0.7)


def test_v104_priority_quantization_neutralizes_untrained_actor_jitter() -> None:
    assert quantize_v39_service_priority(0.49498695, step=0.02) == pytest.approx(
        0.5
    )
    assert quantize_v39_service_priority(0.5, step=0.02) == pytest.approx(0.5)
    assert quantize_v39_service_priority(0.48, step=0.02) == pytest.approx(0.48)
    assert quantize_v39_service_priority(0.52, step=0.02) == pytest.approx(0.52)
    with pytest.raises(ValueError, match="evenly divide"):
        V39ActionConfig(service_priority_quantization_step=0.03)


def test_v39_native_hdv_prediction_brakes_to_turn_speed_cap() -> None:
    travel_time, entry_speed = _native_hdv_stopline_prediction(
        distance_m=99.8,
        current_speed_mps=13.817,
        movement_speed_cap_mps=7.326,
        comfortable_deceleration_mps2=4.2,
    )

    assert travel_time == pytest.approx(7.58, abs=0.02)
    assert travel_time > 99.8 / 13.817
    assert entry_speed == pytest.approx(7.326)

    short_time, short_entry_speed = _native_hdv_stopline_prediction(
        distance_m=11.942,
        current_speed_mps=12.845,
        movement_speed_cap_mps=7.326,
        comfortable_deceleration_mps2=4.2,
    )
    assert short_time == pytest.approx(1.14, abs=0.02)
    assert short_entry_speed > 7.326


def test_v39_rolling_efss_uses_executed_s_curve_after_turn_speed_cap() -> None:
    manager = _manager()
    request = ICVRequest(
        vehicle_id="veh_00065_E_L",
        movement_id="E_L",
        approach="E",
        turn="L",
        lane_id="-66_3",
        distance_to_stop_line=98.704,
        speed=13.89,
        acceleration=0.0,
        request_time=550.0,
        waiting_time=0.0,
        estimated_arrival_time=557.106,
        downstream_available=True,
        inside_conflict_zone=False,
    )
    conservative_entry = 558.5616061631273
    slot = EarliestFeasibleSafeSlot(
        vehicle_id=request.vehicle_id,
        movement_id=request.movement_id,
        lane_id=request.lane_id,
        earliest_entry_time=conservative_entry,
        latest_entry_time=conservative_entry + 8.0,
        baseline_entry_speed_mps=7.361208894160978,
        natural_entry_time=557.106,
        requires_stop=False,
        baseline_service_priority=1.0,
        trajectory_earliest_entry_time=conservative_entry,
    )

    refined, count = _refine_rolling_efss_with_jerk_limited_arrivals(
        EFSSResult(550.0, (slot,), ()),
        requests=(request,),
        fixed_occupancies=(),
        reservation_manager=manager,
        maximum_acceleration_mps2=2.6,
        comfortable_deceleration_mps2=3.0,
        maximum_jerk_mps3=5.0,
        control_interval_seconds=0.2,
        minimum_entry_speed_mps=0.5,
    )

    assert count == 1
    assert refined.slots[0].earliest_entry_time == pytest.approx(557.75859056)
    assert refined.slots[0].latest_entry_time == pytest.approx(565.75859056)
    assert refined.slots[0].trajectory_earliest_entry_time == pytest.approx(
        557.75859056
    )


def test_v39_rolling_efss_caps_an_unreachable_free_flow_terminal_speed() -> None:
    manager = _manager()
    request = ICVRequest(
        vehicle_id="veh_00032_N_S",
        movement_id="N_S",
        approach="N",
        turn="S",
        lane_id="-30_1",
        distance_to_stop_line=24.748370247477247,
        speed=7.111346425214197,
        acceleration=0.0,
        request_time=125.4,
        waiting_time=0.0,
        estimated_arrival_time=128.88,
        downstream_available=True,
        inside_conflict_zone=False,
    )
    slot = EarliestFeasibleSafeSlot(
        vehicle_id=request.vehicle_id,
        movement_id=request.movement_id,
        lane_id=request.lane_id,
        earliest_entry_time=135.0903811373193,
        latest_entry_time=143.0903811373193,
        baseline_entry_speed_mps=13.89,
        natural_entry_time=128.88,
        requires_stop=False,
        baseline_service_priority=1.0,
    )

    refined, count = _refine_rolling_efss_with_jerk_limited_arrivals(
        EFSSResult(125.4, (slot,), ()),
        requests=(request,),
        fixed_occupancies=(),
        reservation_manager=manager,
        maximum_acceleration_mps2=2.6,
        comfortable_deceleration_mps2=3.0,
        maximum_jerk_mps3=5.0,
        control_interval_seconds=0.2,
        minimum_entry_speed_mps=0.5,
    )

    assert count == 1
    assert refined.slots[0].earliest_entry_time == pytest.approx(
        slot.earliest_entry_time
    )
    assert refined.slots[0].baseline_entry_speed_mps == pytest.approx(7.93835785)


def test_v39_s_curve_recovers_rolling_slot_rejected_by_quintic_witness() -> None:
    manager = _manager()
    config = JointCoordinationConfig(
        planning_horizon_seconds=30.0,
        maximum_residual_slot_delay_seconds=8.0,
        comfortable_deceleration_mps2=2.8,
    )
    projector = V26ResidualCoordinationProjector(
        manager,
        config,
        allow_future_after_dynamic_occupancy=True,
        trajectory_maximum_deceleration_mps2=2.8,
    )
    request = replace(
        _request("icv", "E_S", "east"),
        distance_to_stop_line=41.968,
        speed=13.89,
        acceleration=0.0,
        estimated_arrival_time=41.968 / 13.89,
    )
    internal_hdv = ReservationWindow(
        vehicle_id="hdv_inside",
        movement_id="S_S",
        lane_id="south",
        entry_time=0.0,
        exit_time=4.0,
        natural_entry_time=0.0,
        source="sumo_native_hdv_internal_geometry",
        blocks_until_vehicle_clears=True,
    )
    reservation = projector.compute_reservation_efss(
        requests=(request,),
        simulation_time=0.0,
        fixed_occupancies=(internal_hdv,),
    )
    conservative = projector.compute_efss(
        requests=(request,),
        simulation_time=0.0,
        fixed_occupancies=(internal_hdv,),
    )

    recovered, recovered_ids = _recover_rolling_s_curve_efss_slots(
        conservative,
        reservation_efss=reservation,
        requests=(request,),
        fixed_occupancies=(internal_hdv,),
        reservation_manager=manager,
        planning_horizon_seconds=30.0,
        maximum_acceleration_mps2=2.6,
        comfortable_deceleration_mps2=2.8,
        maximum_jerk_mps3=5.0,
        control_interval_seconds=0.2,
        minimum_entry_speed_mps=0.5,
    )

    assert not conservative.slots
    assert conservative.rejections[0].reason == (
        "no_joint_reservation_trajectory_slot_within_horizon"
    )
    assert recovered_ids == ("icv",)
    assert not recovered.rejections
    assert recovered.slots[0].earliest_entry_time == pytest.approx(9.2)
    assert 0.5 < recovered.slots[0].baseline_entry_speed_mps < 4.0
    assert recovered.slots[0].trajectory_earliest_entry_time < 9.2


def test_v53_pair_local_profile_restores_real_seed42_hidden_feasible_slot() -> None:
    matrix = json.loads(
        (PROJECT_ROOT / "data/metadata/junction_82_conflict_matrix.json").read_text(
            encoding="utf-8"
        )
    )
    movement_map = json.loads(
        (PROJECT_ROOT / "data/metadata/movement_map.json").read_text(encoding="utf-8")
    )
    manager = SpatiotemporalReservationManager(
        matrix,
        ReservationConfig(
            minimum_pet=2.0,
            traversal_seconds=6.5,
            maximum_delay_seconds=30.0,
            planning_horizon_seconds=30.0,
            same_lane_headway_seconds=0.8,
            conflict_entry_offset_seconds=3.8,
            conflict_occupancy_seconds=1.5,
            conflict_point_path_distance_m=52.5,
            conflict_prediction_acceleration_mps2=2.6,
        ),
    )
    config = JointCoordinationConfig(
        maximum_controlled_icvs=32,
        planning_horizon_seconds=30.0,
        traversal_seconds=6.5,
        minimum_entry_speed_mps=6.0,
        maximum_entry_speed_mps=13.89,
        maximum_acceleration_mps2=2.6,
        comfortable_deceleration_mps2=2.8,
        control_interval_seconds=0.2,
        conflict_point_profile_enabled=True,
        minimum_conflict_profile_speed_mps=3.0,
        maximum_conflict_profile_speed_mps=13.89,
        conflict_profile_speed_step_mps=0.1,
        minimum_rolling_profile_speed_mps=0.5,
        maximum_conflict_profile_delay_seconds=8.0,
        maximum_residual_slot_delay_seconds=8.0,
        minimum_conflict_profile_pet_seconds=1.5,
        minimum_hdv_conflict_profile_pet_seconds=2.0,
        minimum_leading_hdv_conflict_profile_pet_seconds=1.5,
    )
    projector = V26ResidualCoordinationProjector(
        manager,
        config,
        allow_future_after_dynamic_occupancy=True,
        trajectory_maximum_deceleration_mps2=2.8,
        efss_maximum_slot_delay_seconds=8.0,
    )
    now = 483.4
    request = ICVRequest(
        vehicle_id="veh_00186_S_L",
        movement_id="S_L",
        approach="S",
        turn="L",
        lane_id="-54_3",
        distance_to_stop_line=34.558,
        speed=13.89,
        acceleration=0.0,
        request_time=478.8,
        waiting_time=0.0,
        estimated_arrival_time=now + 34.558 / 13.89,
        downstream_available=True,
        inside_conflict_zone=False,
    )
    native_hdv = ReservationWindow(
        vehicle_id="veh_00175_N_S",
        movement_id="N_S",
        lane_id="-19_1",
        entry_time=484.8,
        exit_time=491.3,
        natural_entry_time=484.8,
        source="sumo_native_hdv_approach_prediction",
        geometry_lane_id="",
        blocks_until_vehicle_clears=False,
        predicted_entry_speed_mps=8.349,
    )
    vehicle = SimpleNamespace(
        getLaneID=lambda _vehicle_id: "-19_1",
        getNextLinks=lambda _vehicle_id: (("-30_1",), ("54_0",)),
        getBestLanes=lambda _vehicle_id: (
            (
                "-19_1",
                42.8,
                0.0,
                0,
                True,
                ("-19_1", "-30_1", "54_0"),
            ),
        ),
    )
    blocked = projector.compute_efss(
        requests=(request,),
        simulation_time=now,
        fixed_occupancies=(native_hdv,),
    )
    physical = projector.compute_efss(
        requests=(request,), simulation_time=now, fixed_occupancies=()
    )

    recovered, recovered_ids, resolved_upstream_ids = (
        _recover_native_conflict_profile_efss_slots(
            blocked,
            physical_efss=physical,
            requests=(request,),
            fixed_occupancies=(native_hdv,),
            residual_projector=projector,
            maximum_entry_speed_by_vehicle={request.vehicle_id: 13.89},
            maximum_acceleration_mps2=2.6,
            comfortable_deceleration_mps2=2.8,
            maximum_jerk_mps3=5.0,
            libsumo=SimpleNamespace(vehicle=vehicle),
            movement_map=movement_map,
        )
    )

    assert not blocked.slots
    assert blocked.rejections[0].reason == (
        "no_joint_reservation_trajectory_slot_within_horizon"
    )
    assert recovered_ids == (request.vehicle_id,)
    assert resolved_upstream_ids == (native_hdv.vehicle_id,)
    assert not recovered.rejections
    # Candidate generation now uses the same jerk-continuous feasible set as
    # execution. The former cubic-only witness selected 486.788 s and was then
    # rejected by the live executor for stricter jerk bounds.
    assert recovered.slots[0].earliest_entry_time == pytest.approx(486.887976962)
    assert recovered.slots[0].earliest_entry_time < 487.0
    assert recovered.slots[0].baseline_entry_speed_mps == pytest.approx(
        6.702345598069152
    )
    assert recovered.slots[0].baseline_entry_speed_mps > (
        config.minimum_conflict_profile_speed_mps
    )
    assert recovered.slots[0].trajectory_earliest_entry_time == pytest.approx(
        recovered.slots[0].earliest_entry_time
    )


def test_v39_conflict_profile_is_bound_to_jerk_limited_execution() -> None:
    request = ICVRequest(
        vehicle_id="veh_00004_S_L",
        movement_id="S_L",
        approach="S",
        turn="L",
        lane_id="-54_3",
        distance_to_stop_line=70.672,
        speed=13.89,
        acceleration=0.0,
        request_time=63.0,
        waiting_time=0.0,
        estimated_arrival_time=70.08797696184305,
        downstream_available=True,
        inside_conflict_zone=False,
    )
    proposal = STGraphConflictProfileProposal(
        vehicle_id=request.vehicle_id,
        entry_time=76.287976962,
        entry_speed_mps=5.89,
        speed_cap_mps=5.89,
        control_distance_m=12.11,
        predecessor_ids=("veh_00003_E_L",),
        minimum_pet_seconds=2.7,
        fallback_entry_time=77.43440342424292,
    )

    executable, profiles = _executable_conflict_profile_proposals(
        {request.vehicle_id: proposal},
        requests=(request,),
        simulation_time=65.0,
        maximum_acceleration_mps2=2.6,
        comfortable_deceleration_mps2=2.8,
        maximum_jerk_mps3=2.5,
    )

    assert executable == {request.vehicle_id: proposal}
    profile = profiles[request.vehicle_id]
    assert profile.arrival_time_seconds == pytest.approx(proposal.entry_time)
    assert profile.target_speed_mps == pytest.approx(proposal.entry_speed_mps)
    assert profile.distance_at(profile.arrival_time_seconds) == pytest.approx(
        request.distance_to_stop_line
    )

    impossible = replace(proposal, entry_time=65.2)
    executable, profiles = _executable_conflict_profile_proposals(
        {request.vehicle_id: impossible},
        requests=(request,),
        simulation_time=65.0,
        maximum_acceleration_mps2=2.6,
        comfortable_deceleration_mps2=2.8,
        maximum_jerk_mps3=2.5,
    )
    assert executable == {}
    assert profiles == {}


def test_v79_quantized_stopped_restart_uses_verified_non_s_curve_executor() -> None:
    manager = SpatiotemporalReservationManager(
        {"matrix": {}},
        ReservationConfig(
            planning_horizon_seconds=30.0,
            maximum_delay_seconds=30.0,
        ),
    )
    projector = V26ResidualCoordinationProjector(
        manager,
        JointCoordinationConfig(
            maximum_controlled_icvs=1,
            planning_horizon_seconds=30.0,
        ),
    )
    request = ICVRequest(
        vehicle_id="quantized_stopline_icv",
        movement_id="N_L",
        approach="N",
        turn="L",
        lane_id="-30_3",
        distance_to_stop_line=0.005,
        speed=0.0,
        acceleration=0.0,
        request_time=0.0,
        waiting_time=1.0,
        estimated_arrival_time=0.0,
        downstream_available=True,
        inside_conflict_zone=False,
    )
    restart = projector._stopped_restart_profile(request)
    assert restart is not None
    duration, speed_interval = restart
    proposal = STGraphConflictProfileProposal(
        vehicle_id=request.vehicle_id,
        entry_time=duration,
        entry_speed_mps=speed_interval[1],
        speed_cap_mps=3.0,
        control_distance_m=1.0,
        predecessor_ids=("native_hdv",),
        minimum_pet_seconds=1.5,
        fallback_entry_time=duration,
    )

    rejected, rejected_profiles = _executable_conflict_profile_proposals(
        {request.vehicle_id: proposal},
        requests=(request,),
        simulation_time=0.0,
        maximum_acceleration_mps2=2.6,
        comfortable_deceleration_mps2=3.0,
        maximum_jerk_mps3=5.0,
    )
    executable, profiles = _executable_conflict_profile_proposals(
        {request.vehicle_id: proposal},
        requests=(request,),
        simulation_time=0.0,
        maximum_acceleration_mps2=2.6,
        comfortable_deceleration_mps2=3.0,
        maximum_jerk_mps3=5.0,
        stopped_restart_entry_feasible=(
            projector.stopped_restart_entry_is_trajectory_feasible
        ),
    )

    assert rejected == {}
    assert rejected_profiles == {}
    assert executable == {request.vehicle_id: proposal}
    assert profiles == {}


def test_v39_hdv_profile_separates_planning_guard_from_execution_floor() -> None:
    geometry = {
        "conflict": True,
        "geometry_evidence": {
            "crossing_points": [
                {
                    "distance_from_stop_line_a_m": 33.042,
                    "distance_from_stop_line_b_m": 11.681,
                    "incoming_lanes_a": ["-30_3"],
                    "incoming_lanes_b": ["-66_3"],
                }
            ]
        },
    }
    manager = SpatiotemporalReservationManager(
        {"matrix": {"N_L": {"E_L": geometry}, "E_L": {"N_L": geometry}}},
        ReservationConfig(
            minimum_pet=2.7,
            traversal_seconds=6.5,
            planning_horizon_seconds=30.0,
            maximum_delay_seconds=30.0,
            conflict_occupancy_seconds=1.5,
            conflict_point_path_distance_m=52.5,
            conflict_prediction_acceleration_mps2=2.6,
            conflict_vehicle_length_m=5.0,
            conflict_clearance_buffer_m=1.0,
            minimum_conflict_occupancy_seconds=1.0,
        ),
    )
    request = ICVRequest(
        vehicle_id="veh_00059_N_L",
        movement_id="N_L",
        approach="N",
        turn="L",
        lane_id="-30_3",
        distance_to_stop_line=47.547,
        speed=6.468,
        acceleration=0.0,
        request_time=536.8,
        waiting_time=0.0,
        estimated_arrival_time=547.3858104824513,
        downstream_available=True,
        inside_conflict_zone=False,
    )
    blocker = ReservationWindow(
        vehicle_id="veh_00064_E_L",
        movement_id="E_L",
        lane_id="-17#2_3",
        geometry_lane_id="-66_3",
        entry_time=550.39046176803,
        exit_time=556.89046176803,
        natural_entry_time=550.39046176803,
        source="sumo_native_hdv_approach_prediction",
        predicted_entry_speed_mps=7.326112114895112,
    )
    entry_time = 551.985810482
    fallback_entry = manager.next_safe_entry(
        movement_id=request.movement_id,
        lane_id=request.lane_id,
        initial_entry=entry_time,
        blockers=(blocker,),
        candidate_vehicle_id=request.vehicle_id,
        predicted_entry_speed_mps=8.89,
    )
    proposal = STGraphConflictProfileProposal(
        vehicle_id=request.vehicle_id,
        entry_time=entry_time,
        entry_speed_mps=8.89,
        speed_cap_mps=8.89,
        control_distance_m=33.042,
        predecessor_ids=(blocker.vehicle_id,),
        minimum_pet_seconds=3.0,
        execution_minimum_pet_seconds=2.7,
        fallback_entry_time=fallback_entry,
        maximum_entry_speed_mps=8.89,
    )
    baseline = EarliestFeasibleSafeSlot(
        vehicle_id=request.vehicle_id,
        movement_id=request.movement_id,
        lane_id=request.lane_id,
        earliest_entry_time=547.3858104824513,
        latest_entry_time=560.0,
        baseline_entry_speed_mps=8.89,
        natural_entry_time=547.3858104824513,
        requires_stop=False,
        trajectory_earliest_entry_time=547.3858104824513,
    )
    intent = ResidualVehicleIntent(
        vehicle_id=request.vehicle_id,
        service_priority=1.0,
        slot_delay_seconds=entry_time - baseline.earliest_entry_time,
        speed_residual_mps=0.0,
        target_entry_time=entry_time,
        target_entry_speed_mps=8.89,
    )
    prepared = TransactionalSTGraph(manager)._prepared_conflict_profile(
        proposal=proposal,
        request=request,
        intent=intent,
        baseline=baseline,
        blockers=(blocker,),
        simulation_time=542.8,
        desired_entry=entry_time,
    )

    assert prepared is not None
    assert prepared.conflict_profile_planning_minimum_pet_seconds == 3.0
    assert prepared.conflict_profile_minimum_pet_seconds == 2.7
    assert manager.windows_have_safe_pet(prepared.as_window(), blocker)
    assert (
        TransactionalSTGraph(manager)._prepared_conflict_profile(
            proposal=replace(
                proposal,
                entry_speed_mps=baseline.baseline_entry_speed_mps + 0.1,
                speed_cap_mps=baseline.baseline_entry_speed_mps + 0.1,
            ),
            request=request,
            intent=intent,
            baseline=baseline,
            blockers=(blocker,),
            simulation_time=542.8,
            desired_entry=entry_time,
        )
        is None
    )
    delayed_actor_entry = entry_time + 1.0
    delayed_fallback = manager.next_safe_entry(
        movement_id=request.movement_id,
        lane_id=request.lane_id,
        initial_entry=delayed_actor_entry,
        blockers=(blocker,),
        candidate_vehicle_id=request.vehicle_id,
        predicted_entry_speed_mps=8.89,
    )
    advanced_profile = TransactionalSTGraph(manager)._prepared_conflict_profile(
        proposal=replace(proposal, fallback_entry_time=delayed_fallback),
        request=request,
        intent=replace(
            intent,
            slot_delay_seconds=(delayed_actor_entry - baseline.earliest_entry_time),
            target_entry_time=delayed_actor_entry,
        ),
        baseline=baseline,
        blockers=(blocker,),
        simulation_time=542.8,
        desired_entry=delayed_actor_entry,
    )
    assert advanced_profile is None

    internal = replace(
        blocker,
        lane_id=":82_16_0",
        entry_time=550.6,
        exit_time=557.1,
        natural_entry_time=550.6,
        source="sumo_native_hdv_internal_geometry",
        blocks_until_vehicle_clears=True,
        predicted_entry_speed_mps=7.063614151212914,
    )
    assert manager.windows_have_safe_pet(prepared.as_window(), internal)
    assert not manager.windows_have_safe_pet(
        replace(
            prepared.as_window(),
            conflict_profile_minimum_pet_seconds=3.0,
        ),
        internal,
    )


def test_v43_transaction_atomically_prepares_leading_hdv_gap() -> None:
    matrix = {
        "E_S": {"N_S": {"conflict": True}},
        "N_S": {"E_S": {"conflict": True}},
    }
    manager = SpatiotemporalReservationManager(
        matrix,
        ReservationConfig(minimum_pet=2.7, traversal_seconds=1.0),
    )
    request = replace(
        _request("icv", "E_S", "east"),
        estimated_arrival_time=1.0,
        distance_to_stop_line=10.0,
        speed=10.0,
    )
    successor = ReservationWindow(
        "hdv",
        "N_S",
        4.0,
        5.0,
        4.0,
        occupancy_is_conflict_interval=True,
    )
    fallback = manager.next_safe_entry(
        movement_id=request.movement_id,
        lane_id=request.lane_id,
        initial_entry=1.0,
        blockers=(successor,),
        candidate_vehicle_id=request.vehicle_id,
        predicted_entry_speed_mps=10.0,
    )
    proposal = STGraphConflictProfileProposal(
        vehicle_id=request.vehicle_id,
        entry_time=1.0,
        entry_speed_mps=10.0,
        speed_cap_mps=10.0,
        control_distance_m=10.0,
        predecessor_ids=(),
        minimum_pet_seconds=1.5,
        fallback_entry_time=fallback,
        successor_ids=(successor.vehicle_id,),
        successor_minimum_pet_seconds=1.5,
    )
    baseline = EarliestFeasibleSafeSlot(
        vehicle_id=request.vehicle_id,
        movement_id=request.movement_id,
        lane_id=request.lane_id,
        earliest_entry_time=1.0,
        latest_entry_time=10.0,
        baseline_entry_speed_mps=10.0,
        natural_entry_time=1.0,
        requires_stop=False,
        trajectory_earliest_entry_time=1.0,
    )
    intent = ResidualVehicleIntent(
        vehicle_id=request.vehicle_id,
        service_priority=1.0,
        slot_delay_seconds=0.0,
        speed_residual_mps=0.0,
        target_entry_time=1.0,
        target_entry_speed_mps=10.0,
    )

    prepared = TransactionalSTGraph(manager)._prepared_conflict_profile(
        proposal=proposal,
        request=request,
        intent=intent,
        baseline=baseline,
        blockers=(successor,),
        simulation_time=0.0,
        desired_entry=1.0,
    )

    assert prepared is not None
    assert prepared.conflict_profile_predecessor_ids == ()
    assert prepared.conflict_profile_successor_ids == (successor.vehicle_id,)
    assert prepared.conflict_profile_successor_minimum_pet_seconds == pytest.approx(1.5)
    assert manager.windows_have_safe_pet(prepared.as_window(), successor)


def test_v39_efss_uses_comfortable_deceleration_contract() -> None:
    config = JointCoordinationConfig(comfortable_deceleration_mps2=2.8)
    projector = V26ResidualCoordinationProjector(
        _manager(),
        config,
        allow_future_after_dynamic_occupancy=True,
        trajectory_maximum_deceleration_mps2=(config.comfortable_deceleration_mps2),
    )

    assert (
        projector.trajectory_planner.config.maximum_deceleration_mps2
        == config.comfortable_deceleration_mps2
    )


def test_v39_efss_uses_sumo_internal_lane_speed_cap() -> None:
    manager = _manager()
    request = _request("right_turn", "E_S", "east")
    efss = compute_earliest_feasible_safe_slots(
        requests=(request,),
        simulation_time=0.0,
        fixed_occupancies=(),
        reservation_manager=manager,
        config=EFSSConfig(maximum_controlled_icvs=32),
    )
    lane = SimpleNamespace(getMaxSpeed=lambda lane_id: {":turn": 10.94}[lane_id])
    movement_map = {
        "movements": [
            {
                "movement": "E_S",
                "connection_lanes": [{"internal_lanes": [":turn"]}],
            }
        ]
    }

    caps = _sumo_movement_internal_speed_caps(SimpleNamespace(lane=lane), movement_map)
    capped, count = _cap_efss_entry_speeds(efss, caps)

    assert caps == {"E_S": 10.94}
    assert count == 1
    assert capped.slots[0].baseline_entry_speed_mps == 10.94


def test_v39_efss_caps_left_turn_to_internal_lane_curvature() -> None:
    radius = 20.0
    shape = (
        (radius, 0.0),
        (radius / np.sqrt(2.0), radius / np.sqrt(2.0)),
        (0.0, radius),
    )
    expected = np.sqrt(2.5 * radius)
    lane = SimpleNamespace(
        getMaxSpeed=lambda _lane_id: 14.0,
        getShape=lambda _lane_id: shape,
    )
    movement_map = {
        "movements": [
            {
                "movement": "E_L",
                "turn": "L",
                "connection_lanes": [{"internal_lanes": [":left"]}],
            }
        ]
    }

    assert np.isclose(_polyline_curvature_speed_cap(shape), expected)
    assert np.isclose(
        _sumo_movement_internal_speed_caps(SimpleNamespace(lane=lane), movement_map)[
            "E_L"
        ],
        expected,
    )


def test_v111_left_turn_uses_spatial_curvature_speed_profile() -> None:
    shape = (
        (607.23, 340.08),
        (608.96, 327.09),
        (613.88, 317.82),
        (621.99, 312.29),
        (633.28, 310.49),
    )
    profile = _polyline_curvature_speed_profile(
        shape,
        maximum_speed_mps=13.89,
    )
    speeds = tuple(speed for _distance, speed in profile)

    assert len(profile) == len(shape)
    assert speeds[0] > min(speeds)
    assert speeds[-1] > min(speeds)
    assert np.isclose(min(speeds), _polyline_curvature_speed_cap(shape))

    lane = SimpleNamespace(
        getMaxSpeed=lambda _lane_id: 13.92,
        getShape=lambda _lane_id: shape,
    )
    vehicle = SimpleNamespace(
        getSpeedFactor=lambda _vehicle_id: 0.98,
        getMaxSpeed=lambda _vehicle_id: 13.89,
    )
    libsumo = SimpleNamespace(lane=lane, vehicle=vehicle)
    state = SimpleNamespace(
        turn="L",
        lane_id=":82_15_0",
        lane_position=0.0,
        vehicle_id="icv",
    )
    entry_target = _sumo_internal_curve_speed_target(
        libsumo,
        state,
        maximum_speed_mps=13.89,
        comfortable_longitudinal_deceleration_mps2=2.8,
    )
    tight_curve_target = _sumo_internal_curve_speed_target(
        libsumo,
        SimpleNamespace(
            turn="L",
            lane_id=":82_15_0",
            lane_position=profile[2][0],
            vehicle_id="icv",
        ),
        maximum_speed_mps=13.89,
        comfortable_longitudinal_deceleration_mps2=2.8,
    )
    exit_target = _sumo_internal_curve_speed_target(
        libsumo,
        SimpleNamespace(
            turn="L",
            lane_id=":82_15_0",
            lane_position=profile[-1][0],
            vehicle_id="icv",
        ),
        maximum_speed_mps=13.89,
        comfortable_longitudinal_deceleration_mps2=2.8,
    )

    assert entry_target > tight_curve_target
    assert exit_target > tight_curve_target
    assert np.isclose(entry_target, speeds[0])


def test_left_turn_profile_is_continuous_across_internal_lanes() -> None:
    shapes = {
        ":82_11_0": ((581.02, 314.31), (589.87, 315.39)),
        ":82_17_0": (
            (589.87, 315.39),
            (594.2, 315.92),
            (603.58, 320.76),
            (609.15, 328.83),
            (610.93, 340.12),
        ),
    }
    lane = SimpleNamespace(
        getMaxSpeed=lambda _lane_id: 13.91,
        getShape=lambda lane_id: shapes[lane_id],
    )
    vehicle = SimpleNamespace(
        getSpeedFactor=lambda _vehicle_id: 1.0,
        getMaxSpeed=lambda _vehicle_id: 13.91,
    )
    libsumo = SimpleNamespace(lane=lane, vehicle=vehicle)
    movement_map = {
        "movements": [
            {
                "movement": "W_L",
                "turn": "L",
                "connection_lanes": [{"internal_lanes": [":82_11_0", ":82_17_0"]}],
            }
        ]
    }

    entry_cap = _sumo_movement_internal_speed_caps(libsumo, movement_map)["W_L"]
    curve_start_target = _sumo_internal_curve_speed_target(
        libsumo,
        SimpleNamespace(
            turn="L",
            movement_id="W_L",
            lane_id=":82_17_0",
            lane_position=4.36,
            vehicle_id="icv",
        ),
        maximum_speed_mps=13.91,
        comfortable_longitudinal_deceleration_mps2=2.8,
        movement_map=movement_map,
    )
    exit_target = _sumo_internal_curve_speed_target(
        libsumo,
        SimpleNamespace(
            turn="L",
            movement_id="W_L",
            lane_id=":82_17_0",
            lane_position=36.15,
            vehicle_id="icv",
        ),
        maximum_speed_mps=13.91,
        comfortable_longitudinal_deceleration_mps2=2.8,
        movement_map=movement_map,
    )

    assert 10.0 < entry_cap < 13.91
    assert curve_start_target < entry_cap
    assert exit_target > curve_start_target + 3.0


def test_v39_efss_keeps_network_speed_for_right_turn() -> None:
    shape = ((20.0, 0.0), (14.0, 14.0), (0.0, 20.0))
    lane = SimpleNamespace(
        getMaxSpeed=lambda _lane_id: 10.94,
        getShape=lambda _lane_id: shape,
    )
    movement_map = {
        "movements": [
            {
                "movement": "E_R",
                "turn": "R",
                "connection_lanes": [{"internal_lanes": [":right"]}],
            }
        ]
    }

    assert _sumo_movement_internal_speed_caps(
        SimpleNamespace(lane=lane), movement_map
    ) == {"E_R": 10.94}


def test_v39_efss_applies_vehicle_speed_factor_to_future_lane_cap() -> None:
    manager = _manager()
    request = _request("icv", "E_S", "east")
    efss = compute_earliest_feasible_safe_slots(
        requests=(request,),
        simulation_time=0.0,
        fixed_occupancies=(),
        reservation_manager=manager,
        config=EFSSConfig(maximum_controlled_icvs=32),
    )
    vehicle = SimpleNamespace(
        getSpeedFactor=lambda vehicle_id: {"icv": 0.8315}[vehicle_id],
        getMaxSpeed=lambda vehicle_id: {"icv": 13.89}[vehicle_id],
    )

    vehicle_caps = _sumo_efss_vehicle_speed_caps(
        SimpleNamespace(vehicle=vehicle), efss, {"E_S": 14.02}
    )
    capped, count = _cap_efss_entry_speeds(
        efss,
        {"E_S": 14.02},
        vehicle_speed_caps=vehicle_caps,
    )

    assert np.isclose(vehicle_caps["icv"], 14.02 * 0.8315)
    assert count == 1
    assert np.isclose(capped.slots[0].baseline_entry_speed_mps, 14.02 * 0.8315)


def test_left_turn_curvature_cap_is_not_multiplied_by_driver_speed_factor() -> None:
    manager = _manager()
    request = _request("icv", "S_L", "south")
    efss = compute_earliest_feasible_safe_slots(
        requests=(request,),
        simulation_time=0.0,
        fixed_occupancies=(),
        reservation_manager=manager,
        config=EFSSConfig(maximum_controlled_icvs=32),
    )
    vehicle = SimpleNamespace(
        getSpeedFactor=lambda _vehicle_id: 0.7373,
        getMaxSpeed=lambda _vehicle_id: 13.89,
    )

    vehicle_caps = _sumo_efss_vehicle_speed_caps(
        SimpleNamespace(vehicle=vehicle),
        efss,
        {"S_L": 9.216},
        physical_curvature_movement_ids=frozenset({"S_L"}),
    )

    assert np.isclose(vehicle_caps["icv"], 9.216)


def test_v39_speed_residual_is_mapped_inside_selected_time_feasible_set() -> None:
    manager = _manager()
    config = JointCoordinationConfig(
        planning_horizon_seconds=30.0,
        maximum_residual_slot_delay_seconds=8.0,
        comfortable_deceleration_mps2=2.8,
    )
    projector = V26ResidualCoordinationProjector(
        manager,
        config,
        allow_future_after_dynamic_occupancy=True,
        trajectory_maximum_deceleration_mps2=2.8,
    )
    request = replace(
        _request("icv", "E_S", "east"),
        distance_to_stop_line=100.0,
        speed=13.89,
        acceleration=0.0,
        estimated_arrival_time=100.0 / 13.89,
    )
    efss = projector.compute_efss(
        requests=(request,), simulation_time=0.0, fixed_occupancies=()
    )
    codec = V39FeasibleResidualCodec(V39ActionConfig())
    raw = np.zeros(128, np.float32)
    raw[:4] = (1.0, 0.5, 0.0, 1.0)
    earliest = codec.decode(
        raw,
        slot_vehicle_ids=("icv", *(None for _ in range(31))),
        efss_result=efss,
        simulation_time=0.0,
        source="actor",
    )

    earliest_feasible, earliest_audit = (
        projector.map_action_into_trajectory_feasible_set(
            earliest.residual_action,
            requests=(request,),
            efss_result=efss,
            maximum_speed_reduction_mps=10.0,
            minimum_entry_speed_mps=0.5,
        )
    )

    assert earliest.residual_action.intents[0].target_entry_speed_mps < 4.0
    assert np.isclose(earliest_feasible.intents[0].target_entry_speed_mps, 13.89)
    assert earliest_audit.speed_range_contraction_count == 1

    raw[2] = 0.25
    delayed = codec.decode(
        raw,
        slot_vehicle_ids=("icv", *(None for _ in range(31))),
        efss_result=efss,
        simulation_time=0.0,
        source="actor",
    )
    delayed_feasible, delayed_audit = projector.map_action_into_trajectory_feasible_set(
        delayed.residual_action,
        requests=(request,),
        efss_result=efss,
        maximum_speed_reduction_mps=10.0,
        minimum_entry_speed_mps=0.5,
    )
    intent = delayed_feasible.intents[0]
    command = projector.trajectory_planner.command(
        distance_to_entry_m=request.distance_to_stop_line,
        current_speed_mps=request.speed,
        current_acceleration_mps2=request.acceleration,
        remaining_time_seconds=intent.target_entry_time,
        target_entry_speed_mps=intent.target_entry_speed_mps,
    )

    assert 6.0 < intent.target_entry_speed_mps < 7.0
    assert command.feasible_without_clipping
    assert command.maximum_absolute_acceleration_mps2 <= 2.8 + 1.0e-6
    assert command.maximum_absolute_jerk_mps3 <= 5.0 + 1.0e-6
    assert not delayed_audit.rejected_vehicle_ids


def test_v39_curvature_baseline_searches_later_physical_entry_time() -> None:
    manager = _manager()
    config = JointCoordinationConfig(
        planning_horizon_seconds=30.0,
        maximum_residual_slot_delay_seconds=8.0,
        comfortable_deceleration_mps2=2.8,
    )
    projector = V26ResidualCoordinationProjector(
        manager,
        config,
        allow_future_after_dynamic_occupancy=True,
        trajectory_maximum_deceleration_mps2=2.8,
    )
    request = replace(
        _request("left_turn", "E_L", "east"),
        distance_to_stop_line=100.0,
        speed=13.89,
        acceleration=0.0,
        estimated_arrival_time=100.0 / 13.89,
    )
    efss = projector.compute_efss(
        requests=(request,), simulation_time=0.0, fixed_occupancies=()
    )
    curvature_efss = replace(
        efss,
        slots=(replace(efss.slots[0], baseline_entry_speed_mps=7.3),),
    )
    raw = np.zeros(128, np.float32)
    raw[:4] = (1.0, 0.5, 0.0, 0.0)
    decoded = V39FeasibleResidualCodec(V39ActionConfig()).decode(
        raw,
        slot_vehicle_ids=("left_turn", *(None for _ in range(31))),
        efss_result=curvature_efss,
        simulation_time=0.0,
        source="curvature_feasible_test",
    )

    feasible, audit = projector.map_action_into_trajectory_feasible_set(
        decoded.residual_action,
        requests=(request,),
        efss_result=curvature_efss,
        maximum_speed_reduction_mps=10.0,
        minimum_entry_speed_mps=0.5,
    )

    assert not audit.rejected_vehicle_ids
    assert audit.entry_time_shift_count == 1
    intent = feasible.intents[0]
    assert intent.target_entry_time > curvature_efss.slots[0].earliest_entry_time
    assert intent.target_entry_speed_mps <= 7.3 + 1.0e-6


def test_v39_stoppable_free_flow_mapping_uses_atomic_s_curve_contract() -> None:
    manager = _manager()
    config = JointCoordinationConfig(
        planning_horizon_seconds=30.0,
        maximum_residual_slot_delay_seconds=8.0,
        comfortable_deceleration_mps2=2.8,
    )
    projector = V26ResidualCoordinationProjector(
        manager,
        config,
        allow_future_after_dynamic_occupancy=True,
        trajectory_maximum_deceleration_mps2=2.8,
    )
    now = 43.2
    request = replace(
        _request("left_turn", "E_L", "east"),
        distance_to_stop_line=98.704,
        speed=13.89,
        acceleration=0.0,
        estimated_arrival_time=98.704 / 13.89,
    )
    efss = projector.compute_efss(
        requests=(request,), simulation_time=now, fixed_occupancies=()
    )
    curvature_efss = replace(
        efss,
        slots=(replace(efss.slots[0], baseline_entry_speed_mps=7.8532671183),),
    )
    raw = np.zeros(128, np.float32)
    raw[:4] = (1.0, 0.5, 0.0, 0.0)
    decoded = V39FeasibleResidualCodec(V39ActionConfig()).decode(
        raw,
        slot_vehicle_ids=("left_turn", *(None for _ in range(31))),
        efss_result=curvature_efss,
        simulation_time=now,
        source="s_curve_contract_test",
    )

    feasible, audit, profiles = _map_stoppable_free_flow_action(
        decoded.residual_action,
        requests=(request,),
        efss_result=curvature_efss,
        fallback_projector=projector,
        maximum_speed_reduction_mps=10.0,
        minimum_entry_speed_mps=0.5,
        maximum_acceleration_mps2=2.6,
        comfortable_deceleration_mps2=2.8,
        maximum_jerk_mps3=5.0,
    )

    intent = feasible.intents[0]
    assert intent.target_entry_time == pytest.approx(50.89631468)
    assert intent.target_entry_time - curvature_efss.slots[0].earliest_entry_time < 0.7
    assert audit.entry_time_shift_count == 1
    assert profiles["left_turn"].arrival_time_seconds == pytest.approx(
        intent.target_entry_time
    )


def test_v39_speed_fraction_decodes_inside_joint_s_curve_feasible_set() -> None:
    manager = _manager()
    config = JointCoordinationConfig(
        planning_horizon_seconds=30.0,
        maximum_residual_slot_delay_seconds=8.0,
        comfortable_deceleration_mps2=2.8,
    )
    projector = V26ResidualCoordinationProjector(
        manager,
        config,
        allow_future_after_dynamic_occupancy=True,
        trajectory_maximum_deceleration_mps2=2.8,
    )
    now = 43.2
    request = replace(
        _request("left_turn", "E_L", "east"),
        distance_to_stop_line=98.704,
        speed=13.89,
        acceleration=0.0,
        estimated_arrival_time=98.704 / 13.89,
    )
    slot = EarliestFeasibleSafeSlot(
        vehicle_id="left_turn",
        movement_id="E_L",
        lane_id="east",
        earliest_entry_time=51.2,
        latest_entry_time=59.2,
        baseline_entry_speed_mps=7.8532671183,
        natural_entry_time=50.3,
        requires_stop=False,
        trajectory_earliest_entry_time=50.3,
    )
    efss = EFSSResult(simulation_time=now, slots=(slot,), rejections=())
    raw = np.zeros(128, np.float32)
    raw[:4] = (1.0, 0.5, 0.0, 1.0)
    decoded = V39FeasibleResidualCodec(V39ActionConfig()).decode(
        raw,
        slot_vehicle_ids=("left_turn", *(None for _ in range(31))),
        efss_result=efss,
        simulation_time=now,
        source="joint_feasible_speed_test",
    )

    feasible, audit, profiles = _map_stoppable_free_flow_action(
        decoded.residual_action,
        requests=(request,),
        efss_result=efss,
        fallback_projector=projector,
        maximum_speed_reduction_mps=10.0,
        minimum_entry_speed_mps=0.5,
        maximum_acceleration_mps2=2.6,
        comfortable_deceleration_mps2=2.8,
        maximum_jerk_mps3=5.0,
        speed_reduction_fractions=decoded.speed_reduction_fractions,
    )

    intent = feasible.intents[0]
    assert decoded.residual_action.intents[0].target_entry_speed_mps == pytest.approx(
        0.5
    )
    assert 6.2 < intent.target_entry_speed_mps < 6.4
    assert intent.target_entry_time == pytest.approx(51.2)
    assert profiles["left_turn"].target_speed_mps == pytest.approx(
        intent.target_entry_speed_mps
    )
    assert not audit.rejected_vehicle_ids
    assert audit.speed_range_contraction_count == 0
    assert audit.entry_time_shift_count == 0


def test_v39_replaces_unsafe_cubic_fallback_with_atomic_acceleration_settling() -> None:
    """The observed seed-42 slot must use one exact executable trajectory."""

    manager = _manager()
    projector = V26ResidualCoordinationProjector(
        manager,
        JointCoordinationConfig(comfortable_deceleration_mps2=2.8),
        allow_future_after_dynamic_occupancy=True,
        trajectory_maximum_deceleration_mps2=2.8,
    )
    now = 568.6
    entry_time = 575.3874730021599
    target_speed = 2.2414129485774152
    request = replace(
        _request("icv", "W_S", "west"),
        distance_to_stop_line=29.962,
        speed=10.676,
        acceleration=-2.8,
        request_time=563.2,
        estimated_arrival_time=3.0,
    )
    slot = EarliestFeasibleSafeSlot(
        vehicle_id="icv",
        movement_id="W_S",
        lane_id="west",
        earliest_entry_time=entry_time,
        latest_entry_time=entry_time + 8.0,
        baseline_entry_speed_mps=target_speed,
        natural_entry_time=571.4,
        requires_stop=False,
        trajectory_earliest_entry_time=571.4,
    )
    action = ResidualCoordinationAction(
        simulation_time=now,
        intents=(
            ResidualVehicleIntent(
                vehicle_id="icv",
                service_priority=0.5,
                slot_delay_seconds=0.0,
                speed_residual_mps=0.0,
                target_entry_time=entry_time,
                target_entry_speed_mps=target_speed,
            ),
        ),
        source="observed_seed42_overlap_regression",
    )

    feasible, audit, profiles = _map_stoppable_free_flow_action(
        action,
        requests=(request,),
        efss_result=EFSSResult(
            simulation_time=now,
            slots=(slot,),
            rejections=(),
        ),
        fallback_projector=projector,
        maximum_speed_reduction_mps=10.0,
        minimum_entry_speed_mps=0.5,
        maximum_acceleration_mps2=2.6,
        comfortable_deceleration_mps2=2.8,
        maximum_jerk_mps3=5.0,
    )

    assert len(feasible.intents) == 1
    assert audit.feasible_vehicle_count == 1
    assert not audit.rejected_vehicle_ids
    profile = profiles["icv"]
    assert profile.arrival_time_seconds == pytest.approx(entry_time)
    assert profile.target_speed_mps == pytest.approx(target_speed)
    assert profile.distance_at(entry_time) == pytest.approx(
        request.distance_to_stop_line
    )
    assert profile.distance_at(entry_time - 0.2) < request.distance_to_stop_line


def test_v39_nonzero_acceleration_replan_remains_in_atomic_action_set() -> None:
    manager = _manager()
    projector = V26ResidualCoordinationProjector(
        manager,
        JointCoordinationConfig(comfortable_deceleration_mps2=2.8),
        allow_future_after_dynamic_occupancy=True,
        trajectory_maximum_deceleration_mps2=2.8,
    )
    now = 80.8
    entry_time = 84.7130145132661
    target_speed = 11.79332
    request = replace(
        _request("icv", "E_R", "east"),
        distance_to_stop_line=52.47324790615269,
        speed=13.840862515046357,
        acceleration=0.261,
        request_time=77.4,
        estimated_arrival_time=3.8,
    )
    slot = EarliestFeasibleSafeSlot(
        vehicle_id="icv",
        movement_id="E_R",
        lane_id="east",
        earliest_entry_time=entry_time,
        latest_entry_time=entry_time + 8.0,
        baseline_entry_speed_mps=target_speed,
        natural_entry_time=84.58,
        requires_stop=False,
        trajectory_earliest_entry_time=84.58,
    )
    action = ResidualCoordinationAction(
        simulation_time=now,
        intents=(
            ResidualVehicleIntent(
                vehicle_id="icv",
                service_priority=0.5,
                slot_delay_seconds=0.0,
                speed_residual_mps=0.0,
                target_entry_time=entry_time,
                target_entry_speed_mps=target_speed,
            ),
        ),
        source="observed_seed42_nonzero_acceleration_replan",
    )

    feasible, audit, profiles = _map_stoppable_free_flow_action(
        action,
        requests=(request,),
        efss_result=EFSSResult(
            simulation_time=now,
            slots=(slot,),
            rejections=(),
        ),
        fallback_projector=projector,
        maximum_speed_reduction_mps=10.0,
        minimum_entry_speed_mps=0.5,
        maximum_acceleration_mps2=2.6,
        comfortable_deceleration_mps2=2.8,
        maximum_jerk_mps3=5.0,
        speed_reduction_fractions={"icv": 0.0},
    )

    assert len(feasible.intents) == 1
    assert not audit.rejected_vehicle_ids
    assert profiles["icv"].arrival_time_seconds == pytest.approx(entry_time)


def test_v39_stopped_at_line_restart_uses_restart_speed_floor() -> None:
    manager = _manager()
    config = JointCoordinationConfig(
        maximum_controlled_icvs=1,
        planning_horizon_seconds=12.0,
        control_interval_seconds=0.2,
        minimum_entry_speed_mps=6.0,
        stopline_release_distance_m=2.0,
        stopped_restart_position_tolerance_m=0.1,
        stopped_restart_minimum_terminal_speed_mps=0.05,
    )
    projector = V26ResidualCoordinationProjector(manager, config)
    request = replace(
        _request("icv", "E_S", "east"),
        distance_to_stop_line=0.06196,
        speed=0.0,
        acceleration=0.0,
        estimated_arrival_time=85.4,
    )
    now = 85.4
    efss = projector.compute_efss(
        requests=(request,), simulation_time=now, fixed_occupancies=()
    )
    raw = np.zeros(128, np.float32)
    raw[:4] = (1.0, 0.5, 0.99, 0.99)
    decoded = V39FeasibleResidualCodec(V39ActionConfig()).decode(
        raw,
        slot_vehicle_ids=("icv", *(None for _ in range(31))),
        efss_result=efss,
        simulation_time=now,
        source="stopped_restart_regression",
    )

    feasible, audit = projector.map_action_into_trajectory_feasible_set(
        decoded.residual_action,
        requests=(request,),
        efss_result=efss,
        maximum_speed_reduction_mps=10.0,
        minimum_entry_speed_mps=0.5,
    )

    assert audit.feasible_vehicle_count == 1
    assert not audit.rejected_vehicle_ids
    assert len(feasible.intents) == 1
    assert 0.05 <= feasible.intents[0].target_entry_speed_mps < 0.5


def test_v39_efss_can_plan_after_a_dynamic_internal_occupancy() -> None:
    manager = _manager()
    request = _request("icv", "E_S", "east")
    internal = ReservationWindow(
        vehicle_id="hdv_inside",
        movement_id="S_S",
        lane_id=":junction_0",
        entry_time=0.0,
        exit_time=6.5,
        natural_entry_time=0.0,
        source="sumo_native_hdv",
        blocks_until_vehicle_clears=True,
    )

    legacy = compute_earliest_feasible_safe_slots(
        requests=(request,),
        simulation_time=0.0,
        fixed_occupancies=(internal,),
        reservation_manager=manager,
        config=EFSSConfig(maximum_controlled_icvs=32),
    )
    future_slot = compute_earliest_feasible_safe_slots(
        requests=(request,),
        simulation_time=0.0,
        fixed_occupancies=(internal,),
        reservation_manager=manager,
        config=EFSSConfig(
            maximum_controlled_icvs=32,
            allow_future_after_dynamic_occupancy=True,
        ),
    )

    assert not legacy.slots
    assert legacy.rejections[0].reason == "fixed_occupancy_blocks_until_clear"
    assert len(future_slot.slots) == 1
    assert future_slot.slots[0].earliest_entry_time >= internal.exit_time


def test_strict_v39_graph_rejects_actor_conflict_without_retiming() -> None:
    manager = _manager()
    requests = (
        _request("first", "E_S", "east"),
        _request("second", "S_S", "south"),
    )
    efss = compute_earliest_feasible_safe_slots(
        requests=requests,
        simulation_time=0.0,
        fixed_occupancies=(),
        reservation_manager=manager,
        config=EFSSConfig(maximum_controlled_icvs=32),
    )
    action = np.zeros(128, np.float32)
    action[:8] = (1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0)
    decoded = V39FeasibleResidualCodec().decode(
        action,
        slot_vehicle_ids=("first", "second", *(None for _ in range(30))),
        efss_result=efss,
        simulation_time=0.0,
        source="test_actor",
    )
    graph = TransactionalSTGraph(
        manager,
        TransactionalSTGraphConfig(
            strict_actor_timing=True,
            enforce_service_order_protection=False,
        ),
    )
    result = graph.commit(
        graph.prepare(
            action=decoded.residual_action,
            requests=requests,
            efss_by_vehicle=efss.by_vehicle_id(),
        )
    )

    assert result.committed
    assert [passage.vehicle_id for passage in result.passages] == ["first"]
    assert [(row.vehicle_id, row.reason) for row in result.rejections] == [
        ("second", "actor_slot_conflict_rejected")
    ]
    assert result.passages[0].decoder_shift_seconds == 0.0


def test_v48_actor_order_decoder_commits_both_conflicting_slots() -> None:
    manager = _manager()
    requests = (
        _request("first", "E_S", "east"),
        _request("preferred", "S_S", "south"),
    )
    efss = compute_earliest_feasible_safe_slots(
        requests=requests,
        simulation_time=0.0,
        fixed_occupancies=(),
        reservation_manager=manager,
        config=EFSSConfig(
            maximum_controlled_icvs=32,
            maximum_slot_delay_seconds=30.0,
        ),
    )
    action = np.zeros(128, np.float32)
    action[:8] = (1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0)
    decoded = V39FeasibleResidualCodec().decode(
        action,
        slot_vehicle_ids=("first", "preferred", *(None for _ in range(30))),
        efss_result=efss,
        simulation_time=0.0,
        source="test_actor",
    )
    graph = TransactionalSTGraph(
        manager,
        TransactionalSTGraphConfig(
            maximum_schedule_delay_seconds=30.0,
            strict_actor_timing=False,
            enforce_service_order_protection=True,
        ),
    )

    result = graph.commit(
        graph.prepare(
            action=decoded.residual_action,
            requests=requests,
            efss_by_vehicle=efss.by_vehicle_id(),
        )
    )

    assert result.committed
    assert [passage.vehicle_id for passage in result.passages] == [
        "preferred",
        "first",
    ]
    assert not result.rejections
    assert result.passages[1].decoder_shift_seconds > 0.0


def test_v39_transaction_retains_absolute_actor_slot_across_control_ticks() -> None:
    manager = _manager()
    request = _request("icv", "E_S", "east")
    config = EFSSConfig(maximum_controlled_icvs=32)
    first_efss = compute_earliest_feasible_safe_slots(
        requests=(request,),
        simulation_time=0.0,
        fixed_occupancies=(),
        reservation_manager=manager,
        config=config,
    )
    raw = np.zeros(128, np.float32)
    raw[:4] = (1.0, 0.5, 0.5, 0.25)
    codec = V39FeasibleResidualCodec()
    first = codec.decode(
        raw,
        slot_vehicle_ids=("icv", *(None for _ in range(31))),
        efss_result=first_efss,
        simulation_time=0.0,
        source="actor",
    )
    first_graph = TransactionalSTGraph(
        manager, TransactionalSTGraphConfig(strict_actor_timing=True)
    )
    passage = first_graph.commit(
        first_graph.prepare(
            action=first.residual_action,
            requests=(request,),
            efss_by_vehicle=first_efss.by_vehicle_id(),
        )
    ).passages[0]
    second_request = ICVRequest(
        **{
            **request.__dict__,
            "distance_to_stop_line": 18.8,
            "estimated_arrival_time": 3.1,
        }
    )
    second_efss = compute_earliest_feasible_safe_slots(
        requests=(second_request,),
        simulation_time=0.2,
        fixed_occupancies=(),
        reservation_manager=manager,
        config=config,
    )
    second = codec.decode(
        raw,
        slot_vehicle_ids=("icv", *(None for _ in range(31))),
        efss_result=second_efss,
        simulation_time=0.2,
        source="actor",
    )
    retained, count = retain_feasible_actor_slots(
        second.residual_action,
        previous_passages={"icv": passage},
        efss_result=second_efss,
        simulation_time=0.2,
    )

    assert count == 1
    assert retained.intents[0].target_entry_time == passage.entry_time
    assert retained.intents[0].target_entry_time < (
        second.residual_action.intents[0].target_entry_time
    )


def test_v39_random_exploration_samples_persistent_zero_residual_boundary() -> None:
    policy = V39RandomPolicyBackend(
        V39RandomPolicyConfig(
            seed=7,
            service_probability=0.65,
            efss_boundary_probability=1.0,
        )
    )
    encoding = SimpleNamespace(icv_slot_vehicle_ids=("icv", None, None))
    active = np.asarray((1.0, 0.0, 0.0), np.float32)

    first = policy.select(
        encoding, active_slot_mask=active, simulation_time=0.0
    ).reshape((3, 4))
    second = policy.select(
        encoding, active_slot_mask=active, simulation_time=0.2
    ).reshape((3, 4))

    np.testing.assert_array_equal(first, second)
    assert first[0, 0] == 1.0
    assert first[0, 2] == 0.0
    assert first[0, 3] == 0.0
    assert policy.audit()["teacher_action_count"] == 0
    assert policy.audit()["efss_boundary_vehicle_count"] == 1


def test_v39_stopped_vehicle_can_rollback_a_missed_slot() -> None:
    stopped = SimpleNamespace(speed=0.0, distance_to_stop_line=0.1)
    moving = SimpleNamespace(speed=6.0, distance_to_stop_line=2.0)

    assert not _approach_is_physically_irreversible(
        stopped,
        braking_deceleration_mps2=2.8,
    )
    assert _approach_is_physically_irreversible(
        moving,
        braking_deceleration_mps2=2.8,
    )


def test_v47_staging_buffer_is_not_a_physical_commitment_boundary() -> None:
    staging = SimpleNamespace(speed=0.558247395857107, distance_to_stop_line=0.5122)
    unable_to_stop = SimpleNamespace(speed=2.0, distance_to_stop_line=0.5)

    assert not _approach_is_physically_irreversible(
        staging,
        braking_deceleration_mps2=2.8,
    )
    assert _approach_is_physically_irreversible(
        unable_to_stop,
        braking_deceleration_mps2=2.8,
    )


def test_v45_profile_control_boundary_atomically_locks_far_slot() -> None:
    passage = PreparedResidualPassage(
        vehicle_id="icv",
        movement_id="E_S",
        lane_id="east",
        entry_time=20.0,
        exit_time=26.5,
        target_entry_speed_mps=8.0,
        efss_earliest_entry_time=20.0,
        physical_earliest_entry_time=18.0,
        requested_delay_seconds=0.0,
        decoder_shift_seconds=0.0,
        service_priority=0.8,
    )
    far = SimpleNamespace(
        speed=5.0,
        distance_to_stop_line=50.0,
        inside_target_junction=False,
    )
    near = SimpleNamespace(
        speed=5.0,
        distance_to_stop_line=12.5,
        inside_target_junction=False,
    )

    def ready(state: SimpleNamespace, now: float) -> bool:
        return _passage_ready_for_transaction_lock(
            state,
            passage,
            simulation_time=now,
            immediate_commitment_distance_m=12.5,
            transaction_lock_horizon_seconds=3.0,
            comfortable_deceleration_mps2=2.8,
            stop_line_buffer_m=0.5,
        )

    assert not ready(far, 10.0)
    assert ready(near, 10.0)
    assert ready(far, 17.0)
    assert _passage_ready_for_transaction_lock(
        far,
        passage,
        simulation_time=10.0,
        immediate_commitment_distance_m=12.5,
        transaction_lock_horizon_seconds=3.0,
        comfortable_deceleration_mps2=2.8,
        stop_line_buffer_m=0.5,
        profile_control_start_time=10.2,
        control_interval_seconds=0.2,
    )
    assert not _passage_ready_for_transaction_lock(
        far,
        passage,
        simulation_time=9.9,
        immediate_commitment_distance_m=12.5,
        transaction_lock_horizon_seconds=3.0,
        comfortable_deceleration_mps2=2.8,
        stop_line_buffer_m=0.5,
        profile_control_start_time=10.2,
        control_interval_seconds=0.2,
    )


def test_v93_provisional_revalidates_one_tick_before_transaction_horizon() -> None:
    passage = PreparedResidualPassage(
        vehicle_id="icv",
        movement_id="S_L",
        lane_id="south_left",
        entry_time=5.1,
        exit_time=11.6,
        target_entry_speed_mps=7.0,
        efss_earliest_entry_time=5.1,
        physical_earliest_entry_time=4.8,
        requested_delay_seconds=0.0,
        decoder_shift_seconds=0.0,
        service_priority=0.8,
    )
    state = SimpleNamespace(
        speed=13.89,
        distance_to_stop_line=40.0,
        inside_target_junction=False,
    )
    common = dict(
        simulation_time=2.0,
        immediate_commitment_distance_m=12.5,
        transaction_lock_horizon_seconds=3.0,
        comfortable_deceleration_mps2=2.8,
        stop_line_buffer_m=0.5,
    )

    assert not _passage_ready_for_transaction_lock(state, passage, **common)
    assert _passage_requires_precommit_revalidation(
        state,
        passage,
        **common,
        control_interval_seconds=0.2,
        maximum_acceleration_mps2=2.6,
    )


def test_v96_unbound_profile_locks_at_atomic_control_start() -> None:
    passage = PreparedResidualPassage(
        vehicle_id="icv",
        movement_id="E_S",
        lane_id="east",
        entry_time=20.0,
        exit_time=26.5,
        target_entry_speed_mps=8.0,
        efss_earliest_entry_time=20.0,
        physical_earliest_entry_time=18.0,
        requested_delay_seconds=0.0,
        decoder_shift_seconds=0.0,
        service_priority=0.8,
    )
    state = SimpleNamespace(
        vehicle_id="icv",
        speed=5.0,
        distance_to_stop_line=50.0,
        inside_target_junction=False,
    )
    controller = object.__new__(V39ModelDrivenController)
    controller._transaction_lock_distance_m = 12.5
    controller._transaction_lock_horizon_seconds = 3.0
    controller.joint_config = JointCoordinationConfig(comfortable_deceleration_mps2=2.8)
    controller.wait_controller = SimpleNamespace(stop_line_buffer=0.5)
    controller.timing = SimpleNamespace(vehicle_decision_interval=0.2)
    controller._trajectory_profiles = {
        "icv": SimpleNamespace(control_start_time_seconds=10.2)
    }
    controller._provisional_profile_bound_vehicle_ids = set()

    assert controller._passage_ready_for_transaction_lock(
        state,
        passage,
        simulation_time=10.0,
    )

    controller._provisional_profile_bound_vehicle_ids.add("icv")
    assert controller._passage_ready_for_transaction_lock(
        state,
        passage,
        simulation_time=10.0,
    )


def test_v39_provisional_speed_remains_comfortably_stoppable() -> None:
    state = SimpleNamespace(distance_to_stop_line=12.5)

    cap = _provisional_stopping_speed_cap(
        state,
        comfortable_deceleration_mps2=2.8,
        stop_line_buffer_m=0.5,
    )

    assert np.isclose(cap, np.sqrt(2.0 * 2.8 * 12.0))
    assert cap * cap / (2.0 * 2.8) + 0.5 <= state.distance_to_stop_line + 1.0e-9


def test_v77_unresolved_lane_cap_reserves_jerk_ramp_distance() -> None:
    state = SimpleNamespace(
        acceleration=0.0,
        distance_to_stop_line=45.0,
    )

    cap = _jerk_aware_stopping_speed_cap(
        state,
        comfortable_deceleration_mps2=2.8,
        maximum_jerk_mps3=5.0,
        control_interval_seconds=0.2,
        stop_line_buffer_m=0.5,
    )

    ramp = 2.8 / 5.0 + 0.2
    assert cap < 13.89
    assert np.isclose(cap * ramp + cap * cap / (2.0 * 2.8), 44.5)


def test_v77_unresolved_lane_target_changes_acceleration_by_jerk_limit() -> None:
    first = SimpleNamespace(speed=13.89, acceleration=0.0)
    first_target = _jerk_limited_approach_speed_target(
        first,
        10.0,
        control_interval_seconds=0.2,
        maximum_acceleration_mps2=2.6,
        comfortable_deceleration_mps2=2.8,
        maximum_jerk_mps3=5.0,
        speed_limit_mps=13.89,
    )
    second = SimpleNamespace(speed=first_target, acceleration=-1.0)
    second_target = _jerk_limited_approach_speed_target(
        second,
        10.0,
        control_interval_seconds=0.2,
        maximum_acceleration_mps2=2.6,
        comfortable_deceleration_mps2=2.8,
        maximum_jerk_mps3=5.0,
        speed_limit_mps=13.89,
    )

    assert np.isclose(first_target, 13.69)
    assert np.isclose(second_target, 13.29)


def test_v39_provisional_approach_does_not_track_a_far_slot() -> None:
    far = SimpleNamespace(speed=13.0, distance_to_stop_line=80.0)
    near = SimpleNamespace(speed=13.0, distance_to_stop_line=20.0)

    far_target = _provisional_approach_speed_target(
        far,
        speed_limit_mps=13.89,
        maximum_acceleration_mps2=2.6,
        comfortable_deceleration_mps2=2.8,
        control_interval_seconds=0.2,
        stop_line_buffer_m=0.5,
    )
    near_target = _provisional_approach_speed_target(
        near,
        speed_limit_mps=13.89,
        maximum_acceleration_mps2=2.6,
        comfortable_deceleration_mps2=2.8,
        control_interval_seconds=0.2,
        stop_line_buffer_m=0.5,
    )

    assert np.isclose(far_target, 13.52)
    assert np.isclose(near_target, np.sqrt(2.0 * 2.8 * 19.5))
    assert near_target < far_target


def test_v39_future_slot_uses_free_flow_until_stopping_envelope_binds() -> None:
    passage = SimpleNamespace(entry_time=20.0)
    state = SimpleNamespace(speed=13.0, distance_to_stop_line=80.0)

    target = _future_slot_stopping_target(
        state,
        passage,
        simulation_time=10.0,
        control_interval=0.2,
        speed_limit_mps=13.89,
        maximum_acceleration_mps2=2.6,
        comfortable_deceleration_mps2=2.8,
        stop_line_buffer_m=0.5,
        desired_target_speed_mps=13.89,
    )

    # The caller selected free flow for this unconstrained far slot.  The
    # target remains acceleration-limited while retaining a comfortable stop.
    assert np.isclose(target, 13.52)


def test_v39_future_slot_preserves_an_early_tracking_profile_target() -> None:
    target = _future_slot_stopping_target(
        SimpleNamespace(speed=13.0, distance_to_stop_line=80.0),
        SimpleNamespace(entry_time=20.0),
        simulation_time=10.0,
        control_interval=0.2,
        speed_limit_mps=13.89,
        maximum_acceleration_mps2=2.6,
        comfortable_deceleration_mps2=2.8,
        stop_line_buffer_m=0.5,
        desired_target_speed_mps=5.0,
    )

    assert np.isclose(target, 5.0)


def test_v39_future_slot_caps_speed_near_the_line_and_opens_on_eta() -> None:
    passage = SimpleNamespace(entry_time=8.0)
    approaching = SimpleNamespace(speed=8.0, distance_to_stop_line=12.5)

    pending = _future_slot_stopping_target(
        approaching,
        passage,
        simulation_time=5.0,
        control_interval=0.2,
        speed_limit_mps=13.89,
        maximum_acceleration_mps2=2.6,
        comfortable_deceleration_mps2=2.8,
        stop_line_buffer_m=0.5,
        desired_target_speed_mps=13.89,
    )
    assert np.isclose(pending, np.sqrt(2.0 * 2.8 * 12.0))

    open_target = _future_slot_stopping_target(
        approaching,
        passage,
        simulation_time=7.8,
        control_interval=0.2,
        speed_limit_mps=13.89,
        maximum_acceleration_mps2=2.6,
        comfortable_deceleration_mps2=2.8,
        stop_line_buffer_m=0.5,
        desired_target_speed_mps=8.0,
    )
    assert np.isclose(open_target, 8.0)


def test_v39_open_slot_restarts_stopped_vehicle_with_bounded_floor() -> None:
    target = _future_slot_stopping_target(
        SimpleNamespace(speed=0.0, distance_to_stop_line=0.001),
        SimpleNamespace(entry_time=10.0),
        simulation_time=9.8,
        control_interval=0.2,
        speed_limit_mps=13.89,
        maximum_acceleration_mps2=2.6,
        comfortable_deceleration_mps2=2.8,
        stop_line_buffer_m=0.5,
        desired_target_speed_mps=0.015,
        minimum_release_speed_mps=0.5,
        release_distance_m=1.0,
    )

    assert np.isclose(target, 0.5)


def test_v39_route_lane_alignment_rejects_upstream_or_wrong_connection() -> None:
    movement_map = {
        "movements": [
            {
                "movement": "W_R",
                "incoming_lanes": ["-23_0", "-23_1", "-23_2", "-23_3"],
                "connection_lanes": [{"from_lane": "-23_0"}],
            }
        ]
    }

    assert not _v39_current_lane_is_movement_entry_lane(
        movement_map, movement_id="W_R", lane_id="-37_2"
    )
    assert not _v39_current_lane_is_movement_entry_lane(
        movement_map, movement_id="W_R", lane_id="-23_2"
    )
    assert _v39_current_lane_is_movement_entry_lane(
        movement_map, movement_id="W_R", lane_id="-23_0"
    )


def test_v39_route_resolved_passage_executes_from_upstream_lane() -> None:
    movement_map = {
        "movements": [
            {
                "movement": "W_R",
                "incoming_lanes": ["-23_0", "-23_1", "-23_2", "-23_3"],
                "connection_lanes": [{"from_lane": "-23_0"}],
            }
        ]
    }

    assert _v39_passage_lane_alignment_resolved(
        movement_map,
        movement_id="W_R",
        current_lane_id="-37_2",
        passage_lane_id="-23_0",
    )
    assert not _v39_passage_lane_alignment_resolved(
        movement_map,
        movement_id="W_R",
        current_lane_id="-23_2",
        passage_lane_id="-23_0",
    )
    assert _v39_passage_lane_alignment_resolved(
        movement_map,
        movement_id="W_R",
        current_lane_id="-23_0",
        passage_lane_id="",
    )


def test_v117_open_dependency_free_slot_uses_measured_sumo_lane() -> None:
    passage = PreparedResidualPassage(
        vehicle_id="icv",
        movement_id="S_S",
        lane_id="south_1",
        entry_time=10.0,
        exit_time=16.5,
        target_entry_speed_mps=8.0,
        efss_earliest_entry_time=10.0,
        physical_earliest_entry_time=9.0,
        requested_delay_seconds=0.0,
        decoder_shift_seconds=0.0,
        service_priority=0.5,
    )

    assert _v39_unresolved_lane_open_slot_native_handoff_allowed(
        passage,
        simulation_time=9.8,
        control_interval=0.2,
    )
    assert not _v39_unresolved_lane_open_slot_native_handoff_allowed(
        passage,
        simulation_time=9.6,
        control_interval=0.2,
    )
    assert _v39_unresolved_lane_open_slot_native_handoff_allowed(
        replace(passage, transaction_predecessor_ids=("other_icv",)),
        simulation_time=9.8,
        control_interval=0.2,
    )
    assert not _v39_unresolved_lane_open_slot_native_handoff_allowed(
        replace(passage, conflict_profile_predecessor_ids=("other_icv",)),
        simulation_time=9.8,
        control_interval=0.2,
    )

    movement_map = {
        "movements": [
            {
                "movement": "S_S",
                "incoming_lanes": ["south_1", "south_2"],
                "connection_lanes": [
                    {"from_lane": "south_1"},
                    {"from_lane": "south_2"},
                ],
            }
        ]
    }
    state = SimpleNamespace(
        vehicle_id="icv",
        movement_id="S_S",
        lane_id="south_2",
        inside_target_junction=False,
    )
    rebound = _v39_open_slot_measured_lane_rebind(
        passage,
        state,
        simulation_time=9.8,
        control_interval=0.2,
        movement_map=movement_map,
        reservation_manager=_manager(),
        blockers=(),
    )
    assert rebound is not None
    assert rebound.lane_id == "south_2"

    conflict = ReservationWindow(
        vehicle_id="hdv",
        movement_id="E_S",
        lane_id="east",
        entry_time=10.0,
        exit_time=16.5,
        natural_entry_time=10.0,
    )
    assert _v39_open_slot_measured_lane_rebind(
        passage,
        state,
        simulation_time=9.8,
        control_interval=0.2,
        movement_map=movement_map,
        reservation_manager=_manager(),
        blockers=(conflict,),
    ) is None


def test_v39_exact_arrival_profile_can_start_without_early_crossing_authority() -> None:
    passage = SimpleNamespace(entry_time=137.53)
    stopped_near_line = SimpleNamespace(speed=0.0, distance_to_stop_line=0.362)

    target = _future_slot_stopping_target(
        stopped_near_line,
        passage,
        simulation_time=136.6,
        control_interval=0.2,
        speed_limit_mps=13.89,
        maximum_acceleration_mps2=2.6,
        comfortable_deceleration_mps2=2.8,
        stop_line_buffer_m=0.5,
        desired_target_speed_mps=0.093,
        exact_profile_tracking=True,
    )

    assert np.isclose(target, 0.093)
    assert not _passage_slot_is_open(
        passage,
        simulation_time=136.6,
        control_interval=0.2,
    )


def test_v39_exact_arrival_profile_cannot_cross_before_slot_opens() -> None:
    target = _future_slot_stopping_target(
        SimpleNamespace(speed=0.0, distance_to_stop_line=0.04),
        SimpleNamespace(entry_time=8.0),
        simulation_time=7.5,
        control_interval=0.2,
        speed_limit_mps=13.89,
        maximum_acceleration_mps2=2.6,
        comfortable_deceleration_mps2=2.8,
        stop_line_buffer_m=0.5,
        desired_target_speed_mps=0.5,
        exact_profile_tracking=True,
    )

    assert np.isclose(target, 0.0)


def test_v39_provisional_slot_tracks_only_inside_final_horizon() -> None:
    delayed = SimpleNamespace(
        entry_time=20.0,
        physical_earliest_entry_time=13.0,
    )
    free_flow = SimpleNamespace(
        entry_time=20.0,
        physical_earliest_entry_time=19.5,
    )
    conflict_profile = SimpleNamespace(
        entry_time=20.0,
        physical_earliest_entry_time=19.5,
        conflict_profile_speed_cap_mps=5.89,
    )

    assert not _slot_profile_tracking_required(
        delayed,
        simulation_time=10.0,
        tracking_horizon_seconds=2.0,
    )
    assert not _slot_profile_tracking_required(
        free_flow,
        simulation_time=10.0,
        tracking_horizon_seconds=2.0,
    )
    assert _slot_profile_tracking_required(
        free_flow,
        simulation_time=18.0,
        tracking_horizon_seconds=2.0,
    )
    assert not _slot_profile_tracking_required(
        conflict_profile,
        simulation_time=10.0,
        tracking_horizon_seconds=2.0,
    )
    assert not _slot_profile_tracking_required(
        free_flow,
        simulation_time=15.7,
        tracking_horizon_seconds=2.0,
        profile_control_start_time=16.0,
        control_interval_seconds=0.2,
    )
    assert _slot_profile_tracking_required(
        free_flow,
        simulation_time=15.8,
        tracking_horizon_seconds=2.0,
        profile_control_start_time=16.0,
        control_interval_seconds=0.2,
    )


def test_v41_provisional_profile_binds_at_endpoint_viability_boundary() -> None:
    passage = SimpleNamespace(entry_time=131.354715623)

    def state_at(time: float, distance: float) -> VehicleState:
        return VehicleState(
            simulation_time=time,
            vehicle_id="icv",
            vehicle_type="ICV",
            movement_id="W_S",
            approach="W",
            turn="S",
            edge_id="west",
            lane_id="west_2",
            lane_position=0.0,
            x=0.0,
            y=0.0,
            speed=13.89,
            acceleration=0.0,
            waiting_time=0.0,
            time_loss=0.0,
            inside_target_junction=False,
            distance_to_stop_line=distance,
        )

    common = {
        "passage": passage,
        "target_speed_mps": 13.89,
        "control_interval_seconds": 0.2,
        "speed_limit_mps": 13.89,
        "maximum_acceleration_mps2": 2.6,
        "comfortable_deceleration_mps2": 3.0,
        "maximum_jerk_mps3": 5.0,
        "stop_line_buffer_m": 0.5,
    }

    assert not _provisional_profile_viability_binding_required(
        state_at(122.6, 97.99),
        simulation_time=122.6,
        **common,
    )
    assert _provisional_profile_viability_binding_required(
        state_at(124.8, 67.432),
        simulation_time=124.8,
        **common,
    )


def test_v96_profile_control_start_prevents_three_second_early_entry() -> None:
    passage = SimpleNamespace(entry_time=133.654715623)
    early_state = SimpleNamespace(
        distance_to_stop_line=61.876,
        speed=13.89,
        acceleration=0.0,
    )
    late_state = SimpleNamespace(
        distance_to_stop_line=34.096,
        speed=13.89,
        acceleration=0.0,
    )
    common = dict(
        passage=passage,
        target_speed_mps=5.89,
        maximum_acceleration_mps2=2.6,
        comfortable_deceleration_mps2=2.8,
        maximum_jerk_mps3=4.0,
        maximum_initial_deceleration_mps2=6.0,
    )
    profile = _rebased_provisional_arrival_profile(
        early_state,
        simulation_time=125.2,
        **common,
    )

    assert profile is not None
    assert profile.control_start_time_seconds == pytest.approx(125.2)
    assert (
        _provisional_profile_binding_reason(
            early_state,
            passage,
            profile,
            simulation_time=125.2,
            tracking_horizon_seconds=2.0,
            control_interval_seconds=0.2,
            speed_limit_mps=13.89,
            maximum_acceleration_mps2=2.6,
            comfortable_deceleration_mps2=2.8,
            maximum_jerk_mps3=4.0,
            stop_line_buffer_m=0.5,
        )
        == "profile_control_start_boundary"
    )
    assert (
        _rebased_provisional_arrival_profile(
            late_state,
            simulation_time=127.2,
            **common,
        )
        is None
    )


def test_v92_native_hdv_slot_binds_before_profile_becomes_unreachable() -> None:
    state = VehicleState(
        simulation_time=124.6,
        vehicle_id="icv",
        vehicle_type="ICV",
        movement_id="W_S",
        approach="W",
        turn="S",
        edge_id="west",
        lane_id="west_2",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=13.89,
        acceleration=0.0,
        waiting_time=0.0,
        time_loss=0.0,
        inside_target_junction=False,
        distance_to_stop_line=70.21,
    )
    passage = SimpleNamespace(
        entry_time=135.40571162722625,
        physical_earliest_entry_time=135.3978709146715,
        conflict_profile_speed_cap_mps=None,
        conflict_profile_predecessor_ids=(),
    )
    profile = _rebased_provisional_arrival_profile(
        state,
        passage,
        simulation_time=124.6,
        target_speed_mps=11.846138891367737,
        maximum_acceleration_mps2=2.6,
        comfortable_deceleration_mps2=3.0,
        maximum_jerk_mps3=4.0,
    )

    assert profile is not None
    common = dict(
        simulation_time=124.6,
        tracking_horizon_seconds=2.0,
        control_interval_seconds=0.2,
        speed_limit_mps=13.89,
        maximum_acceleration_mps2=2.6,
        comfortable_deceleration_mps2=3.0,
        maximum_jerk_mps3=4.0,
        stop_line_buffer_m=0.5,
    )
    assert (
        _provisional_profile_binding_reason(
            state,
            passage,
            profile,
            **common,
        )
        == "profile_control_start_boundary"
    )


def test_v41_viability_binding_rebases_profile_from_live_state() -> None:
    state = VehicleState(
        simulation_time=124.8,
        vehicle_id="icv",
        vehicle_type="ICV",
        movement_id="W_S",
        approach="W",
        turn="S",
        edge_id="west",
        lane_id="west_2",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=13.89,
        acceleration=0.0,
        waiting_time=0.0,
        time_loss=0.0,
        inside_target_junction=False,
        distance_to_stop_line=67.432,
    )

    profile = _rebased_provisional_arrival_profile(
        state,
        SimpleNamespace(entry_time=131.354715623),
        simulation_time=124.8,
        target_speed_mps=13.89,
        maximum_acceleration_mps2=2.6,
        comfortable_deceleration_mps2=3.0,
        maximum_jerk_mps3=5.0,
    )

    assert profile is not None
    assert profile.start_time_seconds == pytest.approx(124.8)
    assert profile.arrival_time_seconds == pytest.approx(131.354715623)
    assert profile.distance_m == pytest.approx(67.432)
    assert profile.target_speed_mps == pytest.approx(13.89)


def test_v77_transaction_promotion_rebases_unexecuted_profile_prefix() -> None:
    state = VehicleState(
        simulation_time=2.0,
        vehicle_id="icv",
        vehicle_type="ICV",
        movement_id="N_L",
        approach="N",
        turn="L",
        edge_id="north",
        lane_id="north_3",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=10.0,
        acceleration=0.0,
        waiting_time=0.0,
        time_loss=0.0,
        inside_target_junction=False,
        distance_to_stop_line=35.0,
    )
    passage = PreparedResidualPassage(
        vehicle_id="icv",
        movement_id="N_L",
        lane_id="north_3",
        entry_time=7.0,
        exit_time=13.5,
        target_entry_speed_mps=4.0,
        efss_earliest_entry_time=7.0,
        physical_earliest_entry_time=6.0,
        requested_delay_seconds=0.0,
        decoder_shift_seconds=0.0,
        service_priority=0.5,
    )
    stale = _rebased_provisional_arrival_profile(
        replace(state, simulation_time=0.0, distance_to_stop_line=55.0),
        passage,
        simulation_time=0.0,
        target_speed_mps=4.0,
        maximum_acceleration_mps2=2.6,
        comfortable_deceleration_mps2=2.8,
        maximum_jerk_mps3=4.0,
    )
    assert stale is not None
    controller = object.__new__(V39ModelDrivenController)
    controller.state_by_vehicle = {"icv": state}
    controller._trajectory_profiles = {"icv": stale}
    controller._provisional_profile_bound_vehicle_ids = set()
    controller._provisional_passages = {"icv": passage}
    controller._provisional_observed_hdv_ids = {}
    controller._transaction_locked_passages = {}
    controller._transaction_observed_hdv_ids = {}
    controller._rollback_service_priority_vehicle_ids = {"icv"}
    controller._replan_safe_approach_vehicle_ids = set()
    controller.trajectory_planner = SimpleNamespace(
        config=SimpleNamespace(
            maximum_acceleration_mps2=2.6,
            maximum_jerk_mps3=4.0,
        )
    )
    controller.joint_config = SimpleNamespace(comfortable_deceleration_mps2=2.8)
    controller.v39_provisional_promotion_count = 0
    controller.v39_provisional_profile_viability_binding_count = 0
    controller.v39_provisional_profile_viability_binding_vehicle_ids = set()
    controller.v39_provisional_profile_rebase_failure_count = 0
    controller.v39_rollback_service_priority_lock_count = 0

    assert controller._promote_to_transaction_lock("icv", passage, simulation_time=2.0)

    rebound = controller._trajectory_profiles["icv"]
    assert rebound.start_time_seconds == pytest.approx(2.0)
    assert rebound.initial_speed_mps == pytest.approx(10.0)
    assert controller._provisional_profile_bound_vehicle_ids == {"icv"}
    assert controller._transaction_locked_passages == {"icv": passage}
    assert controller._rollback_service_priority_vehicle_ids == {"icv"}
    assert controller.v39_rollback_service_priority_lock_count == 1
    assert controller.v39_provisional_profile_rebase_failure_count == 0


def test_v85_transaction_promotion_rolls_back_when_profile_rebase_fails() -> None:
    state = VehicleState(
        simulation_time=6.8,
        vehicle_id="icv",
        vehicle_type="ICV",
        movement_id="N_L",
        approach="N",
        turn="L",
        edge_id="north",
        lane_id="north_3",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=10.0,
        acceleration=0.0,
        waiting_time=0.0,
        time_loss=0.0,
        inside_target_junction=False,
        distance_to_stop_line=35.0,
    )
    passage = PreparedResidualPassage(
        vehicle_id="icv",
        movement_id="N_L",
        lane_id="north_3",
        entry_time=7.0,
        exit_time=13.5,
        target_entry_speed_mps=4.0,
        efss_earliest_entry_time=7.0,
        physical_earliest_entry_time=6.0,
        requested_delay_seconds=0.0,
        decoder_shift_seconds=0.0,
        service_priority=0.5,
    )
    stale = _rebased_provisional_arrival_profile(
        replace(state, simulation_time=0.0, distance_to_stop_line=55.0),
        passage,
        simulation_time=0.0,
        target_speed_mps=4.0,
        maximum_acceleration_mps2=2.6,
        comfortable_deceleration_mps2=2.8,
        maximum_jerk_mps3=4.0,
    )
    assert stale is not None
    controller = object.__new__(V39ModelDrivenController)
    controller.state_by_vehicle = {"icv": state}
    controller._trajectory_profiles = {"icv": stale}
    controller._provisional_profile_bound_vehicle_ids = set()
    controller._provisional_passages = {"icv": passage}
    controller._provisional_observed_hdv_ids = {"icv": frozenset({"hdv"})}
    controller._transaction_locked_passages = {}
    controller._transaction_observed_hdv_ids = {}
    controller._replan_safe_approach_vehicle_ids = set()
    controller.trajectory_planner = SimpleNamespace(
        config=SimpleNamespace(
            maximum_acceleration_mps2=2.6,
            maximum_jerk_mps3=4.0,
        )
    )
    controller.joint_config = SimpleNamespace(comfortable_deceleration_mps2=2.8)
    controller.v39_provisional_promotion_count = 0
    controller.v39_provisional_profile_viability_binding_count = 0
    controller.v39_provisional_profile_viability_binding_vehicle_ids = set()
    controller.v39_provisional_profile_rebase_failure_count = 0

    assert not controller._promote_to_transaction_lock(
        "icv", passage, simulation_time=6.8
    )
    assert controller._provisional_passages == {"icv": passage}
    assert controller._transaction_locked_passages == {}
    assert controller._trajectory_profiles == {"icv": stale}
    assert controller.v39_provisional_profile_rebase_failure_count == 1


def test_v39_internal_conflict_profile_executes_only_to_declared_distance() -> None:
    passage = PreparedResidualPassage(
        vehicle_id="icv",
        movement_id="S_S",
        lane_id="incoming_s_1",
        entry_time=10.0,
        exit_time=16.5,
        target_entry_speed_mps=4.89,
        efss_earliest_entry_time=10.0,
        physical_earliest_entry_time=9.0,
        requested_delay_seconds=0.0,
        decoder_shift_seconds=0.0,
        service_priority=0.8,
        predicted_entry_speed_mps=4.89,
        conflict_profile_speed_cap_mps=4.89,
        conflict_profile_control_distance_m=21.494,
        conflict_profile_predecessor_ids=("hdv",),
        conflict_profile_minimum_pet_seconds=2.7,
    )
    commands: list[tuple[str, float, float]] = []

    class VehicleAPI:
        @staticmethod
        def slowDown(vehicle_id: str, speed: float, duration: float) -> None:
            commands.append((vehicle_id, speed, duration))

    libsumo = SimpleNamespace(vehicle=VehicleAPI())

    assert _apply_internal_conflict_profile_speed(
        libsumo,
        vehicle_id="icv",
        passage=passage,
        progress_m=20.0,
        control_interval_seconds=0.2,
    )
    assert commands == [("icv", 4.89, 0.2)]
    assert not _apply_internal_conflict_profile_speed(
        libsumo,
        vehicle_id="icv",
        passage=passage,
        progress_m=21.494,
        control_interval_seconds=0.2,
    )


def test_v101_live_profile_dependencies_do_not_cancel_internal_speed_contract() -> None:
    passage = PreparedResidualPassage(
        vehicle_id="icv",
        movement_id="E_S",
        lane_id="east_2",
        entry_time=10.0,
        exit_time=16.5,
        target_entry_speed_mps=7.99,
        efss_earliest_entry_time=10.0,
        physical_earliest_entry_time=9.0,
        requested_delay_seconds=0.0,
        decoder_shift_seconds=0.0,
        service_priority=0.8,
        conflict_profile_speed_cap_mps=7.99,
        conflict_profile_control_distance_m=52.21,
        conflict_profile_predecessor_ids=("leader", "crossing_icv"),
        conflict_profile_minimum_pet_seconds=1.5,
    )

    assert (
        _unexpected_internal_conflict_vehicle_ids(
            passage,
            unresolved_vehicle_ids=frozenset({"leader", "crossing_icv"}),
            profile_cap_active=True,
        )
        == frozenset()
    )
    assert _unexpected_internal_conflict_vehicle_ids(
        passage,
        unresolved_vehicle_ids=frozenset({"leader", "new_vehicle"}),
        profile_cap_active=True,
    ) == frozenset({"new_vehicle"})
    assert _unexpected_internal_conflict_vehicle_ids(
        passage,
        unresolved_vehicle_ids=frozenset({"leader"}),
        profile_cap_active=False,
    ) == frozenset({"leader"})


def test_v93_conflict_profile_cap_releases_after_dependency_reaches_exit() -> None:
    passage = PreparedResidualPassage(
        vehicle_id="icv",
        movement_id="E_L",
        lane_id="east",
        entry_time=10.0,
        exit_time=16.5,
        target_entry_speed_mps=5.0,
        efss_earliest_entry_time=10.0,
        physical_earliest_entry_time=9.0,
        requested_delay_seconds=0.0,
        decoder_shift_seconds=0.0,
        service_priority=0.8,
        conflict_profile_speed_cap_mps=5.0,
        conflict_profile_control_distance_m=20.0,
        conflict_profile_predecessor_ids=("hdv",),
    )
    movement_map = {"movements": [{"movement": "W_S", "outgoing_edge": "out"}]}
    inside = SimpleNamespace(
        edge_id=":82_9",
        inside_target_junction=True,
    )
    outgoing = SimpleNamespace(
        edge_id="out",
        inside_target_junction=False,
    )

    assert _v39_conflict_profile_cap_active(
        passage,
        progress_m=4.0,
        state_by_vehicle={"hdv": inside},
        movement_map=movement_map,
    )
    assert not _v39_conflict_profile_cap_active(
        passage,
        progress_m=4.0,
        state_by_vehicle={"hdv": outgoing},
        movement_map=movement_map,
    )
    # A forecast with no live state remains hard until its rolling window is
    # retired; an absent dependency with no forecast is already cleared.
    assert _v39_conflict_profile_cap_active(
        passage,
        progress_m=4.0,
        state_by_vehicle={},
        movement_map=movement_map,
        active_window_vehicle_ids={"hdv"},
    )
    assert not _v39_conflict_profile_cap_active(
        passage,
        progress_m=4.0,
        state_by_vehicle={},
        movement_map=movement_map,
    )


def test_v93_internal_speed_contract_exists_only_for_live_conflict_profile() -> None:
    plain = SimpleNamespace(conflict_profile_speed_cap_mps=None)
    profiled = SimpleNamespace(conflict_profile_speed_cap_mps=5.0)

    assert not _v39_internal_speed_contract_required(None, profile_cap_active=False)
    assert not _v39_internal_speed_contract_required(plain, profile_cap_active=True)
    assert not _v39_internal_speed_contract_required(profiled, profile_cap_active=False)
    assert _v39_internal_speed_contract_required(profiled, profile_cap_active=True)


def test_v98_inside_priority_continuity_is_monotonic_after_entry() -> None:
    passage = SimpleNamespace(conflict_profile_speed_cap_mps=None)
    common = {
        "vehicle_id": "icv",
        "passage": passage,
        "previously_overridden_vehicle_ids": {"icv"},
        "transaction_locked_vehicle_ids": {"icv"},
    }

    assert _inside_priority_continuity_allowed(**common)
    assert _inside_priority_continuity_allowed(
        **{**common, "passage": SimpleNamespace(conflict_profile_speed_cap_mps=5.0)}
    )
    assert not _inside_priority_continuity_allowed(
        **{**common, "transaction_locked_vehicle_ids": set()}
    )
    assert _inside_priority_continuity_allowed(
        **{**common, "unresolved_internal_conflict_vehicle_ids": {"hdv"}}
    )


def test_v100_explicit_open_capture_requires_every_atomic_boundary() -> None:
    common = {
        "link_open": True,
        "slot_open": False,
        "downstream_available": True,
        "distance_to_stop_line_m": 5.2,
        "speed_mps": 1.4,
        "open_duration_seconds": 0.4,
        "minimum_open_duration_seconds": 0.4,
        "maximum_distance_m": 6.5,
        "minimum_speed_mps": 1.0,
        "maximum_speed_mps": 5.0,
        "has_longitudinal_leader": False,
        "has_conflicting_icv": False,
    }

    assert _explicit_open_native_capture_ready(**common)
    for change in (
        {"link_open": False},
        {"slot_open": True},
        {"downstream_available": False},
        {"distance_to_stop_line_m": 6.51},
        {"speed_mps": 0.99},
        {"speed_mps": 5.01},
        {"open_duration_seconds": 0.39},
        {"has_longitudinal_leader": True},
        {"has_conflicting_icv": True},
    ):
        assert not _explicit_open_native_capture_ready(**{**common, **change})


def test_v136_explicit_open_capture_uses_true_decoder_delay() -> None:
    controller = object.__new__(V39ModelDrivenController)
    controller._explicit_open_native_capture_enabled = True
    controller._explicit_open_native_capture_since = {"icv": 10.0}
    controller._explicit_open_native_capture_minimum_projection_delay_seconds = 2.0
    state = SimpleNamespace(vehicle_id="icv")
    passage = SimpleNamespace(
        # A retained/natural timing anchor can be far later than the physical
        # arrival without the learned decoder adding any delay.
        entry_time=20.0,
        physical_earliest_entry_time=10.0,
        decoder_shift_seconds=0.0,
    )

    assert not controller._explicit_open_native_capture_allowed(
        state,
        passage,
        simulation_time=12.0,
    )
    assert "icv" not in controller._explicit_open_native_capture_since


def test_v139_mixed_traffic_recovery_is_bounded_to_certified_penetration() -> None:
    assert _v39_mixed_traffic_recovery_enabled(
        configured=True,
        icv_penetration=0.6,
        maximum_icv_penetration=0.6,
    )
    assert not _v39_mixed_traffic_recovery_enabled(
        configured=True,
        icv_penetration=0.8,
        maximum_icv_penetration=0.6,
    )
    assert not _v39_mixed_traffic_recovery_enabled(
        configured=False,
        icv_penetration=0.2,
        maximum_icv_penetration=0.6,
    )
    with pytest.raises(ValueError, match="penetration"):
        _v39_mixed_traffic_recovery_enabled(
            configured=True,
            icv_penetration=1.01,
            maximum_icv_penetration=0.6,
        )


def test_v140_actor_churn_fallback_is_high_penetration_and_latched() -> None:
    common = {
        "configured": True,
        "already_active": False,
        "icv_penetration": 0.8,
        "minimum_icv_penetration": 0.8,
        "transaction_lock_rollback_count": 128,
        "minimum_transaction_lock_rollback_count": 128,
    }
    assert _v39_actor_churn_efss_fallback_required(**common)
    assert not _v39_actor_churn_efss_fallback_required(
        **{**common, "icv_penetration": 0.6}
    )
    assert not _v39_actor_churn_efss_fallback_required(
        **{**common, "transaction_lock_rollback_count": 127}
    )
    assert _v39_actor_churn_efss_fallback_required(
        **{
            **common,
            "already_active": True,
            "transaction_lock_rollback_count": 0,
        }
    )
    assert not _v39_actor_churn_efss_fallback_required(
        **{**common, "configured": False, "already_active": True}
    )


def test_v141_ttc_override_requires_an_observed_exact_open_link() -> None:
    assert _v39_exact_link_open_ttc_override_allowed(
        configured=True,
        exact_link_observed=True,
        exact_link_open=True,
    )
    assert not _v39_exact_link_open_ttc_override_allowed(
        configured=False,
        exact_link_observed=True,
        exact_link_open=True,
    )
    assert not _v39_exact_link_open_ttc_override_allowed(
        configured=True,
        exact_link_observed=False,
        exact_link_open=True,
    )
    assert not _v39_exact_link_open_ttc_override_allowed(
        configured=True,
        exact_link_observed=True,
        exact_link_open=False,
    )


def test_v100_forecast_delay_capture_requires_reversible_icv_context() -> None:
    common = {
        "schedule_delay_seconds": 5.2,
        "minimum_schedule_delay_seconds": 2.0,
        "distance_to_stop_line_m": 48.0,
        "maximum_distance_m": 60.0,
        "downstream_available": True,
        "physically_irreversible": False,
        "has_learned_icv_leader": False,
        "has_irreversible_icv_conflict": False,
        "minimum_pet_seconds": 2.0,
        "required_pet_seconds": 2.0,
        "waiting_time_seconds": 10.0,
        "minimum_waiting_time_seconds": 10.0,
    }

    assert _forecast_delay_native_capture_ready(**common)
    assert _forecast_delay_native_capture_ready(
        **{**common, "minimum_pet_seconds": 0.0}
    )
    for change in (
        {"schedule_delay_seconds": 1.99},
        {"distance_to_stop_line_m": 60.01},
        {"downstream_available": False},
        {"physically_irreversible": True},
        {"has_learned_icv_leader": True},
        {"has_irreversible_icv_conflict": True},
        {"minimum_pet_seconds": 1.99},
        {"waiting_time_seconds": 9.99},
    ):
        assert not _forecast_delay_native_capture_ready(**{**common, **change})


def test_v39_live_ttc_shield_activates_before_stopping_becomes_irreversible() -> None:
    common = {
        "live_ttc_seconds": 0.9507684366257667,
        "ttc_floor_seconds": 1.5,
        "preview_seconds": 1.5,
        "comfortable_deceleration_mps2": 2.8,
        "stop_line_buffer_m": 0.5,
    }

    assert _live_ttc_shield_required(
        SimpleNamespace(
            speed=2.5279643902030466,
            distance_to_stop_line=5.225498948915229,
        ),
        **common,
    )
    assert not _live_ttc_shield_required(
        SimpleNamespace(
            speed=2.0079643902030466,
            distance_to_stop_line=5.731091826955838,
        ),
        **common,
    )
    assert not _live_ttc_shield_required(
        SimpleNamespace(speed=5.0, distance_to_stop_line=1.0),
        **{**common, "live_ttc_seconds": 1.5},
    )


def test_v39_provisional_plan_speed_remains_below_stopping_envelope() -> None:
    state = SimpleNamespace(speed=13.0, distance_to_stop_line=20.0)

    target = _provisional_approach_speed_target(
        state,
        speed_limit_mps=13.89,
        maximum_acceleration_mps2=2.6,
        comfortable_deceleration_mps2=2.8,
        control_interval_seconds=0.2,
        stop_line_buffer_m=0.5,
        planned_speed_mps=5.0,
    )

    assert np.isclose(target, 5.0)
    assert target * target / (2.0 * 2.8) + 0.5 < state.distance_to_stop_line


def test_v39_future_passage_is_not_current_crossing_authority() -> None:
    future = SimpleNamespace(entry_time=8.0)

    assert not _passage_slot_is_open(
        future,
        simulation_time=5.0,
        control_interval=0.2,
    )
    assert _passage_slot_is_open(
        future,
        simulation_time=7.8,
        control_interval=0.2,
    )


def test_v39_future_slot_stopline_staging_is_not_a_shield_failure() -> None:
    future = SimpleNamespace(entry_time=8.0)
    stopped_at_line = SimpleNamespace(speed=0.0, distance_to_stop_line=0.1)
    approaching = SimpleNamespace(speed=6.0, distance_to_stop_line=8.0)

    assert _planned_slot_wait_required(
        stopped_at_line,
        future,
        simulation_time=5.0,
        control_interval=0.2,
        stop_line_buffer_m=0.5,
        comfortable_deceleration_mps2=2.8,
    )
    assert not _planned_slot_wait_required(
        approaching,
        future,
        simulation_time=5.0,
        control_interval=0.2,
        stop_line_buffer_m=0.5,
        comfortable_deceleration_mps2=2.8,
    )
    assert not _planned_slot_wait_required(
        stopped_at_line,
        future,
        simulation_time=7.8,
        control_interval=0.2,
        stop_line_buffer_m=0.5,
        comfortable_deceleration_mps2=2.8,
    )


def test_v101_future_slot_stages_at_comfortable_stopping_boundary() -> None:
    future = SimpleNamespace(entry_time=10.0)
    state = SimpleNamespace(speed=10.0, distance_to_stop_line=20.0)

    assert _future_slot_stop_staging_required(
        state,
        future,
        simulation_time=4.0,
        control_interval=0.2,
        comfortable_deceleration_mps2=2.8,
        stop_line_buffer_m=0.5,
    )
    assert not _future_slot_stop_staging_required(
        state,
        future,
        simulation_time=9.8,
        control_interval=0.2,
        comfortable_deceleration_mps2=2.8,
        stop_line_buffer_m=0.5,
    )


def test_v39_native_advisory_slot_handoff_ignores_only_rolling_hdv_forecast() -> None:
    manager = _manager()
    passage = PreparedResidualPassage(
        vehicle_id="icv",
        movement_id="E_S",
        lane_id="east",
        entry_time=12.0,
        exit_time=18.5,
        target_entry_speed_mps=8.0,
        efss_earliest_entry_time=10.0,
        physical_earliest_entry_time=10.0,
        requested_delay_seconds=2.0,
        decoder_shift_seconds=0.0,
        service_priority=0.5,
    )
    rolling_hdv = ReservationWindow(
        vehicle_id="hdv",
        movement_id="S_S",
        lane_id="south",
        entry_time=11.0,
        exit_time=17.5,
        natural_entry_time=11.0,
        source="sumo_native_hdv_approach_prediction",
    )
    controller = object.__new__(V39ModelDrivenController)
    controller._native_advisory_slot_handoff_enabled = True
    controller._native_advisory_slot_handoff_distance_m = 2.0
    controller._committed_passages = {}
    controller._accepted_passages = {"icv": passage}
    controller._latest_fixed_windows = (rolling_hdv,)
    controller.state_by_vehicle = {
        "icv": SimpleNamespace(vehicle_id="icv", vehicle_type="ICV"),
    }
    controller.request_manager = SimpleNamespace(
        get=lambda _vehicle_id: SimpleNamespace(downstream_available=True)
    )
    controller.timing = SimpleNamespace(vehicle_decision_interval=0.2)
    controller.joint_config = SimpleNamespace(comfortable_deceleration_mps2=2.8)
    controller.wait_controller = SimpleNamespace(stop_line_buffer=0.5)
    controller.reservation_manager = manager
    state = SimpleNamespace(
        vehicle_id="icv",
        inside_target_junction=False,
        distance_to_stop_line=0.1,
        speed=0.0,
    )

    assert controller._native_advisory_slot_handoff_allowed(
        state,
        passage,
        simulation_time=5.0,
        live_ttc=None,
    )
    assert _is_rolling_native_hdv_window(rolling_hdv)


def test_v123_material_speed_repeated_chatter_uses_atomic_native_handoff() -> None:
    emergency_state = SimpleNamespace(
        inside_target_junction=False,
        speed=5.0,
        acceleration=-4.5,
    )

    assert not _v39_native_gap_emergency_chatter_handoff_required(
        emergency_state,
        simulation_time=10.0,
        previous_control_mode=ControlMode.DREAMER_ENTER,
        previous_emergency_transition_time=None,
        emergency_deceleration_magnitude_mps2=4.4,
        minimum_transition_speed_mps=4.0,
        repetition_window_seconds=3.0,
    )
    assert _v39_native_gap_emergency_chatter_handoff_required(
        emergency_state,
        simulation_time=10.0,
        previous_control_mode=ControlMode.DREAMER_ENTER,
        previous_emergency_transition_time=8.0,
        emergency_deceleration_magnitude_mps2=4.4,
        minimum_transition_speed_mps=4.0,
        repetition_window_seconds=3.0,
    )
    assert not _v39_native_gap_emergency_chatter_handoff_required(
        emergency_state,
        simulation_time=10.0,
        previous_control_mode=ControlMode.DREAMER_ENTER,
        previous_emergency_transition_time=6.0,
        emergency_deceleration_magnitude_mps2=4.4,
        minimum_transition_speed_mps=4.0,
        repetition_window_seconds=3.0,
    )
    assert not _v39_native_gap_emergency_chatter_handoff_required(
        emergency_state,
        simulation_time=10.0,
        previous_control_mode=ControlMode.SUMO_NATIVE,
        previous_emergency_transition_time=8.0,
        emergency_deceleration_magnitude_mps2=4.4,
        minimum_transition_speed_mps=4.0,
        repetition_window_seconds=3.0,
    )
    assert not _v39_native_gap_emergency_chatter_handoff_required(
        SimpleNamespace(
            inside_target_junction=False,
            speed=5.0,
            acceleration=-4.3,
        ),
        simulation_time=10.0,
        previous_control_mode=ControlMode.DREAMER_ENTER,
        previous_emergency_transition_time=8.0,
        emergency_deceleration_magnitude_mps2=4.4,
        minimum_transition_speed_mps=4.0,
        repetition_window_seconds=3.0,
    )
    assert not _v39_native_gap_emergency_chatter_handoff_required(
        SimpleNamespace(
            inside_target_junction=False,
            speed=1.95,
            acceleration=-4.5,
        ),
        simulation_time=10.0,
        previous_control_mode=ControlMode.DREAMER_ENTER,
        previous_emergency_transition_time=8.0,
        emergency_deceleration_magnitude_mps2=4.4,
        minimum_transition_speed_mps=4.0,
        repetition_window_seconds=3.0,
    )


def test_v130_emergency_chatter_keeps_only_a_clean_near_term_slot_learned() -> None:
    request = ICVRequest(
        vehicle_id="icv",
        movement_id="W_S",
        approach="W",
        turn="S",
        lane_id="west",
        distance_to_stop_line=27.0,
        speed=9.1,
        request_time=5.0,
        waiting_time=0.0,
        estimated_arrival_time=18.3,
        downstream_available=True,
        inside_conflict_zone=False,
    )
    passage = PreparedResidualPassage(
        vehicle_id="icv",
        movement_id="W_S",
        lane_id="west",
        entry_time=20.3,
        exit_time=26.8,
        target_entry_speed_mps=12.8,
        efss_earliest_entry_time=20.3,
        physical_earliest_entry_time=20.3,
        requested_delay_seconds=0.0,
        decoder_shift_seconds=0.0,
        service_priority=0.8,
    )

    assert _v39_native_gap_emergency_learned_continuity_required(
        request,
        passage,
        simulation_time=16.0,
        control_interval=0.2,
        maximum_slot_lead_seconds=5.0,
        maximum_natural_delay_seconds=2.5,
    )
    assert not _v39_native_gap_emergency_learned_continuity_required(
        request,
        replace(passage, entry_time=23.1, exit_time=29.6),
        simulation_time=16.0,
        control_interval=0.2,
        maximum_slot_lead_seconds=5.0,
        maximum_natural_delay_seconds=2.5,
    )
    assert not _v39_native_gap_emergency_learned_continuity_required(
        replace(request, waiting_time=0.2),
        passage,
        simulation_time=16.0,
        control_interval=0.2,
        maximum_slot_lead_seconds=5.0,
        maximum_natural_delay_seconds=2.5,
    )
    assert not _v39_native_gap_emergency_learned_continuity_required(
        request,
        replace(passage, conflict_profile_predecessor_ids=("hdv",)),
        simulation_time=16.0,
        control_interval=0.2,
        maximum_slot_lead_seconds=5.0,
        maximum_natural_delay_seconds=2.5,
    )


def test_v133_native_lane_choice_requires_a_stalled_leader_and_parallel_lane() -> None:
    stalled = SimpleNamespace(
        vehicle_type="ICV",
        vehicle_id="stalled",
        movement_id="N_S",
        inside_target_junction=False,
        distance_to_stop_line=0.1,
        speed=0.0,
        waiting_time=8.0,
    )
    follower = SimpleNamespace(
        vehicle_type="ICV",
        vehicle_id="follower",
        movement_id="N_S",
        inside_target_junction=False,
        distance_to_stop_line=340.0,
        speed=13.0,
        waiting_time=0.0,
    )
    movement_map = {
        "movements": (
            {
                "movement": "N_S",
                "connection_lanes": (
                    {"from_lane": "north_1"},
                    {"from_lane": "north_2"},
                ),
            },
        )
    }
    kwargs = dict(
        rollback_count_by_vehicle={"stalled": 9},
        minimum_waiting_time_seconds=4.0,
        minimum_rollback_count=3,
        maximum_speed_mps=0.1,
        maximum_stopline_distance_m=1.5,
        maximum_follower_distance_m=400.0,
        minimum_follower_speed_mps=4.0,
    )

    assert _v39_stalled_parallel_lane_native_choice_ids(
        {"stalled": stalled, "follower": follower}, movement_map, **kwargs
    ) == frozenset({"stalled"})
    assert not _v39_stalled_parallel_lane_native_choice_ids(
        {"stalled": stalled}, movement_map, **kwargs
    )
    single_lane_map = {
        "movements": (
            {
                "movement": "N_S",
                "connection_lanes": ({"from_lane": "north_1"},),
            },
        )
    }
    assert not _v39_stalled_parallel_lane_native_choice_ids(
        {"stalled": stalled, "follower": follower}, single_lane_map, **kwargs
    )


def test_v105_native_gap_tick_keeps_icv_transactions_atomic() -> None:
    manager = _manager()
    passage = PreparedResidualPassage(
        vehicle_id="icv",
        movement_id="E_S",
        lane_id="east",
        entry_time=12.0,
        exit_time=18.5,
        target_entry_speed_mps=8.0,
        efss_earliest_entry_time=10.0,
        physical_earliest_entry_time=9.0,
        requested_delay_seconds=0.0,
        decoder_shift_seconds=0.0,
        service_priority=0.8,
    )
    state = SimpleNamespace(
        vehicle_id="icv",
        vehicle_type="ICV",
        inside_target_junction=False,
        distance_to_stop_line=0.7,
        speed=0.0,
    )
    controller = object.__new__(V39ModelDrivenController)
    controller._native_gap_tick_arbitration_enabled = True
    controller._native_gap_tick_arbitration_distance_m = 2.0
    controller._v39_coordination_required_vehicle_ids = set()
    controller.request_manager = SimpleNamespace(
        get=lambda _vehicle_id: SimpleNamespace(
            downstream_available=True,
            estimated_arrival_time=6.0,
        )
    )
    controller.timing = SimpleNamespace(vehicle_decision_interval=0.2)
    controller.joint_config = SimpleNamespace(
        comfortable_deceleration_mps2=2.8,
        traversal_seconds=6.5,
    )
    controller.wait_controller = SimpleNamespace(stop_line_buffer=0.5)
    controller._latest_native_hdv_priority = _NativeHDVPriorityRelations(
        observed_icv_link_ids=frozenset({"icv"}),
    )
    controller.reservation_manager = manager
    controller.state_by_vehicle = {"icv": state}
    controller._accepted_passages = {"icv": passage}
    controller._latest_fixed_windows = ()

    assert controller._native_gap_tick_arbitration_allowed(
        state,
        passage,
        simulation_time=5.0,
        live_ttc=None,
    )

    one_sided_conflict_profile = replace(
        passage,
        conflict_profile_predecessor_ids=("hdv",),
    )
    assert controller._native_gap_tick_arbitration_allowed(
        state,
        one_sided_conflict_profile,
        simulation_time=5.0,
        live_ttc=None,
    )

    dependent_successor = replace(
        passage,
        vehicle_id="successor_icv",
        movement_id="S_S",
        lane_id="south",
        entry_time=20.0,
        exit_time=26.5,
        transaction_predecessor_ids=("icv",),
    )
    controller._accepted_passages["successor_icv"] = dependent_successor
    controller.junction_priority_override_vehicle_ids = {"icv"}
    assert not controller._native_gap_tick_arbitration_allowed(
        state,
        passage,
        simulation_time=5.0,
        live_ttc=None,
    )
    assert (
        controller.v39_native_gap_tick_arbitration_rejection_reasons[
            "validated_dependency_approach_continuity"
        ]
        == 1
    )
    controller._accepted_passages.pop("successor_icv")
    controller.junction_priority_override_vehicle_ids.clear()

    narrow_gap_transaction = replace(
        passage,
        conflict_profile_predecessor_ids=("hdv",),
        conflict_profile_successor_ids=("other_icv",),
    )
    assert not controller._native_gap_tick_arbitration_allowed(
        state,
        narrow_gap_transaction,
        simulation_time=5.0,
        live_ttc=None,
    )
    assert (
        controller.v39_native_gap_tick_arbitration_rejection_reasons[
            "two_sided_conflict_profile_transaction"
        ]
        == 1
    )

    conflicting = replace(
        passage,
        vehicle_id="other_icv",
        movement_id="S_S",
        lane_id="south",
        entry_time=6.0,
        exit_time=12.5,
    )
    controller.state_by_vehicle["other_icv"] = SimpleNamespace(vehicle_type="ICV")
    controller._accepted_passages["other_icv"] = conflicting

    assert not controller._native_gap_tick_arbitration_allowed(
        state,
        passage,
        simulation_time=5.0,
        live_ttc=None,
    )


def test_v39_native_advisory_slot_handoff_keeps_committed_icv_conflict_locked() -> None:
    manager = _manager()
    passage = PreparedResidualPassage(
        vehicle_id="icv",
        movement_id="E_S",
        lane_id="east",
        entry_time=12.0,
        exit_time=18.5,
        target_entry_speed_mps=8.0,
        efss_earliest_entry_time=10.0,
        physical_earliest_entry_time=10.0,
        requested_delay_seconds=2.0,
        decoder_shift_seconds=0.0,
        service_priority=0.5,
    )
    committed_icv = PreparedResidualPassage(
        vehicle_id="other_icv",
        movement_id="S_S",
        lane_id="south",
        entry_time=11.0,
        exit_time=17.5,
        target_entry_speed_mps=8.0,
        efss_earliest_entry_time=11.0,
        physical_earliest_entry_time=11.0,
        requested_delay_seconds=0.0,
        decoder_shift_seconds=0.0,
        service_priority=0.5,
    )
    controller = object.__new__(V39ModelDrivenController)
    controller._native_advisory_slot_handoff_enabled = True
    controller._native_advisory_slot_handoff_distance_m = 2.0
    controller._committed_passages = {"other_icv": committed_icv}
    controller._accepted_passages = {
        "icv": passage,
        "other_icv": committed_icv,
    }
    controller._latest_fixed_windows = ()
    controller.state_by_vehicle = {
        "icv": SimpleNamespace(vehicle_id="icv", vehicle_type="ICV"),
        "other_icv": SimpleNamespace(vehicle_id="other_icv", vehicle_type="ICV"),
    }
    controller.request_manager = SimpleNamespace(
        get=lambda _vehicle_id: SimpleNamespace(downstream_available=True)
    )
    controller.timing = SimpleNamespace(vehicle_decision_interval=0.2)
    controller.joint_config = SimpleNamespace(comfortable_deceleration_mps2=2.8)
    controller.wait_controller = SimpleNamespace(stop_line_buffer=0.5)
    controller.reservation_manager = manager
    state = SimpleNamespace(
        vehicle_id="icv",
        inside_target_junction=False,
        distance_to_stop_line=0.1,
        speed=0.0,
    )

    assert not controller._native_advisory_slot_handoff_allowed(
        state,
        passage,
        simulation_time=5.0,
        live_ttc=None,
    )


def test_v39_native_advisory_slot_handoff_allows_stopped_native_icv_only() -> None:
    manager = _manager()
    passage = PreparedResidualPassage(
        vehicle_id="icv",
        movement_id="E_S",
        lane_id="east",
        entry_time=12.0,
        exit_time=18.5,
        target_entry_speed_mps=8.0,
        efss_earliest_entry_time=10.0,
        physical_earliest_entry_time=10.0,
        requested_delay_seconds=2.0,
        decoder_shift_seconds=0.0,
        service_priority=0.5,
    )
    native_window = ReservationWindow(
        vehicle_id="native_icv",
        movement_id="S_S",
        lane_id="south",
        entry_time=11.0,
        exit_time=17.5,
        natural_entry_time=11.0,
        source="sumo_native_icv_no_regret_approach_prediction",
    )
    controller = object.__new__(V39ModelDrivenController)
    controller._native_advisory_slot_handoff_enabled = True
    controller._native_advisory_slot_handoff_distance_m = 2.0
    controller._committed_passages = {}
    controller._accepted_passages = {"icv": passage}
    controller._latest_fixed_windows = (native_window,)
    controller.state_by_vehicle = {
        "icv": SimpleNamespace(vehicle_id="icv", vehicle_type="ICV"),
        "native_icv": SimpleNamespace(
            vehicle_id="native_icv",
            vehicle_type="ICV",
            inside_target_junction=False,
            speed=0.0,
            distance_to_stop_line=0.1,
        ),
    }
    controller.request_manager = SimpleNamespace(
        get=lambda _vehicle_id: SimpleNamespace(downstream_available=True)
    )
    controller.timing = SimpleNamespace(vehicle_decision_interval=0.2)
    controller.joint_config = SimpleNamespace(comfortable_deceleration_mps2=2.8)
    controller.wait_controller = SimpleNamespace(stop_line_buffer=0.5)
    controller.reservation_manager = manager
    state = SimpleNamespace(
        vehicle_id="icv",
        inside_target_junction=False,
        distance_to_stop_line=0.1,
        speed=0.0,
    )

    assert controller._native_advisory_slot_handoff_allowed(
        state,
        passage,
        simulation_time=5.0,
        live_ttc=None,
    )
    controller.state_by_vehicle["native_icv"].speed = 2.0
    assert not controller._native_advisory_slot_handoff_allowed(
        state,
        passage,
        simulation_time=5.0,
        live_ttc=None,
    )


def test_v39_native_replan_handoff_allows_stopped_native_icv_only() -> None:
    manager = _manager()
    native_window = ReservationWindow(
        vehicle_id="native_icv",
        movement_id="S_S",
        lane_id="south",
        entry_time=11.0,
        exit_time=17.5,
        natural_entry_time=11.0,
        source="sumo_native_icv_no_regret_approach_prediction",
    )
    controller = object.__new__(V39ModelDrivenController)
    controller._native_advisory_slot_handoff_enabled = True
    controller._native_advisory_slot_handoff_distance_m = 2.0
    controller._accepted_passages = {}
    controller._latest_fixed_windows = (native_window,)
    controller.movement_map = {"movements": ()}
    controller.state_by_vehicle = {
        "native_icv": SimpleNamespace(
            vehicle_id="native_icv",
            vehicle_type="ICV",
            inside_target_junction=False,
            speed=0.0,
            distance_to_stop_line=0.1,
        )
    }
    controller.request_manager = SimpleNamespace(
        get=lambda _vehicle_id: SimpleNamespace(downstream_available=True)
    )
    controller.joint_config = SimpleNamespace(
        traversal_seconds=6.5,
    )
    controller.reservation_manager = manager
    state = SimpleNamespace(
        vehicle_id="icv",
        movement_id="E_S",
        lane_id="east",
        inside_target_junction=False,
        distance_to_stop_line=6.0,
        speed=1.0,
    )

    assert controller._native_replan_handoff_allowed(
        state,
        simulation_time=5.0,
    )

    controller._v39_coordination_required_vehicle_ids = {"icv"}
    assert not controller._native_replan_handoff_allowed(
        state,
        simulation_time=5.0,
    )
    controller._v39_coordination_required_vehicle_ids.clear()

    controller.state_by_vehicle["native_icv"].speed = 2.0
    assert not controller._native_replan_handoff_allowed(
        state,
        simulation_time=5.0,
    )


def test_v39_stopline_staging_releases_at_arrival_profile_control_start() -> None:
    future = SimpleNamespace(entry_time=137.53)
    stopped_at_line = SimpleNamespace(speed=0.0, distance_to_stop_line=0.362)

    assert _planned_slot_wait_required(
        stopped_at_line,
        future,
        simulation_time=136.2,
        control_interval=0.2,
        stop_line_buffer_m=0.5,
        comfortable_deceleration_mps2=2.8,
        profile_control_start_time=136.608,
    )
    assert not _planned_slot_wait_required(
        stopped_at_line,
        future,
        simulation_time=136.6,
        control_interval=0.2,
        stop_line_buffer_m=0.5,
        comfortable_deceleration_mps2=2.8,
        profile_control_start_time=136.608,
    )
    assert not _passage_slot_is_open(
        future,
        simulation_time=136.6,
        control_interval=0.2,
    )


def test_v39_irreversible_approach_does_not_receive_emergency_wait() -> None:
    future = SimpleNamespace(entry_time=62.1)
    irreversible = SimpleNamespace(speed=13.76, distance_to_stop_line=3.43)

    assert not _planned_slot_wait_required(
        irreversible,
        future,
        simulation_time=61.8,
        control_interval=0.2,
        stop_line_buffer_m=2.0,
        comfortable_deceleration_mps2=2.8,
    )


def test_v39_random_exploration_resamples_only_a_persistently_denied_action() -> None:
    policy = V39RandomPolicyBackend(
        V39RandomPolicyConfig(
            seed=13,
            service_probability=0.65,
            efss_boundary_probability=0.0,
            denied_action_hold_seconds=2.0,
        )
    )
    policy._action_by_vehicle["icv"] = np.asarray((0.25, 0.5, 0.5, 0.5), np.float32)
    policy._sampled_at_by_vehicle["icv"] = 0.0
    encoding = SimpleNamespace(icv_slot_vehicle_ids=("icv",))
    active = np.ones(1, np.float32)

    held = policy.select(encoding, active_slot_mask=active, simulation_time=1.8)
    policy.select(encoding, active_slot_mask=active, simulation_time=2.0)

    assert held[0] == 0.25
    assert policy.audit()["denied_action_resample_count"] == 1
    assert policy.audit()["sampled_vehicle_count"] == 1


def test_v39_random_exploration_biases_residuals_toward_efss() -> None:
    policy = V39RandomPolicyBackend(
        V39RandomPolicyConfig(
            seed=19,
            service_probability=0.99,
            efss_boundary_probability=0.0,
        )
    )

    residuals = np.asarray([policy._sample_vehicle_action()[2:4] for _ in range(4_000)])

    assert np.all(residuals >= 0.0)
    assert np.all(residuals <= 1.0)
    assert float(np.mean(residuals)) < 0.28
    assert float(np.max(residuals)) > 0.85
    assert (
        policy.audit()["residual_exploration_distribution"] == "product_of_two_uniforms"
    )


def test_v39_random_exploration_stratifies_the_residual_response_surface() -> None:
    policy = V39RandomPolicyBackend(
        V39RandomPolicyConfig(
            seed=19,
            service_probability=0.99,
            efss_boundary_probability=0.0,
            residual_exploration_mode="stratified_grid",
        )
    )

    residuals = np.asarray([policy._sample_vehicle_action()[2:4] for _ in range(18)])
    bin_ids = np.stack(
        (
            np.digitize(residuals[:, 0], (0.2, 0.6)),
            np.digitize(residuals[:, 1], (0.2, 0.6)),
        ),
        axis=-1,
    )

    assert {tuple(value) for value in bin_ids} == {
        (delay_bin, speed_bin) for delay_bin in range(3) for speed_bin in range(3)
    }
    assert (
        policy.audit()["residual_exploration_distribution"]
        == "stratified_low_mid_high_grid"
    )


def test_v102_v39_accepts_callable_episode_vlm_provider() -> None:
    controller = object.__new__(V39ModelDrivenController)
    controller.state_by_vehicle = {
        "icv": SimpleNamespace(vehicle_id="icv", vehicle_type="ICV")
    }
    observed: list[object] = []

    def provider(context: object) -> VLMGuidance:
        observed.append(context)
        return VLMGuidance(
            minimum_ttc_delta=0.5,
            minimum_pet_delta=0.3,
            collision_threshold_multiplier=0.8,
            source="structured_local",
        )

    controller.vlm_guidance_provider = provider
    guidance = controller._guidance(2.0, SimpleNamespace())

    assert guidance.source == "structured_local"
    assert len(observed) == 1
    assert observed[0].simulation_time == 2.0
    assert observed[0].vehicle_states[0].vehicle_id == "icv"


def test_v39_native_priority_only_exempts_hdv_that_must_yield_to_icv() -> None:
    class _VehicleAPI:
        def getJunctionFoes(self, vehicle_id: str, distance: float):
            assert distance == 100.0
            if vehicle_id == "icv":
                return (
                    ("hdv_yields", 0, 0, 0, 0, "", "", False, True),
                    ("icv_yields", 0, 0, 0, 0, "", "", True, False),
                    ("both_respond", 0, 0, 0, 0, "", "", True, True),
                )
            return ()

    states = {
        "icv": SimpleNamespace(vehicle_type="ICV", inside_target_junction=False),
        "hdv_yields": SimpleNamespace(vehicle_type="HDV", inside_target_junction=False),
        "icv_yields": SimpleNamespace(vehicle_type="HDV", inside_target_junction=False),
        "both_respond": SimpleNamespace(
            vehicle_type="HDV", inside_target_junction=False
        ),
    }

    libsumo = SimpleNamespace(vehicle=_VehicleAPI())
    relations = _sumo_native_hdv_priority_relations(
        libsumo,
        states=states,
        detection_distance_m=100.0,
    )
    pairs = _sumo_native_hdv_yield_pairs(
        libsumo,
        states=states,
        detection_distance_m=100.0,
    )

    assert pairs == frozenset({("hdv_yields", "icv")})
    assert relations.observed_icv_ids == frozenset({"icv"})
    assert relations.foe_pairs == frozenset(
        {
            ("hdv_yields", "icv"),
            ("icv_yields", "icv"),
            ("both_respond", "icv"),
        }
    )
    assert relations.hdv_yield_pairs == pairs
    assert relations.icv_yield_pairs == frozenset(
        {("icv_yields", "icv"), ("both_respond", "icv")}
    )


def test_v39_native_priority_reads_hdv_side_when_icv_next_junction_differs() -> None:
    class _VehicleAPI:
        def getJunctionFoes(self, vehicle_id: str, distance: float):
            assert distance == 100.0
            if vehicle_id == "hdv":
                return (("icv", 0, 0, 0, 0, "", "", True, False),)
            return ()

    states = {
        "icv": SimpleNamespace(vehicle_type="ICV", inside_target_junction=False),
        "hdv": SimpleNamespace(vehicle_type="HDV", inside_target_junction=False),
    }

    relations = _sumo_native_hdv_priority_relations(
        SimpleNamespace(vehicle=_VehicleAPI()),
        states=states,
        detection_distance_m=100.0,
    )

    assert relations.observed_icv_ids == frozenset({"icv"})
    assert relations.foe_pairs == frozenset({("hdv", "icv")})
    assert relations.hdv_yield_pairs == frozenset({("hdv", "icv")})
    assert not relations.icv_yield_pairs


def test_v39_native_priority_conflicting_bidirectional_evidence_fails_closed() -> None:
    class _VehicleAPI:
        def getJunctionFoes(self, vehicle_id: str, distance: float):
            assert distance == 100.0
            if vehicle_id == "icv":
                return (("hdv", 0, 0, 0, 0, "", "", False, True),)
            return (("icv", 0, 0, 0, 0, "", "", False, True),)

    states = {
        "icv": SimpleNamespace(vehicle_type="ICV", inside_target_junction=False),
        "hdv": SimpleNamespace(vehicle_type="HDV", inside_target_junction=False),
    }

    relations = _sumo_native_hdv_priority_relations(
        SimpleNamespace(vehicle=_VehicleAPI()),
        states=states,
        detection_distance_m=100.0,
    )

    assert not relations.hdv_yield_pairs
    assert relations.icv_yield_pairs == frozenset({("hdv", "icv")})


def test_v102_native_priority_excludes_foe_outside_roadside_detection_range() -> None:
    class _VehicleAPI:
        def getJunctionFoes(self, vehicle_id: str, distance: float):
            assert distance == 100.0
            if vehicle_id == "icv":
                return (("far_hdv", 0, 0, 0, 0, "", "", True, False),)
            raise AssertionError("Out-of-range HDV must not be queried.")

    states = {
        "icv": SimpleNamespace(
            vehicle_type="ICV",
            movement_id="S_L",
            inside_target_junction=False,
            distance_to_stop_line=15.0,
        ),
        "far_hdv": SimpleNamespace(
            vehicle_type="HDV",
            movement_id="N_S",
            inside_target_junction=False,
            distance_to_stop_line=608.0,
        ),
    }

    relations = _sumo_native_hdv_priority_relations(
        SimpleNamespace(vehicle=_VehicleAPI()),
        states=states,
        detection_distance_m=100.0,
    )

    assert relations.observed_icv_ids == frozenset({"icv"})
    assert not relations.foe_pairs
    assert not relations.icv_yield_pairs
    assert not relations.hdv_yield_pairs


def _static_priority_movement_map() -> dict:
    return {
        "sumo_junction_id": "82",
        "movements": [
            {"movement": "W_S", "connectivity_verified": True},
            {"movement": "N_S", "connectivity_verified": True},
        ],
        "sumo_priority_contract": {
            "schema_version": "sumo_movement_priority_contract_v1",
            "source": "sumo_junction_request_response_matrix",
            "junction_id": "82",
            "priority_relations": [
                {
                    "priority_movement": "W_S",
                    "yielding_movement": "N_S",
                    "foe_link_pairs": [[9, 13], [9, 14], [10, 13], [10, 14]],
                }
            ],
        },
    }


def test_v39_static_network_priority_fills_far_range_observation_gap() -> None:
    states = {
        "icv": SimpleNamespace(
            vehicle_type="ICV",
            movement_id="W_S",
            inside_target_junction=False,
        ),
        "hdv": SimpleNamespace(
            vehicle_type="HDV",
            movement_id="N_S",
            inside_target_junction=False,
        ),
    }

    pairs = _sumo_static_hdv_yield_pairs(
        states=states,
        movement_map=_static_priority_movement_map(),
    )
    relations = _sumo_native_hdv_priority_relations(
        None,
        states=states,
        detection_distance_m=100.0,
        movement_map=_static_priority_movement_map(),
    )

    assert pairs == frozenset({("hdv", "icv")})
    assert relations.hdv_yield_pairs == pairs
    assert relations.static_fallback_hdv_yield_pairs == pairs
    assert not relations.exact_hdv_yield_pairs
    assert not relations.foe_pairs


def test_v39_static_network_priority_also_marks_far_range_icv_yield() -> None:
    states = {
        "icv": SimpleNamespace(
            vehicle_type="ICV",
            movement_id="N_S",
            inside_target_junction=False,
        ),
        "hdv": SimpleNamespace(
            vehicle_type="HDV",
            movement_id="W_S",
            inside_target_junction=False,
        ),
    }

    relations = _sumo_native_hdv_priority_relations(
        None,
        states=states,
        detection_distance_m=100.0,
        movement_map=_static_priority_movement_map(),
    )

    assert relations.icv_yield_pairs == frozenset({("hdv", "icv")})
    assert relations.static_fallback_icv_yield_pairs == frozenset({("hdv", "icv")})
    assert not relations.hdv_yield_pairs
    assert not relations.foe_pairs


def test_v39_exact_dynamic_priority_overrides_static_network_fallback() -> None:
    class _VehicleAPI:
        def getJunctionFoes(self, vehicle_id: str, distance: float):
            assert distance == 100.0
            if vehicle_id == "icv":
                return (("hdv", 0, 0, 0, 0, "", "", True, False),)
            return ()

    states = {
        "icv": SimpleNamespace(
            vehicle_type="ICV",
            movement_id="W_S",
            inside_target_junction=False,
        ),
        "hdv": SimpleNamespace(
            vehicle_type="HDV",
            movement_id="N_S",
            inside_target_junction=False,
        ),
    }

    relations = _sumo_native_hdv_priority_relations(
        SimpleNamespace(vehicle=_VehicleAPI()),
        states=states,
        detection_distance_m=100.0,
        movement_map=_static_priority_movement_map(),
    )

    assert not relations.hdv_yield_pairs
    assert not relations.static_fallback_hdv_yield_pairs
    assert relations.icv_yield_pairs == frozenset({("hdv", "icv")})


def test_v39_inside_hdv_keeps_future_conflict_point_as_hard_occupancy() -> None:
    result = _inside_hdv_priority_nonblocking_icv_ids(
        hdv_id="hdv",
        native_hdv_yield_pairs={
            ("hdv", "clear_ahead"),
            ("hdv", "occupying_now"),
            ("hdv", "unknown_geometry"),
            ("other_hdv", "unrelated"),
        },
        pair_conflict_occupancies={
            "clear_ahead": (SimpleNamespace(entry_time=2.0),),
            "occupying_now": (SimpleNamespace(entry_time=0.0),),
            "unknown_geometry": None,
            "unrelated": (),
        },
        control_interval_seconds=0.2,
    )

    assert result == frozenset()


def test_v39_inside_hdv_yield_never_erases_future_downstream_merge() -> None:
    pair = ("hdv", "icv")

    safely_yielding = _inside_hdv_priority_nonblocking_icv_ids(
        hdv_id="hdv",
        native_hdv_yield_pairs={pair},
        exact_hdv_yield_pairs={pair},
        pair_conflict_occupancies={
            "icv": (SimpleNamespace(entry_time=0.41),),
        },
        control_interval_seconds=0.2,
    )
    occupying_next_tick = _inside_hdv_priority_nonblocking_icv_ids(
        hdv_id="hdv",
        native_hdv_yield_pairs={pair},
        exact_hdv_yield_pairs={pair},
        pair_conflict_occupancies={
            "icv": (SimpleNamespace(entry_time=0.2),),
        },
        control_interval_seconds=0.2,
    )

    static_only_yield = _inside_hdv_priority_nonblocking_icv_ids(
        hdv_id="hdv",
        native_hdv_yield_pairs={pair},
        pair_conflict_occupancies={
            "icv": (SimpleNamespace(entry_time=2.0),),
        },
        control_interval_seconds=0.2,
    )
    downstream_merge = _inside_hdv_priority_nonblocking_icv_ids(
        hdv_id="hdv",
        native_hdv_yield_pairs={pair},
        exact_hdv_yield_pairs={pair},
        pair_conflict_occupancies={
            "icv": (SimpleNamespace(entry_time=2.0),),
        },
        pair_has_downstream_merge={"icv": True},
        control_interval_seconds=0.2,
    )

    assert safely_yielding == frozenset({"icv"})
    assert occupying_next_tick == frozenset()
    assert static_only_yield == frozenset()
    assert downstream_merge == frozenset()


def test_v39_inside_hdv_accepts_resolved_nonconflicting_lane_pair() -> None:
    result = _inside_hdv_priority_nonblocking_icv_ids(
        hdv_id="hdv",
        native_hdv_yield_pairs={("hdv", "icv")},
        pair_conflict_occupancies={"icv": ()},
        control_interval_seconds=0.2,
    )

    assert result == frozenset({"icv"})


def test_v39_priority_override_requires_open_atomic_slot_and_legal_hdv_order() -> None:
    passage = PreparedResidualPassage(
        vehicle_id="icv",
        movement_id="E_S",
        lane_id="east",
        entry_time=8.0,
        exit_time=14.5,
        target_entry_speed_mps=8.0,
        efss_earliest_entry_time=8.0,
        physical_earliest_entry_time=7.5,
        requested_delay_seconds=0.0,
        decoder_shift_seconds=0.0,
        service_priority=0.8,
    )
    empty = _NativeHDVPriorityRelations(observed_icv_ids=frozenset({"icv"}))
    hdv_yields = _NativeHDVPriorityRelations(
        observed_icv_ids=frozenset({"icv"}),
        foe_pairs=frozenset({("hdv", "icv")}),
        hdv_yield_pairs=frozenset({("hdv", "icv")}),
    )
    icv_yields = _NativeHDVPriorityRelations(
        observed_icv_ids=frozenset({"icv"}),
        foe_pairs=frozenset({("hdv", "icv")}),
        icv_yield_pairs=frozenset({("hdv", "icv")}),
    )

    def allowed(
        native_priority: _NativeHDVPriorityRelations,
        *,
        simulation_time: float = 7.8,
        locked: frozenset[str] = frozenset({"icv"}),
        hard_conflict: bool = False,
    ) -> bool:
        return _reserved_slot_priority_override_allowed(
            vehicle_id="icv",
            passage=passage,
            simulation_time=simulation_time,
            control_interval=0.2,
            transaction_locked_vehicle_ids=locked,
            native_priority=native_priority,
            hard_window_conflict=hard_conflict,
        )

    assert allowed(empty)
    assert allowed(hdv_yields)
    assert not allowed(icv_yields)
    sumo_verified_open_gap = replace(
        icv_yields,
        observed_icv_link_ids=frozenset({"icv"}),
        explicitly_open_icv_ids=frozenset({"icv"}),
        explicitly_clear_icv_ids=frozenset({"icv"}),
    )
    assert not allowed(sumo_verified_open_gap)
    assert _reserved_slot_priority_override_allowed(
        vehicle_id="icv",
        passage=passage,
        simulation_time=7.8,
        control_interval=0.2,
        transaction_locked_vehicle_ids=frozenset({"icv"}),
        native_priority=sumo_verified_open_gap,
        hard_window_conflict=False,
        atomically_resolved_hdv_ids=frozenset({"hdv"}),
        explicit_open_transaction_hdv_ids=frozenset({"hdv"}),
    )
    assert _reserved_slot_priority_override_allowed(
        vehicle_id="icv",
        passage=passage,
        simulation_time=7.8,
        control_interval=0.2,
        transaction_locked_vehicle_ids=frozenset({"icv"}),
        native_priority=sumo_verified_open_gap,
        hard_window_conflict=True,
        hard_window_conflicting_vehicle_ids=frozenset({"hdv"}),
        atomically_resolved_hdv_ids=frozenset({"hdv"}),
        explicit_open_transaction_hdv_ids=frozenset({"hdv"}),
    )
    assert not _reserved_slot_priority_override_allowed(
        vehicle_id="icv",
        passage=passage,
        simulation_time=7.8,
        control_interval=0.2,
        transaction_locked_vehicle_ids=frozenset({"icv"}),
        native_priority=sumo_verified_open_gap,
        hard_window_conflict=True,
        hard_window_conflicting_vehicle_ids=frozenset({"unverified_hdv"}),
        atomically_resolved_hdv_ids=frozenset({"hdv", "unverified_hdv"}),
        explicit_open_transaction_hdv_ids=frozenset({"hdv"}),
    )
    assert not _reserved_slot_priority_override_allowed(
        vehicle_id="icv",
        passage=passage,
        simulation_time=7.6,
        control_interval=0.2,
        transaction_locked_vehicle_ids=frozenset({"icv"}),
        native_priority=sumo_verified_open_gap,
        hard_window_conflict=False,
        atomically_resolved_hdv_ids=frozenset({"hdv"}),
        explicit_open_transaction_hdv_ids=frozenset({"hdv"}),
    )
    assert _reserved_slot_priority_override_allowed(
        vehicle_id="icv",
        passage=passage,
        simulation_time=7.8,
        control_interval=0.2,
        transaction_locked_vehicle_ids=frozenset({"icv"}),
        native_priority=icv_yields,
        hard_window_conflict=False,
        atomically_resolved_hdv_ids=frozenset({"hdv"}),
    )
    partially_verified_open_gap = replace(
        sumo_verified_open_gap,
        foe_pairs=frozenset({("hdv", "icv"), ("rolling_hdv", "icv")}),
        icv_yield_pairs=frozenset(
            {("hdv", "icv"), ("rolling_hdv", "icv")}
        ),
    )
    assert _reserved_slot_priority_override_allowed(
        vehicle_id="icv",
        passage=passage,
        simulation_time=7.8,
        control_interval=0.2,
        transaction_locked_vehicle_ids=frozenset({"icv"}),
        native_priority=partially_verified_open_gap,
        hard_window_conflict=False,
        atomically_resolved_hdv_ids=frozenset({"hdv", "rolling_hdv"}),
        explicit_open_transaction_hdv_ids=frozenset({"hdv"}),
    )
    rejection_audit: list[str] = []
    assert not _reserved_slot_priority_override_allowed(
        vehicle_id="icv",
        passage=passage,
        simulation_time=7.8,
        control_interval=0.2,
        transaction_locked_vehicle_ids=frozenset({"icv"}),
        native_priority=partially_verified_open_gap,
        hard_window_conflict=False,
        atomically_resolved_hdv_ids=frozenset({"hdv", "rolling_hdv"}),
        explicit_open_transaction_hdv_ids=frozenset({"hdv"}),
        imminent_native_precedence_hdv_ids=frozenset({"rolling_hdv"}),
        rejection_audit=rejection_audit,
    )
    assert rejection_audit == ["imminent_unverified_native_precedence"]
    assert not allowed(empty, simulation_time=7.6)
    assert not allowed(empty, locked=frozenset())
    assert not allowed(_NativeHDVPriorityRelations())
    assert not allowed(empty, hard_conflict=True)

    conflict_profile = replace(
        passage,
        conflict_profile_speed_cap_mps=6.0,
        conflict_profile_control_distance_m=20.0,
        conflict_profile_predecessor_ids=("hdv",),
        conflict_profile_minimum_pet_seconds=2.7,
        conflict_profile_planning_minimum_pet_seconds=3.0,
    )
    assert _reserved_slot_priority_override_allowed(
        vehicle_id="icv",
        passage=conflict_profile,
        simulation_time=7.6,
        control_interval=0.2,
        transaction_locked_vehicle_ids=frozenset({"icv"}),
        native_priority=icv_yields,
        hard_window_conflict=True,
        hard_window_conflicting_vehicle_ids=frozenset({"hdv"}),
        atomically_resolved_hdv_ids=frozenset({"hdv"}),
        distance_to_stop_line_m=3.0,
        current_speed_mps=5.0,
        maximum_acceleration_mps2=2.6,
    )
    assert not _reserved_slot_priority_override_allowed(
        vehicle_id="icv",
        passage=conflict_profile,
        simulation_time=7.6,
        control_interval=0.2,
        transaction_locked_vehicle_ids=frozenset({"icv"}),
        native_priority=icv_yields,
        hard_window_conflict=True,
        hard_window_conflicting_vehicle_ids=frozenset({"other_hdv"}),
        atomically_resolved_hdv_ids=frozenset({"hdv", "other_hdv"}),
        distance_to_stop_line_m=3.0,
        current_speed_mps=5.0,
        maximum_acceleration_mps2=2.6,
    )

    # The continuous reservation lies 51 ms after the next executable SUMO
    # tick.  Retaining the already validated priority mode avoids a one-tick
    # right-of-way brake at the internal-lane boundary.
    discrete_entry = replace(passage, entry_time=302.2514458363435)
    assert _reserved_slot_priority_override_allowed(
        vehicle_id="icv",
        passage=discrete_entry,
        simulation_time=302.0,
        control_interval=0.2,
        transaction_locked_vehicle_ids=frozenset({"icv"}),
        native_priority=empty,
        hard_window_conflict=False,
        distance_to_stop_line_m=2.285796652317993,
        current_speed_mps=12.704012807064528,
        maximum_acceleration_mps2=2.6,
    )
    assert not _reserved_slot_priority_override_allowed(
        vehicle_id="icv",
        passage=replace(discrete_entry, entry_time=302.31),
        simulation_time=302.0,
        control_interval=0.2,
        transaction_locked_vehicle_ids=frozenset({"icv"}),
        native_priority=empty,
        hard_window_conflict=False,
        distance_to_stop_line_m=2.285796652317993,
        current_speed_mps=12.704012807064528,
        maximum_acceleration_mps2=2.6,
    )

    assert _reserved_slot_priority_override_allowed(
        vehicle_id="icv",
        passage=passage,
        simulation_time=7.6,
        control_interval=0.2,
        transaction_locked_vehicle_ids=frozenset({"icv"}),
        native_priority=empty,
        hard_window_conflict=False,
        distance_to_stop_line_m=3.0,
        current_speed_mps=5.0,
        maximum_acceleration_mps2=2.6,
    )
    assert not _reserved_slot_priority_override_allowed(
        vehicle_id="icv",
        passage=passage,
        simulation_time=7.6,
        control_interval=0.2,
        transaction_locked_vehicle_ids=frozenset({"icv"}),
        native_priority=empty,
        hard_window_conflict=False,
        distance_to_stop_line_m=0.5,
        current_speed_mps=5.0,
        maximum_acceleration_mps2=2.6,
    )


def test_v39_atomic_st_window_resolves_only_lane_safe_native_hdv() -> None:
    manager = _manager()
    passage = PreparedResidualPassage(
        vehicle_id="icv",
        movement_id="E_S",
        lane_id="east",
        entry_time=10.0,
        exit_time=16.5,
        target_entry_speed_mps=8.0,
        efss_earliest_entry_time=10.0,
        physical_earliest_entry_time=9.5,
        requested_delay_seconds=0.0,
        decoder_shift_seconds=0.0,
        service_priority=0.8,
    )
    safe_hdv = ReservationWindow(
        vehicle_id="hdv",
        movement_id="S_S",
        lane_id="south",
        entry_time=0.0,
        exit_time=5.0,
        natural_entry_time=0.0,
        predicted_entry_speed_mps=7.0,
        geometry_lane_id="south",
        source="sumo_native_hdv_approach_prediction",
    )
    states = {
        "icv": SimpleNamespace(vehicle_type="ICV"),
        "hdv": SimpleNamespace(vehicle_type="HDV"),
    }

    assert _atomically_resolved_hdv_st_window_ids(
        passage,
        (safe_hdv,),
        state_by_vehicle=states,
        reservation_manager=manager,
    ) == frozenset({"hdv"})

    overlapping_hdv = replace(safe_hdv, entry_time=7.0, exit_time=13.0)
    assert not _atomically_resolved_hdv_st_window_ids(
        passage,
        (overlapping_hdv,),
        state_by_vehicle=states,
        reservation_manager=manager,
    )

    unresolved_geometry = replace(safe_hdv, geometry_lane_id="")
    assert not _atomically_resolved_hdv_st_window_ids(
        passage,
        (unresolved_geometry,),
        state_by_vehicle=states,
        reservation_manager=manager,
    )


def test_v39_internal_occupancy_end_is_anchored_until_actual_overrun() -> None:
    first = _stable_internal_occupancy_interval(
        first_inside_time=3.0,
        simulation_time=5.0,
        traversal_seconds=6.5,
        control_interval=0.2,
    )
    later = _stable_internal_occupancy_interval(
        first_inside_time=3.0,
        simulation_time=7.0,
        traversal_seconds=6.5,
        control_interval=0.2,
    )
    overrun = _stable_internal_occupancy_interval(
        first_inside_time=3.0,
        simulation_time=9.4,
        traversal_seconds=6.5,
        control_interval=0.2,
    )

    assert first == (3.0, 9.5)
    assert later == (3.0, 9.5)
    assert overrun == (3.0, 9.6)


def test_v39_internal_hdv_uses_lane_resolved_conflict_point_window() -> None:
    conflict_matrix = {
        "matrix": {
            "N_L": {
                "W_L": {
                    "conflict": True,
                    "geometry_evidence": {
                        "crossing_points": [
                            {
                                "distance_from_stop_line_a_m": 11.867,
                                "distance_from_stop_line_b_m": 33.019,
                                "incoming_lanes_a": ["north_left"],
                                "incoming_lanes_b": ["west_left"],
                            }
                        ]
                    },
                }
            },
            "W_L": {"N_L": {"conflict": True}},
        }
    }
    manager = SpatiotemporalReservationManager(
        conflict_matrix,
        ReservationConfig(
            minimum_pet=2.7,
            traversal_seconds=6.5,
            conflict_occupancy_seconds=1.5,
            conflict_point_path_distance_m=52.5,
        ),
    )
    internal_hdv = ReservationWindow(
        vehicle_id="hdv",
        movement_id="W_L",
        lane_id=":junction_west_left",
        geometry_lane_id="west_left",
        entry_time=10.2,
        exit_time=16.7,
        natural_entry_time=10.2,
        source="sumo_native_hdv_internal_geometry",
        blocks_until_vehicle_clears=True,
        predicted_entry_speed_mps=9.0,
    )
    candidate = ReservationWindow(
        vehicle_id="icv",
        movement_id="N_L",
        lane_id="north_left",
        entry_time=14.546,
        exit_time=21.046,
        natural_entry_time=14.546,
        predicted_entry_speed_mps=13.889,
    )

    (((_, _), hdv_interval),) = manager.pair_conflict_intervals(candidate, internal_hdv)

    assert hdv_interval[0] > internal_hdv.entry_time
    assert hdv_interval[1] < internal_hdv.exit_time


def test_v39_recovers_incoming_geometry_lane_for_internal_vehicle() -> None:
    movement_map = {
        "movements": [
            {
                "movement": "W_L",
                "connection_lanes": [
                    {
                        "from_lane": "west_left",
                        "internal_lanes": [":turn_0", ":turn_1"],
                    }
                ],
            }
        ]
    }

    assert (
        _internal_geometry_lane_id(
            movement_map,
            movement_id="W_L",
            internal_lane_id=":turn_0",
        )
        == "west_left"
    )


def test_v39_internal_icv_uses_measured_lane_geometry() -> None:
    movement_map = {
        "movements": [
            {
                "movement": "S_S",
                "connection_lanes": [
                    {
                        "from_lane": "south_through",
                        "internal_lanes": [":junction_south"],
                    }
                ],
            }
        ]
    }
    state = VehicleState(
        simulation_time=12.0,
        vehicle_id="icv_inside",
        vehicle_type="ICV",
        movement_id="S_S",
        approach="S",
        turn="S",
        edge_id=":junction_0",
        lane_id=":junction_south",
        lane_position=4.0,
        x=0.0,
        y=0.0,
        speed=5.0,
        acceleration=0.0,
        waiting_time=0.0,
        time_loss=0.0,
        inside_target_junction=True,
    )

    window = _observed_internal_occupancy_window(
        state,
        movement_map=movement_map,
        first_inside_time=11.0,
        entry_speed_mps=5.5,
        simulation_time=12.0,
        traversal_seconds=6.5,
        control_interval=0.2,
    )

    assert window.source == "icv_internal_geometry"
    assert window.geometry_lane_id == "south_through"
    assert window.entry_time == 11.0
    assert window.exit_time == 17.5
    assert window.blocks_until_vehicle_clears


def test_v39_stopped_internal_icv_falls_back_to_full_occupancy() -> None:
    state = VehicleState(
        simulation_time=12.0,
        vehicle_id="icv_stopped_inside",
        vehicle_type="ICV",
        movement_id="S_S",
        approach="S",
        turn="S",
        edge_id=":junction_0",
        lane_id=":junction_south",
        lane_position=4.0,
        x=0.0,
        y=0.0,
        speed=0.0,
        acceleration=0.0,
        waiting_time=0.0,
        time_loss=0.0,
        inside_target_junction=True,
    )

    window = _observed_internal_occupancy_window(
        state,
        movement_map={"movements": ()},
        first_inside_time=11.0,
        entry_speed_mps=5.5,
        simulation_time=12.0,
        traversal_seconds=6.5,
        control_interval=0.2,
    )

    assert window.source == "icv_inside_intersection"
    assert window.geometry_lane_id == ""
    assert window.blocks_until_vehicle_clears


def test_v101_internal_occupancy_preserves_committed_conflict_profile() -> None:
    state = VehicleState(
        simulation_time=12.0,
        vehicle_id="icv_profile",
        vehicle_type="ICV",
        movement_id="E_S",
        approach="E",
        turn="S",
        edge_id=":junction_0",
        lane_id=":junction_east",
        lane_position=4.0,
        x=0.0,
        y=0.0,
        speed=7.99,
        acceleration=0.0,
        waiting_time=0.0,
        time_loss=0.0,
        inside_target_junction=True,
    )
    passage = PreparedResidualPassage(
        vehicle_id=state.vehicle_id,
        movement_id=state.movement_id,
        lane_id="east_2",
        entry_time=11.0,
        exit_time=17.5,
        target_entry_speed_mps=7.99,
        efss_earliest_entry_time=11.0,
        physical_earliest_entry_time=10.0,
        requested_delay_seconds=0.0,
        decoder_shift_seconds=0.0,
        service_priority=0.8,
        conflict_profile_speed_cap_mps=7.99,
        conflict_profile_control_distance_m=52.21,
        conflict_profile_predecessor_ids=("crossing_icv",),
        conflict_profile_minimum_pet_seconds=1.5,
    )
    window = _observed_internal_occupancy_window(
        state,
        movement_map={
            "movements": [
                {
                    "movement": "E_S",
                    "connection_lanes": [
                        {
                            "from_lane": "east_2",
                            "internal_lanes": [":junction_east"],
                        }
                    ],
                }
            ]
        },
        first_inside_time=11.0,
        entry_speed_mps=7.99,
        simulation_time=12.0,
        traversal_seconds=6.5,
        control_interval=0.2,
        committed_passage=passage,
    )

    assert window.source == "icv_internal_geometry"
    assert window.conflict_profile_speed_cap_mps == pytest.approx(7.99)
    assert window.conflict_profile_control_distance_m == pytest.approx(52.21)
    assert window.conflict_profile_predecessor_ids == ("crossing_icv",)
    assert window.conflict_profile_minimum_pet_seconds == pytest.approx(1.5)


def test_v107_slow_committed_profile_keeps_geometry_only_while_tracking() -> None:
    state = VehicleState(
        simulation_time=12.0,
        vehicle_id="slow_profile_icv",
        vehicle_type="ICV",
        movement_id="N_S",
        approach="N",
        turn="S",
        edge_id=":junction_0",
        lane_id=":junction_north",
        lane_position=1.0,
        x=0.0,
        y=0.0,
        speed=3.12,
        acceleration=2.6,
        waiting_time=0.0,
        time_loss=0.0,
        inside_target_junction=True,
    )
    passage = PreparedResidualPassage(
        vehicle_id=state.vehicle_id,
        movement_id=state.movement_id,
        lane_id="north_through",
        entry_time=11.0,
        exit_time=17.5,
        target_entry_speed_mps=0.52,
        efss_earliest_entry_time=11.0,
        physical_earliest_entry_time=10.0,
        requested_delay_seconds=0.0,
        decoder_shift_seconds=0.0,
        service_priority=0.8,
        conflict_profile_speed_cap_mps=13.89,
        conflict_profile_control_distance_m=21.126,
        conflict_profile_predecessor_ids=("earlier_icv",),
        conflict_profile_minimum_pet_seconds=1.5,
    )
    movement_map = {
        "movements": [
            {
                "movement": "N_S",
                "connection_lanes": [
                    {
                        "from_lane": "north_through",
                        "internal_lanes": [":junction_north"],
                    }
                ],
            }
        ]
    }

    tracked = _observed_internal_occupancy_window(
        state,
        movement_map=movement_map,
        first_inside_time=11.0,
        entry_speed_mps=0.52,
        simulation_time=12.0,
        traversal_seconds=6.5,
        control_interval=0.2,
        maximum_acceleration_mps2=2.6,
        committed_passage=passage,
    )
    stalled = _observed_internal_occupancy_window(
        replace(state, speed=0.0, acceleration=0.0),
        movement_map=movement_map,
        first_inside_time=11.0,
        entry_speed_mps=0.52,
        simulation_time=12.0,
        traversal_seconds=6.5,
        control_interval=0.2,
        maximum_acceleration_mps2=2.6,
        committed_passage=passage,
    )

    assert tracked.source == "icv_internal_geometry"
    assert tracked.geometry_lane_id == "north_through"
    assert tracked.conflict_profile_speed_cap_mps == pytest.approx(13.89)
    assert stalled.source == "icv_inside_intersection"


def test_v39_slow_internal_vehicle_keeps_exact_connection_lane() -> None:
    state = VehicleState(
        simulation_time=12.0,
        vehicle_id="hdv_slow_inside",
        vehicle_type="HDV",
        movement_id="S_S",
        approach="S",
        turn="S",
        edge_id=":junction_0",
        lane_id=":junction_south",
        lane_position=4.0,
        x=0.0,
        y=0.0,
        speed=0.2,
        acceleration=0.0,
        waiting_time=0.0,
        time_loss=0.0,
        inside_target_junction=True,
    )
    movement_map = {
        "movements": [
            {
                "movement": "S_S",
                "connection_lanes": [
                    {
                        "from_lane": "south_through",
                        "internal_lanes": [":junction_south"],
                    }
                ],
            }
        ]
    }

    window = _observed_internal_occupancy_window(
        state,
        movement_map=movement_map,
        first_inside_time=11.0,
        entry_speed_mps=0.2,
        simulation_time=12.0,
        traversal_seconds=6.5,
        control_interval=0.2,
    )

    assert window.source == "sumo_native_hdv"
    assert window.geometry_lane_id == "south_through"
    assert window.blocks_until_vehicle_clears


def test_v39_internal_union_unblocks_only_pair_with_cleared_point() -> None:
    controller = object.__new__(V39ModelDrivenController)
    controller.reservation_manager = SimpleNamespace(
        movements_conflict=lambda _first, _second: True
    )
    controller.state_by_vehicle = {
        "inside_hdv": SimpleNamespace(
            vehicle_id="inside_hdv",
            movement_id="S_S",
            inside_target_junction=True,
        ),
        "clear_icv": SimpleNamespace(vehicle_id="clear_icv"),
        "blocked_icv": SimpleNamespace(vehicle_id="blocked_icv"),
    }
    controller.v39_cleared_internal_pair_nonblocking_step_count = 0
    controller.v39_cleared_internal_pair_nonblocking_pairs = set()
    controller._inside_vehicle_has_cleared_pair_conflict = (
        lambda *, ego, other, libsumo: (
            ego.vehicle_id == "clear_icv"
            and other.vehicle_id == "inside_hdv"
            and libsumo == "sumo"
        )
    )
    occupancy = ReservationWindow(
        vehicle_id="inside_hdv",
        movement_id="S_S",
        entry_time=5.0,
        exit_time=8.0,
        natural_entry_time=5.0,
        source="sumo_native_hdv",
        occupancy_is_conflict_interval=True,
    )

    annotated = controller._annotate_cleared_internal_pairs(
        (occupancy,),
        requests=(
            _request("clear_icv", "E_S", "east"),
            _request("blocked_icv", "E_S", "east_1"),
        ),
        libsumo="sumo",
    )

    assert annotated[0].nonblocking_vehicle_ids == frozenset({"clear_icv"})
    assert controller.v39_cleared_internal_pair_nonblocking_step_count == 1
    assert controller.v39_cleared_internal_pair_nonblocking_pairs == {
        ("inside_hdv", "clear_icv")
    }


def test_v39_transaction_lock_revalidates_hard_pet_and_nonblocking_pairs() -> None:
    manager = _manager()
    passage = PreparedResidualPassage(
        vehicle_id="icv",
        movement_id="E_S",
        lane_id="east",
        entry_time=10.0,
        exit_time=16.5,
        target_entry_speed_mps=8.0,
        efss_earliest_entry_time=10.0,
        physical_earliest_entry_time=9.0,
        requested_delay_seconds=0.0,
        decoder_shift_seconds=0.0,
        service_priority=0.8,
    )
    unsafe = ReservationWindow(
        vehicle_id="hdv",
        movement_id="S_S",
        lane_id="south",
        entry_time=1.5,
        exit_time=8.0,
        natural_entry_time=1.5,
        source="sumo_native_hdv",
    )
    yielding = ReservationWindow(
        **{
            **unsafe.__dict__,
            "nonblocking_vehicle_ids": frozenset({"icv"}),
        }
    )

    assert _passage_has_hard_window_conflict(
        passage, (unsafe,), reservation_manager=manager
    )
    assert not _passage_has_hard_window_conflict(
        passage, (yielding,), reservation_manager=manager
    )


def test_v39_same_lane_hdv_leader_does_not_block_following_icv_slot() -> None:
    hdv = SimpleNamespace(
        vehicle_id="hdv_leader",
        vehicle_type="HDV",
        movement_id="N_L",
        lane_id="north_0",
        distance_to_stop_line=11.0,
        inside_target_junction=False,
    )
    follower = SimpleNamespace(
        vehicle_id="icv_follower",
        vehicle_type="ICV",
        movement_id="N_L",
        lane_id="north_0",
        distance_to_stop_line=31.0,
        inside_target_junction=False,
    )
    adjacent = SimpleNamespace(
        vehicle_id="icv_adjacent",
        vehicle_type="ICV",
        movement_id="N_L",
        lane_id="north_1",
        distance_to_stop_line=31.0,
        inside_target_junction=False,
    )

    assert _same_lane_following_icv_ids(
        {state.vehicle_id: state for state in (hdv, follower, adjacent)}, hdv
    ) == frozenset({"icv_follower"})


def test_v141_same_stream_hdv_leader_defers_only_reversible_open_link() -> None:
    state = SimpleNamespace(
        vehicle_type="ICV",
        movement_id="S_S",
        inside_target_junction=False,
        distance_to_stop_line=19.0,
        speed=7.6,
    )
    leader = SimpleNamespace(
        vehicle_type="HDV",
        movement_id="S_S",
        inside_target_junction=False,
    )
    passage = SimpleNamespace(
        entry_time=586.8,
        conflict_profile_predecessor_ids=(),
        conflict_profile_successor_ids=(),
    )
    common = {
        "leader_gap_m": 11.7,
        "ego_geometry_lane_id": "-54_1",
        "leader_geometry_lane_id": "-54_1",
        "simulation_time": 578.6,
        "control_interval_seconds": 0.2,
        "comfortable_deceleration_mps2": 2.8,
        "stop_line_buffer_m": 0.5,
        "maximum_leader_gap_m": 15.0,
        "exact_link_observed": True,
        "exact_link_open": True,
    }

    assert _v39_same_stream_leader_native_follow_required(
        state,
        leader,
        passage,
        **common,
    )
    assert not _v39_same_stream_leader_native_follow_required(
        state,
        leader,
        passage,
        **{**common, "leader_geometry_lane_id": "-54_2"},
    )
    assert not _v39_same_stream_leader_native_follow_required(
        state,
        leader,
        passage,
        **{**common, "exact_link_open": False},
    )
    assert not _v39_same_stream_leader_native_follow_required(
        state,
        SimpleNamespace(**{**leader.__dict__, "vehicle_type": "ICV"}),
        passage,
        **common,
    )


def test_v39_unreliable_internal_queue_defers_only_exact_stream_follower() -> None:
    follower = _request("icv_follower", "W_L", "-23_3")
    adjacent = _request("icv_adjacent", "W_L", "-23_2")
    crossing = _request("icv_crossing", "N_S", "-30_1")
    stopped_internal = ReservationWindow(
        vehicle_id="hdv_queue_head",
        movement_id="W_L",
        lane_id=":82_11_0",
        geometry_lane_id="-23_3",
        entry_time=10.0,
        exit_time=10.2,
        natural_entry_time=10.0,
        source="sumo_native_hdv",
        blocks_until_vehicle_clears=True,
    )

    assert _v39_queue_blocked_request_ids(
        (follower, adjacent, crossing),
        (stopped_internal,),
    ) == frozenset({"icv_follower"})
    assert not _v39_queue_blocked_request_ids(
        (follower,),
        (
            replace(
                stopped_internal,
                source="sumo_native_hdv_internal_geometry",
            ),
        ),
    )


def test_v39_upstream_lane_resolves_to_single_connection_conflict_lane() -> None:
    movement_map = {
        "movements": [
            {
                "movement": "W_L",
                "connection_lanes": [{"from_lane": "-23_3"}],
                "incoming_lanes": ["-23_0", "-23_1", "-23_2", "-23_3"],
            },
            {
                "movement": "W_S",
                "connection_lanes": [
                    {"from_lane": "-23_1"},
                    {"from_lane": "-23_2"},
                ],
                "incoming_lanes": ["-23_0", "-23_1", "-23_2", "-23_3"],
            },
        ]
    }
    assert (
        _approach_geometry_lane_id(movement_map, movement_id="W_L", lane_id="16_1")
        == "-23_3"
    )
    assert (
        _approach_geometry_lane_id(movement_map, movement_id="W_S", lane_id="-23_2")
        == "-23_2"
    )
    assert (
        _approach_geometry_lane_id(movement_map, movement_id="W_S", lane_id="16_1")
        == ""
    )


def test_v101_multilane_request_stays_ambiguous_until_concrete_entry_lane() -> None:
    movement_map = {
        "movements": [
            {
                "movement": "W_S",
                "connection_lanes": [
                    {"from_lane": "-23_1"},
                    {"from_lane": "-23_2"},
                ],
            }
        ]
    }
    guessed = _request("icv", "W_S", "-23_1")

    unresolved = _conservative_multilane_request(
        guessed,
        SimpleNamespace(lane_id="16_0"),
        movement_map,
        enabled=True,
    )
    resolved = _conservative_multilane_request(
        unresolved,
        SimpleNamespace(lane_id="-23_2"),
        movement_map,
        enabled=True,
    )
    resolved_upstream = _conservative_multilane_request(
        guessed,
        SimpleNamespace(lane_id="16_0"),
        movement_map,
        enabled=True,
        libsumo=SimpleNamespace(
            vehicle=SimpleNamespace(
                getNextLinks=lambda _vehicle_id: [("-23_2",)],
                getLaneID=lambda _vehicle_id: "16_0",
                getBestLanes=lambda _vehicle_id: (),
            )
        ),
    )

    assert unresolved.lane_id == "16_0"
    assert resolved.lane_id == "-23_2"
    assert resolved_upstream.lane_id == "-23_2"


def test_v52_sumo_resolves_real_multi_connection_upstream_lane() -> None:
    movement_map = {
        "movements": [
            {
                "movement": "N_S",
                "connection_lanes": [
                    {"from_lane": "-30_1"},
                    {"from_lane": "-30_2"},
                ],
                "incoming_lanes": ["-30_0", "-30_1", "-30_2", "-30_3"],
            }
        ]
    }
    vehicle = SimpleNamespace(
        getLaneID=lambda _vehicle_id: "-19_1",
        getNextLinks=lambda _vehicle_id: (
            ("-30_1", True, True, False, ":30.19_2_1", "M", "s", 0.31),
            ("54_0", False, False, True, ":82_13_0", "m", "s", 52.31),
        ),
        getBestLanes=lambda _vehicle_id: (
            ("-19_0", 35.97, 0.0, 1, True, ("-19_0", "-30_0")),
            (
                "-19_1",
                42.8,
                0.0,
                0,
                True,
                ("-19_1", "-30_1", "54_0"),
            ),
        ),
    )

    assert (
        _sumo_approach_geometry_lane_id(
            SimpleNamespace(vehicle=vehicle),
            movement_map,
            vehicle_id="veh_00175_N_S",
            movement_id="N_S",
            lane_id="-19_1",
        )
        == "-30_1"
    )


def test_v52_sumo_upstream_lane_resolution_fails_closed_on_ambiguity() -> None:
    movement_map = {
        "movements": [
            {
                "movement": "N_S",
                "connection_lanes": [
                    {"from_lane": "-30_1"},
                    {"from_lane": "-30_2"},
                ],
                "incoming_lanes": ["-30_0", "-30_1", "-30_2", "-30_3"],
            }
        ]
    }
    vehicle = SimpleNamespace(
        getLaneID=lambda _vehicle_id: "-19_1",
        getNextLinks=lambda _vehicle_id: (("-30_1",), ("-30_2",)),
        getBestLanes=lambda _vehicle_id: (
            (
                "-19_1",
                42.8,
                0.0,
                0,
                True,
                ("-19_1", "-30_1", "-30_2"),
            ),
        ),
    )

    assert not _sumo_approach_geometry_lane_id(
        SimpleNamespace(vehicle=vehicle),
        movement_map,
        vehicle_id="ambiguous",
        movement_id="N_S",
        lane_id="-19_1",
    )


def test_v59_fixed_hdv_occupancy_uses_sumo_resolved_upstream_lane() -> None:
    movement_map = {
        "movements": [
            {
                "movement": "W_S",
                "connection_lanes": [
                    {"from_lane": "-23_1"},
                    {"from_lane": "-23_2"},
                ],
                "incoming_lanes": ["-23_0", "-23_1", "-23_2"],
            }
        ]
    }
    vehicle = SimpleNamespace(
        getLaneID=lambda _vehicle_id: "16_0",
        getNextLinks=lambda _vehicle_id: (
            ("-23_2", True, True, False, ":23.16_1_0", "M", "s", 0.31),
            ("66_1", False, False, True, ":82_2_0", "m", "s", 52.31),
        ),
        getBestLanes=lambda _vehicle_id: (
            (
                "16_0",
                42.8,
                0.0,
                0,
                True,
                ("16_0", "-23_2", "66_1"),
            ),
        ),
    )
    controller = object.__new__(V39ModelDrivenController)
    controller.state_by_vehicle = {
        "hdv_upstream": VehicleState(
            simulation_time=2.0,
            vehicle_id="hdv_upstream",
            vehicle_type="HDV",
            movement_id="W_S",
            approach="W",
            turn="S",
            edge_id="16",
            lane_id="16_0",
            lane_position=10.0,
            x=-60.0,
            y=0.0,
            speed=10.0,
            acceleration=0.0,
            waiting_time=0.0,
            time_loss=0.0,
            inside_target_junction=False,
            distance_to_stop_line=50.0,
        )
    }
    controller._native_no_regret_vehicle_ids = set()
    controller._committed_passages = {}
    controller._inside_since_by_vehicle = {}
    controller._inside_entry_speed_by_vehicle = {}
    controller.joint_config = JointCoordinationConfig(
        planning_horizon_seconds=20.0,
        traversal_seconds=6.5,
    )
    controller.timing = SimpleNamespace(vehicle_decision_interval=0.2)
    controller.rule_config = {
        "request": {"control_zone_distance": 100.0},
        "integration": {"hdv_comfortable_deceleration": 4.2},
    }
    controller.movement_map = movement_map
    controller.reservation_manager = _manager()
    controller.v39_native_no_regret_occupancy_step_count = 0
    controller.v39_native_no_regret_occupancy_vehicle_ids = set()
    controller.v39_sumo_upstream_hdv_geometry_lane_resolution_count = 0
    controller.v39_sumo_upstream_hdv_geometry_lane_resolution_vehicle_ids = set()

    windows = controller._fixed_occupancies(
        2.0,
        libsumo=SimpleNamespace(vehicle=vehicle),
    )

    assert len(windows) == 1
    assert windows[0].vehicle_id == "hdv_upstream"
    assert windows[0].geometry_lane_id == "-23_2"
    assert controller.v39_sumo_upstream_hdv_geometry_lane_resolution_count == 1
    assert controller.v39_sumo_upstream_hdv_geometry_lane_resolution_vehicle_ids == {
        "hdv_upstream"
    }


def test_v39_provisional_slot_rolls_back_for_newly_observed_hdv() -> None:
    manager = _manager()
    passage = PreparedResidualPassage(
        vehicle_id="icv",
        movement_id="E_S",
        lane_id="east",
        entry_time=10.0,
        exit_time=16.5,
        target_entry_speed_mps=8.0,
        efss_earliest_entry_time=10.0,
        physical_earliest_entry_time=9.0,
        requested_delay_seconds=0.0,
        decoder_shift_seconds=0.0,
        service_priority=0.8,
    )
    newly_observed_hdv = ReservationWindow(
        vehicle_id="hdv",
        movement_id="S_S",
        lane_id="south",
        entry_time=1.5,
        exit_time=8.0,
        natural_entry_time=1.5,
        source="sumo_native_hdv",
    )
    controller = object.__new__(V39ModelDrivenController)
    controller.reservation_manager = manager
    controller.joint_config = JointCoordinationConfig(comfortable_deceleration_mps2=2.8)
    controller.wait_controller = SimpleNamespace(stop_line_buffer=0.5)
    controller._transaction_lock_distance_m = 12.5
    controller._transaction_lock_horizon_seconds = 3.0
    controller.state_by_vehicle = {
        "icv": SimpleNamespace(
            vehicle_id="icv",
            speed=5.0,
            distance_to_stop_line=40.0,
            inside_target_junction=False,
        )
    }
    controller.request_manager = SimpleNamespace(
        get=lambda _vehicle_id: SimpleNamespace(downstream_available=True)
    )
    controller._passed_vehicle_ids = set()
    controller._accepted_passages = {"icv": passage}
    controller._provisional_passages = {"icv": passage}
    controller._provisional_observed_hdv_ids = {}
    controller._transaction_observed_hdv_ids = {}
    controller._required_replan_hdv_ids = {}
    controller._provisional_anchor_entry_times = {"icv": passage.entry_time}
    controller._externally_invalidated_anchor_vehicle_ids = set()
    controller._native_no_regret_on_rolling_hdv_rollback = False
    controller._native_no_regret_vehicle_ids = set()
    controller._rollback_service_priority_vehicle_ids = set()
    controller._replan_hold_until_by_vehicle = {}
    controller._stoppable_replan_hold_seconds = 0.6
    controller._transaction_locked_passages = {}
    controller._committed_passages = {}
    controller.v39_provisional_promotion_count = 0
    controller.v39_provisional_rollback_count = 0
    controller.v39_provisional_rollback_vehicle_ids = set()
    controller.v39_provisional_forced_commit_count = 0
    controller.v39_provisional_forced_commit_vehicle_ids = set()

    controller._revalidate_provisional_passages(
        2.0, fixed_windows=(newly_observed_hdv,)
    )

    assert not controller._accepted_passages
    assert not controller._provisional_passages
    assert controller.v39_provisional_rollback_count == 1
    assert controller._latest_provisional_rollback_count == 1
    assert controller.v39_provisional_rollback_vehicle_ids == {"icv"}
    assert controller._required_replan_hdv_ids == {"icv": frozenset({"hdv"})}
    assert controller._provisional_anchor_entry_times == {"icv": passage.entry_time}
    assert controller._externally_invalidated_anchor_vehicle_ids == {"icv"}
    assert controller._rollback_service_priority_vehicle_ids == {"icv"}
    assert controller.v39_rollback_service_priority_activation_count == 1
    assert controller.v39_rollback_service_priority_vehicle_ids == {"icv"}

    # The same far HDV was already part of the transaction snapshot. Its
    # rolling ETA may move without forcing the Actor to resample every tick.
    controller._accepted_passages = {"icv": passage}
    controller._provisional_passages = {"icv": passage}
    controller._provisional_observed_hdv_ids = {"icv": frozenset({"hdv"})}
    controller._required_replan_hdv_ids = {}
    controller._revalidate_provisional_passages(
        2.0, fixed_windows=(newly_observed_hdv,)
    )
    assert controller._accepted_passages == {"icv": passage}
    assert controller._latest_provisional_rollback_count == 0

    # Before hard promotion, the complete current HDV snapshot is checked once
    # more and an unsafe slot remains rollback-capable.
    controller.state_by_vehicle["icv"].distance_to_stop_line = 12.5
    controller._revalidate_provisional_passages(
        2.0, fixed_windows=(newly_observed_hdv,)
    )
    assert not controller._accepted_passages
    assert controller._latest_provisional_rollback_count == 1


def test_v39_provisional_rolling_hdv_rollback_uses_native_no_regret_handoff() -> None:
    manager = _manager()
    passage = PreparedResidualPassage(
        vehicle_id="icv",
        movement_id="E_S",
        lane_id="east",
        entry_time=10.0,
        exit_time=16.5,
        target_entry_speed_mps=8.0,
        efss_earliest_entry_time=10.0,
        physical_earliest_entry_time=9.0,
        requested_delay_seconds=0.0,
        decoder_shift_seconds=0.0,
        service_priority=0.8,
    )
    newly_observed_hdv = ReservationWindow(
        vehicle_id="hdv",
        movement_id="S_S",
        lane_id="south",
        entry_time=1.5,
        exit_time=8.0,
        natural_entry_time=1.5,
        source="sumo_native_hdv_approach_prediction",
    )
    controller = object.__new__(V39ModelDrivenController)
    controller.reservation_manager = manager
    controller.joint_config = JointCoordinationConfig(comfortable_deceleration_mps2=2.8)
    controller.wait_controller = SimpleNamespace(stop_line_buffer=0.5)
    controller._transaction_lock_distance_m = 12.5
    controller._transaction_lock_horizon_seconds = 3.0
    controller.state_by_vehicle = {
        "icv": SimpleNamespace(
            vehicle_id="icv",
            speed=5.0,
            distance_to_stop_line=40.0,
            inside_target_junction=False,
        )
    }
    controller.request_manager = SimpleNamespace(
        get=lambda _vehicle_id: SimpleNamespace(downstream_available=True)
    )
    controller._passed_vehicle_ids = set()
    controller._accepted_passages = {"icv": passage}
    controller._provisional_passages = {"icv": passage}
    controller._provisional_observed_hdv_ids = {}
    controller._transaction_observed_hdv_ids = {}
    controller._required_replan_hdv_ids = {}
    controller._native_no_regret_on_rolling_hdv_rollback = True
    controller._native_no_regret_vehicle_ids = set()
    controller._rollback_service_priority_vehicle_ids = set()
    controller._replan_safe_approach_vehicle_ids = set()
    controller._replan_hold_until_by_vehicle = {}
    controller._stoppable_replan_hold_seconds = 0.6
    controller._transaction_locked_passages = {}
    controller._committed_passages = {}
    controller._trajectory_profiles = {}
    controller.v39_provisional_promotion_count = 0
    controller.v39_provisional_rollback_count = 0
    controller.v39_provisional_rollback_vehicle_ids = set()
    controller.v39_provisional_forced_commit_count = 0
    controller.v39_provisional_forced_commit_vehicle_ids = set()
    controller.v39_native_no_regret_fallback_count = 0
    controller.v39_native_no_regret_fallback_vehicle_ids = set()

    controller._revalidate_provisional_passages(
        2.0, fixed_windows=(newly_observed_hdv,)
    )

    assert not controller._accepted_passages
    assert controller._native_no_regret_vehicle_ids == {"icv"}
    assert controller.v39_native_no_regret_fallback_count == 1
    assert controller.v39_native_no_regret_fallback_vehicle_ids == {"icv"}
    assert not controller._required_replan_hdv_ids
    assert not controller._replan_hold_until_by_vehicle
    assert not controller._rollback_service_priority_vehicle_ids


def test_v39_native_no_regret_icv_remains_a_hard_st_occupancy() -> None:
    controller = object.__new__(V39ModelDrivenController)
    controller.state_by_vehicle = {
        "native_icv": VehicleState(
            simulation_time=2.0,
            vehicle_id="native_icv",
            vehicle_type="ICV",
            movement_id="N_L",
            approach="N",
            turn="L",
            edge_id="north",
            lane_id="north_left",
            lane_position=10.0,
            x=0.0,
            y=20.0,
            speed=5.0,
            acceleration=0.0,
            waiting_time=0.0,
            time_loss=0.0,
            inside_target_junction=False,
            distance_to_stop_line=10.0,
        )
    }
    controller._native_no_regret_vehicle_ids = {"native_icv"}
    controller._committed_passages = {}
    controller._inside_since_by_vehicle = {}
    controller._inside_entry_speed_by_vehicle = {}
    controller.joint_config = JointCoordinationConfig(
        planning_horizon_seconds=20.0,
        traversal_seconds=6.5,
    )
    controller.timing = SimpleNamespace(vehicle_decision_interval=0.2)
    controller.rule_config = {
        "request": {"control_zone_distance": 100.0},
        "integration": {"hdv_comfortable_deceleration": 4.2},
    }
    controller.movement_map = {"movements": ()}
    controller.reservation_manager = _manager()
    controller.v39_native_no_regret_occupancy_step_count = 0
    controller.v39_native_no_regret_occupancy_vehicle_ids = set()

    windows = controller._fixed_occupancies(2.0)

    assert len(windows) == 1
    assert windows[0].vehicle_id == "native_icv"
    assert windows[0].source == "sumo_native_icv_no_regret_approach_prediction"
    assert _hard_st_scheduling_windows(windows) == windows
    assert controller.v39_native_no_regret_occupancy_step_count == 1
    assert controller.v39_native_no_regret_occupancy_vehicle_ids == {"native_icv"}


def test_v39_native_no_regret_handoff_reactivates_for_a_real_conflict() -> None:
    controller = object.__new__(V39ModelDrivenController)
    request = _request("native_icv", "E_S", "east")
    conflicting_request = _request("conflicting_icv", "S_S", "south")
    controller._native_no_regret_vehicle_ids = {"native_icv"}
    controller._v39_native_no_regret_priority_vehicle_ids = {"native_icv"}
    controller._native_no_regret_reactivation_distance_m = 30.0
    controller.joint_config = JointCoordinationConfig(
        comfortable_deceleration_mps2=2.8,
    )
    controller.state_by_vehicle = {
        "native_icv": SimpleNamespace(
            vehicle_id="native_icv",
            speed=6.0,
            distance_to_stop_line=20.0,
            inside_target_junction=False,
        )
    }
    controller.reservation_manager = _manager()
    controller.v39_native_no_regret_reactivation_count = 0
    controller.v39_native_no_regret_reactivation_vehicle_ids = set()

    reactivated = controller._reactivate_imminent_native_handoffs(
        (request, conflicting_request), simulation_time=2.0
    )

    assert reactivated == {"native_icv"}
    assert not controller._native_no_regret_vehicle_ids
    assert not controller._v39_native_no_regret_priority_vehicle_ids
    assert controller.v39_native_no_regret_reactivation_count == 1


@pytest.mark.parametrize(
    "monotonic_handoff_attribute",
    (
        "_v39_monotonic_open_slot_lane_handoff_vehicle_ids",
        "_v39_monotonic_native_gap_emergency_handoff_vehicle_ids",
    ),
)
def test_v121_monotonic_native_handoff_is_not_reacquired_near_line(
    monotonic_handoff_attribute: str,
) -> None:
    controller = object.__new__(V39ModelDrivenController)
    request = _request("native_icv", "E_S", "east")
    controller._native_no_regret_vehicle_ids = {"native_icv"}
    controller._v39_native_no_regret_priority_vehicle_ids = set()
    controller._v39_monotonic_open_slot_lane_handoff_vehicle_ids = set()
    controller._v39_monotonic_native_gap_emergency_handoff_vehicle_ids = set()
    setattr(controller, monotonic_handoff_attribute, {"native_icv"})
    controller._native_no_regret_reactivation_distance_m = 30.0
    controller.joint_config = JointCoordinationConfig(
        comfortable_deceleration_mps2=2.8,
    )
    controller.state_by_vehicle = {
        "native_icv": SimpleNamespace(
            vehicle_id="native_icv",
            speed=0.7,
            distance_to_stop_line=0.1,
            inside_target_junction=False,
        )
    }
    controller.reservation_manager = _manager()
    controller.v39_native_no_regret_reactivation_count = 0
    controller.v39_native_no_regret_reactivation_vehicle_ids = set()

    assert not controller._reactivate_imminent_native_handoffs(
        (request,),
        simulation_time=5.0,
        required_vehicle_ids={"native_icv"},
    )
    assert controller._native_no_regret_vehicle_ids == {"native_icv"}
    assert controller.v39_native_no_regret_reactivation_count == 0


def test_v39_coordination_required_uses_service_debt_not_hdv_forecast() -> None:
    controller = object.__new__(V39ModelDrivenController)
    controller._native_no_regret_reactivation_distance_m = 50.0
    controller.joint_config = JointCoordinationConfig(
        traversal_seconds=6.5,
        service_order_protection_age_seconds=4.0,
    )
    controller.reservation_manager = _manager()
    controller.state_by_vehicle = {
        "hdv": SimpleNamespace(vehicle_id="hdv", vehicle_type="HDV")
    }
    request = _request("icv", "E_S", "east")
    blocker = ReservationWindow(
        vehicle_id="hdv",
        movement_id="S_S",
        lane_id="south",
        entry_time=3.0,
        exit_time=9.5,
        natural_entry_time=3.0,
        source="sumo_native_hdv_approach_prediction",
    )

    assert not controller._coordination_required_request_ids(
        (request,),
        simulation_time=2.0,
        observed_occupancies=(blocker,),
    )
    assert controller._coordination_required_request_ids(
        (replace(request, waiting_time=5.0),),
        simulation_time=5.0,
    ) == {"icv"}
    assert not controller._coordination_required_request_ids(
        (replace(request, distance_to_stop_line=60.0, waiting_time=5.0),),
        simulation_time=5.0,
    )


def test_v39_learned_authority_activates_every_icv_inside_control_boundary() -> None:
    controller = object.__new__(V39ModelDrivenController)
    controller._learned_icv_authority_enabled = True
    controller._native_no_regret_reactivation_distance_m = 50.0
    controller.joint_config = JointCoordinationConfig(
        traversal_seconds=6.5,
        service_order_protection_age_seconds=4.0,
    )
    controller.reservation_manager = _manager()

    inside = _request("inside", "E_S", "east")
    outside = replace(
        _request("outside", "N_L", "north_left"),
        distance_to_stop_line=50.1,
    )

    assert controller._coordination_required_request_ids(
        (inside, outside), simulation_time=2.0
    ) == {"inside"}


def test_v39_native_handoff_reactivates_when_live_contract_requires_actor() -> None:
    controller = object.__new__(V39ModelDrivenController)
    request = _request("native_icv", "N_L", "north_left")
    controller._native_no_regret_vehicle_ids = {"native_icv"}
    controller._v39_native_no_regret_priority_vehicle_ids = {"native_icv"}
    controller._native_no_regret_reactivation_distance_m = 50.0
    controller.joint_config = JointCoordinationConfig(
        comfortable_deceleration_mps2=2.8,
    )
    controller.state_by_vehicle = {
        "native_icv": SimpleNamespace(
            vehicle_id="native_icv",
            speed=0.0,
            distance_to_stop_line=0.1,
            inside_target_junction=False,
        )
    }
    controller.reservation_manager = _manager()
    controller.v39_native_no_regret_reactivation_count = 0
    controller.v39_native_no_regret_reactivation_vehicle_ids = set()

    reactivated = controller._reactivate_imminent_native_handoffs(
        (request,),
        simulation_time=5.0,
        required_vehicle_ids={"native_icv"},
    )

    assert reactivated == {"native_icv"}
    assert not controller._native_no_regret_vehicle_ids
    assert not controller._v39_native_no_regret_priority_vehicle_ids


def test_v39_native_no_regret_handoff_keeps_near_isolated_vehicle_native() -> None:
    controller = object.__new__(V39ModelDrivenController)
    request = _request("native_icv", "N_L", "north_left")
    controller._native_no_regret_vehicle_ids = {"native_icv"}
    controller._v39_native_no_regret_priority_vehicle_ids = {"native_icv"}
    controller._native_no_regret_reactivation_distance_m = 30.0
    controller.joint_config = JointCoordinationConfig(
        comfortable_deceleration_mps2=2.8,
    )
    controller.state_by_vehicle = {
        "native_icv": SimpleNamespace(
            vehicle_id="native_icv",
            speed=6.0,
            distance_to_stop_line=20.0,
            inside_target_junction=False,
        )
    }
    controller.reservation_manager = _manager()
    controller.v39_native_no_regret_reactivation_count = 0
    controller.v39_native_no_regret_reactivation_vehicle_ids = set()

    assert not controller._reactivate_imminent_native_handoffs(
        (request,), simulation_time=2.0
    )
    assert controller._native_no_regret_vehicle_ids == {"native_icv"}
    assert controller.v39_native_no_regret_reactivation_count == 0


def test_v39_native_no_regret_handoff_keeps_far_vehicle_native() -> None:
    controller = object.__new__(V39ModelDrivenController)
    request = replace(
        _request("native_icv", "N_L", "north_left"),
        distance_to_stop_line=50.0,
    )
    controller._native_no_regret_vehicle_ids = {"native_icv"}
    controller._v39_native_no_regret_priority_vehicle_ids = set()
    controller._native_no_regret_reactivation_distance_m = 30.0
    controller.joint_config = JointCoordinationConfig(
        comfortable_deceleration_mps2=2.8,
    )
    controller.state_by_vehicle = {
        "native_icv": SimpleNamespace(
            vehicle_id="native_icv",
            speed=6.0,
            distance_to_stop_line=50.0,
            inside_target_junction=False,
        )
    }
    controller.v39_native_no_regret_reactivation_count = 0
    controller.v39_native_no_regret_reactivation_vehicle_ids = set()

    assert not controller._reactivate_imminent_native_handoffs(
        (request,), simulation_time=2.0
    )
    assert controller._native_no_regret_vehicle_ids == {"native_icv"}


def test_v39_transaction_hard_snapshot_revalidates_known_rolling_hdv() -> None:
    manager = _manager()
    passage = PreparedResidualPassage(
        vehicle_id="icv",
        movement_id="E_S",
        lane_id="east",
        entry_time=10.0,
        exit_time=16.5,
        target_entry_speed_mps=8.0,
        efss_earliest_entry_time=10.0,
        physical_earliest_entry_time=9.0,
        requested_delay_seconds=0.0,
        decoder_shift_seconds=0.0,
        service_priority=0.8,
    )
    rolling = ReservationWindow(
        vehicle_id="known_hdv",
        movement_id="S_S",
        lane_id="south",
        entry_time=1.5,
        exit_time=8.0,
        natural_entry_time=1.5,
        source="sumo_native_hdv_approach_prediction",
    )
    controller = object.__new__(V39ModelDrivenController)
    controller.reservation_manager = manager
    controller.joint_config = JointCoordinationConfig(comfortable_deceleration_mps2=2.8)
    controller.wait_controller = SimpleNamespace(stop_line_buffer=0.5)
    controller.state_by_vehicle = {
        "icv": SimpleNamespace(
            vehicle_id="icv",
            speed=5.0,
            distance_to_stop_line=12.0,
            inside_target_junction=False,
        )
    }
    controller.request_manager = SimpleNamespace(
        get=lambda _vehicle_id: SimpleNamespace(downstream_available=True)
    )
    controller._passed_vehicle_ids = set()
    controller._accepted_passages = {"icv": passage}
    controller._provisional_passages = {}
    controller._provisional_observed_hdv_ids = {}
    controller._transaction_locked_passages = {"icv": passage}
    controller._transaction_observed_hdv_ids = {"icv": frozenset({"known_hdv"})}
    controller._committed_passages = {}
    controller._required_replan_hdv_ids = {}
    controller._provisional_anchor_entry_times = {"icv": passage.entry_time}
    controller._externally_invalidated_anchor_vehicle_ids = set()
    controller._native_no_regret_on_rolling_hdv_rollback = False
    controller._native_no_regret_vehicle_ids = set()
    controller._rollback_service_priority_vehicle_ids = set()
    controller._replan_hold_until_by_vehicle = {}
    controller._stoppable_replan_hold_seconds = 0.6
    controller.v39_transaction_lock_rollback_count = 0
    controller.v39_transaction_lock_rollback_vehicle_ids = set()
    controller.v39_rollback_service_priority_activation_count = 0
    controller.v39_rollback_service_priority_vehicle_ids = set()

    controller._revalidate_transaction_locks(2.0, fixed_windows=(rolling,))

    assert not controller._accepted_passages
    assert controller._latest_transaction_lock_rollback_count == 1
    assert controller._required_replan_hdv_ids == {"icv": frozenset({"known_hdv"})}
    assert controller._provisional_anchor_entry_times == {"icv": passage.entry_time}
    assert controller._rollback_service_priority_vehicle_ids == {"icv"}


def test_v47_staged_transaction_rolls_back_when_known_hdv_becomes_internal() -> None:
    manager = _manager()
    passage = PreparedResidualPassage(
        vehicle_id="icv",
        movement_id="E_S",
        lane_id="east",
        entry_time=10.0,
        exit_time=16.5,
        target_entry_speed_mps=8.0,
        efss_earliest_entry_time=10.0,
        physical_earliest_entry_time=9.0,
        requested_delay_seconds=0.0,
        decoder_shift_seconds=0.0,
        service_priority=0.8,
    )
    predicted_hdv = ReservationWindow(
        vehicle_id="known_hdv",
        movement_id="S_S",
        lane_id="south",
        entry_time=1.5,
        exit_time=8.0,
        natural_entry_time=1.5,
        source="sumo_native_hdv_approach_prediction",
    )
    controller = object.__new__(V39ModelDrivenController)
    controller.reservation_manager = manager
    controller.joint_config = JointCoordinationConfig(comfortable_deceleration_mps2=2.8)
    controller.wait_controller = SimpleNamespace(stop_line_buffer=0.5)
    controller.state_by_vehicle = {
        "icv": SimpleNamespace(
            vehicle_id="icv",
            speed=0.558247395857107,
            distance_to_stop_line=0.5122,
            inside_target_junction=False,
        )
    }
    controller.request_manager = SimpleNamespace(
        get=lambda _vehicle_id: SimpleNamespace(downstream_available=True)
    )
    controller._passed_vehicle_ids = set()
    controller._accepted_passages = {"icv": passage}
    controller._provisional_passages = {}
    controller._provisional_observed_hdv_ids = {}
    controller._transaction_locked_passages = {"icv": passage}
    controller._transaction_observed_hdv_ids = {"icv": frozenset({"known_hdv"})}
    controller._committed_passages = {}
    controller._required_replan_hdv_ids = {}
    controller._native_no_regret_on_rolling_hdv_rollback = False
    controller._native_no_regret_vehicle_ids = set()
    controller._replan_safe_approach_vehicle_ids = set()
    controller._replan_hold_until_by_vehicle = {}
    controller._stoppable_replan_hold_seconds = 0.6
    controller._cohort_replan_deferred_vehicle_ids = set()
    controller._provisional_profile_bound_vehicle_ids = set()
    controller._verified_native_gap_locked_vehicle_ids = set()
    controller._provisional_anchor_entry_times = {"icv": passage.entry_time}
    controller._trajectory_profiles = {}
    controller.v39_transaction_lock_rollback_count = 0
    controller.v39_transaction_lock_rollback_vehicle_ids = set()

    controller._refresh_commitment_boundary(2.0)

    assert controller._transaction_locked_passages == {"icv": passage}
    assert not controller._committed_passages

    internal_hdv = replace(
        predicted_hdv,
        source="sumo_native_hdv",
        blocks_until_vehicle_clears=True,
    )
    controller._revalidate_transaction_locks(2.0, fixed_windows=(internal_hdv,))

    assert not controller._accepted_passages
    assert not controller._transaction_locked_passages
    assert controller._latest_transaction_lock_rollback_count == 1
    assert controller._replan_safe_approach_vehicle_ids == {"icv"}

    # Seed 29 exposed a second ordering: the ICV was marked irreversible while
    # moving, then SUMO held it stationary outside the junction. A historical
    # commitment cannot suppress revalidation after the vehicle is stoppable.
    controller.state_by_vehicle["icv"].speed = 0.0
    controller.state_by_vehicle["icv"].distance_to_stop_line = 0.101
    controller._accepted_passages = {"icv": passage}
    controller._transaction_locked_passages = {"icv": passage}
    controller._transaction_observed_hdv_ids = {"icv": frozenset({"known_hdv"})}
    controller._committed_passages = {"icv": passage}
    controller._required_replan_hdv_ids = {}
    controller._replan_safe_approach_vehicle_ids.clear()
    controller._replan_hold_until_by_vehicle = {}
    controller._provisional_anchor_entry_times = {"icv": passage.entry_time}
    controller._trajectory_profiles = {}

    controller._revalidate_transaction_locks(2.0, fixed_windows=(internal_hdv,))

    assert not controller._accepted_passages
    assert not controller._transaction_locked_passages
    assert not controller._committed_passages
    assert controller._latest_transaction_lock_rollback_count == 1
    assert controller._replan_safe_approach_vehicle_ids == {"icv"}
    assert "icv" not in controller._provisional_anchor_entry_times
    assert "icv" not in controller._externally_invalidated_anchor_vehicle_ids


def test_v50_leader_rollback_atomically_releases_locked_same_stream_successor() -> None:
    leader = PreparedResidualPassage(
        vehicle_id="leader",
        movement_id="N_L",
        lane_id="-30_3",
        entry_time=10.0,
        exit_time=16.5,
        target_entry_speed_mps=0.5,
        efss_earliest_entry_time=10.0,
        physical_earliest_entry_time=9.5,
        requested_delay_seconds=0.0,
        decoder_shift_seconds=0.0,
        service_priority=0.5,
    )
    follower = replace(
        leader,
        vehicle_id="follower",
        lane_id="-19_3",
        entry_time=10.8,
        exit_time=17.3,
    )
    unrelated = replace(
        leader,
        vehicle_id="unrelated",
        movement_id="E_S",
        lane_id="east",
        entry_time=12.0,
        exit_time=18.5,
    )
    controller = object.__new__(V39ModelDrivenController)
    controller.reservation_manager = _manager()
    controller._accepted_passages = {
        "leader": leader,
        "follower": follower,
        "unrelated": unrelated,
    }
    controller._provisional_passages = {"leader": leader, "unrelated": unrelated}
    controller._transaction_locked_passages = {"follower": follower}
    controller._committed_passages = {}
    controller._provisional_anchor_entry_times = {
        "leader": leader.entry_time,
        "follower": follower.entry_time,
        "unrelated": unrelated.entry_time,
    }
    controller._provisional_observed_hdv_ids = {}
    controller._transaction_observed_hdv_ids = {}
    controller._required_replan_hdv_ids = {}
    controller._trajectory_profiles = {}
    controller._provisional_profile_bound_vehicle_ids = set()
    controller._verified_native_gap_locked_vehicle_ids = set()
    controller.v39_same_stream_dependency_rollback_count = 0
    controller.v39_same_stream_dependency_rollback_vehicle_ids = set()

    controller._drop_passage("leader", preserve_anchor=True)

    assert controller._accepted_passages == {"unrelated": unrelated}
    assert not controller._transaction_locked_passages
    assert controller._provisional_passages == {"unrelated": unrelated}
    assert controller._provisional_anchor_entry_times == {
        "leader": leader.entry_time,
        "follower": follower.entry_time,
        "unrelated": unrelated.entry_time,
    }
    assert controller.v39_same_stream_dependency_rollback_count == 1
    assert controller.v39_same_stream_dependency_rollback_vehicle_ids == {"follower"}
    assert controller._externally_invalidated_anchor_vehicle_ids == {
        "leader",
        "follower",
    }


def test_v39_hard_st_graph_excludes_only_rolling_hdv_forecasts() -> None:
    rolling_hdv = ReservationWindow(
        vehicle_id="hdv_approaching",
        movement_id="S_S",
        lane_id="south",
        entry_time=8.0,
        exit_time=14.5,
        natural_entry_time=8.0,
        source="sumo_native_hdv",
    )
    internal_hdv = ReservationWindow(
        **{
            **rolling_hdv.__dict__,
            "vehicle_id": "hdv_inside",
            "blocks_until_vehicle_clears": True,
        }
    )
    committed_icv = ReservationWindow(
        vehicle_id="icv_committed",
        movement_id="E_S",
        lane_id="east",
        entry_time=12.0,
        exit_time=18.5,
        natural_entry_time=11.5,
        source="v26_transactional_st_graph",
    )

    hard = _hard_st_scheduling_windows((rolling_hdv, internal_hdv, committed_icv))

    assert [window.vehicle_id for window in hard] == [
        "hdv_inside",
        "icv_committed",
    ]


def test_v39_bounded_native_handoff_horizon_keeps_only_imminent_icv_blocker() -> None:
    far_native = ReservationWindow(
        vehicle_id="native_far",
        movement_id="N_L",
        lane_id="north",
        entry_time=4.0,
        exit_time=10.5,
        natural_entry_time=4.0,
        source="sumo_native_icv_no_regret_approach_prediction",
    )
    near_native = replace(
        far_native,
        vehicle_id="native_near",
        entry_time=1.2,
        exit_time=7.7,
    )

    hard = _hard_st_scheduling_windows(
        (far_native, near_native),
        simulation_time=0.0,
        native_no_regret_hard_horizon_seconds=1.5,
    )

    assert [window.vehicle_id for window in hard] == ["native_near"]


def test_v39_initial_feasible_set_includes_only_statutory_priority_hdvs() -> None:
    priority = ReservationWindow(
        vehicle_id="hdv_priority",
        movement_id="S_S",
        lane_id="south",
        entry_time=8.0,
        exit_time=14.5,
        natural_entry_time=8.0,
        source="sumo_native_hdv_approach_prediction",
    )
    yielding = replace(priority, vehicle_id="hdv_yielding")
    unrelated = replace(priority, vehicle_id="hdv_unrelated")

    selected = _statutory_priority_rolling_hdv_windows(
        (priority, yielding, unrelated),
        icv_yield_pairs=frozenset(
            {
                ("hdv_priority", "icv_active"),
                ("hdv_unrelated", "icv_not_active"),
            }
        ),
        active_icv_ids=frozenset({"icv_active"}),
    )

    assert [window.vehicle_id for window in selected] == ["hdv_priority"]


def test_v73_merge_geometry_is_pair_local() -> None:
    manager = SpatiotemporalReservationManager(
        {
            "matrix": {
                "E_S": {
                    "S_S": {
                        "conflict": True,
                        "conflict_types": ["trajectory_crossing", "merge"],
                        "geometry_evidence": {
                            "crossing_points": [
                                {
                                    "incoming_lanes_a": ["east"],
                                    "incoming_lanes_b": ["south"],
                                    "outgoing_lane": "out_0",
                                }
                            ],
                            "merge_points": [],
                        },
                    }
                }
            }
        },
        ReservationConfig(),
    )

    assert _merge_only_conflict_pair(
        manager,
        left_movement_id="E_S",
        right_movement_id="S_S",
    )


def test_v73_crossing_and_merge_evidence_keeps_pet_floor() -> None:
    manager = SpatiotemporalReservationManager(
        {
            "matrix": {
                "S_L": {
                    "E_S": {
                        "conflict": True,
                        "conflict_types": ["trajectory_crossing", "merge"],
                        "geometry_evidence": {
                            "crossing_points": [
                                {"outgoing_lane": "23_1"},
                            ],
                            "merge_points": [
                                {"outgoing_lane": "23_1"},
                            ],
                        },
                    }
                }
            }
        },
        ReservationConfig(),
    )

    assert not _merge_only_conflict_pair(
        manager,
        left_movement_id="S_L",
        right_movement_id="E_S",
    )


def test_v73_temporal_filter_releases_safe_far_gap() -> None:
    manager = _manager()
    request = _request("icv_active", "E_S", "east")
    hdv = ReservationWindow(
        vehicle_id="hdv_priority",
        movement_id="S_S",
        lane_id="south",
        entry_time=14.0,
        exit_time=20.5,
        natural_entry_time=14.0,
        source="sumo_native_hdv_approach_prediction",
    )
    states = {
        "icv_active": SimpleNamespace(distance_to_stop_line=60.0),
        "hdv_priority": SimpleNamespace(distance_to_stop_line=60.0),
    }

    selected, released, deferred = _statutory_priority_windows_with_temporal_filter(
        (hdv,),
        icv_yield_pairs=frozenset({("hdv_priority", "icv_active")}),
        active_icv_ids=frozenset({"icv_active"}),
        states=states,
        requests=(request,),
        reservation_manager=manager,
        simulation_time=0.0,
        minimum_temporal_pet_seconds=2.0,
    )

    assert [window.vehicle_id for window in selected] == ["hdv_priority"]
    assert released == frozenset({("hdv_priority", "icv_active")})
    assert deferred == frozenset()
    assert selected[0].nonblocking_vehicle_ids == frozenset({"icv_active"})


def test_v73_temporal_filter_defers_far_unsafe_rolling_forecast() -> None:
    manager = _manager()
    request = _request("icv_active", "E_S", "east")
    hdv = ReservationWindow(
        vehicle_id="hdv_priority",
        movement_id="S_S",
        lane_id="south",
        entry_time=8.0,
        exit_time=14.5,
        natural_entry_time=8.0,
        source="sumo_native_hdv_approach_prediction",
    )
    states = {
        "icv_active": SimpleNamespace(distance_to_stop_line=60.0),
        "hdv_priority": SimpleNamespace(distance_to_stop_line=60.0),
    }

    selected, released, deferred = _statutory_priority_windows_with_temporal_filter(
        (hdv,),
        icv_yield_pairs=frozenset({("hdv_priority", "icv_active")}),
        active_icv_ids=frozenset({"icv_active"}),
        states=states,
        requests=(request,),
        reservation_manager=manager,
        simulation_time=0.0,
        minimum_temporal_pet_seconds=2.0,
    )

    assert selected == ()
    assert released == frozenset()
    assert deferred == frozenset({("hdv_priority", "icv_active")})


def test_v110_temporal_filter_uses_asymmetric_icv_first_hdv_pet() -> None:
    manager = _manager()
    request = _request("icv_active", "E_S", "east")
    # The ICV occupies [3.0, 9.5].  A 2.0 s ICV-first gap is above the
    # configured leading-HDV floor but below the conservative HDV-first floor.
    hdv = ReservationWindow(
        vehicle_id="hdv_priority",
        movement_id="S_S",
        lane_id="south",
        entry_time=11.5,
        exit_time=18.0,
        natural_entry_time=11.5,
        source="sumo_native_hdv_approach_prediction",
    )
    states = {
        "icv_active": SimpleNamespace(distance_to_stop_line=25.0),
        "hdv_priority": SimpleNamespace(distance_to_stop_line=25.0),
    }

    selected, released, deferred = _statutory_priority_windows_with_temporal_filter(
        (hdv,),
        icv_yield_pairs=frozenset({("hdv_priority", "icv_active")}),
        active_icv_ids=frozenset({"icv_active"}),
        states=states,
        requests=(request,),
        reservation_manager=manager,
        simulation_time=0.0,
        minimum_temporal_pet_seconds=2.7,
        minimum_candidate_leading_hdv_pet_seconds=1.5,
    )

    assert [window.vehicle_id for window in selected] == ["hdv_priority"]
    assert released == frozenset({("hdv_priority", "icv_active")})
    assert deferred == frozenset()
    assert selected[0].nonblocking_vehicle_ids == frozenset({"icv_active"})


def test_v110_temporal_filter_keeps_conservative_hdv_first_pet() -> None:
    manager = _manager()
    request = replace(
        _request("icv_active", "E_S", "east"),
        estimated_arrival_time=11.5,
    )
    # Reversing the same 2.0 s interval must not inherit the relaxed
    # ICV-leading margin: the priority HDV still requires the full 2.7 s PET.
    hdv = ReservationWindow(
        vehicle_id="hdv_priority",
        movement_id="S_S",
        lane_id="south",
        entry_time=3.0,
        exit_time=9.5,
        natural_entry_time=3.0,
        source="sumo_native_hdv_approach_prediction",
    )
    states = {
        "icv_active": SimpleNamespace(distance_to_stop_line=60.0),
        "hdv_priority": SimpleNamespace(distance_to_stop_line=60.0),
    }

    selected, released, deferred = _statutory_priority_windows_with_temporal_filter(
        (hdv,),
        icv_yield_pairs=frozenset({("hdv_priority", "icv_active")}),
        active_icv_ids=frozenset({"icv_active"}),
        states=states,
        requests=(request,),
        reservation_manager=manager,
        simulation_time=0.0,
        minimum_temporal_pet_seconds=2.7,
        minimum_candidate_leading_hdv_pet_seconds=1.5,
    )

    assert selected == ()
    assert released == frozenset()
    assert deferred == frozenset({("hdv_priority", "icv_active")})


def test_v73_temporal_filter_hardens_before_icv_transaction_lock() -> None:
    manager = _manager()
    request = _request("icv_active", "E_S", "east")
    hdv = ReservationWindow(
        vehicle_id="hdv_priority",
        movement_id="S_S",
        lane_id="south",
        entry_time=8.0,
        exit_time=14.5,
        natural_entry_time=8.0,
        source="sumo_native_hdv_approach_prediction",
    )
    states = {
        "icv_active": SimpleNamespace(distance_to_stop_line=60.0),
        "hdv_priority": SimpleNamespace(distance_to_stop_line=60.0),
    }

    selected, released, deferred = _statutory_priority_windows_with_temporal_filter(
        (hdv,),
        icv_yield_pairs=frozenset({("hdv_priority", "icv_active")}),
        active_icv_ids=frozenset({"icv_active"}),
        states=states,
        requests=(request,),
        reservation_manager=manager,
        simulation_time=0.0,
        commitment_horizon_seconds=3.0,
        minimum_temporal_pet_seconds=2.0,
    )

    assert [window.vehicle_id for window in selected] == ["hdv_priority"]
    assert released == frozenset()
    assert deferred == frozenset()


def test_v57_yielding_hdv_still_blocks_pair_local_unsafe_gap() -> None:
    yielding = ReservationWindow(
        vehicle_id="hdv_yielding",
        movement_id="S_S",
        lane_id="south",
        entry_time=2.0,
        exit_time=8.5,
        natural_entry_time=2.0,
        source="sumo_native_hdv_approach_prediction",
        predicted_entry_speed_mps=6.0,
        nonblocking_vehicle_ids=frozenset({"icv_active", "icv_other"}),
    )
    request = _request("icv_active", "E_S", "east")

    annotated, critical, pairs = _yielding_hdv_gap_critical_windows(
        (yielding,),
        requests=(request,),
        hdv_yield_pairs=frozenset({("hdv_yielding", "icv_active")}),
        verified_open_pairs=frozenset(),
        reservation_manager=_merge_manager(),
        simulation_time=0.0,
        traversal_seconds=6.5,
        maximum_entry_speed_mps=13.89,
        maximum_acceleration_mps2=2.6,
    )

    assert pairs == frozenset({("hdv_yielding", "icv_active")})
    assert [window.vehicle_id for window in critical] == ["hdv_yielding"]
    assert annotated[0].nonblocking_vehicle_ids == frozenset({"icv_other"})


def test_v63_unsafe_natural_icv_first_merge_requires_successor_transaction() -> None:
    yielding = ReservationWindow(
        vehicle_id="hdv_yielding",
        movement_id="S_S",
        lane_id="south",
        entry_time=4.0,
        exit_time=10.5,
        natural_entry_time=4.0,
        source="sumo_native_hdv_approach_prediction",
        predicted_entry_speed_mps=6.0,
        nonblocking_vehicle_ids=frozenset({"icv_active"}),
    )
    request = _request("icv_active", "E_S", "east")

    annotated, critical, pairs = _yielding_hdv_gap_critical_windows(
        (yielding,),
        requests=(request,),
        hdv_yield_pairs=frozenset({("hdv_yielding", "icv_active")}),
        verified_open_pairs=frozenset(),
        reservation_manager=_merge_manager(),
        simulation_time=0.0,
        traversal_seconds=6.5,
        maximum_entry_speed_mps=13.89,
        maximum_acceleration_mps2=2.6,
    )

    assert pairs == frozenset({("hdv_yielding", "icv_active")})
    assert [window.vehicle_id for window in critical] == ["hdv_yielding"]
    assert annotated[0].nonblocking_vehicle_ids == frozenset()


def test_v57_yielding_hdv_safe_or_verified_gap_remains_nonblocking() -> None:
    yielding = ReservationWindow(
        vehicle_id="hdv_yielding",
        movement_id="S_S",
        lane_id="south",
        entry_time=4.0,
        exit_time=10.5,
        natural_entry_time=4.0,
        source="sumo_native_hdv_approach_prediction",
        predicted_entry_speed_mps=6.0,
        nonblocking_vehicle_ids=frozenset({"icv_active"}),
    )
    safe_request = replace(
        _request("icv_active", "E_S", "east"),
        estimated_arrival_time=20.0,
    )
    kwargs = {
        "windows": (yielding,),
        "requests": (safe_request,),
        "hdv_yield_pairs": frozenset({("hdv_yielding", "icv_active")}),
        "reservation_manager": _merge_manager(),
        "simulation_time": 0.0,
        "traversal_seconds": 6.5,
        "maximum_entry_speed_mps": 13.89,
        "maximum_acceleration_mps2": 2.6,
    }

    annotated, critical, pairs = _yielding_hdv_gap_critical_windows(
        **kwargs,
        verified_open_pairs=frozenset(),
    )
    assert not critical and not pairs
    assert annotated == (yielding,)

    unsafe_request = _request("icv_active", "E_S", "east")
    annotated, critical, pairs = _yielding_hdv_gap_critical_windows(
        **{**kwargs, "requests": (unsafe_request,)},
        verified_open_pairs=frozenset({("hdv_yielding", "icv_active")}),
    )
    assert not critical and not pairs
    assert annotated == (yielding,)


def test_v58_ordinary_sumo_priority_crossing_does_not_become_virtual_red() -> None:
    yielding = ReservationWindow(
        vehicle_id="hdv_left_turn",
        movement_id="S_S",
        lane_id="south",
        entry_time=4.0,
        exit_time=10.5,
        natural_entry_time=4.0,
        source="sumo_native_hdv_approach_prediction",
        predicted_entry_speed_mps=6.0,
        nonblocking_vehicle_ids=frozenset({"icv_straight"}),
    )
    request = _request("icv_straight", "E_S", "east")

    annotated, critical, pairs = _yielding_hdv_gap_critical_windows(
        (yielding,),
        requests=(request,),
        hdv_yield_pairs=frozenset({("hdv_left_turn", "icv_straight")}),
        verified_open_pairs=frozenset(),
        reservation_manager=_manager(),
        simulation_time=0.0,
        traversal_seconds=6.5,
        maximum_entry_speed_mps=13.89,
        maximum_acceleration_mps2=2.6,
    )

    assert annotated == (yielding,)
    assert not critical and not pairs


def test_v39_stopped_closed_priority_hdv_handoff_is_pair_local() -> None:
    priority = ReservationWindow(
        vehicle_id="hdv_priority",
        movement_id="S_S",
        lane_id="south",
        entry_time=8.0,
        exit_time=14.5,
        natural_entry_time=8.0,
        source="sumo_native_hdv_approach_prediction",
    )
    moving = replace(priority, vehicle_id="hdv_moving")
    states = {
        "hdv_priority": SimpleNamespace(
            vehicle_type="HDV",
            inside_target_junction=False,
            speed=0.0,
            distance_to_stop_line=0.1,
        ),
        "hdv_moving": SimpleNamespace(
            vehicle_type="HDV",
            inside_target_junction=False,
            speed=0.2,
            distance_to_stop_line=0.1,
        ),
        "icv": SimpleNamespace(
            vehicle_type="ICV",
            inside_target_junction=False,
            speed=0.0,
            distance_to_stop_line=0.8,
        ),
        "other_icv": SimpleNamespace(
            vehicle_type="ICV",
            inside_target_junction=False,
            speed=0.0,
            distance_to_stop_line=0.8,
        ),
    }
    relations = _NativeHDVPriorityRelations(
        exact_icv_yield_pairs=frozenset(
            {
                ("hdv_priority", "icv"),
                ("hdv_priority", "other_icv"),
                ("hdv_moving", "icv"),
            }
        ),
        explicitly_closed_hdv_ids=frozenset({"hdv_priority", "hdv_moving"}),
    )

    annotated, pairs, continuity_pairs = (
        _conditionally_nonblocking_verified_native_gap_windows(
            (priority, moving),
            states=states,
            requests=(_request("icv", "E_S", "east"),),
            native_priority=relations,
            active_icv_ids=frozenset({"icv"}),
            reservation_manager=_merge_manager(),
            simulation_time=0.0,
            traversal_seconds=6.5,
            maximum_icv_acceleration_mps2=2.6,
            maximum_icv_entry_speed_mps=13.89,
            minimum_leading_hdv_pet_seconds=1.5,
            maximum_hdv_speed_mps=0.15,
            maximum_hdv_stopline_distance_m=0.5,
            maximum_icv_speed_mps=0.5,
            maximum_icv_stopline_distance_m=1.5,
        )
    )

    assert pairs == frozenset({("hdv_priority", "icv")})
    assert not continuity_pairs
    assert annotated[0].nonblocking_vehicle_ids == frozenset({"icv"})
    assert not annotated[1].nonblocking_vehicle_ids


def test_v72_stopped_yielding_hdv_preserves_transaction_ready_rolling_icv() -> None:
    yielding = ReservationWindow(
        vehicle_id="hdv_yielding",
        movement_id="N_S",
        lane_id="north",
        entry_time=194.6,
        exit_time=201.1,
        natural_entry_time=194.6,
        source="sumo_native_hdv_approach_prediction",
    )
    states = {
        "hdv_yielding": SimpleNamespace(
            vehicle_type="HDV",
            inside_target_junction=False,
            speed=0.0,
            distance_to_stop_line=0.1,
        ),
        "icv": SimpleNamespace(
            vehicle_type="ICV",
            inside_target_junction=False,
            speed=13.89,
            distance_to_stop_line=36.874,
        ),
    }
    relations = _NativeHDVPriorityRelations(
        foe_pairs=frozenset({("hdv_yielding", "icv")}),
        hdv_yield_pairs=frozenset({("hdv_yielding", "icv")}),
        static_fallback_hdv_yield_pairs=frozenset({("hdv_yielding", "icv")}),
    )
    kwargs = {
        "windows": (yielding,),
        "states": states,
        "requests": (_request("icv", "W_R", "west"),),
        "native_priority": relations,
        "active_icv_ids": frozenset({"icv"}),
        "reservation_manager": _merge_manager(),
        "simulation_time": 194.4,
        "traversal_seconds": 6.5,
        "maximum_icv_acceleration_mps2": 2.6,
        "maximum_icv_entry_speed_mps": 13.89,
        "minimum_leading_hdv_pet_seconds": 1.5,
        "maximum_hdv_speed_mps": 0.15,
        "maximum_hdv_stopline_distance_m": 0.5,
        "maximum_icv_speed_mps": 0.5,
        "maximum_icv_stopline_distance_m": 6.0,
    }

    unchanged, pairs, continuity_pairs = (
        _conditionally_nonblocking_verified_native_gap_windows(**kwargs)
    )
    assert not pairs
    assert not continuity_pairs
    assert not unchanged[0].nonblocking_vehicle_ids

    annotated, pairs, continuity_pairs = (
        _conditionally_nonblocking_verified_native_gap_windows(
            **kwargs,
            transaction_ready_icv_ids=frozenset({"icv"}),
        )
    )
    assert pairs == frozenset({("hdv_yielding", "icv")})
    assert continuity_pairs == pairs
    assert annotated[0].nonblocking_vehicle_ids == frozenset({"icv"})
    assert not _verified_native_gap_replan_vehicle_ids(
        pairs.difference(continuity_pairs),
        accepted_vehicle_ids=frozenset({"icv"}),
        committed_vehicle_ids=frozenset(),
        locked_vehicle_ids=frozenset(),
    )

    nonyielding = replace(
        relations,
        hdv_yield_pairs=frozenset(),
        static_fallback_hdv_yield_pairs=frozenset(),
    )
    annotated, pairs, continuity_pairs = (
        _conditionally_nonblocking_verified_native_gap_windows(
            **{**kwargs, "native_priority": nonyielding},
            transaction_ready_icv_ids=frozenset({"icv"}),
        )
    )
    assert not pairs
    assert not continuity_pairs
    assert not annotated[0].nonblocking_vehicle_ids


def test_v82_explicit_open_service_ready_gap_softens_only_rolling_hdv() -> None:
    rolling = ReservationWindow(
        vehicle_id="hdv_priority",
        movement_id="S_S",
        lane_id="south",
        entry_time=8.0,
        exit_time=14.5,
        natural_entry_time=8.0,
        source="sumo_native_hdv_approach_prediction",
    )
    internal = replace(
        rolling,
        vehicle_id="hdv_internal",
        entry_time=0.0,
        exit_time=6.5,
        source="sumo_native_hdv",
        blocks_until_vehicle_clears=True,
    )
    states = {
        "icv": SimpleNamespace(
            vehicle_type="ICV",
            inside_target_junction=False,
            speed=0.0,
            distance_to_stop_line=0.8,
        ),
        "hdv_priority": SimpleNamespace(
            vehicle_type="HDV",
            inside_target_junction=False,
            speed=0.0,
            distance_to_stop_line=0.1,
        ),
    }
    relations = _NativeHDVPriorityRelations(
        icv_yield_pairs=frozenset({("hdv_priority", "icv"), ("hdv_internal", "icv")}),
        observed_icv_link_ids=frozenset({"icv"}),
        explicitly_open_icv_ids=frozenset({"icv"}),
    )

    annotated, pairs = _explicit_open_service_ready_soft_hdv_windows(
        (rolling, internal),
        states=states,
        native_priority=relations,
        active_icv_ids=frozenset({"icv"}),
        maximum_icv_speed_mps=0.5,
        maximum_icv_stopline_distance_m=1.5,
    )

    assert pairs == frozenset({("hdv_priority", "icv")})
    assert annotated[0].nonblocking_vehicle_ids == frozenset({"icv"})
    assert not annotated[1].nonblocking_vehicle_ids

    moving_hdv_states = {
        **states,
        "hdv_priority": SimpleNamespace(
            vehicle_type="HDV",
            inside_target_junction=False,
            speed=13.8,
            distance_to_stop_line=6.5,
        ),
    }
    blocked, pairs = _explicit_open_service_ready_soft_hdv_windows(
        (rolling,),
        states=moving_hdv_states,
        native_priority=relations,
        active_icv_ids=frozenset({"icv"}),
        maximum_icv_speed_mps=0.5,
        maximum_icv_stopline_distance_m=1.5,
    )
    assert not pairs
    assert not blocked[0].nonblocking_vehicle_ids
    verified, pairs = _explicit_open_service_ready_soft_hdv_windows(
        (rolling,),
        states=moving_hdv_states,
        native_priority=relations,
        active_icv_ids=frozenset({"icv"}),
        maximum_icv_speed_mps=0.5,
        maximum_icv_stopline_distance_m=1.5,
        verified_moving_hdv_response_pairs={("hdv_priority", "icv")},
    )
    assert pairs == frozenset({("hdv_priority", "icv")})
    assert verified[0].nonblocking_vehicle_ids == frozenset({"icv"})

    closed, pairs = _explicit_open_service_ready_soft_hdv_windows(
        (rolling,),
        states=states,
        native_priority=replace(relations, explicitly_open_icv_ids=frozenset()),
        active_icv_ids=frozenset({"icv"}),
        maximum_icv_speed_mps=0.5,
        maximum_icv_stopline_distance_m=1.5,
    )
    assert not pairs
    assert not closed[0].nonblocking_vehicle_ids

    moving_icv = {"icv": SimpleNamespace(**{**vars(states["icv"]), "speed": 0.6})}
    unchanged, pairs = _explicit_open_service_ready_soft_hdv_windows(
        (rolling,),
        states=moving_icv,
        native_priority=relations,
        active_icv_ids=frozenset({"icv"}),
        maximum_icv_speed_mps=0.5,
        maximum_icv_stopline_distance_m=1.5,
    )
    assert not pairs
    assert not unchanged[0].nonblocking_vehicle_ids


def test_v93_starvation_handoff_requires_observed_stopped_repeated_failure() -> None:
    request = replace(
        _request("icv", "N_L", "north_left"),
        distance_to_stop_line=4.0,
        speed=0.1,
        waiting_time=6.2,
    )
    state = SimpleNamespace(
        vehicle_type="ICV",
        inside_target_junction=False,
        speed=0.1,
        waiting_time=6.2,
        distance_to_stop_line=4.0,
    )
    open_relation = _NativeHDVPriorityRelations(
        observed_icv_link_ids=frozenset({"icv"}),
        explicitly_open_icv_ids=frozenset({"icv"}),
    )
    common = dict(
        requests=(request,),
        states={"icv": state},
        rollback_count_by_vehicle={"icv": 3},
        existing_native_vehicle_ids=frozenset(),
        minimum_waiting_time_seconds=6.0,
        minimum_rollback_count=3,
        maximum_speed_mps=0.5,
        maximum_stopline_distance_m=6.5,
    )

    assert _starvation_native_handoff_candidate_ids(
        native_priority=open_relation,
        **common,
    ) == frozenset({"icv"})
    assert _starvation_native_handoff_candidate_ids(
        native_priority=replace(open_relation, explicitly_open_icv_ids=frozenset()),
        **common,
    ) == frozenset({"icv"})
    assert not _starvation_native_handoff_candidate_ids(
        native_priority=replace(open_relation, observed_icv_link_ids=frozenset()),
        **common,
    )
    assert not _starvation_native_handoff_candidate_ids(
        native_priority=open_relation,
        **{**common, "rollback_count_by_vehicle": {"icv": 2}},
    )


def test_v83_explicit_open_gap_uses_transaction_boundary_not_fixed_stop_band() -> None:
    rolling = ReservationWindow(
        vehicle_id="hdv_priority",
        movement_id="S_S",
        lane_id="south",
        entry_time=8.0,
        exit_time=14.5,
        natural_entry_time=8.0,
        source="sumo_native_hdv_approach_prediction",
    )
    relations = _NativeHDVPriorityRelations(
        icv_yield_pairs=frozenset({("hdv_priority", "icv")}),
        observed_icv_link_ids=frozenset({"icv"}),
        explicitly_open_icv_ids=frozenset({"icv"}),
        explicitly_clear_icv_ids=frozenset({"icv"}),
    )
    stopped_outside_legacy_band = SimpleNamespace(
        vehicle_type="ICV",
        inside_target_junction=False,
        speed=0.0,
        distance_to_stop_line=7.35,
    )

    annotated, pairs = _explicit_open_service_ready_soft_hdv_windows(
        (rolling,),
        states={
            "icv": stopped_outside_legacy_band,
            "hdv_priority": SimpleNamespace(
                vehicle_type="HDV",
                inside_target_junction=False,
                speed=0.0,
                distance_to_stop_line=0.1,
            ),
        },
        native_priority=relations,
        active_icv_ids=frozenset({"icv"}),
        maximum_icv_speed_mps=0.5,
        maximum_icv_stopline_distance_m=6.0,
        transaction_locked_icv_ids=frozenset({"icv"}),
        transaction_lock_distance_m=12.5,
    )

    assert pairs == frozenset({("hdv_priority", "icv")})
    assert annotated[0].nonblocking_vehicle_ids == frozenset({"icv"})

    moving_locked = SimpleNamespace(
        vehicle_type="ICV",
        movement_id="N_S",
        inside_target_junction=False,
        speed=2.75,
        distance_to_stop_line=5.76,
    )
    annotated, pairs = _explicit_open_service_ready_soft_hdv_windows(
        (rolling,),
        states={"icv": moving_locked},
        native_priority=relations,
        active_icv_ids=frozenset({"icv"}),
        maximum_icv_speed_mps=0.5,
        maximum_icv_stopline_distance_m=6.0,
        transaction_locked_icv_ids=frozenset({"icv"}),
        transaction_lock_distance_m=12.5,
    )
    assert not pairs
    assert not annotated[0].nonblocking_vehicle_ids

    left_turn, pairs = _explicit_open_service_ready_soft_hdv_windows(
        (rolling,),
        states={
            "icv": SimpleNamespace(**{**vars(moving_locked), "movement_id": "N_L"})
        },
        native_priority=relations,
        active_icv_ids=frozenset({"icv"}),
        maximum_icv_speed_mps=0.5,
        maximum_icv_stopline_distance_m=6.0,
        transaction_locked_icv_ids=frozenset({"icv"}),
        transaction_lock_distance_m=12.5,
    )
    assert not pairs
    assert not left_turn[0].nonblocking_vehicle_ids

    unlocked, pairs = _explicit_open_service_ready_soft_hdv_windows(
        (rolling,),
        states={"icv": stopped_outside_legacy_band},
        native_priority=relations,
        active_icv_ids=frozenset({"icv"}),
        maximum_icv_speed_mps=0.5,
        maximum_icv_stopline_distance_m=6.0,
        transaction_locked_icv_ids=frozenset(),
        transaction_lock_distance_m=12.5,
    )
    assert not pairs
    assert not unlocked[0].nonblocking_vehicle_ids


def test_v83_explicit_open_gap_preserves_irreversible_transaction_continuity() -> None:
    rolling = ReservationWindow(
        vehicle_id="hdv_priority",
        movement_id="E_S",
        lane_id="east",
        entry_time=5.0,
        exit_time=11.5,
        natural_entry_time=5.0,
        source="sumo_native_hdv_approach_prediction",
    )
    state = SimpleNamespace(
        vehicle_type="ICV",
        inside_target_junction=False,
        speed=6.8,
        distance_to_stop_line=4.6,
    )
    relations = _NativeHDVPriorityRelations(
        icv_yield_pairs=frozenset({("hdv_priority", "icv")}),
        observed_icv_link_ids=frozenset({"icv"}),
        explicitly_open_icv_ids=frozenset({"icv"}),
        explicitly_clear_icv_ids=frozenset({"icv"}),
    )

    annotated, pairs = _explicit_open_service_ready_soft_hdv_windows(
        (rolling,),
        states={
            "icv": state,
            "hdv_priority": SimpleNamespace(
                vehicle_type="HDV",
                inside_target_junction=False,
                speed=0.0,
                distance_to_stop_line=0.1,
            ),
        },
        native_priority=relations,
        active_icv_ids=frozenset({"icv"}),
        maximum_icv_speed_mps=0.5,
        maximum_icv_stopline_distance_m=6.0,
        transaction_locked_icv_ids=frozenset({"icv"}),
        transaction_lock_distance_m=12.5,
        comfortable_deceleration_mps2=2.8,
    )

    assert pairs == frozenset({("hdv_priority", "icv")})
    assert annotated[0].nonblocking_vehicle_ids == frozenset({"icv"})


def test_v80_explicit_open_stopped_foe_preserves_atomic_icv_handoff() -> None:
    stopped_foe = ReservationWindow(
        vehicle_id="hdv_stopped_foe",
        movement_id="S_S",
        lane_id="south",
        entry_time=207.6,
        exit_time=214.1,
        natural_entry_time=207.6,
        source="sumo_native_hdv_approach_prediction",
    )
    states = {
        "hdv_stopped_foe": SimpleNamespace(
            vehicle_type="HDV",
            inside_target_junction=False,
            speed=0.0,
            distance_to_stop_line=0.1,
        ),
        "icv": SimpleNamespace(
            vehicle_type="ICV",
            inside_target_junction=False,
            speed=0.0,
            distance_to_stop_line=0.8,
        ),
    }
    relations = _NativeHDVPriorityRelations(
        foe_pairs=frozenset({("hdv_stopped_foe", "icv")}),
        observed_icv_link_ids=frozenset({"icv"}),
        explicitly_open_icv_ids=frozenset({"icv"}),
    )
    kwargs = {
        "windows": (stopped_foe,),
        "states": states,
        "requests": (_request("icv", "N_L", "north"),),
        "native_priority": relations,
        "active_icv_ids": frozenset({"icv"}),
        "reservation_manager": _merge_manager(),
        "simulation_time": 207.4,
        "traversal_seconds": 6.5,
        "maximum_icv_acceleration_mps2": 2.6,
        "maximum_icv_entry_speed_mps": 13.89,
        "minimum_leading_hdv_pet_seconds": 1.5,
        "maximum_hdv_speed_mps": 0.15,
        "maximum_hdv_stopline_distance_m": 0.5,
        "maximum_icv_speed_mps": 0.5,
        "maximum_icv_stopline_distance_m": 1.5,
    }

    annotated, pairs, continuity_pairs = (
        _conditionally_nonblocking_verified_native_gap_windows(**kwargs)
    )
    expected = frozenset({("hdv_stopped_foe", "icv")})
    assert pairs == expected
    assert not continuity_pairs
    assert annotated[0].nonblocking_vehicle_ids == frozenset({"icv"})

    annotated, pairs, continuity_pairs = (
        _conditionally_nonblocking_verified_native_gap_windows(
            **kwargs,
            transaction_ready_icv_ids=frozenset({"icv"}),
        )
    )
    assert pairs == expected
    assert continuity_pairs == expected
    assert annotated[0].nonblocking_vehicle_ids == frozenset({"icv"})

    moving_states = {
        **states,
        "hdv_stopped_foe": SimpleNamespace(
            **{**vars(states["hdv_stopped_foe"]), "speed": 0.2}
        ),
    }
    annotated, pairs, continuity_pairs = (
        _conditionally_nonblocking_verified_native_gap_windows(
            **{**kwargs, "states": moving_states},
            transaction_ready_icv_ids=frozenset({"icv"}),
        )
    )
    assert not pairs
    assert not continuity_pairs
    assert not annotated[0].nonblocking_vehicle_ids


def test_v64_open_link_alone_cannot_resolve_unsafe_moving_priority_window() -> None:
    priority = ReservationWindow(
        vehicle_id="hdv_priority",
        movement_id="S_S",
        lane_id="south",
        entry_time=8.0,
        exit_time=14.5,
        natural_entry_time=8.0,
        source="sumo_native_hdv_approach_prediction",
    )
    states = {
        "hdv_priority": SimpleNamespace(
            vehicle_type="HDV",
            inside_target_junction=False,
            speed=8.0,
            distance_to_stop_line=25.0,
        ),
        "icv": SimpleNamespace(
            vehicle_type="ICV",
            inside_target_junction=False,
            speed=0.0,
            distance_to_stop_line=0.8,
        ),
    }
    relations = _NativeHDVPriorityRelations(
        exact_icv_yield_pairs=frozenset({("hdv_priority", "icv")}),
        observed_icv_link_ids=frozenset({"icv"}),
        explicitly_open_icv_ids=frozenset({"icv"}),
    )

    annotated, pairs, continuity_pairs = (
        _conditionally_nonblocking_verified_native_gap_windows(
            (priority,),
            states=states,
            requests=(_request("icv", "E_S", "east"),),
            native_priority=relations,
            active_icv_ids=frozenset({"icv"}),
            reservation_manager=_merge_manager(),
            simulation_time=0.0,
            traversal_seconds=6.5,
            maximum_icv_acceleration_mps2=2.6,
            maximum_icv_entry_speed_mps=13.89,
            minimum_leading_hdv_pet_seconds=1.5,
            maximum_hdv_speed_mps=0.15,
            maximum_hdv_stopline_distance_m=0.5,
            maximum_icv_speed_mps=0.5,
            maximum_icv_stopline_distance_m=1.5,
        )
    )

    assert not pairs
    assert not continuity_pairs
    assert not annotated[0].nonblocking_vehicle_ids


def test_v64_verified_open_gap_covers_complete_low_speed_release_band() -> None:
    priority = ReservationWindow(
        vehicle_id="hdv_priority",
        movement_id="S_S",
        lane_id="south",
        entry_time=11.0,
        exit_time=17.5,
        natural_entry_time=11.0,
        source="sumo_native_hdv_approach_prediction",
    )
    states = {
        "hdv_priority": SimpleNamespace(
            vehicle_type="HDV",
            inside_target_junction=False,
            speed=8.0,
            distance_to_stop_line=25.0,
        ),
        "icv": SimpleNamespace(
            vehicle_type="ICV",
            inside_target_junction=False,
            speed=0.2,
            distance_to_stop_line=5.8,
        ),
    }
    relations = _NativeHDVPriorityRelations(
        exact_icv_yield_pairs=frozenset({("hdv_priority", "icv")}),
        observed_icv_link_ids=frozenset({"icv"}),
        explicitly_open_icv_ids=frozenset({"icv"}),
    )

    annotated, pairs, continuity_pairs = (
        _conditionally_nonblocking_verified_native_gap_windows(
            (priority,),
            states=states,
            requests=(_request("icv", "E_S", "east"),),
            native_priority=relations,
            active_icv_ids=frozenset({"icv"}),
            reservation_manager=_merge_manager(),
            simulation_time=0.0,
            traversal_seconds=6.5,
            maximum_icv_acceleration_mps2=2.6,
            maximum_icv_entry_speed_mps=13.89,
            minimum_leading_hdv_pet_seconds=1.5,
            maximum_hdv_speed_mps=0.15,
            maximum_hdv_stopline_distance_m=0.5,
            maximum_icv_speed_mps=0.5,
            maximum_icv_stopline_distance_m=6.0,
        )
    )

    assert pairs == frozenset({("hdv_priority", "icv")})
    assert not continuity_pairs
    assert annotated[0].nonblocking_vehicle_ids == frozenset({"icv"})


def test_v88_verified_open_gap_preserves_nearby_rolling_icv_motion() -> None:
    priority = ReservationWindow(
        vehicle_id="hdv_priority",
        movement_id="S_S",
        lane_id="south",
        entry_time=20.0,
        exit_time=26.5,
        natural_entry_time=20.0,
        source="sumo_native_hdv_approach_prediction",
        predicted_entry_speed_mps=8.0,
    )
    rolling_icv = SimpleNamespace(
        vehicle_type="ICV",
        inside_target_junction=False,
        speed=5.56,
        distance_to_stop_line=5.74,
    )
    relations = _NativeHDVPriorityRelations(
        exact_icv_yield_pairs=frozenset({("hdv_priority", "icv")}),
        observed_icv_link_ids=frozenset({"icv"}),
        explicitly_open_icv_ids=frozenset({"icv"}),
    )
    kwargs = {
        "windows": (priority,),
        "states": {
            "hdv_priority": SimpleNamespace(
                vehicle_type="HDV",
                inside_target_junction=False,
                speed=8.0,
                distance_to_stop_line=25.0,
            ),
            "icv": rolling_icv,
        },
        "requests": (_request("icv", "E_S", "east"),),
        "native_priority": relations,
        "active_icv_ids": frozenset({"icv"}),
        "reservation_manager": _merge_manager(),
        "simulation_time": 0.0,
        "traversal_seconds": 6.5,
        "maximum_icv_acceleration_mps2": 2.6,
        "maximum_icv_entry_speed_mps": 13.89,
        "minimum_leading_hdv_pet_seconds": 1.5,
        "maximum_hdv_speed_mps": 0.15,
        "maximum_hdv_stopline_distance_m": 0.5,
        "maximum_icv_speed_mps": 0.5,
        "maximum_icv_stopline_distance_m": 6.0,
    }

    annotated, pairs, continuity_pairs = (
        _conditionally_nonblocking_verified_native_gap_windows(**kwargs)
    )

    assert pairs == frozenset({("hdv_priority", "icv")})
    assert not continuity_pairs
    assert annotated[0].nonblocking_vehicle_ids == frozenset({"icv"})

    farther = SimpleNamespace(**{**vars(rolling_icv), "distance_to_stop_line": 6.1})
    unchanged, pairs, _ = _conditionally_nonblocking_verified_native_gap_windows(
        **{**kwargs, "states": {**kwargs["states"], "icv": farther}}
    )
    assert not pairs
    assert not unchanged[0].nonblocking_vehicle_ids


def test_v39_explicit_open_icv_gap_applies_to_observed_dynamic_foe() -> None:
    blocker = ReservationWindow(
        vehicle_id="hdv",
        movement_id="S_S",
        lane_id="south",
        entry_time=9.0,
        exit_time=15.5,
        natural_entry_time=9.0,
        source="sumo_native_hdv_approach_prediction",
    )
    states = {
        "hdv": SimpleNamespace(
            vehicle_type="HDV",
            inside_target_junction=False,
            speed=8.0,
            distance_to_stop_line=25.0,
        ),
        "icv": SimpleNamespace(
            vehicle_type="ICV",
            inside_target_junction=False,
            speed=0.0,
            distance_to_stop_line=0.8,
        ),
    }
    relations = _NativeHDVPriorityRelations(
        foe_pairs=frozenset({("hdv", "icv")}),
        explicitly_open_icv_ids=frozenset({"icv"}),
    )

    annotated, pairs, continuity_pairs = (
        _conditionally_nonblocking_verified_native_gap_windows(
            (blocker,),
            states=states,
            requests=(_request("icv", "E_S", "east"),),
            native_priority=relations,
            active_icv_ids=frozenset({"icv"}),
            reservation_manager=_merge_manager(),
            simulation_time=0.0,
            traversal_seconds=6.5,
            maximum_icv_acceleration_mps2=2.6,
            maximum_icv_entry_speed_mps=13.89,
            minimum_leading_hdv_pet_seconds=1.5,
            maximum_hdv_speed_mps=0.15,
            maximum_hdv_stopline_distance_m=0.5,
            maximum_icv_speed_mps=0.5,
            maximum_icv_stopline_distance_m=1.5,
        )
    )

    assert pairs == frozenset({("hdv", "icv")})
    assert not continuity_pairs
    assert annotated[0].nonblocking_vehicle_ids == frozenset({"icv"})


def test_v39_stopped_hdv_handoff_requires_explicit_closed_link_evidence() -> None:
    class _VehicleAPI:
        def getJunctionFoes(self, vehicle_id: str, _distance: float):
            if vehicle_id == "icv":
                return (("hdv", 0, 0, 0, 0, "", "", True, False),)
            return (("icv", 0, 0, 0, 0, "", "", False, True),)

        def getNextLinks(self, vehicle_id: str):
            assert vehicle_id == "hdv"
            return (("lane", "via", True, False),)

    states = {
        "icv": SimpleNamespace(vehicle_type="ICV", inside_target_junction=False),
        "hdv": SimpleNamespace(vehicle_type="HDV", inside_target_junction=False),
    }

    relations = _sumo_native_hdv_priority_relations(
        SimpleNamespace(vehicle=_VehicleAPI()),
        states=states,
        detection_distance_m=100.0,
    )

    assert relations.exact_icv_yield_pairs == frozenset({("hdv", "icv")})
    assert relations.observed_hdv_link_ids == frozenset({"hdv"})
    assert relations.explicitly_closed_hdv_ids == frozenset({"hdv"})


def test_v39_next_link_status_decodes_real_libsumo_field_order() -> None:
    class _VehicleAPI:
        @staticmethod
        def getNextLinks(_vehicle_id: str):
            # libsumo/TraCI decoder order: lane, priority, open, foe, via, ...
            return (("lane", True, False, True, ":internal", "m", "l", 8.0),)

    status = _sumo_next_link_status(
        SimpleNamespace(vehicle=_VehicleAPI()),
        "vehicle",
    )

    assert status == (False, True)


def test_v39_native_priority_records_explicit_icv_link_open_state() -> None:
    class _VehicleAPI:
        def getJunctionFoes(self, vehicle_id: str, _distance: float):
            if vehicle_id == "icv":
                return (("hdv", 0, 0, 0, 0, "", "", True, False),)
            return (("icv", 0, 0, 0, 0, "", "", False, True),)

        def getNextLinks(self, vehicle_id: str):
            return (("lane", "via", True, vehicle_id == "icv", False),)

    states = {
        "icv": SimpleNamespace(vehicle_type="ICV", inside_target_junction=False),
        "hdv": SimpleNamespace(vehicle_type="HDV", inside_target_junction=False),
    }

    relations = _sumo_native_hdv_priority_relations(
        SimpleNamespace(vehicle=_VehicleAPI()),
        states=states,
        detection_distance_m=100.0,
    )

    assert relations.observed_icv_link_ids == frozenset({"icv"})
    assert relations.explicitly_open_icv_ids == frozenset({"icv"})
    assert relations.explicitly_clear_icv_ids == frozenset({"icv"})
    assert relations.explicitly_closed_hdv_ids == frozenset({"hdv"})

    class _FoeVehicleAPI(_VehicleAPI):
        def getNextLinks(self, vehicle_id: str):
            return (("lane", "via", True, vehicle_id == "icv", vehicle_id == "icv"),)

    with_foe = _sumo_native_hdv_priority_relations(
        SimpleNamespace(vehicle=_FoeVehicleAPI()),
        states=states,
        detection_distance_m=100.0,
    )
    assert with_foe.explicitly_open_icv_ids == frozenset({"icv"})
    assert not with_foe.explicitly_clear_icv_ids


def test_v39_internal_safe_slot_approaches_under_native_authority() -> None:
    manager = _manager()
    ego = PreparedResidualPassage(
        vehicle_id="ego",
        movement_id="E_S",
        lane_id="east",
        entry_time=10.0,
        exit_time=16.5,
        target_entry_speed_mps=8.0,
        efss_earliest_entry_time=10.0,
        physical_earliest_entry_time=9.0,
        requested_delay_seconds=0.0,
        decoder_shift_seconds=0.0,
        service_priority=0.8,
    )
    predecessor = PreparedResidualPassage(
        vehicle_id="predecessor",
        movement_id="S_S",
        lane_id="south",
        entry_time=0.0,
        exit_time=7.0,
        target_entry_speed_mps=8.0,
        efss_earliest_entry_time=0.0,
        physical_earliest_entry_time=0.0,
        requested_delay_seconds=0.0,
        decoder_shift_seconds=0.0,
        service_priority=0.8,
    )
    ego_state = SimpleNamespace(
        vehicle_id="ego",
        movement_id="E_S",
        distance_to_stop_line=1.0,
        speed=5.0,
        inside_target_junction=False,
    )
    predecessor_state = SimpleNamespace(
        vehicle_id="predecessor",
        movement_id="S_S",
        distance_to_stop_line=None,
        speed=5.0,
        inside_target_junction=True,
    )
    controller = object.__new__(V39ModelDrivenController)
    controller.reservation_manager = manager
    controller.state_by_vehicle = {
        "ego": ego_state,
        "predecessor": predecessor_state,
    }
    controller._accepted_passages = {
        "ego": ego,
        "predecessor": predecessor,
    }
    controller._latest_fixed_windows = ()
    controller._latest_native_hdv_yield_pairs = frozenset()

    # The time-separated ST plan is not an immediate TTC event. The separate
    # priority-override gate retains SUMO's native authority while the
    # predecessor is still physically inside.
    assert controller._live_conflict_time_gap(ego_state, ego, 9.8) is None

    controller._accepted_passages = {"ego": ego}
    measured_predecessor = ReservationWindow(
        vehicle_id="predecessor",
        movement_id="S_S",
        lane_id="south",
        entry_time=9.0,
        exit_time=12.0,
        natural_entry_time=9.0,
        source="measured_conflict_interval",
        occupancy_is_conflict_interval=True,
    )
    controller._latest_soft_hdv_windows = (measured_predecessor,)
    assert controller._live_conflict_time_gap(ego_state, ego, 9.8) == 0.0

    controller._latest_soft_hdv_windows = (
        replace(
            measured_predecessor,
            nonblocking_vehicle_ids=frozenset({"ego"}),
        ),
    )
    assert controller._live_conflict_time_gap(ego_state, ego, 9.8) is None


def test_v39_internal_occupancy_forbids_priority_override_until_measured_clear() -> (
    None
):
    manager = _manager()
    ego = PreparedResidualPassage(
        vehicle_id="ego",
        movement_id="E_S",
        lane_id="east",
        entry_time=10.0,
        exit_time=16.5,
        target_entry_speed_mps=8.0,
        efss_earliest_entry_time=10.0,
        physical_earliest_entry_time=9.0,
        requested_delay_seconds=0.0,
        decoder_shift_seconds=0.0,
        service_priority=0.8,
    )
    predecessor = ReservationWindow(
        vehicle_id="predecessor",
        movement_id="S_S",
        lane_id="south",
        entry_time=0.0,
        exit_time=7.0,
        natural_entry_time=0.0,
        source="measured_conflict_interval",
        occupancy_is_conflict_interval=True,
    )
    states = {
        "ego": SimpleNamespace(inside_target_junction=False),
        "predecessor": SimpleNamespace(inside_target_junction=True),
    }

    unresolved = _unresolved_internal_conflicting_vehicle_ids(
        ego,
        (predecessor,),
        state_by_vehicle=states,
        reservation_manager=manager,
    )

    assert unresolved == frozenset({"predecessor"})
    assert not _unresolved_internal_conflicting_vehicle_ids(
        ego,
        (predecessor,),
        state_by_vehicle=states,
        reservation_manager=manager,
        measured_cleared_pairs=frozenset({("predecessor", "ego")}),
    )
    assert not _reserved_slot_priority_override_allowed(
        vehicle_id="ego",
        passage=ego,
        simulation_time=9.8,
        control_interval=0.2,
        transaction_locked_vehicle_ids=frozenset({"ego"}),
        native_priority=_NativeHDVPriorityRelations(
            observed_icv_ids=frozenset({"ego"})
        ),
        hard_window_conflict=True,
        hard_window_conflicting_vehicle_ids=unresolved,
        atomically_resolved_hdv_ids=frozenset(),
    )

    measured_clear = replace(
        predecessor,
        nonblocking_vehicle_ids=frozenset({"ego"}),
    )
    assert not _unresolved_internal_conflicting_vehicle_ids(
        ego,
        (measured_clear,),
        state_by_vehicle=states,
        reservation_manager=manager,
    )


def test_v50_internal_geometry_releases_pair_after_conflict_point_pet() -> None:
    manager = SpatiotemporalReservationManager(
        {
            "matrix": {
                "N_L": {
                    "W_L": {
                        "conflict": True,
                        "geometry_evidence": {
                            "crossing_points": [
                                {
                                    "distance_from_stop_line_a_m": 11.867,
                                    "distance_from_stop_line_b_m": 33.019,
                                    "incoming_lanes_a": ["north_left"],
                                    "incoming_lanes_b": ["west_left"],
                                }
                            ]
                        },
                    }
                },
                "W_L": {"N_L": {"conflict": True}},
            }
        },
        ReservationConfig(
            minimum_pet=2.7,
            traversal_seconds=6.5,
            conflict_occupancy_seconds=1.5,
            conflict_point_path_distance_m=52.5,
        ),
    )
    ego = PreparedResidualPassage(
        vehicle_id="ego",
        movement_id="N_L",
        lane_id="north_left",
        entry_time=16.0,
        exit_time=22.5,
        target_entry_speed_mps=13.889,
        efss_earliest_entry_time=16.0,
        physical_earliest_entry_time=15.5,
        requested_delay_seconds=0.0,
        decoder_shift_seconds=0.0,
        service_priority=0.8,
    )
    internal = ReservationWindow(
        vehicle_id="hdv",
        movement_id="W_L",
        lane_id=":junction_west_left",
        geometry_lane_id="west_left",
        entry_time=10.2,
        exit_time=16.7,
        natural_entry_time=10.2,
        source="sumo_native_hdv_internal_geometry",
        blocks_until_vehicle_clears=True,
        predicted_entry_speed_mps=9.0,
    )
    states = {
        "ego": SimpleNamespace(inside_target_junction=False),
        "hdv": SimpleNamespace(inside_target_junction=True),
    }

    assert manager.windows_have_safe_pet(ego.as_window(), internal)
    assert not _unresolved_internal_conflicting_vehicle_ids(
        ego,
        (internal,),
        state_by_vehicle=states,
        reservation_manager=manager,
    )

    conservative = replace(internal, source="sumo_native_hdv")
    assert _unresolved_internal_conflicting_vehicle_ids(
        ego,
        (conservative,),
        state_by_vehicle=states,
        reservation_manager=manager,
    ) == frozenset({"hdv"})


def test_v39_live_ttc_does_not_brake_icv_with_verified_native_priority() -> None:
    manager = _manager()
    ego = PreparedResidualPassage(
        vehicle_id="icv",
        movement_id="E_S",
        lane_id="east",
        entry_time=10.0,
        exit_time=16.5,
        target_entry_speed_mps=8.0,
        efss_earliest_entry_time=10.0,
        physical_earliest_entry_time=9.0,
        requested_delay_seconds=0.0,
        decoder_shift_seconds=0.0,
        service_priority=0.8,
    )
    ego_state = SimpleNamespace(
        vehicle_id="icv",
        vehicle_type="ICV",
        movement_id="E_S",
        distance_to_stop_line=1.0,
        speed=5.0,
        inside_target_junction=False,
    )
    yielding_hdv = SimpleNamespace(
        vehicle_id="hdv",
        vehicle_type="HDV",
        movement_id="S_S",
        distance_to_stop_line=1.0,
        speed=5.0,
        inside_target_junction=False,
    )
    controller = object.__new__(V39ModelDrivenController)
    controller.reservation_manager = manager
    controller.state_by_vehicle = {"icv": ego_state, "hdv": yielding_hdv}
    controller._accepted_passages = {"icv": ego}
    controller._latest_fixed_windows = ()
    controller._latest_native_hdv_yield_pairs = frozenset({("hdv", "icv")})

    assert controller._live_conflict_time_gap(ego_state, ego, 9.8) is None

    yielding_hdv.inside_target_junction = True
    assert controller._live_conflict_time_gap(ego_state, ego, 9.8) == 0.0


def test_v107_live_ttc_does_not_deadlock_controlled_replan_yielder() -> None:
    manager = _manager()
    ego = PreparedResidualPassage(
        vehicle_id="priority_icv",
        movement_id="E_S",
        lane_id="east",
        entry_time=10.0,
        exit_time=16.5,
        target_entry_speed_mps=8.0,
        efss_earliest_entry_time=10.0,
        physical_earliest_entry_time=9.0,
        requested_delay_seconds=0.0,
        decoder_shift_seconds=0.0,
        service_priority=0.8,
    )
    ego_state = SimpleNamespace(
        vehicle_id="priority_icv",
        vehicle_type="ICV",
        movement_id="E_S",
        distance_to_stop_line=20.0,
        speed=10.0,
        inside_target_junction=False,
    )
    yielding_state = SimpleNamespace(
        vehicle_id="replan_yielder",
        vehicle_type="ICV",
        movement_id="S_S",
        distance_to_stop_line=25.0,
        speed=10.0,
        inside_target_junction=False,
    )
    controller = object.__new__(V39ModelDrivenController)
    controller.reservation_manager = manager
    controller.state_by_vehicle = {
        ego_state.vehicle_id: ego_state,
        yielding_state.vehicle_id: yielding_state,
    }
    controller._accepted_passages = {ego.vehicle_id: ego}
    controller._latest_fixed_windows = ()
    controller._latest_soft_hdv_windows = ()
    controller._latest_native_hdv_yield_pairs = frozenset()
    controller._replan_safe_approach_vehicle_ids = {yielding_state.vehicle_id}

    assert controller._live_conflict_time_gap(ego_state, ego, 9.8) is None
    assert controller._live_conflict_ids_by_vehicle[ego.vehicle_id] == ()

    controller._replan_safe_approach_vehicle_ids.clear()
    assert controller._live_conflict_time_gap(ego_state, ego, 9.8) == pytest.approx(
        0.5
    )
    yielding_state.inside_target_junction = True
    controller._replan_safe_approach_vehicle_ids.add(yielding_state.vehicle_id)
    assert controller._live_conflict_time_gap(ego_state, ego, 9.8) == 0.0


def test_v39_live_ttc_ignores_vehicle_that_already_reached_outgoing_edge() -> None:
    manager = _manager()
    ego = PreparedResidualPassage(
        vehicle_id="icv",
        movement_id="E_S",
        lane_id="east",
        entry_time=10.0,
        exit_time=16.5,
        target_entry_speed_mps=8.0,
        efss_earliest_entry_time=10.0,
        physical_earliest_entry_time=9.0,
        requested_delay_seconds=0.0,
        decoder_shift_seconds=0.0,
        service_priority=0.8,
    )
    ego_state = SimpleNamespace(
        vehicle_id="icv",
        vehicle_type="ICV",
        movement_id="E_S",
        edge_id="east_in",
        distance_to_stop_line=0.1,
        speed=0.0,
        inside_target_junction=False,
    )
    cleared_hdv = SimpleNamespace(
        vehicle_id="hdv_cleared",
        vehicle_type="HDV",
        movement_id="S_S",
        edge_id="south_out",
        distance_to_stop_line=None,
        speed=12.0,
        inside_target_junction=False,
    )
    controller = object.__new__(V39ModelDrivenController)
    controller.reservation_manager = manager
    controller.movement_map = {"movements": ({"outgoing_edge": "south_out"},)}
    controller.state_by_vehicle = {"icv": ego_state, "hdv_cleared": cleared_hdv}
    controller._accepted_passages = {"icv": ego}
    controller._latest_fixed_windows = ()
    controller._latest_native_hdv_yield_pairs = frozenset()
    controller._passed_vehicle_ids = set()

    assert controller._live_conflict_time_gap(ego_state, ego, 9.8) is None
    assert controller._live_conflict_ids_by_vehicle["icv"] == ()
