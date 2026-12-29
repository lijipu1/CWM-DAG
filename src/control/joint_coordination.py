from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import AbstractSet, Any, Callable, Iterable, Mapping, Protocol, Sequence

import numpy as np

from src.control.spatiotemporal_reservation import (
    ReservationWindow,
    SpatiotemporalReservationManager,
)
from src.phase.icv_request import ICVRequest


JOINT_COORDINATION_SCHEMA = "roadside_joint_coordination_v1"
JOINT_CONTROL_SEMANTICS = (
    "joint_spatiotemporal_control_v25_emergency_icv_commitment_reprojection"
)
JOINT_INTENT_FIELDS = (
    "priority",
    "desired_arrival_offset",
    "target_speed_fraction",
    "flexibility",
)


@dataclass(frozen=True)
class JointCoordinationConfig:
    maximum_controlled_icvs: int = 32
    planning_horizon_seconds: float = 12.0
    projection_step_seconds: float = 0.1
    traversal_seconds: float = 6.5
    minimum_entry_speed_mps: float = 4.0
    maximum_entry_speed_mps: float = 13.89
    maximum_acceleration_mps2: float = 2.6
    comfortable_deceleration_mps2: float = 3.0
    control_interval_seconds: float = 0.2
    stopline_release_distance_m: float = 1.0
    stopped_restart_speed_threshold_mps: float = 0.1
    stopped_restart_position_tolerance_m: float = 0.1
    stopped_restart_minimum_terminal_speed_mps: float = 0.05
    maximum_stopped_restart_profile_seconds: float = 4.0
    stopped_restart_hdv_prediction_guard_seconds: float = 0.0
    service_order_protection_age_seconds: float = 4.0
    service_order_protection_distance_m: float = 3.0
    free_flow_earliest_arrival: bool = True
    conflict_point_profile_enabled: bool = False
    minimum_conflict_profile_speed_mps: float = 3.0
    maximum_conflict_profile_speed_mps: float = 5.0
    conflict_profile_speed_step_mps: float = 0.5
    minimum_rolling_profile_speed_mps: float = 0.5
    maximum_conflict_profile_delay_seconds: float = 8.0
    maximum_residual_slot_delay_seconds: float = 8.0
    minimum_conflict_profile_pet_seconds: float = 2.7
    minimum_hdv_conflict_profile_pet_seconds: float = 2.7
    minimum_leading_hdv_conflict_profile_pet_seconds: float = 2.7
    conflict_profile_quantization_guard_seconds: float = 0.0
    minimum_statutory_clearance_pet_seconds: float = 2.5

    def __post_init__(self) -> None:
        positive = (
            self.maximum_controlled_icvs,
            self.planning_horizon_seconds,
            self.projection_step_seconds,
            self.traversal_seconds,
            self.minimum_entry_speed_mps,
            self.maximum_entry_speed_mps,
            self.maximum_acceleration_mps2,
            self.comfortable_deceleration_mps2,
            self.control_interval_seconds,
            self.stopline_release_distance_m,
            self.stopped_restart_speed_threshold_mps,
            self.stopped_restart_minimum_terminal_speed_mps,
            self.maximum_stopped_restart_profile_seconds,
            self.service_order_protection_age_seconds,
            self.service_order_protection_distance_m,
        )
        if min(positive) <= 0:
            raise ValueError(
                "Joint coordination configuration values must be positive."
            )
        if (
            not math.isfinite(self.stopped_restart_hdv_prediction_guard_seconds)
            or self.stopped_restart_hdv_prediction_guard_seconds < 0.0
        ):
            raise ValueError(
                "Stopped-restart HDV prediction guard must be finite and non-negative."
            )
        if (
            not math.isfinite(self.stopped_restart_position_tolerance_m)
            or not 0.0 <= self.stopped_restart_position_tolerance_m <= 0.5
        ):
            raise ValueError(
                "Stopped-restart position tolerance must be finite and in [0, 0.5]."
            )
        if self.minimum_entry_speed_mps > self.maximum_entry_speed_mps:
            raise ValueError("minimum_entry_speed_mps exceeds maximum_entry_speed_mps.")
        profile_values = (
            self.minimum_conflict_profile_speed_mps,
            self.maximum_conflict_profile_speed_mps,
            self.conflict_profile_speed_step_mps,
            self.minimum_rolling_profile_speed_mps,
            self.maximum_conflict_profile_delay_seconds,
            self.maximum_residual_slot_delay_seconds,
            self.minimum_conflict_profile_pet_seconds,
            self.minimum_hdv_conflict_profile_pet_seconds,
            self.minimum_leading_hdv_conflict_profile_pet_seconds,
            self.minimum_statutory_clearance_pet_seconds,
        )
        if min(profile_values) <= 0.0:
            raise ValueError("Conflict-point profile bounds must be positive.")
        if (
            not math.isfinite(self.conflict_profile_quantization_guard_seconds)
            or self.conflict_profile_quantization_guard_seconds < 0.0
        ):
            raise ValueError(
                "Conflict-profile quantization guard must be finite and non-negative."
            )
        if (
            self.minimum_conflict_profile_speed_mps
            > self.maximum_conflict_profile_speed_mps
            or self.maximum_conflict_profile_speed_mps > self.maximum_entry_speed_mps
            or self.minimum_rolling_profile_speed_mps
            > self.minimum_conflict_profile_speed_mps
        ):
            raise ValueError("Conflict-point profile speed bounds are inconsistent.")
        if (
            self.minimum_hdv_conflict_profile_pet_seconds
            < self.minimum_conflict_profile_pet_seconds
        ):
            raise ValueError(
                "HDV conflict-profile PET must not be below the profile hard floor."
            )
        if (
            self.minimum_leading_hdv_conflict_profile_pet_seconds
            < self.minimum_conflict_profile_pet_seconds
            or self.minimum_leading_hdv_conflict_profile_pet_seconds
            > self.minimum_hdv_conflict_profile_pet_seconds
        ):
            raise ValueError(
                "Leading-HDV profile PET must lie between the hard floor and "
                "the conservative HDV follower margin."
            )


@dataclass(frozen=True)
class VehiclePassageIntent:
    vehicle_id: str
    priority: float
    desired_arrival_time: float
    target_crossing_speed: float
    flexibility: float = 0.5

    def __post_init__(self) -> None:
        if not self.vehicle_id:
            raise ValueError("Joint intent vehicle_id must be non-empty.")
        values = (
            self.priority,
            self.desired_arrival_time,
            self.target_crossing_speed,
            self.flexibility,
        )
        if not all(math.isfinite(value) for value in values):
            raise ValueError("Joint intent values must be finite.")
        if not 0.0 <= self.priority <= 1.0:
            raise ValueError("Joint intent priority must be in [0, 1].")
        if self.desired_arrival_time < 0.0:
            raise ValueError("Joint desired_arrival_time must be non-negative.")
        if self.target_crossing_speed < 0.0:
            raise ValueError("Joint target_crossing_speed must be non-negative.")
        if not 0.0 <= self.flexibility <= 1.0:
            raise ValueError("Joint intent flexibility must be in [0, 1].")


@dataclass(frozen=True)
class JointCoordinationAction:
    simulation_time: float
    intents: tuple[VehiclePassageIntent, ...]
    source: str
    schema_version: str = JOINT_COORDINATION_SCHEMA

    def __post_init__(self) -> None:
        if self.schema_version != JOINT_COORDINATION_SCHEMA:
            raise ValueError("Unsupported joint coordination action schema.")
        if not math.isfinite(self.simulation_time) or self.simulation_time < 0.0:
            raise ValueError("Joint action simulation_time is invalid.")
        ids = [intent.vehicle_id for intent in self.intents]
        if len(ids) != len(set(ids)):
            raise ValueError("Joint action contains duplicate vehicle intents.")
        if not self.source:
            raise ValueError("Joint action source must be non-empty.")


@dataclass(frozen=True)
class CoordinatedVehiclePassage:
    vehicle_id: str
    movement_id: str
    lane_id: str
    target_stopline_time: float
    target_crossing_speed: float
    earliest_arrival_time: float
    latest_no_stop_arrival_time: float | None
    requires_stop: bool
    priority: float
    projection_delay_seconds: float
    source: str = "joint_coordination_projection"
    predicted_stopline_speed: float | None = None
    predicted_stopline_delay_seconds: float = 0.0
    scheduled_arrival_delay_seconds: float = 0.0
    free_flow_earliest_arrival: bool = False
    conflict_profile_speed_cap_mps: float | None = None
    conflict_profile_control_distance_m: float = 0.0
    conflict_profile_predecessor_ids: tuple[str, ...] = ()
    conflict_profile_minimum_pet_seconds: float | None = None
    conflict_profile_successor_ids: tuple[str, ...] = ()
    conflict_profile_successor_minimum_pet_seconds: float | None = None
    conflict_profile_fallback_entry_time: float | None = None

    def as_window(self, traversal_seconds: float) -> ReservationWindow:
        return ReservationWindow(
            vehicle_id=self.vehicle_id,
            movement_id=self.movement_id,
            entry_time=self.target_stopline_time,
            exit_time=self.target_stopline_time + traversal_seconds,
            natural_entry_time=self.earliest_arrival_time,
            source=self.source,
            lane_id=self.lane_id,
            predicted_entry_speed_mps=self.predicted_stopline_speed,
            predicted_entry_delay_seconds=(self.predicted_stopline_delay_seconds),
            conflict_profile_speed_cap_mps=self.conflict_profile_speed_cap_mps,
            conflict_profile_control_distance_m=(
                self.conflict_profile_control_distance_m
            ),
            conflict_profile_predecessor_ids=(self.conflict_profile_predecessor_ids),
            conflict_profile_minimum_pet_seconds=(
                self.conflict_profile_minimum_pet_seconds
            ),
            conflict_profile_successor_ids=(self.conflict_profile_successor_ids),
            conflict_profile_successor_minimum_pet_seconds=(
                self.conflict_profile_successor_minimum_pet_seconds
            ),
        )


@dataclass(frozen=True)
class _ConflictPointSpeedProfile:
    entry_time: float
    entry_speed_mps: float
    speed_cap_mps: float
    control_distance_m: float
    predecessor_ids: tuple[str, ...]
    minimum_pet_seconds: float
    successor_ids: tuple[str, ...]
    successor_minimum_pet_seconds: float


@dataclass(frozen=True)
class PairwiseConflictSchedule:
    first_vehicle_id: str
    second_vehicle_id: str
    first_interval: tuple[float, float]
    second_interval: tuple[float, float]
    pet_seconds: float


@dataclass(frozen=True)
class JointCoordinationPlan:
    simulation_time: float
    passages: tuple[CoordinatedVehiclePassage, ...]
    rejected_vehicle_ids: tuple[str, ...]
    conflict_schedule: tuple[PairwiseConflictSchedule, ...]
    all_hard_constraints_satisfied: bool
    no_stop_vehicle_count: int
    source: str
    schema_version: str = JOINT_COORDINATION_SCHEMA
    service_order_barrier_vehicle_ids: tuple[str, ...] = ()
    service_order_inversion_count: int = 0

    def passage_for(self, vehicle_id: str) -> CoordinatedVehiclePassage | None:
        return next(
            (passage for passage in self.passages if passage.vehicle_id == vehicle_id),
            None,
        )


def no_regret_takeover_rejection_reason(
    passage: CoordinatedVehiclePassage,
    *,
    allow_stopline_start: bool = False,
    original_target_time: float | None = None,
    delay_retime_count: int = 0,
    maximum_target_delay_seconds: float = 0.6,
    maximum_delay_retimes: int = 2,
) -> str | None:
    """Return why roadside longitudinal control should not take this ICV.

    The joint policy may still model and sequence the vehicle, but active
    longitudinal takeover is useful only while its slot is reachable without
    first stopping and while the rolling target remains stable. Returning the
    vehicle to SUMO in the other cases prevents a stale reservation from
    becoming an implicit red signal.
    """

    if maximum_target_delay_seconds < 0.0:
        raise ValueError("maximum_target_delay_seconds must be non-negative.")
    if maximum_delay_retimes < 0:
        raise ValueError("maximum_delay_retimes must be non-negative.")
    if allow_stopline_start:
        return None
    if passage.requires_stop or passage.latest_no_stop_arrival_time is None:
        return "joint_plan_requires_stop"
    if passage.target_stopline_time > passage.latest_no_stop_arrival_time + 1.0e-9:
        return "joint_target_outside_no_stop_envelope"
    if (
        original_target_time is not None
        and passage.target_stopline_time
        > original_target_time + maximum_target_delay_seconds + 1.0e-9
    ):
        return "joint_target_delay_budget_exhausted"
    if delay_retime_count >= maximum_delay_retimes:
        return "joint_delay_retime_budget_exhausted"
    return None


def temporary_joint_fallback_recovery_allowed(
    *,
    simulation_time: float,
    delegated_at: float,
    cooldown_seconds: float,
    request_active: bool,
    inside_target_junction: bool,
    physically_locked: bool,
) -> bool:
    """Return whether a native fallback may re-enter rolling coordination."""

    values = (simulation_time, delegated_at, cooldown_seconds)
    if not all(math.isfinite(value) for value in values):
        raise ValueError("Joint fallback recovery times must be finite.")
    if simulation_time < 0.0 or delegated_at < 0.0 or cooldown_seconds < 0.0:
        raise ValueError("Joint fallback recovery times must be non-negative.")
    return bool(
        request_active
        and not inside_target_junction
        and not physically_locked
        and simulation_time + 1.0e-9 >= delegated_at + cooldown_seconds
    )


def continuous_tracking_contract_satisfied(
    plan: JointCoordinationPlan | None,
    *,
    vehicle_id: str,
    simulation_time: float,
    observed_conflict_vehicle_ids: Iterable[str],
    hard_occupancy_vehicle_ids: AbstractSet[str],
) -> bool:
    """Return whether a no-stop plan still covers every observed conflict.

    This contract authorizes only approach-speed tracking. It never authorizes
    stop-line entry, which remains owned by the rolling TTC/PET safety gate.
    """

    if plan is None or not plan.all_hard_constraints_satisfied:
        return False
    passage = plan.passage_for(vehicle_id)
    if (
        passage is None
        or passage.requires_stop
        or passage.latest_no_stop_arrival_time is None
        or passage.target_stopline_time < simulation_time - 1.0e-9
        or passage.target_stopline_time > passage.latest_no_stop_arrival_time + 1.0e-9
    ):
        return False
    represented = set(hard_occupancy_vehicle_ids)
    represented.update(item.vehicle_id for item in plan.passages)
    return set(observed_conflict_vehicle_ids) <= represented


def risk_mitigating_tracking_contract_satisfied(
    plan: JointCoordinationPlan | None,
    *,
    vehicle_id: str,
    simulation_time: float,
    control_interval_seconds: float,
    current_speed_mps: float,
    target_speed_mps: float | None,
    observed_conflict_vehicle_ids: Iterable[str],
    hard_occupancy_vehicle_ids: AbstractSet[str],
) -> bool:
    """Allow a future-slot command only when it is strictly risk reducing.

    This contract is used after the live TTC/PET gate has closed entry.  It
    permits the already projected reservation target to start a smooth brake
    upstream instead of waiting for the last comfortable-stop boundary.  It
    never grants crossing authority and never permits an acceleration command.
    """

    values = (simulation_time, control_interval_seconds, current_speed_mps)
    if not all(math.isfinite(value) for value in values):
        raise ValueError("Risk-mitigating tracking values must be finite.")
    if min(values) < 0.0 or control_interval_seconds <= 0.0:
        raise ValueError("Risk-mitigating tracking values are out of range.")
    if target_speed_mps is None or not math.isfinite(target_speed_mps):
        return False
    if target_speed_mps < 0.0 or target_speed_mps > current_speed_mps + 1.0e-9:
        return False
    if plan is None or not plan.all_hard_constraints_satisfied:
        return False
    passage = plan.passage_for(vehicle_id)
    if (
        passage is None
        or passage.target_stopline_time
        <= simulation_time + control_interval_seconds + 1.0e-9
    ):
        return False
    represented = set(hard_occupancy_vehicle_ids)
    represented.update(item.vehicle_id for item in plan.passages)
    return set(observed_conflict_vehicle_ids) <= represented


def abortable_rolling_tracking_contract_satisfied(
    plan: JointCoordinationPlan | None,
    *,
    vehicle_id: str,
    simulation_time: float,
    control_interval_seconds: float,
    distance_to_stop_line_m: float,
    current_speed_mps: float,
    target_speed_mps: float | None,
    stop_line_buffer_m: float,
    comfortable_deceleration_mps2: float,
    observed_conflict_vehicle_ids: Iterable[str],
    hard_occupancy_vehicle_ids: AbstractSet[str],
) -> bool:
    """Allow one reversible rolling-tracking step behind a closed entry gate.

    The projected no-stop timeline may request a small acceleration while a
    live HDV gate remains closed.  This contract permits that single tracking
    step only when the vehicle can still react on the next control tick and
    stop comfortably outside the line.  Entry authority remains closed.
    """

    values = (
        simulation_time,
        control_interval_seconds,
        distance_to_stop_line_m,
        current_speed_mps,
        stop_line_buffer_m,
        comfortable_deceleration_mps2,
    )
    if not all(math.isfinite(value) for value in values):
        raise ValueError("Abortable rolling-tracking values must be finite.")
    if (
        simulation_time < 0.0
        or control_interval_seconds <= 0.0
        or distance_to_stop_line_m < 0.0
        or current_speed_mps < 0.0
        or stop_line_buffer_m < 0.0
        or comfortable_deceleration_mps2 <= 0.0
    ):
        raise ValueError("Abortable rolling-tracking values are out of range.")
    if target_speed_mps is None or not math.isfinite(target_speed_mps):
        return False
    if target_speed_mps <= current_speed_mps + 1.0e-9:
        return False
    if plan is None or not plan.all_hard_constraints_satisfied:
        return False
    passage = plan.passage_for(vehicle_id)
    if (
        passage is None
        or passage.requires_stop
        or passage.latest_no_stop_arrival_time is None
        or passage.target_stopline_time
        <= simulation_time + control_interval_seconds + 1.0e-9
        or passage.target_stopline_time > passage.latest_no_stop_arrival_time + 1.0e-9
    ):
        return False
    represented = set(hard_occupancy_vehicle_ids)
    represented.update(item.vehicle_id for item in plan.passages)
    if not set(observed_conflict_vehicle_ids) <= represented:
        return False

    next_distance = max(
        0.0,
        distance_to_stop_line_m
        - 0.5 * (current_speed_mps + target_speed_mps) * control_interval_seconds,
    )
    available_distance = (
        next_distance - stop_line_buffer_m
        if next_distance > stop_line_buffer_m
        else next_distance
    )
    next_reaction_distance = target_speed_mps * control_interval_seconds
    next_braking_distance = (
        target_speed_mps * target_speed_mps / (2.0 * comfortable_deceleration_mps2)
    )
    return bool(
        next_reaction_distance + next_braking_distance <= available_distance + 1.0e-9
    )


def next_tick_clearance_coast_contract_satisfied(
    plan: JointCoordinationPlan | None,
    *,
    vehicle_id: str,
    simulation_time: float,
    control_interval_seconds: float,
    distance_to_stop_line_m: float,
    current_speed_mps: float,
    requested_target_speed_mps: float | None,
    maximum_acceleration_mps2: float,
    observed_conflict_vehicle_ids: Iterable[str],
    hard_occupancies_by_id: Mapping[str, ReservationWindow],
) -> bool:
    """Permit nonaccelerating tracking as measured occupancies finish next tick.

    This is narrower than general rolling tracking: every observed foe must be
    an exact lane-resolved occupancy ending by the next control tick, while the
    ICV cannot physically reach the stop line during that tick.
    Entry authority remains closed and acceleration is clamped to current speed.
    """

    values = (
        simulation_time,
        control_interval_seconds,
        distance_to_stop_line_m,
        current_speed_mps,
        maximum_acceleration_mps2,
    )
    if not all(math.isfinite(value) for value in values):
        raise ValueError("Bounded-clearance coast values must be finite.")
    if (
        simulation_time < 0.0
        or control_interval_seconds <= 0.0
        or distance_to_stop_line_m < 0.0
        or current_speed_mps < 0.0
        or maximum_acceleration_mps2 <= 0.0
    ):
        raise ValueError("Bounded-clearance coast values are out of range.")
    if (
        requested_target_speed_mps is None
        or not math.isfinite(requested_target_speed_mps)
        or requested_target_speed_mps <= current_speed_mps + 1.0e-9
        or plan is None
        or not plan.all_hard_constraints_satisfied
    ):
        return False
    passage = plan.passage_for(vehicle_id)
    if (
        passage is None
        or passage.requires_stop
        or passage.target_stopline_time
        <= simulation_time + control_interval_seconds + 1.0e-9
    ):
        return False
    conflict_ids = set(observed_conflict_vehicle_ids)
    if not conflict_ids or not conflict_ids <= set(hard_occupancies_by_id):
        return False
    clearance_deadline = simulation_time + control_interval_seconds
    for conflict_id in conflict_ids:
        occupancy = hard_occupancies_by_id[conflict_id]
        if (
            not occupancy.geometry_lane_id
            or occupancy.blocks_until_vehicle_clears
            or occupancy.exit_time > clearance_deadline + 1.0e-9
        ):
            return False
    earliest_line_delay = startup_line_crossing_delay_seconds(
        distance_to_stop_line_m=distance_to_stop_line_m,
        speed_mps=current_speed_mps,
        acceleration_mps2=maximum_acceleration_mps2,
    )
    return earliest_line_delay > control_interval_seconds + 1.0e-9


def verified_clear_terminal_acceleration_target_speed(
    *,
    base_target_speed_mps: float | None,
    current_speed_mps: float,
    speed_limit_mps: float,
    maximum_acceleration_mps2: float,
    control_interval_seconds: float,
    simulation_time: float,
    reserved_entry_time: float | None,
    distance_to_stop_line_m: float,
    stop_line_buffer_m: float,
    crossing_authorized: bool,
    safety_allowed: bool,
    immediate_entry_safe: bool,
    exact_junction_foes_available: bool,
    native_priority_open: bool,
    reservation_slot_open: bool,
    observed_conflict_vehicle_ids: Iterable[str],
    conflict_profile_active: bool,
) -> float | None:
    """Remove a stale terminal speed cap only after a measured-clear release."""

    if base_target_speed_mps is None:
        return None
    values = (
        current_speed_mps,
        speed_limit_mps,
        maximum_acceleration_mps2,
        control_interval_seconds,
        simulation_time,
        distance_to_stop_line_m,
        stop_line_buffer_m,
    )
    if not all(math.isfinite(value) for value in values):
        raise ValueError("Terminal acceleration values must be finite.")
    if (
        current_speed_mps < 0.0
        or speed_limit_mps <= 0.0
        or maximum_acceleration_mps2 <= 0.0
        or control_interval_seconds <= 0.0
        or simulation_time < 0.0
        or distance_to_stop_line_m < 0.0
        or stop_line_buffer_m < 0.0
    ):
        raise ValueError("Terminal acceleration values are out of range.")
    if not math.isfinite(base_target_speed_mps) or base_target_speed_mps < 0.0:
        raise ValueError("Base terminal target speed must be finite and non-negative.")
    if reserved_entry_time is None or not math.isfinite(reserved_entry_time):
        return base_target_speed_mps
    release_verified = bool(
        crossing_authorized
        and safety_allowed
        and immediate_entry_safe
        and exact_junction_foes_available
        and native_priority_open
        and reservation_slot_open
        and not conflict_profile_active
        and not tuple(observed_conflict_vehicle_ids)
        and simulation_time + 1.0e-9 >= reserved_entry_time
        and distance_to_stop_line_m <= stop_line_buffer_m + 1.0e-9
    )
    if not release_verified:
        return base_target_speed_mps
    acceleration_limited_speed = (
        current_speed_mps + maximum_acceleration_mps2 * control_interval_seconds
    )
    return max(
        base_target_speed_mps,
        min(speed_limit_mps, acceleration_limited_speed),
    )


def conflict_profile_execution_contract_satisfied(
    plan: JointCoordinationPlan | None,
    *,
    vehicle_id: str,
    simulation_time: float,
    observed_physical_icv_ids: Iterable[str],
    hard_occupancy_vehicle_ids: AbstractSet[str],
    minimum_pet_seconds: float,
    observed_physical_hdv_ids: Iterable[str] = (),
    minimum_hdv_pet_seconds: float | None = None,
    committed_follower: bool = False,
) -> bool:
    """Verify a lane-resolved conflict-point follower contract.

    The ordinary live safety gate is deliberately movement-conservative.  It
    can therefore report a near-zero PET while two vehicles are separated at
    their actual shared conflict point.  This contract is the narrower proof
    used at the irreversible tracking boundary: every currently physical foe
    must be an explicit predecessor, represented in the hard projection, and
    scheduled to clear every shared point before the follower arrives. Mixed
    ICV/HDV pairs may retain the stricter native PET floor.
    """

    if (
        not math.isfinite(simulation_time)
        or simulation_time < 0.0
        or not math.isfinite(minimum_pet_seconds)
        or minimum_pet_seconds <= 0.0
        or (
            minimum_hdv_pet_seconds is not None
            and (
                not math.isfinite(minimum_hdv_pet_seconds)
                or minimum_hdv_pet_seconds <= 0.0
            )
        )
    ):
        raise ValueError("Conflict-profile execution bounds are invalid.")
    if plan is None or not plan.all_hard_constraints_satisfied:
        return False
    passage = plan.passage_for(vehicle_id)
    if (
        passage is None
        or passage.requires_stop
        or passage.latest_no_stop_arrival_time is None
        or (
            not committed_follower
            and passage.target_stopline_time < simulation_time - 1.0e-9
        )
        or passage.target_stopline_time > passage.latest_no_stop_arrival_time + 1.0e-9
        or passage.conflict_profile_speed_cap_mps is None
        or passage.conflict_profile_control_distance_m <= 0.0
        or not passage.conflict_profile_predecessor_ids
    ):
        return False

    observed_hdv = set(observed_physical_hdv_ids)
    observed = set(observed_physical_icv_ids) | observed_hdv
    predecessors = set(passage.conflict_profile_predecessor_ids)
    if not observed or not observed <= predecessors:
        return False
    represented = set(hard_occupancy_vehicle_ids)
    represented.update(item.vehicle_id for item in plan.passages)
    if not predecessors <= represented:
        return False

    for predecessor_id in predecessors:
        required_pet = (
            float(minimum_hdv_pet_seconds)
            if predecessor_id in observed_hdv and minimum_hdv_pet_seconds is not None
            else minimum_pet_seconds
        )
        pair_rows = tuple(
            row
            for row in plan.conflict_schedule
            if {row.first_vehicle_id, row.second_vehicle_id}
            == {vehicle_id, predecessor_id}
        )
        if not pair_rows:
            return False
        for row in pair_rows:
            if row.first_vehicle_id == vehicle_id:
                follower_interval = row.first_interval
                predecessor_interval = row.second_interval
            else:
                follower_interval = row.second_interval
                predecessor_interval = row.first_interval
            if follower_interval[0] + 1.0e-9 < predecessor_interval[1] + required_pet:
                return False
    return True


def staged_hdv_follower_schedule_contract_satisfied(
    plan: JointCoordinationPlan | None,
    *,
    vehicle_id: str,
    observed_hdv_ids: Iterable[str],
    hard_occupancy_vehicle_ids: AbstractSet[str],
    minimum_pet_seconds: float,
) -> bool:
    """Prove a stopped ICV follows every observed HDV at each shared point.

    The live SUMO safety context reports a movement-level PET, while the hard
    ST graph schedules concrete lane conflict points.  A completed staged stop
    may therefore prepare its launch transaction only when every live HDV foe
    is represented on the fixed side of that same graph and every pairwise row
    orders the ICV strictly after the HDV by the reviewed mixed-traffic PET.
    Missing vehicles or schedule rows fail closed.
    """

    if not math.isfinite(minimum_pet_seconds) or minimum_pet_seconds <= 0.0:
        raise ValueError("Staged follower PET must be finite and positive.")
    if plan is None or not plan.all_hard_constraints_satisfied:
        return False
    passage = plan.passage_for(vehicle_id)
    if passage is None or not passage.requires_stop:
        return False

    observed = {str(value) for value in observed_hdv_ids}
    if not observed or not observed <= set(hard_occupancy_vehicle_ids):
        return False
    for hdv_id in observed:
        pair_rows = tuple(
            row
            for row in plan.conflict_schedule
            if {row.first_vehicle_id, row.second_vehicle_id} == {vehicle_id, hdv_id}
        )
        if not pair_rows:
            return False
        for row in pair_rows:
            if row.first_vehicle_id == vehicle_id:
                follower_interval = row.first_interval
                predecessor_interval = row.second_interval
            else:
                follower_interval = row.second_interval
                predecessor_interval = row.first_interval
            if (
                follower_interval[0] + 1.0e-9
                < predecessor_interval[1] + minimum_pet_seconds
            ):
                return False
    return True


def live_joint_tracking_risk_requires_hold(
    *,
    exact_conflict_evidence: bool,
    has_physical_conflict: bool,
    ttc: float | None,
    pet: float | None,
    minimum_ttc: float,
    minimum_pet: float,
) -> bool:
    """Fail closed when live pair evidence contradicts a rolling plan.

    A future joint slot may guide an ICV toward the junction only while the
    realized pair trajectories remain compatible with the hard TTC/PET floor.
    This is an execution invariant, not a learned policy choice.
    """

    thresholds = (minimum_ttc, minimum_pet)
    if not all(math.isfinite(value) and value > 0.0 for value in thresholds):
        raise ValueError("Live joint tracking thresholds must be positive.")
    if ttc is not None and (not math.isfinite(ttc) or ttc < 0.0):
        raise ValueError("Live joint TTC must be finite and non-negative.")
    if pet is not None and (math.isnan(pet) or pet < 0.0):
        raise ValueError("Live joint PET must be non-negative.")
    if not exact_conflict_evidence:
        return False
    if not has_physical_conflict:
        return False
    if has_physical_conflict and ttc is None and pet is None:
        return True
    return bool(
        (ttc is not None and ttc + 1.0e-9 < minimum_ttc)
        or (pet is not None and pet + 1.0e-9 < minimum_pet)
    )


def startup_line_crossing_delay_seconds(
    *,
    distance_to_stop_line_m: float,
    speed_mps: float,
    acceleration_mps2: float,
) -> float:
    """Predict command-to-line delay for an immediately released stopped ICV."""

    values = (distance_to_stop_line_m, speed_mps, acceleration_mps2)
    if not all(math.isfinite(value) for value in values):
        raise ValueError("Startup line-crossing inputs must be finite.")
    if distance_to_stop_line_m < 0.0 or speed_mps < 0.0:
        raise ValueError("Startup distance and speed must be non-negative.")
    if acceleration_mps2 <= 0.0:
        raise ValueError("Startup acceleration must be positive.")
    if distance_to_stop_line_m <= 1.0e-9:
        return 0.0
    return (
        math.sqrt(
            speed_mps * speed_mps + 2.0 * acceleration_mps2 * distance_to_stop_line_m
        )
        - speed_mps
    ) / acceleration_mps2


def required_stop_staging_hold_required(
    passage: CoordinatedVehiclePassage,
    *,
    simulation_time: float,
    distance_to_stop_line_m: float,
    speed_mps: float,
    acceleration_mps2: float,
    release_lead_seconds: float,
    lookahead_seconds: float = 0.0,
) -> bool:
    """Keep a stop-required passage staged until its slot is reachable.

    A two-phase transaction may use one control interval of lookahead while
    preparing its immutable row. Commit and execution callers leave lookahead
    at zero, so the physical release boundary is unchanged.
    """

    values = (
        simulation_time,
        distance_to_stop_line_m,
        speed_mps,
        acceleration_mps2,
        release_lead_seconds,
        lookahead_seconds,
    )
    if not all(math.isfinite(value) for value in values):
        raise ValueError("Required-stop staging inputs must be finite.")
    if simulation_time < 0.0 or distance_to_stop_line_m < 0.0 or speed_mps < 0.0:
        raise ValueError("Required-stop staging state must be non-negative.")
    if (
        acceleration_mps2 <= 0.0
        or release_lead_seconds < 0.0
        or lookahead_seconds < 0.0
    ):
        raise ValueError("Required-stop staging bounds are invalid.")
    if not passage.requires_stop:
        return False
    startup_delay = startup_line_crossing_delay_seconds(
        distance_to_stop_line_m=distance_to_stop_line_m,
        speed_mps=speed_mps,
        acceleration_mps2=acceleration_mps2,
    )
    return bool(
        passage.target_stopline_time
        > simulation_time
        + startup_delay
        + release_lead_seconds
        + lookahead_seconds
        + 1.0e-9
    )


@dataclass(frozen=True)
class JointCoordinationContext:
    """Complete roadside context consumed by a joint-intent policy."""

    simulation_time: float
    requests: tuple[ICVRequest, ...]
    vehicle_states: tuple[Any, ...]
    fixed_occupancies: tuple[ReservationWindow, ...]
    previous_plan: JointCoordinationPlan | None
    vlm_guidance: Any | None = None
    scene_encoding: Any | None = None
    icv_slot_vehicle_ids: tuple[str | None, ...] = ()
    diffusion_risk: Mapping[str, Any] | None = None


class JointIntentProvider(Protocol):
    def select(self, context: JointCoordinationContext) -> JointCoordinationAction: ...


def projected_joint_action(
    proposed: JointCoordinationAction,
    plan: JointCoordinationPlan,
) -> JointCoordinationAction:
    """Return the actual continuous action committed after hard projection."""

    if abs(proposed.simulation_time - plan.simulation_time) > 1.0e-6:
        raise ValueError("Joint proposal and projected plan timestamps differ.")
    proposed_by_id = {intent.vehicle_id: intent for intent in proposed.intents}
    intents: list[VehiclePassageIntent] = []
    for passage in plan.passages:
        original = proposed_by_id.get(passage.vehicle_id)
        intents.append(
            VehiclePassageIntent(
                vehicle_id=passage.vehicle_id,
                priority=(
                    original.priority if original is not None else passage.priority
                ),
                desired_arrival_time=passage.target_stopline_time,
                target_crossing_speed=passage.target_crossing_speed,
                flexibility=(original.flexibility if original is not None else 0.5),
            )
        )
    return JointCoordinationAction(
        simulation_time=plan.simulation_time,
        intents=tuple(intents),
        source=f"{proposed.source}_executed_hard_projection",
    )


class TeacherJointIntentProvider:
    """Deterministic bootstrap teacher behind the same interface as Dreamer-RS."""

    def select(self, context: JointCoordinationContext) -> JointCoordinationAction:
        action = teacher_joint_action(
            context.requests,
            simulation_time=context.simulation_time,
        )
        if context.previous_plan is None:
            return action
        previous_by_id = {
            passage.vehicle_id: passage for passage in context.previous_plan.passages
        }
        intents = []
        for intent in action.intents:
            previous = previous_by_id.get(intent.vehicle_id)
            if (
                previous is None
                or previous.target_stopline_time < context.simulation_time - 1.0e-9
            ):
                intents.append(intent)
                continue
            intents.append(
                VehiclePassageIntent(
                    vehicle_id=intent.vehicle_id,
                    # Preserve the executable target, not the vehicle's old
                    # rank. Waiting/service debt must be able to promote an
                    # ICV on every replan or later arrivals can starve it.
                    priority=intent.priority,
                    # Receding-horizon replanning may advance a target when a
                    # predicted obstacle clears, but must not postpone it just
                    # because the natural ETA moved with the simulation clock.
                    desired_arrival_time=max(
                        context.simulation_time,
                        min(
                            previous.target_stopline_time,
                            intent.desired_arrival_time,
                        ),
                    ),
                    target_crossing_speed=previous.target_crossing_speed,
                    flexibility=intent.flexibility,
                )
            )
        return JointCoordinationAction(
            simulation_time=context.simulation_time,
            intents=tuple(intents),
            source="eta_fairness_joint_teacher_with_plan_continuity",
        )

    def reset(self) -> None:
        return None


class JointIntentCodec:
    """Decode a fixed-size Dreamer action into slot-aligned per-ICV intents."""

    def __init__(self, config: JointCoordinationConfig | None = None) -> None:
        self.config = config or JointCoordinationConfig()
        self.fields_per_vehicle = len(JOINT_INTENT_FIELDS)
        self.action_dimension = (
            self.config.maximum_controlled_icvs * self.fields_per_vehicle
        )

    def decode(
        self,
        action: np.ndarray,
        *,
        slot_vehicle_ids: Sequence[str | None],
        requests: Mapping[str, ICVRequest],
        simulation_time: float,
        source: str,
    ) -> JointCoordinationAction:
        values = np.asarray(action, np.float32).reshape(-1)
        if values.shape != (self.action_dimension,):
            raise ValueError("Dreamer joint action has an invalid dimension.")
        if len(slot_vehicle_ids) != self.config.maximum_controlled_icvs:
            raise ValueError("Joint action slot mapping has an invalid length.")
        if not np.isfinite(values).all():
            raise ValueError("Dreamer joint action contains NaN or Inf.")
        rows = values.reshape(self.config.maximum_controlled_icvs, -1)
        intents: list[VehiclePassageIntent] = []
        for slot, vehicle_id in enumerate(slot_vehicle_ids):
            if vehicle_id is None:
                continue
            request = requests.get(vehicle_id)
            if request is None:
                continue
            priority, offset, speed_fraction, flexibility = _unit_interval(rows[slot])
            natural_offset = max(
                0.0, float(request.estimated_arrival_time) - simulation_time
            )
            desired_offset = max(
                natural_offset,
                offset * self.config.planning_horizon_seconds,
            )
            speed = self.config.minimum_entry_speed_mps + speed_fraction * (
                self.config.maximum_entry_speed_mps
                - self.config.minimum_entry_speed_mps
            )
            intents.append(
                VehiclePassageIntent(
                    vehicle_id=vehicle_id,
                    priority=priority,
                    desired_arrival_time=simulation_time + desired_offset,
                    target_crossing_speed=speed,
                    flexibility=flexibility,
                )
            )
        return JointCoordinationAction(
            simulation_time=simulation_time,
            intents=tuple(intents),
            source=source,
        )

    def encode(
        self,
        action: JointCoordinationAction,
        *,
        slot_vehicle_ids: Sequence[str | None],
        requests: Mapping[str, ICVRequest],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Encode a structured action using the same stable slots as decode."""

        if len(slot_vehicle_ids) != self.config.maximum_controlled_icvs:
            raise ValueError("Joint action slot mapping has an invalid length.")
        if len(set(item for item in slot_vehicle_ids if item is not None)) != sum(
            item is not None for item in slot_vehicle_ids
        ):
            raise ValueError("Joint action slot mapping contains duplicate vehicles.")
        intent_by_id = {intent.vehicle_id: intent for intent in action.intents}
        unknown = set(intent_by_id) - {
            vehicle_id for vehicle_id in slot_vehicle_ids if vehicle_id is not None
        }
        if unknown:
            raise ValueError(
                f"Joint action intents have no stable slot: {sorted(unknown)}"
            )
        values = np.zeros(self.action_dimension, np.float32)
        slot_mask = np.zeros(self.config.maximum_controlled_icvs, np.float32)
        rows = values.reshape(self.config.maximum_controlled_icvs, -1)
        speed_range = (
            self.config.maximum_entry_speed_mps - self.config.minimum_entry_speed_mps
        )
        for slot, vehicle_id in enumerate(slot_vehicle_ids):
            if vehicle_id is None or vehicle_id not in intent_by_id:
                continue
            request = requests.get(vehicle_id)
            if request is None:
                raise ValueError(f"Joint intent has no active request: {vehicle_id}")
            intent = intent_by_id[vehicle_id]
            rows[slot] = np.asarray(
                (
                    intent.priority,
                    np.clip(
                        (intent.desired_arrival_time - action.simulation_time)
                        / self.config.planning_horizon_seconds,
                        0.0,
                        1.0,
                    ),
                    np.clip(
                        (
                            intent.target_crossing_speed
                            - self.config.minimum_entry_speed_mps
                        )
                        / speed_range,
                        0.0,
                        1.0,
                    ),
                    intent.flexibility,
                ),
                np.float32,
            )
            slot_mask[slot] = 1.0
        return values, slot_mask


class JointCoordinationProjector:
    """Project model intents onto legal, lane-level conflict-point constraints."""

    def __init__(
        self,
        reservation_manager: SpatiotemporalReservationManager,
        config: JointCoordinationConfig | None = None,
    ) -> None:
        self.reservation_manager = reservation_manager
        self.config = config or JointCoordinationConfig(
            traversal_seconds=reservation_manager.config.traversal_seconds
        )

    def project(
        self,
        action: JointCoordinationAction,
        *,
        requests: Sequence[ICVRequest],
        fixed_occupancies: Sequence[ReservationWindow] = (),
        locked_passages: Sequence[CoordinatedVehiclePassage] = (),
        committed_passages: Sequence[CoordinatedVehiclePassage] = (),
        service_order_exempt_vehicle_ids: AbstractSet[str] = frozenset(),
        service_order_priority_vehicle_ids: AbstractSet[str] = frozenset(),
        statutory_precedence_pairs: AbstractSet[tuple[str, str]] = frozenset(),
    ) -> JointCoordinationPlan:
        request_by_id = {request.vehicle_id: request for request in requests}
        intent_by_id = {intent.vehicle_id: intent for intent in action.intents}
        service_order_exempt = frozenset(service_order_exempt_vehicle_ids)
        service_order_priority = frozenset(service_order_priority_vehicle_ids)
        statutory_precedence = frozenset(
            (str(priority_id), str(yield_id))
            for priority_id, yield_id in statutory_precedence_pairs
        )
        unknown = set(intent_by_id) - set(request_by_id)
        if unknown:
            raise ValueError(f"Joint action references unknown ICVs: {sorted(unknown)}")
        unknown_exempt = service_order_exempt - set(request_by_id)
        if unknown_exempt:
            raise ValueError(
                "Joint service-order exemptions reference unknown ICVs: "
                f"{sorted(unknown_exempt)}"
            )
        unknown_priority = service_order_priority - set(request_by_id)
        if unknown_priority:
            raise ValueError(
                "Joint service-order priorities reference unknown ICVs: "
                f"{sorted(unknown_priority)}"
            )
        malformed_precedence = {
            pair
            for pair in statutory_precedence
            if pair[0] == pair[1]
            or pair[0] not in request_by_id
            or pair[1] not in request_by_id
        }
        if malformed_precedence:
            raise ValueError(
                "Joint statutory precedence references invalid ICV pairs: "
                f"{sorted(malformed_precedence)}"
            )
        committed_by_id = {
            passage.vehicle_id: passage for passage in committed_passages
        }
        if len(committed_by_id) != len(committed_passages):
            raise ValueError("Joint projection contains duplicate commitments.")
        unknown_committed = set(committed_by_id) - set(request_by_id)
        if unknown_committed:
            raise ValueError(
                f"Joint commitments reference unknown ICVs: {sorted(unknown_committed)}"
            )
        for vehicle_id, passage in committed_by_id.items():
            request = request_by_id[vehicle_id]
            if (
                passage.movement_id != request.movement_id
                or passage.lane_id != request.lane_id
            ):
                raise ValueError(
                    f"Joint commitment does not match request geometry: {vehicle_id}"
                )
        # A physically committed yielding vehicle can no longer be reordered
        # without creating an emergency stop.  Its immutable occupancy remains
        # a hard blocker, so the priority vehicle is safely projected after it.
        effective_statutory_precedence = frozenset(
            pair for pair in statutory_precedence if pair[1] not in committed_by_id
        )
        eligible = [
            request
            for request in requests
            if request.vehicle_id in intent_by_id
            and request.vehicle_id not in committed_by_id
            and request.downstream_available
            and not request.inside_conflict_zone
        ]
        if len(eligible) > self.config.maximum_controlled_icvs:
            eligible = sorted(
                eligible,
                key=lambda request: (
                    0
                    if self._service_order_protected(
                        request,
                        simulation_time=action.simulation_time,
                        priority_vehicle_ids=service_order_priority,
                    )
                    and request.vehicle_id not in service_order_exempt
                    else 1,
                    -request.service_age_at(action.simulation_time)
                    if self._service_order_protected(
                        request,
                        simulation_time=action.simulation_time,
                        priority_vehicle_ids=service_order_priority,
                    )
                    and request.vehicle_id not in service_order_exempt
                    else request.estimated_arrival_time,
                    request.request_time,
                    request.vehicle_id,
                ),
            )[: self.config.maximum_controlled_icvs]
        ordered = self._lane_ordered_priority_sequence(
            eligible,
            intent_by_id=intent_by_id,
            simulation_time=action.simulation_time,
            service_order_exempt_vehicle_ids=service_order_exempt,
            service_order_priority_vehicle_ids=service_order_priority,
            statutory_precedence_pairs=effective_statutory_precedence,
        )
        # A vehicle recovered from SUMO-native control may still have a
        # one-tick-old predicted occupancy.  Its newly projected passage is
        # the authoritative replacement; retaining both would model one
        # physical ICV twice and can create a false self-conflict.
        controlled_request_ids = {
            request.vehicle_id
            for request in requests
            if request.vehicle_id in intent_by_id
        }
        fixed = [
            occupancy
            for occupancy in fixed_occupancies
            if occupancy.vehicle_id not in controlled_request_ids
        ]
        fixed.extend(
            passage.as_window(self.config.traversal_seconds)
            for passage in locked_passages
        )
        passages: list[CoordinatedVehiclePassage] = list(committed_passages)
        accepted_ids = {request.vehicle_id for request in eligible} | set(
            committed_by_id
        )
        rejected = set(request_by_id) - accepted_ids
        protected_predecessors: list[CoordinatedVehiclePassage] = [
            passage
            for passage in committed_passages
            if self._service_order_protected(
                request_by_id[passage.vehicle_id],
                simulation_time=action.simulation_time,
                priority_vehicle_ids=service_order_priority,
            )
            and passage.vehicle_id not in service_order_exempt
        ]
        for request in ordered:
            intent = intent_by_id[request.vehicle_id]
            conflict_predecessor_ids = frozenset(
                passage.vehicle_id
                for passage in passages
                if self.reservation_manager.movements_conflict(
                    request.movement_id, passage.movement_id
                )
            )
            service_precedence_time = max(
                (
                    passage.target_stopline_time
                    for passage in protected_predecessors
                    if request_by_id[passage.vehicle_id].request_time
                    < request.request_time - 1.0e-9
                    and self.reservation_manager.movements_conflict(
                        request.movement_id,
                        passage.movement_id,
                    )
                ),
                default=None,
            )
            passage = self._project_one(
                request,
                intent=intent,
                simulation_time=action.simulation_time,
                fixed=fixed,
                planned=passages,
                service_precedence_time=service_precedence_time,
                conflict_predecessor_ids=conflict_predecessor_ids,
            )
            if passage is None:
                rejected.add(request.vehicle_id)
                continue
            passages.append(passage)
            if self._service_order_protected(
                request,
                simulation_time=action.simulation_time,
                priority_vehicle_ids=service_order_priority,
            ):
                if request.vehicle_id not in service_order_exempt:
                    protected_predecessors.append(passage)
        windows = fixed + [
            passage.as_window(self.config.traversal_seconds) for passage in passages
        ]
        controlled_ids = {passage.vehicle_id for passage in passages}
        safe = self._all_windows_safe(windows, controlled_ids=controlled_ids)
        if not safe:
            violations = self._unsafe_window_pairs(
                windows, controlled_ids=controlled_ids
            )
            raise RuntimeError(
                f"Joint projection produced an unsafe internal schedule: {violations}"
            )
        inversions = self._service_order_inversions(
            passages,
            request_by_id=request_by_id,
            simulation_time=action.simulation_time,
            service_order_exempt_vehicle_ids=service_order_exempt,
            service_order_priority_vehicle_ids=service_order_priority,
        )
        if inversions:
            details = self._service_order_inversion_details(
                passages,
                request_by_id=request_by_id,
                simulation_time=action.simulation_time,
                service_order_exempt_vehicle_ids=service_order_exempt,
                service_order_priority_vehicle_ids=service_order_priority,
            )
            raise RuntimeError(
                "Joint projection violated protected conflict-local service order: "
                f"{details}"
            )
        return JointCoordinationPlan(
            simulation_time=action.simulation_time,
            passages=tuple(passages),
            rejected_vehicle_ids=tuple(sorted(rejected)),
            conflict_schedule=self._conflict_schedule(
                windows,
                controlled_ids=controlled_ids,
            ),
            all_hard_constraints_satisfied=True,
            no_stop_vehicle_count=sum(
                not passage.requires_stop for passage in passages
            ),
            source=f"{action.source}_hard_projected",
            service_order_barrier_vehicle_ids=(),
            service_order_inversion_count=inversions,
        )

    def target_speed(
        self,
        passage: CoordinatedVehiclePassage,
        request: ICVRequest,
        *,
        simulation_time: float,
    ) -> float:
        remaining_time = passage.target_stopline_time - simulation_time
        if remaining_time <= self.config.control_interval_seconds + 1.0e-9:
            return passage.target_crossing_speed
        distance = max(0.0, float(request.distance_to_stop_line))
        speed = max(0.0, float(request.speed))
        acceleration = (
            2.0
            * (distance - speed * remaining_time)
            / (remaining_time * remaining_time)
        )
        acceleration = min(
            self.config.maximum_acceleration_mps2,
            max(-self.config.comfortable_deceleration_mps2, acceleration),
        )
        next_speed = speed + acceleration * self.config.control_interval_seconds
        return min(
            self.config.maximum_entry_speed_mps,
            max(0.0, next_speed),
        )

    def _project_one(
        self,
        request: ICVRequest,
        *,
        intent: VehiclePassageIntent,
        simulation_time: float,
        fixed: Sequence[ReservationWindow],
        planned: Sequence[CoordinatedVehiclePassage],
        service_precedence_time: float | None = None,
        conflict_predecessor_ids: AbstractSet[str] = frozenset(),
    ) -> CoordinatedVehiclePassage | None:
        earliest_offset, latest_no_stop_offset = _arrival_time_bounds(
            distance=(
                0.0
                if request.distance_to_stop_line
                <= self.config.stopline_release_distance_m
                else request.distance_to_stop_line
            ),
            speed=request.speed,
            minimum_entry_speed=self.config.minimum_entry_speed_mps,
            maximum_entry_speed=self.config.maximum_entry_speed_mps,
            maximum_acceleration=self.config.maximum_acceleration_mps2,
            comfortable_deceleration=self.config.comfortable_deceleration_mps2,
        )
        at_stopline = bool(
            request.distance_to_stop_line <= self.config.stopline_release_distance_m
        )
        earliest = max(
            simulation_time + earliest_offset,
            (simulation_time if at_stopline else float(request.estimated_arrival_time)),
        )
        if service_precedence_time is not None:
            earliest = max(earliest, float(service_precedence_time))
        latest_no_stop = (
            max(earliest, simulation_time + latest_no_stop_offset)
            if latest_no_stop_offset is not None
            and simulation_time + latest_no_stop_offset + 1.0e-9 >= earliest
            else None
        )
        requested_desired = (
            earliest
            if at_stopline
            else min(
                simulation_time + self.config.planning_horizon_seconds,
                max(earliest, intent.desired_arrival_time),
            )
        )
        blockers = list(fixed) + [
            passage.as_window(self.config.traversal_seconds) for passage in planned
        ]
        earliest_is_safe = self._entry_is_safe(
            request,
            earliest,
            blockers,
            planning_time=simulation_time,
            conflict_predecessor_ids=conflict_predecessor_ids,
        )
        # A safe earliest slot dominates every deliberately later slot. This
        # prevents continuous intents from becoming a virtual red signal in an
        # otherwise free-flow approach while preserving learned ordering when
        # the physical earliest slot is occupied.
        free_flow_earliest_arrival = bool(
            self.config.free_flow_earliest_arrival and earliest_is_safe
        )
        desired = earliest if free_flow_earliest_arrival else requested_desired
        selected = None
        if latest_no_stop is not None:
            selected = self._closest_safe_time(
                request,
                planning_time=simulation_time,
                desired=desired,
                lower=earliest,
                upper=latest_no_stop,
                blockers=blockers,
                flexibility=intent.flexibility,
                conflict_predecessor_ids=conflict_predecessor_ids,
            )
        conflict_profile = None
        if selected is None and not at_stopline:
            conflict_profile = self._earliest_safe_conflict_profile(
                request,
                planning_time=simulation_time,
                earliest=earliest,
                blockers=blockers,
                planned=planned,
                conflict_predecessor_ids=conflict_predecessor_ids,
            )
            if conflict_profile is not None:
                selected = conflict_profile.entry_time
                latest_no_stop = max(
                    selected,
                    latest_no_stop if latest_no_stop is not None else selected,
                )
        requires_stop = bool(
            selected is None
            or (at_stopline and request.speed < self.config.minimum_entry_speed_mps)
        )
        if selected is None:
            selected = self._earliest_safe_time(
                request,
                planning_time=simulation_time,
                lower=earliest,
                upper=simulation_time + self.config.planning_horizon_seconds,
                blockers=blockers,
                conflict_predecessor_ids=conflict_predecessor_ids,
            )
        if selected is None:
            return None
        target_speed_floor = max(
            self.config.minimum_entry_speed_mps,
            float(request.speed) if free_flow_earliest_arrival else 0.0,
        )
        target_speed = min(
            self.config.maximum_entry_speed_mps,
            max(target_speed_floor, intent.target_crossing_speed),
        )
        predicted_stopline_speed = (
            conflict_profile.entry_speed_mps
            if conflict_profile is not None
            else _predicted_stopline_speed(
                request,
                planning_time=simulation_time,
                entry_time=selected,
                config=self.config,
            )
        )
        return CoordinatedVehiclePassage(
            vehicle_id=request.vehicle_id,
            movement_id=request.movement_id,
            lane_id=request.lane_id,
            target_stopline_time=selected,
            target_crossing_speed=target_speed,
            earliest_arrival_time=earliest,
            latest_no_stop_arrival_time=latest_no_stop,
            requires_stop=requires_stop,
            priority=intent.priority,
            projection_delay_seconds=max(0.0, selected - desired),
            predicted_stopline_speed=predicted_stopline_speed,
            scheduled_arrival_delay_seconds=max(0.0, selected - earliest),
            free_flow_earliest_arrival=free_flow_earliest_arrival,
            conflict_profile_speed_cap_mps=(
                conflict_profile.speed_cap_mps if conflict_profile is not None else None
            ),
            conflict_profile_control_distance_m=(
                conflict_profile.control_distance_m
                if conflict_profile is not None
                else 0.0
            ),
            conflict_profile_predecessor_ids=(
                conflict_profile.predecessor_ids if conflict_profile is not None else ()
            ),
            conflict_profile_minimum_pet_seconds=(
                conflict_profile.minimum_pet_seconds
                if conflict_profile is not None
                else None
            ),
            conflict_profile_successor_ids=(
                conflict_profile.successor_ids if conflict_profile is not None else ()
            ),
            conflict_profile_successor_minimum_pet_seconds=(
                conflict_profile.successor_minimum_pet_seconds
                if conflict_profile is not None and conflict_profile.successor_ids
                else None
            ),
        )

    def _closest_safe_time(
        self,
        request: ICVRequest,
        *,
        planning_time: float,
        desired: float,
        lower: float,
        upper: float,
        blockers: Sequence[ReservationWindow],
        flexibility: float,
        conflict_predecessor_ids: AbstractSet[str] = frozenset(),
    ) -> float | None:
        candidates = _time_grid(
            lower,
            upper,
            self.config.projection_step_seconds,
            anchors=(desired,),
        )
        early_weight = 1.0 + (1.0 - flexibility)
        late_weight = 1.0 + flexibility
        candidates.sort(
            key=lambda value: (
                (desired - value) * early_weight
                if value < desired
                else (value - desired) * late_weight,
                value,
            )
        )
        return next(
            (
                value
                for value in candidates
                if self._entry_is_safe(
                    request,
                    value,
                    blockers,
                    planning_time=planning_time,
                    conflict_predecessor_ids=conflict_predecessor_ids,
                )
            ),
            None,
        )

    def _earliest_safe_time(
        self,
        request: ICVRequest,
        *,
        planning_time: float,
        lower: float,
        upper: float,
        blockers: Sequence[ReservationWindow],
        conflict_predecessor_ids: AbstractSet[str] = frozenset(),
    ) -> float | None:
        return next(
            (
                value
                for value in _time_grid(
                    lower,
                    upper,
                    self.config.projection_step_seconds,
                )
                if self._entry_is_safe(
                    request,
                    value,
                    blockers,
                    planning_time=planning_time,
                    conflict_predecessor_ids=conflict_predecessor_ids,
                )
            ),
            None,
        )

    def _entry_is_safe(
        self,
        request: ICVRequest,
        entry_time: float,
        blockers: Sequence[ReservationWindow],
        *,
        planning_time: float,
        predicted_entry_speed_mps: float | None = None,
        conflict_profile_speed_cap_mps: float | None = None,
        conflict_profile_control_distance_m: float = 0.0,
        conflict_predecessor_ids: AbstractSet[str] = frozenset(),
        conflict_predecessor_minimum_pet_seconds: float | None = None,
        conflict_successor_ids: AbstractSet[str] = frozenset(),
        conflict_successor_minimum_pet_seconds: float | None = None,
    ) -> bool:
        predicted_entry_speed = (
            _predicted_stopline_speed(
                request,
                planning_time=planning_time,
                entry_time=entry_time,
                config=self.config,
            )
            if predicted_entry_speed_mps is None
            else float(predicted_entry_speed_mps)
        )
        candidate = ReservationWindow(
            vehicle_id=request.vehicle_id,
            movement_id=request.movement_id,
            entry_time=entry_time,
            exit_time=entry_time + self.config.traversal_seconds,
            natural_entry_time=request.estimated_arrival_time,
            lane_id=request.lane_id,
            predicted_entry_speed_mps=predicted_entry_speed,
            conflict_profile_speed_cap_mps=conflict_profile_speed_cap_mps,
            conflict_profile_control_distance_m=(conflict_profile_control_distance_m),
            conflict_profile_predecessor_ids=(
                tuple(sorted(conflict_predecessor_ids))
                if conflict_profile_speed_cap_mps is not None
                else ()
            ),
            conflict_profile_minimum_pet_seconds=(
                conflict_predecessor_minimum_pet_seconds
                if conflict_profile_speed_cap_mps is not None
                else None
            ),
            conflict_profile_successor_ids=(
                tuple(sorted(conflict_successor_ids))
                if conflict_profile_speed_cap_mps is not None
                else ()
            ),
            conflict_profile_successor_minimum_pet_seconds=(
                conflict_successor_minimum_pet_seconds
                if conflict_profile_speed_cap_mps is not None
                else None
            ),
        )
        for blocker in blockers:
            if request.vehicle_id in blocker.nonblocking_vehicle_ids:
                continue
            same_lane = bool(
                request.lane_id
                and blocker.lane_id
                and request.lane_id == blocker.lane_id
            )
            lane_resolved_internal_occupancy = bool(
                blocker.geometry_lane_id
                and blocker.source
                in {
                    "sumo_native_hdv_internal_geometry",
                    "icv_internal_geometry",
                }
            )
            if (
                blocker.blocks_until_vehicle_clears
                and (
                    same_lane
                    or self.reservation_manager.movements_conflict(
                        request.movement_id, blocker.movement_id
                    )
                )
                and not lane_resolved_internal_occupancy
            ):
                return False
            if same_lane and entry_time + 1.0e-9 < (
                blocker.entry_time
                + self.reservation_manager.config.same_lane_headway_seconds
            ):
                return False
            if self.reservation_manager.movements_conflict(
                request.movement_id, blocker.movement_id
            ) and not self.reservation_manager.windows_have_safe_pet(
                candidate,
                blocker,
                minimum_pet=(
                    conflict_predecessor_minimum_pet_seconds
                    if blocker.vehicle_id in conflict_predecessor_ids
                    else (
                        conflict_successor_minimum_pet_seconds
                        if blocker.vehicle_id in conflict_successor_ids
                        else None
                    )
                ),
            ):
                return False
            if (
                blocker.vehicle_id in conflict_predecessor_ids
                and not self._candidate_follows_predecessor(
                    candidate,
                    blocker,
                    minimum_pet_seconds=(conflict_predecessor_minimum_pet_seconds),
                )
            ):
                return False
            if (
                blocker.vehicle_id in conflict_successor_ids
                and not self._candidate_leads_successor(
                    candidate,
                    blocker,
                    minimum_pet_seconds=(conflict_successor_minimum_pet_seconds),
                )
            ):
                return False
        return True

    def _candidate_follows_predecessor(
        self,
        candidate: ReservationWindow,
        predecessor: ReservationWindow,
        *,
        minimum_pet_seconds: float | None = None,
    ) -> bool:
        intervals = self.reservation_manager.pair_conflict_intervals(
            candidate, predecessor
        )
        if not intervals:
            # Movement-level precedence can include lane pairs whose exact
            # internal paths never meet.  Those pairs may remain concurrent.
            return True
        minimum_pet = (
            self.reservation_manager.config.minimum_pet
            if minimum_pet_seconds is None
            else float(minimum_pet_seconds)
        )
        return all(
            candidate_interval[0] + 1.0e-9 >= predecessor_interval[1] + minimum_pet
            for candidate_interval, predecessor_interval in intervals
        )

    def _candidate_leads_successor(
        self,
        candidate: ReservationWindow,
        successor: ReservationWindow,
        *,
        minimum_pet_seconds: float | None = None,
    ) -> bool:
        intervals = self.reservation_manager.pair_conflict_intervals(
            candidate, successor
        )
        if not intervals:
            return True
        minimum_pet = (
            self.reservation_manager.config.minimum_pet
            if minimum_pet_seconds is None
            else float(minimum_pet_seconds)
        )
        return all(
            candidate_interval[1] + minimum_pet <= successor_interval[0] + 1.0e-9
            for candidate_interval, successor_interval in intervals
        )

    def _earliest_safe_conflict_profile(
        self,
        request: ICVRequest,
        *,
        planning_time: float,
        earliest: float,
        blockers: Sequence[ReservationWindow],
        planned: Sequence[CoordinatedVehiclePassage],
        conflict_predecessor_ids: AbstractSet[str],
        native_hdv_predecessor_ids: AbstractSet[str] = frozenset(),
        minimum_pet_seconds: float | None = None,
        maximum_entry_speed_mps: float | None = None,
        trajectory_speed_interval_at_entry: (
            Callable[[float], tuple[float, float] | None] | None
        ) = None,
    ) -> _ConflictPointSpeedProfile | None:
        """Find an executable stop-line entry and safe internal speed envelope.

        Rolling approaches use the original no-stop cubic witness.  A caller may
        provide an exact terminal-speed interval for a stopped restart.  In that
        case entry speed and internal speed cap are deliberately separate: the
        vehicle can cross SUMO's quantized stop line slowly, then accelerate up
        to the declared cap while the reservation manager projects every shared
        conflict point with the same bounded-acceleration model.
        """

        if not self.config.conflict_point_profile_enabled:
            return None
        mandatory_predecessor_windows = {
            passage.vehicle_id: passage.as_window(self.config.traversal_seconds)
            for passage in planned
            if passage.vehicle_id in conflict_predecessor_ids
        }
        geometry_probe = ReservationWindow(
            vehicle_id=request.vehicle_id,
            movement_id=request.movement_id,
            entry_time=float(earliest),
            exit_time=float(earliest) + self.config.traversal_seconds,
            natural_entry_time=request.estimated_arrival_time,
            lane_id=request.lane_id,
            predicted_entry_speed_mps=max(
                self.config.minimum_entry_speed_mps,
                min(
                    self.config.maximum_entry_speed_mps,
                    max(0.0, float(request.speed)),
                ),
            ),
        )
        committed_icv_reference_windows = {
            blocker.vehicle_id: blocker
            for blocker in blockers
            if blocker.vehicle_id != request.vehicle_id
            and blocker.vehicle_id not in mandatory_predecessor_windows
            and request.vehicle_id not in blocker.nonblocking_vehicle_ids
            and self.reservation_manager.movements_conflict(
                request.movement_id, blocker.movement_id
            )
            and _is_controlled_icv_conflict_profile_blocker(blocker)
            and self.reservation_manager.pair_conflict_intervals(
                geometry_probe, blocker
            )
        }
        native_hdv_reference_windows = {
            blocker.vehicle_id: blocker
            for blocker in blockers
            if blocker.vehicle_id in native_hdv_predecessor_ids
            and blocker.vehicle_id != request.vehicle_id
            and request.vehicle_id not in blocker.nonblocking_vehicle_ids
            and self.reservation_manager.movements_conflict(
                request.movement_id, blocker.movement_id
            )
            and _is_reliable_native_hdv_conflict_profile_blocker(blocker)
        }
        profile_reference_windows = {
            **mandatory_predecessor_windows,
            **committed_icv_reference_windows,
            **native_hdv_reference_windows,
        }
        if not profile_reference_windows:
            return None
        execution_profile_minimum_pet = (
            self.config.minimum_conflict_profile_pet_seconds
            if minimum_pet_seconds is None
            else float(minimum_pet_seconds)
        )
        if (
            not math.isfinite(execution_profile_minimum_pet)
            or execution_profile_minimum_pet <= 0.0
        ):
            raise ValueError("Conflict-profile minimum PET must be positive.")
        planning_guard = self.config.conflict_profile_quantization_guard_seconds
        profile_maximum_speed = (
            self.config.maximum_conflict_profile_speed_mps
            if maximum_entry_speed_mps is None
            else min(
                self.config.maximum_conflict_profile_speed_mps,
                float(maximum_entry_speed_mps),
            )
        )
        if not math.isfinite(profile_maximum_speed) or profile_maximum_speed <= 0.0:
            raise ValueError("Conflict-profile entry-speed bound must be positive.")
        upper = min(
            planning_time + self.config.planning_horizon_seconds,
            earliest + self.config.maximum_conflict_profile_delay_seconds,
        )
        speed_caps = _descending_speed_grid(
            profile_maximum_speed,
            min(self.config.minimum_conflict_profile_speed_mps, profile_maximum_speed),
            self.config.conflict_profile_speed_step_mps,
        )
        best_profile: _ConflictPointSpeedProfile | None = None
        best_score: tuple[int, float, float, float] | None = None
        feasible_speed_caps: set[float] = set()
        for entry_time in _time_grid(
            earliest,
            upper,
            self.config.projection_step_seconds,
        ):
            duration = entry_time - planning_time
            trajectory_speed_interval = (
                trajectory_speed_interval_at_entry(entry_time)
                if trajectory_speed_interval_at_entry is not None
                else None
            )
            if (
                trajectory_speed_interval_at_entry is not None
                and trajectory_speed_interval is None
            ):
                continue
            for speed_cap in speed_caps:
                if speed_cap in feasible_speed_caps:
                    # For one terminal speed, every later safe stop-line entry
                    # also reaches and clears each conflict point later.
                    continue
                if trajectory_speed_interval is None:
                    entry_speed = speed_cap
                    if not _cubic_speed_profile_is_feasible(
                        distance=max(0.0, float(request.distance_to_stop_line)),
                        initial_speed=max(0.0, float(request.speed)),
                        duration=duration,
                        terminal_speed=entry_speed,
                        minimum_speed=self.config.minimum_rolling_profile_speed_mps,
                        # The bound applies at the stop line. A rolling vehicle
                        # may currently be faster and needs this approach segment
                        # to decelerate into the bounded terminal speed.
                        maximum_speed=self.config.maximum_entry_speed_mps,
                        maximum_acceleration=self.config.maximum_acceleration_mps2,
                        maximum_deceleration=(
                            self.config.comfortable_deceleration_mps2
                        ),
                    ):
                        continue
                else:
                    feasible_minimum, feasible_maximum = trajectory_speed_interval
                    entry_speed = min(
                        float(feasible_maximum),
                        float(speed_cap),
                        self.config.maximum_entry_speed_mps,
                    )
                    if (
                        not all(
                            math.isfinite(value)
                            for value in (
                                feasible_minimum,
                                feasible_maximum,
                                entry_speed,
                            )
                        )
                        or feasible_minimum < 0.0
                        or feasible_maximum + 1.0e-9 < feasible_minimum
                        or entry_speed <= 0.0
                        or entry_speed + 1.0e-9 < feasible_minimum
                    ):
                        continue
                unprofiled_candidate = ReservationWindow(
                    vehicle_id=request.vehicle_id,
                    movement_id=request.movement_id,
                    entry_time=entry_time,
                    exit_time=entry_time + self.config.traversal_seconds,
                    natural_entry_time=request.estimated_arrival_time,
                    lane_id=request.lane_id,
                    predicted_entry_speed_mps=entry_speed,
                )

                # The ordinary full-movement fallback lies after these HDVs, but
                # a lane-resolved speed profile may occupy the open interval
                # before one of them.  Encode that vehicle as a successor rather
                # than silently applying the follower PET to both directions.
                native_profile_pet = (
                    max(
                        execution_profile_minimum_pet,
                        self.config.minimum_hdv_conflict_profile_pet_seconds,
                    )
                    + planning_guard
                )
                leading_hdv_pet = (
                    self.config.minimum_leading_hdv_conflict_profile_pet_seconds
                    + planning_guard
                )
                reference_path_distances = {
                    vehicle_id: tuple(
                        left_distance
                        for left_distance, _ in (
                            self.reservation_manager.pair_conflict_path_distances(
                                unprofiled_candidate, reference
                            )
                        )
                    )
                    for vehicle_id, reference in profile_reference_windows.items()
                }
                path_distances = [
                    distance
                    for distances in reference_path_distances.values()
                    for distance in distances
                ]
                if not path_distances:
                    continue
                mandatory_path_distances = [
                    distance
                    for vehicle_id in mandatory_predecessor_windows
                    for distance in reference_path_distances.get(vehicle_id, ())
                ]
                # A mixed predecessor/successor gap needs one deliberate
                # acceleration boundary: hold the cap through the last known
                # predecessor point, then release it so the ICV can clear a
                # downstream successor point.  Capping through every future
                # reservation turns a physically open gap into a false stop.
                # When no predecessor order is known yet, retain the original
                # all-points probe; the final dependency check below remains
                # authoritative.
                control_distance = max(
                    mandatory_path_distances or path_distances
                )
                timing_probe = ReservationWindow(
                    vehicle_id=request.vehicle_id,
                    movement_id=request.movement_id,
                    entry_time=entry_time,
                    exit_time=entry_time + self.config.traversal_seconds,
                    natural_entry_time=request.estimated_arrival_time,
                    lane_id=request.lane_id,
                    predicted_entry_speed_mps=entry_speed,
                    conflict_profile_speed_cap_mps=speed_cap,
                    conflict_profile_control_distance_m=control_distance,
                    conflict_profile_predecessor_ids=tuple(
                        sorted(mandatory_predecessor_windows)
                    ),
                )
                controlled_predecessor_ids: set[str] = set()
                controlled_successor_ids: set[str] = set()
                native_predecessor_ids: set[str] = set()
                native_successor_ids: set[str] = set()
                ambiguous_reference_window = False
                for vehicle_id, reference in (
                    committed_icv_reference_windows.items()
                ):
                    intervals = self.reservation_manager.pair_conflict_intervals(
                        timing_probe, reference
                    )
                    if not intervals:
                        continue
                    if self._candidate_follows_predecessor(
                        timing_probe, reference, minimum_pet_seconds=0.0
                    ):
                        controlled_predecessor_ids.add(vehicle_id)
                    elif self._candidate_leads_successor(
                        timing_probe, reference, minimum_pet_seconds=0.0
                    ):
                        controlled_successor_ids.add(vehicle_id)
                    else:
                        ambiguous_reference_window = True
                        break
                if ambiguous_reference_window:
                    continue
                for vehicle_id, reference in native_hdv_reference_windows.items():
                    intervals = self.reservation_manager.pair_conflict_intervals(
                        timing_probe, reference
                    )
                    if not intervals:
                        continue
                    if self._candidate_follows_predecessor(
                        timing_probe, reference, minimum_pet_seconds=0.0
                    ):
                        native_predecessor_ids.add(vehicle_id)
                    elif self._candidate_leads_successor(
                        timing_probe, reference, minimum_pet_seconds=0.0
                    ):
                        native_successor_ids.add(vehicle_id)
                    else:
                        ambiguous_reference_window = True
                        break
                if ambiguous_reference_window:
                    continue
                predecessor_ids = (
                    set(mandatory_predecessor_windows)
                    | controlled_predecessor_ids
                    | native_predecessor_ids
                )
                successor_ids = controlled_successor_ids | native_successor_ids
                if not predecessor_ids and not successor_ids:
                    continue
                predecessor_path_distances = [
                    distance
                    for vehicle_id in predecessor_ids
                    for distance in reference_path_distances.get(vehicle_id, ())
                ]
                if predecessor_path_distances:
                    control_distance = max(predecessor_path_distances)
                profile_minimum_pet = (
                    native_profile_pet
                    if native_predecessor_ids
                    else execution_profile_minimum_pet + planning_guard
                )
                successor_minimum_pet = max(
                    (
                        execution_profile_minimum_pet + planning_guard
                        if controlled_successor_ids
                        else 0.0
                    ),
                    leading_hdv_pet if native_successor_ids else 0.0,
                )
                candidate = ReservationWindow(
                    vehicle_id=request.vehicle_id,
                    movement_id=request.movement_id,
                    entry_time=entry_time,
                    exit_time=entry_time + self.config.traversal_seconds,
                    natural_entry_time=request.estimated_arrival_time,
                    lane_id=request.lane_id,
                    predicted_entry_speed_mps=entry_speed,
                    conflict_profile_speed_cap_mps=speed_cap,
                    conflict_profile_control_distance_m=control_distance,
                    conflict_profile_predecessor_ids=tuple(sorted(predecessor_ids)),
                    conflict_profile_minimum_pet_seconds=profile_minimum_pet,
                    conflict_profile_successor_ids=tuple(sorted(successor_ids)),
                    conflict_profile_successor_minimum_pet_seconds=(
                        successor_minimum_pet if successor_ids else None
                    ),
                )
                preceding_windows = {
                    vehicle_id: profile_reference_windows[vehicle_id]
                    for vehicle_id in predecessor_ids
                }
                succeeding_windows = {
                    vehicle_id: profile_reference_windows[vehicle_id]
                    for vehicle_id in successor_ids
                }

                # SUMO reacts when a foe enters the junction, not only at the
                # downstream conflict point.  For native HDVs classified as
                # predecessors, preserve stop-line order by one control tick.
                if any(
                    entry_time + 1.0e-9
                    < preceding_windows[vehicle_id].entry_time
                    + self.config.control_interval_seconds
                    for vehicle_id in predecessor_ids
                    if vehicle_id in native_hdv_reference_windows
                    and preceding_windows[vehicle_id].source
                    == "sumo_native_hdv_approach_prediction"
                ):
                    continue
                if any(
                    not self._candidate_follows_predecessor(
                        candidate,
                        predecessor,
                        minimum_pet_seconds=profile_minimum_pet,
                    )
                    for predecessor in mandatory_predecessor_windows.values()
                ):
                    continue
                if not self._entry_is_safe(
                    request,
                    entry_time,
                    blockers,
                    planning_time=planning_time,
                    predicted_entry_speed_mps=entry_speed,
                    conflict_profile_speed_cap_mps=speed_cap,
                    conflict_profile_control_distance_m=control_distance,
                    conflict_predecessor_ids=frozenset(predecessor_ids),
                    conflict_predecessor_minimum_pet_seconds=(profile_minimum_pet),
                    conflict_successor_ids=frozenset(successor_ids),
                    conflict_successor_minimum_pet_seconds=(
                        successor_minimum_pet if successor_ids else None
                    ),
                ):
                    continue
                candidate_intervals = [
                    candidate_interval
                    for reference in (
                        *preceding_windows.values(),
                        *succeeding_windows.values(),
                    )
                    for candidate_interval, _ in (
                        self.reservation_manager.pair_conflict_intervals(
                            candidate, reference
                        )
                    )
                ]
                if not candidate_intervals:
                    continue
                # The cap separates this follower from vehicles that already
                # cleared the point.  Once its front reaches the final shared
                # point, acceleration can only increase that separation.  The
                # longer rear-clearance interval remains in the reservation
                # projection for vehicles scheduled behind this follower.
                profile = _ConflictPointSpeedProfile(
                    entry_time=entry_time,
                    entry_speed_mps=entry_speed,
                    speed_cap_mps=speed_cap,
                    control_distance_m=control_distance,
                    predecessor_ids=tuple(sorted(preceding_windows)),
                    minimum_pet_seconds=profile_minimum_pet,
                    successor_ids=tuple(sorted(succeeding_windows)),
                    successor_minimum_pet_seconds=successor_minimum_pet,
                )
                feasible_speed_caps.add(speed_cap)
                score = _conflict_profile_efficiency_score(
                    clearance_time=max(interval[1] for interval in candidate_intervals),
                    planning_time=planning_time,
                    control_interval_seconds=self.config.control_interval_seconds,
                    speed_cap_mps=speed_cap,
                    entry_time=entry_time,
                )
                if best_score is None or score < best_score:
                    best_profile = profile
                    best_score = score
        return best_profile

    def conflict_profile_proposal(
        self,
        request: ICVRequest,
        *,
        planning_time: float,
        earliest: float,
        blockers: Sequence[ReservationWindow],
        planned: Sequence[CoordinatedVehiclePassage],
        conflict_predecessor_ids: AbstractSet[str] = frozenset(),
        native_hdv_predecessor_ids: AbstractSet[str] = frozenset(),
        minimum_pet_seconds: float | None = None,
        maximum_entry_speed_mps: float | None = None,
        trajectory_speed_interval_at_entry: (
            Callable[[float], tuple[float, float] | None] | None
        ) = None,
    ) -> _ConflictPointSpeedProfile | None:
        """Propose a trajectory profile; the transactional graph remains authoritative."""

        return self._earliest_safe_conflict_profile(
            request,
            planning_time=planning_time,
            earliest=earliest,
            blockers=blockers,
            planned=planned,
            conflict_predecessor_ids=conflict_predecessor_ids,
            native_hdv_predecessor_ids=native_hdv_predecessor_ids,
            minimum_pet_seconds=minimum_pet_seconds,
            maximum_entry_speed_mps=maximum_entry_speed_mps,
            trajectory_speed_interval_at_entry=(trajectory_speed_interval_at_entry),
        )

    def _lane_ordered_priority_sequence(
        self,
        requests: Sequence[ICVRequest],
        *,
        intent_by_id: Mapping[str, VehiclePassageIntent],
        simulation_time: float,
        service_order_exempt_vehicle_ids: AbstractSet[str] = frozenset(),
        service_order_priority_vehicle_ids: AbstractSet[str] = frozenset(),
        statutory_precedence_pairs: AbstractSet[tuple[str, str]] = frozenset(),
    ) -> list[ICVRequest]:
        by_lane: dict[str, list[ICVRequest]] = {}
        for request in requests:
            by_lane.setdefault(request.lane_id, []).append(request)
        for lane_requests in by_lane.values():
            lane_requests.sort(
                key=lambda request: (
                    request.distance_to_stop_line,
                    request.request_time,
                    request.vehicle_id,
                )
            )
        ordered: list[ICVRequest] = []
        while any(by_lane.values()):
            heads = [items[0] for items in by_lane.values() if items]
            remaining_ids = {
                request.vehicle_id
                for lane_requests in by_lane.values()
                for request in lane_requests
            }
            unblocked_heads = [
                request
                for request in heads
                if not any(
                    yield_id == request.vehicle_id and priority_id in remaining_ids
                    for priority_id, yield_id in statutory_precedence_pairs
                )
            ]
            if not unblocked_heads:
                unresolved = sorted(
                    pair
                    for pair in statutory_precedence_pairs
                    if pair[0] in remaining_ids and pair[1] in remaining_ids
                )
                raise ValueError(
                    "Joint statutory precedence contains a cycle or conflicts "
                    f"with immutable lane order: {unresolved}"
                )
            selected = max(
                unblocked_heads,
                key=lambda request: (
                    int(
                        self._service_order_protected(
                            request,
                            simulation_time=simulation_time,
                            priority_vehicle_ids=service_order_priority_vehicle_ids,
                        )
                        and request.vehicle_id not in service_order_exempt_vehicle_ids
                    ),
                    (
                        request.service_age_at(simulation_time)
                        if self._service_order_protected(
                            request,
                            simulation_time=simulation_time,
                            priority_vehicle_ids=service_order_priority_vehicle_ids,
                        )
                        and request.vehicle_id not in service_order_exempt_vehicle_ids
                        else 0.0
                    ),
                    intent_by_id[request.vehicle_id].priority,
                    -float(request.estimated_arrival_time),
                    float(request.waiting_time),
                    request.vehicle_id,
                ),
            )
            ordered.append(selected)
            by_lane[selected.lane_id].pop(0)
        return ordered

    def _service_order_protected(
        self,
        request: ICVRequest,
        *,
        simulation_time: float,
        priority_vehicle_ids: AbstractSet[str] = frozenset(),
    ) -> bool:
        return bool(
            request.vehicle_id in priority_vehicle_ids
            or (
                request.distance_to_stop_line
                <= self.config.service_order_protection_distance_m + 1.0e-9
                and request.service_age_at(simulation_time) + 1.0e-9
                >= self.config.service_order_protection_age_seconds
            )
        )

    def _service_order_inversions(
        self,
        passages: Sequence[CoordinatedVehiclePassage],
        *,
        request_by_id: Mapping[str, ICVRequest],
        simulation_time: float,
        service_order_exempt_vehicle_ids: AbstractSet[str] = frozenset(),
        service_order_priority_vehicle_ids: AbstractSet[str] = frozenset(),
    ) -> int:
        inversions = 0
        for older in passages:
            if older.vehicle_id in service_order_exempt_vehicle_ids:
                continue
            older_request = request_by_id[older.vehicle_id]
            if not self._service_order_protected(
                older_request,
                simulation_time=simulation_time,
                priority_vehicle_ids=service_order_priority_vehicle_ids,
            ):
                continue
            for later in passages:
                if later.vehicle_id in service_order_exempt_vehicle_ids:
                    continue
                later_request = request_by_id[later.vehicle_id]
                if (
                    later_request.request_time <= older_request.request_time + 1.0e-9
                    or not self.reservation_manager.movements_conflict(
                        older.movement_id, later.movement_id
                    )
                ):
                    continue
                inversions += int(
                    later.target_stopline_time < older.target_stopline_time - 1.0e-9
                )
        return inversions

    def _service_order_inversion_details(
        self,
        passages: Sequence[CoordinatedVehiclePassage],
        *,
        request_by_id: Mapping[str, ICVRequest],
        simulation_time: float,
        service_order_exempt_vehicle_ids: AbstractSet[str] = frozenset(),
        service_order_priority_vehicle_ids: AbstractSet[str] = frozenset(),
    ) -> tuple[dict[str, Any], ...]:
        details: list[dict[str, Any]] = []
        for older in passages:
            if older.vehicle_id in service_order_exempt_vehicle_ids:
                continue
            older_request = request_by_id[older.vehicle_id]
            if not self._service_order_protected(
                older_request,
                simulation_time=simulation_time,
                priority_vehicle_ids=service_order_priority_vehicle_ids,
            ):
                continue
            for later in passages:
                if later.vehicle_id in service_order_exempt_vehicle_ids:
                    continue
                later_request = request_by_id[later.vehicle_id]
                if (
                    later_request.request_time <= older_request.request_time + 1.0e-9
                    or not self.reservation_manager.movements_conflict(
                        older.movement_id, later.movement_id
                    )
                    or later.target_stopline_time >= older.target_stopline_time - 1.0e-9
                ):
                    continue
                details.append(
                    {
                        "older_vehicle_id": older.vehicle_id,
                        "older_request_time": older_request.request_time,
                        "older_target_time": older.target_stopline_time,
                        "later_vehicle_id": later.vehicle_id,
                        "later_request_time": later_request.request_time,
                        "later_target_time": later.target_stopline_time,
                    }
                )
        return tuple(details)

    def _all_windows_safe(
        self,
        windows: Sequence[ReservationWindow],
        *,
        controlled_ids: set[str],
    ) -> bool:
        for index, left in enumerate(windows):
            for right in windows[index + 1 :]:
                if (
                    left.vehicle_id not in controlled_ids
                    and right.vehicle_id not in controlled_ids
                ):
                    continue
                if _pair_is_conditionally_nonblocking(left, right):
                    continue
                same_lane = bool(
                    left.lane_id and right.lane_id and left.lane_id == right.lane_id
                )
                if same_lane and abs(left.entry_time - right.entry_time) + 1.0e-9 < (
                    self.reservation_manager.config.same_lane_headway_seconds
                ):
                    return False
                if self.reservation_manager.movements_conflict(
                    left.movement_id, right.movement_id
                ) and not self.reservation_manager.windows_have_safe_pet(
                    left,
                    right,
                    minimum_pet=self._minimum_pet_for_window_pair(left, right),
                ):
                    return False
        return True

    def _unsafe_window_pairs(
        self,
        windows: Sequence[ReservationWindow],
        *,
        controlled_ids: set[str],
    ) -> tuple[dict[str, Any], ...]:
        violations: list[dict[str, Any]] = []
        for index, left in enumerate(windows):
            for right in windows[index + 1 :]:
                if (
                    left.vehicle_id not in controlled_ids
                    and right.vehicle_id not in controlled_ids
                ) or _pair_is_conditionally_nonblocking(left, right):
                    continue
                same_lane = bool(
                    left.lane_id and right.lane_id and left.lane_id == right.lane_id
                )
                same_lane_violation = bool(
                    same_lane
                    and abs(left.entry_time - right.entry_time) + 1.0e-9
                    < self.reservation_manager.config.same_lane_headway_seconds
                )
                conflicting = self.reservation_manager.movements_conflict(
                    left.movement_id, right.movement_id
                )
                intervals = self.reservation_manager.pair_conflict_intervals(
                    left, right
                )
                pet_violation = bool(
                    conflicting
                    and not self.reservation_manager.windows_have_safe_pet(
                        left,
                        right,
                        minimum_pet=self._minimum_pet_for_window_pair(left, right),
                    )
                )
                if not same_lane_violation and not pet_violation:
                    continue
                violations.append(
                    {
                        "left": left.vehicle_id,
                        "right": right.vehicle_id,
                        "left_source": left.source,
                        "right_source": right.source,
                        "left_entry": left.entry_time,
                        "right_entry": right.entry_time,
                        "same_lane_violation": same_lane_violation,
                        "pet_violation": pet_violation,
                        "intervals": intervals,
                    }
                )
        return tuple(violations)

    def _minimum_pet_for_window_pair(
        self,
        left: ReservationWindow,
        right: ReservationWindow,
    ) -> float:
        return self.reservation_manager.minimum_pet_for_pair(left, right)

    def _conflict_schedule(
        self,
        windows: Sequence[ReservationWindow],
        *,
        controlled_ids: set[str],
    ) -> tuple[PairwiseConflictSchedule, ...]:
        rows: list[PairwiseConflictSchedule] = []
        for index, left in enumerate(windows):
            for right in windows[index + 1 :]:
                if (
                    left.vehicle_id not in controlled_ids
                    and right.vehicle_id not in controlled_ids
                ):
                    continue
                if _pair_is_conditionally_nonblocking(left, right):
                    continue
                for (
                    left_interval,
                    right_interval,
                ) in self.reservation_manager.pair_conflict_intervals(left, right):
                    rows.append(
                        PairwiseConflictSchedule(
                            first_vehicle_id=left.vehicle_id,
                            second_vehicle_id=right.vehicle_id,
                            first_interval=left_interval,
                            second_interval=right_interval,
                            pet_seconds=_interval_pet(left_interval, right_interval),
                        )
                    )
        return tuple(rows)


def deterministic_joint_occupancies(
    occupancies: Sequence[ReservationWindow],
    *,
    vehicle_states: Mapping[str, Any],
    stopped_speed_threshold: float = 0.1,
    hard_approaching_hdv_ids: AbstractSet[str] | None = None,
) -> tuple[tuple[ReservationWindow, ...], tuple[str, ...]]:
    """Separate hard HDV occupancies from uncertain yielding trajectories.

    A stopped native HDV has a multimodal future: it may start or keep yielding.
    Recreating an accelerating occupancy from the current time on every tick
    produces a horizon that can never expire. Such vehicles remain visible to
    SUMO priority and TTC/PET checks, and belong in the learned probabilistic
    HDV forecast rather than this deterministic occupancy set. A moving HDV is
    always retained: even when it could still yield, its current trajectory is
    a physical occupancy that the joint plan must schedule around. An HDV
    already inside the junction always remains a hard occupancy.
    """

    if stopped_speed_threshold < 0.0:
        raise ValueError("stopped_speed_threshold must be non-negative.")
    kept: list[ReservationWindow] = []
    deferred: set[str] = set()
    for occupancy in occupancies:
        state = vehicle_states.get(occupancy.vehicle_id)
        approaching_hdv = bool(
            state is not None
            and getattr(state, "vehicle_type", "") == "HDV"
            and not bool(getattr(state, "inside_target_junction", False))
        )
        stopped_hdv = bool(
            approaching_hdv
            and float(getattr(state, "speed", 0.0)) <= stopped_speed_threshold + 1.0e-9
        )
        # A stopped HDV is probabilistic only when no controlled ICV owes it
        # statutory priority.  Otherwise dropping it from the deterministic
        # schedule lets the projector assign an immediate slot that the live
        # legal/TTC/PET gate must reject forever.  The controller supplies the
        # exact SUMO priority set; legacy callers without that evidence retain
        # the conservative probabilistic treatment.
        stopped_legal_priority_hdv = bool(
            stopped_hdv
            and hard_approaching_hdv_ids is not None
            and occupancy.vehicle_id in hard_approaching_hdv_ids
        )
        if stopped_hdv and not stopped_legal_priority_hdv:
            deferred.add(occupancy.vehicle_id)
            continue
        if stopped_legal_priority_hdv:
            kept.append(replace(occupancy, blocks_until_vehicle_clears=True))
            continue
        kept.append(occupancy)
    return tuple(kept), tuple(sorted(deferred))


def _pair_is_conditionally_nonblocking(
    left: ReservationWindow,
    right: ReservationWindow,
) -> bool:
    return bool(
        left.vehicle_id in right.nonblocking_vehicle_ids
        or right.vehicle_id in left.nonblocking_vehicle_ids
    )


def _is_controlled_icv_conflict_profile_blocker(
    window: ReservationWindow,
) -> bool:
    """Identify deterministic ICV passages whose order can be tracked."""

    return window.source in {
        "active_icv_grant",
        "icv_crossing_commitment",
        "icv_inside_intersection",
        "joint_startup_right_locked",
        "v26_transactional_st_graph",
    }


def _is_reliable_native_hdv_conflict_profile_blocker(
    window: ReservationWindow,
) -> bool:
    """Accept only finite, lane-resolved native HDV predictions as predecessors."""

    geometry_resolved_source = window.source in {
        "sumo_native_hdv_approach_prediction",
        "sumo_native_hdv_internal_geometry",
    }
    return bool(
        (
            geometry_resolved_source
            or (
                window.source == "sumo_native_hdv"
                and not window.blocks_until_vehicle_clears
            )
        )
        and window.geometry_lane_id
        and math.isfinite(window.entry_time)
        and math.isfinite(window.exit_time)
    )


def teacher_joint_action(
    requests: Sequence[ICVRequest],
    *,
    simulation_time: float,
    minimum_entry_speed: float = 4.0,
    maximum_entry_speed: float = 13.89,
) -> JointCoordinationAction:
    """ETA/fairness teacher used only to bootstrap the new action contract."""

    # Service debt shifts a waiting vehicle's effective arrival into the past.
    # This retains ETA efficiency for moving traffic and provides a strict
    # anti-starvation gradient after a vehicle has been forced to wait.
    ordered = sorted(
        requests,
        key=lambda request: (
            float(request.estimated_arrival_time)
            - min(60.0, request.service_age_at(simulation_time)),
            -request.service_age_at(simulation_time),
            request.request_time,
            request.vehicle_id,
        ),
    )
    count = max(len(ordered), 1)
    intents = tuple(
        VehiclePassageIntent(
            vehicle_id=request.vehicle_id,
            priority=1.0 - index / count,
            desired_arrival_time=max(
                simulation_time, float(request.estimated_arrival_time)
            ),
            target_crossing_speed=min(
                maximum_entry_speed,
                max(minimum_entry_speed, float(request.speed)),
            ),
            flexibility=0.5,
        )
        for index, request in enumerate(ordered)
    )
    return JointCoordinationAction(
        simulation_time=simulation_time,
        intents=intents,
        source="eta_fairness_joint_teacher",
    )


def _arrival_time_bounds(
    *,
    distance: float,
    speed: float,
    minimum_entry_speed: float,
    maximum_entry_speed: float,
    maximum_acceleration: float,
    comfortable_deceleration: float,
) -> tuple[float, float | None]:
    distance = max(0.0, float(distance))
    speed = max(0.0, float(speed))
    if distance <= 1.0e-9:
        return 0.0, 0.0
    capped_speed = min(speed, maximum_entry_speed)
    acceleration_distance = max(
        0.0,
        (maximum_entry_speed**2 - capped_speed**2) / (2.0 * maximum_acceleration),
    )
    if acceleration_distance + 1.0e-9 >= distance:
        earliest = (
            math.sqrt(capped_speed**2 + 2.0 * maximum_acceleration * distance)
            - capped_speed
        ) / maximum_acceleration
    else:
        earliest = (maximum_entry_speed - capped_speed) / maximum_acceleration + (
            distance - acceleration_distance
        ) / maximum_entry_speed
    earliest = max(earliest, 1.0e-3)

    if speed <= 1.0e-3:
        # A stationary vehicle cannot satisfy the rolling lower-speed bound.
        # It can still receive a safe plan, but that plan is correctly labelled
        # as requiring a start/stop manoeuvre rather than a no-stop passage.
        return earliest, None
    if speed <= minimum_entry_speed:
        required_acceleration = (minimum_entry_speed**2 - speed**2) / (2.0 * distance)
        latest = 2.0 * distance / max(speed + minimum_entry_speed, 1.0e-6)
        if required_acceleration > maximum_acceleration + 1.0e-9:
            return earliest, None
    else:
        deceleration_distance = (speed**2 - minimum_entry_speed**2) / (
            2.0 * comfortable_deceleration
        )
        if deceleration_distance + 1.0e-9 >= distance:
            terminal_speed = math.sqrt(
                max(0.0, speed**2 - 2.0 * comfortable_deceleration * distance)
            )
            latest = (speed - terminal_speed) / comfortable_deceleration
        else:
            latest = (speed - minimum_entry_speed) / comfortable_deceleration + (
                distance - deceleration_distance
            ) / minimum_entry_speed
    return earliest, latest if latest + 1.0e-9 >= earliest else None


def _predicted_stopline_speed(
    request: ICVRequest,
    *,
    planning_time: float,
    entry_time: float,
    config: JointCoordinationConfig,
) -> float:
    distance = max(0.0, float(request.distance_to_stop_line))
    speed = min(config.maximum_entry_speed_mps, max(0.0, float(request.speed)))
    duration = max(0.0, float(entry_time) - float(planning_time))
    if distance <= config.stopline_release_distance_m or duration <= 1.0e-6:
        return speed
    acceleration = 2.0 * (distance - speed * duration) / (duration * duration)
    acceleration = min(
        config.maximum_acceleration_mps2,
        max(-config.comfortable_deceleration_mps2, acceleration),
    )
    return min(
        config.maximum_entry_speed_mps,
        max(0.0, speed + acceleration * duration),
    )


def _cubic_speed_profile_is_feasible(
    *,
    distance: float,
    initial_speed: float,
    duration: float,
    terminal_speed: float,
    minimum_speed: float,
    maximum_speed: float,
    maximum_acceleration: float,
    maximum_deceleration: float,
) -> bool:
    """Validate a no-stop cubic trajectory between two speed boundary values."""

    values = (
        distance,
        initial_speed,
        duration,
        terminal_speed,
        minimum_speed,
        maximum_speed,
        maximum_acceleration,
        maximum_deceleration,
    )
    if not all(math.isfinite(value) for value in values):
        return False
    if (
        distance <= 0.0
        or duration <= 0.0
        or initial_speed < minimum_speed
        or terminal_speed < minimum_speed
        or maximum_speed <= 0.0
        or maximum_acceleration <= 0.0
        or maximum_deceleration <= 0.0
    ):
        return False
    cubic = ((initial_speed + terminal_speed) * duration - 2.0 * distance) / (
        duration**3
    )
    quadratic = (3.0 * distance - (2.0 * initial_speed + terminal_speed) * duration) / (
        duration**2
    )
    start_acceleration = 2.0 * quadratic
    end_acceleration = 6.0 * cubic * duration + 2.0 * quadratic
    if (
        min(start_acceleration, end_acceleration) < -maximum_deceleration - 1.0e-9
        or max(start_acceleration, end_acceleration) > maximum_acceleration + 1.0e-9
    ):
        return False
    speeds = [initial_speed, terminal_speed]
    if abs(cubic) > 1.0e-12:
        stationary_acceleration_time = -quadratic / (3.0 * cubic)
        if 0.0 < stationary_acceleration_time < duration:
            speeds.append(
                3.0 * cubic * stationary_acceleration_time**2
                + 2.0 * quadratic * stationary_acceleration_time
                + initial_speed
            )
    return bool(
        min(speeds) + 1.0e-9 >= minimum_speed and max(speeds) <= maximum_speed + 1.0e-9
    )


def _descending_speed_grid(upper: float, lower: float, step: float) -> list[float]:
    if upper + 1.0e-9 < lower or step <= 0.0:
        return []
    count = int(math.floor((upper - lower) / step + 1.0e-9))
    values = [upper - index * step for index in range(count + 1)]
    values.extend((upper, lower))
    return sorted({round(float(value), 9) for value in values}, reverse=True)


def _conflict_profile_efficiency_score(
    *,
    clearance_time: float,
    planning_time: float,
    control_interval_seconds: float,
    speed_cap_mps: float,
    entry_time: float,
) -> tuple[int, float, float, float]:
    """Rank safe profiles at the executor's temporal resolution.

    Clearance differences inside one control tick cannot be executed or
    observed reliably.  Within that tick, prefer the faster feasible profile
    so a few milliseconds of extra projected PET do not create seconds of
    downstream travel-time loss.
    """

    values = (
        clearance_time,
        planning_time,
        control_interval_seconds,
        speed_cap_mps,
        entry_time,
    )
    if not all(math.isfinite(float(value)) for value in values):
        raise ValueError("Conflict-profile score inputs must be finite.")
    if control_interval_seconds <= 0.0 or speed_cap_mps < 0.0:
        raise ValueError("Conflict-profile score bounds are invalid.")
    clearance_cycle = int(
        math.ceil(
            max(0.0, clearance_time - planning_time) / control_interval_seconds - 1.0e-9
        )
    )
    return clearance_cycle, -speed_cap_mps, clearance_time, entry_time


def _time_grid(
    lower: float,
    upper: float,
    step: float,
    *,
    anchors: Iterable[float] = (),
) -> list[float]:
    if upper + 1.0e-9 < lower:
        return []
    count = int(math.floor((upper - lower) / step + 1.0e-9))
    values = [lower + index * step for index in range(count + 1)]
    values.extend((lower, upper))
    values.extend(value for value in anchors if lower <= value <= upper)
    return sorted({round(float(value), 9) for value in values})


def _unit_interval(values: np.ndarray) -> tuple[float, ...]:
    clipped = np.clip(np.asarray(values, np.float32), 0.0, 1.0)
    return tuple(float(value) for value in clipped)


def _interval_pet(left: tuple[float, float], right: tuple[float, float]) -> float:
    if left[1] <= right[0]:
        return right[0] - left[1]
    if right[1] <= left[0]:
        return left[0] - right[1]
    return 0.0
