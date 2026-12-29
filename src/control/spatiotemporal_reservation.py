from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Iterable, Literal, Sequence

from src.phase.icv_request import ICVRequest


@dataclass(frozen=True)
class ReservationConfig:
    minimum_pet: float = 1.5
    traversal_seconds: float = 1.8
    maximum_delay_seconds: float = 12.0
    maximum_new_reservations: int = 8
    validity_grace_seconds: float = 3.0
    planning_horizon_seconds: float = 8.0
    missed_slot_tolerance_seconds: float = 1.0
    entry_lateness_tolerance_seconds: float | None = None
    same_lane_headway_seconds: float = 0.8
    conflict_entry_offset_seconds: float = 0.0
    conflict_occupancy_seconds: float | None = None
    conflict_point_path_distance_m: float | None = None
    conflict_prediction_acceleration_mps2: float = 2.6
    conflict_prediction_speed_limit_mps: float = 13.89
    conflict_vehicle_length_m: float = 5.0
    conflict_clearance_buffer_m: float = 1.0
    minimum_conflict_occupancy_seconds: float = 1.0
    full_merge_interval_lock: bool = False

    def __post_init__(self) -> None:
        if self.minimum_pet < 0.0:
            raise ValueError("minimum_pet must be non-negative")
        if not isinstance(self.full_merge_interval_lock, bool):
            raise ValueError("full_merge_interval_lock must be boolean")
        if self.traversal_seconds <= 0.0:
            raise ValueError("traversal_seconds must be positive")
        if self.maximum_delay_seconds < 0.0:
            raise ValueError("maximum_delay_seconds must be non-negative")
        if self.maximum_new_reservations < 1:
            raise ValueError("maximum_new_reservations must be positive")
        if self.validity_grace_seconds < 0.0:
            raise ValueError("validity_grace_seconds must be non-negative")
        if self.planning_horizon_seconds <= 0.0:
            raise ValueError("planning_horizon_seconds must be positive")
        if self.missed_slot_tolerance_seconds < 0.0:
            raise ValueError("missed_slot_tolerance_seconds must be non-negative")
        if (
            self.entry_lateness_tolerance_seconds is not None
            and self.entry_lateness_tolerance_seconds < 0.0
        ):
            raise ValueError("entry_lateness_tolerance_seconds must be non-negative")
        if self.same_lane_headway_seconds < 0.0:
            raise ValueError("same_lane_headway_seconds must be non-negative")
        if self.conflict_entry_offset_seconds < 0.0:
            raise ValueError("conflict_entry_offset_seconds must be non-negative")
        occupancy = (
            self.traversal_seconds
            if self.conflict_occupancy_seconds is None
            else self.conflict_occupancy_seconds
        )
        if occupancy <= 0.0:
            raise ValueError("conflict_occupancy_seconds must be positive")
        if (
            self.conflict_entry_offset_seconds + occupancy
            > self.traversal_seconds + 1e-9
        ):
            raise ValueError("conflict sub-window must fit within traversal_seconds")
        if (
            self.conflict_point_path_distance_m is not None
            and self.conflict_point_path_distance_m <= 0.0
        ):
            raise ValueError("conflict_point_path_distance_m must be positive")
        physical_values = (
            self.conflict_prediction_acceleration_mps2,
            self.conflict_prediction_speed_limit_mps,
            self.conflict_vehicle_length_m,
            self.minimum_conflict_occupancy_seconds,
        )
        if min(physical_values) <= 0.0 or self.conflict_clearance_buffer_m < 0.0:
            raise ValueError("conflict-point prediction bounds are invalid")


@dataclass(frozen=True)
class ReservationWindow:
    vehicle_id: str
    movement_id: str
    entry_time: float
    exit_time: float
    natural_entry_time: float
    source: str = "icv_request"
    lane_id: str = ""
    occupancy_is_conflict_interval: bool = False
    nonblocking_vehicle_ids: frozenset[str] = frozenset()
    blocks_until_vehicle_clears: bool = False
    predicted_entry_speed_mps: float | None = None
    predicted_entry_delay_seconds: float = 0.0
    conflict_profile_speed_cap_mps: float | None = None
    conflict_profile_control_distance_m: float = 0.0
    conflict_profile_predecessor_ids: tuple[str, ...] = ()
    conflict_profile_minimum_pet_seconds: float | None = None
    conflict_profile_successor_ids: tuple[str, ...] = ()
    conflict_profile_successor_minimum_pet_seconds: float | None = None
    geometry_lane_id: str = ""

    def __post_init__(self) -> None:
        if not self.vehicle_id or not self.movement_id:
            raise ValueError("reservation identifiers must be non-empty")
        if self.exit_time < self.entry_time:
            raise ValueError("reservation exit_time must not precede entry_time")
        if self.predicted_entry_speed_mps is not None and (
            not math.isfinite(self.predicted_entry_speed_mps)
            or self.predicted_entry_speed_mps < 0.0
        ):
            raise ValueError(
                "predicted_entry_speed_mps must be finite and non-negative"
            )
        if (
            not math.isfinite(self.predicted_entry_delay_seconds)
            or self.predicted_entry_delay_seconds < 0.0
        ):
            raise ValueError(
                "predicted_entry_delay_seconds must be finite and non-negative"
            )
        if self.conflict_profile_speed_cap_mps is not None and (
            not math.isfinite(self.conflict_profile_speed_cap_mps)
            or self.conflict_profile_speed_cap_mps <= 0.0
        ):
            raise ValueError(
                "conflict_profile_speed_cap_mps must be finite and positive"
            )
        if (
            self.conflict_profile_minimum_pet_seconds is not None
            and (
                not math.isfinite(self.conflict_profile_minimum_pet_seconds)
                or self.conflict_profile_minimum_pet_seconds <= 0.0
            )
        ):
            raise ValueError(
                "conflict_profile_minimum_pet_seconds must be finite and positive"
            )
        if (
            self.conflict_profile_successor_minimum_pet_seconds is not None
            and (
                not math.isfinite(
                    self.conflict_profile_successor_minimum_pet_seconds
                )
                or self.conflict_profile_successor_minimum_pet_seconds <= 0.0
            )
        ):
            raise ValueError(
                "conflict_profile_successor_minimum_pet_seconds must be finite "
                "and positive"
            )
        if (
            not math.isfinite(self.conflict_profile_control_distance_m)
            or self.conflict_profile_control_distance_m < 0.0
        ):
            raise ValueError(
                "conflict_profile_control_distance_m must be finite and non-negative"
            )
        if self.conflict_profile_speed_cap_mps is None and (
            self.conflict_profile_control_distance_m > 0.0
            or self.conflict_profile_predecessor_ids
            or self.conflict_profile_minimum_pet_seconds is not None
            or self.conflict_profile_successor_ids
            or self.conflict_profile_successor_minimum_pet_seconds is not None
        ):
            raise ValueError("Conflict-profile metadata requires a speed cap")
        predecessor_ids = self.conflict_profile_predecessor_ids
        successor_ids = self.conflict_profile_successor_ids
        if len(predecessor_ids) != len(set(predecessor_ids)) or len(
            successor_ids
        ) != len(set(successor_ids)):
            raise ValueError("Conflict-profile dependency identifiers must be unique")
        if set(predecessor_ids) & set(successor_ids):
            raise ValueError(
                "Conflict-profile predecessor and successor sets must be disjoint"
            )
        if bool(successor_ids) != bool(
            self.conflict_profile_successor_minimum_pet_seconds is not None
        ):
            raise ValueError(
                "Conflict-profile successors require exactly one successor PET"
            )

    @property
    def delay_seconds(self) -> float:
        return max(0.0, self.entry_time - self.natural_entry_time)


@dataclass(frozen=True)
class ReservationPlan:
    reservations: tuple[ReservationWindow, ...]
    rejected_vehicle_ids: tuple[str, ...]
    maximum_delay_seconds: float
    safe_conflicting_pair_count: int


ReservationOrdering = Literal[
    "earliest_arrival",
    "longest_wait",
    "movement_batch",
    "phase_prior",
]

RESERVATION_CANDIDATE_FEATURE_DIMENSION = 16


@dataclass(frozen=True)
class ReservationPlanCandidate:
    """A variable-content reservation plan exposed as one masked Actor action."""

    candidate_id: str
    ordering: ReservationOrdering
    planning_time: float
    plan: ReservationPlan
    feature_vector: tuple[float, ...]
    feasible: bool
    rejection_reasons: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.candidate_id:
            raise ValueError("reservation candidate_id must be non-empty")
        if len(self.feature_vector) != RESERVATION_CANDIDATE_FEATURE_DIMENSION:
            raise ValueError("reservation candidate feature dimension is invalid")


@dataclass(frozen=True)
class ReservationPlanSafetyResult:
    allowed: bool
    rejection_reasons: tuple[str, ...]


class SpatiotemporalReservationManager:
    """Greedy vehicle-level conflict-zone scheduler with a hard PET margin."""

    def __init__(
        self,
        conflict_matrix: dict[str, Any],
        config: ReservationConfig | None = None,
    ) -> None:
        self.conflict_matrix = conflict_matrix.get("matrix", conflict_matrix)
        self.config = config or ReservationConfig()

    def plan(
        self,
        *,
        requests: Sequence[ICVRequest],
        simulation_time: float,
        active_reservations: Sequence[ReservationWindow] = (),
        fixed_occupancies: Sequence[ReservationWindow] = (),
        ordering: ReservationOrdering = "earliest_arrival",
        phase_prior_movements: Sequence[str] = (),
        maximum_reservations: int | None = None,
    ) -> ReservationPlan:
        reservation_limit = (
            self.config.maximum_new_reservations
            if maximum_reservations is None
            else int(maximum_reservations)
        )
        if reservation_limit < 1:
            raise ValueError("maximum_reservations must be positive")
        blockers = list(active_reservations) + list(fixed_occupancies)
        planned: list[ReservationWindow] = []
        rejected: list[str] = []
        ordered = sorted(
            (
                request
                for request in requests
                if request.downstream_available and not request.inside_conflict_zone
            ),
            key=lambda request: self._ordering_key(
                request,
                simulation_time=simulation_time,
                ordering=ordering,
                phase_prior_movements=frozenset(phase_prior_movements),
            ),
        )
        for request in ordered:
            if len(planned) >= reservation_limit:
                rejected.append(request.vehicle_id)
                continue
            natural_entry = max(
                float(simulation_time), float(request.estimated_arrival_time)
            )
            if (
                natural_entry - simulation_time
                > self.config.planning_horizon_seconds + 1e-9
            ):
                rejected.append(request.vehicle_id)
                continue
            entry = self._first_safe_entry(
                movement_id=request.movement_id,
                lane_id=request.lane_id,
                initial_entry=natural_entry,
                blockers=blockers + planned,
                candidate_vehicle_id=request.vehicle_id,
            )
            if entry - simulation_time > self.config.planning_horizon_seconds + 1e-9:
                rejected.append(request.vehicle_id)
                continue
            if entry - natural_entry > self.config.maximum_delay_seconds + 1e-9:
                rejected.append(request.vehicle_id)
                continue
            planned.append(
                ReservationWindow(
                    vehicle_id=request.vehicle_id,
                    movement_id=request.movement_id,
                    entry_time=entry,
                    exit_time=entry + self.config.traversal_seconds,
                    natural_entry_time=natural_entry,
                    lane_id=request.lane_id,
                )
            )
        safe_pairs = sum(
            self.movements_conflict(left.movement_id, right.movement_id)
            and self.windows_have_safe_pet(left, right)
            for index, left in enumerate(tuple(active_reservations) + tuple(planned))
            for right in (tuple(active_reservations) + tuple(planned))[index + 1 :]
        )
        return ReservationPlan(
            reservations=tuple(planned),
            rejected_vehicle_ids=tuple(sorted(rejected)),
            maximum_delay_seconds=max(
                (reservation.delay_seconds for reservation in planned), default=0.0
            ),
            safe_conflicting_pair_count=int(safe_pairs),
        )

    def candidate_plans(
        self,
        *,
        requests: Sequence[ICVRequest],
        simulation_time: float,
        active_reservations: Sequence[ReservationWindow] = (),
        fixed_occupancies: Sequence[ReservationWindow] = (),
        phase_prior_movements: Sequence[str] = (),
        maximum_reservations: int | None = None,
    ) -> tuple[ReservationPlanCandidate, ...]:
        """Generate bounded, deterministic plan alternatives for a masked Actor."""

        orderings: tuple[ReservationOrdering, ...] = (
            "earliest_arrival",
            "longest_wait",
            "movement_batch",
            "phase_prior",
        )
        results: list[ReservationPlanCandidate] = []
        seen: set[tuple[tuple[str, float, float], ...]] = set()
        for ordering in orderings:
            plan = self.plan(
                requests=requests,
                simulation_time=simulation_time,
                active_reservations=active_reservations,
                fixed_occupancies=fixed_occupancies,
                ordering=ordering,
                phase_prior_movements=phase_prior_movements,
                maximum_reservations=maximum_reservations,
            )
            # Candidate identity is the resulting schedule, not the incidental
            # iteration order used to construct the same set of windows.
            signature = tuple(
                sorted(
                    (
                        item.vehicle_id,
                        round(item.entry_time, 6),
                        round(item.exit_time, 6),
                    )
                    for item in plan.reservations
                )
            )
            if signature in seen:
                continue
            seen.add(signature)
            safety = self.validate_plan(
                plan,
                requests=requests,
                active_reservations=active_reservations,
                fixed_occupancies=fixed_occupancies,
            )
            results.append(
                ReservationPlanCandidate(
                    candidate_id=f"reservation_{ordering}",
                    ordering=ordering,
                    planning_time=float(simulation_time),
                    plan=plan,
                    feature_vector=self.encode_plan_features(
                        plan,
                        requests=requests,
                        simulation_time=simulation_time,
                        active_reservations=active_reservations,
                        fixed_occupancies=fixed_occupancies,
                        phase_prior_movements=phase_prior_movements,
                        maximum_reservations=maximum_reservations,
                    ),
                    feasible=safety.allowed and bool(plan.reservations),
                    rejection_reasons=safety.rejection_reasons,
                )
            )
        return tuple(results)

    def validate_plan(
        self,
        plan: ReservationPlan,
        *,
        requests: Sequence[ICVRequest],
        active_reservations: Sequence[ReservationWindow] = (),
        fixed_occupancies: Sequence[ReservationWindow] = (),
    ) -> ReservationPlanSafetyResult:
        reasons: set[str] = set()
        request_by_vehicle = {request.vehicle_id: request for request in requests}
        reservations = tuple(plan.reservations)
        vehicle_ids = [item.vehicle_id for item in reservations]
        if len(vehicle_ids) != len(set(vehicle_ids)):
            reasons.add("duplicate_vehicle_reservation")
        for item in reservations:
            request = request_by_vehicle.get(item.vehicle_id)
            if request is None:
                reasons.add("unknown_vehicle")
                continue
            if request.movement_id != item.movement_id:
                reasons.add("movement_mismatch")
            if request.lane_id and item.lane_id and request.lane_id != item.lane_id:
                reasons.add("lane_mismatch")
            if not request.downstream_available or request.inside_conflict_zone:
                reasons.add("request_not_grantable")
            if item.delay_seconds > self.config.maximum_delay_seconds + 1e-9:
                reasons.add("maximum_delay_exceeded")
        all_windows = (
            tuple(active_reservations) + tuple(fixed_occupancies) + reservations
        )
        new_ids = set(vehicle_ids)
        for index, left in enumerate(all_windows):
            for right in all_windows[index + 1 :]:
                if left.vehicle_id not in new_ids and right.vehicle_id not in new_ids:
                    continue
                if _same_entry_stream(left, right):
                    separation = abs(left.entry_time - right.entry_time)
                    if separation + 1e-9 < self.config.same_lane_headway_seconds:
                        reasons.add("same_lane_headway_violation")
                if self.movements_conflict(
                    left.movement_id, right.movement_id
                ) and not (self.windows_have_safe_pet(left, right)):
                    reasons.add("minimum_pet_violation")
        return ReservationPlanSafetyResult(not reasons, tuple(sorted(reasons)))

    def encode_plan_features(
        self,
        plan: ReservationPlan,
        *,
        requests: Sequence[ICVRequest],
        simulation_time: float,
        active_reservations: Sequence[ReservationWindow] = (),
        fixed_occupancies: Sequence[ReservationWindow] = (),
        phase_prior_movements: Sequence[str] = (),
        maximum_reservations: int | None = None,
    ) -> tuple[float, ...]:
        reservations = tuple(plan.reservations)
        delays = [item.delay_seconds for item in reservations]
        request_by_id = {item.vehicle_id: item for item in requests}
        served_wait = sum(
            min(float(request_by_id[item.vehicle_id].waiting_time), 60.0)
            for item in reservations
            if item.vehicle_id in request_by_id
        )
        total_wait = sum(min(float(item.waiting_time), 60.0) for item in requests)
        phase_prior = frozenset(str(value) for value in phase_prior_movements)
        horizon = max(self.config.planning_horizon_seconds, 1e-6)
        capacity = max(
            self.config.maximum_new_reservations
            if maximum_reservations is None
            else int(maximum_reservations),
            1,
        )
        first_entry = min(
            (item.entry_time for item in reservations), default=simulation_time
        )
        last_exit = max(
            (item.exit_time for item in reservations), default=simulation_time
        )
        unique_movements = len({item.movement_id for item in reservations})
        immediate = sum(
            item.entry_time <= simulation_time + 1.0 for item in reservations
        )
        prior_count = sum(item.movement_id in phase_prior for item in reservations)
        conflicting_pairs = sum(
            self.movements_conflict(left.movement_id, right.movement_id)
            for index, left in enumerate(reservations)
            for right in reservations[index + 1 :]
        )
        pair_capacity = max(len(reservations) * (len(reservations) - 1) / 2.0, 1.0)
        values = (
            len(reservations) / capacity,
            len(plan.rejected_vehicle_ids) / max(len(requests), 1),
            max(delays, default=0.0) / max(self.config.maximum_delay_seconds, 1e-6),
            (sum(delays) / max(len(delays), 1))
            / max(self.config.maximum_delay_seconds, 1e-6),
            plan.safe_conflicting_pair_count / pair_capacity,
            conflicting_pairs / pair_capacity,
            unique_movements / 12.0,
            immediate / capacity,
            max(0.0, first_entry - simulation_time) / horizon,
            max(0.0, last_exit - simulation_time)
            / (horizon + self.config.traversal_seconds),
            served_wait / max(total_wait, 1.0),
            prior_count / max(len(reservations), 1),
            len(active_reservations) / capacity,
            len(fixed_occupancies) / max(capacity, 1),
            float(bool(reservations)),
            float(not plan.rejected_vehicle_ids),
        )
        return tuple(float(max(0.0, min(value, 1.0))) for value in values)

    def _ordering_key(
        self,
        request: ICVRequest,
        *,
        simulation_time: float,
        ordering: ReservationOrdering,
        phase_prior_movements: frozenset[str],
    ) -> tuple[float | str, ...]:
        natural_entry = max(
            float(simulation_time), float(request.estimated_arrival_time)
        )
        common = (
            request.request_time,
            request.distance_to_stop_line,
            request.vehicle_id,
        )
        if ordering == "earliest_arrival":
            return (
                natural_entry - min(float(request.waiting_time), 20.0) * 0.05,
                *common,
            )
        if ordering == "longest_wait":
            return (-float(request.waiting_time), natural_entry, *common)
        if ordering == "movement_batch":
            return (request.movement_id, natural_entry, *common)
        if ordering == "phase_prior":
            return (
                0.0 if request.movement_id in phase_prior_movements else 1.0,
                natural_entry,
                *common,
            )
        raise ValueError(f"unsupported reservation ordering: {ordering}")

    def _first_safe_entry(
        self,
        *,
        movement_id: str,
        lane_id: str,
        initial_entry: float,
        blockers: Iterable[ReservationWindow],
        candidate_vehicle_id: str | None = None,
        predicted_entry_speed_mps: float | None = None,
        predicted_entry_delay_seconds: float = 0.0,
        conflict_profile_speed_cap_mps: float | None = None,
        conflict_profile_control_distance_m: float = 0.0,
        conflict_profile_predecessor_ids: tuple[str, ...] = (),
        conflict_profile_minimum_pet_seconds: float | None = None,
        conflict_profile_successor_ids: tuple[str, ...] = (),
        conflict_profile_successor_minimum_pet_seconds: float | None = None,
    ) -> float:
        entry = float(initial_entry)
        relevant = sorted(
            (
                blocker
                for blocker in blockers
                if blocker.vehicle_id
                and (
                    candidate_vehicle_id is None
                    or candidate_vehicle_id not in blocker.nonblocking_vehicle_ids
                )
                and (
                    self.movements_conflict(movement_id, blocker.movement_id)
                    or _same_entry_stream_ids(
                        movement_id, lane_id, blocker.movement_id, blocker.lane_id
                    )
                )
            ),
            key=lambda blocker: (
                blocker.entry_time,
                blocker.exit_time,
                blocker.vehicle_id,
            ),
        )
        while True:
            exit_time = entry + self.config.traversal_seconds
            candidate = ReservationWindow(
                vehicle_id=candidate_vehicle_id or "candidate",
                movement_id=movement_id,
                entry_time=entry,
                exit_time=exit_time,
                natural_entry_time=entry,
                lane_id=lane_id,
                predicted_entry_speed_mps=predicted_entry_speed_mps,
                predicted_entry_delay_seconds=predicted_entry_delay_seconds,
                conflict_profile_speed_cap_mps=conflict_profile_speed_cap_mps,
                conflict_profile_control_distance_m=(
                    conflict_profile_control_distance_m
                ),
                conflict_profile_predecessor_ids=(
                    conflict_profile_predecessor_ids
                ),
                conflict_profile_minimum_pet_seconds=(
                    conflict_profile_minimum_pet_seconds
                ),
                conflict_profile_successor_ids=(conflict_profile_successor_ids),
                conflict_profile_successor_minimum_pet_seconds=(
                    conflict_profile_successor_minimum_pet_seconds
                ),
            )
            same_stream_blockers = [
                blocker
                for blocker in relevant
                if _same_entry_stream_ids(
                    movement_id, lane_id, blocker.movement_id, blocker.lane_id
                )
                and entry
                < blocker.entry_time + self.config.same_lane_headway_seconds - 1e-9
            ]
            if same_stream_blockers:
                entry = max(
                    entry,
                    max(
                        blocker.entry_time + self.config.same_lane_headway_seconds
                        for blocker in same_stream_blockers
                    ),
                )
                continue
            required_entries: list[float] = []
            for blocker in relevant:
                if not self.movements_conflict(movement_id, blocker.movement_id):
                    continue
                required_pet = self.minimum_pet_for_pair(candidate, blocker)
                for (
                    candidate_interval,
                    blocker_interval,
                ) in self._pair_conflict_intervals(candidate, blocker):
                    if _intervals_have_pet(
                        *candidate_interval,
                        *blocker_interval,
                        required_pet,
                    ):
                        continue
                    candidate_offset = candidate_interval[0] - entry
                    required_entries.append(
                        blocker_interval[1] + required_pet - candidate_offset
                    )
            if not required_entries:
                return entry
            entry = max(entry, max(required_entries))

    def movements_conflict(self, movement_a: str, movement_b: str) -> bool:
        if movement_a == movement_b:
            return False
        return bool(
            self.conflict_matrix.get(movement_a, {})
            .get(movement_b, {})
            .get("conflict", False)
        )

    def movements_have_merge_conflict(
        self, movement_a: str, movement_b: str
    ) -> bool:
        """Return whether a conflicting pair shares a downstream merge point."""

        if movement_a == movement_b:
            return False
        relation = self.conflict_matrix.get(movement_a, {}).get(movement_b, {})
        evidence = relation.get("geometry_evidence", {})
        return bool(
            relation.get("conflict", False)
            and (
                "merge" in tuple(relation.get("conflict_types", ()))
                or tuple(evidence.get("merge_points", ()))
            )
        )

    @staticmethod
    def same_entry_stream(
        movement_a: str,
        lane_a: str,
        movement_b: str,
        lane_b: str,
    ) -> bool:
        """Return whether two observations belong to one physical entry queue.

        SUMO may report a vehicle on successive lane segments while it approaches
        one junction.  Movement identity therefore has to survive lane-id changes;
        exact lane identity additionally preserves ordering before a shared lane
        branches into different movements.
        """

        return _same_entry_stream_ids(movement_a, lane_a, movement_b, lane_b)

    def windows_have_safe_pet(
        self,
        left: ReservationWindow,
        right: ReservationWindow,
        *,
        minimum_pet: float | None = None,
    ) -> bool:
        if not self.movements_conflict(left.movement_id, right.movement_id):
            return True
        required_pet = (
            self.minimum_pet_for_pair(left, right)
            if minimum_pet is None
            else float(minimum_pet)
        )
        if not math.isfinite(required_pet) or required_pet < 0.0:
            raise ValueError("minimum_pet must be finite and non-negative")
        return all(
            _intervals_have_pet(
                *left_interval,
                *right_interval,
                required_pet,
            )
            for left_interval, right_interval in self._pair_conflict_intervals(
                left, right
            )
        )

    def minimum_pet_for_pair(
        self,
        left: ReservationWindow,
        right: ReservationWindow,
    ) -> float:
        """Return a pair-specific profile margin or the global reservation margin."""

        profile_margins: list[float] = []
        if (
            left.conflict_profile_speed_cap_mps is not None
            and right.vehicle_id in left.conflict_profile_predecessor_ids
            and left.conflict_profile_minimum_pet_seconds is not None
        ):
            profile_margins.append(left.conflict_profile_minimum_pet_seconds)
        if (
            left.conflict_profile_speed_cap_mps is not None
            and right.vehicle_id in left.conflict_profile_successor_ids
            and left.conflict_profile_successor_minimum_pet_seconds is not None
        ):
            profile_margins.append(
                left.conflict_profile_successor_minimum_pet_seconds
            )
        if (
            right.conflict_profile_speed_cap_mps is not None
            and left.vehicle_id in right.conflict_profile_predecessor_ids
            and right.conflict_profile_minimum_pet_seconds is not None
        ):
            profile_margins.append(right.conflict_profile_minimum_pet_seconds)
        if (
            right.conflict_profile_speed_cap_mps is not None
            and left.vehicle_id in right.conflict_profile_successor_ids
            and right.conflict_profile_successor_minimum_pet_seconds is not None
        ):
            profile_margins.append(
                right.conflict_profile_successor_minimum_pet_seconds
            )
        return (
            max(profile_margins)
            if profile_margins
            else float(self.config.minimum_pet)
        )

    def pair_conflict_intervals(
        self,
        left: ReservationWindow,
        right: ReservationWindow,
    ) -> tuple[tuple[tuple[float, float], tuple[float, float]], ...]:
        """Expose the lane-resolved conflict intervals used by the hard validator."""

        if not self.movements_conflict(left.movement_id, right.movement_id):
            return ()
        return self._pair_conflict_intervals(left, right)

    def pair_conflict_path_distances(
        self,
        left: ReservationWindow,
        right: ReservationWindow,
    ) -> tuple[tuple[float, float], ...]:
        """Return lane-resolved path distances for each applicable conflict point."""

        if not self.movements_conflict(left.movement_id, right.movement_id):
            return ()
        if _uses_explicit_conflict_interval(left):
            return ()
        # The left window can still use its lane-resolved path distance when
        # the right-hand vehicle is already represented by a measured conflict
        # interval.  The right distance is informational in that case; its
        # timing remains the explicit interval above.
        distances: list[tuple[float, float]] = []
        for point in self._applicable_conflict_points(left, right):
            left_distance = point.get("distance_from_stop_line_a_m")
            right_distance = point.get("distance_from_stop_line_b_m")
            if isinstance(left_distance, (int, float)) and isinstance(
                right_distance, (int, float)
            ):
                distances.append((float(left_distance), float(right_distance)))
        return tuple(distances)

    def next_safe_entry(
        self,
        *,
        movement_id: str,
        lane_id: str,
        initial_entry: float,
        blockers: Iterable[ReservationWindow],
        candidate_vehicle_id: str | None = None,
        predicted_entry_speed_mps: float | None = None,
        predicted_entry_delay_seconds: float = 0.0,
        conflict_profile_speed_cap_mps: float | None = None,
        conflict_profile_control_distance_m: float = 0.0,
        conflict_profile_predecessor_ids: tuple[str, ...] = (),
        conflict_profile_minimum_pet_seconds: float | None = None,
        conflict_profile_successor_ids: tuple[str, ...] = (),
        conflict_profile_successor_minimum_pet_seconds: float | None = None,
    ) -> float:
        return self._first_safe_entry(
            movement_id=movement_id,
            lane_id=lane_id,
            initial_entry=initial_entry,
            blockers=blockers,
            candidate_vehicle_id=candidate_vehicle_id,
            predicted_entry_speed_mps=predicted_entry_speed_mps,
            predicted_entry_delay_seconds=predicted_entry_delay_seconds,
            conflict_profile_speed_cap_mps=conflict_profile_speed_cap_mps,
            conflict_profile_control_distance_m=(
                conflict_profile_control_distance_m
            ),
            conflict_profile_predecessor_ids=conflict_profile_predecessor_ids,
            conflict_profile_minimum_pet_seconds=(
                conflict_profile_minimum_pet_seconds
            ),
            conflict_profile_successor_ids=conflict_profile_successor_ids,
            conflict_profile_successor_minimum_pet_seconds=(
                conflict_profile_successor_minimum_pet_seconds
            ),
        )

    def _conflict_interval(self, window: ReservationWindow) -> tuple[float, float]:
        if _uses_explicit_conflict_interval(window):
            return float(window.entry_time), float(window.exit_time)
        occupancy = (
            self.config.traversal_seconds
            if self.config.conflict_occupancy_seconds is None
            else self.config.conflict_occupancy_seconds
        )
        start = (
            float(window.entry_time)
            + float(window.predicted_entry_delay_seconds)
            + self.config.conflict_entry_offset_seconds
        )
        return start, start + float(occupancy)

    def _pair_conflict_intervals(
        self,
        left: ReservationWindow,
        right: ReservationWindow,
    ) -> tuple[tuple[tuple[float, float], tuple[float, float]], ...]:
        if (not _uses_explicit_conflict_interval(left) and not left.lane_id) or (
            not _uses_explicit_conflict_interval(right) and not right.lane_id
        ):
            return ((self._conflict_interval(left), self._conflict_interval(right)),)
        relation = self.conflict_matrix.get(left.movement_id, {}).get(
            right.movement_id, {}
        )
        evidence = relation.get("geometry_evidence", {})
        applicable_merge_points = tuple(
            point
            for point in evidence.get("merge_points", ())
            if self._point_matches_window(point, "a", left)
            and self._point_matches_window(point, "b", right)
        )
        if self.config.full_merge_interval_lock and applicable_merge_points:
            return (
                (
                    (
                        float(left.entry_time)
                        + float(left.predicted_entry_delay_seconds),
                        float(left.exit_time)
                        + float(left.predicted_entry_delay_seconds),
                    ),
                    (
                        float(right.entry_time)
                        + float(right.predicted_entry_delay_seconds),
                        float(right.exit_time)
                        + float(right.predicted_entry_delay_seconds),
                    ),
                ),
            )
        points = self._applicable_conflict_points(left, right)
        intervals: list[tuple[tuple[float, float], tuple[float, float]]] = []
        for point in points:
            left_interval = self._point_interval(
                left,
                point.get("distance_from_stop_line_a_m"),
                conflicting_vehicle_id=right.vehicle_id,
            )
            right_interval = self._point_interval(
                right,
                point.get("distance_from_stop_line_b_m"),
                conflicting_vehicle_id=left.vehicle_id,
            )
            if left_interval is not None and right_interval is not None:
                intervals.append((left_interval, right_interval))
        if intervals:
            return tuple(intervals)
        if not points and self._pair_has_resolved_nonconflicting_lanes(
            left, right, evidence
        ):
            return ()
        return ((self._conflict_interval(left), self._conflict_interval(right)),)

    @staticmethod
    def _pair_has_resolved_nonconflicting_lanes(
        left: ReservationWindow,
        right: ReservationWindow,
        evidence: dict[str, Any],
    ) -> bool:
        if _uses_explicit_conflict_interval(left) or _uses_explicit_conflict_interval(
            right
        ):
            return False
        incoming_a = tuple(str(value) for value in evidence.get("incoming_lanes_a", ()))
        incoming_b = tuple(str(value) for value in evidence.get("incoming_lanes_b", ()))
        return bool(
            left.lane_id
            and right.lane_id
            and incoming_a
            and incoming_b
            and left.lane_id in incoming_a
            and right.lane_id in incoming_b
            and (evidence.get("crossing_points") or evidence.get("merge_points"))
        )

    def _applicable_conflict_points(
        self,
        left: ReservationWindow,
        right: ReservationWindow,
    ) -> tuple[dict[str, Any], ...]:
        relation = self.conflict_matrix.get(left.movement_id, {}).get(
            right.movement_id, {}
        )
        evidence = relation.get("geometry_evidence", {})
        points = tuple(evidence.get("crossing_points", ())) + tuple(
            evidence.get("merge_points", ())
        )
        return tuple(
            point
            for point in points
            if self._point_matches_window(point, "a", left)
            and self._point_matches_window(point, "b", right)
        )

    @staticmethod
    def _point_matches_window(
        point: dict[str, Any], side: str, window: ReservationWindow
    ) -> bool:
        lanes = tuple(str(value) for value in point.get(f"incoming_lanes_{side}", ()))
        geometry_lane = (
            window.geometry_lane_id
            if window.geometry_lane_id
            else ("" if _uses_explicit_conflict_interval(window) else window.lane_id)
        )
        # An explicit occupancy normally carries a current internal SUMO lane,
        # which cannot select an incoming-lane geometry row. Joint perception
        # may preserve the original incoming lane separately; use it whenever
        # available and retain the conservative all-points fallback otherwise.
        return not lanes or not geometry_lane or geometry_lane in lanes

    def _point_interval(
        self,
        window: ReservationWindow,
        distance_from_stop_line_m: Any,
        *,
        conflicting_vehicle_id: str,
    ) -> tuple[float, float] | None:
        if _uses_explicit_conflict_interval(window):
            return float(window.entry_time), float(window.exit_time)
        reference_distance = self.config.conflict_point_path_distance_m
        if reference_distance is None or not isinstance(
            distance_from_stop_line_m, (int, float)
        ):
            return None
        if window.predicted_entry_speed_mps is not None:
            distance = max(0.0, float(distance_from_stop_line_m))
            # A conflict profile is released at one declared path distance.
            # Every conflict point up to that boundary observes the cap,
            # including a future successor that is not one of the profile's
            # predecessors.  Downstream points retain the accelerating model
            # so the cap cannot leak past the executor's release boundary.
            profile_speed_cap_applies = bool(
                window.conflict_profile_speed_cap_mps is not None
                and (
                    conflicting_vehicle_id
                    in window.conflict_profile_predecessor_ids
                    or (
                        window.conflict_profile_control_distance_m > 0.0
                        and distance
                        <= window.conflict_profile_control_distance_m + 1.0e-9
                    )
                )
            )
            speed_limit = (
                float(window.conflict_profile_speed_cap_mps)
                if profile_speed_cap_applies
                else self.config.conflict_prediction_speed_limit_mps
            )
            entry_offset = _accelerating_travel_time(
                distance,
                speed=window.predicted_entry_speed_mps,
                acceleration=self.config.conflict_prediction_acceleration_mps2,
                speed_limit=speed_limit,
            )
            clearance_offset = _accelerating_travel_time(
                distance
                + self.config.conflict_vehicle_length_m
                + self.config.conflict_clearance_buffer_m,
                speed=window.predicted_entry_speed_mps,
                acceleration=self.config.conflict_prediction_acceleration_mps2,
                speed_limit=speed_limit,
            )
            physical_entry_time = float(window.entry_time) + float(
                window.predicted_entry_delay_seconds
            )
            start = physical_entry_time + entry_offset
            return (
                start,
                max(
                    start + self.config.minimum_conflict_occupancy_seconds,
                    physical_entry_time + clearance_offset,
                ),
            )
        occupancy = (
            self.config.traversal_seconds
            if self.config.conflict_occupancy_seconds is None
            else self.config.conflict_occupancy_seconds
        )
        available_offset = max(0.0, self.config.traversal_seconds - occupancy)
        normalized_distance = min(
            max(0.0, float(distance_from_stop_line_m)) / reference_distance,
            1.0,
        )
        start = (
            float(window.entry_time)
            + float(window.predicted_entry_delay_seconds)
            + normalized_distance * available_offset
        )
        return start, start + float(occupancy)


def _accelerating_travel_time(
    distance: float,
    *,
    speed: float,
    acceleration: float,
    speed_limit: float,
) -> float:
    distance = max(0.0, float(distance))
    speed = max(0.0, float(speed))
    acceleration = max(1.0e-6, float(acceleration))
    speed_limit = max(1.0e-6, float(speed_limit))
    if distance <= 1.0e-9:
        return 0.0
    if speed >= speed_limit - 1.0e-9:
        return distance / max(speed, 1.0e-6)
    acceleration_time = (speed_limit - speed) / acceleration
    acceleration_distance = (
        speed * acceleration_time
        + 0.5 * acceleration * acceleration_time * acceleration_time
    )
    if distance > acceleration_distance:
        return acceleration_time + (distance - acceleration_distance) / speed_limit
    return (
        math.sqrt(speed * speed + 2.0 * acceleration * distance) - speed
    ) / acceleration


def _intervals_have_pet(
    entry_a: float,
    exit_a: float,
    entry_b: float,
    exit_b: float,
    minimum_pet: float,
) -> bool:
    return (
        exit_a + minimum_pet <= entry_b + 1e-9 or exit_b + minimum_pet <= entry_a + 1e-9
    )


def _uses_explicit_conflict_interval(window: ReservationWindow) -> bool:
    return bool(
        window.occupancy_is_conflict_interval
        or window.source
        in {
            "sumo_native_hdv",
            "icv_inside_intersection",
            "icv_crossing_commitment",
        }
    )


def _same_entry_stream(left: ReservationWindow, right: ReservationWindow) -> bool:
    return _same_entry_stream_ids(
        left.movement_id,
        left.lane_id,
        right.movement_id,
        right.lane_id,
    )


def _same_entry_stream_ids(
    movement_a: str,
    lane_a: str,
    movement_b: str,
    lane_b: str,
) -> bool:
    return bool(movement_a == movement_b or (lane_a and lane_b and lane_a == lane_b))
