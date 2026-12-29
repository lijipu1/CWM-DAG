from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import AbstractSet, Mapping, Sequence

from src.control.efss_residual import (
    EarliestFeasibleSafeSlot,
    ResidualCoordinationAction,
    ResidualVehicleIntent,
)
from src.control.spatiotemporal_reservation import (
    ReservationWindow,
    SpatiotemporalReservationManager,
)
from src.phase.icv_request import ICVRequest


TRANSACTIONAL_ST_GRAPH_SCHEMA = (
    "transactional_st_graph_v7_atomic_icv_predecessor_dependencies"
)


@dataclass(frozen=True)
class TransactionalSTGraphConfig:
    traversal_seconds: float = 6.5
    planning_horizon_seconds: float = 30.0
    maximum_schedule_delay_seconds: float = 8.0
    maximum_entries: int = 32
    control_interval_seconds: float = 0.1
    comfortable_deceleration_mps2: float = 2.8
    maximum_deceleration_mps2: float = 4.5
    stopline_buffer_m: float = 1.0
    service_order_protection_age_seconds: float = 4.0
    service_order_protection_distance_m: float = 3.0
    strict_actor_timing: bool = False
    enforce_service_order_protection: bool = True
    # When configured, Actor/service priority may reorder vehicles only inside
    # one physical-arrival band. This keeps the graph work-conserving: a much
    # later service claimant cannot reserve an otherwise usable early gap.
    work_conserving_arrival_band_seconds: float | None = None

    def __post_init__(self) -> None:
        values = (
            self.traversal_seconds,
            self.planning_horizon_seconds,
            self.maximum_schedule_delay_seconds,
            self.maximum_entries,
            self.control_interval_seconds,
            self.comfortable_deceleration_mps2,
            self.maximum_deceleration_mps2,
            self.stopline_buffer_m,
            self.service_order_protection_age_seconds,
            self.service_order_protection_distance_m,
        )
        if min(values) <= 0.0:
            raise ValueError("Transactional ST-Graph values must be positive.")
        if self.comfortable_deceleration_mps2 > self.maximum_deceleration_mps2:
            raise ValueError("Transactional stopping bounds are inconsistent.")
        if not isinstance(self.strict_actor_timing, bool) or not isinstance(
            self.enforce_service_order_protection, bool
        ):
            raise ValueError("Transactional policy-boundary flags must be boolean.")
        if self.work_conserving_arrival_band_seconds is not None and (
            not math.isfinite(float(self.work_conserving_arrival_band_seconds))
            or float(self.work_conserving_arrival_band_seconds) <= 0.0
        ):
            raise ValueError(
                "ST-Graph work-conserving arrival band must be positive."
            )


@dataclass(frozen=True)
class STGraphSnapshot:
    version: int
    windows: tuple[ReservationWindow, ...]


@dataclass(frozen=True)
class STGraphViolation:
    left_vehicle_id: str
    right_vehicle_id: str
    reason: str


@dataclass(frozen=True)
class STGraphRejection:
    vehicle_id: str
    reason: str


@dataclass(frozen=True)
class STGraphConflictProfileProposal:
    vehicle_id: str
    entry_time: float
    entry_speed_mps: float
    speed_cap_mps: float
    control_distance_m: float
    predecessor_ids: tuple[str, ...]
    minimum_pet_seconds: float
    fallback_entry_time: float
    execution_minimum_pet_seconds: float | None = None
    successor_ids: tuple[str, ...] = ()
    successor_minimum_pet_seconds: float | None = None
    successor_execution_minimum_pet_seconds: float | None = None
    maximum_entry_speed_mps: float | None = None

    def __post_init__(self) -> None:
        values = (
            self.entry_time,
            self.entry_speed_mps,
            self.speed_cap_mps,
            self.control_distance_m,
            self.minimum_pet_seconds,
            self.fallback_entry_time,
        )
        if not self.vehicle_id or not all(math.isfinite(value) for value in values):
            raise ValueError("ST-Graph conflict-profile proposal is invalid.")
        if (
            min(
                self.entry_speed_mps,
                self.speed_cap_mps,
                self.control_distance_m,
                self.minimum_pet_seconds,
            )
            <= 0
        ):
            raise ValueError("ST-Graph conflict-profile bounds must be positive.")
        if self.fallback_entry_time + 1.0e-9 < self.entry_time:
            raise ValueError("ST-Graph fallback entry must not precede its profile.")
        if self.maximum_entry_speed_mps is not None and (
            not math.isfinite(float(self.maximum_entry_speed_mps))
            or float(self.maximum_entry_speed_mps) <= 0.0
        ):
            raise ValueError("ST-Graph physical speed cap must be positive.")
        execution_minimum = self.execution_pet_seconds
        if (
            not math.isfinite(execution_minimum)
            or execution_minimum <= 0.0
            or execution_minimum > self.minimum_pet_seconds + 1.0e-9
        ):
            raise ValueError(
                "ST-Graph execution PET must be positive and no greater than "
                "the planning PET."
            )
        if len(self.predecessor_ids) != len(set(self.predecessor_ids)) or len(
            self.successor_ids
        ) != len(set(self.successor_ids)):
            raise ValueError("ST-Graph conflict-profile dependencies are invalid.")
        if not self.predecessor_ids and not self.successor_ids:
            raise ValueError("ST-Graph conflict profile requires a dependency.")
        if set(self.predecessor_ids) & set(self.successor_ids):
            raise ValueError(
                "ST-Graph profile predecessor and successor sets must be disjoint."
            )
        if bool(self.successor_ids) != bool(
            self.successor_minimum_pet_seconds is not None
        ):
            raise ValueError("ST-Graph successors require exactly one planning PET.")
        if self.successor_ids:
            successor_planning = float(self.successor_minimum_pet_seconds)
            successor_execution = self.successor_execution_pet_seconds
            if (
                not math.isfinite(successor_planning)
                or successor_planning <= 0.0
                or not math.isfinite(successor_execution)
                or successor_execution <= 0.0
                or successor_execution > successor_planning + 1.0e-9
            ):
                raise ValueError(
                    "ST-Graph successor PET values are invalid or inconsistent."
                )
        elif self.successor_execution_minimum_pet_seconds is not None:
            raise ValueError("ST-Graph successor execution PET has no successor.")

    @property
    def execution_pet_seconds(self) -> float:
        return float(
            self.minimum_pet_seconds
            if self.execution_minimum_pet_seconds is None
            else self.execution_minimum_pet_seconds
        )

    @property
    def successor_execution_pet_seconds(self) -> float:
        if self.successor_minimum_pet_seconds is None:
            raise ValueError("ST-Graph conflict profile has no successor PET.")
        return float(
            self.successor_minimum_pet_seconds
            if self.successor_execution_minimum_pet_seconds is None
            else self.successor_execution_minimum_pet_seconds
        )


@dataclass(frozen=True)
class PreparedResidualPassage:
    vehicle_id: str
    movement_id: str
    lane_id: str
    entry_time: float
    exit_time: float
    target_entry_speed_mps: float
    efss_earliest_entry_time: float
    physical_earliest_entry_time: float
    requested_delay_seconds: float
    decoder_shift_seconds: float
    service_priority: float
    predicted_entry_speed_mps: float | None = None
    conflict_profile_speed_cap_mps: float | None = None
    conflict_profile_control_distance_m: float = 0.0
    conflict_profile_predecessor_ids: tuple[str, ...] = ()
    conflict_profile_minimum_pet_seconds: float | None = None
    conflict_profile_planning_minimum_pet_seconds: float | None = None
    conflict_profile_successor_ids: tuple[str, ...] = ()
    conflict_profile_successor_minimum_pet_seconds: float | None = None
    conflict_profile_successor_planning_minimum_pet_seconds: float | None = None
    conflict_profile_fallback_entry_time: float | None = None
    transaction_predecessor_ids: tuple[str, ...] = ()

    def as_window(self) -> ReservationWindow:
        return ReservationWindow(
            vehicle_id=self.vehicle_id,
            movement_id=self.movement_id,
            lane_id=self.lane_id,
            entry_time=self.entry_time,
            exit_time=self.exit_time,
            natural_entry_time=self.physical_earliest_entry_time,
            source="v26_transactional_st_graph",
            predicted_entry_speed_mps=(
                self.target_entry_speed_mps
                if self.predicted_entry_speed_mps is None
                else self.predicted_entry_speed_mps
            ),
            conflict_profile_speed_cap_mps=(
                self.conflict_profile_speed_cap_mps
            ),
            conflict_profile_control_distance_m=(
                self.conflict_profile_control_distance_m
            ),
            conflict_profile_predecessor_ids=(
                self.conflict_profile_predecessor_ids
            ),
            conflict_profile_minimum_pet_seconds=(
                self.conflict_profile_minimum_pet_seconds
            ),
            conflict_profile_successor_ids=(self.conflict_profile_successor_ids),
            conflict_profile_successor_minimum_pet_seconds=(
                self.conflict_profile_successor_minimum_pet_seconds
            ),
        )


@dataclass(frozen=True)
class EarliestSafeStoppingProfile:
    vehicle_id: str
    target_speed_mps: float
    commanded_deceleration_mps2: float
    required_deceleration_mps2: float
    reason: str


@dataclass(frozen=True)
class STGraphTransaction:
    transaction_id: str
    base_version: int
    simulation_time: float
    prepared_passages: tuple[PreparedResidualPassage, ...]
    external_windows: tuple[ReservationWindow, ...]
    rejections: tuple[STGraphRejection, ...]
    violations: tuple[STGraphViolation, ...]
    stopping_profiles: tuple[EarliestSafeStoppingProfile, ...]
    ready_to_commit: bool
    schema_version: str = TRANSACTIONAL_ST_GRAPH_SCHEMA


@dataclass(frozen=True)
class STGraphCommitResult:
    transaction_id: str
    committed: bool
    new_version: int
    passages: tuple[PreparedResidualPassage, ...]
    rejections: tuple[STGraphRejection, ...]
    violations: tuple[STGraphViolation, ...]
    stopping_profiles: tuple[EarliestSafeStoppingProfile, ...]
    status: str


class TransactionalSTGraph:
    """Versioned two-phase reservation graph with fail-closed rollback.

    Normal infeasibility is data, not an exception. Exceptions are reserved for
    malformed API inputs and broken schemas. A transaction either commits all
    staged windows against one immutable snapshot or commits none of them.
    """

    def __init__(
        self,
        reservation_manager: SpatiotemporalReservationManager,
        config: TransactionalSTGraphConfig | None = None,
        *,
        initial_windows: Sequence[ReservationWindow] = (),
    ) -> None:
        self.reservation_manager = reservation_manager
        self.config = config or TransactionalSTGraphConfig(
            traversal_seconds=reservation_manager.config.traversal_seconds,
            planning_horizon_seconds=reservation_manager.config.planning_horizon_seconds,
            maximum_schedule_delay_seconds=reservation_manager.config.maximum_delay_seconds,
        )
        self._windows = tuple(initial_windows)
        self._version = 0
        self._transaction_counter = 0

    def snapshot(self) -> STGraphSnapshot:
        return STGraphSnapshot(self._version, self._windows)

    def prepare(
        self,
        *,
        action: ResidualCoordinationAction,
        requests: Sequence[ICVRequest],
        efss_by_vehicle: Mapping[str, EarliestFeasibleSafeSlot],
        fixed_windows: Sequence[ReservationWindow] = (),
        committed_windows: Sequence[ReservationWindow] = (),
        statutory_precedence_pairs: AbstractSet[tuple[str, str]] = frozenset(),
        service_order_priority_vehicle_ids: AbstractSet[str] = frozenset(),
        conflict_profile_proposals: Mapping[
            str, STGraphConflictProfileProposal
        ] | None = None,
    ) -> STGraphTransaction:
        snapshot = self.snapshot()
        now = float(action.simulation_time)
        request_by_id = {request.vehicle_id: request for request in requests}
        intent_by_id = {intent.vehicle_id: intent for intent in action.intents}
        unknown = set(intent_by_id) - set(request_by_id)
        if unknown:
            raise ValueError(
                f"Residual action references unknown ICVs: {sorted(unknown)}"
            )
        profile_proposals = conflict_profile_proposals or {}
        unknown_profiles = set(profile_proposals) - set(intent_by_id)
        if unknown_profiles:
            raise ValueError(
                "Conflict-profile proposals reference unknown residual intents: "
                f"{sorted(unknown_profiles)}"
            )
        external = self._deduplicated_external_windows(
            (*snapshot.windows, *fixed_windows, *committed_windows)
        )
        blockers = list(external)
        prepared: list[PreparedResidualPassage] = []
        rejections: list[STGraphRejection] = []
        stopping_profiles: list[EarliestSafeStoppingProfile] = []
        ordered_intents = self._ordered_intents(
            action.intents,
            simulation_time=now,
            request_by_id=request_by_id,
            statutory_precedence_pairs=statutory_precedence_pairs,
            service_order_priority_vehicle_ids=(
                service_order_priority_vehicle_ids
            ),
        )
        for intent in ordered_intents[: self.config.maximum_entries]:
            request = request_by_id[intent.vehicle_id]
            baseline = efss_by_vehicle.get(intent.vehicle_id)
            rejection_reason = self._request_rejection_reason(request, baseline)
            if rejection_reason is not None:
                rejections.append(STGraphRejection(intent.vehicle_id, rejection_reason))
                stopping_profiles.append(
                    self._stopping_profile(request, rejection_reason)
                )
                continue
            assert baseline is not None
            desired_entry = max(
                baseline.earliest_entry_time,
                min(intent.target_entry_time, baseline.latest_entry_time),
            )
            passage = self._prepared_conflict_profile(
                proposal=profile_proposals.get(intent.vehicle_id),
                request=request,
                intent=intent,
                baseline=baseline,
                blockers=blockers,
                simulation_time=now,
                desired_entry=desired_entry,
            )
            if passage is None:
                entry = self.reservation_manager.next_safe_entry(
                    movement_id=request.movement_id,
                    lane_id=request.lane_id,
                    initial_entry=desired_entry,
                    blockers=blockers,
                    candidate_vehicle_id=request.vehicle_id,
                    predicted_entry_speed_mps=intent.target_entry_speed_mps,
                )
                if (
                    self.config.strict_actor_timing
                    and entry > desired_entry + 1.0e-6
                ):
                    reason = "actor_slot_conflict_rejected"
                    rejections.append(STGraphRejection(intent.vehicle_id, reason))
                    stopping_profiles.append(
                        self._stopping_profile(request, reason)
                    )
                    continue
                latest = min(
                    baseline.latest_entry_time,
                    now + self.config.planning_horizon_seconds,
                    desired_entry + self.config.maximum_schedule_delay_seconds,
                )
                if entry > latest + 1.0e-9:
                    reason = "no_transactional_slot_within_bounds"
                    rejections.append(STGraphRejection(intent.vehicle_id, reason))
                    stopping_profiles.append(self._stopping_profile(request, reason))
                    continue
                passage = PreparedResidualPassage(
                    vehicle_id=request.vehicle_id,
                    movement_id=request.movement_id,
                    lane_id=request.lane_id,
                    entry_time=entry,
                    exit_time=entry + self.config.traversal_seconds,
                    target_entry_speed_mps=intent.target_entry_speed_mps,
                    efss_earliest_entry_time=baseline.earliest_entry_time,
                    physical_earliest_entry_time=(
                        baseline.trajectory_earliest_entry_time
                        if baseline.trajectory_earliest_entry_time is not None
                        else baseline.natural_entry_time
                    ),
                    requested_delay_seconds=intent.slot_delay_seconds,
                    decoder_shift_seconds=max(0.0, entry - desired_entry),
                    service_priority=intent.service_priority,
                )
            transaction_predecessor_ids = tuple(
                sorted(
                    {
                        window.vehicle_id
                        for window in blockers
                        if window.source == "v26_transactional_st_graph"
                        and window.vehicle_id != request.vehicle_id
                        and request.vehicle_id not in window.nonblocking_vehicle_ids
                        and window.entry_time <= passage.entry_time + 1.0e-9
                        and (
                            self.reservation_manager.same_entry_stream(
                                request.movement_id,
                                request.lane_id,
                                window.movement_id,
                                window.lane_id,
                            )
                            or (
                                self.reservation_manager.movements_conflict(
                                    request.movement_id, window.movement_id
                                )
                                and self.reservation_manager.pair_conflict_intervals(
                                    passage.as_window(), window
                                )
                            )
                        )
                    }
                )
            )
            passage = replace(
                passage,
                transaction_predecessor_ids=transaction_predecessor_ids,
            )
            prepared.append(passage)
            blockers.append(passage.as_window())
        overflow = ordered_intents[self.config.maximum_entries :]
        for intent in overflow:
            reason = "transaction_capacity_exceeded"
            rejections.append(STGraphRejection(intent.vehicle_id, reason))
            stopping_profiles.append(
                self._stopping_profile(request_by_id[intent.vehicle_id], reason)
            )
        controlled_ids = {passage.vehicle_id for passage in prepared}
        violations = self._violations(
            (*external, *(passage.as_window() for passage in prepared)),
            controlled_ids=controlled_ids,
        )
        if violations:
            for passage in prepared:
                reason = "transaction_validation_rollback"
                if not any(row.vehicle_id == passage.vehicle_id for row in rejections):
                    rejections.append(STGraphRejection(passage.vehicle_id, reason))
                    stopping_profiles.append(
                        self._stopping_profile(request_by_id[passage.vehicle_id], reason)
                    )
        self._transaction_counter += 1
        return STGraphTransaction(
            transaction_id=f"st_tx_{self._transaction_counter:08d}",
            base_version=snapshot.version,
            simulation_time=now,
            prepared_passages=tuple(prepared),
            external_windows=external,
            rejections=tuple(rejections),
            violations=violations,
            stopping_profiles=tuple(stopping_profiles),
            ready_to_commit=bool(not violations),
        )

    def commit(self, transaction: STGraphTransaction) -> STGraphCommitResult:
        if transaction.schema_version != TRANSACTIONAL_ST_GRAPH_SCHEMA:
            raise ValueError("Unsupported ST-Graph transaction schema.")
        if transaction.base_version != self._version:
            return self._rollback_result(transaction, "stale_snapshot_rollback")
        if not transaction.ready_to_commit or transaction.violations:
            return self._rollback_result(transaction, "validation_rollback")
        prepared_windows = tuple(
            passage.as_window() for passage in transaction.prepared_passages
        )
        controlled_ids = {window.vehicle_id for window in prepared_windows}
        violations = self._violations(
            (*transaction.external_windows, *prepared_windows),
            controlled_ids=controlled_ids,
        )
        if violations:
            replaced = replace(
                transaction,
                violations=violations,
                ready_to_commit=False,
            )
            return self._rollback_result(replaced, "commit_revalidation_rollback")
        self._windows = (*self._windows, *prepared_windows)
        self._version += 1
        return STGraphCommitResult(
            transaction_id=transaction.transaction_id,
            committed=True,
            new_version=self._version,
            passages=transaction.prepared_passages,
            rejections=transaction.rejections,
            violations=(),
            stopping_profiles=transaction.stopping_profiles,
            status="committed",
        )

    def _rollback_result(
        self, transaction: STGraphTransaction, status: str
    ) -> STGraphCommitResult:
        return STGraphCommitResult(
            transaction_id=transaction.transaction_id,
            committed=False,
            new_version=self._version,
            passages=(),
            rejections=transaction.rejections,
            violations=transaction.violations,
            stopping_profiles=transaction.stopping_profiles,
            status=status,
        )

    @staticmethod
    def _deduplicated_external_windows(
        windows: Sequence[ReservationWindow],
    ) -> tuple[ReservationWindow, ...]:
        by_id: dict[str, ReservationWindow] = {}
        for window in windows:
            previous = by_id.get(window.vehicle_id)
            if previous is not None and previous != window:
                # The most recent physical representation is authoritative.
                if window.source in {
                    "icv_inside_intersection",
                    "icv_crossing_commitment",
                    "sumo_native_hdv",
                }:
                    by_id[window.vehicle_id] = window
                continue
            by_id[window.vehicle_id] = window
        return tuple(
            sorted(
                by_id.values(),
                key=lambda item: (item.entry_time, item.exit_time, item.vehicle_id),
            )
        )

    def _ordered_intents(
        self,
        intents: Sequence[ResidualVehicleIntent],
        *,
        simulation_time: float,
        request_by_id: Mapping[str, ICVRequest],
        statutory_precedence_pairs: AbstractSet[tuple[str, str]],
        service_order_priority_vehicle_ids: AbstractSet[str],
    ) -> tuple[ResidualVehicleIntent, ...]:
        by_id = {intent.vehicle_id: intent for intent in intents}
        if not by_id:
            return ()
        predecessors: dict[str, set[str]] = {vehicle_id: set() for vehicle_id in by_id}
        for priority_id, yielding_id in statutory_precedence_pairs:
            if priority_id in by_id and yielding_id in by_id and priority_id != yielding_id:
                predecessors[yielding_id].add(priority_id)
        physical_order = sorted(
            (request_by_id[vehicle_id] for vehicle_id in by_id),
            key=lambda item: (
                item.distance_to_stop_line,
                item.request_time,
                item.vehicle_id,
            ),
        )
        for leader_index, leader in enumerate(physical_order):
            for follower in physical_order[leader_index + 1 :]:
                if self.reservation_manager.same_entry_stream(
                    leader.movement_id,
                    leader.lane_id,
                    follower.movement_id,
                    follower.lane_id,
                ):
                    predecessors[follower.vehicle_id].add(leader.vehicle_id)
        arrival_band_seconds = self.config.work_conserving_arrival_band_seconds
        def executable_arrival(vehicle_id: str) -> float:
            return max(
                request_by_id[vehicle_id].estimated_arrival_time,
                by_id[vehicle_id].target_entry_time,
            )

        arrival_origin = min(executable_arrival(vehicle_id) for vehicle_id in by_id)

        def hard_service_protected(vehicle_id: str) -> bool:
            if not self.config.enforce_service_order_protection:
                return False
            request = request_by_id[vehicle_id]
            return bool(
                request.waiting_time
                >= self.config.service_order_protection_age_seconds - 1.0e-9
                or (
                    request.distance_to_stop_line
                    <= self.config.service_order_protection_distance_m + 1.0e-9
                    and request.service_age_at(simulation_time) + 1.0e-9
                    >= self.config.service_order_protection_age_seconds
                )
            )

        def arrival_band(vehicle_id: str) -> int:
            if arrival_band_seconds is None:
                return 0
            offset = max(
                0.0,
                executable_arrival(vehicle_id) - arrival_origin,
            )
            return int(math.floor(offset / float(arrival_band_seconds) + 1.0e-12))

        remaining = set(by_id)
        ordered: list[ResidualVehicleIntent] = []
        while remaining:
            ready = [
                vehicle_id
                for vehicle_id in remaining
                if not (predecessors[vehicle_id] & remaining)
            ]
            if not ready:
                # A malformed precedence cycle is an infeasible preference, not
                # a runtime crash. Stable physical order breaks the cycle.
                ready = list(remaining)
            selected = max(
                ready,
                key=lambda vehicle_id: (
                    int(hard_service_protected(vehicle_id)),
                    (
                        request_by_id[vehicle_id].waiting_time
                        if hard_service_protected(vehicle_id)
                        else 0.0
                    ),
                    -arrival_band(vehicle_id),
                    int(
                        self._service_order_protected(
                            request_by_id[vehicle_id],
                            simulation_time=simulation_time,
                            priority_vehicle_ids=(
                                service_order_priority_vehicle_ids
                            ),
                        )
                    ),
                    (
                        request_by_id[vehicle_id].service_age_at(simulation_time)
                        if self._service_order_protected(
                            request_by_id[vehicle_id],
                            simulation_time=simulation_time,
                            priority_vehicle_ids=(
                                service_order_priority_vehicle_ids
                            ),
                        )
                        else 0.0
                    ),
                    by_id[vehicle_id].service_priority,
                    request_by_id[vehicle_id].service_age_at(
                        max(request_by_id[vehicle_id].request_time, simulation_time)
                    ),
                    -request_by_id[vehicle_id].estimated_arrival_time,
                    -request_by_id[vehicle_id].request_time,
                    vehicle_id,
                ),
            )
            ordered.append(by_id[selected])
            remaining.remove(selected)
        return tuple(ordered)

    def ordered_intents(
        self,
        intents: Sequence[ResidualVehicleIntent],
        *,
        simulation_time: float,
        request_by_id: Mapping[str, ICVRequest],
        statutory_precedence_pairs: AbstractSet[tuple[str, str]] = frozenset(),
        service_order_priority_vehicle_ids: AbstractSet[str] = frozenset(),
    ) -> tuple[ResidualVehicleIntent, ...]:
        """Expose the deterministic transaction order to proposal builders."""

        return self._ordered_intents(
            intents,
            simulation_time=simulation_time,
            request_by_id=request_by_id,
            statutory_precedence_pairs=statutory_precedence_pairs,
            service_order_priority_vehicle_ids=(
                service_order_priority_vehicle_ids
            ),
        )

    def _service_order_protected(
        self,
        request: ICVRequest,
        *,
        simulation_time: float,
        priority_vehicle_ids: AbstractSet[str],
    ) -> bool:
        """Keep a learned preference from starving an established request."""

        if not self.config.enforce_service_order_protection:
            return False
        return bool(
            request.vehicle_id in priority_vehicle_ids
            or request.waiting_time
            >= self.config.service_order_protection_age_seconds - 1.0e-9
            or (
                request.distance_to_stop_line
                <= self.config.service_order_protection_distance_m + 1.0e-9
                and request.service_age_at(simulation_time) + 1.0e-9
                >= self.config.service_order_protection_age_seconds
            )
        )

    def _prepared_conflict_profile(
        self,
        *,
        proposal: STGraphConflictProfileProposal | None,
        request: ICVRequest,
        intent: ResidualVehicleIntent,
        baseline: EarliestFeasibleSafeSlot,
        blockers: Sequence[ReservationWindow],
        simulation_time: float,
        desired_entry: float,
    ) -> PreparedResidualPassage | None:
        """Validate one rolling proposal against the immutable transaction view."""

        if proposal is None or proposal.vehicle_id != request.vehicle_id:
            return None
        physical_speed_cap = proposal.maximum_entry_speed_mps
        if physical_speed_cap is not None and (
            proposal.entry_speed_mps > float(physical_speed_cap) + 1.0e-9
            or proposal.speed_cap_mps > float(physical_speed_cap) + 1.0e-9
        ):
            return None
        entry = float(proposal.entry_time)
        # A conflict profile is a separately proven terminal-speed trajectory.
        # ``trajectory_earliest_entry_time`` belongs to the ordinary EFSS
        # fallback and can be later solely because that fallback has a much
        # lower terminal speed. Reusing it here makes the profile generator and
        # the atomic validator disagree about the same feasible set.
        physical_earliest = baseline.natural_entry_time
        actor_profile_floor = max(simulation_time, physical_earliest) + max(
            0.0, float(intent.slot_delay_seconds)
        )
        latest = min(
            baseline.latest_entry_time,
            simulation_time + self.config.planning_horizon_seconds,
        )
        if (
            entry + 1.0e-9
            < actor_profile_floor
            or entry > latest + 1.0e-9
        ):
            return None
        blocker_by_id = {window.vehicle_id: window for window in blockers}
        dependency_ids = set(proposal.predecessor_ids) | set(proposal.successor_ids)
        if not dependency_ids <= set(blocker_by_id):
            return None
        if any(
            entry + 1.0e-9
            < blocker_by_id[predecessor_id].entry_time
            + self.config.control_interval_seconds
            for predecessor_id in proposal.predecessor_ids
            if blocker_by_id[predecessor_id].source
            == "sumo_native_hdv_approach_prediction"
        ):
            return None
        verified_entry = self.reservation_manager.next_safe_entry(
            movement_id=request.movement_id,
            lane_id=request.lane_id,
            initial_entry=entry,
            blockers=blockers,
            candidate_vehicle_id=request.vehicle_id,
            predicted_entry_speed_mps=proposal.entry_speed_mps,
            conflict_profile_speed_cap_mps=proposal.speed_cap_mps,
            conflict_profile_control_distance_m=proposal.control_distance_m,
            conflict_profile_predecessor_ids=proposal.predecessor_ids,
            conflict_profile_minimum_pet_seconds=proposal.minimum_pet_seconds,
            conflict_profile_successor_ids=proposal.successor_ids,
            conflict_profile_successor_minimum_pet_seconds=(
                proposal.successor_minimum_pet_seconds
            ),
        )
        if abs(verified_entry - entry) > 1.0e-6:
            return None
        verified_fallback_entry = self.reservation_manager.next_safe_entry(
            movement_id=request.movement_id,
            lane_id=request.lane_id,
            initial_entry=desired_entry,
            blockers=blockers,
            candidate_vehicle_id=request.vehicle_id,
            predicted_entry_speed_mps=intent.target_entry_speed_mps,
        )
        # The point-profile path may intentionally start after the ordinary
        # full-junction fallback.  The proposal contract stores a fallback
        # that is safe *after* that profile, so exact equality with the
        # earliest ordinary entry is too strict and can reject a valid
        # transaction (or, upstream, trigger the dataclass ordering error).
        # Preserve the lower bound from the ordinary solver, then validate the
        # declared fallback timestamp itself against the same immutable view.
        declared_fallback_entry = float(proposal.fallback_entry_time)
        if declared_fallback_entry + 1.0e-9 < float(verified_fallback_entry):
            return None
        verified_declared_fallback = self.reservation_manager.next_safe_entry(
            movement_id=request.movement_id,
            lane_id=request.lane_id,
            initial_entry=declared_fallback_entry,
            blockers=blockers,
            candidate_vehicle_id=request.vehicle_id,
            predicted_entry_speed_mps=intent.target_entry_speed_mps,
        )
        if abs(verified_declared_fallback - declared_fallback_entry) > 1.0e-6:
            return None
        candidate = ReservationWindow(
            vehicle_id=request.vehicle_id,
            movement_id=request.movement_id,
            lane_id=request.lane_id,
            entry_time=entry,
            exit_time=entry + self.config.traversal_seconds,
            natural_entry_time=baseline.natural_entry_time,
            source="v26_transactional_st_graph",
            predicted_entry_speed_mps=proposal.entry_speed_mps,
            conflict_profile_speed_cap_mps=proposal.speed_cap_mps,
            conflict_profile_control_distance_m=proposal.control_distance_m,
            conflict_profile_predecessor_ids=proposal.predecessor_ids,
            conflict_profile_minimum_pet_seconds=proposal.minimum_pet_seconds,
            conflict_profile_successor_ids=proposal.successor_ids,
            conflict_profile_successor_minimum_pet_seconds=(
                proposal.successor_minimum_pet_seconds
            ),
        )
        minimum_pet = proposal.minimum_pet_seconds
        for predecessor_id in proposal.predecessor_ids:
            predecessor = blocker_by_id[predecessor_id]
            intervals = self.reservation_manager.pair_conflict_intervals(
                candidate, predecessor
            )
            if not intervals or any(
                follower[0] + 1.0e-9 < leader[1] + minimum_pet
                for follower, leader in intervals
            ):
                return None
        successor_minimum_pet = proposal.successor_minimum_pet_seconds
        for successor_id in proposal.successor_ids:
            successor = blocker_by_id[successor_id]
            intervals = self.reservation_manager.pair_conflict_intervals(
                candidate, successor
            )
            if successor_minimum_pet is None or not intervals or any(
                leader[1] + successor_minimum_pet > follower[0] + 1.0e-9
                for leader, follower in intervals
            ):
                return None
        return PreparedResidualPassage(
            vehicle_id=request.vehicle_id,
            movement_id=request.movement_id,
            lane_id=request.lane_id,
            entry_time=entry,
            exit_time=entry + self.config.traversal_seconds,
            # The profile speed is the terminal speed used to prove its
            # conflict-point PET.  Executing the Actor's unprofiled speed here
            # would invalidate that proof even though the transaction metadata
            # still claimed the profile was active.
            target_entry_speed_mps=proposal.entry_speed_mps,
            efss_earliest_entry_time=baseline.earliest_entry_time,
            physical_earliest_entry_time=(
                baseline.natural_entry_time
            ),
            requested_delay_seconds=intent.slot_delay_seconds,
            decoder_shift_seconds=max(0.0, entry - actor_profile_floor),
            service_priority=intent.service_priority,
            predicted_entry_speed_mps=proposal.entry_speed_mps,
            conflict_profile_speed_cap_mps=proposal.speed_cap_mps,
            conflict_profile_control_distance_m=proposal.control_distance_m,
            conflict_profile_predecessor_ids=proposal.predecessor_ids,
            # The initial transaction must satisfy the conservative planning
            # target.  Once committed, rolling state revalidation uses the
            # explicit execution floor so prediction guard-band consumption
            # does not invalidate a still-safe passage.
            conflict_profile_minimum_pet_seconds=(proposal.execution_pet_seconds),
            conflict_profile_planning_minimum_pet_seconds=(
                proposal.minimum_pet_seconds
            ),
            conflict_profile_successor_ids=proposal.successor_ids,
            conflict_profile_successor_minimum_pet_seconds=(
                proposal.successor_execution_pet_seconds
                if proposal.successor_ids
                else None
            ),
            conflict_profile_successor_planning_minimum_pet_seconds=(
                proposal.successor_minimum_pet_seconds
            ),
            conflict_profile_fallback_entry_time=proposal.fallback_entry_time,
        )

    @staticmethod
    def _request_rejection_reason(
        request: ICVRequest,
        baseline: EarliestFeasibleSafeSlot | None,
    ) -> str | None:
        if baseline is None:
            return "missing_efss_baseline"
        if request.inside_conflict_zone:
            return "already_internal"
        if not request.downstream_available:
            return "downstream_blocked"
        return None

    def _violations(
        self,
        windows: Sequence[ReservationWindow],
        *,
        controlled_ids: set[str],
    ) -> tuple[STGraphViolation, ...]:
        violations: list[STGraphViolation] = []
        for index, left in enumerate(windows):
            for right in windows[index + 1 :]:
                if left.vehicle_id not in controlled_ids and right.vehicle_id not in controlled_ids:
                    continue
                if (
                    left.vehicle_id in right.nonblocking_vehicle_ids
                    or right.vehicle_id in left.nonblocking_vehicle_ids
                ):
                    continue
                same_entry_stream = self.reservation_manager.same_entry_stream(
                    left.movement_id,
                    left.lane_id,
                    right.movement_id,
                    right.lane_id,
                )
                if same_entry_stream and abs(
                    left.entry_time - right.entry_time
                ) + 1.0e-9 < (
                    self.reservation_manager.config.same_lane_headway_seconds
                ):
                    violations.append(
                        STGraphViolation(
                            left.vehicle_id,
                            right.vehicle_id,
                            "same_lane_headway_violation",
                        )
                    )
                if self.reservation_manager.movements_conflict(
                    left.movement_id, right.movement_id
                ) and not self.reservation_manager.windows_have_safe_pet(left, right):
                    violations.append(
                        STGraphViolation(
                            left.vehicle_id,
                            right.vehicle_id,
                            "minimum_pet_violation",
                        )
                    )
        return tuple(violations)

    def _stopping_profile(
        self, request: ICVRequest, reason: str
    ) -> EarliestSafeStoppingProfile:
        available_distance = max(
            0.1,
            float(request.distance_to_stop_line) - self.config.stopline_buffer_m,
        )
        required = float(request.speed) ** 2 / (2.0 * available_distance)
        commanded = min(
            self.config.maximum_deceleration_mps2,
            max(self.config.comfortable_deceleration_mps2, required),
        )
        target_speed = max(
            0.0,
            float(request.speed)
            - commanded * self.config.control_interval_seconds,
        )
        return EarliestSafeStoppingProfile(
            vehicle_id=request.vehicle_id,
            target_speed_mps=target_speed,
            commanded_deceleration_mps2=commanded,
            required_deceleration_mps2=required,
            reason=reason,
        )
