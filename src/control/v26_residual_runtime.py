from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from src.control.efss_residual import (
    EFSSConfig,
    EFSSRejection,
    EFSSResult,
    EarliestFeasibleSafeSlot,
    FeasibleSetResidualCodec,
    ResidualCoordinationAction,
    ResidualVehicleIntent,
    V26_CONTROL_SEMANTICS,
    compute_earliest_feasible_safe_slots,
)
from src.control.joint_coordination import (
    CoordinatedVehiclePassage,
    JointCoordinationAction,
    JointCoordinationConfig,
    JointCoordinationContext,
    JointCoordinationPlan,
    JointCoordinationProjector,
    PairwiseConflictSchedule,
    VehiclePassageIntent,
    _arrival_time_bounds,
    _is_reliable_native_hdv_conflict_profile_blocker,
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
    STGraphConflictProfileProposal,
    STGraphCommitResult,
    TransactionalSTGraph,
    TransactionalSTGraphConfig,
)
from src.phase.icv_request import ICVRequest


V26_COMPATIBILITY_ACTION_SOURCE = "v26_efss_residual_execution_adapter"


@dataclass(frozen=True)
class V26ProjectionAudit:
    efss_result: EFSSResult
    transaction_result: STGraphCommitResult
    raw_residual_action: np.ndarray
    shield_intervention_count: int
    transaction_schedule_shift_count: int
    requested_vehicle_count: int
    trajectory_coupling_shift_count: int = 0
    trajectory_coupling_shift_seconds: float = 0.0
    trajectory_terminal_speed_projection_count: int = 0
    trajectory_feasibility_rejection_count: int = 0

    @property
    def shield_intervention_rate(self) -> float:
        return self.shield_intervention_count / max(1, self.requested_vehicle_count)


@dataclass(frozen=True)
class TrajectoryFeasibleActionAudit:
    requested_vehicle_count: int
    feasible_vehicle_count: int
    speed_range_contraction_count: int
    entry_time_shift_count: int
    entry_time_shift_seconds: float
    rejected_vehicle_ids: tuple[str, ...]


class V26ResidualCoordinationProjector:
    """Compatibility boundary from v26 residual actions to executable plans."""

    control_semantics = V26_CONTROL_SEMANTICS

    def __init__(
        self,
        reservation_manager: SpatiotemporalReservationManager,
        config: JointCoordinationConfig,
        *,
        allow_future_after_dynamic_occupancy: bool = False,
        trajectory_maximum_deceleration_mps2: float | None = None,
        efss_maximum_slot_delay_seconds: float | None = None,
    ) -> None:
        self.reservation_manager = reservation_manager
        self.config = config
        trajectory_deceleration = (
            max(config.comfortable_deceleration_mps2, 4.5)
            if trajectory_maximum_deceleration_mps2 is None
            else float(trajectory_maximum_deceleration_mps2)
        )
        if not math.isfinite(trajectory_deceleration) or trajectory_deceleration <= 0.0:
            raise ValueError("Trajectory maximum deceleration must be positive.")
        efss_delay_horizon = (
            min(
                config.planning_horizon_seconds,
                reservation_manager.config.maximum_delay_seconds,
                config.maximum_residual_slot_delay_seconds,
            )
            if efss_maximum_slot_delay_seconds is None
            else min(
                config.planning_horizon_seconds,
                reservation_manager.config.maximum_delay_seconds,
                float(efss_maximum_slot_delay_seconds),
            )
        )
        if not math.isfinite(efss_delay_horizon) or efss_delay_horizon <= 0.0:
            raise ValueError("EFSS maximum slot delay must be finite and positive.")
        self.efss_config = EFSSConfig(
            maximum_controlled_icvs=config.maximum_controlled_icvs,
            planning_horizon_seconds=config.planning_horizon_seconds,
            maximum_slot_delay_seconds=efss_delay_horizon,
            minimum_entry_speed_mps=config.minimum_entry_speed_mps,
            maximum_entry_speed_mps=config.maximum_entry_speed_mps,
            maximum_acceleration_mps2=config.maximum_acceleration_mps2,
            minimum_effective_slot_delay_seconds=(config.control_interval_seconds),
            stopline_release_distance_m=config.stopline_release_distance_m,
            allow_future_after_dynamic_occupancy=(allow_future_after_dynamic_occupancy),
        )
        self.codec = FeasibleSetResidualCodec(self.efss_config)
        self.trajectory_planner = QuinticLongitudinalPlanner(
            SmoothTrajectoryConfig(
                control_interval_seconds=config.control_interval_seconds,
                maximum_acceleration_mps2=config.maximum_acceleration_mps2,
                maximum_deceleration_mps2=trajectory_deceleration,
                speed_limit_mps=config.maximum_entry_speed_mps,
            )
        )
        self.conflict_profile_projector = JointCoordinationProjector(
            reservation_manager,
            config,
        )
        self.latest_audit: V26ProjectionAudit | None = None

    def compute_efss(
        self,
        *,
        requests: Sequence[ICVRequest],
        simulation_time: float,
        fixed_occupancies: Sequence[ReservationWindow],
    ) -> EFSSResult:
        reservation_efss = self.compute_reservation_efss(
            requests=requests,
            simulation_time=simulation_time,
            fixed_occupancies=fixed_occupancies,
        )
        return self._trajectory_feasible_efss(
            reservation_efss,
            requests=requests,
            simulation_time=simulation_time,
            fixed_occupancies=fixed_occupancies,
        )

    def compute_reservation_efss(
        self,
        *,
        requests: Sequence[ICVRequest],
        simulation_time: float,
        fixed_occupancies: Sequence[ReservationWindow],
    ) -> EFSSResult:
        """Return the kinematic/ST baseline before trajectory-family refinement."""

        return compute_earliest_feasible_safe_slots(
            requests=requests,
            simulation_time=simulation_time,
            fixed_occupancies=fixed_occupancies,
            reservation_manager=self.reservation_manager,
            config=self.efss_config,
        )

    def _trajectory_feasible_efss(
        self,
        reservation_efss: EFSSResult,
        *,
        requests: Sequence[ICVRequest],
        simulation_time: float,
        fixed_occupancies: Sequence[ReservationWindow],
    ) -> EFSSResult:
        """Add a conservative smooth-arrival time without rewriting speed intent.

        A non-empty quintic interval establishes a conservative arrival-time
        baseline. For rolling vehicles its terminal-speed interval is not the
        complete physical feasible set, because it also fixes terminal
        acceleration to zero. The Actor therefore retains the faster kinematic
        EFSS speed preference and the jerk-limited receding executor tracks it.
        Stopped-at-line restart remains an exact two-segment contract.
        """

        request_by_id = {request.vehicle_id: request for request in requests}
        horizon_end = simulation_time + self.efss_config.planning_horizon_seconds
        interval = self.config.control_interval_seconds
        refined: list[EarliestFeasibleSafeSlot] = []
        rejections = list(reservation_efss.rejections)
        for slot in reservation_efss.slots:
            request = request_by_id[slot.vehicle_id]
            stopped_restart = self._is_stopped_restart_state(request)
            robust_fixed_occupancies = (
                self._stopped_restart_robust_fixed_occupancies(fixed_occupancies)
                if stopped_restart
                else fixed_occupancies
            )
            physical = self._next_trajectory_feasible_entry(
                request,
                initial_entry=max(simulation_time, slot.natural_entry_time),
                simulation_time=simulation_time,
                horizon_end=horizon_end,
            )
            if physical is None:
                rejections.append(
                    EFSSRejection(
                        slot.vehicle_id,
                        "no_trajectory_feasible_slot_within_horizon",
                    )
                )
                continue
            # The generic EFSS floor uses the configured minimum crossing speed.
            # A stopped-at-line restart cannot attain that speed over the short
            # stop-line remainder, so its blocker-adjusted time is not a valid
            # lower bound.  Recompute from the exact restart suffix and let the
            # lane-resolved reservation query apply the fixed occupancies once.
            candidate = (
                physical[0]
                if stopped_restart
                else max(slot.earliest_entry_time, physical[0])
            )
            accepted: tuple[float, float] | None = None
            while candidate <= horizon_end + 1.0e-9:
                scheduling_speed = slot.baseline_entry_speed_mps
                if stopped_restart:
                    restart_interval = self._trajectory_speed_interval(
                        request,
                        entry_time=candidate,
                        simulation_time=simulation_time,
                    )
                    if restart_interval is None:
                        candidate += interval
                        continue
                    scheduling_speed = min(
                        scheduling_speed,
                        restart_interval[1],
                        self.efss_config.maximum_entry_speed_mps,
                    )
                candidate = self.reservation_manager.next_safe_entry(
                    movement_id=request.movement_id,
                    lane_id=request.lane_id,
                    initial_entry=candidate,
                    blockers=robust_fixed_occupancies,
                    candidate_vehicle_id=request.vehicle_id,
                    predicted_entry_speed_mps=scheduling_speed,
                )
                if candidate > horizon_end + 1.0e-9:
                    break
                feasible_speed = self._trajectory_speed_interval(
                    request,
                    entry_time=candidate,
                    simulation_time=simulation_time,
                )
                if feasible_speed is None:
                    candidate += interval
                    continue
                minimum_speed, maximum_speed = feasible_speed
                if stopped_restart:
                    baseline_speed = min(
                        slot.baseline_entry_speed_mps,
                        maximum_speed,
                        self.efss_config.maximum_entry_speed_mps,
                    )
                    if baseline_speed + 1.0e-9 < minimum_speed:
                        candidate += interval
                        continue
                else:
                    baseline_speed = min(
                        slot.baseline_entry_speed_mps,
                        self.efss_config.maximum_entry_speed_mps,
                    )
                verified_entry = self.reservation_manager.next_safe_entry(
                    movement_id=request.movement_id,
                    lane_id=request.lane_id,
                    initial_entry=candidate,
                    blockers=robust_fixed_occupancies,
                    candidate_vehicle_id=request.vehicle_id,
                    predicted_entry_speed_mps=baseline_speed,
                )
                if verified_entry > horizon_end + 1.0e-9:
                    break
                if verified_entry > candidate + 1.0e-9:
                    candidate = verified_entry
                    continue
                accepted = (candidate, baseline_speed)
                break
            if accepted is None:
                rejections.append(
                    EFSSRejection(
                        slot.vehicle_id,
                        "no_joint_reservation_trajectory_slot_within_horizon",
                    )
                )
                continue
            earliest, baseline_speed = accepted
            refined.append(
                replace(
                    slot,
                    earliest_entry_time=earliest,
                    latest_entry_time=min(
                        horizon_end,
                        earliest + self.efss_config.maximum_slot_delay_seconds,
                    ),
                    baseline_entry_speed_mps=baseline_speed,
                    trajectory_earliest_entry_time=physical[0],
                )
            )
        return EFSSResult(
            simulation_time=reservation_efss.simulation_time,
            slots=tuple(refined),
            rejections=tuple(rejections),
        )

    def _stopped_restart_robust_fixed_occupancies(
        self,
        fixed_occupancies: Sequence[ReservationWindow],
    ) -> tuple[ReservationWindow, ...]:
        """Reserve one validation interval around predicted native-HDV occupancy.

        A stopped ICV can wait without consuming rollback authority. Its EFSS may
        therefore use a robust fixed set that covers bounded HDV prediction drift
        between Prepare and the next live validation. The published physical
        occupancies remain unchanged, so the resulting difference is explicit PET
        slack rather than a silent rewrite of the committed ST row.
        """

        guard = float(self.config.stopped_restart_hdv_prediction_guard_seconds)
        if guard <= 0.0:
            return tuple(fixed_occupancies)
        return tuple(
            replace(
                occupancy,
                entry_time=occupancy.entry_time - guard,
                exit_time=occupancy.exit_time + guard,
            )
            if (
                occupancy.source == "sumo_native_hdv"
                and not occupancy.blocks_until_vehicle_clears
            )
            else occupancy
            for occupancy in fixed_occupancies
        )

    def _next_trajectory_feasible_entry(
        self,
        request: ICVRequest,
        *,
        initial_entry: float,
        simulation_time: float,
        horizon_end: float,
    ) -> tuple[float, tuple[float, float]] | None:
        candidate = initial_entry
        while candidate <= horizon_end + 1.0e-9:
            feasible_speed = self._trajectory_speed_interval(
                request,
                entry_time=candidate,
                simulation_time=simulation_time,
            )
            if feasible_speed is not None:
                return candidate, feasible_speed
            candidate += self.config.control_interval_seconds
        return None

    def _trajectory_speed_interval(
        self,
        request: ICVRequest,
        *,
        entry_time: float,
        simulation_time: float,
    ) -> tuple[float, float] | None:
        if self._is_stopped_restart_state(request):
            restart = self._stopped_restart_profile(request)
            if restart is None:
                return None
            motion_duration, feasible_speed = restart
            if entry_time - simulation_time + 1.0e-9 < motion_duration:
                return None
            return feasible_speed
        return self.trajectory_planner.feasible_terminal_speed_interval(
            distance_to_entry_m=request.distance_to_stop_line,
            current_speed_mps=request.speed,
            current_acceleration_mps2=request.acceleration,
            remaining_time_seconds=max(
                self.config.control_interval_seconds,
                entry_time - simulation_time,
            ),
        )

    def map_action_into_trajectory_feasible_set(
        self,
        action: ResidualCoordinationAction,
        *,
        requests: Sequence[ICVRequest],
        efss_result: EFSSResult,
        maximum_speed_reduction_mps: float,
        minimum_entry_speed_mps: float,
    ) -> tuple[ResidualCoordinationAction, TrajectoryFeasibleActionAudit]:
        """Map normalized preferences into the time-conditioned feasible set.

        Delay chooses an arrival-time coordinate first. Speed reduction is then
        interpreted inside the terminal-speed interval that is dynamically
        reachable at that arrival time. This is action decoding, not a teacher
        correction: every raw residual has one deterministic feasible meaning.
        """

        maximum_reduction = float(maximum_speed_reduction_mps)
        minimum_speed = float(minimum_entry_speed_mps)
        if (
            not math.isfinite(maximum_reduction)
            or not math.isfinite(minimum_speed)
            or maximum_reduction <= 0.0
            or minimum_speed <= 0.0
        ):
            raise ValueError("Trajectory-feasible action bounds must be positive.")
        request_by_id = {request.vehicle_id: request for request in requests}
        efss_by_id = efss_result.by_vehicle_id()
        feasible_intents: list[ResidualVehicleIntent] = []
        rejected: list[str] = []
        contraction_count = 0
        shift_count = 0
        shift_seconds = 0.0
        interval_seconds = self.config.control_interval_seconds
        for intent in action.intents:
            request = request_by_id.get(intent.vehicle_id)
            baseline = efss_by_id.get(intent.vehicle_id)
            if request is None or baseline is None:
                rejected.append(intent.vehicle_id)
                continue
            requested_entry = min(
                baseline.latest_entry_time,
                max(baseline.earliest_entry_time, intent.target_entry_time),
            )
            candidate_entry = requested_entry
            speed_interval: tuple[float, float] | None = None
            while candidate_entry <= baseline.latest_entry_time + 1.0e-9:
                speed_interval = self._trajectory_speed_interval(
                    request,
                    entry_time=candidate_entry,
                    simulation_time=action.simulation_time,
                )
                if speed_interval is not None:
                    feasible_minimum, feasible_maximum = speed_interval
                    fastest_at_candidate = min(
                        baseline.baseline_entry_speed_mps,
                        self.efss_config.maximum_entry_speed_mps,
                        feasible_maximum,
                    )
                    minimum_tracking_speed = (
                        min(
                            self.config.stopped_restart_minimum_terminal_speed_mps,
                            feasible_maximum,
                        )
                        if self._is_stopped_restart_state(request)
                        else minimum_speed
                    )
                    slowest_at_candidate = max(
                        minimum_tracking_speed,
                        feasible_minimum,
                        fastest_at_candidate - maximum_reduction,
                    )
                    if slowest_at_candidate <= fastest_at_candidate + 1.0e-6:
                        break
                    speed_interval = None
                candidate_entry += interval_seconds
            if speed_interval is None:
                rejected.append(intent.vehicle_id)
                continue
            feasible_minimum, feasible_maximum = speed_interval
            fastest_speed = min(
                baseline.baseline_entry_speed_mps,
                self.efss_config.maximum_entry_speed_mps,
                feasible_maximum,
            )
            minimum_tracking_speed = (
                min(
                    self.config.stopped_restart_minimum_terminal_speed_mps,
                    feasible_maximum,
                )
                if self._is_stopped_restart_state(request)
                else minimum_speed
            )
            slowest_speed = max(
                minimum_tracking_speed,
                feasible_minimum,
                fastest_speed - maximum_reduction,
            )
            if slowest_speed > fastest_speed + 1.0e-6:
                rejected.append(intent.vehicle_id)
                continue
            slowest_speed = min(slowest_speed, fastest_speed)
            requested_fraction = min(
                1.0,
                max(
                    0.0,
                    (baseline.baseline_entry_speed_mps - intent.target_entry_speed_mps)
                    / maximum_reduction,
                ),
            )
            target_speed = fastest_speed - requested_fraction * (
                fastest_speed - slowest_speed
            )
            entry_shift = max(0.0, candidate_entry - requested_entry)
            shift_count += int(entry_shift > 1.0e-9)
            shift_seconds += entry_shift
            contraction_count += int(
                abs(target_speed - intent.target_entry_speed_mps) > 1.0e-6
            )
            feasible_intents.append(
                replace(
                    intent,
                    slot_delay_seconds=max(
                        0.0,
                        candidate_entry - baseline.earliest_entry_time,
                    ),
                    speed_residual_mps=(
                        target_speed - baseline.baseline_entry_speed_mps
                    ),
                    target_entry_time=candidate_entry,
                    target_entry_speed_mps=target_speed,
                )
            )
        audit = TrajectoryFeasibleActionAudit(
            requested_vehicle_count=len(action.intents),
            feasible_vehicle_count=len(feasible_intents),
            speed_range_contraction_count=contraction_count,
            entry_time_shift_count=shift_count,
            entry_time_shift_seconds=shift_seconds,
            rejected_vehicle_ids=tuple(rejected),
        )
        return replace(action, intents=tuple(feasible_intents)), audit

    def _is_stopped_restart_state(self, request: ICVRequest) -> bool:
        return bool(
            request.distance_to_stop_line
            <= self.config.stopline_release_distance_m
            + self.config.stopped_restart_position_tolerance_m
            + 1.0e-9
            and request.speed
            <= self.config.stopped_restart_speed_threshold_mps + 1.0e-9
        )

    def _stopped_restart_profile(
        self,
        request: ICVRequest,
    ) -> tuple[float, tuple[float, float]] | None:
        """Return a bounded motion suffix after an arbitrary stationary hold.

        The strict quintic remains the normal contract.  At SUMO's quantized
        lane boundary, however, a millimetre-scale remainder can make its fixed
        zero terminal acceleration incompatible with the positive crossing-speed
        floor.  In that physical equivalence class only, use an exact monotone
        constant-jerk cubic whose terminal speed and acceleration remain free.
        """

        interval = self.config.control_interval_seconds
        duration = max(self.trajectory_planner.config.minimum_horizon_seconds, interval)
        duration = math.ceil((duration - 1.0e-9) / interval) * interval
        maximum = min(
            self.efss_config.planning_horizon_seconds,
            self.config.maximum_stopped_restart_profile_seconds,
        )
        while duration <= maximum + 1.0e-9:
            feasible = self.trajectory_planner.feasible_terminal_speed_interval(
                distance_to_entry_m=request.distance_to_stop_line,
                current_speed_mps=request.speed,
                current_acceleration_mps2=request.acceleration,
                remaining_time_seconds=duration,
            )
            if feasible is not None:
                minimum, maximum_speed = feasible
                minimum = max(
                    minimum,
                    self.config.stopped_restart_minimum_terminal_speed_mps,
                )
                if maximum_speed + 1.0e-9 >= minimum:
                    return duration, (minimum, maximum_speed)
            duration += interval
        if (
            request.distance_to_stop_line
            > self.config.stopped_restart_position_tolerance_m + 1.0e-9
        ):
            return None
        duration = interval
        while duration <= maximum + 1.0e-9:
            terminal_speed = self.trajectory_planner.cubic_restart_terminal_speed(
                distance_to_entry_m=request.distance_to_stop_line,
                current_speed_mps=request.speed,
                current_acceleration_mps2=request.acceleration,
                remaining_time_seconds=duration,
            )
            # A vehicle stopped within SUMO's millimetre-scale lane-boundary
            # tolerance can have a physically valid exact cubic whose terminal
            # speed is below the ordinary restart floor. Rejecting that positive
            # motion leaves the request outside EFSS forever. The exact cubic
            # remains acceleration/jerk checked above; only the numerical speed
            # floor contracts to the reachable value in this equivalence class.
            if terminal_speed is not None and (
                terminal_speed > 1.0e-6
                and terminal_speed <= self.efss_config.maximum_entry_speed_mps + 1.0e-9
            ):
                return duration, (terminal_speed, terminal_speed)
            duration += interval
        return None

    def compatibility_action(
        self, residual: ResidualCoordinationAction
    ) -> JointCoordinationAction:
        return JointCoordinationAction(
            simulation_time=residual.simulation_time,
            intents=tuple(
                VehiclePassageIntent(
                    vehicle_id=intent.vehicle_id,
                    priority=intent.service_priority,
                    desired_arrival_time=intent.target_entry_time,
                    target_crossing_speed=intent.target_entry_speed_mps,
                    flexibility=0.5,
                )
                for intent in residual.intents
            ),
            source=V26_COMPATIBILITY_ACTION_SOURCE,
        )

    def project(
        self,
        action: JointCoordinationAction,
        *,
        requests: Sequence[ICVRequest],
        fixed_occupancies: Sequence[ReservationWindow] = (),
        locked_passages: Sequence[CoordinatedVehiclePassage] = (),
        committed_passages: Sequence[CoordinatedVehiclePassage] = (),
        service_order_exempt_vehicle_ids: set[str] | frozenset[str] = frozenset(),
        service_order_priority_vehicle_ids: set[str] | frozenset[str] = frozenset(),
        statutory_precedence_pairs: set[tuple[str, str]]
        | frozenset[tuple[str, str]] = frozenset(),
        conflict_profile_forbidden_vehicle_ids: set[str] | frozenset[str] = frozenset(),
    ) -> JointCoordinationPlan:
        del service_order_exempt_vehicle_ids
        request_by_id = {request.vehicle_id: request for request in requests}
        intent_by_id = {intent.vehicle_id: intent for intent in action.intents}
        unknown = set(intent_by_id) - set(request_by_id)
        if unknown:
            raise ValueError(
                f"v26 residual action references unknown ICVs: {sorted(unknown)}"
            )
        unknown_forbidden = set(conflict_profile_forbidden_vehicle_ids) - set(
            request_by_id
        )
        if unknown_forbidden:
            raise ValueError(
                "v26 conflict-profile rollback references unknown ICVs: "
                f"{sorted(unknown_forbidden)}"
            )
        committed_by_id = {
            passage.vehicle_id: passage for passage in committed_passages
        }
        if len(committed_by_id) != len(committed_passages):
            raise ValueError("v26 projection contains duplicate commitments.")
        controlled_ids = set(intent_by_id)
        external = [
            window
            for window in fixed_occupancies
            if window.vehicle_id not in controlled_ids
        ]
        external.extend(
            passage.as_window(self.config.traversal_seconds)
            for passage in locked_passages
        )
        committed_windows = tuple(
            passage.as_window(self.config.traversal_seconds)
            for passage in committed_passages
        )
        efss = self.compute_efss(
            requests=tuple(
                request
                for request in requests
                if request.vehicle_id not in committed_by_id
            ),
            simulation_time=action.simulation_time,
            fixed_occupancies=(*external, *committed_windows),
        )
        efss_by_id = efss.by_vehicle_id()
        residual_intents: list[ResidualVehicleIntent] = []
        for vehicle_id, intent in intent_by_id.items():
            if vehicle_id in committed_by_id:
                continue
            baseline = efss_by_id.get(vehicle_id)
            if baseline is None:
                continue
            delay = min(
                baseline.latest_entry_time - baseline.earliest_entry_time,
                max(0.0, intent.desired_arrival_time - baseline.earliest_entry_time),
            )
            target_speed = min(
                self.efss_config.maximum_entry_speed_mps,
                max(
                    self.efss_config.minimum_entry_speed_mps,
                    intent.target_crossing_speed,
                ),
            )
            residual_intents.append(
                ResidualVehicleIntent(
                    vehicle_id=vehicle_id,
                    service_priority=intent.priority,
                    slot_delay_seconds=delay,
                    speed_residual_mps=(
                        target_speed - baseline.baseline_entry_speed_mps
                    ),
                    target_entry_time=baseline.earliest_entry_time + delay,
                    target_entry_speed_mps=target_speed,
                )
            )
        residual = ResidualCoordinationAction(
            simulation_time=action.simulation_time,
            intents=tuple(residual_intents),
            source=action.source,
        )
        slot_ids = tuple(
            list(intent_by_id)[: self.efss_config.maximum_controlled_icvs]
            + [None]
            * max(
                0,
                self.efss_config.maximum_controlled_icvs - len(intent_by_id),
            )
        )
        raw_residual, _ = self.codec.encode(
            residual,
            slot_vehicle_ids=slot_ids,
            efss_by_vehicle=efss_by_id,
        )
        executable_intents: list[ResidualVehicleIntent] = []
        trajectory_coupling_shift_count = 0
        trajectory_coupling_shift_seconds = 0.0
        trajectory_terminal_speed_projection_count = 0
        trajectory_feasibility_rejection_count = 0
        for intent in residual.intents:
            request = request_by_id[intent.vehicle_id]
            baseline = efss_by_id[intent.vehicle_id]
            executable, coupling_shift, terminal_speed_projected = (
                self._trajectory_feasible_intent(
                    intent,
                    request=request,
                    baseline=baseline,
                    simulation_time=action.simulation_time,
                )
            )
            if executable is None:
                trajectory_feasibility_rejection_count += 1
                continue
            executable_intents.append(executable)
            if coupling_shift > 1.0e-9:
                trajectory_coupling_shift_count += 1
                trajectory_coupling_shift_seconds += coupling_shift
            trajectory_terminal_speed_projection_count += int(terminal_speed_projected)
        executable_residual = replace(
            residual,
            intents=tuple(executable_intents),
        )
        graph = TransactionalSTGraph(
            self.reservation_manager,
            TransactionalSTGraphConfig(
                traversal_seconds=self.config.traversal_seconds,
                planning_horizon_seconds=self.config.planning_horizon_seconds,
                maximum_schedule_delay_seconds=(
                    self.efss_config.maximum_slot_delay_seconds
                ),
                maximum_entries=self.config.maximum_controlled_icvs,
                control_interval_seconds=self.config.control_interval_seconds,
                comfortable_deceleration_mps2=(
                    self.config.comfortable_deceleration_mps2
                ),
                service_order_protection_age_seconds=(
                    self.config.service_order_protection_age_seconds
                ),
                service_order_protection_distance_m=(
                    self.config.service_order_protection_distance_m
                ),
            ),
        )
        profile_proposals = self.conflict_profile_proposals(
            graph=graph,
            action=executable_residual,
            requests=requests,
            efss_by_vehicle=efss_by_id,
            external_windows=external,
            committed_windows=committed_windows,
            statutory_precedence_pairs=frozenset(statutory_precedence_pairs),
            service_order_priority_vehicle_ids=frozenset(
                service_order_priority_vehicle_ids
            ),
            forbidden_vehicle_ids=frozenset(conflict_profile_forbidden_vehicle_ids),
        )
        transaction = graph.prepare(
            action=executable_residual,
            requests=requests,
            efss_by_vehicle=efss_by_id,
            fixed_windows=external,
            committed_windows=committed_windows,
            statutory_precedence_pairs=frozenset(statutory_precedence_pairs),
            service_order_priority_vehicle_ids=frozenset(
                service_order_priority_vehicle_ids
            ),
            conflict_profile_proposals=profile_proposals,
        )
        result = graph.commit(transaction)
        prepared = result.passages if result.committed else ()
        passages = list(committed_passages)
        for item in prepared:
            request = request_by_id[item.vehicle_id]
            _, latest_no_stop_offset = _arrival_time_bounds(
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
            latest_no_stop = (
                action.simulation_time + latest_no_stop_offset
                if latest_no_stop_offset is not None
                else None
            )
            conflict_profile_active = bool(
                item.conflict_profile_speed_cap_mps is not None
            )
            if conflict_profile_active:
                latest_no_stop = max(
                    item.entry_time,
                    item.entry_time if latest_no_stop is None else latest_no_stop,
                )
            requires_stop = bool(
                not conflict_profile_active
                and (
                    latest_no_stop is None or item.entry_time > latest_no_stop + 1.0e-9
                )
            )
            earliest_reference = (
                item.physical_earliest_entry_time
                if conflict_profile_active
                else item.efss_earliest_entry_time
            )
            passages.append(
                CoordinatedVehiclePassage(
                    vehicle_id=item.vehicle_id,
                    movement_id=item.movement_id,
                    lane_id=item.lane_id,
                    target_stopline_time=item.entry_time,
                    target_crossing_speed=item.target_entry_speed_mps,
                    earliest_arrival_time=earliest_reference,
                    latest_no_stop_arrival_time=latest_no_stop,
                    requires_stop=requires_stop,
                    priority=item.service_priority,
                    projection_delay_seconds=item.decoder_shift_seconds,
                    source="v26_transactional_st_graph",
                    predicted_stopline_speed=(
                        item.target_entry_speed_mps
                        if item.predicted_entry_speed_mps is None
                        else item.predicted_entry_speed_mps
                    ),
                    scheduled_arrival_delay_seconds=max(
                        0.0, item.entry_time - earliest_reference
                    ),
                    free_flow_earliest_arrival=bool(
                        abs(item.entry_time - earliest_reference) <= 1.0e-6
                    ),
                    conflict_profile_speed_cap_mps=(
                        item.conflict_profile_speed_cap_mps
                    ),
                    conflict_profile_control_distance_m=(
                        item.conflict_profile_control_distance_m
                    ),
                    conflict_profile_predecessor_ids=(
                        item.conflict_profile_predecessor_ids
                    ),
                    conflict_profile_minimum_pet_seconds=(
                        item.conflict_profile_minimum_pet_seconds
                    ),
                    conflict_profile_successor_ids=(
                        item.conflict_profile_successor_ids
                    ),
                    conflict_profile_successor_minimum_pet_seconds=(
                        item.conflict_profile_successor_minimum_pet_seconds
                    ),
                    conflict_profile_fallback_entry_time=(
                        item.conflict_profile_fallback_entry_time
                    ),
                )
            )
        accepted = {passage.vehicle_id for passage in passages}
        rejected = (
            set(request_by_id) - accepted
            | {item.vehicle_id for item in efss.rejections}
            | {item.vehicle_id for item in result.rejections}
        )
        plan_windows = [
            passage.as_window(self.config.traversal_seconds) for passage in passages
        ]
        conflict_schedule = self._conflict_schedule(
            (*external, *plan_windows), accepted
        )
        schedule_shift_count = sum(
            item.decoder_shift_seconds > 1.0e-6 for item in prepared
        )
        # A decoder shift is the ST-Graph doing its normal scheduling job, not
        # a safety rejection. It is already charged through continuous delay
        # and target-retiming terms. Only an intent that cannot be committed is
        # a bottom-line shield intervention.
        intervention_count = max(
            len(result.rejections),
            len(executable_intents) if not result.committed else 0,
        ) + (
            trajectory_terminal_speed_projection_count
            + trajectory_feasibility_rejection_count
        )
        self.latest_audit = V26ProjectionAudit(
            efss_result=efss,
            transaction_result=result,
            raw_residual_action=raw_residual,
            shield_intervention_count=intervention_count,
            transaction_schedule_shift_count=schedule_shift_count,
            requested_vehicle_count=len(intent_by_id),
            trajectory_coupling_shift_count=trajectory_coupling_shift_count,
            trajectory_coupling_shift_seconds=trajectory_coupling_shift_seconds,
            trajectory_terminal_speed_projection_count=(
                trajectory_terminal_speed_projection_count
            ),
            trajectory_feasibility_rejection_count=(
                trajectory_feasibility_rejection_count
            ),
        )
        return JointCoordinationPlan(
            simulation_time=action.simulation_time,
            passages=tuple(passages),
            rejected_vehicle_ids=tuple(sorted(rejected)),
            conflict_schedule=conflict_schedule,
            all_hard_constraints_satisfied=True,
            no_stop_vehicle_count=sum(not item.requires_stop for item in passages),
            source=f"{V26_CONTROL_SEMANTICS}:{result.status}",
            service_order_barrier_vehicle_ids=tuple(
                sorted(set(service_order_priority_vehicle_ids) & rejected)
            ),
            service_order_inversion_count=0,
        )

    def _trajectory_feasible_intent(
        self,
        intent: ResidualVehicleIntent,
        *,
        request: ICVRequest,
        baseline: Any,
        simulation_time: float,
    ) -> tuple[ResidualVehicleIntent | None, float, bool]:
        """Decode a bounded speed preference inside the kinematic EFSS set."""

        requested_entry = max(
            baseline.earliest_entry_time,
            min(intent.target_entry_time, baseline.latest_entry_time),
        )
        stopped_restart = self._is_stopped_restart_state(request)
        if stopped_restart:
            interval = self._trajectory_speed_interval(
                request,
                entry_time=requested_entry,
                simulation_time=simulation_time,
            )
            if interval is None:
                return None, 0.0, False
            feasible_minimum, feasible_maximum = interval
            fastest_speed = min(
                baseline.baseline_entry_speed_mps,
                feasible_maximum,
                self.efss_config.maximum_entry_speed_mps,
            )
            minimum_tracking_speed = min(
                self.config.stopped_restart_minimum_terminal_speed_mps,
                feasible_maximum,
            )
        else:
            fastest_speed = min(
                baseline.baseline_entry_speed_mps,
                self.efss_config.maximum_entry_speed_mps,
            )
            feasible_minimum = 0.0
            minimum_tracking_speed = self.config.minimum_rolling_profile_speed_mps
        slowest_speed = max(
            feasible_minimum,
            minimum_tracking_speed,
            fastest_speed - self.efss_config.maximum_speed_residual_mps,
        )
        if fastest_speed + 1.0e-9 < slowest_speed:
            return None, 0.0, False
        requested_fraction = min(
            1.0,
            max(
                0.0,
                -intent.speed_residual_mps
                / self.efss_config.maximum_speed_residual_mps,
            ),
        )
        target_speed = fastest_speed - requested_fraction * (
            fastest_speed - slowest_speed
        )
        return (
            replace(
                intent,
                slot_delay_seconds=max(
                    0.0,
                    requested_entry - baseline.earliest_entry_time,
                ),
                speed_residual_mps=(target_speed - baseline.baseline_entry_speed_mps),
                target_entry_time=requested_entry,
                target_entry_speed_mps=target_speed,
            ),
            0.0,
            False,
        )

    def target_speed(
        self,
        passage: CoordinatedVehiclePassage,
        request: ICVRequest,
        *,
        simulation_time: float,
        current_acceleration_mps2: float = 0.0,
        conflict_profile_committed: bool = False,
    ) -> float:
        profile_tracking_available = bool(
            passage.conflict_profile_speed_cap_mps is not None
            and passage.conflict_profile_fallback_entry_time is not None
            and passage.conflict_profile_control_distance_m > 0.0
            and (
                passage.conflict_profile_predecessor_ids
                or passage.conflict_profile_successor_ids
            )
        )
        # ``conflict_profile_control_distance_m`` is the path distance from the
        # stop line to the final shared conflict point.  It defines the
        # irreversible priority-override boundary; it is not an upstream
        # trajectory-activation radius.  A prepared transactional profile is
        # already kinematically checked, so track it while the approach remains
        # reversible and leave crossing authority to the live safety gate.
        _ = conflict_profile_committed
        terminal_speed = (
            passage.predicted_stopline_speed
            if profile_tracking_available
            and passage.predicted_stopline_speed is not None
            else passage.target_crossing_speed
        )
        target_entry_time = (
            passage.target_stopline_time
            if profile_tracking_available
            or passage.conflict_profile_fallback_entry_time is None
            else passage.conflict_profile_fallback_entry_time
        )
        restart = (
            self._stopped_restart_profile(request)
            if self._is_stopped_restart_state(request)
            else None
        )
        if (
            restart is not None
            and target_entry_time - simulation_time > restart[0] + 1.0e-9
        ):
            return 0.0
        command = self.trajectory_planner.command(
            distance_to_entry_m=request.distance_to_stop_line,
            current_speed_mps=request.speed,
            current_acceleration_mps2=current_acceleration_mps2,
            remaining_time_seconds=max(
                self.config.control_interval_seconds,
                target_entry_time - simulation_time,
            ),
            target_entry_speed_mps=terminal_speed,
            minimum_horizon_seconds=(
                self.config.control_interval_seconds
                if (
                    restart is not None
                    and restart[0]
                    < self.trajectory_planner.config.minimum_horizon_seconds - 1.0e-9
                )
                else None
            ),
        )
        return command.target_speed_mps

    def conflict_profile_proposals(
        self,
        *,
        graph: TransactionalSTGraph,
        action: ResidualCoordinationAction,
        requests: Sequence[ICVRequest],
        efss_by_vehicle: Mapping[str, Any],
        external_windows: Sequence[ReservationWindow],
        committed_windows: Sequence[ReservationWindow],
        statutory_precedence_pairs: frozenset[tuple[str, str]],
        service_order_priority_vehicle_ids: frozenset[str],
        forbidden_vehicle_ids: frozenset[str],
        maximum_entry_speed_by_vehicle: Mapping[str, float] | None = None,
    ) -> dict[str, STGraphConflictProfileProposal]:
        """Build optional rolling proposals without bypassing ST-Graph validation.

        This is public because the v39 controller owns its Actor-to-ST-Graph
        transaction directly.  Keeping proposal construction here gives both
        execution paths one feasible-set implementation and, importantly, does
        not turn the proposal into a second policy.
        """

        if not self.config.conflict_point_profile_enabled:
            return {}
        request_by_id = {request.vehicle_id: request for request in requests}
        physical_speed_caps = maximum_entry_speed_by_vehicle or {}
        ordered = graph.ordered_intents(
            action.intents,
            simulation_time=action.simulation_time,
            request_by_id=request_by_id,
            statutory_precedence_pairs=statutory_precedence_pairs,
            service_order_priority_vehicle_ids=(service_order_priority_vehicle_ids),
        )
        blockers = [*external_windows, *committed_windows]
        planned: list[CoordinatedVehiclePassage] = []
        proposals: dict[str, STGraphConflictProfileProposal] = {}
        for intent in ordered:
            request = request_by_id[intent.vehicle_id]
            baseline = efss_by_vehicle.get(intent.vehicle_id)
            if baseline is None or request.inside_conflict_zone:
                continue
            desired_entry = max(
                baseline.earliest_entry_time,
                min(intent.target_entry_time, baseline.latest_entry_time),
            )
            normal_entry = self.reservation_manager.next_safe_entry(
                movement_id=request.movement_id,
                lane_id=request.lane_id,
                initial_entry=desired_entry,
                blockers=blockers,
                candidate_vehicle_id=request.vehicle_id,
                predicted_entry_speed_mps=intent.target_entry_speed_mps,
            )
            normal_window = ReservationWindow(
                vehicle_id=request.vehicle_id,
                movement_id=request.movement_id,
                lane_id=request.lane_id,
                entry_time=normal_entry,
                exit_time=normal_entry + self.config.traversal_seconds,
                natural_entry_time=baseline.natural_entry_time,
                source="v26_normal_profile_preview",
                predicted_entry_speed_mps=intent.target_entry_speed_mps,
            )
            native_hdv_predecessors = frozenset(
                blocker.vehicle_id
                for blocker in blockers
                if _is_reliable_native_hdv_conflict_profile_blocker(blocker)
                and (
                    intervals := self.reservation_manager.pair_conflict_intervals(
                        normal_window, blocker
                    )
                )
                and all(
                    follower[0] + 1.0e-9
                    >= leader[1] + self.reservation_manager.config.minimum_pet
                    for follower, leader in intervals
                )
            )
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
            physical_earliest = max(
                action.simulation_time + earliest_offset,
                float(request.estimated_arrival_time),
            )
            actor_profile_floor = physical_earliest + max(
                0.0, float(intent.slot_delay_seconds)
            )
            controlled_predecessors = frozenset(
                passage.vehicle_id
                for passage in planned
                if self.reservation_manager.movements_conflict(
                    request.movement_id, passage.movement_id
                )
                and self.reservation_manager.pair_conflict_intervals(
                    normal_window,
                    passage.as_window(self.config.traversal_seconds),
                )
            )
            profile_minimum_pet = self.config.minimum_conflict_profile_pet_seconds
            physical_speed_cap = physical_speed_caps.get(request.vehicle_id)
            profile = self.conflict_profile_projector.conflict_profile_proposal(
                request,
                planning_time=action.simulation_time,
                # The coarse full-movement EFSS may conservatively place this
                # vehicle after a blocker even when a conflict-point speed
                # profile can pass before it.  Preserve that useful refinement,
                # but apply the Actor's bounded delay to the physical/profile
                # floor so rolling replans cannot erase the learned residual.
                earliest=actor_profile_floor,
                blockers=blockers,
                planned=planned,
                conflict_predecessor_ids=controlled_predecessors,
                native_hdv_predecessor_ids=native_hdv_predecessors,
                minimum_pet_seconds=profile_minimum_pet,
                maximum_entry_speed_mps=physical_speed_cap,
                trajectory_speed_interval_at_entry=(
                    (
                        lambda entry_time, request=request: (
                            self._trajectory_speed_interval(
                                request,
                                entry_time=entry_time,
                                simulation_time=action.simulation_time,
                            )
                        )
                    )
                    if self._is_stopped_restart_state(request)
                    else None
                ),
            )
            stopped_profile_atomic_slack = (
                max(
                    0.0,
                    self.config.minimum_hdv_conflict_profile_pet_seconds
                    - self.reservation_manager.config.minimum_pet,
                )
                + self.config.projection_step_seconds
            )
            use_profile = bool(
                profile is not None
                and request.vehicle_id not in forbidden_vehicle_ids
                and profile.entry_time + 1.0e-9 >= actor_profile_floor
                and (
                    profile.entry_time + self.config.projection_step_seconds
                    < normal_entry
                    or (
                        # A stopped restart also needs the profile's explicit
                        # predecessor/successor transaction when its physical
                        # earliest slot is already as fast as the ordinary
                        # reservation.  Dropping an equal-time profile here
                        # recreates a fresh anonymous slot every control tick.
                        self._is_stopped_restart_state(request)
                        and profile.entry_time
                        <= normal_entry + stopped_profile_atomic_slack + 1.0e-9
                    )
                )
            )
            if use_profile:
                assert profile is not None
                profile_fallback_entry = max(normal_entry, profile.entry_time)
                native_profile_predecessors = set(profile.predecessor_ids) & set(
                    native_hdv_predecessors
                )
                native_profile_successors = set(profile.successor_ids) & {
                    blocker.vehicle_id
                    for blocker in blockers
                    if _is_reliable_native_hdv_conflict_profile_blocker(blocker)
                }
                execution_minimum_pet = (
                    self.reservation_manager.config.minimum_pet
                    if native_profile_predecessors
                    else profile.minimum_pet_seconds
                )
                proposals[request.vehicle_id] = STGraphConflictProfileProposal(
                    vehicle_id=request.vehicle_id,
                    entry_time=profile.entry_time,
                    entry_speed_mps=profile.entry_speed_mps,
                    speed_cap_mps=profile.speed_cap_mps,
                    control_distance_m=profile.control_distance_m,
                    predecessor_ids=profile.predecessor_ids,
                    minimum_pet_seconds=profile.minimum_pet_seconds,
                    fallback_entry_time=profile_fallback_entry,
                    execution_minimum_pet_seconds=execution_minimum_pet,
                    successor_ids=profile.successor_ids,
                    successor_minimum_pet_seconds=(
                        profile.successor_minimum_pet_seconds
                        if profile.successor_ids
                        else None
                    ),
                    successor_execution_minimum_pet_seconds=(
                        max(
                            (
                                self.config.minimum_conflict_profile_pet_seconds
                                if set(profile.successor_ids)
                                - native_profile_successors
                                else 0.0
                            ),
                            (
                                self.config.minimum_leading_hdv_conflict_profile_pet_seconds
                                if native_profile_successors
                                else 0.0
                            ),
                        )
                        if profile.successor_ids
                        else None
                    ),
                    maximum_entry_speed_mps=physical_speed_cap,
                )
                selected_entry = profile.entry_time
                predicted_speed = profile.entry_speed_mps
                speed_cap = profile.speed_cap_mps
                control_distance = profile.control_distance_m
                predecessor_ids = profile.predecessor_ids
                minimum_pet = profile.minimum_pet_seconds
                successor_ids = profile.successor_ids
                successor_minimum_pet = (
                    profile.successor_minimum_pet_seconds
                    if profile.successor_ids
                    else None
                )
            else:
                selected_entry = normal_entry
                predicted_speed = intent.target_entry_speed_mps
                speed_cap = None
                control_distance = 0.0
                predecessor_ids = ()
                minimum_pet = None
                successor_ids = ()
                successor_minimum_pet = None
            latest_no_stop = (
                action.simulation_time + latest_no_stop_offset
                if latest_no_stop_offset is not None
                else None
            )
            provisional = CoordinatedVehiclePassage(
                vehicle_id=request.vehicle_id,
                movement_id=request.movement_id,
                lane_id=request.lane_id,
                target_stopline_time=selected_entry,
                target_crossing_speed=intent.target_entry_speed_mps,
                earliest_arrival_time=physical_earliest,
                latest_no_stop_arrival_time=(
                    max(selected_entry, latest_no_stop or selected_entry)
                    if use_profile
                    else latest_no_stop
                ),
                requires_stop=bool(
                    not use_profile
                    and (
                        latest_no_stop is None
                        or selected_entry > latest_no_stop + 1.0e-9
                    )
                ),
                priority=intent.service_priority,
                projection_delay_seconds=max(0.0, selected_entry - desired_entry),
                source="v26_conflict_profile_preview",
                predicted_stopline_speed=predicted_speed,
                conflict_profile_speed_cap_mps=speed_cap,
                conflict_profile_control_distance_m=control_distance,
                conflict_profile_predecessor_ids=predecessor_ids,
                conflict_profile_minimum_pet_seconds=minimum_pet,
                conflict_profile_successor_ids=successor_ids,
                conflict_profile_successor_minimum_pet_seconds=(successor_minimum_pet),
                conflict_profile_fallback_entry_time=(
                    profile_fallback_entry if use_profile else None
                ),
            )
            planned.append(provisional)
            blockers.append(provisional.as_window(self.config.traversal_seconds))
        return proposals

    def stopped_restart_entry_is_trajectory_feasible(
        self,
        request: ICVRequest,
        *,
        entry_time: float,
        simulation_time: float,
        entry_speed_mps: float,
    ) -> bool:
        """Validate a stationary-hold/restart suffix without inventing an S-curve.

        Millimetre-scale SUMO stop-line states can require the exact quintic or
        constant-jerk restart handled by ``_stopped_restart_profile``.  Those
        profiles are executed by ``target_speed`` and intentionally need not be
        representable by the rolling S-curve family used upstream.
        """

        if not self._is_stopped_restart_state(request):
            return False
        interval = self._trajectory_speed_interval(
            request,
            entry_time=float(entry_time),
            simulation_time=float(simulation_time),
        )
        if interval is None:
            return False
        minimum, maximum = interval
        speed = float(entry_speed_mps)
        return bool(
            math.isfinite(speed)
            and speed > 0.0
            and minimum - 1.0e-9 <= speed <= maximum + 1.0e-9
        )

    def _conflict_schedule(
        self,
        windows: Sequence[ReservationWindow],
        controlled_ids: set[str],
    ) -> tuple[PairwiseConflictSchedule, ...]:
        schedule: list[PairwiseConflictSchedule] = []
        for index, left in enumerate(windows):
            for right in windows[index + 1 :]:
                if not ({left.vehicle_id, right.vehicle_id} & controlled_ids):
                    continue
                intervals = self.reservation_manager.pair_conflict_intervals(
                    left, right
                )
                for left_interval, right_interval in intervals:
                    pet = max(
                        0.0,
                        max(left_interval[0], right_interval[0])
                        - min(left_interval[1], right_interval[1]),
                    )
                    schedule.append(
                        PairwiseConflictSchedule(
                            first_vehicle_id=left.vehicle_id,
                            second_vehicle_id=right.vehicle_id,
                            first_interval=left_interval,
                            second_interval=right_interval,
                            pet_seconds=pet,
                        )
                    )
        return tuple(schedule)


ResidualPolicy = Callable[[JointCoordinationContext, EFSSResult, int], np.ndarray]


class V26SafeExplorationBackend:
    """Bounded on-policy exploration entirely inside the EFSS residual box."""

    def __init__(
        self,
        *,
        seed: int,
        maximum_delay_fraction: float = 0.1,
        maximum_speed_reduction_fraction: float = 0.25,
        priority_noise: float = 0.2,
    ) -> None:
        values = (
            maximum_delay_fraction,
            maximum_speed_reduction_fraction,
            priority_noise,
        )
        if any(not 0.0 <= float(value) <= 0.5 for value in values):
            raise ValueError("v26 exploration bounds must be in [0, 0.5].")
        self.seed = int(seed)
        self.maximum_delay_fraction = float(maximum_delay_fraction)
        self.maximum_speed_reduction_fraction = float(maximum_speed_reduction_fraction)
        self.priority_noise = float(priority_noise)
        self.reset()

    def reset(self) -> None:
        self.rng = np.random.default_rng(self.seed)
        self.call_count = 0
        self.sampled_vehicle_count = 0
        self._residual_by_vehicle: dict[str, tuple[float, float, float]] = {}

    def __call__(
        self,
        context: JointCoordinationContext,
        efss_result: EFSSResult,
        action_dimension: int,
    ) -> np.ndarray:
        if action_dimension % 3:
            raise ValueError("v26 exploration action dimension is invalid.")
        maximum_icvs = action_dimension // 3
        if len(context.icv_slot_vehicle_ids) != maximum_icvs:
            raise ValueError("v26 exploration slot mapping is invalid.")
        values = np.zeros(action_dimension, np.float32)
        rows = values.reshape(maximum_icvs, 3)
        request_ids = {request.vehicle_id for request in context.requests}
        active_ids = {
            vehicle_id
            for vehicle_id in context.icv_slot_vehicle_ids
            if vehicle_id is not None
            and vehicle_id in efss_result.by_vehicle_id()
            and vehicle_id in request_ids
        }
        for slot, vehicle_id in enumerate(context.icv_slot_vehicle_ids):
            if vehicle_id is None or vehicle_id not in active_ids:
                continue
            residual = self._residual_by_vehicle.get(vehicle_id)
            if residual is None:
                residual = (
                    self.rng.uniform(-self.priority_noise, self.priority_noise),
                    self.rng.uniform(0.0, self.maximum_delay_fraction),
                    self.rng.uniform(0.0, self.maximum_speed_reduction_fraction),
                )
                self._residual_by_vehicle[vehicle_id] = residual
                self.sampled_vehicle_count += 1
            priority_offset, delay_fraction, speed_reduction_fraction = residual
            rows[slot, 0] = np.clip(
                0.5 + priority_offset,
                0.0,
                1.0,
            )
            rows[slot, 1] = delay_fraction
            rows[slot, 2] = speed_reduction_fraction
        self.call_count += 1
        return values

    def audit(self) -> Mapping[str, Any]:
        return {
            "kind": "efss_bounded_on_policy_exploration",
            "seed": self.seed,
            "maximum_delay_fraction": self.maximum_delay_fraction,
            "maximum_speed_reduction_fraction": (self.maximum_speed_reduction_fraction),
            "priority_noise": self.priority_noise,
            "call_count": self.call_count,
            "sampled_vehicle_count": self.sampled_vehicle_count,
            "temporally_persistent_vehicle_residuals": True,
        }


class V26ResidualJointIntentProvider:
    """Roadside residual policy with a non-learning fail-safe fallback."""

    control_semantics = V26_CONTROL_SEMANTICS

    def __init__(self, backend: ResidualPolicy | None = None) -> None:
        self.backend = backend
        self.projector: V26ResidualCoordinationProjector | None = None
        self.latest_raw_action: np.ndarray | None = None
        self.latest_residual_action: ResidualCoordinationAction | None = None
        self.latest_efss_result: EFSSResult | None = None
        self.backend_error_count = 0
        self.backend_errors: list[dict[str, Any]] = []
        self.selection_count = 0
        self._last_selection_time: float | None = None
        self._cached_raw_action: np.ndarray | None = None
        self._delay_reference_time_by_vehicle: dict[str, float] = {}
        self.delay_countdown_stabilization_count = 0
        self.delay_countdown_stabilization_vehicle_ids: set[str] = set()

    def bind_projector(self, projector: Any) -> None:
        if not isinstance(projector, V26ResidualCoordinationProjector):
            raise TypeError("v26 provider requires a v26 residual projector.")
        self.projector = projector

    def reset(self) -> None:
        self.latest_raw_action = None
        self.latest_residual_action = None
        self.latest_efss_result = None
        self._last_selection_time = None
        self._cached_raw_action = None
        self._delay_reference_time_by_vehicle.clear()
        self.delay_countdown_stabilization_count = 0
        self.delay_countdown_stabilization_vehicle_ids.clear()
        self.backend_error_count = 0
        self.backend_errors.clear()
        self.selection_count = 0
        backend_reset = getattr(self.backend, "reset", None)
        if callable(backend_reset):
            backend_reset()

    def select(self, context: JointCoordinationContext) -> JointCoordinationAction:
        if self.projector is None:
            raise RuntimeError("v26 residual provider is not bound to its projector.")
        efss = self.projector.compute_efss(
            requests=context.requests,
            simulation_time=context.simulation_time,
            fixed_occupancies=context.fixed_occupancies,
        )
        same_time = bool(
            self._last_selection_time is not None
            and abs(context.simulation_time - self._last_selection_time) <= 1.0e-9
            and self._cached_raw_action is not None
        )
        if same_time:
            raw = self._cached_raw_action.copy()
            source = "v26_same_time_cached_residual"
        elif self.backend is None:
            raw = self._safe_raw_action(context, efss)
            source = "v26_zero_delay_safe_residual"
        else:
            try:
                raw = np.asarray(
                    self.backend(context, efss, self.projector.codec.action_dimension),
                    np.float32,
                ).reshape(-1)
                if raw.shape != (self.projector.codec.action_dimension,):
                    raise ValueError(
                        "v26 backend returned an invalid action dimension."
                    )
                if not np.isfinite(raw).all():
                    raise ValueError("v26 backend returned NaN or Inf.")
                raw = np.clip(raw, 0.0, 1.0)
                source = "dreamerv3_v26_imagined_residual_actor"
            except Exception as exc:
                self.backend_error_count += 1
                if len(self.backend_errors) < 20:
                    self.backend_errors.append(
                        {
                            "simulation_time": float(context.simulation_time),
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    )
                raw = self._safe_raw_action(context, efss)
                source = "v26_backend_error_safe_residual"
        residual = self.projector.codec.decode(
            raw,
            slot_vehicle_ids=context.icv_slot_vehicle_ids,
            efss_by_vehicle=efss.by_vehicle_id(),
            simulation_time=context.simulation_time,
            source=source,
        )
        residual = self._stabilize_delay_countdown(residual, efss)
        self.latest_raw_action = raw.copy()
        self.latest_residual_action = residual
        self.latest_efss_result = efss
        self._last_selection_time = float(context.simulation_time)
        self._cached_raw_action = raw.copy()
        self.selection_count += 1
        return self.projector.compatibility_action(residual)

    def _stabilize_delay_countdown(
        self,
        residual: ResidualCoordinationAction,
        efss: EFSSResult,
    ) -> ResidualCoordinationAction:
        """Decode delay against a non-drifting per-vehicle EFSS reference.

        Reapplying the same delay to a newly recomputed physical arrival on
        every control tick creates a moving target: commanded deceleration
        moves the next EFSS later, then the delay is added again.  Keep the
        earliest observed safe reference (new evidence may advance it) and
        interpret the Actor field as an absolute offset from that reference.
        The current physical EFSS remains a hard lower bound.
        """

        efss_by_vehicle = efss.by_vehicle_id()
        stabilized: list[ResidualVehicleIntent] = []
        for intent in residual.intents:
            baseline = efss_by_vehicle.get(intent.vehicle_id)
            if baseline is None:
                continue
            previous_reference = self._delay_reference_time_by_vehicle.get(
                intent.vehicle_id
            )
            reference = float(baseline.earliest_entry_time)
            if previous_reference is not None:
                reference = min(reference, previous_reference)
            self._delay_reference_time_by_vehicle[intent.vehicle_id] = reference
            countdown_target = reference + intent.slot_delay_seconds
            target = min(
                baseline.latest_entry_time,
                max(baseline.earliest_entry_time, countdown_target),
            )
            if target + 1.0e-9 < intent.target_entry_time:
                self.delay_countdown_stabilization_count += 1
                self.delay_countdown_stabilization_vehicle_ids.add(intent.vehicle_id)
            stabilized.append(
                replace(
                    intent,
                    slot_delay_seconds=max(0.0, target - baseline.earliest_entry_time),
                    target_entry_time=target,
                )
            )
        return replace(
            residual,
            intents=tuple(stabilized),
            source=f"{residual.source}_absolute_delay_countdown",
        )

    def safe_fallback(
        self, context: JointCoordinationContext
    ) -> JointCoordinationAction:
        backend = self.backend
        self.backend = None
        try:
            return self.select(context)
        finally:
            self.backend = backend

    def _safe_raw_action(
        self, context: JointCoordinationContext, efss: EFSSResult
    ) -> np.ndarray:
        assert self.projector is not None
        values = np.zeros(self.projector.codec.action_dimension, np.float32)
        rows = values.reshape(self.projector.efss_config.maximum_controlled_icvs, 3)
        active = {
            vehicle_id
            for vehicle_id in context.icv_slot_vehicle_ids
            if vehicle_id is not None and vehicle_id in efss.by_vehicle_id()
        }
        for slot, vehicle_id in enumerate(context.icv_slot_vehicle_ids):
            if vehicle_id is None or vehicle_id not in active:
                continue
            rows[slot] = np.asarray((0.5, 0.0, 0.0), np.float32)
        return values

    def audit(self) -> Mapping[str, Any]:
        return {
            "control_semantics": self.control_semantics,
            "action_dimension": (
                self.projector.codec.action_dimension if self.projector else 96
            ),
            "selection_count": self.selection_count,
            "backend_error_count": self.backend_error_count,
            "backend_errors": list(self.backend_errors),
            "teacher_fallback_enabled": False,
            "delay_reference_semantics": (
                "earliest_observed_efss_plus_current_absolute_delay_residual"
            ),
            "delay_countdown_stabilization_count": (
                self.delay_countdown_stabilization_count
            ),
            "delay_countdown_stabilization_vehicle_ids": sorted(
                self.delay_countdown_stabilization_vehicle_ids
            ),
            "backend_audit": (
                dict(self.backend.audit())
                if callable(getattr(self.backend, "audit", None))
                else {}
            ),
        }
