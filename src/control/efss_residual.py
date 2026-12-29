from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, Sequence

import numpy as np

from src.control.spatiotemporal_reservation import (
    ReservationWindow,
    SpatiotemporalReservationManager,
)
from src.phase.icv_request import ICVRequest


V26_CONTROL_SEMANTICS = (
    "joint_spatiotemporal_control_v38_efss_100m_native_yield_commit_transaction"
)
V26_RESIDUAL_ACTION_SCHEMA = (
    "roadside_efss_residual_action_v10_absolute_countdown_scurve_tracking_restart_dwell"
)
V26_RESIDUAL_ACTION_FIELDS = (
    "service_priority_residual",
    "slot_delay_residual",
    "speed_reduction_residual",
)


@dataclass(frozen=True)
class EFSSConfig:
    maximum_controlled_icvs: int = 32
    planning_horizon_seconds: float = 30.0
    maximum_slot_delay_seconds: float = 8.0
    minimum_entry_speed_mps: float = 4.0
    maximum_entry_speed_mps: float = 13.89
    maximum_acceleration_mps2: float = 2.6
    maximum_speed_residual_mps: float = 2.0
    maximum_service_priority_residual: float = 0.15
    minimum_effective_slot_delay_seconds: float = 0.2
    minimum_effective_speed_reduction_mps: float = 0.1
    stopline_release_distance_m: float = 1.0
    allow_future_after_dynamic_occupancy: bool = False

    def __post_init__(self) -> None:
        positive = (
            self.maximum_controlled_icvs,
            self.planning_horizon_seconds,
            self.maximum_slot_delay_seconds,
            self.minimum_entry_speed_mps,
            self.maximum_entry_speed_mps,
            self.maximum_acceleration_mps2,
            self.maximum_speed_residual_mps,
            self.maximum_service_priority_residual,
            self.minimum_effective_slot_delay_seconds,
            self.minimum_effective_speed_reduction_mps,
            self.stopline_release_distance_m,
        )
        if min(positive) <= 0.0:
            raise ValueError("EFSS configuration values must be positive.")
        if self.minimum_entry_speed_mps > self.maximum_entry_speed_mps:
            raise ValueError("EFSS entry-speed bounds are inconsistent.")
        if self.maximum_service_priority_residual > 0.5:
            raise ValueError("EFSS priority residual exceeds its feasible margin.")
        if (
            self.minimum_effective_slot_delay_seconds > self.maximum_slot_delay_seconds
            or self.minimum_effective_speed_reduction_mps
            > self.maximum_speed_residual_mps
        ):
            raise ValueError("EFSS residual resolution exceeds its action bound.")
        if not isinstance(self.allow_future_after_dynamic_occupancy, bool):
            raise ValueError("EFSS dynamic-occupancy planning flag must be boolean.")


@dataclass(frozen=True)
class EarliestFeasibleSafeSlot:
    vehicle_id: str
    movement_id: str
    lane_id: str
    earliest_entry_time: float
    latest_entry_time: float
    baseline_entry_speed_mps: float
    natural_entry_time: float
    requires_stop: bool
    baseline_service_priority: float = 0.5
    trajectory_earliest_entry_time: float | None = None

    def __post_init__(self) -> None:
        if not self.vehicle_id or not self.movement_id or not self.lane_id:
            raise ValueError("EFSS identifiers must be non-empty.")
        values = (
            self.earliest_entry_time,
            self.latest_entry_time,
            self.baseline_entry_speed_mps,
            self.natural_entry_time,
        )
        if not all(math.isfinite(value) for value in values):
            raise ValueError("EFSS values must be finite.")
        if self.latest_entry_time + 1.0e-9 < self.earliest_entry_time:
            raise ValueError("EFSS latest entry precedes earliest entry.")
        if (
            self.trajectory_earliest_entry_time is not None
            and (
                not math.isfinite(self.trajectory_earliest_entry_time)
                or self.trajectory_earliest_entry_time
                > self.earliest_entry_time + 1.0e-9
            )
        ):
            raise ValueError("EFSS trajectory baseline is invalid.")
        if self.baseline_entry_speed_mps <= 0.0:
            raise ValueError("EFSS baseline speed must be positive.")
        if not 0.0 <= self.baseline_service_priority <= 1.0:
            raise ValueError("EFSS baseline service priority must be in [0, 1].")


@dataclass(frozen=True)
class EFSSRejection:
    vehicle_id: str
    reason: str


@dataclass(frozen=True)
class EFSSResult:
    simulation_time: float
    slots: tuple[EarliestFeasibleSafeSlot, ...]
    rejections: tuple[EFSSRejection, ...]

    def by_vehicle_id(self) -> dict[str, EarliestFeasibleSafeSlot]:
        return {slot.vehicle_id: slot for slot in self.slots}


@dataclass(frozen=True)
class ResidualVehicleIntent:
    vehicle_id: str
    service_priority: float
    slot_delay_seconds: float
    speed_residual_mps: float
    target_entry_time: float
    target_entry_speed_mps: float

    def __post_init__(self) -> None:
        values = (
            self.service_priority,
            self.slot_delay_seconds,
            self.speed_residual_mps,
            self.target_entry_time,
            self.target_entry_speed_mps,
        )
        if not self.vehicle_id or not all(math.isfinite(value) for value in values):
            raise ValueError("Residual vehicle intent is invalid.")
        if not 0.0 <= self.service_priority <= 1.0:
            raise ValueError("Residual service priority must be in [0, 1].")
        if self.slot_delay_seconds < 0.0 or self.target_entry_time < 0.0:
            raise ValueError("Residual timing values must be non-negative.")
        if self.target_entry_speed_mps <= 0.0:
            raise ValueError("Residual target speed must be positive.")


@dataclass(frozen=True)
class ResidualCoordinationAction:
    simulation_time: float
    intents: tuple[ResidualVehicleIntent, ...]
    source: str
    schema_version: str = V26_RESIDUAL_ACTION_SCHEMA

    def __post_init__(self) -> None:
        if self.schema_version != V26_RESIDUAL_ACTION_SCHEMA:
            raise ValueError("Unsupported residual action schema.")
        if not math.isfinite(self.simulation_time) or self.simulation_time < 0.0:
            raise ValueError("Residual action time is invalid.")
        if not self.source:
            raise ValueError("Residual action source must be non-empty.")
        ids = [intent.vehicle_id for intent in self.intents]
        if len(ids) != len(set(ids)):
            raise ValueError("Residual action contains duplicate vehicles.")


def compute_earliest_feasible_safe_slots(
    *,
    requests: Sequence[ICVRequest],
    simulation_time: float,
    fixed_occupancies: Sequence[ReservationWindow],
    reservation_manager: SpatiotemporalReservationManager,
    config: EFSSConfig,
) -> EFSSResult:
    """Compute per-vehicle physical baselines before learned coordination.

    Other controllable ICVs are intentionally excluded here. Their ordering is
    selected by the policy and resolved atomically by the ST-Graph. Fixed HDV,
    internal-vehicle, and already committed occupancies remain hard blockers.
    """

    now = float(simulation_time)
    if not math.isfinite(now) or now < 0.0:
        raise ValueError("EFSS simulation time is invalid.")
    slots: list[EarliestFeasibleSafeSlot] = []
    rejections: list[EFSSRejection] = []
    horizon_end = now + config.planning_horizon_seconds
    baseline_priorities = _baseline_service_priorities(requests)
    for request in requests:
        if request.inside_conflict_zone:
            rejections.append(EFSSRejection(request.vehicle_id, "already_internal"))
            continue
        if not request.downstream_available:
            rejections.append(EFSSRejection(request.vehicle_id, "downstream_blocked"))
            continue
        permanently_blocked = (
            not config.allow_future_after_dynamic_occupancy
            and any(
                occupancy.blocks_until_vehicle_clears
                and (
                    occupancy.lane_id == request.lane_id
                    or reservation_manager.movements_conflict(
                        request.movement_id, occupancy.movement_id
                    )
                )
                and request.vehicle_id not in occupancy.nonblocking_vehicle_ids
                for occupancy in fixed_occupancies
            )
        )
        if permanently_blocked:
            rejections.append(
                EFSSRejection(request.vehicle_id, "fixed_occupancy_blocks_until_clear")
            )
            continue
        natural_entry = now + _minimum_physical_arrival_duration(
            distance=float(request.distance_to_stop_line),
            speed=float(request.speed),
            maximum_speed=config.maximum_entry_speed_mps,
            maximum_acceleration=config.maximum_acceleration_mps2,
        )
        reachable_speed = math.sqrt(
            max(
                0.0,
                float(request.speed) ** 2
                + 2.0
                * config.maximum_acceleration_mps2
                * float(request.distance_to_stop_line),
            )
        )
        baseline_speed = min(
            config.maximum_entry_speed_mps,
            max(config.minimum_entry_speed_mps, reachable_speed),
        )
        earliest = reservation_manager.next_safe_entry(
            movement_id=request.movement_id,
            lane_id=request.lane_id,
            initial_entry=natural_entry,
            blockers=fixed_occupancies,
            candidate_vehicle_id=request.vehicle_id,
            predicted_entry_speed_mps=baseline_speed,
        )
        if earliest > horizon_end + 1.0e-9:
            rejections.append(EFSSRejection(request.vehicle_id, "outside_efss_horizon"))
            continue
        latest = min(
            horizon_end,
            earliest + config.maximum_slot_delay_seconds,
        )
        slots.append(
            EarliestFeasibleSafeSlot(
                vehicle_id=request.vehicle_id,
                movement_id=request.movement_id,
                lane_id=request.lane_id,
                earliest_entry_time=earliest,
                latest_entry_time=latest,
                baseline_entry_speed_mps=baseline_speed,
                natural_entry_time=natural_entry,
                requires_stop=bool(
                    request.distance_to_stop_line
                    <= config.stopline_release_distance_m + 1.0e-9
                    and request.speed < config.minimum_entry_speed_mps
                ),
                baseline_service_priority=baseline_priorities[request.vehicle_id],
            )
        )
    return EFSSResult(now, tuple(slots), tuple(rejections))


def _minimum_physical_arrival_duration(
    *,
    distance: float,
    speed: float,
    maximum_speed: float,
    maximum_acceleration: float,
) -> float:
    """Earliest speed-limited arrival under maximum longitudinal acceleration."""

    remaining = max(0.0, float(distance))
    velocity = min(float(maximum_speed), max(0.0, float(speed)))
    if remaining <= 1.0e-9:
        return 0.0
    if velocity >= maximum_speed - 1.0e-9:
        return remaining / maximum_speed
    acceleration_time = (maximum_speed - velocity) / maximum_acceleration
    acceleration_distance = 0.5 * (velocity + maximum_speed) * acceleration_time
    if remaining <= acceleration_distance + 1.0e-9:
        return (
            math.sqrt(
                velocity * velocity + 2.0 * maximum_acceleration * remaining
            )
            - velocity
        ) / maximum_acceleration
    return acceleration_time + (remaining - acceleration_distance) / maximum_speed


class FeasibleSetResidualCodec:
    """Map a bounded policy action to preferences inside the EFSS contract."""

    def __init__(self, config: EFSSConfig | None = None) -> None:
        self.config = config or EFSSConfig()
        self.fields_per_vehicle = len(V26_RESIDUAL_ACTION_FIELDS)
        self.action_dimension = (
            self.config.maximum_controlled_icvs * self.fields_per_vehicle
        )

    def decode(
        self,
        action: np.ndarray,
        *,
        slot_vehicle_ids: Sequence[str | None],
        efss_by_vehicle: Mapping[str, EarliestFeasibleSafeSlot],
        simulation_time: float,
        source: str,
    ) -> ResidualCoordinationAction:
        values = np.asarray(action, np.float32).reshape(-1)
        if values.shape != (self.action_dimension,):
            raise ValueError("Residual action has an invalid dimension.")
        if len(slot_vehicle_ids) != self.config.maximum_controlled_icvs:
            raise ValueError("Residual slot mapping has an invalid length.")
        if not np.isfinite(values).all():
            raise ValueError("Residual action contains NaN or Inf.")
        rows = np.clip(values, 0.0, 1.0).reshape(
            self.config.maximum_controlled_icvs, self.fields_per_vehicle
        )
        intents: list[ResidualVehicleIntent] = []
        for slot_index, vehicle_id in enumerate(slot_vehicle_ids):
            if vehicle_id is None:
                continue
            baseline = efss_by_vehicle.get(vehicle_id)
            if baseline is None:
                continue
            priority_residual, delay_fraction, speed_reduction_fraction = (
                float(value) for value in rows[slot_index]
            )
            priority = min(
                1.0,
                max(
                    0.0,
                    baseline.baseline_service_priority
                    + (2.0 * priority_residual - 1.0)
                    * self.config.maximum_service_priority_residual,
                ),
            )
            available_delay = min(
                self.config.maximum_slot_delay_seconds,
                baseline.latest_entry_time - baseline.earliest_entry_time,
            )
            delay = delay_fraction * available_delay
            if delay + 1.0e-9 < self.config.minimum_effective_slot_delay_seconds:
                delay = 0.0
            # The EFSS baseline is already the fastest kinematically reachable
            # safe entry. A positive speed residual would therefore leave the
            # feasible set. The learned residual may only slow that baseline.
            speed_reduction = (
                speed_reduction_fraction * self.config.maximum_speed_residual_mps
            )
            if (
                speed_reduction + 1.0e-9
                < self.config.minimum_effective_speed_reduction_mps
            ):
                speed_reduction = 0.0
            speed_residual = -speed_reduction
            intents.append(
                ResidualVehicleIntent(
                    vehicle_id=vehicle_id,
                    service_priority=priority,
                    slot_delay_seconds=delay,
                    speed_residual_mps=speed_residual,
                    target_entry_time=baseline.earliest_entry_time + delay,
                    target_entry_speed_mps=min(
                        self.config.maximum_entry_speed_mps,
                        max(
                            self.config.minimum_entry_speed_mps,
                            baseline.baseline_entry_speed_mps + speed_residual,
                        ),
                    ),
                )
            )
        return ResidualCoordinationAction(
            simulation_time=float(simulation_time),
            intents=tuple(intents),
            source=source,
        )

    def encode(
        self,
        action: ResidualCoordinationAction,
        *,
        slot_vehicle_ids: Sequence[str | None],
        efss_by_vehicle: Mapping[str, EarliestFeasibleSafeSlot],
    ) -> tuple[np.ndarray, np.ndarray]:
        if len(slot_vehicle_ids) != self.config.maximum_controlled_icvs:
            raise ValueError("Residual slot mapping has an invalid length.")
        intent_by_id = {intent.vehicle_id: intent for intent in action.intents}
        values = np.zeros(self.action_dimension, np.float32)
        mask = np.zeros(self.config.maximum_controlled_icvs, np.float32)
        rows = values.reshape(
            self.config.maximum_controlled_icvs, self.fields_per_vehicle
        )
        for slot_index, vehicle_id in enumerate(slot_vehicle_ids):
            if vehicle_id is None or vehicle_id not in intent_by_id:
                continue
            baseline = efss_by_vehicle.get(vehicle_id)
            if baseline is None:
                raise ValueError(f"Residual intent has no EFSS baseline: {vehicle_id}")
            intent = intent_by_id[vehicle_id]
            available_delay = min(
                self.config.maximum_slot_delay_seconds,
                baseline.latest_entry_time - baseline.earliest_entry_time,
            )
            effective_delay = (
                intent.slot_delay_seconds
                if intent.slot_delay_seconds + 1.0e-9
                >= self.config.minimum_effective_slot_delay_seconds
                else 0.0
            )
            speed_reduction = max(0.0, -intent.speed_residual_mps)
            effective_speed_reduction = (
                speed_reduction
                if speed_reduction + 1.0e-9
                >= self.config.minimum_effective_speed_reduction_mps
                else 0.0
            )
            rows[slot_index] = np.asarray(
                (
                    0.5
                    + (intent.service_priority - baseline.baseline_service_priority)
                    / (2.0 * self.config.maximum_service_priority_residual),
                    effective_delay / max(available_delay, 1.0e-6),
                    effective_speed_reduction / self.config.maximum_speed_residual_mps,
                ),
                np.float32,
            )
            rows[slot_index] = np.clip(rows[slot_index], 0.0, 1.0)
            mask[slot_index] = 1.0
        return values, mask


def _baseline_service_priorities(
    requests: Sequence[ICVRequest],
) -> dict[str, float]:
    """Return a neutral score so the Actor can select a feasible service order.

    A zero residual still follows the ST-Graph's deterministic service-age and
    ETA tie breakers. Statutory precedence, same-lane order, and starvation
    protection remain graph constraints; encoding the ETA order into this
    baseline as well would make the learned priority residual unable to alter
    any two-vehicle decision.
    """

    return {request.vehicle_id: 0.5 for request in requests}
